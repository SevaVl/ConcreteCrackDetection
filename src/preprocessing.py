"""Подготовка изображений для модели."""

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from struct import error as StructError
from tempfile import NamedTemporaryFile
from uuid import uuid4

from PIL import Image, ImageOps

import config
from src.dataset import (
    IMAGE_FORMATS,
    Dataset,
    DatasetError,
    ImageFormatError,
    ImageRecord,
    annotation_statistics,
    image_counts,
    inspect_image,
)
from src.storage import atomic_output, write_csv

BACKGROUND = (128, 128, 128)
UNCLASSIFIED_REASON = "Фотография не размечена."
IMAGE_READ_ERRORS = (
    OSError, ValueError, SyntaxError, EOFError, StructError,
    Image.DecompressionBombError,
)


@dataclass(frozen=True)
class QualityIssue:
    code: str
    severity: str
    message: str
    excludes: bool = False


@dataclass(frozen=True)
class QualityCheck:
    record: ImageRecord
    width: int | None
    height: int | None
    digest: str
    issues: tuple[QualityIssue, ...]

    @property
    def eligible(self) -> bool:
        return not any(issue.excludes for issue in self.issues)


@dataclass(frozen=True)
class ProcessingRecord:
    image_id: str
    source_filepath: str
    processed_filepath: str
    original_width: int | None
    original_height: int | None
    processed_width: int | None
    processed_height: int | None
    original_hash: str
    processed_hash: str
    processing_status: str
    processing_date: str
    processing_parameters: str
    error_message: str


PROCESSING_FIELDS = tuple(field.name for field in fields(ProcessingRecord))
DIMENSION_FIELDS = (
    "original_width", "original_height", "processed_width", "processed_height",
)


@dataclass(frozen=True)
class BatchResult:
    checks: list[QualityCheck]
    results: list[ProcessingRecord]
    reused: int = 0
    report_folder: Path | None = None
    report_error: str = ""


def processing_parameters(min_side: int) -> dict:
    if type(min_side) is not int or min_side < 1:
        message = "Минимальное разрешение должно быть целым числом от 1."
        raise DatasetError(message)
    return {
        "algorithm_version": 1,
        "image_size": config.IMAGE_SIZE,
        "min_side": min_side,
        "mode": "RGB",
        "format": "PNG",
        "resize": "LANCZOS",
        "padding": list(BACKGROUND),
    }


def prepare_image(image: Image.Image) -> Image.Image:
    """Учитывать EXIF, разместить изображение целиком в квадрате."""
    oriented = ImageOps.exif_transpose(image)
    if "A" in oriented.getbands() or "transparency" in oriented.info:
        layer = oriented.convert("RGBA")
        background = Image.new("RGBA", layer.size, (*BACKGROUND, 255))
        rgb = Image.alpha_composite(background, layer).convert("RGB")
    else:
        rgb = oriented.convert("RGB")

    size = config.IMAGE_SIZE
    scale = size / max(rgb.size)
    width = max(1, min(size, round(rgb.width * scale)))
    height = max(1, min(size, round(rgb.height * scale)))
    resized = rgb.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), BACKGROUND)
    canvas.paste(resized, ((size - width) // 2, (size - height) // 2))
    return canvas


def processing_statistics(
    records: Sequence[ImageRecord], results: Sequence[ProcessingRecord],
    checks: Sequence[QualityCheck] | None = None,
) -> dict:
    by_id = {record.image_id: record for record in records}
    available = [row for row in results if row.image_id in by_id]
    excluded = {
        record.image_id for record in records
        if record.label == config.UNCLASSIFIED_LABEL
    }
    excluded.update(
        row.image_id for row in available
        if row.processing_status != "processed"
    )
    warning_ids = set()
    for check in checks or ():
        image_id = check.record.image_id
        if image_id not in by_id:
            continue
        if not check.eligible:
            excluded.add(image_id)
        if any(issue.severity == "warning" for issue in check.issues):
            warning_ids.add(image_id)
    processed = [
        by_id[row.image_id] for row in available
        if row.image_id not in excluded
    ]
    counts = annotation_statistics(records)
    processed_counts = image_counts(processed)
    count = len(processed)
    classes = {
        label: processed_counts[label] for label in config.CLASS_TO_INDEX
    }
    shares = {
        label: 100 * number / count if count else 0.0
        for label, number in classes.items()
    }
    return {
        **counts,
        "processed": count,
        "excluded": len(excluded),
        "errors": sum(row.processing_status == "error" for row in available),
        "warnings": None if checks is None and records else len(warning_ids),
        "processed_classes": classes,
        "class_percent": shares,
        "imbalanced": bool(count)
        and min(shares.values()) < config.MIN_CLASS_SHARE * 100,
    }


def _blocking_issue(code: str, message: str) -> QualityIssue:
    return QualityIssue(code, "error", message, excludes=True)


class Preprocessor:
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self.manifest = dataset.root / config.PREPROCESSING_CSV.relative_to(
            config.PROJECT_ROOT
        )
        self.reports = dataset.root / config.REPORTS_DIR.relative_to(
            config.PROJECT_ROOT
        ) / "preprocessing"

    def _inspect(
        self, record: ImageRecord, min_side: int,
    ) -> tuple[QualityCheck, bytes | None]:
        issues = []
        width = height = None
        digest = ""
        content = None
        try:
            path = self.dataset.image_path(record)
            content = path.read_bytes()
        except FileNotFoundError:
            issues.append(_blocking_issue(
                "missing", "Исходный файл отсутствует.",
            ))
        except (OSError, DatasetError) as error:
            issues.append(_blocking_issue(
                "unreadable", f"Файл недоступен: {error}",
            ))
        if content is not None:
            digest = sha256(content).hexdigest()
            if digest != record.hash:
                issues.append(_blocking_issue(
                    "hash_mismatch",
                    "SHA-256 исходного файла отличается от dataset.csv.",
                ))
            try:
                expected_format = IMAGE_FORMATS[path.suffix]
                width, height = inspect_image(content, expected_format)
            except ImageFormatError as error:
                issues.append(_blocking_issue(
                    "unsupported_format", str(error),
                ))
            except DatasetError as error:
                issues.append(_blocking_issue("corrupt", str(error)))

        if record.label == config.UNCLASSIFIED_LABEL:
            issues.append(QualityIssue(
                "unclassified", "warning", UNCLASSIFIED_REASON,
                excludes=True,
            ))
        if width is not None and min(width, height) < min_side:
            issues.append(QualityIssue(
                "low_resolution", "warning",
                f"Короткая сторона меньше {min_side} пикселей.",
            ))
        for code, value, message in (
            ("missing_source", record.source, "Источник не указан."),
            ("missing_license", record.license, "Лицензия не указана."),
            ("missing_group", record.group_id, "Группа (group_id) не задана."),
        ):
            if not value.strip():
                issues.append(QualityIssue(code, "warning", message))
        check = QualityCheck(record, width, height, digest, tuple(issues))
        return check, content

    def _audit(
        self, records: Sequence[ImageRecord], min_side: int,
    ) -> list[QualityCheck]:
        checks = [self._inspect(record, min_side)[0] for record in records]
        by_hash = defaultdict(list)
        for index, check in enumerate(checks):
            if check.digest:
                by_hash[check.digest].append(index)
        for indices in by_hash.values():
            eligible = (index for index in indices if checks[index].eligible)
            keeper = next(eligible, indices[0])
            for index in indices:
                if index != keeper:
                    check = checks[index]
                    filename = checks[keeper].record.filename
                    issue = _blocking_issue(
                        "duplicate", f"Точный дубликат файла «{filename}».",
                    )
                    checks[index] = replace(
                        check, issues=(*check.issues, issue),
                    )
        return checks

    def check_quality(
        self, min_side: int = config.MIN_IMAGE_SIDE,
    ) -> list[QualityCheck]:
        processing_parameters(min_side)
        with self.dataset.locked_images() as records:
            return self.audit_records(records, min_side)

    def audit_records(
        self, records: Sequence[ImageRecord], min_side: int,
    ) -> list[QualityCheck]:
        """Проверить снимок каталога без повторного захвата блокировки."""
        return self._audit(records, min_side)

    def preview(self, image_id: str) -> tuple[Image.Image, Image.Image]:
        record = self.dataset.get_image(image_id)
        check, content = self._inspect(record, config.MIN_IMAGE_SIDE)
        for issue in check.issues:
            if issue.severity == "error":
                raise DatasetError(issue.message)
        if content is None:
            raise DatasetError("Исходное изображение недоступно.")
        try:
            with Image.open(BytesIO(content)) as image:
                return image.copy(), prepare_image(image)
        except IMAGE_READ_ERRORS as error:
            message = "Не удалось подготовить предпросмотр."
            raise DatasetError(message) from error

    def read_manifest(self) -> dict[str, ProcessingRecord]:
        path = self.dataset.storage_path(self.manifest)
        try:
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                if reader.fieldnames is None:
                    return {}
                if tuple(reader.fieldnames) != PROCESSING_FIELDS:
                    raise ValueError("неверный заголовок")
                result = {}
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError("неполная запись")
                    for key in DIMENSION_FIELDS:
                        row[key] = int(row[key]) if row[key] else None
                    saved = ProcessingRecord(**row)
                    statuses = {"processed", "excluded", "error"}
                    if (
                        saved.image_id in result
                        or saved.processing_status not in statuses
                    ):
                        raise ValueError("некорректная запись")
                    result[saved.image_id] = saved
                return result
        except FileNotFoundError:
            return {}
        except (OSError, csv.Error, ValueError) as error:
            message = f"Не удалось прочитать preprocessing.csv: {error}"
            raise DatasetError(message) from error

    @staticmethod
    def _params_json(params: dict) -> str:
        return json.dumps(params, sort_keys=True)

    @staticmethod
    def _saved_min_side(manifest: dict[str, ProcessingRecord]) -> int:
        saved = next(iter(manifest.values()), None)
        if saved is not None:
            try:
                side = json.loads(saved.processing_parameters)["min_side"]
                if type(side) is int and side > 0:
                    return side
            except (ValueError, TypeError, KeyError):
                pass
        return config.MIN_IMAGE_SIDE

    def saved_min_side(
        self, manifest: dict[str, ProcessingRecord] | None = None,
    ) -> int:
        return self._saved_min_side(
            self.read_manifest() if manifest is None else manifest,
        )

    def _is_current(
        self, record: ImageRecord, saved: ProcessingRecord, params: str,
    ) -> bool:
        try:
            raw = self.dataset.image_path(record)
            output = self.dataset.processed_path(record)
            source_hash = sha256(raw.read_bytes()).hexdigest()
            output_hash = sha256(output.read_bytes()).hexdigest()
            return self.matches_processing(
                record, saved, params, source_hash, output_hash,
            )
        except (DatasetError, OSError):
            return False

    def matches_processing(
        self, record: ImageRecord, saved: ProcessingRecord, params: str,
        source_hash: str, output_hash: str,
    ) -> bool:
        """Сверить метаданные обработки с уже вычисленными хешами."""
        expected_size = (config.IMAGE_SIZE, config.IMAGE_SIZE)
        if (
            saved.processing_status != "processed"
            or record.label not in config.CLASS_TO_INDEX
            or saved.source_filepath != record.filepath
            or saved.original_hash != record.hash
            or saved.processing_parameters != params
            or (saved.processed_width, saved.processed_height) != expected_size
        ):
            return False
        try:
            output = self.dataset.processed_path(record)
            relative_output = output.relative_to(self.dataset.root).as_posix()
            if relative_output != saved.processed_filepath:
                return False
            return (
                bool(output_hash)
                and source_hash == saved.original_hash
                and output_hash == saved.processed_hash
            )
        except (DatasetError, OSError):
            return False

    def current_results(
        self, min_side: int | None = None,
    ) -> list[ProcessingRecord]:
        with self.dataset.locked_images() as records:
            manifest = self.read_manifest()
            if min_side is None:
                min_side = self._saved_min_side(manifest)
            params = self._params_json(processing_parameters(min_side))
            results = []
            for record in records:
                saved = manifest.get(record.image_id)
                if saved is None:
                    continue
                was_processed = saved.processing_status == "processed"
                if was_processed and not self._is_current(
                    record, saved, params,
                ):
                    if record.label == config.UNCLASSIFIED_LABEL:
                        status, reason = "excluded", UNCLASSIFIED_REASON
                    else:
                        status = "stale"
                        reason = "Изменился исходник, PNG или параметры."
                    saved = replace(
                        saved, processing_status=status, error_message=reason,
                        processed_filepath="", processed_hash="",
                        processed_width=None, processed_height=None,
                    )
                elif (
                    saved.error_message == UNCLASSIFIED_REASON
                    and record.label in config.CLASS_TO_INDEX
                ):
                    saved = replace(
                        saved, processing_status="stale",
                        error_message="Класс назначен. Требуется обработка.",
                    )
                results.append(saved)
            return results

    def _encode_png(self, record: ImageRecord) -> bytes:
        content = self.dataset.image_path(record).read_bytes()
        if sha256(content).hexdigest() != record.hash:
            raise DatasetError("SHA-256 изменился во время обработки.")
        with Image.open(BytesIO(content)) as source, BytesIO() as output:
            prepare_image(source).save(output, format="PNG")
            return output.getvalue()

    @staticmethod
    def _store_png(path: Path, content: bytes) -> Path | None:
        backup = None
        try:
            if path.exists():
                with NamedTemporaryFile(
                    mode="wb", dir=path.parent, prefix=f".{path.stem}-backup-",
                    suffix=".tmp", delete=False,
                ) as temp:
                    backup = Path(temp.name)
                    with path.open("rb") as original:
                        copyfileobj(original, temp)
            with atomic_output(path, binary=True) as stream:
                stream.write(content)
        except OSError:
            if backup is not None:
                backup.unlink(missing_ok=True)
            raise
        return backup

    @staticmethod
    def _rollback(changes: list[tuple[Path, Path | None]]) -> list[str]:
        failed = []
        for path, backup in reversed(changes):
            try:
                if backup is None:
                    path.unlink(missing_ok=True)
                else:
                    backup.replace(path)
            except OSError:
                failed.append((backup or path).name)
        return failed

    def _process_checked(
        self, check: QualityCheck, saved: ProcessingRecord | None,
        params: str, date: str, changes: list[tuple[Path, Path | None]],
    ) -> tuple[ProcessingRecord, bool]:
        record = check.record
        row = ProcessingRecord(
            record.image_id, record.filepath, "", check.width, check.height,
            None, None, check.digest, "", "excluded", date, params, "",
        )
        if not check.eligible:
            reasons = [issue for issue in check.issues if issue.excludes]
            file_errors = any(
                issue.severity == "error" and issue.code != "duplicate"
                for issue in reasons
            )
            return replace(
                row, processing_status="error" if file_errors else "excluded",
                error_message=" ".join(issue.message for issue in reasons),
            ), False
        if saved is not None and self._is_current(record, saved, params):
            return saved, True
        try:
            path = self.dataset.processed_path(record)
            content = self._encode_png(record)
            backup = self._store_png(path, content)
        except (DatasetError, *IMAGE_READ_ERRORS) as error:
            return replace(
                row, processing_status="error",
                error_message=f"Не удалось создать PNG: {error}",
            ), False
        changes.append((path, backup))
        relative_path = path.relative_to(self.dataset.root).as_posix()
        return replace(
            row, processed_filepath=relative_path,
            processed_width=config.IMAGE_SIZE,
            processed_height=config.IMAGE_SIZE,
            processed_hash=sha256(content).hexdigest(),
            processing_status="processed",
        ), False

    def _write_report(
        self, checks: list[QualityCheck], results: list[ProcessingRecord],
        params: dict, date: str, reused: int,
    ) -> Path:
        stamp = datetime.fromisoformat(date).strftime("%Y%m%dT%H%M%SZ")
        folder_name = f"{stamp}-{uuid4().hex}"
        folder = self.dataset.storage_path(self.reports / folder_name)
        csv_path = folder / "results.csv"
        detail = [
            {
                **asdict(row),
                "filename": check.record.filename,
                "warnings": " ".join(
                    issue.message for issue in check.issues
                    if issue.severity == "warning"
                ),
            }
            for check, row in zip(checks, results)
        ]
        issues = [
            {
                "image_id": check.record.image_id,
                "filename": check.record.filename,
                **asdict(issue),
            }
            for check in checks for issue in check.issues
        ]
        records = [check.record for check in checks]
        summary = processing_statistics(records, results, checks)
        try:
            columns = (*PROCESSING_FIELDS, "filename", "warnings")
            write_csv(csv_path, columns, detail)
            with atomic_output(folder / "summary.json") as stream:
                json.dump({
                    "processing_date": date,
                    "parameters": params,
                    "summary": summary,
                    "reused": reused,
                    "issues": issues,
                    "results": detail,
                }, stream, ensure_ascii=False, indent=2)
        except (OSError, csv.Error, UnicodeError):
            csv_path.unlink(missing_ok=True)
            raise
        return folder

    def run(
        self, min_side: int = config.MIN_IMAGE_SIDE,
        progress: Callable[[int, int], None] | None = None,
    ) -> BatchResult:
        params = processing_parameters(min_side)
        params_json = self._params_json(params)
        with self.dataset.locked_images() as records:
            if not records:
                return BatchResult([], [])
            previous = self.read_manifest()
            checks = self._audit(records, min_side)
            date = datetime.now(UTC).isoformat(timespec="seconds")
            changes = []
            results = []
            reused = 0
            try:
                for index, check in enumerate(checks, 1):
                    saved = previous.get(check.record.image_id)
                    row, cached = self._process_checked(
                        check, saved, params_json, date, changes,
                    )
                    reused += cached
                    results.append(row)
                    if progress is not None:
                        progress(index, len(checks))
                path = self.dataset.storage_path(self.manifest)
                write_csv(path, PROCESSING_FIELDS, map(asdict, results))
            except BaseException as error:
                # Если CSV не заменён, возвращаем предыдущие копии на место.
                failed = self._rollback(changes)
                storage_errors = (
                    OSError, csv.Error, UnicodeError, DatasetError,
                )
                if failed or isinstance(error, storage_errors):
                    message = "Не удалось сохранить preprocessing.csv. "
                    message += str(error)
                    if failed:
                        names = ", ".join(failed)
                        message += f" Не удалось откатить файлы {names}."
                    raise DatasetError(message) from error
                raise

            problems = []
            for _, backup in changes:
                if backup is not None:
                    try:
                        backup.unlink()
                    except OSError:
                        problems.append(
                            f"Осталась резервная копия {backup.name}."
                        )
            report = None
            try:
                report = self._write_report(
                    checks, results, params, date, reused,
                )
            except (OSError, DatasetError, csv.Error, UnicodeError) as error:
                problems.append(
                    f"Копии сохранены. Не удалось записать отчёт: {error}"
                )
            return BatchResult(
                checks, results, reused, report, " ".join(problems),
            )
