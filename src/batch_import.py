"""Проверка и подтверждённый импорт фотографий по CSV-манифесту."""

import csv
import json
import os
import re
import stat
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image, ImageOps

import config
from src.dataset import (
    IMAGE_FORMATS, Dataset, DatasetError, ImageRecord, Provenance,
    _write_image, inspect_image,
)
from src.storage import atomic_output, write_csv


REQUIRED_FIELDS = {
    "file_name", "class_name", "source", "source_url", "license", "group_id", "sha256",
}
HASH_FIELDS = (
    "sha256", "pixel_sha256", "input_sha256", "input_pixel_sha256", "annotation_sha256",
)
REPORT_FIELDS = (
    "line", "file_name", "class_name", "source", "group_id", "proposed_split",
    "sha256", "image_id", "reason",
)
HEX64 = re.compile(r"[0-9a-f]{64}", re.IGNORECASE | re.ASCII)


@dataclass(frozen=True)
class Finding:
    line: int
    file_name: str
    reason: str


@dataclass(frozen=True)
class Entry:
    line: int
    values: dict[str, str]
    path: Path
    dimensions: tuple[int, int]
    file_hash: str
    pixel_hash: str

    @property
    def label(self) -> str:
        return self.values["class_name"].strip()

    @property
    def provenance(self) -> Provenance:
        return Provenance(**{
            key: self.values[key].strip()
            for key in ("source", "source_url", "license", "group_id")
        })

    def report_row(self, *, image_id: str = "", reason: str = "") -> dict:
        return {
            **{key: self.values.get(key, "").strip() for key in (
                "file_name", "class_name", "source", "group_id", "proposed_split",
            )},
            "line": self.line, "sha256": self.file_hash, "image_id": image_id,
            "reason": reason,
        }


@dataclass(frozen=True)
class Preview:
    manifest_hash: str
    root: Path
    token: str
    ready: tuple[Entry, ...]
    skipped: tuple[tuple[Entry, str], ...]
    errors: tuple[Finding, ...]
    warnings: tuple[Finding, ...]


@dataclass(frozen=True)
class Operation:
    folder: Path
    imported: int
    skipped: int
    errors: tuple[Finding, ...]


def _json_text(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)


def _write_json(path: Path, data: object) -> None:
    with atomic_output(path) as output:
        output.write(_json_text(data) + "\n")


def _manifest_rows(payload: bytes) -> list[tuple[int, dict[str, str]]]:
    stream = StringIO(payload.decode("utf-8-sig", errors="strict"), newline="")
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    if not header:
        raise DatasetError("Манифест пуст.")
    if len(set(header)) != len(header) or any(not name.strip() for name in header):
        raise DatasetError("В манифесте есть пустые или повторяющиеся названия столбцов.")
    missing = REQUIRED_FIELDS.difference(header)
    if missing:
        raise DatasetError(f"Отсутствуют обязательные столбцы: {', '.join(sorted(missing))}.")
    rows = []
    while True:
        line = reader.line_num + 1
        values = next(reader, None)
        if values is None:
            break
        if not values:
            continue
        if len(values) != len(header):
            raise DatasetError(f"В строке {line} количество значений отличается от заголовка.")
        rows.append((line, dict(zip(header, values, strict=True))))
    if not rows:
        raise DatasetError("В манифесте отсутствуют записи.")
    return rows


def _source_path(root: Path, supplied: str) -> Path:
    relative = PureWindowsPath(supplied)
    if (relative.drive or relative.root or not relative.parts or any(
        part == ".." or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
        or any(char in ':<>|?*"' or ord(char) < 32 for char in part)
        for part in relative.parts
    )):
        raise DatasetError(
            "Небезопасный путь к изображению. Укажите относительный путь внутри корня."
        )
    path = root
    for part in relative.parts:
        path /= part
        info = path.lstat()
        if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise DatasetError("Путь к изображению содержит ссылку или точку перенаправления.")
    if not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise DatasetError("Путь к изображению выходит за пределы выбранной папки.")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise DatasetError("Ожидался обычный файл изображения без жёстких ссылок.")
    return path


def _read_source(root: Path, supplied: str) -> tuple[Path, bytes]:
    try:
        path = _source_path(root, supplied)
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                raise DatasetError("Открытый файл перенаправлен.")
            if os.name == "nt":
                # Сверяем путь открытого дескриптора до чтения байтов.
                import ctypes
                import msvcrt
                from ctypes import wintypes

                kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                final_path = kernel.GetFinalPathNameByHandleW
                final_path.argtypes = (
                    wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
                )
                final_path.restype = wintypes.DWORD
                buffer = ctypes.create_unicode_buffer(32768)
                length = final_path(msvcrt.get_osfhandle(stream.fileno()), buffer, len(buffer), 0)
                if not 0 < length < len(buffer):
                    raise DatasetError("Не удалось подтвердить путь открытого файла.")
                actual = buffer.value
                if actual.startswith("\\\\?\\UNC\\"):
                    actual = "\\\\" + actual[8:]
                else:
                    actual = actual.removeprefix("\\\\?\\")
                if Path(actual) != path:
                    raise DatasetError("Путь изображения изменился при открытии.")
            if not os.path.samestat(opened, _source_path(root, supplied).stat()):
                raise DatasetError("Файл изображения изменился при открытии.")
            return path, stream.read()
    except FileNotFoundError as error:
        raise DatasetError("Файл изображения отсутствует.") from error
    except (OSError, RuntimeError, ValueError) as error:
        raise DatasetError(f"Файл изображения недоступен: {error}") from error


def rgb_hash(payload: bytes) -> tuple[str, tuple[int, int]]:
    """Воспроизвести хеш пилота с учётом EXIF, размеров и RGB-пикселей."""
    with Image.open(BytesIO(payload)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        digest = sha256(f"{rgb.width}x{rgb.height}:".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest(), rgb.size


def _check_evidence(values: dict[str, str], root: Path) -> bool:
    """Сверить доступные доказательства. Внешние ссылки остаются метаданными."""
    external = False
    for field, sha_field, pixel_field in (
        ("input_file", "input_sha256", "input_pixel_sha256"),
        ("annotation_file", "annotation_sha256", ""),
    ):
        supplied = values.get(field, "").strip()
        digest = values.get(sha_field, "").strip().lower()
        pixels = values.get(pixel_field, "").strip().lower() if pixel_field else ""
        if not (digest or pixels):
            continue
        relative = PureWindowsPath(supplied)
        if not supplied or relative.drive or relative.root or ".." in relative.parts:
            external = True
            continue
        _, payload = _read_source(root, supplied)
        if digest and digest != sha256(payload).hexdigest():
            raise DatasetError(f"SHA-256 файла {field} отличается от значения в манифесте.")
        crop = values.get("crop_xyxy", "").strip() if field == "input_file" else ""
        if pixels or crop:
            suffix = relative.suffix.lower()
            if suffix not in IMAGE_FORMATS:
                raise DatasetError("Неподдерживаемый формат исходного кадра.")
            inspect_image(payload, IMAGE_FORMATS[suffix])
            actual_pixels, (width, height) = rgb_hash(payload)
            if pixels and pixels != actual_pixels:
                raise DatasetError("SHA-256 RGB-пикселей исходного кадра отличается от манифеста.")
            if crop:
                _, _, x1, y1 = map(int, crop.split(","))
                if x1 > width or y1 > height:
                    raise DatasetError("Кроп выходит за границы указанного исходного кадра.")
    return external


def _entry(line: int, values: dict[str, str], root: Path) -> Entry:
    for field in sorted(REQUIRED_FIELDS):
        if not values[field].strip() or not values[field].strip().isprintable():
            raise DatasetError(f"Поле {field} должно быть заполнено печатным текстом.")
    if values["class_name"].strip() not in config.CLASS_TO_INDEX:
        raise DatasetError("Допустимые классы: crack и no_crack.")
    address = urlsplit(values["source_url"].strip())
    if address.scheme not in {"http", "https"} or not address.hostname:
        raise DatasetError("Ссылка на источник должна быть адресом HTTP или HTTPS.")
    role = values.get("proposed_split", "").strip()
    if role and role not in config.SPLIT_NAMES:
        raise DatasetError("Недопустимая предполагаемая выборка.")
    for field in HASH_FIELDS:
        digest = values.get(field, "").strip()
        if digest and HEX64.fullmatch(digest) is None:
            raise DatasetError(f"Поле {field} должно содержать 64 шестнадцатеричных символа.")

    supplied = values["file_name"].strip()
    suffix = PureWindowsPath(supplied).suffix.lower()
    if suffix not in IMAGE_FORMATS:
        raise DatasetError("Поддерживаются только JPG, JPEG и PNG.")
    path, payload = _read_source(root, supplied)
    dimensions = inspect_image(payload, IMAGE_FORMATS[suffix])
    digest = sha256(payload).hexdigest()
    if digest != values["sha256"].strip().lower():
        raise DatasetError("SHA-256 файла отличается от значения в манифесте.")
    pixels, oriented = rgb_hash(payload)
    asserted = values.get("pixel_sha256", "").strip().lower()
    if asserted and pixels != asserted:
        raise DatasetError("SHA-256 RGB-пикселей отличается от значения в манифесте.")
    crop = values.get("crop_xyxy", "").strip()
    if crop:
        if not re.fullmatch(r"[0-9]+(?:\s*,\s*[0-9]+){3}", crop):
            raise DatasetError("Координаты кропа должны иметь формат x0,y0,x1,y1.")
        x0, y0, x1, y1 = map(int, crop.split(","))
        if (x1 - x0, y1 - y0) != oriented:
            raise DatasetError(
                "Границы кропа неверны или его размер отличается от размера изображения."
            )
    return Entry(line, values, path, dimensions, digest, pixels)


class BatchImporter:
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        reports = config.REPORTS_DIR.relative_to(config.PROJECT_ROOT)
        self.reports = dataset.root / reports / "batch_import"
        self.journal = dataset.metadata_csv.parent / ".batch_import_pending.json"

    def preview(self, manifest: bytes, root: Path) -> Preview:
        with self.dataset.locked_images() as records:
            return self._preview(manifest, root, records)

    def _catalog(self, records: Sequence[ImageRecord]) -> tuple[dict, str]:
        matches = defaultdict(list)
        catalog_hash = sha256(_json_text([asdict(record) for record in records]).encode())
        for record in records:
            path = self.dataset.image_path(record)
            payload = path.read_bytes()
            digest = sha256(payload).hexdigest()
            if digest != record.hash:
                raise DatasetError(f"SHA-256 рабочего файла изменился: {record.filename}.")
            pixels, _ = rgb_hash(payload)
            matches["file", digest].append(record)
            matches["rgb", pixels].append(record)
            sidecar = self.dataset.batch_provenance_path(record)
            if sidecar.exists():
                catalog_hash.update(record.image_id.encode())
                catalog_hash.update(sha256(sidecar.read_bytes()).digest())
        return matches, catalog_hash.hexdigest()

    def _preview(self, manifest: bytes, root: Path, records: Sequence[ImageRecord]) -> Preview:
        manifest_hash = sha256(manifest).hexdigest()
        ready, skipped, errors, warnings = [], [], [], []
        token = sha256(manifest_hash.encode())
        token.update(str(self.dataset.root).encode())
        try:
            root = root.expanduser().resolve(strict=True)
            if not root.is_dir():
                raise DatasetError("Выбранный корень должен быть папкой.")
            token.update(str(root).encode())
            rows = _manifest_rows(manifest)
            existing, catalog_hash = self._catalog(records)
            token.update(catalog_hash.encode())
        except (
            OSError, RuntimeError, ValueError, csv.Error, DatasetError,
            Image.DecompressionBombError,
        ) as error:
            errors.append(Finding(0, "", f"Не удалось проверить манифест или каталог: {error}"))
            rows = []

        seen = defaultdict(list)
        group_roles = {}
        external_evidence = False
        for line, values in rows:
            filename = values["file_name"]
            try:
                entry = _entry(line, values, root)
                external_evidence |= _check_evidence(values, root)
                token.update(entry.file_hash.encode())
                group = entry.provenance.group_id
                role = values.get("proposed_split", "").strip()
                if role and group_roles.setdefault(group, role) != role:
                    raise DatasetError("Одной группе предложены разные выборки в манифесте.")
                keys = (("file", entry.file_hash), ("rgb", entry.pixel_hash))
                duplicate = self._duplicate(entry, keys, existing, seen, warnings)
            except (OSError, ValueError, SyntaxError, DatasetError) as error:
                errors.append(Finding(line, filename, str(error)))
                continue
            if duplicate:
                skipped.append((entry, duplicate))
            else:
                ready.append(entry)
            for key in keys:
                seen[key].append(entry)
        if external_evidence:
            warnings.append(Finding(
                0, "", "Ссылки на исходные файлы за пределами выбранного корня или без пути "
                "сохранены как происхождение. Их контрольные суммы не сверялись.",
            ))
        token.update(_json_text([asdict(x) for x in (*errors, *warnings)]).encode())
        return Preview(manifest_hash, root, token.hexdigest(), tuple(ready), tuple(skipped),
                       tuple(errors), tuple(warnings))

    @staticmethod
    def _duplicate(entry, keys, existing, seen, warnings) -> str:
        catalog_matches = {record for key in keys for record in existing.get(key, [])}
        manifest_matches = {match.line: match for key in keys for match in seen.get(key, [])}
        group = entry.provenance.group_id
        asserted = (entry.label, group)
        existing_pairs = {(record.label, record.group_id) for record in catalog_matches}
        incoming_pairs = {
            (match.label, match.provenance.group_id) for match in manifest_matches.values()
        }
        if (existing_pairs | incoming_pairs).difference({asserted}):
            raise DatasetError("Точный дубликат с конфликтующим классом или group_id.")
        if not catalog_matches and not manifest_matches:
            return ""
        differing = any(
            Provenance(record.source, record.source_url, record.license, record.group_id)
            != entry.provenance
            for record in catalog_matches
        ) or any(match.provenance != entry.provenance for match in manifest_matches.values())
        if differing:
            warnings.append(Finding(
                entry.line, entry.values["file_name"],
                "Источник или лицензия дубликата отличаются. Метаданные сохраняются без изменений.",
            ))
        where = "в рабочем наборе" if catalog_matches else "в манифесте"
        return f"Точный дубликат по SHA-256 файла или RGB-пикселям {where}."

    def preview_image(self, root: Path, entry: Entry) -> Image.Image:
        _, payload = _read_source(root, entry.values["file_name"].strip())
        if sha256(payload).hexdigest() != entry.file_hash:
            raise DatasetError("Изображение изменилось после проверки.")
        with Image.open(BytesIO(payload)) as original:
            preview = ImageOps.exif_transpose(original).convert("RGB")
            preview.thumbnail((640, 480), Image.Resampling.LANCZOS)
        return preview

    def execute(
        self, manifest: bytes, root: Path, *, checked: Preview, confirmed: bool = False,
        progress: Callable[[int, int], None] | None = None,
    ) -> Operation:
        if confirmed is not True or checked.errors:
            raise DatasetError("Импорт требует успешной проверки и явного подтверждения.")
        with self.dataset.locked_images() as records:
            journal_path = self.dataset.storage_path(self.journal)
            if journal_path.exists():
                raise DatasetError(
                    "Найдена незавершённая операция. Сначала выполните восстановление."
                )
            current = self._preview(manifest, root, records)
            if current.errors or current.token != checked.token:
                raise DatasetError(
                    "Манифест, файлы или рабочий каталог изменились. Выполните проверку заново."
                )
            return self._commit(current, records, progress)

    def _commit(self, preview: Preview, records: Sequence[ImageRecord], progress) -> Operation:
        operation_id = uuid4().hex
        folder = self.dataset.storage_path(self.reports / operation_id)
        folder.mkdir(parents=True, exist_ok=False)
        ids = {record.image_id for record in records}
        pending = []
        for entry in preview.ready:
            record = self.dataset._new_import_record(
                entry.path.name, entry.dimensions, entry.file_hash, ids, entry.provenance,
                label=entry.label, comment=entry.values.get("comment", ""),
            )
            ids.add(record.image_id)
            pending.append((entry, record))
        journal_path = self.dataset.storage_path(self.journal)
        errors: tuple[Finding, ...] = ()
        imported = []
        summary = self._summary(preview, operation_id)
        skipped = [entry.report_row(reason=reason) for entry, reason in preview.skipped]
        planned_rows = [entry.report_row(image_id=record.image_id) for entry, record in pending]
        journal_written = False
        status = "completed"
        try:
            if pending:
                for _, record in pending:
                    paths = (
                        self.dataset.image_path(record), self.dataset.batch_provenance_path(record),
                    )
                    for path in paths:
                        if path.exists():
                            raise DatasetError(f"Занят путь новой фотографии: {path.name}.")
                _write_json(journal_path, {
                    "summary": summary, "planned": [asdict(record) for _, record in pending],
                    "rows": planned_rows,
                    "skipped": skipped, "warnings": [asdict(w) for w in preview.warnings],
                })
                journal_written = True
                for index, (entry, record) in enumerate(pending, 1):
                    self._store(entry, record, preview, operation_id)
                    if progress is not None:
                        progress(index, len(pending))
                self.dataset._save_records([*records, *(record for _, record in pending)])
                imported = planned_rows
        except (OSError, ValueError, RuntimeError, DatasetError) as error:
            status = "failed"
            message = f"Импорт остановлен: {error}"
            if journal_written:
                try:
                    self._rollback(record for _, record in pending)
                except (OSError, DatasetError) as cleanup_error:
                    status = "recovery_required"
                    message += f" Требуется восстановление: {cleanup_error}"
            errors = (Finding(0, "", message),)

        try:
            self._write_report(folder, summary, imported, skipped, errors, preview.warnings, status)
            if journal_written and status != "recovery_required":
                journal_path.unlink()
        except (OSError, ValueError, DatasetError) as error:
            errors += (Finding(0, "", f"Не удалось полностью сохранить отчёт: {error}"),)
        return Operation(folder, len(imported), len(skipped), errors)

    def _store(
        self, entry: Entry, record: ImageRecord, preview: Preview, operation_id: str,
    ) -> None:
        _, payload = _read_source(preview.root, entry.values["file_name"].strip())
        if sha256(payload).hexdigest() != entry.file_hash:
            raise DatasetError(f"Файл изменился после проверки: {entry.path.name}.")
        path = self.dataset.image_path(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_image(path, payload)
        _write_json(self.dataset.batch_provenance_path(record), {
            "schema_version": 1, "image_id": record.image_id,
            "operation_id": operation_id, "manifest_sha256": preview.manifest_hash,
            "manifest_line": entry.line, "fields": entry.values,
        })

    def _rollback(self, records) -> None:
        for record in records:
            self.dataset.image_path(record).unlink(missing_ok=True)
            self.dataset.batch_provenance_path(record).unlink(missing_ok=True)

    def recovery_required(self) -> bool:
        return self.dataset.storage_path(self.journal).exists()

    def recover(self, *, confirmed: bool = False) -> Operation:
        if confirmed is not True:
            raise DatasetError("Подтвердите восстановление незавершённого импорта.")
        with self.dataset.locked_images() as catalog:
            journal_path = self.dataset.storage_path(self.journal)
            try:
                data = json.loads(journal_path.read_text(encoding="utf-8"))
                planned = [ImageRecord(**record) for record in data["planned"]]
                self._validate_recovery_records(planned, data["rows"])
                operation_id = data["summary"]["operation_id"]
                if not re.fullmatch(r"[0-9a-f]{32}", operation_id):
                    raise ValueError("недопустимый номер операции")
                folder = self.dataset.storage_path(self.reports / operation_id)
                catalog_index = {record.image_id: record for record in catalog}
                matches = [record for record in planned if record.image_id in catalog_index]
                if matches and (len(matches) != len(planned) or any(
                    (catalog_index[record.image_id].hash, catalog_index[record.image_id].filepath)
                    != (record.hash, record.filepath) for record in matches
                )):
                    raise DatasetError(
                        "Состав каталога изменился вручную. Автоматический откат небезопасен."
                    )
                if not matches:
                    self._rollback(planned)
                else:
                    for record in matches:
                        payload = self.dataset.image_path(record).read_bytes()
                        provenance_path = self.dataset.batch_provenance_path(record)
                        provenance = json.loads(provenance_path.read_bytes())
                        if (sha256(payload).hexdigest() != record.hash
                                or provenance["image_id"] != record.image_id
                                or provenance["operation_id"] != operation_id
                                or provenance["manifest_sha256"] != data["summary"]["manifest_sha256"]):
                            raise DatasetError(
                                "Файлы опубликованной операции не совпадают с её журналом."
                            )
                imported = data["rows"] if matches else []
                status = "completed" if matches else "rolled_back"
                warnings = tuple(Finding(**warning) for warning in data["warnings"])
                reason = ("Подтверждена сохранённая запись каталога и восстановлен отчёт."
                          if matches else "Незавершённые копии удалены, каталог сохранён.")
                self._write_report(folder, data["summary"], imported, data["skipped"], (),
                                   (*warnings, Finding(0, "", reason)), status)
                journal_path.unlink()
                return Operation(folder, len(imported), len(data["skipped"]), ())
            except (OSError, ValueError, TypeError, KeyError) as error:
                raise DatasetError(f"Не удалось восстановить пакетный импорт: {error}") from error

    def _validate_recovery_records(self, records, rows) -> None:
        ids = {record.image_id for record in records}
        if not records or not len(ids) == len(records) == len(rows) or ids != {
            row["image_id"] for row in rows
        }:
            raise ValueError("состав журнала не совпадает с записями операции")
        for record in records:
            self.dataset.image_path(record)
            self.dataset.batch_provenance_path(record)

    @staticmethod
    def _summary(preview: Preview, operation_id: str) -> dict:
        return {
            "schema_version": 1, "operation_id": operation_id,
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "manifest_sha256": preview.manifest_hash,
            "checks": {"ready": len(preview.ready), "skipped": len(preview.skipped),
                       "errors": len(preview.errors), "warnings": len(preview.warnings)},
        }

    @staticmethod
    def _write_report(folder, summary, imported, skipped, errors, warnings, status) -> None:
        for name, rows in (("imported", imported), ("skipped", skipped)):
            write_csv(folder / f"{name}.csv", REPORT_FIELDS, rows)
        for name, findings in (("errors", errors), ("warnings", warnings)):
            write_csv(folder / f"{name}.csv", ("line", "file_name", "reason"),
                      (asdict(item) for item in findings))
        _write_json(folder / "summary.json", {
            **summary, "status": status, "imported": len(imported), "skipped": len(skipped),
            "errors": len(errors), "warnings": len(warnings),
            "by_class": dict(Counter(row["class_name"] for row in imported)),
            "by_source": dict(Counter(row["source"] for row in imported)),
            "by_proposed_split": dict(Counter(row["proposed_split"] for row in imported)),
            "groups": len({row["group_id"] for row in imported}),
            "skipped_by_class": dict(Counter(row["class_name"] for row in skipped)),
            "skipped_by_source": dict(Counter(row["source"] for row in skipped)),
            "skipped_by_proposed_split": dict(Counter(row["proposed_split"] for row in skipped)),
        })
