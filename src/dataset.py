"""Управление набором фотографий и метаданными."""

import csv
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from struct import error as StructError
from threading import Lock
from typing import Literal
from uuid import uuid4

from PIL import Image

import config
from src.storage import write_csv

IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
_DATASET_LOCK = Lock()


class DatasetError(Exception):
    """Ошибка набора данных, которую можно показать пользователю."""


class ImageFormatError(DatasetError):
    """Фактический формат изображения отличается от ожидаемого."""


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    filename: str
    filepath: str
    label: str
    source: str
    source_url: str
    license: str
    group_id: str
    width: int
    height: int
    hash: str
    date_added: str
    split: str
    comment: str


CSV_FIELDS = tuple(field.name for field in fields(ImageRecord))


@dataclass(frozen=True)
class Provenance:
    source: str = ""
    source_url: str = ""
    license: str = ""
    group_id: str = ""


@dataclass(frozen=True)
class ImportResult:
    filename: str
    status: Literal["added", "skipped", "rejected"]
    reason: str = ""


def image_counts(records: Sequence[ImageRecord]) -> dict[str, int]:
    counts = Counter(record.label for record in records)
    by_label = {label: counts[label] for label in config.DATASET_LABELS}
    return {"total": len(records), **by_label}


def annotation_statistics(
    records: Sequence[ImageRecord],
) -> dict[str, int | float]:
    counts = image_counts(records)
    total = counts["total"]
    labeled = total - counts[config.UNCLASSIFIED_LABEL]
    return {
        **counts,
        "labeled": labeled,
        "percent": 100 * labeled / total if total else 0.0,
    }


def filter_images(
    records: Iterable[ImageRecord],
    *,
    query: str = "",
    label: str | None = None,
    source: str | None = None,
) -> list[ImageRecord]:
    query = query.strip().casefold()
    return [
        record for record in records
        if query in record.filename.casefold()
        and (label is None or record.label == label)
        and (source is None or record.source == source)
    ]


def inspect_image(content: bytes, expected_format: str) -> tuple[int, int]:
    """Проверить формат и декодирование, вернуть исходные размеры."""
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format != expected_format:
                raise ImageFormatError(
                    "Фактический формат не соответствует расширению файла."
                )
            size = image.size
            image.verify()

        # После verify Pillow открывает изображение заново для декодирования.
        with Image.open(BytesIO(content)) as image:
            for frame in range(getattr(image, "n_frames", 1)):
                image.seek(frame)
                image.load()
        return size
    except (
        OSError, SyntaxError, ValueError, EOFError, StructError,
        Image.DecompressionBombError,
    ) as error:
        message = "Повреждённое или нечитаемое изображение."
        raise DatasetError(message) from error


def _unlink_files(paths: Iterable[Path]) -> list[str]:
    failed = []
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            failed.append(path.name)
    return failed


def _write_image(path: Path, content: bytes) -> None:
    # Режим xb защищает существующий файл даже при неожиданном совпадении ID.
    stream = path.open("xb")
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        if _unlink_files([path]):
            raise DatasetError(
                f"Не удалось убрать незавершённую копию {path.name}."
            ) from error
        raise


class Dataset:
    def __init__(self, root: Path = config.PROJECT_ROOT) -> None:
        self.root = root.resolve()
        self.raw_dir = self.root / config.RAW_DIR.relative_to(
            config.PROJECT_ROOT
        )
        self.processed_dir = self.root / config.PROCESSED_DIR.relative_to(
            config.PROJECT_ROOT
        )
        self.metadata_csv = self.root / config.METADATA_CSV.relative_to(
            config.PROJECT_ROOT
        )

    def storage_path(self, path: Path) -> Path:
        try:
            if path.is_relative_to(self.root) and path.resolve() == path:
                return path
        except (OSError, RuntimeError) as error:
            message = f"Не удалось проверить путь {path.name}."
            raise DatasetError(message) from error
        raise DatasetError(f"Недопустимый путь хранения {path.name}.")

    def _record_path(self, record: ImageRecord) -> Path:
        suffix = Path(record.filepath).suffix
        path = self.raw_dir / f"{record.image_id}{suffix}"
        if (
            re.fullmatch(r"[0-9a-f]{32}", record.image_id) is None
            or suffix not in IMAGE_FORMATS
            or record.filepath != path.relative_to(self.root).as_posix()
        ):
            raise DatasetError("В dataset.csv недопустимый путь к фото.")
        return path

    def image_path(self, record: ImageRecord) -> Path:
        return self.storage_path(self._record_path(record))

    def processed_path(self, record: ImageRecord) -> Path:
        self._record_path(record)
        return self.storage_path(self.processed_dir / f"{record.image_id}.png")

    def batch_provenance_path(self, record: ImageRecord) -> Path:
        self._record_path(record)
        return self.storage_path(
            self.metadata_csv.parent / "batch_provenance" / f"{record.image_id}.json"
        )

    def _new_import_record(
        self, filename: str, dimensions: tuple[int, int], file_hash: str,
        ids: set[str], provenance: Provenance, *,
        label: str = config.UNCLASSIFIED_LABEL, comment: str = "",
    ) -> ImageRecord:
        image_id = uuid4().hex
        while image_id in ids:
            image_id = uuid4().hex
        suffix = Path(filename).suffix.lower()
        path = self.raw_dir / f"{image_id}{suffix}"
        width, height = dimensions
        return ImageRecord(
            image_id=image_id, filename=filename,
            filepath=path.relative_to(self.root).as_posix(),
            label=label, source=provenance.source.strip(),
            source_url=provenance.source_url.strip(), license=provenance.license.strip(),
            group_id=provenance.group_id.strip(), width=width, height=height,
            hash=file_hash, date_added=datetime.now(UTC).isoformat(timespec="seconds"),
            split="", comment=comment,
        )

    def read_images(self) -> list[ImageRecord]:
        with _DATASET_LOCK:
            return self._read_records()

    @contextmanager
    def locked_images(self) -> Iterator[list[ImageRecord]]:
        """Зафиксировать каталог на время операции с его файлами."""
        with _DATASET_LOCK:
            yield self._read_records()

    def get_unclassified_images(self) -> list[ImageRecord]:
        return filter_images(
            self.read_images(), label=config.UNCLASSIFIED_LABEL,
        )

    def get_image(self, image_id: str) -> ImageRecord:
        records = self.read_images()
        return records[self._image_index(records, image_id)]

    @staticmethod
    def _image_index(records: Sequence[ImageRecord], image_id: str) -> int:
        if not isinstance(image_id, str) or not re.fullmatch(
            r"[0-9a-f]{32}", image_id,
        ):
            raise DatasetError("Некорректный идентификатор фотографии.")
        for index, record in enumerate(records):
            if record.image_id == image_id:
                return index
        raise DatasetError("Фотография отсутствует в наборе данных.")

    def update_annotation(
        self,
        image_id: str,
        *,
        label: str | None = None,
        comment: str | None = None,
        source: str | None = None,
        source_url: str | None = None,
        license: str | None = None,
        group_id: str | None = None,
    ) -> ImageRecord:
        """Сохранить переданные поля. Значение None оставляет поле прежним."""
        if label is not None and label not in config.DATASET_LABELS:
            raise DatasetError("Недопустимый класс фотографии.")

        with _DATASET_LOCK:
            records = self._read_records()
            index = self._image_index(records, image_id)
            record = records[index]
            if label in config.CLASS_TO_INDEX and label != record.label:
                try:
                    exists = self.image_path(record).is_file()
                except OSError as error:
                    message = "Не удалось проверить файл фотографии."
                    raise DatasetError(message) from error
                if not exists:
                    raise DatasetError("Файл фотографии отсутствует.")

            values = {
                "label": label,
                "comment": comment,
                "source": source,
                "source_url": source_url,
                "license": license,
                "group_id": group_id,
            }
            updated = replace(record, **{
                field: value if field == "comment" else value.strip()
                for field, value in values.items() if value is not None
            })
            if updated != record:
                records[index] = updated
                self._save_records(records)
            return updated

    def _read_records(self) -> list[ImageRecord]:
        path = self.storage_path(self.metadata_csv)
        try:
            stream = path.open(encoding="utf-8", newline="")
        except FileNotFoundError:
            return []
        except OSError as error:
            message = f"Не удалось открыть dataset.csv: {error}"
            raise DatasetError(message) from error

        try:
            with stream:
                reader = csv.DictReader(stream, strict=True)
                header = reader.fieldnames or []
                if not any(field.strip() for field in header) and not any(
                    line.strip() for line in stream
                ):
                    return []
                if tuple(header) != CSV_FIELDS:
                    raise ValueError("неверные поля")
                records = []
                ids = set()
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError("неполная запись")
                    row["width"] = int(row["width"])
                    row["height"] = int(row["height"])
                    record = ImageRecord(**row)
                    self._record_path(record)
                    if (
                        record.image_id in ids
                        or record.label not in config.DATASET_LABELS
                        or min(record.width, record.height) < 1
                        or re.fullmatch(r"[0-9a-f]{64}", record.hash) is None
                    ):
                        raise ValueError("некорректные метаданные изображения")
                    ids.add(record.image_id)
                    records.append(record)
                return records
        except (OSError, ValueError, csv.Error) as error:
            message = f"Не удалось прочитать dataset.csv: {error}"
            raise DatasetError(message) from error

    def _save_records(self, records: Iterable[ImageRecord]) -> None:
        path = self.storage_path(self.metadata_csv)
        try:
            write_csv(path, CSV_FIELDS, (asdict(record) for record in records))
        except (OSError, csv.Error, UnicodeError) as error:
            message = f"Не удалось записать dataset.csv: {error}"
            raise DatasetError(message) from error

    def save_splits(
        self, records: Sequence[ImageRecord], assignments: Mapping[str, str],
    ) -> None:
        """Заменить поле split под блокировкой locked_images."""
        image_ids = {record.image_id for record in records}
        if set(assignments) - image_ids or any(
            value not in config.SPLIT_NAMES for value in assignments.values()
        ):
            raise DatasetError("Некорректные записи разделения.")
        self._save_records(
            replace(record, split=assignments.get(record.image_id, ""))
            for record in records
        )

    def import_image(
        self, filename: str, content: bytes | Path,
        *, provenance: Provenance = Provenance(),
    ) -> ImportResult:
        results = self.import_images(
            [(filename, content)], provenance=provenance,
        )
        return results[0]

    def import_images(
        self, images: Iterable[tuple[str, bytes | Path]],
        *, provenance: Provenance = Provenance(),
    ) -> list[ImportResult]:
        entries = list(images)
        with _DATASET_LOCK:
            records = self._read_records()
            hashes = {record.hash for record in records}
            ids = {record.image_id for record in records}
            pending = []
            results = []
            for supplied_name, content in entries:
                filename = PureWindowsPath(supplied_name).name
                try:
                    suffix = Path(filename).suffix.lower()
                    if suffix not in IMAGE_FORMATS:
                        raise DatasetError(
                            "Поддерживаются только JPG, JPEG и PNG."
                        )
                    if isinstance(content, Path):
                        if not content.is_file() or content.is_symlink():
                            raise DatasetError(
                                "Исходный файл недоступен для чтения."
                            )
                        payload = content.read_bytes()
                    else:
                        payload = content
                    expected_format = IMAGE_FORMATS[suffix]
                    dimensions = inspect_image(payload, expected_format)
                    file_hash = sha256(payload).hexdigest()
                    if file_hash in hashes:
                        results.append(ImportResult(
                            filename, "skipped", "Точный дубликат по SHA-256."
                        ))
                        continue

                    record = self._new_import_record(
                        filename, dimensions, file_hash, ids, provenance,
                    )
                    path = self.image_path(record)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _write_image(path, payload)
                except OSError as error:
                    reason = f"Ошибка чтения или записи файла: {error}"
                    results.append(ImportResult(filename, "rejected", reason))
                    continue
                except DatasetError as error:
                    reason = str(error)
                    results.append(ImportResult(filename, "rejected", reason))
                    continue

                hashes.add(file_hash)
                ids.add(record.image_id)
                pending.append((len(results), record, path))
                results.append(ImportResult(filename, "added"))

            if pending:
                try:
                    new_records = [record for _, record, _ in pending]
                    self._save_records([*records, *new_records])
                except DatasetError as error:
                    # Старый CSV на месте. Убираем копии без метаданных.
                    leftovers = set(
                        _unlink_files(path for _, _, path in pending)
                    )
                    for index, record, path in pending:
                        reason = str(error)
                        if path.name in leftovers:
                            reason += f" Не удалось убрать копию {path.name}."
                        results[index] = ImportResult(
                            record.filename, "rejected", reason,
                        )
            return results

    def import_folder(
        self, folder: Path, *, provenance: Provenance = Provenance(),
    ) -> list[ImportResult]:
        unavailable = "Папка для импорта не найдена или недоступна."
        try:
            folder = self.root / folder.expanduser()
            if not folder.is_dir():
                raise DatasetError(unavailable)
        except (OSError, RuntimeError, ValueError) as error:
            raise DatasetError(unavailable) from error

        errors = []

        def record_walk_error(error: OSError) -> None:
            errors.append(ImportResult(
                str(error.filename or folder), "rejected",
                "Не удалось прочитать папку.",
            ))

        paths = []
        for directory, folders, filenames in folder.walk(
            on_error=record_walk_error,
        ):
            folders[:] = [
                name for name in sorted(folders)
                if not (directory / name).is_junction()
            ]
            for name in sorted(filenames):
                paths.append((name, directory / name))
        return self.import_images(paths, provenance=provenance) + errors

    def delete_images(
        self, image_ids: Iterable[str], *, confirmed: bool = False,
    ) -> int:
        if not confirmed:
            raise DatasetError("Подтвердите удаление фотографий.")

        with _DATASET_LOCK:
            ids = set(image_ids)
            records = self._read_records()
            selected = [record for record in records if record.image_id in ids]
            if not selected:
                return 0

            moved = []
            try:
                for record in selected:
                    paths = (
                        self.image_path(record),
                        self.processed_path(record),
                        self.batch_provenance_path(record),
                    )
                    for path in paths:
                        staged = self.storage_path(
                            path.with_name(f".{path.name}.delete.tmp")
                        )
                        if staged.exists():
                            if path.exists() or not staged.is_file():
                                raise DatasetError(
                                    f"Занят временный путь {staged.name}."
                                )
                            moved.append((path, staged))
                        elif path.exists():
                            if not path.is_file():
                                raise DatasetError(
                                    f"Ожидался файл {path.name}."
                                )
                            path.rename(staged)
                            moved.append((path, staged))
                self._save_records(
                    record for record in records if record.image_id not in ids
                )
            except (OSError, DatasetError) as error:
                failed = []
                for original, staged in reversed(moved):
                    try:
                        staged.rename(original)
                    except OSError:
                        failed.append(staged.name)
                message = f"Удаление не завершено. {error}"
                if failed:
                    names = ", ".join(failed)
                    message += f" Не удалось восстановить копии {names}."
                raise DatasetError(message) from error

            failed = _unlink_files(staged for _, staged in moved)
            if failed:
                raise DatasetError(
                    "Записи удалены, но на диске остались временные копии "
                    + ", ".join(failed) + "."
                )
            return len(selected)
