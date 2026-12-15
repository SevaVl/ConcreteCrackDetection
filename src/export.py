"""Проверка и потоковый экспорт подготовленного набора в ZIP."""

import csv
import io
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from PIL import Image

from src.dataset import CSV_FIELDS, Dataset, DatasetError
from src.export_documents import archive_readme, dataset_card
from src.export_licenses import LICENSE_DIRECTORY, RELEASES, attribution
from src.preprocessing import PROCESSING_FIELDS
from src.split import DatasetSplitter, split_statistics
from src.storage import LeaseBusy, file_lease, write_json
from verify_export import (
    CLASSES, LAYOUTS, ORIGIN_FIELDS, SHA256, SPLITS, VERSION, VerificationError,
    image_member, safe_member, verify_archive,
)

COPY_BLOCK = 1024 * 1024
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}")
ID_PATTERN = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{32}")
PATH_FIELDS = {"file_name", "input_file", "annotation_file", "source_filename"}
ORIGIN_LINKS = ("source", "source_url", "license", "group_id")
PORTABLE_FIELDS = (*CSV_FIELDS, "processed_filepath", "processed_hash", "source_image_id", "proposed_split")
ORIGIN_EXTRA = ("image_id", "manifest_sha256", "manifest_line", "operation_id")
LOCAL_REFERENCE = "[локальный путь недоступен вне исходного проекта]"
LOCAL_PATH_IN_TEXT = re.compile(r"(?i)(?:\bfile:/+|\b[a-z]:[\\/]|(?<![\w/])\\\\|(?:^|[\s(\"])/(?:[^\s/]+/)+[^\s/]+)")


class ExportError(DatasetError):
    """Экспорт заблокирован или не удалось безопасно завершить запись."""


@dataclass(frozen=True)
class ExportOptions:
    originals: bool = True
    processed: bool = True
    layout: str = "split"
    reports: bool = False
    name: str = "ConcreteCrackDetection"

    def validate(self):
        if not (self.originals or self.processed):
            raise ExportError("Выберите оригиналы, обработанные PNG или оба варианта.")
        if self.layout not in LAYOUTS:
            raise ExportError("Выберите поддерживаемую структуру каталога.")
        if not NAME_PATTERN.fullmatch(self.name) or not safe_member(f"{self.name}.zip"):
            raise ExportError("Имя архива должно содержать 1–60 букв латиницы, цифр, дефисов или подчёркиваний.")


@dataclass(frozen=True)
class ExportFile:
    name: str
    path: Path
    size: int
    sha256: str


@dataclass(frozen=True)
class ExportPreview:
    options: ExportOptions
    errors: tuple[str, ...] = ()
    image_count: int = 0
    images: tuple[ExportFile, ...] = ()
    documents: dict[str, bytes] = field(default_factory=dict, repr=False)
    dependencies: dict[Path, str] = field(default_factory=dict, repr=False)
    manifest: dict = field(default_factory=dict, repr=False)
    required_bytes: int = 0
    free_bytes: int = 0
    token: str = ""


@dataclass(frozen=True)
class ExportResult:
    export_id: str
    created_at: str
    archive_name: str
    size: int
    sha256: str
    image_count: int
    file_count: int


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _optional_digest(path: Path) -> str:
    try:
        return _digest(path)
    except FileNotFoundError:
        return ""


def _json(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _csv(columns, rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _portable(value: str, *, is_path: bool = False) -> str:
    if LOCAL_PATH_IN_TEXT.search(value):
        return LOCAL_REFERENCE
    if is_path and value:
        normalized = value.replace("\\", "/")
        if (PureWindowsPath(value).anchor or normalized.startswith("/")
                or ".." in normalized.split("/")):
            return LOCAL_REFERENCE
        return normalized
    return value


def _origin(path: Path, record, releases, expected_digest: str) -> dict:
    try:
        payload = path.read_bytes()
    except FileNotFoundError as error:
        raise ExportError("Отсутствует JSON происхождения. Восстановите подтверждённые метаданные.") from error
    if sha256(payload).hexdigest() != expected_digest:
        raise ExportError("Сведения о происхождении изменились во время проверки.")
    try:
        envelope = json.loads(payload)
        values = envelope["fields"]
        if (envelope["schema_version"] != 1 or envelope["image_id"] != record.image_id
                or not SHA256.fullmatch(envelope["manifest_sha256"])
                or type(envelope["manifest_line"]) is not int or envelope["manifest_line"] < 2
                or not re.fullmatch(r"[0-9a-f]{32}", envelope["operation_id"])
                or not isinstance(values, dict) or not set(ORIGIN_FIELDS) <= values.keys()
                or any(not isinstance(value, str) for value in values.values())):
            raise ValueError
    except (ValueError, KeyError, TypeError) as error:
        raise ExportError("Повреждён JSON происхождения или отсутствуют поля исходного манифеста.") from error
    if (any(values[key] != getattr(record, key) for key in ORIGIN_LINKS)
            or values["class_name"] != record.label or values["sha256"] != record.hash
            or values["proposed_split"] not in ("", record.split)
            or any(not values[key].strip() for key in (
                "source_image_id", "source_filename", "grouping_evidence", "publication", "acquisition_url",
            )) or not SHA256.fullmatch(values["input_sha256"])):
        raise ExportError("Данные происхождения расходятся с каталогом или не позволяют идентифицировать кадр.")
    release = releases.get(record.source)
    if release is None or (record.license, record.source_url, values["source_version"]) != (
        release.license, release.release_url, release.version,
    ):
        raise ExportError(f"Для источника «{_portable(record.source)}» не подтверждены права данного выпуска. "
                          "Проверьте источник, версию и лицензию по первичной публикации.")
    primary = release.acquisition_prefix or release.release_url
    acquisition_url = values["acquisition_url"]
    if not (acquisition_url == primary or primary.endswith("/") and acquisition_url.startswith(primary)):
        raise ExportError("Ссылка получения кадров не относится к подтверждённому выпуску.")
    return {**{key: envelope[key] for key in ORIGIN_EXTRA},
            **{key: _portable(value, is_path=key in PATH_FIELDS) for key, value in values.items()}}


def _split_state(inspection):
    state = inspection.status.summary
    result = {key: state[key] for key in (
        "version", "mode", "settings", "created_at", "settings_fingerprint", "dataset_fingerprint",
        "assignment_fingerprint", "fingerprints", "independence",
    ) if key in state}
    result["status"] = inspection.status.code
    source_checks = inspection.status.source_checks or {}
    audit = source_checks.get("audit", {})
    if audit.get("sha256"):
        result["visual_audit"] = {key: audit[key] for key in ("sha256", "reviewed", "total", "confirmed_pairs")}
    return result


def _metadata_snapshot(dependencies, root):
    return {path.relative_to(root).as_posix(): digest for path, digest in dependencies.items() if digest}


class DatasetExporter:
    def __init__(self, dataset: Dataset, *, releases=None, license_directory=LICENSE_DIRECTORY,
                 diagnostic: bool = False):
        self.dataset = dataset
        self.folder = dataset.root / "exports"
        self.releases = RELEASES if releases is None else releases
        self.license_directory = license_directory
        self.diagnostic = diagnostic

    def _anchor(self) -> Path:
        self.dataset.storage_path(self.folder)
        return self.folder if self.folder.exists() else self.dataset.root

    def preview(self, options: ExportOptions) -> ExportPreview:
        """Проверить текущие файлы без формирования архива."""
        try:
            options.validate()
            return self._preview(options)
        except (DatasetError, OSError, ValueError) as error:
            return ExportPreview(options, (f"Не удалось подготовить экспорт. {error}",))

    def _preview(self, options):
        dataset = self.dataset
        splitter = DatasetSplitter(dataset)
        metadata = dataset.metadata_csv.parent
        shared_paths = (
            dataset.metadata_csv, splitter.preprocessor.manifest, splitter.state_file,
            metadata / "split_visual_audit.json",
        )
        dependencies = {dataset.storage_path(path): _optional_digest(dataset.storage_path(path)) for path in shared_paths}
        records = dataset.read_images()
        if not records:
            return ExportPreview(options, ("В датасете нет изображений. Добавьте и подготовьте фотографии.",))
        origins = {record.image_id: dataset.batch_provenance_path(record) for record in records}
        dependencies.update((path, _optional_digest(path)) for path in origins.values())
        metadata_dependencies = dependencies.copy()
        inspection = splitter.inspect()
        photos = inspection.readiness.photos
        status = inspection.status
        if status.code != "current":
            reasons = " ".join(status.reasons)
            return ExportPreview(options, (
                f"Для полного экспорта требуется актуальное разделение. {reasons} "
                "Проверьте исходники, предварительную обработку и назначения на странице разделения.",
            ), len(records))
        if len(photos) != len(records) or {photo.record.image_id for photo in photos} != set(inspection.assignments):
            return ExportPreview(options, (
                "Часть изображений исключена из разделения. Проверьте разметку, качество и группы.",
            ), len(records))
        metadata_hashes = _metadata_snapshot(metadata_dependencies, dataset.root)
        images, rows, origin_rows, processing_rows, errors = [], [], [], [], []
        for photo in photos:
            record = photo.record
            try:
                row, origin_row, processing_row, assets = self._catalog_row(
                    photo, options, origins[record.image_id], dependencies,
                )
            except DatasetError as error:
                errors.append(f"{_portable(record.filename)} ({record.image_id}). {error}")
                continue
            rows.append(row)
            origin_rows.append(origin_row)
            if processing_row:
                processing_rows.append(processing_row)
            images.extend(assets)
        if errors:
            return ExportPreview(options, tuple(errors), len(records))

        current_state = _split_state(inspection)
        details = self._manifest(options, rows, inspection, current_state, metadata_hashes)
        documents = self._documents(details, rows, origin_rows, processing_rows, inspection)
        names = [*(asset.name for asset in images), *documents, "manifest.json", "checksums.sha256"]
        if len({name.casefold() for name in names}) != len(names) or not all(safe_member(name) for name in names):
            raise ExportError("В архиве получились конфликтующие или небезопасные пути.")
        details.update(files=sorted(names), file_count=len(names))
        if any(_optional_digest(path) != digest for path, digest in metadata_dependencies.items()):
            raise ExportError("Метаданные изменились во время проверки. Повторите предварительную проверку.")
        token = sha256(_json({
            "manifest": details, "files": {asset.name: asset.sha256 for asset in images},
            "documents": {name: sha256(value).hexdigest() for name, value in documents.items()},
            "dependencies": _metadata_snapshot(dependencies, dataset.root),
        })).hexdigest()
        required = sum(asset.size for asset in images) + sum(map(len, documents.values())) + len(_json(details))
        required += sum(256 + 5 * len(name.encode("utf-8")) for name in names) + COPY_BLOCK
        free = shutil.disk_usage(self._anchor()).free
        errors = () if free >= required else ("Недостаточно места для ZIP. Освободите место на диске проекта.",)
        return ExportPreview(options, errors, len(records), tuple(images), documents, dependencies,
                             details, required, free, token)

    def _catalog_row(self, photo, options, origin_path, dependencies):
        record = photo.record
        if record.label not in CLASSES or record.split not in SPLITS or not record.group_id.strip():
            raise ExportError("Отсутствует корректный класс, назначение или группа.")
        if photo.raw_hash != record.hash or not photo.processed_hash or photo.processing is None:
            raise ExportError("Исходный файл изменился либо отсутствует актуальный PNG.")
        origin_row = _origin(origin_path, record, self.releases, dependencies[origin_path])
        paths = {"originals": self.dataset.image_path(record), "processed": self.dataset.processed_path(record)}
        dependencies[paths["originals"]] = photo.raw_hash
        dependencies[paths["processed"]] = photo.processed_hash
        assets = []
        for selected, variant, digest in (
            (options.originals, "originals", photo.raw_hash), (options.processed, "processed", photo.processed_hash),
        ):
            if selected:
                path = paths[variant]
                name = image_member(options.layout, variant, record.label, record.split, path.name)
                assets.append(ExportFile(name, path, path.stat().st_size, digest))
        row = {key: _portable(value) if isinstance(value, str) else value for key, value in asdict(record).items()}
        raw_path = next((asset.name for asset in assets if asset.name.startswith("originals/")), "")
        png_path = next((asset.name for asset in assets if asset.name.startswith("processed/")), "")
        row.update(filepath=raw_path, processed_filepath=png_path, processed_hash=photo.processed_hash if png_path else "",
                   source_image_id=origin_row["source_image_id"], proposed_split=origin_row["proposed_split"])
        processing_row = None
        if png_path:
            with Image.open(paths["processed"]) as image:
                if image.mode != "RGB":
                    raise ExportError("Для экспорта PNG требуется RGB. Переподготовьте изображение штатными средствами.")
            processing_row = asdict(photo.processing)
            processing_row.update(source_filepath=raw_path, processed_filepath=png_path)
        return row, origin_row, processing_row, assets

    def _manifest(self, options, rows, inspection, current_state, metadata_hashes):
        split_counts = split_statistics(inspection.readiness.photos, inspection.assignments)
        sources = Counter(row["source"] for row in rows)
        return {
            "format_version": VERSION, "options": asdict(options), "image_count": len(rows),
            "classes": dict(Counter(row["label"] for row in rows)), "class_to_index": CLASSES,
            "sources": dict(sources), "group_count": len({row["group_id"] for row in rows}),
            "splits": {role: split_counts[role]["photos"] for role in SPLITS},
            "split_classes": {role: {key: count for key, count in split_counts[role]["classes"].items() if count}
                              for role in SPLITS},
            "split_groups": {role: split_counts[role]["groups"] for role in SPLITS},
            "split_sources": {role: sorted({row["source"] for row in rows if row["split"] == role}) for role in SPLITS},
            "preprocessing": inspection.readiness.preprocessing_parameters, "split_state": current_state,
            "source_metadata_sha256": metadata_hashes, "diagnostic": self.diagnostic,
            "licenses": [self.releases[key].as_manifest() for key in sorted(sources)],
        }

    def _documents(self, manifest, rows, origin_rows, processing_rows, inspection):
        releases = [self.releases[source] for source in sorted(manifest["sources"])]
        extra_columns = sorted(set().union(*(row.keys() for row in origin_rows)) - set((*ORIGIN_EXTRA, *ORIGIN_FIELDS)))
        documents = {
            "dataset.csv": _csv(PORTABLE_FIELDS, rows),
            "provenance.csv": _csv((*ORIGIN_EXTRA, *ORIGIN_FIELDS, *extra_columns), origin_rows),
            "licenses/ATTRIBUTION.md": attribution(releases, manifest["options"]["processed"]).encode("utf-8"),
            "DATASET_CARD.md": dataset_card(manifest).encode("utf-8"),
            "README.md": archive_readme(manifest).encode("utf-8"),
            "verify_export.py": (Path(__file__).resolve().parents[1] / "verify_export.py").read_bytes(),
        }
        for entry in releases:
            if entry.text_path not in documents:
                documents[entry.text_path] = entry.text(self.license_directory)
        if manifest["options"]["processed"]:
            documents["preprocessing.csv"] = _csv(PROCESSING_FIELDS, processing_rows)
        if manifest["options"]["reports"]:
            documents["reports/split.json"] = _json({
                "state": manifest["split_state"], "splits": split_statistics(
                    inspection.readiness.photos, inspection.assignments,
                ), "checks": inspection.readiness.counts,
            })
            documents["reports/preprocessing.json"] = _json({
                "parameters": manifest["preprocessing"],
                "statuses": Counter(photo.processing.processing_status for photo in inspection.readiness.photos),
            })
        return documents

    def export(self, options: ExportOptions, preview_token: str, *, confirmed=False, progress=None) -> ExportResult:
        if confirmed is not True or not preview_token:
            raise ExportError("Выполните предварительную проверку и явно подтвердите экспорт.")
        try:
            self._anchor()
            self.folder.mkdir(exist_ok=True)
            with file_lease(self.dataset.storage_path(self.folder / ".export.lock")):
                preview = self.preview(options)
                if preview.errors:
                    raise ExportError("Экспорт остановлен. " + " ".join(preview.errors[:3]))
                if preview.token != preview_token:
                    raise ExportError("Данные или параметры изменились. Повторите предварительную проверку.")
                return self._write(preview, progress)
        except LeaseBusy as error:
            raise ExportError("В этом проекте уже выполняется экспорт. Дождитесь его завершения.") from error
        except (OSError, VerificationError) as error:
            raise ExportError(f"Не удалось сохранить проверенный архив. {error}") from error

    def _write(self, preview, progress):
        now = datetime.now(timezone.utc)
        export_id = f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
        created_at = now.isoformat(timespec="seconds")
        archive_name = f"{preview.options.name}-{export_id}.zip"
        destination = self.dataset.storage_path(self.folder / export_id)
        if destination.exists():
            raise ExportError("Архив с этим идентификатором уже существует.")
        manifest = {**preview.manifest, "export_id": export_id, "created_at": created_at}
        with TemporaryDirectory(prefix=".export-", dir=self.folder) as directory:
            stage = Path(directory)
            archive_path = stage / archive_name
            self._write_zip(archive_path, preview, manifest, progress)
            if progress:
                progress(len(preview.images), len(preview.images), "Проверяем ZIP, CSV, CRC и SHA-256")
            verify_archive(archive_path)
            digest = _digest(archive_path)
            result = ExportResult(export_id, created_at, archive_name, archive_path.stat().st_size, digest,
                                  preview.image_count, manifest["file_count"])
            (stage / f"{archive_name}.sha256").write_text(f"{digest}  {archive_name}\n", encoding="utf-8")
            write_json(stage / "result.json", asdict(result))
            with self.dataset.locked_images():
                if any(_optional_digest(path) != expected for path, expected in preview.dependencies.items()):
                    raise ExportError("Файлы проекта изменились во время экспорта. Архив не опубликован.")
                if destination.exists():
                    raise ExportError("Архив с этим идентификатором уже существует.")
                # Архив и сопроводительные файлы становятся видны истории одним переименованием каталога.
                stage.rename(destination)
            return result

    @staticmethod
    def _write_zip(path, preview, manifest, progress):
        hashes = {}
        with path.open("xb") as stream:
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                for index, asset in enumerate(preview.images, 1):
                    digest = sha256()
                    with asset.path.open("rb") as source, archive.open(
                        _zip_info(asset), "w", force_zip64=True,
                    ) as target:
                        while block := source.read(COPY_BLOCK):
                            digest.update(block)
                            target.write(block)
                    if digest.hexdigest() != asset.sha256:
                        raise ExportError("Изображение изменилось во время записи. Повторите проверку.")
                    hashes[asset.name] = asset.sha256
                    if progress:
                        progress(index, len(preview.images), "Записываем изображения")
                for name, data in {**preview.documents, "manifest.json": _json(manifest)}.items():
                    archive.writestr(name, data)
                    hashes[name] = sha256(data).hexdigest()
                sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
                archive.writestr("checksums.sha256", sums.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())

    def archive_path(self, entry: ExportResult) -> Path:
        if (not ID_PATTERN.fullmatch(entry.export_id) or not safe_member(entry.archive_name)
                or "/" in entry.archive_name or not entry.archive_name.endswith(f"-{entry.export_id}.zip")):
            raise ExportError("Недопустимый путь в истории экспорта.")
        return self.dataset.storage_path(self.folder / entry.export_id / entry.archive_name)

    def history(self) -> list[ExportResult]:
        self._anchor()
        result = []
        for path in sorted(self.folder.glob("*/result.json"), reverse=True):
            if not ID_PATTERN.fullmatch(path.parent.name):
                continue
            try:
                entry = ExportResult(**json.loads(self.dataset.storage_path(path).read_bytes()))
                archive = self.archive_path(entry)
                sidecar = self.dataset.storage_path(archive.with_name(f"{archive.name}.sha256"))
                if (entry.export_id != path.parent.name or archive.stat().st_size != entry.size
                        or not SHA256.fullmatch(entry.sha256)
                        or sidecar.read_text(encoding="utf-8") != f"{entry.sha256}  {entry.archive_name}\n"):
                    continue
            except (OSError, DatasetError, ValueError, TypeError):
                continue
            result.append(entry)
        return result


def _zip_info(asset: ExportFile):
    entry = ZipInfo(asset.name)
    entry.compress_type = ZIP_STORED
    entry.file_size = asset.size
    return entry
