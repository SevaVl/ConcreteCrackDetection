import csv
import io
import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest
from torchvision.datasets import ImageFolder

import config
from conftest import navigate
from src.dataset import Dataset, Provenance
from src.export import DatasetExporter, ExportError, ExportOptions
from src.export_licenses import LICENSE_DIRECTORY, RELEASES, ReleaseLicense
from src.preprocessing import Preprocessor
from src.split import DatasetSplitter
from src.storage import file_lease, write_json
from verify_export import ORIGIN_FIELDS, VerificationError, safe_member, verify_archive
import verify_export


def prepare_diagnostic(dataset, license_directory):
    text = ("Диагностические изображения созданы программно для проверки экспорта.\n"
            "Копирование, изменение и распространение этих искусственных изображений разрешены.\n").encode("utf-8")
    license_directory.mkdir(parents=True, exist_ok=True)
    (license_directory / "Diagnostic-Notice.txt").write_bytes(text)
    uri = "urn:concretecrackdetection:diagnostic:stage12"
    release = ReleaseLicense(
        "Диагностика", "Искусственные тестовые изображения", "ConcreteCrackDetection", "stage12", uri, uri,
        "Diagnostic-Notice", uri, sha256(text).hexdigest(), "Сгенерированные цветовые поля и линии.",
    )
    for index in range(12):
        label = "crack" if index % 2 else "no_crack"
        group = f"synthetic-{index // 2}"
        with Image.new("RGB", (140, 136), (65 + index * 6, 70 + index * 3, 83)) as image, io.BytesIO() as data:
            if label == "crack":
                ImageDraw.Draw(image).line([(43, 6), (64, 59), (51, 104), (72, 131)], fill=(12, 12, 12), width=3)
            image.save(data, format="PNG")
            imported = dataset.import_images(
                [("same-name.png", data.getvalue())],
                provenance=Provenance(release.source, uri, release.license, group),
            )
            assert imported[0].status == "added"
        record = dataset.read_images()[-1]
        dataset.update_annotation(record.image_id, label=label)
        fields = dict.fromkeys(ORIGIN_FIELDS, "")
        fields.update(
            file_name=f"synthetic/input_{index}.png", class_name=label, source=release.source,
            source_url=uri, license=release.license, acquisition_url=uri, publication=release.title,
            source_version=release.version, source_image_id=f"synthetic-frame-{index}", group_id=group,
            grouping_evidence="Диагностическая пара из одной программно заданной группы.",
            source_filename=f"input_{index}.png", input_file=f"D:\\Private\\Folder\\input_{index}.png",
            input_sha256=record.hash, sha256=record.hash, comment="Фото создано программно.",
        )
        write_json(dataset.batch_provenance_path(record), {
            "schema_version": 1, "image_id": record.image_id, "fields": fields,
            "operation_id": "a" * 32, "manifest_sha256": "b" * 64, "manifest_line": index + 2,
        })
    Preprocessor(dataset).run()
    DatasetSplitter(dataset).run()
    return DatasetExporter(dataset, releases={release.source: release}, license_directory=license_directory, diagnostic=True)


@pytest.fixture
def exporter(dataset, tmp_path):
    return prepare_diagnostic(dataset, tmp_path / "diagnostic-license")


def _csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8"))))


def _make(exporter, options=ExportOptions()):
    preview = exporter.preview(options)
    assert not preview.errors, preview.errors
    entry = exporter.export(options, preview.token, confirmed=True)
    return entry, exporter.archive_path(entry)


def _tree_hashes(folder):
    return {path.relative_to(folder): sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("argument", ["", "a" * 63, "g" * 64])
def test_cli_rejects_malformed_checksum_before_opening_zip(monkeypatch, capsys, argument):
    monkeypatch.setattr(sys, "argv", ["verify_export.py", "absent.zip", f"--sha256={argument}"])
    with pytest.raises(SystemExit) as result:
        verify_export.main()
    assert result.value.code == 2
    assert "64 шестнадцатеричных символов" in capsys.readouterr().err


def test_cli_accepts_uppercase_sha256(exporter, monkeypatch, capsys):
    entry, archive = _make(exporter)
    monkeypatch.setattr(sys, "argv", ["verify_export.py", str(archive), "--sha256", entry.sha256.upper()])
    verify_export.main()
    assert "Проверено изображений: 12" in capsys.readouterr().out


@pytest.mark.parametrize("originals,processed,layout", [
    (True, False, "split"), (False, True, "class"), (True, True, "flat"), (True, True, "split"),
])
def test_export_modes_csv_provenance_and_integrity(exporter, tmp_path, originals, processed, layout):
    previous = _tree_hashes(exporter.dataset.root / "data")
    options = ExportOptions(originals, processed, layout, reports=True)
    entry, path = _make(exporter, options)
    manifest = verify_archive(path)
    assert manifest["image_count"] == 12 and manifest["group_count"] == 6 and manifest["diagnostic"]
    assert manifest["classes"] == {"crack": 6, "no_crack": 6}
    assert sum(manifest["splits"].values()) == 12 and set(manifest["splits"]) == {"train", "validation", "test"}
    assert manifest["preprocessing"]["image_size"] == 224
    assert manifest["source_metadata_sha256"]["data/metadata/dataset.csv"] == previous[Path("metadata/dataset.csv")]
    assert entry.sha256 == sha256(path.read_bytes()).hexdigest()
    assert entry.size == path.stat().st_size
    assert _tree_hashes(exporter.dataset.root / "data") == previous
    assert exporter.history() == [entry]
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(manifest["files"])
        assert all(safe_member(name) for name in archive.namelist())
        assert "reports/split.json" in archive.namelist() and "reports/preprocessing.json" in archive.namelist()
        assert archive.read("licenses/Diagnostic-Notice.txt") == (exporter.license_directory / "Diagnostic-Notice.txt").read_bytes()
        assert "Сгенерированные" in archive.read("licenses/ATTRIBUTION.md").decode()
        assert "6 групп" in archive.read("DATASET_CARD.md").decode()
        readme = archive.read("README.md").decode()
        assert "pandas" in readme and "no_crack" in readme and "--sha256" in readme
        rows = _csv(archive, "dataset.csv")
        assert all(bool(row["filepath"]) == originals and bool(row["processed_filepath"]) == processed for row in rows)
        assert len({name for row in rows for name in (row["filepath"], row["processed_filepath"]) if name}) == 12 * (originals + processed)
        for row in rows:
            assert row["filename"] == "same-name.png"
            for name in (row["filepath"], row["processed_filepath"]):
                if name:
                    assert name.count("/") == {"flat": 1, "class": 2, "split": 3}[layout]
        origin = _csv(archive, "provenance.csv")
        assert set(ORIGIN_FIELDS) <= origin[0].keys()
        assert "недоступен" in origin[0]["input_file"]
        assert all("Private" not in archive.read(name).decode() for name in ("provenance.csv", "dataset.csv", "manifest.json"))
        assert ("preprocessing.csv" in archive.namelist()) == processed
        if processed:
            assert all(bool(row["source_filepath"]) == originals for row in _csv(archive, "preprocessing.csv"))
        if processed and layout == "split":
            archive.extractall(tmp_path / "extracted")
            for role in manifest["splits"]:
                loader = ImageFolder(tmp_path / "extracted" / "processed" / role)
                assert loader.class_to_idx == {"crack": 0, "no_crack": 1}
                assert len(loader) == manifest["splits"][role]
                mapping = {index: config.CLASS_TO_INDEX[label] for label, index in loader.class_to_idx.items()}
                assert all(mapping[target] == config.CLASS_TO_INDEX[Path(name).parent.name]
                           for name, target in loader.samples)
                assert loader[0][0].size == (224, 224)


@pytest.mark.parametrize("problem,expected", [
    ("original", "актуальное разделение"), ("png", "актуальное разделение"),
    ("split", "актуальное разделение"), ("origin", "Отсутствует JSON"),
    ("license", "не подтверждены права"), ("notice", "отличается от подтверждённого"),
])
def test_preflight_blocks_inconsistent_project(exporter, problem, expected):
    dataset = exporter.dataset
    record = dataset.read_images()[0]
    if problem == "original":
        dataset.image_path(record).write_bytes(b"corrupt")
    elif problem == "png":
        dataset.processed_path(record).write_bytes(b"changed")
    elif problem == "split":
        DatasetSplitter(dataset).reset(confirmed=True)
    elif problem == "origin":
        dataset.batch_provenance_path(record).unlink()
    elif problem == "license":
        exporter = DatasetExporter(dataset)
    else:
        (exporter.license_directory / "Diagnostic-Notice.txt").write_text("altered", encoding="utf-8")
    preview = exporter.preview(ExportOptions())
    assert any(expected in error for error in preview.errors)
    assert not exporter.folder.exists()


def test_empty_selection_safe_name_and_free_space(dataset, exporter, monkeypatch):
    assert DatasetExporter(Dataset(dataset.root / "empty")).preview(ExportOptions()).errors
    assert "Выберите оригиналы" in exporter.preview(ExportOptions(False, False)).errors[0]
    for name in ("../../archive", "z:\\a", "CON", "file\nname"):
        assert exporter.preview(ExportOptions(name=name)).errors
    monkeypatch.setattr("src.export.shutil.disk_usage", lambda path: SimpleNamespace(free=0))
    preview = exporter.preview(ExportOptions())
    assert "Недостаточно места" in preview.errors[0] and preview.required_bytes > 0
    assert not exporter.folder.exists()


def test_official_license_texts_and_export_requires_confirmation(exporter):
    for release in RELEASES.values():
        assert sha256(release.text(LICENSE_DIRECTORY)).hexdigest() == release.text_sha256
    options = ExportOptions()
    preview = exporter.preview(options)
    with pytest.raises(ExportError, match="явно подтвердите"):
        exporter.export(options, preview.token)
    with pytest.raises(ExportError, match="параметры изменились"):
        exporter.export(ExportOptions(layout="class"), preview.token, confirmed=True)
    assert not exporter.history()


def test_origin_must_match_documented_release(exporter):
    dataset = exporter.dataset
    record = dataset.read_images()[0]
    path = dataset.batch_provenance_path(record)
    payload = json.loads(path.read_bytes())
    payload["fields"]["acquisition_url"] = "https://example.org/unreviewed-images"
    write_json(path, payload)
    assert "не относится к подтверждённому выпуску" in exporter.preview(ExportOptions()).errors[0]


def test_changes_since_preview_require_new_confirmation(exporter):
    options = ExportOptions()
    preview = exporter.preview(options)
    record = exporter.dataset.read_images()[0]
    exporter.dataset.update_annotation(record.image_id, comment="Изменение после предварительной проверки")
    with pytest.raises(ExportError, match="параметры изменились"):
        exporter.export(options, preview.token, confirmed=True)
    assert not exporter.history()


def test_failure_concurrent_change_and_temporary_cleanup(exporter, monkeypatch):
    options = ExportOptions()
    preview = exporter.preview(options)
    exporter.folder.mkdir()
    with file_lease(exporter.folder / ".export.lock"), pytest.raises(ExportError, match="уже выполняется"):
        exporter.export(options, preview.token, confirmed=True)
    with monkeypatch.context() as patch:
        def broken_write(path, preview, manifest, progress):
            path.write_bytes(b"incomplete")
            raise OSError("disk write failed")

        patch.setattr(exporter, "_write_zip", broken_write)
        with pytest.raises(ExportError, match="disk write failed"):
            exporter.export(options, preview.token, confirmed=True)
    record = exporter.dataset.read_images()[0]

    def alter_after_write(done, total, message):
        if message.startswith("Проверяем ZIP"):
            exporter.dataset.batch_provenance_path(record).write_text("{}", encoding="utf-8")

    with pytest.raises(ExportError, match="изменились во время экспорта"):
        exporter.export(options, preview.token, confirmed=True, progress=alter_after_write)
    assert list(exporter.folder.iterdir()) == [exporter.folder / ".export.lock"]


def test_repeat_history_and_no_replacement(exporter, monkeypatch):
    first, first_path = _make(exporter)
    second, second_path = _make(exporter)
    assert first_path != second_path and {entry.export_id for entry in exporter.history()} == {first.export_id, second.export_id}
    timestamp, identity = first.export_id.split("-", 1)
    monkeypatch.setattr("src.export.datetime", SimpleNamespace(now=lambda zone: datetime.strptime(timestamp, "%Y%m%dT%H%M%SZ")))
    monkeypatch.setattr("src.export.uuid4", lambda: SimpleNamespace(hex=identity))
    with pytest.raises(ExportError, match="уже существует"):
        _make(exporter)
    assert sha256(first_path.read_bytes()).hexdigest() == first.sha256
    second_path.unlink()
    assert exporter.history() == [first]


@pytest.mark.parametrize("damage,expected", [
    ("absent", "обязательные файлы"), ("traversal", "небезопасные пути"), ("sha", "Не совпал SHA-256"),
    ("crc", "Bad CRC"), ("duplicate", "повторяющиеся"),
])
def test_verifier_rejects_bad_zip(exporter, tmp_path, damage, expected):
    _, path = _make(exporter)
    altered = tmp_path / "altered.zip"
    if damage == "crc":
        with ZipFile(path) as archive:
            info = next(info for info in archive.infolist() if info.filename.startswith("originals/"))
        payload = bytearray(path.read_bytes())
        name_size = int.from_bytes(payload[info.header_offset + 26:info.header_offset + 28], "little")
        extra_size = int.from_bytes(payload[info.header_offset + 28:info.header_offset + 30], "little")
        payload[info.header_offset + 30 + name_size + extra_size] ^= 1
        altered.write_bytes(payload)
    else:
        with ZipFile(path) as original, ZipFile(altered, "w") as archive:
            for name in original.namelist():
                if damage == "absent" and name == "README.md":
                    continue
                archive.writestr(name, b"tampered" if damage == "sha" and name == "README.md" else original.read(name))
            if damage == "traversal":
                archive.writestr("../escape.txt", "bad")
            if damage == "duplicate":
                archive.writestr("Readme.md", "bad")
    with pytest.raises(VerificationError, match=expected):
        verify_archive(altered)


def test_streamlit_explicit_preview_confirmation_and_history(exporter, monkeypatch):
    def later_export(dataset):
        assert dataset.root == exporter.dataset.root
        return exporter

    monkeypatch.setattr("src.dataset.Dataset", lambda: exporter.dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", ())
    monkeypatch.setattr("ui.export.DatasetExporter", later_export)
    app = navigate(AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run(), "Экспорт датасета")
    assert not app.exception and not exporter.folder.exists()
    assert app.title[0].value == "Экспорт датасета"
    app.button(key="export_preview").click().run()
    assert not exporter.folder.exists() and "Предварительная проверка пройдена" in app.success[0].value
    submit = next(button for button in app.button if button.label == "Сформировать ZIP")
    submit.click().run()
    assert app.warning and not exporter.folder.exists()
    app.checkbox(key="export_confirm").check()
    next(button for button in app.button if button.label == "Сформировать ZIP").click().run()
    assert not app.exception and len(exporter.history()) == 1, [message.value for message in app.warning] + [message.value for message in app.error]
    assert "Проверка при записи" in app.dataframe[0].value.columns
    navigate(app, "О программе")
    navigate(app, "Экспорт датасета")
    assert app.dataframe and len(exporter.history()) == 1
