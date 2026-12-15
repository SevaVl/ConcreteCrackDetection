import csv
import json
import os
import subprocess
from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO

import pytest
from PIL import Image, PngImagePlugin
from streamlit.testing.v1 import AppTest

from conftest import navigate
import config
from src.batch_import import BatchImporter, rgb_hash
from src.dataset import Dataset, DatasetError
from src.split import DatasetSplitter


def manifest(*rows, bom=False):
    stream = StringIO(newline="")
    columns = dict.fromkeys(field for row in rows for field in row)
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig" if bom else "utf-8")


@pytest.fixture
def batch(dataset, tmp_path, make_image):
    root = tmp_path / "input"
    root.mkdir()
    payload = make_image(color=(20, 40, 60))
    (root / "example.png").write_bytes(payload)
    row = {
        "file_name": "example.png", "class_name": "crack", "source": "Тестовый источник",
        "source_url": "https://example.org/source", "license": "CC-BY-4.0", "group_id": "object-1",
        "sha256": sha256(payload).hexdigest(), "pixel_sha256": rgb_hash(payload)[0],
        "crop_xyxy": "10,20,19,27", "source_image_id": "parent-1",
        "grouping_evidence": "идентификатор исходного кадра", "proposed_split": "test",
        "comment": "Кроп, с комментарием\nи переносом", "unknown_column": "Сохранить без потерь",
    }
    return BatchImporter(dataset), root, row, payload


@pytest.mark.parametrize("bom", [False, True])
def test_preview_is_read_only_and_extended_metadata_is_preserved(dataset, batch, bom):
    importer, root, row, payload = batch
    csv_bytes = manifest(row, bom=bom)
    checked = importer.preview(csv_bytes, root)
    assert not checked.errors and len(checked.ready) == 1
    assert not dataset.root.exists()
    with pytest.raises(DatasetError, match="подтверждения"):
        importer.execute(csv_bytes, root, checked=checked)
    assert not dataset.root.exists()

    calls = []
    result = importer.execute(csv_bytes, root, checked=checked, confirmed=True,
                              progress=lambda done, total: calls.append((done, total)))
    assert not result.errors and result.imported == 1 and calls == [(1, 1)]
    [record] = dataset.read_images()
    assert (record.label, record.group_id, record.source, record.split) == ("crack", "object-1", row["source"], "")
    assert record.comment == row["comment"]
    assert dataset.image_path(record).read_bytes() == payload == (root / "example.png").read_bytes()
    sidecar = json.loads(dataset.batch_provenance_path(record).read_bytes())
    assert sidecar["fields"] == row and sidecar["image_id"] == record.image_id
    assert sidecar["manifest_sha256"] == sha256(csv_bytes).hexdigest()
    assert {path.name for path in result.folder.iterdir()} == {
        "summary.json", "imported.csv", "skipped.csv", "errors.csv", "warnings.csv",
    }
    report = json.loads((result.folder / "summary.json").read_bytes())
    assert report["status"] == "completed" and report["by_proposed_split"] == {"test": 1}
    assert report["by_class"] == {"crack": 1} and report["by_source"] == {row["source"]: 1}
    assert dataset.delete_images([record.image_id], confirmed=True) == 1
    assert not dataset.batch_provenance_path(record).exists()


@pytest.mark.parametrize("data", [b"", b"file_name,source\n", b'"file_name\n', b"\x80invalid"])
def test_invalid_or_empty_manifest_has_blocking_error(batch, data):
    importer, root, _, _ = batch
    checked = importer.preview(data, root)
    assert checked.errors and not checked.ready


def test_header_only_duplicate_header_and_ragged_csv(batch):
    importer, root, row, _ = batch
    header = manifest(row).splitlines(keepends=True)[0]
    for data in (header, header + b"not,enough\n", header.replace(b"source_url", b"source")):
        assert importer.preview(data, root).errors


@pytest.mark.parametrize(("field", "value", "expected"), [
    ("file_name", "missing.png", "отсутствует"),
    ("file_name", "example.gif", "JPG"),
    ("class_name", "unclassified", "классы"),
    ("sha256", "0" * 64, "SHA-256 файла"),
    ("sha256", "bad", "шестнадцатеричных"),
    ("pixel_sha256", "0" * 64, "RGB-пикселей"),
    ("group_id", " ", "group_id"),
    ("source", "", "source"),
    ("license", "", "license"),
    ("source_url", "file:///test", "HTTP"),
    ("crop_xyxy", "10,20,18,27", "Границы"),
    ("crop_xyxy", "-1,0,8,7", "формат"),
    ("proposed_split", "random", "выборка"),
    ("file_name", "../example.png", "Небезопасный"),
    ("file_name", "C:example.png", "Небезопасный"),
    ("file_name", "C:/outside.png", "Небезопасный"),
    ("file_name", "example.png:stream.png", "Небезопасный"),
    ("file_name", "NUL.png", "Небезопасный"),
    ("file_name", "//host/share/file.png", "Небезопасный"),
])
def test_invalid_row_blocks_operation(batch, field, value, expected):
    importer, root, row, _ = batch
    data = manifest({**row, field: value})
    checked = importer.preview(data, root)
    assert len(checked.errors) == 1 and expected in checked.errors[0].reason
    with pytest.raises(DatasetError):
        importer.execute(data, root, checked=checked, confirmed=True)
    assert not importer.dataset.root.exists()


def test_damaged_and_mislabeled_images(batch):
    importer, root, row, payload = batch
    (root / "example.png").write_bytes(b"corrupt")
    data = manifest({**row, "sha256": sha256(b"corrupt").hexdigest()})
    assert "Повреждённое" in importer.preview(data, root).errors[0].reason
    (root / "fake.jpg").write_bytes(payload)
    assert "формат" in importer.preview(manifest({**row, "file_name": "fake.jpg"}), root).errors[0].reason


def test_hard_link_is_rejected(batch):
    importer, root, row, payload = batch
    outside = root.parent / "outside.png"
    outside.write_bytes(payload)
    os.link(outside, root / "link.png")
    checked = importer.preview(manifest({**row, "file_name": "link.png"}), root)
    assert "жёстких ссылок" in checked.errors[0].reason


def test_directory_redirect_is_rejected(batch):
    importer, root, row, payload = batch
    outside = root.parent / "outside"
    outside.mkdir()
    (outside / "example.png").write_bytes(payload)
    redirect = root / "redirect"
    if os.name == "nt":
        env = {**os.environ, "BATCH_TEST_LINK": str(redirect), "BATCH_TEST_TARGET": str(outside)}
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "New-Item -ItemType Junction -Path "
             "$env:BATCH_TEST_LINK -Target $env:BATCH_TEST_TARGET"],
            env=env, capture_output=True, check=False,
        )
        assert result.returncode == 0
    else:
        redirect.symlink_to(outside, target_is_directory=True)
    checked = importer.preview(manifest({**row, "file_name": "redirect/example.png"}), root)
    assert "перенаправления" in checked.errors[0].reason


def test_accessible_evidence_checksums_and_external_links(batch):
    importer, root, row, payload = batch
    row.update(input_file="example.png", input_sha256=sha256(payload).hexdigest(),
               input_pixel_sha256=rgb_hash(payload)[0], annotation_file="../mask.json",
               annotation_sha256="0" * 64, crop_xyxy="0,0,9,7")
    checked = importer.preview(manifest(row), root)
    assert len(checked.ready) == 1 and not checked.errors and len(checked.warnings) == 1
    assert "границы" in importer.preview(manifest({**row, "crop_xyxy": "1,0,10,7"}), root).errors[0].reason
    row["input_sha256"] = "0" * 64
    assert "input_file" in importer.preview(manifest(row), root).errors[0].reason


def test_byte_and_pixel_duplicates_and_repeat_import(batch):
    importer, root, row, payload = batch
    (root / "copy.png").write_bytes(payload)
    other = {**row, "file_name": "copy.png"}
    with Image.open(BytesIO(payload)) as image, BytesIO() as stream:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("note", "same pixels")
        image.save(stream, format="PNG", pnginfo=metadata)
        repacked = stream.getvalue()
    (root / "repacked.png").write_bytes(repacked)
    data = manifest(row, other, {**row, "file_name": "repacked.png", "sha256": sha256(repacked).hexdigest()})
    checked = importer.preview(data, root)
    assert len(checked.ready) == 1 and len(checked.skipped) == 2
    assert importer.execute(data, root, checked=checked, confirmed=True).imported == 1
    catalog = importer.dataset.metadata_csv.read_bytes()
    checked = importer.preview(data, root)
    repeated = importer.execute(data, root, checked=checked, confirmed=True)
    assert repeated.imported == 0 and repeated.skipped == 3 and not repeated.errors
    assert importer.dataset.metadata_csv.read_bytes() == catalog


@pytest.mark.parametrize("field,value", [("class_name", "no_crack"), ("group_id", "another")])
def test_conflicting_duplicates_in_manifest_and_catalog(batch, field, value):
    importer, root, row, _ = batch
    alternate = {**row, field: value}
    assert "конфликтующим" in importer.preview(manifest(row, alternate), root).errors[0].reason
    data = manifest(row)
    assert importer.execute(data, root, checked=importer.preview(data, root), confirmed=True).imported == 1
    assert "конфликтующим" in importer.preview(manifest(alternate), root).errors[0].reason


def test_group_roles_conflict_and_legacy_catalog_stays_compatible(batch, dataset, make_image):
    importer, root, row, _ = batch
    different = make_image(color=(1, 2, 3))
    (root / "b.png").write_bytes(different)
    alternate = {**row, "file_name": "b.png", "sha256": sha256(different).hexdigest(),
                 "pixel_sha256": rgb_hash(different)[0], "proposed_split": "train"}
    assert "Одной группе" in importer.preview(manifest(row, alternate), root).errors[0].reason
    assert dataset.import_image("legacy.png", different).status == "added"
    [old] = dataset.read_images()
    data = manifest(row)
    result = importer.execute(data, root, checked=importer.preview(data, root), confirmed=True)
    assert result.imported == 1 and dataset.read_images()[0] == old
    assert not dataset.batch_provenance_path(old).exists()


@pytest.mark.parametrize("what", ["manifest", "source", "catalog"])
def test_stale_preview_prevents_import(batch, dataset, make_image, what):
    importer, root, row, _ = batch
    data = manifest(row)
    checked = importer.preview(data, root)
    if what == "manifest":
        data = manifest({**row, "comment": "изменено"})
    elif what == "source":
        (root / "example.png").write_bytes(make_image())
    else:
        dataset.import_image("other.png", make_image())
    with pytest.raises(DatasetError, match="изменились"):
        importer.execute(data, root, checked=checked, confirmed=True)
    assert len(dataset.read_images()) == (1 if what == "catalog" else 0)
    assert not importer.reports.exists()


def test_metadata_failure_rolls_back_raw_and_sidecars(batch, dataset, monkeypatch):
    importer, root, row, _ = batch
    data = manifest(row)
    checked = importer.preview(data, root)

    def fail(_):
        raise DatasetError("Ошибка записи CSV")

    with monkeypatch.context() as patch:
        patch.setattr(dataset, "_save_records", fail)
        result = importer.execute(data, root, checked=checked, confirmed=True)
    assert not result.imported and result.errors
    assert not dataset.read_images() and not list(dataset.raw_dir.glob("*.png"))
    assert not list((dataset.metadata_csv.parent / "batch_provenance").glob("*.json"))
    assert not importer.recovery_required()
    report = json.loads((result.folder / "summary.json").read_bytes())
    assert report["status"] == "failed" and report["imported"] == 0
    assert importer.execute(data, root, checked=checked, confirmed=True).imported == 1


def test_preview_is_bound_to_destination(batch, tmp_path):
    importer, root, row, _ = batch
    alternate = BatchImporter(Dataset(tmp_path / "other_destination"))
    data = manifest(row)
    with pytest.raises(DatasetError, match="изменились"):
        alternate.execute(data, root, checked=importer.preview(data, root), confirmed=True)
    assert not alternate.dataset.root.exists()


def test_change_during_import_rolls_back_all_rows(batch, dataset, make_image):
    importer, root, row, _ = batch
    next_payload = make_image(color=(240, 240, 230))
    second = root / "second.png"
    second.write_bytes(next_payload)
    data = manifest(row, {**row, "file_name": "second.png", "sha256": sha256(next_payload).hexdigest(),
                          "pixel_sha256": rgb_hash(next_payload)[0]})
    checked = importer.preview(data, root)
    assert len(checked.ready) == 2
    result = importer.execute(data, root, checked=checked, confirmed=True,
                              progress=lambda *_: second.write_bytes(b"changed"))
    assert result.imported == 0 and result.errors and not dataset.read_images()
    assert not list(dataset.raw_dir.glob("*.png"))


@pytest.mark.parametrize("after_commit", [False, True])
def test_recovery_after_interruption(batch, dataset, monkeypatch, after_commit):
    importer, root, row, _ = batch
    data = manifest(row)
    checked = importer.preview(data, root)

    class Interrupted(BaseException):
        pass

    def stop_loading(*_):
        raise Interrupted

    with monkeypatch.context() as patch:
        if after_commit:
            patch.setattr(importer, "_write_report", stop_loading)
        else:
            patch.setattr(dataset, "_save_records", stop_loading)
        with pytest.raises(Interrupted):
            importer.execute(data, root, checked=checked, confirmed=True)
    assert importer.recovery_required() and len(list(dataset.raw_dir.glob("*.png"))) == 1
    with pytest.raises(DatasetError):
        importer.recover()
    result = importer.recover(confirmed=True)
    assert result.imported == len(dataset.read_images()) == int(after_commit)
    assert len(list(dataset.raw_dir.glob("*.png"))) == int(after_commit)
    assert not importer.recovery_required()
    assert (result.folder / "summary.json").is_file()


def test_report_failure_preserves_commit_and_can_be_recovered(batch, dataset, monkeypatch):
    importer, root, row, _ = batch
    data = manifest(row)
    checked = importer.preview(data, root)

    def report_error(*_):
        raise OSError("Не удалось записать отчёт")

    with monkeypatch.context() as patch:
        patch.setattr(importer, "_write_report", report_error)
        result = importer.execute(data, root, checked=checked, confirmed=True)
    assert result.imported == 1 and result.errors and importer.recovery_required()
    [record] = dataset.read_images()
    recovered = importer.recover(confirmed=True)
    assert recovered.folder == result.folder and recovered.imported == 1
    assert dataset.read_images() == [record] and not importer.recovery_required()


def test_saved_split_becomes_stale_without_setting_split(batch, dataset, make_split_catalog):
    importer, root, row, _ = batch
    make_split_catalog()
    splitter = DatasetSplitter(dataset)
    splitter.run()
    before = {record.image_id: record.split for record in dataset.read_images()}
    data = manifest(row)
    assert importer.execute(data, root, checked=importer.preview(data, root), confirmed=True).imported == 1
    assert {record.image_id: record.split for record in dataset.read_images()[:-1]} == before
    assert dataset.read_images()[-1].split == ""
    assert splitter.inspect().status.code == "stale"


def test_streamlit_batch_requires_preview_and_confirmation(batch, dataset, monkeypatch):
    _, root, row, _ = batch
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr("config.WORKSPACE_DIRECTORIES", ())
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=30).run()
    navigate(app, "Набор данных")
    app.file_uploader(key="batch_manifest").set_value([("manifest.csv", manifest(row), "text/csv")])
    app.text_input(key="batch_root").set_value(str(root)).run()
    assert not dataset.read_images()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    click("Проверить манифест")
    assert not dataset.read_images() and len(app.dataframe) == 2
    app.selectbox(key="batch_image_preview").set_value(2).run()
    assert app.image[0].captions == ["example.png"]
    click("Выполнить пакетный импорт")
    assert not dataset.read_images()
    next(box for box in app.checkbox if box.label == "Подтверждаю пакетный импорт").check()
    click("Выполнить пакетный импорт")
    assert len(dataset.read_images()) == 1
    assert any("Добавлено 1" in success.value for success in app.success)
    app.run()
    assert len(dataset.read_images()) == 1
