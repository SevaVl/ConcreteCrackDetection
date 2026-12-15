import csv
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import pytest

import src.dataset as dataset_module
from src.dataset import (
    CSV_FIELDS,
    Dataset,
    DatasetError,
    Provenance,
    filter_images,
    image_counts,
)


def test_single_image_records_bytes_and_size(dataset, make_image):
    content = make_image("JPEG")
    filename = "конструкция crack.JPEG"
    result = dataset.import_image(filename, content)

    assert result.status == "added"
    [record] = dataset.read_images()
    assert record.filename == filename
    assert record.filepath == f"data/raw/{record.image_id}.jpeg"
    assert (record.width, record.height) == (9, 7)
    assert record.hash == sha256(content).hexdigest()
    offset = datetime.fromisoformat(record.date_added).utcoffset()
    assert offset.total_seconds() == 0
    assert record.label == "unclassified"
    assert record.source == record.source_url == record.license == ""
    assert record.group_id == record.split == record.comment == ""
    assert dataset.image_path(record).read_bytes() == content


def test_batch_continues_after_errors(dataset, make_image):
    first = make_image()
    second = make_image(color=(255, 0, 0))
    results = dataset.import_images([
        ("повтор.png", first),
        ("нечитаемое.png", b"broken"),
        ("копия.png", first),
        ("повтор.png", second),
        ("format.gif", make_image("GIF")),
        ("renamed.png", make_image("JPEG")),
        ("truncated.png", first[:-20]),
        ("бетон.jpg", make_image("JPEG")),
    ])

    assert [result.status for result in results] == [
        "added", "rejected", "skipped", "added", "rejected", "rejected",
        "rejected", "added",
    ]
    assert "Повреждённое" in results[1].reason
    assert "SHA-256" in results[2].reason
    assert "только JPG" in results[4].reason
    assert "Фактический формат" in results[5].reason
    records = dataset.read_images()
    assert records[0].filename == records[1].filename == "повтор.png"
    assert len({row.image_id for row in records}) == 3
    assert dataset.image_path(records[0]).read_bytes() == first
    assert dataset.image_path(records[1]).read_bytes() == second
    assert dataset.import_image("different.png", first).status == "skipped"


def test_folder_import_keeps_original_files(dataset, tmp_path, make_image):
    folder = tmp_path / "оригиналы"
    child = folder / "вложенная папка"
    child.mkdir(parents=True)
    jpeg = make_image("JPEG")
    png = make_image(color=(1, 2, 3))
    (folder / "первая.jpg").write_bytes(jpeg)
    (child / "вторая.png").write_bytes(png)
    (child / "заметка.txt").write_text("note", encoding="utf-8")

    results = dataset.import_folder(folder)

    assert [item.status for item in results].count("added") == 2
    assert [item.status for item in results].count("rejected") == 1
    assert {row.filename for row in dataset.read_images()} == {
        "первая.jpg", "вторая.png",
    }
    assert (folder / "первая.jpg").read_bytes() == jpeg
    assert (child / "вторая.png").read_bytes() == png
    assert (child / "заметка.txt").read_text(encoding="utf-8") == "note"
    with pytest.raises(DatasetError, match="Папка для импорта"):
        dataset.import_folder(folder / "missing")


def test_csv_keeps_utf8_provenance_after_reopening(dataset, make_image):
    provenance = Provenance(
        source="Кафедра, лаборатория",
        source_url="https://example.test/photos",
        license="CC BY 4.0", group_id="Колонна 02",
    )
    dataset.import_image("колонна.png", make_image(), provenance=provenance)

    with dataset.metadata_csv.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == CSV_FIELDS
        [raw_record] = reader
    [row] = Dataset(dataset.root).read_images()
    assert row.source == raw_record["source"] == provenance.source
    assert row.source_url == provenance.source_url
    assert row.license == provenance.license
    assert row.group_id == provenance.group_id
    assert row.filename == "колонна.png"
    copy = Dataset(dataset.root).import_image("copy.png", make_image())
    assert copy.status == "skipped"


@pytest.mark.parametrize(
    "contents", [None, "", "\n  \n", ",".join(CSV_FIELDS) + "\n"],
)
def test_missing_or_empty_csv_represents_an_empty_dataset(dataset, contents):
    if contents is not None:
        dataset.metadata_csv.parent.mkdir(parents=True)
        dataset.metadata_csv.write_text(contents, encoding="utf-8")

    assert dataset.read_images() == []
    assert image_counts([]) == {
        "total": 0, "crack": 0, "no_crack": 0, "unclassified": 0,
    }


@pytest.mark.parametrize("invalid_csv", [b"invalid,header\n", b"\x81\x81"])
def test_invalid_csv_is_preserved(dataset, make_image, invalid_csv):
    dataset.metadata_csv.parent.mkdir(parents=True)
    dataset.metadata_csv.write_bytes(invalid_csv)

    with pytest.raises(DatasetError, match="прочитать dataset.csv"):
        dataset.read_images()
    with pytest.raises(DatasetError, match="прочитать dataset.csv"):
        dataset.import_image("photo.png", make_image())

    assert dataset.metadata_csv.read_bytes() == invalid_csv
    assert not dataset.raw_dir.exists()


def test_statistics_and_combined_filters_use_metadata(dataset, make_image):
    archive = Provenance(source="Архив")
    dataset.import_image("СТЕНА.png", make_image(), provenance=archive)
    dataset.import_image("стена.jpg", make_image("JPEG"), provenance=archive)
    dataset.import_image("плита.png", make_image(color=(11, 22, 33)))
    first, second, third = dataset.read_images()
    records = [
        replace(first, label="crack"),
        replace(second, label="no_crack"),
        third,
    ]

    assert image_counts(records) == {
        "total": 3, "crack": 1, "no_crack": 1, "unclassified": 1,
    }
    walls = filter_images(records, query=" СтеНа ", source="Архив")
    assert walls == records[:2]
    cracked = filter_images(walls, query=".png", label="crack", source="Архив")
    assert cracked == records[:1]
    assert filter_images(records, source="") == [third]
    assert filter_images(records, label="no_crack", query=".png") == []


def test_delete_requires_confirmation_and_removes_only_managed_files(
    dataset, tmp_path, make_image,
):
    original = tmp_path / "original.png"
    original.write_bytes(make_image())
    dataset.import_image(original.name, original)
    [row] = dataset.read_images()
    copy = dataset.image_path(row)
    processed = dataset.processed_dir / f"{row.image_id}.png"
    processed.parent.mkdir()
    processed.write_bytes(make_image())

    with pytest.raises(DatasetError, match="Подтвердите"):
        dataset.delete_images([row.image_id])
    assert copy.exists()
    assert processed.exists()
    assert dataset.read_images() == [row]

    assert dataset.delete_images([row.image_id], confirmed=True) == 1
    assert dataset.delete_images([row.image_id], confirmed=True) == 0
    assert dataset.read_images() == []
    assert not copy.exists()
    assert not processed.exists()
    assert original.read_bytes() == make_image()


def test_missing_raw_file_can_be_removed_from_metadata(dataset, make_image):
    dataset.import_image("photo.png", make_image())
    [row] = dataset.read_images()
    dataset.image_path(row).unlink()

    assert dataset.read_images() == [row]
    assert dataset.delete_images([row.image_id], confirmed=True) == 1
    assert dataset.read_images() == []


def test_failed_csv_replacement_keeps_data(dataset, make_image, monkeypatch):
    dataset.import_image("existing.png", make_image())
    first = dataset.read_images()
    old_csv = dataset.metadata_csv.read_bytes()
    existing_files = list(dataset.raw_dir.iterdir())

    def cannot_replace(self, target):
        raise PermissionError("locked CSV")

    monkeypatch.setattr(Path, "replace", cannot_replace)
    results = dataset.import_images([
        ("one.png", make_image(color=(1, 0, 0))),
        ("two.png", make_image(color=(2, 0, 0))),
    ])

    assert [item.status for item in results] == ["rejected", "rejected"]
    assert all("locked CSV" in item.reason for item in results)
    assert dataset.metadata_csv.read_bytes() == old_csv
    assert dataset.read_images() == first
    assert list(dataset.raw_dir.iterdir()) == existing_files
    assert set(dataset.metadata_csv.parent.iterdir()) == {dataset.metadata_csv}


def test_image_write_failure_removes_partial_file_and_batch_continues(
    dataset, make_image, monkeypatch,
):
    original_fsync = os.fsync

    def fail_once(descriptor):
        monkeypatch.setattr(dataset_module.os, "fsync", original_fsync)
        raise OSError("disk full")

    monkeypatch.setattr(dataset_module.os, "fsync", fail_once)
    results = dataset.import_images([
        ("first.png", make_image()),
        ("second.png", make_image(color=(1, 2, 3))),
    ])

    assert [item.status for item in results] == ["rejected", "added"]
    [row] = dataset.read_images()
    assert row.filename == "second.png"
    assert list(dataset.raw_dir.iterdir()) == [dataset.image_path(row)]


def test_failed_delete_restores_files(dataset, make_image, monkeypatch):
    dataset.import_image("photo.png", make_image())
    [row] = dataset.read_images()
    raw_path = dataset.image_path(row)
    processed_path = dataset.processed_dir / f"{row.image_id}.png"
    processed_path.parent.mkdir()
    processed_path.write_bytes(make_image(color=(1, 0, 0)))
    old_csv = dataset.metadata_csv.read_bytes()

    def cannot_replace(self, target):
        raise PermissionError("locked CSV")

    monkeypatch.setattr(Path, "replace", cannot_replace)
    with pytest.raises(DatasetError, match="Удаление не завершено"):
        dataset.delete_images([row.image_id], confirmed=True)

    assert dataset.metadata_csv.read_bytes() == old_csv
    assert list(dataset.raw_dir.iterdir()) == [raw_path]
    assert list(dataset.processed_dir.iterdir()) == [processed_path]
    assert raw_path.read_bytes() == make_image()
    assert processed_path.read_bytes() == make_image(color=(1, 0, 0))


def test_invalid_relative_path_is_rejected_before_delete(dataset, make_image):
    dataset.import_image("photo.png", make_image())
    [row] = dataset.read_images()
    contents = dataset.metadata_csv.read_text(encoding="utf-8")
    dataset.metadata_csv.write_text(
        contents.replace(row.filepath, "../outside.png"), encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="недопустимый путь"):
        dataset.delete_images([row.image_id], confirmed=True)
    assert dataset.image_path(row).is_file()


def test_simultaneous_imports_avoid_duplicates(dataset, make_image):
    second_session = Dataset(dataset.root)
    content = make_image()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(dataset.import_image, "first.png", content)
        second = pool.submit(second_session.import_image, "copy.png", content)

    statuses = {first.result().status, second.result().status}
    assert statuses == {"added", "skipped"}
    assert len(dataset.read_images()) == 1
    assert len(list(dataset.raw_dir.iterdir())) == 1


def test_import_preserves_an_existing_file_at_the_target_path(
    dataset, make_image, monkeypatch,
):
    same_id = UUID(int=1)
    dataset.raw_dir.mkdir(parents=True)
    existing = dataset.raw_dir / f"{same_id.hex}.png"
    original = make_image(color=(2, 3, 4))
    existing.write_bytes(original)
    monkeypatch.setattr(dataset_module, "uuid4", lambda: same_id)

    result = dataset.import_image("photo.png", make_image())

    assert result.status == "rejected"
    assert existing.read_bytes() == original
    assert dataset.read_images() == []
