import csv
import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageChops

import config
from src.dataset import DatasetError
from src.preprocessing import (
    BACKGROUND,
    PROCESSING_FIELDS,
    Preprocessor,
    prepare_image,
    processing_statistics,
)


def add_picture(dataset, content, filename="photo.png", label="crack"):
    assert dataset.import_image(filename, content).status == "added"
    record = dataset.read_images()[-1]
    return dataset.update_annotation(record.image_id, label=label)


@pytest.mark.parametrize(("size", "bounds"), [
    ((120, 60), (0, 56, 224, 168)),
    ((60, 120), (56, 0, 168, 224)),
    ((90, 90), (0, 0, 224, 224)),
    ((1, 1000), (111, 0, 112, 224)),
])
def test_resize_uses_centered_padding_without_cropping(size, bounds):
    source = Image.new("RGB", size, (255, 0, 0))
    prepared = prepare_image(source)

    assert prepared.mode == "RGB"
    assert prepared.size == (config.IMAGE_SIZE, config.IMAGE_SIZE)
    background = Image.new("RGB", prepared.size, BACKGROUND)
    assert ImageChops.difference(background, prepared).getbbox() == bounds
    assert source.size == size


@pytest.mark.parametrize(("mode", "color", "expected"), [
    ("L", 20, (20, 20, 20)),
    ("1", 0, (0, 0, 0)),
    ("RGBA", (255, 0, 0, 0), BACKGROUND),
    ("RGBA", (255, 0, 0, 128), (192, 64, 64)),
])
def test_prepare_converts_grayscale_and_composites_transparency(
    mode, color, expected,
):
    source = Image.new(mode, (30, 30), color)
    prepared = prepare_image(source)

    assert prepared.mode == "RGB"
    assert prepared.getpixel((112, 112)) == expected
    assert source.mode == mode


def test_exif_orientation_changes_preview_without_writing(dataset):
    source = Image.new("RGB", (80, 40), (255, 0, 0))
    source.paste((0, 0, 255), (40, 0, 80, 40))
    exif = Image.Exif()
    exif[274] = 6
    output = BytesIO()
    source.save(output, format="JPEG", exif=exif)
    content = output.getvalue()
    record = add_picture(dataset, content, "rotated.jpg")
    engine = Preprocessor(dataset)

    original, prepared = engine.preview(record.image_id)

    assert original.size == (80, 40)
    assert prepared.getpixel((0, 0)) == BACKGROUND
    assert prepared.getpixel((112, 10))[0] > 240
    assert prepared.getpixel((112, 210))[2] > 240
    assert dataset.image_path(record).read_bytes() == content
    assert not engine.manifest.exists()
    assert not engine.reports.exists()
    assert not dataset.processed_dir.exists()


def test_batch_writes_png_manifest_and_reports(dataset, make_image):
    content = make_image()
    labeled = add_picture(dataset, content, "стена.png")
    unlabeled = add_picture(
        dataset, make_image(color=(1, 2, 3)), "другое.png", "unclassified",
    )
    engine = Preprocessor(dataset)
    old_csv = dataset.metadata_csv.read_bytes()
    updates = []

    batch = engine.run(
        progress=lambda done, total: updates.append((done, total)),
    )

    assert updates == [(1, 2), (2, 2)]
    assert batch.reused == 0
    assert not batch.report_error
    ready, excluded = batch.results
    assert ready.processing_status == "processed"
    assert (ready.original_width, ready.original_height) == (9, 7)
    assert (ready.processed_width, ready.processed_height) == (224, 224)
    assert excluded.processing_status == "excluded"
    assert "не размечена" in excluded.error_message
    assert not dataset.processed_path(unlabeled).exists()
    processed = dataset.processed_path(labeled)
    assert ready.processed_filepath == f"data/processed/{labeled.image_id}.png"
    assert ready.processed_hash == sha256(processed.read_bytes()).hexdigest()
    assert ready.original_hash == sha256(content).hexdigest()
    with Image.open(processed) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.size == (224, 224)
    assert dataset.image_path(labeled).read_bytes() == content
    assert dataset.metadata_csv.read_bytes() == old_csv

    with engine.manifest.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == PROCESSING_FIELDS
        assert "label" not in reader.fieldnames
        assert len(list(reader)) == 2
    summary_path = batch.report_folder / "summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8"))
    assert report["processing_date"]
    assert report["parameters"]["image_size"] == 224
    assert report["summary"]["total"] == 2
    assert report["summary"]["processed"] == report["summary"]["excluded"] == 1
    assert report["summary"]["warnings"] == 2
    classes = report["summary"]["processed_classes"]
    assert classes == {"no_crack": 0, "crack": 1}
    assert report["summary"]["imbalanced"] is True
    assert any(issue["code"] == "low_resolution" for issue in report["issues"])
    results_path = batch.report_folder / "results.csv"
    with results_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["filename"] == "стена.png"
    assert "не размечена" in rows[1]["error_message"]


def test_quality_separates_errors_and_warnings(dataset, make_image):
    records = [
        add_picture(
            dataset, make_image(color=(index, 11, 12)), f"photo{index}.png",
        )
        for index in range(5)
    ]
    dataset.image_path(records[1]).unlink()
    dataset.image_path(records[2]).write_bytes(b"broken PNG")
    dataset.image_path(records[3]).write_bytes(make_image("GIF"))
    changed = make_image(color=(100, 101, 102))
    dataset.image_path(records[4]).write_bytes(changed)
    engine = Preprocessor(dataset)

    checks = engine.check_quality()
    codes = [{issue.code for issue in check.issues} for check in checks]
    assert checks[0].eligible
    assert codes[0] == {
        "low_resolution", "missing_source", "missing_license", "missing_group",
    }
    assert "missing" in codes[1]
    assert "corrupt" in codes[2]
    assert "unsupported_format" in codes[3]
    assert "hash_mismatch" in codes[4]
    assert "corrupt" not in codes[4]
    assert not engine.manifest.exists()
    assert all(not check.eligible for check in checks[1:])
    assert processing_statistics(records, [], checks)["excluded"] == 4

    batch = engine.run()
    statuses = [row.processing_status for row in batch.results]
    assert statuses == ["processed", "error", "error", "error", "error"]
    assert (checks[0].width, checks[0].height) == (9, 7)


def test_duplicate_preference_keeps_first_eligible_record(dataset, make_image):
    contents = make_image()
    first = add_picture(dataset, contents, "first.png", "unclassified")
    second = add_picture(dataset, make_image(color=(1, 2, 3)), "second.png")
    third = add_picture(dataset, make_image(color=(4, 5, 6)), "third.png")
    for record in (second, third):
        dataset.image_path(record).write_bytes(contents)
    dataset._save_records([
        first,
        replace(second, hash=first.hash),
        replace(third, hash=first.hash),
    ])

    batch = Preprocessor(dataset).run()

    statuses = [row.processing_status for row in batch.results]
    assert statuses == ["excluded", "processed", "excluded"]
    assert "Точный дубликат" in batch.results[2].error_message
    assert set(dataset.processed_dir.glob("*.png")) == {
        dataset.processed_path(second),
    }


def test_reuses_png_and_rebuilds_stale_copy(dataset, make_image, monkeypatch):
    record = add_picture(dataset, make_image())
    engine = Preprocessor(dataset)
    first = engine.run()
    path = dataset.processed_path(record)
    stamp = path.stat().st_mtime_ns

    second = engine.run()
    assert second.reused == 1
    assert second.results == first.results
    assert path.stat().st_mtime_ns == stamp

    assert engine.current_results(min_side=64)[0].processing_status == "stale"
    path.write_bytes(b"modified copy")
    assert engine.current_results()[0].processing_status == "stale"
    monkeypatch.setattr(config, "IMAGE_SIZE", 120)
    regenerated = engine.run()
    assert regenerated.reused == 0
    assert regenerated.results[0].processed_width == 120
    assert list(dataset.processed_dir.glob("*.png")) == [path]


def test_current_results_follow_hash_and_live_classes(dataset, make_image):
    first_content = make_image()
    first = add_picture(dataset, first_content, "first.png")
    second = add_picture(
        dataset, make_image(color=(4, 7, 9)), "second.png", "no_crack",
    )
    engine = Preprocessor(dataset)
    engine.run()
    stats = processing_statistics(
        dataset.read_images(), engine.current_results(),
    )
    assert stats["class_percent"] == {"no_crack": 50.0, "crack": 50.0}
    assert not stats["imbalanced"]

    dataset.update_annotation(first.image_id, label="no_crack")
    stats = processing_statistics(
        dataset.read_images(), engine.current_results(),
    )
    assert stats["class_percent"] == {"no_crack": 100.0, "crack": 0.0}
    assert stats["imbalanced"]

    dataset.image_path(first).write_bytes(make_image(color=(1, 2, 3)))
    assert engine.current_results()[0].processing_status == "stale"
    dataset.image_path(first).write_bytes(first_content)
    dataset.update_annotation(first.image_id, label="unclassified")
    assert engine.current_results()[0].processing_status == "excluded"
    dataset.delete_images([second.image_id], confirmed=True)
    assert not dataset.processed_path(second).exists()
    ids = [row.image_id for row in engine.current_results()]
    assert ids == [first.image_id]


def test_failed_manifest_restores_copies(dataset, make_image, monkeypatch):
    first = add_picture(dataset, make_image(), "first.png")
    engine = Preprocessor(dataset)
    engine.run()
    original_manifest = engine.manifest.read_bytes()
    first_png = dataset.processed_path(first)
    previous = first_png.read_bytes()
    second = add_picture(dataset, make_image(color=(1, 2, 3)), "second.png")
    monkeypatch.setattr(config, "IMAGE_SIZE", 100)
    replace_file = Path.replace

    def fail_manifest(self, target):
        if target == engine.manifest:
            raise PermissionError("locked manifest")
        return replace_file(self, target)

    monkeypatch.setattr(Path, "replace", fail_manifest)
    with pytest.raises(
        DatasetError, match="Не удалось сохранить preprocessing.csv",
    ):
        engine.run()

    assert engine.manifest.read_bytes() == original_manifest
    assert first_png.read_bytes() == previous
    assert not dataset.processed_path(second).exists()
    assert list(dataset.processed_dir.iterdir()) == [first_png]
    assert not list(engine.manifest.parent.glob("*.tmp"))


def test_failed_png_does_not_stop_batch(dataset, make_image, monkeypatch):
    first = add_picture(dataset, make_image(), "first.png")
    second = add_picture(dataset, make_image(color=(1, 2, 3)), "second.png")
    engine = Preprocessor(dataset)
    replace_file = Path.replace

    def fail_first(self, target):
        if target == dataset.processed_path(first):
            raise OSError("disk full")
        return replace_file(self, target)

    monkeypatch.setattr(Path, "replace", fail_first)
    result = engine.run()

    statuses = [row.processing_status for row in result.results]
    assert statuses == ["error", "processed"]
    assert "disk full" in result.results[0].error_message
    assert set(dataset.processed_dir.iterdir()) == {
        dataset.processed_path(second),
    }


def test_report_failure_keeps_results(dataset, make_image, monkeypatch):
    record = add_picture(dataset, make_image())
    engine = Preprocessor(dataset)
    replace_file = Path.replace

    def fail_report(self, target):
        if target.name == "summary.json":
            raise OSError("report destination full")
        return replace_file(self, target)

    monkeypatch.setattr(Path, "replace", fail_report)
    result = engine.run()

    assert result.report_folder is None
    assert "Не удалось записать отчёт" in result.report_error
    assert not list(engine.reports.rglob("*.csv"))
    assert dataset.processed_path(record).exists()
    assert engine.current_results()[0].processing_status == "processed"


def test_empty_catalog_does_not_create_artifacts(dataset):
    engine = Preprocessor(dataset)
    assert engine.check_quality() == engine.current_results() == []
    assert engine.run().results == []
    assert processing_statistics([], [], [])["total"] == 0
    assert not dataset.root.exists()


def test_labeling_excluded_photo_enables_processing(dataset, make_image):
    record = add_picture(dataset, make_image(), label="unclassified")
    engine = Preprocessor(dataset)
    assert engine.run(50).results[0].processing_status == "excluded"

    dataset.update_annotation(record.image_id, label="crack")
    assert engine.current_results()[0].processing_status == "stale"
    ready = engine.run(50).results[0]
    restarted = Preprocessor(dataset)
    assert restarted.saved_min_side() == 50
    assert restarted.current_results() == [ready]
