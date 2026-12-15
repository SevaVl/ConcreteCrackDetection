import csv
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from src.dataset import Dataset, DatasetError, ImageRecord
from src.preprocessing import Preprocessor
from src.split import (
    DatasetSplitter,
    SplitPhoto,
    SplitSettings,
    feasibility,
    split_statistics,
    stratified_group_split,
    validate_splits,
)


def synthetic_photos(group_sizes):
    """Небольшие записи для тестов алгоритма без файлового ввода-вывода."""
    photos = []
    for group, (no_crack, crack) in enumerate(group_sizes):
        for count, label in ((no_crack, "no_crack"), (crack, "crack")):
            for _ in range(count):
                image_id = f"{len(photos):032x}"
                digest = sha256(image_id.encode()).hexdigest()
                record = ImageRecord(
                    image_id, f"{image_id}.png", f"data/raw/{image_id}.png",
                    label, "", "", "", f"group-{group:02}", 10, 10,
                    digest, "", "", "",
                )
                photos.append(SplitPhoto(
                    record, digest, digest, f"data/processed/{image_id}.png",
                ))
    return photos


def test_default_split_matches_targets_for_equal_mixed_groups():
    photos = synthetic_photos([(2, 1)] * 20)
    settings = SplitSettings()
    assignments = stratified_group_split(photos, settings)
    stats = split_statistics(photos, assignments)
    independence = validate_splits(photos, assignments.items())

    assert [row["photos"] for row in stats.values()] == [42, 9, 9]
    assert [row["percent"] for row in stats.values()] == [70, 15, 15]
    assert all(row["class_percent"]["crack"] == pytest.approx(100 / 3)
               for row in stats.values())
    assert independence.valid
    assert not independence.image_ids
    assert not independence.groups
    assert not independence.raw_hashes
    assert not independence.processed_hashes
    assert stratified_group_split(photos[::-1], settings) == assignments


def test_mixed_and_single_class_groups_with_unequal_sizes():
    photos = synthetic_photos([
        (20, 12), (6, 0), (0, 4), (7, 3), (4, 4), (0, 2), (4, 0),
        (4, 2), (2, 2), (3, 0), (2, 1), (0, 3), (0, 2), (1, 1),
    ])
    settings = SplitSettings((65, 20, 15), 312)
    result = stratified_group_split(photos, settings)
    assert result == stratified_group_split(photos, settings)
    assert validate_splits(photos, result.items()).valid
    for split, share in settings.to_dict()["percentages"].items():
        stats = split_statistics(photos, result)[split]
        assert abs(stats["percent"] - share) < 14
        real_crack = sum(p.record.label == "crack" for p in photos)
        expected_crack = 100 * real_crack / len(photos)
        assert abs(stats["class_percent"]["crack"] - expected_crack) < 6


def test_three_partitions_without_mixed_groups():
    groups = [(count, 0) for count in (4, 2, 8)] + [(0, 2)] * 3
    photos = synthetic_photos(groups)
    assigned = stratified_group_split(photos)
    assert validate_splits(photos, assigned.items()).valid


def test_independent_validation_finds_identity_group_and_hash_collisions():
    photos = synthetic_photos([(1, 1)] * 3)
    first, second = photos[:2]
    photos[1] = replace(
        second, raw_hash=first.raw_hash, processed_hash=first.processed_hash,
        processed_path=first.processed_path,
    )
    assignments = [(p.record.image_id, "test") for p in photos]
    assignments.append((first.record.image_id, "train"))
    assignments[1] = (second.record.image_id, "validation")

    result = validate_splits(photos, assignments)

    assert not result.valid
    assert result.image_ids == [first.record.image_id]
    assert result.groups == [first.group]
    assert result.raw_hashes == [first.raw_hash]
    assert result.processed_hashes == [first.processed_hash]
    assert first.processed_path in result.filepaths
    assert "train" in result.missing_classes


@pytest.mark.parametrize(("percentages", "seed"), [
    ((75, 15, 15), 42), ((85, 15, 0), 42), ((100, 5, -5), 42),
    ((70, 15), 42), ((float("nan"), 15, 15), 42), ((70, 15, 15), -1),
])
def test_invalid_parameters_are_rejected(percentages, seed):
    with pytest.raises(DatasetError):
        SplitSettings(percentages, seed).validate()


@pytest.mark.parametrize(("groups", "reason"), [
    ([], "Нет пригодных"),
    ([(1, 1)] * 2, "три разные"),
    ([(1, 0)] * 4, "отсутствует класс crack"),
    ([(3, 8), (1, 4), (3, 0), (3, 0), (3, 0)], "только в 2 группах"),
])
def test_feasibility_reports_the_failed_constraint(groups, reason):
    photos = synthetic_photos(groups)
    assert any(reason in item for item in feasibility(photos))
    with pytest.raises(DatasetError, match=reason):
        stratified_group_split(photos)


def test_empty_dataset_has_no_outputs(dataset):
    engine = DatasetSplitter(dataset)
    assert engine.inspect().status.code == "not_run"
    with pytest.raises(DatasetError, match="Нет пригодных"):
        engine.run()
    assert not engine.state_file.exists()
    assert not engine.reports.exists()
    assert not dataset.metadata_csv.exists()


def test_readiness_exclusions_and_warnings(dataset, make_split_catalog):
    records = make_split_catalog([
        ("", "crack"), ("no-label", "unclassified"), ("stale", "crack"),
        ("missing-png", "crack"), ("missing-raw", "no_crack"),
        ("success", "no_crack"), ("bad\nvalue", "crack"),
    ])
    dataset.processed_path(records[2]).write_bytes(b"changed PNG")
    dataset.processed_path(records[3]).unlink()
    dataset.image_path(records[4]).unlink()
    result = DatasetSplitter(dataset).inspect().readiness

    eligible = [photo.record.image_id for photo in result.eligible]
    assert eligible == [records[5].image_id]
    assert result.counts["total"] == 7
    assert result.counts["without_group"] == 1
    assert result.counts["excluded"] == 6
    expected = [
        "group_id", "не размечена", "копия устарела", "PNG отсутствует",
        "Исходный файл отсутствует", None, "group_id",
    ]
    for record, fragment in zip(records, expected):
        if fragment:
            reasons = [
                i.reason for i in result.issues
                if i.image_id == record.image_id
            ]
            assert any(fragment in reason for reason in reasons)
    warnings = [i.reason for i in result.issues if i.level == "warning"]
    assert any("Право на распространение" in reason for reason in warnings)


@pytest.mark.parametrize("kind", ["raw", "png", "group"])
def test_duplicate_conflict_blocks_save(dataset, make_split_catalog, kind):
    first, second, *_ = make_split_catalog()
    path = dataset.image_path if kind == "raw" else dataset.processed_path
    if kind == "group":
        dataset.update_annotation(
            second.image_id, group_id="other", label=first.label,
        )
    path(second).write_bytes(path(first).read_bytes())
    engine = DatasetSplitter(dataset)
    result = engine.inspect().readiness

    reason = "разные группы" if kind == "group" else "разные классы"
    assert any(
        issue.level == "conflict" and reason in issue.reason
        for issue in result.issues
    )
    with pytest.raises(DatasetError, match="Устраните конфликты"):
        engine.run()
    assert not engine.state_file.exists()
    assert all(not record.split for record in dataset.read_images())


def test_same_class_same_group_copy_is_excluded(dataset, make_split_catalog):
    records = make_split_catalog()
    first, second, *_ = records
    dataset.update_annotation(second.image_id, label=first.label)
    original = dataset.processed_path(first).read_bytes()
    dataset.processed_path(second).write_bytes(original)
    result = DatasetSplitter(dataset).inspect().readiness
    assert not any(issue.level == "conflict" for issue in result.issues)
    reasons = [
        i.reason for i in result.issues if i.image_id == second.image_id
    ]
    assert any("Точный дубликат" in reason for reason in reasons)
    eligible = {photo.record.image_id for photo in result.eligible}
    assert second.image_id not in eligible


def test_split_saves_assignments_and_reports(dataset, make_split_catalog):
    specs = [(f"group-{i}", label) for i in range(6)
             for label in ("no_crack", "crack")]
    records = make_split_catalog([*specs, ("", "unclassified")])
    settings = SplitSettings((60, 20, 20), 123)
    engine = DatasetSplitter(dataset)
    result = engine.run(settings)
    state = result.status.summary
    folder = dataset.root / state["report_folder"]
    reopened = DatasetSplitter(Dataset(dataset.root))

    assert reopened.inspect().status.code == "current"
    assert reopened.inspect().status.settings == settings
    assert reopened.require_current() == result.assignments
    original = [replace(record, split="") for record in dataset.read_images()]
    assert original == records
    assert all(
        record.split == result.assignments.get(record.image_id, "")
        for record in dataset.read_images()
    )
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert report["settings"] == settings.to_dict()
    assert report["independence"]["valid"] is True
    assert report["readiness"]["groups"] == 6
    assert report["created_at"].endswith("+00:00")
    assert len(report["dataset_fingerprint"]) == 64
    path = folder / "assignments.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assigned = {row["image_id"]: row["split"] for row in reader}
    assert assigned == result.assignments
    excluded = (folder / "excluded.csv").read_text(encoding="utf-8")
    assert records[-1].image_id in excluded
    assert "group_id" in excluded and "не размечена" in excluded


def test_order_of_csv_rows_does_not_change_split(dataset, make_split_catalog):
    make_split_catalog()
    engine = DatasetSplitter(dataset)
    first = engine.run()
    dataset._save_records(dataset.read_images()[::-1])

    assert engine.inspect().status.code == "current"
    second = engine.run(replace_existing=True)
    assert second.assignments == first.assignments
    assert (second.status.summary["dataset_fingerprint"]
            == first.status.summary["dataset_fingerprint"])


@pytest.mark.parametrize(("change", "expected"), [
    ("add", "состав"), ("delete", "состав"), ("delete_all", "состав"),
    ("label", "разметка"),
    ("clear_label", "разметка"), ("group", "группы"), ("raw", "исходные"),
    ("png", "PNG"), ("preprocessing", "предварительной обработки"),
    ("seed", "параметры разделения"),
])
def test_split_staleness(
    dataset, make_split_catalog, make_image, change, expected,
):
    first, *_ = make_split_catalog()
    engine = DatasetSplitter(dataset)
    engine.run()
    fingerprints = engine.state_file.read_bytes()
    desired = None
    if change == "add":
        dataset.import_image("new.png", make_image(color=(200, 30, 12)))
    elif change == "delete":
        dataset.delete_images([first.image_id], confirmed=True)
    elif change == "delete_all":
        dataset.delete_images(
            [p.image_id for p in dataset.read_images()], confirmed=True,
        )
    elif change == "label":
        dataset.update_annotation(first.image_id, label="no_crack")
    elif change == "clear_label":
        dataset.update_annotation(first.image_id, label="unclassified")
    elif change == "group":
        dataset.update_annotation(first.image_id, group_id="new-group")
    elif change == "raw":
        dataset.image_path(first).write_bytes(b"raw changed")
    elif change == "png":
        dataset.processed_path(first).write_bytes(b"png changed")
    elif change == "preprocessing":
        Preprocessor(dataset).run(min_side=70)
    else:
        desired = SplitSettings(seed=17)

    state = engine.inspect(desired).status
    assert state.code == "stale"
    assert any(expected in reason for reason in state.reasons)
    assert engine.state_file.read_bytes() == fingerprints
    with pytest.raises(DatasetError, match="актуальное разделение"):
        engine.require_current(desired)


def test_comment_and_source_edits_keep_split(dataset, make_split_catalog):
    first, *_ = make_split_catalog()
    engine = DatasetSplitter(dataset)
    result = engine.run()
    dataset.update_annotation(
        first.image_id, comment="Проверено", source="Архив",
    )
    assert engine.require_current() == result.assignments


def test_manual_assignment_edit_is_invalid(dataset, make_split_catalog):
    make_split_catalog()
    engine = DatasetSplitter(dataset)
    engine.run()
    first, *others = dataset.read_images()
    dataset._save_records([replace(first, split=""), *others])
    inspection = engine.inspect()
    assert inspection.status.code == "invalid"
    assert first.image_id in inspection.status.independence.unassigned_ids


def test_reset_and_replace_require_confirmation(dataset, make_split_catalog):
    make_split_catalog()
    engine = DatasetSplitter(dataset)
    original = engine.run()
    folder = dataset.root / original.status.summary["report_folder"]
    with pytest.raises(DatasetError, match="Подтвердите замену"):
        engine.run()
    with pytest.raises(DatasetError, match="Подтвердите сброс"):
        engine.reset()

    engine.reset(confirmed=True)

    assert engine.inspect().status.code == "not_run"
    assert not engine.state_file.exists()
    assert not any(row.split for row in dataset.read_images())
    assert (folder / "summary.json").exists()


@pytest.mark.parametrize("failure", ["csv", "report", "reset"])
def test_write_failures_preserve_previous_result(
    dataset, make_split_catalog, monkeypatch, failure,
):
    make_split_catalog()
    engine = DatasetSplitter(dataset)
    engine.run()
    saved_csv = dataset.metadata_csv.read_bytes()
    saved_state = engine.state_file.read_bytes()
    reports = sorted(engine.reports.rglob("*"))
    replace_file = Path.replace

    def fail(self, target):
        if failure == "report" and target.name == "summary.json":
            raise OSError("report full")
        if failure != "report" and target == dataset.metadata_csv:
            raise PermissionError("locked dataset.csv")
        return replace_file(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        message = "Не удалось сохранить|Сброс не выполнен"
        with pytest.raises(DatasetError, match=message):
            if failure == "reset":
                engine.reset(confirmed=True)
            else:
                engine.run(SplitSettings(seed=12), replace_existing=True)

    assert dataset.metadata_csv.read_bytes() == saved_csv
    assert engine.state_file.read_bytes() == saved_state
    assert sorted(engine.reports.rglob("*")) == reports
    assert engine.inspect().status.code == "current"
