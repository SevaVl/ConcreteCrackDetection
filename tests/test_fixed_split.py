import csv
import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import pytest
from PIL import Image, PngImagePlugin
from streamlit.testing.v1 import AppTest

from conftest import navigate
import config
from src.dataset import DatasetError, Provenance
from src.fixed_split import DEFAULT_ROLES, FixedSettings
from src.preprocessing import Preprocessor
from src.split import DatasetSplitter, split_statistics


def put_origin(dataset, record, **changes):
    path = dataset.batch_provenance_path(record)
    fields = {
        "source": record.source, "class_name": record.label, "group_id": record.group_id,
        "proposed_split": dict(DEFAULT_ROLES).get(record.source, ""),
        "source_image_id": f"frame-{record.filename}", "sha256": record.hash,
        **changes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "image_id": record.image_id,
                               "fields": fields}), encoding="utf-8")


@pytest.fixture
def fixed_catalog(dataset):
    for index, (source, _) in enumerate(DEFAULT_ROLES):
        for offset, label in enumerate(("crack", "no_crack")):
            with Image.new("RGB", (140, 150), (30 * index + offset, 90, 130)) as image, BytesIO() as raw:
                image.save(raw, "PNG")
                result = dataset.import_image(
                    f"{source}-{label}.png", raw.getvalue(),
                    provenance=Provenance(source, "https://example.org", "CC BY 4.0", source),
                )
            assert result.status == "added"
            record = dataset.read_images()[-1]
            record = dataset.update_annotation(record.image_id, label=label)
            put_origin(dataset, record)
    Preprocessor(dataset).run()
    return DatasetSplitter(dataset)


def apply(engine, settings=FixedSettings(), *, replace_existing=False):
    plan = engine.preview_fixed(settings)
    return engine.run(settings, confirmed=True, preview_token=plan.preview_token,
                      replace_existing=replace_existing)


def test_fixed_preview_and_report_without_forcing_ratios(fixed_catalog, dataset):
    engine = fixed_catalog
    before = dataset.metadata_csv.read_bytes()
    preview = engine.preview_fixed()
    assert not preview.readiness.reasons and preview.status.independence.valid
    assert dataset.metadata_csv.read_bytes() == before and not engine.state_file.exists()
    assert not engine.reports.exists()

    result = apply(engine)
    assert engine.require_current() == result.assignments
    assert all(record.split == dict(DEFAULT_ROLES)[record.source] for record in dataset.read_images())
    stats = split_statistics(result.readiness.photos, result.assignments)
    assert all(values["photos"] == 2 and values["groups"] == 1 for values in stats.values())
    assert stats["train"]["percent"] == pytest.approx(100 / 3)
    folder = dataset.root / result.status.summary["report_folder"]
    summary = json.loads((folder / "summary.json").read_bytes())
    assert summary["mode"] == "fixed_sources"
    assert summary["source_checks"]["source_families"]["metu"] == "metu"
    assert summary["source_checks"]["source_frames"] == []
    assert summary["difference_from_target_pp"]["train"] == -36.67
    with (folder / "assignments.csv").open(encoding="utf-8", newline="") as stream:
        assert {row["source"] for row in csv.DictReader(stream)} == dict(DEFAULT_ROLES).keys()
    assert (folder / "excluded.csv").is_file()


def test_unknown_source_excluded_and_supported_when_explicit(fixed_catalog, dataset):
    example = dataset.read_images()[0]
    with Image.new("RGB", (140, 150), (222, 90, 134)) as image, BytesIO() as payload:
        image.save(payload, "PNG")
        dataset.import_image("unknown.png", payload.getvalue(),
                             provenance=Provenance("Другой источник", group_id="other"))
    extra = dataset.read_images()[-1]
    extra = dataset.update_annotation(extra.image_id, label=example.label)
    put_origin(dataset, extra)
    Preprocessor(dataset).run()
    preview = fixed_catalog.preview_fixed()
    assert len(preview.assignments) == 6 and not preview.readiness.reasons
    assert any(issue.image_id == extra.image_id and "источника" in issue.reason
               for issue in preview.readiness.issues)
    result = apply(fixed_catalog)
    assert len(fixed_catalog.require_current_inspection().readiness.eligible) == 6
    assert result.assignments == preview.assignments
    settings = FixedSettings((*DEFAULT_ROLES, (extra.source, "test")))
    assert fixed_catalog.preview_fixed(settings).assignments[extra.image_id] == "test"


@pytest.mark.parametrize("conflict", ["proposed", "source", "group", "frame", "frame_hash", "family"])
def test_conflicts_block_without_changing_csv(fixed_catalog, dataset, conflict):
    first, _, third, *_ = dataset.read_images()
    if conflict == "proposed":
        put_origin(dataset, first, proposed_split="test")
    elif conflict == "source":
        put_origin(dataset, first, source="METU")
    elif conflict == "group":
        changed = dataset.update_annotation(third.image_id, group_id=first.group_id)
        put_origin(dataset, changed)
    elif conflict == "frame":
        put_origin(dataset, first, source_image_id="shared frame")
        put_origin(dataset, third, source_image_id="shared frame")
    elif conflict == "frame_hash":
        put_origin(dataset, first, input_sha256="1" * 64)
        put_origin(dataset, third, input_sha256="1" * 64)
    settings = FixedSettings((*DEFAULT_ROLES, ("METU Segmentation", "test"))) if conflict == "family" else FixedSettings()
    before = dataset.metadata_csv.read_bytes()
    preview = fixed_catalog.preview_fixed(settings)
    assert preview.readiness.reasons
    assert any(issue.level == "conflict" for issue in preview.readiness.issues)
    with pytest.raises(DatasetError):
        fixed_catalog.run(settings, confirmed=True, preview_token=preview.preview_token)
    assert dataset.metadata_csv.read_bytes() == before and not fixed_catalog.state_file.exists()


@pytest.mark.parametrize("reencoded", [False, True])
def test_cross_split_exact_duplicates_are_detected_before_deduplication(fixed_catalog, dataset, reencoded):
    photos = dataset.read_images()
    first, third = photos[0], photos[2]
    original = dataset.image_path(first).read_bytes()
    if reencoded:
        with Image.open(BytesIO(original)) as image, BytesIO() as stream:
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("note", "same RGB")
            image.save(stream, "PNG", pnginfo=metadata)
            original = stream.getvalue()
    dataset.image_path(third).write_bytes(original)
    photos[2] = replace(third, hash=sha256(original).hexdigest(), group_id=first.group_id)
    dataset._save_records(photos)
    put_origin(dataset, photos[2])
    Preprocessor(dataset).run()
    preview = fixed_catalog.preview_fixed()
    assert preview.readiness.reasons
    checks = preview.status.source_checks
    assert checks["rgb_hashes"]
    assert bool(checks["processed_hashes"]) == reencoded
    assert bool(checks["raw_hashes"]) == (not reencoded)


def test_visual_audit_links_are_transitive_and_audit_changes_make_split_stale(fixed_catalog, dataset):
    engine = fixed_catalog
    result = apply(engine)
    first, _, third, *_ = dataset.read_images()
    audit = {"version": 1, "reviewed_sha256": [first.hash, third.hash],
             "confirmed_pairs": [[first.hash, "a" * 64], ["a" * 64, third.hash]]}
    path = dataset.metadata_csv.parent / "split_visual_audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    preview = engine.preview_fixed()
    assert preview.status.source_checks["visual_links"] and preview.readiness.reasons
    assert preview.status.source_checks["audit"]["reviewed"] == 2
    assert engine.inspect().status.code == "stale"
    assert {record.image_id: record.split for record in dataset.read_images()} == result.assignments


@pytest.mark.parametrize("change", ["source", "family", "role", "origin", "class", "group", "settings", "png"])
def test_fixed_staleness(fixed_catalog, dataset, change):
    engine = fixed_catalog
    apply(engine)
    first = dataset.read_images()[0]
    desired = None
    if change == "source":
        dataset.update_annotation(first.image_id, source="Another")
    elif change == "family":
        put_origin(dataset, first, source_family="other")
    elif change == "role":
        put_origin(dataset, first, proposed_split="test")
    elif change == "origin":
        put_origin(dataset, first, grouping_evidence="New evidence")
    elif change == "class":
        dataset.update_annotation(first.image_id, label="no_crack")
    elif change == "group":
        dataset.update_annotation(first.image_id, group_id="new")
    elif change == "settings":
        desired = FixedSettings((("CiF", "test"), *DEFAULT_ROLES[1:]))
    else:
        dataset.processed_path(first).write_bytes(b"not current")
    assert engine.inspect(desired).status.code == "stale"
    with pytest.raises(DatasetError):
        engine.require_current(desired)


def test_missing_class_and_unprocessed_photo_are_shown(fixed_catalog, dataset):
    first = dataset.read_images()[0]
    dataset.processed_path(first).unlink()
    preview = fixed_catalog.preview_fixed()
    assert preview.status.independence.missing_classes == {"train": ["crack"]}
    assert any(issue.image_id == first.image_id and "PNG" in issue.reason
               for issue in preview.readiness.issues)


def test_cancel_recompute_confirm_repeat_and_reset(fixed_catalog, dataset):
    engine = fixed_catalog
    preview = engine.preview_fixed()
    before = dataset.metadata_csv.read_bytes()
    with pytest.raises(DatasetError, match="подтвердите"):
        engine.run(FixedSettings(), preview_token=preview.preview_token)
    assert dataset.metadata_csv.read_bytes() == before
    first = dataset.read_images()[0]
    put_origin(dataset, first, grouping_evidence="changed after preview")
    with pytest.raises(DatasetError, match="Повторите расчёт"):
        engine.run(FixedSettings(), confirmed=True, preview_token=preview.preview_token)
    first = apply(engine)
    with pytest.raises(DatasetError, match="замену"):
        apply(engine)
    repeated = apply(engine, replace_existing=True)
    assert first.assignments == repeated.assignments
    with pytest.raises(DatasetError, match="сброс"):
        engine.reset()
    engine.reset(confirmed=True)
    assert all(not row.split for row in dataset.read_images())
    assert engine.inspect().status.code == "not_run"
    assert len(list(engine.reports.glob("*/summary.json"))) == 2


def test_group_mode_accepts_legacy_state_and_uses_same_dataloader(fixed_catalog, dataset):
    from src.data_loader import create_dataloaders, create_datasets

    engine = fixed_catalog
    apply(engine)
    for loader in create_dataloaders(create_datasets(dataset)).values():
        assert len(next(iter(loader))[0]) == 2
    auto = engine.run(replace_existing=True)
    state = json.loads(engine.state_file.read_bytes())
    state["version"] = 1
    state.pop("mode")
    state.pop("settings_fingerprint")
    engine.state_file.write_text(json.dumps(state), encoding="utf-8")
    assert engine.require_current() == auto.assignments


def test_fixed_ui_preview_requires_confirmation(fixed_catalog, dataset, monkeypatch):
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", ())
    page = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=25).run()
    navigate(page, "Разделение выборок")
    page.radio(key="split_mode").set_value("fixed_sources").run()

    def button(label):
        return next(element for element in page.button if element.label == label)

    button("Рассчитать фиксированное разделение").click().run()
    assert not page.exception and not fixed_catalog.state_file.exists()
    assert button("Применить фиксированное разделение").disabled
    assert any("33.33%" in item.value for item in page.warning)
    next(box for box in page.checkbox if "показанные" in box.label).check().run()
    button("Применить фиксированное разделение").click().run()
    assert not page.exception and fixed_catalog.inspect().status.code == "current"
