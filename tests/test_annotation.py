from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from src.dataset import (
    Dataset,
    DatasetError,
    annotation_statistics,
    filter_images,
)


@pytest.fixture
def photo(dataset, make_image):
    dataset.import_image("стена.png", make_image())
    return dataset.read_images()[0]


@pytest.mark.parametrize("label", ["crack", "no_crack"])
def test_assign_label(dataset, photo, label):
    updated = dataset.update_annotation(photo.image_id, label=label)

    assert updated == replace(photo, label=label)
    assert dataset.get_image(photo.image_id) == updated
    assert dataset.get_unclassified_images() == []


def test_change_and_reset_label(dataset, photo):
    dataset.update_annotation(
        photo.image_id, label="crack", comment="Проверено",
    )
    changed = dataset.update_annotation(photo.image_id, label="no_crack")
    assert changed.label == "no_crack"
    reset = dataset.update_annotation(photo.image_id, label="unclassified")

    assert reset == replace(photo, comment="Проверено")
    assert dataset.get_unclassified_images() == [reset]


def test_invalid_label_is_rejected_without_saving(dataset, photo):
    previous = dataset.metadata_csv.read_bytes()
    with pytest.raises(DatasetError, match="Недопустимый класс"):
        dataset.update_annotation(
            photo.image_id, label="defect", comment="draft",
        )

    assert dataset.metadata_csv.read_bytes() == previous


def test_comment_and_provenance_survive_reload(dataset, photo):
    updated = dataset.update_annotation(
        photo.image_id,
        label="crack",
        comment="Тонкая линия\nПроверено на исходнике",
        source="Лаборатория",
        source_url="https://example.test/collection",
        license="CC BY 4.0",
        group_id="стена-01",
    )
    reopened = Dataset(dataset.root).get_image(photo.image_id)

    assert reopened == updated
    assert reopened == replace(
        photo,
        label="crack",
        comment="Тонкая линия\nПроверено на исходнике",
        source="Лаборатория",
        source_url="https://example.test/collection",
        license="CC BY 4.0",
        group_id="стена-01",
    )
    edited = dataset.update_annotation(
        photo.image_id, comment="Уточнено", source="",
    )
    assert edited == replace(reopened, comment="Уточнено", source="")


def test_statistics_and_filters_use_latest_labels(dataset, photo, make_image):
    dataset.import_image("photo2.png", make_image(color=(1, 2, 3)))
    dataset.import_image("photo3.png", make_image(color=(4, 5, 6)))
    _, second, third = dataset.read_images()
    first = dataset.update_annotation(photo.image_id, label="crack")
    second = dataset.update_annotation(second.image_id, label="no_crack")

    records = dataset.read_images()
    stats = annotation_statistics(records)
    assert stats["total"] == 3
    assert stats["labeled"] == 2
    assert stats["unclassified"] == 1
    assert stats["crack"] == stats["no_crack"] == 1
    assert stats["percent"] == pytest.approx(200 / 3)
    assert filter_images(records, label="crack") == [first]
    assert filter_images(records, label="no_crack") == [second]
    assert dataset.get_unclassified_images() == [third]


@pytest.mark.parametrize("image_id", [None, "invalid-path", uuid4().hex])
def test_unknown_or_invalid_id(dataset, image_id):
    with pytest.raises(DatasetError, match="идентификатор|отсутствует"):
        dataset.get_image(image_id)
    with pytest.raises(DatasetError, match="идентификатор|отсутствует"):
        dataset.update_annotation(image_id, label="crack")

    assert not dataset.metadata_csv.exists()


def test_missing_photo_cannot_receive_a_class(dataset, photo):
    dataset.image_path(photo).unlink()

    with pytest.raises(DatasetError, match="Файл фотографии отсутствует"):
        dataset.update_annotation(photo.image_id, label="no_crack")

    assert dataset.get_image(photo.image_id) == photo
    updated = dataset.update_annotation(photo.image_id, comment="Фото утеряно")
    assert updated.comment == "Фото утеряно"


def test_empty_catalog_has_zero_progress(dataset):
    assert dataset.get_unclassified_images() == []
    assert annotation_statistics(dataset.read_images()) == {
        "total": 0, "labeled": 0, "crack": 0, "no_crack": 0,
        "unclassified": 0, "percent": 0.0,
    }


def test_csv_write_failure_preserves_records(dataset, photo, monkeypatch):
    previous = dataset.metadata_csv.read_bytes()

    def cannot_replace(self, target):
        raise PermissionError("locked CSV")

    monkeypatch.setattr(Path, "replace", cannot_replace)
    with pytest.raises(DatasetError, match="Не удалось записать dataset.csv"):
        dataset.update_annotation(
            photo.image_id, label="crack", comment="Draft",
        )

    assert dataset.metadata_csv.read_bytes() == previous
    assert dataset.get_image(photo.image_id) == photo
    assert dataset.image_path(photo).exists()
    assert set(dataset.metadata_csv.parent.iterdir()) == {dataset.metadata_csv}
