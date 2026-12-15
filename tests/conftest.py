from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image

from src.dataset import Dataset
from src.preprocessing import Preprocessor
from ui.navigation import PAGES


def navigate(app, title, *, confirm=True):
    page = next(key for key, (label, _, _) in PAGES.items() if label == title)
    button = app.sidebar.button(key=f"nav_{page}")
    if not button.disabled:
        button.click().run()
    if confirm and any(button.key == "nav_leave" for button in app.button):
        app.button(key="nav_leave").click().run()
    return app


@pytest.fixture
def dataset(tmp_path):
    return Dataset(tmp_path / "project")


@pytest.fixture
def make_image():
    def encode(image_format="PNG", color=(0, 0, 0)):
        with Image.new("RGB", (9, 7), color) as image, BytesIO() as stream:
            image.save(stream, format=image_format)
            return stream.getvalue()

    return encode


@pytest.fixture
def make_split_catalog(dataset, make_image):
    def make(groups_and_labels=None):
        if groups_and_labels is None:
            groups_and_labels = [
                (f"group-{index}", label)
                for index in range(6) for label in ("crack", "no_crack")
            ]
        results = dataset.import_images(
            (f"photo-{i:03}.png", make_image(color=(i % 256, i // 256, 42)))
            for i in range(len(groups_and_labels))
        )
        assert all(result.status == "added" for result in results)
        records = [
            replace(record, group_id=group, label=label)
            for record, (group, label) in zip(
                dataset.read_images(), groups_and_labels, strict=True,
            )
        ]
        if records:
            dataset._save_records(records)
            Preprocessor(dataset).run()
        return records

    return make
