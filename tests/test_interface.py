import pytest
from streamlit.testing.v1 import AppTest

import config
from conftest import navigate
from src.dataset import Dataset
from src.preprocessing import Preprocessor
from src.split import DatasetSplitter
from src.storage import write_json
from test_evaluation import saved_model
from ui.navigation import PAGES, SECTIONS


@pytest.fixture
def interface_app(dataset, monkeypatch):
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", ())
    return AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20)


def metrics(app):
    return {element.label: element.value for element in app.metric}


def test_grouped_navigation_reads_pages_without_automatic_pipeline(interface_app, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Операция запущена без действия пользователя")

    for path in (
        "src.dataset.Dataset.import_images", "src.preprocessing.Preprocessor.run", "src.split.DatasetSplitter.run",
        "ui.training.training_manager.start", "ui.evaluation.run_evaluation", "ui.prediction.prediction_service.recognize",
    ):
        # Подменяем класс Dataset через импорт исходного объекта: фабрика страницы уже заменена.
        if path == "src.dataset.Dataset.import_images":
            monkeypatch.setattr(Dataset, "import_images", forbidden)
        else:
            monkeypatch.setattr(path, forbidden)
    app = interface_app.run()
    assert [entry.value.strip("*") for entry in app.sidebar.markdown] == [title for title, _ in SECTIONS if title]
    for name in (key for _, group in SECTIONS for key in group if key != "home"):
        title = PAGES[name][0]
        navigate(app, title)
        assert not app.exception and app.title[0].value == title


def test_dashboard_partial_dataset_and_cache_invalidation(interface_app, dataset, make_image, monkeypatch):
    original = DatasetSplitter.inspect
    calls = []

    def measure(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DatasetSplitter, "inspect", measure)
    app = interface_app.run()
    assert metrics(app)["Всего фотографий"] == "0"
    app.run()
    assert len(calls) == 1
    records = dataset.import_images([("a.png", make_image(color=(1, 2, 3))), ("b.png", make_image(color=(4, 5, 6)))])
    assert all(result.status == "added" for result in records)
    first = dataset.read_images()[0]
    dataset.update_annotation(first.image_id, label="crack", source="Лаборатория", group_id="Группа A")
    app.run()
    assert len(calls) == 2
    expected = {
        "Всего фотографий": "2", "Размечено": "1", "Без разметки": "1", "Источников": "1", "Актуальные PNG": "0",
    }
    assert expected.items() <= metrics(app).items()
    assert any("Обученной модели пока нет" in message.value for message in app.info)
    Preprocessor(dataset).run()
    app.run()
    assert len(calls) == 3 and metrics(app)["Актуальные PNG"] == "1"
    dataset.processed_path(first).write_bytes(b"corrupt")
    app.run()
    assert len(calls) == 4 and metrics(app)["Актуальные PNG"] == "0"
    assert metrics(app)["Устаревшие PNG"] == "1"
    app.button(key="home_refresh").click().run()
    assert len(calls) == 5


def test_dashboard_handles_corrupt_data(interface_app, dataset, make_split_catalog):
    make_split_catalog()
    manifest = Preprocessor(dataset).manifest
    manifest.write_text("wrong header\n", encoding="utf-8")
    app = interface_app.run()
    assert not app.exception and metrics(app)["Актуальные PNG"] == "—"
    assert any("preprocessing.csv" in error.value for error in app.error)
    dataset.metadata_csv.write_text("wrong header\n", encoding="utf-8")
    app.run()
    assert not app.exception
    assert metrics(app) == {} and app.error


def test_dashboard_shows_matching_evaluation_and_keeps_prediction_when_split_stale(interface_app, dataset, saved_model):
    checkpoint = saved_model.summary["best"]
    test_metrics = {"images": 6, "accuracy": 0.75, "f1": 0.70, "loss": 0.31}
    evaluation_id = "20261215T000000Z-00000000000000000000000000000001"
    folder = dataset.root / "reports" / "evaluation" / evaluation_id
    write_json(folder / "summary.json", {
        "evaluation_id": evaluation_id, "training_run_id": saved_model.run_id, "status": "completed",
        "config": {"best_epoch": checkpoint["epoch"], "weights_sha256": checkpoint["weights_sha256"],
                   "dataset": saved_model.summary["config"]["dataset"], "split": "test"},
        "metrics": test_metrics, "plots": {},
    })
    app = interface_app.run()
    assert not app.exception and any("Файл метрик" in child.value for child in app.info)
    write_json(folder / "metrics.json", test_metrics)
    app.run()
    shown = next(table.value for table in app.dataframe if "Accuracy" in table.value.columns)
    assert list(shown["Accuracy"]) == ["50.00%", "75.00%"]
    splits = next(table.value for table in app.dataframe if "Доля" in table.value.columns)
    assert list(splits["Фото"]) == [28, 6, 6]
    record = dataset.read_images()[0]
    new_group = "changed_group"
    dataset.update_annotation(record.image_id, group_id=new_group)
    app.run()
    assert any("Разделение устарело" in alert.value for alert in app.warning)
    status = next(table.value for table in app.dataframe if "Состояние" in table.value.columns)
    assert status.set_index("Раздел").at["Распознавание", "Состояние"] == "Готово"
    shown = next(table.value for table in app.dataframe if "Accuracy" in table.value.columns)
    assert len(shown) == 1
    (dataset.root / checkpoint["weights"]).write_bytes(b"corrupt")
    app.run()
    assert any("SHA" in error.value for error in app.error)


def test_annotation_navigation_guards_unsent_form(interface_app, dataset, make_image):
    dataset.import_images([("draft.png", make_image())])
    first = dataset.read_images()[0]
    app = navigate(interface_app.run(), "Разметка изображений")
    app.text_area[0].set_value("Черновик")
    navigate(app, "Главная", confirm=False)
    assert app.title[0].value == "Разметка изображений"
    assert app.button(key="nav_stay") and app.button(key="nav_leave")
    assert dataset.get_image(first.image_id).comment == ""
    app.button(key="nav_stay").click().run()
    assert app.text_area[0].value == "Черновик"
    navigate(app, "Главная")
    navigate(app, "Разметка изображений")
    assert app.text_area[0].value == "Черновик"
    assert dataset.get_image(first.image_id).comment == ""
    next(button for button in app.button if button.label == "Сохранить метаданные").click().run()
    assert dataset.get_image(first.image_id).comment == "Черновик"
    navigate(app, "Главная")
    assert app.title[0].value == config.PROJECT_NAME
