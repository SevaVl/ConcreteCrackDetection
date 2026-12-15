from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import navigate
import config
from config import PROJECT_ROOT
from src.dataset import Provenance
from src.preprocessing import Preprocessor
from src.split import DatasetSplitter

APP_PATH = str(PROJECT_ROOT / "app.py")
# При первом входе AppTest импортирует модули приложения и проверяет каталог.
# Холодный запуск под нагрузкой уже превысил стандартные 3 секунды.
APP_TEST_TIMEOUT = 15


@pytest.fixture
def app_session(dataset, monkeypatch):
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", (
        dataset.raw_dir, dataset.processed_dir, dataset.metadata_csv.parent,
    ))
    return AppTest.from_file(APP_PATH, default_timeout=APP_TEST_TIMEOUT).run()


def submit(app, label):
    button = next(button for button in app.button if button.label == label)
    return button.click().run()


def test_home_page_shows_project_status(app_session):
    app = app_session

    assert not app.exception
    assert [button.label for button in app.sidebar.button] == [
        "Главная", "Набор данных", "Разметка изображений",
        "Предварительная обработка", "Разделение выборок", "Модель", "Обучение модели", "Оценка модели",
        "Распознавание трещин", "Экспорт датасета", "О программе",
    ]
    assert app.sidebar.button(key="nav_home").disabled
    assert app.title[0].value == "ConcreteCrackDetection"
    assert "бетонных конструкций" in app.markdown[0].value
    assert "Набор данных пока пуст" in app.info[0].value
    assert [metric.value for metric in app.metric] == ["0"] * 9


def test_about_page_lists_project_sources_and_limits(app_session):
    app = navigate(app_session, "О программе")
    assert not app.exception
    assert app.title[0].value == "О программе"
    assert any("Concrete400" in entry.value and "CC BY 4.0" in entry.value for entry in app.markdown)


def test_previous_placeholders_have_no_duplicate_navigation(app_session):
    labels = [button.label for button in app_session.sidebar.button]
    assert len(labels) == len(set(labels))
    assert "Статистика и отчёты" not in labels and "Экспорт данных" not in labels


def test_training_page_blocks_start_without_current_data(app_session):
    app = navigate(app_session, "Обучение модели")
    assert not app.exception
    assert any("актуальное разделение" in item.value for item in app.error)
    assert next(item for item in app.button if item.label == "Запустить обучение").disabled


def test_training_page_confirms_starts_and_stops_once(
    app_session, dataset, make_split_catalog, monkeypatch,
):
    from src.model import ImageNetStatus
    from src.train import TrainingManager, _check_stop

    make_split_catalog()
    DatasetSplitter(dataset).run()
    manager = TrainingManager()
    weight_path = dataset.root / "models" / "pretrained" / "fixture.pth"
    monkeypatch.setattr("ui.training.training_manager", manager)
    monkeypatch.setattr(
        "ui.training.imagenet_status",
        lambda directory: ImageNetStatus(weight_path, weight_path, "https://example.test/", "fixture"),
    )

    def wait_for_stop(catalog, job):
        assert job.stop.wait(10)
        _check_stop(job.stop)

    monkeypatch.setattr("src.train._train", wait_for_stop)
    app = navigate(app_session, "Обучение модели")
    assert next(item for item in app.button if item.label == "Запустить обучение").disabled
    next(item for item in app.checkbox if item.label == "Подтверждаю запуск обучения").check().run()
    app = submit(app, "Запустить обучение")
    try:
        job = manager.active(dataset.root)
        assert job is not None and not app.exception
        app.run()
        assert manager.active(dataset.root) is job
        submit(app, "Безопасно остановить обучение")
        job.thread.join(10)
        app.run()
        record, = manager.history(dataset.root)
        assert record["status"] == "stopped"
        assert not app.exception
        assert "Остановлен пользователем" in app.dataframe[0].value["Статус"].tolist()
    finally:
        manager.shutdown()


def test_dataset_page_import_and_delete_require_confirmation(
    app_session, dataset, make_image,
):
    app = navigate(app_session, "Набор данных")
    assert app.title[0].value == "Набор данных"
    assert app.info[0].value == "Набор данных пока пуст."
    content = make_image()
    uploads = [
        ("стена.png", content, "image/png"),
        ("дубликат.png", content, "image/png"),
        ("повреждённое.jpg", b"broken", "image/jpeg"),
    ]
    app.file_uploader(key="dataset_upload_files").set_value(uploads)
    app.run()
    assert dataset.read_images() == []

    # Браузер отправляет значения формы вместе с нажатием кнопки.
    app.file_uploader(key="dataset_upload_files").set_value(uploads)
    app.text_input(key="dataset_import_source").set_value("Архив")
    app.text_input(key="dataset_import_license").set_value("CC BY 4.0")
    app.text_input(key="dataset_import_group").set_value("Стена 1")

    submit(app, "Подтвердить импорт")
    assert not app.exception
    assert app.success[0].value == "Добавлено 1 · Пропущено 1 · Отклонено 1"
    assert [metric.value for metric in app.metric] == ["1", "0", "0", "1"]
    [record] = dataset.read_images()
    assert (record.source, record.license, record.group_id) == (
        "Архив", "CC BY 4.0", "Стена 1",
    )
    assert app.dataframe[-1].value["filename"].tolist() == ["стена.png"]
    app.run()
    assert app.success[0].value == "Добавлено 1 · Пропущено 1 · Отклонено 1"
    assert dataset.read_images() == [record]

    navigate(app, "Главная")
    home_counts = {metric.label: metric.value for metric in app.metric}
    assert [home_counts[name] for name in ("Всего фотографий", "С трещинами", "Без трещин", "Без разметки")] == ["1", "0", "0", "1"]
    navigate(app, "Набор данных")
    app.multiselect(key="dataset_delete_images").set_value([record.image_id])
    submit(app, "Удалить выбранные")
    assert "подтвердите удаление" in app.warning[0].value
    assert dataset.read_images() == [record]

    app.multiselect(key="dataset_delete_images").set_value([record.image_id])
    app.checkbox(key="dataset_delete_confirm").check()
    submit(app, "Удалить выбранные")
    assert not app.exception
    assert app.success[0].value == "Количество удалённых фото — 1."
    assert [metric.value for metric in app.metric] == ["0", "0", "0", "0"]
    assert dataset.read_images() == []


def test_dataset_page_imports_a_local_folder(
    app_session, dataset, tmp_path, make_image,
):
    folder = tmp_path / "папка с фото"
    folder.mkdir()
    original = folder / "плита.jpg"
    original.write_bytes(make_image("JPEG"))

    app = navigate(app_session, "Набор данных")
    app.radio(key="dataset_import_mode").set_value("Локальная папка").run()
    app.text_input(key="dataset_import_folder").set_value(f'"{folder}"')
    app.text_input(key="dataset_import_url").set_value("https://example.test/")
    submit(app, "Подтвердить импорт")

    assert not app.exception
    assert app.success[0].value == "Добавлено 1 · Пропущено 0 · Отклонено 0"
    [record] = dataset.read_images()
    assert record.source_url == "https://example.test/"
    assert original.read_bytes() == make_image("JPEG")


def test_gallery_paginates_filters_and_handles_missing_files(
    app_session, dataset, make_image,
):
    dataset.import_images(
        (f"wall-{index:02}.png", make_image(color=(index, 1, 2)))
        for index in range(15)
    )
    last = dataset.read_images()[-1]
    dataset.image_path(last).unlink()

    app = navigate(app_session, "Набор данных")
    assert len(app.dataframe[0].value) == 12
    assert len(app.get("image")) == 12
    app.number_input[0].set_value(2).run()
    assert len(app.dataframe[0].value) == 3
    assert "wall-14.png" in app.warning[0].value
    assert not app.exception

    app.text_input(key="dataset_search").set_value("WALL-14").run()
    assert app.dataframe[0].value["filename"].tolist() == ["wall-14.png"]
    app.selectbox(key="dataset_class_filter").select("crack").run()
    assert "фотографии не найдены" in app.info[0].value


def test_corrupt_metadata_displays_an_error_without_fake_counters(
    app_session, dataset,
):
    dataset.metadata_csv.write_text("invalid\n", encoding="utf-8")
    app = app_session.run()
    assert "dataset.csv" in app.error[0].value
    assert not app.metric
    navigate(app, "Набор данных")
    assert "dataset.csv" in app.error[0].value
    assert not app.exception


def open_annotation(app):
    return navigate(app, "Разметка изображений")


def add_photos(dataset, make_image):
    for index in range(3):
        source = "Архив" if index < 2 else "Лаборатория"
        dataset.import_image(
            f"стена-{index}.png", make_image(color=(index, 2, 3)),
            provenance=Provenance(source=source),
        )
    return dataset.read_images()


def annotation_metric_values(app):
    return [metric.value for metric in app.metric]


def test_annotation_page_handles_empty_catalog(app_session):
    app = open_annotation(app_session)

    assert not app.exception
    assert app.title[0].value == "Разметка изображений"
    assert annotation_metric_values(app) == ["0", "0", "0", "0", "0"]
    assert app.get("progress")[0].proto.value == 0
    assert "Набор данных пуст" in app.info[0].value


def test_auto_advance_uses_next_id_in_unclassified_filter(
    app_session, dataset, make_image,
):
    first, second, third = add_photos(dataset, make_image)
    app = open_annotation(app_session)
    app.selectbox[0].select("unclassified")
    submit(app, "Применить фильтры")
    assert app.text[0].value == first.filename

    app.text_area[0].set_value("Трещина в центре")
    submit(app, "Есть трещина")
    assert app.text[0].value == second.filename
    assert dataset.get_image(first.image_id).comment == "Трещина в центре"
    submit(app, "Без трещин")
    assert app.text[0].value == third.filename
    submit(app, "Есть трещина")
    assert not app.exception
    assert "Неразмеченных фотографий" in app.info[0].value
    assert annotation_metric_values(app) == ["3", "3", "0", "2", "1"]
    assert app.get("progress")[0].proto.value == 100

    navigate(app, "Главная")
    counts = {metric.label: metric.value for metric in app.metric}
    assert [counts[key] for key in ("Всего фотографий", "С трещинами", "Без трещин", "Без разметки")] == ["3", "2", "1", "0"]
    navigate(app, "Набор данных")
    assert annotation_metric_values(app) == ["3", "2", "1", "0"]


def test_disabling_auto_advance_keeps_the_selected_id(
    app_session, dataset, make_image,
):
    first, second, _ = add_photos(dataset, make_image)
    app = open_annotation(app_session)
    app.selectbox[0].select("unclassified")
    submit(app, "Применить фильтры")

    app.checkbox[0].uncheck()
    submit(app, "Есть трещина")
    assert app.text[0].value == first.filename
    assert not app.checkbox[0].value
    app.run()
    assert app.text[0].value == first.filename
    submit(app, "Следующая фотография")
    assert app.text[0].value == second.filename
    assert not app.checkbox[0].value


def test_navigation_saves_comments_without_assigning_a_class(
    app_session, dataset, make_image,
):
    first, second, third = add_photos(dataset, make_image)
    app = open_annotation(app_session)
    app.text_area[0].set_value("Первая заметка")
    submit(app, "Следующая фотография")
    assert app.text[0].value == second.filename

    app.text_area[0].set_value("Проверить позже")
    submit(app, "Пропустить")
    assert app.text[0].value == third.filename
    submit(app, "Предыдущая фотография")
    assert app.text[0].value == second.filename
    assert app.text_area[0].value == "Проверить позже"
    submit(app, "Предыдущая фотография")
    assert app.text[0].value == first.filename
    assert app.text_area[0].value == "Первая заметка"
    assert all(row.label == "unclassified" for row in dataset.read_images())


def test_applying_new_filters_saves_draft(app_session, dataset, make_image):
    first, _, third = add_photos(dataset, make_image)
    app = open_annotation(app_session)

    app.text_area[0].set_value("Записано перед сменой фильтров")
    app.text_input[0].set_value("СТЕНА-2")
    app.selectbox[1].select("Лаборатория")
    submit(app, "Применить фильтры")

    assert not app.exception
    assert app.text[0].value == third.filename
    assert dataset.get_image(first.image_id).comment.startswith("Записано")
    assert "Лаборатория" in app.text[2].value


def test_missing_copy_and_deleted_selection(app_session, dataset, make_image):
    first, second, _ = add_photos(dataset, make_image)
    dataset.image_path(first).unlink()
    app = open_annotation(app_session)

    assert "Файл отсутствует" in app.warning[0].value
    classify = next(btn for btn in app.button if btn.label == "Есть трещина")
    assert classify.disabled
    dataset.delete_images([first.image_id], confirmed=True)
    app.run()

    assert not app.exception
    assert "Выбранная фотография удалена" in app.warning[0].value
    assert app.text[0].value == second.filename


def test_failed_annotation_save_keeps_draft_for_retry(
    app_session, dataset, make_image, monkeypatch,
):
    first, second, _ = add_photos(dataset, make_image)
    app = open_annotation(app_session)
    app.text_area[0].set_value("Черновик")

    def cannot_replace(self, target):
        raise PermissionError("locked CSV")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", cannot_replace)
        submit(app, "Следующая фотография")
        assert "Не удалось записать dataset.csv" in app.error[0].value
        assert app.text[0].value == first.filename
        assert app.text_area[0].value == "Черновик"

    submit(app, "Следующая фотография")
    assert not app.exception
    assert app.text[0].value == second.filename
    assert dataset.get_image(first.image_id).comment == "Черновик"


def test_annotation_editor_saves_provenance_and_resets_class(
    app_session, dataset, make_image,
):
    first, second, third = add_photos(dataset, make_image)
    dataset.update_annotation(first.image_id, label="crack")
    dataset.update_annotation(second.image_id, label="no_crack")
    app = open_annotation(app_session)
    app.selectbox[0].select("no_crack")
    submit(app, "Применить фильтры")
    assert app.text[0].value == second.filename

    fields = {widget.label: widget for widget in app.text_input}
    fields["Источник фото"].set_value("Собственное фото")
    fields["Ссылка на источник"].set_value("https://example.test/wall")
    fields["Лицензия"].set_value("CC BY 4.0")
    fields["Группа (group_id)"].set_value("Стена 2")
    app.text_area[0].set_value("Разметку нужно уточнить")
    submit(app, "Сохранить метаданные")
    assert "Собственное фото" in app.text[2].value
    assert app.text_area[0].value == "Разметку нужно уточнить"
    submit(app, "Сбросить разметку")
    assert "фотографии не найдены" in app.info[0].value

    row = dataset.get_image(second.image_id)
    assert (row.label, row.source, row.source_url) == (
        "unclassified", "Собственное фото", "https://example.test/wall",
    )
    assert (row.license, row.group_id, row.comment) == (
        "CC BY 4.0", "Стена 2", "Разметку нужно уточнить",
    )
    assert dataset.get_unclassified_images() == [row, third]


def open_preprocessing(app):
    return navigate(app, "Предварительная обработка")


def test_preprocessing_empty_page(app_session, dataset):
    app = open_preprocessing(app_session)
    engine = Preprocessor(dataset)

    assert not app.exception
    assert app.title[0].value == "Предварительная обработка"
    assert "Набор данных пуст" in app.info[0].value
    operations = [button for button in app.button if button.label in ("Запустить проверку", "Запустить обработку")]
    assert len(operations) == 2 and all(button.disabled for button in operations)
    assert not engine.manifest.exists()


def test_preprocessing_audit_and_preview_do_not_write(
    app_session, dataset, make_image,
):
    add_photos(dataset, make_image)
    engine = Preprocessor(dataset)
    app = open_preprocessing(app_session)
    assert not engine.manifest.exists()

    submit(app, "Запустить проверку")
    assert not app.exception
    assert app.metric[0].value == "3"
    assert "Фото" in app.dataframe[0].value.columns
    issues = app.dataframe[0].value["Проблема"].tolist()
    assert "Фотография не размечена." in issues

    submit(app, "Показать предварительный просмотр")
    assert not app.exception
    assert len(app.get("image")) == 2
    assert any("224 × 224" in caption.value for caption in app.caption)
    assert not engine.manifest.exists()
    assert not engine.reports.exists()
    assert not list(dataset.processed_dir.iterdir())


def test_preprocessing_runs_only_on_click(app_session, dataset, make_image):
    first, second, _ = add_photos(dataset, make_image)
    dataset.update_annotation(first.image_id, label="crack")
    dataset.update_annotation(second.image_id, label="no_crack")
    engine = Preprocessor(dataset)
    app = open_preprocessing(app_session)

    submit(app, "Запустить обработку")
    assert not app.exception
    stats = {metric.label: metric.value for metric in app.metric}
    assert stats["Готовые PNG"] == "2"
    assert stats["Исключено из готовых"] == "1"
    assert stats["Фото с предупреждениями"] == "3"
    assert app.get("progress")[0].proto.value == 100
    assert app.get("vega_lite_chart")
    assert app.dataframe[-1].value["processing_status"].tolist() == [
        "Обработано", "Обработано", "Исключено",
    ]
    assert len(list(engine.reports.rglob("summary.json"))) == 1

    app.run()
    assert len(list(engine.reports.rglob("summary.json"))) == 1
    app.number_input[0].set_value(100).run()
    stats = {metric.label: metric.value for metric in app.metric}
    assert stats["Готовые PNG"] == "0"
    assert "Устарело" in app.dataframe[0].value["processing_status"].tolist()

    submit(app, "Запустить обработку")
    restarted = open_preprocessing(AppTest.from_file(APP_PATH, default_timeout=APP_TEST_TIMEOUT).run())
    assert restarted.number_input[0].value == 100
    restarted_stats = {
        metric.label: metric.value for metric in restarted.metric
    }
    assert restarted_stats["Готовые PNG"] == "2"
    assert len(list(engine.reports.rglob("summary.json"))) == 2


def open_split(app):
    return navigate(app, "Разделение выборок")


def find_button(app, label):
    return next(button for button in app.button if button.label == label)


def test_split_page_empty_and_invalid_settings(app_session, dataset):
    app = open_split(app_session)

    assert app.title[0].value == "Разделение выборок"
    assert not app.exception
    assert "Разделение не выполнено" in [item.value for item in app.info]
    assert find_button(app, "Выполнить разделение").disabled
    values = [widget.value for widget in app.number_input]
    assert values == [70.0, 15.0, 15.0, 42]
    app.number_input(key="split_share_train").set_value(71.0).run()
    assert any("Сумма долей" in item.value for item in app.error)
    assert not DatasetSplitter(dataset).state_file.exists()


def test_split_page_actions_and_filters(
    app_session, dataset, make_split_catalog,
):
    make_split_catalog()
    app = open_split(app_session)
    engine = DatasetSplitter(dataset)
    assert engine.inspect().status.code == "not_run"
    submit(app, "Проверить готовность датасета")
    assert not engine.state_file.exists()

    submit(app, "Выполнить разделение")
    assert not app.exception
    assert "Разделение актуально" in [item.value for item in app.success]
    assert engine.inspect().status.code == "current"
    assert len(app.get("vega_lite_chart")) == 2
    assert find_button(app, "Сбросить разделение").disabled
    assert find_button(app, "Выполнить разделение").disabled
    submit(app, "Проверить выборки")
    assert any("актуальности пройдена" in item.value for item in app.success)

    app.selectbox(key="split_result_subset").select("test").run()
    app.selectbox(key="split_result_class").select("crack").run()
    table = next(d.value for d in app.dataframe if "Класс" in d.value.columns)
    assert set(table["Выборка"]) == {"Test"}
    assert set(table["Класс"]) == {"crack"}
    group = table["Группа"].iloc[0]
    app.selectbox(key="split_result_group").select(group).run()
    table = next(d.value for d in app.dataframe if "Класс" in d.value.columns)
    assert set(table["Группа"]) == {group}

    before = dataset.metadata_csv.read_bytes()
    app.number_input(key="split_seed").set_value(149).run()
    assert "Разделение устарело" in [item.value for item in app.warning]
    assert dataset.metadata_csv.read_bytes() == before
    app.checkbox(key="split_confirm").check().run()
    submit(app, "Выполнить разделение")
    assert not app.exception
    assert engine.inspect().status.settings.seed == 149
    assert find_button(app, "Сбросить разделение").disabled
    assert not app.checkbox(key="split_confirm").value

    app.checkbox(key="split_confirm").check().run()
    submit(app, "Сбросить разделение")
    assert not app.exception
    assert engine.inspect().status.code == "not_run"
    assert len(list(engine.reports.glob("*/summary.json"))) == 2


def open_model(app):
    app.default_timeout = 15
    return navigate(app, "Модель")


def test_model_page_checks_architecture_without_data(app_session, monkeypatch):
    import ui.model as model_page

    original = model_page.check_architecture
    calls = []

    def counted(settings):
        calls.append(settings)
        return original(settings)

    monkeypatch.setattr(model_page, "check_architecture", counted)
    app = open_model(app_session)
    assert app.title[0].value == "Модель"
    assert not app.exception
    assert not calls
    assert find_button(app, "Проверить загрузчики данных").disabled
    assert not find_button(app, "Проверить архитектуру").disabled

    submit(app, "Проверить архитектуру")
    assert not app.exception
    assert len(calls) == 1
    messages = [item.value for item in app.success]
    assert "Диагностика архитектуры пройдена." in messages
    counts = {metric.label: int(metric.value) for metric in app.metric}
    assert counts["Всего параметров"] == (
        counts["Обучаемых параметров"] + counts["Замороженных параметров"]
    )
    output = app.dataframe[0].value.set_index("Проверка")["Результат"]
    assert output["Форма входа"] == "[2, 3, 224, 224]"
    assert output["Форма выхода"] == "[2, 2]"
    app.run()
    assert len(calls) == 1
    assert not app.exception


def test_model_page_cuda_and_config_errors(app_session, monkeypatch):
    import src.model as model_backend

    cuda = model_backend.torch.cuda
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    app = open_model(app_session)
    app.selectbox(key="model_device").select("cuda").run()
    assert find_button(app, "Проверить архитектуру").disabled
    assert any("CUDA недоступна" in item.value for item in app.warning)
    app.selectbox(key="model_device").select("cpu").run()
    app.number_input(key="model_learning_rate").set_value(0.0).run()
    assert find_button(app, "Проверить архитектуру").disabled
    assert any("Learning rate" in item.value for item in app.error)


def test_model_page_checks_loaders_without_reading_test_batch(
    app_session, dataset, make_split_catalog,
):
    first, *_ = make_split_catalog()
    DatasetSplitter(dataset).run()
    app = open_model(app_session)
    assert not find_button(app, "Проверить загрузчики данных").disabled
    submit(app, "Проверить загрузчики данных")
    assert not app.exception
    assert "Техническая проверка загрузчиков пройдена." in [
        item.value for item in app.success
    ]
    rows = app.dataframe[0].value.set_index("Выборка")
    assert rows.at["Test", "Форма первого батча"] == "—"
    assert rows.at["Train", "Форма первого батча"].endswith(", 3, 224, 224]")
    assert rows["Фото"].sum() == 12

    dataset.update_annotation(first.image_id, group_id="changed")
    app.run()
    assert find_button(app, "Проверить загрузчики данных").disabled
    assert not app.dataframe
