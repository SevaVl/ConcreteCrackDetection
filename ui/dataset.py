"""Страница импорта и просмотра набора фотографий."""

from collections import Counter
from dataclasses import asdict
from math import ceil
from pathlib import Path
from struct import error as StructError

import streamlit as st
from PIL import Image

from src.dataset import (
    IMAGE_FORMATS,
    Dataset,
    DatasetError,
    ImageRecord,
    ImportResult,
    Provenance,
    filter_images,
    image_counts,
)
from ui.batch_import import show_batch_import
from ui.components import LABEL_NAMES, metric_row, page_header
METADATA_COLUMNS = {
    "image_id": "ID",
    "filename": "Имя файла",
    "filepath": "Путь к копии",
    "label": "Класс",
    "source": "Источник",
    "source_url": "Ссылка на источник",
    "license": "Лицензия",
    "group_id": "Группа",
    "width": "Ширина",
    "height": "Высота",
    "hash": "SHA-256",
    "date_added": "Дата добавления (UTC)",
    "split": "Выборка",
    "comment": "Комментарий",
}
IMPORT_STATUSES = {
    "added": "Добавлено",
    "skipped": "Пропущено",
    "rejected": "Отклонено",
}
PAGE_SIZE = 12
GALLERY_COLUMNS = 3


def show_dataset_counts(records: list[ImageRecord]) -> None:
    counts = image_counts(records)
    titles = {"total": "Всего фотографий", **LABEL_NAMES}
    metric_row({title: counts[key] for key, title in titles.items()})


def _show_import(dataset: Dataset) -> None:
    st.subheader("Импорт фотографий")
    mode = st.radio(
        "Способ импорта", ("Файлы", "Локальная папка"), horizontal=True,
        key="dataset_import_mode",
    )
    files = []
    folder = ""
    with st.form("dataset_import", enter_to_submit=False):
        if mode == "Файлы":
            files = st.file_uploader(
                "Фотографии JPG, JPEG или PNG",
                type=[extension[1:] for extension in IMAGE_FORMATS],
                accept_multiple_files=True,
                key="dataset_upload_files",
            )
        else:
            folder = st.text_input(
                "Путь к локальной папке", key="dataset_import_folder",
                help="Импорт включает вложенные папки.",
            ).strip().strip('"').strip()
        source = st.text_input("Источник", key="dataset_import_source")
        source_url = st.text_input(
            "Ссылка на источник", key="dataset_import_url",
        )
        license_name = st.text_input("Лицензия", key="dataset_import_license")
        group_id = st.text_input(
            "Группа изображений", key="dataset_import_group",
        )
        submitted = st.form_submit_button("Подтвердить импорт", type="primary")

    if submitted:
        st.session_state.pop("dataset_import_results", None)
        provenance = Provenance(source, source_url, license_name, group_id)
        try:
            if mode == "Файлы" and files:
                results = dataset.import_images(
                    ((file.name, file.getvalue()) for file in files),
                    provenance=provenance,
                )
                st.session_state.dataset_import_results = results
            elif mode == "Локальная папка" and folder:
                results = dataset.import_folder(
                    Path(folder), provenance=provenance,
                )
                st.session_state.dataset_import_results = results
            else:
                st.warning("Выберите файлы или укажите путь к папке.")
        except (DatasetError, OSError) as error:
            st.error(str(error))

    if "dataset_import_results" in st.session_state:
        _show_import_results(st.session_state.dataset_import_results)


def _show_import_results(results: list[ImportResult]) -> None:
    counts = Counter(result.status for result in results)
    summary = " · ".join(
        f"{name} {counts[status]}" for status, name in IMPORT_STATUSES.items()
    )
    if counts["added"]:
        st.success(summary)
    else:
        st.info(summary)
    problems = [
        {
            "Файл": result.filename,
            "Результат": IMPORT_STATUSES[result.status],
            "Причина": result.reason,
        }
        for result in results if result.reason
    ]
    if problems:
        st.dataframe(problems, hide_index=True)


def _filtered_images(records: list[ImageRecord]) -> list[ImageRecord]:
    search, classes, sources = st.columns(3)
    query = search.text_input("Поиск по имени", key="dataset_search")
    label = classes.selectbox(
        "Класс", [None, *LABEL_NAMES],
        format_func=lambda value: LABEL_NAMES.get(value, "Все классы"),
        key="dataset_class_filter",
    )
    source = sources.selectbox(
        "Источник", [None, *sorted({record.source for record in records})],
        format_func=lambda value: (
            "Все источники" if value is None else value or "Источник не указан"
        ),
        key="dataset_source_filter",
    )
    return filter_images(records, query=query, label=label, source=source)


def show_photo(
    container, dataset: Dataset, record: ImageRecord, size: tuple[int, int],
) -> bool:
    try:
        with Image.open(dataset.image_path(record)) as image:
            image.thumbnail(size)
            preview = image.convert("RGB")
        container.image(preview, caption=record.filename, width="stretch")
        return True
    except FileNotFoundError:
        container.warning(f"Файл отсутствует: {record.filename}")
    except (
        DatasetError, OSError, ValueError, SyntaxError, EOFError,
        StructError, Image.DecompressionBombError,
    ):
        container.warning(f"Не удалось открыть фото {record.filename}")
    return False


def _show_gallery(dataset: Dataset, records: list[ImageRecord]) -> None:
    st.subheader("Галерея")
    page_count = ceil(len(records) / PAGE_SIZE)
    if page_count > 1:
        page = st.number_input(
            "Страница", min_value=1, max_value=page_count, step=1,
        )
    else:
        page = 1
    start = (page - 1) * PAGE_SIZE
    photos = records[start:start + PAGE_SIZE]
    last = start + len(photos)
    st.caption(f"Показаны фото {start + 1}–{last} из {len(records)}")

    columns = st.columns(GALLERY_COLUMNS)
    for index, record in enumerate(photos):
        column = columns[index % GALLERY_COLUMNS]
        show_photo(column, dataset, record, (360, 280))

    st.subheader("Метаданные")
    st.dataframe(
        [asdict(record) for record in photos], hide_index=True,
        column_config=METADATA_COLUMNS,
    )


def _show_delete(dataset: Dataset, records: list[ImageRecord]) -> None:
    st.subheader("Удаление фотографий")
    names = {
        row.image_id: f"{row.filename} ({row.image_id[:8]})" for row in records
    }
    with st.form(
        "dataset_delete", clear_on_submit=True, enter_to_submit=False,
    ):
        selected = st.multiselect(
            "Фотографии для удаления", list(names),
            format_func=names.__getitem__, key="dataset_delete_images",
        )
        confirmed = st.checkbox(
            "Подтверждаю удаление выбранных фотографий из набора данных",
            key="dataset_delete_confirm",
        )
        submitted = st.form_submit_button("Удалить выбранные")

    if submitted:
        if not selected or not confirmed:
            st.warning("Выберите фотографии и подтвердите удаление.")
            return
        try:
            count = dataset.delete_images(selected, confirmed=confirmed)
            message = f"Количество удалённых фото — {count}."
            st.session_state.dataset_delete_notice = (True, message)
        except DatasetError as error:
            st.session_state.dataset_delete_notice = (False, str(error))
        st.rerun()


def show_dataset(dataset: Dataset) -> None:
    page_header("Набор данных", "Импортируйте фотографии и укажите подтверждённый источник и лицензию.")
    statistics = st.container()
    notice = st.session_state.pop("dataset_delete_notice", None)
    if notice is not None:
        succeeded, message = notice
        (st.success if succeeded else st.error)(message)
    _show_import(dataset)
    with st.expander("Пакетный импорт"):
        show_batch_import(dataset)

    try:
        records = dataset.read_images()
    except DatasetError as error:
        statistics.error(str(error))
        return
    with statistics:
        show_dataset_counts(records)
    if not records:
        st.info("Набор данных пока пуст.")
        return

    filtered = _filtered_images(records)
    if not filtered:
        st.info("По выбранным условиям фотографии не найдены.")
        return
    _show_gallery(dataset, filtered)
    _show_delete(dataset, filtered)
