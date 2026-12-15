"""Главная страница проекта."""

import streamlit as st

from config import MODEL_ARCHITECTURE, PROJECT_NAME
from src.dataset import Dataset
from ui.components import LABEL_NAMES, SPLIT_LABELS, STATUS_LABELS, metric_row, page_header
from ui.navigation import request_page
from ui.overview import data_overview, model_overview


def _action(title: str, target: str, *, primary=False) -> None:
    st.button(title, key=f"home_{target}", on_click=request_page, args=(target,),
              type="primary" if primary else "secondary")


def _show_data(data) -> None:
    st.subheader("Датасет")
    if data.error:
        st.error(data.error)
    if data.annotations is None:
        _action("Открыть набор данных", "dataset")
        return
    counts = data.annotations
    if counts["total"] == 0:
        st.info("Набор данных пока пуст. Начните с импорта фотографий и сведений об источнике.")
    elif not data.originals_ready and not data.error:
        st.warning("Часть исходных файлов недоступна или отличается от метаданных. Проверьте набор данных.")
    metric_row({"Всего фотографий": counts["total"], "Размечено": counts["labeled"],
                LABEL_NAMES["unclassified"]: counts["unclassified"]})
    metric_row({LABEL_NAMES["crack"]: counts["crack"], LABEL_NAMES["no_crack"]: counts["no_crack"],
                "Источников": data.sources})
    processed = data.processing or {}
    metric_row({"Актуальные PNG": processed.get("processed"), "Ошибки обработки": processed.get("error"),
                "Устаревшие PNG": processed.get("stale")})
    left, middle, right = st.columns(3)
    with left:
        _action("Открыть набор данных", "dataset", primary=not counts["total"])
    with middle:
        _action("Открыть редактор разметки", "annotation")
    with right:
        _action("Открыть обработку", "preprocessing")


def _show_split(data) -> None:
    st.subheader("Разделение выборок")
    if data.status is None:
        st.info("Готовность разделения недоступна до проверки метаданных.")
    else:
        status = STATUS_LABELS[data.status]
        if data.status == "current":
            st.success(status)
        elif data.status == "not_run":
            st.info(status)
        else:
            st.warning(status)
        if data.reasons and data.status != "current":
            with st.expander("Условия для актуального разделения"):
                for reason in data.reasons:
                    st.write(reason)
        if data.splits and any(row["photos"] for row in data.splits.values()):
            st.dataframe([
                {"Выборка": SPLIT_LABELS[role], "Фото": row["photos"], "Доля": f"{row['percent']:.2f} %",
                 LABEL_NAMES["crack"]: row["classes"]["crack"], LABEL_NAMES["no_crack"]: row["classes"]["no_crack"]}
                for role, row in data.splits.items()
            ], hide_index=True)
    _action("Открыть разделение", "split")


def _show_model(model) -> None:
    st.subheader("Модель и оценка")
    st.write(MODEL_ARCHITECTURE)
    checkpoint = model.checkpoint
    if model.error:
        st.error(model.error)
    elif checkpoint is None:
        st.info(model.note)
    else:
        st.success(f"Контрольная точка проверена · эпоха {checkpoint.best['epoch']}")
        st.caption(f"Эксперимент {checkpoint.run_id}")
        metrics = [("Validation · лучшая эпоха", checkpoint.validation)]
        if model.test is not None:
            metrics.append(("Test · сохранённая оценка", model.test))
        st.dataframe([
            {"Выборка": title, "Loss": f"{row['loss']:.6f}", "Accuracy": f"{row['accuracy']:.2%}",
             "F1": f"{row['f1']:.6f}"}
            for title, row in metrics
        ], hide_index=True)
        if model.test is not None:
            st.caption(f"Отчёт оценки {model.evaluation_id}")
        elif model.note:
            st.info(model.note)
    left, middle, right = st.columns(3)
    with left:
        _action("Открыть модель", "model")
    with middle:
        _action("Открыть обучение", "training")
    with right:
        _action("Открыть оценку", "evaluation")


def _show_readiness(data, model) -> None:
    st.subheader("Готовность системы")
    counts = data.annotations or {}
    processed = data.processing or {}
    labeled = counts.get("labeled", 0)
    checkpoint = model.checkpoint is not None
    states = (
        ("Датасет", data.originals_ready, "Загрузите или проверьте исходные фотографии"),
        ("Разметка", labeled and not counts.get("unclassified") and counts.get("crack") and counts.get("no_crack"),
         "Завершите разметку и проверьте наличие обоих классов"),
        ("Предварительная обработка", labeled and processed.get("processed") == labeled,
         "Подготовьте PNG для размеченных кадров"),
        ("Разделение", data.status == "current", "Рассчитайте и подтвердите актуальное разделение"),
        ("Обученная модель", checkpoint, "Проверьте или сохраните обученную модель"),
        ("Оценка", model.test is not None, "Откройте оценку выбранной модели"),
        ("Распознавание", checkpoint, "Выберите совместимую контрольную точку"),
    )
    st.dataframe([
        {"Раздел": title, "Состояние": "Готово" if ready else "Требует действий", "Действие": "—" if ready else action}
        for title, ready, action in states
    ], hide_index=True)
    _action("Распознать новые фотографии", "prediction", primary=checkpoint)


def show_home(dataset: Dataset) -> None:
    page_header(PROJECT_NAME)
    st.write("Локальная подготовка фотографий бетонных конструкций, обучение и проверка модели распознавания трещин.")
    if st.button("Обновить сводку", key="home_refresh"):
        st.session_state.pop("interface_overview", None)
    with st.spinner("Проверка рабочего набора и отчётов…"):
        data = data_overview(dataset)
        model = model_overview(dataset, data)
    _show_data(data)
    st.divider()
    _show_split(data)
    st.divider()
    _show_model(model)
    st.divider()
    _show_readiness(data, model)
