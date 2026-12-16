"""Страница оценки зафиксированной модели и просмотра прогнозов."""

from datetime import datetime
from pathlib import Path
from math import ceil

import pandas as pd
import streamlit as st

import config
from src.dataset import Dataset, DatasetError
from src.evaluation import (
    CheckpointFilesMissing, EvaluationError, check_compatibility, inspect_checkpoint, inspect_test,
    run_evaluation, saved_runs,
)
from src.evaluation_artifacts import PLOT_TITLES, evaluation_history, read_predictions
from src.evaluation_metrics import CLASSES
from src.model import ModelError, cuda_available
from ui.components import STATUS_LABELS, page_header

STATUS = {
    "running": "Запуск без итогового отчёта", "completed": "Завершена",
    "failed": "Ошибка", "unreadable": "Отчёт недоступен",
}
FILTERS = {
    "all": "Все изображения", "correct": "Правильные предсказания",
    "wrong": "Ошибочные предсказания", "FP": "False Positive", "FN": "False Negative",
    "TP": "True Positive", "TN": "True Negative",
}
METRIC_TITLES = {
    "loss": "Loss", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "specificity": "Specificity", "balanced_accuracy": "Balanced Accuracy",
    "roc_auc": "ROC-AUC", "average_precision": "Average Precision",
}
EVALUATION_ERRORS = (DatasetError, EvaluationError, ModelError, OSError, ValueError)


def filter_predictions(rows, criterion="all", query="", sort="descending"):
    text = query.strip().casefold()
    matching = []
    for row in rows:
        if criterion == "correct" and not row["correct"]:
            continue
        if criterion == "wrong" and row["correct"]:
            continue
        if criterion in ("TP", "TN", "FP", "FN") and row["outcome"] != criterion:
            continue
        if text and not any(text in row[field].casefold() for field in ("image_id", "filename", "source", "group_id")):
            continue
        matching.append(row)
    return sorted(matching, key=lambda row: max(row["p_no_crack"], row["p_crack"]), reverse=sort == "descending")


def _show_photo(catalog, path: str, folder: Path, label: str) -> None:
    try:
        file = catalog.storage_path(catalog.root / path)
        if not file.is_relative_to(folder) or not file.is_file():
            raise OSError
        st.image(str(file), caption=label, width="stretch")
    except (OSError, DatasetError):
        st.warning(f"Файл недоступен · {label}")


@st.fragment
def _gallery(catalog: Dataset, folder: Path, evaluation_id: str) -> None:
    try:
        rows = read_predictions(catalog.storage_path(folder / "predictions.csv"))
    except (OSError, DatasetError, ValueError) as error:
        st.error(f"Не удалось загрузить прогнозы. {error}")
        return
    st.caption("Уверенность — максимальная оценка Softmax двух классов. Она не калибрована как вероятность верного ответа.")
    key = f"gallery_{evaluation_id}"
    col1, col2 = st.columns(2)
    outcome = col1.selectbox("Фильтр прогнозов", list(FILTERS), format_func=FILTERS.__getitem__, key=f"{key}_filter")
    sort_labels = {"descending": "От большей к меньшей", "ascending": "От меньшей к большей"}
    sort = col2.selectbox("Сортировка по уверенности", list(sort_labels), format_func=sort_labels.__getitem__, key=f"{key}_sort")
    query = st.text_input("Поиск по имени, ID, источнику или группе", key=f"{key}_query")
    matching = filter_predictions(rows, outcome, query, sort)
    if not matching:
        st.info("Изображения по заданным условиям отсутствуют.")
        return
    col1, col2 = st.columns(2)
    size = col1.selectbox("Изображений на странице", (1, 4, 8, 16), index=1, key=f"{key}_size")
    pages = ceil(len(matching) / size)
    page_key = f"{key}_page"
    if st.session_state.get(page_key, 1) > pages:
        st.session_state[page_key] = 1
    page = col2.number_input("Страница", min_value=1, max_value=pages, key=page_key)
    first = (page - 1) * size
    st.caption(f"Показаны {first + 1}–{min(first + size, len(matching))} из {len(matching)}")
    for row in matching[first:first + size]:
        st.text(row["filename"])
        st.write(f"Фактический класс **{row['actual']}** · прогноз **{row['predicted']}** · **{row['outcome']}**")
        st.caption(f"no_crack {row['p_no_crack']:.2%} · crack {row['p_crack']:.2%} · {row['source']} · {row['group_id']}")
        left, right = st.columns(2)
        with left:
            _show_photo(catalog, row["raw_path"], catalog.raw_dir, "Оригинал")
        with right:
            _show_photo(catalog, row["processed_path"], catalog.processed_dir, "RGB PNG 224 × 224")


def _formatted(value):
    return "—" if value is None else f"{value:.6f}"


def _result_tables(metrics: dict, validation: dict) -> None:
    st.caption("Precision, Recall и F1 в общей таблице относятся к положительному классу crack.")
    st.dataframe(pd.DataFrame([
        {"Метрика": label, "Validation": _formatted(validation.get(name)), "Test": _formatted(metrics[name])}
        for name, label in METRIC_TITLES.items()
    ]), hide_index=True)
    if metrics["roc_auc"] is None:
        st.info("Для ROC-AUC нужны оба фактических класса.")
    if metrics["average_precision"] is None:
        st.info("Для Average Precision нужны фактические примеры класса crack.")
    st.subheader("Матрица ошибок")
    st.caption("Строки — фактические классы. Столбцы — предсказанные классы.")
    for col, (name, value) in zip(st.columns(4), metrics["counts"].items(), strict=True):
        col.metric(name, value)
    st.dataframe(pd.DataFrame(metrics["matrix"], index=CLASSES, columns=CLASSES))
    st.caption("Нормализация по числу изображений каждого фактического класса")
    fractions = [["—" if value is None else f"{value:.2%}" for value in row] for row in metrics["matrix_normalized"]]
    st.dataframe(pd.DataFrame(fractions, index=CLASSES, columns=CLASSES))
    st.subheader("Метрики по классам")
    classes = metrics["per_class"] | {name: metrics[name] for name in ("macro_avg", "weighted_avg")}
    st.dataframe(pd.DataFrame.from_dict(classes, orient="index"))


def _show_history(catalog: Dataset, current: dict | None) -> None:
    st.subheader("История оценок")
    root = catalog.root / "reports" / "evaluation"
    results = evaluation_history(catalog.root)
    if not results:
        st.info("Оценка на Test ещё не проводилась.")
        return
    st.dataframe([
        {"Оценка": result["evaluation_id"], "Эксперимент": result.get("training_run_id"),
         "Запуск": datetime.fromisoformat(result["started_at"]).astimezone().strftime("%d.%m.%Y %H:%M:%S") if result.get("started_at") else "—",
         "Статус": STATUS.get(result.get("status"), "Неизвестен"),
         "Test Accuracy": result.get("metrics", {}).get("accuracy")}
        for result in results
    ], hide_index=True)
    saved = {result["evaluation_id"]: result for result in results if result.get("status") == "completed"}
    if not saved:
        failed = next((item.get("reason") for item in results if item.get("status") == "failed"), None)
        if failed:
            st.error(failed)
        return
    preferred = st.session_state.get("evaluation_latest")
    ordered = list(saved)
    # Новый результат выбирается до создания виджета, затем действует ручной выбор.
    if preferred in saved:
        st.session_state["evaluation_history_selection"] = preferred
        st.session_state.pop("evaluation_latest", None)
        st.success("Отчёты оценки сохранены.")
    selected = st.selectbox("Просмотреть оценку", ordered, key="evaluation_history_selection")
    report = saved[selected]
    folder = root / selected
    st.caption(f"Отчёты — `{folder.relative_to(catalog.root).as_posix()}`")
    st.caption(f"Эксперимент `{report['training_run_id']}` · эпоха {report['config']['best_epoch']}")
    numbers, charts, gallery = st.tabs(("Метрики и матрица", "Графики", "Галерея прогнозов"))
    with numbers:
        _result_tables(report["metrics"], report["config"]["validation"])
    with charts:
        for name, title in PLOT_TITLES.items():
            if name in report["plots"]:
                try:
                    path = catalog.storage_path(folder / report["plots"][name])
                    if not path.is_file() or not path.is_relative_to(folder / "plots"):
                        raise OSError
                    st.image(str(path), caption=title, width="stretch")
                except (OSError, DatasetError):
                    st.warning(f"График недоступен · {title}")
        st.caption("Average Precision суммирует Precision с весами прироста Recall. Трапецеидальная площадь под PR-кривой здесь не рассчитывается.")
    with gallery:
        trained = report["config"]["dataset"]
        if current and (current["dataset_fingerprint"], current["assignment_fingerprint"]) == (trained["id"], trained["assignment_fingerprint"]):
            _gallery(catalog, folder, selected)
        else:
            st.info("Для галереи требуется рабочий набор и разделение, использованные в этой оценке.")


def show_evaluation(catalog: Dataset) -> None:
    page_header("Оценка модели", "Выберите сохранённую модель, совместимую с текущим разделением.")
    st.subheader("Готовность к оценке")
    selection = None
    try:
        selection = inspect_test(catalog)
        status = selection.inspection.status
        st.write(STATUS_LABELS[status.code])
        for reason in status.reasons:
            st.warning(reason)
        for column, (label, value) in zip(st.columns(4), (
            ("Изображений Test", len(selection.records)), ("crack", selection.counts["crack"]),
            ("no_crack", selection.counts["no_crack"]), ("Групп Test", selection.groups),
        ), strict=True):
            column.metric(label, value)
        if selection.sources:
            st.caption("Источники Test — " + ", ".join(f"{name} ({count})" for name, count in selection.sources.items()))
        if selection.groups == 1:
            st.warning("Test объединён в одну группу. Число независимых физических объектов по этой группировке не определяется.")
    except EVALUATION_ERRORS as error:
        st.error(str(error))
    ready = False
    checkpoint = None
    try:
        runs = saved_runs(catalog)
        if not runs:
            st.info("Сохранённых моделей пока нет.")
        else:
            run_id = st.selectbox("Эксперимент обучения", runs, key="evaluation_model")
            checkpoint = inspect_checkpoint(catalog, run_id)
            st.success(f"Файл и метаданные проверены · лучшая эпоха {checkpoint.best['epoch']}")
            st.caption(f"SHA‑256 — `{checkpoint.best['weights_sha256']}`")
            if selection is not None:
                check_compatibility(catalog, checkpoint, selection)
                ready = True
    except CheckpointFilesMissing as error:
        st.info(str(error))
    except EVALUATION_ERRORS as error:
        st.error(str(error))
    st.subheader("Запуск оценки")
    device = st.selectbox("Устройство оценки", config.DEVICES if cuda_available() else ("cpu",), format_func=str.upper)
    st.caption("Зафиксируйте модель перед оценкой. Результаты Test предназначены для итоговой проверки переноса модели.")
    generation = st.session_state.get("evaluation_confirmation_generation", 0)
    confirmed = st.checkbox("Подтверждаю запуск оценки на Test", key=f"evaluation_confirmed_{generation}")
    if st.button("Запустить оценку", type="primary", disabled=not (ready and confirmed and checkpoint is not None)):
        progress = st.progress(0.0, text="Подготовка оценки")

        def update(done, total):
            progress.progress(done / total, text=f"Оценено {done} из {total}")

        try:
            report = run_evaluation(catalog, checkpoint.run_id, confirmed=confirmed, device=device, progress=update)
            st.session_state.evaluation_latest = report["evaluation_id"]
            st.session_state.evaluation_confirmation_generation = generation + 1
            st.rerun()
        except EVALUATION_ERRORS as error:
            progress.empty()
            st.error(str(error))
    current = selection.inspection.status.summary if selection is not None and selection.inspection.status.code == "current" else None
    _show_history(catalog, current)
