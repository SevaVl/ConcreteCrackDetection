"""Страница обучения и просмотра экспериментов."""

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from config import TrainingConfig
from src.dataset import Dataset, DatasetError
from src.model import (
    ImageNetStatus, ModelError, cuda_available, download_imagenet_weights,
    imagenet_status,
)
from src.train import TrainingError, check_readiness, training_manager
from ui.model import MODE_NAMES
from ui.components import STATUS_LABELS, page_header

STATUS_NAMES = {
    "running": "Выполняется", "completed": "Завершён",
    "early_stopped": "Ранняя остановка", "stopped": "Остановлен пользователем",
    "failed": "Ошибка", "interrupted": "Прерван выходом из приложения",
}
PHASE_NAMES = {
    "preparing": "Подготовка", "train": "Train", "validation": "Validation",
    "saving": "Сохранение эпохи",
}
PHASES = {"train": "Train", "validation": "Validation"}
TRAINING_ERRORS = (DatasetError, ModelError, TrainingError, OSError, ValueError)


def _show_weights(root: Path, busy: bool) -> ImageNetStatus:
    directory = root / "models" / "pretrained"
    status = imagenet_status(directory)
    if status.path is None and st.button("Скачать веса ImageNet", disabled=busy):
        try:
            with st.spinner("Загрузка официальных весов MobileNetV3 Small…"):
                status = download_imagenet_weights(directory)
        except ModelError as error:
            st.error(str(error))
    if status.path is None:
        if status.missing:
            st.info(status.error)
        else:
            st.error(status.error)
        st.caption(f"Ожидаемый файл — `{status.expected.relative_to(root).as_posix()}`.")
    else:
        path = status.path.relative_to(root) if status.path.is_relative_to(root) else status.path
        st.success(f"Веса ImageNet проверены — `{path.as_posix()}`.")
        st.caption(f"SHA‑256 — `{status.sha256}`.")
    st.markdown(f"[Официальный файл Torchvision]({status.url})")
    return status


def _training_settings() -> TrainingConfig:
    st.subheader("Настройки обучения")
    first, second, third, fourth = st.columns(4)
    epochs = first.number_input("Эпохи", min_value=1, value=config.DEFAULT_EPOCHS)
    batch_size = second.number_input("Размер батча", min_value=1, value=config.DEFAULT_BATCH_SIZE)
    rate = third.number_input(
        "Learning rate", min_value=0.0, value=config.DEFAULT_LEARNING_RATE,
        format="%.6f", step=0.0001,
    )
    seed = fourth.number_input("Seed", min_value=0, value=config.RANDOM_SEED)
    first, second = st.columns(2)
    device = first.selectbox(
        "Устройство", config.DEVICES if cuda_available() else ("cpu",),
        format_func=str.upper,
    )
    mode = second.selectbox(
        "Режим Transfer Learning", config.TRANSFER_MODES,
        format_func=MODE_NAMES.__getitem__,
    )
    early = st.checkbox("Ранняя остановка", value=config.DEFAULT_EARLY_STOPPING)
    first, second = st.columns(2)
    patience = first.number_input("Patience, эпохи", min_value=1, value=config.DEFAULT_PATIENCE, disabled=not early)
    delta = second.number_input(
        "Min delta", min_value=0.0, value=config.DEFAULT_MIN_DELTA,
        format="%.6f", step=0.0001,
    )
    return TrainingConfig(
        epochs=epochs, batch_size=batch_size, learning_rate=rate, seed=seed,
        device=device, transfer_mode=mode, early_stopping=early, patience=patience,
        min_delta=delta,
    )


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _show_results(summary: dict) -> None:
    status = STATUS_NAMES[summary["status"]]
    if summary["status"] == "failed":
        st.error(f"{status}. {summary['reason']}")
    else:
        st.write(f"Статус — **{status}**. {summary['reason'] or ''}")
    rows = summary["history"]
    if not rows:
        st.info("Завершённых эпох пока нет.")
        return
    best = summary["best"]
    first, second, third = st.columns(3)
    first.metric("Лучшая эпоха", best["epoch"])
    second.metric("Лучший Validation Loss", f"{best['validation_loss']:.6f}")
    third.metric("Длительность", _clock(summary["duration_seconds"]))
    st.caption(f"Веса лучшей модели — `{best['weights']}`.")
    metrics = pd.DataFrame(rows).set_index("epoch")
    metrics.index.name = "Эпоха"
    st.dataframe(metrics)
    for chart, names in (
        ("Loss", ("loss",)), ("Accuracy", ("accuracy",)),
        ("Precision, Recall и F1", ("precision", "recall", "f1")),
    ):
        columns = {
            f"{name}_{metric}": f"{label} {metric}"
            for name, label in PHASES.items() for metric in names
        }
        st.caption(chart)
        st.line_chart(metrics[list(columns)].rename(columns=columns), x_label="Эпоха")


@st.fragment(run_every=1)
def _show_active(root: Path, run_id: str) -> None:
    job = training_manager.active(root)
    if job is None or job.experiment.run_id != run_id:
        st.rerun()
        return
    progress = job.progress
    st.progress(progress.done / progress.total if progress.total else 0.0)
    status = PHASE_NAMES[progress.phase]
    if progress.epoch:
        status += f" · эпоха {progress.epoch}/{job.settings.epochs}"
    if progress.batch:
        status += f" · батч {progress.batch}/{progress.batches}"
    st.write(f"{status} · прошло {_clock(job.elapsed)}")
    if st.button("Безопасно остановить обучение", disabled=job.stop.is_set()):
        training_manager.stop(root, run_id)
    if job.stop.is_set():
        st.info("Запрошена остановка. Сохраняются результаты завершённых эпох.")
    _show_results(job.experiment.summary)


def _show_history(root: Path, active_id: str | None) -> None:
    st.subheader("История экспериментов")
    try:
        results = training_manager.history(root)
    except OSError as error:
        st.error(str(error))
        return
    if not results:
        st.info("Сохранённых экспериментов пока нет.")
        return
    st.dataframe([
        {
            "Эксперимент": run["run_id"],
            "Дата запуска": datetime.fromisoformat(run["started_at"]).astimezone().strftime("%d.%m.%Y %H:%M:%S"),
            "Статус": STATUS_NAMES[run["status"]],
            "Завершённые эпохи": len(run["history"]),
            "Лучший Validation Loss": run["best"]["validation_loss"] if run["best"] else None,
            "Validation Accuracy": run["best"]["metrics"]["validation_accuracy"] if run["best"] else None,
            "Validation F1": run["best"]["metrics"]["validation_f1"] if run["best"] else None,
        }
        for run in results
    ], hide_index=True)
    saved = {run["run_id"]: run for run in results if run["run_id"] != active_id}
    if saved:
        selected = st.selectbox("Просмотреть эксперимент", list(saved))
        report = saved[selected]
        with st.expander("Параметры эксперимента"):
            st.json(report["config"], expanded=False)
        _show_results(report)


def show_training(catalog: Dataset) -> None:
    page_header("Обучение модели", "Для запуска нужны актуальное разделение и доступные веса ImageNet.")
    st.subheader("Готовность к обучению")
    active = training_manager.active(catalog.root)
    ready = False
    try:
        readiness = check_readiness(catalog)
        for column, (role, label) in zip(st.columns(2), PHASES.items()):
            column.metric(f"Изображений в {label}", readiness.counts[role])
        status = readiness.inspection.status.code
        st.write(STATUS_LABELS[status])
        for error in readiness.errors:
            st.error(error)
        for warning in readiness.warnings:
            st.warning(warning)
        ready = not readiness.errors
    except (DatasetError, OSError) as error:
        st.error(str(error))
    st.caption(f"{config.MODEL_ARCHITECTURE} · CPU{', CUDA' if cuda_available() else ''} · 224 × 224")
    weights = _show_weights(catalog.root, active is not None)
    settings = _training_settings()
    try:
        settings.validate()
    except ValueError as error:
        ready = False
        st.error(str(error))

    st.subheader("Управление обучением")
    generation = st.session_state.get("training_confirmation_generation", 0)
    confirmed = st.checkbox("Подтверждаю запуск обучения", key=f"training_confirm_{generation}")
    if st.button(
        "Запустить обучение", type="primary",
        disabled=not (ready and weights.path is not None and confirmed and active is None),
    ):
        try:
            active = training_manager.start(catalog, settings, confirmed=confirmed)
            st.session_state.training_confirmation_generation = generation + 1
            st.rerun()
        except TRAINING_ERRORS as error:
            st.error(str(error))
    if active is not None:
        st.subheader("Результаты обучения")
        _show_active(catalog.root, active.experiment.run_id)
    _show_history(catalog.root, active.experiment.run_id if active is not None else None)
