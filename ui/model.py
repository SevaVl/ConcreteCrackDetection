"""Страница архитектуры и технических проверок модели."""

from collections import Counter

import streamlit as st

import config
from config import TrainingConfig
from src.data_loader import (
    check_dataloaders,
    create_dataloaders,
    create_datasets,
)
from src.dataset import Dataset, DatasetError
from src.model import (
    ArchitectureCheck,
    ModelError,
    check_architecture,
    cuda_available,
    local_imagenet_weights,
    resolve_device,
)
from src.split import DatasetSplitter
from ui.components import SPLIT_LABELS, STATUS_LABELS, page_header

MODE_NAMES = {
    config.FROZEN_FEATURES: "Замороженные признаки",
    config.FINE_TUNING: "Полное размораживание",
}


def _training_settings() -> TrainingConfig:
    st.subheader("Настройки диагностики")
    st.caption("Параметры эксперимента задаются на странице «Обучение модели».")
    first, second, third, fourth = st.columns(4)
    batch_size = first.number_input(
        "Размер батча", min_value=1, value=config.DEFAULT_BATCH_SIZE,
        key="model_batch_size",
    )
    learning_rate = second.number_input(
        "Learning rate", min_value=0.0, value=config.DEFAULT_LEARNING_RATE,
        step=0.0001, format="%.6f", key="model_learning_rate",
    )
    epochs = third.number_input(
        "Эпохи", min_value=1, value=config.DEFAULT_EPOCHS, key="model_epochs",
    )
    seed = fourth.number_input(
        "Random seed", min_value=0, value=config.RANDOM_SEED, key="model_seed",
    )
    mode_column, device_column = st.columns(2)
    mode = mode_column.selectbox(
        "Режим Transfer Learning", config.TRANSFER_MODES,
        format_func=MODE_NAMES.__getitem__, key="model_transfer_mode",
    )
    device = device_column.selectbox(
        "Устройство", config.DEVICES, format_func=str.upper,
        key="model_device",
    )
    augment = st.checkbox(
        "Аугментация только для Train", value=config.DEFAULT_AUGMENTATION,
        key="model_augment",
    )
    return TrainingConfig(
        batch_size=batch_size, learning_rate=learning_rate, epochs=epochs,
        seed=seed, device=device, transfer_mode=mode, augment=augment,
    )


def _show_info(settings: TrainingConfig) -> None:
    st.subheader("Информация о модели")
    size = config.IMAGE_SIZE
    st.write(
        f"**{config.MODEL_ARCHITECTURE}** · {config.NUM_CLASSES} класса · "
        f"RGB {size} × {size} · {settings.device.upper()}"
    )
    st.write("Бинарная классификация фотографии бетона по наличию трещины.")
    st.caption("Соответствие классов — no_crack = 0, crack = 1.")
    mode = MODE_NAMES[settings.transfer_mode]
    st.caption(f"Режим Transfer Learning — {mode}.")
    st.caption(f"CUDA {'доступна' if cuda_available() else 'недоступна'}.")
    weights = local_imagenet_weights()
    if weights.found is None:
        relative = weights.expected.relative_to(config.PROJECT_ROOT).as_posix()
        st.info(f"Локальные веса ImageNet отсутствуют. Файл — `{relative}`.")
    else:
        st.info(f"Найден локальный файл ImageNet — `{weights.found.name}`.")


def _show_check(result: ArchitectureCheck) -> None:
    info = result.info
    for column, (title, value) in zip(st.columns(3), (
        ("Всего параметров", info.parameters),
        ("Обучаемых параметров", info.trainable),
        ("Замороженных параметров", info.frozen),
    )):
        column.metric(title, value)
    input_shape = str(list(result.input_shape))
    output_shape = str(list(result.output_shape))
    st.dataframe([
        {"Проверка": "Форма входа", "Результат": input_shape},
        {"Проверка": "Форма выхода", "Результат": output_shape},
        {"Проверка": "Выходных классов", "Результат": str(info.classes)},
        *(
            {"Проверка": label, "Результат": "Да" if value else "Нет"}
            for label, value in (
                ("Формы тензоров корректны", result.shapes_valid),
                ("Логиты конечны", result.finite_logits),
                ("Вероятности конечны", result.finite_probabilities),
                ("Суммы вероятностей близки к 1", result.probabilities_valid),
                ("Соответствие классов корректно", result.classes_valid),
                ("Группы параметров корректны", result.parameters_valid),
            )
        ),
    ], hide_index=True)
    st.caption(f"Устройство диагностики — {info.device.upper()}.")
    if result.passed:
        st.success("Диагностика архитектуры пройдена.")
    else:
        st.error("Диагностика архитектуры выявила ошибки.")


def _show_data(
    catalog: Dataset, settings: TrainingConfig, valid_settings: bool,
) -> None:
    st.subheader("Готовность данных")
    try:
        inspection = DatasetSplitter(catalog).inspect()
    except DatasetError as error:
        st.error(str(error))
        return
    counts = Counter(inspection.assignments.values())
    for column, name in zip(st.columns(3), config.SPLIT_NAMES):
        column.metric(f"Изображений в {SPLIT_LABELS[name]}", counts[name])
    status = inspection.status
    st.write(STATUS_LABELS[status.code])
    ready = status.code == "current"
    if ready:
        st.success("Актуальные выборки готовы к созданию DataLoader.")
    else:
        reasons = status.reasons or inspection.readiness.reasons
        st.info("Для загрузчиков нужно актуальное разделение выборок.")
        for reason in reasons:
            st.write(reason)
    st.caption("Для Test здесь проверяются размер и число батчей.")
    record = status.summary or {}
    key = (
        settings, record.get("dataset_fingerprint"),
        record.get("assignment_fingerprint"),
    )
    if st.button(
        "Проверить загрузчики данных", disabled=not (ready and valid_settings),
    ):
        st.session_state.pop("model_loader_result", None)
        try:
            sets = create_datasets(catalog, settings)
            loaders = create_dataloaders(sets, settings)
            checks = check_dataloaders(loaders)
            st.session_state.model_loader_result = (key, checks)
        except (DatasetError, ValueError, RuntimeError) as error:
            st.error(str(error))
    stored = st.session_state.get("model_loader_result")
    if ready and valid_settings and stored is not None and stored[0] == key:
        st.success("Техническая проверка загрузчиков пройдена.")
        st.dataframe([
            {
                "Выборка": SPLIT_LABELS[name], "Фото": check.images,
                "Батчи": check.batches,
                "Форма первого батча": str(list(check.batch_shape))
                if check.batch_shape is not None else "—",
            }
            for name, check in stored[1].items()
        ], hide_index=True)


def show_model(catalog: Dataset) -> None:
    page_header("Модель", "Проверьте архитектуру и загрузчики перед обучением.")
    settings = _training_settings()
    _show_info(settings)
    valid_settings = True
    device_available = True
    try:
        settings.validate()
    except ValueError as error:
        valid_settings = False
        st.error(str(error))
    try:
        resolve_device(settings.device)
    except ModelError as error:
        device_available = False
        st.warning(str(error))

    st.subheader("Диагностика архитектуры")
    st.caption("Автономный проход со случайными весами и тестовыми тензорами.")
    key = (settings.seed, settings.device, settings.transfer_mode)
    if st.button(
        "Проверить архитектуру", type="primary",
        disabled=not valid_settings or not device_available,
    ):
        st.session_state.pop("model_architecture_result", None)
        try:
            with st.spinner("Проверка модели…"):
                result = check_architecture(settings)
            st.session_state.model_architecture_result = (key, result)
        except (ModelError, RuntimeError, ValueError) as error:
            st.error(str(error))
    stored = st.session_state.get("model_architecture_result")
    if stored is not None and stored[0] == key:
        _show_check(stored[1])
    else:
        st.info("Статус модели — диагностика ещё не выполнена.")
    _show_data(catalog, settings, valid_settings)
