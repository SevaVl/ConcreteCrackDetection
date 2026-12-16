"""Пользовательские фотографии, результаты сеанса и скачивание CSV."""

from collections import Counter
from math import ceil

import streamlit as st

import config
from src.dataset import Dataset, DatasetError
from src.evaluation import CheckpointFilesMissing, EvaluationError, saved_runs
from src.model import ModelError, cuda_available
from src.predict import (
    MAX_BATCH_MIB, MAX_FILE_MIB, MAX_FILES, MAX_PIXELS, MAX_SIDE,
    Photo, PredictionBatch, PredictionError, prediction_checkpoint,
    prediction_csv, prediction_service, prepare_uploads,
)
from ui.components import page_header

CLASS_LABELS = {"no_crack": "Трещина не обнаружена", "crack": "Есть трещина"}
FILTERS = {"all": "Все результаты", **CLASS_LABELS, "error": "Ошибки обработки"}
UI_ERRORS = (DatasetError, EvaluationError, ModelError, PredictionError, OSError)
PAGE_SIZE = 4


def _show_limits() -> None:
    st.caption(
        "Для фото бетонных поверхностей. Модель классифицирует кадр целиком "
        "и не проверяет, есть ли на нём бетон. Другие объекты могут быть "
        "классифицированы ошибочно."
    )
    with st.expander("Ограничения распознавания"):
        st.write(
            "Модель различает два класса. Координаты, размеры, глубина и опасность "
            "трещин не определяются. Результат не заменяет инженерное обследование. "
            "Оценки Softmax не калиброваны как вероятность правильного ответа. "
            "Рабочий Test состоял из отобранных кадров одного источника."
        )


def _model(catalog: Dataset):
    st.subheader("Модель")
    device = st.selectbox(
        "Устройство распознавания", config.DEVICES if cuda_available() else ("cpu",),
        format_func=str.upper,
    )
    try:
        options = saved_runs(catalog)
        if not options:
            st.info("Нет сохранённой обученной модели.")
            return None, device
        run_id = st.selectbox("Эксперимент обучения", options, key="prediction_model")
        checkpoint = prediction_checkpoint(catalog, run_id)
    except CheckpointFilesMissing as error:
        st.info(f"Распознавание сохранённой моделью недоступно. {error}")
        return None, device
    except UI_ERRORS as error:
        st.error(str(error))
        return None, device
    st.success(f"{checkpoint.info['architectural_name']} · эпоха {checkpoint.best['epoch']} · SHA‑256 проверен")
    with st.expander("Контрольная сумма модели"):
        st.code(checkpoint.best["weights_sha256"], language=None)
    return checkpoint, device


def _mark_upload_changed() -> None:
    st.session_state.prediction_upload_changed = True


def _photos() -> tuple[Photo, ...]:
    st.subheader("Фотографии")
    st.caption(
        f"JPG, JPEG, PNG · до {MAX_FILES} файлов, {MAX_FILE_MIB} МиБ на файл, "
        f"{MAX_BATCH_MIB} МиБ на пакет · до {MAX_SIDE} пикселей по стороне "
        f"и {MAX_PIXELS // 1_000_000} Мп на кадр."
    )
    version = st.session_state.get("prediction_uploader_version", 0)
    files = st.file_uploader(
        "Загрузить фотографии", type=("jpg", "jpeg", "png"),
        accept_multiple_files=True, max_upload_size=MAX_FILE_MIB,
        key=f"prediction_upload_{version}", on_change=_mark_upload_changed,
    )
    changed = st.session_state.pop("prediction_upload_changed", False)
    signature = tuple((item.file_id, item.name, item.size) for item in files)
    if (files or changed) and signature != st.session_state.get("prediction_upload_signature"):
        st.session_state.prediction_upload_signature = signature
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("prediction_photos", None)
        st.session_state.pop("prediction_upload_error", None)
        if len(files) > MAX_FILES:
            st.session_state.prediction_upload_error = f"За один раз можно выбрать до {MAX_FILES} файлов."
        elif files:
            with st.spinner("Проверка и подготовка фотографий…"):
                st.session_state.prediction_photos = prepare_uploads([(item.name, item.getvalue()) for item in files])
    error = st.session_state.get("prediction_upload_error")
    if error:
        st.error(error)
    photos = st.session_state.get("prediction_photos", ())
    if (files or photos or error) and st.button("Очистить список"):
        for key in ("prediction_photos", "prediction_upload_signature", "prediction_result", "prediction_upload_error"):
            st.session_state.pop(key, None)
        st.session_state.prediction_uploader_version = version + 1
        st.rerun()
    return photos


def _size(size) -> str:
    return f"{size[0]} × {size[1]}" if size else "—"


def _show_preview(photos: tuple[Photo, ...], min_side: int) -> None:
    if not photos:
        return
    with st.expander("Загруженные файлы и предпросмотр", expanded=True):
        st.dataframe([
            {
                "Файл": photo.filename, "Формат": photo.format or "—",
                "Размер": _size(photo.original_size),
                "Проверка": photo.error or "Готово",
                "Предупреждения": " | ".join(photo.warnings(min_side)),
            }
            for photo in photos
        ], hide_index=True)
        valid = [index for index, photo in enumerate(photos) if photo.preview]
        if valid:
            index = st.selectbox(
                "Фотография для предпросмотра", valid,
                format_func=lambda value: f"{value + 1}. {photos[value].filename}",
            )
            st.image(photos[index].preview, caption="Предпросмотр оригинала", width=320)


def _filtered(batch: PredictionBatch, mode: str, query: str):
    query = query.strip().casefold()
    return [result for result in batch.results if query in result.photo.filename.casefold() and (
        mode == "all" or result.label == mode or (mode == "error" and result.error)
    )]


@st.fragment
def _show_results(batch: PredictionBatch) -> None:
    st.subheader("Результаты распознавания")
    counts = Counter(item.label for item in batch.results)
    for column, (label, number) in zip(st.columns(4), (
        ("Распознано", counts["crack"] + counts["no_crack"]), ("crack", counts["crack"]),
        ("no_crack", counts["no_crack"]), ("Ошибок", counts[None]),
    ), strict=True):
        column.metric(label, number)
    st.caption(f"Эксперимент {batch.run_id} · эпоха {batch.epoch} · {batch.device.upper()}")
    with st.expander("Идентификатор и загрузка использованной модели"):
        st.code(batch.model_sha256, language=None)
        if batch.model_load_seconds is not None:
            st.write(f"Загрузка модели {batch.model_load_seconds:.3f} с")
        else:
            st.write("Модель повторно использована из памяти после проверки SHA‑256.")
    st.download_button(
        "Скачать CSV", prediction_csv(batch), "predictions.csv", mime="text/csv",
        on_click="ignore", key="prediction_export",
    )
    left, right = st.columns(2)
    mode = left.selectbox("Фильтр по классу", list(FILTERS), format_func=FILTERS.__getitem__)
    query = right.text_input("Поиск по имени файла", key="prediction_query")
    matching = _filtered(batch, mode, query)
    if not matching:
        st.info("По заданным условиям результатов нет.")
        return
    pages = ceil(len(matching) / PAGE_SIZE)
    page_key = "prediction_result_page"
    if st.session_state.get(page_key, 1) > pages:
        st.session_state[page_key] = 1
    page = st.number_input("Страница", min_value=1, max_value=pages, key=page_key) if pages > 1 else 1
    start = (page - 1) * PAGE_SIZE
    st.caption(f"Показаны {start + 1}–{min(start + PAGE_SIZE, len(matching))} из {len(matching)}")
    for item in matching[start:start + PAGE_SIZE]:
        photo = item.photo
        st.text(photo.filename)
        if item.error:
            st.error(item.error)
        else:
            st.write(f"Прогноз · **{CLASS_LABELS[item.label]}** (`{item.label}`)")
            for label, score in zip(("no_crack", "crack"), item.scores, strict=True):
                st.progress(score, text=f"Softmax {label} · {score:.2%}")
        for warning in photo.warnings(batch.min_side):
            st.warning(warning)
        if photo.preview:
            left, right = st.columns(2)
            left.image(photo.preview, caption="Оригинал · предпросмотр", width="stretch")
            right.image(photo.processed, caption="Вход модели · RGB 224 × 224", width="stretch")
            timings = f"Подготовка {photo.preparation_seconds:.3f} с"
            if item.inference_seconds is not None:
                timings += f" · инференс {item.inference_seconds:.3f} с"
            st.caption(f"{photo.format} · {_size(photo.original_size)} → {_size(photo.processed_size)} · {timings}")


def show_prediction(catalog: Dataset) -> None:
    page_header("Распознавание трещин")
    _show_limits()
    checkpoint, device = _model(catalog)
    photos = _photos()
    min_side = checkpoint.info["preprocessing"]["min_side"] if checkpoint else config.MIN_IMAGE_SIDE
    _show_preview(photos, min_side)
    ready = checkpoint is not None and any(not photo.error for photo in photos)
    if st.button("Распознать", type="primary", disabled=not ready) and ready:
        st.session_state.pop("prediction_result", None)
        bar = st.progress(0.0, text="Проверка и загрузка модели…")

        def update(done, total):
            bar.progress(done / total, text=f"Проверено {done} из {total}")

        try:
            st.session_state.prediction_result = prediction_service.recognize(
                catalog, checkpoint.run_id, photos, device=device,
                expected_sha256=checkpoint.best["weights_sha256"], progress=update,
            )
        except UI_ERRORS as error:
            bar.empty()
            st.error(str(error))
    result = st.session_state.get("prediction_result")
    if result:
        _show_results(result)
