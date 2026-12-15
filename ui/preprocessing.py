"""Страница проверки и предварительной обработки снимков."""

from dataclasses import asdict

import streamlit as st

import config
from src.dataset import Dataset, DatasetError, ImageRecord
from src.preprocessing import (
    BACKGROUND,
    BatchResult,
    Preprocessor,
    ProcessingRecord,
    QualityCheck,
    processing_statistics,
)
from ui.components import LABEL_NAMES, metric_row, page_header

STATUS_NAMES = {
    "processed": "Обработано",
    "excluded": "Исключено",
    "error": "Ошибка",
    "stale": "Устарело",
}
ISSUE_LEVELS = {"error": "Ошибка", "warning": "Предупреждение"}


def _show_quality(checks: list[QualityCheck]) -> None:
    problems = [
        {
            "Фото": check.record.filename,
            "ID": check.record.image_id,
            "Уровень": ISSUE_LEVELS[issue.severity],
            "Проблема": issue.message,
            "Причина исключения": "Да" if issue.excludes else "",
        }
        for check in checks for issue in check.issues
    ]
    errors = sum(
        issue.severity == "error" for check in checks for issue in check.issues
    )
    metric_row({"Проверено фотографий": len(checks), "Ошибок": errors,
                "Предупреждений": len(problems) - errors})
    if problems:
        st.dataframe(problems, hide_index=True)
    else:
        st.success("Проблемы не обнаружены.")


def _show_preview(engine: Preprocessor, records: list[ImageRecord]) -> None:
    st.subheader("Предварительный просмотр")
    if not records:
        return
    names = {record.image_id: record.filename for record in records}
    selected = st.selectbox(
        "Фотография", list(names),
        format_func=lambda image_id: f"{names[image_id]} ({image_id[:8]})",
    )
    if not st.button("Показать предварительный просмотр"):
        return
    try:
        original, prepared = engine.preview(selected)
    except DatasetError as error:
        st.error(str(error))
        return
    original_width, original_height = original.size
    original.thumbnail((900, 900))
    before, after = st.columns(2)
    before.image(original, caption="Исходная фотография", width="stretch")
    after.image(prepared, caption="Результат обработки", width="stretch")
    before.caption(f"Исходный размер — {original_width} × {original_height}")
    after.caption(f"Итоговый размер — {prepared.width} × {prepared.height}")
    st.caption("Поворот по EXIF, перевод в RGB, масштабирование и поля.")


def _show_batch_result(run: BatchResult, dataset: Dataset) -> None:
    processed = sum(
        row.processing_status == "processed" for row in run.results
    )
    skipped = sum(row.processing_status == "excluded" for row in run.results)
    errors = len(run.results) - processed - skipped
    st.write(
        f"Обработано {processed} · Из них повторно использовано {run.reused} "
        f"· Пропущено {skipped} · Ошибок {errors}"
    )
    if run.report_folder is not None:
        folder = run.report_folder.relative_to(dataset.root).as_posix()
        st.caption(f"Отчёт — {folder}/results.csv и summary.json")
    if run.report_error:
        st.warning(run.report_error)


def _show_statistics(
    records: list[ImageRecord], results: list[ProcessingRecord],
    checks: list[QualityCheck] | None,
) -> None:
    st.subheader("Статистика")
    stats = processing_statistics(records, results, checks)
    groups = (
        {
            "total": "Всего", "labeled": "Размечено",
            "unclassified": "Без разметки",
        },
        {
            "crack": "С трещинами", "no_crack": "Без трещин",
            "processed": "Готовые PNG",
        },
        {
            "excluded": "Исключено из готовых",
            "warnings": "Фото с предупреждениями",
        },
    )
    for group in groups:
        metric_row({title: stats[key] for key, title in group.items()})
    if stats["warnings"] is None:
        st.caption("Запустите проверку, чтобы подсчитать предупреждения.")
    if stats["processed"]:
        distribution = [
            {"Класс": LABEL_NAMES[label], "Фото": count}
            for label, count in stats["processed_classes"].items()
        ]
        st.bar_chart(distribution, x="Класс", y="Фото")
        shares = stats["class_percent"]
        st.write(
            f"С трещинами — {shares['crack']:.1f}% · "
            f"Без трещин — {shares['no_crack']:.1f}%"
        )
        if stats["imbalanced"]:
            percent = config.MIN_CLASS_SHARE * 100
            st.warning(
                f"Дисбаланс классов: доля меньшего класса ниже {percent:.0f}%."
            )
    if results:
        names = {record.image_id: record.filename for record in records}
        rows = []
        for result in results:
            row = asdict(result)
            row["filename"] = names[result.image_id]
            row["processing_status"] = STATUS_NAMES[result.processing_status]
            rows.append(row)
        st.dataframe(rows, hide_index=True, column_config={
            "filename": "Фото", "image_id": "ID",
            "source_filepath": "Исходный файл", "processed_filepath": "PNG",
            "original_width": "Исходная ширина",
            "original_height": "Исходная высота",
            "processed_width": "Итоговая ширина",
            "processed_height": "Итоговая высота",
            "original_hash": "SHA-256 исходника",
            "processed_hash": "SHA-256 PNG", "processing_status": "Статус",
            "processing_date": "Дата (UTC)",
            "processing_parameters": "Параметры",
            "error_message": "Причина ошибки или исключения",
        })


def show_preprocessing(dataset: Dataset) -> None:
    page_header("Предварительная обработка", "Для подготовки PNG нужны размеченные фотографии из набора данных.")
    engine = Preprocessor(dataset)
    try:
        records = dataset.read_images()
    except DatasetError as error:
        st.error(str(error))
        return
    if not records:
        st.info("Набор данных пуст. Добавьте фото в разделе «Набор данных».")

    st.subheader("Настройки обработки")
    size = config.IMAGE_SIZE
    st.write(f"Размер — {size} × {size} пикселей · RGB · PNG")
    st.caption(f"LANCZOS без обрезки, серые поля {BACKGROUND}.")
    min_key = "preprocessing_min_side"
    default_min = st.session_state.get(min_key)
    if default_min is None:
        try:
            default_min = engine.saved_min_side()
        except DatasetError:
            default_min = config.MIN_IMAGE_SIDE
    min_side = st.number_input(
        "Минимальная короткая сторона, пикселей", min_value=1,
        value=default_min, key=min_key,
        help="Снимки меньше порога получают предупреждение.",
    )
    snapshot = (tuple(records), min_side)
    audit_section = st.container()
    with audit_section:
        st.subheader("Проверка набора данных")
        if st.button("Запустить проверку", disabled=not records):
            st.session_state.pop("quality_result", None)
            try:
                checks = engine.check_quality(min_side)
                st.session_state.quality_result = (snapshot, checks)
            except DatasetError as error:
                st.error(str(error))

    _show_preview(engine, records)
    st.subheader("Пакетная обработка")
    if st.button("Запустить обработку", type="primary", disabled=not records):
        st.session_state.pop("preprocessing_run", None)
        progress = st.progress(0, text="Проверка исходных файлов")

        def update_progress(done: int, total: int) -> None:
            progress.progress(done / total, text=f"Готово {done} из {total}")

        try:
            run = engine.run(min_side, update_progress)
            st.session_state.quality_result = (snapshot, run.checks)
            st.session_state.preprocessing_run = (snapshot, run)
        except DatasetError as error:
            progress.empty()
            st.error(str(error))

    run = st.session_state.get("preprocessing_run")
    if run is not None and run[0] == snapshot:
        _show_batch_result(run[1], dataset)
    last_check = st.session_state.get("quality_result")
    matches = last_check and last_check[0] == snapshot
    checks = last_check[1] if matches else None
    if checks is not None:
        with audit_section:
            st.caption("Результаты последней проверки.")
            _show_quality(checks)
    try:
        results = engine.current_results(min_side)
    except DatasetError as error:
        st.error(str(error))
        return
    _show_statistics(records, results, checks)
