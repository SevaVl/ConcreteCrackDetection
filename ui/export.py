"""Страница подготовки и локального экспорта датасета."""

from collections import Counter
from hashlib import sha256

import streamlit as st

from src.dataset import Dataset, DatasetError
from src.export import DatasetExporter, ExportError, ExportOptions, ExportResult
from ui.components import metric_row, page_header

DOWNLOAD_LIMIT = 8 * 1024 * 1024
LAYOUT_TITLES = {"split": "По выборкам и классам", "class": "По классам", "flat": "Одна папка с CSV-разметкой"}


def _size(amount):
    return f"{amount / 1024**2:,.2f} МиБ".replace(",", " ")


def _stats(dataset):
    try:
        records = dataset.read_images()
    except DatasetError as error:
        st.error(f"Не удалось прочитать каталог изображений. {error}")
        return
    counts = Counter(record.label for record in records)
    metric_row({"Всего фотографий": len(records), "С трещинами": counts["crack"], "Без трещин": counts["no_crack"]})
    if not records:
        st.info("Набор пуст. Добавьте, разметьте и подготовьте изображения, затем сохраните их разделение.")


def _settings():
    originals = st.checkbox("Исходные изображения", value=True, key="export_originals")
    processed = st.checkbox("Обработанные PNG", value=True, key="export_processed")
    layout = st.selectbox("Структура каталога", list(LAYOUT_TITLES), format_func=LAYOUT_TITLES.get, key="export_layout")
    reports = st.checkbox("Дополнительные отчёты", key="export_reports", help="Сводки разделения и предварительной обработки.")
    archive_name = st.text_input("Имя архива", value="ConcreteCrackDetection", key="export_name",
                                 help="Идентификатор экспорта будет добавлен к имени автоматически.")
    return ExportOptions(originals, processed, layout, reports, archive_name)


def _offer_download(exporter: DatasetExporter, entry: ExportResult):
    archive = exporter.archive_path(entry)
    st.code(str(archive.relative_to(exporter.dataset.root)), language=None)
    st.caption(f"Размер ZIP — {_size(entry.size)}. Перед передачей файла сверяйте SHA-256.")
    st.code(entry.sha256, language=None)
    if entry.size > DOWNLOAD_LIMIT:
        st.info("Откройте указанный каталог проекта в проводнике и скопируйте ZIP вместе с файлом .zip.sha256.")
        return
    if st.checkbox("Подготовить скачивание ZIP", key=f"export_download_{entry.export_id}"):
        try:
            with archive.open("rb") as stream:
                data = stream.read(DOWNLOAD_LIMIT + 1)
            if len(data) != entry.size or sha256(data).hexdigest() != entry.sha256:
                raise ExportError("ZIP изменился. Проверьте его независимым скриптом или сформируйте новый архив.")
        except (OSError, ExportError) as error:
            st.error(str(error))
            return
        st.download_button("Скачать ZIP", data=data, file_name=entry.archive_name, mime="application/zip", on_click="ignore")


def _history(exporter):
    st.subheader("История экспорта")
    try:
        entries = exporter.history()
    except (DatasetError, OSError) as error:
        st.error(str(error))
        return
    if not entries:
        st.info("Готовых архивов пока нет.")
        return
    st.dataframe([{
        "Архив": entry.archive_name, "Создан (UTC)": entry.created_at,
        "Изображений": entry.image_count, "Файлов": entry.file_count, "Размер": _size(entry.size),
        "Проверка при записи": "CRC и SHA-256 совпали",
    } for entry in entries], hide_index=True)
    choice = st.selectbox("Открыть архив из истории", [entry.export_id for entry in entries],
                          format_func={entry.export_id: entry.archive_name for entry in entries}.get)
    _offer_download(exporter, next(entry for entry in entries if entry.export_id == choice))


def show_export(dataset: Dataset):
    page_header("Экспорт датасета", "Локальный ZIP с изображениями, проверяемыми метаданными, паспортом и лицензиями.")
    _stats(dataset)
    exporter = DatasetExporter(dataset)
    options = _settings()
    if st.button("Проверить готовность", key="export_preview"):
        with st.spinner("Проверяем файлы, метаданные, группы и права на распространение…"):
            result = exporter.preview(options)
        # В сеансе нужны итоги проверки и токен. Повторный запуск проверяет данные заново.
        st.session_state.export_check = (options, result.errors, result.required_bytes, result.free_bytes, result.token)
    check = st.session_state.get("export_check")
    if not check or check[0] != options:
        st.info("Выполните предварительную проверку для выбранных параметров.")
    else:
        _, errors, required, free, token = check
        if required:
            st.caption(f"Оценка места для архива — {_size(required)}. Свободно на диске — {_size(free)}.")
        if errors:
            st.error(f"Экспорт заблокирован. Обнаружено замечаний: {len(errors)}.")
            with st.expander("Причины и способы устранения", expanded=True):
                for error in errors[:20]:
                    st.write(error)
                if len(errors) > 20:
                    st.caption("Показаны первые 20 замечаний. После исправлений повторите проверку.")
        else:
            st.success("Предварительная проверка пройдена. При формировании архива файлы будут проверены повторно.")
            with st.form("export_confirm_form", clear_on_submit=True):
                confirmed = st.checkbox("Подтверждаю формирование локального архива", key="export_confirm")
                submitted = st.form_submit_button("Сформировать ZIP", type="primary")
            if submitted:
                if not confirmed:
                    st.warning("Подтвердите формирование архива.")
                else:
                    bar = st.progress(0.0, text="Повторно проверяем данные")

                    def progress(done, total, message):
                        if done == total or done % max(1, total // 50) == 0:
                            bar.progress(min(0.95, 0.95 * done / total), text=message)

                    try:
                        result = exporter.export(options, token, confirmed=True, progress=progress)
                    except ExportError as error:
                        st.error(str(error))
                        bar.empty()
                    else:
                        bar.progress(1.0, text="Проверка завершена")
                        st.success(f"ZIP создан и проверен. Изображений — {result.image_count}, файлов — {result.file_count}.")
    _history(exporter)
