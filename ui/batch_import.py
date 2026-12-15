"""Интерфейс проверки и пакетного импорта манифеста."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import streamlit as st

from src.batch_import import BatchImporter, Operation, Preview
from src.dataset import Dataset, DatasetError


def _show_result(result: Operation) -> None:
    message = (
        f"Добавлено {result.imported} · Пропущено {result.skipped} · Ошибок {len(result.errors)}"
    )
    (st.error if result.errors else st.success)(message)
    for finding in result.errors:
        st.error(finding.reason)
    st.caption(f"Отчёт операции сохранён в {result.folder}")


def _show_preview(importer: BatchImporter, result: Preview) -> None:
    ready = result.ready
    skipped = [entry for entry, _ in result.skipped]
    entries = [*ready, *skipped]
    st.caption(
        f"Готово {len(ready)} · Пропуски {len(skipped)} · "
        f"Предупреждения {len(result.warnings)} · Ошибки {len(result.errors)}"
    )
    if entries:
        counters = []
        for key, name in (("class_name", "Класс"), ("source", "Источник"),
                          ("proposed_split", "Предполагаемая выборка")):
            accepted = Counter(entry.values.get(key, "").strip() or "—" for entry in ready)
            duplicate = Counter(entry.values.get(key, "").strip() or "—" for entry in skipped)
            for value in sorted(accepted.keys() | duplicate.keys()):
                counters.append({
                    "Разрез": name, "Значение": value, "Готово": accepted[value],
                    "Пропуски": duplicate[value],
                })
        group_count = len({entry.provenance.group_id for entry in entries})
        st.caption(f"Групп среди готовых и пропущенных записей — {group_count}")
        st.dataframe(counters, hide_index=True)
    filters = st.multiselect(
        "Показать результаты", ("Готово", "Пропуск", "Предупреждение", "Ошибка"),
        default=["Готово", "Пропуск", "Предупреждение", "Ошибка"], key="batch_result_filter",
    )
    table = []
    table.extend(("Готово", entry.line, entry.values["file_name"], "") for entry in ready)
    table.extend(("Пропуск", entry.line, entry.values["file_name"], reason)
                 for entry, reason in result.skipped)
    table.extend((status, finding.line, finding.file_name, finding.reason)
                 for status, findings in (("Предупреждение", result.warnings), ("Ошибка", result.errors))
                 for finding in findings)
    st.dataframe([
        {"Строка": str(line) if line else "—", "Файл": filename,
         "Результат": status, "Пояснение": reason}
        for status, line, filename, reason in table if status in filters
    ], hide_index=True)
    by_line = {entry.line: entry for entry in entries}
    selected = st.selectbox(
        "Просмотр проверенного изображения", [None, *by_line],
        format_func=lambda line: (
            f"{line} · {by_line[line].values['file_name']}"
            if line in by_line else "Выберите изображение"
        ), key="batch_image_preview",
    )
    if selected in by_line:
        try:
            image = importer.preview_image(result.root, by_line[selected])
            st.image(image, caption=by_line[selected].values["file_name"])
        except (DatasetError, OSError) as error:
            st.warning(str(error))


def show_batch_import(dataset: Dataset, *, default_root: str = "") -> None:
    importer = BatchImporter(dataset)
    st.caption("Загрузите CSV и укажите папку, относительно которой заданы пути file_name.")
    st.caption(f"Папка набора данных для импорта — {dataset.root}")
    result = st.session_state.get("batch_operation")
    if result is not None:
        _show_result(result)
    try:
        recovery = importer.recovery_required()
    except DatasetError as error:
        st.error(str(error))
        return
    if recovery:
        st.warning("Найдена незавершённая операция пакетного импорта.")
        confirmed = st.checkbox(
            "Подтверждаю восстановление пакетного импорта", key="batch_confirm_recovery",
        )
        if st.button("Восстановить операцию", disabled=not confirmed):
            try:
                st.session_state.batch_operation = importer.recover(confirmed=confirmed)
                st.session_state.pop("batch_checked", None)
            except DatasetError as error:
                st.error(str(error))
            else:
                st.rerun()
        return

    uploaded = st.file_uploader("CSV-манифест", type=["csv"], key="batch_manifest")
    root = st.text_input("Корневая папка изображений", value=default_root, key="batch_root").strip()
    manifest = uploaded.getvalue() if uploaded is not None else None
    current_key = (sha256(manifest).hexdigest(), root) if manifest is not None else None
    checked = st.session_state.get("batch_checked")
    if st.button("Проверить манифест", disabled=manifest is None or not root):
        st.session_state.pop("batch_checked", None)
        try:
            checked = (current_key, importer.preview(manifest, Path(root)))
            st.session_state.batch_checked = checked
        except DatasetError as error:
            st.error(str(error))
            return
    if checked is None:
        return
    if checked[0] != current_key:
        st.session_state.pop("batch_checked", None)
        st.warning("Манифест или папка изменились. Выполните проверку заново.")
        return

    preview = checked[1]
    _show_preview(importer, preview)
    if preview.errors:
        return
    with st.form("batch_apply", enter_to_submit=False):
        confirmed = st.checkbox("Подтверждаю пакетный импорт",
                                key=f"batch_confirm_{preview.token}")
        submitted = st.form_submit_button("Выполнить пакетный импорт")
    if submitted:
        if not confirmed:
            st.warning("Подтвердите пакетный импорт.")
            return
        st.session_state.pop("batch_checked", None)
        bar = st.progress(0, text="Повторная проверка манифеста и каталога")
        try:
            st.session_state.batch_operation = importer.execute(
                manifest, Path(root), checked=preview, confirmed=confirmed,
                progress=lambda done, total: bar.progress(
                    done / total, text=f"Обработано {done} из {total}",
                ),
            )
        except (DatasetError, OSError) as error:
            st.error(str(error))
        else:
            bar.progress(1.0, text="Операция завершена")
            _show_result(st.session_state.batch_operation)
