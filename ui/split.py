"""Страница настройки и проверки выборок."""

from dataclasses import replace

import streamlit as st

import config
from src.dataset import Dataset, DatasetError
from src.fixed_split import DEFAULT_ROLES, FixedSettings, source_key
from src.split import (
    SPLITS,
    DatasetSplitter,
    Readiness,
    SplitInspection,
    SplitSettings,
    SplitStatus,
    split_statistics,
)
from ui.dataset import LABEL_NAMES

from ui.components import SPLIT_LABELS, STATUS_LABELS, page_header

ISSUE_LABELS = {
    "exclusion": "Исключено",
    "warning": "Предупреждение",
    "conflict": "Конфликт",
}


def _show_readiness(readiness: Readiness) -> None:
    st.subheader("Готовность датасета")
    counts = readiness.counts
    first = {
        "Всего фотографий": counts["total"],
        "Пригодных": counts["eligible"],
        "Исключено": counts["excluded"],
        "Пригодных групп": counts["groups"],
    }
    second = {
        "Без group_id": counts["without_group"],
        "Пригодных с трещинами": counts["classes"]["crack"],
        "Пригодных без трещин": counts["classes"]["no_crack"],
    }
    for row in (first, second):
        for column, (label, value) in zip(st.columns(len(row)), row.items()):
            column.metric(label, value)
    groups = counts["class_groups"]
    st.caption(
        f"Группы с классом crack — {groups['crack']}, "
        f"с классом no_crack — {groups['no_crack']}."
    )
    for reason in readiness.reasons:
        st.warning(reason)
    if readiness.issues:
        with st.expander("Исключения и предупреждения", expanded=True):
            st.dataframe([
                {
                    "Фото": issue.filename, "ID": issue.image_id,
                    "Результат": ISSUE_LABELS[issue.level],
                    "Причина": issue.reason,
                }
                for issue in readiness.issues
            ], hide_index=True)


def _settings(saved: SplitSettings) -> SplitSettings:
    st.subheader("Настройки")
    columns = st.columns(4)
    shares = tuple(
        column.number_input(
            f"Доля {SPLIT_LABELS[split]}, %", min_value=0.0,
            max_value=100.0, value=float(value), step=1.0, format="%.2f",
            key=f"split_share_{split}",
        )
        for column, split, value in zip(columns, SPLITS, saved.percentages)
    )
    seed = columns[-1].number_input(
        "Random seed", min_value=0, value=saved.seed, step=1, key="split_seed",
    )
    return SplitSettings(shares, seed)


def _show_status(status: SplitStatus) -> None:
    label = STATUS_LABELS[status.code]
    display = {
        "current": st.success, "not_run": st.info,
        "stale": st.warning, "invalid": st.error,
    }
    display[status.code](label)
    for reason in status.reasons:
        st.write(reason)
    if status.summary is not None:
        st.caption(f"Дата разделения (UTC) — {status.summary['created_at']}.")
        st.caption(f"Отчёты сохранены в `{status.summary['report_folder']}`.")


def _show_independence(status: SplitStatus) -> None:
    st.subheader("Проверка независимости")
    result = status.independence
    if result is None:
        st.info("Выполните разделение, чтобы проверить выборки.")
        return
    checks = {
        "Повторные image_id": result.image_ids,
        "Пересечения group_id": result.groups,
        "Пересечения SHA-256 оригиналов": result.raw_hashes,
        "Пересечения SHA-256 PNG": result.processed_hashes,
        "Пересечения путей к файлам": result.filepaths,
        "Недопустимые записи в выборках": result.invalid_ids,
        "Нераспределённые пригодные фото": result.unassigned_ids,
    }
    if status.source_checks is not None:
        for key, name in (
            ("sources", "Пересечения источников"), ("families", "Пересечения семейств"),
            ("source_frames", "Пересечения исходных кадров"),
            ("rgb_hashes", "Пересечения SHA-256 RGB-пикселей"),
            ("visual_links", "Пересечения подтверждённых визуальных связей"),
            ("raw_hashes", "Пересечения SHA-256 оригиналов до исключений"),
            ("processed_hashes", "Пересечения SHA-256 PNG до исключений"),
        ):
            checks[name] = status.source_checks[key]
        audit = status.source_checks["audit"]
        st.caption(f"Визуальный аудит подтверждён для {audit['reviewed']} из {audit['total']} файлов.")
    st.dataframe([
        {"Проверка": name, "Найдено": len(values), "Детали": ", ".join(values)}
        for name, values in checks.items()
    ], hide_index=True)
    for name in SPLITS:
        missing = result.missing_classes.get(name)
        message = "Оба класса присутствуют"
        if missing:
            message = "Отсутствуют классы " + ", ".join(missing)
        st.write(f"{SPLIT_LABELS[name]} — {message}.")
    if status.code != "preview":
        st.caption(f"Актуальность — {STATUS_LABELS[status.code].lower()}.")


def _statistics_rows(inspection: SplitInspection) -> list[dict]:
    stats = split_statistics(inspection.readiness.photos, inspection.assignments)
    return [
        {
            "Выборка": SPLIT_LABELS[name], "Фото": values["photos"],
            "Доля набора, %": round(values["percent"], 2),
            "Группы": values["groups"],
            "С трещинами": values["classes"]["crack"],
            "Без трещин": values["classes"]["no_crack"],
            "С трещинами, %": round(values["class_percent"]["crack"], 2),
            "Без трещин, %": round(values["class_percent"]["no_crack"], 2),
        }
        for name, values in stats.items()
    ]


def _show_proportion_warnings(rows: list[dict]) -> None:
    for role, expected, actual in zip(SPLITS, config.SPLIT_PERCENTAGES, rows):
        share = actual["Доля набора, %"]
        if abs(expected - share) > 0.01:
            st.warning(f"{SPLIT_LABELS[role]} — {share:.2f}% при ориентире {expected:g}%.")


def _show_results(inspection: SplitInspection) -> None:
    st.subheader("Результаты")
    if not inspection.assignments:
        st.info("Назначения в dataset.csv пока отсутствуют.")
        return
    rows = _statistics_rows(inspection)
    st.dataframe(rows, hide_index=True)
    totals, classes = st.columns(2)
    totals.bar_chart(rows, x="Выборка", y="Фото")
    classes.bar_chart(
        rows, x="Выборка", y=["С трещинами", "Без трещин"], stack=False,
    )

    photos = [
        p for p in inspection.readiness.photos
        if p.record.image_id in inspection.assignments
    ]
    first, second, third = st.columns(3)
    subset = first.selectbox(
        "Выборка", [None, *SPLITS],
        format_func=lambda name: SPLIT_LABELS.get(name, "Все выборки"),
        key="split_result_subset",
    )
    label = second.selectbox(
        "Класс", [None, *LABEL_NAMES],
        format_func=lambda name: LABEL_NAMES.get(name, "Все классы"),
        key="split_result_class",
    )
    group = third.selectbox(
        "Группа", [None, *sorted({photo.group for photo in photos})],
        format_func=lambda value: (
            "Все группы" if value is None else value or "Без группы"
        ),
        key="split_result_group",
    )
    selected = []
    for photo in photos:
        record = photo.record
        assigned = inspection.assignments[record.image_id]
        if (
            (subset is None or assigned == subset)
            and (label is None or record.label == label)
            and (group is None or photo.group == group)
        ):
            selected.append({
                "Фото": record.filename, "ID": record.image_id,
                "Выборка": SPLIT_LABELS.get(assigned, assigned),
                "Класс": record.label, "Группа": photo.group,
            })
    if selected:
        st.dataframe(selected, hide_index=True)
    else:
        st.info("Фотографии по выбранным фильтрам отсутствуют.")


def _source_settings(inspection: SplitInspection) -> FixedSettings:
    saved = inspection.status.settings
    roles = saved.normalized() if isinstance(saved, FixedSettings) else FixedSettings().normalized()
    sources = {key: key for key in roles}
    sources.update({source_key(name): name for name, _ in DEFAULT_ROLES})
    for photo in inspection.readiness.photos:
        name = photo.record.source.strip()
        if name:
            sources[source_key(name)] = name
    choices = ("", *SPLITS)
    selected = []
    st.subheader("Соответствие источников и выборок")
    first, second = st.columns(2)
    first.caption("Источник")
    second.caption("Выборка")
    for key, name in sorted(sources.items()):
        source, target = st.columns(2)
        source.write(name)
        role = target.selectbox(
            f"Выборка для {name}", choices, index=choices.index(roles.get(key, "")),
            format_func=lambda role: SPLIT_LABELS.get(role, "Исключить"),
            key=f"fixed_role_{key}", label_visibility="collapsed",
        )
        if role:
            selected.append((name, role))
    return FixedSettings(tuple(selected))


def _show_fixed(engine: DatasetSplitter, inspection: SplitInspection) -> None:
    status = inspection.status
    settings = _source_settings(inspection)
    if status.code in {"current", "stale"} and (
        not isinstance(status.settings, FixedSettings) or settings.to_dict() != status.settings.to_dict()
    ):
        status = replace(status, code="stale", reasons=[*status.reasons, "Изменились режим или назначения источников."])
    _show_status(status)
    notice = st.session_state.pop("split_notice", None)
    if notice:
        st.success(notice)
    preview = st.session_state.get("fixed_split_preview")
    if preview and preview.status.settings.to_dict() != settings.to_dict():
        st.session_state.pop("fixed_split_preview", None)
        preview = None
    try:
        if st.button("Рассчитать фиксированное разделение"):
            preview = engine.preview_fixed(settings)
            st.session_state.fixed_split_preview = preview
        if preview is not None:
            st.subheader("Предварительный расчёт")
            _show_readiness(preview.readiness)
            rows = _statistics_rows(preview)
            st.dataframe(rows, hide_index=True)
            if preview.assignments:
                _show_proportion_warnings(rows)
            _show_independence(preview.status)
            if not preview.readiness.reasons and preview.status.independence.valid:
                confirmed = st.checkbox(
                    "Подтверждаю фиксированное разделение и показанные назначения",
                    key=f"confirm_fixed_{preview.preview_token}",
                )
                if st.button("Применить фиксированное разделение", type="primary", disabled=not confirmed):
                    engine.run(settings, confirmed=confirmed, replace_existing=confirmed,
                               preview_token=preview.preview_token)
                    st.session_state.pop("fixed_split_preview", None)
                    st.session_state.split_notice = "Назначения сохранены."
                    st.rerun()
        if status.code != "not_run":
            reset = st.checkbox("Подтверждаю сброс разделения", key="fixed_confirm_reset")
            if st.button("Сбросить разделение", disabled=not reset):
                engine.reset(confirmed=reset)
                st.session_state.pop("fixed_split_preview", None)
                st.session_state.split_notice = "Назначения выборок сброшены."
                st.rerun()
    except (DatasetError, OSError) as error:
        st.error(str(error))
    if preview is None and isinstance(inspection.status.settings, FixedSettings):
        _show_readiness(inspection.readiness)
        _show_independence(status)
        if inspection.assignments:
            _show_proportion_warnings(_statistics_rows(inspection))
    _show_results(inspection)


def show_split(dataset: Dataset) -> None:
    page_header("Разделение выборок", "Проверьте классы, группы и актуальность подготовленных PNG перед расчётом.")
    engine = DatasetSplitter(dataset)
    try:
        inspection = engine.inspect()
    except DatasetError as error:
        st.error(str(error))
        return

    mode = st.radio(
        "Режим разделения", ("automatic", "fixed_sources"),
        index=int(isinstance(inspection.status.settings, FixedSettings)), horizontal=True,
        format_func={"automatic": "Автоматическое групповое разделение",
                     "fixed_sources": "Фиксированное разделение по источникам"}.__getitem__,
        key="split_mode",
    )
    if mode == "fixed_sources":
        _show_fixed(engine, inspection)
        return

    ready = inspection.automatic_readiness or inspection.readiness
    _show_readiness(ready)
    saved = inspection.status.settings
    settings = _settings(saved if isinstance(saved, SplitSettings) else SplitSettings())
    valid = True
    try:
        settings.validate()
    except DatasetError as error:
        st.error(str(error))
        valid = False

    status = inspection.status
    if status.code in {"current", "stale"} and settings != status.settings:
        reason = "Изменились параметры разделения или seed."
        status = replace(
            status, code="stale", reasons=[*status.reasons, reason],
        )
    _show_status(status)
    notice = st.session_state.pop("split_notice", None)
    if notice:
        st.success(notice)

    st.subheader("Управление")
    existing = status.code != "not_run"
    if st.session_state.pop("split_clear_confirmation", False):
        st.session_state.pop("split_confirm", None)
    confirmed = existing and st.checkbox(
        "Подтверждаю замену или сброс существующего разделения",
        key="split_confirm",
    )
    check, run, verify, reset = st.columns(4)
    if check.button("Проверить готовность датасета"):
        if ready.reasons:
            st.warning("Устраните причины, показанные в блоке готовности.")
        else:
            st.success("Групп достаточно для трёх выборок с обоими классами.")
    if verify.button("Проверить выборки", disabled=not existing):
        if status.code == "current":
            st.success("Проверка независимости и актуальности пройдена.")
        else:
            st.warning("Текущие выборки не готовы к использованию.")
    can_run = valid and not ready.reasons and (not existing or confirmed)
    try:
        if run.button(
            "Выполнить разделение", type="primary", disabled=not can_run,
        ):
            engine.run(settings, replace_existing=confirmed)
            st.session_state.split_notice = "Назначения сохранены."
            st.session_state.split_clear_confirmation = True
            st.rerun()
        if reset.button("Сбросить разделение", disabled=not confirmed):
            engine.reset(confirmed=confirmed)
            st.session_state.split_notice = "Назначения выборок сброшены."
            st.session_state.split_clear_confirmation = True
            st.rerun()
    except DatasetError as error:
        st.error(str(error))

    _show_results(inspection)
    _show_independence(status)
