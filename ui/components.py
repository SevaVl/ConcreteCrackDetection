"""Общие подписи и небольшие компоненты Streamlit."""

import streamlit as st

LABEL_NAMES = {"crack": "С трещинами", "no_crack": "Без трещин", "unclassified": "Без разметки"}
SPLIT_LABELS = {"train": "Train", "validation": "Validation", "test": "Test"}
STATUS_LABELS = {
    "not_run": "Разделение не выполнено", "current": "Разделение актуально",
    "stale": "Разделение устарело", "invalid": "Разделение некорректно",
    "preview": "Предварительный расчёт",
}


def page_header(title: str, hint: str = "") -> None:
    st.title(title)
    if hint:
        st.caption(hint)


def metric_row(items: dict[str, int | float | str | None]) -> None:
    for column, (label, value) in zip(st.columns(len(items)), items.items(), strict=True):
        column.metric(label, "—" if value is None else value)
