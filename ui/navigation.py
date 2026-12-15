"""Группы разделов и переходы без потери черновика формы."""

from importlib import import_module

import streamlit as st

PAGES = {
    "home": ("Главная", "home", "show_home"),
    "dataset": ("Набор данных", "dataset", "show_dataset"),
    "annotation": ("Разметка изображений", "annotation", "show_annotation"),
    "preprocessing": ("Предварительная обработка", "preprocessing", "show_preprocessing"),
    "split": ("Разделение выборок", "split", "show_split"),
    "model": ("Модель", "model", "show_model"),
    "training": ("Обучение модели", "training", "show_training"),
    "evaluation": ("Оценка модели", "evaluation", "show_evaluation"),
    "prediction": ("Распознавание трещин", "prediction", "show_prediction"),
    "export": ("Экспорт датасета", "export", "show_export"),
    "about": ("О программе", "about", "show_about"),
}
SECTIONS = (
    ("", ("home",)),
    ("Подготовка данных", ("dataset", "annotation", "preprocessing", "split")),
    ("Машинное обучение", ("model", "training", "evaluation")),
    ("Применение", ("prediction",)),
    ("Дополнительно", ("export", "about")),
)


def request_page(target: str) -> None:
    current = st.session_state.get("interface_page", "home")
    if target == current:
        return
    editor = st.session_state.get("annotation_state")
    if current == "dataset" or (current == "annotation" and editor and editor.editor_record):
        # У импорта есть формы, а в разметке пользователь может оставить черновик.
        st.session_state.interface_pending_page = target
    else:
        st.session_state.interface_page = target


def _finish_navigation(leave: bool) -> None:
    pending = st.session_state.pop("interface_pending_page", None)
    if pending and leave:
        st.session_state.interface_page = pending


def _show_pending_navigation(current: str, target: str) -> None:
    note = (
        "Черновик разметки сохранится в текущем сеансе. Для записи в датасет останьтесь и сохраните метаданные."
        if current == "annotation" else
        "Если вы заполнили форму, останьтесь и отправьте её. При переходе неотправленные поля могут потеряться."
    )
    st.warning(f"Переход в раздел «{PAGES[target][0]}». {note}")
    st.button("Остаться", key="nav_stay", on_click=_finish_navigation, args=(False,), width="stretch")
    st.button("Перейти без отправки формы", key="nav_leave", on_click=_finish_navigation, args=(True,), width="stretch")


def navigation():
    current = st.session_state.setdefault("interface_page", "home")
    pending = st.session_state.get("interface_pending_page")
    with st.sidebar:
        for section, members in SECTIONS:
            if section:
                st.markdown(f"**{section}**")
            for name in members:
                title = PAGES[name][0]
                st.button(
                    title, key=f"nav_{name}", width="stretch",
                    type="primary" if current == name else "secondary",
                    disabled=current == name or pending is not None,
                    on_click=request_page, args=(name,),
                )
                if name == pending:
                    _show_pending_navigation(current, name)
    _, module, handler = PAGES[current]
    return getattr(import_module(f"ui.{module}"), handler)
