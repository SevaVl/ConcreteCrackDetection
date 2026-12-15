"""Страница ручной разметки фотографий."""

from dataclasses import dataclass, field

import streamlit as st

from config import UNCLASSIFIED_LABEL
from src.dataset import (
    Dataset,
    DatasetError,
    ImageRecord,
    annotation_statistics,
    filter_images,
)
from ui.components import LABEL_NAMES, metric_row, page_header
from ui.dataset import show_photo

CLASS_FILTER_NAMES = {
    None: "Все фотографии",
    UNCLASSIFIED_LABEL: "Только неразмеченные",
    "crack": "Только фотографии с трещинами",
    "no_crack": "Только фотографии без трещин",
}
CLASS_ACTIONS = {
    "crack": "Есть трещина",
    "no_crack": "Без трещин",
    UNCLASSIFIED_LABEL: "Сбросить разметку",
}


@dataclass(frozen=True)
class PhotoFilters:
    label: str | None = None
    source: str | None = None
    query: str = ""

    def apply(self, records: list[ImageRecord]) -> list[ImageRecord]:
        return filter_images(
            records, query=self.query, label=self.label, source=self.source,
        )


@dataclass
class AnnotationState:
    image_id: str | None = None
    position: int = 0
    filters: PhotoFilters = field(default_factory=PhotoFilters)
    auto_advance: bool = True
    editor_record: ImageRecord | None = None
    form_version: int = 0
    notice: str = ""
    draft: dict[str, str] = field(default_factory=dict)


def _show_statistics(records: list[ImageRecord]) -> None:
    stats = annotation_statistics(records)
    titles = {
        "total": "Всего фотографий",
        "labeled": "Размечено",
        UNCLASSIFIED_LABEL: "Без разметки",
        "crack": LABEL_NAMES["crack"],
        "no_crack": LABEL_NAMES["no_crack"],
    }
    metric_row({title: stats[key] for key, title in titles.items()})
    percent = stats["percent"]
    progress = f"Завершённость разметки — {percent:.1f} %"
    st.progress(percent / 100, text=progress)


def _show_filters(
    records: list[ImageRecord], filters: PhotoFilters,
) -> PhotoFilters:
    search, labels, sources = st.columns(3)
    query = search.text_input("Поиск по имени", value=filters.query)
    classes = list(CLASS_FILTER_NAMES)
    label = labels.selectbox(
        "Класс", classes, index=classes.index(filters.label),
        format_func=CLASS_FILTER_NAMES.__getitem__,
    )
    source_values = {record.source for record in records}
    if filters.source is not None:
        source_values.add(filters.source)
    options = [None, *sorted(source_values)]
    source = sources.selectbox(
        "Источник", options, index=options.index(filters.source),
        format_func=lambda value: (
            "Все источники" if value is None else value or "Источник не указан"
        ),
    )
    return PhotoFilters(label, source, query)


def _select_current(
    state: AnnotationState, records: list[ImageRecord], visible: set[str],
) -> ImageRecord | None:
    if state.image_id is not None:
        for index, record in enumerate(records):
            if record.image_id == state.image_id:
                state.position = index
                return record
        st.warning(
            "Выбранная фотография удалена. Сохранённые изменения в других "
            "фотографиях доступны, а правки удалённой записи применить нельзя."
        )

    # После удаления берём фото на той же позиции или ближайшее до неё.
    positions = [
        index for index, record in enumerate(records)
        if record.image_id in visible
    ]
    if not positions:
        state.image_id = None
        return None
    next_positions = (index for index in positions if index >= state.position)
    state.position = next(next_positions, positions[-1])
    record = records[state.position]
    state.image_id = record.image_id
    return record


def _show_metadata_fields(initial: ImageRecord, draft: dict[str, str], key: str) -> dict[str, str]:
    st.subheader("Метаданные")
    st.caption(
        "Переход между фото и применение фильтров сохраняют правки. Черновик "
        "остаётся в сеансе. Для записи в датасет нажмите «Сохранить метаданные»."
    )
    left, right = st.columns(2)
    return {
        "comment": st.text_area("Комментарий", value=draft.get("comment", initial.comment), key=f"{key}_comment"),
        "source": left.text_input("Источник фото", value=draft.get("source", initial.source), key=f"{key}_source"),
        "source_url": right.text_input(
            "Ссылка на источник", value=draft.get("source_url", initial.source_url), key=f"{key}_url",
        ),
        "license": left.text_input("Лицензия", value=draft.get("license", initial.license), key=f"{key}_license"),
        "group_id": right.text_input(
            "Группа (group_id)", value=draft.get("group_id", initial.group_id), key=f"{key}_group",
        ),
    }


def _show_editor(
    dataset: Dataset, record: ImageRecord, initial: ImageRecord,
    state: AnnotationState, has_previous: bool, has_next: bool,
) -> tuple[dict[str, bool], dict[str, str], bool]:
    st.text(record.filename)
    st.caption(f"Размер — {record.width} × {record.height} пикселей")
    st.text(f"Текущий класс — {LABEL_NAMES[record.label]}")
    st.text(f"Источник — {record.source or 'не указан'}")
    photo_available = show_photo(st, dataset, record, (1600, 1200))
    auto_advance = st.checkbox(
        "Автоматически переходить после разметки", value=state.auto_advance,
    )
    actions = {}
    for column, (label, caption) in zip(st.columns(3), CLASS_ACTIONS.items()):
        needs_photo = label != UNCLASSIFIED_LABEL
        actions[label] = column.button(
            caption, disabled=needs_photo and not photo_available,
        )

    previous, following, skip = st.columns(3)
    actions["previous"] = previous.button(
        "Предыдущая фотография", disabled=not has_previous,
    )
    actions["next"] = following.button(
        "Следующая фотография", disabled=not has_next,
    )
    actions["skip"] = skip.button(
        "Пропустить", disabled=not has_next,
    )
    key = f"annotation_{record.image_id}_{state.form_version}"
    values = _show_metadata_fields(initial, state.draft, key)
    state.draft = values
    actions["save"] = st.button("Сохранить метаданные", type="primary")
    return actions, values, auto_advance


def _submit(
    dataset: Dataset,
    state: AnnotationState,
    action: str,
    current: ImageRecord | None,
    previous: ImageRecord | None,
    following: ImageRecord | None,
    filters: PhotoFilters,
    values: dict[str, str],
    auto_advance: bool,
) -> None:
    updated = current
    changes = {}
    if current is not None and state.editor_record is not None:
        changes = {
            name: value for name, value in values.items()
            if value != getattr(state.editor_record, name)
        }
        if action in CLASS_ACTIONS:
            changes["label"] = action
        if changes:
            try:
                updated = dataset.update_annotation(
                    current.image_id, **changes,
                )
            except DatasetError as error:
                st.error(str(error))
                st.warning("Правки остались в форме. Повторите сохранение.")
                return

    target = updated
    if action == "filter":
        state.filters = filters
        if updated is None or not filters.apply([updated]):
            target = None
            state.position = 0
    elif action == "previous":
        target = previous or updated
    elif action in {"next", "skip"}:
        target = following or updated
    elif updated is not None and action in CLASS_ACTIONS and auto_advance:
        if following is not None:
            target = following
        elif not state.filters.apply([updated]):
            target = previous

    state.auto_advance = auto_advance
    state.image_id = target.image_id if target is not None else None
    if action in CLASS_ACTIONS:
        state.notice = "Разметка сохранена."
    elif changes:
        state.notice = "Метаданные сохранены."
    state.editor_record = None
    state.draft.clear()
    state.form_version += 1
    st.rerun()


def show_annotation(dataset: Dataset) -> None:
    page_header("Разметка изображений", "Назначьте классы и заполните сведения о происхождении и группах.")
    state = st.session_state.setdefault("annotation_state", AnnotationState())
    try:
        records = dataset.read_images()
    except DatasetError as error:
        st.error(str(error))
        return

    _show_statistics(records)
    if state.notice:
        st.success(state.notice)
        state.notice = ""

    visible = {record.image_id for record in state.filters.apply(records)}
    current = _select_current(state, records, visible)
    if not records:
        state.editor_record = None
        state.draft.clear()
        st.info(
            "Набор данных пуст. Добавьте фотографии в разделе «Набор данных»."
        )
        return

    previous = following = None
    editor_actions = {}
    values = {}
    auto_advance = state.auto_advance
    # Поля передаются как черновик, запись в датасет происходит только по кнопке.
    with st.container():
        filters = _show_filters(records, state.filters)
        apply_filters = st.button("Применить фильтры")
        if current is None:
            state.editor_record = None
            state.draft.clear()
            if state.filters.label == UNCLASSIFIED_LABEL:
                st.info("Неразмеченных фотографий по выбранным фильтрам нет.")
            else:
                st.info("По выбранным фильтрам фотографии не найдены.")
        else:
            if current.image_id not in visible:
                st.caption("Текущее фото больше не соответствует фильтрам.")
            previous = next((
                record for record in reversed(records[:state.position])
                if record.image_id in visible
            ), None)
            following = next((
                record for record in records[state.position + 1:]
                if record.image_id in visible
            ), None)
            if (
                state.editor_record is None
                or state.editor_record.image_id != current.image_id
            ):
                state.editor_record = current
                state.draft.clear()
            editor_actions, values, auto_advance = _show_editor(
                dataset, current, state.editor_record, state,
                previous is not None, following is not None,
            )

    actions = {"filter": apply_filters, **editor_actions}
    action = next((name for name, pressed in actions.items() if pressed), None)
    if action is not None:
        _submit(
            dataset, state, action, current, previous, following,
            filters, values, auto_advance,
        )
