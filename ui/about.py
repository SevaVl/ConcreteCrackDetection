"""Назначение проекта, происхождение данных и ограничения модели."""

import streamlit as st

from config import MODEL_ARCHITECTURE, PROJECT_NAME
from ui.components import page_header


def show_about(_dataset) -> None:
    page_header("О программе")
    st.subheader(PROJECT_NAME)
    st.write(
        "Локальное приложение для курсовой работы по подготовке набора фотографий "
        "бетонных конструкций и проверке бинарной классификации трещин."
    )
    st.subheader("Рабочий процесс")
    st.write(
        "Импорт фотографий и сведений об источнике, разметка, предварительная обработка, "
        "групповое разделение, обучение, оценка и распознавание новых снимков. "
        "Данные и отчёты хранятся локально."
    )
    st.caption(f"Python · Streamlit · Pillow · PyTorch · Torchvision · scikit-learn · {MODEL_ARCHITECTURE}")
    st.subheader("Источники рабочего набора")
    st.markdown(
        "| Источник | Роль | Лицензия |\n"
        "| --- | --- | --- |\n"
        "| [CiF](https://huggingface.co/datasets/ibm-research/cif-dataset) | Train | CDLA Permissive 2.0 |\n"
        "| [METU Segmentation V1](https://doi.org/10.17632/jwsn7tfbrp.1) | Validation | CC BY 4.0 |\n"
        "| [Concrete400](https://doi.org/10.5281/zenodo.21193945) | Test | CC BY 4.0 |"
    )
    st.caption("Происхождение, атрибуция и ограничения сбора описаны в docs/DATASET_SOURCES.md.")
    st.subheader("Ограничения")
    st.write(
        "Модель различает два класса для фотографии целиком. Она не устанавливает материал "
        "поверхности, расположение и размеры трещины или её опасность. Оценки Softmax не "
        "калиброваны как вероятность правильного ответа. Результат не заменяет инженерное обследование."
    )
    st.write(
        "Итоговая оценка относится к отобранным кадрам одного источника Concrete400. "
        "Число независимых физических объектов съёмки неизвестно."
    )
