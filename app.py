"""Точка входа локального приложения."""

import streamlit as st

from config import PROJECT_NAME, ensure_project_directories
from src.dataset import Dataset
from ui.navigation import navigation


def main() -> None:
    st.set_page_config(page_title=PROJECT_NAME, layout="wide")
    try:
        ensure_project_directories()
    except OSError as error:
        st.warning(f"Не удалось подготовить рабочие каталоги: {error}")
    page = navigation()
    page(Dataset())


if __name__ == "__main__":
    main()
