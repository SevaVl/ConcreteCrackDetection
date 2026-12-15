import runpy
from pathlib import Path

import config


def test_paths_are_relative_to_the_project_location(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root / "tests")

    settings = runpy.run_path(str(root / "config.py"))

    assert settings["PROJECT_ROOT"] == root
    assert settings["WORKSPACE_DIRECTORIES"] == (
        root / "data" / "raw",
        root / "data" / "processed",
        root / "data" / "metadata",
        root / "models",
        root / "reports",
    )
    assert settings["METADATA_CSV"] == (
        root / "data" / "metadata" / "dataset.csv"
    )


def test_creates_missing_directories_without_replacing_existing_items(
    monkeypatch, tmp_path
):
    directories = tuple(
        tmp_path / directory.relative_to(config.PROJECT_ROOT)
        for directory in config.WORKSPACE_DIRECTORIES
    )
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", directories)

    config.ensure_project_directories()
    assert all(directory.is_dir() for directory in directories)

    existing_file = directories[0] / "keep.txt"
    existing_file.write_text("keep", encoding="utf-8")
    config.ensure_project_directories()
    assert existing_file.read_text(encoding="utf-8") == "keep"


def test_class_names_and_training_defaults():
    assert config.CLASS_TO_INDEX == {"no_crack": 0, "crack": 1}
    assert config.DATASET_LABELS == ("no_crack", "crack", "unclassified")
    assert config.DEFAULT_EPOCHS == 5
    assert config.DEFAULT_BATCH_SIZE == 16
    assert config.DEFAULT_LEARNING_RATE == 0.001
    assert config.IMAGE_SIZE == 224
    assert config.RANDOM_SEED == 42


def test_project_structure():
    files = (
        "app.py",
        "README.md",
        ".streamlit/config.toml",
        "src/__init__.py",
        "src/dataset.py",
        "src/preprocessing.py",
        "src/split.py",
        "src/model.py",
        "src/train.py",
        "src/evaluation.py",
        "src/predict.py",
        "src/export.py",
        "ui/__init__.py",
        "ui/home.py",
    )

    for filename in files:
        assert (config.PROJECT_ROOT / filename).is_file(), filename
    assert (config.PROJECT_ROOT / "docs").is_dir()
