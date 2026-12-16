"""Сводка по принятым данным и артефактам, без запуска операций."""

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from math import isfinite
from stat import S_ISREG
from typing import TYPE_CHECKING
import json

import streamlit as st

import config
from src.dataset import Dataset, DatasetError, annotation_statistics
from src.preprocessing import Preprocessor, UNCLASSIFIED_REASON
from src.split import DatasetSplitter, split_statistics

if TYPE_CHECKING:
    from src.evaluation import Checkpoint


@dataclass(frozen=True)
class DataOverview:
    annotations: dict | None
    sources: int | None = None
    originals_ready: bool = False
    processing: dict | None = None
    splits: dict | None = None
    status: str | None = None
    split_state: dict | None = None
    reasons: tuple[str, ...] = ()
    error: str = ""


def _file_signature(dataset: Dataset) -> tuple:
    metadata = dataset.metadata_csv.parent
    files = []
    for folder in (dataset.raw_dir, dataset.processed_dir, metadata, dataset.root / "reports" / "split"):
        for path in folder.rglob("*"):
            state = path.stat()
            if not S_ISREG(state.st_mode):
                continue
            content_hash = None
            if path.is_relative_to(metadata) or path.is_relative_to(dataset.root / "reports" / "split"):
                with path.open("rb") as stream:
                    content_hash = file_digest(stream, "sha256").hexdigest()
            files.append((path.relative_to(dataset.root).as_posix(), state.st_size, state.st_mtime_ns,
                          state.st_ctime_ns, state.st_ino, content_hash))
    return tuple(sorted(files))


def _processing(inspection, dataset: Dataset) -> dict:
    """Использовать хеши проверки разделения для того же расчёта актуальности PNG."""
    engine = Preprocessor(dataset)
    params = json.dumps(inspection.readiness.preprocessing_parameters, sort_keys=True)
    counts = Counter()
    for photo in inspection.readiness.photos:
        saved = photo.processing
        record = photo.record
        if saved is None:
            continue
        status = saved.processing_status
        if status == "processed" and not engine.matches_processing(
            record, saved, params, photo.raw_hash, photo.processed_hash,
        ):
            status = "stale" if record.label in config.CLASS_TO_INDEX else "excluded"
        elif saved.error_message == UNCLASSIFIED_REASON and record.label in config.CLASS_TO_INDEX:
            status = "stale"
        counts[status] += 1
    return {key: counts[key] for key in ("processed", "error", "stale")}


def _inspect_data(dataset: Dataset) -> DataOverview:
    try:
        inspection = DatasetSplitter(dataset).inspect()
    except DatasetError as error:
        try:
            records = dataset.read_images()
        except DatasetError:
            return DataOverview(None, error=str(error))
        return DataOverview(annotation_statistics(records), _source_count(records), error=str(error))
    photos = inspection.readiness.photos
    records = [photo.record for photo in photos]
    status = inspection.status
    return DataOverview(
        annotation_statistics(records), _source_count(records),
        bool(photos) and all(photo.raw_hash == photo.record.hash for photo in photos),
        _processing(inspection, dataset), split_statistics(photos, inspection.assignments),
        status.code, status.summary, tuple(status.reasons or inspection.readiness.reasons),
    )


def _source_count(records) -> int:
    return len({record.source.strip().casefold() for record in records if record.source.strip()})


def data_overview(dataset: Dataset) -> DataOverview:
    """Один снимок в сеансе. Проверки перед рабочими операциями остаются штатными."""
    try:
        signature = (dataset.root, _file_signature(dataset))
        cached = st.session_state.get("interface_overview")
        if cached is not None and cached[0] == signature:
            return cached[1]
        snapshot = _inspect_data(dataset)
        if snapshot.error:
            return snapshot
        if signature[1] != _file_signature(dataset):
            return DataOverview(None, error="Файлы изменились во время проверки. Обновите сводку.")
        st.session_state.interface_overview = (signature, snapshot)
        return snapshot
    except OSError as error:
        return DataOverview(None, error=f"Не удалось проверить рабочие файлы. {error}")


@dataclass(frozen=True)
class ModelOverview:
    checkpoint: "Checkpoint | None" = None
    test: dict | None = None
    evaluation_id: str = ""
    note: str = ""
    error: str = ""


def _matching_test(report: dict, checkpoint, data: DataOverview) -> bool:
    evaluation = report.get("config", {})
    if report.get("status") != "completed" or not isinstance(evaluation, dict):
        return False
    if (report.get("training_run_id"), evaluation.get("best_epoch"), evaluation.get("weights_sha256")) != (
        checkpoint.run_id, checkpoint.best["epoch"], checkpoint.best["weights_sha256"],
    ):
        return False
    trained = checkpoint.info.get("dataset")
    current = data.split_state
    return (
        data.status == "current" and current and isinstance(trained, dict) and evaluation.get("dataset") == trained
        and evaluation.get("split") == "test"
        and trained.get("id") == current.get("dataset_fingerprint")
        and trained.get("assignment_fingerprint") == current.get("assignment_fingerprint")
    )


def model_overview(dataset: Dataset, data: DataOverview) -> ModelOverview:
    folder = dataset.root / "reports" / "training"
    try:
        if not any(folder.glob("*/summary.json")):
            return ModelOverview(note="Обученной модели пока нет.")
        from src.evaluation import CheckpointFilesMissing, EvaluationError, saved_runs
        from src.evaluation_artifacts import evaluation_history
        from src.predict import PredictionError, prediction_checkpoint

        try:
            runs = saved_runs(dataset)
            if not runs:
                return ModelOverview(note="В завершённых экспериментах пока нет сохранённой модели.")
            checkpoint = prediction_checkpoint(dataset, runs[0])
        except CheckpointFilesMissing as error:
            return ModelOverview(note=str(error))
        except (EvaluationError, PredictionError, DatasetError, OSError, TypeError, ValueError) as error:
            return ModelOverview(error=str(error))
        for report in evaluation_history(dataset.root):
            if _matching_test(report, checkpoint, data):
                metrics = report.get("metrics")
                path = dataset.root / "reports" / "evaluation" / report["evaluation_id"] / "metrics.json"
                try:
                    saved_metrics = json.loads(dataset.storage_path(path).read_bytes())
                except (DatasetError, OSError, ValueError):
                    return ModelOverview(checkpoint, note="Файл метрик оценки недоступен.")
                if not isinstance(metrics, dict) or any(
                    type(metrics.get(name)) not in (int, float) or not isfinite(metrics[name])
                    for name in ("loss", "accuracy", "f1")
                ) or metrics != saved_metrics or metrics.get("images") != (data.splits or {}).get("test", {}).get("photos"):
                    return ModelOverview(checkpoint, note="Отчёт оценки содержит некорректные показатели.")
                return ModelOverview(checkpoint, metrics, report["evaluation_id"])
        return ModelOverview(checkpoint, note="Для этой модели и текущего разделения нет результатов Test.")
    except OSError as error:
        return ModelOverview(error=f"Не удалось прочитать отчёты. {error}")
