"""Оценка зафиксированной контрольной точки на текущей Test-выборке."""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
import platform
import re

import matplotlib
import PIL
import sklearn
import torch
import torchvision
from torch.nn import functional as F

import config
from src.data_loader import create_dataloaders, create_datasets
from src.dataset import Dataset, DatasetError, ImageRecord
from src.evaluation_artifacts import EvaluationRun
from src.evaluation_metrics import CLASSES, calculate_metrics
from src.model import ModelError, create_model, logits_to_probabilities, resolve_device
from src.split import DatasetSplitter, SplitInspection
from src.storage import LeaseBusy, file_lease
from src.training_artifacts import sha256_file

TEST = ("test",)
RUN_ID_PATTERN = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{32}")
SAVED_STATUSES = {"completed", "early_stopped", "stopped"}


class EvaluationError(Exception):
    """Оценка невозможна или завершилась с ошибкой."""


class CheckpointFilesMissing(EvaluationError):
    """Файлы контрольной точки отсутствуют, отчёты остаются доступны."""


@dataclass(frozen=True)
class Checkpoint:
    run_id: str
    best: dict
    info: dict
    settings: config.TrainingConfig
    path: Path
    validation: dict


@dataclass(frozen=True)
class TestSelection:
    inspection: SplitInspection
    records: dict[str, ImageRecord]
    counts: dict[str, int]
    sources: dict[str, int]
    groups: int


def _read_json(path: Path, *, allow_missing: bool = False) -> dict | None:
    try:
        value = json.loads(path.read_bytes())
        if not isinstance(value, dict):
            raise ValueError
        return value
    except FileNotFoundError as error:
        if allow_missing:
            return None
        raise EvaluationError(f"Не удалось прочитать {path.name}.") from error
    except (OSError, ValueError) as error:
        raise EvaluationError(f"Не удалось прочитать {path.name}.") from error


def saved_runs(catalog: Dataset) -> list[str]:
    root = catalog.storage_path(catalog.root / "reports" / "training")
    runs = []
    for path in sorted(root.glob("*/summary.json"), reverse=True):
        run_id = path.parent.name
        if not RUN_ID_PATTERN.fullmatch(run_id):
            continue
        try:
            summary = _read_json(catalog.storage_path(path))
        except EvaluationError:
            # Оставляем повреждённый отчёт доступным для проверки через UI.
            runs.append(run_id)
        else:
            if summary.get("best") and summary.get("status") in SAVED_STATUSES:
                runs.append(run_id)
    if config.BASELINE_TRAINING_RUN in runs:
        runs.remove(config.BASELINE_TRAINING_RUN)
        runs.insert(0, config.BASELINE_TRAINING_RUN)
    return runs


def inspect_checkpoint(catalog: Dataset, run_id: str) -> Checkpoint:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise EvaluationError("Некорректный идентификатор эксперимента обучения.")
    training = catalog.root / "reports" / "training" / run_id
    report = _read_json(catalog.storage_path(training / "summary.json"))
    saved_config = _read_json(catalog.storage_path(training / "config.json"))
    if report.get("run_id") != run_id or report.get("status") not in SAVED_STATUSES:
        raise EvaluationError("Оценка доступна для сохранённых контрольных точек завершённых запусков.")
    if report.get("config") != saved_config:
        raise EvaluationError("Настройки обучения не совпадают с отчётом эксперимента.")
    best = report.get("best")
    if not isinstance(best, dict) or type(best.get("epoch")) is not int or best["epoch"] < 1:
        raise EvaluationError("В отчёте отсутствует лучшая эпоха.")
    history = report.get("history")
    if not isinstance(history, list) or best.get("metrics") not in history:
        raise EvaluationError("Метрики лучшей эпохи отсутствуют в истории обучения.")
    digest = best.get("weights_sha256")
    if run_id == config.BASELINE_TRAINING_RUN and digest != config.BASELINE_MODEL_SHA256:
        raise EvaluationError("SHA‑256 базовой модели отличается от принятого на этапе 8.")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise EvaluationError("Некорректная SHA‑256 весов в отчёте обучения.")
    expected = Path("models") / "runs" / run_id / f"epoch-{best['epoch']:04d}"
    weights = expected / "best_model.pth"
    metadata = expected / "model_metadata.json"
    if best.get("weights") != weights.as_posix() or best.get("metadata") != metadata.as_posix():
        raise EvaluationError("Некорректные пути к файлам контрольной точки.")
    info = saved_config | {"run_id": run_id, "best": best}
    stored_info = _read_json(catalog.storage_path(catalog.root / metadata), allow_missing=True)
    if stored_info is not None and stored_info != info:
        raise EvaluationError("Метаданные контрольной точки не совпадают с отчётом обучения.")
    if info.get("architectural_name") != config.MODEL_ARCHITECTURE or info.get("class_to_index") != config.CLASS_TO_INDEX:
        raise EvaluationError("Архитектура или порядок классов модели несовместимы.")
    expected_normalization = {"mean": list(config.IMAGENET_MEAN), "std": list(config.IMAGENET_STD)}
    if info.get("normalization") != expected_normalization or info.get("loss") != config.LOSS_NAME:
        raise EvaluationError("Нормализация или функция потерь несовместимы с загрузчиком.")
    try:
        settings = config.TrainingConfig(**info["settings"])
        settings.validate()
        validation = {
            key: best["metrics"][f"validation_{key}"]
            for key in ("loss", "accuracy", "precision", "recall", "f1")
        }
        if any(type(value) not in (int, float) or not isfinite(value) for value in validation.values()):
            raise ValueError
        if validation["loss"] < 0 or any(not 0 <= validation[key] <= 1 for key in validation if key != "loss"):
            raise ValueError
        if validation["loss"] != best["validation_loss"] or best["metrics"]["epoch"] != best["epoch"]:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise EvaluationError("Некорректные настройки обучения или метрики лучшей эпохи.") from error
    path = catalog.storage_path(catalog.root / weights)
    missing = [metadata.name] if stored_info is None else []
    try:
        actual_digest = sha256_file(path)
    except FileNotFoundError:
        missing.append(weights.name)
    except OSError as error:
        raise EvaluationError(f"Не удалось прочитать {weights.name}.") from error
    else:
        if actual_digest != digest:
            raise EvaluationError("SHA‑256 сохранённых весов не совпадает с отчётом обучения.")
    if missing:
        raise CheckpointFilesMissing(f"Контрольная точка недоступна. Отсутствуют файлы {', '.join(missing)}.")
    return Checkpoint(run_id, best, info, settings, path, validation)


def inspect_test(catalog: Dataset) -> TestSelection:
    inspection = DatasetSplitter(catalog).inspect()
    records = {
        photo.record.image_id: photo.record for photo in inspection.readiness.eligible
        if inspection.assignments.get(photo.record.image_id) == "test"
    }
    counts = Counter(record.label for record in records.values())
    sources = Counter(record.source for record in records.values())
    return TestSelection(
        inspection, records, {name: counts[name] for name in CLASSES},
        dict(sources), len({record.group_id for record in records.values()}),
    )


def check_compatibility(catalog: Dataset, checkpoint: Checkpoint, selection: TestSelection) -> None:
    status = selection.inspection.status
    if status.code != "current" or not status.summary or not selection.records:
        raise EvaluationError("Для оценки требуется актуальное разделение и непустая выборка Test.")
    if checkpoint.info.get("preprocessing") != selection.inspection.readiness.preprocessing_parameters:
        raise EvaluationError("Параметры предварительной обработки отличаются от сохранённых при обучении.")
    trained = checkpoint.info.get("dataset")
    if not isinstance(trained, dict) or any(trained.get(key) != status.summary.get(saved) for key, saved in (
        ("id", "dataset_fingerprint"), ("assignment_fingerprint", "assignment_fingerprint"),
        ("split_settings_fingerprint", "settings_fingerprint"), ("split_mode", "mode"),
    )):
        raise EvaluationError("Датасет или назначения выборок изменились после обучения.")
    _check_metadata_hashes(catalog, trained)


def _check_metadata_hashes(catalog: Dataset, trained: dict) -> None:
    paths = {path.relative_to(config.PROJECT_ROOT).as_posix() for path in (
        config.METADATA_CSV, config.PREPROCESSING_CSV, config.SPLIT_STATE,
    )}
    audit = config.METADATA_DIR.relative_to(config.PROJECT_ROOT) / "split_visual_audit.json"
    if (catalog.root / audit).is_file():
        paths.add(audit.as_posix())
    expected = trained.get("metadata_sha256")
    if not isinstance(expected, dict) or paths != expected.keys() or any(
        sha256_file(catalog.storage_path(catalog.root / name)) != expected[name] for name in paths
    ):
        raise EvaluationError("Контрольные суммы метаданных отличаются от сохранённых при обучении.")


def load_saved_model(checkpoint: Checkpoint, device: str = config.DEFAULT_DEVICE):
    settings = replace(checkpoint.settings, device=device)
    content = checkpoint.path.read_bytes()
    if sha256(content).hexdigest() != checkpoint.best["weights_sha256"]:
        raise EvaluationError("SHA‑256 модели изменился после проверки.")
    try:
        state = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or any(
            not isinstance(value, torch.Tensor)
            or (value.is_floating_point() and not torch.isfinite(value).all().item())
            for value in state.values()
        ):
            raise ValueError("Некорректные тензоры state_dict.")
        model = create_model(settings, pretrained=False)
        expected = model.state_dict()
        if expected.keys() != state.keys() or any(value.dtype != expected[name].dtype for name, value in state.items()):
            raise ValueError("Набор параметров или типы тензоров отличаются от архитектуры.")
        model.load_state_dict(state, strict=True)
    except (EOFError, RuntimeError, TypeError, ValueError, UnpicklingError) as error:
        raise EvaluationError("Не удалось строго загрузить state_dict сохранённой модели.") from error
    return model.eval(), state


def _prediction_row(catalog, record, label, predicted, probabilities) -> dict:
    correct = label == predicted
    is_positive = label == config.CLASS_TO_INDEX["crack"]
    if correct:
        outcome = "TP" if is_positive else "TN"
    else:
        outcome = "FN" if is_positive else "FP"
    return {
        "image_id": record.image_id, "filename": record.filename,
        "raw_path": catalog.image_path(record).relative_to(catalog.root).as_posix(),
        "processed_path": catalog.processed_path(record).relative_to(catalog.root).as_posix(),
        "source": record.source, "group_id": record.group_id,
        "actual": CLASSES[label], "predicted": CLASSES[predicted],
        "p_no_crack": probabilities[0], "p_crack": probabilities[1],
        "correct": correct, "outcome": outcome,
    }


def predict_test(catalog, checkpoint, selection, device, progress=None):
    settings = replace(checkpoint.settings, device=device, augment=False, num_workers=0)
    datasets = create_datasets(
        catalog, settings, include_image_id=True, splits=TEST, inspection=selection.inspection,
    )
    loader = create_dataloaders(datasets, settings, splits=TEST)["test"]
    model, state = load_saved_model(checkpoint, device)
    expected = len(selection.records)
    rows = []
    seen = set()
    loss_sum = 0.0
    batch_sizes = []
    with torch.inference_mode():
        for images, labels, ids in loader:
            logits = model(images.to(device))
            size = len(labels)
            if logits.shape != (size, len(CLASSES)) or not torch.isfinite(logits).all().item():
                raise EvaluationError("Модель вернула некорректные логиты.")
            loss = F.cross_entropy(logits, labels.to(device), reduction="sum").item()
            if not isfinite(loss):
                raise EvaluationError("Модель вернула неконечное значение функции потерь.")
            loss_sum += loss
            batch_sizes.append(size)
            probabilities = logits_to_probabilities(logits).tolist()
            for image_id, label, guess, scores in zip(ids, labels.tolist(), logits.argmax(1).tolist(), probabilities, strict=True):
                record = selection.records.get(image_id)
                if record is None or image_id in seen or CLASSES[label] != record.label:
                    raise EvaluationError("Загрузчик вернул неверное изображение, метку или повтор прогноза.")
                seen.add(image_id)
                rows.append(_prediction_row(catalog, record, label, guess, scores))
            if progress is not None:
                progress(len(rows), expected)
    if seen != selection.records.keys() or len(rows) != expected:
        raise EvaluationError("Количество прогнозов не совпало с числом изображений Test.")
    if any(not torch.equal(value.cpu(), state[name]) for name, value in model.state_dict().items()):
        raise EvaluationError("После оценки изменились параметры или буферы модели.")
    return rows, loss_sum / expected, batch_sizes


def run_evaluation(
    catalog: Dataset, run_id: str, *, confirmed: bool,
    device: str = config.DEFAULT_DEVICE, progress=None,
) -> dict:
    if confirmed is not True:
        raise EvaluationError("Подтвердите запуск оценки на Test.")
    resolve_device(device)
    root = catalog.storage_path(catalog.root / "reports" / "evaluation")
    root.mkdir(parents=True, exist_ok=True)
    try:
        with file_lease(root / ".evaluation.lock"):
            experiment = EvaluationRun(root, run_id)
            try:
                checkpoint = inspect_checkpoint(catalog, run_id)
                selection = inspect_test(catalog)
                check_compatibility(catalog, checkpoint, selection)
                experiment.prepare(_evaluation_settings(checkpoint, selection, device))
                rows, loss, batch_sizes = predict_test(catalog, checkpoint, selection, device, progress)
                _check_metadata_hashes(catalog, checkpoint.info["dataset"])
                if sha256_file(checkpoint.path) != checkpoint.best["weights_sha256"]:
                    raise EvaluationError("Файл весов изменился во время оценки.")
                metrics, roc, pr = calculate_metrics(
                    [config.CLASS_TO_INDEX[row["actual"]] for row in rows],
                    [config.CLASS_TO_INDEX[row["predicted"]] for row in rows],
                    [row["p_crack"] for row in rows], loss,
                )
                return experiment.complete(metrics, rows, roc, pr, batch_sizes)
            except (DatasetError, ModelError, EvaluationError, OSError, RuntimeError, ValueError) as error:
                experiment.fail(str(error))
                raise EvaluationError(str(error)) from error
    except LeaseBusy as error:
        raise EvaluationError("Оценка уже запущена для этого рабочего каталога.") from error


def _evaluation_settings(checkpoint: Checkpoint, selection: TestSelection, device: str) -> dict:
    return {
        "training_run_id": checkpoint.run_id,
        "best_epoch": checkpoint.best["epoch"],
        "weights_path": checkpoint.best["weights"],
        "weights_sha256": checkpoint.best["weights_sha256"],
        "architecture": checkpoint.info["architectural_name"],
        "dataset": checkpoint.info["dataset"],
        "split": "test", "sources": selection.sources, "classes": selection.counts,
        "groups": selection.groups, "class_to_index": config.CLASS_TO_INDEX,
        "batch_size": checkpoint.settings.batch_size, "device": device, "num_workers": 0,
        "augment": False, "shuffle": False, "drop_last": False, "decision": "argmax",
        "preprocessing": checkpoint.info["preprocessing"], "normalization": checkpoint.info["normalization"],
        "validation": checkpoint.validation,
        "versions": {
            "python": platform.python_version(), "pytorch": str(torch.__version__),
            "torchvision": torchvision.__version__, "pillow": PIL.__version__,
            "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        },
    }
