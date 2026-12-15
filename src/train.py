"""Обучение и управление одним локальным экспериментом."""

import atexit
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
import platform
from threading import Event, Lock, Thread
from time import monotonic
import traceback

import PIL
import torch
import torchvision
from torch import nn

import config
from config import TrainingConfig
from src.data_loader import create_dataloaders, create_datasets
from src.dataset import Dataset, DatasetError
from src.model import (
    TORCH_RNG_LOCK, ModelError, create_model, imagenet_status, resolve_device,
)
from src.split import DatasetSplitter, SplitInspection
from src.storage import LeaseBusy, file_lease
from src.training_artifacts import Experiment, history, sha256_file

TRAINING_SPLITS = ("train", "validation")


class TrainingError(Exception):
    """Эксперимент не может быть запущен или продолжен."""


class TrainingBusy(TrainingError):
    """Другой эксперимент уже занимает рабочий каталог."""


class _Stopped(Exception):
    pass


def _check_stop(stop: Event) -> None:
    if stop.is_set():
        raise _Stopped


@dataclass(frozen=True)
class Readiness:
    inspection: SplitInspection
    counts: dict[str, int]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def check_readiness(catalog: Dataset) -> Readiness:
    inspection = DatasetSplitter(catalog).inspect()
    status = inspection.status
    assigned = Counter(inspection.assignments.values())
    counts = {name: assigned[name] for name in TRAINING_SPLITS}
    errors = []
    if status.code != "current":
        errors.append("Для обучения требуется актуальное разделение выборок.")
        errors.extend(status.reasons or inspection.readiness.reasons)
    warnings = []
    if inspection.readiness.counts["excluded"]:
        warnings.append("В наборе есть исключённые записи. Проверьте отчёт разделения.")
    return Readiness(inspection, counts, tuple(errors), tuple(warnings))


def _metadata_hashes(catalog: Dataset) -> dict[str, str]:
    def relative(path):
        return path.relative_to(config.PROJECT_ROOT)

    paths = (config.METADATA_CSV, config.PREPROCESSING_CSV, config.SPLIT_STATE)
    paths = tuple(relative(path) for path in paths)
    visual_audit = relative(config.METADATA_DIR) / "split_visual_audit.json"
    if (catalog.root / visual_audit).is_file():
        paths = (*paths, visual_audit)
    return {
        path.as_posix(): sha256_file(catalog.storage_path(catalog.root / path))
        for path in paths if (catalog.root / path).is_file()
    }


@dataclass
class EpochTotals:
    images: int = 0
    loss_sum: float = 0.0
    true_positive: int = 0
    true_negative: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def add(self, loss: float, logits: torch.Tensor, labels: torch.Tensor) -> None:
        positive = config.CLASS_TO_INDEX["crack"]
        predicted = logits.detach().argmax(dim=1) == positive
        actual = labels == positive
        self.images += labels.numel()
        self.loss_sum += loss * labels.numel()
        tn, fp, fn, tp = torch.bincount(
            actual.to(torch.long) * 2 + predicted.to(torch.long), minlength=4,
        ).tolist()
        self.true_positive += tp
        self.true_negative += tn
        self.false_positive += fp
        self.false_negative += fn

    def metrics(self) -> dict:
        if not self.images:
            raise TrainingError("Выборка пуста. Метрики эпохи не рассчитаны.")
        tp, tn = self.true_positive, self.true_negative
        fp, fn = self.false_positive, self.false_negative
        return {
            "images": self.images,
            "loss": self.loss_sum / self.images,
            "accuracy": (tp + tn) / self.images,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }


@dataclass
class EarlyStopping:
    patience: int
    min_delta: float
    enabled: bool = True
    best: float | None = None
    waiting: int = 0

    def observe(self, loss: float) -> tuple[bool, bool]:
        improved = self.best is None or self.best - loss > self.min_delta
        if improved:
            self.best, self.waiting = loss, 0
        else:
            self.waiting += 1
        return improved, self.enabled and self.waiting >= self.patience


@contextmanager
def _batch_rng(device: torch.device, seed: int):
    # Dropout использует генератор устройства. Локальный seed батча и
    # восстановление RNG отделяют обучение от диагностики архитектуры.
    cuda_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.manual_seed(seed)
        yield


def run_epoch(model, loader, criterion, device, stop, progress, *, optimizer=None, seed=0):
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()
    totals = EpochTotals()
    grad_context = torch.enable_grad() if training else torch.inference_mode()
    with grad_context:
        for step, (images, labels) in enumerate(loader, 1):
            _check_stop(stop)
            progress(step)
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
                with _batch_rng(device, (seed + step) % (2**64)):
                    logits = model(images)
            else:
                logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise TrainingError("Loss содержит NaN или Inf. Обучение остановлено.")
            if training:
                loss.backward()
                optimizer.step()
            totals.add(loss.detach().item(), logits, labels)
            _check_stop(stop)
    return totals.metrics()


def _experiment_info(settings: TrainingConfig, diagnostic: bool) -> dict:
    return {
        "architectural_name": config.MODEL_ARCHITECTURE,
        "purpose": "diagnostic" if diagnostic else "training",
        "class_to_index": config.CLASS_TO_INDEX,
        "normalization": {"mean": config.IMAGENET_MEAN, "std": config.IMAGENET_STD},
        "settings": asdict(settings), "optimizer": config.OPTIMIZER_NAME,
        "loss": config.LOSS_NAME,
        "versions": {
            "python": platform.python_version(), "pytorch": torch.__version__,
            "torchvision": torchvision.__version__, "pillow": PIL.__version__,
            "cuda": torch.version.cuda,
        },
    }


@dataclass(frozen=True)
class Progress:
    epoch: int = 0
    phase: str = "preparing"
    batch: int = 0
    batches: int = 0
    done: int = 0
    total: int = 0


@dataclass
class TrainingJob:
    experiment: Experiment
    settings: TrainingConfig
    started: float = field(default_factory=monotonic)
    stop: Event = field(default_factory=Event)
    progress: Progress = field(default_factory=Progress)
    thread: Thread | None = None

    @property
    def elapsed(self) -> float:
        return monotonic() - self.started


def _train(catalog: Dataset, job: TrainingJob) -> tuple[str, str]:
    settings, experiment = job.settings, job.experiment
    _check_stop(job.stop)
    before = _metadata_hashes(catalog)
    ready = check_readiness(catalog)
    if ready.errors:
        raise TrainingError(" ".join(ready.errors))
    state = ready.inspection.status.summary
    if state is None or _metadata_hashes(catalog) != before:
        raise TrainingError("Метаданные изменились во время проверки готовности.")
    device = resolve_device(settings.device)
    weights_directory = catalog.root / "models" / "pretrained"
    weights = imagenet_status(weights_directory)
    if weights.path is None:
        raise ModelError(f"{weights.error} Нужен файл {weights.expected}.")
    datasets = create_datasets(
        catalog, settings, splits=TRAINING_SPLITS, inspection=ready.inspection,
    )
    loaders = create_dataloaders(datasets, settings, splits=TRAINING_SPLITS)
    per_epoch = sum(len(loader) for loader in loaders.values())
    total = settings.epochs * per_epoch
    experiment.set_config(
        preprocessing=ready.inspection.readiness.preprocessing_parameters,
        dataset={
            "id": state["dataset_fingerprint"],
            "assignment_fingerprint": state["assignment_fingerprint"],
            "split_settings_fingerprint": state["settings_fingerprint"],
            "split_report": state["report_folder"], "split_mode": state["mode"],
            "counts": ready.counts, "metadata_sha256": before,
        },
        pretrained={
            "weights": "MobileNet_V3_Small_Weights.DEFAULT", "source": weights.url,
            "filename": weights.path.name, "sha256": weights.sha256,
        },
    )
    _check_stop(job.stop)
    model = create_model(settings, weights=weights)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()
    monitor = EarlyStopping(settings.patience, settings.min_delta, settings.early_stopping)
    for epoch in range(1, settings.epochs + 1):
        _check_stop(job.stop)
        started = monotonic()
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"]}
        offset = (epoch - 1) * per_epoch
        for phase, loader in loaders.items():
            count = len(loader)

            def progress(batch):
                job.progress = Progress(epoch, phase, batch, count, offset + batch - 1, total)

            metrics = run_epoch(
                model, loader, criterion, device, job.stop, progress,
                optimizer=optimizer if phase == "train" else None,
                seed=settings.seed + offset,
            )
            offset += count
            row.update({f"{phase}_{name}": value for name, value in metrics.items()})
        _check_stop(job.stop)
        if _metadata_hashes(catalog) != before:
            raise TrainingError("Во время обучения изменились метаданные или выборки.")
        row["duration_seconds"] = monotonic() - started
        improved, early = monitor.observe(row["validation_loss"])
        job.progress = Progress(epoch, "saving", 0, 0, offset, total)
        experiment.finish_epoch(row, model, improved, job.elapsed)
        _check_stop(job.stop)
        if early:
            return "early_stopped", "Validation Loss не улучшался заданное число эпох."
    return "completed", "Выполнено заданное число эпох."


def _owner_file(root: Path) -> Path:
    return root / "reports" / "training" / ".training.lock"


@contextmanager
def _training_lease(path: Path):
    try:
        with file_lease(path) as stream:
            yield stream
    except LeaseBusy as error:
        raise TrainingBusy("В этом каталоге уже запущено обучение.") from error


def _external_run(root: Path) -> str | None:
    path = _owner_file(root)
    if not path.is_file():
        return None
    try:
        with _training_lease(path):
            return None
    except TrainingBusy:
        with path.open("rb") as stream:
            # Маркер начинается со второго байта, вне блокируемого диапазона.
            stream.seek(1)
            return stream.read(80).decode("ascii", errors="replace")


class TrainingManager:
    def __init__(self) -> None:
        self._lock = Lock()
        self._active: TrainingJob | None = None

    def active(self, root: Path) -> TrainingJob | None:
        with self._lock:
            job = self._active
            return job if job is not None and job.experiment.root == root else None

    def start(
        self, catalog: Dataset, settings: TrainingConfig, *, confirmed: bool,
        diagnostic: bool = False,
    ) -> TrainingJob:
        if confirmed is not True:
            raise TrainingError("Подтвердите запуск эксперимента.")
        settings.validate()
        if settings.num_workers != 0:
            raise TrainingError("Для обучения из Streamlit требуется num_workers = 0.")
        if diagnostic and catalog.root == config.PROJECT_ROOT:
            raise TrainingError("Диагностическое обучение требует отдельного каталога.")
        resolve_device(settings.device)
        with self._lock:
            if self._active is not None:
                raise TrainingBusy("В приложении уже запущено обучение.")
            path = catalog.storage_path(_owner_file(catalog.root))
            path.parent.mkdir(parents=True, exist_ok=True)
            lease = _training_lease(path)
            marker = lease.__enter__()
            try:
                experiment = Experiment(catalog.root, _experiment_info(settings, diagnostic))
                # Режим append удерживает резервный байт при записи маркера.
                marker.seek(0)
                marker.truncate(1)
                marker.write(experiment.run_id.encode("ascii"))
                marker.flush()
                job = TrainingJob(experiment, settings)
                job.thread = Thread(
                    target=self._work, args=(catalog, job, lease),
                    name=f"training-{experiment.run_id}", daemon=True,
                )
                self._active = job
                job.thread.start()
            except BaseException:
                self._active = None
                lease.__exit__(None, None, None)
                raise
            return job

    def _work(self, catalog: Dataset, job: TrainingJob, lease) -> None:
        report = job.experiment
        try:
            try:
                status, reason = _train(catalog, job)
            except _Stopped:
                status, reason = "stopped", "Получен запрос безопасной остановки."
            except Exception as error:
                status = "failed"
                reason = f"Ошибка обучения: {error}"
                report.log(traceback.format_exc())
            report.finish(status, reason, job.elapsed)
        finally:
            with self._lock:
                try:
                    lease.__exit__(None, None, None)
                finally:
                    self._active = None

    def stop(self, root: Path, run_id: str) -> bool:
        with self._lock:
            job = self._active
            if job is None or (job.experiment.root, job.experiment.run_id) != (root, run_id):
                return False
            job.stop.set()
            return True

    def history(self, root: Path) -> list[dict]:
        own = self.active(root)
        current = own.experiment.run_id if own is not None else _external_run(root)
        return [
            record | {"status": "interrupted", "reason": "Процесс приложения был прерван."}
            if record["status"] == "running" and record["run_id"] != current else record
            for record in history(root)
        ]

    def shutdown(self) -> None:
        with self._lock:
            job = self._active
            if job is None:
                return
            job.stop.set()
        if job.thread is not None:
            job.thread.join()


training_manager = TrainingManager()
atexit.register(training_manager.shutdown)
