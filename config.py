"""Пути и общие параметры ConcreteCrackDetection."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

PROJECT_NAME = "ConcreteCrackDetection"
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
METADATA_CSV = METADATA_DIR / "dataset.csv"
PREPROCESSING_CSV = METADATA_DIR / "preprocessing.csv"
SPLIT_STATE = METADATA_DIR / "split_state.json"
MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
REPORTS_DIR = PROJECT_ROOT / "reports"
BASELINE_TRAINING_RUN = "20261214T155056Z-02714623ec0e4e90b1fe08e031c1b201"
BASELINE_MODEL_SHA256 = "360f238e2aa8c039a9f0ae125f2ba92deda220646735700990c92a8c6aa8990d"

WORKSPACE_DIRECTORIES = (
    RAW_DIR,
    PROCESSED_DIR,
    METADATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
)

CLASS_TO_INDEX = {"no_crack": 0, "crack": 1}
NUM_CLASSES = len(CLASS_TO_INDEX)
UNCLASSIFIED_LABEL = "unclassified"
DATASET_LABELS = (*CLASS_TO_INDEX, UNCLASSIFIED_LABEL)

DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 0.001
IMAGE_SIZE = 224
MODEL_ARCHITECTURE = "MobileNetV3 Small"
DEFAULT_DEVICE = "cpu"
DEVICES = ("cpu", "cuda")
FROZEN_FEATURES = "frozen_features"
FINE_TUNING = "fine_tuning"
TRANSFER_MODES = (FROZEN_FEATURES, FINE_TUNING)
OPTIMIZER_NAME = "Adam"
LOSS_NAME = "CrossEntropyLoss"
DEFAULT_NUM_WORKERS = 0
DEFAULT_AUGMENTATION = True
DEFAULT_EARLY_STOPPING = True
DEFAULT_PATIENCE = 3
DEFAULT_MIN_DELTA = 0.0001
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HORIZONTAL_FLIP_PROBABILITY = 0.5
VERTICAL_FLIP_PROBABILITY = 0.15
BRIGHTNESS_JITTER = 0.10
CONTRAST_JITTER = 0.10
MIN_IMAGE_SIDE = 128
MIN_CLASS_SHARE = 0.30
RANDOM_SEED = 42
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_PERCENTAGES = (70.0, 15.0, 15.0)


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    epochs: int = DEFAULT_EPOCHS
    seed: int = RANDOM_SEED
    device: str = DEFAULT_DEVICE
    transfer_mode: str = FROZEN_FEATURES
    augment: bool = DEFAULT_AUGMENTATION
    num_workers: int = DEFAULT_NUM_WORKERS
    early_stopping: bool = DEFAULT_EARLY_STOPPING
    patience: int = DEFAULT_PATIENCE
    min_delta: float = DEFAULT_MIN_DELTA

    def validate(self) -> None:
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Размер батча должен быть целым числом от 1.")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("Число эпох должно быть целым числом от 1.")
        rate = self.learning_rate
        try:
            valid_rate = (
                type(rate) in (int, float) and isfinite(rate) and rate > 0
            )
        except OverflowError:
            valid_rate = False
        if not valid_rate:
            raise ValueError("Learning rate должен быть конечным числом > 0.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64 - 2:
            raise ValueError("Seed вне диапазона генератора PyTorch.")
        if self.device not in DEVICES:
            raise ValueError("Выберите устройство CPU или CUDA.")
        if self.transfer_mode not in TRANSFER_MODES:
            raise ValueError("Неизвестный режим Transfer Learning.")
        if type(self.augment) is not bool:
            raise ValueError("Аугментация должна быть включена или выключена.")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("Число процессов загрузки должно быть целым ≥ 0.")
        if type(self.early_stopping) is not bool:
            raise ValueError("Укажите, включена ли ранняя остановка.")
        if type(self.patience) is not int or self.patience < 1:
            raise ValueError("Patience должен быть целым числом от 1.")
        delta = self.min_delta
        try:
            valid_delta = (
                type(delta) in (int, float) and isfinite(delta) and delta >= 0
            )
        except OverflowError:
            valid_delta = False
        if not valid_delta:
            raise ValueError("Min delta должен быть конечным числом ≥ 0.")


def ensure_project_directories() -> None:
    """Создать рабочие каталоги, если их ещё нет."""
    for directory in WORKSPACE_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
