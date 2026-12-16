"""Конфигурация и загрузка модели классификации."""

from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from threading import Lock, RLock
from urllib.parse import urlparse
from urllib.request import urlopen

import torch
from torch import Tensor, nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

import config
from config import TrainingConfig
from src.storage import atomic_output

TORCH_RNG_LOCK = RLock()
_DOWNLOAD_LOCK = Lock()


class ModelError(Exception):
    """Ошибка создания модели или выбора устройства."""


@dataclass(frozen=True)
class LocalWeights:
    expected: Path
    found: Path | None


@dataclass(frozen=True)
class ImageNetStatus:
    expected: Path
    path: Path | None
    url: str
    sha256: str | None
    error: str = ""
    missing: bool = False


def imagenet_source() -> str:
    return MobileNet_V3_Small_Weights.DEFAULT.url


def _weight_filename() -> str:
    return Path(urlparse(imagenet_source()).path).name


def local_imagenet_weights(directory: Path | None = None) -> LocalWeights:
    filename = _weight_filename()
    expected = (directory or config.PRETRAINED_DIR) / filename
    candidates = [expected]
    if directory is None:
        candidates.append(Path(torch.hub.get_dir()) / "checkpoints" / filename)
    found = next((path for path in candidates if path.is_file()), None)
    return LocalWeights(expected, found)


def _checked_weight_digest(content: bytes) -> str:
    expected_hash = Path(_weight_filename()).stem.rsplit("-", 1)[-1]
    digest = sha256(content).hexdigest()
    if not digest.startswith(expected_hash):
        raise ModelError("SHA-256 файла не совпадает с весами ImageNet.")
    return digest


def imagenet_status(directory: Path | None = None) -> ImageNetStatus:
    directory = config.PRETRAINED_DIR if directory is None else directory
    candidates = [local_imagenet_weights(directory)]
    if directory == config.PRETRAINED_DIR:
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        candidates.append(local_imagenet_weights(cache))
    error = ""
    expected = candidates[0].expected
    for candidate in candidates:
        if candidate.found is None:
            continue
        try:
            digest = _checked_weight_digest(candidate.found.read_bytes())
        except (OSError, ModelError) as problem:
            error = f"Файл {candidate.found.name}: {problem}"
        else:
            return ImageNetStatus(expected, candidate.found, imagenet_source(), digest)
    return ImageNetStatus(
        expected, None, imagenet_source(), None,
        error or "Локальные веса ImageNet отсутствуют.", missing=not error,
    )


def download_imagenet_weights(directory: Path | None = None) -> ImageNetStatus:
    """Загрузить только официальный файл, если нет валидной локальной копии."""
    directory = config.PRETRAINED_DIR if directory is None else directory
    with _DOWNLOAD_LOCK:
        status = imagenet_status(directory)
        if status.path is not None:
            return status
        # Официальный файл занимает около 10 МБ. Ограничиваем чтение ответа.
        limit = 20 * 1024 * 1024
        try:
            with urlopen(status.url, timeout=20) as response:
                content = response.read(limit + 1)
        except (HTTPException, OSError) as error:
            raise ModelError(
                "Не удалось скачать веса ImageNet. Проверьте интернет или "
                f"поместите официальный файл в {status.expected}. ({error})"
            ) from error
        if len(content) > limit:
            raise ModelError("Ответ сервера превышает ожидаемый размер весов ImageNet.")
        digest = _checked_weight_digest(content)
        try:
            with atomic_output(status.expected, binary=True) as stream:
                stream.write(content)
        except OSError as error:
            raise ModelError(f"Не удалось сохранить веса в {status.expected}.") from error
        return ImageNetStatus(status.expected, status.expected, status.url, digest)


def _load_imagenet_weights(
    network: nn.Module, path: Path, expected_digest: str | None = None,
) -> None:
    try:
        content = path.read_bytes()
        digest = _checked_weight_digest(content)
        if expected_digest is not None and digest != expected_digest:
            raise ModelError("Файл весов ImageNet изменился после проверки.")
        state = torch.load(
            BytesIO(content), map_location="cpu", weights_only=True,
        )
        network.load_state_dict(state, strict=True)
    except (
        OSError, RuntimeError, ValueError, TypeError, EOFError,
        UnpicklingError,
    ) as error:
        message = f"Не удалось прочитать локальные веса ImageNet {path.name}."
        raise ModelError(message) from error


def cuda_available() -> bool:
    return torch.cuda.is_available()


def resolve_device(requested: str = config.DEFAULT_DEVICE) -> torch.device:
    if requested not in config.DEVICES:
        raise ModelError("Поддерживаются устройства CPU и CUDA.")
    if requested == "cuda" and not cuda_available():
        raise ModelError("CUDA недоступна. Выберите CPU для этой среды.")
    return torch.device(requested)


class CrackClassifier(nn.Module):
    def __init__(self, network: nn.Module, initialization: str) -> None:
        super().__init__()
        self.network = network
        self.initialization = initialization
        self.transfer_mode = config.FINE_TUNING

    @property
    def features(self) -> nn.Module:
        return self.network.features

    @property
    def classifier(self) -> nn.Sequential:
        return self.network.classifier

    def freeze_features(self) -> None:
        self.features.requires_grad_(False)
        self.classifier.requires_grad_(True)
        self.transfer_mode = config.FROZEN_FEATURES
        self.train(self.training)

    def unfreeze(self) -> None:
        self.requires_grad_(True)
        self.transfer_mode = config.FINE_TUNING
        self.train(self.training)

    def train(self, mode: bool = True) -> "CrackClassifier":
        super().train(mode)
        if self.transfer_mode == config.FROZEN_FEATURES:
            # requires_grad не защищает накопленные буферы BatchNorm.
            self.features.eval()
        return self

    def forward(self, images: Tensor) -> Tensor:
        return self.network(images)


def create_model(
    settings: TrainingConfig = TrainingConfig(), *, pretrained: bool = True,
    weights_directory: Path | None = None, weights: ImageNetStatus | None = None,
) -> CrackClassifier:
    settings.validate()
    if type(pretrained) is not bool:
        raise ModelError("Укажите режим инициализации модели явно.")
    device = resolve_device(settings.device)
    if pretrained:
        weights = weights if weights is not None else imagenet_status(weights_directory)
        if weights.path is None:
            raise ModelError(f"{weights.error} {weights.expected}")

    # Инициализация на CPU сохраняет состояние генератора вызывающего кода.
    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings.seed)
        network = mobilenet_v3_small(weights=None)
        if pretrained and weights is not None and weights.path is not None:
            _load_imagenet_weights(network, weights.path, weights.sha256)
        in_features = network.classifier[-1].in_features
        network.classifier[-1] = nn.Linear(in_features, config.NUM_CLASSES)

    model = CrackClassifier(network, "imagenet" if pretrained else "random")
    if settings.transfer_mode == config.FROZEN_FEATURES:
        model.freeze_features()
    return model.to(device)


def logits_to_probabilities(logits: Tensor) -> Tensor:
    if logits.ndim < 1 or logits.shape[-1] != config.NUM_CLASSES:
        raise ModelError("Ожидаются два логита для каждого изображения.")
    return torch.softmax(logits, dim=-1)


@dataclass(frozen=True)
class ModelInfo:
    architecture: str
    classes: int
    parameters: int
    trainable: int
    frozen: int
    initialization: str
    transfer_mode: str
    device: str


def model_info(model: CrackClassifier) -> ModelInfo:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    return ModelInfo(
        config.MODEL_ARCHITECTURE, model.classifier[-1].out_features,
        total, trainable, total - trainable, model.initialization,
        model.transfer_mode, str(next(model.parameters()).device),
    )


@dataclass(frozen=True)
class ArchitectureCheck:
    info: ModelInfo
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    shapes_valid: bool
    finite_logits: bool
    finite_probabilities: bool
    probabilities_valid: bool
    classes_valid: bool
    parameters_valid: bool

    @property
    def passed(self) -> bool:
        return all((
            self.shapes_valid, self.finite_logits, self.finite_probabilities,
            self.probabilities_valid, self.classes_valid,
            self.parameters_valid,
        ))


def check_architecture(
    settings: TrainingConfig = TrainingConfig(),
) -> ArchitectureCheck:
    model = create_model(settings, pretrained=False).eval()
    info = model_info(model)
    size = config.IMAGE_SIZE
    generator = torch.Generator().manual_seed(settings.seed)
    inputs = torch.rand((2, 3, size, size), generator=generator)
    inputs = inputs.to(info.device)
    with torch.inference_mode():
        logits = model(inputs)
        valid_shape = logits.shape == (2, config.NUM_CLASSES)
        finite_logits = bool(torch.isfinite(logits).all())
        finite_probabilities = probabilities_valid = False
        if valid_shape:
            probabilities = logits_to_probabilities(logits)
            sums = probabilities.sum(dim=-1)
            finite_probabilities = bool(torch.isfinite(probabilities).all())
            probabilities_valid = torch.allclose(sums, torch.ones_like(sums))

    features = sum(param.numel() for param in model.features.parameters())
    expected_frozen = (
        features if settings.transfer_mode == config.FROZEN_FEATURES else 0
    )
    parameters_valid = (
        info.trainable > 0 and info.frozen == expected_frozen
        and info.parameters == info.trainable + info.frozen
    )
    classes_valid = (
        config.CLASS_TO_INDEX == {"no_crack": 0, "crack": 1}
        and info.classes == 2
    )
    return ArchitectureCheck(
        info, tuple(inputs.shape), tuple(logits.shape),
        inputs.shape == (2, 3, size, size) and valid_shape,
        finite_logits, finite_probabilities, probabilities_valid,
        classes_valid, parameters_valid,
    )
