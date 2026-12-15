"""Загрузка проверенных PNG из текущих выборок проекта."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import error as StructError

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, get_worker_info
from torch.utils.data import Dataset as TorchDataset
from torchvision import transforms
from torchvision.transforms import functional

import config
from config import TrainingConfig
from src.dataset import Dataset, DatasetError
from src.split import DatasetSplitter, SplitInspection


class TrainAugmentation:
    def __init__(self, seed: int) -> None:
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, image: Image.Image) -> Image.Image:
        # В отдельных процессах RNG уже инициализируется DataLoader.
        generator = self.generator if get_worker_info() is None else None
        horizontal, vertical, brightness, contrast = torch.rand(
            4, generator=generator,
        ).tolist()
        if horizontal < config.HORIZONTAL_FLIP_PROBABILITY:
            image = functional.hflip(image)
        if vertical < config.VERTICAL_FLIP_PROBABILITY:
            image = functional.vflip(image)
        image = functional.adjust_brightness(
            image, 1 + (2 * brightness - 1) * config.BRIGHTNESS_JITTER,
        )
        return functional.adjust_contrast(
            image, 1 + (2 * contrast - 1) * config.CONTRAST_JITTER,
        )


def _tensor_steps() -> list:
    return [
        transforms.PILToTensor(),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]


def train_transform(
    *, augment: bool = config.DEFAULT_AUGMENTATION,
    seed: int = config.RANDOM_SEED,
) -> transforms.Compose:
    steps = [TrainAugmentation(seed)] if augment else []
    return transforms.Compose([*steps, *_tensor_steps()])


def validation_transform() -> transforms.Compose:
    return transforms.Compose(_tensor_steps())


def test_transform() -> transforms.Compose:
    return transforms.Compose(_tensor_steps())


@dataclass(frozen=True)
class ImageSample:
    image_id: str
    path: Path
    digest: str
    class_index: int


class PreparedImageDataset(TorchDataset):
    def __init__(
        self, samples: list[ImageSample], transform: transforms.Compose,
        *, include_image_id: bool = False,
    ) -> None:
        self.samples = tuple(samples)
        self.transform = transform
        self.include_image_id = include_image_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int,
    ) -> tuple[Tensor, int] | tuple[Tensor, int, str]:
        sample = self.samples[index]
        try:
            content = sample.path.read_bytes()
        except OSError as error:
            message = f"Не удалось прочитать PNG для фото {sample.image_id}."
            raise DatasetError(message) from error
        if sha256(content).hexdigest() != sample.digest:
            raise DatasetError(
                f"PNG для фото {sample.image_id} изменён или повреждён."
            )
        try:
            with Image.open(BytesIO(content)) as image:
                if image.format != "PNG" or image.mode != "RGB" or (
                    image.size != (config.IMAGE_SIZE, config.IMAGE_SIZE)
                ):
                    raise DatasetError(
                        f"Фото {sample.image_id} должно быть RGB PNG "
                        f"размером {config.IMAGE_SIZE} × {config.IMAGE_SIZE}."
                    )
                image.load()
                tensor = self.transform(image)
        except (
            OSError, SyntaxError, ValueError, EOFError, StructError,
            Image.DecompressionBombError,
        ) as error:
            message = f"Не удалось декодировать PNG фото {sample.image_id}."
            raise DatasetError(message) from error
        if self.include_image_id:
            return tensor, sample.class_index, sample.image_id
        return tensor, sample.class_index


def create_datasets(
    catalog: Dataset, settings: TrainingConfig = TrainingConfig(),
    *, include_image_id: bool = False, splits: tuple[str, ...] = config.SPLIT_NAMES,
    inspection: SplitInspection | None = None,
) -> dict[str, PreparedImageDataset]:
    settings.validate()
    if inspection is None:
        inspection = DatasetSplitter(catalog).require_current_inspection()
    elif inspection.status.code != "current":
        raise DatasetError("Для загрузчиков требуется актуальное разделение.")
    samples = {name: [] for name in splits}
    for photo in inspection.readiness.eligible:
        record = photo.record
        split = inspection.assignments[record.image_id]
        if split not in samples:
            continue
        samples[split].append(ImageSample(
            record.image_id, catalog.processed_path(record),
            photo.processed_hash, config.CLASS_TO_INDEX[record.label],
        ))
    transform_for = {
        "train": lambda: train_transform(augment=settings.augment, seed=settings.seed),
        "validation": validation_transform,
        "test": test_transform,
    }
    datasets = {}
    for name, images in samples.items():
        if not images:
            raise DatasetError(f"Выборка {name} пуста.")
        datasets[name] = PreparedImageDataset(
            images, transform_for[name](), include_image_id=include_image_id,
        )
    return datasets


def create_dataloaders(
    datasets: dict[str, PreparedImageDataset],
    settings: TrainingConfig = TrainingConfig(),
    *, splits: tuple[str, ...] = config.SPLIT_NAMES,
) -> dict[str, DataLoader]:
    settings.validate()
    loaders = {}
    for name in splits:
        dataset = datasets.get(name)
        if dataset is None or len(dataset) == 0:
            raise DatasetError(f"Выборка {name} пуста или отсутствует.")
        generator = torch.Generator().manual_seed(
            settings.seed + config.SPLIT_NAMES.index(name),
        )
        loaders[name] = DataLoader(
            dataset, batch_size=settings.batch_size, shuffle=name == "train",
            num_workers=settings.num_workers, drop_last=False,
            generator=generator,
        )
    return loaders


@dataclass(frozen=True)
class LoaderCheck:
    images: int
    batches: int
    batch_shape: tuple[int, ...] | None


def check_dataloaders(
    loaders: dict[str, DataLoader], *, include_test_batch: bool = False,
) -> dict[str, LoaderCheck]:
    """Проверить один батч. Чтение Test разрешено на искусственном наборе."""
    checked = {}
    for name in config.SPLIT_NAMES:
        loader = loaders.get(name)
        if loader is None or len(loader) == 0 or len(loader.dataset) == 0:
            raise DatasetError(f"Загрузчик {name} пуст или отсутствует.")
        count = len(loader.dataset)
        batch_size = loader.batch_size
        expected_batches = (
            (count + batch_size - 1) // batch_size if batch_size else 0
        )
        if len(loader) != expected_batches:
            raise DatasetError(f"Некорректное число батчей для {name}.")
        shape = None
        if name != "test" or include_test_batch is True:
            images, labels, *_ = next(iter(loader))
            expected = min(batch_size, count)
            size = config.IMAGE_SIZE
            shape = tuple(images.shape)
            if (
                shape != (expected, 3, size, size)
                or images.dtype != torch.float32
                or not bool(torch.isfinite(images).all())
                or labels.dtype != torch.long
                or tuple(labels.shape) != (expected,)
                or bool(((labels < 0) | (labels >= config.NUM_CLASSES)).any())
            ):
                raise DatasetError(f"Некорректные данные в батче {name}.")
        checked[name] = LoaderCheck(count, len(loader), shape)
    return checked
