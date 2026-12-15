"""Локальное распознавание пользовательских фотографий без записи файлов."""

import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from threading import Lock
from time import perf_counter

from PIL import Image, ImageOps
import torch

import config
from src.data_loader import test_transform
from src.dataset import Dataset, IMAGE_FORMATS
from src.evaluation import Checkpoint, inspect_checkpoint, load_saved_model
from src.model import logits_to_probabilities, resolve_device
from src.preprocessing import IMAGE_READ_ERRORS, prepare_image, processing_parameters
from src.training_artifacts import sha256_file

MAX_FILES = 12
MAX_FILE_MIB = 12
MAX_BATCH_MIB = 48
MIB = 1024 * 1024
MAX_SIDE = 8192
MAX_PIXELS = 16_000_000
PREVIEW_SIDE = 640
CLASSES = tuple(config.CLASS_TO_INDEX)


class PredictionError(Exception):
    """Некорректное фото или невозможность выполнить распознавание."""


@dataclass(frozen=True)
class Photo:
    filename: str
    format: str = ""
    original_size: tuple[int, int] | None = None
    processed_size: tuple[int, int] | None = None
    preview: bytes = b""
    processed: bytes = b""
    tensor: torch.Tensor | None = None
    preparation_seconds: float | None = None
    error: str = ""

    def warnings(self, min_side: int) -> tuple[str, ...]:
        if self.original_size is not None and min(self.original_size) < min_side:
            return (f"Короткая сторона меньше {min_side} пикселей.",)
        return ()


@dataclass(frozen=True)
class Prediction:
    photo: Photo
    label: str | None = None
    scores: tuple[float, float] | None = None
    inference_seconds: float | None = None
    error: str = ""


@dataclass(frozen=True)
class PredictionBatch:
    run_id: str
    epoch: int
    model_sha256: str
    device: str
    min_side: int
    model_load_seconds: float | None
    results: tuple[Prediction, ...]


def _encoded(image: Image.Image, file_format: str, **options) -> bytes:
    with BytesIO() as output:
        image.save(output, format=file_format, **options)
        return output.getvalue()


def _prepare_photo(filename: str, content: bytes) -> Photo:
    started = perf_counter()
    if not content:
        raise PredictionError("Файл пуст.")
    if len(content) > MAX_FILE_MIB * MIB:
        raise PredictionError(f"Размер файла превышает {MAX_FILE_MIB} МиБ.")
    expected = IMAGE_FORMATS.get(Path(filename).suffix.lower())
    if expected is None:
        raise PredictionError("Поддерживаются только файлы JPG, JPEG и PNG.")
    try:
        with Image.open(BytesIO(content), formats=("JPEG", "PNG")) as image:
            actual_format = image.format
            if actual_format != expected:
                raise PredictionError("Фактический формат не соответствует расширению файла.")
            width, height = image.size
            if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE) or width * height > MAX_PIXELS:
                raise PredictionError(
                    f"Разрешение превышает допустимый предел: {MAX_SIDE} пикселей "
                    f"по стороне и {MAX_PIXELS // 1_000_000} Мп на кадр."
                )
            if getattr(image, "is_animated", False):
                raise PredictionError("Для распознавания нужен один неподвижный кадр.")
            image.verify()

        # После verify изображение нужно открыть заново. Полное декодирование
        # проверяет ошибки, которые не обнаруживаются при чтении заголовка.
        with Image.open(BytesIO(content), formats=("JPEG", "PNG")) as image:
            image.load()
            prepared = prepare_image(image)
            ImageOps.exif_transpose(image, in_place=True)
            image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.Resampling.LANCZOS)
            if "A" in image.getbands() or "transparency" in image.info:
                background = Image.new("RGBA", image.size, (255, 255, 255, 255))
                preview = Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
            else:
                preview = image.convert("RGB")
    except IMAGE_READ_ERRORS as error:
        raise PredictionError("Файл повреждён или его не удалось прочитать как JPEG или PNG.") from error

    tensor = test_transform()(prepared).unsqueeze(0)
    return Photo(
        filename=filename, format=actual_format, original_size=(width, height),
        processed_size=prepared.size, preview=_encoded(preview, "JPEG", quality=87),
        processed=_encoded(prepared, "PNG"), tensor=tensor,
        preparation_seconds=perf_counter() - started,
    )


def prepare_uploads(uploads: list[tuple[str, bytes]]) -> tuple[Photo, ...]:
    if len(uploads) > MAX_FILES:
        raise PredictionError(f"За один раз можно выбрать до {MAX_FILES} файлов.")
    total = 0
    prepared = []
    for filename, content in uploads:
        try:
            if len(content) <= MAX_FILE_MIB * MIB:
                if total + len(content) > MAX_BATCH_MIB * MIB:
                    raise PredictionError(f"Файл превышает оставшийся лимит пакета в {MAX_BATCH_MIB} МиБ.")
                total += len(content)
            prepared.append(_prepare_photo(filename, content))
        except PredictionError as error:
            prepared.append(Photo(filename, error=str(error)))
    return tuple(prepared)


def prediction_checkpoint(catalog: Dataset, run_id: str) -> Checkpoint:
    checkpoint = inspect_checkpoint(catalog, run_id)
    saved = checkpoint.info.get("preprocessing")
    min_side = saved.get("min_side") if isinstance(saved, dict) else None
    if type(min_side) is not int or min_side < 1 or saved != processing_parameters(min_side):
        raise PredictionError("Параметры обработки контрольной точки несовместимы с распознаванием.")
    return checkpoint


def _predict_photo(model, photo: Photo, device: torch.device) -> Prediction:
    if photo.error:
        return Prediction(photo, error=photo.error)
    if photo.tensor is None:
        return Prediction(photo, error="Фото не подготовлено к распознаванию.")
    started = perf_counter()
    try:
        with torch.inference_mode():
            logits = model(photo.tensor.to(device))
            if logits.shape != (1, len(CLASSES)) or not torch.isfinite(logits).all().item():
                raise PredictionError("Модель вернула некорректные оценки классов.")
            index = logits.argmax(dim=1).item()
            scores = tuple(logits_to_probabilities(logits)[0].tolist())
        return Prediction(photo, CLASSES[index], scores, perf_counter() - started)
    except (RuntimeError, PredictionError) as error:
        return Prediction(photo, error=f"Ошибка распознавания: {error}")


class PredictionService:
    """Одна контрольная точка в памяти на процесс Streamlit."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._cache = None

    def recognize(
        self, catalog: Dataset, run_id: str, photos: tuple[Photo, ...], *,
        device: str = config.DEFAULT_DEVICE, expected_sha256: str | None = None,
        progress=None,
    ) -> PredictionBatch:
        if not photos or all(photo.error for photo in photos):
            raise PredictionError("Добавьте хотя бы одну пригодную фотографию.")
        if not self._lock.acquire(blocking=False):
            raise PredictionError("Распознавание уже выполняется. Дождитесь его завершения.")
        try:
            target = resolve_device(device)
            # Метаданные и содержимое файла сверяются и при попадании в кэш.
            checkpoint = prediction_checkpoint(catalog, run_id)
            digest = checkpoint.best["weights_sha256"]
            if expected_sha256 is not None and digest != expected_sha256:
                raise PredictionError("Выбранная контрольная точка изменилась. Проверьте модель и повторите запуск.")
            key = (checkpoint.path, digest, str(target), checkpoint.settings)
            load_seconds = None
            if self._cache is None or self._cache[0] != key:
                self._cache = None
                started = perf_counter()
                model, state = load_saved_model(checkpoint, device)
                load_seconds = perf_counter() - started
                self._cache = (key, model, state)
            _, model, state = self._cache
            model.eval()
            results = []
            for index, photo in enumerate(photos, 1):
                results.append(_predict_photo(model, photo, target))
                if progress is not None:
                    progress(index, len(photos))
            if any(not torch.equal(value.cpu(), state[name]) for name, value in model.state_dict().items()):
                raise PredictionError("Параметры модели изменились во время распознавания.")
            if sha256_file(checkpoint.path) != digest:
                raise PredictionError("Файл весов изменился во время распознавания.")
            return PredictionBatch(
                run_id, checkpoint.best["epoch"], digest, str(target),
                checkpoint.info["preprocessing"]["min_side"], load_seconds, tuple(results),
            )
        except BaseException:
            self._cache = None
            raise
        finally:
            self._lock.release()


CSV_COLUMNS = (
    "model_run_id", "model_epoch", "model_sha256", "device", "filename", "format",
    "original_width", "original_height", "processed_width", "processed_height",
    "class", "softmax_no_crack", "softmax_crack", "preparation_seconds",
    "inference_seconds", "warnings", "error",
)


def _spreadsheet_text(text: str) -> str:
    if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def prediction_csv(batch: PredictionBatch) -> bytes:
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(CSV_COLUMNS)
    for item in batch.results:
        photo = item.photo
        writer.writerow((
            batch.run_id, batch.epoch, batch.model_sha256, batch.device,
            _spreadsheet_text(photo.filename), photo.format,
            *(photo.original_size or (None, None)), *(photo.processed_size or (None, None)),
            item.label, *(item.scores or (None, None)), photo.preparation_seconds,
            item.inference_seconds, " | ".join(photo.warnings(batch.min_side)),
            _spreadsheet_text(item.error),
        ))
    return output.getvalue().encode("utf-8-sig")


prediction_service = PredictionService()
