import csv
from hashlib import sha256
from io import BytesIO, StringIO

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest
import torch

from conftest import navigate
import config
from src import data_loader, predict
from src.evaluation import EvaluationError
from src.model import create_model
from src.preprocessing import prepare_image, processing_parameters
from src.storage import write_json
from src.train import _experiment_info
from src.training_artifacts import Experiment, sha256_file


def encoded_image(file_format="PNG", size=(144, 180), mode="RGB", *, orientation=None):
    with Image.new(mode, size, 127) as image, BytesIO() as data:
        if orientation is None:
            image.save(data, format=file_format)
        else:
            exif = image.getexif()
            exif[274] = orientation
            image.save(data, format=file_format, exif=exif)
        return data.getvalue()


@pytest.fixture
def trained_fixture(dataset):
    settings = config.TrainingConfig(epochs=1)
    model = create_model(settings, pretrained=False)
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([0.0, 2.0]))
    info = _experiment_info(settings, diagnostic=True) | {
        "preprocessing": processing_parameters(config.MIN_IMAGE_SIDE),
    }
    experiment = Experiment(dataset.root, info)
    row = {"epoch": 1, "duration_seconds": 1, "learning_rate": settings.learning_rate}
    for role in ("train", "validation"):
        row.update({f"{role}_{name}": value for name, value in {
            "images": 2, "loss": 0.6, "accuracy": 0.5,
            "precision": 0.5, "recall": 1.0, "f1": 2 / 3,
        }.items()})
    experiment.finish_epoch(row, model, True, 1)
    experiment.finish("completed", "Изолированный образец метаданных.", 1)
    return experiment


@pytest.mark.parametrize("name,file_format", [("пример.JPG", "JPEG"), ("sample.jpeg", "JPEG"), ("sample.png", "PNG")])
def test_image_formats(name, file_format):
    photo, = predict.prepare_uploads([(name, encoded_image(file_format))])
    assert photo.filename == name and photo.format == file_format
    assert not photo.error and photo.original_size == (144, 180)
    assert photo.processed_size == (224, 224)
    assert photo.tensor.shape == (1, 3, 224, 224) and photo.tensor.dtype == torch.float32
    assert photo.preparation_seconds >= 0


@pytest.mark.parametrize("name,content,message", [
    ("image.png", b"", "пуст"),
    ("image.png", b"bad file", "повреждён"),
    ("image.gif", encoded_image("GIF"), "только файлы"),
    ("image.png", encoded_image("JPEG"), "не соответствует расширению"),
    ("image.jpg", encoded_image("JPEG")[:-32], "повреждён"),
])
def test_rejects_bad_file_while_processing_other_uploads(name, content, message):
    good, bad, last = predict.prepare_uploads([
        ("first.png", encoded_image()), (name, content), ("last.png", encoded_image()),
    ])
    assert good.tensor is not None and last.tensor is not None
    assert message in bad.error and bad.tensor is None


def test_rejects_animated_png():
    with BytesIO() as stream:
        first = Image.new("RGB", (40, 40), "red")
        second = Image.new("RGB", first.size, "blue")
        first.save(stream, format="PNG", save_all=True, append_images=[second])
        photo, = predict.prepare_uploads([("animation.png", stream.getvalue())])
    assert "неподвижный кадр" in photo.error


def test_file_count_size_and_aggregate_limits(monkeypatch):
    image = encoded_image(size=(2, 2))
    monkeypatch.setattr(predict, "MIB", len(image))
    monkeypatch.setattr(predict, "MAX_FILES", 4)
    monkeypatch.setattr(predict, "MAX_FILE_MIB", 1)
    monkeypatch.setattr(predict, "MAX_BATCH_MIB", 2)
    with pytest.raises(predict.PredictionError, match="до 4"):
        predict.prepare_uploads([("image.png", image)] * 5)
    a, b, c, d = predict.prepare_uploads([
        ("a.png", image + b"!"), ("b.png", image), ("c.png", image), ("d.png", image),
    ])
    assert "Размер файла" in a.error
    assert b.tensor is not None and c.tensor is not None
    assert "лимит пакета" in d.error


def test_decoded_dimensions_limits_and_low_resolution_warning(monkeypatch):
    monkeypatch.setattr(predict, "MAX_SIDE", 180)
    monkeypatch.setattr(predict, "MAX_PIXELS", 19_000)
    side, pixels, small = predict.prepare_uploads([
        ("side.png", encoded_image(size=(181, 2))),
        ("area.png", encoded_image(size=(150, 150))),
        ("small.png", encoded_image(size=(100, 140))),
    ])
    assert "Разрешение" in side.error and "Разрешение" in pixels.error
    assert small.warnings(128) == ("Короткая сторона меньше 128 пикселей.",)
    assert not small.error and not small.warnings(100)


@pytest.mark.parametrize("file_format,mode,orientation", [("JPEG", "L", 6), ("PNG", "RGBA", None)])
def test_exact_preprocessing_equivalence_to_dataset(tmp_path, file_format, mode, orientation):
    source = encoded_image(file_format, (95, 155), mode, orientation=orientation)
    name = "original.jpg" if file_format == "JPEG" else "original.png"
    photo, = predict.prepare_uploads([(name, source)])
    with Image.open(BytesIO(source)) as incoming:
        expected_image = prepare_image(incoming)
    with Image.open(BytesIO(photo.processed)) as processed:
        assert processed.mode == "RGB" and np.array_equal(expected_image, processed)
    with Image.open(BytesIO(photo.preview)) as preview:
        assert preview.mode == "RGB"
        assert preview.size == ((155, 95) if orientation else (95, 155))
    saved = tmp_path / "prepared.png"
    expected_image.save(saved)
    example = data_loader.ImageSample("example", saved, sha256(saved.read_bytes()).hexdigest(), 0)
    expected, _ = data_loader.PreparedImageDataset([example], data_loader.test_transform())[0]
    assert torch.equal(photo.tensor[0], expected)
    gray_padding = (torch.tensor([128.0 / 255] * 3) - torch.tensor(config.IMAGENET_MEAN)) / torch.tensor(config.IMAGENET_STD)
    assert torch.allclose(photo.tensor[0, :, 0, 0], gray_padding, atol=1e-7)


@pytest.mark.parametrize("logits,label", [([2.0, 0.0], "no_crack"), ([0.0, 2.0], "crack"), ([0.0, 0.0], "no_crack")])
def test_argmax_class_mapping_and_softmax(logits, label):
    photo, = predict.prepare_uploads([("frame.png", encoded_image())])
    values = torch.tensor([logits])
    result = predict._predict_photo(lambda tensor: values, photo, torch.device("cpu"))
    assert result.label == label
    assert result.scores == pytest.approx(torch.softmax(values, dim=1)[0].tolist())


def test_batch_scores_cache_integrity_and_csv(dataset, trained_fixture, monkeypatch):
    service = predict.PredictionService()
    run_id = trained_fixture.run_id
    baseline = predict.prediction_checkpoint(dataset, run_id)
    expected_sha = sha256_file(baseline.path)
    real_loader = predict.load_saved_model
    loaded = []

    def checked_loader(*args):
        model, state = real_loader(*args)

        def verify(module, inputs):
            assert not module.training and not torch.is_grad_enabled()
            assert torch.is_inference_mode_enabled()

        model.register_forward_pre_hook(verify)
        loaded.append((model, state))
        return model, state

    monkeypatch.setattr(predict, "load_saved_model", checked_loader)
    files = predict.prepare_uploads([
        ("Бетон.jpeg", encoded_image("JPEG", size=(80, 120))),
        ("=опасный.png", b"broken"), ("другое.png", encoded_image()),
    ])
    progress = []

    def check_progress(index, total):
        progress.append((index, total))
        with pytest.raises(predict.PredictionError, match="уже выполняется"):
            service.recognize(dataset, run_id, files)

    batch = service.recognize(dataset, run_id, files, progress=check_progress)
    assert progress == [(1, 3), (2, 3), (3, 3)]
    first, bad, last = batch.results
    assert first.label == last.label == "crack" and bad.error
    expected_scores = torch.softmax(torch.tensor([0.0, 2.0]), dim=0).tolist()
    assert first.scores == pytest.approx(expected_scores)
    assert sum(first.scores) == pytest.approx(1.0)
    assert first.inference_seconds >= 0
    assert batch.model_load_seconds is not None
    again = service.recognize(dataset, run_id, (files[0],))
    assert len(again.results) == 1 and again.model_load_seconds is None and len(loaded) == 1
    model, state = loaded[0]
    assert all(torch.equal(value, state[name]) for name, value in model.state_dict().items())
    assert sha256_file(baseline.path) == expected_sha and not (dataset.root / "data").exists()

    exported = predict.prediction_csv(batch)
    assert exported.startswith(b"\xef\xbb\xbf")
    good_row, bad_row, _ = list(csv.DictReader(StringIO(exported.decode("utf-8-sig"))))
    assert good_row["filename"] == "Бетон.jpeg" and good_row["model_sha256"] == expected_sha
    assert good_row["original_width"] == "80" and good_row["processed_width"] == "224"
    assert good_row["warnings"] and good_row["inference_seconds"]
    assert bad_row["filename"] == "'=опасный.png" and bad_row["error"] and not bad_row["class"]

    baseline.path.write_bytes(b"corrupt")
    with pytest.raises(EvaluationError, match="SHA"):
        service.recognize(dataset, run_id, files)


@pytest.mark.parametrize("key,value,exception", [
    ("class_to_index", {"crack": 0, "no_crack": 1}, EvaluationError),
    ("normalization", {}, EvaluationError),
    ("architectural_name", "other", EvaluationError),
    ("preprocessing", {"min_side": 128}, predict.PredictionError),
])
def test_rejects_incompatible_checkpoint_metadata(dataset, trained_fixture, key, value, exception):
    report = trained_fixture.summary
    info = report["config"] | {key: value}
    write_json(trained_fixture.reports / "summary.json", report | {"config": info})
    write_json(trained_fixture.reports / "config.json", info)
    write_json(dataset.root / report["best"]["metadata"], info | {
        "run_id": trained_fixture.run_id, "best": report["best"],
    })
    with pytest.raises(exception, match="несовместим"):
        predict.prediction_checkpoint(dataset, trained_fixture.run_id)


def test_prediction_page_requires_explicit_click_and_retains_results(dataset, trained_fixture, monkeypatch):
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", ())
    service = predict.PredictionService()
    calls = []
    original = service.recognize

    def recognize(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "recognize", recognize)
    monkeypatch.setattr("ui.prediction.prediction_service", service)
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    navigate(app, "Распознавание трещин")
    assert not app.exception and not calls and app.button[0].disabled
    app.file_uploader(key="prediction_upload_0").set_value([
        ("Кадр.jpeg", encoded_image("JPEG"), "image/jpeg"),
        ("битый.png", b"broken", "image/png"),
    ]).run()
    assert not app.exception and not calls and app.image
    next(widget for widget in app.button if widget.label == "Распознать").click().run()
    assert not app.exception and len(calls) == 1
    assert [metric.value for metric in app.metric] == ["1", "1", "0", "1"]
    assert any("Скачать CSV" == button.label for button in app.get("download_button"))
    app.text_input(key="prediction_query").set_value("КАДР").run()
    assert not app.exception and len(calls) == 1 and len(app.image) == 3
    navigate(app, "Главная")
    navigate(app, "Распознавание трещин")
    assert not app.exception and len(calls) == 1 and app.metric[0].value == "1"
    next(widget for widget in app.button if widget.label == "Очистить список").click().run()
    assert not app.exception and not app.metric and len(calls) == 1


def test_prediction_page_without_model_still_previews_but_blocks_inference(dataset, monkeypatch):
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", ())
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    navigate(app, "Распознавание трещин")
    app.file_uploader(key="prediction_upload_0").set_value([
        ("photo.png", encoded_image(), "image/png"),
    ]).run()
    assert not app.exception and app.image
    assert any("Нет сохранённой обученной модели" in box.value for box in app.info)
    assert next(widget for widget in app.button if widget.label == "Распознать").disabled
    assert not (dataset.root / "data").exists()
