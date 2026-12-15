from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from threading import Event
from urllib.error import URLError

import pytest
import torch
from torchvision.models import mobilenet_v3_small

import config
import src.model as model_module
import src.train as train_module
from src.model import ModelError, create_model, download_imagenet_weights
from src.split import DatasetSplitter
from src.train import (
    EarlyStopping, EpochTotals, TrainingBusy, TrainingError, TrainingManager,
    check_readiness,
)


@pytest.fixture
def prepared_training(dataset, make_split_catalog):
    make_split_catalog([
        (f"g{index}", label) for index in range(7) for label in config.CLASS_TO_INDEX
    ])
    DatasetSplitter(dataset).run()
    return dataset


@pytest.fixture
def local_weights(prepared_training, monkeypatch):
    buffer = BytesIO()
    torch.save(mobilenet_v3_small(weights=None).state_dict(), buffer)
    content = buffer.getvalue()
    filename = f"mobilenet_v3_small-{sha256(content).hexdigest()[:8]}.pth"
    monkeypatch.setattr(model_module, "_weight_filename", lambda: filename)
    directory = prepared_training.root / "models" / "pretrained"
    directory.mkdir(parents=True)
    (directory / filename).write_bytes(content)
    return directory


@pytest.fixture
def settings():
    return config.TrainingConfig(batch_size=3, epochs=3, patience=1)


@pytest.mark.parametrize("changes", [
    {"patience": 0}, {"patience": True}, {"min_delta": -0.5},
    {"min_delta": float("inf")}, {"min_delta": True}, {"early_stopping": "Да"},
])
def test_training_hyperparameters(changes):
    with pytest.raises(ValueError):
        replace(config.TrainingConfig(), **changes).validate()


def test_explicit_download_checks_bytes_and_does_not_repeat(tmp_path, monkeypatch):
    content = b"trusted fixture"
    monkeypatch.setattr(model_module, "_weight_filename", lambda: f"test-{sha256(content).hexdigest()[:8]}.pth")
    requests = []

    def download(url, timeout):
        requests.append((url, timeout))
        return BytesIO(content)

    monkeypatch.setattr(model_module, "urlopen", download)
    first = download_imagenet_weights(tmp_path)
    assert first.path.read_bytes() == content
    assert first.sha256 == sha256(content).hexdigest()
    assert download_imagenet_weights(tmp_path) == first
    assert len(requests) == 1


@pytest.mark.parametrize("offline", [False, True])
def test_bad_download_never_creates_checkpoint(tmp_path, monkeypatch, offline):
    def download(url, timeout):
        if offline:
            raise URLError("offline")
        return BytesIO(b"invalid")

    monkeypatch.setattr(model_module, "urlopen", download)
    with pytest.raises(ModelError, match="интернет" if offline else "SHA-256"):
        download_imagenet_weights(tmp_path)
    assert not list(tmp_path.iterdir())


def test_epoch_metrics_weight_batches_and_aggregate_counts():
    totals = EpochTotals()
    totals.add(0.5, torch.tensor([[0, 1], [1, 0], [1, 0]]), torch.tensor([1, 1, 0]))
    totals.add(1.0, torch.tensor([[0, 1]]), torch.tensor([0]))
    assert totals.metrics() == {
        "images": 4, "loss": 0.625, "accuracy": 0.5,
        "precision": 0.5, "recall": 0.5, "f1": 0.5,
    }
    totals = EpochTotals()
    totals.add(1.0, torch.tensor([[1, 0], [1, 0]]), torch.tensor([1, 0]))
    assert totals.metrics()["precision"] == totals.metrics()["recall"] == totals.metrics()["f1"] == 0


def test_early_stopping_uses_same_threshold_as_checkpoint():
    monitor = EarlyStopping(2, 0.125)
    assert [monitor.observe(loss) for loss in (1, 0.875, 0.75, 0.70, 0.71)] == [
        (True, False), (False, False), (True, False), (False, False), (False, True),
    ]
    assert EarlyStopping(1, 0, enabled=False, best=0.1).observe(0.2) == (False, False)


def test_empty_dataset_refuses_training_and_keeps_failed_report(dataset):
    assert check_readiness(dataset).errors
    manager = TrainingManager()
    with pytest.raises(TrainingError, match="Подтвердите"):
        manager.start(dataset, config.TrainingConfig(), confirmed=False)
    job = manager.start(dataset, config.TrainingConfig(), confirmed=True)
    job.thread.join(10)
    summary, = manager.history(dataset.root)
    assert summary["status"] == "failed"
    assert "актуальное разделение" in summary["reason"]
    assert summary["history"] == [] and summary["best"] is None


def test_training_selects_best_epoch_and_updates_only_classifier(
    monkeypatch, prepared_training, local_weights, settings,
):
    original_model = create_model(settings, weights_directory=local_weights)
    phases = []
    build = train_module.create_dataloaders
    target = train_module.run_epoch

    def loaders(*args, **kwargs):
        assert kwargs["splits"] == ("train", "validation")
        return build(*args, **kwargs)

    def epoch(*args, **kwargs):
        training = kwargs["optimizer"] is not None
        phases.append(training)
        metrics = target(*args, **kwargs)
        if not training:
            metrics["loss"] = float(len(phases))
        return metrics

    monkeypatch.setattr(train_module, "create_dataloaders", loaders)
    monkeypatch.setattr(train_module, "run_epoch", epoch)
    manager = TrainingManager()
    job = manager.start(prepared_training, settings, confirmed=True, diagnostic=True)
    job.thread.join(30)
    summary, = TrainingManager().history(prepared_training.root)
    assert phases == [True, False, True, False]
    assert summary["status"] == "early_stopped"
    assert summary["best"]["epoch"] == 1 and len(summary["history"]) == 2
    assert summary["history"][0]["train_images"] % settings.batch_size != 0
    assert summary["config"]["dataset"]["metadata_sha256"]
    checkpoint = prepared_training.root / summary["best"]["weights"]
    loaded = create_model(settings, pretrained=False)
    loaded.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    state = loaded.state_dict()
    before = original_model.state_dict()
    assert all(torch.equal(value, state[name]) for name, value in before.items() if ".features." in name)
    assert any(not torch.equal(value, state[name]) for name, value in before.items() if ".classifier." in name)
    metadata = json.loads((prepared_training.root / summary["best"]["metadata"]).read_bytes())
    assert metadata["settings"] == summary["config"]["settings"]
    assert (job.experiment.reports / "history.csv").read_text(encoding="utf-8").count("\n") == 3


def test_fine_tuning_updates_features(prepared_training, local_weights, settings):
    settings = replace(settings, epochs=1, transfer_mode=config.FINE_TUNING)
    initial = create_model(settings, weights_directory=local_weights)
    manager = TrainingManager()
    job = manager.start(prepared_training, settings, confirmed=True, diagnostic=True)
    job.thread.join(25)
    summary, = manager.history(prepared_training.root)
    assert summary["status"] == "completed", summary["reason"]
    state = torch.load(prepared_training.root / summary["best"]["weights"], weights_only=True)
    assert any(
        not torch.equal(value, state[name])
        for name, value in initial.named_parameters() if ".features." in name
    )


@pytest.mark.parametrize("failure", [False, True])
def test_stop_or_error_keeps_prior_epoch_and_blocks_simultaneous_start(
    monkeypatch, prepared_training, local_weights, settings, failure,
):
    manager = TrainingManager()
    second_epoch, proceed = Event(), Event()
    original = train_module.run_epoch
    phases = []

    def epoch(*args, **kwargs):
        phases.append(1)
        if len(phases) == 3:
            second_epoch.set()
            assert proceed.wait(10)
            if failure:
                raise RuntimeError("batch failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(train_module, "run_epoch", epoch)
    job = manager.start(prepared_training, settings, confirmed=True)
    try:
        assert second_epoch.wait(25)
        for another in (manager, TrainingManager()):
            with pytest.raises(TrainingBusy):
                another.start(prepared_training, settings, confirmed=True)
        if not failure:
            assert not manager.stop(prepared_training.root, "wrong-id")
            assert manager.stop(prepared_training.root, job.experiment.run_id)
    finally:
        proceed.set()
        job.thread.join(25)
    summary, = manager.history(prepared_training.root)
    assert summary["status"] == ("failed" if failure else "stopped")
    assert [row["epoch"] for row in summary["history"]] == [1]
    assert (prepared_training.root / summary["best"]["weights"]).is_file()
    assert manager.active(prepared_training.root) is None
    first_report = (job.experiment.reports / "summary.json").read_bytes()
    next_job = manager.start(prepared_training, replace(settings, epochs=1), confirmed=True)
    next_job.thread.join(25)
    assert next_job.experiment.run_id != job.experiment.run_id
    assert (job.experiment.reports / "summary.json").read_bytes() == first_report
