from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import pytest
import torch
from torch import nn
from torchvision import models

import config
import src.model as model_module
from config import TrainingConfig
from src.model import (
    ModelError,
    check_architecture,
    create_model,
    local_imagenet_weights,
    logits_to_probabilities,
    model_info,
    resolve_device,
)


def test_training_defaults():
    settings = TrainingConfig()
    settings.validate()
    assert (settings.batch_size, settings.learning_rate, settings.epochs) == (
        16, 0.001, 5,
    )
    assert settings.seed == 42
    assert settings.device == "cpu"
    assert settings.num_workers == 0
    assert settings.transfer_mode == config.FROZEN_FEATURES
    assert config.OPTIMIZER_NAME == "Adam"
    assert config.LOSS_NAME == "CrossEntropyLoss"
    assert config.CLASS_TO_INDEX == {"no_crack": 0, "crack": 1}


@pytest.mark.parametrize("changes", [
    {"batch_size": 0}, {"batch_size": True}, {"learning_rate": float("nan")},
    {"learning_rate": float("inf")}, {"learning_rate": 0.0}, {"epochs": 0},
    {"seed": -1}, {"num_workers": -1}, {"device": "gpu"},
    {"transfer_mode": "other"}, {"augment": "yes"},
])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        replace(TrainingConfig(), **changes).validate()


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_cpu_forward_returns_finite_logits(batch_size):
    model = create_model(pretrained=False).eval()
    assert model.classifier[-1].out_features == 2
    assert not any(isinstance(layer, nn.Softmax) for layer in model.modules())
    with torch.inference_mode():
        output = model(torch.zeros(batch_size, 3, 224, 224))
    assert output.device.type == "cpu"
    assert output.shape == (batch_size, 2)
    assert torch.isfinite(output).all()
    probabilities = logits_to_probabilities(output)
    assert torch.isfinite(probabilities).all()
    assert torch.allclose(probabilities.sum(-1), torch.ones(batch_size))


def test_softmax_normalizes_independent_rows():
    logits = torch.tensor([[1.0, 0.0], [1000.0, 1000.0]])
    result = logits_to_probabilities(logits)
    assert result[0, 0] > result[0, 1]
    assert torch.equal(result[1], torch.tensor([0.5, 0.5]))
    with pytest.raises(ModelError, match="два логита"):
        logits_to_probabilities(torch.zeros(2, 3))


def test_frozen_batchnorm_buffers_do_not_change_in_train_mode():
    model = create_model(pretrained=False)
    model.train()
    assert model.classifier.training
    assert not model.features.training
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(param.requires_grad for param in model.classifier.parameters())
    buffers = {
        name: value.clone() for name, value in model.features.named_buffers()
    }
    assert any(name.endswith("running_mean") for name in buffers)
    assert any(name.endswith("running_var") for name in buffers)
    assert any(name.endswith("num_batches_tracked") for name in buffers)
    with torch.no_grad():
        model(torch.ones(2, 3, 224, 224))
    after = dict(model.features.named_buffers())
    assert all(torch.equal(buffers[name], after[name]) for name in buffers)


def test_unfreeze_and_refreeze_keep_training_mode_consistent():
    settings = replace(TrainingConfig(), transfer_mode=config.FINE_TUNING)
    model = create_model(settings, pretrained=False).train()
    assert model.features.training
    assert all(param.requires_grad for param in model.parameters())
    model.freeze_features()
    assert model.training and not model.features.training
    model.unfreeze()
    assert model.features.training
    assert all(param.requires_grad for param in model.parameters())
    model.eval()
    model.freeze_features()
    model.unfreeze()
    assert not model.features.training


def test_parameter_counts_and_architecture_check():
    model = create_model(pretrained=False)
    info = model_info(model)
    classifier_parameters = sum(
        p.numel() for p in model.classifier.parameters()
    )
    feature_parameters = sum(p.numel() for p in model.features.parameters())
    assert info.parameters == info.trainable + info.frozen
    assert info.trainable == classifier_parameters
    assert info.frozen == feature_parameters
    assert info.initialization == "random"
    assert info.device == "cpu"

    output = check_architecture()
    assert output.passed
    assert output.input_shape == (2, 3, 224, 224)
    assert output.output_shape == (2, 2)
    assert output.info == info


def test_diagnostic_does_not_change_parameters_or_buffers(monkeypatch):
    model = create_model(pretrained=False)
    before = {
        name: value.clone() for name, value in model.state_dict().items()
    }
    monkeypatch.setattr(model_module, "create_model", lambda *a, **k: model)
    assert check_architecture().passed
    assert all(torch.equal(before[name], value)
               for name, value in model.state_dict().items())


def test_no_cuda_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device().type == "cpu"
    with pytest.raises(ModelError, match="CUDA недоступна"):
        settings = replace(TrainingConfig(), device="cuda")
        create_model(settings, pretrained=False)


def test_imagenet_requires_a_local_file(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Попытка автоматической загрузки весов")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", forbidden)
    monkeypatch.setattr(models._api, "load_state_dict_from_url", forbidden)
    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)
    weights = local_imagenet_weights(tmp_path)
    assert weights.found is None
    assert weights.expected.name == "mobilenet_v3_small-047dcff4.pth"
    with pytest.raises(ModelError, match="веса ImageNet отсутствуют"):
        create_model(weights_directory=tmp_path)
    assert create_model(pretrained=False).initialization == "random"
    assert list(tmp_path.iterdir()) == []


def test_imagenet_mode_reads_local_checkpoint_before_replacing_head(
    tmp_path, monkeypatch,
):
    network = models.mobilenet_v3_small(weights=None)
    state = network.state_dict()
    first_key = next(iter(state))
    state[first_key].fill_(0.125)
    with BytesIO() as buffer:
        torch.save(state, buffer)
        contents = buffer.getvalue()
    prefix = sha256(contents).hexdigest()[:8]
    filename = f"mobilenet_v3_small-{prefix}.pth"
    monkeypatch.setattr(model_module, "_weight_filename", lambda: filename)
    path = tmp_path / filename
    path.write_bytes(contents)
    model = create_model(weights_directory=tmp_path)

    assert model.initialization == "imagenet"
    assert torch.equal(model.network.state_dict()[first_key], state[first_key])
    assert model.classifier[-1].out_features == 2
    assert model_info(model).frozen > 0
    path.write_bytes(b"invalid checkpoint")
    with pytest.raises(ModelError, match="SHA-256"):
        create_model(weights_directory=tmp_path)
