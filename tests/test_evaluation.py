import json
import math

from PIL import Image
import pytest
import torch
from streamlit.testing.v1 import AppTest
from torchvision import transforms

from conftest import navigate
import config
import src.evaluation as evaluation
from src.evaluation_artifacts import evaluation_history, read_predictions
from src.evaluation_metrics import calculate_metrics
from src.model import create_model
from src.split import DatasetSplitter
from src.storage import file_lease, write_json
from src.train import _experiment_info, _metadata_hashes
from src.training_artifacts import Experiment, sha256_file
from ui.evaluation import filter_predictions


@pytest.fixture
def saved_model(dataset, make_split_catalog):
    make_split_catalog([
        (f"g{index}", label) for index in range(20) for label in config.CLASS_TO_INDEX
    ])
    made = DatasetSplitter(dataset).run()
    settings = config.TrainingConfig(batch_size=4, epochs=1)
    state = made.status.summary
    info = _experiment_info(settings, diagnostic=True) | {
        "preprocessing": made.readiness.preprocessing_parameters,
        "dataset": {
            "id": state["dataset_fingerprint"],
            "assignment_fingerprint": state["assignment_fingerprint"],
            "split_settings_fingerprint": state["settings_fingerprint"],
            "split_report": state["report_folder"], "split_mode": state["mode"],
            "metadata_sha256": _metadata_hashes(dataset),
        },
    }
    experiment = Experiment(dataset.root, info)
    model = create_model(settings, pretrained=False)
    row = {"epoch": 1, "duration_seconds": 1, "learning_rate": settings.learning_rate}
    for role in ("train", "validation"):
        row.update({f"{role}_{name}": value for name, value in {
            "images": list(made.assignments.values()).count(role), "loss": 0.6,
            "accuracy": 0.5, "precision": 0.5, "recall": 1.0, "f1": 2 / 3,
        }.items()})
    experiment.finish_epoch(row, model, True, 1)
    experiment.finish("completed", "Изолированный образец метаданных.", 1)
    return experiment


def test_known_metrics_and_rank_scores():
    metrics, roc, pr = calculate_metrics([0, 0, 1, 1], [0, 1, 0, 1], [.1, .7, .4, .9], .23)
    assert metrics["matrix"] == [[1, 1], [1, 1]]
    assert metrics["matrix_normalized"] == [[.5, .5], [.5, .5]]
    assert metrics["counts"] == {"TP": 1, "TN": 1, "FP": 1, "FN": 1}
    for name in ("accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy"):
        assert metrics[name] == .5
    assert metrics["roc_auc"] == .75 and metrics["average_precision"] == pytest.approx(5 / 6)
    assert metrics["weighted_avg"] == metrics["macro_avg"] == {"precision": .5, "recall": .5, "f1": .5, "support": 4}
    assert roc[0]["threshold"] is None and pr[-1]["threshold"] is None


def test_unbalanced_classes_and_no_positive_predictions():
    metrics, _, _ = calculate_metrics([0, 0, 0, 1], [0, 0, 0, 0], [.1, .3, .2, .4], .7)
    assert metrics["accuracy"] == .75 and metrics["specificity"] == 1
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0
    assert metrics["macro_avg"]["recall"] == .5
    assert metrics["weighted_avg"]["recall"] == .75
    assert metrics["roc_auc"] == metrics["average_precision"] == 1


@pytest.mark.parametrize("label", [0, 1])
def test_undefined_curves_and_confusion_normalization(label):
    metrics, roc, pr = calculate_metrics([label, label], [0, 1], [.2, .6], .7)
    assert metrics["roc_auc"] is None and not roc
    assert metrics["balanced_accuracy"] is None
    assert metrics["matrix_normalized"][1 - label] == [None, None]
    assert metrics["average_precision"] == (1 if label == 1 else None)
    assert bool(pr) == bool(label)


def test_checkpoint_loads_strictly_without_pretrained_file(dataset, saved_model):
    checkpoint = evaluation.inspect_checkpoint(dataset, saved_model.run_id)
    loaded, original = evaluation.load_saved_model(checkpoint)
    assert not loaded.training
    assert sha256_file(checkpoint.path) == checkpoint.best["weights_sha256"]
    assert all(torch.equal(value, original[name]) for name, value in loaded.state_dict().items())
    checkpoint.path.write_bytes(b"corrupt")
    with pytest.raises(evaluation.EvaluationError, match="SHA"):
        evaluation.inspect_checkpoint(dataset, saved_model.run_id)
    with pytest.raises(evaluation.EvaluationError, match="SHA"):
        evaluation.load_saved_model(checkpoint)


@pytest.mark.parametrize(("changes", "message"), [
    ({"metadata": None, "weights": None}, "model_metadata.json, best_model.pth"),
    ({"metadata": None}, "model_metadata.json"),
    ({"weights": None}, "best_model.pth"),
])
def test_missing_checkpoint_files_are_distinguished(dataset, saved_model, changes, message):
    for role in changes:
        (dataset.root / saved_model.summary["best"][role]).unlink()
    with pytest.raises(evaluation.CheckpointFilesMissing, match=message):
        evaluation.inspect_checkpoint(dataset, saved_model.run_id)


@pytest.mark.parametrize(("changes", "message"), [
    ({"metadata": b"{", "weights": None}, "Не удалось прочитать model_metadata"),
    ({"metadata": None, "weights": b"corrupt"}, "SHA"),
])
def test_missing_checkpoint_file_does_not_hide_damage(dataset, saved_model, changes, message):
    for role, content in changes.items():
        path = dataset.root / saved_model.summary["best"][role]
        if content is None:
            path.unlink()
        else:
            path.write_bytes(content)
    with pytest.raises(evaluation.EvaluationError, match=message) as result:
        evaluation.inspect_checkpoint(dataset, saved_model.run_id)
    assert not isinstance(result.value, evaluation.CheckpointFilesMissing)


@pytest.mark.parametrize("key,value", [
    ("class_to_index", {"crack": 0, "no_crack": 1}),
    ("architectural_name", "other"), ("normalization", {}), ("preprocessing", {}),
])
def test_incompatible_metadata(dataset, saved_model, key, value):
    report = saved_model.summary
    info = report["config"] | {key: value}
    write_json(saved_model.reports / "summary.json", report | {"config": info})
    write_json(saved_model.reports / "config.json", info)
    write_json(dataset.root / report["best"]["metadata"], info | {"run_id": saved_model.run_id, "best": report["best"]})
    with pytest.raises(evaluation.EvaluationError, match="несовместим|отличаются"):
        checkpoint = evaluation.inspect_checkpoint(dataset, saved_model.run_id)
        evaluation.check_compatibility(dataset, checkpoint, evaluation.inspect_test(dataset))


def test_incompatible_state_dict_with_matching_checksum(dataset, saved_model):
    path = dataset.root / saved_model.summary["best"]["weights"]
    torch.save({"wrong": torch.ones(1)}, path)
    report = saved_model.summary
    best = report["best"] | {"weights_sha256": sha256_file(path)}
    write_json(saved_model.reports / "summary.json", report | {"best": best})
    write_json(dataset.root / best["metadata"], report["config"] | {"run_id": saved_model.run_id, "best": best})
    checkpoint = evaluation.inspect_checkpoint(dataset, saved_model.run_id)
    with pytest.raises(evaluation.EvaluationError, match="строго загрузить"):
        evaluation.load_saved_model(checkpoint)


def test_evaluation_progress_partial_batch_reports_and_no_augmentation(dataset, saved_model, monkeypatch):
    checkpoint = evaluation.inspect_checkpoint(dataset, saved_model.run_id)
    expected_hash = sha256_file(checkpoint.path)
    stages = []
    normal = evaluation.create_datasets
    load = evaluation.load_saved_model
    states = []

    def datasets(*args, **kwargs):
        assert kwargs["splits"] == ("test",)
        test = normal(*args, **kwargs)["test"]
        assert [type(step) for step in test.transform.transforms] == [transforms.PILToTensor, transforms.ConvertImageDtype, transforms.Normalize]
        return {"test": test}

    def loaded(*args, **kwargs):
        model, state = load(*args, **kwargs)
        states.append((model, state))
        return model, state

    monkeypatch.setattr(evaluation, "create_datasets", datasets)
    monkeypatch.setattr(evaluation, "load_saved_model", loaded)
    report = evaluation.run_evaluation(
        dataset, saved_model.run_id, confirmed=True, progress=lambda count, total: stages.append((count, total)),
    )
    assert report["status"] == "completed" and report["batch_sizes"] == [4, 2]
    assert stages == [(4, 6), (6, 6)]
    path = dataset.root / "reports" / "evaluation" / report["evaluation_id"]
    rows = read_predictions(path / "predictions.csv")
    assert len({row["image_id"] for row in rows}) == 6
    assert report["metrics"]["images"] == sum(sum(row) for row in report["metrics"]["matrix"]) == len(rows)
    assert all(row["p_no_crack"] + row["p_crack"] == pytest.approx(1) for row in rows)
    expected_loss = math.fsum(-math.log(row[f"p_{row['actual']}"]) for row in rows) / len(rows)
    assert report["metrics"]["loss"] == pytest.approx(expected_loss)
    assert all(torch.equal(value, states[0][1][name]) for name, value in states[0][0].state_dict().items())
    assert sha256_file(checkpoint.path) == expected_hash
    assert evaluation_history(dataset.root) == [report]
    assert set(report["plots"]) == {"confusion_matrix", "crack_distribution", "validation_vs_test", "roc_curve", "precision_recall_curve"}
    for name in report["plots"].values():
        with Image.open(path / name) as chart:
            chart.verify()
    again = evaluation.run_evaluation(dataset, saved_model.run_id, confirmed=True)
    assert again["evaluation_id"] != report["evaluation_id"]
    assert len(evaluation_history(dataset.root)) == 2
    assert json.loads((path / "summary.json").read_bytes()) == report


def test_rejects_incomplete_prediction_count(dataset, saved_model, monkeypatch):
    checkpoint = evaluation.inspect_checkpoint(dataset, saved_model.run_id)
    selection = evaluation.inspect_test(dataset)
    create = evaluation.create_dataloaders

    def truncated(*args, **kwargs):
        first = next(iter(create(*args, **kwargs)["test"]))
        return {"test": [first]}

    monkeypatch.setattr(evaluation, "create_dataloaders", truncated)
    with pytest.raises(evaluation.EvaluationError, match="Количество прогнозов"):
        evaluation.predict_test(dataset, checkpoint, selection, "cpu")


def test_explicit_confirmation_lock_and_failed_report(dataset, saved_model, monkeypatch):
    path = dataset.root / "reports" / "evaluation"
    with pytest.raises(evaluation.EvaluationError, match="Подтвердите"):
        evaluation.run_evaluation(dataset, saved_model.run_id, confirmed=False)
    assert not path.exists()
    path.mkdir()
    with file_lease(path / ".evaluation.lock"), pytest.raises(evaluation.EvaluationError, match="уже запущена"):
        evaluation.run_evaluation(dataset, saved_model.run_id, confirmed=True)
    assert not evaluation_history(dataset.root)

    def fail(*args):
        raise RuntimeError("batch failure")

    monkeypatch.setattr(evaluation, "predict_test", fail)
    with pytest.raises(evaluation.EvaluationError, match="batch failure"):
        evaluation.run_evaluation(dataset, saved_model.run_id, confirmed=True)
    report, = evaluation_history(dataset.root)
    assert report["status"] == "failed" and "metrics" not in report


def test_gallery_filters_search_and_sort():
    rows = [
        {"image_id": str(i), "filename": f"Wall {i}.png", "source": "Source", "group_id": "G1",
         "p_no_crack": 1 - score, "p_crack": score, "correct": outcome in ("TP", "TN"), "outcome": outcome}
        for i, (outcome, score) in enumerate((("TP", .8), ("TN", .1), ("FP", .55), ("FN", .35)))
    ]
    assert [row["outcome"] for row in filter_predictions(rows)] == ["TN", "TP", "FN", "FP"]
    assert [row["outcome"] for row in filter_predictions(rows, "wrong", sort="ascending")] == ["FP", "FN"]
    assert [row["outcome"] for row in filter_predictions(rows, "correct")] == ["TN", "TP"]
    assert all(len(filter_predictions(rows, outcome)) == 1 for outcome in ("TP", "TN", "FP", "FN"))
    assert filter_predictions(rows, query="WALL 2") == [rows[2]]
    assert filter_predictions(rows, query="unknown") == []


def test_app_runs_only_on_confirmation_and_keeps_history(dataset, saved_model, monkeypatch):
    monkeypatch.setattr("src.dataset.Dataset", lambda: dataset)
    monkeypatch.setattr(config, "WORKSPACE_DIRECTORIES", ())
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    navigate(app, "Оценка модели")
    assert not app.exception and not app.error
    assert app.button[0].disabled and not evaluation_history(dataset.root)
    app.checkbox[0].check().run()
    assert not app.button[0].disabled and not evaluation_history(dataset.root)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(evaluation_history(dataset.root)) == 1
    assert any("Матрица ошибок" == heading.value for heading in app.subheader)
    captions = [caption for element in app.image for caption in element.captions]
    assert {"Матрица ошибок", "ROC Curve", "Precision-Recall Curve", "Оригинал"} <= set(captions)
    fresh = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    navigate(fresh, "Оценка модели")
    assert not fresh.exception and not fresh.error
    assert len(evaluation_history(dataset.root)) == 1
    assert any("Матрица ошибок" == heading.value for heading in fresh.subheader)

    for role in ("metadata", "weights"):
        (dataset.root / saved_model.summary["best"][role]).unlink()
    restored = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not restored.exception and not restored.error
    assert any("Контрольная точка недоступна" in item.value for item in restored.info)

    navigate(restored, "Обучение модели")
    assert not restored.exception and not restored.error
    assert any("Локальные веса ImageNet отсутствуют" in item.value for item in restored.info)
    assert any(item.label == "Просмотреть эксперимент" for item in restored.selectbox)

    navigate(restored, "Оценка модели")
    assert not restored.exception and not restored.error
    assert any("Контрольная точка недоступна" in item.value for item in restored.info)
    assert next(item for item in restored.button if item.label == "Запустить оценку").disabled
    captions = [caption for element in restored.image for caption in element.captions]
    assert {"Матрица ошибок", "ROC Curve", "Precision-Recall Curve", "Оригинал"} <= set(captions)
    assert len(evaluation_history(dataset.root)) == 1

    navigate(restored, "Распознавание трещин")
    assert not restored.exception and not restored.error
    assert any("Распознавание сохранённой моделью недоступно" in item.value for item in restored.info)
    assert next(item for item in restored.button if item.label == "Распознать").disabled
