"""Отчёты и графики отдельной Test-оценки."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

from matplotlib.figure import Figure
import numpy as np

from src.evaluation_metrics import CLASSES
from src.storage import atomic_output, write_csv, write_json
from src.training_artifacts import utc_now

PREDICTION_COLUMNS = (
    "image_id", "filename", "raw_path", "processed_path", "source", "group_id",
    "actual", "predicted", "p_no_crack", "p_crack", "correct", "outcome",
)
PLOT_TITLES = {
    "confusion_matrix": "Матрица ошибок",
    "roc_curve": "ROC Curve",
    "precision_recall_curve": "Precision-Recall Curve",
    "crack_distribution": "Распределение оценки класса crack",
    "validation_vs_test": "Validation и Test",
}


def _figure(folder: Path, name: str, figure: Figure) -> str:
    filename = f"plots/{name}.png"
    with atomic_output(folder / filename, binary=True) as stream:
        figure.savefig(stream, format="png", dpi=140)
    figure.clear()
    return filename


def _confusion_plot(folder, metrics):
    fig = Figure(figsize=(8, 3.8), layout="constrained")
    for ax, values, title, maximum in (
        (fig.add_subplot(121), metrics["matrix"], "Число изображений", max(map(max, metrics["matrix"]))),
        (fig.add_subplot(122), metrics["matrix_normalized"], "Доля внутри фактического класса", 1),
    ):
        numbers = np.array(values, dtype=float)
        ax.imshow(numbers, vmin=0, vmax=maximum, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)), labels=CLASSES)
        ax.set_yticks(range(len(CLASSES)), labels=CLASSES)
        ax.set(xlabel="Предсказанный класс", ylabel="Фактический класс", title=title)
        for row, labels in enumerate(values):
            for col, n in enumerate(labels):
                label = "—" if n is None else f"{n:.1%}" if isinstance(n, float) else str(n)
                ax.text(col, row, label, ha="center", va="center", color="white" if n is not None and n > maximum * .55 else "black")
    return _figure(folder, "confusion_matrix", fig)


def _plot_curve(folder, name, rows, x, y, labels, score, *, diagonal=False):
    fig = Figure(figsize=(5.4, 3.9), layout="constrained")
    ax = fig.subplots()
    ax.plot([row[x] for row in rows], [row[y] for row in rows], color="#196f91")
    if diagonal:
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set(xlabel=labels[0], ylabel=labels[1], xlim=(0, 1), ylim=(0, 1.02), title=score)
    ax.grid(alpha=.2)
    return _figure(folder, name, fig)


def _plot_distribution(folder, rows):
    fig = Figure(figsize=(6.4, 3.9), layout="constrained")
    ax = fig.subplots()
    for name in CLASSES:
        scores = [row["p_crack"] for row in rows if row["actual"] == name]
        if scores:
            ax.hist(scores, bins=np.linspace(0, 1, 21), alpha=.60, label=f"{name} · {len(scores)}")
    ax.set(xlim=(0, 1), xlabel="Softmax класса crack", ylabel="Число изображений")
    ax.legend(title="Фактический класс")
    return _figure(folder, "crack_distribution", fig)


def _plot_comparison(folder, validation, metrics):
    fig = Figure(figsize=(8, 3.5), layout="constrained")
    scores, loss = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 1]})
    names = ("accuracy", "precision", "recall", "f1")
    x = np.arange(len(names))
    for row, label, color, shift in (
        (validation, "Validation", "#527588", -.18),
        (metrics, "Test", "#e7874e", .18),
    ):
        scores.bar(x + shift, [row[name] for name in names], width=.36, label=label, color=color)
        loss.bar(label, row["loss"], color=color)
    scores.set_xticks(x, labels=[name.capitalize() for name in names])
    scores.set(ylim=(0, 1.03), ylabel="Значение")
    loss.set(ylabel="Cross-Entropy Loss")
    scores.legend()
    return _figure(folder, "validation_vs_test", fig)


def _plots(folder, metrics, rows, roc, pr, validation):
    files = {
        "confusion_matrix": _confusion_plot(folder, metrics),
        "crack_distribution": _plot_distribution(folder, rows),
        "validation_vs_test": _plot_comparison(folder, validation, metrics),
    }
    if roc:
        files["roc_curve"] = _plot_curve(
            folder, "roc_curve", roc, "false_positive_rate", "true_positive_rate",
            ("False Positive Rate", "True Positive Rate"), f"ROC-AUC = {metrics['roc_auc']:.4f}", diagonal=True,
        )
    if pr:
        files["precision_recall_curve"] = _plot_curve(
            folder, "precision_recall_curve", pr, "recall", "precision", ("Recall", "Precision"),
            f"Average Precision = {metrics['average_precision']:.4f}",
        )
    return files


class EvaluationRun:
    def __init__(self, root: Path, run_id: str) -> None:
        self.started = monotonic()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = root / f"{stamp}-{uuid4().hex}"
        self.path.mkdir(exist_ok=False)
        self.summary = {
            "evaluation_id": self.path.name, "training_run_id": run_id,
            "status": "running", "started_at": utc_now(),
        }
        write_json(self.path / "summary.json", self.summary)
        self._log("Подготовка оценки Test.")

    def prepare(self, config: dict) -> None:
        self.config = config | {"evaluation_id": self.path.name, "started_at": self.summary["started_at"]}
        write_json(self.path / "config.json", self.config)

    def _log(self, message: str) -> None:
        with (self.path / "evaluation.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{utc_now()} {message}\n")

    def _finish(self, status: str, **fields) -> dict:
        summary = self.summary | {
            "status": status, "finished_at": utc_now(),
            "duration_seconds": monotonic() - self.started,
        } | fields
        write_json(self.path / "summary.json", summary)
        return summary

    def complete(self, metrics, rows, roc, pr, batch_sizes) -> dict:
        write_json(self.path / "metrics.json", metrics)
        classification = metrics["per_class"] | {name: metrics[name] for name in ("macro_avg", "weighted_avg")}
        write_csv(
            self.path / "classification_report.csv", ("class", "precision", "recall", "f1", "support"),
            ({"class": name} | row for name, row in classification.items()),
        )
        write_csv(
            self.path / "confusion_matrix.csv", ("actual", "predicted", "count", "row_fraction"),
            ({"actual": actual, "predicted": predicted, "count": metrics["matrix"][i][j],
              "row_fraction": metrics["matrix_normalized"][i][j]}
             for i, actual in enumerate(CLASSES) for j, predicted in enumerate(CLASSES)),
        )
        write_csv(self.path / "predictions.csv", PREDICTION_COLUMNS, rows)
        write_csv(self.path / "roc_curve.csv", ("false_positive_rate", "true_positive_rate", "threshold"), roc)
        write_csv(self.path / "precision_recall_curve.csv", ("precision", "recall", "threshold"), pr)
        plots = _plots(self.path, metrics, rows, roc, pr, self.config["validation"])
        self._log(f"Оценка завершена. Проверено изображений: {metrics['images']}.")
        return self._finish("completed", config=self.config, metrics=metrics, plots=plots, batch_sizes=batch_sizes)

    def fail(self, reason: str) -> None:
        self._finish("failed", reason=reason)
        self._log(f"Оценка завершилась ошибкой: {reason}")


def evaluation_history(root: Path) -> list[dict]:
    entries = []
    for path in sorted((root / "reports" / "evaluation").glob("*/summary.json"), reverse=True):
        try:
            report = json.loads(path.read_bytes())
            if not isinstance(report, dict) or report.get("evaluation_id") != path.parent.name:
                raise ValueError
            if report.get("status") == "completed" and not all(
                isinstance(report.get(key), dict) for key in ("config", "metrics", "plots")
            ):
                raise ValueError
        except (OSError, ValueError):
            entries.append({"evaluation_id": path.parent.name, "status": "unreadable"})
        else:
            entries.append(report)
    return entries


def read_predictions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
            raise ValueError("В отчёте некорректные столбцы прогнозов.")
        return [row | {"p_no_crack": float(row["p_no_crack"]), "p_crack": float(row["p_crack"]),
                       "correct": row["correct"] == "True"} for row in reader]
