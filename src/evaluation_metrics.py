"""Метрики бинарной классификации по итоговым прогнозам."""

from collections.abc import Sequence
from math import isfinite

from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from config import CLASS_TO_INDEX

CLASSES = tuple(CLASS_TO_INDEX)
POSITIVE = CLASS_TO_INDEX["crack"]
SCORES = ("precision", "recall", "f1")


def _ratio(numerator, denominator, missing=None):
    return numerator / denominator if denominator else missing


def calculate_metrics(
    actual: Sequence[int], predicted: Sequence[int], scores: Sequence[float], loss: float,
) -> tuple[dict, list[dict], list[dict]]:
    if not actual or len(actual) != len(predicted) or len(actual) != len(scores):
        raise ValueError("Меткам, прогнозам и вероятностям нужны одинаковые ненулевые размеры.")
    if not isfinite(loss) or loss < 0 or any(not 0 <= score <= 1 for score in scores):
        raise ValueError("Некорректное значение Loss или вероятности.")
    matrix = [[0, 0], [0, 0]]
    for label, guess in zip(actual, predicted, strict=True):
        if label not in (0, 1) or guess not in (0, 1):
            raise ValueError("Ожидаются два класса с индексами 0 и 1.")
        matrix[label][guess] += 1
    (tn, fp), (fn, tp) = matrix
    total = tn + fp + fn + tp
    if total != len(actual):
        raise ValueError("Сумма матрицы ошибок не совпала с числом прогнозов.")
    per_class = {}
    for index, name in enumerate(CLASSES):
        correct = matrix[index][index]
        other = 1 - index
        false_positive, false_negative = matrix[other][index], matrix[index][other]
        per_class[name] = {
            "precision": _ratio(correct, correct + false_positive, 0.0),
            "recall": _ratio(correct, correct + false_negative, 0.0),
            "f1": _ratio(2 * correct, 2 * correct + false_positive + false_negative, 0.0),
            "support": correct + false_negative,
        }
    macro = {name: sum(row[name] for row in per_class.values()) / len(CLASSES) for name in SCORES}
    weighted = {name: sum(row[name] * row["support"] for row in per_class.values()) / total for name in SCORES}
    roc, pr = [], []
    has_positives = bool(tp + fn)
    has_both = has_positives and bool(tn + fp)
    if has_both:
        fpr, tpr, roc_thresholds = roc_curve(actual, scores, pos_label=POSITIVE, drop_intermediate=False)
        roc = [
            {"false_positive_rate": float(x), "true_positive_rate": float(y),
             "threshold": float(threshold) if isfinite(threshold) else None}
            for x, y, threshold in zip(fpr, tpr, roc_thresholds, strict=True)
        ]
    if has_positives:
        precision, recall, pr_thresholds = precision_recall_curve(actual, scores, pos_label=POSITIVE)
        pr = [
            {"precision": float(p), "recall": float(r), "threshold": float(t)}
            for p, r, t in zip(precision[:-1], recall[:-1], pr_thresholds, strict=True)
        ]
        pr.append({"precision": float(precision[-1]), "recall": float(recall[-1]), "threshold": None})
    report = {
        "images": total, "loss": loss, "accuracy": (tp + tn) / total,
        **{name: per_class["crack"][name] for name in SCORES},
        "specificity": _ratio(tn, tn + fp),
        "balanced_accuracy": macro["recall"] if has_both else None,
        "roc_auc": float(roc_auc_score(actual, scores)) if has_both else None,
        "average_precision": float(average_precision_score(actual, scores, pos_label=POSITIVE)) if has_positives else None,
        "matrix": matrix,
        "matrix_normalized": [[_ratio(cell, sum(row)) for cell in row] for row in matrix],
        "counts": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "per_class": per_class,
        "macro_avg": macro | {"support": total}, "weighted_avg": weighted | {"support": total},
    }
    return report, roc, pr
