"""Classification, calibration, selective-prediction, and slice metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int,
) -> tuple[float, list[dict[str, float | int]]]:
    if bins < 1:
        raise ValueError("bins must be positive")
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = predictions == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    records: list[dict[str, float | int]] = []
    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        included = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        count = int(included.sum())
        if not count:
            continue
        bin_confidence = float(confidence[included].mean())
        bin_accuracy = float(correctness[included].mean())
        result += count / len(labels) * abs(bin_confidence - bin_accuracy)
        records.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "accuracy": bin_accuracy,
                "confidence": bin_confidence,
            }
        )
    return float(result), records


def multiclass_brier(labels: np.ndarray, probabilities: np.ndarray) -> float:
    targets = np.eye(probabilities.shape[1], dtype=np.float64)[labels]
    return float(np.square(probabilities - targets).sum(axis=1).mean())


def selective_panel(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    thresholds: Sequence[float] = (0.50, 0.70, 0.80, 0.90),
) -> list[dict[str, float | int]]:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    records = []
    for threshold in thresholds:
        answered = confidence >= threshold
        count = int(answered.sum())
        records.append(
            {
                "threshold": float(threshold),
                "answered": count,
                "coverage": float(count / len(labels)),
                "selective_accuracy": (
                    float((predictions[answered] == labels[answered]).mean())
                    if count
                    else 0.0
                ),
            }
        )
    return records


def classification_panel(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    class_names: Sequence[str],
    ece_bins: int,
) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    ece, reliability_bins = expected_calibration_error(
        labels,
        probabilities,
        bins=ece_bins,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(class_names)
    }
    return {
        "count": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "negative_log_likelihood": float(
            log_loss(labels, probabilities, labels=np.arange(len(class_names)))
        ),
        "brier_score": multiclass_brier(labels, probabilities),
        "ece": ece,
        "ece_bins": ece_bins,
        "reliability_bins": reliability_bins,
        "selective_prediction": selective_panel(labels, probabilities),
        "per_class": per_class,
    }


def slice_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    slices: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    predictions = probabilities.argmax(axis=1)
    result = {}
    for value in sorted(np.unique(slices).tolist()):
        included = slices == value
        result[str(value)] = {
            "count": int(included.sum()),
            "accuracy": float(accuracy_score(labels[included], predictions[included])),
            "macro_f1": float(
                f1_score(labels[included], predictions[included], average="macro")
            ),
            "mean_confidence": float(probabilities[included].max(axis=1).mean()),
        }
    return result
