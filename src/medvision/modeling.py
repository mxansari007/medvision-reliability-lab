"""Linear image baselines with explicit imbalance variants."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_linear_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    class_weight: str | None,
    regularization_c: float,
    max_iterations: int,
    seed: int,
) -> Pipeline:
    if class_weight not in {None, "balanced"}:
        raise ValueError("class_weight must be None or 'balanced'")
    if regularization_c <= 0:
        raise ValueError("regularization_c must be positive")
    classifier = LogisticRegression(
        C=regularization_c,
        class_weight=class_weight,
        max_iter=max_iterations,
        random_state=seed,
        solver="lbfgs",
    )
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", classifier),
        ]
    )
    return pipeline.fit(features, labels)


def decision_scores(model: Any, features: np.ndarray) -> np.ndarray:
    scores = np.asarray(model.decision_function(features), dtype=np.float64)
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))
    return scores
