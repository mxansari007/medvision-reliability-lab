"""Feature-level explanations for the auditable linear baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def explain_linear_prediction(
    model: Any,
    features: np.ndarray,
    *,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    probabilities: np.ndarray,
    sample_index: int,
    top_k: int = 8,
) -> dict[str, Any]:
    scaler = model.named_steps["scale"]
    classifier = model.named_steps["classifier"]
    standardized = scaler.transform(features[sample_index : sample_index + 1])[0]
    predicted_class = int(probabilities[sample_index].argmax())
    coefficients = np.asarray(classifier.coef_[predicted_class])
    contributions = standardized * coefficients
    ordered_positive = np.argsort(contributions)[::-1][:top_k]
    ordered_negative = np.argsort(contributions)[:top_k]

    def render(indices: np.ndarray) -> list[dict[str, float | str]]:
        return [
            {
                "feature": feature_names[int(index)],
                "contribution": float(contributions[int(index)]),
            }
            for index in indices
        ]

    return {
        "sample_index": int(sample_index),
        "predicted_class": class_names[predicted_class],
        "confidence": float(probabilities[sample_index, predicted_class]),
        "intercept": float(classifier.intercept_[predicted_class]),
        "top_positive_contributions": render(ordered_positive),
        "top_negative_contributions": render(ordered_negative),
        "interpretation": (
            "Contributions are coefficient × standardized feature value for the "
            "predicted class. They explain this linear baseline, not biological causality."
        ),
    }
