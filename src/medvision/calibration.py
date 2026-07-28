"""Multiclass temperature scaling using a held-out validation split."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@dataclass(slots=True)
class TemperatureScaler:
    grid_size: int = 160
    minimum_temperature: float = 0.05
    maximum_temperature: float = 10.0
    temperature: float = 1.0
    fitted: bool = False

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> TemperatureScaler:
        if len(logits) != len(labels) or not len(labels):
            raise ValueError("Non-empty logits and labels must have equal length")
        if self.grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        candidates = np.exp(
            np.linspace(
                math.log(self.minimum_temperature),
                math.log(self.maximum_temperature),
                self.grid_size,
            )
        )
        losses = []
        for candidate in candidates:
            probabilities = softmax(logits / candidate)
            selected = probabilities[np.arange(len(labels)), labels]
            losses.append(float(-np.log(np.clip(selected, 1e-12, 1.0)).mean()))
        self.temperature = float(candidates[int(np.argmin(losses))])
        self.fitted = True
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.temperature)
