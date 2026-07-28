"""Deterministic, non-clinical image corruptions for reliability stress tests."""

from __future__ import annotations

import numpy as np


def _normalise(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.max(initial=0.0) > 1.0:
        values = values / 255.0
    return values


def brightness(images: np.ndarray, *, delta: float) -> np.ndarray:
    return np.clip(_normalise(images) + delta, 0.0, 1.0)


def contrast(images: np.ndarray, *, factor: float) -> np.ndarray:
    values = _normalise(images)
    per_image_mean = values.mean(axis=(1, 2), keepdims=True)
    return np.clip(per_image_mean + factor * (values - per_image_mean), 0.0, 1.0)


def gaussian_noise(images: np.ndarray, *, sigma: float, seed: int) -> np.ndarray:
    values = _normalise(images)
    generator = np.random.default_rng(seed)
    noise = generator.normal(0.0, sigma, size=values.shape).astype(np.float32)
    return np.clip(values + noise, 0.0, 1.0)


def box_blur(images: np.ndarray) -> np.ndarray:
    values = _normalise(images)
    padded = np.pad(values, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    accumulated = np.zeros_like(values)
    for row_offset in range(3):
        for column_offset in range(3):
            accumulated += padded[
                :,
                row_offset : row_offset + values.shape[1],
                column_offset : column_offset + values.shape[2],
                :,
            ]
    return accumulated / 9.0
