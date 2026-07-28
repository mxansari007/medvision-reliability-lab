"""Auditable spatial colour and texture features for small RGB patches."""

from __future__ import annotations

import numpy as np


def feature_names(*, grid_size: int, channels: int = 3) -> tuple[str, ...]:
    names: list[str] = []
    for statistic in ("mean", "std"):
        for row in range(grid_size):
            for column in range(grid_size):
                for channel in range(channels):
                    names.append(f"rgb_{statistic}_r{row}_c{column}_ch{channel}")
    for statistic in ("mean", "std"):
        for row in range(grid_size):
            for column in range(grid_size):
                names.append(f"gradient_{statistic}_r{row}_c{column}")
    names.extend(
        [
            "global_red_mean",
            "global_green_mean",
            "global_blue_mean",
            "global_red_std",
            "global_green_std",
            "global_blue_std",
        ]
    )
    return tuple(names)


def _batch_features(images: np.ndarray, *, grid_size: int) -> np.ndarray:
    values = np.asarray(images, dtype=np.float32)
    if values.max(initial=0.0) > 1.0:
        values = values / 255.0
    if values.ndim != 4 or values.shape[-1] != 3:
        raise ValueError(f"Expected NHWC RGB images; got {values.shape}")
    _, height, width, channels = values.shape
    if height % grid_size or width % grid_size:
        raise ValueError("image dimensions must be divisible by grid_size")

    block_height = height // grid_size
    block_width = width // grid_size
    blocks = values.reshape(
        -1,
        grid_size,
        block_height,
        grid_size,
        block_width,
        channels,
    )
    means = blocks.mean(axis=(2, 4)).reshape(len(values), -1)
    standard_deviations = blocks.std(axis=(2, 4)).reshape(len(values), -1)

    grayscale = values.mean(axis=-1)
    vertical = np.diff(grayscale, axis=1, prepend=grayscale[:, :1, :])
    horizontal = np.diff(grayscale, axis=2, prepend=grayscale[:, :, :1])
    magnitude = np.sqrt(vertical**2 + horizontal**2)
    gradient_blocks = magnitude.reshape(
        -1,
        grid_size,
        block_height,
        grid_size,
        block_width,
    )
    gradient_mean = gradient_blocks.mean(axis=(2, 4)).reshape(len(values), -1)
    gradient_std = gradient_blocks.std(axis=(2, 4)).reshape(len(values), -1)
    global_mean = values.mean(axis=(1, 2))
    global_std = values.std(axis=(1, 2))
    return np.concatenate(
        (means, standard_deviations, gradient_mean, gradient_std, global_mean, global_std),
        axis=1,
    )


def extract_features(
    images: np.ndarray,
    *,
    grid_size: int = 4,
    batch_size: int = 2048,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches = [
        _batch_features(images[start : start + batch_size], grid_size=grid_size)
        for start in range(0, len(images), batch_size)
    ]
    if not batches:
        raise ValueError("At least one image is required")
    result = np.concatenate(batches, axis=0)
    expected = len(feature_names(grid_size=grid_size))
    if result.shape[1] != expected:
        raise AssertionError(f"Feature schema mismatch: {result.shape[1]} != {expected}")
    return result
