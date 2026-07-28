"""End-to-end imbalance, calibration, shift, and explanation audit."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

from medvision.calibration import TemperatureScaler, softmax
from medvision.data import CLASS_NAMES, ImageSplit, load_pathmnist, stratified_limit
from medvision.explain import explain_linear_prediction
from medvision.features import extract_features, feature_names
from medvision.metrics import classification_panel, slice_metrics
from medvision.modeling import decision_scores, fit_linear_classifier
from medvision.reporting import write_outputs
from medvision.stress import box_blur, brightness, contrast, gaussian_noise


@dataclass(frozen=True, slots=True)
class AuditConfig:
    seed: int = 17
    train_limit: int | None = 18000
    validation_limit: int | None = 5000
    test_limit: int | None = 7180
    grid_size: int = 4
    max_iterations: int = 350
    regularization_c: float = 1.0
    calibration_grid_size: int = 160
    ece_bins: int = 15
    clusters: int = 5
    brightness_delta: float = 0.12
    contrast_factor: float = 0.70
    noise_sigma: float = 0.08

    @classmethod
    def from_toml(cls, path: str | Path) -> AuditConfig:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
        stress = raw.get("stress", {})
        return cls(
            seed=int(raw.get("seed", 17)),
            train_limit=_optional_integer(raw.get("train_limit", 18000)),
            validation_limit=_optional_integer(raw.get("validation_limit", 5000)),
            test_limit=_optional_integer(raw.get("test_limit", 7180)),
            grid_size=int(raw.get("grid_size", 4)),
            max_iterations=int(raw.get("max_iterations", 350)),
            regularization_c=float(raw.get("regularization_c", 1.0)),
            calibration_grid_size=int(raw.get("calibration_grid_size", 160)),
            ece_bins=int(raw.get("ece_bins", 15)),
            clusters=int(raw.get("clusters", 5)),
            brightness_delta=float(stress.get("brightness_delta", 0.12)),
            contrast_factor=float(stress.get("contrast_factor", 0.70)),
            noise_sigma=float(stress.get("noise_sigma", 0.08)),
        )


def _optional_integer(value: Any) -> int | None:
    return None if value is None else int(value)


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {
        CLASS_NAMES[int(value)]: int(count)
        for value, count in zip(values, counts, strict=True)
    }


def _select_explanation_sample(labels: np.ndarray, probabilities: np.ndarray) -> int:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    errors = np.flatnonzero(predictions != labels)
    if len(errors):
        return int(errors[np.argmax(confidence[errors])])
    return int(np.argmin(confidence))


def _stress_functions(
    config: AuditConfig,
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    return {
        "brightness_plus": lambda images: brightness(
            images,
            delta=config.brightness_delta,
        ),
        "contrast_reduced": lambda images: contrast(
            images,
            factor=config.contrast_factor,
        ),
        "gaussian_noise": lambda images: gaussian_noise(
            images,
            sigma=config.noise_sigma,
            seed=config.seed,
        ),
        "box_blur": box_blur,
    }


def _limited_splits(
    data_path: str | Path,
    config: AuditConfig,
    *,
    verify_data_md5: bool,
) -> dict[str, ImageSplit]:
    dataset = load_pathmnist(data_path, verify_md5=verify_data_md5)
    return {
        "train": stratified_limit(dataset.train, config.train_limit, seed=config.seed),
        "validation": stratified_limit(
            dataset.validation,
            config.validation_limit,
            seed=config.seed + 1,
        ),
        "test": stratified_limit(dataset.test, config.test_limit, seed=config.seed + 2),
    }


def run_audit(
    *,
    data_path: str | Path,
    output_dir: str | Path,
    config: AuditConfig,
    verify_data_md5: bool = True,
) -> dict[str, Any]:
    splits = _limited_splits(
        data_path,
        config,
        verify_data_md5=verify_data_md5,
    )
    features = {
        name: extract_features(split.images, grid_size=config.grid_size)
        for name, split in splits.items()
    }
    schema = feature_names(grid_size=config.grid_size)

    cluster_scale = StandardScaler()
    train_for_clusters = cluster_scale.fit_transform(features["train"])
    test_for_clusters = cluster_scale.transform(features["test"])
    clusterer = MiniBatchKMeans(
        n_clusters=config.clusters,
        random_state=config.seed,
        batch_size=1024,
        n_init=10,
    ).fit(train_for_clusters)
    test_clusters = clusterer.predict(test_for_clusters)

    metrics: dict[str, Any] = {
        "dataset": {
            name: {
                "count": int(len(split.labels)),
                "class_counts": _class_counts(split.labels),
            }
            for name, split in splits.items()
        },
        "feature_schema": {
            "grid_size": config.grid_size,
            "feature_count": len(schema),
            "description": (
                "Spatial RGB mean/std, grayscale gradient mean/std, and global RGB "
                "statistics. This is an auditable baseline, not a pathology foundation model."
            ),
        },
        "variants": {},
    }
    explanations: dict[str, Any] = {}

    for variant_name, class_weight in (
        ("unweighted", None),
        ("class_weight_balanced", "balanced"),
    ):
        model = fit_linear_classifier(
            features["train"],
            splits["train"].labels,
            class_weight=class_weight,
            regularization_c=config.regularization_c,
            max_iterations=config.max_iterations,
            seed=config.seed,
        )
        validation_logits = decision_scores(model, features["validation"])
        calibration = TemperatureScaler(grid_size=config.calibration_grid_size).fit(
            validation_logits,
            splits["validation"].labels,
        )
        test_logits = decision_scores(model, features["test"])
        uncalibrated_probabilities = softmax(test_logits)
        test_probabilities = calibration.transform(test_logits)

        stress_results = {}
        for stress_name, transform in _stress_functions(config).items():
            stressed_images = transform(splits["test"].images)
            stressed_features = extract_features(
                stressed_images,
                grid_size=config.grid_size,
            )
            stressed_probabilities = calibration.transform(
                decision_scores(model, stressed_features)
            )
            stress_results[stress_name] = classification_panel(
                splits["test"].labels,
                stressed_probabilities,
                class_names=CLASS_NAMES,
                ece_bins=config.ece_bins,
            )

        selected = _select_explanation_sample(
            splits["test"].labels,
            test_probabilities,
        )
        explanation = explain_linear_prediction(
            model,
            features["test"],
            feature_names=schema,
            class_names=CLASS_NAMES,
            probabilities=test_probabilities,
            sample_index=selected,
        )
        explanation["true_class"] = CLASS_NAMES[int(splits["test"].labels[selected])]
        explanation["selection_rule"] = (
            "Highest-confidence external-centre error; if none exist, lowest-confidence sample."
        )
        explanations[variant_name] = explanation

        metrics["variants"][variant_name] = {
            "class_weight": class_weight,
            "temperature": calibration.temperature,
            "external_centre_uncalibrated": classification_panel(
                splits["test"].labels,
                uncalibrated_probabilities,
                class_names=CLASS_NAMES,
                ece_bins=config.ece_bins,
            ),
            "external_centre_test": classification_panel(
                splits["test"].labels,
                test_probabilities,
                class_names=CLASS_NAMES,
                ece_bins=config.ece_bins,
            ),
            "appearance_cluster_slices": slice_metrics(
                splits["test"].labels,
                test_probabilities,
                test_clusters,
            ),
            "stress_tests": stress_results,
        }

    write_outputs(
        output_dir,
        metrics=metrics,
        explanations=explanations,
        config=config,
        data_path=data_path,
    )
    return metrics
