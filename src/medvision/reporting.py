"""Write compact, traceable audit artefacts."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any


def sha256_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _metric_row(name: str, values: dict[str, Any]) -> str:
    return (
        f"| {name} | {values['accuracy']:.4f} | "
        f"{values['balanced_accuracy']:.4f} | {values['macro_f1']:.4f} | "
        f"{values['ece']:.4f} | {values['brier_score']:.4f} |"
    )


def write_outputs(
    output_dir: str | Path,
    *,
    metrics: dict[str, Any],
    explanations: dict[str, Any],
    config: Any,
    data_path: str | Path,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "numpy": version("numpy"),
            "scikit-learn": version("scikit-learn"),
        },
        "config": asdict(config),
        "input": {
            "path": str(data_path),
            "sha256": sha256_digest(data_path),
        },
        "dataset_role": (
            "PathMNIST train/validation originate from NCT-CRC-HE-100K; the official "
            "test split is CRC-VAL-HE-7K from a different clinical centre."
        ),
    }
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "explanations.json", explanations)
    _write_json(output / "run_manifest.json", manifest)

    lines = [
        "# MedVision reliability audit",
        "",
        "> Research/education baseline only. These values are not clinical performance",
        "> claims and must not be used for diagnosis, treatment, or patient triage.",
        "",
        "## External-centre test panel",
        "",
        "| Variant | Accuracy | Balanced accuracy | Macro-F1 | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in metrics["variants"].items():
        lines.append(_metric_row(name, values["external_centre_test"]))
    lines.extend(
        [
            "",
            "## Reliability questions",
            "",
            "- Does class weighting improve minority-class recall without damaging calibration?",
            "- How much does performance degrade under controlled appearance perturbations?",
            "- Which appearance clusters have low accuracy or high confidence?",
            "- Which spatial colour/texture blocks drive individual linear predictions?",
            "",
            "See `metrics.json` for per-class, stress, cluster, calibration, and",
            "selective-prediction details. See `explanations.json` for traceable feature",
            "contributions and `run_manifest.json` for the input hash and environment.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
