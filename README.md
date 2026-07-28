# MedVision Reliability Lab

A reproducible medical-image evaluation workbench for asking a harder question than
“what is the accuracy?”:

> How does class-imbalance handling change minority recall, probability calibration,
> external-centre performance, stress robustness, and explanation behaviour?

The first benchmark is
[PathMNIST](https://github.com/MedMNIST/MedMNIST), a nine-class colorectal
histopathology task. Its official test set (CRC-VAL-HE-7K) comes from a different
clinical centre than the training/validation data (NCT-CRC-HE-100K), making the
published split useful as a modest, clearly scoped reliability stress test.

> **Research/education only.** This repository is not a medical device, does not
> validate clinical utility, and must not be used for diagnosis, treatment, or triage.

## What is implemented

- official PathMNIST downloader with MD5 validation and raw-data exclusion from Git;
- immutable train / calibration-validation / external-centre test separation;
- deterministic stratified experiment budgets for laptop-scale reproduction;
- auditable spatial colour-and-texture features rather than opaque downloaded weights;
- unweighted versus class-weight-balanced multinomial logistic baselines;
- post-hoc temperature scaling fitted only on validation logits;
- accuracy, balanced accuracy, macro-F1, per-class recall, NLL, Brier score, and ECE;
- risk/coverage tables for confidence-based selective prediction;
- deterministic brightness, contrast, noise, and blur stress tests;
- appearance-cluster slices fitted on training features, then evaluated on test;
- per-sample linear feature contributions with an explicit non-causal interpretation;
- JSON metrics, explanations, run manifest, input hashes, unit tests, and CI.

This is intentionally a trustworthy-ML baseline rather than a “pretty Grad-CAM”
demo. The implementation makes data boundaries and failure modes inspectable before a
CNN or foundation model is introduced.

## Research design

```text
PathMNIST archive + verified MD5
              │
              ├── train ─────────────── fit two imbalance variants
              │                              │
              ├── validation ───────── fit temperature only
              │                              │
              └── external-centre test ──────┼── performance + calibration
                                             ├── risk / coverage
                                             ├── corruption stress tests
                                             ├── appearance-cluster slices
                                             └── feature-contribution audit
```

The comparison does **not** claim class weighting is universally better. It records
the trade-off between macro recall and calibration under one frozen protocol.

## Installation

Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Reproduce the audit

```bash
medvision-audit download --output data/raw/pathmnist.npz

medvision-audit audit \
  --data data/raw/pathmnist.npz \
  --config configs/pathmnist_linear.toml \
  --output artifacts/pathmnist-linear
```

The default training budget is 18,000 stratified observations so the full comparison
can run on a laptop. The published validation and test boundaries are preserved.
Set a limit to `null` in the TOML configuration for the full corresponding split.

Inspect:

- `report.md` for the compact research narrative;
- `metrics.json` for per-class, calibration, stress, and cluster panels;
- `explanations.json` for individual linear feature contributions;
- `run_manifest.json` for data hash, configuration, platform, and package versions.

## Why this is not a toy accuracy notebook

### Imbalance is evaluated as a trade-off

The same feature pipeline and regularization are fitted with and without balanced
class weights. The comparison includes macro-F1 and per-class recall, but also NLL,
Brier, ECE, and coverage. A gain for a rare class cannot silently hide a reliability
cost.

### Calibration and testing are separated

Temperature is selected on validation logits. The external-centre test labels are
never used to tune the classifier or temperature. Both calibrated and uncalibrated
test panels are retained.

### Shift is made visible

PathMNIST's source design provides a different-centre test set. The workbench also
reports controlled appearance corruptions and training-fitted appearance clusters.
Neither is treated as proof of real-world generalisation; both are failure-analysis
tools.

### Explanations are scoped to what the model can support

For the linear baseline, each explanation is a coefficient multiplied by the
standardized feature value. It can reveal which spatial colour or texture block drove
the logit. It cannot identify a biological mechanism or prove that a region is
clinically meaningful.

## Verification

```bash
python -m unittest discover -s tests -v
ruff check .
```

The synthetic test fixture is generated during tests and is never presented as a
benchmark result.

## Measured public-data baseline

A checked-in [PathMNIST result snapshot](results/pathmnist-linear/README.md) records
the command, selected metrics, configuration, and input hash from a real 7,180-sample
external-centre test run. The unweighted baseline reached 0.7979 accuracy and 0.7116
macro-F1. Balanced class weights improved cancer-associated-stroma recall from 0.2423
to 0.2969, but did not improve aggregate macro-F1; the repository reports that
trade-off rather than selecting only a favorable metric.

## Documentation

- [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)
- [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- [`docs/PROJECT_DEFENSE.md`](docs/PROJECT_DEFENSE.md)
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

## Responsible use and limitations

The 28×28 images are heavily downsampled; the baseline does not use slide context,
patient history, scanner metadata, or prospective cohorts. Calibration on one dataset
does not guarantee calibration elsewhere. Class weights do not solve label bias.
Appearance clusters are descriptive, not demographic or causal subgroups. Controlled
corruptions do not represent every pathology-lab shift.

Code is MIT licensed. PathMNIST remains CC BY 4.0 and upstream code is Apache-2.0.
Follow the dataset's citation and attribution requirements.
