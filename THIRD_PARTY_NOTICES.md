# Third-party notices

This repository contains an independent implementation. It does not vendor upstream
code, data, model weights, or patient records.

## MedMNIST / PathMNIST

- Canonical repository: <https://github.com/MedMNIST/MedMNIST>
- Code licence: Apache-2.0
- PathMNIST data licence: CC BY 4.0
- Role: public benchmark and immutable train/validation/test split

The downloader uses the official Zenodo URL and MD5 published in MedMNIST's dataset
registry. Raw data stays outside Git. Users must cite MedMNIST and the original
NCT-CRC-HE-100K / CRC-VAL-HE-7K source work as required upstream.

## NumPy and scikit-learn

- NumPy: <https://github.com/numpy/numpy>, BSD-3-Clause
- scikit-learn: <https://github.com/scikit-learn/scikit-learn>, BSD-3-Clause
- Role: numerical operations, standardization, linear classifiers, metrics, and
  appearance-cluster slicing

Dependency versions are bounded in `pyproject.toml`; the exact installed versions are
written into each run manifest.
