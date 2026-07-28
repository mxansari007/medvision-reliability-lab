# Frozen experiment protocol

## 1. Acquire and verify

Download the official 28×28 PathMNIST archive and validate its published MD5. Keep the
archive unchanged and outside Git.

## 2. Preserve split roles

- train: fit feature standardization and classifier parameters;
- validation: fit temperature only;
- test: final external-centre evaluation only.

When using laptop-scale limits, select a deterministic stratified subset within each
split; never move observations across splits.

## 3. Freeze the comparison

The two variants differ only in class-weight policy. Freeze the feature grid, training
limit, regularization, iteration budget, seed, temperature grid, ECE bins, stress
parameters, and appearance-cluster count before reading the final test panel.

## 4. Evaluate reliability

Report discrimination and calibration together. Preserve:

- aggregate and per-class metrics;
- calibrated and uncalibrated test panels;
- risk/coverage points;
- corruption panels;
- appearance-cluster slices;
- a high-confidence error explanation;
- input hash, configuration, and package versions.

## 5. Compare honestly

Do not select whichever variant wins a single metric. State whether class weighting
changes minority recall, macro-F1, calibration, and robustness, including regressions.
The reported test set is an external-centre benchmark split, not prospective clinical
validation.

## 6. Next experiments

Only after the baseline is frozen:

- compare a small CNN and a pretrained encoder using the identical audit contract;
- add class-conditional or vector calibration;
- evaluate conformal prediction sets with a distinct conformal-calibration split;
- quantify uncertainty with bootstrap intervals;
- test stain normalisation and acquisition-aware shift;
- audit explanation stability under benign perturbations.
