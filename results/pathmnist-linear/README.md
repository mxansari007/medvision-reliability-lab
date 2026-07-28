# Measured PathMNIST reliability baseline

This snapshot was produced on 2026-07-29 (Asia/Kolkata) with the official
MD5-verified PathMNIST archive and the checked-in
`configs/pathmnist_linear.toml`. It is a research baseline, not a clinical claim.

## Frozen run

- 18,000 stratified training patches
- 5,000 stratified validation patches for temperature scaling
- all 7,180 official external-centre test patches
- 134 deterministic spatial colour/texture features
- matched unweighted and class-weight-balanced multinomial linear models

## Main result

| Variant | Accuracy | Balanced accuracy | Macro-F1 | ECE | Brier |
|---|---:|---:|---:|---:|---:|
| Unweighted | 0.7979 | 0.7179 | 0.7116 | 0.0534 | 0.3112 |
| Class-weight balanced | 0.7898 | 0.7145 | 0.7073 | 0.0511 | 0.3184 |

Balanced weights did not improve the aggregate discrimination metrics in this frozen
run. They did increase cancer-associated-stroma recall from 0.2423 to 0.2969, while
debris recall decreased slightly from 0.2655 to 0.2625. That is the intended lesson:
an imbalance intervention is a trade-off to measure, not a guaranteed improvement.

At confidence threshold 0.8, the unweighted model answered 61.0% of test cases at
90.3% selective accuracy; the balanced variant answered 59.7% at 90.4%. A retained
high-confidence error still had confidence above 0.999999, so abstention is not a
safety guarantee.

## Shift findings

The lightweight representation was brittle under controlled perturbations. For the
unweighted variant, accuracy fell from 0.7979 on the clean external-centre test to:

- 0.7056 with reduced contrast;
- 0.4922 with increased brightness;
- 0.3777 with box blur;
- 0.3641 with Gaussian noise.

These perturbations are failure probes, not estimates of clinical deployment
frequency.

See [`metrics_summary.json`](metrics_summary.json) for the exact selected values and
[`run_manifest.json`](run_manifest.json) for the input SHA-256 and environment. The
complete generated audit remains reproducible from the root README command.
