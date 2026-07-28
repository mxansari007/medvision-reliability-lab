# Model card: spatial linear baselines

## Model family

The project compares two multinomial logistic-regression variants:

1. unweighted empirical risk;
2. inverse-frequency balanced class weights.

Both use the same standardized feature vector and L2 regularization. Temperature
scaling is fitted on the official validation split, not the test split.

## Input representation

The feature extractor divides each 28×28 RGB patch into a fixed grid and records:

- per-block RGB means and standard deviations;
- per-block grayscale-gradient means and standard deviations;
- global RGB means and standard deviations.

This representation is deliberately inspectable and laptop-friendly. It is not
presented as a state-of-the-art histopathology encoder.

## Output

The classifier produces one of nine tissue labels and a probability vector.
Probabilities are model confidence scores, not clinical probabilities. Selective
prediction tables show performance at multiple confidence thresholds; they do not
guarantee a target risk after deployment shift.

## Evaluation

- external-centre accuracy, balanced accuracy, and macro-F1;
- per-class precision, recall, F1, and support;
- NLL, multiclass Brier score, and ECE;
- coverage and selective accuracy;
- brightness, contrast, noise, and blur stress panels;
- performance by training-fitted appearance cluster;
- calibrated versus uncalibrated test comparison.

## Explanation contract

The explanation is exactly:

`standardized feature value × predicted-class coefficient`

for the selected sample. It is faithful to the linear logit. It is not causal, does
not localize cells, and does not show what a pathologist would consider diagnostic.

## Risks and failure modes

- stain and scanner variation can dominate colour statistics;
- low-resolution texture features can miss cellular morphology;
- class weights can trade majority precision for minority recall;
- temperature scaling cannot repair a wrong ranking or bad representation;
- ECE depends on binning and sample size;
- a global temperature may hide class-specific miscalibration;
- high-confidence external-centre errors can remain;
- controlled corruptions are not a complete shift model.

## Safeguards

Keep human expert review, preserve abstention, report per-class results, retain raw
input hashes, compare calibrated and uncalibrated panels, and never call this clinical
validation.
