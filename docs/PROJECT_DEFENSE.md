# Project defense guide

## Thirty-second explanation

MedVision Reliability Lab compares unweighted and class-balanced image classifiers on
PathMNIST, but treats macro-F1 as only one part of the answer. Calibration is fitted on
validation data, and the different-centre test is evaluated for class recall,
calibration, risk/coverage, controlled corruptions, appearance clusters, and traceable
linear feature contributions. The contribution is the reproducible audit contract,
not a claim that logistic regression is a novel architecture.

## Architecture walkthrough

1. Verify the official archive against MedMNIST's MD5.
2. Preserve the train, validation, and different-centre test roles.
3. Extract deterministic spatial colour and gradient statistics.
4. Fit matched unweighted and class-balanced multinomial classifiers.
5. Fit one temperature per variant using validation logits only.
6. Evaluate calibrated and uncalibrated probabilities on test.
7. Re-evaluate under frozen brightness, contrast, noise, and blur perturbations.
8. Assign test samples to appearance clusters learned only from training features.
9. Explain the highest-confidence test error using exact linear contributions.
10. Save metrics, explanations, configuration, versions, and input hash.

## Likely professor questions

### Why not begin with a CNN?

A transparent baseline makes leakage, calibration, imbalance, and reporting code easy
to verify. A CNN is a sensible next model, but it should enter the same frozen audit
contract. Starting with a complex encoder can hide whether a claimed improvement comes
from representation, split handling, calibration, or selective reporting.

### What is original if logistic regression already exists?

The classifier is not claimed as novel. The project demonstrates research engineering:
an explicit hypothesis, a controlled imbalance comparison, external-centre testing,
post-hoc calibration, stress and slice analysis, faithful explanations, provenance,
and tests. It creates an honest baseline against which stronger models can be studied.

### Is PathMNIST clinically realistic?

No. It contains highly downsampled image patches and lacks full-slide context and
patient history. The different-centre test is useful evidence of one acquisition
shift, but not prospective clinical validation.

### Why use balanced class weights?

They modify the loss so errors from smaller classes receive more weight. That can
improve minority recall, but may reduce majority precision or distort probability
calibration. The project measures those trade-offs rather than assuming improvement.

### What does temperature scaling change?

It divides all class logits by one positive scalar selected on validation NLL.
Temperature can soften or sharpen confidence without changing the winning class. It
cannot repair poor features, wrong evidence, or domain shift.

### Why report Brier, NLL, and ECE?

They expose different aspects of probability quality. NLL heavily penalizes confident
errors, Brier measures squared probability error across classes, and ECE summarizes
confidence/accuracy gaps in bins. ECE alone can be unstable, so the raw bin table is
saved.

### Does selective prediction make the system safe?

No. A confidence threshold reduces coverage and may increase accuracy on answered
samples in this dataset. Under shift, high-confidence errors can remain. Coverage and
selective accuracy are empirical observations, not safety guarantees.

### What do the appearance clusters mean?

They are unsupervised groups in the handcrafted feature space, fitted on training
observations. They are useful for discovering failure slices, but have no demographic,
biological, or causal interpretation.

### Are the explanations faithful?

They are faithful to the linear logit because each value is the standardized feature
times its class coefficient. They are not explanations of tissue biology and cannot
replace pathologist review.

### How would you extend this for a PhD?

I would keep the protocol fixed and compare a small CNN, a pathology encoder, and
hybrid representations; add group/bootstrap uncertainty, conformal prediction,
class-conditional calibration, stain normalisation, acquisition metadata, and
explanation-stability metrics. The key is to test which reliability failures each
model fixes and which remain.

## Limitations to volunteer

- Low resolution and patch-level labels limit biological interpretation.
- Class weighting is only one imbalance intervention.
- Logistic features are sensitive to stain colour.
- A single validation temperature may hide class-specific errors.
- ECE is bin-dependent.
- K-means slices can be unstable and are not clinical subgroups.
- Synthetic corruptions are incomplete proxies for real lab shift.
- There are no patient-level outcomes or prospective validation.
- The software is research/education only.

## Honest demo sequence

1. Show the input hash and immutable split roles.
2. Compare macro-F1, minority recall, ECE, and Brier across both variants.
3. Point out at least one trade-off or regression.
4. Open a corruption result and an appearance-cluster slice.
5. Trace the highest-confidence error's feature contributions.
6. End with limitations and the next controlled experiment.

Never present synthetic test metrics as PathMNIST results, and never describe this
repository as a medical device.
