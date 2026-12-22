# T32 window operating points

Run from the repository root with the existing local scores and training environment.

```sh
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/operating/run.py
```

Each attack is evaluated separately against the same benign test split of
`all/T32_benign`. The script uses the review_v3 metrics loaders and controls_v2
Sources, aligns windows by ID and checks lengths and labels. AP is non-interpolated
average precision (sum of precision times recall increments), with attacks positive.
The positive fraction is attack_windows / (attack_windows + benign). It varies by
attack, so compare AP within an attack.

The scores are negative message count, F2MD fraction of flagged messages,
one-class ConvAE reconstruction error, TabResnet masked reconstruction error,
and kNN-5 distance for clean pretrained and random-initialized TimesNet.
Compute metrics independently per seed and report arithmetic means and sample
SDs across seeds (ConvAE and TabResnet 0–3, TimesNet 0–2). Fixed rules and
the base diagnostic have one estimate. Empty SD cells indicate one estimate.

## Reading aggregate.csv

Rates are fractions. The suffixes 1permil, 10permil and 50permil denote
0.1%, 1% and 5% FPR targets. Each recall has its achieved test FPR alongside it.

* **roc** reports the last empirical test ROC point within the cap. With B benign
  test windows and cap q, alarm strictly above the (floor(qB) + 1)th highest
  benign test score. This maximizes recall and then achieved FPR under the
  cap, including the no-alarm point. No tie is split and no interpolation is
  used. The script checks both coordinates against the full scikit-learn ROC.
  These thresholds use test negatives and describe discrimination only.
  For length, the shortest windows alone account for 3,107 of 60,142 benign
  windows (5.166%). Any nonempty alarm set therefore exceeds all three caps.
* **val** uses a threshold fixed on benign validation scores before applying it
  to test windows. Following review_v3, alarm strictly above the NumPy linear
  (1 − q) quantile. The calibration_rate is the validation alarm fraction.
  Test FPR may exceed the target. For example, at validation p99, trained
  TimesNet reaches 62.13% GridSybil recall at 1.018% test FPR.

## Label-informed diagnostics

For each attack, controls_v2 LengthIncrement generates pooled out-of-fold
probabilities on the evaluation population using five shuffled stratified
vehicle-group folds (seed 20261205). Logistic regression (L2, C = 100)
uses one-hot length and a link-start indicator. Separate combined fits add
a cubic spline with five knots on the normalized midrank of either ConvAE
reconstruction or trained TimesNet kNN-5. As in controls_v2, ranks and spline
basis use the whole pair without labels. Each fold fits coefficients using
labels from the other folds. Identical inputs can receive different predictions
across folds. Ties are preserved on the final probabilities. These rows measure
attack-specific associations using test labels and have no independent
validation calibration. Their val fields are empty.
