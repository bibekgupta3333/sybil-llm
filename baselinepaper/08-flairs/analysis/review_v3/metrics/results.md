# Review v3: extra metrics and paired comparisons against F2MD

## Reading

**Sanity check passed.** All 202 AUROC values checked against the paper's Tables 2-4 (raw and length-matched) and the T = 5 F2MD / residual values in the text are reproduced from the same score files. The largest gap is 0.0005, which is rounding.

**Does any label-free or benign-labeled model beat F2MD on GridSybil? (paired cluster bootstrap, same windows)**

* At **T = 32**, no four-seed label-free or benign-labeled model does.
  * The one-class ConvAE is below F2MD by −0.109 [−0.130, −0.089] raw and −0.105 length-matched.
  * The masked AEs are below by −0.146 to −0.214.
  * The unlabeled ConvAE is below by −0.23 to −0.42.
  * The kinematic residual is also below F2MD: −0.052 [−0.061, −0.044] raw, −0.024 [−0.032, −0.016] length-matched.
* The only model that beats F2MD with a CI excluding 0 is **TimesNet pretrained, kNN-5**. It is benign-labeled and has **one seed**. Its lead is +0.044 [+0.034, +0.055] raw and +0.030 [+0.020, +0.040] length-matched. Its lead over the residual is +0.096 raw and +0.054 length-matched.
  * TimesNet Mahalanobis is +0.037 [+0.026, +0.049] raw, but only +0.001 [−0.010, +0.012] length-matched: a tie.
  * Random-init kNN-5 ties F2MD: −0.003 [−0.022, +0.016].
  * The contaminated encoder is below F2MD: −0.064 for kNN-5, −0.110 for Mahalanobis.
* The **supervised head** (GridSybil labels) beats F2MD by +0.084 [+0.075, +0.095] at T = 32 and +0.076 [+0.062, +0.091] at T = 5.
* At **T = 5**, every label-free or benign-labeled model is below F2MD with a CI excluding 0. The closest is the one-class ConvAE at −0.051 [−0.071, −0.030]. Against the residual it is −0.019 [−0.039, +0.002], a tie.
  * There is no TimesNet at T = 5.

**At an operating point the gap widens. GridSybil, T = 32, recall at a benign test FPR of 1%:**

| Model | Recall at 1% FPR |
|---|---|
| F2MD | 0.677 |
| Residual | 0.630 |
| TimesNet kNN-5 | 0.628 |
| Supervised head | 0.819 |
| One-class ConvAE | 0.185 |
| TabResnet | 0.131 |
| Unlabeled ConvAE | 0.03–0.06 |
| Raw kNN-5 | 0.113 |
| Isolation Forest | 0.014 |
| Length only | 0.016 |

* The benign-val p99 threshold gives almost the same recalls, and realised test FPRs of 0.006–0.013. So p99 transfers from val to test at about the intended rate.
* AUPRC, with GridSybil prevalence 0.318 (0.323 on the mixed test):

| Model | AUPRC |
|---|---|
| Supervised head | 0.927 |
| TimesNet kNN-5 | 0.871 |
| Residual | 0.808 |
| F2MD | 0.794 |
| One-class ConvAE | 0.630 |
| TabResnet | 0.566 |
| Length only | 0.367 |

* So TimesNet's AUROC lead over F2MD shows in AUPRC. It does not show in recall at a 1% FPR, where TimesNet (0.628) is below F2MD (0.677). In AUPRC the residual edges out F2MD.

**DataReplay and DoS.** Prevalence is high there: 0.56 for DataReplay and 0.77 for DoS at T = 32. So AUPRC is high even for weak scores, and the length-only rule's AUPRC (0.93–0.98) is above almost every score. At 1% FPR:

* F2MD recalls 0.36 (DataReplay), 0.82 (DoSRandom) and 0.53 (DoSDisruptive).
* On DoSRandom, one-class reconstruction and the masked AEs reach 0.72–0.89, and random-init TimesNet 0.82–0.84. This is the attack where length matching already left the scores high.
* On DataReplay every learned score recalls ≤ 0.30 at 1% FPR.

**Caveats**

* TimesNet, contaminated TimesNet and the simple baselines are one seed / one fit. Their CIs cover test-vehicle resampling only, not training variation.
* The val thresholds are held fixed in the bootstrap.
* The length-only rule has no usable val-p99 threshold: more than 1% of benign val windows have the smallest n, so the threshold raises no alarm. Its recall at 1% FPR comes from a randomised tie-break inside n = 1.
* Supervised and unlabeled rows use the benign + GridSybil test windows. All of them are also scored by F2MD, so the paired comparison drops no window. Their prevalence differs slightly from the one-class rows.
* The supervised scores at T48, T20, T10 and T5, and the val scores at T64 and T32, are new inference with the saved `best.pt` (`supervised_scores.py`). They reproduce the paper's test AUROCs within 0.0005.

## How the numbers were made

Script `metrics.py` (this folder) on the saved per-window score files (list + sha256 in `provenance.json`); `supervised_scores.py` first scored the supervised ConvAE runs that saved no per-window scores (T48, T20, T10, T5 val + test; T64 and T32 val) with each run's `best.pt` and its package's own `Trainer.predict` (inference only, no training). Positives = attack test windows, negatives = benign test windows of the row's input. Bootstrap: sender-vehicle clusters, 1000 replicates, seed 20261205, each replicate re-weights every seed and the statistic is the seed mean, percentile 95% interval (the `controls_v2` convention).

* **AUPRC** = average precision (tied scores = one threshold). It depends on the share of positives, so each row gives the prevalence = n_pos / (n_pos + n_neg), which is the AUPRC of a random score.
* **Recall @ 1% FPR** = the test ROC curve linearly interpolated at a benign test FPR of exactly 0.01 (a randomised threshold inside the tie group that crosses 1%).
* **Val p99** = threshold `np.quantile(benign val scores, 0.99)` per seed (the paper's p95 rule with q = 0.99; the paper takes p95 the same way: `np.quantile` of the benign val window scores, alarm = score > threshold); reported: recall and realised benign test FPR. The threshold is fixed in the bootstrap. Unlabeled ConvAE and contaminated TimesNet have a mixed val: their p99 uses the benign val windows (labels read for the threshold only); the label-free mixed-val p99 is in `results.json` (`val_mixed_p99_*`). Supervised rows: benign windows of the labelled val split (the paper's supervised operating point is the val 5%-FPR threshold instead). Every row has val scores (none is missing).
* **Length only** = score -n on the same test windows; its val p99 uses the row's benign val n. Because n is an integer and more than 1% of benign val windows have the smallest n, the p99 threshold equals -min(n) and the rule `score > threshold` raises no alarm (recall 0, FPR 0); its recall @ 1% FPR is a randomised tie-break.

## Sanity check: paper AUROCs reproduced from the same files

202 of 202 paper AUROC values (Tables 2-4 raw and length-matched, and the T = 5 F2MD / residual values in the text) are reproduced within 0.001; max |diff| = 0.0005. Failed or missing: 0.

| Row | value | paper | recomputed | abs diff |
|---|---|---|---|---|
| oc_convae|reconstruction|32|GridSybil | raw | 0.734 | 0.7335 | 0.0005 |
| oc_convae|reconstruction|32|GridSybil | length_matched | 0.740 | 0.7402 | 0.0002 |
| mae_resnet|masked_recon|32|GridSybil | raw | 0.696 | 0.6961 | 0.0001 |
| mae_resnet|masked_recon|32|GridSybil | length_matched | 0.678 | 0.6784 | 0.0004 |
| unl_convae|recon|32|GridSybil | raw | 0.612 | 0.6118 | 0.0002 |
| sup_convae|prob|48|GridSybil | raw | 0.928 | 0.9278 | 0.0002 |
| sup_convae|prob|5|GridSybil | raw | 0.909 | 0.9092 | 0.0002 |
| length_only|-n|32|DataReplay | raw | 0.952 | 0.9515 | 0.0005 |
| timesnet_pt|knn_k5|32|GridSybil | raw | 0.886 | 0.8861 | 0.0001 |
| timesnet_pt|knn_k5|32|GridSybil | length_matched | 0.875 | 0.8747 | 0.0003 |
| mix10|knn_k5|32|DoSRandom | raw | 0.208 | 0.2083 | 0.0003 |
| mix10|knn_k5|32|DoSRandom | length_matched | 0.259 | 0.2589 | 0.0001 |
| simple|f2md|32|GridSybil | raw | 0.842 | 0.8423 | 0.0003 |
| simple|f2md|32|GridSybil | length_matched | 0.845 | 0.8450 | 0.0000 |
| simple|residual|32|GridSybil | raw | 0.790 | 0.7902 | 0.0002 |
| simple|residual|32|GridSybil | length_matched | 0.821 | 0.8207 | 0.0003 |
| simple|f2md|5|GridSybil | raw | 0.832 | 0.8324 | 0.0004 |

## Part 1: extra metrics per paper row

Mean ± sample sd over seeds; [CI] = cluster-bootstrap 95% interval of the seed mean. Prev. = positive prevalence of the test set (AUPRC of a random score). Rows in the order of the paper's tables; length-matched rows of the paper are the same scores (Eq. (1) is in Part 2).

### Table 2 rows: GridSybil vs benign

| Row | T | Attack | Seeds | Prev. | AUROC | AUPRC [95% CI] | Recall @ 1% FPR [CI] | Val-p99 recall [CI] | Val-p99 test FPR [CI] | Length only: AUPRC / R@1% |
|---|---|---|---|---|---|---|---|---|---|---|
| One-class ConvAE, reconstruction | 64 | GridSybil | 4 | 0.668 | 0.657 ± 0.004 | 0.804 ± 0.003 [0.764, 0.834] | 0.105 ± 0.005 [0.080, 0.129] | 0.107 ± 0.004 [0.086, 0.129] | 0.011 ± 0.001 [0.008, 0.013] | 0.699 / 0.014 |
| One-class ConvAE, Mahalanobis | 64 | GridSybil | 4 | 0.668 | 0.322 ± 0.015 | 0.591 ± 0.011 [0.534, 0.642] | 0.020 ± 0.005 [0.012, 0.031] | 0.020 ± 0.005 [0.012, 0.031] | 0.010 ± 0.001 [0.008, 0.012] | 0.699 / 0.014 |
| Masked AE TabMlp, masked recon. | 64 | GridSybil | 4 | 0.668 | 0.531 ± 0.002 | 0.707 ± 0.001 [0.657, 0.748] | 0.029 ± 0.001 [0.019, 0.040] | 0.027 ± 0.001 [0.019, 0.037] | 0.010 ± 0.000 [0.008, 0.011] | 0.699 / 0.014 |
| Masked AE TabResnet, masked recon. | 64 | GridSybil | 4 | 0.668 | 0.595 ± 0.003 | 0.754 ± 0.004 [0.709, 0.790] | 0.059 ± 0.007 [0.044, 0.076] | 0.056 ± 0.005 [0.042, 0.071] | 0.009 ± 0.000 [0.008, 0.011] | 0.699 / 0.014 |
| Unlabeled ConvAE, reconstruction | 64 | GridSybil | 4 | 0.668 | 0.482 ± 0.001 | 0.660 ± 0.000 [0.606, 0.704] | 0.012 ± 0.001 [0.009, 0.016] | 0.013 ± 0.001 [0.010, 0.016] | 0.011 ± 0.000 [0.008, 0.013] | 0.699 / 0.014 |
| Unlabeled ConvAE, Mahalanobis | 64 | GridSybil | 4 | 0.668 | 0.340 ± 0.010 | 0.593 ± 0.007 [0.534, 0.646] | 0.011 ± 0.001 [0.006, 0.016] | 0.009 ± 0.001 [0.005, 0.014] | 0.007 ± 0.001 [0.006, 0.010] | 0.699 / 0.014 |
| Supervised ConvAE, head | 64 | GridSybil | 4 | 0.668 | 0.928 ± 0.002 | 0.970 ± 0.001 [0.963, 0.976] | 0.800 ± 0.006 [0.784, 0.814] | 0.798 ± 0.005 [0.782, 0.811] | 0.009 ± 0.001 [0.007, 0.011] | 0.699 / 0.014 |
| Supervised ConvAE, reconstruction | 64 | GridSybil | 4 | 0.668 | 0.481 ± 0.004 | 0.656 ± 0.003 [0.602, 0.701] | 0.010 ± 0.000 [0.007, 0.014] | 0.010 ± 0.000 [0.007, 0.012] | 0.009 ± 0.001 [0.007, 0.011] | 0.699 / 0.014 |
| Length only (-n) | 64 | GridSybil | 1 | 0.668 | 0.535 | 0.699 [0.648, 0.739] | 0.014 [0.012, 0.016] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.699 / 0.014 |
| One-class ConvAE, reconstruction | 48 | GridSybil | 4 | 0.669 | 0.682 ± 0.006 | 0.825 ± 0.003 [0.789, 0.853] | 0.160 ± 0.004 [0.134, 0.186] | 0.153 ± 0.006 [0.128, 0.179] | 0.008 ± 0.001 [0.006, 0.010] | 0.697 / 0.014 |
| One-class ConvAE, Mahalanobis | 48 | GridSybil | 4 | 0.669 | 0.446 ± 0.015 | 0.670 ± 0.020 [0.617, 0.716] | 0.036 ± 0.020 [0.025, 0.050] | 0.034 ± 0.019 [0.024, 0.046] | 0.009 ± 0.001 [0.007, 0.010] | 0.697 / 0.014 |
| Masked AE TabMlp, masked recon. | 48 | GridSybil | 4 | 0.669 | 0.607 ± 0.001 | 0.773 ± 0.001 [0.729, 0.807] | 0.082 ± 0.001 [0.059, 0.109] | 0.076 ± 0.000 [0.053, 0.102] | 0.008 ± 0.000 [0.007, 0.010] | 0.697 / 0.014 |
| Masked AE TabResnet, masked recon. | 48 | GridSybil | 4 | 0.669 | 0.650 ± 0.002 | 0.802 ± 0.001 [0.764, 0.832] | 0.116 ± 0.001 [0.091, 0.143] | 0.110 ± 0.002 [0.086, 0.135] | 0.009 ± 0.000 [0.007, 0.010] | 0.697 / 0.014 |
| Unlabeled ConvAE, reconstruction | 48 | GridSybil | 4 | 0.669 | 0.485 ± 0.001 | 0.662 ± 0.000 [0.608, 0.707] | 0.011 ± 0.001 [0.008, 0.015] | 0.012 ± 0.001 [0.009, 0.015] | 0.010 ± 0.002 [0.008, 0.013] | 0.697 / 0.014 |
| Unlabeled ConvAE, Mahalanobis | 48 | GridSybil | 4 | 0.669 | 0.333 ± 0.006 | 0.585 ± 0.005 [0.526, 0.637] | 0.011 ± 0.001 [0.006, 0.017] | 0.010 ± 0.001 [0.006, 0.015] | 0.008 ± 0.001 [0.006, 0.011] | 0.697 / 0.014 |
| Supervised ConvAE, head | 48 | GridSybil | 4 | 0.669 | 0.928 ± 0.002 | 0.970 ± 0.001 [0.963, 0.976] | 0.805 ± 0.005 [0.788, 0.819] | 0.799 ± 0.005 [0.782, 0.813] | 0.007 ± 0.000 [0.006, 0.009] | 0.697 / 0.014 |
| Supervised ConvAE, reconstruction | 48 | GridSybil | 4 | 0.669 | 0.482 ± 0.003 | 0.656 ± 0.001 [0.602, 0.700] | 0.010 ± 0.000 [0.007, 0.013] | 0.008 ± 0.000 [0.006, 0.010] | 0.008 ± 0.000 [0.006, 0.010] | 0.697 / 0.014 |
| Length only (-n) | 48 | GridSybil | 1 | 0.669 | 0.530 | 0.697 [0.647, 0.737] | 0.014 [0.012, 0.016] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.697 / 0.014 |
| One-class ConvAE, reconstruction | 32 | GridSybil | 4 | 0.318 | 0.734 ± 0.003 | 0.630 ± 0.003 [0.584, 0.672] | 0.185 ± 0.004 [0.162, 0.211] | 0.182 ± 0.004 [0.158, 0.205] | 0.009 ± 0.000 [0.008, 0.011] | 0.367 / 0.016 |
| One-class ConvAE, Mahalanobis | 32 | GridSybil | 4 | 0.318 | 0.505 ± 0.012 | 0.403 ± 0.034 [0.353, 0.449] | 0.066 ± 0.035 [0.052, 0.082] | 0.066 ± 0.034 [0.053, 0.081] | 0.010 ± 0.000 [0.008, 0.011] | 0.367 / 0.016 |
| Masked AE TabMlp, masked recon. | 32 | GridSybil | 4 | 0.318 | 0.657 ± 0.002 | 0.514 ± 0.001 [0.459, 0.562] | 0.093 ± 0.001 [0.072, 0.114] | 0.087 ± 0.002 [0.068, 0.106] | 0.009 ± 0.000 [0.008, 0.010] | 0.367 / 0.016 |
| Masked AE TabResnet, masked recon. | 32 | GridSybil | 4 | 0.318 | 0.696 ± 0.001 | 0.566 ± 0.001 [0.513, 0.612] | 0.131 ± 0.002 [0.108, 0.154] | 0.127 ± 0.001 [0.105, 0.149] | 0.009 ± 0.000 [0.008, 0.010] | 0.367 / 0.016 |
| Unlabeled ConvAE, reconstruction | 32 | GridSybil | 4 | 0.323 | 0.612 ± 0.004 | 0.434 ± 0.004 [0.374, 0.489] | 0.032 ± 0.003 [0.023, 0.041] | 0.035 ± 0.001 [0.028, 0.043] | 0.011 ± 0.001 [0.009, 0.014] | 0.373 / 0.017 |
| Unlabeled ConvAE, Mahalanobis | 32 | GridSybil | 4 | 0.323 | 0.421 ± 0.024 | 0.340 ± 0.010 [0.283, 0.393] | 0.055 ± 0.008 [0.037, 0.077] | 0.054 ± 0.009 [0.036, 0.076] | 0.009 ± 0.001 [0.008, 0.011] | 0.373 / 0.017 |
| Supervised ConvAE, head | 32 | GridSybil | 4 | 0.323 | 0.929 ± 0.002 | 0.927 ± 0.001 [0.914, 0.937] | 0.819 ± 0.002 [0.804, 0.833] | 0.821 ± 0.001 [0.805, 0.834] | 0.011 ± 0.001 [0.009, 0.013] | 0.373 / 0.017 |
| Supervised ConvAE, reconstruction | 32 | GridSybil | 4 | 0.323 | 0.597 ± 0.002 | 0.413 ± 0.002 [0.355, 0.466] | 0.029 ± 0.002 [0.022, 0.038] | 0.029 ± 0.003 [0.023, 0.036] | 0.010 ± 0.000 [0.008, 0.012] | 0.373 / 0.017 |
| Length only (-n) | 32 | GridSybil | 1 | 0.318 | 0.559 | 0.367 [0.323, 0.414] | 0.016 [0.014, 0.018] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.367 / 0.016 |
| One-class ConvAE, reconstruction | 20 | GridSybil | 4 | 0.310 | 0.756 ± 0.010 | 0.663 ± 0.014 [0.618, 0.704] | 0.234 ± 0.016 [0.203, 0.265] | 0.233 ± 0.015 [0.204, 0.262] | 0.010 ± 0.000 [0.008, 0.011] | 0.348 / 0.015 |
| One-class ConvAE, Mahalanobis | 20 | GridSybil | 4 | 0.310 | 0.540 ± 0.029 | 0.425 ± 0.052 [0.374, 0.472] | 0.070 ± 0.039 [0.054, 0.087] | 0.071 ± 0.039 [0.055, 0.087] | 0.010 ± 0.000 [0.009, 0.012] | 0.348 / 0.015 |
| Masked AE TabMlp, masked recon. | 20 | GridSybil | 4 | 0.310 | 0.667 ± 0.002 | 0.520 ± 0.003 [0.464, 0.570] | 0.104 ± 0.005 [0.081, 0.130] | 0.098 ± 0.005 [0.075, 0.122] | 0.008 ± 0.000 [0.007, 0.010] | 0.348 / 0.015 |
| Masked AE TabResnet, masked recon. | 20 | GridSybil | 4 | 0.310 | 0.707 ± 0.001 | 0.569 ± 0.002 [0.515, 0.616] | 0.135 ± 0.002 [0.108, 0.163] | 0.126 ± 0.004 [0.101, 0.153] | 0.008 ± 0.001 [0.007, 0.009] | 0.348 / 0.015 |
| Unlabeled ConvAE, reconstruction | 20 | GridSybil | 4 | 0.314 | 0.619 ± 0.001 | 0.427 ± 0.002 [0.367, 0.482] | 0.033 ± 0.001 [0.024, 0.042] | 0.036 ± 0.001 [0.028, 0.044] | 0.011 ± 0.000 [0.009, 0.013] | 0.354 / 0.016 |
| Unlabeled ConvAE, Mahalanobis | 20 | GridSybil | 4 | 0.314 | 0.468 ± 0.016 | 0.350 ± 0.010 [0.292, 0.407] | 0.032 ± 0.003 [0.022, 0.043] | 0.033 ± 0.003 [0.024, 0.044] | 0.010 ± 0.001 [0.009, 0.012] | 0.354 / 0.016 |
| Supervised ConvAE, head | 20 | GridSybil | 4 | 0.314 | 0.924 ± 0.001 | 0.920 ± 0.000 [0.906, 0.932] | 0.806 ± 0.002 [0.788, 0.822] | 0.808 ± 0.002 [0.791, 0.824] | 0.012 ± 0.001 [0.010, 0.013] | 0.354 / 0.016 |
| Supervised ConvAE, reconstruction | 20 | GridSybil | 4 | 0.314 | 0.606 ± 0.004 | 0.405 ± 0.004 [0.346, 0.459] | 0.027 ± 0.002 [0.020, 0.035] | 0.027 ± 0.001 [0.022, 0.034] | 0.010 ± 0.000 [0.009, 0.012] | 0.354 / 0.016 |
| Length only (-n) | 20 | GridSybil | 1 | 0.310 | 0.547 | 0.348 [0.304, 0.393] | 0.015 [0.013, 0.017] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.348 / 0.015 |
| One-class ConvAE, reconstruction | 10 | GridSybil | 4 | 0.300 | 0.759 ± 0.002 | 0.662 ± 0.003 [0.616, 0.704] | 0.257 ± 0.006 [0.222, 0.292] | 0.256 ± 0.006 [0.221, 0.291] | 0.010 ± 0.000 [0.009, 0.011] | 0.319 / 0.013 |
| One-class ConvAE, Mahalanobis | 10 | GridSybil | 4 | 0.300 | 0.616 ± 0.018 | 0.488 ± 0.053 [0.433, 0.536] | 0.105 ± 0.068 [0.085, 0.126] | 0.101 ± 0.069 [0.081, 0.121] | 0.009 ± 0.000 [0.008, 0.010] | 0.319 / 0.013 |
| Masked AE TabMlp, masked recon. | 10 | GridSybil | 4 | 0.300 | 0.668 ± 0.002 | 0.512 ± 0.004 [0.451, 0.564] | 0.113 ± 0.005 [0.084, 0.143] | 0.105 ± 0.005 [0.078, 0.134] | 0.009 ± 0.000 [0.008, 0.010] | 0.319 / 0.013 |
| Masked AE TabResnet, masked recon. | 10 | GridSybil | 4 | 0.300 | 0.693 ± 0.006 | 0.555 ± 0.011 [0.498, 0.605] | 0.148 ± 0.014 [0.116, 0.180] | 0.142 ± 0.013 [0.112, 0.174] | 0.009 ± 0.000 [0.008, 0.010] | 0.319 / 0.013 |
| Unlabeled ConvAE, reconstruction | 10 | GridSybil | 4 | 0.303 | 0.636 ± 0.003 | 0.426 ± 0.002 [0.366, 0.483] | 0.031 ± 0.002 [0.024, 0.039] | 0.033 ± 0.002 [0.027, 0.040] | 0.011 ± 0.000 [0.009, 0.013] | 0.323 / 0.014 |
| Unlabeled ConvAE, Mahalanobis | 10 | GridSybil | 4 | 0.303 | 0.530 ± 0.020 | 0.362 ± 0.016 [0.306, 0.417] | 0.024 ± 0.002 [0.019, 0.032] | 0.025 ± 0.002 [0.020, 0.031] | 0.010 ± 0.000 [0.009, 0.011] | 0.323 / 0.014 |
| Supervised ConvAE, head | 10 | GridSybil | 4 | 0.303 | 0.916 ± 0.001 | 0.911 ± 0.001 [0.895, 0.925] | 0.795 ± 0.004 [0.776, 0.814] | 0.798 ± 0.004 [0.779, 0.816] | 0.012 ± 0.001 [0.010, 0.014] | 0.323 / 0.014 |
| Supervised ConvAE, reconstruction | 10 | GridSybil | 4 | 0.303 | 0.625 ± 0.005 | 0.412 ± 0.006 [0.354, 0.468] | 0.030 ± 0.002 [0.023, 0.038] | 0.030 ± 0.002 [0.024, 0.036] | 0.010 ± 0.000 [0.008, 0.011] | 0.323 / 0.014 |
| Length only (-n) | 10 | GridSybil | 1 | 0.300 | 0.530 | 0.319 [0.276, 0.364] | 0.013 [0.012, 0.015] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.319 / 0.013 |
| One-class ConvAE, reconstruction | 5 | GridSybil | 4 | 0.294 | 0.782 ± 0.001 | 0.686 ± 0.003 [0.640, 0.727] | 0.273 ± 0.004 [0.235, 0.312] | 0.274 ± 0.005 [0.236, 0.312] | 0.010 ± 0.000 [0.009, 0.012] | 0.303 / 0.013 |
| One-class ConvAE, Mahalanobis | 5 | GridSybil | 4 | 0.294 | 0.608 ± 0.013 | 0.478 ± 0.051 [0.421, 0.529] | 0.097 ± 0.059 [0.075, 0.119] | 0.094 ± 0.059 [0.074, 0.116] | 0.009 ± 0.000 [0.008, 0.010] | 0.303 / 0.013 |
| Masked AE TabMlp, masked recon. | 5 | GridSybil | 4 | 0.294 | 0.653 ± 0.003 | 0.490 ± 0.004 [0.425, 0.545] | 0.094 ± 0.005 [0.067, 0.121] | 0.083 ± 0.006 [0.059, 0.108] | 0.009 ± 0.000 [0.008, 0.010] | 0.303 / 0.013 |
| Masked AE TabResnet, masked recon. | 5 | GridSybil | 4 | 0.294 | 0.685 ± 0.001 | 0.549 ± 0.003 [0.490, 0.600] | 0.145 ± 0.004 [0.112, 0.179] | 0.139 ± 0.005 [0.108, 0.172] | 0.009 ± 0.000 [0.008, 0.010] | 0.303 / 0.013 |
| Unlabeled ConvAE, reconstruction | 5 | GridSybil | 4 | 0.297 | 0.643 ± 0.002 | 0.420 ± 0.001 [0.360, 0.477] | 0.028 ± 0.001 [0.022, 0.034] | 0.031 ± 0.002 [0.026, 0.037] | 0.011 ± 0.000 [0.010, 0.013] | 0.307 / 0.013 |
| Unlabeled ConvAE, Mahalanobis | 5 | GridSybil | 4 | 0.297 | 0.580 ± 0.002 | 0.398 ± 0.007 [0.337, 0.456] | 0.025 ± 0.003 [0.020, 0.030] | 0.024 ± 0.003 [0.020, 0.029] | 0.010 ± 0.000 [0.009, 0.011] | 0.307 / 0.013 |
| Supervised ConvAE, head | 5 | GridSybil | 4 | 0.297 | 0.909 ± 0.002 | 0.904 ± 0.002 [0.886, 0.920] | 0.786 ± 0.009 [0.765, 0.807] | 0.790 ± 0.010 [0.770, 0.810] | 0.013 ± 0.001 [0.010, 0.015] | 0.307 / 0.013 |
| Supervised ConvAE, reconstruction | 5 | GridSybil | 4 | 0.297 | 0.626 ± 0.005 | 0.404 ± 0.003 [0.345, 0.461] | 0.024 ± 0.001 [0.019, 0.029] | 0.027 ± 0.001 [0.022, 0.031] | 0.011 ± 0.000 [0.010, 0.013] | 0.307 / 0.013 |
| Length only (-n) | 5 | GridSybil | 1 | 0.294 | 0.517 | 0.303 [0.260, 0.348] | 0.013 [0.012, 0.014] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.303 / 0.013 |

### Table 3 rows: unseen attacks vs benign

| Row | T | Attack | Seeds | Prev. | AUROC | AUPRC [95% CI] | Recall @ 1% FPR [CI] | Val-p99 recall [CI] | Val-p99 test FPR [CI] | Length only: AUPRC / R@1% |
|---|---|---|---|---|---|---|---|---|---|---|
| One-class ConvAE, reconstruction | 32 | DataReplay | 4 | 0.559 | 0.387 ± 0.010 | 0.493 ± 0.007 [0.437, 0.543] | 0.022 ± 0.003 [0.017, 0.028] | 0.022 ± 0.003 [0.017, 0.027] | 0.009 ± 0.000 [0.008, 0.011] | 0.934 / 0.136 |
| One-class ConvAE, Mahalanobis | 32 | DataReplay | 4 | 0.559 | 0.342 ± 0.017 | 0.461 ± 0.012 [0.405, 0.511] | 0.001 ± 0.003 [0.001, 0.002] | 0.001 ± 0.002 [0.001, 0.002] | 0.010 ± 0.000 [0.008, 0.012] | 0.934 / 0.136 |
| Masked AE TabMlp, masked recon. | 32 | DataReplay | 4 | 0.559 | 0.693 ± 0.003 | 0.723 ± 0.003 [0.676, 0.762] | 0.059 ± 0.003 [0.048, 0.070] | 0.055 ± 0.002 [0.045, 0.065] | 0.009 ± 0.000 [0.008, 0.010] | 0.934 / 0.136 |
| Masked AE TabResnet, masked recon. | 32 | DataReplay | 4 | 0.559 | 0.695 ± 0.008 | 0.728 ± 0.005 [0.680, 0.767] | 0.058 ± 0.002 [0.048, 0.069] | 0.057 ± 0.002 [0.047, 0.067] | 0.009 ± 0.000 [0.008, 0.010] | 0.934 / 0.136 |
| Supervised ConvAE, head | 32 | DataReplay | 4 | 0.627 | 0.849 ± 0.017 | 0.868 ± 0.013 [0.836, 0.893] | 0.144 ± 0.005 [0.122, 0.165] | 0.147 ± 0.005 [0.125, 0.168] | 0.011 ± 0.001 [0.009, 0.013] | 0.950 / 0.142 |
| Length only (-n) | 32 | DataReplay | 1 | 0.559 | 0.952 | 0.934 [0.918, 0.946] | 0.136 [0.127, 0.146] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.934 / 0.136 |
| One-class ConvAE, reconstruction | 32 | DoSRandom | 4 | 0.769 | 0.967 ± 0.005 | 0.990 ± 0.001 [0.987, 0.991] | 0.723 ± 0.035 [0.707, 0.741] | 0.715 ± 0.034 [0.707, 0.723] | 0.009 ± 0.000 [0.008, 0.011] | 0.981 / 0.172 |
| One-class ConvAE, Mahalanobis | 32 | DoSRandom | 4 | 0.769 | 0.884 ± 0.036 | 0.945 ± 0.021 [0.932, 0.955] | 0.090 ± 0.103 [0.071, 0.106] | 0.088 ± 0.102 [0.080, 0.097] | 0.010 ± 0.000 [0.008, 0.012] | 0.981 / 0.172 |
| Masked AE TabMlp, masked recon. | 32 | DoSRandom | 4 | 0.769 | 0.988 ± 0.001 | 0.996 ± 0.000 [0.995, 0.997] | 0.821 ± 0.007 [0.804, 0.836] | 0.807 ± 0.006 [0.800, 0.814] | 0.009 ± 0.000 [0.008, 0.010] | 0.981 / 0.172 |
| Masked AE TabResnet, masked recon. | 32 | DoSRandom | 4 | 0.769 | 0.994 ± 0.000 | 0.998 ± 0.000 [0.997, 0.998] | 0.889 ± 0.007 [0.878, 0.899] | 0.883 ± 0.007 [0.877, 0.888] | 0.009 ± 0.000 [0.008, 0.010] | 0.981 / 0.172 |
| Supervised ConvAE, head | 32 | DoSRandom | 4 | 0.815 | 0.727 ± 0.071 | 0.878 ± 0.042 [0.852, 0.899] | 0.013 ± 0.017 [0.010, 0.016] | 0.015 ± 0.020 [0.014, 0.016] | 0.011 ± 0.001 [0.009, 0.013] | 0.986 / 0.180 |
| Length only (-n) | 32 | DoSRandom | 1 | 0.769 | 0.967 | 0.981 [0.976, 0.985] | 0.172 [0.161, 0.186] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.981 / 0.172 |
| One-class ConvAE, reconstruction | 32 | DoSDisruptive | 4 | 0.769 | 0.598 ± 0.012 | 0.856 ± 0.006 [0.830, 0.879] | 0.174 ± 0.016 [0.155, 0.196] | 0.170 ± 0.016 [0.152, 0.189] | 0.009 ± 0.000 [0.008, 0.011] | 0.981 / 0.172 |
| One-class ConvAE, Mahalanobis | 32 | DoSDisruptive | 4 | 0.769 | 0.587 ± 0.026 | 0.828 ± 0.022 [0.793, 0.855] | 0.020 ± 0.027 [0.014, 0.025] | 0.020 ± 0.027 [0.016, 0.024] | 0.010 ± 0.000 [0.008, 0.012] | 0.981 / 0.172 |
| Masked AE TabMlp, masked recon. | 32 | DoSDisruptive | 4 | 0.769 | 0.851 ± 0.006 | 0.948 ± 0.002 [0.936, 0.957] | 0.326 ± 0.012 [0.305, 0.350] | 0.318 ± 0.011 [0.299, 0.338] | 0.009 ± 0.000 [0.008, 0.010] | 0.981 / 0.172 |
| Masked AE TabResnet, masked recon. | 32 | DoSDisruptive | 4 | 0.769 | 0.859 ± 0.004 | 0.950 ± 0.001 [0.940, 0.959] | 0.325 ± 0.008 [0.304, 0.347] | 0.320 ± 0.007 [0.301, 0.340] | 0.009 ± 0.000 [0.008, 0.010] | 0.981 / 0.172 |
| Supervised ConvAE, head | 32 | DoSDisruptive | 4 | 0.815 | 0.858 ± 0.022 | 0.950 ± 0.008 [0.938, 0.960] | 0.182 ± 0.013 [0.165, 0.199] | 0.185 ± 0.014 [0.168, 0.201] | 0.011 ± 0.001 [0.009, 0.013] | 0.986 / 0.180 |
| Length only (-n) | 32 | DoSDisruptive | 1 | 0.769 | 0.967 | 0.981 [0.976, 0.985] | 0.172 [0.161, 0.186] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.981 / 0.172 |
| One-class ConvAE, reconstruction | 5 | DataReplay | 4 | 0.262 | 0.664 ± 0.010 | 0.368 ± 0.011 [0.319, 0.414] | 0.054 ± 0.009 [0.044, 0.063] | 0.054 ± 0.009 [0.045, 0.063] | 0.010 ± 0.000 [0.009, 0.012] | 0.796 / 0.144 |
| One-class ConvAE, Mahalanobis | 5 | DataReplay | 4 | 0.262 | 0.754 ± 0.054 | 0.421 ± 0.055 [0.370, 0.468] | 0.005 ± 0.002 [0.002, 0.008] | 0.005 ± 0.002 [0.002, 0.008] | 0.009 ± 0.000 [0.008, 0.010] | 0.796 / 0.144 |
| Masked AE TabMlp, masked recon. | 5 | DataReplay | 4 | 0.262 | 0.750 ± 0.008 | 0.473 ± 0.009 [0.416, 0.523] | 0.046 ± 0.002 [0.036, 0.055] | 0.043 ± 0.001 [0.034, 0.052] | 0.009 ± 0.000 [0.008, 0.010] | 0.796 / 0.144 |
| Masked AE TabResnet, masked recon. | 5 | DataReplay | 4 | 0.262 | 0.749 ± 0.008 | 0.488 ± 0.007 [0.431, 0.538] | 0.060 ± 0.003 [0.049, 0.071] | 0.057 ± 0.003 [0.047, 0.067] | 0.009 ± 0.000 [0.008, 0.010] | 0.796 / 0.144 |
| Length only (-n) | 5 | DataReplay | 1 | 0.262 | 0.941 | 0.796 [0.759, 0.826] | 0.144 [0.138, 0.151] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.796 / 0.144 |
| One-class ConvAE, reconstruction | 5 | DoSRandom | 4 | 0.476 | 0.991 ± 0.002 | 0.992 ± 0.002 [0.990, 0.993] | 0.886 ± 0.018 [0.879, 0.892] | 0.887 ± 0.017 [0.883, 0.892] | 0.010 ± 0.000 [0.009, 0.012] | 0.937 / 0.182 |
| One-class ConvAE, Mahalanobis | 5 | DoSRandom | 4 | 0.476 | 0.936 ± 0.024 | 0.876 ± 0.046 [0.849, 0.897] | 0.108 ± 0.054 [0.093, 0.123] | 0.101 ± 0.052 [0.088, 0.114] | 0.009 ± 0.000 [0.008, 0.010] | 0.937 / 0.182 |
| Masked AE TabMlp, masked recon. | 5 | DoSRandom | 4 | 0.476 | 0.990 ± 0.001 | 0.988 ± 0.001 [0.985, 0.990] | 0.782 ± 0.009 [0.766, 0.794] | 0.766 ± 0.011 [0.758, 0.773] | 0.009 ± 0.000 [0.008, 0.010] | 0.937 / 0.182 |
| Masked AE TabResnet, masked recon. | 5 | DoSRandom | 4 | 0.476 | 0.993 ± 0.000 | 0.992 ± 0.000 [0.990, 0.994] | 0.864 ± 0.006 [0.853, 0.875] | 0.853 ± 0.009 [0.848, 0.859] | 0.009 ± 0.000 [0.008, 0.010] | 0.937 / 0.182 |
| Length only (-n) | 5 | DoSRandom | 1 | 0.476 | 0.969 | 0.937 [0.923, 0.948] | 0.182 [0.173, 0.191] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.937 / 0.182 |
| One-class ConvAE, reconstruction | 5 | DoSDisruptive | 4 | 0.476 | 0.792 ± 0.009 | 0.792 ± 0.010 [0.761, 0.821] | 0.335 ± 0.035 [0.316, 0.356] | 0.335 ± 0.033 [0.317, 0.355] | 0.010 ± 0.000 [0.009, 0.012] | 0.937 / 0.182 |
| One-class ConvAE, Mahalanobis | 5 | DoSDisruptive | 4 | 0.476 | 0.878 ± 0.034 | 0.782 ± 0.039 [0.741, 0.815] | 0.052 ± 0.017 [0.042, 0.063] | 0.048 ± 0.016 [0.039, 0.058] | 0.009 ± 0.000 [0.008, 0.010] | 0.937 / 0.182 |
| Masked AE TabMlp, masked recon. | 5 | DoSDisruptive | 4 | 0.476 | 0.887 ± 0.009 | 0.871 ± 0.007 [0.847, 0.891] | 0.301 ± 0.006 [0.279, 0.322] | 0.292 ± 0.006 [0.273, 0.312] | 0.009 ± 0.000 [0.008, 0.010] | 0.937 / 0.182 |
| Masked AE TabResnet, masked recon. | 5 | DoSDisruptive | 4 | 0.476 | 0.886 ± 0.005 | 0.876 ± 0.004 [0.854, 0.895] | 0.325 ± 0.013 [0.302, 0.347] | 0.316 ± 0.014 [0.298, 0.336] | 0.009 ± 0.000 [0.008, 0.010] | 0.937 / 0.182 |
| Length only (-n) | 5 | DoSDisruptive | 1 | 0.476 | 0.969 | 0.937 [0.923, 0.948] | 0.182 [0.173, 0.191] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.937 / 0.182 |

### Table 4 rows: TimesNet (seed 0) and simple baselines, T = 32

| Row | T | Attack | Seeds | Prev. | AUROC | AUPRC [95% CI] | Recall @ 1% FPR [CI] | Val-p99 recall [CI] | Val-p99 test FPR [CI] | Length only: AUPRC / R@1% |
|---|---|---|---|---|---|---|---|---|---|---|
| TimesNet pretrained, kNN-5 | 32 | GridSybil | 1 | 0.318 | 0.886 | 0.871 [0.852, 0.888] | 0.628 [0.605, 0.652] | 0.630 [0.608, 0.651] | 0.010 [0.008, 0.013] | 0.367 / 0.016 |
| TimesNet pretrained, Mahalanobis | 32 | GridSybil | 1 | 0.318 | 0.880 | 0.843 [0.820, 0.865] | 0.438 [0.413, 0.466] | 0.429 [0.409, 0.449] | 0.009 [0.008, 0.011] | 0.367 / 0.016 |
| TimesNet random-init, kNN-5 | 32 | GridSybil | 1 | 0.318 | 0.839 | 0.754 [0.715, 0.789] | 0.228 [0.201, 0.257] | 0.238 [0.212, 0.264] | 0.011 [0.009, 0.013] | 0.367 / 0.016 |
| TimesNet random-init, Mahalanobis | 32 | GridSybil | 1 | 0.318 | 0.673 | 0.534 [0.484, 0.582] | 0.112 [0.090, 0.134] | 0.112 [0.091, 0.133] | 0.010 [0.008, 0.011] | 0.367 / 0.016 |
| TimesNet contaminated (10% of the attack), kNN-5 | 32 | GridSybil | 1 | 0.318 | 0.778 | 0.568 [0.517, 0.619] | 0.029 [0.022, 0.039] | 0.027 [0.023, 0.033] | 0.010 [0.008, 0.012] | 0.367 / 0.016 |
| TimesNet contaminated (10% of the attack), Mahalanobis | 32 | GridSybil | 1 | 0.318 | 0.732 | 0.490 [0.438, 0.541] | 0.025 [0.019, 0.033] | 0.026 [0.021, 0.032] | 0.010 [0.009, 0.012] | 0.367 / 0.016 |
| F2MD checks (share of flagged messages) | 32 | GridSybil | 1 | 0.318 | 0.842 | 0.794 [0.771, 0.815] | 0.677 [0.655, 0.698] | 0.674 [0.654, 0.694] | 0.009 [0.007, 0.011] | 0.367 / 0.016 |
| Kinematic residual (mean) | 32 | GridSybil | 1 | 0.318 | 0.790 | 0.808 [0.784, 0.830] | 0.630 [0.606, 0.655] | 0.635 [0.613, 0.659] | 0.011 [0.009, 0.013] | 0.367 / 0.016 |
| Raw kNN-5 | 32 | GridSybil | 1 | 0.318 | 0.636 | 0.517 [0.463, 0.566] | 0.113 [0.091, 0.135] | 0.114 [0.094, 0.135] | 0.011 [0.009, 0.013] | 0.367 / 0.016 |
| Isolation Forest | 32 | GridSybil | 1 | 0.318 | 0.430 | 0.291 [0.247, 0.338] | 0.014 [0.008, 0.021] | 0.017 [0.010, 0.024] | 0.013 [0.010, 0.015] | 0.367 / 0.016 |
| TimesNet pretrained, kNN-5 | 32 | DataReplay | 1 | 0.559 | 0.840 | 0.842 [0.811, 0.868] | 0.053 [0.040, 0.073] | 0.056 [0.051, 0.062] | 0.010 [0.008, 0.012] | 0.934 / 0.136 |
| TimesNet pretrained, Mahalanobis | 32 | DataReplay | 1 | 0.559 | 0.946 | 0.937 [0.923, 0.949] | 0.211 [0.185, 0.243] | 0.199 [0.184, 0.216] | 0.009 [0.008, 0.011] | 0.934 / 0.136 |
| TimesNet random-init, kNN-5 | 32 | DataReplay | 1 | 0.559 | 0.867 | 0.869 [0.842, 0.892] | 0.087 [0.074, 0.104] | 0.095 [0.086, 0.105] | 0.011 [0.009, 0.013] | 0.934 / 0.136 |
| TimesNet random-init, Mahalanobis | 32 | DataReplay | 1 | 0.559 | 0.944 | 0.943 [0.929, 0.954] | 0.299 [0.271, 0.325] | 0.297 [0.279, 0.316] | 0.010 [0.008, 0.011] | 0.934 / 0.136 |
| TimesNet contaminated (10% of the attack), kNN-5 | 32 | DataReplay | 1 | 0.559 | 0.525 | 0.587 [0.534, 0.635] | 0.010 [0.008, 0.014] | 0.010 [0.008, 0.012] | 0.010 [0.008, 0.012] | 0.934 / 0.136 |
| TimesNet contaminated (10% of the attack), Mahalanobis | 32 | DataReplay | 1 | 0.559 | 0.852 | 0.827 [0.794, 0.854] | 0.040 [0.032, 0.050] | 0.039 [0.034, 0.045] | 0.010 [0.008, 0.011] | 0.934 / 0.136 |
| F2MD checks (share of flagged messages) | 32 | DataReplay | 1 | 0.559 | 0.659 | 0.715 [0.679, 0.748] | 0.355 [0.337, 0.374] | 0.355 [0.338, 0.373] | 0.009 [0.007, 0.012] | 0.934 / 0.136 |
| Kinematic residual (mean) | 32 | DataReplay | 1 | 0.559 | 0.218 | 0.594 [0.546, 0.635] | 0.134 [0.123, 0.147] | 0.136 [0.125, 0.148] | 0.011 [0.009, 0.013] | 0.934 / 0.136 |
| Raw kNN-5 | 32 | DataReplay | 1 | 0.559 | 0.150 | 0.381 [0.335, 0.426] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.009, 0.013] | 0.934 / 0.136 |
| Isolation Forest | 32 | DataReplay | 1 | 0.559 | 0.051 | 0.362 [0.316, 0.406] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.013 [0.010, 0.015] | 0.934 / 0.136 |
| TimesNet pretrained, kNN-5 | 32 | DoSRandom | 1 | 0.769 | 0.971 | 0.987 [0.983, 0.990] | 0.295 [0.255, 0.349] | 0.304 [0.289, 0.319] | 0.010 [0.008, 0.012] | 0.981 / 0.172 |
| TimesNet pretrained, Mahalanobis | 32 | DoSRandom | 1 | 0.769 | 0.960 | 0.978 [0.973, 0.982] | 0.210 [0.193, 0.234] | 0.199 [0.194, 0.204] | 0.009 [0.008, 0.011] | 0.981 / 0.172 |
| TimesNet random-init, kNN-5 | 32 | DoSRandom | 1 | 0.769 | 0.993 | 0.998 [0.997, 0.998] | 0.820 [0.797, 0.849] | 0.837 [0.829, 0.843] | 0.011 [0.009, 0.013] | 0.981 / 0.172 |
| TimesNet random-init, Mahalanobis | 32 | DoSRandom | 1 | 0.769 | 0.995 | 0.998 [0.997, 0.998] | 0.842 [0.821, 0.858] | 0.841 [0.829, 0.852] | 0.010 [0.008, 0.011] | 0.981 / 0.172 |
| TimesNet contaminated (10% of the attack), kNN-5 | 32 | DoSRandom | 1 | 0.769 | 0.208 | 0.620 [0.569, 0.663] | 0.001 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.010 [0.008, 0.012] | 0.981 / 0.172 |
| TimesNet contaminated (10% of the attack), Mahalanobis | 32 | DoSRandom | 1 | 0.769 | 0.244 | 0.650 [0.600, 0.695] | 0.003 [0.003, 0.004] | 0.003 [0.002, 0.004] | 0.009 [0.008, 0.011] | 0.981 / 0.172 |
| F2MD checks (share of flagged messages) | 32 | DoSRandom | 1 | 0.769 | 0.906 | 0.959 [0.951, 0.965] | 0.823 [0.817, 0.829] | 0.823 [0.817, 0.829] | 0.009 [0.007, 0.012] | 0.981 / 0.172 |
| Kinematic residual (mean) | 32 | DoSRandom | 1 | 0.769 | 0.029 | 0.769 [0.727, 0.803] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.009, 0.013] | 0.981 / 0.172 |
| Raw kNN-5 | 32 | DoSRandom | 1 | 0.769 | 0.545 | 0.770 [0.727, 0.805] | 0.003 [0.002, 0.005] | 0.004 [0.002, 0.005] | 0.011 [0.009, 0.013] | 0.981 / 0.172 |
| Isolation Forest | 32 | DoSRandom | 1 | 0.769 | 0.066 | 0.573 [0.525, 0.615] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.013 [0.010, 0.015] | 0.981 / 0.172 |
| TimesNet pretrained, kNN-5 | 32 | DoSDisruptive | 1 | 0.769 | 0.859 | 0.945 [0.933, 0.955] | 0.120 [0.101, 0.144] | 0.122 [0.108, 0.138] | 0.010 [0.008, 0.012] | 0.981 / 0.172 |
| TimesNet pretrained, Mahalanobis | 32 | DoSDisruptive | 1 | 0.769 | 0.954 | 0.976 [0.970, 0.980] | 0.173 [0.151, 0.202] | 0.161 [0.150, 0.173] | 0.009 [0.008, 0.011] | 0.981 / 0.172 |
| TimesNet random-init, kNN-5 | 32 | DoSDisruptive | 1 | 0.769 | 0.903 | 0.964 [0.955, 0.970] | 0.228 [0.205, 0.254] | 0.237 [0.218, 0.255] | 0.011 [0.009, 0.013] | 0.981 / 0.172 |
| TimesNet random-init, Mahalanobis | 32 | DoSDisruptive | 1 | 0.769 | 0.982 | 0.992 [0.990, 0.994] | 0.515 [0.484, 0.540] | 0.514 [0.494, 0.534] | 0.010 [0.008, 0.011] | 0.981 / 0.172 |
| TimesNet contaminated (10% of the attack), kNN-5 | 32 | DoSDisruptive | 1 | 0.769 | 0.444 | 0.752 [0.708, 0.788] | 0.003 [0.002, 0.004] | 0.002 [0.002, 0.003] | 0.010 [0.008, 0.012] | 0.981 / 0.172 |
| TimesNet contaminated (10% of the attack), Mahalanobis | 32 | DoSDisruptive | 1 | 0.769 | 0.736 | 0.898 [0.876, 0.915] | 0.052 [0.043, 0.064] | 0.046 [0.042, 0.050] | 0.009 [0.008, 0.010] | 0.981 / 0.172 |
| F2MD checks (share of flagged messages) | 32 | DoSDisruptive | 1 | 0.769 | 0.752 | 0.891 [0.871, 0.908] | 0.531 [0.514, 0.548] | 0.531 [0.514, 0.548] | 0.009 [0.007, 0.012] | 0.981 / 0.172 |
| Kinematic residual (mean) | 32 | DoSDisruptive | 1 | 0.769 | 0.029 | 0.769 [0.727, 0.803] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.009, 0.013] | 0.981 / 0.172 |
| Raw kNN-5 | 32 | DoSDisruptive | 1 | 0.769 | 0.257 | 0.640 [0.592, 0.684] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.009, 0.013] | 0.981 / 0.172 |
| Isolation Forest | 32 | DoSDisruptive | 1 | 0.769 | 0.045 | 0.568 [0.520, 0.611] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.013 [0.010, 0.015] | 0.981 / 0.172 |

### Simple baselines at T = 5 (quoted in the text)

| Row | T | Attack | Seeds | Prev. | AUROC | AUPRC [95% CI] | Recall @ 1% FPR [CI] | Val-p99 recall [CI] | Val-p99 test FPR [CI] | Length only: AUPRC / R@1% |
|---|---|---|---|---|---|---|---|---|---|---|
| F2MD checks (share of flagged messages) | 5 | GridSybil | 1 | 0.294 | 0.832 | 0.764 [0.738, 0.789] | 0.649 [0.621, 0.675] | 0.639 [0.612, 0.666] | 0.006 [0.004, 0.007] | 0.303 / 0.013 |
| Kinematic residual (mean) | 5 | GridSybil | 1 | 0.294 | 0.801 | 0.792 [0.765, 0.817] | 0.609 [0.583, 0.636] | 0.613 [0.586, 0.640] | 0.011 [0.010, 0.013] | 0.303 / 0.013 |
| Raw kNN-5 | 5 | GridSybil | 1 | 0.294 | 0.739 | 0.623 [0.569, 0.670] | 0.188 [0.150, 0.224] | 0.182 [0.146, 0.219] | 0.009 [0.008, 0.010] | 0.303 / 0.013 |
| Isolation Forest | 5 | GridSybil | 1 | 0.294 | 0.483 | 0.295 [0.252, 0.346] | 0.017 [0.011, 0.025] | 0.020 [0.013, 0.029] | 0.013 [0.011, 0.015] | 0.303 / 0.013 |
| F2MD checks (share of flagged messages) | 5 | DataReplay | 1 | 0.262 | 0.673 | 0.524 [0.493, 0.555] | 0.359 [0.340, 0.377] | 0.358 [0.339, 0.377] | 0.006 [0.004, 0.007] | 0.796 / 0.144 |
| Kinematic residual (mean) | 5 | DataReplay | 1 | 0.262 | 0.225 | 0.347 [0.312, 0.384] | 0.130 [0.119, 0.142] | 0.131 [0.121, 0.144] | 0.011 [0.010, 0.013] | 0.796 / 0.144 |
| Raw kNN-5 | 5 | DataReplay | 1 | 0.262 | 0.520 | 0.258 [0.219, 0.298] | 0.012 [0.009, 0.016] | 0.012 [0.008, 0.015] | 0.009 [0.008, 0.010] | 0.796 / 0.144 |
| Isolation Forest | 5 | DataReplay | 1 | 0.262 | 0.185 | 0.162 [0.135, 0.191] | 0.000 [0.000, 0.001] | 0.001 [0.000, 0.001] | 0.013 [0.011, 0.015] | 0.796 / 0.144 |
| F2MD checks (share of flagged messages) | 5 | DoSRandom | 1 | 0.476 | 0.909 | 0.907 [0.896, 0.917] | 0.823 [0.817, 0.829] | 0.823 [0.817, 0.829] | 0.006 [0.004, 0.007] | 0.937 / 0.182 |
| Kinematic residual (mean) | 5 | DoSRandom | 1 | 0.476 | 0.026 | 0.476 [0.421, 0.527] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.010, 0.013] | 0.937 / 0.182 |
| Raw kNN-5 | 5 | DoSRandom | 1 | 0.476 | 0.938 | 0.928 [0.912, 0.940] | 0.386 [0.364, 0.406] | 0.373 [0.356, 0.390] | 0.009 [0.008, 0.010] | 0.937 / 0.182 |
| Isolation Forest | 5 | DoSRandom | 1 | 0.476 | 0.242 | 0.336 [0.292, 0.379] | 0.002 [0.001, 0.005] | 0.003 [0.001, 0.005] | 0.013 [0.011, 0.015] | 0.937 / 0.182 |
| F2MD checks (share of flagged messages) | 5 | DoSDisruptive | 1 | 0.476 | 0.760 | 0.753 [0.726, 0.779] | 0.531 [0.514, 0.548] | 0.531 [0.514, 0.548] | 0.006 [0.004, 0.007] | 0.937 / 0.182 |
| Kinematic residual (mean) | 5 | DoSDisruptive | 1 | 0.476 | 0.026 | 0.476 [0.421, 0.527] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.010, 0.013] | 0.937 / 0.182 |
| Raw kNN-5 | 5 | DoSDisruptive | 1 | 0.476 | 0.647 | 0.660 [0.615, 0.702] | 0.113 [0.097, 0.129] | 0.108 [0.094, 0.124] | 0.009 [0.008, 0.010] | 0.937 / 0.182 |
| Isolation Forest | 5 | DoSDisruptive | 1 | 0.476 | 0.175 | 0.317 [0.275, 0.359] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.001] | 0.013 [0.011, 0.015] | 0.937 / 0.182 |

## Part 2: paired AUROC differences against F2MD and the kinematic residual (GridSybil)

Difference = AUROC(row) - AUROC(reference) on the same windows; raw and length-matched (Eq. (1)); [CI] = paired cluster-bootstrap 95% interval (same replicates for both members, seed mean for multi-seed rows); P(<0) = share of replicates with a negative difference. Windows: the row's test windows that the reference scores. One-class, masked-AE, TimesNet and simple-baseline rows share the reference's exact test windows; the unlabeled and supervised rows use all/T<T>_benign_grid test windows, and every one of them is also an all/T<T>_benign test window scored by F2MD (column 'Windows'), so no window is dropped. Length only (-n) has length-matched AUROC 0.5 by construction, so its length-matched difference is not meaningful.

### T = 32

| Row | Supervision | Windows (pos / neg) | Row AUROC raw / LM | vs F2MD raw [CI], P(<0) | vs F2MD LM [CI], P(<0) | vs residual raw [CI], P(<0) | vs residual LM [CI], P(<0) |
|---|---|---|---|---|---|---|---|
| One-class ConvAE, reconstruction | benign-labeled | 28,087 / 60,142 | 0.734 / 0.740 | -0.109 [-0.130, -0.089], 1.000 | -0.105 [-0.125, -0.086], 1.000 | -0.057 [-0.075, -0.038], 1.000 | -0.081 [-0.099, -0.063], 1.000 |
| One-class ConvAE, Mahalanobis | benign-labeled | 28,087 / 60,142 | 0.505 / 0.506 | -0.338 [-0.361, -0.316], 1.000 | -0.339 [-0.361, -0.318], 1.000 | -0.286 [-0.307, -0.262], 1.000 | -0.315 [-0.335, -0.293], 1.000 |
| Masked AE TabMlp, masked recon. | benign-labeled | 28,087 / 60,142 | 0.657 / 0.631 | -0.186 [-0.216, -0.157], 1.000 | -0.214 [-0.239, -0.192], 1.000 | -0.134 [-0.163, -0.105], 1.000 | -0.190 [-0.212, -0.169], 1.000 |
| Masked AE TabResnet, masked recon. | benign-labeled | 28,087 / 60,142 | 0.696 / 0.678 | -0.146 [-0.175, -0.119], 1.000 | -0.167 [-0.191, -0.144], 1.000 | -0.094 [-0.122, -0.067], 1.000 | -0.142 [-0.164, -0.122], 1.000 |
| Unlabeled ConvAE, reconstruction | label-free | 21,652 / 45,448 | 0.612 / 0.616 | -0.233 [-0.265, -0.200], 1.000 | -0.232 [-0.264, -0.199], 1.000 | -0.184 [-0.214, -0.154], 1.000 | -0.211 [-0.240, -0.183], 1.000 |
| Unlabeled ConvAE, Mahalanobis | label-free | 21,652 / 45,448 | 0.421 / 0.434 | -0.424 [-0.450, -0.396], 1.000 | -0.413 [-0.445, -0.382], 1.000 | -0.375 [-0.401, -0.349], 1.000 | -0.393 [-0.422, -0.364], 1.000 |
| Supervised ConvAE, head | supervised (GridSybil labels) | 21,652 / 45,448 | 0.929 / 0.922 | +0.084 [0.075, 0.095], 0.000 | +0.075 [0.066, 0.084], 0.000 | +0.133 [0.118, 0.149], 0.000 | +0.095 [0.083, 0.109], 0.000 |
| Supervised ConvAE, reconstruction | supervised (GridSybil labels) | 21,652 / 45,448 | 0.597 / 0.591 | -0.247 [-0.284, -0.212], 1.000 | -0.257 [-0.291, -0.225], 1.000 | -0.199 [-0.232, -0.166], 1.000 | -0.236 [-0.265, -0.208], 1.000 |
| TimesNet pretrained, kNN-5 | benign-labeled | 28,087 / 60,142 | 0.886 / 0.875 | +0.044 [0.034, 0.055], 0.000 | +0.030 [0.020, 0.040], 0.000 | +0.096 [0.084, 0.108], 0.000 | +0.054 [0.045, 0.064], 0.000 |
| TimesNet pretrained, Mahalanobis | benign-labeled | 28,087 / 60,142 | 0.880 / 0.846 | +0.037 [0.026, 0.049], 0.000 | +0.001 [-0.010, 0.012], 0.455 | +0.089 [0.077, 0.103], 0.000 | +0.025 [0.015, 0.036], 0.000 |
| TimesNet random-init, kNN-5 | benign-labeled (untrained encoder) | 28,087 / 60,142 | 0.839 / 0.836 | -0.003 [-0.022, 0.016], 0.656 | -0.009 [-0.024, 0.006], 0.875 | +0.049 [0.031, 0.069], 0.000 | +0.015 [0.002, 0.029], 0.014 |
| TimesNet random-init, Mahalanobis | benign-labeled (untrained encoder) | 28,087 / 60,142 | 0.673 / 0.642 | -0.170 [-0.196, -0.143], 1.000 | -0.203 [-0.222, -0.184], 1.000 | -0.118 [-0.145, -0.089], 1.000 | -0.179 [-0.198, -0.157], 1.000 |
| TimesNet contaminated (10% of the attack), kNN-5 | label-free (contaminated) | 28,087 / 60,142 | 0.778 / 0.777 | -0.064 [-0.084, -0.042], 1.000 | -0.068 [-0.085, -0.050], 1.000 | -0.012 [-0.031, 0.010], 0.876 | -0.043 [-0.060, -0.027], 1.000 |
| TimesNet contaminated (10% of the attack), Mahalanobis | label-free (contaminated) | 28,087 / 60,142 | 0.732 / 0.736 | -0.110 [-0.132, -0.089], 1.000 | -0.109 [-0.125, -0.094], 1.000 | -0.058 [-0.080, -0.035], 1.000 | -0.085 [-0.099, -0.070], 1.000 |
| Kinematic residual (mean) | rule / benign-labeled fit | 28,087 / 60,142 | 0.790 / 0.821 | -0.052 [-0.061, -0.044], 1.000 | -0.024 [-0.032, -0.016], 1.000 | +0.000 [0.000, 0.000], 0.000 | +0.000 [0.000, 0.000], 0.000 |
| Raw kNN-5 | rule / benign-labeled fit | 28,087 / 60,142 | 0.636 / 0.757 | -0.207 [-0.221, -0.193], 1.000 | -0.088 [-0.111, -0.065], 1.000 | -0.154 [-0.167, -0.141], 1.000 | -0.064 [-0.084, -0.043], 1.000 |
| Isolation Forest | rule / benign-labeled fit | 28,087 / 60,142 | 0.430 / 0.444 | -0.412 [-0.426, -0.399], 1.000 | -0.401 [-0.432, -0.369], 1.000 | -0.360 [-0.378, -0.343], 1.000 | -0.376 [-0.406, -0.346], 1.000 |
| Length only (-n) | rule | 28,087 / 60,142 | 0.559 / 0.500 | -0.284 [-0.310, -0.256], 1.000 | -0.345 [-0.355, -0.335], 1.000 | -0.232 [-0.259, -0.203], 1.000 | -0.321 [-0.334, -0.306], 1.000 |

References on the one-class test windows: F2MD raw 0.842, LM 0.845; residual raw 0.790, LM 0.821.

### T = 5

| Row | Supervision | Windows (pos / neg) | Row AUROC raw / LM | vs F2MD raw [CI], P(<0) | vs F2MD LM [CI], P(<0) | vs residual raw [CI], P(<0) | vs residual LM [CI], P(<0) |
|---|---|---|---|---|---|---|---|
| One-class ConvAE, reconstruction | benign-labeled | 91,436 / 219,722 | 0.782 / 0.776 | -0.051 [-0.071, -0.030], 1.000 | -0.056 [-0.076, -0.036], 1.000 | -0.019 [-0.039, 0.002], 0.961 | -0.047 [-0.064, -0.028], 1.000 |
| One-class ConvAE, Mahalanobis | benign-labeled | 91,436 / 219,722 | 0.608 / 0.585 | -0.225 [-0.257, -0.190], 1.000 | -0.248 [-0.278, -0.216], 1.000 | -0.193 [-0.226, -0.157], 1.000 | -0.238 [-0.267, -0.207], 1.000 |
| Masked AE TabMlp, masked recon. | benign-labeled | 91,436 / 219,722 | 0.653 / 0.641 | -0.179 [-0.209, -0.147], 1.000 | -0.191 [-0.220, -0.162], 1.000 | -0.147 [-0.178, -0.116], 1.000 | -0.182 [-0.208, -0.154], 1.000 |
| Masked AE TabResnet, masked recon. | benign-labeled | 91,436 / 219,722 | 0.685 / 0.677 | -0.147 [-0.176, -0.117], 1.000 | -0.156 [-0.184, -0.128], 1.000 | -0.116 [-0.145, -0.086], 1.000 | -0.146 [-0.172, -0.120], 1.000 |
| Unlabeled ConvAE, reconstruction | label-free | 70,459 / 166,538 | 0.643 / 0.638 | -0.190 [-0.221, -0.156], 1.000 | -0.196 [-0.225, -0.165], 1.000 | -0.161 [-0.193, -0.129], 1.000 | -0.189 [-0.217, -0.160], 1.000 |
| Unlabeled ConvAE, Mahalanobis | label-free | 70,459 / 166,538 | 0.580 / 0.560 | -0.253 [-0.291, -0.215], 1.000 | -0.274 [-0.310, -0.236], 1.000 | -0.225 [-0.263, -0.187], 1.000 | -0.267 [-0.301, -0.233], 1.000 |
| Supervised ConvAE, head | supervised (GridSybil labels) | 70,459 / 166,538 | 0.909 / 0.908 | +0.076 [0.062, 0.091], 0.000 | +0.075 [0.060, 0.090], 0.000 | +0.105 [0.090, 0.121], 0.000 | +0.082 [0.065, 0.100], 0.000 |
| Supervised ConvAE, reconstruction | supervised (GridSybil labels) | 70,459 / 166,538 | 0.626 / 0.618 | -0.207 [-0.240, -0.172], 1.000 | -0.215 [-0.247, -0.182], 1.000 | -0.179 [-0.212, -0.145], 1.000 | -0.208 [-0.238, -0.178], 1.000 |
| Kinematic residual (mean) | rule / benign-labeled fit | 91,436 / 219,722 | 0.801 / 0.823 | -0.032 [-0.038, -0.026], 1.000 | -0.010 [-0.016, -0.003], 0.999 | +0.000 [0.000, 0.000], 0.000 | +0.000 [0.000, 0.000], 0.000 |
| Raw kNN-5 | rule / benign-labeled fit | 91,436 / 219,722 | 0.739 / 0.746 | -0.093 [-0.118, -0.069], 1.000 | -0.087 [-0.111, -0.062], 1.000 | -0.062 [-0.085, -0.037], 1.000 | -0.077 [-0.100, -0.053], 1.000 |
| Isolation Forest | rule / benign-labeled fit | 91,436 / 219,722 | 0.483 / 0.482 | -0.350 [-0.384, -0.313], 1.000 | -0.350 [-0.388, -0.310], 1.000 | -0.318 [-0.353, -0.281], 1.000 | -0.341 [-0.378, -0.302], 1.000 |
| Length only (-n) | rule | 91,436 / 219,722 | 0.517 / 0.500 | -0.316 [-0.330, -0.300], 1.000 | -0.333 [-0.345, -0.320], 1.000 | -0.284 [-0.300, -0.268], 1.000 | -0.323 [-0.337, -0.309], 1.000 |

References on the one-class test windows: F2MD raw 0.832, LM 0.833; residual raw 0.801, LM 0.823.

## Notes per row

* val scores of task/encoder ae-seed<k> carry no ids / n: length-only val n from the masked AE T64 val (same 12,149 benign val windows, count asserted)
* unlabelled: the package's val is mixed (benign + GridSybil, no label in training); val p99 here = benign val windows (labels used for the threshold only); val_mixed_p99 = the label-free rule
* supervised: val p99 = benign windows of the labelled val split (the paper's operating point is the val 5%-FPR / max-F1 threshold); val scores from supervised_scores.py (inference)
* contaminated TimesNet: val is mixed (65313 benign + 7257 contaminant windows, contaminant = val ids not in the clean run's benign val); val p99 = benign val windows, val_mixed_p99 = the stored rule's population
