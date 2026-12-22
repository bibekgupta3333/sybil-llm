# FLAIRS notebook audit

Line numbers in evidence.txt refer to the original manuscript at Git commit 962b76a. The comparison script requires that commit in local history.

**Audit outcome.** All 16 per-seed AUROCs with notebook or .ipynb as the primary source in ../slides-src/new-results/values_baselines.json reproduce at source precision. The largest absolute difference is 0.00048728 (DoSDisruptive T32 seed 0, 0.611 → 0.61148728). This supports the 0.00049 bound for these 16 comparisons only.

| Original lines | Reproduced four-seed values |
|---|---|
| 304, 306 | GridSybil one-class T32 reconstruction 0.734 ± 0.003, Mahalanobis 0.505 ± 0.012 |
| 311 | Unlabeled T48 reconstruction 0.485 ± 0.001 |
| 313–314 | Supervised T48, T32 head 0.928, 0.929 and reconstruction 0.482, 0.597 |
| 337, 340 | T32 DataReplay, DoSRandom, DoSDisruptive reconstruction 0.387, 0.967, 0.598 and Mahalanobis 0.342, 0.884, 0.587 |
| 440–441 | One-class T32 through T5 recall 0.299–0.393, FPR 0.049–0.052. Supervised T48, T32 recall 0.830, 0.841 |
| 491 | Unlabeled mixed-validation recall 0.044–0.106 |

**Precision correction.** The T5 DataReplay one-class Mahalanobis sample SD is 0.05440987. Table 3 reports the bound below 0.055, retaining the listed exceptions.

Run from the repository root with Python 3.14.5, NumPy 2.5.3 and scikit-learn 1.9.1.

```sh
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/audit/audit.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/audit/verify.py
```

The first script regenerates evidence.txt using saved per-window scores, including checkpoint exports in analysis/{oneclass_rescore,other_rescore,review_v3/metrics} and task/autoencoder* runs. Mixed and supervised labels join by exact window ID from encoder_input metadata. One-class labels use the saved test split names. Each seed uses its own validation p95 (benign for one-class and supervised, mixed for unlabeled), with ≥ for supervised and > otherwise. Means and sample SDs use seeds 0–3. No inference or training. The second script checks 16 source values, 36 raw AUROC cells, three ranges and two recalls against the original claims. Intermediate T20/T10 unseen-attack rows in evidence.txt provide context for the T32/T5 table. This audit excludes independent later analyses and confidence intervals.
