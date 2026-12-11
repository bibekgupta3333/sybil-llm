# Independent verification of review_v3 (metrics, pseudonym_only, robustness)

Verifier: independent agent, 2026-12-09. Own minimal code (scratchpad, not kept in the repo), written without reading
the folders' scripts. Inputs: saved per-window score arrays only, plus labels and n from
`src/data/encoder_input/all/T32_benign{,_grid}/<split>/b32/*_info.json` (`is_attack`, `n_messages`). CPU,
`.venv-train/bin/python`, no inference, no training. Nothing under `data/` read or written; nothing committed.

Definitions used: AUROC = sklearn `roc_auc_score`; length-matched = Eq. (1) (AUROC inside each exact n, weighted by the
attack count A_n, single-class strata skipped); AUPRC = `average_precision_score`; recall @ 1% FPR = test ROC curve
(`drop_intermediate=False`) linearly interpolated at FPR 0.01; F2MD score = `n_flagged / n`; residual = `residual_mean`;
TimesNet = `knn_k5` of `model-t32b-seed0`; one-class ConvAE = `reconstruction` of `oneclass_rescore/T32/seed{0..3}`,
metric averaged over seeds; supervised head = `grid_test__prob` of `other_rescore/supervised_t32_seed{0..3}` on the
`all/T32_benign_grid` test windows, labels from that input's info files.

Tolerance: |Δ| ≤ 0.001 against the rounded value in `results.md` (Δ = recomputed − reported).

## 1. metrics (GridSybil, T = 32; benign test 60,142 vs 28,087; supervised 45,448 vs 21,652)

| Quantity | Reported | Recomputed | Δ | Verdict |
|---|---|---|---|---|
| F2MD AUPRC | 0.794 | 0.7939 | −0.0001 | PASS |
| F2MD recall @ 1% FPR | 0.677 | 0.6769 | −0.0001 | PASS |
| Residual AUPRC | 0.808 | 0.8079 | −0.0001 | PASS |
| Residual recall @ 1% FPR | 0.630 | 0.6299 | −0.0001 | PASS |
| One-class ConvAE (seeds 0–3 mean) AUPRC | 0.630 | 0.6302 | +0.0002 | PASS |
| One-class ConvAE (seeds 0–3 mean) recall @ 1% FPR | 0.185 | 0.1854 | +0.0004 | PASS |
| TimesNet kNN-5 AUPRC | 0.871 | 0.8710 | 0.0000 | PASS |
| TimesNet kNN-5 recall @ 1% FPR | 0.628 | 0.6278 | −0.0002 | PASS |
| Supervised head (seeds 0–3 mean) AUPRC | 0.927 | 0.9266 | −0.0004 | PASS |
| Supervised head (seeds 0–3 mean) recall @ 1% FPR | 0.819 | 0.8194 | +0.0004 | PASS |
| AUROC(TimesNet kNN-5) − AUROC(F2MD), raw | +0.044 | +0.0437 | −0.0003 | PASS |
| AUROC(TimesNet kNN-5) − AUROC(F2MD), length-matched | +0.030 | +0.0297 | −0.0003 | PASS |
| (extra) TimesNet val-p99 recall / test FPR | 0.630 / 0.010 | 0.6301 / 0.0103 | ≤ 0.0003 | PASS |
| (extra) F2MD val-p99 recall / test FPR | 0.674 / 0.009 | 0.6742 / 0.0089 | ≤ 0.0002 | PASS |
| (extra) Supervised val-p99 recall / test FPR (seed mean) | 0.821 / 0.011 | 0.8208 / 0.0111 | ≤ 0.0002 | PASS |
| (extra) Underlying raw / LM AUROCs: F2MD, residual, TimesNet, OC ConvAE, supervised | 0.842/0.845, 0.790/0.821, 0.886/0.875, 0.734/0.740, 0.929/0.922 | 0.8423/0.8450, 0.7902/0.8207, 0.8861/0.8747, 0.7335/0.7402, 0.9289/0.9222 | ≤ 0.0005 | PASS |

## 2. pseudonym_only (T = 32; scores from `scores/T32/{true,pseudo,pseudo_all}.npz`)

Labels: `true` mode = window id in `test_gridsybil` info; pseudonym modes = benign if the id, with `-<sender>` removed,
matches a benign test window id, attack otherwise (every attack window's (receiver file, pseudonym) occurs among the
paper's `test_gridsybil` links: 0 exceptions). n = −`length`, checked against the info files for every benign window.

| Quantity | Reported | Recomputed | Δ | Verdict |
|---|---|---|---|---|
| true: windows benign / GridSybil | 60,142 / 28,087 | 60,142 / 28,087 | 0 | PASS |
| pseudo: windows benign / GridSybil | 60,142 / 26,930 | 60,142 / 26,930 | 0 | PASS |
| pseudo_all: windows benign / GridSybil | 60,142 / 32,189 | 60,142 / 32,189 | 0 | PASS |
| Benign windows = paper test split (ids), all 3 modes | identical | identical (60,142 / 60,142 matched; per-window scores max \|Δ\| 1.9e-7 vs true mode) | — | PASS |
| true: F2MD LM | 0.845 | 0.8450 | 0.0000 | PASS |
| true: residual LM | 0.821 | 0.8207 | −0.0003 | PASS |
| true: TimesNet kNN-5 LM | 0.875 | 0.8747 | −0.0003 | PASS |
| pseudo: F2MD LM | 0.840 | 0.8405 | +0.0005 | PASS |
| pseudo: residual LM | 0.823 | 0.8233 | +0.0003 | PASS |
| pseudo: TimesNet kNN-5 LM | 0.873 | 0.8728 | −0.0002 | PASS |
| pseudo_all: F2MD LM | 0.868 | 0.8683 | +0.0003 | PASS |
| pseudo_all: residual LM | 0.862 | 0.8621 | +0.0001 | PASS |
| pseudo_all: TimesNet kNN-5 LM | 0.896 | 0.8962 | +0.0002 | PASS |
| (extra) one-class ConvAE LM true / pseudo / pseudo_all | 0.740 / 0.739 / 0.788 | 0.7402 / 0.7387 / 0.7885 | ≤ 0.0005 | PASS |

## 3. robustness (T = 32, RNG seed 0; reported cells are means over RNG seeds 0–2 with sd 0.000)

Negatives = benign windows of the condition's file (`split == test`); positives = the condition's attack windows (loss)
or the clean attack windows (rotation: attack links unchanged, as stated in the file's `meta`). Clean ids, splits, n and
labels equal the `all/T32_benign` info files exactly.

| Quantity | Reported | Recomputed | Δ | Verdict |
|---|---|---|---|---|
| Length-only, DataReplay, clean | 0.952 | 0.9515 | −0.0005 | PASS |
| Length-only, DoSRandom, clean | 0.967 | 0.9675 | +0.0005 | PASS |
| Length-only, DataReplay, rotation k = 30 | 0.934 | 0.9339 | −0.0001 | PASS |
| Length-only, DoSRandom, rotation k = 30 | 0.956 | 0.9559 | −0.0001 | PASS |
| Length-only, DataReplay, rotation k = 2 | 0.767 | 0.7668 | −0.0002 | PASS |
| Length-only, DoSRandom, rotation k = 2 | 0.887 | 0.8870 | 0.0000 | PASS |
| Length-only, DataReplay, loss p = 0.3 | 0.943 | 0.9435 | +0.0005 | PASS |
| Length-only, DoSRandom, loss p = 0.3 | 0.959 | 0.9590 | 0.0000 | PASS |
| GridSybil F2MD LM, rotation k = 30 | 0.830 | 0.8304 | +0.0004 | PASS |
| GridSybil TimesNet kNN-5 LM, rotation k = 30 | 0.835 | 0.8346 | −0.0004 | PASS |
| (extra) raw F2MD / TimesNet, rotation k = 30 | 0.844 / 0.852 | 0.8439 / 0.8522 | ≤ 0.0002 | PASS |

## Sanity checks

| Check | Result | Verdict |
|---|---|---|
| Labels not inverted | `is_attack` = 0 for every benign test / val window and 1 for every `test_gridsybil` window; attack medians above benign medians for F2MD (0.60 vs 0.00), residual (10.6 vs 0.68 m), TimesNet kNN-5 (0.281 vs 0.017); every AUROC of the headline scores > 0.5 | PASS |
| No duplicated test window | 0 duplicate ids in: benign + GridSybil test (88,229), `T32_benign_grid` test (67,100), every score file used (oneclass_rescore 629,485; pseudonym modes; robustness clean / rot / loss T32 and f2md files); benign ∩ GridSybil ids = 0; benign ∩ GridSybil (file, pseudonym) links = 0 | PASS |
| Score direction higher = more anomalous | as above; rule scores (−n) and all recomputed AUROCs use the scores as stored, no sign flip needed to match the reported values | PASS |
| Val thresholds from val, not test | TimesNet `val.npz` ids = `T32_benign/val` info ids, 0 overlap with test; one-class ConvAE `split == val` ids = benign val ids; supervised `val_ids` = `T32_benign_grid/val` ids, 0 overlap with test; p99 thresholds recomputed from these val scores reproduce the reported recalls / FPRs | PASS |
| Robustness rotation conserves messages | benign test messages clean 996,650 = rot k30 996,650 = rot k2 996,650 | PASS |
| Robustness rotation F2MD file | window set = rotated benign windows ∪ all clean attack windows exactly; its n equals the window file's n | PASS |
| `.gitignore` covers large arrays | `git status --porcelain --ignored -uall` on review_v3: 29 untracked, not-ignored files, largest `robustness/results.json` 0.90 MB; no untracked file > 50 MB. All `.npz` (up to 233 MB, `metrics/scores/supervised_T5_*`) are ignored, as are `logs/` and `__pycache__/` | PASS |

## Notes (not failures)

* The pseudonym-only F2MD score is the share of per-message flags (from the raw-stream re-run, `results.md` Method)
  re-aggregated over the new windows; I did not re-run F2MD itself (raw data, out of scope). The per-message flags are
  the same in every mode, so only the aggregation changes: consistent with a receiver-side detector, but not
  independently re-checked here.
* Robustness DataReplay / DoS length-only under rotation compares rotated benign windows with unchanged attack windows,
  as stated in its assumptions.
* `metrics/results.md` caveat that one-seed rows (TimesNet, simple baselines) have CIs over test vehicles only is correct
  and should stay in the paper text.

## Verdict

* **metrics: PASS** (12 / 12 requested quantities, plus val-p99 checks; max |Δ| 0.0005).
* **pseudonym_only: PASS** (9 LM AUROCs, window counts exact, benign ids identical to the paper's test split).
* **robustness: PASS** (8 length-only AUROCs + 2 GridSybil LM AUROCs; max |Δ| 0.0005).
* **gitignore: PASS** (no untracked file > 50 MB).
