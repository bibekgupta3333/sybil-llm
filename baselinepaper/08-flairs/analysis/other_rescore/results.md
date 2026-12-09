# Reviewer controls: link-start matching, operating points, cluster bootstrap, supervised on unseen attacks

Written 2026-12-05 by `controls.py`, `supervised_unseen.py`, `report.py` (this folder; run from the repo root with `.venv-train/bin/python`). Side experiments, not thesis results (RULE 1). No training; run folders and encoder inputs read only; nothing under `data/` touched. Full numbers (per seed) in `results.json`.

Verification: 2760 recomputed values compared with stored run metrics (masked-AE AUROC, recall and benign FPR at p95 / p99 for 3 scores × every attack × 48 runs, thresholds vs val quantiles, unlabelled recon AUROC vs values_baselines.json): 0 failed, max |Δ| 2.3e-04 (the unlabelled T48 seed-0 value in values_baselines.json is a 3-dp notebook printout).

## 1a. Link-start shares (reviewer hypothesis: attack windows are link starts with a missing Δτ)

`is_link_start` = the window's crop index in its link is 0, i.e. its first row is the first message of the link (receiver file, sender pseudonym, sender). The crop index is the last `#` field of the window id `<receiver_file>#<pseudo>-<sender>#<k>` (links are cut into consecutive non-overlapping crops of T rows). Checked against `link_window_index` of the info files: 0 mismatches in every all/T32_benign test split and all/T32_benign_grid test (test 60,142, test_gridsybil 28,087, test_datareplay 76,283, test_dosrandom 199,834, test_dosdisruptive 199,826, T32_benign_grid/test 67,100). Row 0 of a link-start window has the missing log_dtau, stored as 0 (= benign-train mean); see 4a for the x-level check.

T32 (all/T32_benign test splits, from the info files):

| Class | windows | link-start share | n = 1 | n = 2 | n = 3 | n ≥ 4 |
|---|---|---|---|---|---|---|
| Benign (test) | 60,142 | 80.1% | 83.9% (3,107) | 81.2% (2,869) | 82.9% (2,393) | 79.7% (51,773) |
| GridSybil | 28,087 | 82.5% | 91.1% (2,358) | 89.9% (1,842) | 91.1% (1,522) | 80.4% (22,365) |
| DataReplay | 76,283 | 100.0% | 100.0% (53,530) | 100.0% (16,393) | 100.0% (2,477) | 100.0% (3,883) |
| DoSRandom | 199,834 | 100.0% | 100.0% (177,476) | 100.0% (17,582) | 100.0% (4,253) | 100.0% (523) |
| DoSDisruptive | 199,826 | 100.0% | 100.0% (177,460) | 100.0% (17,591) | 100.0% (4,251) | 100.0% (524) |

Every T (from the masked-AE score-file ids; T64 / T48 = benign_gridsybil inputs, GridSybil only):

| T | Class | link-start share | n = 1 | n = 2 | n = 3 |
|---|---|---|---|---|---|
| T64 | Benign (test) | 94.6% | 97.1% (733) | 96.2% (586) | 94.6% (503) |
| T64 | GridSybil | 93.1% | 98.4% (2,062) | 96.4% (1,456) | 96.4% (1,380) |
| T48 | Benign (test) | 89.9% | 95.8% (743) | 96.1% (587) | 92.2% (516) |
| T48 | GridSybil | 88.3% | 96.3% (2,106) | 94.7% (1,482) | 94.1% (1,415) |
| T32 | Benign (test) | 80.1% | 83.9% (3,107) | 81.2% (2,869) | 82.9% (2,393) |
| T32 | GridSybil | 82.5% | 91.1% (2,358) | 89.9% (1,842) | 91.1% (1,522) |
| T32 | DataReplay | 100.0% | 100.0% (53,530) | 100.0% (16,393) | 100.0% (2,477) |
| T32 | DoSRandom | 100.0% | 100.0% (177,476) | 100.0% (17,582) | 100.0% (4,253) |
| T32 | DoSDisruptive | 100.0% | 100.0% (177,460) | 100.0% (17,591) | 100.0% (4,251) |
| T20 | Benign (test) | 63.4% | 65.5% (3,979) | 67.4% (3,457) | 65.1% (3,047) |
| T20 | GridSybil | 67.8% | 79.8% (2,691) | 75.8% (2,186) | 77.2% (1,797) |
| T20 | DataReplay | 100.0% | 100.0% (53,530) | 100.0% (16,393) | 100.0% (2,477) |
| T20 | DoSRandom | 100.0% | 100.0% (177,476) | 100.0% (17,582) | 100.0% (4,253) |
| T20 | DoSDisruptive | 100.0% | 100.0% (177,460) | 100.0% (17,591) | 100.0% (4,251) |
| T10 | Benign (test) | 39.1% | 41.2% (6,329) | 40.3% (5,785) | 38.4% (5,158) |
| T10 | GridSybil | 44.0% | 59.3% (3,618) | 53.0% (3,125) | 52.0% (2,667) |
| T10 | DataReplay | 99.9% | 100.0% (53,542) | 100.0% (16,395) | 98.6% (2,512) |
| T10 | DoSRandom | 100.0% | 100.0% (177,476) | 100.0% (17,582) | 100.0% (4,253) |
| T10 | DoSDisruptive | 100.0% | 100.0% (177,460) | 100.0% (17,591) | 100.0% (4,251) |
| T5 | Benign (test) | 21.9% | 24.3% (10,745) | 22.7% (10,249) | 20.7% (9,558) |
| T5 | GridSybil | 25.3% | 37.9% (5,664) | 32.5% (5,093) | 30.1% (4,611) |
| T5 | DataReplay | 97.7% | 97.1% (55,117) | 99.8% (16,423) | 97.6% (2,538) |
| T5 | DoSRandom | 100.0% | 100.0% (177,476) | 100.0% (17,582) | 100.0% (4,253) |
| T5 | DoSDisruptive | 100.0% | 100.0% (177,460) | 100.0% (17,591) | 100.0% (4,251) |

## 1b. Length × link-start matched AUROC

Strata = (n_messages, is_link_start); AUROC inside each stratum, weighted by the stratum's attack windows; strata with one class skipped; coverage = share of attack windows in used strata (same code path as the length-matched value, which uses strata = n_messages; both reproduce `extract_baselines.py`). Mean ± sample sd over seeds 0–3. References (fixed rules, seed-free): length only = −n; link start only = is_link_start.

| Model | T | Attack | raw | length-matched | length × start matched | coverage (LM / LSM, min) | length only | link start only |
|---|---|---|---|---|---|---|---|---|
| Masked AE TabResnet, masked recon | T64 | GridSybil | 0.595 ± 0.003 | 0.578 ± 0.004 | 0.578 ± 0.004 | 1.000 / 0.999 | 0.535 | 0.492 |
| Masked AE TabResnet, masked recon | T48 | GridSybil | 0.650 ± 0.002 | 0.640 ± 0.002 | 0.639 ± 0.002 | 1.000 / 1.000 | 0.530 | 0.492 |
| Masked AE TabResnet, masked recon | T32 | GridSybil | 0.696 ± 0.001 | 0.678 ± 0.001 | 0.675 ± 0.001 | 1.000 / 1.000 | 0.559 | 0.512 |
| Masked AE TabResnet, masked recon | T32 | DataReplay | 0.695 ± 0.008 | 0.559 ± 0.007 | 0.547 ± 0.008 | 1.000 / 1.000 | 0.952 | 0.599 |
| Masked AE TabResnet, masked recon | T32 | DoSRandom | 0.994 ± 0.000 | 0.988 ± 0.000 | 0.991 ± 0.000 | 1.000 / 1.000 | 0.967 | 0.599 |
| Masked AE TabResnet, masked recon | T32 | DoSDisruptive | 0.859 ± 0.004 | 0.734 ± 0.001 | 0.732 ± 0.002 | 1.000 / 1.000 | 0.967 | 0.599 |
| Masked AE TabResnet, masked recon | T20 | GridSybil | 0.707 ± 0.001 | 0.692 ± 0.001 | 0.686 ± 0.001 | 1.000 / 1.000 | 0.547 | 0.522 |
| Masked AE TabResnet, masked recon | T20 | DataReplay | 0.717 ± 0.010 | 0.535 ± 0.008 | 0.502 ± 0.011 | 1.000 / 1.000 | 0.951 | 0.683 |
| Masked AE TabResnet, masked recon | T20 | DoSRandom | 0.992 ± 0.000 | 0.976 ± 0.001 | 0.983 ± 0.001 | 1.000 / 1.000 | 0.967 | 0.683 |
| Masked AE TabResnet, masked recon | T20 | DoSDisruptive | 0.859 ± 0.009 | 0.711 ± 0.007 | 0.696 ± 0.009 | 1.000 / 1.000 | 0.967 | 0.683 |
| Masked AE TabResnet, masked recon | T10 | GridSybil | 0.693 ± 0.006 | 0.681 ± 0.008 | 0.673 ± 0.008 | 1.000 / 1.000 | 0.530 | 0.524 |
| Masked AE TabResnet, masked recon | T10 | DataReplay | 0.761 ± 0.007 | 0.525 ± 0.015 | 0.450 ± 0.013 | 1.000 / 1.000 | 0.951 | 0.804 |
| Masked AE TabResnet, masked recon | T10 | DoSRandom | 0.993 ± 0.000 | 0.973 ± 0.002 | 0.982 ± 0.003 | 1.000 / 1.000 | 0.968 | 0.804 |
| Masked AE TabResnet, masked recon | T10 | DoSDisruptive | 0.903 ± 0.005 | 0.721 ± 0.008 | 0.682 ± 0.006 | 1.000 / 1.000 | 0.968 | 0.804 |
| Masked AE TabResnet, masked recon | T5 | GridSybil | 0.685 ± 0.001 | 0.677 ± 0.001 | 0.672 ± 0.001 | 1.000 / 1.000 | 0.517 | 0.517 |
| Masked AE TabResnet, masked recon | T5 | DataReplay | 0.749 ± 0.008 | 0.471 ± 0.008 | 0.370 ± 0.009 | 1.000 / 1.000 | 0.941 | 0.879 |
| Masked AE TabResnet, masked recon | T5 | DoSRandom | 0.993 ± 0.000 | 0.968 ± 0.001 | 0.972 ± 0.002 | 1.000 / 1.000 | 0.969 | 0.890 |
| Masked AE TabResnet, masked recon | T5 | DoSDisruptive | 0.886 ± 0.005 | 0.667 ± 0.007 | 0.602 ± 0.006 | 1.000 / 1.000 | 0.969 | 0.890 |
| Masked AE TabMlp, masked recon | T64 | GridSybil | 0.531 ± 0.002 | 0.510 ± 0.002 | 0.510 ± 0.002 | 1.000 / 0.999 | 0.535 | 0.492 |
| Masked AE TabMlp, masked recon | T48 | GridSybil | 0.607 ± 0.001 | 0.589 ± 0.001 | 0.589 ± 0.001 | 1.000 / 1.000 | 0.530 | 0.492 |
| Masked AE TabMlp, masked recon | T32 | GridSybil | 0.657 ± 0.002 | 0.631 ± 0.001 | 0.628 ± 0.002 | 1.000 / 1.000 | 0.559 | 0.512 |
| Masked AE TabMlp, masked recon | T32 | DataReplay | 0.693 ± 0.003 | 0.490 ± 0.009 | 0.491 ± 0.009 | 1.000 / 1.000 | 0.952 | 0.599 |
| Masked AE TabMlp, masked recon | T32 | DoSRandom | 0.988 ± 0.001 | 0.970 ± 0.001 | 0.975 ± 0.001 | 1.000 / 1.000 | 0.967 | 0.599 |
| Masked AE TabMlp, masked recon | T32 | DoSDisruptive | 0.851 ± 0.006 | 0.679 ± 0.005 | 0.686 ± 0.005 | 1.000 / 1.000 | 0.967 | 0.599 |
| Masked AE TabMlp, masked recon | T20 | GridSybil | 0.667 ± 0.002 | 0.644 ± 0.002 | 0.637 ± 0.002 | 1.000 / 1.000 | 0.547 | 0.522 |
| Masked AE TabMlp, masked recon | T20 | DataReplay | 0.728 ± 0.006 | 0.485 ± 0.006 | 0.469 ± 0.009 | 1.000 / 1.000 | 0.951 | 0.683 |
| Masked AE TabMlp, masked recon | T20 | DoSRandom | 0.990 ± 0.000 | 0.966 ± 0.001 | 0.975 ± 0.001 | 1.000 / 1.000 | 0.967 | 0.683 |
| Masked AE TabMlp, masked recon | T20 | DoSDisruptive | 0.874 ± 0.007 | 0.682 ± 0.005 | 0.679 ± 0.010 | 1.000 / 1.000 | 0.967 | 0.683 |
| Masked AE TabMlp, masked recon | T10 | GridSybil | 0.668 ± 0.002 | 0.651 ± 0.001 | 0.643 ± 0.002 | 1.000 / 1.000 | 0.530 | 0.524 |
| Masked AE TabMlp, masked recon | T10 | DataReplay | 0.733 ± 0.002 | 0.485 ± 0.005 | 0.430 ± 0.008 | 1.000 / 1.000 | 0.951 | 0.804 |
| Masked AE TabMlp, masked recon | T10 | DoSRandom | 0.990 ± 0.000 | 0.965 ± 0.001 | 0.976 ± 0.001 | 1.000 / 1.000 | 0.968 | 0.804 |
| Masked AE TabMlp, masked recon | T10 | DoSDisruptive | 0.882 ± 0.005 | 0.683 ± 0.006 | 0.658 ± 0.008 | 1.000 / 1.000 | 0.968 | 0.804 |
| Masked AE TabMlp, masked recon | T5 | GridSybil | 0.653 ± 0.003 | 0.641 ± 0.003 | 0.636 ± 0.003 | 1.000 / 1.000 | 0.517 | 0.517 |
| Masked AE TabMlp, masked recon | T5 | DataReplay | 0.750 ± 0.008 | 0.457 ± 0.006 | 0.389 ± 0.014 | 1.000 / 1.000 | 0.941 | 0.879 |
| Masked AE TabMlp, masked recon | T5 | DoSRandom | 0.990 ± 0.001 | 0.960 ± 0.003 | 0.971 ± 0.002 | 1.000 / 1.000 | 0.969 | 0.890 |
| Masked AE TabMlp, masked recon | T5 | DoSDisruptive | 0.887 ± 0.009 | 0.655 ± 0.007 | 0.619 ± 0.015 | 1.000 / 1.000 | 0.969 | 0.890 |
| Unlabelled ConvAE, recon | T64 | GridSybil | 0.482 ± 0.001 | 0.478 ± 0.002 | 0.476 ± 0.002 | 1.000 / 0.999 | 0.535 | 0.492 |
| Unlabelled ConvAE, recon | T48 | GridSybil | 0.485 ± 0.001 | 0.484 ± 0.001 | 0.483 ± 0.001 | 1.000 / 1.000 | 0.530 | 0.492 |
| Unlabelled ConvAE, recon | T32 | GridSybil | 0.612 ± 0.004 | 0.616 ± 0.004 | 0.611 ± 0.004 | 1.000 / 1.000 | 0.560 | 0.511 |
| Unlabelled ConvAE, recon | T20 | GridSybil | 0.619 ± 0.001 | 0.621 ± 0.001 | 0.612 ± 0.001 | 1.000 / 1.000 | 0.548 | 0.522 |
| Unlabelled ConvAE, recon | T10 | GridSybil | 0.636 ± 0.003 | 0.631 ± 0.002 | 0.623 ± 0.002 | 1.000 / 1.000 | 0.530 | 0.525 |
| Unlabelled ConvAE, recon | T5 | GridSybil | 0.643 ± 0.002 | 0.638 ± 0.003 | 0.634 ± 0.003 | 1.000 / 1.000 | 0.517 | 0.517 |

## 2. Operating points at the val p95 / p99 thresholds

Alarm = score > threshold (the packages' rule). Masked AE thresholds = benign val p95 / p99 from each run's `summary.json` (re-derived here from `scores/val.npz` with `np.quantile`, |Δ| ≤ 1e-6); recall and realised benign test FPR recomputed from the score files and equal to `test_metrics.json` (all checks passed). Unlabelled ConvAE thresholds = p95 / p99 of its **mixed** (benign + GridSybil, unlabelled) val scores from `summary.json`; T48 (`task/autoencoder`) stores none, so its recon thresholds are `np.quantile` of `mahalanobis_eval/val_scores.npz` computed here and its Mahalanobis thresholds come from `mahalanobis_eval/metrics.json`. Mean ± sd over seeds 0–3.

| Model / score | T | Attack | recall @p95 | benign test FPR @p95 | recall @p99 | benign test FPR @p99 |
|---|---|---|---|---|---|---|
| Masked AE TabResnet masked_recon | T64 | GridSybil | 0.140 ± 0.007 | 0.0495 ± 0.0011 | 0.056 ± 0.005 | 0.0092 ± 0.0002 |
| Masked AE TabResnet masked_recon | T48 | GridSybil | 0.208 ± 0.002 | 0.0464 ± 0.0013 | 0.110 ± 0.002 | 0.0087 ± 0.0002 |
| Masked AE TabResnet masked_recon | T32 | GridSybil | 0.250 ± 0.003 | 0.0514 ± 0.0005 | 0.127 ± 0.001 | 0.0092 ± 0.0004 |
| Masked AE TabResnet masked_recon | T32 | DataReplay | 0.142 ± 0.003 | 0.0514 ± 0.0005 | 0.057 ± 0.002 | 0.0092 ± 0.0004 |
| Masked AE TabResnet masked_recon | T32 | DoSRandom | 0.971 ± 0.002 | 0.0514 ± 0.0005 | 0.883 ± 0.007 | 0.0092 ± 0.0004 |
| Masked AE TabResnet masked_recon | T32 | DoSDisruptive | 0.452 ± 0.005 | 0.0514 ± 0.0005 | 0.320 ± 0.007 | 0.0092 ± 0.0004 |
| Masked AE TabResnet masked_recon | T20 | GridSybil | 0.254 ± 0.002 | 0.0487 ± 0.0005 | 0.126 ± 0.004 | 0.0083 ± 0.0005 |
| Masked AE TabResnet masked_recon | T20 | DataReplay | 0.142 ± 0.005 | 0.0487 ± 0.0005 | 0.058 ± 0.003 | 0.0083 ± 0.0005 |
| Masked AE TabResnet masked_recon | T20 | DoSRandom | 0.962 ± 0.001 | 0.0487 ± 0.0005 | 0.860 ± 0.009 | 0.0083 ± 0.0005 |
| Masked AE TabResnet masked_recon | T20 | DoSDisruptive | 0.453 ± 0.006 | 0.0487 ± 0.0005 | 0.323 ± 0.011 | 0.0083 ± 0.0005 |
| Masked AE TabResnet masked_recon | T10 | GridSybil | 0.261 ± 0.010 | 0.0509 ± 0.0004 | 0.142 ± 0.013 | 0.0088 ± 0.0002 |
| Masked AE TabResnet masked_recon | T10 | DataReplay | 0.144 ± 0.009 | 0.0509 ± 0.0004 | 0.056 ± 0.003 | 0.0088 ± 0.0002 |
| Masked AE TabResnet masked_recon | T10 | DoSRandom | 0.963 ± 0.003 | 0.0509 ± 0.0004 | 0.858 ± 0.005 | 0.0088 ± 0.0002 |
| Masked AE TabResnet masked_recon | T10 | DoSDisruptive | 0.473 ± 0.016 | 0.0509 ± 0.0004 | 0.324 ± 0.011 | 0.0088 ± 0.0002 |
| Masked AE TabResnet masked_recon | T5 | GridSybil | 0.262 ± 0.003 | 0.0499 ± 0.0005 | 0.139 ± 0.005 | 0.0089 ± 0.0002 |
| Masked AE TabResnet masked_recon | T5 | DataReplay | 0.162 ± 0.002 | 0.0499 ± 0.0005 | 0.057 ± 0.003 | 0.0089 ± 0.0002 |
| Masked AE TabResnet masked_recon | T5 | DoSRandom | 0.970 ± 0.002 | 0.0499 ± 0.0005 | 0.853 ± 0.009 | 0.0089 ± 0.0002 |
| Masked AE TabResnet masked_recon | T5 | DoSDisruptive | 0.488 ± 0.008 | 0.0499 ± 0.0005 | 0.316 ± 0.014 | 0.0089 ± 0.0002 |
| Masked AE TabResnet full_recon | T64 | GridSybil | 0.155 ± 0.003 | 0.0518 ± 0.0007 | 0.078 ± 0.003 | 0.0098 ± 0.0003 |
| Masked AE TabResnet full_recon | T48 | GridSybil | 0.195 ± 0.001 | 0.0452 ± 0.0004 | 0.101 ± 0.002 | 0.0086 ± 0.0002 |
| Masked AE TabResnet full_recon | T32 | GridSybil | 0.233 ± 0.001 | 0.0493 ± 0.0004 | 0.116 ± 0.002 | 0.0085 ± 0.0002 |
| Masked AE TabResnet full_recon | T32 | DataReplay | 0.053 ± 0.005 | 0.0493 ± 0.0004 | 0.026 ± 0.002 | 0.0085 ± 0.0002 |
| Masked AE TabResnet full_recon | T32 | DoSRandom | 0.825 ± 0.013 | 0.0493 ± 0.0004 | 0.605 ± 0.021 | 0.0085 ± 0.0002 |
| Masked AE TabResnet full_recon | T32 | DoSDisruptive | 0.311 ± 0.010 | 0.0493 ± 0.0004 | 0.218 ± 0.007 | 0.0085 ± 0.0002 |
| Masked AE TabResnet full_recon | T20 | GridSybil | 0.242 ± 0.003 | 0.0478 ± 0.0001 | 0.121 ± 0.004 | 0.0081 ± 0.0001 |
| Masked AE TabResnet full_recon | T20 | DataReplay | 0.050 ± 0.004 | 0.0478 ± 0.0001 | 0.024 ± 0.002 | 0.0081 ± 0.0001 |
| Masked AE TabResnet full_recon | T20 | DoSRandom | 0.808 ± 0.015 | 0.0478 ± 0.0001 | 0.582 ± 0.036 | 0.0081 ± 0.0001 |
| Masked AE TabResnet full_recon | T20 | DoSDisruptive | 0.304 ± 0.017 | 0.0478 ± 0.0001 | 0.207 ± 0.011 | 0.0081 ± 0.0001 |
| Masked AE TabResnet full_recon | T10 | GridSybil | 0.246 ± 0.005 | 0.0489 ± 0.0006 | 0.130 ± 0.009 | 0.0085 ± 0.0001 |
| Masked AE TabResnet full_recon | T10 | DataReplay | 0.056 ± 0.006 | 0.0489 ± 0.0006 | 0.025 ± 0.003 | 0.0085 ± 0.0001 |
| Masked AE TabResnet full_recon | T10 | DoSRandom | 0.826 ± 0.004 | 0.0489 ± 0.0006 | 0.579 ± 0.014 | 0.0085 ± 0.0001 |
| Masked AE TabResnet full_recon | T10 | DoSDisruptive | 0.320 ± 0.015 | 0.0489 ± 0.0006 | 0.213 ± 0.011 | 0.0085 ± 0.0001 |
| Masked AE TabResnet full_recon | T5 | GridSybil | 0.249 ± 0.003 | 0.0498 ± 0.0004 | 0.117 ± 0.005 | 0.0089 ± 0.0002 |
| Masked AE TabResnet full_recon | T5 | DataReplay | 0.043 ± 0.006 | 0.0498 ± 0.0004 | 0.015 ± 0.005 | 0.0089 ± 0.0002 |
| Masked AE TabResnet full_recon | T5 | DoSRandom | 0.845 ± 0.016 | 0.0498 ± 0.0004 | 0.440 ± 0.101 | 0.0089 ± 0.0002 |
| Masked AE TabResnet full_recon | T5 | DoSDisruptive | 0.259 ± 0.036 | 0.0498 ± 0.0004 | 0.155 ± 0.030 | 0.0089 ± 0.0002 |
| Masked AE TabResnet mahalanobis | T64 | GridSybil | 0.059 ± 0.009 | 0.0542 ± 0.0045 | 0.025 ± 0.011 | 0.0132 ± 0.0028 |
| Masked AE TabResnet mahalanobis | T48 | GridSybil | 0.083 ± 0.011 | 0.0517 ± 0.0009 | 0.052 ± 0.015 | 0.0107 ± 0.0014 |
| Masked AE TabResnet mahalanobis | T32 | GridSybil | 0.100 ± 0.012 | 0.0494 ± 0.0029 | 0.073 ± 0.014 | 0.0095 ± 0.0014 |
| Masked AE TabResnet mahalanobis | T32 | DataReplay | 0.012 ± 0.007 | 0.0494 ± 0.0029 | 0.003 ± 0.004 | 0.0095 ± 0.0014 |
| Masked AE TabResnet mahalanobis | T32 | DoSRandom | 0.193 ± 0.196 | 0.0494 ± 0.0029 | 0.093 ± 0.136 | 0.0095 ± 0.0014 |
| Masked AE TabResnet mahalanobis | T32 | DoSDisruptive | 0.032 ± 0.033 | 0.0494 ± 0.0029 | 0.016 ± 0.021 | 0.0095 ± 0.0014 |
| Masked AE TabResnet mahalanobis | T20 | GridSybil | 0.126 ± 0.009 | 0.0511 ± 0.0024 | 0.099 ± 0.013 | 0.0093 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T20 | DataReplay | 0.066 ± 0.024 | 0.0511 ± 0.0024 | 0.031 ± 0.018 | 0.0093 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T20 | DoSRandom | 0.560 ± 0.287 | 0.0511 ± 0.0024 | 0.458 ± 0.291 | 0.0093 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T20 | DoSDisruptive | 0.202 ± 0.088 | 0.0511 ± 0.0024 | 0.139 ± 0.080 | 0.0093 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T10 | GridSybil | 0.149 ± 0.014 | 0.0512 ± 0.0015 | 0.099 ± 0.022 | 0.0099 ± 0.0005 |
| Masked AE TabResnet mahalanobis | T10 | DataReplay | 0.025 ± 0.012 | 0.0512 ± 0.0015 | 0.004 ± 0.002 | 0.0099 ± 0.0005 |
| Masked AE TabResnet mahalanobis | T10 | DoSRandom | 0.204 ± 0.205 | 0.0512 ± 0.0015 | 0.114 ± 0.136 | 0.0099 ± 0.0005 |
| Masked AE TabResnet mahalanobis | T10 | DoSDisruptive | 0.035 ± 0.027 | 0.0512 ± 0.0015 | 0.013 ± 0.013 | 0.0099 ± 0.0005 |
| Masked AE TabResnet mahalanobis | T5 | GridSybil | 0.140 ± 0.037 | 0.0510 ± 0.0018 | 0.077 ± 0.032 | 0.0105 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T5 | DataReplay | 0.157 ± 0.077 | 0.0510 ± 0.0018 | 0.065 ± 0.031 | 0.0105 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T5 | DoSRandom | 0.805 ± 0.083 | 0.0510 ± 0.0018 | 0.679 ± 0.147 | 0.0105 ± 0.0009 |
| Masked AE TabResnet mahalanobis | T5 | DoSDisruptive | 0.382 ± 0.088 | 0.0510 ± 0.0018 | 0.255 ± 0.081 | 0.0105 ± 0.0009 |
| Masked AE TabMlp masked_recon | T64 | GridSybil | 0.093 ± 0.001 | 0.0479 ± 0.0014 | 0.027 ± 0.001 | 0.0095 ± 0.0003 |
| Masked AE TabMlp masked_recon | T48 | GridSybil | 0.172 ± 0.001 | 0.0448 ± 0.0006 | 0.076 ± 0.000 | 0.0080 ± 0.0002 |
| Masked AE TabMlp masked_recon | T32 | GridSybil | 0.210 ± 0.000 | 0.0517 ± 0.0003 | 0.087 ± 0.002 | 0.0088 ± 0.0003 |
| Masked AE TabMlp masked_recon | T32 | DataReplay | 0.137 ± 0.001 | 0.0517 ± 0.0003 | 0.055 ± 0.002 | 0.0088 ± 0.0003 |
| Masked AE TabMlp masked_recon | T32 | DoSRandom | 0.942 ± 0.003 | 0.0517 ± 0.0003 | 0.807 ± 0.006 | 0.0088 ± 0.0003 |
| Masked AE TabMlp masked_recon | T32 | DoSDisruptive | 0.448 ± 0.011 | 0.0517 ± 0.0003 | 0.318 ± 0.011 | 0.0088 ± 0.0003 |
| Masked AE TabMlp masked_recon | T20 | GridSybil | 0.219 ± 0.001 | 0.0488 ± 0.0003 | 0.098 ± 0.005 | 0.0084 ± 0.0002 |
| Masked AE TabMlp masked_recon | T20 | DataReplay | 0.146 ± 0.002 | 0.0488 ± 0.0003 | 0.056 ± 0.001 | 0.0084 ± 0.0002 |
| Masked AE TabMlp masked_recon | T20 | DoSRandom | 0.950 ± 0.002 | 0.0488 ± 0.0003 | 0.811 ± 0.007 | 0.0084 ± 0.0002 |
| Masked AE TabMlp masked_recon | T20 | DoSDisruptive | 0.456 ± 0.004 | 0.0488 ± 0.0003 | 0.315 ± 0.007 | 0.0084 ± 0.0002 |
| Masked AE TabMlp masked_recon | T10 | GridSybil | 0.221 ± 0.002 | 0.0487 ± 0.0001 | 0.105 ± 0.005 | 0.0086 ± 0.0003 |
| Masked AE TabMlp masked_recon | T10 | DataReplay | 0.131 ± 0.002 | 0.0487 ± 0.0001 | 0.052 ± 0.001 | 0.0086 ± 0.0003 |
| Masked AE TabMlp masked_recon | T10 | DoSRandom | 0.947 ± 0.002 | 0.0487 ± 0.0001 | 0.805 ± 0.008 | 0.0086 ± 0.0003 |
| Masked AE TabMlp masked_recon | T10 | DoSDisruptive | 0.445 ± 0.003 | 0.0487 ± 0.0001 | 0.312 ± 0.002 | 0.0086 ± 0.0003 |
| Masked AE TabMlp masked_recon | T5 | GridSybil | 0.214 ± 0.002 | 0.0492 ± 0.0003 | 0.083 ± 0.006 | 0.0088 ± 0.0001 |
| Masked AE TabMlp masked_recon | T5 | DataReplay | 0.138 ± 0.004 | 0.0492 ± 0.0003 | 0.043 ± 0.001 | 0.0088 ± 0.0001 |
| Masked AE TabMlp masked_recon | T5 | DoSRandom | 0.949 ± 0.004 | 0.0492 ± 0.0003 | 0.766 ± 0.011 | 0.0088 ± 0.0001 |
| Masked AE TabMlp masked_recon | T5 | DoSDisruptive | 0.457 ± 0.007 | 0.0492 ± 0.0003 | 0.292 ± 0.006 | 0.0088 ± 0.0001 |
| Masked AE TabMlp full_recon | T64 | GridSybil | 0.112 ± 0.001 | 0.0470 ± 0.0007 | 0.051 ± 0.001 | 0.0108 ± 0.0006 |
| Masked AE TabMlp full_recon | T48 | GridSybil | 0.174 ± 0.001 | 0.0452 ± 0.0006 | 0.084 ± 0.001 | 0.0089 ± 0.0002 |
| Masked AE TabMlp full_recon | T32 | GridSybil | 0.214 ± 0.001 | 0.0511 ± 0.0003 | 0.094 ± 0.002 | 0.0084 ± 0.0001 |
| Masked AE TabMlp full_recon | T32 | DataReplay | 0.091 ± 0.004 | 0.0511 ± 0.0003 | 0.034 ± 0.001 | 0.0084 ± 0.0001 |
| Masked AE TabMlp full_recon | T32 | DoSRandom | 0.884 ± 0.012 | 0.0511 ± 0.0003 | 0.691 ± 0.015 | 0.0084 ± 0.0001 |
| Masked AE TabMlp full_recon | T32 | DoSDisruptive | 0.367 ± 0.005 | 0.0511 ± 0.0003 | 0.252 ± 0.006 | 0.0084 ± 0.0001 |
| Masked AE TabMlp full_recon | T20 | GridSybil | 0.222 ± 0.001 | 0.0484 ± 0.0004 | 0.107 ± 0.005 | 0.0082 ± 0.0001 |
| Masked AE TabMlp full_recon | T20 | DataReplay | 0.079 ± 0.003 | 0.0484 ± 0.0004 | 0.031 ± 0.002 | 0.0082 ± 0.0001 |
| Masked AE TabMlp full_recon | T20 | DoSRandom | 0.871 ± 0.020 | 0.0484 ± 0.0004 | 0.668 ± 0.032 | 0.0082 ± 0.0001 |
| Masked AE TabMlp full_recon | T20 | DoSDisruptive | 0.351 ± 0.013 | 0.0484 ± 0.0004 | 0.237 ± 0.010 | 0.0082 ± 0.0001 |
| Masked AE TabMlp full_recon | T10 | GridSybil | 0.225 ± 0.002 | 0.0479 ± 0.0003 | 0.112 ± 0.006 | 0.0088 ± 0.0002 |
| Masked AE TabMlp full_recon | T10 | DataReplay | 0.073 ± 0.011 | 0.0479 ± 0.0003 | 0.027 ± 0.006 | 0.0088 ± 0.0002 |
| Masked AE TabMlp full_recon | T10 | DoSRandom | 0.845 ± 0.028 | 0.0479 ± 0.0003 | 0.597 ± 0.073 | 0.0088 ± 0.0002 |
| Masked AE TabMlp full_recon | T10 | DoSDisruptive | 0.332 ± 0.031 | 0.0479 ± 0.0003 | 0.218 ± 0.027 | 0.0088 ± 0.0002 |
| Masked AE TabMlp full_recon | T5 | GridSybil | 0.224 ± 0.002 | 0.0488 ± 0.0004 | 0.092 ± 0.006 | 0.0088 ± 0.0001 |
| Masked AE TabMlp full_recon | T5 | DataReplay | 0.069 ± 0.019 | 0.0488 ± 0.0004 | 0.018 ± 0.009 | 0.0088 ± 0.0001 |
| Masked AE TabMlp full_recon | T5 | DoSRandom | 0.854 ± 0.028 | 0.0488 ± 0.0004 | 0.473 ± 0.130 | 0.0088 ± 0.0001 |
| Masked AE TabMlp full_recon | T5 | DoSDisruptive | 0.305 ± 0.067 | 0.0488 ± 0.0004 | 0.176 ± 0.049 | 0.0088 ± 0.0001 |
| Masked AE TabMlp mahalanobis | T64 | GridSybil | 0.065 ± 0.006 | 0.0551 ± 0.0037 | 0.038 ± 0.005 | 0.0107 ± 0.0006 |
| Masked AE TabMlp mahalanobis | T48 | GridSybil | 0.072 ± 0.010 | 0.0521 ± 0.0030 | 0.038 ± 0.007 | 0.0092 ± 0.0009 |
| Masked AE TabMlp mahalanobis | T32 | GridSybil | 0.077 ± 0.010 | 0.0534 ± 0.0020 | 0.048 ± 0.006 | 0.0113 ± 0.0011 |
| Masked AE TabMlp mahalanobis | T32 | DataReplay | 0.009 ± 0.002 | 0.0534 ± 0.0020 | 0.002 ± 0.000 | 0.0113 ± 0.0011 |
| Masked AE TabMlp mahalanobis | T32 | DoSRandom | 0.020 ± 0.021 | 0.0534 ± 0.0020 | 0.002 ± 0.003 | 0.0113 ± 0.0011 |
| Masked AE TabMlp mahalanobis | T32 | DoSDisruptive | 0.002 ± 0.001 | 0.0534 ± 0.0020 | 0.000 ± 0.000 | 0.0113 ± 0.0011 |
| Masked AE TabMlp mahalanobis | T20 | GridSybil | 0.106 ± 0.014 | 0.0528 ± 0.0026 | 0.075 ± 0.012 | 0.0107 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T20 | DataReplay | 0.020 ± 0.003 | 0.0528 ± 0.0026 | 0.005 ± 0.001 | 0.0107 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T20 | DoSRandom | 0.079 ± 0.073 | 0.0528 ± 0.0026 | 0.021 ± 0.021 | 0.0107 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T20 | DoSDisruptive | 0.011 ± 0.011 | 0.0528 ± 0.0026 | 0.002 ± 0.003 | 0.0107 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T10 | GridSybil | 0.123 ± 0.009 | 0.0537 ± 0.0006 | 0.071 ± 0.014 | 0.0106 ± 0.0008 |
| Masked AE TabMlp mahalanobis | T10 | DataReplay | 0.047 ± 0.035 | 0.0537 ± 0.0006 | 0.013 ± 0.012 | 0.0106 ± 0.0008 |
| Masked AE TabMlp mahalanobis | T10 | DoSRandom | 0.214 ± 0.135 | 0.0537 ± 0.0006 | 0.067 ± 0.076 | 0.0106 ± 0.0008 |
| Masked AE TabMlp mahalanobis | T10 | DoSDisruptive | 0.048 ± 0.042 | 0.0537 ± 0.0006 | 0.011 ± 0.013 | 0.0106 ± 0.0008 |
| Masked AE TabMlp mahalanobis | T5 | GridSybil | 0.130 ± 0.021 | 0.0523 ± 0.0013 | 0.058 ± 0.013 | 0.0104 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T5 | DataReplay | 0.167 ± 0.104 | 0.0523 ± 0.0013 | 0.067 ± 0.041 | 0.0104 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T5 | DoSRandom | 0.531 ± 0.353 | 0.0523 ± 0.0013 | 0.384 ± 0.313 | 0.0104 ± 0.0004 |
| Masked AE TabMlp mahalanobis | T5 | DoSDisruptive | 0.323 ± 0.163 | 0.0523 ± 0.0013 | 0.183 ± 0.124 | 0.0104 ± 0.0004 |
| Unlabelled ConvAE recon | T64 | GridSybil | 0.044 ± 0.001 | 0.0494 ± 0.0008 | 0.009 ± 0.001 | 0.0072 ± 0.0007 |
| Unlabelled ConvAE recon | T48 | GridSybil | 0.046 ± 0.003 | 0.0499 ± 0.0034 | 0.009 ± 0.001 | 0.0079 ± 0.0006 |
| Unlabelled ConvAE recon | T32 | GridSybil | 0.106 ± 0.003 | 0.0407 ± 0.0008 | 0.026 ± 0.001 | 0.0078 ± 0.0008 |
| Unlabelled ConvAE recon | T20 | GridSybil | 0.104 ± 0.003 | 0.0411 ± 0.0006 | 0.027 ± 0.001 | 0.0080 ± 0.0002 |
| Unlabelled ConvAE recon | T10 | GridSybil | 0.103 ± 0.001 | 0.0410 ± 0.0007 | 0.024 ± 0.001 | 0.0075 ± 0.0006 |
| Unlabelled ConvAE recon | T5 | GridSybil | 0.103 ± 0.002 | 0.0403 ± 0.0009 | 0.022 ± 0.001 | 0.0076 ± 0.0003 |
| Unlabelled ConvAE mahalanobis | T64 | GridSybil | 0.042 ± 0.006 | 0.0583 ± 0.0011 | 0.008 ± 0.001 | 0.0052 ± 0.0014 |
| Unlabelled ConvAE mahalanobis | T48 | GridSybil | 0.043 ± 0.003 | 0.0720 ± 0.0061 | 0.010 ± 0.001 | 0.0085 ± 0.0018 |
| Unlabelled ConvAE mahalanobis | T32 | GridSybil | 0.097 ± 0.005 | 0.0467 ± 0.0046 | 0.040 ± 0.006 | 0.0047 ± 0.0016 |
| Unlabelled ConvAE mahalanobis | T20 | GridSybil | 0.101 ± 0.006 | 0.0421 ± 0.0014 | 0.024 ± 0.002 | 0.0072 ± 0.0004 |
| Unlabelled ConvAE mahalanobis | T10 | GridSybil | 0.087 ± 0.006 | 0.0438 ± 0.0011 | 0.021 ± 0.002 | 0.0082 ± 0.0004 |
| Unlabelled ConvAE mahalanobis | T5 | GridSybil | 0.094 ± 0.004 | 0.0402 ± 0.0011 | 0.019 ± 0.001 | 0.0074 ± 0.0001 |

## 3. Cluster bootstrap over sender vehicles

1000 replicates, numpy `default_rng(20261205)`; unit = sender vehicle key `<group>:<sender>` (group 0709 / 1416, parsed from the window id; equals the info files' scenario + sender on all/T32_benign_grid test), benign and attack windows pooled; a replicate draws vehicles with replacement and weights every window by its vehicle's multiplicity. Statistic = mean of the four seed AUROCs on the same replicate; interval = 2.5 / 97.5 percentiles. Differences are paired (same replicate).

TabResnet masked recon, GridSybil:

| T | vehicles | windows | seed-mean AUROC | 95% CI | length only | diff vs length only [95% CI] |
|---|---|---|---|---|---|---|
| T64 | 574 | 38,426 | 0.5945 | [0.5659, 0.6215] | 0.5348 [0.5115, 0.5580] | +0.0597 [+0.0370, +0.0839] |
| T48 | 574 | 40,469 | 0.6500 | [0.6190, 0.6772] | 0.5304 [0.5065, 0.5540] | +0.1195 [+0.0950, +0.1448] |
| T32 | 697 | 88,229 | 0.6961 | [0.6698, 0.7203] | 0.5586 [0.5390, 0.5802] | +0.1375 [+0.1167, +0.1588] |
| T20 | 697 | 110,219 | 0.7067 | [0.6790, 0.7332] | 0.5471 [0.5296, 0.5669] | +0.1596 [+0.1360, +0.1822] |
| T10 | 697 | 175,752 | 0.6929 | [0.6614, 0.7244] | 0.5302 [0.5177, 0.5448] | +0.1627 [+0.1350, +0.1893] |
| T5 | 697 | 311,158 | 0.6851 | [0.6505, 0.7211] | 0.5168 [0.5095, 0.5250] | +0.1683 [+0.1367, +0.2005] |

DoSRandom, T32, TabResnet masked recon (698 vehicles, 259,976 windows):

| Statistic | point | 95% CI |
|---|---|---|
| raw | 0.9937 | [0.9930, 0.9943] |
| length matched | 0.9880 | [0.9849, 0.9907] |
| length start matched | 0.9915 | [0.9900, 0.9928] |
| length only | 0.9675 | [0.9653, 0.9697] |
| diff raw minus length only | +0.0262 | [+0.0240, +0.0284] |
| diff length matched minus length only | +0.0205 | [+0.0163, +0.0238] |
| diff length start matched minus length only | +0.0240 | [+0.0213, +0.0264] |

Supervised head T32 vs T5: not computable: task/autoencoder_st_t5 saved no per-window test scores (only test_results.json + judge verdict) and all/T5_benign_grid is not on this machine, so T5 cannot be re-scored here. Instead, the T32 head alone (GridSybil, its own test, scores from section 4): seed-mean 0.9289, 95% CI [0.9226, 0.9345] (524 vehicles).

## 4. Supervised ConvAE T32 on the unseen attacks

Model and scoring: `task/autoencoder_st_t32/runs/seed{0..3}/best.pt` through the package's `Trainer.from_checkpoint` + `Trainer.predict` (CPU): head probability (sigmoid of the GridSybil logit) and per-window masked reconstruction MSE. Unseen attack windows (all/T32_benign `test_datareplay` / `test_dosrandom` / `test_dosdisruptive`) and the T32_benign benign test windows were converted from all/T32_benign to all/T32_benign_grid normalisation: real rows x_raw = x·std_benign + mean_benign → (x_raw − mean_grid) / std_grid; padding rows kept 0; row 0 log_dtau of a link-start window (a missing value stored as 0 = train mean in both inputs) set to 0. Scores were saved to `scores/` before labels were read.

### 4a. Checks

- Renormalisation vs T32_benign_grid's own x on the 45,448 benign windows present in both test splits: masks equal True, padding zero True, max |Δ| = 1.07e-04, 99.9420% of real values within 1e-4; all features within the 4-dp rounding bound 0.5e-4·(1 + std_b/std_g): True. Per-feature max |Δ|: 9.5e-05, 9.0e-05, 1.0e-04, 1.0e-04, 1.1e-04, 1.1e-04, 1.0e-04, 1.0e-04, 9.7e-05, 9.9e-05, 6.8e-05, 1.0e-04, 7.7e-05.
- T32_benign/test: link-start windows with row-0 log_dtau exactly 0: 48,188 / 48,188; non-start windows with row-0 log_dtau exactly 0: 0 / 11,954.
- T32_benign/test_datareplay: link-start windows with row-0 log_dtau exactly 0: 76,283 / 76,283; non-start windows with row-0 log_dtau exactly 0: 0 / 0.
- T32_benign/test_dosrandom: link-start windows with row-0 log_dtau exactly 0: 199,834 / 199,834; non-start windows with row-0 log_dtau exactly 0: 0 / 0.
- T32_benign/test_dosdisruptive: link-start windows with row-0 log_dtau exactly 0: 199,826 / 199,826; non-start windows with row-0 log_dtau exactly 0: 0 / 0.
- Reproduction on its own test (GridSybil vs benign): head 0.9289 ± 0.0018, recon 0.5974 ± 0.0019; per seed |Δ| vs values_baselines.json: s0 head 1.4e-05 / recon 2.1e-05, s1 head 5.1e-10 / recon 1.0e-09, s2 head 3.6e-09 / recon 5.1e-09, s3 head 3.6e-09 / recon 4.6e-09 (seed 0 stored values are 4-dp notebook printouts).
- Overlap: of the 60,142 T32_benign benign test windows, 0 are in T32_benign_grid **train** (the supervised model trained on them) and 45,448 in its test. Attack window ids in grid train: DataReplay 0, DoSRandom 0, DoSDisruptive 0; attack sender vehicles also present (as benign senders) in grid train: DataReplay 0/173, DoSRandom 0/173, DoSDisruptive 0/173.

### 4b. AUROC (mean ± sd over seeds 0–3)

Primary negatives = the supervised model's own benign test windows (all/T32_benign_grid test, vehicles disjoint from its training and validation). Secondary = all/T32_benign benign test (the one-class / masked-AE negatives): 45,448 of its windows are the primary set, the other 14,694 are all in all/T32_benign_grid **val** (14,694; used there for early stopping, LR schedule and thresholds, never for gradients) and none in grid train, so the third set in results.json ("not in grid train") equals the secondary set and is not repeated here.

| Negatives | Attack | n benign / attack | head raw | head length-matched | head length × start | recon raw | recon length-matched | recon length × start | length only |
|---|---|---|---|---|---|---|---|---|---|
| grid_test_benign (primary) | DataReplay | 45,448 / 76,283 | 0.849 ± 0.017 | 0.608 ± 0.023 | 0.617 ± 0.027 | 0.434 ± 0.008 | 0.468 ± 0.021 | 0.457 ± 0.022 | 0.953 |
| grid_test_benign (primary) | DoSRandom | 45,448 / 199,834 | 0.727 ± 0.071 | 0.333 ± 0.189 | 0.337 ± 0.192 | 0.972 ± 0.005 | 0.986 ± 0.002 | 0.990 ± 0.001 | 0.969 |
| grid_test_benign (primary) | DoSDisruptive | 45,448 / 199,826 | 0.858 ± 0.022 | 0.608 ± 0.062 | 0.618 ± 0.067 | 0.632 ± 0.010 | 0.678 ± 0.016 | 0.677 ± 0.016 | 0.969 |
| T32_benign_test_benign | DataReplay | 60,142 / 76,283 | 0.847 ± 0.018 | 0.610 ± 0.021 | 0.618 ± 0.024 | 0.434 ± 0.008 | 0.471 ± 0.022 | 0.459 ± 0.022 | 0.952 |
| T32_benign_test_benign | DoSRandom | 60,142 / 199,834 | 0.725 ± 0.071 | 0.335 ± 0.191 | 0.338 ± 0.193 | 0.972 ± 0.005 | 0.986 ± 0.001 | 0.990 ± 0.001 | 0.967 |
| T32_benign_test_benign | DoSDisruptive | 60,142 / 199,826 | 0.856 ± 0.022 | 0.611 ± 0.062 | 0.619 ± 0.065 | 0.633 ± 0.010 | 0.681 ± 0.015 | 0.680 ± 0.015 | 0.967 |

Minimum attack coverage of any matched value in this table: 1.0000.

