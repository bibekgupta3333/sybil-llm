# One-class TimesNet at T = 32 (seed 0): reviewer controls

Computed by `timesnet_controls.py` (this folder) from the saved per-window score files of 10 evaluations (clean `model-t32b-seed0` and the four mix10 runs `model-t32m10-<attack>-seed0`, each pretrained and random-init). **One seed per run: a side experiment, not a result until more seeds exist (RULE 1).** No model was run; run folders were only read.

Checks: 1612 stored-vs-recomputed checks, 0 failed, max |Δ| 5.0e-07 (raw and n ≥ 4 AUROC vs each `summary.json` at 1e-9; raw vs `values_mix10.json` at 1e-6; recall / FPR at p95 / p99 vs `summary.json`; stored thresholds vs the val-score quantile; RankAuc vs sklearn).

## Method

- Test windows: all/T32_benign test (60,142 benign) + test_<attack>; identical id arrays in all 10 evaluation folders (asserted). Labels: src/data/encoder_input/all/T32_benign/<split>/b32/*_info.json, aligned by window id; n_messages == n_real_rows asserted.
- AUROC: higher score = more anomalous; raw = sklearn roc_auc_score (RankAuc checked equal); n_ge_4 = windows with >= 4 real rows.
- Length-matched: AUROC inside each exact n (real rows) stratum, averaged with weights = attack windows of the stratum; strata with one class skipped; coverage = attack share in used strata (other_rescore/common.RankAuc = extract_baselines.length_matched).
- Length × link-start matched: strata = (n, is_link_start); is_link_start = window id crop index 0 (asserted equal to link_window_index).
- Operating points: alarm = score > stored threshold (summary.json thresholds.window.<score>.p95/p99); recall on attack test windows, realised FPR on benign test windows. Clean runs: benign-val thresholds. **mix10 runs: thresholds from the mixed val** (65,313 benign + 7,257 contaminant windows; `summary.json` `protocol.thresholds_from` says 'benign val': stale). For the mix10 runs the last column re-places the p95 threshold on the benign rows of the mixed val (computed here; contaminant val windows = val ids absent from the clean run's benign val, 7,257 each, asserted).
- Bootstrap: unit sender vehicle key <group>:<sender> from the window id, pooled over benign + attack windows; 1000 replicates, seed 20261205, percentile 2.5 / 97.5; differences on the same replicate weights; share_reps_le_0 = share of replicates with difference <= 0. CIs are computed for every score of all 10 evaluations on GridSybil, and for the clean pretrained / random-init and the contaminant's own mix10 pretrained / random-init on the other three attacks ('–' = not bootstrapped).
- Ghost split: positives = GridSybil test windows flagged ghost (fabricated identities) or own-track (attacker's genuine k = 1 pseudonym) in audit/ghost_flags_all_T32_benign.npz; negatives = all benign test windows.

## Length-only reference (score = −n real rows, same windows)

| Attack | Benign / attack windows | Vehicles | Length-only AUROC [95% CI] | Link-start only | Length then start | Attack / benign link-start share |
|---|---|---|---|---|---|---|
| GridSybil | 60,142 / 28,087 | 697 | 0.5586 [0.539, 0.580] | 0.512 | 0.559 | 0.825 / 0.801 |
| DataReplay | 60,142 / 76,283 | 698 | 0.9515 [0.948, 0.955] | 0.599 | 0.956 | 1.000 / 0.801 |
| DoSRandom | 60,142 / 199,834 | 698 | 0.9675 [0.965, 0.970] | 0.599 | 0.972 | 1.000 / 0.801 |
| DoSDisruptive | 60,142 / 199,826 | 698 | 0.9675 [0.965, 0.970] | 0.599 | 0.972 | 1.000 / 0.801 |

Expected 0.559 / 0.952 / 0.967 / 0.967: reproduced (3 dp).

## Clean run, pretrained vs random-init (all attacks)

### clean pretrained (`src/runs/evaluation/all/T32_benign/model-t32b-seed0`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) |
|---|---|---|---|---|---|---|
| GridSybil | kNN-5 | 0.886 [0.875, 0.896] | 0.897 | 0.875 [0.864, 0.884] (1.000) | 0.875 (1.000) | 0.717 (0.052) |
| GridSybil | Mahalanobis | 0.880 [0.870, 0.890] | 0.892 | 0.846 [0.834, 0.857] (1.000) | 0.845 (1.000) | 0.657 (0.051) |
| GridSybil | Recon | 0.741 [0.723, 0.759] | 0.772 | 0.734 [0.718, 0.751] (1.000) | 0.732 (1.000) | 0.310 (0.051) |
| GridSybil | kNN-20 | 0.884 [0.873, 0.894] | 0.893 | 0.866 [0.855, 0.876] (1.000) | 0.866 (1.000) | 0.705 (0.049) |
| DataReplay | kNN-5 | 0.840 [0.828, 0.851] | 0.863 | 0.777 [0.760, 0.794] (1.000) | 0.778 (1.000) | 0.326 (0.052) |
| DataReplay | Mahalanobis | 0.946 [0.941, 0.951] | 0.877 | 0.579 [0.559, 0.601] (1.000) | 0.581 (1.000) | 0.611 (0.051) |
| DataReplay | Recon | 0.486 [0.470, 0.503] | 0.430 | 0.481 [0.473, 0.489] (1.000) | 0.472 (1.000) | 0.027 (0.051) |
| DataReplay | kNN-20 | 0.853 [0.842, 0.865] | 0.857 | 0.741 [0.722, 0.760] (1.000) | 0.742 (1.000) | 0.310 (0.049) |
| DoSRandom | kNN-5 | 0.971 [0.968, 0.975] | 1.000 | 0.966 [0.960, 0.971] (1.000) | 0.969 (1.000) | 0.844 (0.052) |
| DoSRandom | Mahalanobis | 0.960 [0.957, 0.963] | 1.000 | 0.523 [0.504, 0.543] (1.000) | 0.532 (1.000) | 0.638 (0.051) |
| DoSRandom | Recon | 0.550 [0.533, 0.566] | 1.000 | 0.555 [0.547, 0.563] (1.000) | 0.555 (1.000) | 0.112 (0.051) |
| DoSRandom | kNN-20 | 0.957 [0.952, 0.961] | 1.000 | 0.925 [0.915, 0.934] (1.000) | 0.931 (1.000) | 0.602 (0.049) |
| DoSDisruptive | kNN-5 | 0.859 [0.848, 0.869] | 0.999 | 0.829 [0.814, 0.846] (1.000) | 0.833 (1.000) | 0.409 (0.052) |
| DoSDisruptive | Mahalanobis | 0.954 [0.951, 0.958] | 1.000 | 0.477 [0.456, 0.497] (1.000) | 0.486 (1.000) | 0.590 (0.051) |
| DoSDisruptive | Recon | 0.549 [0.533, 0.566] | 0.999 | 0.555 [0.547, 0.563] (1.000) | 0.554 (1.000) | 0.111 (0.051) |
| DoSDisruptive | kNN-20 | 0.861 [0.850, 0.871] | 0.999 | 0.781 [0.763, 0.799] (1.000) | 0.787 (1.000) | 0.292 (0.049) |

### clean random-init (`src/runs/evaluation/all/T32_benign/model-t32b-seed0-random-init`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) |
|---|---|---|---|---|---|---|
| GridSybil | kNN-5 | 0.839 [0.823, 0.855] | 0.845 | 0.836 [0.822, 0.849] (1.000) | 0.835 (1.000) | 0.451 (0.051) |
| GridSybil | Mahalanobis | 0.673 [0.652, 0.694] | 0.676 | 0.642 [0.626, 0.658] (1.000) | 0.645 (1.000) | 0.198 (0.051) |
| GridSybil | Recon | 0.553 [0.524, 0.584] | 0.569 | 0.541 [0.515, 0.568] (1.000) | 0.538 (1.000) | 0.170 (0.050) |
| GridSybil | kNN-20 | 0.821 [0.804, 0.839] | 0.829 | 0.817 [0.803, 0.831] (1.000) | 0.817 (1.000) | 0.392 (0.050) |
| DataReplay | kNN-5 | 0.867 [0.858, 0.877] | 0.871 | 0.780 [0.765, 0.795] (1.000) | 0.775 (1.000) | 0.361 (0.051) |
| DataReplay | Mahalanobis | 0.944 [0.940, 0.948] | 0.896 | 0.620 [0.601, 0.641] (1.000) | 0.629 (1.000) | 0.633 (0.051) |
| DataReplay | Recon | 0.466 [0.445, 0.486] | 0.393 | 0.460 [0.451, 0.469] (1.000) | 0.457 (1.000) | 0.018 (0.050) |
| DataReplay | kNN-20 | 0.880 [0.871, 0.889] | 0.865 | 0.745 [0.728, 0.760] (1.000) | 0.740 (1.000) | 0.342 (0.050) |
| DoSRandom | kNN-5 | 0.993 [0.992, 0.994] | 0.993 | 0.989 [0.988, 0.991] (1.000) | 0.990 (1.000) | 0.980 (0.051) |
| DoSRandom | Mahalanobis | 0.995 [0.994, 0.995] | 0.999 | 0.951 [0.946, 0.956] (1.000) | 0.959 (1.000) | 0.993 (0.051) |
| DoSRandom | Recon | 0.537 [0.516, 0.558] | 1.000 | 0.555 [0.548, 0.564] (1.000) | 0.555 (1.000) | 0.111 (0.050) |
| DoSRandom | kNN-20 | 0.991 [0.989, 0.992] | 0.992 | 0.981 [0.978, 0.983] (1.000) | 0.981 (1.000) | 0.964 (0.050) |
| DoSDisruptive | kNN-5 | 0.903 [0.896, 0.910] | 0.973 | 0.848 [0.836, 0.860] (1.000) | 0.845 (1.000) | 0.509 (0.051) |
| DoSDisruptive | Mahalanobis | 0.982 [0.980, 0.983] | 0.998 | 0.764 [0.749, 0.780] (1.000) | 0.778 (1.000) | 0.898 (0.051) |
| DoSDisruptive | Recon | 0.535 [0.514, 0.555] | 0.997 | 0.552 [0.545, 0.560] (1.000) | 0.552 (1.000) | 0.107 (0.050) |
| DoSDisruptive | kNN-20 | 0.911 [0.904, 0.917] | 0.966 | 0.815 [0.801, 0.828] (1.000) | 0.812 (1.000) | 0.468 (0.050) |

## Paired differences (vehicle-cluster bootstrap, same replicates)

| Attack | Score | Difference | Point | 95% CI | Share of reps ≤ 0 |
|---|---|---|---|---|---|
| GridSybil | kNN-5 | clean pretrained − length-only (raw) | +0.327 | [+0.306, +0.349] | 0.000 |
| GridSybil | kNN-5 | clean random-init − length-only (raw) | +0.280 | [+0.262, +0.298] | 0.000 |
| GridSybil | kNN-5 | clean pretrained − random-init (raw) | +0.047 | [+0.037, +0.056] | 0.000 |
| GridSybil | kNN-5 | clean pretrained − random-init (length-matched) | +0.039 | [+0.032, +0.045] | 0.000 |
| GridSybil | kNN-5 | mix10 (own contaminant) − clean (raw) | -0.108 | [-0.120, -0.096] | 1.000 |
| GridSybil | kNN-5 | mix10 (own contaminant) − clean (length-matched) | -0.098 | [-0.107, -0.088] | 1.000 |
| GridSybil | kNN-5 | mix10 (own contaminant) − length-only (raw) | +0.220 | [+0.202, +0.238] | 0.000 |
| GridSybil | Mahalanobis | clean pretrained − length-only (raw) | +0.321 | [+0.301, +0.341] | 0.000 |
| GridSybil | Mahalanobis | clean random-init − length-only (raw) | +0.114 | [+0.095, +0.133] | 0.000 |
| GridSybil | Mahalanobis | clean pretrained − random-init (raw) | +0.207 | [+0.190, +0.224] | 0.000 |
| GridSybil | Mahalanobis | clean pretrained − random-init (length-matched) | +0.204 | [+0.188, +0.219] | 0.000 |
| GridSybil | Mahalanobis | mix10 (own contaminant) − clean (raw) | -0.148 | [-0.160, -0.136] | 1.000 |
| GridSybil | Mahalanobis | mix10 (own contaminant) − clean (length-matched) | -0.110 | [-0.118, -0.101] | 1.000 |
| GridSybil | Mahalanobis | mix10 (own contaminant) − length-only (raw) | +0.173 | [+0.157, +0.190] | 0.000 |
| GridSybil | Recon | clean pretrained − length-only (raw) | +0.182 | [+0.161, +0.203] | 0.000 |
| GridSybil | Recon | clean random-init − length-only (raw) | -0.006 | [-0.030, +0.019] | 0.666 |
| GridSybil | Recon | clean pretrained − random-init (raw) | +0.188 | [+0.169, +0.205] | 0.000 |
| GridSybil | Recon | clean pretrained − random-init (length-matched) | +0.193 | [+0.176, +0.210] | 0.000 |
| GridSybil | Recon | mix10 (own contaminant) − clean (raw) | -0.064 | [-0.070, -0.057] | 1.000 |
| GridSybil | Recon | mix10 (own contaminant) − clean (length-matched) | -0.065 | [-0.071, -0.059] | 1.000 |
| GridSybil | Recon | mix10 (own contaminant) − length-only (raw) | +0.119 | [+0.100, +0.138] | 0.000 |
| GridSybil | kNN-20 | clean pretrained − length-only (raw) | +0.325 | [+0.304, +0.346] | 0.000 |
| GridSybil | kNN-20 | clean random-init − length-only (raw) | +0.262 | [+0.245, +0.280] | 0.000 |
| GridSybil | kNN-20 | clean pretrained − random-init (raw) | +0.062 | [+0.051, +0.073] | 0.000 |
| GridSybil | kNN-20 | clean pretrained − random-init (length-matched) | +0.049 | [+0.042, +0.056] | 0.000 |
| GridSybil | kNN-20 | mix10 (own contaminant) − clean (raw) | -0.112 | [-0.123, -0.100] | 1.000 |
| GridSybil | kNN-20 | mix10 (own contaminant) − clean (length-matched) | -0.096 | [-0.105, -0.086] | 1.000 |
| GridSybil | kNN-20 | mix10 (own contaminant) − length-only (raw) | +0.213 | [+0.195, +0.232] | 0.000 |
| DataReplay | kNN-5 | clean pretrained − length-only (raw) | -0.112 | [-0.123, -0.101] | 1.000 |
| DataReplay | kNN-5 | clean random-init − length-only (raw) | -0.084 | [-0.093, -0.076] | 1.000 |
| DataReplay | kNN-5 | clean pretrained − random-init (raw) | -0.028 | [-0.033, -0.022] | 1.000 |
| DataReplay | kNN-5 | clean pretrained − random-init (length-matched) | -0.003 | [-0.013, +0.008] | 0.745 |
| DataReplay | kNN-5 | mix10 (own contaminant) − clean (raw) | -0.315 | [-0.326, -0.302] | 1.000 |
| DataReplay | kNN-5 | mix10 (own contaminant) − clean (length-matched) | -0.269 | [-0.282, -0.256] | 1.000 |
| DataReplay | kNN-5 | mix10 (own contaminant) − length-only (raw) | -0.427 | [-0.446, -0.406] | 1.000 |
| DataReplay | Mahalanobis | clean pretrained − length-only (raw) | -0.005 | [-0.008, -0.003] | 1.000 |
| DataReplay | Mahalanobis | clean random-init − length-only (raw) | -0.007 | [-0.010, -0.005] | 1.000 |
| DataReplay | Mahalanobis | clean pretrained − random-init (raw) | +0.002 | [-0.001, +0.005] | 0.077 |
| DataReplay | Mahalanobis | clean pretrained − random-init (length-matched) | -0.041 | [-0.067, -0.014] | 0.997 |
| DataReplay | Mahalanobis | mix10 (own contaminant) − clean (raw) | -0.094 | [-0.101, -0.087] | 1.000 |
| DataReplay | Mahalanobis | mix10 (own contaminant) − clean (length-matched) | -0.191 | [-0.205, -0.178] | 1.000 |
| DataReplay | Mahalanobis | mix10 (own contaminant) − length-only (raw) | -0.100 | [-0.108, -0.091] | 1.000 |
| DoSRandom | kNN-5 | clean pretrained − length-only (raw) | +0.004 | [+0.000, +0.007] | 0.025 |
| DoSRandom | kNN-5 | clean random-init − length-only (raw) | +0.026 | [+0.024, +0.028] | 0.000 |
| DoSRandom | kNN-5 | clean pretrained − random-init (raw) | -0.022 | [-0.025, -0.019] | 1.000 |
| DoSRandom | kNN-5 | clean pretrained − random-init (length-matched) | -0.023 | [-0.029, -0.018] | 1.000 |
| DoSRandom | kNN-5 | mix10 (own contaminant) − clean (raw) | -0.763 | [-0.774, -0.751] | 1.000 |
| DoSRandom | kNN-5 | mix10 (own contaminant) − clean (length-matched) | -0.707 | [-0.727, -0.686] | 1.000 |
| DoSRandom | kNN-5 | mix10 (own contaminant) − length-only (raw) | -0.759 | [-0.771, -0.747] | 1.000 |
| DoSRandom | Mahalanobis | clean pretrained − length-only (raw) | -0.008 | [-0.010, -0.005] | 1.000 |
| DoSRandom | Mahalanobis | clean random-init − length-only (raw) | +0.027 | [+0.025, +0.029] | 0.000 |
| DoSRandom | Mahalanobis | clean pretrained − random-init (raw) | -0.035 | [-0.038, -0.032] | 1.000 |
| DoSRandom | Mahalanobis | clean pretrained − random-init (length-matched) | -0.428 | [-0.447, -0.407] | 1.000 |
| DoSRandom | Mahalanobis | mix10 (own contaminant) − clean (raw) | -0.716 | [-0.729, -0.703] | 1.000 |
| DoSRandom | Mahalanobis | mix10 (own contaminant) − clean (length-matched) | -0.506 | [-0.525, -0.486] | 1.000 |
| DoSRandom | Mahalanobis | mix10 (own contaminant) − length-only (raw) | -0.724 | [-0.738, -0.709] | 1.000 |
| DoSDisruptive | kNN-5 | clean pretrained − length-only (raw) | -0.109 | [-0.119, -0.099] | 1.000 |
| DoSDisruptive | kNN-5 | clean random-init − length-only (raw) | -0.065 | [-0.072, -0.058] | 1.000 |
| DoSDisruptive | kNN-5 | clean pretrained − random-init (raw) | -0.044 | [-0.049, -0.039] | 1.000 |
| DoSDisruptive | kNN-5 | clean pretrained − random-init (length-matched) | -0.019 | [-0.029, -0.009] | 1.000 |
| DoSDisruptive | kNN-5 | mix10 (own contaminant) − clean (raw) | -0.415 | [-0.429, -0.401] | 1.000 |
| DoSDisruptive | kNN-5 | mix10 (own contaminant) − clean (length-matched) | -0.418 | [-0.435, -0.402] | 1.000 |
| DoSDisruptive | kNN-5 | mix10 (own contaminant) − length-only (raw) | -0.524 | [-0.542, -0.505] | 1.000 |
| DoSDisruptive | Mahalanobis | clean pretrained − length-only (raw) | -0.013 | [-0.016, -0.011] | 1.000 |
| DoSDisruptive | Mahalanobis | clean random-init − length-only (raw) | +0.014 | [+0.012, +0.016] | 0.000 |
| DoSDisruptive | Mahalanobis | clean pretrained − random-init (raw) | -0.027 | [-0.030, -0.025] | 1.000 |
| DoSDisruptive | Mahalanobis | clean pretrained − random-init (length-matched) | -0.287 | [-0.312, -0.261] | 1.000 |
| DoSDisruptive | Mahalanobis | mix10 (own contaminant) − clean (raw) | -0.219 | [-0.232, -0.207] | 1.000 |
| DoSDisruptive | Mahalanobis | mix10 (own contaminant) − clean (length-matched) | -0.163 | [-0.176, -0.152] | 1.000 |
| DoSDisruptive | Mahalanobis | mix10 (own contaminant) − length-only (raw) | -0.232 | [-0.247, -0.219] | 1.000 |

Length-matched minus length-only is not listed: the length-only rule is 0.5 by construction inside a length stratum. Recon and kNN-20 paired differences for DataReplay / DoS are in `results.json`.

## GridSybil: ghost-only vs own-track positives

GridSybil test windows: 28,087, ghost 22,427 (79.8%), own-track 5,660. Negatives: all 60,142 benign test windows.

| Evaluation | Score | All raw | Ghost-only raw (LM) | Own-track raw (LM) |
|---|---|---|---|---|
| clean pretrained | kNN-5 | 0.886 | 0.966 (0.954) | 0.571 (0.562) |
| clean pretrained | Mahalanobis | 0.880 | 0.963 (0.926) | 0.550 (0.528) |
| clean pretrained | Recon | 0.741 | 0.788 (0.781) | 0.555 (0.549) |
| clean pretrained | kNN-20 | 0.884 | 0.964 (0.945) | 0.566 (0.552) |
| clean random-init | kNN-5 | 0.839 | 0.905 (0.904) | 0.578 (0.565) |
| clean random-init | Mahalanobis | 0.673 | 0.707 (0.676) | 0.536 (0.508) |
| clean random-init | Recon | 0.553 | 0.557 (0.545) | 0.537 (0.526) |
| clean random-init | kNN-20 | 0.821 | 0.884 (0.884) | 0.571 (0.553) |
| mix10-GridSybil pretrained | kNN-5 | 0.778 | 0.831 (0.832) | 0.569 (0.560) |
| mix10-GridSybil pretrained | Mahalanobis | 0.732 | 0.777 (0.788) | 0.552 (0.532) |
| mix10-GridSybil pretrained | Recon | 0.677 | 0.709 (0.701) | 0.551 (0.545) |
| mix10-GridSybil pretrained | kNN-20 | 0.772 | 0.824 (0.826) | 0.565 (0.550) |
| mix10-GridSybil random-init | kNN-5 | 0.774 | 0.824 (0.826) | 0.575 (0.561) |
| mix10-GridSybil random-init | Mahalanobis | 0.647 | 0.676 (0.642) | 0.531 (0.503) |
| mix10-GridSybil random-init | Recon | 0.533 | 0.533 (0.521) | 0.535 (0.524) |
| mix10-GridSybil random-init | kNN-20 | 0.764 | 0.813 (0.816) | 0.567 (0.549) |
| mix10-DataReplay pretrained | kNN-5 | 0.874 | 0.951 (0.940) | 0.569 (0.561) |
| mix10-DataReplay pretrained | Mahalanobis | 0.875 | 0.955 (0.902) | 0.557 (0.538) |
| mix10-DataReplay pretrained | Recon | 0.734 | 0.780 (0.774) | 0.553 (0.548) |
| mix10-DataReplay pretrained | kNN-20 | 0.872 | 0.949 (0.930) | 0.566 (0.553) |
| mix10-DataReplay random-init | kNN-5 | 0.832 | 0.897 (0.894) | 0.574 (0.561) |
| mix10-DataReplay random-init | Mahalanobis | 0.669 | 0.703 (0.661) | 0.534 (0.508) |
| mix10-DataReplay random-init | Recon | 0.553 | 0.557 (0.545) | 0.537 (0.526) |
| mix10-DataReplay random-init | kNN-20 | 0.815 | 0.877 (0.873) | 0.569 (0.551) |
| mix10-DoSRandom pretrained | kNN-5 | 0.886 | 0.965 (0.953) | 0.572 (0.563) |
| mix10-DoSRandom pretrained | Mahalanobis | 0.875 | 0.956 (0.924) | 0.553 (0.535) |
| mix10-DoSRandom pretrained | Recon | 0.739 | 0.786 (0.779) | 0.553 (0.547) |
| mix10-DoSRandom pretrained | kNN-20 | 0.884 | 0.963 (0.946) | 0.568 (0.555) |
| mix10-DoSRandom random-init | kNN-5 | 0.837 | 0.903 (0.902) | 0.576 (0.563) |
| mix10-DoSRandom random-init | Mahalanobis | 0.666 | 0.700 (0.660) | 0.534 (0.506) |
| mix10-DoSRandom random-init | Recon | 0.552 | 0.556 (0.543) | 0.536 (0.525) |
| mix10-DoSRandom random-init | kNN-20 | 0.818 | 0.881 (0.880) | 0.569 (0.551) |
| mix10-DoSDisruptive pretrained | kNN-5 | 0.883 | 0.961 (0.948) | 0.571 (0.561) |
| mix10-DoSDisruptive pretrained | Mahalanobis | 0.882 | 0.965 (0.921) | 0.554 (0.534) |
| mix10-DoSDisruptive pretrained | Recon | 0.739 | 0.786 (0.778) | 0.554 (0.547) |
| mix10-DoSDisruptive pretrained | kNN-20 | 0.882 | 0.961 (0.941) | 0.568 (0.553) |
| mix10-DoSDisruptive random-init | kNN-5 | 0.832 | 0.898 (0.896) | 0.574 (0.562) |
| mix10-DoSDisruptive random-init | Mahalanobis | 0.665 | 0.699 (0.654) | 0.533 (0.506) |
| mix10-DoSDisruptive random-init | Recon | 0.548 | 0.551 (0.539) | 0.536 (0.525) |
| mix10-DoSDisruptive random-init | kNN-20 | 0.815 | 0.877 (0.874) | 0.568 (0.550) |
| (any) | length-only | 0.559 | 0.561 | 0.551 |

## mix10 contamination: contaminant's own attack

### mix10-GridSybil pretrained on GridSybil (`src/runs/evaluation/all/T32_mix10_gridsybil/model-t32m10-gridsybil-seed0`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| GridSybil | kNN-5 | 0.778 [0.762, 0.795] | 0.791 | 0.777 [0.762, 0.793] (1.000) | 0.776 (1.000) | 0.142 (0.041) | 0.187 (0.053) |
| GridSybil | Mahalanobis | 0.732 [0.715, 0.749] | 0.779 | 0.736 [0.721, 0.751] (1.000) | 0.734 (1.000) | 0.093 (0.044) | 0.105 (0.049) |
| GridSybil | Recon | 0.677 [0.656, 0.697] | 0.692 | 0.669 [0.650, 0.687] (1.000) | 0.667 (1.000) | 0.150 (0.043) | 0.171 (0.051) |
| GridSybil | kNN-20 | 0.772 [0.756, 0.789] | 0.787 | 0.771 [0.756, 0.786] (1.000) | 0.770 (1.000) | 0.128 (0.041) | 0.160 (0.051) |

### mix10-GridSybil random-init on GridSybil (`src/runs/evaluation/all/T32_mix10_gridsybil/model-t32m10-gridsybil-seed0-random-init`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| GridSybil | kNN-5 | 0.774 [0.755, 0.792] | 0.780 | 0.773 [0.758, 0.788] (1.000) | 0.772 (1.000) | 0.179 (0.038) | 0.223 (0.051) |
| GridSybil | Mahalanobis | 0.647 [0.626, 0.667] | 0.650 | 0.614 [0.597, 0.630] (1.000) | 0.617 (1.000) | 0.100 (0.042) | 0.125 (0.051) |
| GridSybil | Recon | 0.533 [0.502, 0.564] | 0.547 | 0.521 [0.494, 0.548] (1.000) | 0.518 (1.000) | 0.131 (0.039) | 0.149 (0.051) |
| GridSybil | kNN-20 | 0.764 [0.746, 0.782] | 0.773 | 0.762 [0.747, 0.778] (1.000) | 0.762 (1.000) | 0.167 (0.039) | 0.203 (0.050) |

### mix10-DataReplay pretrained on DataReplay (`src/runs/evaluation/all/T32_mix10_datareplay/model-t32m10-datareplay-seed0`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| DataReplay | kNN-5 | 0.525 [0.507, 0.546] | 0.780 | 0.508 [0.484, 0.533] (1.000) | 0.496 (1.000) | 0.060 (0.050) | 0.062 (0.052) |
| DataReplay | Mahalanobis | 0.852 [0.843, 0.861] | 0.834 | 0.387 [0.363, 0.411] (1.000) | 0.371 (1.000) | 0.171 (0.036) | 0.226 (0.050) |
| DataReplay | Recon | 0.449 [0.433, 0.465] | 0.373 | 0.455 [0.448, 0.463] (1.000) | 0.447 (1.000) | 0.017 (0.056) | 0.017 (0.053) |
| DataReplay | kNN-20 | 0.573 [0.554, 0.593] | 0.805 | 0.477 [0.453, 0.503] (1.000) | 0.462 (1.000) | 0.066 (0.049) | 0.068 (0.051) |

### mix10-DataReplay random-init on DataReplay (`src/runs/evaluation/all/T32_mix10_datareplay/model-t32m10-datareplay-seed0-random-init`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| DataReplay | kNN-5 | 0.619 [0.600, 0.638] | 0.788 | 0.523 [0.501, 0.546] (1.000) | 0.508 (1.000) | 0.061 (0.048) | 0.063 (0.050) |
| DataReplay | Mahalanobis | 0.882 [0.876, 0.889] | 0.875 | 0.461 [0.442, 0.480] (1.000) | 0.461 (1.000) | 0.201 (0.038) | 0.283 (0.053) |
| DataReplay | Recon | 0.463 [0.443, 0.483] | 0.393 | 0.460 [0.451, 0.469] (1.000) | 0.457 (1.000) | 0.019 (0.056) | 0.018 (0.052) |
| DataReplay | kNN-20 | 0.673 [0.654, 0.690] | 0.817 | 0.499 [0.476, 0.522] (1.000) | 0.481 (1.000) | 0.063 (0.048) | 0.066 (0.050) |

### mix10-DoSRandom pretrained on DoSRandom (`src/runs/evaluation/all/T32_mix10_dosrandom/model-t32m10-dosrandom-seed0`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| DoSRandom | kNN-5 | 0.208 [0.197, 0.221] | 0.499 | 0.259 [0.239, 0.282] (1.000) | 0.257 (1.000) | 0.007 (0.055) | 0.006 (0.050) |
| DoSRandom | Mahalanobis | 0.244 [0.229, 0.258] | 0.974 | 0.017 [0.015, 0.020] (1.000) | 0.017 (1.000) | 0.013 (0.053) | 0.013 (0.048) |
| DoSRandom | Recon | 0.551 [0.534, 0.567] | 0.982 | 0.545 [0.538, 0.552] (1.000) | 0.543 (1.000) | 0.099 (0.046) | 0.103 (0.053) |
| DoSRandom | kNN-20 | 0.169 [0.159, 0.179] | 0.438 | 0.164 [0.148, 0.183] (1.000) | 0.162 (1.000) | 0.006 (0.055) | 0.006 (0.050) |

### mix10-DoSRandom random-init on DoSRandom (`src/runs/evaluation/all/T32_mix10_dosrandom/model-t32m10-dosrandom-seed0-random-init`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| DoSRandom | kNN-5 | 0.698 [0.683, 0.715] | 0.785 | 0.555 [0.528, 0.582] (1.000) | 0.549 (1.000) | 0.013 (0.053) | 0.011 (0.050) |
| DoSRandom | Mahalanobis | 0.597 [0.581, 0.615] | 0.992 | 0.105 [0.093, 0.115] (1.000) | 0.105 (1.000) | 0.056 (0.051) | 0.057 (0.052) |
| DoSRandom | Recon | 0.543 [0.522, 0.564] | 1.000 | 0.555 [0.548, 0.564] (1.000) | 0.555 (1.000) | 0.111 (0.042) | 0.111 (0.051) |
| DoSRandom | kNN-20 | 0.669 [0.652, 0.686] | 0.747 | 0.415 [0.390, 0.443] (1.000) | 0.407 (1.000) | 0.009 (0.055) | 0.008 (0.049) |

### mix10-DoSDisruptive pretrained on DoSDisruptive (`src/runs/evaluation/all/T32_mix10_dosdisruptive/model-t32m10-dosdisruptive-seed0`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| DoSDisruptive | kNN-5 | 0.444 [0.426, 0.462] | 0.844 | 0.411 [0.389, 0.433] (1.000) | 0.407 (1.000) | 0.043 (0.051) | 0.042 (0.050) |
| DoSDisruptive | Mahalanobis | 0.736 [0.720, 0.749] | 0.995 | 0.314 [0.298, 0.329] (1.000) | 0.314 (1.000) | 0.192 (0.035) | 0.268 (0.051) |
| DoSDisruptive | Recon | 0.552 [0.535, 0.568] | 0.979 | 0.542 [0.536, 0.548] (1.000) | 0.541 (1.000) | 0.086 (0.046) | 0.091 (0.052) |
| DoSDisruptive | kNN-20 | 0.482 [0.464, 0.499] | 0.865 | 0.376 [0.353, 0.398] (1.000) | 0.370 (1.000) | 0.042 (0.048) | 0.042 (0.047) |

### mix10-DoSDisruptive random-init on DoSDisruptive (`src/runs/evaluation/all/T32_mix10_dosdisruptive/model-t32m10-dosdisruptive-seed0-random-init`)

| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) | Recall @ benign-only val p95 (FPR) |
|---|---|---|---|---|---|---|---|
| DoSDisruptive | kNN-5 | 0.563 [0.546, 0.580] | 0.819 | 0.483 [0.457, 0.507] (1.000) | 0.472 (1.000) | 0.020 (0.054) | 0.018 (0.051) |
| DoSDisruptive | Mahalanobis | 0.849 [0.841, 0.857] | 0.990 | 0.375 [0.356, 0.394] (1.000) | 0.377 (1.000) | 0.147 (0.042) | 0.193 (0.054) |
| DoSDisruptive | Recon | 0.540 [0.519, 0.560] | 0.997 | 0.552 [0.545, 0.560] (1.000) | 0.552 (1.000) | 0.107 (0.043) | 0.107 (0.051) |
| DoSDisruptive | kNN-20 | 0.621 [0.604, 0.639] | 0.792 | 0.452 [0.426, 0.478] (1.000) | 0.441 (1.000) | 0.020 (0.054) | 0.018 (0.051) |

## mix10 contamination: other attacks (spill-over)

| Evaluation | Test attack | Score | Raw | Length-matched | Length × start | Recall @ mixed-val p95 (FPR) |
|---|---|---|---|---|---|---|
| mix10-GridSybil pretrained | DataReplay | kNN-5 | 0.821 | 0.754 | 0.753 | 0.211 (0.041) |
| mix10-GridSybil pretrained | DataReplay | Mahalanobis | 0.946 | 0.580 | 0.576 | 0.597 (0.044) |
| mix10-GridSybil pretrained | DataReplay | Recon | 0.506 | 0.484 | 0.475 | 0.025 (0.043) |
| mix10-GridSybil pretrained | DoSRandom | kNN-5 | 0.972 | 0.966 | 0.969 | 0.814 (0.041) |
| mix10-GridSybil pretrained | DoSRandom | Mahalanobis | 0.986 | 0.790 | 0.796 | 0.983 (0.044) |
| mix10-GridSybil pretrained | DoSRandom | Recon | 0.569 | 0.555 | 0.555 | 0.112 (0.043) |
| mix10-GridSybil pretrained | DoSDisruptive | kNN-5 | 0.835 | 0.801 | 0.802 | 0.247 (0.041) |
| mix10-GridSybil pretrained | DoSDisruptive | Mahalanobis | 0.971 | 0.604 | 0.607 | 0.784 (0.044) |
| mix10-GridSybil pretrained | DoSDisruptive | Recon | 0.569 | 0.555 | 0.555 | 0.111 (0.043) |
| mix10-GridSybil random-init | DataReplay | kNN-5 | 0.855 | 0.759 | 0.754 | 0.243 (0.038) |
| mix10-GridSybil random-init | DataReplay | Mahalanobis | 0.943 | 0.608 | 0.616 | 0.570 (0.042) |
| mix10-GridSybil random-init | DataReplay | Recon | 0.468 | 0.461 | 0.458 | 0.018 (0.039) |
| mix10-GridSybil random-init | DoSRandom | kNN-5 | 0.994 | 0.992 | 0.992 | 0.967 (0.038) |
| mix10-GridSybil random-init | DoSRandom | Mahalanobis | 0.995 | 0.955 | 0.962 | 0.986 (0.042) |
| mix10-GridSybil random-init | DoSRandom | Recon | 0.537 | 0.555 | 0.555 | 0.111 (0.039) |
| mix10-GridSybil random-init | DoSDisruptive | kNN-5 | 0.890 | 0.832 | 0.829 | 0.406 (0.038) |
| mix10-GridSybil random-init | DoSDisruptive | Mahalanobis | 0.982 | 0.757 | 0.770 | 0.834 (0.042) |
| mix10-GridSybil random-init | DoSDisruptive | Recon | 0.535 | 0.552 | 0.552 | 0.107 (0.039) |
| mix10-DataReplay pretrained | GridSybil | kNN-5 | 0.874 | 0.863 | 0.863 | 0.692 (0.050) |
| mix10-DataReplay pretrained | GridSybil | Mahalanobis | 0.875 | 0.829 | 0.827 | 0.598 (0.036) |
| mix10-DataReplay pretrained | GridSybil | Recon | 0.734 | 0.729 | 0.726 | 0.319 (0.056) |
| mix10-DataReplay pretrained | DoSRandom | kNN-5 | 0.809 | 0.810 | 0.804 | 0.385 (0.050) |
| mix10-DataReplay pretrained | DoSRandom | Mahalanobis | 0.845 | 0.426 | 0.417 | 0.306 (0.036) |
| mix10-DataReplay pretrained | DoSRandom | Recon | 0.544 | 0.555 | 0.554 | 0.112 (0.056) |
| mix10-DataReplay pretrained | DoSDisruptive | kNN-5 | 0.434 | 0.472 | 0.460 | 0.117 (0.050) |
| mix10-DataReplay pretrained | DoSDisruptive | Mahalanobis | 0.794 | 0.319 | 0.310 | 0.203 (0.036) |
| mix10-DataReplay pretrained | DoSDisruptive | Recon | 0.544 | 0.554 | 0.554 | 0.110 (0.056) |
| mix10-DataReplay random-init | GridSybil | kNN-5 | 0.832 | 0.827 | 0.826 | 0.427 (0.048) |
| mix10-DataReplay random-init | GridSybil | Mahalanobis | 0.669 | 0.631 | 0.632 | 0.200 (0.038) |
| mix10-DataReplay random-init | GridSybil | Recon | 0.553 | 0.541 | 0.537 | 0.177 (0.056) |
| mix10-DataReplay random-init | DoSRandom | kNN-5 | 0.970 | 0.966 | 0.964 | 0.799 (0.048) |
| mix10-DataReplay random-init | DoSRandom | Mahalanobis | 0.987 | 0.935 | 0.941 | 0.945 (0.038) |
| mix10-DataReplay random-init | DoSRandom | Recon | 0.534 | 0.555 | 0.555 | 0.111 (0.056) |
| mix10-DataReplay random-init | DoSDisruptive | kNN-5 | 0.665 | 0.601 | 0.587 | 0.088 (0.048) |
| mix10-DataReplay random-init | DoSDisruptive | Mahalanobis | 0.929 | 0.608 | 0.614 | 0.468 (0.038) |
| mix10-DataReplay random-init | DoSDisruptive | Recon | 0.532 | 0.552 | 0.552 | 0.107 (0.056) |
| mix10-DoSRandom pretrained | GridSybil | kNN-5 | 0.886 | 0.875 | 0.875 | 0.718 (0.055) |
| mix10-DoSRandom pretrained | GridSybil | Mahalanobis | 0.875 | 0.845 | 0.845 | 0.646 (0.053) |
| mix10-DoSRandom pretrained | GridSybil | Recon | 0.739 | 0.732 | 0.730 | 0.293 (0.046) |
| mix10-DoSRandom pretrained | DataReplay | kNN-5 | 0.807 | 0.742 | 0.744 | 0.275 (0.055) |
| mix10-DoSRandom pretrained | DataReplay | Mahalanobis | 0.910 | 0.541 | 0.544 | 0.569 (0.053) |
| mix10-DoSRandom pretrained | DataReplay | Recon | 0.491 | 0.483 | 0.474 | 0.028 (0.046) |
| mix10-DoSRandom pretrained | DoSDisruptive | kNN-5 | 0.720 | 0.684 | 0.687 | 0.185 (0.055) |
| mix10-DoSRandom pretrained | DoSDisruptive | Mahalanobis | 0.824 | 0.388 | 0.394 | 0.449 (0.053) |
| mix10-DoSRandom pretrained | DoSDisruptive | Recon | 0.554 | 0.554 | 0.554 | 0.111 (0.046) |
| mix10-DoSRandom random-init | GridSybil | kNN-5 | 0.837 | 0.833 | 0.833 | 0.448 (0.053) |
| mix10-DoSRandom random-init | GridSybil | Mahalanobis | 0.666 | 0.629 | 0.632 | 0.217 (0.051) |
| mix10-DoSRandom random-init | GridSybil | Recon | 0.552 | 0.540 | 0.536 | 0.152 (0.042) |
| mix10-DoSRandom random-init | DataReplay | kNN-5 | 0.863 | 0.766 | 0.763 | 0.327 (0.053) |
| mix10-DoSRandom random-init | DataReplay | Mahalanobis | 0.919 | 0.518 | 0.527 | 0.475 (0.051) |
| mix10-DoSRandom random-init | DataReplay | Recon | 0.471 | 0.460 | 0.457 | 0.018 (0.042) |
| mix10-DoSRandom random-init | DoSDisruptive | kNN-5 | 0.879 | 0.804 | 0.802 | 0.371 (0.053) |
| mix10-DoSRandom random-init | DoSDisruptive | Mahalanobis | 0.922 | 0.461 | 0.473 | 0.472 (0.051) |
| mix10-DoSRandom random-init | DoSDisruptive | Recon | 0.541 | 0.552 | 0.552 | 0.107 (0.042) |
| mix10-DoSDisruptive pretrained | GridSybil | kNN-5 | 0.883 | 0.870 | 0.870 | 0.712 (0.051) |
| mix10-DoSDisruptive pretrained | GridSybil | Mahalanobis | 0.882 | 0.843 | 0.843 | 0.623 (0.035) |
| mix10-DoSDisruptive pretrained | GridSybil | Recon | 0.739 | 0.731 | 0.729 | 0.292 (0.046) |
| mix10-DoSDisruptive pretrained | DataReplay | kNN-5 | 0.655 | 0.593 | 0.590 | 0.187 (0.051) |
| mix10-DoSDisruptive pretrained | DataReplay | Mahalanobis | 0.879 | 0.478 | 0.476 | 0.283 (0.035) |
| mix10-DoSDisruptive pretrained | DataReplay | Recon | 0.563 | 0.545 | 0.540 | 0.130 (0.046) |
| mix10-DoSDisruptive pretrained | DoSRandom | kNN-5 | 0.855 | 0.826 | 0.826 | 0.552 (0.051) |
| mix10-DoSDisruptive pretrained | DoSRandom | Mahalanobis | 0.823 | 0.400 | 0.402 | 0.312 (0.035) |
| mix10-DoSDisruptive pretrained | DoSRandom | Recon | 0.554 | 0.551 | 0.551 | 0.111 (0.046) |
| mix10-DoSDisruptive random-init | GridSybil | kNN-5 | 0.832 | 0.829 | 0.828 | 0.446 (0.054) |
| mix10-DoSDisruptive random-init | GridSybil | Mahalanobis | 0.665 | 0.624 | 0.627 | 0.199 (0.042) |
| mix10-DoSDisruptive random-init | GridSybil | Recon | 0.548 | 0.536 | 0.532 | 0.152 (0.043) |
| mix10-DoSDisruptive random-init | DataReplay | kNN-5 | 0.675 | 0.583 | 0.574 | 0.148 (0.054) |
| mix10-DoSDisruptive random-init | DataReplay | Mahalanobis | 0.873 | 0.468 | 0.469 | 0.205 (0.042) |
| mix10-DoSDisruptive random-init | DataReplay | Recon | 0.470 | 0.461 | 0.458 | 0.018 (0.043) |
| mix10-DoSDisruptive random-init | DoSRandom | kNN-5 | 0.950 | 0.933 | 0.931 | 0.707 (0.054) |
| mix10-DoSDisruptive random-init | DoSRandom | Mahalanobis | 0.957 | 0.774 | 0.783 | 0.675 (0.042) |
| mix10-DoSDisruptive random-init | DoSRandom | Recon | 0.542 | 0.555 | 0.555 | 0.111 (0.043) |

Bootstrap CIs for the GridSybil column of every mix10 evaluation are in `results.json` (`bootstrap.GridSybil.ci`).

## Benign-only refit decomposition (judges' subsample results, restated, not recomputed)

Source: `baselinepaper/slides-src/new-results/values_mix10.json` `table3_decomposition` = the judges' `decompose.json` (`src/runs/evaluation/all/T32_mix10_{gridsybil,dosdisruptive}/judge-*/`), also in `src/model/all_t32_benign/experiments/README.md`. Mahalanobis + kNN refitted on a seeded subsample (seed 12345) of 40,000 mixed-train windows (all of them = mixed fit, or only their benign rows = benign-only fit); evaluated on 15,000 benign test + 10,000 GridSybil / 12,000 per DoS attack test windows; kNN bank 40k (full eval: 200k). One seed.

| Contaminant | Test attack | Score | mix10 enc., mixed fit | mix10 enc., benign-only fit | clean enc., mixed fit | clean enc., benign-only fit |
|---|---|---|---|---|---|---|
| GridSybil | GridSybil | Mahalanobis | 0.730 | 0.887 | 0.724 | 0.879 |
| GridSybil | GridSybil | kNN-5 | 0.763 | 0.878 | 0.739 | 0.881 |
| GridSybil | GridSybil | kNN-20 | 0.750 | 0.877 | 0.716 | 0.880 |
| DoSDisruptive | DoSDisruptive | Mahalanobis | 0.739 | 0.989 | 0.626 | 0.952 |
| DoSDisruptive | DoSDisruptive | kNN-5 | 0.486 | 0.928 | 0.420 | 0.861 |
| DoSDisruptive | DoSDisruptive | kNN-20 | 0.516 | 0.945 | 0.439 | 0.868 |
| DoSDisruptive | DoSRandom | Mahalanobis | 0.825 | 0.996 | 0.686 | 0.955 |
| DoSDisruptive | DoSRandom | kNN-5 | 0.811 | 0.986 | 0.725 | 0.941 |
| DoSDisruptive | DoSRandom | kNN-20 | 0.766 | 0.983 | 0.663 | 0.915 |

DataReplay / DoSRandom judges did not refit; they split the drop with the random-init control (README): DataReplay kNN-5 −0.315 = fit set −0.248 + encoder training −0.067 (Mahalanobis −0.094 = −0.062 − 0.032); DoSRandom kNN-5 random-init with the mixed fit 0.993 → 0.698, trained encoder 0.208.

