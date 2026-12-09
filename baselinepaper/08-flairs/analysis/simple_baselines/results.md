# Simple baselines on the paper's one-class windows (T = 32 and T = 5)

Reviewer request: non-deep baselines on the same windows and test sets as the paper, with the same controls. No model was trained beyond the fits below; every fit uses benign train only, every threshold benign val only, and all scores were written to `scores/` before any label was read (`score.py`, `f2md_windows.py`; labels only in `analyze.py`). Side analysis for the FLAIRS paper, not a thesis result (RULE 1); no split changed (RULE 3).

## Data

* T = 32: `src/data/encoder_input/all/T32_benign/` (benign train 502,773 / val 65,313 / test 60,142 windows + test_gridsybil / test_datareplay / test_dosrandom / test_dosdisruptive). T = 5: `all/T5_benign/` (same vehicle split).
* Negatives for every attack = the full benign test split; positives = the attack's test split (as in the paper).

## Definitions

* **Kinematic residual** (no fitting): for consecutive real rows i−1, i of a window with 0 < Δt ≤ 1.5 s (Δt = exp(log_dtau) of row i, de-normalised; the receive-time gap to the previous message of the same link), r = ‖p_i − p_{i−1} − v_{i−1}·Δt‖ in metres with p = claimed position and v = claimed velocity, de-normalised with the input's benign-train mean / std; the definition of `audit/ghost_audit.LinkCoherence`. Window score = max and mean of r over its valid pairs. **Fill rule:** a window with no valid pair (1 real row, or every gap > 1.5 s) scores 0 (no evidence = the lowest possible score; such windows tie with each other).
* **kNN-5 distance**: mean Euclidean distance to the 5 nearest reference windows; features = the flattened normalised window (T × 13) with padding rows zero, no mask vector and no length feature (the zero padding still makes short windows close to each other). Reference = 100,000 benign-train windows, numpy `default_rng(0).choice(n_train, 100,000, replace=False)` (ids in `scores/T<T>/reference_ids.npz`); brute force: 20 float32 candidates on mps, re-ranked with float64 distances, checked against sklearn's float64 exact search on 300 val queries (max |Δ| T32 1.33e-12, T5 6.81e-13).
* **Isolation Forest**: sklearn `IsolationForest(n_estimators=200, max_samples=256, random_state=0)` fitted on the same reference windows and features; score = −`score_samples`.
* **F2MD plausibility** (variant `catch`, the repo's Table III reproduction `src/baselines/plausibility/`, CaTCh checks + ThresholdApp θ = 0.28125, unchanged): the stored outputs are aggregates only, so the detector was re-run on all 23,032 raw receiver files (read only) and its per-message decision joined to each window's messages by (pseudonym, sender, message id, rcv_time to 1e-4 s); window = rows [kT, kT + n) of its prepared link. Join: 2 of 20,364,658 prepared message rows unmatched; first-row claimed position equal to the window's own x for every window (checks). Window scores: share of flagged messages, and any flagged (0 / 1). The detector sees each receiver's full message history (its consistency checks use the previous message of the pseudonym, which may lie before the window); it uses no training data.
* **Controls** (code of `other_rescore/common.py`): raw AUROC; length-matched AUROC = AUROC inside each exact n (number of real rows), weighted by the attack windows per stratum, strata with one class skipped; length × link-start matched = strata (n, window is the first crop of its link); n ≥ 4 = AUROC on windows with ≥ 4 real rows; vehicle-cluster bootstrap over the sender vehicle key, 1000 replicates, seed 20261205, percentile 95% CI; operating point = benign-val p95 of the score, alarm = score > threshold, recall on the attack test windows and realised benign test FPR; for binary / tied scores the realised FPR can be far from 5%.
* **Ghost / own-track** (GridSybil): own-track = the link's pseudonym is the attacker's genuine k = 1 pseudonym (`audit/ghost_audit.GenuinePseudonyms.is_genuine`), ghost otherwise; T32 flags from `audit/ghost_flags_all_T32_benign.npz` (the id rule reproduces them, check), T5 from the same id rule. Negatives = all benign test windows.

## Results

### T32

#### T32 · GridSybil (benign test 60,142 vs 28,087 attack windows, 697 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.769 [0.751, 0.785] | 0.811 [0.795, 0.825] | 0.810 [0.795, 0.824] | 0.854 | 0.643 | 0.051 | +0.210 [+0.178, +0.238] |
| Kinematic residual (mean) | 0.790 [0.775, 0.805] | 0.821 [0.806, 0.834] | 0.820 [0.805, 0.833] | 0.874 | 0.669 | 0.049 | +0.232 [+0.203, +0.259] |
| kNN-5 distance (benign train) | 0.636 [0.620, 0.652] | 0.757 [0.735, 0.777] | 0.755 [0.734, 0.776] | 0.706 | 0.191 | 0.049 | +0.077 [+0.047, +0.106] |
| Isolation Forest | 0.430 [0.413, 0.447] | 0.444 [0.413, 0.474] | 0.445 [0.414, 0.473] | 0.451 | 0.051 | 0.058 | -0.129 [-0.166, -0.093] |
| F2MD (share of flagged msgs) | 0.842 [0.832, 0.853] | 0.845 [0.835, 0.855] | 0.845 [0.835, 0.855] | 0.875 | 0.700 | 0.043 | +0.284 [+0.256, +0.310] |
| F2MD (any msg flagged) | 0.823 [0.813, 0.834] | 0.827 [0.817, 0.837] | 0.827 [0.817, 0.837] | 0.851 | 0.000 | 0.000 | +0.265 [+0.236, +0.292] |
| Length only (−n) | 0.559 [0.539, 0.580] | 0.5 by construction | 0.5 | 0.538 | – | – | – |

#### T32 · DataReplay (benign test 60,142 vs 76,283 attack windows, 698 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.185 [0.175, 0.195] | 0.549 [0.539, 0.559] | 0.548 [0.538, 0.558] | 0.414 | 0.108 | 0.051 | -0.766 [-0.777, -0.755] |
| Kinematic residual (mean) | 0.218 [0.207, 0.229] | 0.550 [0.539, 0.560] | 0.549 [0.538, 0.559] | 0.513 | 0.157 | 0.049 | -0.734 [-0.746, -0.721] |
| kNN-5 distance (benign train) | 0.150 [0.142, 0.157] | 0.729 [0.710, 0.748] | 0.729 [0.709, 0.749] | 0.262 | 0.000 | 0.049 | -0.802 [-0.811, -0.792] |
| Isolation Forest | 0.051 [0.047, 0.055] | 0.431 [0.402, 0.459] | 0.457 [0.427, 0.485] | 0.062 | 0.000 | 0.058 | -0.900 [-0.907, -0.893] |
| F2MD (share of flagged msgs) | 0.659 [0.649, 0.668] | 0.676 [0.666, 0.685] | 0.676 [0.667, 0.685] | 0.800 | 0.355 | 0.043 | -0.292 [-0.304, -0.282] |
| F2MD (any msg flagged) | 0.649 [0.639, 0.658] | 0.675 [0.666, 0.684] | 0.675 [0.666, 0.684] | 0.780 | 0.000 | 0.000 | -0.303 [-0.314, -0.292] |
| Length only (−n) | 0.952 [0.948, 0.955] | 0.5 by construction | 0.5 | 0.927 | – | – | – |

#### T32 · DoSRandom (benign test 60,142 vs 199,834 attack windows, 698 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.029 [0.027, 0.031] | 0.449 [0.442, 0.457] | 0.450 [0.442, 0.457] | 0.000 | 0.000 | 0.051 | -0.939 [-0.943, -0.935] |
| Kinematic residual (mean) | 0.029 [0.027, 0.031] | 0.449 [0.442, 0.457] | 0.450 [0.442, 0.457] | 0.000 | 0.000 | 0.049 | -0.939 [-0.943, -0.935] |
| kNN-5 distance (benign train) | 0.545 [0.532, 0.558] | 0.995 [0.994, 0.996] | 0.996 [0.996, 0.997] | 0.987 | 0.025 | 0.049 | -0.423 [-0.436, -0.409] |
| Isolation Forest | 0.066 [0.062, 0.070] | 0.676 [0.653, 0.699] | 0.707 [0.683, 0.731] | 0.264 | 0.000 | 0.058 | -0.901 [-0.908, -0.895] |
| F2MD (share of flagged msgs) | 0.906 [0.903, 0.909] | 0.910 [0.907, 0.913] | 0.910 [0.907, 0.913] | 0.998 | 0.823 | 0.043 | -0.061 [-0.066, -0.057] |
| F2MD (any msg flagged) | 0.883 [0.877, 0.888] | 0.909 [0.906, 0.912] | 0.910 [0.907, 0.913] | 0.965 | 0.000 | 0.000 | -0.085 [-0.091, -0.079] |
| Length only (−n) | 0.967 [0.965, 0.970] | 0.5 by construction | 0.5 | 0.978 | – | – | – |

#### T32 · DoSDisruptive (benign test 60,142 vs 199,826 attack windows, 698 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.029 [0.027, 0.031] | 0.449 [0.442, 0.457] | 0.450 [0.442, 0.457] | 0.000 | 0.000 | 0.051 | -0.939 [-0.943, -0.935] |
| Kinematic residual (mean) | 0.029 [0.027, 0.031] | 0.449 [0.442, 0.457] | 0.450 [0.442, 0.457] | 0.000 | 0.000 | 0.049 | -0.939 [-0.943, -0.935] |
| kNN-5 distance (benign train) | 0.257 [0.244, 0.271] | 0.852 [0.839, 0.865] | 0.856 [0.842, 0.869] | 0.957 | 0.003 | 0.049 | -0.711 [-0.724, -0.696] |
| Isolation Forest | 0.045 [0.041, 0.049] | 0.472 [0.442, 0.500] | 0.501 [0.472, 0.531] | 0.197 | 0.000 | 0.058 | -0.922 [-0.928, -0.917] |
| F2MD (share of flagged msgs) | 0.752 [0.743, 0.761] | 0.764 [0.755, 0.772] | 0.764 [0.756, 0.773] | 0.983 | 0.531 | 0.043 | -0.216 [-0.225, -0.206] |
| F2MD (any msg flagged) | 0.737 [0.727, 0.746] | 0.763 [0.755, 0.772] | 0.764 [0.755, 0.772] | 0.952 | 0.000 | 0.000 | -0.231 [-0.241, -0.221] |
| Length only (−n) | 0.967 [0.965, 0.970] | 0.5 by construction | 0.5 | 0.978 | – | – | – |

#### T32 · GridSybil ghost vs own-track (22,427 ghost / 5,660 own-track windows, ghost share 0.798; negatives = all benign test)

| Score | Ghost-only raw | Ghost-only length-matched | Ghost-only length × start | Own-track raw | Own-track length-matched | Own-track length × start |
|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.844 | 0.892 | 0.891 | 0.471 | 0.490 | 0.488 |
| Kinematic residual (mean) | 0.863 | 0.901 | 0.901 | 0.504 | 0.503 | 0.500 |
| kNN-5 distance (benign train) | 0.668 | 0.807 | 0.806 | 0.509 | 0.555 | 0.555 |
| Isolation Forest | 0.424 | 0.428 | 0.428 | 0.456 | 0.511 | 0.510 |
| F2MD (share of flagged msgs) | 0.931 | 0.933 | 0.933 | 0.491 | 0.495 | 0.494 |
| F2MD (any msg flagged) | 0.907 | 0.911 | 0.911 | 0.491 | 0.495 | 0.495 |
| Length only (−n) | 0.561 | – | – | 0.551 | – | – |

F2MD at its own decision rule (window alarm = any message flagged; benign val alarm rate 0.060, benign test FPR 0.058): recall GridSybil 0.704, DataReplay 0.355, DoSRandom 0.823, DoSDisruptive 0.531. (When more than 5% of benign val windows have a flag, the val-p95 threshold of the 0 / 1 score is 1 and the rule score > threshold never alarms: recall 0 / FPR 0 in the table above.)

Windows with no valid residual pair (score = fill 0): benign test 0.058, GridSybil 0.106, DataReplay 0.706, DoSRandom 1.000, DoSDisruptive 1.000.

F2MD message-level flag rate on the messages of these windows: benign test 0.006, GridSybil 0.578, DataReplay 0.352, DoSRandom 0.802, DoSDisruptive 0.499.

### T5

#### T5 · GridSybil (benign test 219,722 vs 91,436 attack windows, 697 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.794 [0.779, 0.807] | 0.816 [0.801, 0.830] | 0.816 [0.801, 0.830] | 0.850 | 0.627 | 0.056 | +0.277 [+0.260, +0.293] |
| Kinematic residual (mean) | 0.801 [0.787, 0.814] | 0.823 [0.809, 0.837] | 0.823 [0.808, 0.836] | 0.858 | 0.641 | 0.053 | +0.284 [+0.268, +0.300] |
| kNN-5 distance (benign train) | 0.739 [0.708, 0.771] | 0.746 [0.715, 0.779] | 0.742 [0.712, 0.773] | 0.748 | 0.327 | 0.051 | +0.222 [+0.194, +0.251] |
| Isolation Forest | 0.483 [0.446, 0.522] | 0.482 [0.441, 0.526] | 0.478 [0.438, 0.521] | 0.495 | 0.074 | 0.061 | -0.034 [-0.069, +0.001] |
| F2MD (share of flagged msgs) | 0.832 [0.819, 0.845] | 0.833 [0.820, 0.845] | 0.833 [0.820, 0.845] | 0.844 | 0.674 | 0.021 | +0.316 [+0.300, +0.330] |
| F2MD (any msg flagged) | 0.826 [0.813, 0.838] | 0.826 [0.814, 0.838] | 0.826 [0.813, 0.838] | 0.836 | 0.674 | 0.021 | +0.309 [+0.294, +0.324] |
| Length only (−n) | 0.517 [0.510, 0.525] | 0.5 by construction | 0.5 | 0.503 | – | – | – |

#### T5 · DataReplay (benign test 219,722 vs 78,040 attack windows, 698 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.212 [0.202, 0.223] | 0.550 [0.540, 0.559] | 0.549 [0.539, 0.559] | 0.574 | 0.127 | 0.056 | -0.728 [-0.740, -0.715] |
| Kinematic residual (mean) | 0.225 [0.214, 0.236] | 0.551 [0.541, 0.560] | 0.550 [0.540, 0.559] | 0.590 | 0.148 | 0.053 | -0.716 [-0.729, -0.703] |
| kNN-5 distance (benign train) | 0.520 [0.502, 0.539] | 0.676 [0.659, 0.692] | 0.551 [0.529, 0.574] | 0.582 | 0.033 | 0.051 | -0.420 [-0.439, -0.401] |
| Isolation Forest | 0.185 [0.168, 0.203] | 0.477 [0.442, 0.513] | 0.430 [0.390, 0.468] | 0.460 | 0.003 | 0.061 | -0.755 [-0.774, -0.736] |
| F2MD (share of flagged msgs) | 0.673 [0.663, 0.683] | 0.678 [0.669, 0.688] | 0.678 [0.669, 0.688] | 0.807 | 0.360 | 0.021 | -0.268 [-0.280, -0.255] |
| F2MD (any msg flagged) | 0.669 [0.660, 0.679] | 0.678 [0.668, 0.687] | 0.677 [0.668, 0.687] | 0.801 | 0.360 | 0.021 | -0.271 [-0.283, -0.258] |
| Length only (−n) | 0.941 [0.935, 0.946] | 0.5 by construction | 0.5 | 0.634 | – | – | – |

#### T5 · DoSRandom (benign test 219,722 vs 199,834 attack windows, 698 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.026 [0.025, 0.028] | 0.447 [0.439, 0.455] | 0.450 [0.442, 0.457] | 0.000 | 0.000 | 0.056 | -0.943 [-0.945, -0.940] |
| Kinematic residual (mean) | 0.026 [0.025, 0.028] | 0.447 [0.439, 0.455] | 0.450 [0.442, 0.457] | 0.000 | 0.000 | 0.053 | -0.943 [-0.945, -0.940] |
| kNN-5 distance (benign train) | 0.938 [0.934, 0.942] | 0.992 [0.992, 0.993] | 0.992 [0.990, 0.993] | 1.000 | 0.645 | 0.051 | -0.031 [-0.036, -0.027] |
| Isolation Forest | 0.242 [0.224, 0.261] | 0.774 [0.755, 0.792] | 0.769 [0.745, 0.789] | 0.995 | 0.011 | 0.061 | -0.727 [-0.745, -0.709] |
| F2MD (share of flagged msgs) | 0.909 [0.906, 0.912] | 0.910 [0.907, 0.913] | 0.910 [0.907, 0.913] | 0.997 | 0.823 | 0.021 | -0.060 [-0.064, -0.056] |
| F2MD (any msg flagged) | 0.901 [0.897, 0.904] | 0.910 [0.907, 0.913] | 0.910 [0.907, 0.913] | 0.986 | 0.823 | 0.021 | -0.068 [-0.073, -0.064] |
| Length only (−n) | 0.969 [0.967, 0.971] | 0.5 by construction | 0.5 | 0.976 | – | – | – |

#### T5 · DoSDisruptive (benign test 219,722 vs 199,826 attack windows, 698 vehicles)

| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |
|---|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.026 [0.025, 0.028] | 0.447 [0.439, 0.455] | 0.450 [0.442, 0.457] | 0.001 | 0.000 | 0.056 | -0.943 [-0.945, -0.940] |
| Kinematic residual (mean) | 0.026 [0.025, 0.028] | 0.447 [0.439, 0.455] | 0.450 [0.442, 0.457] | 0.001 | 0.000 | 0.053 | -0.943 [-0.945, -0.940] |
| kNN-5 distance (benign train) | 0.647 [0.630, 0.664] | 0.820 [0.808, 0.832] | 0.752 [0.734, 0.770] | 1.000 | 0.232 | 0.051 | -0.322 [-0.339, -0.305] |
| Isolation Forest | 0.175 [0.160, 0.192] | 0.555 [0.523, 0.587] | 0.513 [0.473, 0.551] | 0.947 | 0.003 | 0.061 | -0.794 [-0.809, -0.776] |
| F2MD (share of flagged msgs) | 0.760 [0.752, 0.769] | 0.764 [0.755, 0.773] | 0.764 [0.756, 0.773] | 0.982 | 0.531 | 0.021 | -0.209 [-0.218, -0.200] |
| F2MD (any msg flagged) | 0.755 [0.746, 0.764] | 0.764 [0.755, 0.773] | 0.764 [0.755, 0.772] | 0.973 | 0.531 | 0.021 | -0.214 [-0.223, -0.205] |
| Length only (−n) | 0.969 [0.967, 0.971] | 0.5 by construction | 0.5 | 0.976 | – | – | – |

#### T5 · GridSybil ghost vs own-track (72,771 ghost / 18,665 own-track windows, ghost share 0.796; negatives = all benign test)

| Score | Ghost-only raw | Ghost-only length-matched | Ghost-only length × start | Own-track raw | Own-track length-matched | Own-track length × start |
|---|---|---|---|---|---|---|
| Kinematic residual (max) | 0.868 | 0.895 | 0.896 | 0.502 | 0.507 | 0.504 |
| Kinematic residual (mean) | 0.876 | 0.903 | 0.904 | 0.508 | 0.512 | 0.508 |
| kNN-5 distance (benign train) | 0.788 | 0.797 | 0.793 | 0.548 | 0.548 | 0.545 |
| Isolation Forest | 0.475 | 0.472 | 0.468 | 0.514 | 0.522 | 0.517 |
| F2MD (share of flagged msgs) | 0.919 | 0.919 | 0.919 | 0.496 | 0.496 | 0.496 |
| F2MD (any msg flagged) | 0.911 | 0.911 | 0.911 | 0.496 | 0.496 | 0.496 |
| Length only (−n) | 0.517 | – | – | 0.517 | – | – |

F2MD at its own decision rule (window alarm = any message flagged; benign val alarm rate 0.023, benign test FPR 0.021): recall GridSybil 0.674, DataReplay 0.360, DoSRandom 0.823, DoSDisruptive 0.531. (When more than 5% of benign val windows have a flag, the val-p95 threshold of the 0 / 1 score is 1 and the rule score > threshold never alarms: recall 0 / FPR 0 in the table above.)

Windows with no valid residual pair (score = fill 0): benign test 0.053, GridSybil 0.076, DataReplay 0.710, DoSRandom 1.000, DoSDisruptive 1.000.

F2MD message-level flag rate on the messages of these windows: benign test 0.006, GridSybil 0.578, DataReplay 0.352, DoSRandom 0.802, DoSDisruptive 0.499.

## Sanity checks

* Length-only AUROC reproduces the paper at T32 (0.559 / 0.952 / 0.967 / 0.967) and T5 GridSybil (0.517); 78 checks in `results.json` → `checks`, 0 failed.
* Pair-level residual medians at T32 (vs the audit's 0.19 m for k = 1 links and 11–13 m for ghosts): benign test 0.19 m (0.020 > 5 m), own-track 0.21 m (0.017), ghost 12.07 m (0.747).

## Caveats

* The F2MD per-message numbers of `src/runs/baselines/plausibility/summary.json` count every received BSM of each subset (all vehicles); the window numbers here use only the test vehicles' links, so they are not the paper's Table III figures.
* The kinematic residual and F2MD use physics that GridSybil ghosts violate by construction (positions jump while the claimed velocity does not); the residual needs at least two real rows ≤ 1.5 s apart, so DataReplay / DoS windows (mostly 1–3 rows, F11) are largely scored by the fill value.
* kNN and Isolation Forest see zero padding; their scores carry length information even though no length feature is given. The length-matched columns are the comparison that removes it.
* One fixed reference subsample and one forest seed; no seed variation was run.

## Provenance

* git HEAD `a4e21bd6a20846d020d87c8e7a1b80496985a81d` (working tree has uncommitted files; these scripts are new and uncommitted).
* Inputs: src/data/encoder_input/all/T32_benign, src/data/encoder_input/all/T5_benign; caches (gitignored) `src/data/cache/simple_baselines/T<T>/`.
* Reference subsample: 100,000 windows, seed 0; IsolationForest seed 0; bootstrap 1000 reps, seed 20261205.
* Versions: {"numpy": "2.5.3", "sklearn": "1.9.1", "torch": "2.14.1"}; Python 3.14.5.
* Runtime: scoring 104 s (T32) + 132 s (T5); F2MD join 294 s; analysis 142 s.

Run order (repo root): `windows.py` (cache) → `score.py` → `f2md_windows.py` → `analyze.py`.
