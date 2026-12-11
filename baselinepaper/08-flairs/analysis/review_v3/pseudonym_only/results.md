# Pseudonym-only links: GridSybil vs benign test windows (reviewer question)

## Plain-language reading

**Question.** The paper's links are keyed by (receiver, pseudonym, true sender). The true sender is not available to
a receiver, and GridSybil ghosts of different attackers share the sentinel pseudonym 1. What happens if links are
keyed only by what a receiver sees, (receiver, pseudonym)?

**Answer: no material change with the paper's test set, and every detector scores higher when the receiver's full
merge is kept.** Side analysis of existing models (no training,
no split change, RULE 1); one-class ConvAE four seeds, TimesNet one seed.

* Only GridSybil windows change. Benign vehicles never share a pseudonym, so all 60,142 (T = 32) / 219,722 (T = 5)
  benign test windows are byte-identical to the paper's (asserted). No window mixes benign and attacker messages. The
  attacker's own track (its genuine k = 1 pseudonym) is never shared either, so the own-track windows and their
  scores are unchanged (all detectors stay near chance on them, as in the paper).
* With the test-set filter applied before merging (`pseudo`: only messages of test vehicles, as the paper's test
  set), only 5.5% (T = 32) / 3.3% (T = 5) of GridSybil windows mix senders. Detector AUROCs move by at most 0.007 on all
  windows (0.013 on ghost windows), in both directions: T = 32 length-matched ConvAE 0.740 → 0.739 (Δ −0.002
  [−0.003, +0.001]), TimesNet kNN-5 0.875 → 0.873 (−0.002 [−0.003, −0.001]), residual 0.821 → 0.823 (+0.003
  [+0.001, +0.004]), F2MD 0.845 → 0.840 (−0.005 [−0.006, −0.003]); T = 5 changes are ≤ 0.005. Small but some CIs
  exclude 0; no conclusion of the paper depends on them.
* A real receiver would also merge in ghosts of attackers that our split puts in train / val (most of what pseudonym
  1 carries: 607,791 such messages share a pseudonym with a test attacker at the same receiver). With that merge
  (`pseudo_all`, then windows without a test-vehicle message dropped), 31% (T = 32) / 32% (T = 5) of GridSybil
  windows mix senders, and every detector scores *higher*: T = 32 length-matched ConvAE 0.740 → 0.788, TimesNet 0.875
  → 0.896, random-init TimesNet 0.836 → 0.863, residual 0.821 → 0.862, F2MD 0.845 → 0.868. Merged ghost streams
  interleave fabricated tracks of several attackers, which is even less consistent than one ghost track. Window length
  flips direction there (raw 0.437: merged ghost windows are longer than benign), so its raw AUROC is not
  comparable; length-matched numbers are.
* So the true-sender key in the paper is conservative for GridSybil ghost windows, not a source of inflated scores.
  The privileged information in the paper's test sets is in the labels and the test-vehicle filter, not in the
  grouping. Caveats: the `pseudo_all` windows contain messages of train / val attackers (harmless for these benign- or
  label-free-trained detectors, but the windows are no longer test-vehicle only); labels are still per sender vehicle
  (a window is attack if any message is from a GridSybil attacker); TimesNet is one seed; the TimesNet bank was
  re-embedded on MPS (stored run: CUDA), per-window kNN-5 differences ≤ 1.2e-3, window AUROC equal to 1e-6. Bootstrap clusters = connected components of test
  vehicles sharing a window in any mode (560 clusters, largest 31 vehicles), so CIs are close to, not identical with,
  the paper's per-vehicle CIs.

## Pipeline check (reproduction of the paper's true-sender numbers)

The builder's `true` mode (links keyed by receiver, pseudonym and true sender) re-creates the stored `all/T32_benign` and `all/T5_benign` `test` + `test_gridsybil` windows exactly: same window ids, x equal in float64, same masks (asserted in `build.py`, `build_summary.json` → `check_true_vs_stored`). Scoring those windows with this folder's code reproduces the stored scores and AUROCs: 116 comparisons, 0 outside ±0.001, max |Δ| = 1.73e-05.

| T | Check | Ours | Reference | |Δ| |
|---|---|---|---|---|
| 32 | ConvAE seed0 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 32 | ConvAE seed0 raw AUROC vs oneclass_rescore scores | 0.735961 | 0.735961 | 0.0e+00 |
| 32 | ConvAE seed0 all raw (controls_v2) | 0.735961 | 0.735961 | 0.0e+00 |
| 32 | ConvAE seed0 all LM (controls_v2) | 0.741213 | 0.741213 | 0.0e+00 |
| 32 | ConvAE seed0 ghost raw (controls_v2) | 0.78059 | 0.78059 | 0.0e+00 |
| 32 | ConvAE seed0 ghost LM (controls_v2) | 0.787129 | 0.787129 | 0.0e+00 |
| 32 | ConvAE seed0 own_track raw (controls_v2) | 0.559125 | 0.559125 | 0.0e+00 |
| 32 | ConvAE seed0 own_track LM (controls_v2) | 0.559276 | 0.559276 | 0.0e+00 |
| 32 | ConvAE seed1 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 32 | ConvAE seed1 raw AUROC vs oneclass_rescore scores | 0.73219 | 0.73219 | 0.0e+00 |
| 32 | ConvAE seed1 all raw (controls_v2) | 0.73219 | 0.73219 | 0.0e+00 |
| 32 | ConvAE seed1 all LM (controls_v2) | 0.742518 | 0.742518 | 0.0e+00 |
| 32 | ConvAE seed1 ghost raw (controls_v2) | 0.776779 | 0.776779 | 0.0e+00 |
| 32 | ConvAE seed1 ghost LM (controls_v2) | 0.788866 | 0.788866 | 0.0e+00 |
| 32 | ConvAE seed1 own_track raw (controls_v2) | 0.555511 | 0.555511 | 0.0e+00 |
| 32 | ConvAE seed1 own_track LM (controls_v2) | 0.558874 | 0.558874 | 0.0e+00 |
| 32 | ConvAE seed2 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 32 | ConvAE seed2 raw AUROC vs oneclass_rescore scores | 0.73586 | 0.73586 | 0.0e+00 |
| 32 | ConvAE seed2 all raw (controls_v2) | 0.73586 | 0.73586 | 0.0e+00 |
| 32 | ConvAE seed2 all LM (controls_v2) | 0.741393 | 0.741393 | 0.0e+00 |
| 32 | ConvAE seed2 ghost raw (controls_v2) | 0.781546 | 0.781546 | 0.0e+00 |
| 32 | ConvAE seed2 ghost LM (controls_v2) | 0.788445 | 0.788445 | 0.0e+00 |
| 32 | ConvAE seed2 own_track raw (controls_v2) | 0.554835 | 0.554835 | 0.0e+00 |
| 32 | ConvAE seed2 own_track LM (controls_v2) | 0.554954 | 0.554954 | 0.0e+00 |
| 32 | ConvAE seed3 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 32 | ConvAE seed3 raw AUROC vs oneclass_rescore scores | 0.730048 | 0.730048 | 0.0e+00 |
| 32 | ConvAE seed3 all raw (controls_v2) | 0.730048 | 0.730048 | 0.0e+00 |
| 32 | ConvAE seed3 all LM (controls_v2) | 0.735516 | 0.735516 | 0.0e+00 |
| 32 | ConvAE seed3 ghost raw (controls_v2) | 0.774107 | 0.774107 | 0.0e+00 |
| 32 | ConvAE seed3 ghost LM (controls_v2) | 0.780667 | 0.780667 | 0.0e+00 |
| 32 | ConvAE seed3 own_track raw (controls_v2) | 0.555466 | 0.555466 | 0.0e+00 |
| 32 | ConvAE seed3 own_track LM (controls_v2) | 0.556611 | 0.556611 | 0.0e+00 |
| 32 | timesnet_knn5 per-window kNN-5, 99th pct |diff| (stored evaluation on CUDA vs ours on MPS, float32) | 1.73316e-05 | 0 | 1.7e-05 |
| 32 | timesnet_knn5 per-window kNN-5, max |diff| (informative, float32 MPS vs CUDA) | 0.00117662 | 0 | 1.2e-03 |
| 32 | timesnet_knn5 raw AUROC vs stored scores | 0.886064 | 0.886064 | 1.0e-07 |
| 32 | timesnet_knn5 all raw (controls_v2) | 0.886064 | 0.886064 | 1.0e-07 |
| 32 | timesnet_knn5 all LM (controls_v2) | 0.874745 | 0.874745 | 1.0e-07 |
| 32 | timesnet_knn5 ghost raw (controls_v2) | 0.965618 | 0.965618 | 4.9e-08 |
| 32 | timesnet_knn5 ghost LM (controls_v2) | 0.953732 | 0.953732 | 1.1e-07 |
| 32 | timesnet_knn5 own_track raw (controls_v2) | 0.570844 | 0.570844 | 6.9e-07 |
| 32 | timesnet_knn5 own_track LM (controls_v2) | 0.561769 | 0.561769 | 7.6e-08 |
| 32 | timesnet_ri_knn5 per-window kNN-5, 99th pct |diff| (stored evaluation on CUDA vs ours on MPS, float32) | 1.14107e-06 | 0 | 1.1e-06 |
| 32 | timesnet_ri_knn5 per-window kNN-5, max |diff| (informative, float32 MPS vs CUDA) | 0.000356185 | 0 | 3.6e-04 |
| 32 | timesnet_ri_knn5 raw AUROC vs stored scores | 0.838935 | 0.838935 | 8.3e-08 |
| 32 | timesnet_ri_knn5 all raw (controls_v2) | 0.838935 | 0.838935 | 8.3e-08 |
| 32 | timesnet_ri_knn5 all LM (controls_v2) | 0.83565 | 0.83565 | 2.0e-07 |
| 32 | timesnet_ri_knn5 ghost raw (controls_v2) | 0.904762 | 0.904762 | 6.2e-08 |
| 32 | timesnet_ri_knn5 ghost LM (controls_v2) | 0.903866 | 0.903866 | 3.9e-07 |
| 32 | timesnet_ri_knn5 own_track raw (controls_v2) | 0.578104 | 0.578104 | 1.7e-07 |
| 32 | timesnet_ri_knn5 own_track LM (controls_v2) | 0.565354 | 0.565353 | 5.7e-07 |
| 32 | residual_max per-window, max |diff| (simple_baselines) | 0 | 0 | 0.0e+00 |
| 32 | residual_mean per-window, max |diff| (simple_baselines) | 0 | 0 | 0.0e+00 |
| 32 | f2md_frac per-window, max |diff| (simple_baselines f2md.npz) | 0 | 0 | 0.0e+00 |
| 32 | F2MD join: windows of the true mode found in simple_baselines f2md.npz | 88229 | 88229 | 0.0e+00 |
| 32 | residual_max raw (simple_baselines) | 0.768594 | 0.768594 | 1.1e-16 |
| 32 | residual_max LM (simple_baselines) | 0.810834 | 0.810834 | 0.0e+00 |
| 32 | residual_max ghost raw (simple_baselines) | 0.843656 | 0.843656 | 0.0e+00 |
| 32 | residual_mean raw (simple_baselines) | 0.790207 | 0.790207 | 1.1e-16 |
| 32 | residual_mean LM (simple_baselines) | 0.820662 | 0.820662 | 0.0e+00 |
| 32 | residual_mean ghost raw (simple_baselines) | 0.862546 | 0.862546 | 0.0e+00 |
| 32 | f2md_frac raw (simple_baselines) | 0.842347 | 0.842347 | 1.1e-16 |
| 32 | f2md_frac LM (simple_baselines) | 0.845017 | 0.845017 | 0.0e+00 |
| 32 | f2md_frac ghost raw (simple_baselines) | 0.930989 | 0.930989 | 0.0e+00 |
| 32 | f2md_max raw (simple_baselines) | 0.823266 | 0.823266 | 1.1e-16 |
| 32 | f2md_max LM (simple_baselines) | 0.826959 | 0.826959 | 0.0e+00 |
| 32 | f2md_max ghost raw (simple_baselines) | 0.907049 | 0.907049 | 1.1e-16 |
| 32 | length raw (simple_baselines) | 0.558636 | 0.558636 | 0.0e+00 |
| 5 | ConvAE seed0 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 5 | ConvAE seed0 raw AUROC vs oneclass_rescore scores | 0.780463 | 0.780463 | 0.0e+00 |
| 5 | ConvAE seed0 all raw (controls_v2) | 0.780463 | 0.780463 | 0.0e+00 |
| 5 | ConvAE seed0 all LM (controls_v2) | 0.775761 | 0.775761 | 0.0e+00 |
| 5 | ConvAE seed0 ghost raw (controls_v2) | 0.840029 | 0.840029 | 0.0e+00 |
| 5 | ConvAE seed0 ghost LM (controls_v2) | 0.835271 | 0.835271 | 0.0e+00 |
| 5 | ConvAE seed0 own_track raw (controls_v2) | 0.548228 | 0.548228 | 0.0e+00 |
| 5 | ConvAE seed0 own_track LM (controls_v2) | 0.543741 | 0.543741 | 0.0e+00 |
| 5 | ConvAE seed1 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 5 | ConvAE seed1 raw AUROC vs oneclass_rescore scores | 0.780914 | 0.780914 | 0.0e+00 |
| 5 | ConvAE seed1 all raw (controls_v2) | 0.780914 | 0.780914 | 0.0e+00 |
| 5 | ConvAE seed1 all LM (controls_v2) | 0.774828 | 0.774828 | 0.0e+00 |
| 5 | ConvAE seed1 ghost raw (controls_v2) | 0.839996 | 0.839996 | 0.0e+00 |
| 5 | ConvAE seed1 ghost LM (controls_v2) | 0.833519 | 0.833519 | 0.0e+00 |
| 5 | ConvAE seed1 own_track raw (controls_v2) | 0.550567 | 0.550567 | 0.0e+00 |
| 5 | ConvAE seed1 own_track LM (controls_v2) | 0.546 | 0.546 | 0.0e+00 |
| 5 | ConvAE seed2 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 5 | ConvAE seed2 raw AUROC vs oneclass_rescore scores | 0.781411 | 0.781411 | 0.0e+00 |
| 5 | ConvAE seed2 all raw (controls_v2) | 0.781411 | 0.781411 | 0.0e+00 |
| 5 | ConvAE seed2 all LM (controls_v2) | 0.775501 | 0.775501 | 0.0e+00 |
| 5 | ConvAE seed2 ghost raw (controls_v2) | 0.841282 | 0.841282 | 0.0e+00 |
| 5 | ConvAE seed2 ghost LM (controls_v2) | 0.835064 | 0.835064 | 0.0e+00 |
| 5 | ConvAE seed2 own_track raw (controls_v2) | 0.547989 | 0.547989 | 0.0e+00 |
| 5 | ConvAE seed2 own_track LM (controls_v2) | 0.543276 | 0.543276 | 0.0e+00 |
| 5 | ConvAE seed3 per-window recon, max |diff| (oneclass_rescore) | 0 | 0 | 0.0e+00 |
| 5 | ConvAE seed3 raw AUROC vs oneclass_rescore scores | 0.783669 | 0.783669 | 0.0e+00 |
| 5 | ConvAE seed3 all raw (controls_v2) | 0.783669 | 0.783669 | 0.0e+00 |
| 5 | ConvAE seed3 all LM (controls_v2) | 0.778842 | 0.778842 | 0.0e+00 |
| 5 | ConvAE seed3 ghost raw (controls_v2) | 0.843938 | 0.843938 | 0.0e+00 |
| 5 | ConvAE seed3 ghost LM (controls_v2) | 0.83909 | 0.83909 | 0.0e+00 |
| 5 | ConvAE seed3 own_track raw (controls_v2) | 0.548694 | 0.548694 | 0.0e+00 |
| 5 | ConvAE seed3 own_track LM (controls_v2) | 0.543948 | 0.543948 | 0.0e+00 |
| 5 | residual_max per-window, max |diff| (simple_baselines) | 0 | 0 | 0.0e+00 |
| 5 | residual_mean per-window, max |diff| (simple_baselines) | 0 | 0 | 0.0e+00 |
| 5 | f2md_frac per-window, max |diff| (simple_baselines f2md.npz) | 0 | 0 | 0.0e+00 |
| 5 | F2MD join: windows of the true mode found in simple_baselines f2md.npz | 311158 | 311158 | 0.0e+00 |
| 5 | residual_max raw (simple_baselines) | 0.79364 | 0.79364 | 1.1e-16 |
| 5 | residual_max LM (simple_baselines) | 0.816191 | 0.816191 | 0.0e+00 |
| 5 | residual_max ghost raw (simple_baselines) | 0.868367 | 0.868367 | 0.0e+00 |
| 5 | residual_mean raw (simple_baselines) | 0.800786 | 0.800786 | 0.0e+00 |
| 5 | residual_mean LM (simple_baselines) | 0.82296 | 0.82296 | 0.0e+00 |
| 5 | residual_mean ghost raw (simple_baselines) | 0.875818 | 0.875818 | 1.1e-16 |
| 5 | f2md_frac raw (simple_baselines) | 0.832366 | 0.832366 | 1.1e-16 |
| 5 | f2md_frac LM (simple_baselines) | 0.832614 | 0.832614 | 0.0e+00 |
| 5 | f2md_frac ghost raw (simple_baselines) | 0.918701 | 0.918701 | 0.0e+00 |
| 5 | f2md_max raw (simple_baselines) | 0.82615 | 0.82615 | 0.0e+00 |
| 5 | f2md_max LM (simple_baselines) | 0.82646 | 0.82646 | 0.0e+00 |
| 5 | f2md_max ghost raw (simple_baselines) | 0.910889 | 0.910889 | 1.1e-16 |
| 5 | length raw (simple_baselines) | 0.516797 | 0.516797 | 0.0e+00 |

## Window counts

| T | Mode | benign | GridSybil (ghost / own-track) | GridSybil windows with > 1 sender | benign windows with > 1 sender | bootstrap clusters |
|---|---|---|---|---|---|---|
| 32 | true-sender links (paper) | 60,142 | 28,087 (22,427 / 5,660) | 0 (0.0%) | 0 | 560 |
| 32 | pseudonym-only, test senders | 60,142 | 26,930 (21,270 / 5,660) | 1,476 (5.5%) | 0 | 560 |
| 32 | pseudonym-only, all attackers merged | 60,142 | 32,189 (26,529 / 5,660) | 10,000 (31.1%) | 0 | 560 |
| 5 | true-sender links (paper) | 219,722 | 91,436 (72,771 / 18,665) | 0 (0.0%) | 0 | 560 |
| 5 | pseudonym-only, test senders | 219,722 | 90,685 (72,020 / 18,665) | 2,997 (3.3%) | 0 | 560 |
| 5 | pseudonym-only, all attackers merged | 219,722 | 109,912 (91,247 / 18,665) | 35,204 (32.0%) | 0 | 560 |

Link facts (`build_summary.json`): in the prepared receiver files, 5,331 (receiver, pseudonym) pairs are heard from more than one sender, all in the two GridSybil folders, all between GridSybil attackers (12 also with an unlabelled GridSybil_0709 sender, dropped as in the paper); no benign sender ever shares a pseudonym. With the test-sender filter applied before merging, 1,085 links merge (58,216 messages); without it (`pseudo_all`), 2,895 links merge (708,341 messages), because 607,791 messages of train / val attackers share a pseudonym (mostly the sentinel 1) with a test attacker at the same receiver.

Benign windows are byte-identical in every mode (60,142 at T = 32, 219,722 at T = 5; asserted). Mixed-label windows (benign + attacker messages): 0 in every mode.

## T = 32: AUROC, true-sender vs pseudonym-only

Raw and length-matched (Eq. 1) window AUROC, GridSybil vs all benign test windows; 95% CI = vehicle-cluster bootstrap (ConvAE: of the seed mean). Δ = mode − true-sender, paired bootstrap.

| Score | Mode | Raw [CI] | Length-matched [CI] | Δ raw [CI] | Δ LM [CI] |
|---|---|---|---|---|---|
| One-class ConvAE recon (seeds 0-3) | true-sender links (paper) | 0.734 ± 0.003 [0.706, 0.756] | 0.740 ± 0.003 [0.713, 0.763] |  |  |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, test senders | 0.734 ± 0.003 [0.707, 0.755] | 0.739 ± 0.003 [0.712, 0.761] | +0.000 [-0.002, +0.002] | -0.002 [-0.003, +0.001] |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, all attackers merged | 0.785 ± 0.002 [0.758, 0.806] | 0.788 ± 0.002 [0.762, 0.809] | +0.052 [+0.039, +0.060] | +0.048 [+0.035, +0.056] |
| TimesNet pretrained kNN-5 (seed 0) | true-sender links (paper) | 0.886 [0.872, 0.899] | 0.875 [0.861, 0.888] |  |  |
| TimesNet pretrained kNN-5 (seed 0) | pseudonym-only, test senders | 0.883 [0.870, 0.896] | 0.873 [0.859, 0.886] | -0.003 [-0.003, -0.001] | -0.002 [-0.003, -0.001] |
| TimesNet pretrained kNN-5 (seed 0) | pseudonym-only, all attackers merged | 0.904 [0.891, 0.915] | 0.896 [0.883, 0.907] | +0.018 [+0.013, +0.022] | +0.021 [+0.015, +0.026] |
| TimesNet random-init kNN-5 (seed 0) | true-sender links (paper) | 0.839 [0.820, 0.858] | 0.836 [0.819, 0.852] |  |  |
| TimesNet random-init kNN-5 (seed 0) | pseudonym-only, test senders | 0.834 [0.815, 0.854] | 0.832 [0.815, 0.849] | -0.005 [-0.006, -0.003] | -0.003 [-0.004, -0.002] |
| TimesNet random-init kNN-5 (seed 0) | pseudonym-only, all attackers merged | 0.863 [0.843, 0.879] | 0.863 [0.846, 0.877] | +0.024 [+0.017, +0.029] | +0.027 [+0.020, +0.032] |
| Kinematic residual (mean) | true-sender links (paper) | 0.790 [0.775, 0.805] | 0.821 [0.806, 0.834] |  |  |
| Kinematic residual (mean) | pseudonym-only, test senders | 0.797 [0.782, 0.810] | 0.823 [0.810, 0.836] | +0.007 [+0.003, +0.009] | +0.003 [+0.001, +0.004] |
| Kinematic residual (mean) | pseudonym-only, all attackers merged | 0.844 [0.828, 0.853] | 0.862 [0.849, 0.871] | +0.053 [+0.041, +0.061] | +0.041 [+0.031, +0.048] |
| Kinematic residual (max) | true-sender links (paper) | 0.769 [0.751, 0.785] | 0.811 [0.794, 0.825] |  |  |
| Kinematic residual (max) | pseudonym-only, test senders | 0.776 [0.759, 0.790] | 0.813 [0.798, 0.827] | +0.007 [+0.003, +0.009] | +0.003 [+0.001, +0.003] |
| Kinematic residual (max) | pseudonym-only, all attackers merged | 0.827 [0.809, 0.837] | 0.854 [0.839, 0.865] | +0.058 [+0.045, +0.066] | +0.043 [+0.033, +0.050] |
| F2MD (share of flagged msgs) | true-sender links (paper) | 0.842 [0.832, 0.851] | 0.845 [0.835, 0.853] |  |  |
| F2MD (share of flagged msgs) | pseudonym-only, test senders | 0.838 [0.828, 0.846] | 0.840 [0.831, 0.849] | -0.005 [-0.006, -0.003] | -0.005 [-0.006, -0.003] |
| F2MD (share of flagged msgs) | pseudonym-only, all attackers merged | 0.866 [0.855, 0.875] | 0.868 [0.857, 0.877] | +0.024 [+0.018, +0.029] | +0.023 [+0.018, +0.028] |
| F2MD (any msg flagged) | true-sender links (paper) | 0.823 [0.813, 0.832] | 0.827 [0.817, 0.835] |  |  |
| F2MD (any msg flagged) | pseudonym-only, test senders | 0.819 [0.809, 0.828] | 0.822 [0.812, 0.830] | -0.004 [-0.005, -0.003] | -0.005 [-0.007, -0.003] |
| F2MD (any msg flagged) | pseudonym-only, all attackers merged | 0.846 [0.834, 0.854] | 0.841 [0.830, 0.849] | +0.022 [+0.017, +0.027] | +0.014 [+0.010, +0.018] |
| Length only (-n) | true-sender links (paper) | 0.559 [0.545, 0.571] | 0.5 by construction |  |  |
| Length only (-n) | pseudonym-only, test senders | 0.542 [0.529, 0.554] | 0.5 by construction | -0.017 [-0.020, -0.011] | +0.000 [+0.000, +0.000] |
| Length only (-n) | pseudonym-only, all attackers merged | 0.437 [0.423, 0.459] | 0.5 by construction | -0.122 [-0.137, -0.098] | +0.000 [+0.000, +0.000] |

### T = 32: ghost vs own-track positives (negatives = all benign test windows)

| Score | Mode | ghost raw [CI] | ghost LM | own-track raw [CI] | own-track LM | Δ ghost raw [CI] |
|---|---|---|---|---|---|---|
| One-class ConvAE recon (seeds 0-3) | true-sender links (paper) | 0.778 ± 0.003 [0.752, 0.799] | 0.786 ± 0.004 | 0.556 ± 0.002 [0.528, 0.586] | 0.557 ± 0.002 |  |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, test senders | 0.781 ± 0.003 [0.753, 0.800] | 0.787 ± 0.004 | 0.556 ± 0.002 [0.528, 0.586] | 0.557 ± 0.002 | +0.003 [-0.000, +0.005] |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, all attackers merged | 0.834 ± 0.002 [0.807, 0.851] | 0.838 ± 0.003 | 0.556 ± 0.002 [0.528, 0.586] | 0.557 ± 0.002 | +0.056 [+0.042, +0.065] |
| TimesNet pretrained kNN-5 (seed 0) | true-sender links (paper) | 0.966 [0.958, 0.972] | 0.954 | 0.571 [0.544, 0.598] | 0.562 |  |
| TimesNet pretrained kNN-5 (seed 0) | pseudonym-only, test senders | 0.967 [0.959, 0.973] | 0.956 | 0.571 [0.544, 0.598] | 0.562 | +0.001 [+0.000, +0.002] |
| TimesNet pretrained kNN-5 (seed 0) | pseudonym-only, all attackers merged | 0.975 [0.969, 0.980] | 0.968 | 0.571 [0.544, 0.598] | 0.562 | +0.010 [+0.007, +0.012] |
| TimesNet random-init kNN-5 (seed 0) | true-sender links (paper) | 0.905 [0.886, 0.920] | 0.904 | 0.578 [0.556, 0.604] | 0.565 |  |
| TimesNet random-init kNN-5 (seed 0) | pseudonym-only, test senders | 0.902 [0.884, 0.918] | 0.903 | 0.578 [0.556, 0.604] | 0.565 | -0.002 [-0.004, -0.001] |
| TimesNet random-init kNN-5 (seed 0) | pseudonym-only, all attackers merged | 0.924 [0.906, 0.936] | 0.927 | 0.578 [0.556, 0.604] | 0.565 | +0.019 [+0.013, +0.023] |
| Kinematic residual (mean) | true-sender links (paper) | 0.863 [0.849, 0.875] | 0.901 | 0.504 [0.485, 0.527] | 0.503 |  |
| Kinematic residual (mean) | pseudonym-only, test senders | 0.875 [0.860, 0.887] | 0.909 | 0.504 [0.485, 0.527] | 0.503 | +0.013 [+0.006, +0.016] |
| Kinematic residual (mean) | pseudonym-only, all attackers merged | 0.916 [0.901, 0.923] | 0.939 | 0.504 [0.485, 0.527] | 0.503 | +0.053 [+0.042, +0.061] |
| Kinematic residual (max) | true-sender links (paper) | 0.844 [0.829, 0.856] | 0.892 | 0.471 [0.450, 0.499] | 0.490 |  |
| Kinematic residual (max) | pseudonym-only, test senders | 0.857 [0.840, 0.870] | 0.899 | 0.471 [0.450, 0.499] | 0.490 | +0.013 [+0.007, +0.016] |
| Kinematic residual (max) | pseudonym-only, all attackers merged | 0.902 [0.886, 0.911] | 0.932 | 0.471 [0.450, 0.499] | 0.490 | +0.059 [+0.047, +0.067] |
| F2MD (share of flagged msgs) | true-sender links (paper) | 0.931 [0.921, 0.938] | 0.933 | 0.491 [0.484, 0.500] | 0.495 |  |
| F2MD (share of flagged msgs) | pseudonym-only, test senders | 0.930 [0.920, 0.937] | 0.933 | 0.491 [0.484, 0.500] | 0.495 | -0.001 [-0.002, -0.000] |
| F2MD (share of flagged msgs) | pseudonym-only, all attackers merged | 0.946 [0.936, 0.952] | 0.948 | 0.491 [0.484, 0.500] | 0.495 | +0.015 [+0.012, +0.018] |
| F2MD (any msg flagged) | true-sender links (paper) | 0.907 [0.897, 0.915] | 0.911 | 0.491 [0.484, 0.501] | 0.495 |  |
| F2MD (any msg flagged) | pseudonym-only, test senders | 0.906 [0.896, 0.914] | 0.909 | 0.491 [0.484, 0.501] | 0.495 | -0.001 [-0.001, -0.000] |
| F2MD (any msg flagged) | pseudonym-only, all attackers merged | 0.921 [0.912, 0.928] | 0.915 | 0.491 [0.484, 0.501] | 0.495 | +0.014 [+0.011, +0.017] |
| Length only (-n) | true-sender links (paper) | 0.561 [0.547, 0.572] | 0.500 | 0.551 [0.529, 0.577] | 0.500 |  |
| Length only (-n) | pseudonym-only, test senders | 0.539 [0.528, 0.551] | 0.500 | 0.551 [0.529, 0.577] | 0.500 | -0.021 [-0.025, -0.014] |
| Length only (-n) | pseudonym-only, all attackers merged | 0.412 [0.396, 0.440] | 0.500 | 0.551 [0.529, 0.577] | 0.500 | -0.148 [-0.164, -0.121] |

## T = 5: AUROC, true-sender vs pseudonym-only

Raw and length-matched (Eq. 1) window AUROC, GridSybil vs all benign test windows; 95% CI = vehicle-cluster bootstrap (ConvAE: of the seed mean). Δ = mode − true-sender, paired bootstrap.

| Score | Mode | Raw [CI] | Length-matched [CI] | Δ raw [CI] | Δ LM [CI] |
|---|---|---|---|---|---|
| One-class ConvAE recon (seeds 0-3) | true-sender links (paper) | 0.782 ± 0.001 [0.747, 0.814] | 0.776 ± 0.002 [0.741, 0.809] |  |  |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, test senders | 0.782 ± 0.001 [0.746, 0.814] | 0.776 ± 0.002 [0.741, 0.809] | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.001] |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, all attackers merged | 0.822 ± 0.001 [0.786, 0.852] | 0.818 ± 0.001 [0.782, 0.847] | +0.041 [+0.028, +0.047] | +0.042 [+0.029, +0.049] |
| Kinematic residual (mean) | true-sender links (paper) | 0.801 [0.784, 0.818] | 0.823 [0.806, 0.840] |  |  |
| Kinematic residual (mean) | pseudonym-only, test senders | 0.806 [0.789, 0.822] | 0.826 [0.808, 0.843] | +0.005 [+0.003, +0.006] | +0.003 [+0.001, +0.003] |
| Kinematic residual (mean) | pseudonym-only, all attackers merged | 0.848 [0.830, 0.864] | 0.862 [0.844, 0.879] | +0.047 [+0.035, +0.053] | +0.039 [+0.028, +0.045] |
| Kinematic residual (max) | true-sender links (paper) | 0.794 [0.776, 0.811] | 0.816 [0.798, 0.835] |  |  |
| Kinematic residual (max) | pseudonym-only, test senders | 0.798 [0.781, 0.815] | 0.819 [0.800, 0.837] | +0.005 [+0.003, +0.006] | +0.003 [+0.001, +0.003] |
| Kinematic residual (max) | pseudonym-only, all attackers merged | 0.842 [0.822, 0.859] | 0.856 [0.837, 0.874] | +0.048 [+0.036, +0.055] | +0.040 [+0.029, +0.046] |
| F2MD (share of flagged msgs) | true-sender links (paper) | 0.832 [0.816, 0.849] | 0.833 [0.816, 0.849] |  |  |
| F2MD (share of flagged msgs) | pseudonym-only, test senders | 0.832 [0.815, 0.848] | 0.832 [0.815, 0.848] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] |
| F2MD (share of flagged msgs) | pseudonym-only, all attackers merged | 0.862 [0.842, 0.879] | 0.862 [0.842, 0.879] | +0.029 [+0.022, +0.034] | +0.029 [+0.022, +0.034] |
| F2MD (any msg flagged) | true-sender links (paper) | 0.826 [0.810, 0.842] | 0.826 [0.810, 0.842] |  |  |
| F2MD (any msg flagged) | pseudonym-only, test senders | 0.825 [0.809, 0.841] | 0.826 [0.810, 0.841] | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.001] |
| F2MD (any msg flagged) | pseudonym-only, all attackers merged | 0.855 [0.835, 0.871] | 0.854 [0.835, 0.871] | +0.028 [+0.021, +0.033] | +0.028 [+0.021, +0.033] |
| Length only (-n) | true-sender links (paper) | 0.517 [0.511, 0.521] | 0.5 by construction |  |  |
| Length only (-n) | pseudonym-only, test senders | 0.510 [0.506, 0.514] | 0.5 by construction | -0.007 [-0.008, -0.005] | +0.000 [+0.000, +0.000] |
| Length only (-n) | pseudonym-only, all attackers merged | 0.484 [0.479, 0.490] | 0.5 by construction | -0.033 [-0.037, -0.026] | +0.000 [+0.000, +0.000] |

### T = 5: ghost vs own-track positives (negatives = all benign test windows)

| Score | Mode | ghost raw [CI] | ghost LM | own-track raw [CI] | own-track LM | Δ ghost raw [CI] |
|---|---|---|---|---|---|---|
| One-class ConvAE recon (seeds 0-3) | true-sender links (paper) | 0.841 ± 0.002 [0.804, 0.871] | 0.836 ± 0.002 | 0.549 ± 0.001 [0.519, 0.579] | 0.544 ± 0.001 |  |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, test senders | 0.842 ± 0.002 [0.805, 0.871] | 0.837 ± 0.002 | 0.549 ± 0.001 [0.519, 0.579] | 0.544 ± 0.001 | +0.001 [-0.000, +0.001] |
| One-class ConvAE recon (seeds 0-3) | pseudonym-only, all attackers merged | 0.878 ± 0.001 [0.843, 0.903] | 0.874 ± 0.002 | 0.549 ± 0.001 [0.519, 0.579] | 0.544 ± 0.001 | +0.037 [+0.026, +0.044] |
| Kinematic residual (mean) | true-sender links (paper) | 0.876 [0.863, 0.888] | 0.903 | 0.508 [0.497, 0.523] | 0.512 |  |
| Kinematic residual (mean) | pseudonym-only, test senders | 0.883 [0.869, 0.895] | 0.907 | 0.508 [0.497, 0.523] | 0.512 | +0.007 [+0.004, +0.008] |
| Kinematic residual (mean) | pseudonym-only, all attackers merged | 0.917 [0.902, 0.927] | 0.934 | 0.508 [0.497, 0.523] | 0.512 | +0.041 [+0.031, +0.046] |
| Kinematic residual (max) | true-sender links (paper) | 0.868 [0.855, 0.881] | 0.895 | 0.502 [0.490, 0.518] | 0.507 |  |
| Kinematic residual (max) | pseudonym-only, test senders | 0.875 [0.861, 0.888] | 0.899 | 0.502 [0.490, 0.518] | 0.507 | +0.007 [+0.005, +0.008] |
| Kinematic residual (max) | pseudonym-only, all attackers merged | 0.911 [0.895, 0.922] | 0.928 | 0.502 [0.490, 0.518] | 0.507 | +0.043 [+0.033, +0.048] |
| F2MD (share of flagged msgs) | true-sender links (paper) | 0.919 [0.902, 0.931] | 0.919 | 0.496 [0.493, 0.499] | 0.496 |  |
| F2MD (share of flagged msgs) | pseudonym-only, test senders | 0.919 [0.902, 0.931] | 0.919 | 0.496 [0.493, 0.499] | 0.496 | +0.000 [-0.000, +0.000] |
| F2MD (share of flagged msgs) | pseudonym-only, all attackers merged | 0.936 [0.919, 0.948] | 0.937 | 0.496 [0.493, 0.499] | 0.496 | +0.018 [+0.013, +0.021] |
| F2MD (any msg flagged) | true-sender links (paper) | 0.911 [0.894, 0.923] | 0.911 | 0.496 [0.493, 0.499] | 0.496 |  |
| F2MD (any msg flagged) | pseudonym-only, test senders | 0.911 [0.894, 0.923] | 0.911 | 0.496 [0.493, 0.499] | 0.496 | +0.000 [-0.000, +0.000] |
| F2MD (any msg flagged) | pseudonym-only, all attackers merged | 0.928 [0.910, 0.939] | 0.928 | 0.496 [0.493, 0.499] | 0.496 | +0.017 [+0.013, +0.020] |
| Length only (-n) | true-sender links (paper) | 0.517 [0.511, 0.522] | 0.500 | 0.517 [0.508, 0.526] | 0.500 |  |
| Length only (-n) | pseudonym-only, test senders | 0.508 [0.504, 0.513] | 0.500 | 0.517 [0.508, 0.526] | 0.500 | -0.008 [-0.010, -0.006] |
| Length only (-n) | pseudonym-only, all attackers merged | 0.478 [0.472, 0.484] | 0.500 | 0.517 [0.508, 0.526] | 0.500 | -0.039 [-0.043, -0.032] |

## Method

* `build.py`: reads `src/data/prepared_data/` (read only) and the stored `all/T<T>_benign/metadata.json` (normalisation and vehicle split; nothing refitted). Same crop (stride T, last window short), padding, prefix mask, 4-decimal rounding as `src/pipeline/all/encoder_input_T32_benign.ipynb`. Pseudonym links: messages sorted by receive time (ties: sender id, position in the old link); log-Δτ kept where a message's predecessor is unchanged, recomputed as log(max(Δ rcv_time, 1e-3)) (rounded to 4 decimals like the prepared files) where it changed, missing (0 after normalisation) for the first message of the merged link. Messages kept: true sender is a test vehicle of `all/T32_benign` and benign (code 0, never an attacker in its folder) or GridSybil (code 16). This evaluation-hygiene filter uses the true sender, which a receiver does not have. In `pseudo` it is applied before merging; in `pseudo_all` GridSybil attackers of every split are merged first and windows with no test-vehicle message are dropped afterwards. Window label = attack if any message is from a GridSybil attacker; own-track = the pseudonym is the genuine k = 1 pseudonym of an attacker in the window (rule of `audit/ghost_audit.py`), ghost otherwise.
* `score.py`: ConvAE with the package's own `Trainer.from_checkpoint` / `Trainer.score`; TimesNet kNN-5 with `evaluate.py`'s `_build`, `FrozenScorer`, `Rescaler` and `scoring.KNNScorer`, bank = z of the 200,000 stored `knn_bank_rows` of the benign train split (embedded here on MPS; the stored evaluation ran on CUDA); residual = `simple_baselines/score.py` formula; F2MD = `src/baselines/plausibility/` `catch` re-run on the raw receiver files (read only) and joined per message, as `simple_baselines/f2md_windows.py`.
* `analyze.py`: metrics from `other_rescore/common.py` (`RankAuc`, `ci`), clusters = connected components of test-sender vehicle keys sharing a window in any mode (one draw for all modes → paired Δ CIs; train / val attackers in `pseudo_all` windows are not resampling units).
* Nothing under top-level `data/` was written; no model was trained; no split was changed.
