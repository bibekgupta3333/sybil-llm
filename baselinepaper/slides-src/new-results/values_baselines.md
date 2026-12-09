# values_baselines.json — autoencoder baselines across window sizes (sources)

Built 2026-12-01 by `extract_baselines.py` (this folder; run from the repo root with `.venv-train/bin/python`). Side
experiments (`task/*`), not thesis results (RULE 1); not the thesis TimesNet model. Metric everywhere: **test window
AUROC, attack windows (positive) vs benign test windows, mean ± sample sd (ddof 1) over seeds 0–3**. Nothing under
`data/` was read.

## JSON layout (for the HTML builder)

- `_meta` — metric definition, length-matched definition, comparability notes, `disagreements` (list; empty = none).
- `readings` — six one-line statements, each number generated from the cells below.
- `main_table_gridsybil` — `columns` T64…T5; `rows[]` (`key`, `label`, `cells[T]` = `mean`, `sd`, `n`, `per_seed`, `judge`
  verdict counts, `params`, `recomputed`; a missing cell has `mean: null` + `missing_reason`); `length_only` per test
  input; `length_matched_gridsybil`.
- `other_attacks_all_folder` — DataReplay / DoSRandom / DoSDisruptive at T32–T5: `rows[].cells[attack][T]`, `length_only`.
- `cells` — every cell keyed `"<row>|T<w>|<attack>"`: package, input, params, score, notes, `per_seed[]` with `value`,
  `source` (file + key), `stored` + `abs_diff` (stored vs our recompute) or `abs_diff_vs_judge`, judge verdict.

## Where each number comes from

| Row | T64 | T48 | T32 | T20 / T10 / T5 |
|---|---|---|---|---|
| One-class ConvAE (recon, Mahalanobis) | `task/encoder/runs/ae-seed{0..3}/scores_test.npz`, **recomputed**, labels from `benign_gridsybil/T64/test/*_info.json`; checked vs `results.json` seed_summary | `task/autoencoder_benign_t48/runs/seed*/scores/test[_gridsybil]_*.npy`, **recomputed** (label = file); checked vs `test_metrics.json` | no score files: seed 0 = notebook output in `01-our-studies/results.json` (3 dp), seeds 1–3 = `runs/seed*/judge/recompute.json` (judge re-score from `best.pt`) | no score files: judge full-precision re-score `runs/seed*/judge/verdict.json` `compare`, checked vs `test_results.json` (3 dp) |
| Unlabelled ConvAE | `task/autoencoder_t64/runs/seed*/test_*.npy`, **recomputed** (T64 labels); vs `results.json` | `task/autoencoder`: no score files; seed 0 notebook 0.484 (3 dp, via `results.json`), seeds 1–3 `judge/recompute.json`; **no Mahalanobis** (package computes recon only) | `task/autoencoder_t{32,20,10,5}/runs/seed*/scores/test_*.npy`, **recomputed**; labels = per link from `all/T32_benign_grid/test/*_info.json` (T20–T5 use the T32 vehicle split; 0 unlabelled windows, class counts = `evaluation.json`); checked vs `evaluation.json` | same |
| Supervised ConvAE (head) | `task/autoencoder_st_t64/runs/seed*/test_scores.npz`, **recomputed** (T64 labels); vs `test_results.json` (4 dp) | `task/autoencoder_st` (input T48_tvt): seed 0 notebook (4 dp), seeds 1–2 `judge/recompute.json`, seed 3 `judge/verdict.md` (0.925294) | `task/autoencoder_st_t32`: seed 0 notebook (4 dp), seeds 1–3 `judge/recompute.json` | judge `verdict.json`, vs `test_results.json` (4 dp) |
| Supervised ConvAE (reconstruction error, same runs) | `task/autoencoder_st_t64/runs/seed*/test_scores.npz` `recon_error`, **recomputed** | seed 0 package notebook, seeds 1–3 executed notebooks (printed "AUROC of the error", 4 dp) | seed 0 package notebook; seeds 1–3 judge `recompute.json` `recon_error_auroc` | judge `verdict.json` `compare.reconstruction_error_auroc`, = `test_results.json` |
| Masked AE TabMlp / TabResnet | `task/masked_autoencoder/runs/{mlp,resnet}/T<w>-seed<k>/scores/*.npz`, **recomputed** at every T (T64 labels from info; other T: label = file); checked vs `test_metrics.json` | | | |
| Length only | score = −n_messages from the same score files (fixed rule) | | judge `auroc_len` / `length_only` | judge / score files |
| Length-matched | computed here: AUROC inside each exact n_messages, weighted by attack windows at that length (lengths with one class skipped; masked-AE attack coverage 1.000 in every cell) | | | |

Judge verdicts: one-class / unlabelled / supervised T20–T5 and masked AE T20–T5 all PASS except unlabelled T20 (4 ×
PASS-WITH-NOTES, Mahalanobis below chance). T64–T32 EC2 seeds PASS / PASS-WITH-NOTES; Mac seed-0 runs (and T64
one-class seeds 0–2, all supervised T64 seeds, masked AE T64–T32) have no `judge/` folder → "not judged" in the JSON
(masked AE T64–T32 were recomputed by an independent reviewer 2026-11-17/18, supervised T64 by the lead; both recomputed
again here).

## Verification result

- Every AUROC recomputable from score files (one-class T64 / T48, unlabelled T64 / T32 / T20 / T10 / T5, supervised T64,
  all 48 masked-AE runs × all attacks × 3 scores + length only) matches the stored metric: max |Δ| = 0 for full-precision
  files, 3.8e-8 for task/encoder (float32 scores), 4.1e-5 for supervised T64 (stored 4 dp). **0 disagreements.**
- Stored 3 / 4 dp values vs judge full-precision re-scores (T20–T5 one-class and supervised): max |Δ| 4.9e-4 (rounding).
- Per-seed values from `results.json` seed_summary equal the judge recompute files where both exist (|Δ| ≤ 1e-6).
- Precision caveat: seed 0 of one-class T32 (3 dp), unlabelled T48 (3 dp), supervised T48 / T32 (4 dp) are notebook
  printouts (no score file); their means are exact to that precision only.

## Comparability

- T64 / T48 = `benign_gridsybil` inputs (GridSybil folders only); T32 / T20 / T10 / T5 = all-folder inputs sharing the
  T32 vehicle split. The T48 → T32 step changes test vehicles, benign windows and traffic mix, not only T.
- Within one T, one-class ConvAE and masked AE use the identical windows. Unlabelled / supervised use `*_benign_grid`
  (T32–T5: 85 / 7.5 / 7.5 split, different benign test windows); supervised T48 uses T48_tvt (test = T48 test windows).
- T64 one-class seeds 0–2 are Mac MPS runs, seed 3 EC2 T4 (EC2 reruns of 0–2 exist under `task/encoder/runs/ec2/`, not used).

## Tables (rounded to 3 dp; 4 dp in the JSON, length only at full precision since 2026-12-02: the 4-dp 0.9675 had shown as 0.968, true 0.96746)

| Model / score | T64 | T48 | T32 | T20 | T10 | T5 |
|---|---|---|---|---|---|---|
| One-class ConvAE — reconstruction | 0.657 ± 0.004 | 0.682 ± 0.006 | 0.734 ± 0.003 | 0.756 ± 0.010 | 0.759 ± 0.002 | 0.782 ± 0.001 |
| One-class ConvAE — Mahalanobis | 0.322 ± 0.015 | 0.446 ± 0.015 | 0.505 ± 0.012 | 0.540 ± 0.029 | 0.616 ± 0.018 | 0.608 ± 0.013 |
| Unlabelled ConvAE — reconstruction | 0.482 ± 0.001 | 0.485 ± 0.001 | 0.612 ± 0.004 | 0.619 ± 0.001 | 0.636 ± 0.003 | 0.643 ± 0.002 |
| Unlabelled ConvAE — Mahalanobis | 0.340 ± 0.010 | — | 0.421 ± 0.024 | 0.468 ± 0.016 | 0.530 ± 0.020 | 0.580 ± 0.002 |
| Supervised ConvAE — classifier head | 0.928 ± 0.002 | 0.928 ± 0.002 | 0.929 ± 0.002 | 0.924 ± 0.001 | 0.916 ± 0.001 | 0.909 ± 0.002 |
| Supervised ConvAE — reconstruction (added 2026-12-02) | 0.481 ± 0.004 | 0.482 ± 0.003 | 0.597 ± 0.002 | 0.606 ± 0.004 | 0.625 ± 0.005 | 0.626 ± 0.005 |
| Masked AE TabMlp — masked reconstruction | 0.531 ± 0.002 | 0.607 ± 0.001 | 0.657 ± 0.002 | 0.667 ± 0.002 | 0.668 ± 0.002 | 0.653 ± 0.003 |
| Masked AE TabResnet — masked reconstruction | 0.595 ± 0.003 | 0.650 ± 0.002 | 0.696 ± 0.001 | 0.707 ± 0.001 | 0.693 ± 0.006 | 0.685 ± 0.001 |
| Length only (one-class / masked AE test) | 0.535 | 0.530 | 0.559 | 0.547 | 0.530 | 0.517 |
| Length only (unlabelled / supervised test) | 0.535 | 0.530 | 0.560 | 0.548 | 0.530 | 0.517 |

Length-matched GridSybil (computed here from score files):

| Score | T64 | T48 | T32 | T20 | T10 | T5 |
|---|---|---|---|---|---|---|
| oneclass_convae_recon_length_matched | 0.659 ± 0.004 | 0.688 ± 0.007 | — | — | — | — |
| unlabelled_convae_recon_length_matched | 0.478 ± 0.002 | — | 0.616 ± 0.004 | 0.621 ± 0.001 | 0.631 ± 0.002 | 0.638 ± 0.003 |
| mae_tabmlp_masked_recon_length_matched | 0.510 ± 0.002 | 0.589 ± 0.001 | 0.631 ± 0.001 | 0.644 ± 0.002 | 0.651 ± 0.001 | 0.641 ± 0.003 |
| mae_tabresnet_masked_recon_length_matched | 0.578 ± 0.004 | 0.640 ± 0.002 | 0.678 ± 0.001 | 0.692 ± 0.001 | 0.681 ± 0.007 | 0.677 ± 0.001 |

**DataReplay** (vs benign test of the one-class / masked-AE input)

| Score | T32 | T20 | T10 | T5 |
|---|---|---|---|---|
| One-class ConvAE — reconstruction | 0.387 ± 0.010 | 0.400 ± 0.010 | 0.566 ± 0.018 | 0.664 ± 0.010 |
| One-class ConvAE — Mahalanobis | 0.342 ± 0.017 | 0.449 ± 0.037 | 0.689 ± 0.043 | 0.754 ± 0.054 |
| Masked AE TabMlp — masked recon | 0.693 ± 0.003 | 0.728 ± 0.006 | 0.733 ± 0.002 | 0.750 ± 0.008 |
| Masked AE TabMlp — masked recon, length-matched | 0.490 ± 0.009 | 0.485 ± 0.006 | 0.485 ± 0.005 | 0.457 ± 0.006 |
| Masked AE TabMlp — full recon | 0.540 ± 0.010 | 0.553 ± 0.017 | 0.589 ± 0.014 | 0.640 ± 0.015 |
| Masked AE TabMlp — full recon, length-matched | 0.491 ± 0.011 | 0.475 ± 0.014 | 0.456 ± 0.012 | 0.438 ± 0.003 |
| Masked AE TabResnet — masked recon | 0.696 ± 0.008 | 0.717 ± 0.010 | 0.761 ± 0.007 | 0.749 ± 0.008 |
| Masked AE TabResnet — masked recon, length-matched | 0.559 ± 0.007 | 0.535 ± 0.008 | 0.525 ± 0.015 | 0.471 ± 0.008 |
| Masked AE TabResnet — full recon | 0.460 ± 0.011 | 0.488 ± 0.006 | 0.576 ± 0.030 | 0.597 ± 0.019 |
| Masked AE TabResnet — full recon, length-matched | 0.579 ± 0.006 | 0.554 ± 0.011 | 0.512 ± 0.012 | 0.483 ± 0.015 |
| Length only | 0.952 | 0.951 | 0.951 | 0.941 |

**DoSRandom** (vs benign test of the one-class / masked-AE input)

| Score | T32 | T20 | T10 | T5 |
|---|---|---|---|---|
| One-class ConvAE — reconstruction | 0.967 ± 0.005 | 0.978 ± 0.004 | 0.987 ± 0.001 | 0.992 ± 0.003 |
| One-class ConvAE — Mahalanobis | 0.884 ± 0.036 | 0.826 ± 0.026 | 0.896 ± 0.026 | 0.936 ± 0.024 |
| Masked AE TabMlp — masked recon | 0.988 ± 0.001 | 0.990 ± 0.000 | 0.990 ± 0.000 | 0.990 ± 0.001 |
| Masked AE TabMlp — masked recon, length-matched | 0.970 ± 0.001 | 0.966 ± 0.001 | 0.965 ± 0.001 | 0.960 ± 0.003 |
| Masked AE TabMlp — full recon | 0.976 ± 0.003 | 0.975 ± 0.003 | 0.973 ± 0.005 | 0.974 ± 0.005 |
| Masked AE TabMlp — full recon, length-matched | 0.971 ± 0.002 | 0.963 ± 0.003 | 0.951 ± 0.005 | 0.947 ± 0.006 |
| Masked AE TabResnet — masked recon | 0.994 ± 0.000 | 0.992 ± 0.000 | 0.993 ± 0.000 | 0.994 ± 0.000 |
| Masked AE TabResnet — masked recon, length-matched | 0.988 ± 0.000 | 0.976 ± 0.001 | 0.973 ± 0.002 | 0.968 ± 0.001 |
| Masked AE TabResnet — full recon | 0.964 ± 0.002 | 0.963 ± 0.002 | 0.970 ± 0.001 | 0.972 ± 0.003 |
| Masked AE TabResnet — full recon, length-matched | 0.985 ± 0.002 | 0.977 ± 0.003 | 0.969 ± 0.002 | 0.967 ± 0.004 |
| Length only | 0.967 | 0.967 | 0.968 | 0.969 |

**DoSDisruptive** (vs benign test of the one-class / masked-AE input)

| Score | T32 | T20 | T10 | T5 |
|---|---|---|---|---|
| One-class ConvAE — reconstruction | 0.598 ± 0.012 | 0.622 ± 0.011 | 0.748 ± 0.007 | 0.792 ± 0.009 |
| One-class ConvAE — Mahalanobis | 0.587 ± 0.026 | 0.622 ± 0.023 | 0.790 ± 0.032 | 0.878 ± 0.034 |
| Masked AE TabMlp — masked recon | 0.851 ± 0.006 | 0.874 ± 0.007 | 0.882 ± 0.005 | 0.887 ± 0.009 |
| Masked AE TabMlp — masked recon, length-matched | 0.679 ± 0.005 | 0.682 ± 0.005 | 0.683 ± 0.006 | 0.655 ± 0.007 |
| Masked AE TabMlp — full recon | 0.732 ± 0.007 | 0.743 ± 0.015 | 0.761 ± 0.014 | 0.788 ± 0.018 |
| Masked AE TabMlp — full recon, length-matched | 0.683 ± 0.003 | 0.672 ± 0.012 | 0.653 ± 0.012 | 0.626 ± 0.016 |
| Masked AE TabResnet — masked recon | 0.859 ± 0.004 | 0.859 ± 0.009 | 0.903 ± 0.005 | 0.886 ± 0.005 |
| Masked AE TabResnet — masked recon, length-matched | 0.734 ± 0.001 | 0.711 ± 0.007 | 0.721 ± 0.008 | 0.667 ± 0.006 |
| Masked AE TabResnet — full recon | 0.671 ± 0.009 | 0.682 ± 0.008 | 0.750 ± 0.018 | 0.760 ± 0.017 |
| Masked AE TabResnet — full recon, length-matched | 0.770 ± 0.007 | 0.743 ± 0.008 | 0.713 ± 0.012 | 0.680 ± 0.017 |
| Length only | 0.967 | 0.967 | 0.968 | 0.969 |

Readings:

1. Supervised ConvAE (labels in training) stays at 0.909-0.929 at every T, far above every label-free score (best: one-class ConvAE 0.782 at T5); it falls slowly below T32 (0.929 -> 0.909).
2. One-class ConvAE reconstruction rises as T shrinks: 0.657 / 0.682 / 0.734 / 0.756 / 0.759 / 0.782 at T64 / T48 / T32 / T20 / T10 / T5, and is the best label-free GridSybil score at every T (the T48 -> T32 step also changes the input: benign_gridsybil -> all-folder).
3. Unlabelled ConvAE (benign + GridSybil pooled) is at or below chance on the benign_gridsybil inputs (T64 0.482, T48 0.485, GridSybil 64-67% of windows) and 0.612-0.643 on the all-folder inputs (GridSybil ~31%), below the one-class ConvAE at every T.
4. Masked AE: TabResnet beats TabMlp at every T (0.595-0.707 vs 0.531-0.668), both stay below the one-class ConvAE at every T, and both peak at T20 / T10 rather than at the smallest T; TabMlp at T64 (0.531) does not beat length only (0.535).
5. Mahalanobis on z is at or below chance for GridSybil at T64-T32 in both ConvAE regimes (one-class 0.322 / 0.446 / 0.505) and only passes 0.6 for the one-class ConvAE at T10 / T5 (0.616 / 0.608).
6. DataReplay / DoSDisruptive: window length alone (0.941-0.952 / 0.967-0.969) beats every learned score at every T; masked-AE DataReplay length-matched is 0.457-0.559 (not detected). DoSRandom is the only attack where learned scores exceed length only (one-class ConvAE recon 0.978-0.992 at T20-T5, masked AE TabResnet masked recon 0.992-0.994, its length-matched 0.968-0.988; length only 0.967-0.969).
