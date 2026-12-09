# values_mix10.json: sources and checks

Numbers for the mix10 contamination slides. One-class TimesNet (seed 0, the clean `model-t32b-seed0` config), trained on
the `all/T32_benign` benign windows plus 10% of one attack (unlabelled) in train and val. The comparison is against the
clean model. **This is one seed per run.** It is a side experiment and does not count as a result until seeds 1 and 2
exist (RULE 1). Built 2026-12-01.

Abbreviations used below:
- `EV` = `src/runs/evaluation/all`
- `PT` = `src/runs/pretraining/all`
- `<a>` = gridsybil | datareplay | dosrandom | dosdisruptive

## How the numbers were produced and checked

- `mix10_recompute.py` (this folder; run it with `OUT=<file>`) covers 10 evaluations: 4 mix10 runs and 1 clean run,
  each pretrained and random-init. For each one it loads `scores/test.npz` and `scores/test_<attack>.npz`.
- Labels come from `src/data/encoder_input/all/T32_benign/<split>/b32/*_info.json`, aligned by window id. The test
  window ids of the mix10 inputs are identical to these, in the same order, and the `_info` files are sha256-equal
  (all four judges checked this). The script asserts that `n_messages == n_real_rows` and that every attack split's
  label equals its code.
- AUROCs are computed with sklearn `roc_auc_score` (benign test = 0, attack split = 1, higher score = more anomalous;
  `length_only` = −n_real_rows), for all windows, the n ≥ 4 subset and the length bins n = 1 / 2 / 3 / ≥ 4.
- **Max |Δ| against `summary.json` is 0.0 for all 10 evaluations**, covering recon, Mahalanobis, kNN-5, kNN-20 and
  length-only, on all windows and on n ≥ 4.
- Recall and benign FPR at p95 are copied from `summary.json` (`metrics.test_<a>.window.<score>.all.at_threshold.p95`).
  I did not recompute them. The judges did, with |Δ| = 0.
- `mix10_assemble.py` (run it with `S=<dir of recompute json>`, `OUTJSON=<file>`) builds the tables and asserts the
  quantitative claims behind the readings.
- AUROCs are stored at 6 decimals (since 2026-12-02; earlier 3) and deltas are computed from those, so slide deltas are no longer off by 0.001; the tables below are 3 dp.

## Disagreement found

The experiments README, its Caveats and the agent.md changelog for 2026-11-24 say: "Length alone (0.952–0.967) still
beats every learned score on DataReplay / DoS". This holds for **DataReplay**. It does **not** strictly hold for
**DoS**: 15 evaluation × score cells reach or exceed the length-only value of 0.967.

| Evaluation | Score | Test attack | AUROC |
|---|---|---|---|
| clean pretrained | kNN-5 | DoSRandom | 0.971 |
| clean random-init | Mahalanobis | DoSRandom | 0.995 |
| clean random-init | Mahalanobis | DoSDisruptive | 0.982 |
| mix10-GridSybil pretrained | Mahalanobis | DoSRandom | 0.986 |
| mix10-GridSybil pretrained | Mahalanobis | DoSDisruptive | 0.971 |

The full list is in `learned_scores_at_or_above_length_only_off_gridsybil`. The margins over length are ≤ 0.028, and
there the random-init control ties or beats the pretrained encoder. The F11 reading, that DoS shows no evidence of a
gain from pretraining, therefore still stands, but the slide wording should not say "beats every". Reading 6 is worded
accordingly.

## Section → source

| JSON key | What | Source file(s) |
|---|---|---|
| `table1_contaminant_own_attack[*].<score>.mix10_pretrained` | contaminant's own test AUROC, mix10 | `EV/T32_mix10_<a>/model-t32m10-<a>-seed0/scores/*.npz` (recomputed) = `.../summary.json` `metrics.test_<a>.window.<score>.all.auroc` |
| `...mix10_random_init` | same, random-init control | `EV/T32_mix10_<a>/model-t32m10-<a>-seed0-random-init/` |
| `...clean_pretrained` / `clean_random_init` | clean model | `EV/T32_benign/model-t32b-seed0{,-random-init}/` |
| `...length_only` | −n_real_rows | the same for every evaluation (recomputed from `n_real_rows`) |
| `...by_length_bin_*` | AUROC within n = 1 / 2 / 3 / ≥ 4 | recomputed (same script); these match the judges' bin tables in `verdict.md` |
| `...recall_at_p95_*`, `benign_fpr_at_p95_*` | at the stored p95 threshold | `summary.json` (mix10 threshold = **mixed** val p95) |
| `table2_cross_matrix.{knn_k5,mahalanobis,recon}` | each mix10 model × each test attack, plus the clean row | as for table 1, all 4 `test_<attack>` splits |
| `table2_cross_matrix.*_random_init` | the same for the random-init controls | `...-random-init/` |
| `table3_decomposition.refit.contaminant_GridSybil` | judge refit | `EV/T32_mix10_gridsybil/judge-model-t32m10-gridsybil-seed0/decompose.json` (method in `verdict.md` §5) |
| `table3_decomposition.refit.contaminant_DoSDisruptive` | judge refit; target DoSDisruptive and DoSRandom | `EV/T32_mix10_dosdisruptive/judge-model-t32m10-dosdisruptive-seed0/decompose.json` (`verdict.md` §4) |
| `table3_decomposition.random_init_split_no_refit` | split of the drop into fit set and encoder training, from the full-eval AUROCs | computed here from table 1 values, with the arithmetic of the DataReplay judge (`EV/T32_mix10_datareplay/judge-.../verdict.md`, "Splitting the drop"). The DataReplay values reproduce the judge's (−0.315 = −0.248 − 0.067; Mahalanobis −0.094 = −0.062 − 0.032). **The DoSRandom and DoSDisruptive splits are my arithmetic**: the DoSRandom judge states only "0.993 → 0.698 → 0.208" |
| `table4_training.<attack>` | epochs, best epoch, best val_joint, val_recon, hours, updates, P1 AUROC, z rank, length R² | `PT/T32_mix10_<a>/model-t32m10-<a>-seed0/summary.json` + `history.jsonl` (the best-epoch and last rows) |
| `table4_training.<attack>.train_benign/train_attack/val_benign/val_attack` | window counts | `EV/T32_mix10_<a>/judge-model-t32m10-<a>-seed0/recompute.json` `data.{train,val}.labels`; their sum is asserted to equal `summary.json` `train_windows` 558,637 / `val_windows` 72,570 |
| `table4_training.clean` | clean run | `PT/T32_benign/model-t32b-seed0/summary.json` + `history.jsonl` |
| `notes` | stale strings, thresholds, GPU sharing | judges' `verdict.md` §3 (thresholds), `src/model/all_t32_benign/experiments/README.md` (Known issues, Caveats), `env.json` `data_selection` |

## Main table (contaminant's own attack, test window AUROC, all windows)

| Contaminant | Score | mix10 | clean | mix10 random-init | clean random-init | length only |
|---|---|---|---|---|---|---|
| GridSybil | kNN-5 | 0.778 | 0.886 | 0.774 | 0.839 | 0.559 |
| GridSybil | Mahalanobis | 0.732 | 0.880 | 0.647 | 0.673 | |
| GridSybil | recon | 0.677 | 0.741 | 0.533 | 0.553 | |
| DataReplay | kNN-5 | 0.525 | 0.840 | 0.619 | 0.867 | 0.952 |
| DataReplay | Mahalanobis | 0.852 | 0.946 | 0.882 | 0.944 | |
| DataReplay | recon | 0.449 | 0.486 | 0.463 | 0.466 | |
| DoSRandom | kNN-5 | 0.208 | 0.971 | 0.698 | 0.993 | 0.967 |
| DoSRandom | Mahalanobis | 0.244 | 0.960 | 0.597 | 0.995 | |
| DoSRandom | recon | 0.551 | 0.550 | 0.543 | 0.537 | |
| DoSDisruptive | kNN-5 | 0.444 | 0.859 | 0.563 | 0.903 | 0.967 |
| DoSDisruptive | Mahalanobis | 0.736 | 0.954 | 0.849 | 0.982 | |
| DoSDisruptive | recon | 0.552 | 0.549 | 0.540 | 0.535 | |

These are identical to the table in `src/model/all_t32_benign/experiments/README.md`.

## Caveats to carry onto the slides

- **One seed.** Single-seed differences of about 0.01 are not evidence.
- **The decomposition rests on a judge subsample** (seed 12345: 40k fit windows, 15k benign + 10k / 12k attack test
  windows, a 40k kNN bank instead of 200k). It exists only for the GridSybil and DoSDisruptive contaminations.
- **The DoSDisruptive "encoder improves" reading** (benign-only fit 0.989 / 0.928 vs clean 0.952 / 0.861) needs more
  seeds before it is quoted (the judge's note 4).
- **mix10 thresholds and the recon fill come from the mixed val.** The strings "benign val" in `summary.md` and in
  `protocol.thresholds_from` are stale. Benign test FPR at p95 is therefore 0.035–0.056 across the 4 runs × 3 scores (JSON key benign_fpr_at_p95_mix10), not 0.05.
- **`env.json` `data_selection` is stale for the mix10 runs**: it says "benign windows only".
- **Wall hours reflect GPU sharing.** Three runs ran in parallel on one T4.
- **Val-based numbers differ between runs.** The val sets differ, so best val_joint is not comparable between mix10 and
  clean.
- **F11:** DataReplay and DoS test windows are 95–100% 1–3 rows.
- **F14:** 79% of the GridSybil contaminants come from GridSybil_0709.
