# TimesNet T32 contamination evaluation

The [executed notebook](mix10_evaluation.ipynb) compares the same test windows across frozen clean and mixed checkpoints for seeds 0, 1 and 2. Each Mix10 condition includes 10% of one attack in training and validation. The mixed scorer fits the mixed training set. The random control initializes a fresh model with the same seed and uses the corresponding fitted scaling.

## Interpreting the files

* `windows.csv` covers 600 comparisons across 5 training populations, 4 test attacks, 3 seeds, 2 initialization conditions and 5 scores. AUROC and AP use one attack versus benign windows. AP is noninterpolated average precision.
* `paired.csv` gives the mean and sample SD for the attack used in training. The AUROC change is mixed minus clean within seed before averaging. The reconstruction score uses four masking passes and fills undefined singleton errors with the run's validation median.
* `regenerated.csv` repeats the means with seeds 1 and 2. Seed 0 predates input regeneration. Per attack the training and validation counts, update counts, saved feature scaling and test window IDs and lengths match. The original training shards could not be verified byte for byte. Treat the three-seed spread as descriptive.
* `bank.csv` crosses the clean and mixed checkpoints with both bank types on seeds 1 and 2. For each frozen encoder we score identical queries with equal-sized banks. The clean bank samples from the original 502,773 benign IDs in their original order within the mixed training data. The mixed bank samples from all 558,637 IDs. Both use seeded samples of 200,000 windows without replacement. This diagnostic requires known benign membership. Encoder differences include scaling and checkpoint selection.

Suffixes `01`, `1`, `5` refer to budgets of 0.1%, 1% and 5%. Sort benign test scores in descending order and take the element at zero-based index floor(budget × count) as the threshold. A score must strictly exceed it. This keeps ties together. The `recall_` and `fpr_` fields describe retrospective test limits. The `val_threshold_` fields apply the same calibration rule to all validation windows, including contaminants. The `val_recall_` and `val_fpr_` fields report the resulting test performance. These budgets describe validation alarm rates.

## Reproduction

Run from the repository root with the pinned training environment. Restore clean and seed 0 evaluations under `src/runs/evaluation/all/T32_benign` and `T32_mix10_<attack>`, respectively. Restore training folders under `src/runs/pretraining/all` using the same names and the `vertex/` subfolder for clean seeds 1 and 2. The audit reads IDs and masks from the existing clean T32 cache.

For each new seed, the private model repository stores an original compressed archive under `evaluations/<run>/<run>.tgz` and a SHA256SUMS file. Verify the checksum and extract the archive to `src/runs/evaluation/all/T32_mix10_<attack>/<run>/`. A random control adds `-random-init` to the run name. Each archive contains the original score arrays, fit parameters, log, summary and input hashes. The trained archives also contain bank comparison scores in the same row order.

Run `python -m src.model.all_t32_benign.experiments.report_mix10_evaluation` and execute the notebook. The audit checks each checkpoint hash, test ID and length, recomputes AUROC and AP from the scores, and compares them with the corresponding evaluator summary before writing tables.

The new evaluations ran in two groups of four on Vertex AI Spot A100s using `python -X utf8`. The worker uses the original training code archive, checkpoints and matching feature and label shards from private encoder-input revision `6cf717d8eb86ef31d622775b6c34d355a61aef86`. It performs full cosine search on GPU and checks 16 queries per split against CPU output with absolute tolerance 0.000002. Do not replace the mixed test features with clean normalized features. The label files match across inputs, but stored normalization differs.
