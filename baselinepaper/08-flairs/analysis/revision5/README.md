# Reviews 5 and 6 statistical checks

Run from the repository root using the pinned training environment and the saved private scores. The existing analysis loaders read the original sender-disjoint cache, model outputs, archives and ghost flags. No model training or split edits are needed. The logistic diagnostics refit their five original folds. The offline HTML embeds aggregate and seed-level results only.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=baselinepaper/08-flairs/analysis/revision5
P=.venv-train/bin/python
"$P" -B "$R/intervals.py"
"$P" -B "$R/transfer.py"
"$P" -B "$R/folds.py"
"$P" -B "$R/../revision4/supplement.py"
bash baselinepaper/08-flairs/build.sh
"$P" -B "$R/../revision4/check_submission.py"
"$P" -B "$R/verify.py"
```

The supplement build requires Pandoc. PDF compilation requires the environment in [the build notes](../../SUBMISSION.md). Verification requires Poppler. Anonymous aggregate downloads do not include restricted window identifiers or the original dataset.

## Findings

- [overlap.csv](overlap.csv) distinguishes split assignments from observed period–sender keys. The original validation set included 130 benign keys covering 14,694 shared negatives. Of 43 validation-assigned DoSRandom keys (47,238 positives), 30 appeared in validation (33,650 positives in the transfer evaluation). We excluded all 43. Neither model had training overlap.
- [transfer.csv](transfer.csv) restricts both classes to the intersection of test assignments with zero remaining training or validation overlap. Against 45,448 benign windows and 152,596 DoSRandom windows, raw head AUROC was 0.726 ± 0.071 over four original seeds and 0.322 ± 0.038 over three fixed-budget seeds. The difference persists. Several training choices changed together, so its cause remains unresolved.
- In [controls.csv](controls.csv), the T5 minus T64 difference is −0.0010 [−0.0136, 0.0107]. T48 minus T64 is 0.0037 [0.0019, 0.0054]. These are exploratory, pointwise intervals. Supervised minus mixed reconstruction is 0.00301 [−0.00005, 0.00598]. Training seed SD and conditional sender uncertainty answer different questions.
- In [folds.csv](folds.csv), pooled metadata-only recall on DoSRandom is 0.1756 at the 1% budget. Each within-fold recall is zero. With ConvAE, pooled and mean within-fold recall are 0.9874 and 0.9873. The sensitivity changes the calibration population as well as score pooling. It retains transductive ranks and uses labels. Neither estimate is a deployment threshold.
- [banks.csv](banks.csv) compares equal-sized banks for each frozen encoder using seeds 1 and 2. For each comparison the sender bootstrap draws are shared between bank conditions. The pointwise intervals exclude zero for all eight contrasts. This does not identify the nearest neighbors' classes.
- [singleton.csv](singleton.csv) shows the benign singleton rate falls below 5% in period 1416. The stated zero-recall result at 5% concerns the pooled test set. [decomposition.csv](decomposition.csv) reproduces the clean TimesNet aggregate per seed with 22,427 ghost and 5,660 genuine windows against identical benign negatives.

The two-sided 95% percentile intervals use 1,000 draws of period–sender keys with replacement and seed 20261205. Each resampled sender contributes all its links or windows. Models and seeds are fixed. Paired differences use the same draws, with half credit for equal scores. The resampler checks selected draws against direct weighted ranking. The original preprocessing limitations are retained in Table 2.
