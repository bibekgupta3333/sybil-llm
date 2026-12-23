# T32 singleton and bank comparisons

Run from the original experiment repository root after restoring the T32 benign cache, input metadata, one-class rescores, TimesNet checkpoints and the Mix10 evaluation archives referenced by ScoreBundle.

    A=baselinepaper/08-flairs/analysis/single_message
    PYTHONPATH=. .venv-train/bin/python -B "$A/evaluate.py"
    PYTHONPATH=. .venv-train/bin/python -B "$A/operating.py"
    .venv-train/bin/python -B "$A/report.py"
    bash baselinepaper/08-flairs/build.sh supplement

The CPU evaluation regenerates singleton.csv, banks.csv, config.json and env.json. The report script updates the final page of figure-supplement.tex. The primary paper contains a short summary edited separately.

Table S3 uses the original split and all benign training singletons. A seed of -1 denotes a deterministic estimate. The four new detectors use only the current message. The original ConvAE also sees interarrival time, so compare link starts to fix this feature. Starting a link does not imply a receiver knows it will remain a singleton. No timeouts or alarm thresholds are estimated.

Table S4 uses the original per-seed 200,000-window reference banks. The script checks the archived query IDs and masks and compares all 32 raw AUROCs with revision5/banks.csv. It averages each seed's conditional AUROCs over exact lengths, weighted by attack counts on common support. The two seed estimates receive equal weight. Bank draws remain unchanged. Differences do not isolate the influence of the reference length distribution.

Table S5 uses operating.csv and paired.json. The ROC calculation is cross-checked against strict thresholds on ordered benign scores. Bootstrap draws use the original period and sender clustering, with identical resamples for both detectors and all four fitted seeds. The rule was exploratory.
