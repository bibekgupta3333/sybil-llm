# FLAIRS evaluation revision

The standalone supplement is at `baselinepaper/08-flairs/supplement.html`. The aggregate files contain no per-window identifiers. The Overleaf archive contains the manuscript and its LaTeX dependencies. Distribute the supplement separately.

## Reproduction

Run from the repository root. Score-based analyses require the original private run folders, model scores, cached baseline outputs and encoder metadata described in protocol.md. Keep each model on its own evaluation population. Generation of the supplement from aggregate outputs requires Python 3.10+, pandas and Pandoc.

```sh
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/audit/audit.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/audit/verify.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/operating/run.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/groups/groups.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/groups/groups.py --mixed
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/groups/audit_senders.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/neighbors.py
python3 -B baselinepaper/08-flairs/analysis/revision4/tables.py
.venv-train/bin/python -B baselinepaper/08-flairs/analysis/revision4/supplement.py
bash baselinepaper/08-flairs/build.sh
```

The audit compares saved scores to commit 962b76a. The table generator covers the baseline portion of Table 4. The Mix10 rows come from the paired evaluation CSV. The grouped JSON files include per-seed AUROC and paired sender intervals for genuine-track windows. The sender audit checks conflicts across scenarios. Window, link and sender rankings answer different questions. Mix10 now covers seeds 0–2. The reference-bank comparison uses seeds 1 and 2. The supplement embeds the four CSV files under src/model/all_t32_benign/experiments/mix10_evaluation and can be opened offline. The original seed 0 training shards remain unverified.
