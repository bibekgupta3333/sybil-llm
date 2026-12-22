# DoSRandom reference contamination pilot

From the repository root with the private cache available, run

```sh
PYTHONPATH=. .venv-train/bin/python -Bu baselinepaper/08-flairs/analysis/bank_pilot/run.py /private/tmp/t32-full-dec20/cache/dosrandom
```

The argument is the staged Mix10 cache with metadata.json and train features. The extra rows relative to the clean train cache are DoSRandom training attacks. The clean seed 1 checkpoint stays frozen. Both banks retain the first 9,900 sampled benign references. The last 100 are benign in the control and attack windows in the intervention. Sampling is without replacement. Scores are one minus the mean of the five highest cosine similarities. Both conditions use identical test draws.

Raw window AUROC fell from 0.98381444 to 0.83308562. Independent positive-negative pair counting with half credit for ties reproduced both estimates. The sample has no train/test period–sender overlap. One seed and a smaller bank limit generalization to the main paper. This estimates a single contrast and cannot establish a contamination threshold.

See result.json and env.json. Private row indices, labels and scores are saved under src/runs/reviewer-tests/dosrandom_bank_1pct/paired.npz.
