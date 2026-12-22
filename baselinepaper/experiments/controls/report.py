"""Produce a compact paper-facing report from all validated paired runs."""
import json
from pathlib import Path

import pandas as pd

from prepare import WORK

HERE = Path(__file__).resolve().parent


def generate():
    data = pd.read_csv(HERE / "summary.csv")
    scores = data.set_index(["model", "score", "attack"])
    original = pd.read_csv("src/model/all_t32_benign/experiments/mix10_evaluation/windows.csv")
    times = original.query("training == 'clean' and score == 'knn_k5'").groupby(["random", "attack"]).auroc
    assert times.count().eq(3).all()
    rows = ["# Paired Sybil evaluation controls", "",
            "Test AUROC, mean ± sample SD across seeds 0–2. Seed variation does not measure uncertainty across traffic simulations.",
            "See [protocol](PROTOCOL.md), [individual runs](per_seed.csv) and [aggregate results](summary.csv).",
            "", "## Common T32 evaluation", "",
            "Each comparison uses 60,142 benign test windows and one attack population. Only GridSybil enters mixed training.",
            "The reconstruction columns measure masked MSE. The head ranks classifier logits.", ""]

    def table(labels, include_times=False):
        rows.extend(["| Model and score | GridSybil | DataReplay | DoSRandom | DoSDisruptive |",
                     "|---|---:|---:|---:|---:|"])
        attacks = ["gridsybil", "datareplay", "dosrandom", "dosdisruptive"]
        for label, model, score in labels:
            cells = [scores.loc[model, score, k] for k in attacks]
            rows.append("| " + label + " | " + " | ".join(f"{c.auroc:.3f} ± {c.sd:.3f}" for c in cells) + " |")
        if include_times:
            for random, label in [(True, "Random TimesNet"), (False, "Pretrained TimesNet")]:
                cells = [times.get_group((random, attack)) for attack in attacks]
                rows.append("| " + label + " | " + " | ".join(f"{v.mean():.3f} ± {v.std():.3f}" for v in cells) + " |")

    table([("One-class ConvAE, MSE", "common_clean", "mse"), ("Mixed ConvAE, MSE", "common_mixed", "mse"),
           ("Supervised ConvAE, MSE", "common_supervised", "mse"), ("Supervised ConvAE, head", "common_supervised", "logit")])
    rows.extend(["", "## Receiver replay on GridSybil", "",
                 "Both protocols process 257,599 benign and 405,921 attack test messages. Each has 15,518 benign windows."
                 " The 1,085 merged test keys reduce attack windows from 28,087 to 26,930. No merged group has conflicting labels."
                 " The input audit excluded 271 additional links outside the cache cohort in selected traces."
                 " The 3,989 receiver–pseudonym keys that span partitions are replayed separately per partition."
                 " These are comparisons of pipelines on identical messages, with different windows and independently fitted scaling.",
                 "", "| Training and score | Oracle AUROC | Observable AUROC | Observable minus oracle |",
                 "|---|---:|---:|---:|"])
    for name, key in [("mixed", "mse"), ("supervised", "mse"), ("supervised", "logit")]:
        a, b = [scores.loc[m + "_" + name, key, "gridsybil"] for m in ("oracle", "observable")]
        rows.append(f"| {name}, {key} | {a.auroc:.3f} ± {a.sd:.3f} | {b.auroc:.3f} ± {b.sd:.3f} | {b.auroc-a.auroc:+.3f} |")
    rows.extend(["", "## Gaussian projection and TimesNet", "",
                 "Cosine kNN-5 with matched reference rows. TimesNet rows come from the existing clean evaluation."
                 " The preprocessing differs, so gaps cannot be attributed solely to architecture.", ""])
    table([("Gaussian projection", "gaussian", "cosine5")], True)
    rows.extend(["", "## Prefix length on fixed links", "",
                 "All models use the first prefix of each of 401,986 benign training links and each of 48,188 benign test links."
                 " GridSybil contributes 23,166 test links. Repeated crops are absent, so T32 here differs from the common evaluation.", ""])
    table([(f"T{n} ConvAE, MSE", f"prefix{n}", "mse") for n in [5, 10, 20, 32, 48, 64]])
    rows.extend(["", "## Reproduction", "",
                 "From the repository root use the training environment. Create the ignored work directory"
                 " `src/runs/reviewer-tests/controls_1221` and run `prepare.py`, `receiver.py` and `check_inputs.py`"
                 " from this controls directory with the repository as working directory. Stage both NPZ files at a new private GCS prefix."
                 " Run `vertex.py gs://BUCKET/PREFIX` to generate three job specs in the work directory. Submit one Vertex custom job per spec."
                 " Download each seed folder into the work directory. Run `analyze.py`, then `PYTHONPATH=. python baselinepaper/experiments/controls/check_scores.py`"
                 " and `report.py`. The CSV threshold uses a strict greater-than comparison. Ties stay together. Test FPR can exceed the validation budget.",
                 ""])
    (HERE / "README.md").write_text("\n".join(rows))
    meta = {k: json.loads((WORK / (k + ".json")).read_text()) for k in ("hashes", "replay", "population")}
    for i in range(3):
        for key in ("run", "receipt"):
            meta[f"{key}{i}"] = json.loads((WORK / f"seed{i}/{key}.json").read_text())
    (HERE / "audit.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    generate()
