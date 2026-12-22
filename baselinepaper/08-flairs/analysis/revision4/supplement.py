"""Build a self-contained local supplement with Pandoc and the aggregate analyses."""

import base64
import csv
import json
import sys
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent))
ATTACKS = ["GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"]


class Supplement:
    """Tabulate the operating points, pooling analysis and paired kNN results."""

    def __init__(self):
        self.lines = [
            "# Evaluation supplement",
            "Comparisons use T32 unless stated otherwise. Scores are fractions. Each attack has its own test prevalence.",
        ]

    def table(self, title, headers, rows):
        self.lines.extend(["", "## " + title, "", " | ".join(headers), " | ".join(["---"] * len(headers))])
        for row in rows:
            self.lines.append(" | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row))
        self.lines.append("")

    def operating(self):
        from tables import OperatingTable

        with (ROOT / "operating/aggregate.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.lines.append(
            "Each budget column gives **recall / achieved false-positive rate**. A dash means no independent calibration. Base uses length and link start. Rows beginning with Base are supervised diagnostics. Random and trained kNN use TimesNet."
        )
        for mode, label in [("val", "Benign validation quantiles"), ("roc", "Empirical test caps")]:
            points = []
            for r in rows:
                cells = []
                for i in (1, 10, 50):
                    key = f"{mode}_{i}permil_"
                    cells.append(
                        "—" if not r[key + "fpr"] else f"{float(r[key+'recall']):.4f} / {float(r[key+'fpr']):.4f}"
                    )
                points.append([r["attack"], OperatingTable.names[r["score"]], float(r["ap"]), *cells])
            self.table(label, ["Attack", "Detector", "AP", "0.1%", "1%", "5%"], points)

    def groups(self):
        self.lines.append(
            "Pool the window scores within each receiver link or directly within each period and physical sender, then compute AUROC with one vote per unit. Mean and maximum pooling are separate analyses. The sender view uses privileged identifiers and can combine evidence across receivers. Mixed inputs have a different test population."
        )
        for prefix, cohort in [("", "One-class"), ("mixed_", "Mixed")]:
            rows = []
            for attack in (ATTACKS[:1] if prefix else ATTACKS):
                result = json.loads((ROOT / "groups" / (prefix + attack + ".json")).read_text())
                g = result["all"]
                for model in g["window"]["models"]:
                    rows.append(
                        [
                            attack,
                            model.replace("_", " "),
                            *[
                                g[k]["models"][model]["mean"]
                                for k in ("window", "link_mean", "link_max", "sender_mean", "sender_max")
                            ],
                        ]
                    )
            self.table(
                cohort + " test population",
                ["Attack", "Score", "Window", "Link mean", "Link max", "Sender mean", "Sender max"],
                rows,
            )
        g = json.loads((ROOT / "groups/GridSybil.json").read_text())["genuine"]
        rows = []
        for u in ("window", "link_mean", "sender_mean"):
            for model, r in g[u]["models"].items():
                rows.append([u.replace("_", " "), model.replace("_", " "), r["mean"], r["ci95"]["lo"], r["ci95"]["hi"]])
        self.table(
            "GridSybil genuine tracks against benign observations",
            ["Unit", "Score", "AUROC", "95% lower", "95% upper"],
            rows,
        )
        self.lines.append(
            "Percentile intervals use 1,000 paired sender bootstrap draws and average the seed scores within each draw. For genuine windows the pretrained minus random kNN-5 difference is −0.0043 [−0.0113, 0.0028]."
        )

    def mix10(self):
        """Report paired changes, attainable operating points and the bank diagnostic."""
        import pandas as pd

        folder = ROOT.parents[3] / "src/model/all_t32_benign/experiments/mix10_evaluation"
        paired = pd.read_csv(folder / "paired.csv")
        scores = pd.read_csv(folder / "windows.csv")
        controls = pd.read_csv(folder / "bank.csv")
        sensitivity = pd.read_csv(folder / "regenerated.csv")
        names = {a.lower(): a for a in ATTACKS}
        methods = {
            "knn_k5": "kNN-5",
            "knn_k10": "kNN-10",
            "knn_k20": "kNN-20",
            "mahalanobis": "Mahalanobis",
            "recon": "Reconstruction",
        }
        self.lines.extend(
            [
                "",
                "# TimesNet under 10% contamination",
                "",
                "Each row tests the attack used to contaminate training and validation. "
                "Changes subtract clean AUROC within seed. AP is average precision at the observed prevalence. "
                "Recall columns use strict score thresholds at retrospective test FPR caps, keeping ties together. "
                "Each estimate averages seeds 0–2. SD is the sample standard deviation across runs.",
            ]
        )
        for random, label in [(False, "Pretrained"), (True, "Random initialization")]:
            rows = []
            for r in paired[paired.random == random].itertuples():
                rows.append(
                    [
                        names[r.attack],
                        methods[r.score],
                        r.auroc_mean,
                        r.auroc_std,
                        r.delta_auroc_mean,
                        r.ap_mean,
                        r.recall_01_mean,
                        r.recall_1_mean,
                        r.recall_5_mean,
                    ]
                )
            self.table(label, ["Attack", "Score", "AUROC", "SD", "Change", "AP", "Recall at 0.1%", "Recall at 1%", "Recall at 5%"], rows)
        self.lines.extend([
            "", "## Cross-attack results", "",
            "Rows identify the training and validation mixture. Columns identify the test attack. "
            "Cells give mean window AUROC over seeds 0–2. Clean training uses benign windows only.",
        ])
        for filename, caption in [
            ("windows.csv", "Download all 600 score comparisons"),
            ("paired.csv", "Download paired changes and sample SDs"),
            ("regenerated.csv", "Download the seeds 1–2 sensitivity analysis"),
            ("bank.csv", "Download the bank comparison by seed"),
        ]:
            encoded = base64.b64encode((folder / filename).read_bytes()).decode("ascii")
            self.lines.append(f'<p><a download="{filename}" href="data:text/csv;base64,{encoded}">{caption}</a></p>')
        for random, label in [(False, "Pretrained"), (True, "Random initialization")]:
            rows = []
            for key, method in methods.items():
                selected = scores[(scores.random == random) & (scores.score == key)]
                cells = selected.groupby(["training", "attack"]).auroc
                assert len(cells) == 20 and (cells.size() == 3).all()
                means = cells.mean()
                for train in ("clean", *names):
                    rows.append([method, names.get(train, "Clean"), *[means[train, attack] for attack in names]])
            self.table(label + " across test attacks", ["Score", "Training", *names.values()], rows)
        primary = scores[(scores.training == scores.attack) & ~scores.random & (scores.score == "knn_k5")]
        self.lines.extend(
            [
                "",
                "The following thresholds use all mixed validation windows. "
                "The budget limits the proportion flagged in validation. Test FPR is measured separately.",
            ]
        )
        rows = []
        for attack, group in primary.groupby("attack"):
            for suffix, cap in [("01", "0.1%"), ("1", "1%"), ("5", "5%")]:
                rows.append(
                    [names[attack], cap, group["val_fpr_" + suffix].mean(), group["val_recall_" + suffix].mean()]
                )
        self.table("Validation-selected kNN-5 thresholds", ["Attack", "Budget", "Test FPR", "Test recall"], rows)
        self.lines.extend(
            [
                "",
                "Seed 0 used an earlier input build. The next table restricts comparison to seeds 1–2. "
                "Each encoder uses its own scaling. Both banks contain 200,000 training windows. "
                "Column pairs specify encoder training first and reference bank second.",
            ]
        )
        rows = []
        for attack, group in controls.groupby("attack"):
            cells = group.groupby(["encoder", "bank"]).auroc.mean()
            delta = sensitivity[(sensitivity.attack == attack) & ~sensitivity.random & (sensitivity.score == "knn_k5")]
            rows.append(
                [
                    names[attack],
                    *[cells[x, y] for x in ("clean", "mixed") for y in ("clean", "mixed")],
                    float(delta.delta_auroc.iloc[0]),
                ]
            )
        self.table(
            "Reference-bank comparison, kNN-5 AUROC",
            ["Attack", "Clean / clean", "Clean / mixed", "Mixed / clean", "Mixed / mixed", "Paired change"],
            rows,
        )

    def paired_controls(self):
        """Embed all three seeds and distinguish the four paired designs."""
        folder = ROOT.parents[2] / "experiments/controls"
        self.lines.extend([
            "", "# Paired controls", "",
            "These fixed-budget fits are separate from the original sweeps. Each row averages seeds 0–2. "
            "SD measures variation across seeds. MSE ranks reconstruction error, logit ranks the supervised head "
            "and cosine5 ranks mean cosine distance to five neighbors. AP denotes average precision. "
            "Scores strictly above the validation cutoff trigger an alarm. Ties stay together. "
            "The 1% benign validation budget does not constrain the achieved test FPR.",
            "", (folder / "PROTOCOL.md").read_text().split("\n", 1)[1],
            "", "The replay merged 1,085 test groups. Both versions saw 257,599 benign and 405,921 attack messages. "
            "Benign windows stayed at 15,518 while attack windows fell from 28,087 to 26,930. "
            "No merged group had conflicting labels. We isolated 3,989 keys shared across partitions. "
            "The replay excluded 271 links outside the original cohort in selected traces.",
            "", "Each seed ran on a Vertex A100 40 GB with PyTorch 2.4.0, CUDA 12.4 and Python 3.10.18.",
        ])
        with (folder / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for title, prefixes in [
            ("Common windows and Gaussian projection", ("common_", "gaussian")),
            ("Receiver replay", ("oracle_", "observable_")),
            ("First prefix per link", ("prefix",)),
        ]:
            selected = [r for r in rows if r["model"].startswith(prefixes)]
            if prefixes == ("prefix",):
                selected.sort(key=lambda r: (int(r["model"][6:]), r["attack"]))
            self.table(title, ["Model", "Score", "Attack", "AUROC", "SD", "AP", "Test FPR", "Recall"],
                       [[r["model"].replace("_", " "), r["score"], ATTACKS[[a.lower() for a in ATTACKS].index(r["attack"])],
                         *[float(r[k]) for k in ("auroc", "sd", "ap", "fpr", "recall")]] for r in selected])
        for name in ("per_seed.csv", "summary.csv"):
            content = base64.b64encode((folder / name).read_bytes()).decode()
            self.lines.extend(["", f'<a download="{name}" href="data:text/csv;base64,{content}">Download {name}</a>', ""])

    def build(self):
        from revision5.report import append_review

        append_review(self)
        self.operating()
        self.groups()
        with (ROOT / "neighbors.csv").open() as f:
            rows = [
                [
                    r["attack"],
                    r["k"],
                    *[float(r[k]) for k in ("random", "trained", "paired_gain", "gain_sd")],
                    r["positive_seeds"],
                ]
                for r in csv.DictReader(f)
            ]
        self.table(
            "Paired TimesNet comparison over three seeds",
            ["Attack", "Neighbors", "Random", "Trained", "Gain", "Gain SD", "Seeds improved"],
            rows,
        )
        self.mix10()
        self.paired_controls()
        for path in ("operating/methods.md", "audit/README.md", "protocol.md"):
            text = (ROOT / path).read_text()
            if path == "audit/README.md":
                text = text.split("Line numbers in evidence.txt")[0] + "Line numbers refer to the pre-revision manuscript.\n\n**Audit outcome.**" + text.split("**Audit outcome.**")[1]
            self.lines.extend(["", text])
        body = subprocess.check_output(
            ["pandoc", "-f", "gfm", "-t", "html5"], input="\n\n".join([]) + "\n".join(self.lines), text=True
        )
        page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VeReMi-Extension | Evaluation supplement</title>
<style>body{max-width:1100px;margin:3rem auto;padding:0 4%;color:#152d3c;font:16px/1.55 system-ui}h1{border-top:4px solid #06776c;padding-top:1em}h2{color:#065f59}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%}td,th{padding:.4em;text-align:left;border-bottom:1px solid #dce6ec}th{background:#163548;color:white}tr:nth-child(even){background:#f3f8fa}code{overflow-wrap:anywhere}pre{white-space:pre-wrap}tr{break-inside:avoid}@media(max-width:800px){table{display:block;overflow:auto}}</style><main>"""
        (ROOT.parents[1] / "supplement.html").write_text(page + body + "</main></html>\n")


if __name__ == "__main__":
    Supplement().build()
