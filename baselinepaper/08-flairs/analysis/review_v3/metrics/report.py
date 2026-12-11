"""Writes `results.md` from `results.json` (run `metrics.py` first). Run from the repo root:

    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/metrics/report.py

The reading at the top (`READING`) is written by hand from the numbers below it.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

READING = (HERE / "reading.txt").read_text() if (HERE / "reading.txt").exists() else "(reading not written yet)\n"


def f(v, d=3):
    return "--" if v is None else f"{v:.{d}f}"


def pm(s, d=3):
    if s is None or s.get("mean") is None:
        return "--"
    return f(s["mean"], d) if s.get("sd") is None else f"{f(s['mean'], d)} ± {f(s['sd'], d)}"


def cint(c, d=3):
    return "--" if c is None else f"[{f(c['lo'], d)}, {f(c['hi'], d)}]"


def sd(x, d=3):
    return "--" if x is None else (f"{x:+.{d}f}")


def main() -> None:
    r = json.load(open(HERE / "results.json"))
    rows, pairs = r["rows"], r["paired_vs_references"]
    sc = r["sanity_checks"]
    L = ["# Review v3: extra metrics and paired comparisons against F2MD", ""]
    L += ["## Reading", "", READING.strip(), ""]
    L += [
        "## How the numbers were made",
        "",
        "Script `metrics.py` (this folder) on the saved per-window score files (list + sha256 in `provenance.json`); "
        "`supervised_scores.py` first scored the supervised ConvAE runs that saved no per-window scores (T48, T20, T10, "
        "T5 val + test; T64 and T32 val) with each run's `best.pt` and its package's own `Trainer.predict` (inference "
        "only, no training). Positives = attack test windows, negatives = benign test windows of the row's input. "
        "Bootstrap: sender-vehicle clusters, "
        f"{r['reps']} replicates, seed {r['bootstrap_seed']}, each replicate re-weights every seed and the statistic is "
        "the seed mean, percentile 95% interval (the `controls_v2` convention).",
        "",
        "* **AUPRC** = average precision (tied scores = one threshold). It depends on the share of positives, so each row "
        "gives the prevalence = n_pos / (n_pos + n_neg), which is the AUPRC of a random score.",
        "* **Recall @ 1% FPR** = the test ROC curve linearly interpolated at a benign test FPR of exactly 0.01 "
        "(a randomised threshold inside the tie group that crosses 1%).",
        "* **Val p99** = threshold `np.quantile(benign val scores, 0.99)` per seed (the paper's p95 rule with q = 0.99; "
        "the paper takes p95 the same way: `np.quantile` of the benign val window scores, alarm = score > threshold); "
        "reported: recall and realised benign test FPR. The threshold is fixed in the bootstrap. Unlabeled ConvAE and "
        "contaminated TimesNet have a mixed val: their p99 uses the benign val windows (labels read for the threshold "
        "only); the label-free mixed-val p99 is in `results.json` (`val_mixed_p99_*`). Supervised rows: benign windows of "
        "the labelled val split (the paper's supervised operating point is the val 5%-FPR threshold instead). "
        "Every row has val scores (none is missing).",
        "* **Length only** = score -n on the same test windows; its val p99 uses the row's benign val n. Because n is an "
        "integer and more than 1% of benign val windows have the smallest n, the p99 threshold equals -min(n) and the "
        "rule `score > threshold` raises no alarm (recall 0, FPR 0); its recall @ 1% FPR is a randomised tie-break.",
        "",
    ]
    L += ["## Sanity check: paper AUROCs reproduced from the same files", ""]
    ok = [c for c in sc["all"] if c.get("ok")]
    bad = sc["failed"]
    L.append(f"{len(ok)} of {sc['n']} paper AUROC values (Tables 2-4 raw and length-matched, and the T = 5 F2MD / residual values in the text) "
             f"are reproduced within {sc['tol']}; max |diff| = {max(c['abs_diff'] for c in ok):.4f}. Failed or missing: {len(bad)}.")
    L.append("")
    L.append("| Row | value | paper | recomputed | abs diff |")
    L.append("|---|---|---|---|---|")
    pick = ["oc_convae|reconstruction|32|GridSybil", "mae_resnet|masked_recon|32|GridSybil", "sup_convae|prob|48|GridSybil", "sup_convae|prob|5|GridSybil",
            "unl_convae|recon|32|GridSybil", "timesnet_pt|knn_k5|32|GridSybil", "simple|f2md|32|GridSybil", "simple|residual|32|GridSybil", "simple|f2md|5|GridSybil",
            "length_only|-n|32|DataReplay", "mix10|knn_k5|32|DoSRandom"]
    for c in sc["all"]:
        if c["row"] in pick and "paper" in c:
            L.append(f"| {c['row']} | {c['what']} | {c['paper']:.3f} | {c['recomputed']:.4f} | {c['abs_diff']:.4f} |")
    for c in bad:
        L.append(f"| FAILED {c['row']} | {c.get('what', '')} | {c.get('paper', '')} | {c.get('recomputed', '')} | {c.get('status', '')} |")
    L.append("")

    def part1(title, sel):
        L.append(f"### {title}")
        L.append("")
        L.append("| Row | T | Attack | Seeds | Prev. | AUROC | AUPRC [95% CI] | Recall @ 1% FPR [CI] | Val-p99 recall [CI] | Val-p99 test FPR [CI] | Length only: AUPRC / R@1% |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, x in rows.items():
            if not sel(x):
                continue
            s, b, lo = x["summary"], x["bootstrap_ci_seed_mean"], x["length_only"]
            L.append(
                f"| {x['label']} | {x['t']} | {x['attack']} | {len(x['seeds'])} | {x['prevalence']:.3f} | {pm(s['auroc'])} | "
                f"{pm(s['auprc'])} {cint(b.get('auprc'))} | {pm(s['recall_at_fpr_1pct'])} {cint(b.get('recall_at_fpr_1pct'))} | "
                f"{pm(s.get('val_p99_recall'))} {cint(b.get('val_p99_recall'))} | {pm(s.get('val_p99_fpr'))} {cint(b.get('val_p99_fpr'))} | "
                f"{f(lo['auprc'])} / {f(lo['recall_at_fpr_1pct'])} |"
            )
        L.append("")

    L += ["## Part 1: extra metrics per paper row", ""]
    L.append("Mean ± sample sd over seeds; [CI] = cluster-bootstrap 95% interval of the seed mean. Prev. = positive prevalence of the test set "
             "(AUPRC of a random score). Rows in the order of the paper's tables; length-matched rows of the paper are the same scores (Eq. (1) is in Part 2).")
    L.append("")
    part1("Table 2 rows: GridSybil vs benign", lambda x: x["table"] == "2")
    part1("Table 3 rows: unseen attacks vs benign", lambda x: x["table"] == "3")
    part1("Table 4 rows: TimesNet (seed 0) and simple baselines, T = 32", lambda x: x["table"] == "4")
    part1("Simple baselines at T = 5 (quoted in the text)", lambda x: x["table"].startswith("4 (T=5"))

    L += ["## Part 2: paired AUROC differences against F2MD and the kinematic residual (GridSybil)", ""]
    L.append("Difference = AUROC(row) - AUROC(reference) on the same windows; raw and length-matched (Eq. (1)); [CI] = paired "
             "cluster-bootstrap 95% interval (same replicates for both members, seed mean for multi-seed rows); P(<0) = share of "
             "replicates with a negative difference. Windows: the row's test windows that the reference scores. One-class, "
             "masked-AE, TimesNet and simple-baseline rows share the reference's exact test windows; the unlabeled and "
             "supervised rows use all/T<T>_benign_grid test windows, and every one of them is also an all/T<T>_benign test "
             "window scored by F2MD (column 'Windows'), so no window is dropped. Length only (-n) has length-matched AUROC "
             "0.5 by construction, so its length-matched difference is not meaningful.")
    L.append("")
    for t in (32, 5):
        L.append(f"### T = {t}")
        L.append("")
        L.append("| Row | Supervision | Windows (pos / neg) | Row AUROC raw / LM | vs F2MD raw [CI], P(<0) | vs F2MD LM [CI], P(<0) | vs residual raw [CI], P(<0) | vs residual LM [CI], P(<0) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, p in pairs.items():
            if p["t"] != t:
                continue
            c = p["comparisons"]
            sup = r["supervision"][p["model"]]

            def cell(name):
                x = c[name]
                return f"{sd(x['diff'])} {cint(x['ci95'])}, {x['share_reps_below_0']:.3f}"

            L.append(
                f"| {p['label']} | {sup} | {p['n_pos']:,} / {p['n_neg']:,} | {f(p['row_auroc_raw_seed_mean'])} / {f(p['row_auroc_lm_seed_mean'])} | "
                f"{cell('vs_f2md_raw')} | {cell('vs_f2md_lm')} | {cell('vs_residual_raw')} | {cell('vs_residual_lm')} |"
            )
        ref = next(p for p in pairs.values() if p["t"] == t and p["model"] == "oc_convae")["comparisons"]
        L.append("")
        L.append(f"References on the one-class test windows: F2MD raw {f(ref['vs_f2md_raw']['reference'])}, LM {f(ref['vs_f2md_lm']['reference'])}; "
                 f"residual raw {f(ref['vs_residual_raw']['reference'])}, LM {f(ref['vs_residual_lm']['reference'])}.")
        L.append("")
    L += ["## Notes per row", ""]
    seen = set()
    for x in rows.values():
        for n in x["notes"]:
            if n not in seen:
                seen.add(n)
                L.append(f"* {n}")
    L.append("")
    (HERE / "results.md").write_text("\n".join(L))
    print(f"wrote {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
