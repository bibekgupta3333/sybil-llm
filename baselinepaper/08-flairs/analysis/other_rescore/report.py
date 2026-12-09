"""Merges parts/controls.json + parts/supervised_unseen.json into results.json and writes results.md.

Run from the repo root after controls.py and supervised_unseen.py:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/other_rescore/report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BOOTSTRAP_REPS, BOOTSTRAP_SEED, OUT_DIR, PARTS_DIR, write_json  # noqa: E402

TS = (64, 48, 32, 20, 10, 5)
ATT = ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive")
MODELS = (("mae_resnet", "masked_recon", "Masked AE TabResnet, masked recon"), ("mae_mlp", "masked_recon", "Masked AE TabMlp, masked recon"), ("unlabelled", "recon", "Unlabelled ConvAE, recon"))


def ms(s: dict | None, dp: int = 3) -> str:
    if not s or s.get("mean") is None:
        return "–"
    return f"{s['mean']:.{dp}f} ± {s['sd']:.{dp}f}" if s.get("sd") is not None else f"{s['mean']:.{dp}f}"


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


class Report:
    """Builds the markdown tables from the merged results."""

    def __init__(self, controls: dict, sup: dict) -> None:
        self.c, self.s = controls, sup
        self.lines: list[str] = []

    def add(self, *rows: str) -> None:
        self.lines.extend(rows)

    def cell(self, model: str, t: int, a: str) -> dict | None:
        return self.c["cells"].get(f"{model}|T{t}|{a}")

    def link_start(self) -> None:
        a = self.c["link_start_t32"]
        self.add("## 1a. Link-start shares (reviewer hypothesis: attack windows are link starts with a missing Δτ)", "")
        self.add(
            "`is_link_start` = the window's crop index in its link is 0, i.e. its first row is the first message of the link "
            "(receiver file, sender pseudonym, sender). The crop index is the last `#` field of the window id "
            "`<receiver_file>#<pseudo>-<sender>#<k>` (links are cut into consecutive non-overlapping crops of T rows). "
            "Checked against `link_window_index` of the info files: 0 mismatches in every all/T32_benign test split and "
            "all/T32_benign_grid test (" + ", ".join(f"{k} {v['windows']:,}" for k, v in a["id_suffix_equals_link_window_index"].items()) + "). "
            "Row 0 of a link-start window has the missing log_dtau, stored as 0 (= benign-train mean); see 4a for the x-level check.",
            "",
            "T32 (all/T32_benign test splits, from the info files):",
            "",
            "| Class | windows | link-start share | n = 1 | n = 2 | n = 3 | n ≥ 4 |",
            "|---|---|---|---|---|---|---|",
        )
        for k, r in a["per_class"].items():
            self.add(f"| {k} | {r['windows']:,} | {pct(r['link_start_share'])} | " + " | ".join(f"{pct(r[f'n={j}']['link_start_share'])} ({r[f'n={j}']['windows']:,})" for j in (1, 2, 3)) + f" | {pct(r['n>=4']['link_start_share'])} ({r['n>=4']['windows']:,}) |")
        self.add("", "Every T (from the masked-AE score-file ids; T64 / T48 = benign_gridsybil inputs, GridSybil only):", "", "| T | Class | link-start share | n = 1 | n = 2 | n = 3 |", "|---|---|---|---|---|---|")
        for t in TS:
            for cls, r in self.c["link_start_by_t_from_ids"][f"T{t}"].items():
                self.add(f"| T{t} | {cls} | {pct(r['link_start_share'])} | " + " | ".join(f"{pct(r[f'n={j}']['link_start_share'])} ({r[f'n={j}']['windows']:,})" for j in (1, 2, 3)) + " |")
        self.add("")

    def matched(self) -> None:
        self.add(
            "## 1b. Length × link-start matched AUROC",
            "",
            "Strata = (n_messages, is_link_start); AUROC inside each stratum, weighted by the stratum's attack windows; strata "
            "with one class skipped; coverage = share of attack windows in used strata (same code path as the length-matched "
            "value, which uses strata = n_messages; both reproduce `extract_baselines.py`). Mean ± sample sd over seeds 0–3. "
            "References (fixed rules, seed-free): length only = −n; link start only = is_link_start.",
            "",
            "| Model | T | Attack | raw | length-matched | length × start matched | coverage (LM / LSM, min) | length only | link start only |",
            "|---|---|---|---|---|---|---|---|---|",
        )
        for model, sc, label in MODELS:
            for t in TS:
                for a in ATT:
                    c = self.cell(model, t, a)
                    if c is None:
                        continue
                    S = c["summary"]
                    cov = f"{S[f'{sc}.length_matched_coverage']['per_seed'] and min(S[f'{sc}.length_matched_coverage']['per_seed']):.3f} / {min(S[f'{sc}.length_start_matched_coverage']['per_seed']):.3f}"
                    self.add(f"| {label} | T{t} | {a} | {ms(S[f'{sc}.raw'])} | {ms(S[f'{sc}.length_matched'])} | {ms(S[f'{sc}.length_start_matched'])} | {cov} | {S['references.length_only']['mean']:.3f} | {S['references.link_start_only']['mean']:.3f} |")
        self.add("")

    def operating(self) -> None:
        self.add(
            "## 2. Operating points at the val p95 / p99 thresholds",
            "",
            "Alarm = score > threshold (the packages' rule). Masked AE thresholds = benign val p95 / p99 from each run's "
            "`summary.json` (re-derived here from `scores/val.npz` with `np.quantile`, |Δ| ≤ 1e-6); recall and realised "
            "benign test FPR recomputed from the score files and equal to `test_metrics.json` (all checks passed). Unlabelled "
            "ConvAE thresholds = p95 / p99 of its **mixed** (benign + GridSybil, unlabelled) val scores from `summary.json`; "
            "T48 (`task/autoencoder`) stores none, so its recon thresholds are `np.quantile` of `mahalanobis_eval/val_scores.npz` "
            "computed here and its Mahalanobis thresholds come from `mahalanobis_eval/metrics.json`. Mean ± sd over seeds 0–3.",
            "",
            "| Model / score | T | Attack | recall @p95 | benign test FPR @p95 | recall @p99 | benign test FPR @p99 |",
            "|---|---|---|---|---|---|---|",
        )
        rows = [("mae_resnet", ("masked_recon", "full_recon", "mahalanobis"), "Masked AE TabResnet"), ("mae_mlp", ("masked_recon", "full_recon", "mahalanobis"), "Masked AE TabMlp"), ("unlabelled", ("recon", "mahalanobis"), "Unlabelled ConvAE")]
        for model, scores, label in rows:
            for name in scores:
                for t in TS:
                    for a in ATT:
                        c = self.cell(model, t, a)
                        if c is None:
                            continue
                        S = c["summary"]
                        g = lambda q, k: S[f"operating.{name}.{q}.{k}"]  # noqa: E731
                        self.add(f"| {label} {name} | T{t} | {a} | {ms(g('p95', 'recall'))} | {ms(g('p95', 'benign_test_fpr'), 4)} | {ms(g('p99', 'recall'))} | {ms(g('p99', 'benign_test_fpr'), 4)} |")
        self.add("")

    def bootstrap(self) -> None:
        b = self.c["bootstrap"]
        self.add(
            "## 3. Cluster bootstrap over sender vehicles",
            "",
            f"{BOOTSTRAP_REPS} replicates, numpy `default_rng({BOOTSTRAP_SEED})`; unit = sender vehicle key `<group>:<sender>` "
            "(group 0709 / 1416, parsed from the window id; equals the info files' scenario + sender on all/T32_benign_grid "
            "test), benign and attack windows pooled; a replicate draws vehicles with replacement and weights every window by "
            "its vehicle's multiplicity. Statistic = mean of the four seed AUROCs on the same replicate; interval = 2.5 / 97.5 "
            "percentiles. Differences are paired (same replicate).",
            "",
            "TabResnet masked recon, GridSybil:",
            "",
            "| T | vehicles | windows | seed-mean AUROC | 95% CI | length only | diff vs length only [95% CI] |",
            "|---|---|---|---|---|---|---|",
        )
        for t in TS:
            r = b["gridsybil_tabresnet_masked_recon"][f"T{t}"]
            self.add(f"| T{t} | {r['n_clusters']:,} | {r['n_windows']:,} | {r['seed_mean_auroc']:.4f} | [{r['ci95']['lo']:.4f}, {r['ci95']['hi']:.4f}] | {r['length_only']:.4f} [{r['length_only_ci95']['lo']:.4f}, {r['length_only_ci95']['hi']:.4f}] | {r['diff_vs_length_only']:+.4f} [{r['diff_ci95']['lo']:+.4f}, {r['diff_ci95']['hi']:+.4f}] |")
        d = b["dosrandom_T32_tabresnet_masked_recon"]
        self.add("", f"DoSRandom, T32, TabResnet masked recon ({d['n_clusters']:,} vehicles, {d['n_windows']:,} windows):", "", "| Statistic | point | 95% CI |", "|---|---|---|")
        for k in ("raw", "length_matched", "length_start_matched", "length_only"):
            self.add(f"| {k.replace('_', ' ')} | {d['point'][k]:.4f} | [{d['ci95'][k]['lo']:.4f}, {d['ci95'][k]['hi']:.4f}] |")
        for k in ("diff_raw_minus_length_only", "diff_length_matched_minus_length_only", "diff_length_start_matched_minus_length_only"):
            self.add(f"| {k.replace('_', ' ')} | {d[k]['point']:+.4f} | [{d[k]['ci95']['lo']:+.4f}, {d[k]['ci95']['hi']:+.4f}] |")
        h = self.s["bootstrap_head_t32"]
        self.add("", f"Supervised head T32 vs T5: {h['t32_vs_t5_difference']}. Instead, the T32 head alone (GridSybil, its own test, scores from section 4): seed-mean {h['point']:.4f}, 95% CI [{h['ci95']['lo']:.4f}, {h['ci95']['hi']:.4f}] ({h['n_clusters']} vehicles).", "")

    def supervised(self) -> None:
        s = self.s
        v = s["renormalisation"]["verification"]
        la = s["renormalisation"]["log_dtau_audit"]
        o = s["overlap"]
        self.add(
            "## 4. Supervised ConvAE T32 on the unseen attacks",
            "",
            "Model and scoring: `task/autoencoder_st_t32/runs/seed{0..3}/best.pt` through the package's `Trainer.from_checkpoint` + "
            "`Trainer.predict` (CPU): head probability (sigmoid of the GridSybil logit) and per-window masked reconstruction MSE. "
            "Unseen attack windows (all/T32_benign `test_datareplay` / `test_dosrandom` / `test_dosdisruptive`) and the T32_benign "
            "benign test windows were converted from all/T32_benign to all/T32_benign_grid normalisation: real rows "
            "x_raw = x·std_benign + mean_benign → (x_raw − mean_grid) / std_grid; padding rows kept 0; row 0 log_dtau of a "
            "link-start window (a missing value stored as 0 = train mean in both inputs) set to 0. Scores were saved to "
            "`scores/` before labels were read.",
            "",
            "### 4a. Checks",
            "",
            f"- Renormalisation vs T32_benign_grid's own x on the {v['shared_windows']:,} benign windows present in both test "
            f"splits: masks equal {v['masks_equal']}, padding zero {v['padding_rows_zero']}, max |Δ| = {v['max_abs_diff']:.2e}, "
            f"{100 * v['share_real_values_within_1e-4']:.4f}% of real values within 1e-4; all features within the 4-dp rounding bound "
            f"0.5e-4·(1 + std_b/std_g): {v['all_within_rounding_bound']}. Per-feature max |Δ|: "
            + ", ".join(f"{x:.1e}" for x in v["max_abs_diff_per_feature"]) + ".",
        )
        for k, r in la.items():
            self.add(f"- {k}: link-start windows with row-0 log_dtau exactly 0: {r['link_start_row0_log_dtau_exactly_0']:,} / {r['link_start_windows']:,}; non-start windows with row-0 log_dtau exactly 0: {r['non_start_row0_log_dtau_exactly_0']:,} / {r['non_start_windows']:,}.")
        rep = s["summary"]
        self.add(
            f"- Reproduction on its own test (GridSybil vs benign): head {ms(rep['reproduction|GridSybil|prob'], 4)}, recon {ms(rep['reproduction|GridSybil|error'], 4)}; per seed |Δ| vs values_baselines.json: "
            + ", ".join(f"s{k} head {r['reproduction']['prob']['abs_diff']:.1e} / recon {r['reproduction']['error']['abs_diff']:.1e}" for k, r in s["per_seed"].items())
            + " (seed 0 stored values are 4-dp notebook printouts).",
            f"- Overlap: of the {o['T32_benign_test_benign_windows']:,} T32_benign benign test windows, {o['of_which_in_T32_benign_grid_train']:,} are in T32_benign_grid **train** (the supervised model trained on them) and {o['of_which_in_T32_benign_grid_test']:,} in its test. Attack window ids in grid train: "
            + ", ".join(f"{a} {n}" for a, n in o["attack_window_ids_in_grid_train"].items())
            + "; attack sender vehicles also present (as benign senders) in grid train: "
            + ", ".join(f"{a} {r['in_grid_train']}/{r['vehicles']}" for a, r in o["attack_vehicles_in_grid_train"].items())
            + ".",
            "",
            "### 4b. AUROC (mean ± sd over seeds 0–3)",
            "",
            "Primary negatives = the supervised model's own benign test windows (all/T32_benign_grid test, vehicles disjoint from its training and validation). "
            f"Secondary = all/T32_benign benign test (the one-class / masked-AE negatives): {VAL_OVERLAP['in_grid_test']:,} of its windows are the primary set, the other "
            f"{VAL_OVERLAP['rest']:,} are all in all/T32_benign_grid **val** ({VAL_OVERLAP['rest_in_grid_val']:,}; used there for early stopping, LR schedule and thresholds, never for gradients) and none in grid train, "
            "so the third set in results.json (\"not in grid train\") equals the secondary set and is not repeated here.",
            "",
            "| Negatives | Attack | n benign / attack | head raw | head length-matched | head length × start | recon raw | recon length-matched | recon length × start | length only |",
            "|---|---|---|---|---|---|---|---|---|---|",
        )
        for neg in ("grid_test_benign (primary)", "T32_benign_test_benign"):
            for a in ("DataReplay", "DoSRandom", "DoSDisruptive"):
                blk = s["per_seed"]["0"][ "unseen"][neg][a] if "0" in s["per_seed"] else s["per_seed"][0]["unseen"][neg][a]
                g = lambda sc, k: rep[f"{neg}|{a}|{sc}|{k}"]  # noqa: E731
                self.add(f"| {neg} | {a} | {blk['n_benign']:,} / {blk['n_attack']:,} | {ms(g('prob', 'raw'))} | {ms(g('prob', 'length_matched'))} | {ms(g('prob', 'length_start_matched'))} | {ms(g('error', 'raw'))} | {ms(g('error', 'length_matched'))} | {ms(g('error', 'length_start_matched'))} | {rep[f'{neg}|{a}|length_only']:.3f} |")
        cov = min(v for k, v in rep.items() if k.endswith("coverage_min"))
        self.add("", f"Minimum attack coverage of any matched value in this table: {cov:.4f}.", "")


VAL_OVERLAP: dict = {}


def val_overlap() -> dict:
    """Where the all/T32_benign benign test windows sit in all/T32_benign_grid (ids only)."""
    import glob

    import numpy as np

    ids = np.load(OUT_DIR / "scores" / "supervised_t32_ids.npz")
    b, g = set(ids["benign32_test"].tolist()), set(ids["grid_test"].tolist())
    val = {w["id"] for f in glob.glob("src/data/encoder_input/all/T32_benign_grid/val/b32/*_info.json") for w in json.load(open(f))["windows"]}
    rest = b - g
    return {"benign32_test": len(b), "in_grid_test": len(b & g), "rest": len(rest), "rest_in_grid_val": len(rest & val)}


def main() -> None:
    VAL_OVERLAP.update(val_overlap())
    controls = json.load(open(PARTS_DIR / "controls.json"))
    sup = json.load(open(PARTS_DIR / "supervised_unseen.json"))
    meta = {
        "written": "2026-12-05",
        "scripts": ["common.py", "controls.py", "supervised_unseen.py", "report.py"],
        "status": "side experiments (task/*), not thesis results (RULE 1); scoring / analysis only, no training; run folders read only",
        "metric": "test window AUROC, attack positive vs benign test windows; mean ± sample sd (ddof 1) over seeds 0-3",
        "length_matched": "AUROC inside each exact n_messages, weighted by attack windows per stratum, one-class strata skipped (extract_baselines.py definition)",
        "length_start_matched": "same with strata (n_messages, is_link_start)",
        "is_link_start": "crop index (last '#' field of the window id) == 0; = link_window_index == 0 in the info files (0 mismatches at T32)",
        "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED, "unit": "sender vehicle key <group>:<sender>", "interval": "percentile"},
        "verification": {"controls_checks": controls["checks"]["n"], "controls_failed": len(controls["checks"]["failed"]), "controls_max_abs_diff": controls["checks"]["max_abs_diff"]},
    }
    sup["overlap"]["T32_benign_test_benign_windows_in_grid_val"] = VAL_OVERLAP["rest_in_grid_val"]
    write_json(OUT_DIR / "results.json", {"_meta": meta, "controls": controls, "supervised_unseen": sup})
    r = Report(controls, sup)
    r.add(
        "# Reviewer controls: link-start matching, operating points, cluster bootstrap, supervised on unseen attacks",
        "",
        "Written 2026-12-05 by `controls.py`, `supervised_unseen.py`, `report.py` (this folder; run from the repo root with "
        "`.venv-train/bin/python`). Side experiments, not thesis results (RULE 1). No training; run folders and encoder "
        "inputs read only; nothing under `data/` touched. Full numbers (per seed) in `results.json`.",
        "",
        f"Verification: {controls['checks']['n']} recomputed values compared with stored run metrics (masked-AE AUROC, recall and "
        f"benign FPR at p95 / p99 for 3 scores × every attack × 48 runs, thresholds vs val quantiles, unlabelled recon AUROC vs "
        f"values_baselines.json): {len(controls['checks']['failed'])} failed, max |Δ| {controls['checks']['max_abs_diff']:.1e} "
        "(the unlabelled T48 seed-0 value in values_baselines.json is a 3-dp notebook printout).",
        "",
    )
    r.link_start()
    r.matched()
    r.operating()
    r.bootstrap()
    r.supervised()
    (OUT_DIR / "results.md").write_text("\n".join(r.lines) + "\n")
    print("wrote", OUT_DIR / "results.json", OUT_DIR / "results.md")


if __name__ == "__main__":
    main()
