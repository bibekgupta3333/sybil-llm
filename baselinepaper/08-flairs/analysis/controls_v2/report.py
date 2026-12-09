"""Merges parts/controls.json into results.json, checks it against the paper's Tables 2-4, writes results.md.

Run from the repo root after `knn_convae.py` and `controls.py`:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/controls_v2/report.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-3  # paper values are rounded to 3 dp; a few stored seed-0 values are 3-4 dp notebook printouts

NAMES = {
    "oc_convae": "One-class ConvAE",
    "oc_convae_knn": "One-class ConvAE z (new)",
    "mae_mlp": "Masked AE TabMlp",
    "mae_resnet": "Masked AE TabResnet",
    "unl_convae": "Unlabelled ConvAE",
    "sup_convae": "Supervised ConvAE",
    "timesnet_pt": "TimesNet pretrained",
    "timesnet_ri": "TimesNet random-init",
}
SCORE_NAMES = {"reconstruction": "recon", "recon": "recon", "mahalanobis": "Mahal.", "masked_recon": "masked recon", "prob": "head", "error": "recon", "knn_k5": "kNN-5"}

# Paper values (main.tex Tables 2, 3, 4): (model, score, T, attack) -> {metric: value}; metric raw / lm / lsm.
G = "GridSybil"
EXPECTED: dict = {}


def _put(model, score, t, attack, **kv):
    EXPECTED.setdefault((model, score, t, attack), {}).update(kv)


for t, raw, lm in zip((64, 48, 32, 20, 10, 5), (0.657, 0.682, 0.734, 0.756, 0.759, 0.782), (0.659, 0.688, 0.740, 0.760, 0.750, 0.776)):
    _put("oc_convae", "reconstruction", t, G, raw=raw, lm=lm)
for t, v in zip((64, 48, 32, 20, 10, 5), (0.322, 0.446, 0.505, 0.540, 0.616, 0.608)):
    _put("oc_convae", "mahalanobis", t, G, raw=v)
for t, v in zip((64, 48, 32, 20, 10, 5), (0.531, 0.607, 0.657, 0.667, 0.668, 0.653)):
    _put("mae_mlp", "masked_recon", t, G, raw=v)
for t, raw, lm in zip((64, 48, 32, 20, 10, 5), (0.595, 0.650, 0.696, 0.707, 0.693, 0.685), (0.578, 0.640, 0.678, 0.692, 0.681, 0.677)):
    _put("mae_resnet", "masked_recon", t, G, raw=raw, lm=lm)
for t, r, m in zip((64, 48, 32, 20, 10, 5), (0.482, 0.485, 0.612, 0.619, 0.636, 0.643), (0.340, 0.333, 0.421, 0.468, 0.530, 0.580)):
    _put("unl_convae", "recon", t, G, raw=r)
    _put("unl_convae", "mahalanobis", t, G, raw=m)
_put("sup_convae", "prob", 64, G, raw=0.928)
_put("sup_convae", "prob", 32, G, raw=0.929)
_put("sup_convae", "error", 64, G, raw=0.481)
_put("sup_convae", "error", 32, G, raw=0.597)
# Table 3 (T32, T5)
T3 = {
    "DataReplay": {"oc_r": (0.387, 0.664), "oc_r_lm": (0.509, 0.583), "oc_r_lsm": (0.500, 0.415), "oc_m": (0.342, 0.754), "mlp": (0.693, 0.750), "mlp_lm": (0.490, 0.457), "res": (0.695, 0.749), "res_lm": (0.559, 0.471), "res_lsm": (0.547, 0.370), "sup": 0.849, "sup_lm": 0.608},
    "DoSRandom": {"oc_r": (0.967, 0.991), "oc_r_lm": (0.988, 0.997), "oc_r_lsm": (0.992, 0.995), "oc_m": (0.884, 0.936), "mlp": (0.988, 0.990), "mlp_lm": (0.970, 0.960), "res": (0.994, 0.993), "res_lm": (0.988, 0.968), "res_lsm": (0.991, 0.972), "sup": 0.727, "sup_lm": 0.333},
    "DoSDisruptive": {"oc_r": (0.598, 0.792), "oc_r_lm": (0.716, 0.764), "oc_r_lsm": (0.717, 0.649), "oc_m": (0.587, 0.878), "mlp": (0.851, 0.887), "mlp_lm": (0.679, 0.655), "res": (0.859, 0.886), "res_lm": (0.734, 0.667), "res_lsm": (0.732, 0.602), "sup": 0.858, "sup_lm": 0.608},
}
for a, d in T3.items():
    for i, t in enumerate((32, 5)):
        _put("oc_convae", "reconstruction", t, a, raw=d["oc_r"][i], lm=d["oc_r_lm"][i], lsm=d["oc_r_lsm"][i])
        _put("oc_convae", "mahalanobis", t, a, raw=d["oc_m"][i])
        _put("mae_mlp", "masked_recon", t, a, raw=d["mlp"][i], lm=d["mlp_lm"][i])
        _put("mae_resnet", "masked_recon", t, a, raw=d["res"][i], lm=d["res_lm"][i], lsm=d["res_lsm"][i])
    _put("sup_convae", "prob", 32, a, raw=d["sup"], lm=d["sup_lm"])
# Table 4 (TimesNet, seed 0)
T4 = {
    ("timesnet_pt", "knn_k5"): ((0.886, 0.875), (0.840, 0.777), (0.971, 0.966), (0.859, 0.829)),
    ("timesnet_pt", "mahalanobis"): ((0.880, 0.846), (0.946, 0.579), (0.960, 0.523), (0.954, 0.477)),
    ("timesnet_ri", "knn_k5"): ((0.839, 0.836), (0.867, 0.780), (0.993, 0.989), (0.903, 0.848)),
    ("timesnet_ri", "mahalanobis"): ((0.673, 0.642), (0.944, 0.620), (0.995, 0.951), (0.982, 0.764)),
}
for (m, s), vals in T4.items():
    for a, (raw, lm) in zip(("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"), vals):
        _put(m, s, 32, a, raw=raw, lm=lm)
LENGTH_ONLY = {(32, "GridSybil"): 0.559, (5, "GridSybil"): 0.517, (32, "DataReplay"): 0.952, (5, "DataReplay"): 0.941, (32, "DoSRandom"): 0.967, (5, "DoSRandom"): 0.969, (32, "DoSDisruptive"): 0.967, (5, "DoSDisruptive"): 0.969}


CAVEATS = """## Caveats

- Side analysis of saved scores (plus inference of existing ConvAE checkpoints for D); no model was trained, no split
  or label changed, nothing under `data/` read or written. Not a thesis result (RULE 1).
- TimesNet rows are one seed (seed 0); their "± sd" is absent and their CIs cover test-vehicle resampling only, not
  training variance. ConvAE / masked-AE CIs resample vehicles for the seed-mean (seed variance enters only through the
  mean of four fixed seeds).
- Cluster bootstrap: unit = sender vehicle key, pooled over benign and attack windows; windows of one receiver from
  several senders are not clustered together, so dependence through the receiver is not captured.
- A: per-bin AUROCs in bins with few windows of one class (e.g. DataReplay n = 9–31: 73 attack windows; DoS n = 4–8:
  ~520) are noisy; no CI is given per bin. Balanced and benign-weighted combinations are alternatives offered for the
  reviewer's point, not a pre-registered metric.
- B: the base model uses one-hot n plus an additive link-start flag (no n × start interaction); the score enters as a
  cubic B-spline of its pooled rank, additively (no score × length interaction), so B is a lower bound on what the
  score adds under richer models. The bootstrap holds the out-of-fold predictions fixed (no refitting per replicate),
  so CIs omit fitting variance. The ranks are computed on the pooled test windows of the pair (label-free). The base
  model is identical across seeds (same windows); its "sd 0" is by construction.
- C: ghost / own-track rests on the pseudonym-pattern rule of `audit/ghost_audit.py` (ground truth confirms it only in
  1416). Supervised and unlabelled rows use their own (T32_benign_grid / T64 / T48) test sets, so they are not on the
  same positives as the one-class rows. Supervised T48 / T20 / T10 / T5 have no per-window score files and are not
  included (would need checkpoint re-scoring).
- D: kNN-5 uses TimesNet's exact scorer class and bank rows, on the 16-d ConvAE bottleneck z (TimesNet: 128-d pooled
  embedding). Cosine distance ignores the norm of z; Euclidean kNN and other K / bank sizes were not tried (K = 10, 20
  are in `knn_scores/` and `results.json`).
"""


def mean(summary: dict, part: str, key: str):
    v = summary.get(part, {}).get(key)
    return None if v is None else v["mean"]


def sd(summary: dict, part: str, key: str):
    v = summary.get(part, {}).get(key)
    return None if v is None else v["sd"]


def reproduction(cells: dict) -> dict:
    rows = []
    for key, cell in cells.items():
        k = (cell["model"], cell["score"], cell["T"], cell["attack"])
        exp = EXPECTED.get(k)
        if not exp:
            continue
        s = cell["summary"]
        ours = {
            "raw": mean(s, "A", "raw") if "A" in s else mean(s, "C", "all.raw"),
            "lm": mean(s, "A", "combined.eq1_attack_weighted") if "A" in s else mean(s, "C", "all.length_matched"),
            "lsm": mean(s, "A", "length_start_matched"),
        }
        for metric, v in exp.items():
            o = ours[metric]
            rows.append({"cell": key, "metric": metric, "paper": v, "ours": o, "abs_diff": None if o is None else abs(o - v), "ok": o is not None and abs(o - v) <= TOL})
        lo = LENGTH_ONLY.get((cell["T"], cell["attack"]))
        if lo is not None and cell["input"] == "all/T32_benign":
            rows.append({"cell": key, "metric": "length_only", "paper": lo, "ours": cell["length_only"], "abs_diff": abs(cell["length_only"] - lo), "ok": abs(cell["length_only"] - lo) <= TOL})
    bad = [r for r in rows if not r["ok"]]
    return {"n": len(rows), "failed": bad, "max_abs_diff": max(r["abs_diff"] for r in rows if r["abs_diff"] is not None), "tolerance": TOL, "rows": rows}


def f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def pm(s, part, key, nd=3):
    m, d = mean(s, part, key), sd(s, part, key)
    if m is None:
        return "–"
    return f"{m:.{nd}f}" if d is None else f"{m:.{nd}f} ± {d:.{nd}f}"


def cis(c: dict, nd=3) -> str:
    return f"[{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def label(cell: dict) -> str:
    return f"{NAMES[cell['model']]} {SCORE_NAMES[cell['score']]}"


def table_a(cells: dict) -> list[str]:
    out = []
    for attack in ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"):
        sel = [c for c in cells.values() if c["attack"] == attack and "A" in c]
        out += [f"\n### A. {attack}: matched AUROC under different stratum weights\n",
                "| Model / score | T | seeds | raw | Eq. (1) LM [95% CI] | n=1 weight share | LM n ≥ 2 [CI] | LM n ≥ 4 | benign-weighted [CI] | balanced [CI] | len × start | len × start, n ≥ 2 | length only |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in sel:
            s, b = c["summary"], c["A"]["bootstrap_ci_seed_mean"]
            out.append(
                f"| {label(c)} | {c['T']} | {len(c['seeds'])} | {pm(s, 'A', 'raw')} | {pm(s, 'A', 'combined.eq1_attack_weighted')} {cis(b['eq1_attack_weighted'])} | "
                f"{f(mean(s, 'A', 'combined.n1_weight_share_eq1'))} | {pm(s, 'A', 'combined.eq1_n_ge_2')} {cis(b['eq1_n_ge_2'])} | {pm(s, 'A', 'combined.eq1_n_ge_4')} | "
                f"{pm(s, 'A', 'combined.benign_weighted')} {cis(b['benign_weighted'])} | {pm(s, 'A', 'combined.balanced')} {cis(b['balanced'])} | {pm(s, 'A', 'length_start_matched')} | {pm(s, 'A', 'length_start_matched_n_ge_2')} | {f(c['length_only'])} |"
            )
        out += [f"\n### A. {attack}: per-bin counts and AUROC inside the bin, length-matched (length × link-start matched), mean over seeds\n"]
        ref = next((c for c in sel), None)
        if ref is None:
            continue
        bins_t = {}
        for c in sel:
            bins_t.setdefault(c["T"], list(c["A"]["per_seed"][str(c["seeds"][0])]["bins"]))
        for t, bins in sorted(bins_t.items(), reverse=True):
            c0 = next(c for c in sel if c["T"] == t)
            bb = c0["A"]["per_seed"][str(c0["seeds"][0])]["bins"]
            out.append(f"T = {t}, counts (attack / benign): " + "; ".join(f"n = {k}: {bb[k]['attack']:,} / {bb[k]['benign']:,} (Eq. 1 share {bb[k]['eq1_weight_share']:.3f})" for k in bins) + "\n")
            out += ["| Model / score | " + " | ".join(f"n = {k}" for k in bins) + " |", "|---" * (len(bins) + 1) + "|"]
            for c in sel:
                if c["T"] != t:
                    continue
                s = c["summary"]
                out.append(f"| {label(c)} | " + " | ".join(f"{pm(s, 'A', f'bins.{k}.auroc_lm')} ({f(mean(s, 'A', f'bins.{k}.auroc_lsm'))})" for k in bins) + " |")
            out.append("")
    return out


def table_b(cells: dict) -> list[str]:
    out = ["| Model / score | T | attack | seeds | OOF AUROC base (n, start) | OOF AUROC + score | Δ AUROC [95% CI] | log-loss base | log-loss + score | log-loss reduction (nats / window) [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells.values():
        if "B" not in c:
            continue
        s, b = c["summary"], c["B"]["bootstrap_ci_seed_mean"]
        out.append(
            f"| {label(c)} | {c['T']} | {c['attack']} | {len(c['seeds'])} | {pm(s, 'B', 'auroc_base')} | {pm(s, 'B', 'auroc_full')} | {pm(s, 'B', 'delta_auroc')} {cis(b['delta_auroc'])} | "
            f"{pm(s, 'B', 'logloss_base', 4)} | {pm(s, 'B', 'logloss_full', 4)} | {pm(s, 'B', 'logloss_reduction', 4)} {cis(b['logloss_reduction'], 4)} |"
        )
    return out


def table_c(cells: dict) -> list[str]:
    out = ["| Model / score | T | input | seeds | ghost / own windows | all raw | ghost raw [95% CI] | ghost LM | own-track raw [95% CI] | own-track LM | length only all / ghost / own |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = list(NAMES)
    sel = sorted((c for c in cells.values() if "C" in c), key=lambda c: (order.index(c["model"]), c["score"], -c["T"]))
    for c in sel:
        s, b, lo = c["summary"], c["C"]["bootstrap_ci_seed_mean_raw"], c["C"]["length_only"]
        out.append(
            f"| {label(c)} | {c['T']} | {c['input']} | {len(c['seeds'])} | {c['C']['n_ghost']:,} / {c['C']['n_own_track']:,} | {pm(s, 'C', 'all.raw')} | {pm(s, 'C', 'ghost.raw')} {cis(b['ghost'])} | "
            f"{pm(s, 'C', 'ghost.length_matched')} | {pm(s, 'C', 'own_track.raw')} {cis(b['own_track'])} | {pm(s, 'C', 'own_track.length_matched')} | {f(lo['all'])} / {f(lo['ghost'])} / {f(lo['own_track'])} |"
        )
    return out


def table_d(cells: dict) -> list[str]:
    out = ["| Score (T = 32) | seeds | GridSybil raw | GridSybil LM | DataReplay raw / LM | DoSRandom raw / LM | DoSDisruptive raw / LM |", "|---|---|---|---|---|---|---|"]
    rows = [("oc_convae_knn", "knn_k5"), ("oc_convae", "reconstruction"), ("oc_convae", "mahalanobis"), ("timesnet_pt", "knn_k5"), ("timesnet_ri", "knn_k5")]
    for m, sc in rows:
        cs = {a: cells.get(f"{m}|{sc}|T32|{a}") for a in ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive")}
        if cs["GridSybil"] is None:
            continue
        g = cs["GridSybil"]["summary"]
        parts = [f"{pm(cs[a]['summary'], 'A', 'raw')} / {pm(cs[a]['summary'], 'A', 'combined.eq1_attack_weighted')}" for a in ("DataReplay", "DoSRandom", "DoSDisruptive")]
        lm_ci = cis(cs["GridSybil"]["A"]["bootstrap_ci_seed_mean"]["eq1_attack_weighted"])
        out.append(f"| {label(cs['GridSybil'])} | {len(cs['GridSybil']['seeds'])} | {pm(g, 'A', 'raw')} | {pm(g, 'A', 'combined.eq1_attack_weighted')} {lm_ci} | " + " | ".join(parts) + " |")
    return out


def main() -> None:
    parts = json.loads((HERE / "parts/controls.json").read_text())
    cells = parts["cells"]
    extra = HERE / "parts/controls_knn.json"
    if extra.exists():
        cells.update(json.loads(extra.read_text())["cells"])
    rep = reproduction(cells)
    knn_prov = {p.name: json.loads(p.read_text()) for p in sorted((HERE / "knn_scores").glob("seed*_provenance.json"))}
    prov = {
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "git_dirty_paths_outside_this_folder": [l for l in subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines() if "controls_v2" not in l],
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": __import__("sklearn").__version__,
        "platform": platform.platform(),
        "bootstrap": {"reps": parts["reps"], "seed": parts["bootstrap_seed"], "unit": "sender vehicle key <group>:<sender> parsed from the window id", "interval": "percentile 2.5 / 97.5 of the seed-mean statistic"},
        "cv": {"folds": 5, "splitter": "sklearn StratifiedGroupKFold(shuffle=True, random_state=20261205), groups = sender vehicle"},
        "knn_scoring": knn_prov,
        "inputs": {
            "oc_convae T32/T20/T10/T5": "baselinepaper/08-flairs/analysis/oneclass_rescore/T<T>/seed<k>/scores.npz",
            "oc_convae T48": "task/autoencoder_benign_t48/runs/seed<k>/scores/",
            "oc_convae T64": "task/encoder/runs/ae-seed<k>/scores_test.npz",
            "oc_convae_knn T32": "baselinepaper/08-flairs/analysis/controls_v2/knn_scores/seed<k>.npz (knn_convae.py; checkpoints task/autoencoder_benign_t32/runs/seed<k>/best.pt)",
            "masked AE": "task/masked_autoencoder/runs/{mlp,resnet}/T<T>-seed<k>/scores/*.npz (T64 labels: src/data/encoder_input/benign_gridsybil/T64/test info)",
            "unlabelled ConvAE": "loaders of other_rescore/controls.py (UnlabelledRun): task/autoencoder_t64, task/autoencoder (mahalanobis_eval), task/autoencoder_t{32,20,10,5}",
            "supervised ConvAE T32": "baselinepaper/08-flairs/analysis/other_rescore/scores/supervised_t32_seed<k>.npz + supervised_t32_ids.npz; labels all/T32_benign_grid/test info",
            "supervised ConvAE T64": "task/autoencoder_st_t64/runs/seed<k>/test_scores.npz",
            "TimesNet": "src/runs/evaluation/all/T32_benign/model-t32b-seed0{,-random-init}/scores/*.npz",
            "ghost flags": "baselinepaper/08-flairs/analysis/audit/ghost_flags_*.npz (+ id rule audit/ghost_audit.GenuinePseudonyms.is_genuine)",
        },
        "seeds": "0-3 for every ConvAE / masked AE cell; TimesNet seed 0 only",
    }
    results = {"_meta": {"provenance": prov, "definitions": __import__("controls").__doc__}, "reproduction_check": rep, "cells": cells}
    (HERE / "results.json").write_text(json.dumps(results, indent=1, default=float))
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    md = ["# Reviewer controls v2 (A–D)\n", "Generated by `report.py` from `parts/controls.json` (`controls.py`) and `knn_scores/` (`knn_convae.py`). Side analysis of baseline models, not a thesis result (RULE 1); no training, no split change, nothing under `data/` touched. Definitions: docstring of `controls.py` (repeated in `results.json` `_meta`). Mean ± sample sd over seeds 0–3 (TimesNet: seed 0 only); CIs = vehicle-cluster bootstrap of the seed-mean (1000 replicates, seed 20261205).\n"]
    md += [f"## Reproduction check\n\n{rep['n']} paper values (Tables 2–4 + length only) compared with this re-computation: {len(rep['failed'])} outside ±{TOL}; max |Δ| = {rep['max_abs_diff']:.4f}.\n"]
    if rep["failed"]:
        md += ["| cell | metric | paper | ours |", "|---|---|---|---|"] + [f"| {r['cell']} | {r['metric']} | {r['paper']} | {f(r['ours'], 4)} |" for r in rep["failed"]]
    md += ["\n## A. Length strata\n"] + table_a(cells)
    md += ["\n## B. Incremental value over length + link start (cross-fitted logistic regression)\n"] + table_b(cells)
    md += ["\n## C. GridSybil ghost vs own-track positives\n"] + table_c(cells)
    md += ["\n## D. kNN-5 on the one-class ConvAE latent (T = 32)\n"] + table_d(cells)
    reading = HERE / "reading.md"
    if reading.exists():
        md += ["\n" + reading.read_text()]
    md += ["\n" + CAVEATS]
    (HERE / "results.md").write_text("\n".join(md) + "\n")
    print(f"reproduction: {rep['n']} values, {len(rep['failed'])} failed, max |diff| {rep['max_abs_diff']:.5f}")
    for r in rep["failed"]:
        print("  FAILED", r["cell"], r["metric"], r["paper"], r["ours"])


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
