"""AUROC of every scorer under every condition, reproduction check of the clean condition, results.json / results.md.

Reads `scores/<tag>/T<T>.npz` (`score_models.py`) and `scores/<tag>/f2md_T<T>.npz` (`f2md_perturbed.py`). Positives
= the attack's test windows, negatives = the benign test windows of the same condition (as in the paper). Under a
rotation condition the attack windows are the clean ones (inputs unchanged), except for F2MD, whose attack-window
flags are re-computed on the rotated streams.

Scorers (higher = more anomalous): length only (-n); length + link start = out-of-fold probability of a logistic
regression on [one-hot(n), link-start flag] (controls_v2 part B base model: L2, C = 100, lbfgs, 5-fold
StratifiedGroupKFold by sender vehicle, shuffle, random_state 20261205), refitted under each condition (it adapts to
the perturbed data, the frozen detectors do not); kinematic residual (mean); one-class ConvAE recon (4 model seeds,
mean of the per-seed AUROCs); TimesNet kNN-5 (T = 32, one model seed); F2MD (share of flagged messages).

Metrics: raw AUROC and length-matched AUROC = Eq. (1) (AUROC inside each exact real-row count n, weighted by the
attack windows A_n, strata with one class skipped; `RankAuc` of other_rescore/common.py). Variability: mean ± sd over
the 3 perturbation RNG seeds. CI: vehicle-cluster bootstrap (1000 replicates, seed 20261205, percentile 95%) of the
model-seed-mean statistic, on RNG seed 0 (and on clean).

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/robustness/analyze.py [--workers 6] [--reps 1000]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robust_common import (
    ANALYSIS,
    ATTACKS,
    BOOTSTRAP_SEED,
    HERE,
    LOSSES,
    RNG_SEEDS,
    ROTATIONS,
    SCORES,
    ClusterBootstrap,
    Condition,
    RankAuc,
    ci,
    write_json,
)

LR_C = 100.0
N_FOLDS = 5
TOL = 1e-3
SCORER_LABEL = {
    "length_only": "Length only (−n)",
    "len_start_logit": "Length + link start (logistic, OOF)",
    "residual": "Kinematic residual (mean)",
    "convae": "One-class ConvAE recon (4 seeds)",
    "timesnet_knn5": "TimesNet kNN-5 (seed 0)",
    "f2md": "F2MD (share flagged)",
}


def load(tag: str, t: int) -> dict:
    z = np.load(SCORES / tag / f"T{t}.npz", allow_pickle=False)
    out = {k: (z[k].astype(str) if z[k].dtype.kind == "S" else z[k]) for k in z.files if k != "meta"}
    return out | {"meta": json.loads(str(z["meta"].astype(str)))}


def f2md_map(tag: str, t: int) -> dict | None:
    p = SCORES / tag / f"f2md_T{t}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {"pos": {i: k for k, i in enumerate(z["ids"].astype(str))}, "n": z["n"], "k": z["n_flagged"]}


def oof_logit(n: np.ndarray, start: np.ndarray, y: np.ndarray, vehicle: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import OneHotEncoder

    x = np.c_[OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(n.reshape(-1, 1)), start.astype(float)]
    p = np.empty(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=BOOTSTRAP_SEED).split(x, y, groups=vehicle):
        p[te] = LogisticRegression(C=LR_C, max_iter=3000, solver="lbfgs").fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return p


def pair(tag: str, t: int, attack: str) -> dict:
    cond = load(tag, t)
    kind = cond["meta"]["kind"]
    src = load("clean", t) if kind == "rotation" else cond
    neg = cond["split"] == "test"
    pos = src["split"] == ATTACKS[attack]
    cat = lambda k: np.r_[cond[k][neg], src[k][pos]]  # noqa: E731
    ids = cat("ids").astype(str)
    out = {"ids": ids, "y": np.r_[np.zeros(neg.sum(), int), np.ones(pos.sum(), int)], "n": cat("n").astype(np.int64),
           "start": cat("start").astype(bool), "vehicle": cat("vehicle").astype(str), "scores": {}}
    out["scores"]["length_only"] = [-out["n"].astype(float)]
    out["scores"]["len_start_logit"] = [oof_logit(out["n"], out["start"], out["y"], out["vehicle"])]
    out["scores"]["residual"] = [cat("residual_mean")]
    out["scores"]["convae"] = [cat(f"convae_s{s}") for s in range(4)]
    if "timesnet_knn5" in cond:
        out["scores"]["timesnet_knn5"] = [cat("timesnet_knn5")]
    fm = f2md_map(tag, t)
    if fm is not None:
        idx = np.asarray([fm["pos"][i] for i in ids])
        if not np.array_equal(fm["n"][idx], out["n"]):
            raise ValueError(f"{tag} T{t} {attack}: F2MD window n differs from the window table")
        out["scores"]["f2md"] = [fm["k"][idx] / out["n"]]
    return out


def describe(p: dict) -> dict:
    d = {}
    for name, m in (("benign", p["y"] == 0), ("attack", p["y"] == 1)):
        n = p["n"][m]
        d[name] = {"windows": int(m.sum()), "mean_n": float(n.mean()), "share_n1": float((n == 1).mean()), "share_n_le3": float((n <= 3).mean()),
                   "share_link_start": float(p["start"][m].mean()), "share_full": float((n == n.max()).mean()) if len(n) else None}
    return d


def job(spec: dict) -> dict:
    t0 = time.time()
    tag, t, attack, reps = spec["tag"], spec["t"], spec["attack"], spec["reps"]
    p = pair(tag, t, attack)
    res = {"tag": tag, "T": t, "attack": attack, "n_clusters": int(len(np.unique(p["vehicle"]))), "windows": describe(p), "scorers": {}}
    boot = ClusterBootstrap(p["vehicle"], reps=reps, seed=BOOTSTRAP_SEED) if spec["bootstrap"] else None
    for name, arrs in p["scores"].items():
        raw = [RankAuc(p["y"], s) for s in arrs]
        lm = [RankAuc(p["y"], s, p["n"]) for s in arrs]
        r = {"raw_per_model_seed": [a.evaluate()[0] for a in raw], "lm_per_model_seed": [a.evaluate()[0] for a in lm],
             "lm_coverage": lm[0].evaluate()[1]}
        r["raw"], r["lm"] = float(np.mean(r["raw_per_model_seed"])), float(np.mean(r["lm_per_model_seed"]))
        if boot is not None:
            vr, vl = np.empty(reps), np.empty(reps)
            for k in range(reps):
                w = boot.weights(k)
                vr[k] = np.mean([a.evaluate(w)[0] for a in raw])
                vl[k] = np.mean([a.evaluate(w)[0] for a in lm])
            r["raw_ci"], r["lm_ci"] = ci(vr), ci(vl)
        res["scorers"][name] = r
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------------------------------------ reproduction
def reference_values() -> dict:
    """(T, attack, scorer, metric) -> value of the paper's analysis folders."""
    cv = json.load(open(ANALYSIS / "controls_v2" / "results.json"))["cells"]
    sb = json.load(open(ANALYSIS / "simple_baselines" / "results.json"))["windows"]
    ref = {}
    for t in (32, 5):
        for a in ATTACKS:
            c = cv[f"oc_convae|reconstruction|T{t}|{a}"]
            ref[(t, a, "length_only", "raw")] = (c["length_only"], "controls_v2 length_only")
            ref[(t, a, "len_start_logit", "raw")] = (c["B"]["per_seed"]["0"]["auroc_base"], "controls_v2 B auroc_base")
            ref[(t, a, "convae", "raw")] = (c["summary"]["A"]["raw"]["mean"], "controls_v2 A raw (seed mean)")
            ref[(t, a, "convae", "lm")] = (c["summary"]["A"]["combined.eq1_attack_weighted"]["mean"], "controls_v2 A Eq.(1) (seed mean)")
            s = sb[f"T{t}"]["attacks"][a]["scores"]
            for name, key in (("residual", "residual_mean"), ("f2md", "f2md_frac")):
                ref[(t, a, name, "raw")] = (s[key]["auroc"]["raw"], f"simple_baselines {key} raw")
                ref[(t, a, name, "lm")] = (s[key]["auroc"]["length_matched"], f"simple_baselines {key} length_matched")
            if t == 32:
                c = cv[f"timesnet_pt|knn_k5|T32|{a}"]
                ref[(t, a, "timesnet_knn5", "raw")] = (c["A"]["per_seed"]["0"]["raw"], "controls_v2 timesnet_pt knn_k5 raw")
                ref[(t, a, "timesnet_knn5", "lm")] = (c["A"]["per_seed"]["0"]["combined"]["eq1_attack_weighted"], "controls_v2 timesnet_pt knn_k5 Eq.(1)")
    return ref


def reproduction(cells: dict) -> dict:
    rows, bad = [], 0
    for (t, a, sc, metric), (val, src) in reference_values().items():
        cell = cells[f"T{t}|clean|{a}"]["scorers"].get(sc)
        got = None if cell is None else cell[metric]
        d = None if got is None else abs(got - val)
        ok = d is not None and d <= TOL
        bad += not ok
        rows.append({"T": t, "attack": a, "scorer": sc, "metric": metric, "reference": val, "ours": got, "abs_diff": d, "ok": ok, "source": src})
    return {"tolerance": TOL, "n": len(rows), "failed": bad, "max_abs_diff": max(r["abs_diff"] for r in rows if r["abs_diff"] is not None), "rows": rows}


# ------------------------------------------------------------------------------------------------ aggregation
def condition_names() -> list[str]:
    return ["clean", *ROTATIONS, *LOSSES]


def aggregate(cells: dict) -> dict:
    """(T, condition, attack) -> scorer -> {raw/lm mean, sd over RNG seeds, per seed, CI of seed 0}."""
    out = {}
    for key, c in cells.items():
        t, tag, a = key.split("|")
        cond = Condition("clean") if tag == "clean" else Condition(tag.rsplit("_s", 1)[0], int(tag.rsplit("_s", 1)[1]))
        g = out.setdefault(f"{t}|{cond.name}|{a}", {"T": int(t[1:]), "condition": cond.name, "attack": a, "scorers": {}, "windows_seed0": None})
        if cond.seed == 0:
            g["windows_seed0"] = c["windows"]
        for sc, r in c["scorers"].items():
            e = g["scorers"].setdefault(sc, {"raw_per_rng_seed": {}, "lm_per_rng_seed": {}})
            e["raw_per_rng_seed"][cond.seed] = r["raw"]
            e["lm_per_rng_seed"][cond.seed] = r["lm"]
            if cond.seed == 0 and "raw_ci" in r:
                e["raw_ci_seed0"], e["lm_ci_seed0"] = r["raw_ci"], r["lm_ci"]
                e["lm_coverage_seed0"] = r["lm_coverage"]
    for g in out.values():
        for e in g["scorers"].values():
            for m in ("raw", "lm"):
                v = np.asarray(list(e[f"{m}_per_rng_seed"].values()), float)
                e[m] = float(v.mean())
                e[f"{m}_sd_rng"] = float(v.std(ddof=1)) if len(v) > 1 else None
                e[f"{m}_n_rng_seeds"] = int(len(v))
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt(e: dict | None, m: str) -> str:
    if e is None:
        return "–"
    s = f"{e[m]:.3f}"
    if e.get(f"{m}_sd_rng") is not None and e[f"{m}_n_rng_seeds"] > 1:
        s += f" ± {e[f'{m}_sd_rng']:.3f}"
    c = e.get(f"{m}_ci_seed0")
    if c:
        s += f" [{c['lo']:.3f}, {c['hi']:.3f}]"
    return s


COND_LABEL = {"clean": "clean (paper)", "rot_k2": "rotation k = 2", "rot_k5": "rotation k = 5", "rot_k10": "rotation k = 10",
              "rot_k30": "rotation k = 30", "rot_k300": "rotation k = 300", "rot_geo10": "rotation random (geom., mean 10)",
              "loss_p0.1": "packet loss p = 0.1", "loss_p0.3": "packet loss p = 0.3"}


def tables(agg: dict) -> str:
    lines = []
    for t in (32, 5):
        for a in ATTACKS:
            lines += [f"\n### T = {t} · {a}\n", "Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].\n"]
            scs = [s for s in SCORER_LABEL if s in agg[f"T{t}|clean|{a}"]["scorers"]]
            lines.append("| Condition | benign windows: mean n / n = 1 / link start | " + " | ".join(SCORER_LABEL[s] for s in scs) + " |")
            lines.append("|---|---|" + "---|" * len(scs))
            for c in condition_names():
                g = agg.get(f"T{t}|{c}|{a}")
                if g is None:
                    continue
                w = g["windows_seed0"]["benign"]
                cells = []
                for s in scs:
                    e = g["scorers"].get(s)
                    if s == "length_only":
                        cells.append(fmt(e, "raw") if e else "–")
                    else:
                        cells.append("–" if e is None else f"{fmt(e, 'raw')}<br>LM {fmt(e, 'lm')}")
                lines.append(f"| {COND_LABEL[c]} | {w['mean_n']:.1f} / {w['share_n1']:.2f} / {w['share_link_start']:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def git(*a: str) -> str:
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    tags = sorted(p.name for p in SCORES.iterdir() if p.is_dir())
    specs = []
    for tag in tags:
        for t in (32, 5):
            if not (SCORES / tag / f"T{t}.npz").exists():
                continue
            for att in ATTACKS:
                boot = tag == "clean" or tag.endswith("_s0")
                specs.append({"tag": tag, "t": t, "attack": att, "reps": a.reps, "bootstrap": boot})
    cells = {}
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(job, s): s for s in specs}
        for f in futs:
            r = f.result()
            cells[f"T{r['T']}|{r['tag']}|{r['attack']}"] = r
            print(f"T{r['T']} {r['tag']} {r['attack']}: {r['seconds']}s ({time.time() - t0:.0f}s)", flush=True)
    rep = reproduction(cells)
    agg = aggregate(cells)
    meta = {
        "git_head": git("rev-parse", "HEAD"), "git_status_this_folder": git("status", "--porcelain", "--", str(HERE)),
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "bootstrap": {"reps": a.reps, "seed": BOOTSTRAP_SEED, "unit": "sender vehicle <group>:<sender>", "statistic": "mean over model seeds, RNG seed 0"},
        "rng_seeds": list(RNG_SEEDS), "seconds": round(time.time() - t0, 1),
        "score_provenance": {tag: {f"T{t}": load(tag, t)["meta"] for t in (32, 5) if (SCORES / tag / f"T{t}.npz").exists()} for tag in tags},
        "f2md_provenance": {p.name: json.load(open(p)) for p in sorted(SCORES.glob("f2md_provenance*.json"))},
        "extract_check": json.load(open(HERE / "parts" / "extract_check.json")),
    }
    write_json(HERE / "results.json", {"_meta": meta, "reproduction_check": rep, "summary": agg, "cells": cells})
    (HERE / "parts").mkdir(exist_ok=True)
    (HERE / "parts" / "tables.md").write_text(tables(agg))
    print(f"reproduction: {rep['n']} values, {rep['failed']} outside ±{TOL}, max |Δ| {rep['max_abs_diff']:.2e}")


if __name__ == "__main__":
    main()
