"""Metrics of the pseudonym-only rebuild: true-sender vs pseudonym-only links, GridSybil vs benign test windows.

Reads the score files of `score.py` and, only then, the labels / ghost flags / sender lists of the rebuilt windows
(`src/data/cache/review_v3/pseudonym_only/T<T>/<mode>.npz`, from `build.py`). Writes `results.json`; `report.py`
turns it into `results.md`.

Metrics (code of `other_rescore/common.py`):
* raw window AUROC; length-matched AUROC = Eq. (1) of the paper: AUROC inside each exact real-row count n, weighted
  by the attack windows A_n of the stratum, strata with one class skipped (`RankAuc` with strata = n);
* ghost / own-track: positives restricted to ghost (or own-track) windows, negatives = every benign test window;
* vehicle-cluster bootstrap (1000 replicates, seed 20261205): clusters = connected components of the *test*
  sender vehicle keys `<group>:<sender>` that share a window in any mode of the same T (a merged pseudonym window
  joins its test senders; train / val attackers inside `pseudo_all` windows are context, not resampling units; in
  the true mode every window has one sender, so this is the paper's per-vehicle bootstrap except where merging in
  another mode joined test vehicles). The same draw is used for every mode, so the
  pseudo - true difference has a paired CI. ConvAE (seeds 0-3): CI of the seed mean.

Reproduction check (before anything else): the true-mode per-window scores and AUROCs must match the stored ones of
the paper's analyses within 0.001 (ConvAE `oneclass_rescore/T<T>/seed<k>/scores.npz`, TimesNet
`src/runs/evaluation/all/T32_benign/model-t32b-seed0[-random-init]/scores/`, residual / F2MD
`simple_baselines/scores/T<T>/`), and the true-mode AUROCs must equal the stored per-seed values in
`controls_v2/results.json` (ConvAE, TimesNet) and `simple_baselines/results.json` (residual, F2MD).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1]
REPO = HERE.parents[4]
sys.path.insert(0, str(ANALYSIS / "other_rescore"))
from common import RankAuc, ci, summarise, write_json  # noqa: E402

CACHE_ROOT = REPO / "src" / "data" / "cache" / "review_v3" / "pseudonym_only"
SCORES = HERE / "scores"
MODES = ("true", "pseudo", "pseudo_all")
SEEDS = (0, 1, 2, 3)
REPS = 1000
BOOT_SEED = 20261205
TOL = 1e-3
SINGLE = {
    32: ("timesnet_knn5", "timesnet_ri_knn5", "residual_mean", "residual_max", "f2md_frac", "f2md_max", "length"),
    5: ("residual_mean", "residual_max", "f2md_frac", "f2md_max", "length"),
}
LABELS = {
    "convae": "One-class ConvAE recon (seeds 0-3)",
    "timesnet_knn5": "TimesNet pretrained kNN-5 (seed 0)",
    "timesnet_ri_knn5": "TimesNet random-init kNN-5 (seed 0)",
    "residual_mean": "Kinematic residual (mean)",
    "residual_max": "Kinematic residual (max)",
    "f2md_frac": "F2MD (share of flagged msgs)",
    "f2md_max": "F2MD (any msg flagged)",
    "length": "Length only (-n)",
}


def as_str(a: np.ndarray) -> np.ndarray:
    return np.char.decode(a, "utf-8") if a.dtype.kind == "S" else a.astype(str)


class ModeData:
    """Scores + labels of one (T, mode)."""

    def __init__(self, t: int, mode: str) -> None:
        s = np.load(SCORES / f"T{t}" / f"{mode}.npz", allow_pickle=False)
        self.scores = {k: s[k].astype(np.float64) for k in s.files if k not in ("ids", "n_pairs", "f2md_unmatched")}
        self.f2md_unmatched = int(s["f2md_unmatched"].sum()) if "f2md_unmatched" in s.files else None
        ids = s["ids"]
        w = np.load(CACHE_ROOT / f"T{t}" / f"{mode}.npz", allow_pickle=False)  # labels read after the scores exist
        if not np.array_equal(w["ids"], ids):
            raise AssertionError(f"T{t} {mode}: score ids != window ids")
        self.ids = as_str(ids)
        self.y = w["label"].astype(np.int8)
        self.n = w["n"].astype(np.int64)
        self.own = w["own_track"].astype(bool)
        self.senders = as_str(w["senders"])
        self.n_senders = w["n_senders"]

    def convae(self) -> list[np.ndarray]:
        return [self.scores[f"convae_recon_s{k}"] for k in SEEDS]


class Clusters:
    """Union-find of sender keys over the windows of every mode of one T."""

    def __init__(self, data: dict[str, ModeData]) -> None:
        parent: dict[str, str] = {}
        meta = json.loads((REPO / "src/data/encoder_input/all/T32_benign/metadata.json").read_text())
        test = set(meta["split"]["vehicle_ids"]["test"])

        def find(a: str) -> str:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for d in data.values():
            for s in d.senders:
                keys = [k for k in s.split(";") if k in test]  # resampling unit = test vehicles
                for k in keys:
                    parent.setdefault(k, k)
                r0 = find(keys[0])
                for k in keys[1:]:
                    r = find(k)
                    if r != r0:
                        parent[r] = r0
        roots = sorted({find(k) for k in parent})
        idx = {r: i for i, r in enumerate(roots)}
        self.n_clusters = len(roots)
        self.n_vehicles = len(parent)
        sizes = np.bincount([idx[find(k)] for k in parent])
        self.largest = int(sizes.max())
        first_test = lambda s: next(k for k in s.split(";") if k in test)  # noqa: E731
        self.window_cluster = {m: np.asarray([idx[find(first_test(s))] for s in d.senders]) for m, d in data.items()}
        rng = np.random.default_rng(BOOT_SEED)
        self.draws = rng.integers(0, self.n_clusters, size=(REPS, self.n_clusters))

    def weights(self, r: int, mode: str) -> np.ndarray:
        counts = np.bincount(self.draws[r], minlength=self.n_clusters)
        return counts[self.window_cluster[mode]].astype(np.float64)


SUBSETS = ("all", "ghost", "own_track")


def subset(d: ModeData, name: str) -> np.ndarray:
    if name == "all":
        return np.ones(len(d.y), bool)
    pos = d.own if name == "own_track" else ~d.own
    return (d.y == 0) | ((d.y == 1) & pos)


class Metric:
    """Raw and length-matched AUROC of one score family (list of seed vectors) on one (mode, subset)."""

    def __init__(self, d: ModeData, vectors: list[np.ndarray], sub: str) -> None:
        self.sel = subset(d, sub)
        y, n = d.y[self.sel], d.n[self.sel]
        self.raw = [RankAuc(y, v[self.sel]) for v in vectors]
        self.lm = [RankAuc(y, v[self.sel], n) for v in vectors]
        self.n_attack, self.n_benign = int(y.sum()), int((y == 0).sum())

    def point(self) -> dict:
        raw = [r.evaluate()[0] for r in self.raw]
        lm = [r.evaluate() for r in self.lm]
        return {"raw": summarise(raw), "lm": summarise([v[0] for v in lm]), "lm_coverage": lm[0][1],
                "n_attack": self.n_attack, "n_benign": self.n_benign}

    def replicate(self, w: np.ndarray) -> tuple[float, float]:
        ws = w[self.sel]
        return (float(np.mean([r.evaluate(ws)[0] for r in self.raw])),
                float(np.mean([r.evaluate(ws)[0] for r in self.lm])))


def score_families(t: int, d: ModeData) -> dict[str, list[np.ndarray]]:
    fam = {"convae": d.convae()}
    for s in SINGLE[t]:
        if s in d.scores:
            fam[s] = [d.scores[s]]
    return fam


# ------------------------------------------------------------------------------------------------ reproduction
def reproduction(t: int, true: ModeData) -> list[dict]:
    rows = []
    pos = {i: k for k, i in enumerate(true.ids)}

    def add(what, ours, ref, kind):
        rows.append({"T": t, "what": what, "kind": kind, "ours": float(ours), "reference": float(ref),
                     "abs_diff": float(abs(ours - ref)), "pass": bool(abs(ours - ref) <= TOL)})

    def auc(sel_ids, labels, scores):
        return roc_auc_score(labels, scores)

    # ConvAE vs oneclass_rescore score files and controls_v2 per-seed values
    cv2 = json.loads((ANALYSIS / "controls_v2" / "results.json").read_text())["cells"]
    for k in SEEDS:
        z = np.load(ANALYSIS / "oneclass_rescore" / f"T{t}" / f"seed{k}" / "scores.npz", allow_pickle=False)
        split = as_str(z["split"])
        sel = np.isin(split, ["test", "test_gridsybil"])
        ids = as_str(z["id"])[sel]
        idx = np.asarray([pos[i] for i in ids])
        mine = true.scores[f"convae_recon_s{k}"][idx]
        ref = z["reconstruction"][sel]
        add(f"ConvAE seed{k} per-window recon, max |diff| (oneclass_rescore)", np.abs(mine - ref).max(), 0.0,
            "per-window")
        y_ref = (split[sel] == "test_gridsybil").astype(int)
        add(f"ConvAE seed{k} raw AUROC vs oneclass_rescore scores", roc_auc_score(true.y, true.scores[f"convae_recon_s{k}"]),
            roc_auc_score(y_ref, ref), "auroc")
        cell = cv2[f"oc_convae|reconstruction|T{t}|GridSybil"]
        c = cell["C"]["per_seed"][str(k)]
        m = {sub: Metric(true, [true.scores[f"convae_recon_s{k}"]], sub).point() for sub in SUBSETS}
        for sub, key in (("all", "all"), ("ghost", "ghost"), ("own_track", "own_track")):
            add(f"ConvAE seed{k} {sub} raw (controls_v2)", m[sub]["raw"]["mean"], c[key]["raw"], "auroc")
            add(f"ConvAE seed{k} {sub} LM (controls_v2)", m[sub]["lm"]["mean"], c[key]["length_matched"], "auroc")
    if t == 32:
        for name, folder, cell in (
            ("timesnet_knn5", "model-t32b-seed0", "timesnet_pt|knn_k5|T32|GridSybil"),
            ("timesnet_ri_knn5", "model-t32b-seed0-random-init", "timesnet_ri|knn_k5|T32|GridSybil"),
        ):
            if name not in true.scores:
                continue
            base = REPO / "src/runs/evaluation/all/T32_benign" / folder / "scores"
            ref_ids, ref_s, ref_y = [], [], []
            for split, lab in (("test", 0), ("test_gridsybil", 1)):
                z = np.load(base / f"{split}.npz", allow_pickle=False)
                ref_ids.append(as_str(z["ids"]))
                ref_s.append(z["knn_k5"])
                ref_y.append(np.full(len(z["ids"]), lab))
            ref_ids, ref_s, ref_y = np.concatenate(ref_ids), np.concatenate(ref_s), np.concatenate(ref_y)
            idx = np.asarray([pos[i] for i in ref_ids])
            diff = np.abs(true.scores[name][idx] - ref_s)
            add(f"{name} per-window kNN-5, 99th pct |diff| (stored evaluation on CUDA vs ours on MPS, float32)",
                np.percentile(diff, 99), 0.0, "per-window")
            rows.append({"T": t, "what": f"{name} per-window kNN-5, max |diff| (informative, float32 MPS vs CUDA)",
                         "kind": "info", "ours": float(diff.max()), "reference": 0.0, "abs_diff": float(diff.max()),
                         "pass": True})
            add(f"{name} raw AUROC vs stored scores", roc_auc_score(true.y, true.scores[name]),
                roc_auc_score(ref_y, ref_s), "auroc")
            c = cv2[cell]["C"]["per_seed"]["0"]
            m = {sub: Metric(true, [true.scores[name]], sub).point() for sub in SUBSETS}
            for sub in SUBSETS:
                add(f"{name} {sub} raw (controls_v2)", m[sub]["raw"]["mean"], c[sub]["raw"], "auroc")
                add(f"{name} {sub} LM (controls_v2)", m[sub]["lm"]["mean"], c[sub]["length_matched"], "auroc")
    sb = ANALYSIS / "simple_baselines"
    sbj = json.loads((sb / "results.json").read_text())["windows"][f"T{t}"]["attacks"]["GridSybil"]
    ref_ids, ref = [], {}
    for split in ("test", "test_gridsybil"):
        z = np.load(sb / "scores" / f"T{t}" / f"{split}.npz", allow_pickle=False)
        ref_ids.append(as_str(z["ids"]))
        for k in ("residual_max", "residual_mean"):
            ref.setdefault(k, []).append(z[k])
    ref_ids = np.concatenate(ref_ids)
    idx = np.asarray([pos[i] for i in ref_ids])
    for k in ("residual_max", "residual_mean"):
        add(f"{k} per-window, max |diff| (simple_baselines)", np.abs(true.scores[k][idx] - np.concatenate(ref[k])).max(),
            0.0, "per-window")
    if "f2md_frac" in true.scores:
        z = np.load(sb / "scores" / f"T{t}" / "f2md.npz", allow_pickle=False)
        fids = as_str(z["ids"])
        keep = np.asarray([i in pos for i in fids])
        idx = np.asarray([pos[i] for i in fids[keep]])
        add("f2md_frac per-window, max |diff| (simple_baselines f2md.npz)",
            np.abs(true.scores["f2md_frac"][idx] - z["n_flagged"][keep] / z["n"][keep]).max(), 0.0, "per-window")
        add("F2MD join: windows of the true mode found in simple_baselines f2md.npz", len(idx), len(true.ids), "count")
    for k in ("residual_max", "residual_mean", "f2md_frac", "f2md_max"):
        if k not in true.scores:
            continue
        m = Metric(true, [true.scores[k]], "all").point()
        add(f"{k} raw (simple_baselines)", m["raw"]["mean"], sbj["scores"][k]["auroc"]["raw"], "auroc")
        add(f"{k} LM (simple_baselines)", m["lm"]["mean"], sbj["scores"][k]["auroc"]["length_matched"], "auroc")
        g = Metric(true, [true.scores[k]], "ghost").point()
        add(f"{k} ghost raw (simple_baselines)", g["raw"]["mean"], sbj["ghost"]["ghost_only"][k]["raw"], "auroc")
    add("length raw (simple_baselines)", Metric(true, [true.scores["length"]], "all").point()["raw"]["mean"],
        sbj["length_only"]["raw"], "auroc")
    return rows


# ------------------------------------------------------------------------------------------------ main
def analyse(t: int) -> dict:
    t0 = time.time()
    data = {m: ModeData(t, m) for m in MODES}
    out = {"reproduction": reproduction(t, data["true"])}
    clusters = Clusters(data)
    out["clusters"] = {"n_clusters": clusters.n_clusters, "n_vehicles": clusters.n_vehicles,
                       "largest_cluster_vehicles": clusters.largest}
    out["counts"] = {}
    for m, d in data.items():
        out["counts"][m] = {
            "benign": int((d.y == 0).sum()), "gridsybil": int(d.y.sum()),
            "ghost": int(((d.y == 1) & ~d.own).sum()), "own_track": int(((d.y == 1) & d.own).sum()),
            "gridsybil_multi_sender": int(((d.y == 1) & (d.n_senders > 1)).sum()),
            "benign_multi_sender": int(((d.y == 0) & (d.n_senders > 1)).sum()),
            "f2md_unmatched_message_rows": d.f2md_unmatched,
        }
    fams = {m: score_families(t, d) for m, d in data.items()}
    out["metrics"] = {}
    for fam in fams["true"]:
        entry = {}
        metrics = {(m, sub): Metric(data[m], fams[m][fam], sub) for m in MODES for sub in SUBSETS}
        for (m, sub), met in metrics.items():
            entry.setdefault(m, {})[sub] = met.point()
        boot = {key: [] for key in metrics}
        for r in range(REPS):
            w = {m: clusters.weights(r, m) for m in MODES}
            for (m, sub), met in metrics.items():
                boot[(m, sub)].append(met.replicate(w[m]))
        for (m, sub), vals in boot.items():
            v = np.asarray(vals)
            entry[m][sub]["ci_raw"] = ci(v[:, 0])
            entry[m][sub]["ci_lm"] = ci(v[:, 1])
        for m in ("pseudo", "pseudo_all"):
            for sub in SUBSETS:
                d = np.asarray(boot[(m, sub)]) - np.asarray(boot[("true", sub)])
                pt_raw = entry[m][sub]["raw"]["mean"] - entry["true"][sub]["raw"]["mean"]
                pt_lm = entry[m][sub]["lm"]["mean"] - entry["true"][sub]["lm"]["mean"]
                entry[m][sub]["delta_vs_true"] = {"raw": pt_raw, "lm": pt_lm, "ci_raw": ci(d[:, 0]),
                                                  "ci_lm": ci(d[:, 1])}
        out["metrics"][fam] = entry
        print(f"T{t} {fam}: done ({time.time() - t0:.0f}s)", flush=True)
    return out


def main() -> None:
    results = {"_meta": {"script": "baselinepaper/08-flairs/analysis/review_v3/pseudonym_only/analyze.py",
                         "doc": __doc__, "bootstrap": {"reps": REPS, "seed": BOOT_SEED}, "tolerance": TOL}}
    for t in (32, 5):
        results[f"T{t}"] = analyse(t)
    rows = [r for t in (32, 5) for r in results[f"T{t}"]["reproduction"]]
    results["_meta"]["reproduction_summary"] = {
        "n": len(rows), "failed": [r for r in rows if not r["pass"]], "max_abs_diff": max(r["abs_diff"] for r in rows if r["kind"] not in ("count", "info"))}
    results["_meta"]["build_summary"] = json.loads((HERE / "build_summary.json").read_text())
    results["_meta"]["score_provenance"] = json.loads((SCORES / "provenance.json").read_text())
    write_json(HERE / "results.json", results)
    print(json.dumps(results["_meta"]["reproduction_summary"], indent=1)[:3000])


if __name__ == "__main__":
    main()
