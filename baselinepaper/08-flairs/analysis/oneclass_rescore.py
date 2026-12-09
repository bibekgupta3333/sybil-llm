"""Re-scores the one-class ConvAE checkpoints (task/autoencoder_benign_t{32,20,10,5}, seeds 0-3) and adds controls.

Two commands, run from the repo root with the training venv:

    .venv-train/bin/python baselinepaper/08-flairs/analysis/oneclass_rescore.py score --windows 32 20 10 5
    .venv-train/bin/python baselinepaper/08-flairs/analysis/oneclass_rescore.py analyze

`score` loads each package's own reader (`WindowDataset`), checkpoint loader (`Trainer.from_checkpoint`), scorer
(`Trainer.score`) and stored Mahalanobis model (`runs/seed<k>/mahalanobis.npz`, `Mahalanobis.from_state`), exactly as
the package notebooks do, and scores the benign val split and every test split. Per seed it writes
`baselinepaper/08-flairs/analysis/oneclass_rescore/T<T>/seed<k>/scores.npz` (window ids, n_messages, reconstruction
error, Mahalanobis distance, sender vehicle key, track id, link window index, split) and `provenance.json`
(git commit, checkpoint sha256, device, versions). Scores are written before any label is looked at; afterwards the
info-file labels are checked against the split names (benign test = 0, test_<attack> = attack code) and the result is
appended to the provenance.

`analyze` reads only those score files (class = split: benign test vs test_<attack>) and the stored package test
metrics, checks the raw window AUROCs against the stored ones (tolerance 1e-3), and computes, mean +- sample sd over
seeds: raw window AUROC, length-matched AUROC (definition and code of
baselinepaper/slides-src/new-results/extract_baselines.py), length x link-start matched AUROC, val p95 / p99 operating
points, a vehicle-cluster bootstrap CI of the seed-mean AUROCs and GridSybil track-level AUROCs. Writes
`oneclass_rescore/results.json` and `oneclass_rescore/results.md`.

Side experiment on baseline models (task/*), not a thesis result (RULE 1). Nothing under data/ is read or written;
no run file is modified.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

OUT_ROOT = Path("baselinepaper/08-flairs/analysis/oneclass_rescore")
SEEDS = (0, 1, 2, 3)
WINDOWS = (32, 20, 10, 5)
SCORES = ("reconstruction", "mahalanobis")
ATTACK_SPLITS = {
    "test_gridsybil": ("GridSybil", 16),
    "test_datareplay": ("DataReplay", 17),
    "test_dosrandom": ("DoSRandom", 18),
    "test_dosdisruptive": ("DoSDisruptive", 19),
}
SCORED_SPLITS = ("val", "test", *ATTACK_SPLITS)
TOLERANCE = 1e-3
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20261205
EXPECTED_LENGTH_ONLY_GRIDSYBIL = {32: 0.559, 20: 0.547, 10: 0.530, 5: 0.517}


def git(*args: str) -> str:
    """Output of a git command, "" on failure."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ metrics
def length_matched(y, s, n):
    """AUROC inside each exact n_messages value, weighted by the attack windows at that length.

    Copied verbatim from baselinepaper/slides-src/new-results/extract_baselines.py (that module runs its whole
    extraction and rewrites values_baselines.json on import, so it is not imported here).
    """
    aucs, w = [], []
    for k in np.unique(n[y == 1]):
        sel = n == k
        if 0 < y[sel].sum() < sel.sum():
            aucs.append(roc_auc_score(y[sel], s[sel]))
            w.append(y[sel].sum())
    return float(np.average(aucs, weights=w)), float(np.sum(w) / (y == 1).sum())


class StratifiedAUC:
    """Weighted Mann-Whitney AUROC inside strata, combined with weights = attack weight per stratum.

    The sort by (stratum, score) and the tie groups are computed once; each call with window weights (bootstrap
    multiplicities) costs a few bincounts. With unit weights and one stratum this is the plain AUROC; with
    strata = n_messages it equals `length_matched` (checked in `Analysis`).

    Attributes:
        group: (N,) tie-group index of each window (groups sorted by stratum, then score).
        group_stratum: (G,) stratum index of each group.
        first_group: (S,) first group of each stratum.
        n_strata: number of strata.
    """

    def __init__(self, scores: np.ndarray, strata: np.ndarray) -> None:
        _, stratum_idx = np.unique(strata, return_inverse=True)
        order = np.lexsort((scores, stratum_idx))
        key_s, key_v = stratum_idx[order], scores[order]
        new = np.r_[True, (key_s[1:] != key_s[:-1]) | (key_v[1:] != key_v[:-1])]
        group_sorted = np.cumsum(new) - 1
        self.group = np.empty(len(scores), dtype=np.int64)
        self.group[order] = group_sorted
        self.group_stratum = key_s[new]
        self.n_strata = int(stratum_idx.max()) + 1
        self.first_group = np.searchsorted(self.group_stratum, np.arange(self.n_strata))
        self.n_groups = int(group_sorted[-1]) + 1

    def __call__(self, y: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
        """(AUROC, attack coverage) for labels y (1 = attack) and window weights w (default 1)."""
        w = np.ones(len(y)) if w is None else w
        b = np.bincount(self.group, weights=w * (y == 0), minlength=self.n_groups)
        a = np.bincount(self.group, weights=w * (y == 1), minlength=self.n_groups)
        before = np.cumsum(b) - b
        below = before - before[self.first_group][self.group_stratum]
        num = np.bincount(self.group_stratum, weights=a * (below + 0.5 * b), minlength=self.n_strata)
        wa = np.bincount(self.group_stratum, weights=a, minlength=self.n_strata)
        wb = np.bincount(self.group_stratum, weights=b, minlength=self.n_strata)
        ok = (wa > 0) & (wb > 0)
        if not ok.any():
            return float("nan"), 0.0
        auc = num[ok] / (wa[ok] * wb[ok])
        return float(np.sum(auc * wa[ok]) / wa[ok].sum()), float(wa[ok].sum() / wa.sum())


def mean_sd(values: list[float]) -> dict:
    """Mean, sample sd (ddof 1), n and the per-seed values."""
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    return {
        "mean": float(a.mean()) if len(a) else None,
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        "n": int(len(a)),
        "per_seed": [float(v) if v is not None else None for v in values],
    }


# ------------------------------------------------------------------------------------------------ scoring
@dataclasses.dataclass(frozen=True)
class Package:
    """One one-class ConvAE package (window length T)."""

    window: int

    @property
    def name(self) -> str:
        return f"task.autoencoder_benign_t{self.window}"

    @property
    def folder(self) -> Path:
        return Path(f"task/autoencoder_benign_t{self.window}")

    def module(self, part: str):
        return importlib.import_module(f"{self.name}.{part}")

    def run_dir(self, seed: int) -> Path:
        return self.folder / "runs" / f"seed{seed}"


class Rescorer:
    """Scores the val and test splits of one package for every seed with the package's own code."""

    def __init__(self, package: Package, device: str = "auto", workers: int = 8) -> None:
        self.package = package
        self.device = device
        self.workers = workers
        self.config = package.module("config").AutoencoderConfig()
        self.data_mod = package.module("data")
        self.scoring_mod = package.module("scoring")
        self.trainer_mod = package.module("trainer")

    def cache_dir(self, split: str) -> str:
        """The package cache when it already holds a valid copy of `split` (read only); "" otherwise (no writes)."""
        cache_root = self.config.cache_dir
        paths = sorted((Path(self.config.data_dir) / split).glob("b*/part-?????.json"))
        if cache_root and paths and self.data_mod.SplitCache(cache_root, split, paths).valid():
            return cache_root
        return ""

    def load(self) -> dict:
        """Every scored split, read by the package reader."""
        data = {}
        for split in SCORED_SPLITS:
            t0 = time.time()
            cache = self.cache_dir(split)
            data[split] = self.data_mod.WindowDataset.load(self.config.data_dir, split, self.workers, cache_dir=cache)
            print(
                f"T{self.package.window} {split}: {len(data[split]):,} windows "
                f"({'cache' if cache else 'json'}, {time.time() - t0:.0f}s)",
                flush=True,
            )
        return data

    def run(self, seeds=SEEDS) -> list[dict]:
        data = self.load()
        out = []
        for seed in seeds:
            out.append(self.score_seed(seed, data))
        return out

    def score_seed(self, seed: int, data: dict) -> dict:
        t0 = time.time()
        run = self.package.run_dir(seed)
        trainer = self.trainer_mod.Trainer.from_checkpoint(run / "best.pt", self.device)
        maha = self.scoring_mod.Mahalanobis.from_state(np.load(run / "mahalanobis.npz"))
        arrays: dict[str, list] = {k: [] for k in ("split", "id", "track", "vehicle", "n_messages", "link_window_index")}
        arrays.update({"reconstruction": [], "mahalanobis": []})
        for split, d in data.items():
            scored = trainer.score(d.x, d.mask)
            arrays["split"].append(np.full(len(d), split))
            arrays["id"].append(d.ids)
            arrays["track"].append(d.tracks)
            arrays["vehicle"].append(d.vehicles)
            arrays["n_messages"].append(d.n_messages)
            arrays["link_window_index"].append(d.info["link_window_index"].astype(np.int32))
            arrays["reconstruction"].append(scored["error"].astype(np.float64))
            arrays["mahalanobis"].append(maha.score(scored["z"]))
        merged = {k: np.concatenate(v) for k, v in arrays.items()}
        for k in ("split", "id", "track", "vehicle"):
            merged[k] = merged[k].astype("S")
        folder = OUT_ROOT / f"T{self.package.window}" / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "scores.npz", **merged)
        provenance = {
            "package": str(self.package.folder),
            "seed": seed,
            "checkpoint": str(run / "best.pt"),
            "checkpoint_sha256": sha256(run / "best.pt"),
            "mahalanobis": str(run / "mahalanobis.npz"),
            "mahalanobis_sha256": sha256(run / "mahalanobis.npz"),
            "mahalanobis_cond": maha.cond,
            "mahalanobis_shrinkage": maha.shrinkage,
            "data_dir": self.config.data_dir,
            "splits": {s: int(len(d)) for s, d in data.items()},
            "device": str(trainer.device),
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
            "python": sys.version.split()[0],
            "torch": importlib.import_module("torch").__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "script": "baselinepaper/08-flairs/analysis/oneclass_rescore.py",
            "scores_written_before_labels_read": True,
            "scoring_seconds": round(time.time() - t0, 1),
        }
        provenance["label_check"] = self.label_check(data)
        provenance["link_index_check"] = self.link_index_check(data)
        (folder / "provenance.json").write_text(json.dumps(provenance, indent=1))
        print(f"T{self.package.window} seed{seed}: scored {len(merged['id']):,} windows -> {folder}", flush=True)
        return provenance

    @staticmethod
    def label_check(data: dict) -> dict:
        """Labels of the info files vs the split names (after the scores are on disk)."""
        result = {}
        for split, d in data.items():
            labels = d.info["label"].astype(int)
            expected = ATTACK_SPLITS[split][1] if split in ATTACK_SPLITS else 0
            result[split] = {"expected_label": expected, "all_equal": bool((labels == expected).all())}
        return result

    @staticmethod
    def link_index_check(data: dict) -> dict:
        """The `#<k>` suffix of every window id equals the info field link_window_index."""
        ok = {}
        for split, d in data.items():
            suffix = np.asarray([int(i.rpartition("#")[2]) for i in d.ids])
            ok[split] = bool(np.array_equal(suffix, d.info["link_window_index"].astype(int)))
        return ok


# ------------------------------------------------------------------------------------------------ analysis
class StoredMetrics:
    """The package's stored raw window AUROCs (test split vs test_<attack>) for one (T, seed)."""

    RESULTS = Path("baselinepaper/01-our-studies/results.json")

    @classmethod
    def load(cls, window: int, seed: int) -> tuple[dict, str]:
        """{(attack, score): AUROC} with score in reconstruction / mahalanobis / length, and the source."""
        if window != 32:
            path = Package(window).run_dir(seed) / "test_results.json"
            return cls.from_table(json.loads(path.read_text())), f"{path} (3 dp)"
        study = json.loads(cls.RESULTS.read_text())["task/autoencoder_benign_t32"]
        if seed == 0:
            return cls.from_table(study["test"]["metrics"]), f"{cls.RESULTS} task/autoencoder_benign_t32.test (3 dp)"
        if seed == 3:
            return (
                cls.from_table(study["seed3_rerun"]["test"]["metrics"]),
                f"{cls.RESULTS} task/autoencoder_benign_t32.seed3_rerun.test (3 dp)",
            )
        path = Package(32).run_dir(seed) / "judge" / "recompute.json"
        per = json.loads(path.read_text())["per_attack"]
        out = {}
        for split, (attack, _) in ATTACK_SPLITS.items():
            out[(attack, "reconstruction")] = per[split]["auroc_recon"]
            out[(attack, "mahalanobis")] = per[split]["auroc_maha"]
            out[(attack, "length")] = per[split]["auroc_len"]
        return out, f"{path} (judge full-precision re-score)"

    @staticmethod
    def from_table(table: dict) -> dict:
        out = {}
        for attack, _ in ATTACK_SPLITS.values():
            out[(attack, "reconstruction")] = table[f"{attack}/reconstruction/window"]["AUROC"]
            out[(attack, "mahalanobis")] = table[f"{attack}/mahalanobis/window"]["AUROC"]
            out[(attack, "length")] = table[f"{attack}/length only (reference)/window"]["AUROC"]
        return out


class SeedScores:
    """The score file of one (T, seed), split into its parts."""

    def __init__(self, window: int, seed: int) -> None:
        self.window, self.seed = window, seed
        z = np.load(OUT_ROOT / f"T{window}" / f"seed{seed}" / "scores.npz")
        self.split = z["split"].astype(str)
        self.parts = {k: z[k] for k in z.files if k != "split"}

    def take(self, split: str) -> dict:
        sel = self.split == split
        return {k: v[sel] for k, v in self.parts.items()}


class Analysis:
    """Every metric of one window length T over seeds 0-3."""

    def __init__(self, window: int, reps: int = BOOTSTRAP_REPS) -> None:
        self.window = window
        self.reps = reps
        self.seeds = {s: SeedScores(window, s) for s in SEEDS}
        self.checks: list[dict] = []
        self.failed_seeds: set[int] = set()

    def pair(self, seed: int, attack_split: str) -> dict:
        """Benign test (y = 0) followed by the attack split (y = 1), every per-window array."""
        b, a = self.seeds[seed].take("test"), self.seeds[seed].take(attack_split)
        out = {k: np.r_[b[k], a[k]] for k in b}
        out["y"] = np.r_[np.zeros(len(b["id"]), int), np.ones(len(a["id"]), int)]
        return out

    def check_stored(self) -> None:
        """Raw window AUROCs vs the stored package metrics; a seed with any |diff| > tolerance is excluded."""
        for seed in SEEDS:
            stored, source = StoredMetrics.load(self.window, seed)
            for split, (attack, _) in ATTACK_SPLITS.items():
                p = self.pair(seed, split)
                ours = {
                    "reconstruction": roc_auc_score(p["y"], p["reconstruction"]),
                    "mahalanobis": roc_auc_score(p["y"], p["mahalanobis"]),
                    "length": roc_auc_score(p["y"], -p["n_messages"].astype(float)),
                }
                for score, value in ours.items():
                    diff = abs(value - stored[(attack, score)])
                    passed = diff <= TOLERANCE
                    self.checks.append(
                        {
                            "seed": seed,
                            "attack": attack,
                            "score": score,
                            "ours": value,
                            "stored": stored[(attack, score)],
                            "abs_diff": diff,
                            "pass": passed,
                            "source": source,
                        }
                    )
                    if not passed:
                        self.failed_seeds.add(seed)

    @property
    def good_seeds(self) -> list[int]:
        return [s for s in SEEDS if s not in self.failed_seeds]

    def window_metrics(self) -> dict:
        """Raw, length-matched and length x link-start matched AUROC per attack and score, plus length only."""
        out = {}
        for split, (attack, _) in ATTACK_SPLITS.items():
            entry: dict = {}
            per = {f"{sc}/{m}": [] for sc in SCORES for m in ("raw", "length_matched", "length_linkstart_matched")}
            per_seed_lm_check = []
            for seed in SEEDS:
                p = self.pair(seed, split)
                n = p["n_messages"].astype(int)
                start = (p["link_window_index"] == 0).astype(int)
                for sc in SCORES:
                    s = p[sc]
                    raw = roc_auc_score(p["y"], s) if seed in self.good_seeds else None
                    lm, cov = length_matched(p["y"], s, n)
                    lm_fast, cov_fast = StratifiedAUC(s, n)(p["y"])
                    per_seed_lm_check.append(abs(lm - lm_fast) + abs(cov - cov_fast))
                    lls, cov_ls = StratifiedAUC(s, n * 2 + start)(p["y"])
                    good = seed in self.good_seeds
                    per[f"{sc}/raw"].append(raw)
                    per[f"{sc}/length_matched"].append(lm if good else None)
                    per[f"{sc}/length_linkstart_matched"].append(lls if good else None)
                if seed == SEEDS[0]:
                    entry["length_only_raw"] = float(roc_auc_score(p["y"], -n.astype(float)))
                    entry["coverage"] = {
                        "length_matched": cov,
                        "length_linkstart_matched": cov_ls,
                    }
                    entry["strata"] = {
                        "length": self.strata_summary(p["y"], n),
                        "length_linkstart": self.strata_summary(p["y"], n * 2 + start),
                    }
                    entry["link_start_share"] = {
                        "benign": float(start[p["y"] == 0].mean()),
                        "attack": float(start[p["y"] == 1].mean()),
                    }
                    entry["n_benign"] = int((p["y"] == 0).sum())
                    entry["n_attack"] = int((p["y"] == 1).sum())
            entry["max_abs_diff_fast_vs_reference_length_matched"] = float(max(per_seed_lm_check))
            for key, values in per.items():
                entry[key] = mean_sd(values)
            out[attack] = entry
        return out

    @staticmethod
    def strata_summary(y: np.ndarray, strata: np.ndarray) -> dict:
        """Usable strata (both classes present among the strata holding attack windows) and their benign counts."""
        rows = []
        for k in np.unique(strata[y == 1]):
            sel = strata == k
            na, nb = int(y[sel].sum()), int(sel.sum() - y[sel].sum())
            rows.append((int(k), na, nb))
        usable = [r for r in rows if r[1] > 0 and r[2] > 0]
        nb = np.asarray([r[2] for r in usable]) if usable else np.zeros(0)
        na = np.asarray([r[1] for r in usable]) if usable else np.zeros(0)
        return {
            "strata_with_attack": len(rows),
            "usable_strata": len(usable),
            "skipped_strata_attack_windows": int(sum(r[1] for r in rows if r[2] == 0)),
            "benign_per_usable_stratum": {
                "min": int(nb.min()) if len(nb) else None,
                "median": float(np.median(nb)) if len(nb) else None,
                "max": int(nb.max()) if len(nb) else None,
                "attack_weighted_mean": float(np.average(nb, weights=na)) if len(nb) else None,
            },
            "usable_strata_with_lt30_benign": int((nb < 30).sum()),
            "attack_share_in_strata_with_lt30_benign": float(na[nb < 30].sum() / max(na.sum(), 1)),
            "benign_windows_in_usable_strata": int(nb.sum()),
        }

    def operating_points(self) -> dict:
        """Benign val p95 / p99 per score and seed; test recall per attack and realised benign test FPR."""
        out: dict = {}
        stored_thr = {}
        for sc in SCORES:
            for q in (95, 99):
                rec = {a: [] for a, _ in ATTACK_SPLITS.values()}
                fpr, thr, thr_diff = [], [], []
                for seed in SEEDS:
                    if seed not in self.good_seeds:
                        fpr.append(None)
                        thr.append(None)
                        for a in rec:
                            rec[a].append(None)
                        continue
                    val = self.seeds[seed].take("val")[sc]
                    th = float(np.quantile(val, q / 100))
                    summary = json.loads((Package(self.window).run_dir(seed) / "summary.json").read_text())
                    stored = summary["thresholds"]["window"][sc][f"p{q}"]
                    thr_diff.append(abs(th - stored) / abs(stored))
                    stored_thr[f"{sc}/p{q}/seed{seed}"] = {"ours": th, "summary_json": stored}
                    thr.append(th)
                    fpr.append(float((self.seeds[seed].take("test")[sc] > th).mean()))
                    for split, (a, _) in ATTACK_SPLITS.items():
                        rec[a].append(float((self.seeds[seed].take(split)[sc] > th).mean()))
                out[f"{sc}/p{q}"] = {
                    "threshold": mean_sd(thr),
                    "max_rel_diff_vs_summary_json": float(max(thr_diff)) if thr_diff else None,
                    "benign_test_fpr": mean_sd(fpr),
                    "recall": {a: mean_sd(v) for a, v in rec.items()},
                }
        out["_thresholds_vs_summary"] = stored_thr
        return out

    def tracks(self) -> dict:
        """GridSybil vs benign at the track (link) level: max and mean of the window scores of each track."""
        out = {}
        for sc in SCORES:
            for how in ("max", "mean"):
                vals, stored = [], []
                for seed in SEEDS:
                    if seed not in self.good_seeds:
                        vals.append(None)
                        continue
                    b, a = self.seeds[seed].take("test"), self.seeds[seed].take("test_gridsybil")
                    tb, ta = self.aggregate(b["track"], b[sc], how), self.aggregate(a["track"], a[sc], how)
                    overlap = len(set(tb[0]) & set(ta[0]))
                    if overlap:
                        raise ValueError(f"T{self.window} seed{seed}: {overlap} tracks in benign test and GridSybil")
                    y = np.r_[np.zeros(len(tb[1]), int), np.ones(len(ta[1]), int)]
                    vals.append(float(roc_auc_score(y, np.r_[tb[1], ta[1]])))
                    n_tracks = (len(tb[1]), len(ta[1]))
                out[f"{sc}/track_{how}"] = mean_sd(vals)
                out[f"{sc}/track_{how}"]["n_tracks_benign_attack"] = list(n_tracks)
        return out

    @staticmethod
    def aggregate(tracks: np.ndarray, scores: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
        """Same aggregation as the package's TrackScores (np.unique order, max / mean)."""
        keys, index, counts = np.unique(tracks, return_inverse=True, return_counts=True)
        if how == "max":
            agg = np.full(len(keys), -np.inf)
            np.maximum.at(agg, index, scores)
        else:
            agg = np.bincount(index, weights=scores, minlength=len(keys)) / counts
        return keys, agg

    def bootstrap(self) -> dict:
        """95% percentile CI of the seed-mean raw and matched AUROCs, resampling sender vehicles with replacement.

        One resample of vehicles (clusters) is drawn per replicate and shared by every seed, score and metric of
        an attack, so the seed mean is computed on the same resample. A vehicle contributes all its windows
        (benign test and attack) with multiplicity = times drawn.
        """
        rng = np.random.default_rng(BOOTSTRAP_SEED + self.window)
        out = {}
        seeds = self.good_seeds
        for split, (attack, _) in ATTACK_SPLITS.items():
            t0 = time.time()
            base = self.pair(seeds[0], split)
            _, veh_idx = np.unique(base["vehicle"], return_inverse=True)
            n_veh = int(veh_idx.max()) + 1
            y = base["y"]
            n = base["n_messages"].astype(int)
            start = (base["link_window_index"] == 0).astype(int)
            calcs = {}
            for seed in seeds:
                p = self.pair(seed, split)
                if not np.array_equal(p["id"], base["id"]):
                    raise ValueError("window order differs between seeds")
                for sc in SCORES:
                    calcs[(seed, sc, "raw")] = StratifiedAUC(p[sc], np.zeros(len(y), int))
                    calcs[(seed, sc, "length_matched")] = StratifiedAUC(p[sc], n)
                    calcs[(seed, sc, "length_linkstart_matched")] = StratifiedAUC(p[sc], n * 2 + start)
            point = {
                (sc, m): float(np.mean([calcs[(s, sc, m)](y)[0] for s in seeds]))
                for sc in SCORES
                for m in ("raw", "length_matched", "length_linkstart_matched")
            }
            draws = {k: [] for k in point}
            for _ in range(self.reps):
                mult = np.bincount(rng.integers(0, n_veh, n_veh), minlength=n_veh).astype(float)
                w = mult[veh_idx]
                for sc, m in point:
                    draws[(sc, m)].append(np.mean([calcs[(s, sc, m)](y, w)[0] for s in seeds]))
            out[attack] = {
                f"{sc}/{m}": {
                    "seed_mean": point[(sc, m)],
                    "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                    "boot_sd": float(np.nanstd(d, ddof=1)),
                }
                for (sc, m), d in draws.items()
            }
            out[attack]["n_vehicles"] = n_veh
            out[attack]["seconds"] = round(time.time() - t0, 1)
            print(f"T{self.window} bootstrap {attack}: {n_veh} vehicles, {time.time() - t0:.0f}s", flush=True)
        return out

    def run(self) -> dict:
        t0 = time.time()
        self.check_stored()
        result = {
            "seeds_used": self.good_seeds,
            "seeds_failed_check": sorted(self.failed_seeds),
            "check_vs_stored": {
                "tolerance": TOLERANCE,
                "max_abs_diff": float(max(c["abs_diff"] for c in self.checks)),
                "all_pass": all(c["pass"] for c in self.checks),
                "rows": self.checks,
            },
        }
        if not self.good_seeds:
            return result
        result["window"] = self.window_metrics()
        lo = result["window"]["GridSybil"]["length_only_raw"]
        result["length_only_gridsybil_vs_expected"] = {
            "ours": lo,
            "expected": EXPECTED_LENGTH_ONLY_GRIDSYBIL[self.window],
            "match_3dp": round(lo, 3) == EXPECTED_LENGTH_ONLY_GRIDSYBIL[self.window],
        }
        result["operating_points"] = self.operating_points()
        result["tracks_gridsybil"] = self.tracks()
        result["bootstrap"] = self.bootstrap() if self.reps else None
        result["seconds"] = round(time.time() - t0, 1)
        return result


class Report:
    """results.json and a short results.md table."""

    def __init__(self, results: dict, meta: dict) -> None:
        self.results = results
        self.meta = meta

    def write(self) -> None:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "results.json").write_text(json.dumps({"_meta": self.meta, **self.results}, indent=1))
        (OUT_ROOT / "results.md").write_text(self.markdown())

    @staticmethod
    def ms(e: dict | None, digits: int = 3) -> str:
        if not e or e.get("mean") is None:
            return "—"
        sd = e.get("sd")
        return f"{e['mean']:.{digits}f} ± {sd:.{digits}f}" if sd is not None else f"{e['mean']:.{digits}f}"

    def markdown(self) -> str:
        r = self.results
        ts = [k for k in r if k.startswith("T")]
        lines = [
            "# One-class ConvAE re-score: controls for the FLAIRS paper",
            "",
            "Generated by `baselinepaper/08-flairs/analysis/oneclass_rescore.py` (see `results.json` `_meta` for "
            "definitions, provenance and runtime). Side experiment on baseline models (task/autoencoder_benign_t*), "
            "not a thesis result (RULE 1). Test window AUROC, attack split vs benign test split, mean ± sample sd "
            "over seeds 0–3 (seeds that failed the stored-metric check are excluded; see `seeds_used`).",
            "",
            "## Check against stored metrics (|ours − stored| ≤ 1e-3)",
            "",
            "| T | seeds used | max abs diff | all pass |",
            "|---|---|---|---|",
        ]
        for t in ts:
            c = r[t]["check_vs_stored"]
            lines.append(f"| {t} | {r[t]['seeds_used']} | {c['max_abs_diff']:.2e} | {c['all_pass']} |")
        for attack in [a for a, _ in ATTACK_SPLITS.values()]:
            lines += [
                "",
                f"## {attack} vs benign",
                "",
                "| T | score | raw | length-matched | length × link-start | 95% CI raw (seed mean) | 95% CI length-matched "
                "| recall @ val p95 (benign FPR) | recall @ val p99 (benign FPR) |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for t in ts:
                w = r[t].get("window", {}).get(attack)
                if not w:
                    continue
                for sc in SCORES:
                    boot = (r[t].get("bootstrap") or {}).get(attack, {})
                    ci = lambda m: (
                        f"[{boot[f'{sc}/{m}']['ci95'][0]:.3f}, {boot[f'{sc}/{m}']['ci95'][1]:.3f}]"
                        if f"{sc}/{m}" in boot
                        else "—"
                    )
                    op = r[t]["operating_points"]
                    cells = [
                        f"{self.ms(op[f'{sc}/p{q}']['recall'][attack])} ({self.ms(op[f'{sc}/p{q}']['benign_test_fpr'])})"
                        for q in (95, 99)
                    ]
                    lines.append(
                        f"| {t} | {sc} | {self.ms(w[f'{sc}/raw'])} | {self.ms(w[f'{sc}/length_matched'])} | "
                        f"{self.ms(w[f'{sc}/length_linkstart_matched'])} | {ci('raw')} | {ci('length_matched')} | "
                        f"{cells[0]} | {cells[1]} |"
                    )
            lines += [
                "",
                "| T | length only (raw) | coverage length-matched | coverage length × link-start | usable strata "
                "(length / length × start) | benign per usable stratum min / median (length) | attack share in strata "
                "with < 30 benign (length / length × start) | link-start share benign / attack |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for t in ts:
                w = r[t].get("window", {}).get(attack)
                if not w:
                    continue
                sl, sls = w["strata"]["length"], w["strata"]["length_linkstart"]
                lines.append(
                    f"| {t} | {w['length_only_raw']:.3f} | {w['coverage']['length_matched']:.3f} | "
                    f"{w['coverage']['length_linkstart_matched']:.3f} | {sl['usable_strata']} / {sls['usable_strata']} | "
                    f"{sl['benign_per_usable_stratum']['min']} / {sl['benign_per_usable_stratum']['median']:.0f} | "
                    f"{sl['attack_share_in_strata_with_lt30_benign']:.3f} / "
                    f"{sls['attack_share_in_strata_with_lt30_benign']:.3f} | "
                    f"{w['link_start_share']['benign']:.3f} / {w['link_start_share']['attack']:.3f} |"
                )
        lines += [
            "",
            "## GridSybil track level (max / mean of a link's window scores)",
            "",
            "| T | recon max | recon mean | Mahalanobis max | Mahalanobis mean | tracks benign / GridSybil |",
            "|---|---|---|---|---|---|",
        ]
        for t in ts:
            tr = r[t].get("tracks_gridsybil")
            if not tr:
                continue
            lines.append(
                f"| {t} | {self.ms(tr['reconstruction/track_max'])} | {self.ms(tr['reconstruction/track_mean'])} | "
                f"{self.ms(tr['mahalanobis/track_max'])} | {self.ms(tr['mahalanobis/track_mean'])} | "
                f"{tr['reconstruction/track_max']['n_tracks_benign_attack']} |"
            )
        lines += ["", "Definitions: see `results.json` `_meta`.", ""]
        return "\n".join(lines)


META = {
    "status": "side experiment on the one-class ConvAE baselines (task/autoencoder_benign_t{32,20,10,5}), not a "
    "thesis result (RULE 1); scoring only, no training; no split change",
    "metric": "window AUROC, attack split (positive) vs benign test split; mean ± sample sd (ddof 1) over seeds",
    "scores": "reconstruction = package Trainer.score 'error' (masked MSE over real rows of the window); "
    "mahalanobis = package Mahalanobis.from_state(runs/seed<k>/mahalanobis.npz).score(z) (fitted on benign train z "
    "at training time; not refitted)",
    "length_matched": "extract_baselines.length_matched (copied verbatim): AUROC inside each exact n_messages value, "
    "weighted by the number of attack windows at that value; values with one class only skipped; coverage = share "
    "of attack windows in usable strata",
    "length_linkstart_matched": "same estimator with strata = (n_messages, is_link_start); is_link_start = "
    "link_window_index == 0 (info field; equals the '#<k>' suffix of the window id, checked per split). Links are "
    "cut into consecutive non-overlapping crops from the first message (crop stride = T), so window k covers "
    "messages [kT, kT + n) of its link and only k = 0 starts at the link's first message (whose log_dtau is the "
    "missing-value 0).",
    "operating_points": "thresholds = p95 / p99 (np.quantile) of the benign val window scores per seed and score "
    "(compared with runs/seed<k>/summary.json); alarm = score > threshold; recall = share of attack windows "
    "flagged; benign FPR = share of benign test windows flagged",
    "bootstrap": f"cluster bootstrap over sender vehicles (vehicle key '<time window>:<sender id>' of the package "
    f"reader) of the benign test + attack windows; {BOOTSTRAP_REPS} replicates, numpy default_rng seed "
    f"{BOOTSTRAP_SEED} + T; one vehicle resample per replicate shared by all seeds / scores / metrics of an attack; "
    "statistic = mean over seeds of the weighted AUROC (weights = vehicle multiplicity); 95% percentile interval",
    "tracks": "track = link (receiver file, sender pseudonym, sender) = window id without its '#<k>' suffix; score = "
    "max / mean of the track's window scores (package TrackScores logic); benign test tracks vs test_gridsybil "
    "tracks",
    "length_only": "score = -n_messages on the same windows",
    "reference_sources": "T20/T10/T5: runs/seed<k>/test_results.json (3 dp). T32: seed 0 and seed 3 = notebook "
    "outputs in baselinepaper/01-our-studies/results.json (3 dp); seeds 1, 2 = runs/seed<k>/judge/recompute.json "
    "(judge full precision)",
}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("score", "analyze"))
    p.add_argument("--windows", type=int, nargs="+", default=list(WINDOWS))
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reps", type=int, default=BOOTSTRAP_REPS)
    a = p.parse_args(argv)
    if not Path("task/autoencoder_benign_t32/config.py").is_file():
        raise SystemExit("run from the repo root")
    sys.path.insert(0, str(Path.cwd()))
    t0 = time.time()
    if a.command == "score":
        for t in a.windows:
            Rescorer(Package(t), a.device, a.workers).run()
        print(f"scoring done in {time.time() - t0:.0f}s")
        return
    results = {}
    for t in a.windows:
        results[f"T{t}"] = Analysis(t, a.reps).run()
        print(f"T{t} analysed ({results[f'T{t}'].get('seconds')}s)", flush=True)
    meta = dict(META, git_commit=git("rev-parse", "HEAD"), analysis_seconds=round(time.time() - t0, 1))
    meta["scoring_seconds"] = {
        f"T{t}/seed{s}": json.loads((OUT_ROOT / f"T{t}" / f"seed{s}" / "provenance.json").read_text())[
            "scoring_seconds"
        ]
        for t in a.windows
        for s in SEEDS
    }
    Report(results, meta).write()
    print(f"analysis done in {time.time() - t0:.0f}s -> {OUT_ROOT}/results.json")


if __name__ == "__main__":
    main()
