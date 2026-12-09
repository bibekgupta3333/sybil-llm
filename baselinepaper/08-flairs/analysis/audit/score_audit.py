"""GridSybil AUROC on ghost-only vs. own-track vs. all positives, and with F14 near-copy benign windows removed.

Reads existing per-window score files only (no model is run). For every score source:

* positives = GridSybil test windows, negatives = the benign test windows of the same input;
* ghost / own-track is decided from the window id alone: own-track when the link's pseudonym is the attacker's
  ``k = 1`` pseudonym (``ghost_audit.GenuinePseudonyms.is_genuine``), ghost otherwise. This is the same rule that wrote
  ``ghost_flags_<input>.npz`` (cross-checked below where those files exist);
* F14 removal drops benign test windows of tracks flagged by ``nearcopy_audit.py`` (strict and relaxed rule, 3 m and
  1 m); for the T <= 32 all-folder inputs (T32 / T20 / T10 / T5 share one vehicle split) the T32_benign flags are
  mapped by track (scenario, run window, sender), for ``all/T32_benign_grid`` its own flags are used;
* a length-only control (score = -n_messages, the project's fixed rule) is computed on the same subsets.

Output: ``parts/scores.json``.
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np

import audit_lib as lib
from ghost_audit import GenuinePseudonyms

REPO = lib.REPO
ANALYSIS = os.path.dirname(lib.AUDIT_DIR)


def _ids(a) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


class TrackFlags:
    """F14 flags by track (scenario, run window, sender) from ``f14_flags_<input>__<rule>.npz``."""

    def __init__(self, input_tag: str):
        self.sets: dict[str, set] = {}
        for rule in ("strict", "relaxed"):
            path = os.path.join(lib.AUDIT_DIR, f"f14_flags_{input_tag}__{rule}.npz")
            if not os.path.exists(path):
                continue
            with np.load(path) as z:
                ids = _ids(z["ids"])
                for col, tag in (("near_copy_3m", "3m"), ("near_copy_1m", "1m")):
                    self.sets[f"{rule}_{tag}"] = {self.track(i) for i, f in zip(ids, z[col]) if f}

    @staticmethod
    def track(window_id: str) -> tuple[str, str, int]:
        w = lib.WindowId.parse(window_id)
        return w.scenario, "_".join(w.run.split("/")[1].split("_")[1:3]), w.sender


class InfoLabels:
    """id -> (label_name, n_messages) from an input's info shards (for mixed benign + attack score files)."""

    _cache: dict[str, dict] = {}

    @classmethod
    def get(cls, input_name: str, split: str) -> dict[str, tuple[str, int]]:
        key = f"{input_name}/{split}"
        if key not in cls._cache:
            cls._cache[key] = {
                w["id"]: (w["label_name"], int(w["n_messages"])) for w in lib.InfoReader(input_name).windows(split)
            }
        return cls._cache[key]


class Source:
    """One model run's test scores: negatives (benign test) and positives (GridSybil test) per score name."""

    def __init__(self, model: str, window: str, seed: str, f14_tag: str | None):
        self.model, self.window, self.seed, self.f14_tag = model, window, seed, f14_tag
        self.neg_ids: list[str] = []
        self.pos_ids: list[str] = []
        self.neg: dict[str, np.ndarray] = {}
        self.pos: dict[str, np.ndarray] = {}
        self.neg_n: np.ndarray | None = None
        self.pos_n: np.ndarray | None = None

    def set_split(self, ids, scores: dict, n, positive: bool) -> None:
        if positive:
            self.pos_ids, self.pos, self.pos_n = _ids(ids), scores, n
        else:
            self.neg_ids, self.neg, self.neg_n = _ids(ids), scores, n

    def set_mixed(self, ids, scores: dict, labels: dict[str, tuple[str, int]]) -> None:
        ids = _ids(ids)
        lab = np.asarray([labels[i][0] for i in ids])
        n = np.asarray([labels[i][1] for i in ids])
        pos, neg = lab == "GridSybil", lab == "Benign"
        self.set_split(np.asarray(ids)[pos], {k: v[pos] for k, v in scores.items()}, n[pos], True)
        self.set_split(np.asarray(ids)[neg], {k: v[neg] for k, v in scores.items()}, n[neg], False)


class SourceFinder:
    """Collects every known score file in the repository."""

    def __init__(self):
        self.sources: list[Source] = []

    @staticmethod
    def _seed(path: str) -> str:
        return os.path.basename(path.rstrip("/"))

    def masked_autoencoder(self) -> None:
        for path in sorted(glob.glob(os.path.join(REPO, "task/masked_autoencoder/runs/*/T*-seed*/scores"))):
            enc = path.split("/")[-3]
            window, seed = path.split("/")[-2].split("-")
            names = ("masked_recon", "full_recon", "mahalanobis")
            src = Source(f"masked_ae_{enc}", window, seed, self._f14_tag_benign(window))
            test = np.load(os.path.join(path, "test.npz"))
            grid = os.path.join(path, "test_gridsybil.npz")
            if os.path.exists(grid):
                g = np.load(grid)
                src.set_split(test["ids"], {k: test[k] for k in names}, test["n_messages"], False)
                src.set_split(g["ids"], {k: g[k] for k in names}, g["n_messages"], True)
            elif window == "T64":
                src.set_mixed(test["ids"], {k: test[k] for k in names}, InfoLabels.get("benign_gridsybil/T64", "test"))
            else:
                continue
            self.sources.append(src)

    @staticmethod
    def _f14_tag_benign(window: str) -> str | None:
        return "all_T32_benign" if window in ("T32", "T20", "T10", "T5") else None

    def timesnet(self) -> None:
        for path in sorted(glob.glob(os.path.join(REPO, "src/runs/evaluation/all/T32_benign/model-t32b-seed*/scores"))):
            run = path.split("/")[-2]
            if "short" in run:
                continue
            names = ("recon", "mahalanobis", "knn_k5")
            src = Source("timesnet_random_init" if run.endswith("random-init") else "timesnet", "T32", run, "all_T32_benign")
            t, g = np.load(os.path.join(path, "test.npz")), np.load(os.path.join(path, "test_gridsybil.npz"))
            src.set_split(t["ids"], {k: t[k] for k in names}, t["n_real_rows"], False)
            src.set_split(g["ids"], {k: g[k] for k in names}, g["n_real_rows"], True)
            self.sources.append(src)

    def oneclass_rescore(self) -> None:
        for path in sorted(glob.glob(os.path.join(ANALYSIS, "oneclass_rescore/T*/seed*/scores.npz"))):
            window, seed = path.split("/")[-3], path.split("/")[-2]
            z = np.load(path)
            split = np.asarray(_ids(z["split"]))
            names = ("reconstruction", "mahalanobis")
            src = Source("oneclass_convae", window, seed, self._f14_tag_benign(window))
            for name, positive in (("test", False), ("test_gridsybil", True)):
                m = split == name
                src.set_split(z["id"][m], {k: z[k][m] for k in names}, z["n_messages"][m], positive)
            self.sources.append(src)

    def npy_runs(self, package: str, window: str, input_name: str, f14_tag: str | None, recon: str, grid_split: bool) -> None:
        for run in sorted(glob.glob(os.path.join(REPO, f"task/{package}/runs/seed*"))):
            if not os.path.isdir(run) or run.endswith("_mac"):
                continue
            base = os.path.join(run, "scores") if os.path.isdir(os.path.join(run, "scores")) else run
            if not os.path.exists(os.path.join(base, "test_ids.npy")):
                continue
            src = Source(package, window, self._seed(run), f14_tag)

            def load(prefix):
                return np.load(os.path.join(base, f"{prefix}_ids.npy"), allow_pickle=True), {
                    "reconstruction": np.load(os.path.join(base, f"{prefix}_{recon}.npy")),
                    "mahalanobis": np.load(os.path.join(base, f"{prefix}_mahalanobis.npy")),
                }

            if grid_split:
                ids, s = load("test")
                src.set_split(ids, s, np.load(os.path.join(base, "test_n_messages.npy")), False)
                ids, s = load("test_gridsybil")
                src.set_split(ids, s, np.load(os.path.join(base, "test_gridsybil_n_messages.npy")), True)
            else:
                ids, s = load("test")
                src.set_mixed(ids, s, InfoLabels.get(input_name, "test"))
            self.sources.append(src)

    def supervised_rescore(self) -> None:
        ids_path = os.path.join(ANALYSIS, "other_rescore/scores/supervised_t32_ids.npz")
        if not os.path.exists(ids_path):
            return
        ids = np.load(ids_path)["grid_test"]
        for path in sorted(glob.glob(os.path.join(ANALYSIS, "other_rescore/scores/supervised_t32_seed*.npz"))):
            z = np.load(path)
            seed = os.path.basename(path).split("_")[-1].split(".")[0]
            src = Source("supervised_convae_head", "T32", seed, "all_T32_benign_grid")
            src.set_mixed(ids, {"prob": z["grid_test__prob"]}, InfoLabels.get("all/T32_benign_grid", "test"))
            self.sources.append(src)

    def collect(self) -> list[Source]:
        self.masked_autoencoder()
        self.timesnet()
        self.oneclass_rescore()
        self.npy_runs("autoencoder_t32", "T32", "all/T32_benign_grid", "all_T32_benign_grid", "reconstruction", False)
        self.npy_runs("autoencoder_t64", "T64", "benign_gridsybil/T64", None, "recon_error", False)
        self.npy_runs("autoencoder_benign_t48", "T48", "benign_gridsybil/T48_benign", None, "reconstruction", True)
        self.supervised_rescore()
        return self.sources


class Scorer:
    """AUROC of every score of a source on the subsets: all / ghost / own-track positives; F14-cleaned negatives."""

    def __init__(self):
        self.flags = {tag: TrackFlags(tag) for tag in ("all_T32_benign", "all_T32_benign_grid")}

    def evaluate(self, src: Source) -> dict:
        own = np.asarray([GenuinePseudonyms.is_genuine(w.sender_pseudo, w.sender) for w in map(lib.WindowId.parse, src.pos_ids)])
        subsets_pos = {"all": np.ones(len(own), bool), "ghost": ~own, "own_track": own}
        subsets_neg = {"all": np.ones(len(src.neg_ids), bool)}
        if src.f14_tag and self.flags[src.f14_tag].sets:
            tracks = [TrackFlags.track(i) for i in src.neg_ids]
            for name, flagged in self.flags[src.f14_tag].sets.items():
                subsets_neg[f"f14_removed_{name}"] = np.asarray([t not in flagged for t in tracks])
        out = {
            "n_pos": len(own),
            "n_ghost": int((~own).sum()),
            "n_own_track": int(own.sum()),
            "n_neg": len(src.neg_ids),
            "n_neg_removed": {k: int((~v).sum()) for k, v in subsets_neg.items() if k != "all"},
            "auroc": {},
        }
        scores = dict(src.pos)
        if src.pos_n is not None and src.neg_n is not None:
            scores["length_only"] = None
        for score in scores:
            if score == "length_only":
                p, n = -np.asarray(src.pos_n, np.float64), -np.asarray(src.neg_n, np.float64)
            else:
                p, n = np.asarray(src.pos[score], np.float64), np.asarray(src.neg[score], np.float64)
            res = {}
            for pn, pm in subsets_pos.items():
                res[pn] = lib.auroc(p[pm], n)
            for nn, nm in subsets_neg.items():
                if nn != "all":
                    res[f"all_vs_{nn}"] = lib.auroc(p, n[nm])
                    res[f"ghost_vs_{nn}"] = lib.auroc(p[~own], n[nm])
            out["auroc"][score] = res
        return out


def ghost_file_crosscheck() -> dict:
    """Checks that the id-based ghost rule equals the ghost flags written by ``ghost_audit.py``."""
    out = {}
    for path in sorted(glob.glob(os.path.join(lib.AUDIT_DIR, "ghost_flags_*.npz"))):
        with np.load(path) as z:
            own = np.asarray([GenuinePseudonyms.is_genuine(w.sender_pseudo, w.sender) for w in map(lib.WindowId.parse, _ids(z["ids"]))])
            out[os.path.basename(path)] = int((own != z["own_track"]).sum())
    return out


def aggregate(rows: list[dict]) -> dict:
    """Mean and sample sd over seeds per (model, window, score, subset)."""
    acc = defaultdict(list)
    for r in rows:
        for score, res in r["auroc"].items():
            for subset, v in res.items():
                acc[(r["model"], r["window"], score, subset)].append(v)
    out = defaultdict(dict)
    for (model, window, score, subset), vals in sorted(acc.items()):
        v = np.asarray(vals, np.float64)
        out[f"{model}|{window}|{score}"][subset] = {
            "mean": float(np.nanmean(v)),
            "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
            "n_seeds": len(v),
        }
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    sources = SourceFinder().collect()
    scorer = Scorer()
    rows = []
    for src in sources:
        r = {"model": src.model, "window": src.window, "seed": src.seed, "f14_flags": src.f14_tag} | scorer.evaluate(src)
        rows.append(r)
        print(src.model, src.window, src.seed, {k: round(v["all"], 4) for k, v in r["auroc"].items()}, flush=True)
    lib.write_json(
        os.path.join(lib.PARTS_DIR, "scores.json"),
        {"method": __doc__, "ghost_rule_crosscheck_mismatches": ghost_file_crosscheck(), "runs": rows, "summary": aggregate(rows)},
    )


if __name__ == "__main__":
    main()
