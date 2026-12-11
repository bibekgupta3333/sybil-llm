"""Review v3 metrics: AUPRC, recall at 1% test FPR, operating point at the benign-val 99th percentile, and paired
cluster-bootstrap AUROC differences against the F2MD checks and the kinematic residual (GridSybil, T = 32 and 5).

Run from the repo root with the training venv (CPU; no model is trained; every input is read only):

    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/metrics/metrics.py [--workers 6] [--reps 1000]

Prerequisite: `supervised_scores.py` (this folder) has written `scores/supervised_T<T>_seed<k>.npz`, the per-window
scores of the supervised ConvAE runs that saved none (inference with the runs' best.pt).

Rows = the paper's Tables 2-4 (main.tex `tab:gridsybil`, `tab:other`, `tab:timesnet`): every model / score at every T
the paper reports, the four attacks where the paper reports them, seeds 0-3 (TimesNet, contaminated TimesNet and the
simple baselines: one fit / seed 0, as in the paper). Simple baselines are added at T = 5 too (the paper quotes F2MD and
the residual at T = 5 in the text; they are the T = 5 references of part 2). Length-matched rows of the paper are the
same score as their raw row: their extra metrics are the raw row's; Eq. (1) enters part 2.

Conventions (as `controls_v2/controls.py` and `other_rescore/common.py`, whose `RankAuc`, `ClusterBootstrap`,
`WindowIds`, `ci`, `summarise`, `BOOTSTRAP_SEED` = 20261205 are reused): positives = attack test windows, negatives =
benign test windows of the same input; higher score = more anomalous; n = real rows; cluster = sender vehicle key
`<group>:<sender>` parsed from the window id; 1000 cluster-bootstrap replicates; every seed is re-weighted by the same
replicate and the statistic is the seed mean; percentile 95% interval. Eq. (1) = length-matched AUROC: AUROC inside
each exact n, weighted by the attack windows A_n, strata with one class skipped.

Part 1 metrics per row and seed:
  * AUPRC = average precision (sklearn definition: sum over thresholds of (R_k - R_{k-1}) P_k, tied scores form one
    threshold), with the test positive prevalence (= the AUPRC of a random score);
  * recall at a test FPR of exactly 1%: the ROC curve (tie groups as vertices, from (0, 0)) linearly interpolated at
    FPR = 0.01 (= a randomised threshold inside the tie group that crosses 1%);
  * operating point: threshold = np.quantile(benign val scores, 0.99) per seed (the paper's p95 rule with q = 0.99),
    alarm = score > threshold; recall and realised benign test FPR. The threshold is held fixed in the bootstrap (test
    vehicles are resampled, val is not). Rows whose val is mixed (unlabelled ConvAE, contaminated TimesNet) use the
    benign val windows (labels read for the threshold only) and also report the label-free mixed-val p99 point;
    supervised rows use the benign windows of their labelled val split.
  * the length-only rule (score -n, larger = shorter window) on the same test windows and, where the row has val
    windows with n, at its own benign-val p99.
Part 2: GridSybil at T = 32 and 5. For every paper row: AUROC(row) - AUROC(reference), raw and Eq. (1), reference =
F2MD (share of flagged messages, `simple_baselines` f2md_frac) and the kinematic residual (residual_mean). Same
replicates for both members (paired), seed mean for multi-seed rows, windows = the row's test windows that the
reference scores (F2MD / residual are scored on every val / test window of all/T<T>_benign; rows on the
benign + GridSybil input (unlabelled, supervised) are restricted to the intersection, stated per row; ids, labels and
n are asserted equal on the shared windows).
Writes `results.json`, `results.md`, `provenance.json` next to this file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent.parent
sys.path.insert(0, str(ANALYSIS / "other_rescore"))
from common import BOOTSTRAP_SEED, INPUT_ROOT, ClusterBootstrap, InfoLabels, RankAuc, WindowIds, as_str, ci, summarise, write_json  # noqa: E402

SEEDS = (0, 1, 2, 3)
ATTACK_SPLIT = {"GridSybil": "test_gridsybil", "DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}
OTHER = ("DataReplay", "DoSRandom", "DoSDisruptive")
SIMPLE = {"f2md": "F2MD checks (share of flagged messages)", "residual": "Kinematic residual (mean)", "knn5": "Raw kNN-5", "iforest": "Isolation Forest"}
TARGET_FPR = 0.01
VAL_Q = 0.99
READ_FILES: set[str] = set()


def track(path) -> Path:
    """Records a file as an input (hashed into provenance.json)."""
    p = Path(path)
    READ_FILES.add(str(p))
    return p


def npload(path, **kw):
    return np.load(track(path), **kw)


def controls_v2():
    """`controls_v2/controls.py` imported under its own name (its Sources are the paper rows' test loaders)."""
    if "cv2_controls" not in sys.modules:
        spec = importlib.util.spec_from_file_location("cv2_controls", ANALYSIS / "controls_v2" / "controls.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cv2_controls"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["cv2_controls"]


class Info:
    """InfoLabels per split folder (and link labels), loaded once per process; info files are tracked."""

    _store: dict = {}
    _links: dict = {}

    @classmethod
    def get(cls, split_dir: str) -> InfoLabels:
        if split_dir not in cls._store:
            for f in sorted((INPUT_ROOT / split_dir).glob("*/*_info.json")):
                track(f)
            cls._store[split_dir] = InfoLabels(INPUT_ROOT / split_dir)
        return cls._store[split_dir]

    @classmethod
    def links(cls, split_dir: str) -> dict:
        if split_dir not in cls._links:
            cls._links[split_dir] = cls.get(split_dir).link_labels()
        return cls._links[split_dir]


# ------------------------------------------------------------------------------------------------ row data
@dataclass
class RowData:
    """Test windows (shared by every seed) + per-seed test scores and benign val scores of one paper row."""

    ids: np.ndarray
    y: np.ndarray
    n: np.ndarray
    scores: dict  # seed -> (N,)
    val: dict = field(default_factory=dict)  # seed -> benign val scores
    val_n: np.ndarray | None = None  # benign val n (length-only threshold)
    val_mixed: dict = field(default_factory=dict)  # seed -> label-free mixed val scores
    input_name: str = ""
    notes: list = field(default_factory=list)


def _cat(neg, pos):
    return np.r_[neg, pos]


class Loader:
    """(model, score, T, attack) -> RowData. Test windows come from `controls_v2.Sources` where it covers the row."""

    MAE_VAL = "task/masked_autoencoder/runs/{enc}/T{t}-seed{s}/scores/val.npz"

    def __init__(self) -> None:
        self.cv = controls_v2()

    # test windows through controls_v2 -------------------------------------------------------------
    def _cv_rows(self, model: str, score: str, t: int, attack: str, seeds) -> RowData:
        pairs = {}
        for s in seeds:
            pairs[s] = self.cv.Sources.load(model, t, attack, s)
        ref = pairs[seeds[0]]
        for s, p in pairs.items():
            if not (np.array_equal(p.ids, ref.ids) and np.array_equal(p.y, ref.y) and np.array_equal(p.n, ref.n)):
                raise ValueError(f"{model} T{t} {attack} seed {s}: windows differ from seed {seeds[0]}")
        return RowData(ref.ids, ref.y, ref.n, {s: p.scores[score] for s, p in pairs.items()}, input_name=ref.input_name)

    def _track_cv_files(self, model: str, t: int, attack: str, seeds) -> None:
        """Files the controls_v2 loaders read (tracked for provenance)."""
        a = ATTACK_SPLIT[attack]
        for s in seeds:
            if model == "oc_convae":
                if t <= 32:
                    track(ANALYSIS / f"oneclass_rescore/T{t}/seed{s}/scores.npz")
                elif t == 48:
                    for p in ("test", "test_gridsybil"):
                        for k in ("ids", "n_messages", "reconstruction", "mahalanobis"):
                            track(f"task/autoencoder_benign_t48/runs/seed{s}/scores/{p}_{k}.npy")
                else:
                    track(f"task/encoder/runs/ae-seed{s}/scores_test.npz")
            elif model in ("mae_mlp", "mae_resnet"):
                enc = model.split("_")[1]
                track(f"task/masked_autoencoder/runs/{enc}/T{t}-seed{s}/scores/test.npz")
                if t != 64:
                    track(f"task/masked_autoencoder/runs/{enc}/T{t}-seed{s}/scores/{a}.npz")
            elif model == "unl_convae":
                if t == 64:
                    for k in ("ids", "n_messages", "recon_error", "mahalanobis"):
                        track(f"task/autoencoder_t64/runs/seed{s}/test_{k}.npy")
                    track(f"task/autoencoder_t64/runs/seed{s}/summary.json")
                elif t == 48:
                    track(f"task/autoencoder/runs/seed{s}/mahalanobis_eval/test_scores.npz")
                    track(f"task/autoencoder/runs/seed{s}/mahalanobis_eval/metrics.json")
                else:
                    for k in ("ids", "n_messages", "reconstruction", "mahalanobis"):
                        track(f"task/autoencoder_t{t}/runs/seed{s}/scores/test_{k}.npy")
                    track(f"task/autoencoder_t{t}/runs/seed{s}/summary.json")
            elif model == "sup_convae":
                if t == 64:
                    track(f"task/autoencoder_st_t64/runs/seed{s}/test_scores.npz")
                else:
                    track(ANALYSIS / f"other_rescore/scores/supervised_t32_seed{s}.npz")
                    track(ANALYSIS / "other_rescore/scores/supervised_t32_ids.npz")
            elif model.startswith("timesnet"):
                folder = "model-t32b-seed0" if model == "timesnet_pt" else "model-t32b-seed0-random-init"
                d = Path(f"src/runs/evaluation/all/T32_benign/{folder}/scores")
                track(d / "test.npz")
                track(d / f"{a}.npz")
        if model in ("mae_mlp", "mae_resnet") and t == 64:
            Info.get("benign_gridsybil/T64/test")
        if model == "unl_convae":
            Info.get({64: "benign_gridsybil/T64/test", 48: "benign_gridsybil/T48/test"}.get(t, "all/T32_benign_grid/test"))
        if model == "sup_convae" and t == 32:
            Info.get("all/T32_benign_grid/test")
            if attack != "GridSybil":
                Info.get(f"all/T32_benign/{a}")

    # benign val -----------------------------------------------------------------------------------
    def _val_oc(self, t: int, score: str, s: int) -> tuple[np.ndarray, np.ndarray | None]:
        if t <= 32:
            z = npload(ANALYSIS / f"oneclass_rescore/T{t}/seed{s}/scores.npz")
            m = z["split"].astype(str) == "val"
            return z[score][m].astype(np.float64), z["n_messages"][m].astype(np.int64)
        if t == 48:
            d = Path(f"task/autoencoder_benign_t48/runs/seed{s}/scores")
            return npload(d / f"val_{score}.npy").astype(np.float64), npload(d / "val_n_messages.npy").astype(np.int64)
        z = npload(f"task/encoder/runs/ae-seed{s}/scores_val.npz")
        key = {"reconstruction": "recon_error", "mahalanobis": "mahalanobis"}[score]
        return z[key].astype(np.float64), None

    def _val_unl(self, t: int, score: str, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(val scores, val n, val is_attack); labels from the split's info (T64 / T48: the train split the val draw
        comes from; T <= 32: link labels of all/T32_benign_grid val, the same vehicle split)."""
        if t == 64:
            d = Path(f"task/autoencoder_t64/runs/seed{s}")
            ids = as_str(npload(d / "val_ids.npy", allow_pickle=True))
            sc = npload(d / {"recon": "val_recon_error.npy", "mahalanobis": "val_mahalanobis.npy"}[score]).astype(np.float64)
            n = npload(d / "val_n_messages.npy").astype(np.int64)
            y = Info.get("benign_gridsybil/T64/train").column(ids, "is_attack")
        elif t == 48:
            z = npload(f"task/autoencoder/runs/seed{s}/mahalanobis_eval/val_scores.npz")
            ids = as_str(z["ids"])
            sc = z[{"recon": "recon_error", "mahalanobis": "mahalanobis"}[score]].astype(np.float64)
            n = z["n_messages"].astype(np.int64)
            y = Info.get("benign_gridsybil/T48/train").column(ids, "is_attack")
        else:
            d = Path(f"task/autoencoder_t{t}/runs/seed{s}/scores")
            ids = as_str(npload(d / "val_ids.npy", allow_pickle=True))
            sc = npload(d / {"recon": "val_reconstruction.npy", "mahalanobis": "val_mahalanobis.npy"}[score]).astype(np.float64)
            n = npload(d / "val_n_messages.npy").astype(np.int64)
            links = Info.links("all/T32_benign_grid/val")
            y = np.asarray([links[i.rpartition("#")[0]] for i in ids])
        return sc, n, y

    def _sup_file(self, t: int, s: int):
        return npload(HERE / f"scores/supervised_T{t}_seed{s}.npz", allow_pickle=False)

    def _sup_val(self, t: int, score: str, s: int) -> tuple[np.ndarray, np.ndarray]:
        z = self._sup_file(t, s)
        ids = as_str(z["val_ids"])
        info = {64: "benign_gridsybil/T64/train", 48: "benign_gridsybil/T48_tvt/val"}.get(t, f"all/T{t}_benign_grid/val")
        y = Info.get(info).column(ids, "is_attack")
        if not np.array_equal(Info.get(info).column(ids, "n_messages"), z["val_n"]):
            raise ValueError(f"supervised T{t} seed {s}: val n differs from info")
        m = y == 0
        return z[f"val_{score}"][m], z["val_n"][m].astype(np.int64)

    # rows -----------------------------------------------------------------------------------------
    def load(self, model: str, score: str, t: int, attack: str) -> RowData:
        seeds = (0,) if model.startswith(("timesnet", "mix10", "simple")) else SEEDS
        if model in ("oc_convae", "mae_mlp", "mae_resnet", "unl_convae", "timesnet_pt", "timesnet_ri") or (model == "sup_convae" and t in (64, 32)):
            self._track_cv_files(model, t, attack, seeds)
            row = self._cv_rows(model, score, t, attack, seeds)
        elif model == "sup_convae":
            row = self._sup_rows(score, t, attack)
        elif model == "mix10":
            row = self._mix10_row(score, attack)
        elif model == "simple":
            row = self._simple_row(score, t, attack)
        elif model == "length_only":
            row = self._length_row(t, attack)
        else:
            raise KeyError(model)
        self._attach_val(row, model, score, t, seeds)
        return row

    def _attach_val(self, row: RowData, model: str, score: str, t: int, seeds) -> None:
        if model == "oc_convae":
            for s in seeds:
                row.val[s], vn = self._val_oc(t, score, s)
                if vn is not None:
                    row.val_n = vn
            if row.val_n is None:  # T64: same benign val windows as the masked AE T64 cell (count asserted)
                vn = npload(self.MAE_VAL.format(enc="mlp", t=t, s=0))["n_messages"].astype(np.int64)
                if len(vn) != len(row.val[seeds[0]]):
                    raise ValueError("T64 one-class val count != masked AE T64 val count")
                row.val_n = vn
                row.notes.append("val scores of task/encoder ae-seed<k> carry no ids / n: length-only val n from the masked AE T64 val (same 12,149 benign val windows, count asserted)")
        elif model in ("mae_mlp", "mae_resnet"):
            enc = model.split("_")[1]
            for s in seeds:
                z = npload(self.MAE_VAL.format(enc=enc, t=t, s=s))
                row.val[s] = z[score].astype(np.float64)
                row.val_n = z["n_messages"].astype(np.int64)
        elif model == "unl_convae":
            for s in seeds:
                sc, n, y = self._val_unl(t, score, s)
                row.val[s] = sc[y == 0]
                row.val_mixed[s] = sc
                row.val_n = n[y == 0]
            row.notes.append("unlabelled: the package's val is mixed (benign + GridSybil, no label in training); val p99 here = benign val windows (labels used for the threshold only); val_mixed_p99 = the label-free rule")
        elif model == "sup_convae":
            for s in seeds:
                row.val[s], row.val_n = self._sup_val(t, {"prob": "prob", "error": "error"}[score], s)
            row.notes.append("supervised: val p99 = benign windows of the labelled val split (the paper's operating point is the val 5%-FPR / max-F1 threshold); val scores from supervised_scores.py (inference)")
        elif model in ("timesnet_pt", "timesnet_ri"):
            folder = "model-t32b-seed0" if model == "timesnet_pt" else "model-t32b-seed0-random-init"
            z = npload(f"src/runs/evaluation/all/T32_benign/{folder}/scores/val.npz")
            row.val[0] = z[score].astype(np.float64)
            row.val_n = z["n_real_rows"].astype(np.int64)
        elif model == "length_only":
            pass  # set by _length_row
        elif model in ("mix10", "simple"):
            pass  # set by their loaders

    def _sup_rows(self, score: str, t: int, attack: str) -> RowData:
        if attack != "GridSybil":
            raise KeyError(attack)
        info = "benign_gridsybil/T48_tvt/test" if t == 48 else f"all/T{t}_benign_grid/test"
        ref = None
        scores = {}
        for s in SEEDS:
            z = self._sup_file(t, s)
            ids = as_str(z["test_ids"])
            if ref is None:
                y = Info.get(info).column(ids, "is_attack")
                if not np.array_equal(Info.get(info).column(ids, "n_messages"), z["test_n"]):
                    raise ValueError(f"supervised T{t}: test n differs from info")
                ref = (ids, y, z["test_n"].astype(np.int64))
            elif not np.array_equal(ids, ref[0]):
                raise ValueError(f"supervised T{t} seed {s}: test ids differ")
            scores[s] = z[f"test_{score}"]
        return RowData(ref[0], ref[1], ref[2], scores, input_name=info.rsplit("/", 1)[0])

    def _mix10_row(self, score: str, attack: str) -> RowData:
        a = ATTACK_SPLIT[attack]
        d = Path(f"src/runs/evaluation/all/T32_mix10_{a[5:]}/model-t32m10-{a[5:]}-seed0/scores")
        b, p = npload(d / "test.npz"), npload(d / f"{a}.npz")
        ids = _cat(as_str(b["ids"]), as_str(p["ids"]))
        y = _cat(np.zeros(len(b["ids"]), int), np.ones(len(p["ids"]), int))
        n = _cat(b["n_real_rows"], p["n_real_rows"]).astype(np.int64)
        row = RowData(ids, y, n, {0: _cat(b[score], p[score]).astype(np.float64)}, input_name=f"all/T32_benign (encoder trained on all/T32_mix10_{a[5:]})")
        v = npload(d / "val.npz")
        clean = set(as_str(npload("src/runs/evaluation/all/T32_benign/model-t32b-seed0/scores/val.npz")["ids"]))
        vid = as_str(v["ids"])
        benign = np.asarray([i in clean for i in vid])
        row.val[0] = v[score][benign].astype(np.float64)
        row.val_n = v["n_real_rows"][benign].astype(np.int64)
        row.val_mixed[0] = v[score].astype(np.float64)
        row.notes.append(f"contaminated TimesNet: val is mixed ({int(benign.sum())} benign + {int((~benign).sum())} contaminant windows, contaminant = val ids not in the clean run's benign val); val p99 = benign val windows, val_mixed_p99 = the stored rule's population")
        return row

    # simple baselines ------------------------------------------------------------------------------
    @staticmethod
    def simple_split(t: int, split: str) -> dict:
        """ids, n and the four paper scores of one split of all/T<T>_benign (F2MD joined by id)."""
        z = npload(ANALYSIS / f"simple_baselines/scores/T{t}/{split}.npz")
        f = SimpleCache.f2md(t)
        ids = as_str(z["ids"])
        idx = np.asarray([f["pos"][i] for i in ids])
        n = z["n"].astype(np.int64)
        if not np.array_equal(f["n"][idx], n):
            raise ValueError(f"T{t} {split}: F2MD n differs from window n")
        return {
            "ids": ids,
            "n": n,
            "f2md": f["n_flagged"][idx].astype(np.float64) / n,
            "residual": z["residual_mean"].astype(np.float64),
            "knn5": z["knn5"].astype(np.float64),
            "iforest": z["iforest"].astype(np.float64),
        }

    def _simple_row(self, score: str, t: int, attack: str) -> RowData:
        b, p = SimpleCache.split(t, "test"), SimpleCache.split(t, ATTACK_SPLIT[attack])
        ids = _cat(b["ids"], p["ids"])
        row = RowData(ids, _cat(np.zeros(len(b["ids"]), int), np.ones(len(p["ids"]), int)), _cat(b["n"], p["n"]), {0: _cat(b[score], p[score])}, input_name=f"all/T{t}_benign")
        v = SimpleCache.split(t, "val")
        row.val[0], row.val_n = v[score], v["n"]
        return row

    def _length_row(self, t: int, attack: str) -> RowData:
        """Length only (-n) on the one-class test windows of T (the paper's Length-only rows)."""
        oc = self._cv_rows("oc_convae", "reconstruction", t, attack, (0,))
        self._track_cv_files("oc_convae", t, attack, (0,))
        row = RowData(oc.ids, oc.y, oc.n, {0: -oc.n.astype(np.float64)}, input_name=oc.input_name)
        if t <= 32:
            _, vn = self._val_oc(t, "reconstruction", 0)
        else:
            vn = npload(self.MAE_VAL.format(enc="mlp", t=t, s=0))["n_messages"].astype(np.int64)
        row.val[0], row.val_n = -vn.astype(np.float64), vn
        return row


class SimpleCache:
    _f2md: dict = {}
    _split: dict = {}

    @classmethod
    def f2md(cls, t: int) -> dict:
        if t not in cls._f2md:
            z = npload(ANALYSIS / f"simple_baselines/scores/T{t}/f2md.npz")
            ids = as_str(z["ids"])
            cls._f2md[t] = {"pos": {i: k for k, i in enumerate(ids)}, "n": z["n"].astype(np.int64), "n_flagged": z["n_flagged"]}
        return cls._f2md[t]

    @classmethod
    def split(cls, t: int, split: str) -> dict:
        if (t, split) not in cls._split:
            cls._split[(t, split)] = Loader.simple_split(t, split)
        return cls._split[(t, split)]


# ------------------------------------------------------------------------------------------------ metrics
class Curve:
    """One score vector sorted once (descending, tie groups); weighted AP, recall at a fixed FPR, AUROC."""

    def __init__(self, y: np.ndarray, score: np.ndarray) -> None:
        y = np.asarray(y).astype(np.int8)
        s = np.asarray(score, np.float64)
        if not np.all(np.isfinite(s)):
            raise ValueError("non-finite score")
        order = np.argsort(-s, kind="mergesort")
        ss = s[order]
        new = np.r_[True, ss[1:] != ss[:-1]]
        g = np.cumsum(new) - 1
        self.group = np.empty(len(y), np.int64)
        self.group[order] = g
        self.n_groups = int(g[-1]) + 1
        self.y = y

    def _ab(self, w):
        w = np.ones(len(self.y)) if w is None else w
        a = np.bincount(self.group, weights=w * self.y, minlength=self.n_groups)
        b = np.bincount(self.group, weights=w * (1 - self.y), minlength=self.n_groups)
        return a, b

    def metrics(self, w: np.ndarray | None = None) -> tuple[float, float]:
        """(average precision, recall at FPR = TARGET_FPR by linear interpolation of the ROC vertices)."""
        a, b = self._ab(w)
        tp, fp = np.cumsum(a), np.cumsum(b)
        p, n = tp[-1], fp[-1]
        keep = a > 0
        ap = float(np.sum(a[keep] / p * tp[keep] / (tp[keep] + fp[keep])))
        fpr = np.r_[0.0, fp / n]
        tpr = np.r_[0.0, tp / p]
        k = int(np.searchsorted(fpr, TARGET_FPR, side="left"))
        if k >= len(fpr):
            r = 1.0
        else:
            f0, f1, t0, t1 = fpr[k - 1], fpr[k], tpr[k - 1], tpr[k]
            r = float(t0 + (t1 - t0) * (TARGET_FPR - f0) / (f1 - f0)) if f1 > f0 else float(t1)
        return ap, r


def operating(y: np.ndarray, score: np.ndarray, val: np.ndarray, w: np.ndarray | None = None, th: float | None = None) -> dict:
    th = float(np.quantile(val, VAL_Q)) if th is None else th
    alarm = score > th
    w = np.ones(len(y)) if w is None else w
    pos, neg = y == 1, y == 0
    return {"threshold": th, "recall": float(np.sum(w[pos] * alarm[pos]) / np.sum(w[pos])), "fpr": float(np.sum(w[neg] * alarm[neg]) / np.sum(w[neg])), "val_alarm_rate": float((val > th).mean())}


def row_job(spec: dict) -> dict:
    """Part 1 for one row: per-seed point metrics, seed means / sds, bootstrap CI of the seed means; length only."""
    t0 = time.time()
    READ_FILES.clear()
    row = Loader().load(spec["model"], spec["score"], spec["t"], spec["attack"])
    seeds = sorted(row.scores)
    y, n = row.y, row.n
    if not ((y == 0).any() and (y == 1).any()):
        raise ValueError("one class only")
    w_ids = WindowIds.parse(row.ids)
    out = {**{k: spec[k] for k in ("table", "model", "score", "t", "attack", "label")}, "seeds": seeds, "input": row.input_name, "notes": row.notes}
    out["n_pos"], out["n_neg"] = int(y.sum()), int((y == 0).sum())
    out["prevalence"] = out["n_pos"] / len(y)
    out["n_clusters"] = int(len(np.unique(w_ids.vehicle)))
    curves = {s: Curve(y, row.scores[s]) for s in seeds}
    per = {}
    ths = {}
    for s in seeds:
        sc = row.scores[s]
        ap, r1 = curves[s].metrics()
        per[s] = {"auroc": RankAuc(y, sc).evaluate()[0], "auroc_length_matched": RankAuc(y, sc, n).evaluate()[0], "auprc": ap, "recall_at_fpr_1pct": r1}
        if s in row.val:
            op = operating(y, sc, row.val[s])
            ths[s] = op["threshold"]
            per[s]["val_p99"] = op
            per[s]["n_val_benign"] = int(len(row.val[s]))
        if s in row.val_mixed:
            per[s]["val_mixed_p99"] = operating(y, sc, row.val_mixed[s])
    out["per_seed"] = per
    keys = ["auroc", "auroc_length_matched", "auprc", "recall_at_fpr_1pct"]
    out["summary"] = {k: summarise([per[s][k] for s in seeds]) for k in keys}
    if ths:
        for k in ("recall", "fpr", "threshold"):
            out["summary"][f"val_p99_{k}"] = summarise([per[s]["val_p99"][k] for s in seeds])
    if row.val_mixed:
        for k in ("recall", "fpr"):
            out["summary"][f"val_mixed_p99_{k}"] = summarise([per[s]["val_mixed_p99"][k] for s in seeds])
    out["has_val"] = bool(ths)
    # length-only on the same windows
    lo = -n.astype(np.float64)
    lc = Curve(y, lo)
    ap, r1 = lc.metrics()
    out["length_only"] = {"auroc": RankAuc(y, lo).evaluate()[0], "auprc": ap, "recall_at_fpr_1pct": r1}
    if row.val_n is not None:
        out["length_only"]["val_p99"] = operating(y, lo, -row.val_n.astype(np.float64))
    # bootstrap of the seed means
    reps = spec["reps"]
    boot = ClusterBootstrap(w_ids.vehicle, reps=reps, seed=BOOTSTRAP_SEED)
    names = ["auprc", "recall_at_fpr_1pct"] + (["val_p99_recall", "val_p99_fpr"] if ths else [])
    arr = {k: np.empty(reps) for k in names}
    alarms = {s: row.scores[s] > ths[s] for s in ths}
    pos, neg = y == 1, y == 0
    for r in range(reps):
        w = boot.weights(r)
        m = [curves[s].metrics(w) for s in seeds]
        arr["auprc"][r] = np.mean([v[0] for v in m])
        arr["recall_at_fpr_1pct"][r] = np.mean([v[1] for v in m])
        if ths:
            wp, wn = w[pos].sum(), w[neg].sum()
            arr["val_p99_recall"][r] = np.mean([np.sum(w[pos] * alarms[s][pos]) / wp for s in ths])
            arr["val_p99_fpr"][r] = np.mean([np.sum(w[neg] * alarms[s][neg]) / wn for s in ths])
    out["bootstrap_ci_seed_mean"] = {k: ci(v) for k, v in arr.items()}
    out["files_read"] = sorted(READ_FILES)
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------------------------------------ part 2
def reference_scores(t: int) -> dict:
    """F2MD / residual scores, n and the label implied by the split, keyed by id, over val + test + test_gridsybil."""
    out = {}
    for split, lab in (("val", 0), ("test", 0), ("test_gridsybil", 1)):
        d = SimpleCache.split(t, split)
        for k, i in enumerate(d["ids"]):
            out[i] = (d["f2md"][k], d["residual"][k], d["n"][k], lab, split)
    return out


def pair_job(spec: dict) -> dict:
    """Part 2 for one (row, T): paired cluster bootstrap of AUROC(row) - AUROC(F2MD / residual), raw and Eq. (1)."""
    t0 = time.time()
    READ_FILES.clear()
    t = spec["t"]
    row = Loader().load(spec["model"], spec["score"], t, "GridSybil")
    ref = reference_scores(t)
    ids = row.ids
    hit = np.asarray([i in ref for i in ids])
    out = {**{k: spec[k] for k in ("model", "score", "t", "label")}, "input": row.input_name, "n_row_windows": int(len(ids)), "n_shared": int(hit.sum())}
    sel = np.flatnonzero(hit)
    ids_s = ids[sel]
    y = row.y[sel]
    n = row.n[sel]
    r = [ref[i] for i in ids_s]
    ref_y = np.asarray([v[3] for v in r])
    ref_n = np.asarray([v[2] for v in r])
    splits = np.asarray([v[4] for v in r])
    assert np.array_equal(ref_y, y), "labels differ between the row and the reference on shared windows"
    assert np.array_equal(ref_n, n), "n differs between the row and the reference on shared windows"
    out["shared_from_reference_splits"] = {s: int((splits == s).sum()) for s in np.unique(splits)}
    out["same_window_set_as_reference_test"] = bool(hit.all() and set(splits) <= {"test", "test_gridsybil"} and len(ids) == sum(1 for v in ref.values() if v[4] != "val"))
    out["n_pos"], out["n_neg"] = int(y.sum()), int((y == 0).sum())
    vehicle = WindowIds.parse(ids_s).vehicle
    seeds = sorted(row.scores)
    refs = {"f2md": np.asarray([v[0] for v in r]), "residual": np.asarray([v[1] for v in r])}
    model_raw = [RankAuc(y, row.scores[s][sel]) for s in seeds]
    model_lm = [RankAuc(y, row.scores[s][sel], n) for s in seeds]
    boot = ClusterBootstrap(vehicle, reps=spec["reps"], seed=BOOTSTRAP_SEED)
    out["n_clusters"] = boot.n_clusters
    out["row_auroc_raw_seed_mean"] = float(np.mean([m.evaluate()[0] for m in model_raw]))
    out["row_auroc_lm_seed_mean"] = float(np.mean([m.evaluate()[0] for m in model_lm]))
    res = {}
    ref_auc = {k: (RankAuc(y, v), RankAuc(y, v, n)) for k, v in refs.items()}
    d = {f"{k}_{m}": np.empty(boot.reps) for k in refs for m in ("raw", "lm")}
    for rep in range(boot.reps):
        w = boot.weights(rep)
        mr = np.mean([m.evaluate(w)[0] for m in model_raw])
        ml = np.mean([m.evaluate(w)[0] for m in model_lm])
        for k, (ra, rl) in ref_auc.items():
            d[f"{k}_raw"][rep] = mr - ra.evaluate(w)[0]
            d[f"{k}_lm"][rep] = ml - rl.evaluate(w)[0]
    for k, (ra, rl) in ref_auc.items():
        for m, (rowv, refv) in (("raw", (out["row_auroc_raw_seed_mean"], ra.evaluate()[0])), ("lm", (out["row_auroc_lm_seed_mean"], rl.evaluate()[0]))):
            v = d[f"{k}_{m}"]
            res[f"vs_{k}_{m}"] = {"row": rowv, "reference": refv, "diff": rowv - refv, "ci95": ci(v), "share_reps_below_0": float(np.mean(v < 0))}
    out["comparisons"] = res
    out["files_read"] = sorted(READ_FILES)
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------------------------------------ specs
LABELS = {
    ("oc_convae", "reconstruction"): "One-class ConvAE, reconstruction",
    ("oc_convae", "mahalanobis"): "One-class ConvAE, Mahalanobis",
    ("mae_mlp", "masked_recon"): "Masked AE TabMlp, masked recon.",
    ("mae_resnet", "masked_recon"): "Masked AE TabResnet, masked recon.",
    ("unl_convae", "recon"): "Unlabeled ConvAE, reconstruction",
    ("unl_convae", "mahalanobis"): "Unlabeled ConvAE, Mahalanobis",
    ("sup_convae", "prob"): "Supervised ConvAE, head",
    ("sup_convae", "error"): "Supervised ConvAE, reconstruction",
    ("timesnet_pt", "knn_k5"): "TimesNet pretrained, kNN-5",
    ("timesnet_pt", "mahalanobis"): "TimesNet pretrained, Mahalanobis",
    ("timesnet_ri", "knn_k5"): "TimesNet random-init, kNN-5",
    ("timesnet_ri", "mahalanobis"): "TimesNet random-init, Mahalanobis",
    ("mix10", "knn_k5"): "TimesNet contaminated (10% of the attack), kNN-5",
    ("mix10", "mahalanobis"): "TimesNet contaminated (10% of the attack), Mahalanobis",
    ("length_only", "-n"): "Length only (-n)",
    **{("simple", k): v for k, v in SIMPLE.items()},
}
SUPERVISION = {"oc_convae": "benign-labeled", "mae_mlp": "benign-labeled", "mae_resnet": "benign-labeled", "unl_convae": "label-free", "sup_convae": "supervised (GridSybil labels)",
               "timesnet_pt": "benign-labeled", "timesnet_ri": "benign-labeled (untrained encoder)", "mix10": "label-free (contaminated)", "simple": "rule / benign-labeled fit", "length_only": "rule"}


def row_specs(reps: int) -> list[dict]:
    out = []

    def add(table, model, score, t, attack):
        out.append({"table": table, "model": model, "score": score, "t": t, "attack": attack, "label": LABELS[(model, score)], "reps": reps})

    for t in (64, 48, 32, 20, 10, 5):
        for m, s in (("oc_convae", "reconstruction"), ("oc_convae", "mahalanobis"), ("mae_mlp", "masked_recon"), ("mae_resnet", "masked_recon"), ("unl_convae", "recon"), ("unl_convae", "mahalanobis"), ("sup_convae", "prob"), ("sup_convae", "error")):
            add("2", m, s, t, "GridSybil")
        add("2", "length_only", "-n", t, "GridSybil")
    for t in (32, 5):
        for a in OTHER:
            for m, s in (("oc_convae", "reconstruction"), ("oc_convae", "mahalanobis"), ("mae_mlp", "masked_recon"), ("mae_resnet", "masked_recon")):
                add("3", m, s, t, a)
            if t == 32:
                add("3", "sup_convae", "prob", t, a)
            add("3", "length_only", "-n", t, a)
    for a in ATTACK_SPLIT:
        for m in ("timesnet_pt", "timesnet_ri", "mix10"):
            for s in ("knn_k5", "mahalanobis"):
                add("4", m, s, 32, a)
        for k in SIMPLE:
            add("4", "simple", k, 32, a)
            add("4 (T=5, text)", "simple", k, 5, a)
    return out


def pair_specs(reps: int) -> list[dict]:
    out = []
    for t in (32, 5):
        rows = [("oc_convae", "reconstruction"), ("oc_convae", "mahalanobis"), ("mae_mlp", "masked_recon"), ("mae_resnet", "masked_recon"), ("unl_convae", "recon"), ("unl_convae", "mahalanobis"), ("sup_convae", "prob"), ("sup_convae", "error")]
        if t == 32:
            rows += [("timesnet_pt", "knn_k5"), ("timesnet_pt", "mahalanobis"), ("timesnet_ri", "knn_k5"), ("timesnet_ri", "mahalanobis"), ("mix10", "knn_k5"), ("mix10", "mahalanobis")]
        rows += [("simple", "residual"), ("simple", "knn5"), ("simple", "iforest"), ("length_only", "-n")]
        for m, s in rows:
            out.append({"model": m, "score": s, "t": t, "label": LABELS[(m, s)], "reps": reps})
    return out


# ------------------------------------------------------------------------------------------------ sanity
PAPER = {  # (model, score, T, attack) -> (raw, length-matched or None); main.tex Tables 2-4 and the T = 5 text
    **{("oc_convae", "reconstruction", t, "GridSybil"): (r, l) for t, r, l in zip((64, 48, 32, 20, 10, 5), (0.657, 0.682, 0.734, 0.756, 0.759, 0.782), (0.659, 0.688, 0.740, 0.760, 0.750, 0.776))},
    **{("oc_convae", "mahalanobis", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.322, 0.446, 0.505, 0.540, 0.616, 0.608))},
    **{("mae_mlp", "masked_recon", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.531, 0.607, 0.657, 0.667, 0.668, 0.653))},
    **{("mae_resnet", "masked_recon", t, "GridSybil"): (r, l) for t, r, l in zip((64, 48, 32, 20, 10, 5), (0.595, 0.650, 0.696, 0.707, 0.693, 0.685), (0.578, 0.640, 0.678, 0.692, 0.681, 0.677))},
    **{("unl_convae", "recon", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.482, 0.485, 0.612, 0.619, 0.636, 0.643))},
    **{("unl_convae", "mahalanobis", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.340, 0.333, 0.421, 0.468, 0.530, 0.580))},
    **{("sup_convae", "prob", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.928, 0.928, 0.929, 0.924, 0.916, 0.909))},
    **{("sup_convae", "error", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.481, 0.482, 0.597, 0.606, 0.625, 0.626))},
    **{("length_only", "-n", t, "GridSybil"): (r, None) for t, r in zip((64, 48, 32, 20, 10, 5), (0.535, 0.530, 0.559, 0.547, 0.530, 0.517))},
    ("oc_convae", "reconstruction", 32, "DataReplay"): (0.387, 0.509), ("oc_convae", "reconstruction", 5, "DataReplay"): (0.664, 0.583),
    ("oc_convae", "reconstruction", 32, "DoSRandom"): (0.967, 0.988), ("oc_convae", "reconstruction", 5, "DoSRandom"): (0.991, 0.997),
    ("oc_convae", "reconstruction", 32, "DoSDisruptive"): (0.598, 0.716), ("oc_convae", "reconstruction", 5, "DoSDisruptive"): (0.792, 0.764),
    ("oc_convae", "mahalanobis", 32, "DataReplay"): (0.342, None), ("oc_convae", "mahalanobis", 5, "DataReplay"): (0.754, None),
    ("oc_convae", "mahalanobis", 32, "DoSRandom"): (0.884, None), ("oc_convae", "mahalanobis", 5, "DoSRandom"): (0.936, None),
    ("oc_convae", "mahalanobis", 32, "DoSDisruptive"): (0.587, None), ("oc_convae", "mahalanobis", 5, "DoSDisruptive"): (0.878, None),
    ("mae_mlp", "masked_recon", 32, "DataReplay"): (0.693, 0.490), ("mae_mlp", "masked_recon", 5, "DataReplay"): (0.750, 0.457),
    ("mae_mlp", "masked_recon", 32, "DoSRandom"): (0.988, 0.970), ("mae_mlp", "masked_recon", 5, "DoSRandom"): (0.990, 0.960),
    ("mae_mlp", "masked_recon", 32, "DoSDisruptive"): (0.851, 0.679), ("mae_mlp", "masked_recon", 5, "DoSDisruptive"): (0.887, 0.655),
    ("mae_resnet", "masked_recon", 32, "DataReplay"): (0.695, 0.559), ("mae_resnet", "masked_recon", 5, "DataReplay"): (0.749, 0.471),
    ("mae_resnet", "masked_recon", 32, "DoSRandom"): (0.994, 0.988), ("mae_resnet", "masked_recon", 5, "DoSRandom"): (0.993, 0.968),
    ("mae_resnet", "masked_recon", 32, "DoSDisruptive"): (0.859, 0.734), ("mae_resnet", "masked_recon", 5, "DoSDisruptive"): (0.886, 0.667),
    ("sup_convae", "prob", 32, "DataReplay"): (0.849, 0.608), ("sup_convae", "prob", 32, "DoSRandom"): (0.727, 0.333), ("sup_convae", "prob", 32, "DoSDisruptive"): (0.858, 0.608),
    ("length_only", "-n", 32, "DataReplay"): (0.952, None), ("length_only", "-n", 5, "DataReplay"): (0.941, None),
    ("length_only", "-n", 32, "DoSRandom"): (0.967, None), ("length_only", "-n", 5, "DoSRandom"): (0.969, None),
    ("length_only", "-n", 32, "DoSDisruptive"): (0.967, None), ("length_only", "-n", 5, "DoSDisruptive"): (0.969, None),
    **{("timesnet_pt", "knn_k5", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.886, 0.875), (0.840, 0.777), (0.971, 0.966), (0.859, 0.829)))},
    **{("timesnet_pt", "mahalanobis", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.880, 0.846), (0.946, 0.579), (0.960, 0.523), (0.954, 0.477)))},
    **{("timesnet_ri", "knn_k5", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.839, 0.836), (0.867, 0.780), (0.993, 0.989), (0.903, 0.848)))},
    **{("timesnet_ri", "mahalanobis", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.673, 0.642), (0.944, 0.620), (0.995, 0.951), (0.982, 0.764)))},
    **{("mix10", "knn_k5", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.778, 0.777), (0.525, 0.508), (0.208, 0.259), (0.444, 0.411)))},
    **{("mix10", "mahalanobis", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.732, 0.736), (0.852, 0.387), (0.244, 0.017), (0.736, 0.314)))},
    **{("simple", "f2md", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.842, 0.845), (0.659, 0.676), (0.906, 0.910), (0.752, 0.764)))},
    **{("simple", "residual", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.790, 0.821), (0.218, 0.550), (0.029, 0.449), (0.029, 0.449)))},
    **{("simple", "knn5", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.636, 0.757), (0.150, 0.729), (0.545, 0.995), (0.257, 0.852)))},
    **{("simple", "iforest", 32, a): v for a, v in zip(ATTACK_SPLIT, ((0.430, 0.444), (0.051, 0.431), (0.066, 0.676), (0.045, 0.472)))},
    ("simple", "f2md", 5, "GridSybil"): (0.832, None), ("simple", "residual", 5, "GridSybil"): (0.801, None),
}
SANITY_TOL = 0.001


def sanity(rows: dict) -> list[dict]:
    out = []
    for key, (raw, lm) in PAPER.items():
        k = "|".join(map(str, key))
        if k not in rows:
            out.append({"row": k, "status": "row missing"})
            continue
        s = rows[k]["summary"]
        for what, exp, got in (("raw", raw, s["auroc"]["mean"]), ("length_matched", lm, s["auroc_length_matched"]["mean"])):
            if exp is None:
                continue
            d = abs(got - exp)
            out.append({"row": k, "what": what, "paper": exp, "recomputed": got, "abs_diff": d, "ok": d <= SANITY_TOL})
    return out


# ------------------------------------------------------------------------------------------------ main
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(files: set[str], reps: int) -> dict:
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"unavailable: {e}"

    import sklearn

    sup = sorted(HERE.glob("scores/supervised_T*_seed*.npz"))
    ckpts = {}
    for f in sup:
        z = np.load(f)
        ckpts[str(f.relative_to(Path.cwd()) if f.is_absolute() else f)] = str(z["checkpoint"])
    files = set(files) | {str(c) for c in ckpts.values()}
    rel = sorted({str(Path(f).resolve().relative_to(Path.cwd().resolve())) for f in files})
    return {
        "git_head": run(["git", "rev-parse", "HEAD"]),
        "git_status_short": run(["git", "status", "--short"]).splitlines(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "torch": __import__("torch").__version__,
        "platform": platform.platform(),
        "bootstrap": {"reps": reps, "seed": BOOTSTRAP_SEED, "unit": "sender vehicle key <group>:<sender> parsed from the window id", "interval": "percentile 2.5 / 97.5 of the seed-mean statistic"},
        "supervised_scores_checkpoints": ckpts,
        "inputs_sha256": {f: sha256(f) for f in rel},
    }


def fmt(v, d=3):
    return "--" if v is None else f"{v:.{d}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--only", default="", help="substring filter on the row key (debug)")
    p.add_argument("--no-pairs", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    rs = [s for s in row_specs(args.reps) if args.only in f"{s['model']}|{s['score']}|{s['t']}|{s['attack']}"]
    ps = [] if args.no_pairs else [s for s in pair_specs(args.reps) if args.only in f"{s['model']}|{s['score']}|{s['t']}|GridSybil"]
    rows, pairs, files = {}, {}, set()
    with ProcessPoolExecutor(args.workers) as pool:
        fr = {pool.submit(row_job, s): s for s in rs}
        fp = {pool.submit(pair_job, s): s for s in ps}
        for f, s in fr.items():
            k = f"{s['model']}|{s['score']}|{s['t']}|{s['attack']}"
            rows[k] = f.result()
            files |= set(rows[k].pop("files_read"))
            print(f"row {k}: {rows[k]['seconds']}s ({time.time() - t0:.0f}s)", flush=True)
        for f, s in fp.items():
            k = f"{s['model']}|{s['score']}|{s['t']}"
            pairs[k] = f.result()
            files |= set(pairs[k].pop("files_read"))
            print(f"pair {k}: {pairs[k]['seconds']}s ({time.time() - t0:.0f}s)", flush=True)
    checks = sanity(rows)
    res = {
        "about": __doc__,
        "reps": args.reps,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "target_fpr": TARGET_FPR,
        "val_quantile": VAL_Q,
        "supervision": SUPERVISION,
        "sanity_checks": {"tol": SANITY_TOL, "n": len([c for c in checks if "ok" in c]), "failed": [c for c in checks if not c.get("ok", False)], "all": checks},
        "rows": rows,
        "paired_vs_references": pairs,
        "seconds": round(time.time() - t0, 1),
    }
    if args.only:
        write_json(HERE / "results_partial.json", res)
        print("partial run: wrote results_partial.json")
        return
    write_json(HERE / "results.json", res)
    write_json(HERE / "provenance.json", provenance(files, args.reps))
    print(f"wrote results.json + provenance.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
