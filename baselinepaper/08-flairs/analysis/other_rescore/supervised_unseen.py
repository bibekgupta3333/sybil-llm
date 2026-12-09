"""Supervised ConvAE (T32, trained on benign + GridSybil) scored on the three attacks it never saw in training.

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/other_rescore/supervised_unseen.py

Model: task/autoencoder_st_t32/runs/seed{0..3}/best.pt, loaded and scored with the package's own code
(`Trainer.from_checkpoint`, `Trainer.predict`: sigmoid head probability + per-window masked reconstruction MSE).

Inputs (read only):
  * all/T32_benign_grid/test — the model's own test split (benign + GridSybil), normalised with T32_benign_grid's
    statistics as the model expects;
  * all/T32_benign/{test, test_datareplay, test_dosrandom, test_dosdisruptive} — normalised with all/T32_benign's
    statistics (benign train only). These are converted: real rows x_raw = x * std_benign + mean_benign, then
    x_grid = (x_raw - mean_grid) / std_grid; padding rows stay 0; the first log_dtau of a link (window index 0, row 0)
    is a missing value stored as 0 (= train mean) in both inputs, so it is set back to 0 instead of being converted.
    The conversion is verified on the benign windows present in both T32_benign test and T32_benign_grid test.

Order: features and masks are loaded without labels; every split is scored and the scores are written to
`scores/supervised_t32_seed<k>.npz` (+ `scores/supervised_t32_ids.npz`) before any label or info `is_attack` field is
opened. Labels: unseen attacks = their split (all windows of test_<attack> are attack windows by construction), benign
= T32_benign test, and the grid test labels from its info files (read after scoring).
Writes parts/supervised_unseen.json.
"""

from __future__ import annotations

import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
from common import (  # noqa: E402
    BOOTSTRAP_SEED,
    INPUT_ROOT,
    OUT_DIR,
    PARTS_DIR,
    SEEDS,
    ClusterBootstrap,
    RankAuc,
    WindowIds,
    ci,
    summarise,
    write_json,
)
from task.autoencoder_st_t32.trainer import Trainer  # noqa: E402

BENIGN_DIR = INPUT_ROOT / "all/T32_benign"
GRID_DIR = INPUT_ROOT / "all/T32_benign_grid"
SCORE_DIR = OUT_DIR / "scores"
UNSEEN = {"DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}
LOG_DTAU = 12
VERIFY_TOL = 1e-4


def read_features(path: str) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """One shard -> x (W, 32, 13) float64 (padding rows 0), mask (W, 32) bool, ids, link_window_index.

    Only the feature shard and the `link_window_index` column of its info file are read (no label field).
    """
    p = Path(path)
    data = json.loads(p.read_text())["windows"]
    info = json.loads(p.with_name(p.stem + "_info.json").read_text())["windows"]
    ids = [w["id"] for w in data]
    if ids != [w["id"] for w in info]:
        raise ValueError(f"{p}: window order differs from its info file")
    x = np.asarray([w["x"] for w in data], dtype=np.float64)
    mask = np.asarray([w["mask"] for w in data], dtype=bool)
    x[~mask] = 0.0
    return x, mask, ids, np.asarray([w["link_window_index"] for w in info], dtype=np.int64)


class Split:
    """Features of one input split: x (float64 as stored), mask, ids, link_window_index, n_messages."""

    def __init__(self, root: Path, split: str, workers: int = 8) -> None:
        paths = sorted(glob.glob(str(root / split / "b*" / "part-?????.json")))
        if not paths:
            raise FileNotFoundError(f"{root}/{split}")
        with ProcessPoolExecutor(min(workers, len(paths)), mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(read_features, paths))
        self.name = f"{root.name}/{split}"
        self.x = np.concatenate([p[0] for p in parts])
        self.mask = np.concatenate([p[1] for p in parts])
        self.ids = np.asarray(sum((p[2] for p in parts), []))
        self.lwi = np.concatenate([p[3] for p in parts])
        self.n = self.mask.sum(1).astype(np.int64)
        if not np.all(self.mask[:, 0]) or np.any(np.diff(self.mask.astype(np.int8), axis=1) > 0):
            raise ValueError(f"{self.name}: not prefix masks")


class Renormaliser:
    """all/T32_benign normalisation -> all/T32_benign_grid normalisation (real rows; missing first log_dtau kept 0)."""

    def __init__(self) -> None:
        nb = json.load(open(BENIGN_DIR / "metadata.json"))["normalisation"]
        ng = json.load(open(GRID_DIR / "metadata.json"))["normalisation"]
        if nb["features"] != ng["features"]:
            raise ValueError("feature order differs")
        self.mb, self.sb = np.asarray(nb["mean"]), np.asarray(nb["std"])
        self.mg, self.sg = np.asarray(ng["mean"]), np.asarray(ng["std"])
        self.audit: dict = {}

    def __call__(self, s: Split) -> np.ndarray:
        start = s.lwi == 0
        row0 = s.x[:, 0, LOG_DTAU]
        self.audit[s.name] = {
            "windows": int(len(s.ids)),
            "link_start_windows": int(start.sum()),
            "link_start_row0_log_dtau_exactly_0": int((row0[start] == 0.0).sum()),
            "non_start_row0_log_dtau_exactly_0": int((row0[~start] == 0.0).sum()),
            "non_start_windows": int((~start).sum()),
        }
        out = (s.x * self.sb + self.mb - self.mg) / self.sg
        out[~s.mask] = 0.0
        out[start, 0, LOG_DTAU] = 0.0
        return out.astype(np.float32)


def verify(grid: Split, benign: Split, benign_grid_x: np.ndarray) -> dict:
    """Renormalised T32_benign windows vs the same windows in T32_benign_grid test."""
    pos_g = {i: k for k, i in enumerate(grid.ids)}
    common = [(pos_g[i], k) for k, i in enumerate(benign.ids) if i in pos_g]
    if not common:
        raise ValueError("no shared windows to verify the renormalisation")
    gi, bi = map(np.asarray, zip(*common))
    xg, xb = grid.x[gi], benign_grid_x[bi].astype(np.float64)
    m = grid.mask[gi]
    d = np.abs(xg - xb)[m]
    per_feature = d.max(axis=0)
    r = Renormaliser()
    bound = 0.5e-4 * (1 + r.sb / r.sg)
    return {
        "shared_windows": int(len(gi)),
        "masks_equal": bool(np.array_equal(m, benign.mask[bi])),
        "padding_rows_zero": bool(np.all(benign_grid_x[bi][~benign.mask[bi]] == 0)),
        "max_abs_diff": float(d.max()),
        "max_abs_diff_per_feature": per_feature.tolist(),
        "share_real_values_within_1e-4": float((d <= VERIFY_TOL).mean()),
        "rounding_bound_per_feature": bound.tolist(),
        "all_within_rounding_bound": bool(np.all(per_feature <= bound + 1e-9)),
        "note": "both inputs store 4 decimals; converting a 4-dp value with std_benign / std_grid adds up to 0.5e-4 * std_benign / std_grid, so the exact-arithmetic bound is 0.5e-4 * (1 + std_benign / std_grid) per feature",
    }


def score_all(splits: dict[str, tuple[np.ndarray, np.ndarray]], device: str) -> dict:
    """Scores of every split for every seed, written to disk before any label is read."""
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for seed in SEEDS:
        ckpt = Path(f"task/autoencoder_st_t32/runs/seed{seed}/best.pt")
        trainer = Trainer.from_checkpoint(ckpt, device=device)
        res = {}
        for name, (x, mask) in splits.items():
            p = trainer.predict(x, mask)
            res[f"{name}__prob"] = p["prob"].astype(np.float64)
            res[f"{name}__logit"] = p["logit"].astype(np.float64)
            res[f"{name}__error"] = p["error"].astype(np.float64)
        np.savez(SCORE_DIR / f"supervised_t32_seed{seed}.npz", **res)
        out[seed] = res
        print(f"  seed {seed} scored and saved", flush=True)
    return out


def metric_block(y: np.ndarray, s: np.ndarray, n: np.ndarray, start: np.ndarray) -> dict:
    raw = RankAuc(y, s).evaluate()[0]
    lm, lmc = RankAuc(y, s, n).evaluate()
    lsm, lsmc = RankAuc(y, s, n * 2 + start.astype(int)).evaluate()
    return {"raw": raw, "length_matched": lm, "length_matched_coverage": lmc, "length_start_matched": lsm, "length_start_matched_coverage": lsmc}


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(8)
    print("loading features ...", flush=True)
    grid = Split(GRID_DIR, "test")
    benign = Split(BENIGN_DIR, "test")
    attacks = {a: Split(BENIGN_DIR, sp) for a, sp in UNSEEN.items()}
    renorm = Renormaliser()
    benign_x = renorm(benign)
    attack_x = {a: renorm(s) for a, s in attacks.items()}
    check = verify(grid, benign, benign_x)
    print(f"  renormalisation check: {check['shared_windows']} shared, max |diff| {check['max_abs_diff']:.2e}", flush=True)
    splits = {"grid_test": (grid.x.astype(np.float32), grid.mask), "benign32_test": (benign_x, benign.mask)}
    splits.update({a: (attack_x[a], attacks[a].mask) for a in UNSEEN})
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORE_DIR / "supervised_t32_ids.npz", grid_test=grid.ids, benign32_test=benign.ids, **{a: s.ids for a, s in attacks.items()})
    print("scoring ...", flush=True)
    scores = score_all(splits, device="cpu")
    del splits, attack_x
    # Labels are read only from here on.
    gy = np.asarray([w["is_attack"] for f in sorted(glob.glob(str(GRID_DIR / "test/b32/*_info.json"))) for w in json.load(open(f))["windows"]])
    gids = np.asarray([w["id"] for f in sorted(glob.glob(str(GRID_DIR / "test/b32/*_info.json"))) for w in json.load(open(f))["windows"]])
    assert np.array_equal(gids, grid.ids), "grid info order differs from the feature order"
    grid_train_ids = set()
    grid_train_veh = set()
    for f in sorted(glob.glob(str(GRID_DIR / "train/b32/*_info.json"))):
        for w in json.load(open(f))["windows"]:
            grid_train_ids.add(w["id"])
            grid_train_veh.add(f"{w['scenario'].rsplit('_', 1)[1]}:{w['sender']}")
    in_train = np.asarray([i in grid_train_ids for i in benign.ids])
    wb, wg = WindowIds.parse(benign.ids), WindowIds.parse(grid.ids)
    parsed_attacks = {a: WindowIds.parse(s.ids) for a, s in attacks.items()}
    overlap = {
        "T32_benign_test_benign_windows": int(len(benign.ids)),
        "of_which_in_T32_benign_grid_train": int(in_train.sum()),
        "of_which_in_T32_benign_grid_test": int(check["shared_windows"]),
        "attack_vehicles_in_grid_train": {a: {"vehicles": int(len(set(w.vehicle))), "in_grid_train": int(len(set(w.vehicle) & grid_train_veh))} for a, w in parsed_attacks.items()},
        "attack_window_ids_in_grid_train": {a: int(sum(i in grid_train_ids for i in s.ids)) for a, s in attacks.items()},
    }
    vb = json.load(open("baselinepaper/slides-src/new-results/values_baselines.json"))["cells"]
    stored_head = {p["seed"]: p["value"] for p in vb["supervised_convae_head|T32|GridSybil"]["per_seed"]}
    stored_rec = {p["seed"]: p["value"] for p in vb["supervised_convae_recon|T32|GridSybil"]["per_seed"]}
    negatives = {
        "grid_test_benign (primary)": ("grid_test", gy == 0, grid.n, wg.is_link_start, wg.vehicle),
        "T32_benign_test_benign": ("benign32_test", np.ones(len(benign.ids), bool), benign.n, wb.is_link_start, wb.vehicle),
        "T32_benign_test_benign_not_in_grid_train": ("benign32_test", ~in_train, benign.n, wb.is_link_start, wb.vehicle),
    }
    per_seed: dict = {}
    for seed in SEEDS:
        sc = scores[seed]
        rec = {"reproduction": {}, "unseen": {}}
        for score in ("prob", "error"):
            a = RankAuc(gy, sc[f"grid_test__{score}"]).evaluate()[0]
            st = (stored_head if score == "prob" else stored_rec)[seed]
            rec["reproduction"][score] = {"gridsybil_auroc_recomputed": a, "values_baselines": st, "abs_diff": abs(a - st)}
        for neg_name, (src, sel, n_neg, st_neg, _) in negatives.items():
            for attack in UNSEEN:
                s_att = sc[f"{attack}__prob"], sc[f"{attack}__error"]
                at = attacks[attack]
                wa = parsed_attacks[attack]
                y = np.r_[np.zeros(int(sel.sum()), int), np.ones(len(at.ids), int)]
                n = np.r_[n_neg[sel], at.n]
                st_all = np.r_[st_neg[sel], wa.is_link_start]
                block = {}
                for score, sa in zip(("prob", "error"), s_att):
                    s = np.r_[sc[f"{src}__{score}"][sel], sa]
                    block[score] = metric_block(y, s, n, st_all)
                block["length_only"] = RankAuc(y, -n).evaluate()[0]
                block["n_benign"], block["n_attack"] = int(sel.sum()), int(len(at.ids))
                rec["unseen"].setdefault(neg_name, {})[attack] = block
        per_seed[seed] = rec
        print(f"  seed {seed} metrics done", flush=True)
    summary = {}
    for neg_name in negatives:
        for attack in UNSEEN:
            for score in ("prob", "error"):
                for k in ("raw", "length_matched", "length_start_matched"):
                    summary[f"{neg_name}|{attack}|{score}|{k}"] = summarise([per_seed[s]["unseen"][neg_name][attack][score][k] for s in SEEDS])
                summary[f"{neg_name}|{attack}|{score}|length_matched_coverage_min"] = min(per_seed[s]["unseen"][neg_name][attack][score]["length_matched_coverage"] for s in SEEDS)
                summary[f"{neg_name}|{attack}|{score}|length_start_matched_coverage_min"] = min(per_seed[s]["unseen"][neg_name][attack][score]["length_start_matched_coverage"] for s in SEEDS)
            summary[f"{neg_name}|{attack}|length_only"] = per_seed[SEEDS[0]]["unseen"][neg_name][attack]["length_only"]
    for score in ("prob", "error"):
        summary[f"reproduction|GridSybil|{score}"] = summarise([per_seed[s]["reproduction"][score]["gridsybil_auroc_recomputed"] for s in SEEDS])
    # cluster bootstrap of the T32 head (grid test, GridSybil): the T32 vs T5 difference itself is not computable here.
    boot = ClusterBootstrap(wg.vehicle)
    heads = [RankAuc(gy, scores[s]["grid_test__prob"]) for s in SEEDS]
    reps = np.asarray([np.mean([h.evaluate(boot.weights(r))[0] for h in heads]) for r in range(boot.reps)])
    boot_res = {
        "statistic": "seed-mean GridSybil AUROC of the T32 supervised head on its own test split",
        "point": float(np.mean([h.evaluate()[0] for h in heads])),
        "ci95": ci(reps),
        "n_clusters": boot.n_clusters,
        "reps": boot.reps,
        "seed": BOOTSTRAP_SEED,
        "t32_vs_t5_difference": "not computable: task/autoencoder_st_t5 saved no per-window test scores (only test_results.json + judge verdict) and all/T5_benign_grid is not on this machine, so T5 cannot be re-scored here",
    }
    write_json(
        PARTS_DIR / "supervised_unseen.json",
        {
            "model": "task/autoencoder_st_t32/runs/seed{0..3}/best.pt via task.autoencoder_st_t32.trainer.Trainer (from_checkpoint, predict), CPU",
            "renormalisation": {"rule": Renormaliser.__doc__, "verification": check, "log_dtau_audit": renorm.audit},
            "overlap": overlap,
            "summary": summary,
            "per_seed": per_seed,
            "bootstrap_head_t32": boot_res,
            "score_files": str(SCORE_DIR),
            "seconds": round(time.time() - t0, 1),
        },
    )
    print(f"wrote {PARTS_DIR / 'supervised_unseen.json'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
