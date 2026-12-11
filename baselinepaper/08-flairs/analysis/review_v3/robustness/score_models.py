"""Scores the perturbed test windows: length, link start, kinematic residual, one-class ConvAE recon, TimesNet kNN-5.

For each condition (`robust_common.all_conditions`) and T in {32, 5} the windows are re-built from the test links
(`extract_links.py` cache) and scored with frozen models (no training, no fitting on test):

* kinematic residual (mean): `simple_baselines/score.py` `KinematicResidual`, unchanged (0 < Δt <= 1.5 s, fill 0);
* one-class ConvAE reconstruction error: `task/autoencoder_benign_t{32,5}/runs/seed{0..3}/best.pt`, the package's
  `Trainer.score` (as `oneclass_rescore.py`);
* TimesNet kNN-5 (T = 32 only): `src/runs/pretraining/all/T32_benign/model-t32b-seed0/best.pt`, the package's
  `FrozenScorer` (z = masked mean of H, the run's re-scaling) and `KNNScorer` (cosine, K = 5); the memory bank = the
  200,000 benign train rows of the original evaluation (`fit/knn_bank_rows.npy`), unperturbed; bank z cached.

Rotation conditions change benign windows only: only `test` windows are re-scored (attack windows = clean ones).
Writes `scores/<condition tag>/T<T>.npz` (gitignored). No label file is opened: the class of a window is the split
its link belongs to (benign test vs test_<attack>), fixed by the input pipeline.

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/robustness/score_models.py [--tags ...] [--windows 32 5] [--no-timesnet]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from robust_common import ANALYSIS, CACHE, REPO, SCORES, Condition, LinkTable, Normaliser, WindowBuilder, all_conditions, condition_from_tag, safe_dir

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ANALYSIS / "simple_baselines"))
from score import KinematicResidual  # noqa: E402  (simple_baselines/score.py)

CONVAE_SEEDS = (0, 1, 2, 3)
TIMESNET_RUN = REPO / "src/runs/pretraining/all/T32_benign/model-t32b-seed0"
TIMESNET_EVAL = REPO / "src/runs/evaluation/all/T32_benign/model-t32b-seed0"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class ConvAE:
    def __init__(self, window: int) -> None:
        import importlib

        trainer = importlib.import_module(f"task.autoencoder_benign_t{window}.trainer")
        self.models = {s: trainer.Trainer.from_checkpoint(REPO / f"task/autoencoder_benign_t{window}/runs/seed{s}/best.pt", DEVICE) for s in CONVAE_SEEDS}

    def score(self, x: np.ndarray, mask: np.ndarray) -> dict:
        return {f"convae_s{s}": m.score(x, mask)["error"].astype(np.float64) for s, m in self.models.items()}


class TimesNetKnn:
    def __init__(self) -> None:
        from src.model.all_t32_benign.timesnet import scoring
        from src.model.all_t32_benign.timesnet.evaluate import DataAccess, Evaluation, EvalSettings, FrozenScorer
        from src.model.all_t32_benign.timesnet.views import ReconMasker

        s = EvalSettings(run_dir=str(TIMESNET_RUN), out_dir="unused", device=DEVICE)
        access = DataAccess.from_package()
        ev = Evaluation(s, access)
        ms, model, rescaler, self.info = ev._build()
        dev = torch.device(DEVICE)
        self.scorer = FrozenScorer(model.to(dev), ReconMasker(ms), rescaler.to(dev), s, dev)
        self.knn = scoring.KNNScorer((5,), s.max_bank, s.seed)
        bank_path = CACHE / "timesnet_bank_z.npz"
        rows = np.load(TIMESNET_EVAL / "fit" / "knn_bank_rows.npy")
        if bank_path.exists():
            z = np.load(bank_path)
            assert np.array_equal(z["rows"], rows)
            zb = z["z"]
        else:
            t0 = time.time()
            train = access.load(s, "train", access.make_firewall())
            x, m = torch.as_tensor(train.x)[rows], torch.as_tensor(train.mask).bool()[rows]
            zb = self.scorer.run("train", x, m, recon=False)["z"]
            np.savez(safe_dir(CACHE) / "timesnet_bank_z.npz", z=zb, rows=rows)
            print(f"TimesNet bank z: {len(rows):,} train windows ({time.time() - t0:.0f}s)", flush=True)
        self.knn.bank_rows = rows
        self.knn.bank = self.knn._unit(zb)

    def score(self, x: np.ndarray, mask: np.ndarray) -> dict:
        z = self.scorer.run("test", torch.as_tensor(x), torch.as_tensor(mask).bool(), recon=False)["z"]
        return {"timesnet_knn5": self.knn.score(z)[5]}


def residual(window: int, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    norm = Normaliser(window)
    kin = KinematicResidual(SimpleNamespace(mean=norm.mean, std=norm.std))
    return kin.score(_W(x, mask))["residual_mean"]


class _W:
    def __init__(self, x, mask):
        self.x, self.mask = x, mask

    def __len__(self):
        return len(self.x)


def run(tags: list[str], windows: list[int], timesnet: bool) -> None:
    links = LinkTable.load()
    builder = WindowBuilder(links)
    convae = {t: ConvAE(t) for t in windows}
    tn = TimesNetKnn() if (timesnet and 32 in windows) else None
    for tag in tags:
        cond = condition_from_tag(tag)
        rows = builder.perturbed_rows(cond)
        for t in windows:
            out = safe_dir(SCORES / tag) / f"T{t}.npz"
            have_tn = False
            if out.exists():
                old = np.load(out)
                have_tn = "timesnet_knn5" in old.files
                if have_tn or not (tn is not None and t == 32):
                    print(f"{tag} T{t}: exists", flush=True)
                    continue
            t0 = time.time()
            w = builder.build(cond, t, Normaliser(t), rows)
            if cond.kind == "rotation":
                w = w.select(w.split == "test")
            arr = {"ids": w.ids, "split": w.split, "n": w.n, "start": w.start, "vehicle": w.vehicle,
                   "residual_mean": residual(t, w.x, w.mask)}
            arr.update(convae[t].score(w.x, w.mask))
            if tn is not None and t == 32:
                arr.update(tn.score(w.x, w.mask))
            meta = {"condition": cond.name, "seed": cond.seed, "kind": cond.kind, "T": t, "windows": int(len(w.ids)),
                    "scope": "benign test only (attack windows unchanged)" if cond.kind == "rotation" else "all test splits",
                    "rows_kept": int(len(rows["idx"])), "segments": rows["n_segments"], "gaps_recomputed": rows["n_recomputed_gap"],
                    "seconds": round(time.time() - t0, 1), "device": DEVICE}
            arr = {k: (v.astype("S") if v.dtype.kind == "U" else v) for k, v in arr.items()}  # bytes: ~4x smaller than unicode
            np.savez_compressed(out, meta=json.dumps(meta), **arr)
            print(f"{tag} T{t}: {len(w.ids):,} windows ({meta['seconds']}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="*", default=[c.tag for c in all_conditions()])
    p.add_argument("--windows", nargs="*", type=int, default=[32, 5])
    p.add_argument("--no-timesnet", action="store_true")
    a = p.parse_args()
    run(a.tags, a.windows, not a.no_timesnet)


if __name__ == "__main__":
    main()
