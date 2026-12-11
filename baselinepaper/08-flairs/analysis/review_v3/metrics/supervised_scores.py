"""Per-window scores of the supervised ConvAE runs where no score file was saved (inference only, no training).

Run from the repo root with the training venv, on CPU:

    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/metrics/supervised_scores.py [--only T48]

Each run's `best.pt` is loaded with its own package's `Trainer.from_checkpoint` and scored with `Trainer.predict`
(sigmoid head probability + per-window masked reconstruction MSE), the code the package notebooks use. Inputs are read
only; no cache is written (the T64 run reads the existing `task/encoder/runs/cache` npy cache read-only, as its
package does).

What is scored (the rest of the supervised rows already have per-window scores):
  * T64 `task/autoencoder_st_t64`: val only (the in-code VehicleSplit(0.1, seed 0) draw of the T64 train split, the
    package's own loader); test scores exist in `runs/seed<k>/test_scores.npz`.
  * T48 `task/autoencoder_st` (T48_tvt): val + test.
  * T32 `task/autoencoder_st_t32` (all/T32_benign_grid): val only; test scores exist in
    `other_rescore/scores/supervised_t32_seed<k>.npz`.
  * T20 / T10 / T5 `task/autoencoder_st_t{20,10,5}` (all/T<T>_benign_grid): val + test.

Labels are not used here; each split's window ids and real-row counts are saved with the scores and labels are joined
later by `metrics.py` from the `_info.json` files. Writes `scores/supervised_T<T>_seed<k>.npz` next to this file.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
OUT = HERE / "scores"
SEEDS = (0, 1, 2, 3)


class Scorer:
    """Loads the split windows of one supervised package once and scores every seed's best.pt."""

    def __init__(self, t: int) -> None:
        self.t = t
        self.splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _package(self):
        if self.t == 64:
            from task.autoencoder_st_t64 import trainer

            return trainer.Trainer, Path("task/autoencoder_st_t64/runs")
        if self.t == 48:
            from task.autoencoder_st import trainer

            return trainer.Trainer, Path("task/autoencoder_st/runs")
        if self.t == 32:
            from task.autoencoder_st_t32 import trainer

            return trainer.Trainer, Path("task/autoencoder_st_t32/runs")
        mod = __import__(f"task.autoencoder_st_t{self.t}.trainer", fromlist=["Trainer"])
        return mod.Trainer, Path(f"task/autoencoder_st_t{self.t}/runs")

    def load_windows(self) -> None:
        """(x, mask, ids, n) per scored split; nothing label-dependent is used."""
        if self.t == 64:
            from task.autoencoder_st_t64.config import SupervisedAET64Config
            from task.autoencoder_st_t64.data import load_train_val

            s = SupervisedAET64Config()
            _, val, _ = load_train_val(s)
            saved = np.load("task/autoencoder_st_t64/runs/seed0/val_vehicles.npy", allow_pickle=True).astype(str)
            if set(np.asarray(val.vehicles).astype(str)) != set(saved):
                raise ValueError("T64 val vehicles differ from runs/seed0/val_vehicles.npy")
            self.splits["val"] = (np.asarray(val.x), np.asarray(val.mask), np.asarray(val.ids).astype(str), np.asarray(val.n_messages))
            return
        if self.t == 48:
            from task.autoencoder_st.config import DATA_DIR
            from task.autoencoder_st.data import WindowDataset

            names = ("val", "test")
            load = lambda sp: WindowDataset.load(DATA_DIR, sp)  # noqa: E731
        else:
            cfg = __import__(f"task.autoencoder_st_t{self.t}.config", fromlist=["DATA_DIR"])
            data = __import__(f"task.autoencoder_st_t{self.t}.data", fromlist=["WindowDataset"])
            names = ("val",) if self.t == 32 else ("val", "test")
            load = lambda sp: data.WindowDataset.load(cfg.DATA_DIR, sp)  # noqa: E731
        for sp in names:
            d = load(sp)
            self.splits[sp] = (d.x, d.mask, np.asarray(d.ids).astype(str), np.asarray(d.n_messages))

    def run(self) -> None:
        trainer_cls, runs = self._package()
        self.load_windows()
        for seed in SEEDS:
            t0 = time.time()
            ckpt = runs / f"seed{seed}" / "best.pt"
            tr = trainer_cls.from_checkpoint(ckpt, device="cpu")
            out = {}
            for sp, (x, mask, ids, n) in self.splits.items():
                p = tr.predict(x, mask)
                out[f"{sp}_ids"] = ids
                out[f"{sp}_n"] = n.astype(np.int32)
                out[f"{sp}_prob"] = p["prob"].astype(np.float64)
                out[f"{sp}_error"] = p["error"].astype(np.float64)
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez(OUT / f"supervised_T{self.t}_seed{seed}.npz", checkpoint=str(ckpt), **out)
            print(f"T{self.t} seed{seed}: {', '.join(f'{k} {len(v[2])}' for k, v in self.splits.items())} ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", default="", help="comma list of T values, e.g. 48,20")
    args = p.parse_args()
    torch.set_num_threads(6)
    ts = [int(x.strip().lstrip("T")) for x in args.only.split(",") if x.strip()] or [64, 48, 32, 20, 10, 5]
    for t in ts:
        Scorer(t).run()


if __name__ == "__main__":
    main()
