"""kNN-5 on the one-class ConvAE latents (T = 32): is TimesNet's GridSybil advantage the kNN scorer?

Run from the repo root with the training venv (inference only, no training):

    .venv-train/bin/python baselinepaper/08-flairs/analysis/controls_v2/knn_convae.py [--device auto] [--seeds 0 1 2 3]

For each checkpoint `task/autoencoder_benign_t32/runs/seed<k>/best.pt` the package's own reader (`WindowDataset`) and
scorer (`Trainer.from_checkpoint`, `Trainer.score`) give z (16-d) and the reconstruction error for the benign train,
benign val, benign test and the four test_<attack> splits of `src/data/encoder_input/all/T32_benign` (the package npy
cache is read when valid; nothing is written there). The kNN scorer is TimesNet's own class,
`src.model.all_t32_benign.timesnet.scoring.KNNScorer(k_values=(5, 10, 20), max_bank=200_000, seed=0)`, i.e. the same
definition as TimesNet's kNN-5: bank = 200,000 benign train windows drawn without replacement by
`np.random.default_rng(0)` (sorted rows of the train split in reader order), z L2-normalised, score = 1 - mean cosine
similarity of the K nearest bank windows. The bank rows are asserted equal to the stored TimesNet bank rows
(`src/runs/evaluation/all/T32_benign/model-t32b-seed0/fit/knn_bank_rows.npy`) and the reader's val order is asserted
equal to the TimesNet val score order, so the bank holds the same windows as TimesNet's.

Scores are written (`knn_scores/seed<k>.npz`, gitignored) before any label is read; the analysis in `controls.py`
reads labels from the split names (benign test = 0, test_<attack> = 1), as `oneclass_rescore.py` does. The
reconstruction error is compared with `oneclass_rescore/T32/seed<k>/scores.npz` (same inference, must agree).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path.cwd()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent))
import oneclass_rescore as ocr  # noqa: E402
from src.model.all_t32_benign.timesnet.scoring import KNNScorer  # noqa: E402

OUT = HERE / "knn_scores"
SPLITS = ("train", "val", "test", "test_gridsybil", "test_datareplay", "test_dosrandom", "test_dosdisruptive")
TIMESNET_EVAL = Path("src/runs/evaluation/all/T32_benign/model-t32b-seed0")
K_VALUES = (5, 10, 20)
MAX_BANK = 200_000
BANK_SEED = 0


class LatentKnn:
    """Scores every split of all/T32_benign with one ConvAE checkpoint and a TimesNet-style kNN bank."""

    def __init__(self, device: str, workers: int = 8) -> None:
        self.package = ocr.Package(32)
        self.rescorer = ocr.Rescorer(self.package, device=device, workers=workers)
        self.data = self._load()
        self._check_order()

    def _load(self) -> dict:
        data = {}
        for split in SPLITS:
            t0 = time.time()
            cache = self.rescorer.cache_dir(split)
            data[split] = self.rescorer.data_mod.WindowDataset.load(
                self.rescorer.config.data_dir, split, self.rescorer.workers, cache_dir=cache
            )
            print(f"{split}: {len(data[split]):,} windows ({'cache' if cache else 'json'}, {time.time() - t0:.0f}s)", flush=True)
        return data

    def _check_order(self) -> None:
        """The reader's val order equals TimesNet's val score order (same reader order, so same bank rows)."""
        tn_val = np.load(TIMESNET_EVAL / "scores" / "val.npz")["ids"].astype(str)
        if not np.array_equal(tn_val, self.data["val"].ids.astype(str)):
            raise ValueError("ConvAE val order differs from the TimesNet val score order")
        for split in SPLITS[2:]:
            tn = np.load(TIMESNET_EVAL / "scores" / f"{split}.npz")["ids"].astype(str)
            if not np.array_equal(tn, self.data[split].ids.astype(str)):
                raise ValueError(f"ConvAE {split} order differs from the TimesNet score order")

    def score_seed(self, seed: int) -> Path:
        t0 = time.time()
        run = self.package.run_dir(seed)
        trainer = self.rescorer.trainer_mod.Trainer.from_checkpoint(run / "best.pt", self.rescorer.device)
        z, err = {}, {}
        for split, d in self.data.items():
            s = trainer.score(d.x, d.mask)
            z[split], err[split] = s["z"].astype(np.float32), s["error"].astype(np.float64)
        knn = KNNScorer(K_VALUES, MAX_BANK, BANK_SEED).fit(z["train"])
        stored_rows = np.load(TIMESNET_EVAL / "fit" / "knn_bank_rows.npy")
        if not np.array_equal(knn.bank_rows, stored_rows):
            raise ValueError("bank rows differ from the TimesNet bank rows")
        arrays: dict[str, list] = {k: [] for k in ("split", "id", "vehicle", "n_messages", "link_window_index", "reconstruction")}
        arrays.update({f"knn_k{k}": [] for k in K_VALUES})
        for split in SPLITS[1:]:
            d = self.data[split]
            sc = knn.score(z[split])
            arrays["split"].append(np.full(len(d), split))
            arrays["id"].append(d.ids)
            arrays["vehicle"].append(d.vehicles)
            arrays["n_messages"].append(d.n_messages)
            arrays["link_window_index"].append(d.info["link_window_index"].astype(np.int32))
            arrays["reconstruction"].append(err[split])
            for k in K_VALUES:
                arrays[f"knn_k{k}"].append(sc[k])
        merged = {k: np.concatenate(v) for k, v in arrays.items()}
        for k in ("split", "id", "vehicle"):
            merged[k] = merged[k].astype("S")
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"seed{seed}.npz"
        np.savez_compressed(path, **merged)
        prov = {
            "checkpoint": str(run / "best.pt"),
            "checkpoint_sha256": ocr.sha256(run / "best.pt"),
            "device": str(trainer.device),
            "bank": knn.describe(),
            "bank_rows_equal_timesnet": True,
            "z_dim": int(z["train"].shape[1]),
            "train_windows": int(len(z["train"])),
            "splits_scored": {s: int(len(self.data[s])) for s in SPLITS[1:]},
            "recon_check_vs_oneclass_rescore": self._recon_check(seed, merged),
            "seconds": round(time.time() - t0, 1),
            "git_commit": ocr.git("rev-parse", "HEAD"),
            "scores_written_before_labels_read": True,
        }
        (OUT / f"seed{seed}_provenance.json").write_text(json.dumps(prov, indent=1, default=str))
        print(f"seed {seed}: {path} ({prov['seconds']}s); recon check {prov['recon_check_vs_oneclass_rescore']}", flush=True)
        return path

    @staticmethod
    def _recon_check(seed: int, merged: dict) -> dict:
        ref = np.load(ocr.OUT_ROOT / "T32" / f"seed{seed}" / "scores.npz")
        keep = ref["split"] != b"val"
        same_ids = bool(np.array_equal(ref["id"], merged["id"]))
        diff = float(np.max(np.abs(ref["reconstruction"] - merged["reconstruction"]))) if same_ids else None
        return {"same_ids_and_order": same_ids, "max_abs_diff_reconstruction": diff, "ref_windows_excl_val": int(keep.sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="auto")
    p.add_argument("--seeds", type=int, nargs="+", default=list(ocr.SEEDS))
    args = p.parse_args()
    job = LatentKnn(args.device)
    for seed in args.seeds:
        job.score_seed(seed)


if __name__ == "__main__":
    main()
