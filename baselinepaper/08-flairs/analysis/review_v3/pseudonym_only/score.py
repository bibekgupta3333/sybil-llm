"""Scores the rebuilt windows (`build.py`) of every mode with the paper's label-free / benign-trained detectors.

Modes (see `build.py`): `true` (the paper's true-sender links; its windows equal the stored all/T<T>_benign test
windows, so its scores reproduce the stored ones), `pseudo` (links keyed by (receiver, pseudonym), test senders only)
and `pseudo_all` (pseudonym links merged over the GridSybil attackers of every split, windows with a test sender kept).

Scores (higher = more anomalous); nothing is fitted or trained here:

* `convae_recon_s<k>`: one-class ConvAE `task/autoencoder_benign_t<T>/runs/seed<k>/best.pt` (k = 0-3), window
  reconstruction error from the package's own `Trainer.from_checkpoint` + `Trainer.score` (as `oneclass_rescore.py`).
* `timesnet_knn5`, `timesnet_ri_knn5` (T = 32 only): TimesNet `model-t32b-seed0/best.pt` and its seed-0 random-init
  control, kNN-5 cosine score with the bank exactly as `src/model/all_t32_benign/timesnet/evaluate.py`: z of the
  benign train windows (cache `src/data/cache/all/T32_benign/train`, `min_train_rows` 1), rows = the stored
  `fit/knn_bank_rows.npy` (asserted equal to `KNNScorer`'s seeded draw), `scoring.KNNScorer`; z from the package's
  `FrozenScorer` with the run's `Rescaler` (stored scaling -> trained scaling).
* `residual_max`, `residual_mean`: kinematic constant-velocity residual of `simple_baselines/score.py` (same formula,
  Δt from the window's own log-Δτ, so in pseudonym links it is the gap to the previous message of the merged link).
* `f2md_frac`, `f2md_max` (`f2md` command): the F2MD `catch` detector of `src/baselines/plausibility/` re-run on the
  raw receiver files (`data/VeReMi-Dataset`, read only, RULE 2), per-message decision joined to each window's
  messages by (pseudonym, sender, message id, rcv_time to 1e-4 s), as `simple_baselines/f2md_windows.py`. The F2MD
  node table and Kalman filters are kept per pseudonym, so its per-message decisions are already those of a
  pseudonym-only receiver; only the window grouping changes.
* `length`: -n real rows.

Writes `scores/T<T>/<mode>.npz` (gitignored) and `scores/provenance.json`. Labels are not read here.

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/pseudonym_only/score.py models
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/pseudonym_only/score.py f2md
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import multiprocessing
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO))
CACHE_ROOT = REPO / "src" / "data" / "cache" / "review_v3" / "pseudonym_only"
SCORES = HERE / "scores"
PREPARED = REPO / "src" / "data" / "prepared_data"
RAW = REPO / "data" / "VeReMi-Dataset"
MODES = ("true", "pseudo", "pseudo_all")
WINDOWS = (32, 5)
SEEDS = (0, 1, 2, 3)
MAX_GAP_S = 1.5
TIMESNET_RUN = REPO / "src/runs/pretraining/all/T32_benign/model-t32b-seed0"
TIMESNET_EVAL = {
    "timesnet_knn5": REPO / "src/runs/evaluation/all/T32_benign/model-t32b-seed0",
    "timesnet_ri_knn5": REPO / "src/runs/evaluation/all/T32_benign/model-t32b-seed0-random-init",
}


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_windows(t: int, mode: str) -> dict:
    z = np.load(CACHE_ROOT / f"T{t}" / f"{mode}.npz", allow_pickle=False)
    return {k: z[k] for k in ("ids", "x", "mask", "n")}


def residual(x: np.ndarray, mask: np.ndarray, mean: np.ndarray, std: np.ndarray) -> dict[str, np.ndarray]:
    """`simple_baselines/score.KinematicResidual` on (N, T, 13) normalised windows."""
    den = lambda c: x[..., c].astype(np.float64) * std[c] + mean[c]  # noqa: E731
    px, py, vx, vy = den(0), den(1), den(4), den(5)
    dt = np.exp(den(12))[:, 1:]
    valid = mask[:, 1:] & mask[:, :-1] & (dt > 0) & (dt <= MAX_GAP_S)
    r = np.hypot(px[:, 1:] - px[:, :-1] - vx[:, :-1] * dt, py[:, 1:] - py[:, :-1] - vy[:, :-1] * dt)
    n_pairs = valid.sum(1)
    r = np.where(valid, r, 0.0)
    mean_r = np.zeros(len(x))
    has = n_pairs > 0
    mean_r[has] = r[has].sum(1) / n_pairs[has]
    return {"residual_max": r.max(1), "residual_mean": mean_r, "n_pairs": n_pairs.astype(np.int32)}


class ConvAE:
    """The one-class ConvAE package of window T, every seed."""

    def __init__(self, t: int) -> None:
        self.t = t
        self.trainer_mod = importlib.import_module(f"task.autoencoder_benign_t{t}.trainer")
        self.run = lambda k: REPO / f"task/autoencoder_benign_t{t}/runs/seed{k}"

    def score(self, w: dict) -> tuple[dict, dict]:
        out, prov = {}, {}
        for k in SEEDS:
            trainer = self.trainer_mod.Trainer.from_checkpoint(self.run(k) / "best.pt", "auto")
            out[f"convae_recon_s{k}"] = trainer.score(w["x"], w["mask"])["error"].astype(np.float64)
            prov[f"seed{k}"] = {"checkpoint": str((self.run(k) / "best.pt").relative_to(REPO)),
                                "sha256": sha256(self.run(k) / "best.pt"), "device": str(trainer.device)}
        return out, prov


class TimesNetKnn:
    """kNN-5 of the T32 TimesNet (pretrained or random-init) with the evaluation's bank."""

    def __init__(self, random_init: bool) -> None:
        from src.model.all_t32_benign.timesnet import evaluate as ev
        from src.model.all_t32_benign.timesnet import scoring

        self.ev, self.scoring = ev, scoring
        name = "timesnet_ri_knn5" if random_init else "timesnet_knn5"
        self.name, self.eval_dir = name, TIMESNET_EVAL[name]
        summary = json.loads((self.eval_dir / "summary.json").read_text())
        s = summary["eval_settings"]
        self.settings = ev.EvalSettings(
            run_dir=str(TIMESNET_RUN), checkpoint=s["checkpoint"], data_dir=s["data_dir"], cache_dir=s["cache_dir"],
            out_dir="(not written)", device="auto", batch_size=s["batch_size"], seed=s["seed"],
            random_init=random_init, k_values=tuple(s["k_values"]), max_bank=s["max_bank"],
        )
        assert summary["random_init"] == random_init
        self.evaluation = ev.Evaluation(self.settings, ev.DataAccess.from_package())
        ev.MetadataCheck(Path(s["data_dir"]), TIMESNET_RUN, Path(s["cache_dir"]), ("train",)).run(False)
        model_settings, model, rescaler, self.ckpt_info = self.evaluation._build()
        access = ev.DataAccess.from_package()
        train = access.load(self.settings, "train", access.make_firewall())
        x, mask = torch.as_tensor(train.x), torch.as_tensor(train.mask).bool()
        if self.ckpt_info["min_train_rows"] > 1:
            raise NotImplementedError("min_train_rows > 1 not handled")
        self.n_train = len(x)
        knn = scoring.KNNScorer(self.settings.k_values, self.settings.max_bank, self.settings.seed)
        rows = np.arange(self.n_train)
        if self.n_train > knn.max_bank:
            rows = np.sort(np.random.default_rng(knn.seed).choice(self.n_train, size=knn.max_bank, replace=False))
        stored = np.load(self.eval_dir / "fit" / "knn_bank_rows.npy")
        if not np.array_equal(rows, stored):
            raise AssertionError("bank rows differ from the stored evaluation")
        self.device = ev.pick_device("auto")
        model, rescaler = model.to(self.device), rescaler.to(self.device)
        self.scorer = ev.FrozenScorer(model, ev.ReconMasker(model_settings), rescaler, self.settings, self.device)
        t0 = time.time()
        idx = torch.as_tensor(rows)
        z_bank = self.scorer.run("train", x[idx], mask[idx], recon=False)["z"]
        knn.bank_rows = rows
        knn.bank = knn._unit(z_bank)
        self.knn = knn
        print(f"{name}: bank of {len(rows):,} train windows embedded on {self.device} ({time.time() - t0:.0f}s)",
              flush=True)

    def score(self, w: dict) -> np.ndarray:
        z = self.scorer.run("eval", torch.as_tensor(w["x"]), torch.as_tensor(w["mask"]).bool(), recon=False)["z"]
        return self.knn.score(z)[5]

    def provenance(self) -> dict:
        return {"checkpoint": self.ckpt_info["path"], "sha256": self.ckpt_info["sha256"],
                "weights": self.ckpt_info["weights"], "device": str(self.device), "train_windows": self.n_train,
                "bank_rows": str((self.eval_dir / "fit" / "knn_bank_rows.npy").relative_to(REPO)),
                "bank_size": int(len(self.knn.bank)), "k": 5, "metric": "cosine"}


def save(t: int, mode: str, ids: np.ndarray, scores: dict) -> None:
    folder = SCORES / f"T{t}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{mode}.npz"
    old = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if not np.array_equal(z["ids"], ids):
            raise AssertionError(f"{path}: ids changed")
        old = {k: z[k] for k in z.files if k != "ids"}
    old.update(scores)
    np.savez_compressed(path, ids=ids, **old)


def cmd_models(args) -> None:
    prov_path = SCORES / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov["models"] = {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
                      "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
                      "platform": platform.platform(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "windows": {}}
    for t in args.windows:
        meta = json.loads((REPO / f"src/data/encoder_input/all/T{t}_benign/metadata.json").read_text())
        mean, std = np.asarray(meta["normalisation"]["mean"]), np.asarray(meta["normalisation"]["std"])
        convae = ConvAE(t)
        entry = {}
        for mode in MODES:
            t0 = time.time()
            w = load_windows(t, mode)
            s, cprov = convae.score(w)
            s.update(residual(w["x"], w["mask"], mean, std))
            s["length"] = -w["n"].astype(np.float64)
            save(t, mode, w["ids"], s)
            entry[mode] = {"windows": int(len(w["ids"])), "convae": cprov, "seconds": round(time.time() - t0, 1)}
            print(f"T{t} {mode}: ConvAE + residual + length on {len(w['ids']):,} windows ({time.time() - t0:.0f}s)",
                  flush=True)
        if t == 32 and not args.skip_timesnet:
            for random_init in (False, True):
                tn = TimesNetKnn(random_init)
                for mode in MODES:
                    t0 = time.time()
                    w = load_windows(t, mode)
                    save(t, mode, w["ids"], {tn.name: tn.score(w)})
                    print(f"T{t} {mode}: {tn.name} ({time.time() - t0:.0f}s)", flush=True)
                entry[tn.name] = tn.provenance()
                del tn
        prov["models"]["windows"][f"T{t}"] = entry
    prov["models"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov_path.write_text(json.dumps(prov, indent=1))


# ------------------------------------------------------------------------------------------------ F2MD
_NEEDED: dict[str, set] = {}
_DETECTOR = None


def _f2md_init(needed: dict) -> None:
    global _NEEDED, _DETECTOR
    from src.baselines.plausibility.config import HEADLINE_VARIANT, VARIANTS
    from src.baselines.plausibility.detector import ThresholdDetector

    _NEEDED = needed
    _DETECTOR = ThresholdDetector(VARIANTS[HEADLINE_VARIANT])


_INDEX: dict = {}


def _f2md_job(rel: str) -> tuple[str, list, int]:
    from src.baselines.plausibility.parser import RunIndex, TraceReader

    raw = RAW / rel
    run_dir = str(raw.parent)
    if run_dir not in _INDEX:
        _INDEX[run_dir] = RunIndex.scan(raw.parent)
    stream = TraceReader(_INDEX[run_dir]).read(raw)
    flagged = _DETECTOR.detect(stream).flagged
    need = _NEEDED[rel]
    out = []
    for i in range(len(stream)):
        key = (int(stream.pseudo[i]), int(stream.sender[i]), int(stream.message_id[i]), round(float(stream.rcv_time[i]), 4))
        if key in need:
            out.append((key, bool(flagged[i])))
    return rel, out, len(stream)


def message_keys(t: int, mode: str) -> tuple[np.ndarray, list[str], list[tuple]]:
    """(window index per message, receiver file per message, key per message) of one mode."""
    z = np.load(CACHE_ROOT / f"T{t}" / f"{mode}.npz", allow_pickle=False)
    ids = z["ids"]
    rf = [i.split("#", 1)[0] for i in ids]
    pseudo = [int(i.split("#")[1].split("-")[0]) for i in ids]
    win = z["msg_window"]
    keys = [(pseudo[w], int(s), int(m), round(float(r), 4)) for w, s, m, r in
            zip(win, z["msg_sender"], z["msg_id"], z["msg_rcv"])]
    return win, [rf[w] for w in win], keys, ids


def cmd_f2md(args) -> None:
    from src.baselines.plausibility.config import HEADLINE_VARIANT, VARIANTS

    if not RAW.is_dir():
        raise FileNotFoundError(RAW)
    t0 = time.time()
    per_mode = {}
    needed: dict[str, set] = {}
    for t in args.windows:
        for mode in MODES:
            win, rfs, keys, ids = message_keys(t, mode)
            per_mode[(t, mode)] = (win, rfs, keys, ids)
            for rf, k in zip(rfs, keys):
                needed.setdefault(rf, set()).add(k)
    files = sorted(needed)
    print(f"F2MD: {sum(len(v) for v in needed.values()):,} unique messages in {len(files):,} receiver files", flush=True)
    flags: dict[str, dict] = {}
    n_stream = 0
    with multiprocessing.get_context("fork").Pool(args.workers, initializer=_f2md_init, initargs=(needed,)) as pool:
        for i, (rel, out, n) in enumerate(pool.imap_unordered(_f2md_job, files, chunksize=8), 1):
            flags[rel] = dict(out)
            n_stream += n
            if i % 2000 == 0:
                print(f"  {i:,}/{len(files):,} files ({time.time() - t0:.0f}s)", flush=True)
    prov_path = SCORES / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov["f2md"] = {"variant": HEADLINE_VARIANT, "config": VARIANTS[HEADLINE_VARIANT].to_dict(),
                    "receiver_files": len(files), "stream_messages": n_stream, "git_commit": git("rev-parse", "HEAD"),
                    "seconds": round(time.time() - t0, 1), "unmatched": {}}
    for (t, mode), (win, rfs, keys, ids) in per_mode.items():
        f = np.zeros(len(keys), bool)
        miss = np.zeros(len(keys), bool)
        for j, (rf, k) in enumerate(zip(rfs, keys)):
            v = flags[rf].get(k)
            miss[j] = v is None
            f[j] = bool(v)
        n = np.bincount(win, minlength=len(ids))
        k_fl = np.bincount(win, weights=f, minlength=len(ids))
        save(t, mode, ids, {"f2md_frac": k_fl / n, "f2md_max": (k_fl > 0).astype(np.float64),
                            "f2md_unmatched": np.bincount(win, weights=miss, minlength=len(ids))})
        prov["f2md"]["unmatched"][f"T{t}/{mode}"] = int(miss.sum())
        print(f"T{t} {mode}: F2MD joined, {int(miss.sum())} unmatched message rows", flush=True)
    prov_path.write_text(json.dumps(prov, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("models", "f2md"))
    ap.add_argument("--windows", type=int, nargs="+", default=list(WINDOWS))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-timesnet", action="store_true")
    args = ap.parse_args()
    SCORES.mkdir(parents=True, exist_ok=True)
    {"models": cmd_models, "f2md": cmd_f2md}[args.command](args)


if __name__ == "__main__":
    main()
