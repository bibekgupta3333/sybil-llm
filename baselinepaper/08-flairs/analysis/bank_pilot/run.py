"""Single-seed CPU pilot. Pass the staged DoSRandom Mix10 feature-cache directory."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import roc_auc_score

from src.model.all_t32_benign.timesnet import evaluate as ev


class BankPilot:
    """Replace 100 benign references with 100 training attacks, holding queries fixed."""

    clean = Path("src/data/cache/all/T32_benign")
    metadata = Path("src/data/encoder_input/all/T32_benign")
    checkpoint = Path("src/runs/pretraining/all/T32_benign/model-t32b-seed1")
    out = Path(__file__).parent
    private = Path("src/runs/reviewer-tests/dosrandom_bank_1pct")

    def __init__(self, mixed):
        self.mixed = mixed
        self.rng = np.random.default_rng(1)
        self.config = dict(
            seed=1, device="cpu", batch_size=128, run_dir=str(self.checkpoint), out_dir=str(self.private)
        )
        self.rows = {}
        self.keys = {}

    def embed(self, split, ids, rows):
        """Use the stored scaling for each source and the same trained feature space."""
        train = split == "train"
        cache = self.mixed if train else self.clean
        meta = self.mixed if train else self.metadata
        folder = cache / split
        metadata = (meta / "metadata.json").read_bytes()
        manifest = json.loads((folder / "manifest.json").read_text())
        assert hashlib.sha256(metadata).hexdigest() == manifest["metadata_sha256"]
        assert len(ids) == manifest["n_windows"]
        allowed = set(json.loads(metadata)["split"]["vehicle_ids"]["train" if train else "test"])
        keys = {ids[i].split("/")[0].split("_")[-1] + ":" + ids[i].split("#")[1].split("-")[-1] for i in rows}
        assert keys <= allowed, sorted(keys - allowed)[:3]
        self.keys[split] = keys
        self.rows[split + "_rows"] = rows
        settings = ev.EvalSettings(data_dir=str(meta), cache_dir=str(cache), **self.config)
        evaluation = ev.Evaluation(settings, ev.DataAccess.from_package())
        cfg, net, scale, _ = evaluation._build()
        scorer = ev.FrozenScorer(net, ev.ReconMasker(cfg), scale.to(evaluation.device), settings, evaluation.device)
        x, mask = [torch.from_numpy(np.load(folder / (name + ".npy"), mmap_mode="r")[rows]) for name in ("x", "mask")]
        print("Encoding", split, len(rows), flush=True)
        return scorer.run(split, x, mask, recon=False)["z"]

    def run(self):
        """Calculate paired raw AUROCs and retain private score and sampling arrays."""
        ids = json.loads((self.mixed / "train/ids.json").read_text())
        benign = json.loads((self.clean / "train/ids.json").read_text())
        meta = json.loads((self.mixed / "metadata.json").read_text())
        assert meta["mix"]["attack_code"] == 18 and meta["mix"]["seed"] == 0
        known = set(benign)
        mask = np.array([i in known for i in ids])
        assert [i for i, ok in zip(ids, mask) if ok] == benign
        assert (~mask).sum() == 55864 and all(ids[i].startswith("DoSRandomSybil_") for i in np.flatnonzero(~mask))
        rows = np.r_[
            self.rng.choice(np.flatnonzero(mask), 10000, replace=False),
            self.rng.choice(np.flatnonzero(~mask), 100, replace=False),
        ]
        bank = self.embed("train", ids, rows)
        queries = []
        for split in ("test", "test_dosrandom"):
            ids = json.loads((self.clean / split / "ids.json").read_text())
            queries.append(self.embed(split, ids, self.rng.choice(len(ids), 5000, replace=False)))
            assert self.keys["train"].isdisjoint(self.keys[split])
        labels = np.repeat([0, 1], 5000)
        result = dict(
            self.config,
            checkpoint_sha256=hashlib.sha256((self.checkpoint / "best.pt").read_bytes()).hexdigest(),
            attack="DoSRandom",
            mix_pool_seed=0,
            bank_size=10000,
            test_per_class=5000,
            k=5,
            metric="cosine",
            sender_overlap=0,
        )
        for name, features in (("clean", bank[:10000]), ("one_percent", np.vstack([bank[:9900], bank[10000:]]))):
            scores = ev.scoring.KNNScorer((5,), 10000, 1).fit(features).score(np.vstack(queries))[5]
            self.rows[name] = scores
            result[name] = float(roc_auc_score(labels, scores))
        result["delta"] = result["one_percent"] - result["clean"]
        self.private.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.private / "paired.npz", labels=labels, **self.rows)
        env = dict(
            python=platform.python_version(),
            machine=platform.machine(),
            torch=torch.__version__,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            threads=torch.get_num_threads(),
        )
        for name, data in (("env", env), ("result", result)):
            (self.out / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
        print(result)


if __name__ == "__main__":
    BankPilot(Path(sys.argv[1])).run()
