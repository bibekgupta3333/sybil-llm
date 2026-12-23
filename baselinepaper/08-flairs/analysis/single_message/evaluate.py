"""CPU diagnostics on the unchanged one-class T32 split. Run from the repository root."""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from src.model.all_t32_benign.experiments.report_mix10_evaluation import ATTACKS, ScoreBundle

OUT = Path(__file__).resolve().parent
CACHE = Path("src/data/cache/all/T32_benign")
META = Path("src/data/encoder_input/all/T32_benign/metadata.json")
SEEDS = range(4)


def auc(negative, positive):
    """Compute AUROC with half credit for ties."""
    return roc_auc_score(np.r_[np.zeros(len(negative)), np.ones(len(positive))], np.r_[negative, positive])


def lengths(split):
    return np.load(CACHE / split / "mask.npy", mmap_mode="r").sum(1)


class BankComparison:
    """Compare the same queries by real row count, keeping the bank draws intact."""

    def run(self):
        reference = pd.read_csv(OUT.parent / "revision5/banks.csv").set_index(["attack", "name"])
        rows = []
        n = lengths("test")
        for attack in ATTACKS:
            split = "test_" + attack
            m = lengths(split)
            groups = [(n == k, m == k) for k in np.intersect1d(n, m)]
            weights = [p.sum() for _, p in groups]
            for seed in (1, 2):
                run = ScoreBundle(attack, seed, False)
                for key in ("test", split):
                    run.scores(key)  # Verify query order, masks and model provenance.
                for encoder in ("mixed", "clean"):
                    benign, positive = run.bank(encoder, "test"), run.bank(encoder, split)
                    for bank in ("clean", "mixed"):
                        x, y = benign[bank], positive[bank]
                        assert x.shape == n.shape and y.shape == m.shape
                        raw = auc(x, y)
                        expected = reference.loc[(attack, encoder + "/" + bank), f"seed{seed}"]
                        np.testing.assert_allclose(raw, expected, atol=1e-10, rtol=0)
                        scores = [auc(x[b], y[p]) for b, p in groups]
                        rows.append(
                            dict(
                                attack=attack,
                                seed=seed,
                                encoder=encoder,
                                bank=bank,
                                raw=raw,
                                matched=np.average(scores, weights=weights),
                                supported=sum(weights),
                                positives=len(m),
                                singleton=auc(x[n == 1], y[m == 1]),
                            )
                        )
        table = pd.DataFrame(rows)
        assert len(table) == 32
        table.to_csv(OUT / "banks.csv", index=False)
        print(table.groupby(["encoder", "attack", "bank"])[["raw", "matched", "singleton"]].mean())


class SingleMessage:
    """Fit on benign singleton windows only. Exclude the interarrival feature."""

    def __init__(self):
        self.neg, self.pos = "test", "test_dosrandom"
        self.ids = {}
        self.rows = {}
        for split in ("train", self.neg, self.pos):
            ids = np.asarray(json.loads((CACHE / split / "ids.json").read_text()))
            keep = lengths(split) == 1
            self.ids[split] = ids[keep]
            self.rows[split] = np.load(CACHE / split / "x.npy", mmap_mode="r")[keep, 0, :12].astype(float)
        self.train = self.rows["train"]
        self.query = np.vstack([self.rows[self.neg], self.rows[self.pos]])
        self.start = np.char.endswith(np.concatenate([self.ids[self.neg], self.ids[self.pos]]), "#0")
        self.cut = len(self.rows[self.neg])
        assert self.start[self.cut :].all()
        self.records = []

    def add(self, name, seed, scores):
        assert scores.shape == (len(self.query),) and np.isfinite(scores).all()
        for subset, keep in [("all", np.ones(len(scores), bool)), ("start", self.start)]:
            b = scores[: self.cut][keep[: self.cut]]
            p = scores[self.cut :][keep[self.cut :]]
            self.records.append(
                dict(detector=name, seed=seed, subset=subset, benign=len(b), attack=len(p), auroc=auc(b, p))
            )

    def convae(self, seed):
        with np.load(OUT.parent / f"oneclass_rescore/T32/seed{seed}/scores.npz") as f:
            split, ids, counts, first, score = [
                f[k] for k in ("split", "id", "n_messages", "link_window_index", "reconstruction")
            ]
            parts = []
            for key in (self.neg, self.pos):
                mask = (counts == 1) & (split == key.encode())
                index = pd.Index(ids[mask].astype(str)).get_indexer(self.ids[key])
                assert len(index) == mask.sum() and np.all(index >= 0) and len(np.unique(index)) == len(index)
                np.testing.assert_array_equal(first[mask][index] == 0, np.char.endswith(self.ids[key], "#0"))
                parts.append(score[mask][index])
            self.add("ConvAE", seed, np.concatenate(parts))

    def physical(self, x):
        """Range, speed and acceleration magnitudes in original units."""
        norm = json.loads(META.read_text())["normalisation"]
        z = x * np.array(norm["std"][:12]) + np.array(norm["mean"][:12])
        return np.column_stack([z[:, 10], np.linalg.norm(z[:, 4:6], axis=1), np.linalg.norm(z[:, 8:10], axis=1)])

    def run(self):
        scales = np.quantile(self.physical(self.train), 0.99, axis=0)
        assert min(scales) > 0
        self.add("Physical", -1, (self.physical(self.query) / scales).max(1))
        self.add("Mahalanobis", -1, EmpiricalCovariance().fit(self.train).mahalanobis(self.query))
        for seed in SEEDS:
            self.convae(seed)
            forest = IsolationForest(n_estimators=200, max_samples=256, random_state=seed)
            self.add("IsolationForest", seed, -forest.fit(self.train).score_samples(self.query))
            model = MLPRegressor(hidden_layer_sizes=(4,), max_iter=100, random_state=seed, batch_size=256)
            model.fit(self.train, self.train)
            self.add("MLP-AE", seed, ((model.predict(self.query) - self.query) ** 2).mean(1))
        table = pd.DataFrame(self.records)
        table.to_csv(OUT / "singleton.csv", index=False)
        print(table.groupby(["detector", "subset"]).auroc.agg(["mean", "std"]))
        return dict(
            train=len(self.train),
            physical_q99=scales.tolist(),
            seeds=list(SEEDS),
            isolation_forest=dict(forest.get_params(), random_state="seed"),
            mlp=dict(model.get_params(), random_state="seed"),
            bank_seeds=[1, 2],
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        BankComparison().run()
        config = SingleMessage().run()
        (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        env = dict(
            python=platform.python_version(),
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            pandas=pd.__version__,
            machine=platform.machine(),
            threads=1,
        )
        (OUT / "env.json").write_text(json.dumps(env, indent=2) + "\n")
