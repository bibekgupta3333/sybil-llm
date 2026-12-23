"""Paired sender uncertainty and deterministic singleton operating points."""

import sys
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve, roc_auc_score

from evaluate import SingleMessage, OUT, SEEDS

sys.path.insert(0, str(OUT.parent / "revision4/groups"))
import groups as g


class OperatingPoints(SingleMessage):
    """Compare the unchanged scores on exactly the original singleton IDs."""

    def add(self, name, seed, scores):
        assert np.isfinite(scores).all()
        self.predictions.append(scores)
        fpr, tpr, _ = roc_curve(self.y, scores, drop_intermediate=False)
        row = dict(
            detector=name, seed=seed, auroc=roc_auc_score(self.y, scores), ap=average_precision_score(self.y, scores)
        )
        for k in (1, 10, 50):
            cap = k / 1000
            i = np.flatnonzero(fpr <= cap)[-1]
            cut = np.sort(scores[: self.cut])[::-1][int(cap * self.cut)]
            np.testing.assert_allclose(tpr[i], (scores[self.cut :] > cut).mean())
            assert fpr[i] <= cap
            row[f"recall_{k}permil"] = tpr[i]
            row[f"fpr_{k}permil"] = fpr[i]
        self.records.append(row)

    def run(self):
        self.predictions = []
        self.y = (np.arange(len(self.query)) >= self.cut).astype(int)
        ids = np.concatenate([self.ids[self.neg], self.ids[self.pos]])
        vehicle = g.c.WindowIds.parse(ids).vehicle
        assert set(vehicle[: self.cut]).isdisjoint(vehicle[self.cut :])
        scales = np.quantile(self.physical(self.train), 0.99, axis=0)
        np.testing.assert_allclose(scales, json.loads((OUT / "config.json").read_text())["physical_q99"])
        self.add("Physical", -1, (self.physical(self.query) / scales).max(1))
        for seed in SEEDS:
            self.convae(seed)
        df = pd.DataFrame(self.records)
        old = pd.read_csv(OUT / "singleton.csv").query("subset=='all'").set_index(["detector", "seed"])
        for r in df.itertuples():
            np.testing.assert_allclose(r.auroc, old.loc[(r.detector, r.seed), "auroc"], atol=1e-12)
        boot = g.c.ClusterBootstrap(vehicle)
        pred = np.array(self.predictions)
        delta = g.resample(self.y, pred[1:], boot) - g.resample(self.y, pred[:1], boot)
        assert len(delta) == 1000 and np.isfinite(delta).all()
        ci = dict(
            seed=g.c.BOOTSTRAP_SEED,
            draws=len(delta),
            senders=int(boot.n_clusters),
            convae_minus_physical=df.auroc.iloc[1:].mean() - df.auroc.iloc[0],
            lo=np.quantile(delta, 0.025),
            hi=np.quantile(delta, 0.975),
        )
        print(df.groupby("detector").mean().T, ci)
        df.to_csv(OUT / "operating.csv", index=False)
        (OUT / "paired.json").write_text(json.dumps(ci, indent=2) + "\n")


if __name__ == "__main__":
    OperatingPoints().run()
