"""Check score direction, query identity and composition of test populations."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.special import expit

from intervals import OUT, WORK, data, g


def transfer():
    """Evaluate both saved heads on each eligible benign cohort."""
    benign, attack = [data(k, "window_id").astype(str) for k in ("benign", "dosrandom")]
    base = OUT.parent / "other_rescore/scores"
    ids = np.load(base / "supervised_t32_ids.npz")
    for key, ref in (("benign32_test", benign), ("DoSRandom", attack)):
        assert sorted(ids[key].astype(str)) == sorted(ref) and len(set(ref)) == len(ref)
    original = g.c.Sources.sup_convae(32, "DoSRandom", 0)
    negatives = original.ids[original.y == 0]
    keep = np.isin(benign, negatives)
    assert keep.sum() == len(negatives) == 45448 and len(attack) == 199834
    rows = []
    for regime in ("original", "fixed"):
        for seed in range(4 if regime == "original" else 3):
            if regime == "original":
                f = np.load(base / f"supervised_t32_seed{seed}.npz")
                neg, pos = f["benign32_test__prob"], f["DoSRandom__prob"]
                subset = g.c.Sources.sup_convae(32, "DoSRandom", seed)
                shared = subset.scores["prob"][subset.y == 0]
                logits = np.r_[f["benign32_test__logit"], f["DoSRandom__logit"]]
            else:
                f = np.load(WORK / f"seed{seed}/scores.npz")
                neg, pos = [f["common_supervised/logit/test_" + k] for k in ("benign", "dosrandom")]
                shared = neg[keep]
                logits = np.r_[neg, pos]
            for b in (shared, neg):
                y = np.r_[np.zeros(len(b)), np.ones(len(pos))]
                rows.append([regime, seed, len(b), len(pos), roc_auc_score(y, np.r_[b, pos])])
            delta = abs(roc_auc_score(y, logits) - roc_auc_score(y, expit(logits)))
            assert delta < 0.0001
    df = pd.DataFrame(rows, columns=["regime", "seed", "benign", "positive", "auroc"])
    print(df.groupby(["regime", "benign"]).auroc.agg(["mean", "std"]))
    df.to_csv(OUT / "transfer.csv", index=False)


def singleton():
    vehicle = data("benign", "vehicle_key")
    n = data("benign", "n_messages")
    rows = []
    for period in ["all", "0709", "1416"]:
        use = np.ones(len(n), bool) if period == "all" else np.char.startswith(vehicle, period + ":")
        boot = g.c.ClusterBootstrap(vehicle[use])
        counts = np.bincount(boot.index)
        singles = np.bincount(boot.index, weights=n[use] == 1)
        samples = [singles[d].sum() / counts[d].sum() for d in boot.draws]
        rows.append([period, len(counts), use.sum(), int(singles.sum()), singles.sum() / use.sum(),
                     *np.quantile(samples, [.025, .975])])
    pd.DataFrame(rows, columns=["period", "senders", "windows", "singleton", "rate", "lo", "hi"]).to_csv(
        OUT / "singleton.csv", index=False)


def decompose():
    rows = []
    flags = g.c.GhostFlags()
    for seed in range(3):
        p = g.c.Sources._timesnet(f"model-t32b-seed{seed}", "GridSybil")
        own, check = flags.own_track(p.ids)
        assert not any(v["mismatches"] for v in check.values())
        scores = p.scores["knn_k5"]
        values = []
        for mask in (~own, own):
            select = (p.y == 0) | mask
            values.extend([int(p.y[select].sum()), roc_auc_score(p.y[select], scores[select])])
        a, x, b, y = values
        total = roc_auc_score(p.y, scores)
        np.testing.assert_allclose((a*x+b*y)/(a+b), total, atol=1e-12, rtol=0)
        rows.append([seed, *values, total])
    pd.DataFrame(rows, columns=["seed", "ghost_n", "ghost", "genuine_n", "genuine", "overall"]).to_csv(
        OUT / "decomposition.csv", index=False)


if __name__ == "__main__":
    singleton()
    transfer()
    decompose()
