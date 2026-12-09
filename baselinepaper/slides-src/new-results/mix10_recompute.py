"""Build values_mix10.json: extract stored numbers and recompute AUROCs from saved score files with own labels."""

import glob
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = "/Users/bibekgupta/Downloads/projects/sybil-llm"
EV = "src/runs/evaluation/all"
PT = "src/runs/pretraining/all"
LABEL_DIR = "src/data/encoder_input/all/T32_benign"
ATTACKS = ["gridsybil", "datareplay", "dosrandom", "dosdisruptive"]
NAME = {"gridsybil": "GridSybil", "datareplay": "DataReplay", "dosrandom": "DoSRandom", "dosdisruptive": "DoSDisruptive"}
CODE = {"gridsybil": 16, "datareplay": 17, "dosrandom": 18, "dosdisruptive": 19}
SCORES = ["knn_k5", "mahalanobis", "recon", "knn_k20"]
os.chdir(ROOT)


def r3(x):
    return None if x is None else round(float(x), 6)


def load_labels(split):
    out = {}
    for f in sorted(glob.glob(f"{LABEL_DIR}/{split}/b32/part-*_info.json")):
        for w in json.load(open(f))["windows"]:
            out[w["id"]] = (int(w["label"]), int(w["n_messages"]))
    return out


LABELS = {s: load_labels(s) for s in ["test"] + [f"test_{a}" for a in ATTACKS]}


def eval_dirs():
    d = {}
    for a in ATTACKS:
        base = f"{EV}/T32_mix10_{a}/model-t32m10-{a}-seed0"
        d[f"mix10_{a}"] = base
        d[f"mix10_{a}_random_init"] = base + "-random-init"
    d["clean"] = f"{EV}/T32_benign/model-t32b-seed0"
    d["clean_random_init"] = f"{EV}/T32_benign/model-t32b-seed0-random-init"
    return d


def load_split(edir, split):
    z = np.load(f"{edir}/scores/{split}.npz", allow_pickle=False)
    lab = LABELS[split]
    ids = z["ids"]
    y = np.array([lab[i][0] for i in ids])
    n = np.array([lab[i][1] for i in ids])
    assert len(lab) == len(ids), (edir, split)
    assert np.array_equal(n, z["n_real_rows"]), (edir, split)
    return {k: z[k] for k in z.files}, y, n


def recompute(edir, summ):
    """Own AUROC per test attack, all windows / n>=4 / n=1,2,3 bins; compare with summary.json."""
    ben, yb, nb = load_split(edir, "test")
    assert (yb == 0).all()
    res, maxdiff = {}, 0.0
    for a in ATTACKS:
        att, ya, na = load_split(edir, f"test_{a}")
        assert (ya == CODE[a]).all()
        y = np.r_[np.zeros(len(yb)), np.ones(len(ya))]
        n = np.r_[nb, na]
        cell = {}
        for s in SCORES + ["length_only"]:
            sc = -n.astype(float) if s == "length_only" else np.r_[ben[s], att[s]]
            auc = roc_auc_score(y, sc)
            m4 = n >= 4
            auc4 = roc_auc_score(y[m4], sc[m4])
            bins = {}
            for lo, hi, key in [(1, 1, "n1"), (2, 2, "n2"), (3, 3, "n3"), (4, 99, "n_ge_4")]:
                m = (n >= lo) & (n <= hi)
                bins[key] = r3(roc_auc_score(y[m], sc[m])) if s != "length_only" else 0.5 if key != "n_ge_4" else r3(auc4)
            stored = summ["metrics"][f"test_{a}"]["window"][s]
            d = max(abs(auc - stored["all"]["auroc"]), abs(auc4 - stored["n_ge_4"]["auroc"]))
            maxdiff = max(maxdiff, d)
            entry = {"auroc_all": r3(auc), "auroc_n_ge_4": r3(auc4), "stored_auroc_all": r3(stored["all"]["auroc"]),
                     "abs_diff_vs_stored": float(d)}
            if s in ("knn_k5", "mahalanobis"):
                entry["auroc_by_length_bin"] = bins
            if s != "length_only":
                p95 = stored["all"]["at_threshold"]["p95"]
                entry["recall_at_p95"] = r3(p95["recall"])
                entry["benign_fpr_at_p95"] = r3(p95["benign_fpr"])
            cell[s] = entry
        res[NAME[a]] = cell
    return res, maxdiff


def main():
    out = {"meta": {}, "evaluations": {}}
    maxdiffs = {}
    for key, edir in eval_dirs().items():
        summ = json.load(open(f"{edir}/summary.json"))
        r, md = recompute(edir, summ)
        out["evaluations"][key] = {"dir": edir, "by_test_attack": r,
                                   "thresholds_from_val_codes": summ["eval_settings"].get("val_attack_codes", []),
                                   "protocol_thresholds_from_string": summ["protocol"]["thresholds_from"],
                                   "fit_train_windows": summ["fits"]["train_windows"],
                                   "knn_bank_size": summ["fits"]["knn"]["bank_size"]}
        maxdiffs[key] = md
    out["meta"]["recompute_max_abs_diff_vs_summary"] = maxdiffs
    json.dump(out, open(os.environ["OUT"], "w"), indent=1)
    print(json.dumps(maxdiffs, indent=1))


main()
