"""Collect and verify every autoencoder-baseline number across T64 / T48 / T32 / T20 / T10 / T5.

Run from the repo root:  .venv-train/bin/python baselinepaper/slides-src/new-results/extract_baselines.py
Writes baselinepaper/slides-src/new-results/values_baselines.json.

Reads run files only (task/*/runs, task/masked_autoencoder/runs) plus labels from the encoder-input `_info.json` files
(src/data/encoder_input/benign_gridsybil/T64/test, src/data/encoder_input/all/T32_benign_grid/test) and
baselinepaper/01-our-studies/results.json for per-seed values whose run files hold no test metrics. Where a score file
exists, every AUROC is recomputed here (own labels, sklearn) and compared with the stored metric. Nothing is written
anywhere else; nothing under data/ is read.
"""

import glob
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(".")
OUT = Path("baselinepaper/slides-src/new-results/values_baselines.json")
SEEDS = (0, 1, 2, 3)
TS = (64, 48, 32, 20, 10, 5)
ATTACKS = ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive")
RES = json.load(open("baselinepaper/01-our-studies/results.json"))
DISAGREE = []
TOL_FULL = 1e-6  # stored full-precision vs our recompute
TOL_ROUND = 6e-4  # stored rounded (3-4 dp) vs our recompute / judge value


# ----------------------------------------------------------------------------------------------- helpers
def auroc(y, s):
    return float(roc_auc_score(y, s))


def length_matched(y, s, n):
    """AUROC inside each exact n_messages value, weighted by the attack windows at that length.

    Lengths where only one class is present are skipped; `coverage` = share of attack windows that were used.
    Same logic as the masked-AE notebook (cell 43) / baselinepaper/slides-src/masked-autoencoder/extract_values.py.
    """
    aucs, w = [], []
    for k in np.unique(n[y == 1]):
        sel = n == k
        if 0 < y[sel].sum() < sel.sum():
            aucs.append(roc_auc_score(y[sel], s[sel]))
            w.append(y[sel].sum())
    return float(np.average(aucs, weights=w)), float(np.sum(w) / (y == 1).sum())


def summ(vals):
    a = np.array([v for v in vals if v is not None], float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 4),
        "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else None,
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def check(name, stored, ours, tol):
    if stored is None or ours is None:
        return None
    d = abs(float(stored) - float(ours))
    if d > tol:
        DISAGREE.append({"what": name, "stored": stored, "recomputed": ours, "abs_diff": d, "tolerance": tol})
    return d


def verdict(run_dir):
    f = Path(run_dir) / "judge" / "verdict.md"
    if not f.exists():
        return "not judged"
    m = re.search(r"PASS-WITH-NOTES|PASS|FAIL", f.read_text())
    return m.group(0) if m else "unreadable"


def verdict_counts(vs):
    out = {}
    for v in vs:
        out[v] = out.get(v, 0) + 1
    return out


def read_info(split_dir):
    lab, code = {}, {}
    for f in sorted(glob.glob(f"{split_dir}/*/*_info.json")):
        for w in json.load(open(f))["windows"]:
            lab[w["id"]] = int(w["is_attack"])
            code[w["id"]] = int(w.get("attack_code", 16 if w["is_attack"] else 0))
    return lab, code


def link_key(i):
    return i.rsplit("#", 1)[0]


print("reading labels ...")
LAB64, _ = read_info("src/data/encoder_input/benign_gridsybil/T64/test")
LAB32G, _ = read_info("src/data/encoder_input/all/T32_benign_grid/test")
LINK32G = {}
for i, v in LAB32G.items():
    k = link_key(i)
    assert LINK32G.get(k, v) == v, f"link with mixed labels: {k}"
    LINK32G[k] = v


def labels_t64(ids):
    ids = [x.decode() if isinstance(x, bytes) else str(x) for x in ids]
    return np.array([LAB64[i] for i in ids], int)


def labels_link32(ids):
    """Labels for windows cut from the all/T32_benign_grid links (T32 / T20 / T10 / T5 benign_grid test).

    Label is per link (receiver file + sender pseudonym + sender) and the T20 / T10 / T5 inputs use the T32 vehicle
    split, so every test link is looked up in the T32_benign_grid test info. Missing links are reported, not guessed.
    """
    ids = [x.decode() if isinstance(x, bytes) else str(x) for x in ids]
    y, miss = [], 0
    for i in ids:
        k = link_key(i)
        if k in LINK32G:
            y.append(LINK32G[k])
        else:
            y.append(-1)
            miss += 1
    return np.array(y, int), miss


# ----------------------------------------------------------------------------------------------- cells
CELLS = {}  # key "<row>|T<w>|<attack>" -> cell dict


def put(row, t, attack, cell):
    CELLS[f"{row}|T{t}|{attack}"] = cell


def finish(cell, per_seed, key="value"):
    cell["per_seed"] = per_seed
    cell["n_seeds"] = sum(1 for s in per_seed if s.get(key) is not None)
    cell["summary"] = summ([s.get(key) for s in per_seed])
    return cell


# ---- one-class ConvAE ------------------------------------------------------------------------------------
def oneclass_t64():
    rec, mah, rec_lm, mah_lm, ln = [], [], [], [], []
    ss = RES["task/encoder"]["seed_summary"]["seeds_0_3"]
    for s in SEEDS:
        d = Path(f"task/encoder/runs/ae-seed{s}")
        z = np.load(d / "scores_test.npz", allow_pickle=True)
        y = labels_t64(z["id"])
        assert np.array_equal(y, (z["label"] != 0).astype(int)), "T64 stored label != info label"
        n = z["n_messages"]
        r, m = auroc(y, z["recon_error"]), auroc(y, z["mahalanobis"])
        sr, sm = ss["auroc_recon"]["values"][s], ss["auroc_maha"]["values"][s]
        v = verdict(d)
        src = f"{d}/scores_test.npz (recomputed, labels from T64 test _info.json)"
        rec.append({"seed": s, "value": r, "stored": sr, "stored_source": "baselinepaper/01-our-studies/results.json task/encoder.seed_summary.seeds_0_3", "abs_diff": check(f"oneclass T64 recon seed{s}", sr, r, 1e-4), "source": src, "judge": v, "host": "Mac MPS" if s < 3 else "EC2 T4"})
        mah.append({"seed": s, "value": m, "stored": sm, "abs_diff": check(f"oneclass T64 maha seed{s}", sm, m, 1e-4), "source": src, "judge": v})
        rec_lm.append({"seed": s, "value": length_matched(y, z["recon_error"], n)[0]})
        mah_lm.append({"seed": s, "value": length_matched(y, z["mahalanobis"], n)[0]})
        ln.append(auroc(y, -n))
    return rec, mah, rec_lm, mah_lm, ln


def oneclass_t48():
    rec, mah, rec_lm, mah_lm, ln = [], [], [], [], []
    for s in SEEDS:
        d = Path(f"task/autoencoder_benign_t48/runs/seed{s}")
        sc = d / "scores"
        b = {k: np.load(sc / f"test_{k}.npy", allow_pickle=True) for k in ("reconstruction", "mahalanobis", "n_messages")}
        a = {k: np.load(sc / f"test_gridsybil_{k}.npy", allow_pickle=True) for k in ("reconstruction", "mahalanobis", "n_messages")}
        y = np.r_[np.zeros(len(b["n_messages"]), int), np.ones(len(a["n_messages"]), int)]
        n = np.r_[b["n_messages"], a["n_messages"]]
        R, M = np.r_[b["reconstruction"], a["reconstruction"]], np.r_[b["mahalanobis"], a["mahalanobis"]]
        tm = json.load(open(d / "test_metrics.json"))["window"]
        r, m = auroc(y, R), auroc(y, M)
        v = verdict(d)
        src = f"{sc}/test[_gridsybil]_*.npy (recomputed; label = which file)"
        rec.append({"seed": s, "value": r, "stored": tm["reconstruction"]["auroc"], "stored_source": f"{d}/test_metrics.json window.reconstruction.auroc", "abs_diff": check(f"oneclass T48 recon seed{s}", tm["reconstruction"]["auroc"], r, TOL_FULL), "source": src, "judge": v})
        mah.append({"seed": s, "value": m, "stored": tm["mahalanobis"]["auroc"], "abs_diff": check(f"oneclass T48 maha seed{s}", tm["mahalanobis"]["auroc"], m, TOL_FULL), "source": src, "judge": v})
        rec_lm.append({"seed": s, "value": length_matched(y, R, n)[0]})
        mah_lm.append({"seed": s, "value": length_matched(y, M, n)[0]})
        ln.append(auroc(y, -n))
    return rec, mah, rec_lm, mah_lm, ln


AMAP_T32 = {"GridSybil": "test_gridsybil", "DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}


def oneclass_t32():
    """No score files on disk: seed 0 = notebook cell output (results.json, rounded 3 dp), seeds 1-3 = judge recompute."""
    out = {a: {"reconstruction": [], "mahalanobis": [], "length": []} for a in ATTACKS}
    seed0 = RES["task/autoencoder_benign_t32"]["test"]["metrics"]
    for s in SEEDS:
        d = Path(f"task/autoencoder_benign_t32/runs/seed{s}")
        v = verdict(d)
        if s == 0:
            for a in ATTACKS:
                for sc, key in (("reconstruction", "reconstruction"), ("mahalanobis", "mahalanobis"), ("length", "length only (reference)")):
                    out[a][sc].append({"seed": 0, "value": seed0[f"{a}/{key}/window"]["AUROC"], "source": "baselinepaper/01-our-studies/results.json task/autoencoder_benign_t32.test.metrics (seed-0 notebook cell output, 3 dp)", "judge": v, "precision": "3 dp"})
        else:
            j = json.load(open(d / "judge" / "recompute.json"))
            j = j.get("per_attack", j)
            for a in ATTACKS:
                p = j[AMAP_T32[a]]
                for sc, key in (("reconstruction", "auroc_recon"), ("mahalanobis", "auroc_maha"), ("length", "auroc_len")):
                    out[a][sc].append({"seed": s, "value": p[key], "source": f"{d}/judge/recompute.json [per_attack.]{AMAP_T32[a]}.{key} (judge CPU recompute from best.pt)", "judge": v})
    # cross-check with results.json seed_summary
    ss = RES["task/autoencoder_benign_t32"]["seed_summary"]
    for a in ATTACKS:
        for sc, k in (("reconstruction", f"{a}_recon_auroc"), ("mahalanobis", f"{a}_maha_auroc")):
            if k in ss:
                for s in SEEDS:
                    check(f"oneclass T32 {a} {sc} seed{s} vs results.json seed_summary", ss[k]["values"][s], out[a][sc][s]["value"], TOL_FULL)
    return out


def oneclass_small(t):
    out = {a: {"reconstruction": [], "mahalanobis": [], "length": []} for a in ATTACKS}
    params = None
    for s in SEEDS:
        d = Path(f"task/autoencoder_benign_t{t}/runs/seed{s}")
        tr = json.load(open(d / "test_results.json"))
        params = tr["params"]
        v = verdict(d)
        jc = json.load(open(d / "judge" / "verdict.json"))["compare"]
        for a in ATTACKS:
            for sc, key in (("reconstruction", "reconstruction"), ("mahalanobis", "mahalanobis"), ("length", "length only (reference)")):
                k = f"{a}/{key}/window"
                val = tr[k]["AUROC"]
                jv = jc.get(f"{k} AUROC", [None, None])[1]
                out[a][sc].append({"seed": s, "value": jv, "stored": val, "abs_diff_vs_judge": check(f"oneclass T{t} {a} {sc} seed{s} stored vs judge", val, jv, TOL_ROUND), "source": f"{d}/judge/verdict.json compare[\"{k} AUROC\"][1] (judge full-precision re-score from best.pt)", "stored_source": f"{d}/test_results.json \"{k}\".AUROC (3 dp)", "judge": v})
    return out, params


# ---- unlabelled ConvAE ---------------------------------------------------------------------------------
def unl_from_scores(t):
    rec, mah, rec_lm, mah_lm, ln, gf = [], [], [], [], [], []
    for s in SEEDS:
        if t == 64:
            d = Path(f"task/autoencoder_t64/runs/seed{s}")
            ids = np.load(d / "test_ids.npy", allow_pickle=True)
            R, M, n = (np.load(d / f"test_{k}.npy") for k in ("recon_error", "mahalanobis", "n_messages"))
            y = labels_t64(ids)
            st = json.load(open(d / "results.json"))["window"]
            sr, sm, ssrc = st["reconstruction"]["auroc"], st["mahalanobis"]["auroc"], f"{d}/results.json window.<score>.auroc"
            miss = 0
        else:
            d = Path(f"task/autoencoder_t{t}/runs/seed{s}")
            sc = d / "scores"
            ids = np.load(sc / "test_ids.npy", allow_pickle=True)
            R, M, n = (np.load(sc / f"test_{k}.npy") for k in ("reconstruction", "mahalanobis", "n_messages"))
            y, miss = labels_link32(ids)
            ev = json.load(open(d / "evaluation.json"))
            cc = ev["class_counts"]["test"]
            assert miss == 0, f"T{t} seed{s}: {miss} test windows without label"
            assert (y == 0).sum() == cc["benign"] and (y == 1).sum() == cc["gridsybil"], f"T{t} class counts differ"
            sr, sm = ev["test_all"]["window"]["reconstruction"]["auroc"], ev["test_all"]["window"]["mahalanobis"]["auroc"]
            ssrc = f"{d}/evaluation.json test_all.window.<score>.auroc"
            # GridSybil folders only (comparability with T48 / T64 single-family inputs)
            gfs = np.array([str(i if isinstance(i, str) else i.decode()).startswith("GridSybil_") for i in ids])
            gf.append({"seed": s, "recon": auroc(y[gfs], R[gfs]), "maha": auroc(y[gfs], M[gfs]), "stored_recon": ev["test_gridsybil_folders"]["window"]["reconstruction"]["auroc"]})
            check(f"unlabelled T{t} gridsybil-folders recon seed{s}", gf[-1]["stored_recon"], gf[-1]["recon"], TOL_FULL)
        v = verdict(d)
        r, m = auroc(y, R), auroc(y, M)
        lab_src = "T64 test _info.json" if t == 64 else "all/T32_benign_grid test _info.json, per link (T32 vehicle split)"
        src = f"{d}/{'' if t == 64 else 'scores/'}test_*.npy (recomputed, labels from {lab_src})"
        rec.append({"seed": s, "value": r, "stored": sr, "stored_source": ssrc, "abs_diff": check(f"unlabelled T{t} recon seed{s}", sr, r, TOL_FULL), "source": src, "judge": v})
        mah.append({"seed": s, "value": m, "stored": sm, "abs_diff": check(f"unlabelled T{t} maha seed{s}", sm, m, TOL_FULL), "source": src, "judge": v})
        rec_lm.append({"seed": s, "value": length_matched(y, R, n)[0]})
        mah_lm.append({"seed": s, "value": length_matched(y, M, n)[0]})
        ln.append(auroc(y, -n))
    return rec, mah, rec_lm, mah_lm, ln, gf


def unl_t48():
    ss = RES["task/autoencoder"]["seed_summary"]["auroc_recon"]["values"]
    rec, ln = [], []
    for s in SEEDS:
        d = Path(f"task/autoencoder/runs/seed{s}")
        v = verdict(d)
        if s == 0:
            rec.append({"seed": 0, "value": ss[0], "source": "baselinepaper/01-our-studies/results.json task/autoencoder.seed_summary (seed-0 notebook value, 3 dp; no score file)", "judge": v, "precision": "3 dp"})
        else:
            j = json.load(open(d / "judge" / "recompute.json"))[f"seed{s}"]
            rec.append({"seed": s, "value": j["test_auroc"], "source": f"{d}/judge/recompute.json seed{s}.test_auroc (judge CPU recompute)", "judge": v})
            check(f"unlabelled T48 recon seed{s} vs results.json", ss[s], j["test_auroc"], TOL_FULL)
            ln.append(j["length_only_auroc"])
    return rec, ln


# ---- supervised ConvAE ---------------------------------------------------------------------------------
def sup_t64():
    head, ln = [], []
    for s in SEEDS:
        d = Path(f"task/autoencoder_st_t64/runs/seed{s}")
        z = np.load(d / "test_scores.npz", allow_pickle=True)
        y = labels_t64(z["ids"])
        assert np.array_equal(y, (z["label"] != 0).astype(int))
        a = auroc(y, z["prob"])
        st = json.load(open(d / "test_results.json"))["window/max_f1"]["auroc"]
        head.append({"seed": s, "value": a, "stored": st, "stored_source": f"{d}/test_results.json window/max_f1.auroc (4 dp)", "abs_diff": check(f"supervised T64 seed{s}", st, a, TOL_ROUND), "source": f"{d}/test_scores.npz prob (recomputed, labels from T64 test _info.json)", "judge": verdict(d)})
        ln.append(auroc(y, -z["n_messages"]))
    return head, ln


def sup_from_results(key, t, pkg):
    ss = RES[key]["seed_summary"]["auroc"]["values"]
    head, ln = [], []
    for s in SEEDS:
        d = Path(f"task/{pkg}/runs/seed{s}")
        v = verdict(d)
        jf = d / "judge" / "recompute.json"
        if jf.exists():
            j = json.load(open(jf))
            jv = j["test_auroc"]
            check(f"supervised T{t} seed{s} results.json vs judge", ss[s], jv, TOL_FULL)
            if "length_auroc_fixed_rule_fewer_rows_more_suspicious" in j:
                ln.append(j["length_auroc_fixed_rule_fewer_rows_more_suspicious"])
            src = f"{jf} test_auroc (judge CPU recompute from best.pt)"
        elif s == 3 and key == "task/autoencoder_st":
            src = f"{d}/judge/verdict.md line 32 (judge CPU recompute, test AUROC 0.925294)"
        else:
            src = f"baselinepaper/01-our-studies/results.json {key}.seed_summary.auroc (seed-0 notebook value, 4 dp; no score file)"
        head.append({"seed": s, "value": ss[s], "source": src, "judge": v})
    return head, ln


def sup_small(t):
    head, ln = [], []
    for s in SEEDS:
        d = Path(f"task/autoencoder_st_t{t}/runs/seed{s}")
        tr = json.load(open(d / "test_results.json"))
        jc = json.load(open(d / "judge" / "verdict.json"))["compare"]
        val = tr["window/max_f1"]["auroc"]
        jv = jc["window AUROC"][1]
        head.append({"seed": s, "value": jv, "stored": val, "abs_diff_vs_judge": check(f"supervised T{t} seed{s} stored vs judge", val, jv, TOL_ROUND), "source": f"{d}/judge/verdict.json compare[\"window AUROC\"][1] (judge full-precision re-score from best.pt)", "stored_source": f"{d}/test_results.json window/max_f1.auroc (4 dp)", "judge": verdict(d)})
        ln.append(tr["length_only_auroc"])
    return head, ln, tr["params"]


def _nb_recon_error(nb_path):
    """'AUROC of the error 0.xxxx' printed by the supervised package notebook (4 dp)."""
    import re as _re
    nb = json.load(open(nb_path))
    for c in nb["cells"]:
        for o in c.get("outputs", []) if c["cell_type"] == "code" else []:
            t = "".join(o.get("text", [])) or "".join(o.get("data", {}).get("text/plain", []))
            m = _re.search(r"mean window reconstruction error[^\n]*AUROC of the error (0\.\d+)", t)
            if m:
                return float(m.group(1))
    raise AssertionError(f"no reconstruction-error AUROC printed in {nb_path}")


def sup_recon(t):
    """Supervised ConvAE: AUROC of the masked reconstruction error (a second score of the same model)."""
    out = []
    for s in SEEDS:
        if t == 64:
            d = Path(f"task/autoencoder_st_t64/runs/seed{s}")
            z = np.load(d / "test_scores.npz", allow_pickle=True)
            a = auroc(labels_t64(z["ids"]), z["recon_error"])
            st = json.load(open(d / "test_results.json"))["reconstruction_error_auroc"]
            out.append({"seed": s, "value": a, "stored": st, "abs_diff": check(f"supervised recon T64 seed{s}", st, a, TOL_ROUND), "source": f"{d}/test_scores.npz recon_error (recomputed)", "judge": verdict(d)})
        elif t in (48, 32):
            pkg = "autoencoder_st" if t == 48 else "autoencoder_st_t32"
            d = Path(f"task/{pkg}/runs/seed{s}")
            nb = Path(f"task/{pkg}/autoencoder_st_T{t}.ipynb") if s == 0 else d / f"autoencoder_st_T{t}.executed.ipynb"
            nv = _nb_recon_error(nb)
            jf = d / "judge" / "recompute.json"
            j = json.load(open(jf)) if jf.exists() else {}
            if "recon_error_auroc" in j:
                out.append({"seed": s, "value": j["recon_error_auroc"], "stored": nv, "abs_diff_vs_judge": check(f"supervised recon T{t} seed{s} notebook vs judge", nv, j["recon_error_auroc"], TOL_ROUND), "source": f"{jf} recon_error_auroc (judge recompute from best.pt)", "stored_source": f"{nb} (4 dp)", "judge": verdict(d)})
            else:
                out.append({"seed": s, "value": nv, "source": f"{nb} printed 'AUROC of the error' (4 dp, no score file)", "judge": verdict(d)})
        else:
            d = Path(f"task/autoencoder_st_t{t}/runs/seed{s}")
            st, jv = json.load(open(d / "judge" / "verdict.json"))["compare"]["reconstruction_error_auroc"]
            tr = json.load(open(d / "test_results.json"))["reconstruction_error_auroc"]
            assert tr == st
            out.append({"seed": s, "value": jv, "stored": st, "abs_diff_vs_judge": check(f"supervised recon T{t} seed{s} stored vs judge", st, jv, TOL_ROUND), "source": f"{d}/judge/verdict.json compare.reconstruction_error_auroc[1] (judge re-score)", "stored_source": f"{d}/test_results.json (4 dp)", "judge": verdict(d)})
    return out


# ---- masked AE -----------------------------------------------------------------------------------------
def mae(enc, t):
    """Per attack: masked / full recon, Mahalanobis, length-only, length-matched masked + full recon; recomputed."""
    out = {a: {k: [] for k in ("masked_recon", "full_recon", "mahalanobis", "length", "masked_recon_length_matched", "full_recon_length_matched", "masked_recon_ge4_rows")} for a in ATTACKS}
    params = None
    for s in SEEDS:
        d = Path(f"task/masked_autoencoder/runs/{enc}/T{t}-seed{s}")
        params = json.load(open(d / "summary.json"))["params"]
        tm = json.load(open(d / "test_metrics.json"))["attacks"]
        v = verdict(d)
        b = np.load(d / "scores" / "test.npz")
        for a in tm:
            if t == 64:
                y = labels_t64(b["ids"])
                S = {k: b[k] for k in ("masked_recon", "full_recon", "mahalanobis")}
                n = b["n_messages"]
                lab = "labels from T64 test _info.json"
            else:
                x = np.load(d / "scores" / f"test_{a.lower()}.npz")
                y = np.r_[np.zeros(len(b["ids"]), int), np.ones(len(x["ids"]), int)]
                S = {k: np.r_[b[k], x[k]] for k in ("masked_recon", "full_recon", "mahalanobis")}
                n = np.r_[b["n_messages"], x["n_messages"]]
                lab = "label = which file (test.npz benign, test_<attack>.npz attack)"
            src = f"{d}/scores/ (recomputed, {lab})"
            for k in ("masked_recon", "full_recon", "mahalanobis"):
                r = auroc(y, S[k])
                stv = tm[a]["window"][k]["auroc"]
                out[a][k].append({"seed": s, "value": r, "stored": stv, "abs_diff": check(f"MAE {enc} T{t} {a} {k} seed{s}", stv, r, TOL_FULL), "source": src, "judge": v})
            lo = auroc(y, -n)
            out[a]["length"].append({"seed": s, "value": lo, "stored": tm[a]["length_only"]["auroc"], "abs_diff": check(f"MAE {enc} T{t} {a} length seed{s}", tm[a]["length_only"]["auroc"], lo, TOL_FULL)})
            for k in ("masked_recon", "full_recon"):
                lm, cov = length_matched(y, S[k], n)
                out[a][f"{k}_length_matched"].append({"seed": s, "value": lm, "attack_coverage": cov, "source": src})
            ge4 = n >= 4
            out[a]["masked_recon_ge4_rows"].append({"seed": s, "value": auroc(y[ge4], S["masked_recon"][ge4]) if 0 < y[ge4].sum() < ge4.sum() else None, "n_attack_ge4": int(y[ge4].sum())})
    return out, params


# ----------------------------------------------------------------------------------------------- build
INPUTS = {
    "oneclass": {64: "benign_gridsybil/T64 (benign-only fit; test = T64 test 12,741 benign + 25,685 GridSybil)", 48: "benign_gridsybil/T48_benign (test 13,405 benign + test_gridsybil 27,064)", 32: "all/T32_benign (80/10/10 vehicle split over 8 folders)", 20: "all/T20_benign (T32 vehicle split)", 10: "all/T10_benign (T32 vehicle split)", 5: "all/T5_benign (T32 vehicle split)"},
    "unlabelled": {64: "benign_gridsybil/T64 (benign + GridSybil pooled, labels unused in training)", 48: "benign_gridsybil/T48 (test = T48_tvt test)", 32: "all/T32_benign_grid (85/7.5/7.5 split)", 20: "all/T20_benign_grid (T32_benign_grid split)", 10: "all/T10_benign_grid (T32_benign_grid split)", 5: "all/T5_benign_grid (T32_benign_grid split)"},
    "supervised": {64: "benign_gridsybil/T64 (val = in-code VehicleSplit 0.1 seed 0)", 48: "benign_gridsybil/T48_tvt (80/10/10 on-disk split)", 32: "all/T32_benign_grid", 20: "all/T20_benign_grid", 10: "all/T10_benign_grid", 5: "all/T5_benign_grid"},
}
INPUTS["masked_ae"] = INPUTS["oneclass"]
PKG = {
    "oneclass": {64: "task/encoder (ae-seed0..3)", 48: "task/autoencoder_benign_t48", 32: "task/autoencoder_benign_t32", 20: "task/autoencoder_benign_t20", 10: "task/autoencoder_benign_t10", 5: "task/autoencoder_benign_t5"},
    "unlabelled": {64: "task/autoencoder_t64", 48: "task/autoencoder", 32: "task/autoencoder_t32", 20: "task/autoencoder_t20", 10: "task/autoencoder_t10", 5: "task/autoencoder_t5"},
    "supervised": {64: "task/autoencoder_st_t64", 48: "task/autoencoder_st", 32: "task/autoencoder_st_t32", 20: "task/autoencoder_st_t20", 10: "task/autoencoder_st_t10", 5: "task/autoencoder_st_t5"},
}


def params_of(pkg_run):
    return json.load(open(Path(pkg_run) / "summary.json")).get("params") or json.load(open(Path(pkg_run) / "summary.json")).get("n_params")


def mk(row, t, attack, per_seed, family, pkg, params, score, notes=None, recomputed=True):
    c = {"row": row, "T": t, "attack": attack, "score": score, "family": family, "package": pkg, "input": INPUTS[family][t], "params": params, "recomputed_from_score_files": recomputed, "notes": notes or []}
    finish(c, per_seed)
    c["judge_verdicts"] = verdict_counts([p.get("judge", "n/a") for p in per_seed])
    put(row, t, attack, c)
    return c


LENGTH = {}  # (input_family, T, attack) -> value

print("one-class ConvAE ...")
r, m, rlm, mlm, ln = oneclass_t64()
P = params_of("task/encoder/runs/ae-seed0")
mk("oneclass_convae_recon", 64, "GridSybil", r, "oneclass", PKG["oneclass"][64], P, "reconstruction error", ["seeds 0-2 Mac MPS (not judged; evaluated by task/encoder/evaluate.py), seed 3 EC2 T4 (judged). The EC2 reruns of seeds 0-2 (task/encoder/runs/ec2/) are separate runs, not used here."])
mk("oneclass_convae_maha", 64, "GridSybil", m, "oneclass", PKG["oneclass"][64], P, "Mahalanobis on z")
mk("oneclass_convae_recon_length_matched", 64, "GridSybil", rlm, "oneclass", PKG["oneclass"][64], P, "reconstruction error, length-matched")
LENGTH[("oneclass", 64, "GridSybil")] = ln[0]
r, m, rlm, mlm, ln = oneclass_t48()
P = params_of("task/autoencoder_benign_t48/runs/seed0")
mk("oneclass_convae_recon", 48, "GridSybil", r, "oneclass", PKG["oneclass"][48], P, "reconstruction error", ["seed 0 Mac MPS (not judged), seeds 1-3 EC2 (judged)."])
mk("oneclass_convae_maha", 48, "GridSybil", m, "oneclass", PKG["oneclass"][48], P, "Mahalanobis on z")
mk("oneclass_convae_recon_length_matched", 48, "GridSybil", rlm, "oneclass", PKG["oneclass"][48], P, "reconstruction error, length-matched")
LENGTH[("oneclass", 48, "GridSybil")] = ln[0]
o = oneclass_t32()
P = params_of("task/autoencoder_benign_t32/runs/seed0")
for a in ATTACKS:
    mk("oneclass_convae_recon", 32, a, o[a]["reconstruction"], "oneclass", PKG["oneclass"][32], P, "reconstruction error", ["no score files on disk: seed 0 = notebook output (3 dp, not judged), seeds 1-3 = judge CPU recompute from best.pt; not recomputed here; length-matched not computable."], recomputed=False)
    mk("oneclass_convae_maha", 32, a, o[a]["mahalanobis"], "oneclass", PKG["oneclass"][32], P, "Mahalanobis on z", recomputed=False)
    LENGTH[("oneclass", 32, a)] = o[a]["length"][1]["value"]
for t in (20, 10, 5):
    o, P = oneclass_small(t)
    for a in ATTACKS:
        mk("oneclass_convae_recon", t, a, o[a]["reconstruction"], "oneclass", PKG["oneclass"][t], P, "reconstruction error", ["no score files: values = judge full-precision re-score from best.pt (judge/verdict.json), checked against test_results.json (3 dp, per-seed executed notebook); not recomputed here; length-matched not computable."], recomputed=False)
        mk("oneclass_convae_maha", t, a, o[a]["mahalanobis"], "oneclass", PKG["oneclass"][t], P, "Mahalanobis on z", recomputed=False)
        LENGTH[("oneclass", t, a)] = o[a]["length"][0]["value"]

print("unlabelled ConvAE ...")
for t in (64, 32, 20, 10, 5):
    r, m, rlm, mlm, ln, gf = unl_from_scores(t)
    P = params_of(f"{PKG['unlabelled'][t]}/runs/seed0")
    notes = ["seed 0 Mac (not judged)" if t in (64, 32) else "all seeds EC2, judged"]
    if t != 64:
        g = summ([x["recon"] for x in gf])
        notes.append(f"GridSybil folders only (recomputed): recon {g['mean']} ± {g['sd']}")
    mk("unlabelled_convae_recon", t, "GridSybil", r, "unlabelled", PKG["unlabelled"][t], P, "reconstruction error", notes)
    mk("unlabelled_convae_maha", t, "GridSybil", m, "unlabelled", PKG["unlabelled"][t], P, "Mahalanobis on z")
    mk("unlabelled_convae_recon_length_matched", t, "GridSybil", rlm, "unlabelled", PKG["unlabelled"][t], P, "reconstruction error, length-matched")
    LENGTH[("unlabelled", t, "GridSybil")] = ln[0]
r, ln = unl_t48()
mk("unlabelled_convae_recon", 48, "GridSybil", r, "unlabelled", PKG["unlabelled"][48], params_of("task/autoencoder/runs/seed0"), "reconstruction error", ["no score files: seed 0 = notebook value (3 dp, Mac, not judged), seeds 1-3 = judge CPU recompute; val vehicles drawn with the run seed (test fixed)."], recomputed=False)
LENGTH[("unlabelled", 48, "GridSybil")] = ln[0]
put("unlabelled_convae_maha", 48, "GridSybil", {"row": "unlabelled_convae_maha", "T": 48, "attack": "GridSybil", "summary": None, "per_seed": [], "n_seeds": 0, "missing": True, "reason": "task/autoencoder (unlabelled T48) has no Mahalanobis score: the package computes reconstruction error only."})

print("supervised ConvAE ...")
h, ln = sup_t64()
mk("supervised_convae_head", 64, "GridSybil", h, "supervised", PKG["supervised"][64], params_of("task/autoencoder_st_t64/runs/seed0"), "classifier head probability", ["no judge folder: lead recompute only (2026-11-26 changelog); recomputed again here."])
LENGTH[("supervised", 64, "GridSybil")] = ln[0]
h, ln = sup_from_results("task/autoencoder_st", 48, "autoencoder_st")
mk("supervised_convae_head", 48, "GridSybil", h, "supervised", PKG["supervised"][48], params_of("task/autoencoder_st/runs/seed0"), "classifier head probability", ["input T48_tvt (80/10/10 on-disk split, test = T48 test windows).", "no score files: seed 0 notebook (4 dp, Mac, not judged), seeds 1-3 judge recompute.", "threshold drift: val max-F1 θ 0.24-0.35 → test benign FPR 0.038-0.078; FPR-5% point F1 0.8967 ± 0.0021."], recomputed=False)
h, ln = sup_from_results("task/autoencoder_st_t32", 32, "autoencoder_st_t32")
mk("supervised_convae_head", 32, "GridSybil", h, "supervised", PKG["supervised"][32], params_of("task/autoencoder_st_t32/runs/seed0"), "classifier head probability", ["no score files: seed 0 notebook (4 dp, Mac, not judged), seeds 1-3 judge recompute."], recomputed=False)
LENGTH[("supervised", 32, "GridSybil")] = ln[0]
for t in (20, 10, 5):
    h, ln, P = sup_small(t)
    mk("supervised_convae_head", t, "GridSybil", h, "supervised", PKG["supervised"][t], P, "classifier head probability", ["no score files: values = judge full-precision re-score from best.pt (judge/verdict.json), checked against test_results.json (4 dp)."], recomputed=False)
    LENGTH[("supervised", t, "GridSybil")] = ln[0]
for t in TS:
    mk("supervised_convae_recon", t, "GridSybil", sup_recon(t), "supervised", PKG["supervised"][t], params_of(f"task/{PKG['supervised'][t].split('/')[1]}/runs/seed0"), "masked reconstruction error of the supervised model", ["second score of the supervised ConvAE (same runs as the head row)."], recomputed=(t == 64))

print("masked AE ...")
for enc, row in (("mlp", "mae_tabmlp"), ("resnet", "mae_tabresnet")):
    for t in TS:
        o, P = mae(enc, t)
        for a in ATTACKS:
            if not o[a]["masked_recon"]:
                continue
            nt = ["T64 / T48 / T32 runs: no judge folder (an independent reviewer recomputed every AUROC 2026-11-17/18); T20 / T10 / T5 judged."] if t >= 32 else []
            mk(f"{row}_masked_recon", t, a, o[a]["masked_recon"], "masked_ae", f"task/masked_autoencoder ({enc})", P, "masked reconstruction error", nt)
            mk(f"{row}_full_recon", t, a, o[a]["full_recon"], "masked_ae", f"task/masked_autoencoder ({enc})", P, "full reconstruction error")
            mk(f"{row}_mahalanobis", t, a, o[a]["mahalanobis"], "masked_ae", f"task/masked_autoencoder ({enc})", P, "Mahalanobis on z")
            mk(f"{row}_masked_recon_length_matched", t, a, o[a]["masked_recon_length_matched"], "masked_ae", f"task/masked_autoencoder ({enc})", P, "masked reconstruction, length-matched (computed here)", [f"attack coverage {min(x['attack_coverage'] for x in o[a]['masked_recon_length_matched']):.4f}"])
            mk(f"{row}_full_recon_length_matched", t, a, o[a]["full_recon_length_matched"], "masked_ae", f"task/masked_autoencoder ({enc})", P, "full reconstruction, length-matched (computed here)")
            mk(f"{row}_masked_recon_ge4_rows", t, a, o[a]["masked_recon_ge4_rows"], "masked_ae", f"task/masked_autoencoder ({enc})", P, "masked reconstruction, windows with >= 4 rows only", [f"attack windows >= 4 rows: {o[a]['masked_recon_ge4_rows'][0]['n_attack_ge4']}"])
            vals = {round(x["value"], 10) for x in o[a]["length"]}
            assert len(vals) == 1, "length-only differs across seeds"
            LENGTH.setdefault(("oneclass", t, a), o[a]["length"][0]["value"])
            check(f"length-only T{t} {a}: one-class input vs masked AE", LENGTH[("oneclass", t, a)], o[a]["length"][0]["value"], TOL_ROUND)

for t in (32, 20, 10, 5):
    for a in ATTACKS:
        put("oneclass_convae_recon_length_matched", t, a, {"row": "oneclass_convae_recon_length_matched", "T": t, "attack": a, "summary": None, "per_seed": [], "n_seeds": 0, "missing": True, "reason": f"no per-window score files on disk for task/autoencoder_benign_t{t} (only aggregate test metrics); would need re-scoring from best.pt on all/T{t}_benign, whose input is not on this Mac" + (" (T32 input is on the Mac; not re-scored here)" if t == 32 else "")})
put("unlabelled_convae_recon_length_matched", 48, "GridSybil", {"row": "unlabelled_convae_recon_length_matched", "T": 48, "attack": "GridSybil", "summary": None, "per_seed": [], "n_seeds": 0, "missing": True, "reason": "task/autoencoder (unlabelled T48) saves no per-window score files"})


# ----------------------------------------------------------------------------------------------- tables
def cellval(row, t, a):
    c = CELLS.get(f"{row}|T{t}|{a}")
    if c is None:
        return {"mean": None, "sd": None, "n": 0, "missing_reason": "not run"}
    if c.get("missing"):
        return {"mean": None, "sd": None, "n": 0, "missing_reason": c["reason"]}
    return {"mean": c["summary"]["mean"], "sd": c["summary"]["sd"], "n": c["n_seeds"], "per_seed": [round(p["value"], 4) if p["value"] is not None else None for p in c["per_seed"]], "judge": c["judge_verdicts"], "params": c["params"], "recomputed": c["recomputed_from_score_files"]}


MAIN_ROWS = [
    ("oneclass_convae_recon", "One-class ConvAE — reconstruction"),
    ("oneclass_convae_maha", "One-class ConvAE — Mahalanobis"),
    ("unlabelled_convae_recon", "Unlabelled ConvAE — reconstruction"),
    ("unlabelled_convae_maha", "Unlabelled ConvAE — Mahalanobis"),
    ("supervised_convae_head", "Supervised ConvAE — classifier head"),
    ("supervised_convae_recon", "Supervised ConvAE — reconstruction"),
    ("mae_tabmlp_masked_recon", "Masked AE TabMlp — masked reconstruction"),
    ("mae_tabresnet_masked_recon", "Masked AE TabResnet — masked reconstruction"),
]
main = {"columns": [f"T{t}" for t in TS], "rows": []}
for row, label in MAIN_ROWS:
    main["rows"].append({"key": row, "label": label, "cells": {f"T{t}": cellval(row, t, "GridSybil") for t in TS}})
main["length_only"] = {
    "one_class_and_masked_ae_test": {f"T{t}": LENGTH[("oneclass", t, "GridSybil")] for t in TS},
    "unlabelled_test": {f"T{t}": LENGTH[("unlabelled", t, "GridSybil")] for t in TS},
    "supervised_test": {f"T{t}": (LENGTH[("supervised", t, "GridSybil")] if ("supervised", t, "GridSybil") in LENGTH else None) for t in TS},
    "note": "score = -n_messages (shorter window = more anomalous), fixed rule. One-class / masked AE share the same test windows per T; unlabelled / supervised use the *_benign_grid test (T64 / T48: same windows as one-class; T32-T5: a different 85/7.5/7.5 split). Supervised T48 (T48_tvt test = T48 test windows) length-only 0.5304 = unlabelled T48 (task/autoencoder_st/runs/seed3/judge/verdict.md; seed-0 notebook prints 0.5304).",
}
lm_rows = ["oneclass_convae_recon_length_matched", "unlabelled_convae_recon_length_matched", "mae_tabmlp_masked_recon_length_matched", "mae_tabresnet_masked_recon_length_matched"]
main["length_matched_gridsybil"] = {r: {f"T{t}": cellval(r, t, "GridSybil") for t in TS} for r in lm_rows}

other = {"attacks": ["DataReplay", "DoSRandom", "DoSDisruptive"], "columns": ["T32", "T20", "T10", "T5"], "rows": []}
for row, label in [
    ("oneclass_convae_recon", "One-class ConvAE — reconstruction"),
    ("oneclass_convae_maha", "One-class ConvAE — Mahalanobis"),
    ("mae_tabmlp_masked_recon", "Masked AE TabMlp — masked recon"),
    ("mae_tabmlp_masked_recon_length_matched", "Masked AE TabMlp — masked recon, length-matched"),
    ("mae_tabmlp_full_recon", "Masked AE TabMlp — full recon"),
    ("mae_tabmlp_full_recon_length_matched", "Masked AE TabMlp — full recon, length-matched"),
    ("mae_tabresnet_masked_recon", "Masked AE TabResnet — masked recon"),
    ("mae_tabresnet_masked_recon_length_matched", "Masked AE TabResnet — masked recon, length-matched"),
    ("mae_tabresnet_full_recon", "Masked AE TabResnet — full recon"),
    ("mae_tabresnet_full_recon_length_matched", "Masked AE TabResnet — full recon, length-matched"),
]:
    other["rows"].append({"key": row, "label": label, "cells": {a: {f"T{t}": cellval(row, t, a) for t in (32, 20, 10, 5)} for a in other["attacks"]}})
other["length_only"] = {a: {f"T{t}": LENGTH[("oneclass", t, a)] for t in (32, 20, 10, 5)} for a in other["attacks"]}
other["note"] = "Length-matched AUROC is computed only for the masked AE (score files exist); one-class ConvAE T32-T5 have no score files on disk, so their length-matched values cannot be computed."


def mv(row, t, a="GridSybil"):
    return CELLS[f"{row}|T{t}|{a}"]["summary"]["mean"]


def rng(row, ts, a="GridSybil"):
    v = [mv(row, t, a) for t in ts]
    return f"{min(v):.3f}-{max(v):.3f}"


LO = {a: [LENGTH[("oneclass", t, a)] for t in (32, 20, 10, 5)] for a in ATTACKS}
READINGS = [
    f"Supervised ConvAE (labels in training) stays at {rng('supervised_convae_head', TS)} at every T, far above every label-free score (best: one-class ConvAE {mv('oneclass_convae_recon', 5):.3f} at T5); it falls slowly below T32 ({mv('supervised_convae_head', 32):.3f} -> {mv('supervised_convae_head', 5):.3f}).",
    f"One-class ConvAE reconstruction rises as T shrinks: {' / '.join(f'{mv(chr(0) and 0 or 'oneclass_convae_recon', t):.3f}' for t in TS)} at T64 / T48 / T32 / T20 / T10 / T5, and is the best label-free GridSybil score at every T (the T48 -> T32 step also changes the input: benign_gridsybil -> all-folder).",
    f"Unlabelled ConvAE (benign + GridSybil pooled) is at or below chance on the benign_gridsybil inputs (T64 {mv('unlabelled_convae_recon', 64):.3f}, T48 {mv('unlabelled_convae_recon', 48):.3f}, GridSybil ~67% of test windows) and {rng('unlabelled_convae_recon', (32, 20, 10, 5))} on the all-folder inputs (GridSybil ~31%), below the one-class ConvAE at every T.",
    f"Masked AE: TabResnet beats TabMlp at every T ({rng('mae_tabresnet_masked_recon', TS)} vs {rng('mae_tabmlp_masked_recon', TS)}), both stay below the one-class ConvAE at every T, and both peak at T20 / T10 rather than at the smallest T; TabMlp at T64 ({mv('mae_tabmlp_masked_recon', 64):.3f}) does not beat length only ({LENGTH[('oneclass', 64, 'GridSybil')]:.3f}).",
    f"Mahalanobis on z is near or below chance for GridSybil at T64-T32 in both ConvAE regimes (one-class {mv('oneclass_convae_maha', 64):.3f} / {mv('oneclass_convae_maha', 48):.3f} / {mv('oneclass_convae_maha', 32):.3f}) and only passes 0.6 for the one-class ConvAE at T10 / T5 ({mv('oneclass_convae_maha', 10):.3f} / {mv('oneclass_convae_maha', 5):.3f}).",
    f"DataReplay / DoSDisruptive: window length alone ({min(LO['DataReplay']):.3f}-{max(LO['DataReplay']):.3f} / {min(LO['DoSDisruptive']):.3f}-{max(LO['DoSDisruptive']):.3f}) beats every learned score at every T; masked-AE DataReplay length-matched is {min(mv(r, t, 'DataReplay') for r in ('mae_tabmlp_masked_recon_length_matched', 'mae_tabresnet_masked_recon_length_matched') for t in (32, 20, 10, 5)):.3f}-{max(mv(r, t, 'DataReplay') for r in ('mae_tabmlp_masked_recon_length_matched', 'mae_tabresnet_masked_recon_length_matched') for t in (32, 20, 10, 5)):.3f} (not detected). DoSRandom is the only attack where learned scores exceed length only (one-class ConvAE recon {rng('oneclass_convae_recon', (20, 10, 5), 'DoSRandom')} at T20-T5, masked AE TabResnet masked recon {rng('mae_tabresnet_masked_recon', (32, 20, 10, 5), 'DoSRandom')}, its length-matched {rng('mae_tabresnet_masked_recon_length_matched', (32, 20, 10, 5), 'DoSRandom')}; length only {min(LO['DoSRandom']):.3f}-{max(LO['DoSRandom']):.3f}).",
]

out = {
    "_meta": {
        "written": "2026-12-01",
        "script": "baselinepaper/slides-src/new-results/extract_baselines.py",
        "metric": "test window AUROC, attack (positive) vs benign test windows; mean ± sample sd (ddof 1) over seeds 0-3; values rounded to 4 dp",
        "length_matched_definition": "AUROC inside each exact n_messages value (real rows), weighted by the number of attack windows at that length; lengths with one class only are skipped (attack coverage reported).",
        "status": "side experiments (task/*), not thesis results (RULE 1); not the thesis TimesNet model",
        "comparability": [
            "T64 and T48 inputs are benign_gridsybil (GridSybil folders only, one traffic family); T32 / T20 / T10 / T5 are all-folder inputs (8 folders) sharing the T32 vehicle split. Columns are not strictly comparable across that boundary (different test vehicles and benign windows).",
            "Within one T, one-class ConvAE and masked AE use exactly the same train / val / test windows; unlabelled and supervised use the *_benign_grid inputs (T32-T5: different 85/7.5/7.5 split than the one-class 80/10/10).",
            "Supervised T48 uses T48_tvt (80/10/10 on-disk split); its test windows equal the T48 test windows.",
            "T64 one-class seeds 0-2 are Mac MPS runs; seed 3 EC2 T4.",
        ],
        "disagreements": DISAGREE,
    },
    "readings": READINGS,
    "main_table_gridsybil": main,
    "other_attacks_all_folder": other,
    "cells": CELLS,
}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


OUT.write_text(json.dumps(clean(out), indent=1, ensure_ascii=False))
print("wrote", OUT, "cells", len(CELLS), "disagreements", len(DISAGREE))
for d in DISAGREE:
    print("  DISAGREE", d)
