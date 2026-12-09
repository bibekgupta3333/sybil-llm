"""Length x link-start matched AUROC, operating points and cluster bootstrap from the saved per-window score files.

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/other_rescore/controls.py

Reads (never writes) the run folders
  * masked AE   task/masked_autoencoder/runs/{mlp,resnet}/T<w>-seed<k>/scores/*.npz + summary.json (+ test_metrics.json
    for the stored-value checks),
  * unlabelled ConvAE task/autoencoder_t64/runs/seed<k>/test_*.npy, task/autoencoder/runs/seed<k>/mahalanobis_eval/,
    task/autoencoder_t{32,20,10,5}/runs/seed<k>/scores/*.npy (+ summary.json thresholds),
and the `_info.json` files of src/data/encoder_input/{benign_gridsybil/T64,T48,all/T32_benign,all/T32_benign_grid}.
Writes parts/controls.json (merged into results.json by report.py).

Labels: masked AE T48-T5 = which file (test.npz benign, test_<attack>.npz attack); masked AE T64 and unlabelled T64 =
benign_gridsybil/T64 test info; unlabelled T48 = benign_gridsybil/T48 test info; unlabelled T32-T5 = per link from the
all/T32_benign_grid test info (the T20 / T10 / T5 inputs use the T32 vehicle split, as in extract_baselines.py).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ATTACKS,
    INPUT_ROOT,
    PARTS_DIR,
    SEEDS,
    ClusterBootstrap,
    InfoLabels,
    RankAuc,
    WindowIds,
    as_str,
    ci,
    summarise,
    write_json,
)

MAE_TS = (64, 48, 32, 20, 10, 5)
UNL_TS = (64, 48, 32, 20, 10, 5)
MAE_SCORES = ("masked_recon", "full_recon", "mahalanobis")
TOL = 1e-9


class Labels:
    """Lazily loaded label sources."""

    def __init__(self) -> None:
        self._t64 = self._t48 = self._link32 = None

    @property
    def t64(self) -> InfoLabels:
        if self._t64 is None:
            self._t64 = InfoLabels(INPUT_ROOT / "benign_gridsybil/T64/test")
        return self._t64

    @property
    def t48(self) -> InfoLabels:
        if self._t48 is None:
            self._t48 = InfoLabels(INPUT_ROOT / "benign_gridsybil/T48/test")
        return self._t48

    @property
    def link32(self) -> dict[str, int]:
        if self._link32 is None:
            self._link32 = InfoLabels(INPUT_ROOT / "all/T32_benign_grid/test").link_labels()
        return self._link32


LABELS = Labels()


class ParsedIdCache:
    """Parsed ids keyed by (input, part); re-use is allowed only when the id array is byte-identical (sha1)."""

    def __init__(self) -> None:
        self.store: dict = {}
        self.reuses = 0

    def get(self, key, ids: np.ndarray) -> "SlimIds":
        ids = as_str(ids)
        digest = hashlib.sha1(ids.tobytes()).hexdigest() + str(ids.dtype)
        hit = self.store.get(key)
        if hit is not None and hit.digest == digest:
            self.reuses += 1
            return hit
        w = WindowIds.parse(ids)
        slim = SlimIds(digest, w.is_link_start, w.vehicle, w.crop_index)
        self.store[key] = slim
        return slim


class SlimIds:
    """What the analysis keeps of the parsed ids (the id strings themselves are dropped to save memory)."""

    def __init__(self, digest: str, is_link_start: np.ndarray, vehicle: np.ndarray, crop_index: np.ndarray) -> None:
        self.digest, self.is_link_start, self.vehicle, self.crop_index = digest, is_link_start, vehicle, crop_index

    @staticmethod
    def concat(a: "SlimIds", b: "SlimIds") -> "SlimIds":
        return SlimIds(a.digest + "+" + b.digest, np.r_[a.is_link_start, b.is_link_start], np.r_[a.vehicle, b.vehicle], np.r_[a.crop_index, b.crop_index])


IDS = ParsedIdCache()


class Pair:
    """Benign-test + attack-test windows of one run and one attack: parsed ids, labels, n_messages, scores, thresholds."""

    def __init__(self, w: SlimIds, y, n, scores: dict, thresholds: dict, val_scores: dict | None = None) -> None:
        self.w = w
        self.y = np.asarray(y).astype(int)
        self.n = np.asarray(n).astype(int)
        self.scores = scores
        self.thresholds = thresholds
        self.val_scores = val_scores or {}
        if not ((self.y == 0).any() and (self.y == 1).any()):
            raise ValueError("one class only")

    def strata_len(self) -> np.ndarray:
        return self.n

    def strata_len_start(self) -> np.ndarray:
        return self.n * 2 + self.w.is_link_start.astype(int)


class MaskedAeRun:
    """One masked-AE run folder."""

    def __init__(self, enc: str, t: int, seed: int) -> None:
        self.dir = Path(f"task/masked_autoencoder/runs/{enc}/T{t}-seed{seed}")
        self.t = t
        self.summary = json.load(open(self.dir / "summary.json"))
        self.stored = json.load(open(self.dir / "test_metrics.json"))["attacks"]
        self.benign = np.load(self.dir / "scores" / "test.npz")
        self.val = np.load(self.dir / "scores" / "val.npz")

    def attacks(self) -> list[str]:
        return list(self.stored)

    def pair(self, attack: str) -> Pair:
        b = self.benign
        th = self.summary["thresholds"]["window"]
        vs = {k: self.val[k] for k in MAE_SCORES}
        wb = IDS.get((f"mae_T{self.t}", "test"), b["ids"])
        if self.t == 64:
            y = LABELS.t64.column(as_str(b["ids"]), "is_attack")
            return Pair(wb, y, b["n_messages"], {k: b[k].astype(np.float64) for k in MAE_SCORES}, th, vs)
        a = np.load(self.dir / "scores" / f"test_{attack.lower()}.npz")
        wa = IDS.get((f"mae_T{self.t}", attack), a["ids"])
        y = np.r_[np.zeros(len(b["ids"]), int), np.ones(len(a["ids"]), int)]
        n = np.r_[b["n_messages"], a["n_messages"]]
        return Pair(SlimIds.concat(wb, wa), y, n, {k: np.r_[b[k], a[k]].astype(np.float64) for k in MAE_SCORES}, th, vs)


class UnlabelledRun:
    """One unlabelled ConvAE run (GridSybil vs benign only); scores 'recon' and 'mahalanobis'."""

    def __init__(self, t: int, seed: int) -> None:
        self.t, self.seed = t, seed
        if t == 64:
            d = Path(f"task/autoencoder_t64/runs/seed{seed}")
            self.dir = d
            load = lambda split, k: np.load(d / f"{split}_{k}.npy", allow_pickle=True)  # noqa: E731
            keys = {"recon": "recon_error", "mahalanobis": "mahalanobis"}
            self.th = json.load(open(d / "summary.json"))["thresholds"]["window"]
            self.th = {"recon": self.th["reconstruction"], "mahalanobis": self.th["mahalanobis"]}
            self.threshold_source = f"{d}/summary.json thresholds.window (val = in-code VehicleSplit draw, mixed)"
        elif t == 48:
            d = Path(f"task/autoencoder/runs/seed{seed}/mahalanobis_eval")
            self.dir = d
            te, va = np.load(d / "test_scores.npz"), np.load(d / "val_scores.npz")
            src = {"test": te, "val": va}
            load = lambda split, k: src[split][k]  # noqa: E731
            keys = {"recon": "recon_error", "mahalanobis": "mahalanobis", "ids": "ids", "n_messages": "n_messages"}
            m = json.load(open(d / "metrics.json"))["window"]["mahalanobis"]["thresholds"]
            self.th = {
                "recon": {q: float(np.quantile(va["recon_error"], p)) for q, p in (("p95", 0.95), ("p99", 0.99))},
                "mahalanobis": {"p95": m["val_p95"]["threshold"], "p99": m["val_p99"]["threshold"]},
            }
            self.threshold_source = (
                f"{d}: package task/autoencoder stores no thresholds; recon = np.quantile of val_scores.npz recon_error "
                "(computed here, rule of the other unlabelled packages), Mahalanobis = metrics.json val_p95 / val_p99"
            )
        else:
            d = Path(f"task/autoencoder_t{t}/runs/seed{seed}")
            self.dir = d
            load = lambda split, k: np.load(d / "scores" / f"{split}_{k}.npy", allow_pickle=True)  # noqa: E731
            keys = {"recon": "reconstruction", "mahalanobis": "mahalanobis"}
            th = json.load(open(d / "summary.json"))["thresholds"]["window"]
            self.th = {"recon": th["reconstruction"], "mahalanobis": th["mahalanobis"]}
            self.threshold_source = f"{d}/summary.json thresholds.window (mixed val, unlabelled)"
        self.ids = as_str(load("test", keys.get("ids", "ids")))
        self.n = load("test", keys.get("n_messages", "n_messages"))
        self.scores = {k: load("test", v).astype(np.float64) for k, v in keys.items() if k in ("recon", "mahalanobis")}
        self.val_scores = {k: load("val", v).astype(np.float64) for k, v in keys.items() if k in ("recon", "mahalanobis")}

    def labels(self) -> np.ndarray:
        if self.t == 64:
            return LABELS.t64.column(self.ids, "is_attack")
        if self.t == 48:
            return LABELS.t48.column(self.ids, "is_attack")
        link = LABELS.link32
        return np.asarray([link[i.rpartition("#")[0]] for i in self.ids])

    def pair(self) -> Pair:
        return Pair(IDS.get((f"unl_T{self.t}", "test"), self.ids), self.labels(), self.n, self.scores, self.th, self.val_scores)


def matched(pair: Pair, score: np.ndarray) -> dict:
    """Raw, length-matched and length x link-start matched AUROC (+ coverage) and the two fixed-rule references."""
    y = pair.y
    raw = RankAuc(y, score).evaluate()[0]
    lm, lm_cov = RankAuc(y, score, pair.strata_len()).evaluate()
    lsm, lsm_cov = RankAuc(y, score, pair.strata_len_start()).evaluate()
    return {"raw": raw, "length_matched": lm, "length_matched_coverage": lm_cov, "length_start_matched": lsm, "length_start_matched_coverage": lsm_cov}


def references(pair: Pair) -> dict:
    """Fixed-rule references: length only (-n), link start only (start = 1), and -n with start as tie-break."""
    y = pair.y
    st = pair.w.is_link_start.astype(float)
    return {
        "length_only": float(roc_auc_score(y, -pair.n)),
        "link_start_only": float(roc_auc_score(y, st)),
        "length_then_start": float(roc_auc_score(y, -pair.n * 2 + st)),
        "attack_link_start_share": float(st[y == 1].mean()),
        "benign_link_start_share": float(st[y == 0].mean()),
    }


def operating(pair: Pair, name: str) -> dict:
    """Recall and realised benign test FPR at the stored val p95 / p99 thresholds (alarm = score > threshold)."""
    s, y = pair.scores[name], pair.y
    out = {}
    for q, p in (("p95", 0.95), ("p99", 0.99)):
        th = float(pair.thresholds[name][q])
        recheck = float(np.quantile(pair.val_scores[name], p)) if name in pair.val_scores else None
        out[q] = {
            "threshold": th,
            "threshold_recomputed_from_val_scores": recheck,
            "recall": float((s[y == 1] > th).mean()),
            "benign_test_fpr": float((s[y == 0] > th).mean()),
            "val_alarm_rate": float((pair.val_scores[name] > th).mean()) if name in pair.val_scores else None,
        }
    return out


class Collector:
    """Per (model, T, attack): per-seed metrics and seed summaries."""

    def __init__(self) -> None:
        self.cells: dict[str, dict] = {}
        self.checks: list[dict] = []

    def add(self, key: str, seed: int, record: dict) -> None:
        self.cells.setdefault(key, {})[seed] = record

    def check(self, what: str, stored, ours, tol=1e-6) -> None:
        if stored is None:
            return
        d = abs(float(stored) - float(ours))
        self.checks.append({"what": what, "stored": stored, "recomputed": ours, "abs_diff": d, "ok": d <= tol})

    def summaries(self) -> dict:
        out = {}
        for key, per in self.cells.items():
            seeds = sorted(per)
            flat: dict[str, list] = {}
            for s in seeds:
                for path, v in _flatten(per[s]).items():
                    flat.setdefault(path, []).append(v)
            out[key] = {"seeds": seeds, "summary": {p: summarise(v) for p, v in flat.items() if all(isinstance(x, (int, float)) or x is None for x in v)}, "per_seed": per}
        return out


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, p + "."))
        else:
            out[p] = v
    return out


def run_mae(col: Collector, boot_store: dict) -> None:
    for enc in ("resnet", "mlp"):
        for t in MAE_TS:
            for seed in SEEDS:
                run = MaskedAeRun(enc, t, seed)
                for attack in run.attacks():
                    pair = run.pair(attack)
                    st = run.stored[attack]["window"]
                    rec = {"masked_recon": matched(pair, pair.scores["masked_recon"]), "references": references(pair), "operating": {}}
                    col.check(f"mae {enc} T{t} s{seed} {attack} masked raw", st["masked_recon"]["auroc"], rec["masked_recon"]["raw"])
                    for name in MAE_SCORES:
                        op = operating(pair, name)
                        rec["operating"][name] = op
                        for q in ("p95", "p99"):
                            col.check(f"mae {enc} T{t} s{seed} {attack} {name} recall_{q}", st[name][f"recall_{q}"], op[q]["recall"])
                            col.check(f"mae {enc} T{t} s{seed} {attack} {name} fpr_{q}", st[name][f"benign_fpr_{q}"], op[q]["benign_test_fpr"])
                            col.check(f"mae {enc} T{t} s{seed} {name} threshold_{q} vs val quantile", op[q]["threshold"], op[q]["threshold_recomputed_from_val_scores"], 1e-6)
                    col.add(f"mae_{enc}|T{t}|{attack}", seed, rec)
                    if enc == "resnet" and (attack == "GridSybil" or (t, attack) == (32, "DoSRandom")):
                        boot_store.setdefault((t, attack), {})[seed] = pair
                    if enc == "resnet" and seed == SEEDS[0]:
                        BY_T.setdefault(f"T{t}", {}).update(link_start_rows(pair, attack))
                print(f"  mae {enc} T{t} seed{seed} done", flush=True)


def run_unlabelled(col: Collector) -> None:
    stored_recon = {}
    for t in UNL_TS:
        for seed in SEEDS:
            run = UnlabelledRun(t, seed)
            pair = run.pair()
            rec = {"recon": matched(pair, pair.scores["recon"]), "mahalanobis": matched(pair, pair.scores["mahalanobis"]), "references": references(pair), "operating": {n: operating(pair, n) for n in ("recon", "mahalanobis")}, "threshold_source": run.threshold_source}
            col.add(f"unlabelled|T{t}|GridSybil", seed, rec)
            stored_recon[(t, seed)] = rec["recon"]["raw"]
            print(f"  unlabelled T{t} seed{seed} done", flush=True)
    vb = json.load(open("baselinepaper/slides-src/new-results/values_baselines.json"))["cells"]
    for t in UNL_TS:
        per = vb[f"unlabelled_convae_recon|T{t}|GridSybil"]["per_seed"]
        for p in per:
            col.check(f"unlabelled T{t} s{p['seed']} recon raw vs values_baselines.json", p["value"], stored_recon[(t, p["seed"])], 6e-4 if t == 48 and p["seed"] == 0 else 1e-6)


class SeedMeanBootstrap:
    """Bootstrap of the seed-mean AUROC (raw or stratified) over sender vehicles, all seeds on the same replicates."""

    def __init__(self, pairs: dict[int, Pair]) -> None:
        ref = pairs[SEEDS[0]]
        for s, p in pairs.items():
            if p.w.digest != ref.w.digest or not np.array_equal(p.y, ref.y) or not np.array_equal(p.n, ref.n):
                raise ValueError(f"seed {s}: ids / labels differ from seed {SEEDS[0]}")
        self.pairs = pairs
        self.ref = ref
        self.boot = ClusterBootstrap(ref.w.vehicle)

    def run(self, scorers: dict[str, list[RankAuc]]) -> dict:
        """scorers: name -> one RankAuc per seed (or a single one for a seed-free reference)."""
        point = {k: float(np.mean([r.evaluate()[0] for r in v])) for k, v in scorers.items()}
        reps = {k: np.empty(self.boot.reps) for k in scorers}
        for r in range(self.boot.reps):
            w = self.boot.weights(r)
            for k, v in scorers.items():
                reps[k][r] = np.mean([x.evaluate(w)[0] for x in v])
        return {"point": point, "reps": reps, "n_clusters": self.boot.n_clusters, "n_windows": int(len(self.ref.y))}


def run_bootstrap(boot_store: dict) -> dict:
    out = {"method": {"resampled_unit": "sender vehicle key <group>:<sender> parsed from the window id (pooled over benign and attack windows)", "reps": None, "seed": None, "interval": "percentile 2.5 / 97.5", "seed_mean": "each replicate re-weights the same windows for all four seeds; statistic = mean of the four seed AUROCs"}}
    out["gridsybil_tabresnet_masked_recon"] = {}
    for t in MAE_TS:
        pairs = boot_store[(t, "GridSybil")]
        b = SeedMeanBootstrap(pairs)
        y = b.ref.y
        res = b.run({"masked_recon": [RankAuc(y, pairs[s].scores["masked_recon"]) for s in SEEDS], "length_only": [RankAuc(y, -b.ref.n)]})
        out["method"]["reps"], out["method"]["seed"] = b.boot.reps, int(__import__("common").BOOTSTRAP_SEED)
        diff = res["reps"]["masked_recon"] - res["reps"]["length_only"]
        out["gridsybil_tabresnet_masked_recon"][f"T{t}"] = {
            "n_clusters": res["n_clusters"],
            "n_windows": res["n_windows"],
            "seed_mean_auroc": res["point"]["masked_recon"],
            "ci95": ci(res["reps"]["masked_recon"]),
            "length_only": res["point"]["length_only"],
            "length_only_ci95": ci(res["reps"]["length_only"]),
            "diff_vs_length_only": res["point"]["masked_recon"] - res["point"]["length_only"],
            "diff_ci95": ci(diff),
        }
        print(f"  bootstrap GridSybil T{t} done", flush=True)
    pairs = boot_store[(32, "DoSRandom")]
    b = SeedMeanBootstrap(pairs)
    y = b.ref.y
    res = b.run(
        {
            "raw": [RankAuc(y, pairs[s].scores["masked_recon"]) for s in SEEDS],
            "length_matched": [RankAuc(y, pairs[s].scores["masked_recon"], pairs[s].strata_len()) for s in SEEDS],
            "length_start_matched": [RankAuc(y, pairs[s].scores["masked_recon"], pairs[s].strata_len_start()) for s in SEEDS],
            "length_only": [RankAuc(y, -b.ref.n)],
        }
    )
    r = res["reps"]
    out["dosrandom_T32_tabresnet_masked_recon"] = {
        "n_clusters": res["n_clusters"],
        "n_windows": res["n_windows"],
        "point": res["point"],
        "ci95": {k: ci(v) for k, v in r.items()},
        "diff_raw_minus_length_only": {"point": res["point"]["raw"] - res["point"]["length_only"], "ci95": ci(r["raw"] - r["length_only"])},
        "diff_length_matched_minus_length_only": {"point": res["point"]["length_matched"] - res["point"]["length_only"], "ci95": ci(r["length_matched"] - r["length_only"])},
        "diff_length_start_matched_minus_length_only": {"point": res["point"]["length_start_matched"] - res["point"]["length_only"], "ci95": ci(r["length_start_matched"] - r["length_only"])},
        "note": "length-only is a fixed rule (-n_messages); its length-matched counterpart is 0.5 by construction, so the length-matched minus length-only difference compares a within-length score with a between-length rule.",
    }
    return out


def link_start_audit_t32() -> dict:
    """Link-start shares per class and per n at T32 (all/T32_benign test splits) + id-suffix vs info check."""
    splits = {"Benign (test)": "test", "GridSybil": "test_gridsybil", "DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}
    out = {"input": "src/data/encoder_input/all/T32_benign (test + test_<attack>, info files)", "per_class": {}, "id_suffix_equals_link_window_index": {}}
    for name, split in splits.items():
        info = InfoLabels(INPUT_ROOT / "all/T32_benign" / split)
        ids = np.asarray(list(info.rows))
        w = WindowIds.parse(ids)
        lwi = info.column(ids, "link_window_index")
        n = info.column(ids, "n_messages")
        out["id_suffix_equals_link_window_index"][split] = {"windows": int(len(ids)), "mismatches": int((w.crop_index != lwi).sum())}
        st = w.is_link_start
        row = {"windows": int(len(ids)), "link_start_share": float(st.mean())}
        for k in (1, 2, 3):
            sel = n == k
            row[f"n={k}"] = {"windows": int(sel.sum()), "link_start_share": float(st[sel].mean()) if sel.any() else None}
        sel = n >= 4
        row["n>=4"] = {"windows": int(sel.sum()), "link_start_share": float(st[sel].mean()) if sel.any() else None}
        sel = n < 32
        row["n<32 (last or only crop)"] = {"windows": int(sel.sum()), "link_start_share": float(st[sel].mean()) if sel.any() else None}
        out["per_class"][name] = row
    g = InfoLabels(INPUT_ROOT / "all/T32_benign_grid/test")
    ids = np.asarray(list(g.rows))
    w = WindowIds.parse(ids)
    out["id_suffix_equals_link_window_index"]["T32_benign_grid/test"] = {"windows": int(len(ids)), "mismatches": int((w.crop_index != g.column(ids, "link_window_index")).sum())}
    veh = np.asarray([f"{r['scenario'].rsplit('_', 1)[1]}:{r['sender']}" for r in g.rows.values()])
    out["vehicle_key_parse_equals_info"] = {"T32_benign_grid/test": int((w.vehicle != veh).sum())}
    return out


BY_T: dict = {}


def link_start_rows(p: Pair, attack: str) -> dict:
    """Link-start share of the benign and the attack windows of one pair, overall and at n = 1, 2, 3."""
    row = {}
    for cls, sel in (("Benign (test)", p.y == 0), (attack, p.y == 1)):
        st, n = p.w.is_link_start[sel], p.n[sel]
        row[cls] = {"windows": int(sel.sum()), "link_start_share": float(st.mean())}
        for k in (1, 2, 3):
            m = n == k
            row[cls][f"n={k}"] = {"windows": int(m.sum()), "link_start_share": float(st[m].mean()) if m.any() else None}
    return row


def main() -> None:
    t0 = time.time()
    col = Collector()
    boot_store: dict = {}
    print("link-start audit T32 ...", flush=True)
    audit = link_start_audit_t32()
    print("masked AE ...", flush=True)
    run_mae(col, boot_store)
    print("unlabelled ConvAE ...", flush=True)
    run_unlabelled(col)
    by_t = BY_T
    print("bootstrap ...", flush=True)
    boot = run_bootstrap(boot_store)
    bad = [c for c in col.checks if not c["ok"]]
    write_json(
        PARTS_DIR / "controls.json",
        {
            "link_start_t32": audit,
            "link_start_by_t_from_ids": by_t,
            "cells": col.summaries(),
            "bootstrap": boot,
            "checks": {"n": len(col.checks), "failed": bad, "max_abs_diff": max(c["abs_diff"] for c in col.checks), "parsed_id_reuses": IDS.reuses},
            "seconds": round(time.time() - t0, 1),
        },
    )
    print(f"wrote {PARTS_DIR / 'controls.json'}; checks {len(col.checks)}, failed {len(bad)}; {time.time() - t0:.0f}s")
    for c in bad[:20]:
        print("  FAILED", c)


if __name__ == "__main__":
    main()
