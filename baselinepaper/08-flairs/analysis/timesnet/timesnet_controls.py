"""Reviewer controls for the one-class TimesNet runs at T = 32 (seed 0), from the saved per-window score files.

Run from the repo root (CPU, no model is run, nothing under `data/` or `src/runs/` is written):
    .venv-train/bin/python baselinepaper/08-flairs/analysis/timesnet/timesnet_controls.py

Evaluations (10): the clean run `model-t32b-seed0` and the four mix10 contamination runs `model-t32m10-<attack>-seed0`,
each pretrained and random-init, under `src/runs/evaluation/all/`. Every evaluation scores the same test windows
(`all/T32_benign` test + test_<attack>; the id arrays are byte-identical across the 10 folders, asserted).

Per evaluation, score (kNN-5 cosine, Mahalanobis, reconstruction, kNN-20) and test attack (vs the 60,142 benign test
windows):
  * raw AUROC (checked against `summary.json` and `values_mix10.json`), n >= 4 AUROC, length-matched and length x
    link-start matched AUROC (`other_rescore/common.RankAuc`, strata n and 2n + is_link_start, weighted by the attack
    windows of each stratum, as in `extract_baselines.length_matched`);
  * recall and realised benign test FPR at the stored val p95 / p99 thresholds (alarm = score > threshold); for the
    mix10 runs these thresholds come from the mixed val (benign + 10% contaminant), so the same operating point is also
    reported at the benign-only val quantile (computed here: the contaminant val windows are the val ids that are not
    in the clean run's benign val);
  * GridSybil only: AUROC on ghost-only and own-track positives (flags of `audit/ghost_flags_all_T32_benign.npz`) with
    the length-only rule on the same subsets.
Vehicle-cluster bootstrap (sender vehicle key `<group>:<sender>` parsed from the window id, 1000 replicates, seed
`common.BOOTSTRAP_SEED`, percentile 95% interval): raw and length-matched AUROC of every score of the clean pretrained,
clean random-init and contaminant's own mix10 evaluations (pretrained + random-init) per attack, all 10 evaluations
for GridSybil, plus paired differences on the same replicates.

Writes `baselinepaper/08-flairs/analysis/timesnet/results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ANALYSIS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANALYSIS / "other_rescore"))
from common import (  # noqa: E402
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    INPUT_ROOT,
    ClusterBootstrap,
    InfoLabels,
    RankAuc,
    WindowIds,
    as_str,
    ci,
    write_json,
)

EVAL_ROOT = Path("src/runs/evaluation/all")
OUT = ANALYSIS / "timesnet" / "results.json"
VALUES_MIX10 = Path("baselinepaper/slides-src/new-results/values_mix10.json")
GHOST_FLAGS = ANALYSIS / "audit" / "ghost_flags_all_T32_benign.npz"
ATTACKS = {"GridSybil": ("gridsybil", 16), "DataReplay": ("datareplay", 17), "DoSRandom": ("dosrandom", 18), "DoSDisruptive": ("dosdisruptive", 19)}
SCORES = ("knn_k5", "mahalanobis", "recon", "knn_k20")
BOOT_SCORES = ("knn_k5", "mahalanobis", "recon", "knn_k20")
LENGTH_ONLY_EXPECTED = {"GridSybil": 0.559, "DataReplay": 0.952, "DoSRandom": 0.967, "DoSDisruptive": 0.967}
TOL_STORED = 1e-9
TOL_VALUES = 1e-6


def evaluation_dirs() -> dict[str, Path]:
    """Key -> evaluation folder (`clean`, `clean_random_init`, `mix10_<a>`, `mix10_<a>_random_init`)."""
    out = {"clean": EVAL_ROOT / "T32_benign/model-t32b-seed0", "clean_random_init": EVAL_ROOT / "T32_benign/model-t32b-seed0-random-init"}
    for _, (a, _) in ATTACKS.items():
        base = EVAL_ROOT / f"T32_mix10_{a}/model-t32m10-{a}-seed0"
        out[f"mix10_{a}"] = base
        out[f"mix10_{a}_random_init"] = Path(str(base) + "-random-init")
    return out


class CheckLog:
    """Stored-vs-recomputed checks; `failed` lists the ones outside their tolerance."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, what: str, stored, ours, tol: float) -> None:
        d = abs(float(stored) - float(ours))
        self.rows.append({"what": what, "stored": float(stored), "recomputed": float(ours), "abs_diff": d, "tol": tol, "ok": d <= tol})

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["ok"]]

    def summary(self) -> dict:
        return {"n": len(self.rows), "failed": self.failed, "max_abs_diff": max((r["abs_diff"] for r in self.rows), default=0.0)}


class TestWindows:
    """The shared test windows: benign test + one test split per attack, with labels, n, parsed ids, ghost flags."""

    def __init__(self, reference_dir: Path) -> None:
        self.reference_dir = reference_dir
        self.splits: dict[str, dict] = {}
        for split in ["test"] + [f"test_{a}" for a, _ in ATTACKS.values()]:
            z = np.load(reference_dir / "scores" / f"{split}.npz", allow_pickle=False)
            ids = as_str(z["ids"])
            info = InfoLabels(INPUT_ROOT / "all/T32_benign" / split)
            if len(info.rows) != len(ids):
                raise ValueError(f"{split}: {len(info.rows)} info rows vs {len(ids)} scored windows")
            label = info.column(ids, "label")
            n_info = info.column(ids, "n_messages")
            if not np.array_equal(n_info, z["n_real_rows"]):
                raise ValueError(f"{split}: n_messages != n_real_rows")
            w = WindowIds.parse(ids)
            if not np.array_equal(w.crop_index, info.column(ids, "link_window_index")):
                raise ValueError(f"{split}: id crop index != link_window_index")
            self.splits[split] = {"ids": ids, "label": label, "n": n_info.astype(np.int64), "w": w}
        if not (self.splits["test"]["label"] == 0).all():
            raise ValueError("benign test holds a non-zero label")
        for name, (a, code) in ATTACKS.items():
            if not (self.splits[f"test_{a}"]["label"] == code).all():
                raise ValueError(f"test_{a}: label != {code}")
        self.ghost = self._ghost_flags()

    def _ghost_flags(self) -> np.ndarray:
        g = np.load(GHOST_FLAGS, allow_pickle=False)
        ids = self.splits["test_gridsybil"]["ids"]
        pos = {i: k for k, i in enumerate(as_str(g["ids"]))}
        if len(pos) != len(ids) or any(i not in pos for i in ids):
            raise ValueError("ghost flag ids != test_gridsybil ids")
        idx = np.asarray([pos[i] for i in ids])
        ghost, own = g["ghost"][idx], g["own_track"][idx]
        if not np.array_equal(ghost, ~own):
            raise ValueError("ghost and own_track flags are not complements")
        if not np.array_equal(g["n_messages"][idx], self.splits["test_gridsybil"]["n"]):
            raise ValueError("ghost flag n_messages != test n")
        return ghost

    def pair(self, attack: str) -> dict:
        """Concatenated benign test + attack test arrays (benign first)."""
        a = ATTACKS[attack][0]
        b, t = self.splits["test"], self.splits[f"test_{a}"]
        y = np.r_[np.zeros(len(b["ids"]), np.int64), np.ones(len(t["ids"]), np.int64)]
        n = np.r_[b["n"], t["n"]]
        start = np.r_[b["w"].is_link_start, t["w"].is_link_start]
        vehicle = np.r_[b["w"].vehicle, t["w"].vehicle]
        return {"y": y, "n": n, "start": start, "vehicle": vehicle, "n_benign": len(b["ids"]), "n_attack": len(t["ids"])}


class Evaluation:
    """One evaluation folder: scores per split, stored summary, val scores and thresholds."""

    def __init__(self, key: str, path: Path, windows: TestWindows, clean_val_ids: set[str] | None) -> None:
        self.key, self.path = key, path
        self.summary = json.load(open(path / "summary.json"))
        self.val_attack_codes = list(self.summary["eval_settings"].get("val_attack_codes") or [])
        self.scores: dict[str, dict[str, np.ndarray]] = {}
        for split, ref in windows.splits.items():
            z = np.load(path / "scores" / f"{split}.npz", allow_pickle=False)
            if not np.array_equal(as_str(z["ids"]), ref["ids"]):
                raise ValueError(f"{key} {split}: ids differ from the reference evaluation")
            self.scores[split] = {s: z[s].astype(np.float64) for s in SCORES}
        v = np.load(path / "scores" / "val.npz", allow_pickle=False)
        self.val = {s: v[s].astype(np.float64) for s in SCORES}
        val_ids = as_str(v["ids"])
        self.val_benign_mask = np.ones(len(val_ids), bool) if clean_val_ids is None else np.asarray([i in clean_val_ids for i in val_ids])
        self.thresholds = self.summary["thresholds"]["window"]

    def attack_scores(self, attack: str, score: str) -> np.ndarray:
        return np.r_[self.scores["test"][score], self.scores[f"test_{ATTACKS[attack][0]}"][score]]

    def stored_metric(self, attack: str, score: str) -> dict:
        return self.summary["metrics"][f"test_{ATTACKS[attack][0]}"]["window"][score]


class Rater:
    """Point estimates for one (evaluation, attack, score)."""

    def __init__(self, pair: dict, checks: CheckLog) -> None:
        self.p = pair
        self.checks = checks
        self.strata_len = pair["n"]
        self.strata_len_start = pair["n"] * 2 + pair["start"].astype(np.int64)

    def aurocs(self, s: np.ndarray) -> dict:
        y, n = self.p["y"], self.p["n"]
        raw = RankAuc(y, s).evaluate()[0]
        sk = float(roc_auc_score(y, s))
        self.checks.add("RankAuc raw vs sklearn", sk, raw, 1e-9)
        lm, lm_cov = RankAuc(y, s, self.strata_len).evaluate()
        lsm, lsm_cov = RankAuc(y, s, self.strata_len_start).evaluate()
        ge4 = n >= 4
        return {
            "raw": raw,
            "n_ge_4": float(roc_auc_score(y[ge4], s[ge4])),
            "length_matched": lm,
            "length_matched_attack_coverage": lm_cov,
            "length_start_matched": lsm,
            "length_start_matched_attack_coverage": lsm_cov,
        }

    def operating(self, ev: Evaluation, attack: str, score: str, s: np.ndarray) -> dict:
        y = self.p["y"]
        out = {}
        stored = ev.stored_metric(attack, score)["all"]["at_threshold"]
        for q, p in (("p95", 0.95), ("p99", 0.99)):
            th = float(ev.thresholds[score][q])
            row = {
                "threshold": th,
                "threshold_source": "mixed val (benign + 10% contaminant), as stored" if ev.val_attack_codes else "benign val, as stored",
                "threshold_recomputed_from_val_scores": float(np.quantile(ev.val[score], p)),
                "recall": float((s[y == 1] > th).mean()),
                "benign_test_fpr": float((s[y == 0] > th).mean()),
            }
            self.checks.add(f"{ev.key} {attack} {score} {q} threshold vs val quantile", th, row["threshold_recomputed_from_val_scores"], 1e-9)
            self.checks.add(f"{ev.key} {attack} {score} {q} recall vs summary", stored[q]["recall"], row["recall"], TOL_STORED)
            self.checks.add(f"{ev.key} {attack} {score} {q} fpr vs summary", stored[q]["benign_fpr"], row["benign_test_fpr"], TOL_STORED)
            if ev.val_attack_codes:
                thb = float(np.quantile(ev.val[score][ev.val_benign_mask], p))
                row["benign_only_val"] = {
                    "threshold": thb,
                    "note": "computed here from the benign rows of the mixed val (not the run's threshold)",
                    "recall": float((s[y == 1] > thb).mean()),
                    "benign_test_fpr": float((s[y == 0] > thb).mean()),
                }
            out[q] = row
        return out


def ghost_split(pair: dict, ghost: np.ndarray, scores: dict[str, np.ndarray]) -> dict:
    """GridSybil AUROC on all / ghost-only / own-track positives vs all benign test windows, + length-only."""
    y, n = pair["y"], pair["n"]
    nb = pair["n_benign"]
    pos_ghost = np.r_[np.zeros(nb, bool), ghost]
    pos_own = np.r_[np.zeros(nb, bool), ~ghost]
    out = {"n_ghost": int(ghost.sum()), "n_own_track": int((~ghost).sum()), "ghost_share": float(ghost.mean())}
    for sub, pos in (("ghost_only", pos_ghost), ("own_track", pos_own)):
        sel = (y == 0) | pos
        row = {}
        for name, s in list(scores.items()) + [("length_only", -n.astype(np.float64))]:
            row[name] = {"raw": float(roc_auc_score(y[sel], s[sel]))}
            if name != "length_only":
                row[name]["length_matched"] = RankAuc(y[sel], s[sel], n[sel]).evaluate()[0]
        out[sub] = row
    return out


class Bootstrapper:
    """Vehicle-cluster bootstrap of raw / length-matched AUROC for several score vectors on the same replicates."""

    def __init__(self, pair: dict) -> None:
        self.pair = pair
        self.boot = ClusterBootstrap(pair["vehicle"], reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)

    def run(self, scorers: dict[str, RankAuc]) -> dict[str, np.ndarray]:
        reps = {k: np.empty(self.boot.reps) for k in scorers}
        for r in range(self.boot.reps):
            w = self.boot.weights(r)
            for k, sc in scorers.items():
                reps[k][r] = sc.evaluate(w)[0]
        return reps


def paired(point_a: float, point_b: float, reps_a: np.ndarray, reps_b: np.ndarray) -> dict:
    d = reps_a - reps_b
    return {"point": point_a - point_b, "ci95": ci(d), "share_reps_le_0": float((d <= 0).mean())}


def main() -> None:
    t0 = time.time()
    checks = CheckLog()
    dirs = evaluation_dirs()
    windows = TestWindows(dirs["clean"])
    clean_val_ids = set(as_str(np.load(dirs["clean"] / "scores" / "val.npz")["ids"]))
    evals = {k: Evaluation(k, p, windows, None if k.startswith("clean") else clean_val_ids) for k, p in dirs.items()}
    for k, ev in evals.items():
        if ev.val_attack_codes:
            checks.add(f"{k} contaminant val windows (not in clean val)", 7257, int((~ev.val_benign_mask).sum()), 0)
    values = json.load(open(VALUES_MIX10))["raw_recompute_per_evaluation"]

    results: dict = {"evaluations": {}, "length_only": {}, "ghost": {}, "bootstrap": {}}
    pairs = {a: windows.pair(a) for a in ATTACKS}
    for attack, pair in pairs.items():
        lo = float(roc_auc_score(pair["y"], -pair["n"].astype(np.float64)))
        st = pair["start"].astype(np.float64)
        results["length_only"][attack] = {
            "auroc": lo,
            "expected_3dp": LENGTH_ONLY_EXPECTED[attack],
            "link_start_only": float(roc_auc_score(pair["y"], st)),
            "length_then_start": float(roc_auc_score(pair["y"], -pair["n"] * 2 + st)),
            "attack_link_start_share": float(st[pair["y"] == 1].mean()),
            "benign_link_start_share": float(st[pair["y"] == 0].mean()),
            "n_benign": pair["n_benign"],
            "n_attack": pair["n_attack"],
            "n_vehicles": int(len(np.unique(pair["vehicle"]))),
        }
        checks.add(f"length-only {attack} vs expected (3 dp)", LENGTH_ONLY_EXPECTED[attack], round(lo, 3), 1e-9)

    for key, ev in evals.items():
        per_attack = {}
        for attack, pair in pairs.items():
            rater = Rater(pair, checks)
            cell = {}
            for score in SCORES:
                s = ev.attack_scores(attack, score)
                a = rater.aurocs(s)
                checks.add(f"{key} {attack} {score} raw vs summary.json", ev.stored_metric(attack, score)["all"]["auroc"], a["raw"], TOL_STORED)
                checks.add(f"{key} {attack} {score} n>=4 vs summary.json", ev.stored_metric(attack, score)["n_ge_4"]["auroc"], a["n_ge_4"], TOL_STORED)
                checks.add(f"{key} {attack} {score} raw vs values_mix10.json (6 dp)", values[key]["by_test_attack"][attack][score]["auroc_all"], a["raw"], TOL_VALUES)
                cell[score] = {"auroc": a, "operating": rater.operating(ev, attack, score, s)}
            per_attack[attack] = cell
        results["evaluations"][key] = {
            "dir": str(ev.path),
            "thresholds_from": "mixed val (benign + 10% contaminant; evaluate.py --allow-val-attack)" if ev.val_attack_codes else "benign val",
            "val_attack_codes": ev.val_attack_codes,
            "val_windows": int(len(ev.val_benign_mask)),
            "val_contaminant_windows": int((~ev.val_benign_mask).sum()),
            "by_attack": per_attack,
        }
        print(f"  {key} point estimates done ({time.time() - t0:.0f}s)", flush=True)

    gpair = pairs["GridSybil"]
    for key, ev in evals.items():
        results["ghost"][key] = ghost_split(gpair, windows.ghost, {s: ev.attack_scores("GridSybil", s) for s in SCORES})

    for attack, pair in pairs.items():
        a_low = ATTACKS[attack][0]
        keys = list(evals) if attack == "GridSybil" else ["clean", "clean_random_init", f"mix10_{a_low}", f"mix10_{a_low}_random_init"]
        y, n = pair["y"], pair["n"]
        scorers, points = {}, {}
        for key in keys:
            for score in BOOT_SCORES:
                s = evals[key].attack_scores(attack, score)
                scorers[f"{key}|{score}|raw"] = RankAuc(y, s)
                scorers[f"{key}|{score}|length_matched"] = RankAuc(y, s, n)
                points[f"{key}|{score}|raw"] = results["evaluations"][key]["by_attack"][attack][score]["auroc"]["raw"]
                points[f"{key}|{score}|length_matched"] = results["evaluations"][key]["by_attack"][attack][score]["auroc"]["length_matched"]
        scorers["length_only|raw"] = RankAuc(y, -n.astype(np.float64))
        points["length_only|raw"] = results["length_only"][attack]["auroc"]
        b = Bootstrapper(pair)
        reps = b.run(scorers)
        cis = {k: {"point": points[k], "ci95": ci(v)} for k, v in reps.items()}
        diffs = {}
        for score in ("knn_k5", "mahalanobis", "knn_k20", "recon"):
            for kind in ("raw", "length_matched"):
                p = f"clean|{score}|{kind}"
                r = f"clean_random_init|{score}|{kind}"
                m = f"mix10_{a_low}|{score}|{kind}"
                diffs[f"clean_pretrained_minus_clean_random_init|{score}|{kind}"] = paired(points[p], points[r], reps[p], reps[r])
                diffs[f"mix10_own_minus_clean|{score}|{kind}"] = paired(points[m], points[p], reps[m], reps[p])
            p = f"clean|{score}|raw"
            diffs[f"clean_pretrained_minus_length_only|{score}|raw"] = paired(points[p], points["length_only|raw"], reps[p], reps["length_only|raw"])
            r = f"clean_random_init|{score}|raw"
            diffs[f"clean_random_init_minus_length_only|{score}|raw"] = paired(points[r], points["length_only|raw"], reps[r], reps["length_only|raw"])
            m = f"mix10_{a_low}|{score}|raw"
            diffs[f"mix10_own_minus_length_only|{score}|raw"] = paired(points[m], points["length_only|raw"], reps[m], reps["length_only|raw"])
        results["bootstrap"][attack] = {"evaluations": keys, "n_clusters": b.boot.n_clusters, "n_windows": int(len(y)), "ci": cis, "paired_differences": diffs}
        print(f"  bootstrap {attack} done ({time.time() - t0:.0f}s)", flush=True)

    decomposition = json.load(open(VALUES_MIX10))["table3_decomposition"]
    results["judges_decomposition"] = {
        "status": "restated from the judges' notes, NOT recomputed here; judges' seeded subsample (seed 12345), one seed",
        "sources": [str(VALUES_MIX10) + " table3_decomposition", "src/model/all_t32_benign/experiments/README.md (Decomposition)", "src/runs/evaluation/all/T32_mix10_{gridsybil,dosdisruptive}/judge-*/decompose.json"],
        "table3_decomposition": decomposition,
    }
    results["meta"] = {
        "script": str(Path(__file__).relative_to(Path.cwd())) if Path(__file__).is_relative_to(Path.cwd()) else __file__,
        "runs": "one seed (0) per evaluation; not a result until more seeds exist (RULE 1)",
        "test_windows": "all/T32_benign test (60,142 benign) + test_<attack>; identical id arrays in all 10 evaluation folders (asserted)",
        "labels": "src/data/encoder_input/all/T32_benign/<split>/b32/*_info.json, aligned by window id; n_messages == n_real_rows asserted",
        "auroc": "higher score = more anomalous; raw = sklearn roc_auc_score (RankAuc checked equal); n_ge_4 = windows with >= 4 real rows",
        "length_matched": "AUROC inside each exact n (real rows) stratum, averaged with weights = attack windows of the stratum; strata with one class skipped; coverage = attack share in used strata (other_rescore/common.RankAuc = extract_baselines.length_matched)",
        "length_start_matched": "strata = (n, is_link_start); is_link_start = window id crop index 0 (asserted equal to link_window_index)",
        "operating_points": "alarm = score > stored threshold (summary.json thresholds.window.<score>.p95/p99); recall on attack test windows, realised FPR on benign test windows",
        "bootstrap": {"unit": "sender vehicle key <group>:<sender> from the window id, pooled over benign + attack windows", "reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED, "interval": "percentile 2.5 / 97.5", "paired": "differences on the same replicate weights; share_reps_le_0 = share of replicates with difference <= 0"},
        "ghost": "positives = GridSybil test windows flagged ghost (fabricated identities) or own-track (attacker's genuine k = 1 pseudonym) in audit/ghost_flags_all_T32_benign.npz; negatives = all benign test windows",
        "checks": checks.summary(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(OUT, results)
    print(f"wrote {OUT}; checks {len(checks.rows)}, failed {len(checks.failed)}, max |d| {checks.summary()['max_abs_diff']:.2e}")
    for c in checks.failed[:20]:
        print("  FAILED", c)


if __name__ == "__main__":
    main()
