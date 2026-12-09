"""Controls for the simple baselines (kinematic residual, kNN, Isolation Forest, F2MD) at T = 32 and T = 5.

Reads the score files written by `score.py` and `f2md_windows.py` (written before any label was read), then the
info-file labels of `src/data/encoder_input/all/T<T>_benign/`. For every score x attack (benign test vs test_<attack>):

* raw window AUROC, AUROC on windows with n >= 4 real rows, length-matched AUROC (strata = n) and length x link-start
  matched AUROC (strata = 2 n + is_link_start), both weighted by the attack windows of each stratum
  (`other_rescore/common.RankAuc`, the paper's definition);
* vehicle-cluster bootstrap (sender vehicle key, 1000 replicates, seed 20261205, percentile 95% interval) of raw,
  length-matched and length x link-start matched AUROC, and of raw minus the length-only rule on the same replicates;
* recall and realised benign test FPR at the benign val p95 and p99 thresholds (alarm = score > threshold);
* GridSybil only: AUROC on ghost-only and own-track positives (T32: `audit/ghost_flags_all_T32_benign.npz`; T5: the
  same id rule, `ghost_audit.GenuinePseudonyms.is_genuine`, cross-checked at T32).
The length-only rule (-n) is reported on the same windows.

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/simple_baselines/analyze.py
Writes `results.json` and `results.md` next to this file.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ANALYSIS / "other_rescore"))
sys.path.insert(0, str(ANALYSIS / "audit"))
from common import BOOTSTRAP_REPS, BOOTSTRAP_SEED, ClusterBootstrap, InfoLabels, RankAuc, WindowIds, as_str, ci, write_json  # noqa: E402
from windows import INPUT_ROOT, REPO, WindowStore, denormalise  # noqa: E402

WINDOWS = (32, 5)
SCORES_DIR = HERE / "scores"
ATTACKS = {"GridSybil": ("test_gridsybil", 16), "DataReplay": ("test_datareplay", 17), "DoSRandom": ("test_dosrandom", 18), "DoSDisruptive": ("test_dosdisruptive", 19)}
SCORES = ("residual_max", "residual_mean", "knn5", "iforest", "f2md_frac", "f2md_max")
SCORE_NAMES = {
    "residual_max": "Kinematic residual (max)",
    "residual_mean": "Kinematic residual (mean)",
    "knn5": "kNN-5 distance (benign train)",
    "iforest": "Isolation Forest",
    "f2md_frac": "F2MD (share of flagged msgs)",
    "f2md_max": "F2MD (any msg flagged)",
}
LENGTH_ONLY_EXPECTED = {32: {"GridSybil": 0.559, "DataReplay": 0.952, "DoSRandom": 0.967, "DoSDisruptive": 0.967}, 5: {"GridSybil": 0.517}}
GHOST_FLAGS_T32 = ANALYSIS / "audit" / "ghost_flags_all_T32_benign.npz"


class Checks:
    """Sanity checks; `failed` lists the ones outside tolerance."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, what: str, expected, got, tol: float) -> None:
        d = abs(float(expected) - float(got))
        self.rows.append({"what": what, "expected": float(expected), "got": float(got), "abs_diff": d, "tol": tol, "ok": bool(d <= tol)})

    def summary(self) -> dict:
        failed = [r for r in self.rows if not r["ok"]]
        return {"n": len(self.rows), "failed": failed, "all": self.rows}


class SplitScores:
    """Scores of one split: score.py arrays + F2MD joined by id."""

    def __init__(self, t: int, split: str, f2md: dict[str, np.ndarray], f2md_pos: dict, checks: Checks) -> None:
        z = np.load(SCORES_DIR / f"T{t}" / f"{split}.npz", allow_pickle=False)
        self.ids = as_str(z["ids"])
        self.n = z["n"].astype(np.int64)
        self.scores = {k: z[k].astype(np.float64) for k in ("residual_max", "residual_mean", "knn5", "iforest")}
        self.n_pairs = z["n_pairs"]
        idx = np.asarray([f2md_pos[i] for i in self.ids])
        checks.add(f"T{t} {split} F2MD n == window n (mismatches)", 0, int((f2md["n"][idx] != self.n).sum()), 0)
        checks.add(f"T{t} {split} F2MD unmatched message rows (<= the 2 unmatched rows of all 20.4M)", 0, int(f2md["n_unmatched"][idx].sum()), 2)
        self.f2md_first_pos = f2md["first_claimed_pos"][idx]
        k = f2md["n_flagged"][idx].astype(np.float64)
        self.scores["f2md_frac"] = k / self.n
        self.scores["f2md_max"] = (k > 0).astype(np.float64)
        self.f2md_flagged = k


def load_f2md(t: int) -> tuple[dict, dict]:
    z = np.load(SCORES_DIR / f"T{t}" / "f2md.npz", allow_pickle=False)
    f = {k: z[k] for k in z.files}
    f["ids"] = as_str(f["ids"])
    return f, {i: k for k, i in enumerate(f["ids"])}


class Pair:
    """Benign test + one attack test split (benign first)."""

    def __init__(self, benign: SplitScores, attack: SplitScores, ghost: np.ndarray | None) -> None:
        self.y = np.r_[np.zeros(len(benign.ids), np.int64), np.ones(len(attack.ids), np.int64)]
        self.n = np.r_[benign.n, attack.n]
        w = WindowIds.parse(np.r_[benign.ids, attack.ids])
        self.start = w.is_link_start
        self.vehicle = w.vehicle
        self.scores = {s: np.r_[benign.scores[s], attack.scores[s]] for s in SCORES}
        self.n_benign, self.n_attack = len(benign.ids), len(attack.ids)
        self.ghost = ghost
        self.f2md_messages = {
            "benign_test": {"messages": int(benign.n.sum()), "flagged": int(benign.f2md_flagged.sum())},
            "attack_test": {"messages": int(attack.n.sum()), "flagged": int(attack.f2md_flagged.sum())},
        }

    @property
    def strata_len_start(self) -> np.ndarray:
        return self.n * 2 + self.start.astype(np.int64)


def point(pair: Pair, s: np.ndarray) -> dict:
    y, n = pair.y, pair.n
    lm, lm_cov = RankAuc(y, s, n).evaluate()
    lsm, lsm_cov = RankAuc(y, s, pair.strata_len_start).evaluate()
    ge4 = n >= 4
    return {
        "raw": float(roc_auc_score(y, s)),
        "n_ge_4": float(roc_auc_score(y[ge4], s[ge4])) if len(np.unique(y[ge4])) == 2 else None,
        "length_matched": lm,
        "length_matched_attack_coverage": lm_cov,
        "length_start_matched": lsm,
        "length_start_matched_attack_coverage": lsm_cov,
    }


def operating(pair: Pair, s: np.ndarray, val: np.ndarray) -> dict:
    y = pair.y
    out = {}
    for q, p in (("p95", 0.95), ("p99", 0.99)):
        th = float(np.quantile(val, p))
        out[q] = {
            "threshold": th,
            "val_alarm_rate": float((val > th).mean()),
            "recall": float((s[y == 1] > th).mean()),
            "benign_test_fpr": float((s[y == 0] > th).mean()),
        }
    return out


def ghost_split(pair: Pair) -> dict:
    y, n = pair.y, pair.n
    nb = pair.n_benign
    out = {"n_ghost": int(pair.ghost.sum()), "n_own_track": int((~pair.ghost).sum()), "ghost_share": float(pair.ghost.mean())}
    for sub, pos in (("ghost_only", np.r_[np.zeros(nb, bool), pair.ghost]), ("own_track", np.r_[np.zeros(nb, bool), ~pair.ghost])):
        sel = (y == 0) | pos
        row = {}
        for name, s in list(pair.scores.items()) + [("length_only", -n.astype(np.float64))]:
            row[name] = {"raw": float(roc_auc_score(y[sel], s[sel]))}
            if name != "length_only":
                row[name]["length_matched"] = RankAuc(y[sel], s[sel], n[sel]).evaluate()[0]
                row[name]["length_start_matched"] = RankAuc(y[sel], s[sel], pair.strata_len_start[sel]).evaluate()[0]
        out[sub] = row
    return out


def bootstrap_job(args: tuple) -> tuple:
    """Bootstrap of one pair (runs in a worker)."""
    key, y, n, start, vehicle, scores = args
    strata_ls = n * 2 + start.astype(np.int64)
    scorers = {"length_only|raw": RankAuc(y, -n.astype(np.float64))}
    for s, v in scores.items():
        scorers[f"{s}|raw"] = RankAuc(y, v)
        scorers[f"{s}|length_matched"] = RankAuc(y, v, n)
        scorers[f"{s}|length_start_matched"] = RankAuc(y, v, strata_ls)
    boot = ClusterBootstrap(vehicle, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
    reps = {k: np.empty(boot.reps) for k in scorers}
    for r in range(boot.reps):
        w = boot.weights(r)
        for k, sc in scorers.items():
            reps[k][r] = sc.evaluate(w)[0]
    out = {"n_clusters": boot.n_clusters, "ci95": {k: ci(v) for k, v in reps.items()}, "raw_minus_length_only_ci95": {s: ci(reps[f"{s}|raw"] - reps["length_only|raw"]) for s in scores}}
    return key, out


def residual_audit_t32(checks: Checks, ghost: np.ndarray) -> dict:
    """Pair-level residual medians at T32 (benign test, own-track, ghost) vs the audit's 0.19 m / 11-13 m."""
    from score import KinematicResidual

    store = WindowStore(32)
    kin = KinematicResidual(store)
    out = {}
    b = store.load("test")
    r, v = kin.pairs(b)
    out["benign_test"] = {"pairs": int(v.sum()), "median_m": float(np.median(r[v])), "share_gt_5m": float((r[v] > 5).mean())}
    g = store.load("test_gridsybil")
    r, v = kin.pairs(g)
    for name, sel in (("gridsybil_own_track", ~ghost), ("gridsybil_ghost", ghost)):
        rr = r[sel][v[sel]]
        out[name] = {"pairs": int(len(rr)), "median_m": float(np.median(rr)), "share_gt_5m": float((rr > 5).mean())}
    out["audit_reference"] = "audit/results.md: k = 1 links 0.19 m (1.8% > 5 m); ghost k >= 2 11.1 m; ghost pseudonym 1 per sender 12.7 m"
    return out


def join_check(t: int, split: str, sc: SplitScores, checks: Checks) -> None:
    """The F2MD join's first-row claimed position equals the window's own de-normalised x (max |Δ| in metres)."""
    w = WindowStore(t).load(split)
    if not np.array_equal(as_str(w.ids), sc.ids):
        raise ValueError(f"T{t} {split}: cache ids != score ids")
    pos = np.stack([denormalise(WindowStore(t), w.x[:, 0], 0), denormalise(WindowStore(t), w.x[:, 0], 1)], axis=1)
    checks.add(f"T{t} {split} F2MD join: max |claimed pos row 0 - window x| (m) <= 0.05", 0, float(np.abs(pos - sc.f2md_first_pos).max()), 0.05)


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main() -> None:
    t0 = time.time()
    checks = Checks()
    results: dict = {"windows": {}}
    jobs = []
    pairs_all = {}
    for t in WINDOWS:
        f2md, f2md_pos = load_f2md(t)
        splits = {s: SplitScores(t, s, f2md, f2md_pos, checks) for s in ("val", "test", *[a[0] for a in ATTACKS.values()])}
        for s, sc in splits.items():
            join_check(t, s, sc, checks)
        # Labels are read only from here on (all score files above were written before).
        for s, sc in splits.items():
            info = InfoLabels(INPUT_ROOT / f"T{t}_benign" / s)
            checks.add(f"T{t} {s} info rows == scored windows", len(info.rows), len(sc.ids), 0)
            lab = info.column(sc.ids, "label")
            code = 0 if s in ("val", "test") else dict(ATTACKS.values())[s]
            checks.add(f"T{t} {s} windows with label != {code}", 0, int((lab != code).sum()), 0)
            checks.add(f"T{t} {s} info n_messages != mask n", 0, int((info.column(sc.ids, "n_messages") != sc.n).sum()), 0)
        g_ids = splits["test_gridsybil"].ids
        from ghost_audit import GenuinePseudonyms

        w = [i.rpartition("#")[0].rpartition("#")[2] for i in g_ids]
        own_rule = np.asarray([GenuinePseudonyms.is_genuine(int(p.split("-")[0]), int(p.split("-")[1])) for p in w])
        ghost = ~own_rule
        if t == 32:
            gz = np.load(GHOST_FLAGS_T32, allow_pickle=False)
            pos = {i: k for k, i in enumerate(as_str(gz["ids"]))}
            idx = np.asarray([pos[i] for i in g_ids])
            checks.add("T32 ghost id rule vs audit ghost_flags file (mismatches)", 0, int((gz["ghost"][idx] != ghost).sum()), 0)
            ghost = gz["ghost"][idx]
        cell: dict = {"n_benign_test": len(splits["test"].ids), "n_val": len(splits["val"].ids), "attacks": {}, "val_no_valid_pair_share": float((splits["val"].n_pairs == 0).mean())}
        for attack, (split, _) in ATTACKS.items():
            pair = Pair(splits["test"], splits[split], ghost if attack == "GridSybil" else None)
            pairs_all[(t, attack)] = pair
            lo = float(roc_auc_score(pair.y, -pair.n.astype(np.float64)))
            if attack in LENGTH_ONLY_EXPECTED[t]:
                checks.add(f"T{t} length-only {attack} vs paper (3 dp)", LENGTH_ONLY_EXPECTED[t][attack], round(lo, 3), 1e-9)
            a = {
                "n_attack": pair.n_attack,
                "n_vehicles": int(len(np.unique(pair.vehicle))),
                "length_only": {"raw": lo, "n_ge_4": float(roc_auc_score(pair.y[pair.n >= 4], -pair.n[pair.n >= 4]))},
                "no_valid_pair_share": {"benign_test": float((splits["test"].n_pairs == 0).mean()), "attack": float((splits[split].n_pairs == 0).mean())},
                "f2md_message_level": pair.f2md_messages,
                "scores": {},
            }
            for s in SCORES:
                a["scores"][s] = {"auroc": point(pair, pair.scores[s]), "operating": operating(pair, pair.scores[s], splits["val"].scores[s])}
            fm = pair.scores["f2md_max"]
            a["scores"]["f2md_max"]["operating"]["native_any_flag"] = {
                "rule": "alarm when any message of the window is flagged by ThresholdApp (the detector's own decision, no val threshold)",
                "recall": float((fm[pair.y == 1] > 0.5).mean()),
                "benign_test_fpr": float((fm[pair.y == 0] > 0.5).mean()),
                "val_alarm_rate": float((splits["val"].scores["f2md_max"] > 0.5).mean()),
            }
            if attack == "GridSybil":
                a["ghost"] = ghost_split(pair)
            cell["attacks"][attack] = a
            jobs.append(((t, attack), pair.y, pair.n, pair.start, pair.vehicle, pair.scores))
            print(f"T{t} {attack} points done ({time.time() - t0:.0f}s)", flush=True)
        results["windows"][f"T{t}"] = cell
        if t == 32:
            results["residual_pair_audit_T32"] = residual_audit_t32(checks, ghost)
    print("bootstrap ...", flush=True)
    with Pool(8) as pool:
        for (t, attack), b in pool.imap_unordered(bootstrap_job, jobs):
            results["windows"][f"T{t}"]["attacks"][attack]["bootstrap"] = b
            print(f"  bootstrap T{t} {attack} done ({time.time() - t0:.0f}s)", flush=True)
    summary = json.load(open(REPO / "src/runs/baselines/plausibility/summary.json"))
    results["f2md_summary_json_context"] = {k: v for k, v in summary.items() if k != "variants"}
    results["checks"] = checks.summary()
    results["provenance"] = {
        "git_head": git("rev-parse", "HEAD"),
        "git_dirty_files": git("status", "--porcelain").count("\n") + 1 if git("status", "--porcelain") else 0,
        "inputs": {f"T{t}": str((INPUT_ROOT / f"T{t}_benign").relative_to(REPO)) for t in WINDOWS},
        "score_provenance": json.load(open(SCORES_DIR / "score_provenance.json")),
        "f2md_provenance": json.load(open(SCORES_DIR / "f2md_provenance.json")),
        "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED, "unit": "sender vehicle key <group>:<sender> from the window id", "interval": "percentile 2.5 / 97.5"},
        "python": sys.version.split()[0],
        "seconds": round(time.time() - t0, 1),
    }
    write_json(HERE / "results.json", results)
    (HERE / "results.md").write_text(Report(results).markdown())
    bad = results["checks"]["failed"]
    print(f"wrote results; checks {results['checks']['n']}, failed {len(bad)}")
    for c in bad:
        print("  FAILED", c)


class Report:
    """results.md tables."""

    def __init__(self, r: dict) -> None:
        self.r = r

    @staticmethod
    def f(v, d=3) -> str:
        return "n/a" if v is None else f"{v:.{d}f}"

    def ci(self, b: dict, key: str) -> str:
        c = b["ci95"][key]
        return f"[{c['lo']:.3f}, {c['hi']:.3f}]"

    def table(self, t: str, attack: str) -> list[str]:
        a = self.r["windows"][t]["attacks"][attack]
        b = a["bootstrap"]
        lines = [
            f"#### {t} · {attack} (benign test {self.r['windows'][t]['n_benign_test']:,} vs {a['n_attack']:,} attack windows, {a['n_vehicles']} vehicles)",
            "",
            "| Score | Raw AUROC [95% CI] | Length-matched [CI] | Length × start matched [CI] | n ≥ 4 | Recall @ val p95 | Benign FPR @ p95 | Raw − length-only [CI] |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for s in SCORES:
            p = a["scores"][s]["auroc"]
            o = a["scores"][s]["operating"]["p95"]
            d = b["raw_minus_length_only_ci95"][s]
            lines.append(
                f"| {SCORE_NAMES[s]} | {self.f(p['raw'])} {self.ci(b, s + '|raw')} | {self.f(p['length_matched'])} {self.ci(b, s + '|length_matched')} "
                f"| {self.f(p['length_start_matched'])} {self.ci(b, s + '|length_start_matched')} | {self.f(p['n_ge_4'])} | {self.f(o['recall'])} | {self.f(o['benign_test_fpr'])} "
                f"| {p['raw'] - a['length_only']['raw']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] |"
            )
        lo = a["length_only"]
        lines.append(f"| Length only (−n) | {self.f(lo['raw'])} {self.ci(b, 'length_only|raw')} | 0.5 by construction | 0.5 | {self.f(lo['n_ge_4'])} | – | – | – |")
        lines.append("")
        return lines

    def ghost_table(self, t: str) -> list[str]:
        g = self.r["windows"][t]["attacks"]["GridSybil"]["ghost"]
        lines = [
            f"#### {t} · GridSybil ghost vs own-track ({g['n_ghost']:,} ghost / {g['n_own_track']:,} own-track windows, ghost share {g['ghost_share']:.3f}; negatives = all benign test)",
            "",
            "| Score | Ghost-only raw | Ghost-only length-matched | Ghost-only length × start | Own-track raw | Own-track length-matched | Own-track length × start |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in SCORES:
            go, ow = g["ghost_only"][s], g["own_track"][s]
            lines.append(f"| {SCORE_NAMES[s]} | {self.f(go['raw'])} | {self.f(go['length_matched'])} | {self.f(go['length_start_matched'])} | {self.f(ow['raw'])} | {self.f(ow['length_matched'])} | {self.f(ow['length_start_matched'])} |")
        lines.append(f"| Length only (−n) | {self.f(g['ghost_only']['length_only']['raw'])} | – | – | {self.f(g['own_track']['length_only']['raw'])} | – | – |")
        lines.append("")
        return lines

    def markdown(self) -> str:
        r = self.r
        sp = r["provenance"]["score_provenance"]
        fp = r["provenance"]["f2md_provenance"]
        out = [
            "# Simple baselines on the paper's one-class windows (T = 32 and T = 5)",
            "",
            "Reviewer request: non-deep baselines on the same windows and test sets as the paper, with the same controls. "
            "No model was trained beyond the fits below; every fit uses benign train only, every threshold benign val only, "
            "and all scores were written to `scores/` before any label was read (`score.py`, `f2md_windows.py`; labels only in "
            "`analyze.py`). Side analysis for the FLAIRS paper, not a thesis result (RULE 1); no split changed (RULE 3).",
            "",
            "## Data",
            "",
            "* T = 32: `src/data/encoder_input/all/T32_benign/` (benign train 502,773 / val 65,313 / test 60,142 windows + "
            "test_gridsybil / test_datareplay / test_dosrandom / test_dosdisruptive). T = 5: `all/T5_benign/` (same vehicle split).",
            "* Negatives for every attack = the full benign test split; positives = the attack's test split (as in the paper).",
            "",
            "## Definitions",
            "",
            f"* **Kinematic residual** (no fitting): for consecutive real rows i−1, i of a window with 0 < Δt ≤ {sp['residual']['max_gap_s']} s "
            "(Δt = exp(log_dtau) of row i, de-normalised; the receive-time gap to the previous message of the same link), "
            "r = ‖p_i − p_{i−1} − v_{i−1}·Δt‖ in metres with p = claimed position and v = claimed velocity, de-normalised with the "
            "input's benign-train mean / std; the definition of `audit/ghost_audit.LinkCoherence`. Window score = max and mean "
            "of r over its valid pairs. **Fill rule:** a window with no valid pair (1 real row, or every gap > 1.5 s) scores 0 "
            "(no evidence = the lowest possible score; such windows tie with each other).",
            f"* **kNN-5 distance**: mean Euclidean distance to the {sp['knn']['k']} nearest reference windows; features = the flattened "
            "normalised window (T × 13) with padding rows zero, no mask vector and no length feature (the zero padding still makes "
            f"short windows close to each other). Reference = {sp['reference']['size']:,} benign-train windows, "
            f"numpy `default_rng({sp['reference']['seed']}).choice(n_train, {sp['reference']['size']:,}, replace=False)` "
            "(ids in `scores/T<T>/reference_ids.npz`); brute force: 20 float32 candidates on "
            f"{sp['windows']['T32']['knn_device']}, re-ranked with float64 distances, checked against sklearn's float64 exact search on 300 val queries "
            f"(max |Δ| T32 {sp['windows']['T32']['knn_exactness_check']['max_abs_diff']:.2e}, T5 {sp['windows']['T5']['knn_exactness_check']['max_abs_diff']:.2e}).",
            f"* **Isolation Forest**: sklearn `IsolationForest({', '.join(f'{k}={v}' for k, v in sp['iforest'].items())})` fitted on the same "
            "reference windows and features; score = −`score_samples`.",
            f"* **F2MD plausibility** (variant `{fp['variant']}`, the repo's Table III reproduction `src/baselines/plausibility/`, "
            "CaTCh checks + ThresholdApp θ = 0.28125, unchanged): the stored outputs are aggregates only, so the detector was re-run "
            f"on all {fp['receiver_files']:,} raw receiver files (read only) and its per-message decision joined to each window's "
            "messages by (pseudonym, sender, message id, rcv_time to 1e-4 s); window = rows [kT, kT + n) of its prepared link. "
            f"Join: {fp['unmatched']} of {fp['rows']:,} prepared message rows unmatched; first-row claimed position equal to the "
            "window's own x for every window (checks). Window scores: share of flagged messages, and any flagged (0 / 1). The "
            "detector sees each receiver's full message history (its consistency checks use the previous message of the "
            "pseudonym, which may lie before the window); it uses no training data.",
            "* **Controls** (code of `other_rescore/common.py`): raw AUROC; length-matched AUROC = AUROC inside each exact n "
            "(number of real rows), weighted by the attack windows per stratum, strata with one class skipped; length × link-start "
            "matched = strata (n, window is the first crop of its link); n ≥ 4 = AUROC on windows with ≥ 4 real rows; "
            "vehicle-cluster bootstrap over the sender vehicle key, 1000 replicates, seed 20261205, percentile 95% CI; "
            "operating point = benign-val p95 of the score, alarm = score > threshold, recall on the attack test windows and "
            "realised benign test FPR; for binary / tied scores the realised FPR can be far from 5%.",
            "* **Ghost / own-track** (GridSybil): own-track = the link's pseudonym is the attacker's genuine k = 1 pseudonym "
            "(`audit/ghost_audit.GenuinePseudonyms.is_genuine`), ghost otherwise; T32 flags from `audit/ghost_flags_all_T32_benign.npz` "
            "(the id rule reproduces them, check), T5 from the same id rule. Negatives = all benign test windows.",
            "",
            "## Results",
            "",
        ]
        for t in r["windows"]:
            out.append(f"### {t}")
            out.append("")
            for attack in ATTACKS:
                out += self.table(t, attack)
            out += self.ghost_table(t)
            nv = r["windows"][t]["attacks"]
            out.append(
                "F2MD at its own decision rule (window alarm = any message flagged; benign val alarm rate "
                f"{nv['GridSybil']['scores']['f2md_max']['operating']['native_any_flag']['val_alarm_rate']:.3f}, benign test FPR "
                f"{nv['GridSybil']['scores']['f2md_max']['operating']['native_any_flag']['benign_test_fpr']:.3f}): recall "
                + ", ".join(f"{a} {nv[a]['scores']['f2md_max']['operating']['native_any_flag']['recall']:.3f}" for a in ATTACKS)
                + ". (When more than 5% of benign val windows have a flag, the val-p95 threshold of the 0 / 1 score is 1 and the "
                "rule score > threshold never alarms: recall 0 / FPR 0 in the table above.)"
            )
            out.append("")
            out.append(
                "Windows with no valid residual pair (score = fill 0): benign test "
                f"{nv['GridSybil']['no_valid_pair_share']['benign_test']:.3f}, "
                + ", ".join(f"{a} {nv[a]['no_valid_pair_share']['attack']:.3f}" for a in ATTACKS)
                + "."
            )
            out.append("")
            out.append(
                "F2MD message-level flag rate on the messages of these windows: benign test "
                f"{nv['GridSybil']['f2md_message_level']['benign_test']['flagged'] / nv['GridSybil']['f2md_message_level']['benign_test']['messages']:.3f}, "
                + ", ".join(f"{a} {nv[a]['f2md_message_level']['attack_test']['flagged'] / nv[a]['f2md_message_level']['attack_test']['messages']:.3f}" for a in ATTACKS)
                + "."
            )
            out.append("")
        ra = r["residual_pair_audit_T32"]
        out += [
            "## Sanity checks",
            "",
            f"* Length-only AUROC reproduces the paper at T32 (0.559 / 0.952 / 0.967 / 0.967) and T5 GridSybil (0.517); "
            f"{r['checks']['n']} checks in `results.json` → `checks`, {len(r['checks']['failed'])} failed.",
            f"* Pair-level residual medians at T32 (vs the audit's 0.19 m for k = 1 links and 11–13 m for ghosts): benign test "
            f"{ra['benign_test']['median_m']:.2f} m ({ra['benign_test']['share_gt_5m']:.3f} > 5 m), own-track {ra['gridsybil_own_track']['median_m']:.2f} m "
            f"({ra['gridsybil_own_track']['share_gt_5m']:.3f}), ghost {ra['gridsybil_ghost']['median_m']:.2f} m ({ra['gridsybil_ghost']['share_gt_5m']:.3f}).",
            "",
            "## Caveats",
            "",
            "* The F2MD per-message numbers of `src/runs/baselines/plausibility/summary.json` count every received BSM of each "
            "subset (all vehicles); the window numbers here use only the test vehicles' links, so they are not the paper's "
            "Table III figures.",
            "* The kinematic residual and F2MD use physics that GridSybil ghosts violate by construction (positions jump while "
            "the claimed velocity does not); the residual needs at least two real rows ≤ 1.5 s apart, so DataReplay / DoS "
            "windows (mostly 1–3 rows, F11) are largely scored by the fill value.",
            "* kNN and Isolation Forest see zero padding; their scores carry length information even though no length feature "
            "is given. The length-matched columns are the comparison that removes it.",
            "* One fixed reference subsample and one forest seed; no seed variation was run.",
            "",
            "## Provenance",
            "",
            f"* git HEAD `{r['provenance']['git_head']}` (working tree has uncommitted files; these scripts are new and uncommitted).",
            f"* Inputs: {', '.join(r['provenance']['inputs'].values())}; caches (gitignored) `src/data/cache/simple_baselines/T<T>/`.",
            f"* Reference subsample: {sp['reference']['size']:,} windows, seed {sp['reference']['seed']}; IsolationForest seed 0; bootstrap 1000 reps, seed 20261205.",
            f"* Versions: {json.dumps(sp['versions'])}; Python {r['provenance']['python']}.",
            f"* Runtime: scoring {sp['windows']['T32']['seconds']:.0f} s (T32) + {sp['windows']['T5']['seconds']:.0f} s (T5); F2MD join {fp['seconds']:.0f} s; analysis {r['provenance']['seconds']:.0f} s.",
            "",
            "Run order (repo root): `windows.py` (cache) → `score.py` → `f2md_windows.py` → `analyze.py`.",
            "",
        ]
        return "\n".join(out)


if __name__ == "__main__":
    main()
