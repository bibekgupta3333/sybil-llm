"""Cross-family near-copy audit (F14) on the splits actually used at T <= 32 (reviewer question 3).

The four families of a scenario group replay the same traffic. Within a group the split key is
``<group>:<sender vehicle>``, so the same vehicle id lands in one split across families. GridSybil_0709 is a separate
re-simulation (2025) with different vehicle ids, so a GridSybil_0709 car can be a near-copy of a car with another id
in the other 0709 families, and the two ids can fall in different splits.

Rule (the F14 rule of ``docs/plan/research-plan.md``): a test track A (one sender vehicle in one family and run) has a
near-copy when some train track B of another family of the same group and time window has

* a start time within ``start_s`` (1 s) and a start position within ``start_m`` (10 m) of A's,
* a time overlap covering at least ``min_cover`` (0.5) of A's samples, and
* a median position gap over that overlap of at most ``gap_m`` (3 m; the 1 m variant is also reported).

A relaxed variant (start within 30 s / 200 m, cover >= 0.3, same gap thresholds) is reported as a sensitivity check;
the earlier F14 figure for the T24 split (2.5-5.9% within 1 m, 8-10% within 3 m) is closer to the relaxed variant.

"Near-full copy" = cover >= 0.9 and median gap <= 1 m. Tracks are true positions from the raw ground truth, using only
messages sent under the vehicle's own (k = 1) pseudonym (GridSybil_0709's ground truth also lists the ghost
messages). "Train track" = a (family, sender) pair that contributes windows to that input's train split; "test track"
= one that contributes benign windows to its test split (plus, for the supervised input, GridSybil attacker tracks).

Outputs: ``f14_flags_<input>__<rule>.npz`` (benign test window ids with flags) and ``parts/f14.json``.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import audit_lib as lib
from ghost_audit import GenuinePseudonyms

INPUTS = {
    "all_T32_benign": ("all/T32_benign", "train", ["test"]),
    "all_T32_benign_grid": ("all/T32_benign_grid", "train", ["test"]),
}


@dataclass
class Rule:
    start_s: float = 1.0
    start_m: float = 10.0
    min_cover: float = 0.5
    gap_m: float = 3.0
    strict_gap_m: float = 1.0
    full_cover: float = 0.9


class TrackStore:
    """True trajectories per (scenario, run window, sender) from the cached ground truth (k = 1 pseudonym only)."""

    def __init__(self, runs: list[str]):
        lib.build_ground_truth_cache(runs)
        self.tracks: dict[tuple[str, str, int], np.ndarray] = {}
        for run in runs:
            scenario, folder = run.split("/")
            window = "_".join(folder.split("_")[1:3])
            a = lib.GroundTruthRun(run).arrays
            keep = np.fromiter(
                (GenuinePseudonyms.is_genuine(int(p), int(s)) for p, s in zip(a["pseudo"], a["sender"])), bool, len(a["pseudo"])
            )
            order = np.lexsort((a["t"][keep], a["sender"][keep]))
            s = a["sender"][keep][order]
            t, x, y = a["t"][keep][order], a["x"][keep][order], a["y"][keep][order]
            cuts = np.flatnonzero(np.diff(s)) + 1
            for idx in np.split(np.arange(len(s)), cuts):
                if len(idx):
                    tt = t[idx]
                    ok = np.concatenate(([True], np.diff(tt) > 1e-6))
                    self.tracks[(scenario, window, int(s[idx[0]]))] = np.stack([tt[ok], x[idx][ok], y[idx][ok]], 1)

    def run_window(self, run: str) -> str:
        return "_".join(run.split("/")[1].split("_")[1:3])


class NearCopyFinder:
    """Finds, for each query track, the best-matching track among a candidate set of another family."""

    def __init__(self, store: TrackStore, rule: Rule):
        self.store = store
        self.rule = rule

    def match(self, query: tuple[str, str, int], candidates: list[tuple[str, str, int]]) -> dict | None:
        a = self.store.tracks.get(query)
        if a is None:
            return None
        best = None
        for key in candidates:
            b = self.store.tracks[key]
            if abs(b[0, 0] - a[0, 0]) > self.rule.start_s or np.hypot(*(b[0, 1:] - a[0, 1:])) > self.rule.start_m:
                continue
            inside = (a[:, 0] >= b[0, 0]) & (a[:, 0] <= b[-1, 0])
            cover = inside.mean()
            if cover < self.rule.min_cover:
                continue
            bx = np.interp(a[inside, 0], b[:, 0], b[:, 1])
            by = np.interp(a[inside, 0], b[:, 0], b[:, 2])
            gap = float(np.median(np.hypot(a[inside, 1] - bx, a[inside, 2] - by)))
            if best is None or gap < best["gap_m"]:
                best = {"match": key, "cover": float(cover), "gap_m": gap}
        return best


class SplitAudit:
    """Runs the near-copy search for one input and its train / test tracks."""

    def __init__(
        self, name: str, input_name: str, train_split: str, test_splits: list[str], store: TrackStore, rule: Rule, rule_name: str
    ):
        self.name, self.input_name, self.rule_name = name, input_name, rule_name
        self.train_split, self.test_splits = train_split, test_splits
        self.store, self.rule = store, rule
        self.finder = NearCopyFinder(store, rule)
        self.reader = lib.InfoReader(input_name)

    def _tracks(self, splits: list[str]) -> tuple[dict, dict]:
        tracks, windows = defaultdict(lambda: {"label": None, "windows": 0}), defaultdict(list)
        for split in splits:
            for w in self.reader.windows(split):
                key = (w["scenario"], self.store.run_window(w["run"]), int(w["sender"]))
                tracks[key]["label"] = w["label_name"]
                tracks[key]["windows"] += 1
                windows[key].append(w["id"])
        return dict(tracks), dict(windows)

    def run(self) -> dict:
        train, _ = self._tracks([self.train_split])
        test, test_windows = self._tracks(self.test_splits)
        index = defaultdict(list)  # (group, run window) -> train tracks sorted by start time
        for key in train:
            if key in self.store.tracks:
                index[(key[0].split("_")[1], key[1])].append(key)
        starts = {g: np.asarray([self.store.tracks[k][0, 0] for k in v]) for g, v in index.items()}
        results = {}
        for key, meta in test.items():
            group = key[0].split("_")[1]
            pool, t0 = index.get((group, key[1]), []), starts.get((group, key[1]))
            if key not in self.store.tracks or t0 is None:
                results[key] = None
                continue
            near = np.flatnonzero(np.abs(t0 - self.store.tracks[key][0, 0]) <= self.rule.start_s)
            cands = [pool[i] for i in near if pool[i][0] != key[0]]
            results[key] = self.finder.match(key, cands)
        return self.summarise(test, test_windows, results)

    def summarise(self, test, test_windows, results) -> dict:
        r = self.rule

        def flags(res):
            if res is None:
                return False, False, False
            return res["gap_m"] <= r.gap_m, res["gap_m"] <= r.strict_gap_m, res["gap_m"] <= r.strict_gap_m and res["cover"] >= r.full_cover

        by = defaultdict(lambda: {"tracks": 0, "windows": 0, "3m": [0, 0], "1m": [0, 0], "near_full": [0, 0], "no_ground_truth": 0})
        ids, f3, f1, ffull, labels, scen, gaps, cover, match = [], [], [], [], [], [], [], [], []
        for key, meta in test.items():
            res = results.get(key)
            a3, a1, af = flags(res)
            cell = by[(key[0], meta["label"])]
            cell["tracks"] += 1
            cell["windows"] += meta["windows"]
            cell["no_ground_truth"] += key not in self.store.tracks
            for name, flag in (("3m", a3), ("1m", a1), ("near_full", af)):
                cell[name][0] += flag
                cell[name][1] += meta["windows"] if flag else 0
            for wid in test_windows[key]:
                ids.append(wid)
                f3.append(a3)
                f1.append(a1)
                ffull.append(af)
                labels.append(meta["label"])
                scen.append(key[0])
                gaps.append(res["gap_m"] if res else np.nan)
                cover.append(res["cover"] if res else np.nan)
                match.append("|".join(map(str, res["match"])) if res else "")
        out_path = os.path.join(lib.AUDIT_DIR, f"f14_flags_{self.name}__{self.rule_name}.npz")
        np.savez_compressed(
            out_path,
            ids=np.asarray(ids),
            label_name=np.asarray(labels),
            scenario=np.asarray(scen),
            near_copy_3m=np.asarray(f3, bool),
            near_copy_1m=np.asarray(f1, bool),
            near_full_copy=np.asarray(ffull, bool),
            best_gap_m=np.asarray(gaps, np.float32),
            best_cover=np.asarray(cover, np.float32),
            best_match=np.asarray(match),
        )
        table = {}
        for (scenario, label), c in sorted(by.items()):
            table[f"{scenario}|{label}"] = {
                "test_tracks": c["tracks"],
                "test_windows": c["windows"],
                "tracks_without_ground_truth": c["no_ground_truth"],
                **{
                    f"near_copy_{k}": {
                        "tracks": c[k][0],
                        "track_share": c[k][0] / max(c["tracks"], 1),
                        "windows": c[k][1],
                        "window_share": c[k][1] / max(c["windows"], 1),
                    }
                    for k in ("3m", "1m", "near_full")
                },
            }
        f3a, f1a, lab = np.asarray(f3), np.asarray(f1), np.asarray(labels)
        benign = lab == "Benign"
        return {
            "input": self.input_name,
            "train_split": self.train_split,
            "test_splits": self.test_splits,
            "flags_file": os.path.relpath(out_path, lib.REPO),
            "benign_test_windows": int(benign.sum()),
            "benign_test_windows_near_copy_3m": int((f3a & benign).sum()),
            "benign_test_windows_near_copy_1m": int((f1a & benign).sum()),
            "by_scenario_and_label": table,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    runs = lib.raw_runs()
    store = TrackStore(runs)
    rules = {"strict": Rule(), "relaxed": Rule(start_s=30.0, start_m=200.0, min_cover=0.3)}
    result = {"method": __doc__, "rules": {k: v.__dict__ for k, v in rules.items()}, "inputs": {}}
    for rule_name, rule in rules.items():
        for name, (input_name, train_split, test_splits) in INPUTS.items():
            audit = SplitAudit(name, input_name, train_split, test_splits, store, rule, rule_name)
            result["inputs"][f"{name}__{rule_name}"] = audit.run()
            print(name, rule_name, {k: v for k, v in result["inputs"][f"{name}__{rule_name}"].items() if k.startswith("benign")})
    lib.write_json(os.path.join(lib.PARTS_DIR, "f14.json"), result)


if __name__ == "__main__":
    main()
