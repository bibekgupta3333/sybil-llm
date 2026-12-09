"""GridSybil ghost vs. own-track audit (F13) and link-formation audit (reviewer questions 1 and 2).

Definitions:

* the *genuine pseudonym* of a GridSybil attacker = the ``k = 1`` pseudonym of its pseudonym pattern, the only one
  benign vehicles use (validated against ground truth and the attacker's own GPS log, see ``GenuinePseudonyms``);
* a GridSybil window (label 16) is *own-track* when its link's ``sender_pseudo`` equals the attacker's genuine
  pseudonym (the attacker's real beacons: claimed position = true position), and a *ghost* window otherwise
  (fabricated Sybil identities: the shared pseudonym 1 or the attacker's extra pseudonyms);
* a window *depends on the sender id for its grouping* when, in its receiver file, the same ``sender_pseudo`` was
  heard from more than one sender vehicle (a pseudonym-only receiver would merge those messages into one link).

Outputs: ``ghost_flags_<input>.npz`` (per GridSybil window of each test split) and ``parts/ghost.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

import audit_lib as lib

INPUTS = {
    "all_T32_benign": ("all/T32_benign", ["test_gridsybil"]),
    "all_T32_benign_grid": ("all/T32_benign_grid", ["test"]),
    "benign_gridsybil_T64": ("benign_gridsybil/T64", ["test"]),
    "benign_gridsybil_T48_benign": ("benign_gridsybil/T48_benign", ["test_gridsybil"]),
}
GRID_SCENARIOS = ("GridSybil_0709", "GridSybil_1416")


class GenuinePseudonyms:
    """Genuine pseudonym per (run, attacker): the first pseudonym of the vehicle's own pseudonym sequence.

    VeReMi-Extension pseudonyms follow ``p = k * 10 ** (len(str(v)) + 2) + 10 * v + d`` for vehicle ``v``: benign
    vehicles only ever use ``k = 1``; a GridSybil attacker additionally broadcasts ``k = 2, 3, ...`` and the shared
    sentinel ``1``. The rule "genuine = the ``k = 1`` pseudonym" is validated three ways (all reported):

    * ground truth (GridSybil_1416 only): the ground-truth file records exactly one pseudonym per attacker and it is
      the ``k = 1`` one; received ``k = 1`` messages have claimed position = true position, all others do not;
    * own GPS (both groups): per attacker and pseudonym, the median gap between claimed positions (prepared links, all
      receivers, up to ``per_pair`` sampled) and the attacker's own position log (raw type-2 rows of its own trace
      file, interpolated at the receive time); the ``k = 1`` pseudonym should have the smallest gap with the same
      distribution in both groups (GPS noise only);
    * no pseudonym outside the pattern (other than ``1``) is used by an attacker.

    The ground-truth file is not usable in GridSybil_0709 (the 2025 re-simulation): it records each message exactly
    as claimed (same pseudonym, same position), so it has 1 + k pseudonyms per attacker.
    """

    def __init__(self, per_pair: int = 200, seed: int = 0):
        self.per_pair = per_pair
        self.rng = np.random.default_rng(seed)
        self.runs = [r for s in GRID_SCENARIOS for r in lib.raw_runs(s)]
        lib.build_ground_truth_cache(self.runs)
        self.attackers: dict[str, set[int]] = {}
        self.gap: dict[str, dict[int, dict[int, float]]] = {}
        for run in self.runs:
            self._gps_gaps(run)

    @staticmethod
    def pattern(p: int, v: int) -> tuple[bool, int]:
        """(p follows the vehicle's pseudonym pattern, its index k)."""
        m = 10 ** (len(str(v)) + 2)
        return p >= m and (p % m) // 10 == v, p // m

    @classmethod
    def is_genuine(cls, p: int, v: int) -> bool:
        ok, k = cls.pattern(p, v)
        return ok and k == 1

    @staticmethod
    def _own_gps(run: str) -> dict[int, np.ndarray]:
        out = {}
        for path in glob.glob(os.path.join(lib.RAW_DIR, run, "traceJSON-*-A16-*.json")):
            vehicle = int(os.path.basename(path).split("-")[1])
            rows = []
            with open(path) as handle:
                for line in handle:
                    if '"type":2' not in line[:12]:
                        continue
                    r = json.loads(line)
                    rows.append((r["rcvTime"], r["pos"][0], r["pos"][1]))
            out[vehicle] = np.asarray(sorted(rows), np.float64)
        return out

    def _gps_gaps(self, run: str) -> None:
        own = self._own_gps(run)
        self.attackers[run] = set(own)
        claims: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        for path in glob.glob(os.path.join(lib.PREPARED_DIR, run, "traceJSON-*.json")):
            with open(path) as handle:
                links = json.load(handle)["links"]
            for link in links:
                s = int(link["sender"])
                if s not in own:
                    continue
                xy = np.asarray([row[:2] for row in link["x"]], np.float64)
                t = np.asarray(link["rcv_time"], np.float64)
                claims[(s, int(link["sender_pseudo"]))].append(np.column_stack([t, xy]))
        gaps: dict[int, dict[int, float]] = defaultdict(dict)
        for (s, p), parts in claims.items():
            c = np.concatenate(parts)
            if len(c) > self.per_pair:
                c = c[self.rng.choice(len(c), self.per_pair, replace=False)]
            g = own[s]
            c = c[(c[:, 0] >= g[0, 0]) & (c[:, 0] <= g[-1, 0])]
            if len(c) == 0:
                continue
            gx = np.interp(c[:, 0], g[:, 0], g[:, 1])
            gy = np.interp(c[:, 0], g[:, 0], g[:, 2])
            gaps[s][p] = float(np.median(np.hypot(c[:, 1] - gx, c[:, 2] - gy)))
        self.gap[run] = gaps

    def _ground_truth_messages(self, run: str, files: int = 150) -> dict:
        """Claimed vs. true position of received attacker messages (only meaningful where ground truth is genuine)."""
        gt = lib.GroundTruthRun(run).arrays
        true = dict(zip(gt["message_id"].tolist(), zip(gt["x"].tolist(), gt["y"].tolist())))
        paths = sorted(glob.glob(os.path.join(lib.RAW_DIR, run, "traceJSON-*.json")))
        picked = self.rng.choice(len(paths), min(files, len(paths)), replace=False)
        dist = {"own_k1": [], "ghost_sentinel_1": [], "ghost_k_ge_2": []}
        for i in picked:
            with open(paths[i]) as handle:
                for line in handle:
                    if '"type":3' not in line[:12]:
                        continue
                    r = json.loads(line)
                    s, p = r["sender"], r["senderPseudo"]
                    if s not in self.attackers[run] or r["messageID"] not in true:
                        continue
                    kind = "own_k1" if self.is_genuine(p, s) else ("ghost_sentinel_1" if p == 1 else "ghost_k_ge_2")
                    tx, ty = true[r["messageID"]]
                    dist[kind].append(float(np.hypot(r["pos"][0] - tx, r["pos"][1] - ty)))
        return {
            k: {
                "messages": len(v),
                "median_m": float(np.median(v)) if v else None,
                "share_within_1m": float(np.mean(np.asarray(v) < 1.0)) if v else None,
            }
            for k, v in dist.items()
        } | {"receiver_files_sampled": int(len(picked))}

    def check(self) -> dict:
        out = {"rule": "genuine = k = 1 pseudonym of the vehicle's pattern", "claims_sampled_per_pair": self.per_pair, "runs": {}}
        for run in self.runs:
            gaps = self.gap[run]
            gt = lib.GroundTruthRun(run).genuine_pseudonyms()
            heard = [s for s in self.attackers[run] if gaps.get(s)]
            with_k1 = [s for s in heard if any(self.is_genuine(p, s) for p in gaps[s])]
            k1_gap = [next(g for p, g in gaps[s].items() if self.is_genuine(p, s)) for s in with_k1]
            k1_min = [s for s in with_k1 if min(gaps[s], key=gaps[s].get) == next(p for p in gaps[s] if self.is_genuine(p, s))]
            ghost_gap = [g for s in heard for p, g in gaps[s].items() if not self.is_genuine(p, s)]
            off_pattern = sum(1 for s in heard for p in gaps[s] if p != 1 and not self.pattern(p, s)[0])
            gt_k1 = sum(1 for s in self.attackers[run] if len(gt.get(s, ())) == 1 and self.is_genuine(next(iter(gt[s])), s))
            entry = {
                "attackers": len(self.attackers[run]),
                "attackers_heard": len(heard),
                "attackers_heard_with_k1_pseudonym": len(with_k1),
                "k1_has_smallest_gps_gap": len(k1_min),
                "k1_gps_gap_m_p50_p95_max": [round(float(np.percentile(k1_gap, q)), 3) for q in (50, 95, 100)],
                "ghost_pseudonym_gps_gap_m_p1_p5_p50": [round(float(np.percentile(ghost_gap, q)), 3) for q in (1, 5, 50)],
                "off_pattern_pseudonyms": int(off_pattern),
                "ground_truth_one_pseudonym_and_it_is_k1": int(gt_k1),
                "ground_truth_attackers_with_several_pseudonyms": int(sum(len(gt.get(s, ())) > 1 for s in self.attackers[run])),
            }
            if run.startswith("GridSybil_1416"):
                entry["ground_truth_message_check"] = self._ground_truth_messages(run)
            out["runs"][run] = entry
        return out

    def genuine(self, run: str, sender: int) -> int | None:
        """The genuine pseudonym of an attacker (None for a non-attacker)."""
        if sender not in self.attackers.get(run, ()):
            return None
        m = 10 ** (len(str(sender)) + 2)
        return m + 10 * sender + self._suffix(run, sender)

    def _suffix(self, run: str, sender: int) -> int:
        for p in self.gap[run].get(sender, {}):
            if self.is_genuine(p, sender):
                return p % 10
        return 2 if "_0709" in run else 5


class PseudonymSharing:
    """Per receiver file of the GridSybil folders: how many sender vehicles used each pseudonym (prepared data)."""

    def __init__(self):
        self.senders: dict[tuple[str, int], set[int]] = defaultdict(set)
        self.spans: dict[tuple[str, int, int], tuple[float, float, int]] = {}
        for scenario in GRID_SCENARIOS:
            for path in glob.glob(os.path.join(lib.PREPARED_DIR, scenario, "*", "traceJSON-*.json")):
                rel = os.path.relpath(path, lib.PREPARED_DIR)
                with open(path) as handle:
                    links = json.load(handle)["links"]
                for link in links:
                    key = (rel, int(link["sender_pseudo"]))
                    self.senders[key].add(int(link["sender"]))
                    t = link["rcv_time"]
                    self.spans[(rel, int(link["sender_pseudo"]), int(link["sender"]))] = (t[0], t[-1], len(t))

    def n_senders(self, receiver_file: str, pseudo: int) -> int:
        return len(self.senders.get((receiver_file, pseudo), ()))

    def interleaves(self, receiver_file: str, pseudo: int, sender: int) -> bool:
        """True when another sender's link with the same pseudonym overlaps this link in time at this receiver."""
        a0, a1, _ = self.spans[(receiver_file, pseudo, sender)]
        for other in self.senders[(receiver_file, pseudo)]:
            if other == sender:
                continue
            b0, b1, _ = self.spans[(receiver_file, pseudo, other)]
            if b0 <= a1 and a0 <= b1:
                return True
        return False

    def summary(self) -> dict:
        multi = {k: v for k, v in self.senders.items() if len(v) > 1}
        return {
            "receiver_pseudonym_pairs": len(self.senders),
            "pairs_with_more_than_one_sender": len(multi),
            "pseudonyms_of_those_pairs": dict(Counter(k[1] for k in multi).most_common(5)),
            "senders_per_shared_pair_p50_p90_max": [
                float(np.percentile([len(v) for v in multi.values()], q)) for q in (50, 90, 100)
            ]
            if multi
            else [],
        }


class LinkCoherence:
    """Kinematic coherence of links per kind, as grouped by the pipeline and as a pseudonym-only receiver would.

    For consecutive messages of a link (gap <= 1.5 s) the residual |Δ claimed position - claimed velocity * Δt| is
    computed. Kinds: benign, GridSybil own-track (k = 1), ghost k >= 2, ghost sentinel 1 grouped per true sender (the
    pipeline's links) and sentinel-1 messages merged per receiver by pseudonym only (what a real receiver would see).
    """

    def __init__(self, files_per_folder: int = 300, seed: int = 0):
        self.files_per_folder = files_per_folder
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _residuals(t: np.ndarray, xy: np.ndarray, v: np.ndarray) -> np.ndarray:
        order = np.argsort(t, kind="stable")
        t, xy, v = t[order], xy[order], v[order]
        dt = np.diff(t)
        ok = (dt > 0) & (dt <= 1.5)
        res = np.hypot(*(xy[1:] - xy[:-1] - v[:-1] * dt[:, None]).T)
        return res[ok]

    def run(self) -> dict:
        acc = defaultdict(list)
        for scenario in GRID_SCENARIOS:
            paths = sorted(glob.glob(os.path.join(lib.PREPARED_DIR, scenario, "*", "traceJSON-*.json")))
            for i in self.rng.choice(len(paths), min(self.files_per_folder, len(paths)), replace=False):
                with open(paths[i]) as handle:
                    links = json.load(handle)["links"]
                merged = []
                for link in links:
                    x = np.asarray([row[:6] for row in link["x"]], np.float64)
                    t = np.asarray(link["rcv_time"], np.float64)
                    s, p = int(link["sender"]), int(link["sender_pseudo"])
                    if p == 1:
                        kind = "ghost_sentinel_1_per_sender"
                        merged.append((t, x))
                    elif GenuinePseudonyms.is_genuine(p, s):
                        kind = "k1_pseudonym (benign or own-track)"
                    else:
                        kind = "ghost_k_ge_2"
                    acc[kind].append(self._residuals(t, x[:, :2], x[:, 4:6]))
                if merged:
                    t = np.concatenate([m[0] for m in merged])
                    x = np.concatenate([m[1] for m in merged])
                    acc["ghost_sentinel_1_merged_by_pseudonym"].append(self._residuals(t, x[:, :2], x[:, 4:6]))
        out = {}
        for kind, parts in acc.items():
            r = np.concatenate(parts) if parts else np.zeros(0)
            out[kind] = {
                "pairs": int(len(r)),
                "median_residual_m": float(np.median(r)) if len(r) else None,
                "share_residual_gt_5m": float(np.mean(r > 5)) if len(r) else None,
            }
        return out


class GhostFlagger:
    """Flags every GridSybil window of the chosen test splits as ghost / own-track and sender-id dependent."""

    def __init__(self, genuine: GenuinePseudonyms, sharing: PseudonymSharing):
        self.genuine = genuine
        self.sharing = sharing

    def flag_input(self, name: str, input_name: str, splits: list[str]) -> dict:
        reader = lib.InfoReader(input_name)
        rows = []
        for split in splits:
            for w in reader.windows(split):
                if w.get("label_name") != "GridSybil":
                    continue
                rows.append((split, w))
        ids, split_arr, ghost, pseudo1, own, unknown, dep, inter, n_msg, k_idx, scen = ([] for _ in range(11))
        for split, w in rows:
            sender = int(w["sender"])
            is_own = GenuinePseudonyms.is_genuine(int(w["sender_pseudo"]), sender)
            p = int(w["sender_pseudo"])
            ids.append(w["id"])
            split_arr.append(split)
            unknown.append(sender not in self.genuine.attackers.get(w["run"], ()))
            own.append(is_own)
            ghost.append(not is_own)
            pseudo1.append(p == 1)
            n_send = self.sharing.n_senders(w["receiver_file"], p)
            dep.append(n_send > 1)
            inter.append(n_send > 1 and self.sharing.interleaves(w["receiver_file"], p, int(w["sender"])))
            n_msg.append(int(w["n_messages"]))
            k_idx.append(int(w["link_window_index"]))
            scen.append(w["scenario"])
        arrays = {
            "ids": np.asarray(ids),
            "split": np.asarray(split_arr),
            "scenario": np.asarray(scen),
            "ghost": np.asarray(ghost, bool),
            "own_track": np.asarray(own, bool),
            "pseudo1": np.asarray(pseudo1, bool),
            "no_own_trace_file": np.asarray(unknown, bool),
            "sender_id_dependent": np.asarray(dep, bool),
            "sender_id_dependent_interleaved": np.asarray(inter, bool),
            "n_messages": np.asarray(n_msg, np.int32),
            "link_window_index": np.asarray(k_idx, np.int32),
        }
        out_path = os.path.join(lib.AUDIT_DIR, f"ghost_flags_{name}.npz")
        np.savez_compressed(out_path, **arrays)
        return self.summarise(name, input_name, splits, arrays, out_path)

    @staticmethod
    def summarise(name, input_name, splits, a, out_path) -> dict:
        n = len(a["ids"])

        def share(mask, base=None):
            base = np.ones(n, bool) if base is None else base
            return {"n": int((mask & base).sum()), "of": int(base.sum()), "share": float((mask & base).sum() / max(base.sum(), 1))}

        per_scenario = {}
        for s in sorted(set(a["scenario"].tolist())):
            b = a["scenario"] == s
            per_scenario[s] = {
                "windows": int(b.sum()),
                "ghost": share(a["ghost"], b),
                "ghost_pseudo1": share(a["ghost"] & a["pseudo1"], b),
                "ghost_other_pseudonym": share(a["ghost"] & ~a["pseudo1"], b),
                "own_track": share(a["own_track"], b),
                "sender_id_dependent": share(a["sender_id_dependent"], b),
            }
        per_bin = {}
        bins = np.asarray([lib.n_bin(int(v)) for v in a["n_messages"]])
        for b in ("1", "2", "3", ">=4"):
            m = bins == b
            per_bin[b] = {"windows": int(m.sum()), "ghost": share(a["ghost"], m), "own_track": share(a["own_track"], m)}
        messages = int(a["n_messages"].sum())
        return {
            "input": input_name,
            "splits": splits,
            "flags_file": os.path.relpath(out_path, lib.REPO),
            "gridsybil_windows": n,
            "ghost": share(a["ghost"]),
            "ghost_pseudo1": share(a["ghost"] & a["pseudo1"]),
            "ghost_other_pseudonym": share(a["ghost"] & ~a["pseudo1"]),
            "own_track": share(a["own_track"]),
            "sender_without_own_A16_trace_file": share(a["no_own_trace_file"]),
            "message_weighted": {
                "ghost": float(a["n_messages"][a["ghost"]].sum() / max(messages, 1)),
                "own_track": float(a["n_messages"][a["own_track"]].sum() / max(messages, 1)),
            },
            "sender_id_dependent": share(a["sender_id_dependent"]),
            "sender_id_dependent_interleaved": share(a["sender_id_dependent_interleaved"]),
            "sender_id_dependent_among_ghost": share(a["sender_id_dependent"], a["ghost"]),
            "sender_id_dependent_among_own_track": share(a["sender_id_dependent"], a["own_track"]),
            "per_scenario": per_scenario,
            "per_n_messages": per_bin,
        }


class BenignSharing:
    """Pseudonym sharing among benign windows (control): benign links whose pseudonym another sender also used."""

    def __init__(self, sharing: PseudonymSharing):
        self.sharing = sharing

    def run(self) -> dict:
        reader = lib.InfoReader("all/T32_benign_grid")
        n = dep = 0
        for w in reader.windows("test"):
            if w["label"] != 0 or not w["scenario"].startswith("GridSybil"):
                continue
            n += 1
            dep += self.sharing.n_senders(w["receiver_file"], int(w["sender_pseudo"])) > 1
        return {"benign_test_windows_in_gridsybil_folders": n, "sender_id_dependent": dep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    genuine = GenuinePseudonyms()
    sharing = PseudonymSharing()
    result = {
        "method": __doc__,
        "genuine_pseudonym_check": genuine.check(),
        "pseudonym_sharing_gridsybil_folders": sharing.summary(),
        "benign_control": BenignSharing(sharing).run(),
        "link_coherence": LinkCoherence().run(),
        "inputs": {},
    }
    flagger = GhostFlagger(genuine, sharing)
    for name, (input_name, splits) in INPUTS.items():
        result["inputs"][name] = flagger.flag_input(name, input_name, splits)
        print(name, json.dumps({k: result["inputs"][name][k] for k in ("gridsybil_windows", "ghost", "own_track")}), flush=True)
    lib.write_json(os.path.join(lib.PARTS_DIR, "ghost.json"), result)


if __name__ == "__main__":
    main()
