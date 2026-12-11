"""Rebuilds the benign and GridSybil test windows of `all/T<T>_benign` with links keyed by (receiver, pseudonym) only.

Reviewer question: the paper keys a link by (receiver, sender pseudonym, true sender). The true sender is privileged
(GridSybil ghosts share the sentinel pseudonym 1 across attackers, F13). What happens with the grouping a real
receiver could do, (receiver, pseudonym)?

Three modes are built from the same prepared receiver files (`src/data/prepared_data/`, read only) with the same code:

* `true`: links keyed by (receiver, pseudonym, true sender), i.e. the `all/T<T>_benign` rule. This mode exists only to
  prove the builder: its windows must equal the stored `test` / `test_gridsybil` windows of `all/T<T>_benign` exactly
  (same ids, same x in float64, same mask). The check is asserted.
* `pseudo`: links keyed by (receiver, pseudonym). Messages of every kept sender that carry the same pseudonym at the
  same receiver are merged into one link, sorted by receive time (ties: sender id, then position in its old link),
  and log-Δτ is recomputed inside the new link: kept as stored where a message's predecessor is unchanged (its
  previous message in the old link), recomputed as log(max(Δ rcv_time, 1e-3)) from the stored receive times otherwise,
  missing (0 after normalisation) for the first message of the new link.
* `pseudo_all` (sensitivity): as `pseudo`, but the GridSybil messages of attackers of *every* split (train / val
  too) are merged into the pseudonym link before cropping, as a receiver would see them; windows holding no message
  of a test vehicle are then skipped. Benign messages are still test-vehicle only. The models scored here never saw an
  attack message in training (one-class / label-free, benign train only), so train / val attacker messages inside a
  test window do not leak labels; they do mean the attack windows are no longer test-vehicle-only.

Everything else is the T<T>_benign rule: crop stride T (non-overlapping, last window short), padding to T rows with a
prefix mask, the stored normalisation of `all/T<T>_benign/metadata.json` (not refitted), 4 decimals.

Message filter (evaluation hygiene, uses the true sender): only messages whose true sender is a *test* vehicle of
`all/T32_benign` (`metadata.json` split.vehicle_ids.test; T5 has the same split) and is either benign (code 0, never
an attacker in its scenario folder) or a GridSybil attacker (code 16) are kept, so no train / val sender and no other
attack class enters the test windows. A receiver could not apply this filter; it only keeps the test set clean.
Dropped messages that would have shared a pseudonym link with kept ones are counted. This filter is applied to the
messages before merging in `pseudo` (primary, as specified) and only to the windows after merging in `pseudo_all`.

Labels (pseudo mode): a window is attack (1) if any of its messages comes from a GridSybil attacker. Per window we
also record the number of distinct senders, whether it mixes benign and attacker messages, and ghost vs own-track
(own-track = the window's pseudonym is the genuine `k = 1` pseudonym of an attacker sender in it, the rule of
`audit/ghost_audit.GenuinePseudonyms`; ghost = any other pseudonym, e.g. the sentinel 1).

Outputs (gitignored, never under top-level data/): `src/data/cache/review_v3/pseudonym_only/T<T>/<mode>.npz` with ids,
x (float32), mask, per-window metadata and the per-message keys for the F2MD join; `build_summary.json` next to this
script (counts, checks, provenance).

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/pseudonym_only/build.py --windows 32 5
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PREPARED = REPO / "src" / "data" / "prepared_data"
INPUT_ROOT = REPO / "src" / "data" / "encoder_input" / "all"
CACHE_ROOT = REPO / "src" / "data" / "cache" / "review_v3" / "pseudonym_only"
PROTECTED = (REPO / "data").resolve()
N_FEATURES = 13
LOG_DTAU = 12
MIN_DTAU = 1e-3
DECIMALS = 4
BENIGN, GRID = 0, 16
TRACE_NAME = re.compile(r"^traceJSON-(\d+)-(\d+)-A(\d+)-")
MODES = ("true", "pseudo", "pseudo_all")


def safe_dir(path: Path) -> Path:
    """Creates `path`, refusing anything under the protected top-level `data/` tree (RULE 2)."""
    real = path.resolve()
    if real == PROTECTED or PROTECTED in real.parents:
        raise PermissionError(f"refusing to write under data/: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def is_genuine(pseudo: int, vehicle: int) -> bool:
    """True if `pseudo` is the vehicle's k = 1 pseudonym (rule of audit/ghost_audit.GenuinePseudonyms.pattern)."""
    m = 10 ** (len(str(vehicle)) + 2)
    return pseudo >= m and (pseudo % m) // 10 == vehicle and pseudo // m == 1


class Context:
    """Labels, attacker sets, test vehicles and normalisation, shared with the fork workers."""

    def __init__(self, windows: tuple[int, ...]) -> None:
        index = json.loads((PREPARED / "index.json").read_text())
        self.labels = {s: {int(v): int(c) for v, c in d.items()} for s, d in index["labels"].items()}
        self.metadata = {t: json.loads((INPUT_ROOT / f"T{t}_benign" / "metadata.json").read_text()) for t in windows}
        meta32 = json.loads((INPUT_ROOT / "T32_benign" / "metadata.json").read_text())
        self.test_vehicles = set(meta32["split"]["vehicle_ids"]["test"])
        for t, m in self.metadata.items():
            if set(m["split"]["vehicle_ids"]["test"]) != self.test_vehicles:
                raise ValueError(f"T{t}_benign has another test split than T32_benign")
            if m["settings"]["seq_len"] != t or m["settings"]["crop_stride"] != t:
                raise ValueError(f"T{t}_benign settings differ from the crop rule")
        self.mean = {t: np.asarray(m["normalisation"]["mean"], np.float64) for t, m in self.metadata.items()}
        self.std = {t: np.asarray(m["normalisation"]["std"], np.float64) for t, m in self.metadata.items()}
        self.windows = windows
        # attackers anywhere in a folder: index labels or the attack code of the vehicle's own trace file
        self.attackers: dict[str, set[int]] = {}
        for scenario, codes in self.labels.items():
            self.attackers[scenario] = {v for v, c in codes.items() if c not in (-1, BENIGN)}
        self.files = sorted(glob.glob(str(PREPARED / "*" / "*" / "traceJSON-*.json")))
        for f in self.files:
            mt = TRACE_NAME.match(Path(f).name)
            if int(mt.group(3)) != BENIGN:
                self.attackers.setdefault(Path(f).parts[-3], set()).add(int(mt.group(1)))

    def category(self, scenario: str, sender: int) -> str:
        code = self.labels.get(scenario, {}).get(sender, -1)
        if code == -1:
            return "unknown"
        if code == BENIGN:
            return "benign_attacker_sender" if sender in self.attackers.get(scenario, set()) else "benign"
        return "grid" if code == GRID else f"attack{code}"


_CTX: Context | None = None


def normalise(ctx: Context, t: int, x: np.ndarray) -> np.ndarray:
    """The T<T>_benign writer: z-score, missing -> 0, 4 decimals, -0.0 -> 0.0."""
    return np.round(np.nan_to_num((x - ctx.mean[t]) / ctx.std[t], nan=0.0), DECIMALS) + 0.0


def merge(links: list[dict]) -> dict:
    """One pseudonym link from several (pseudonym, sender) links of a receiver; log-Δτ recomputed where it changes."""
    rows, senders, pos, times, mids = [], [], [], [], []
    for link in links:
        n = len(link["x"])
        rows.append(link["x"])
        senders.append(np.full(n, link["sender"], np.int64))
        pos.append(np.arange(n))
        times.append(link["rcv_time"])
        mids.append(link["message_id"])
    x = np.concatenate(rows)
    sender, position = np.concatenate(senders), np.concatenate(pos)
    t, mid = np.concatenate(times), np.concatenate(mids)
    order = np.lexsort((position, sender, t))
    x, sender, position, t, mid = x[order].copy(), sender[order], position[order], t[order], mid[order]
    same_pred = np.r_[False, (sender[1:] == sender[:-1]) & (position[1:] == position[:-1] + 1)]
    recomputed = np.r_[np.nan, np.round(np.log(np.maximum(np.diff(t), MIN_DTAU)), DECIMALS)]  # prepared-file rounding
    changed = ~same_pred
    x[changed, LOG_DTAU] = recomputed[changed]
    return {"x": x, "sender": sender, "rcv_time": t, "message_id": mid, "n_dtau_recomputed": int(changed[1:].sum())}


def pseudo_windows(ctx, rf: str, pseudo: int, kept: list[dict], out: dict, mode: str, tallies: Counter) -> None:
    """Windows of one (receiver, pseudonym) link built from `kept`; windows without a test sender are skipped."""
    if len(kept) == 1:
        l = kept[0]
        merged = {"x": l["x"], "sender": np.full(len(l["x"]), l["sender"]), "rcv_time": l["rcv_time"],
                  "message_id": l["message_id"], "n_dtau_recomputed": 0}
    else:
        merged = merge(kept)
        tallies[f"{mode}:merged_links"] += 1
        tallies[f"{mode}:merged_messages"] += len(merged["x"])
        tallies[f"{mode}:dtau_recomputed"] += merged["n_dtau_recomputed"]
    cat_of = {l["sender"]: l["cat"] for l in kept}
    test_of = {l["sender"]: l["in_test"] for l in kept}
    for t in ctx.windows:
        xn = normalise(ctx, t, merged["x"])
        for k, start in enumerate(range(0, len(xn), t)):
            sl = slice(start, start + t)
            snd = merged["sender"][sl]
            uniq = tuple(sorted(set(int(s) for s in snd)))
            n_test = int(sum(test_of[int(s)] for s in snd))
            if n_test == 0:
                tallies[f"{mode}:T{t}:windows_without_test_sender_skipped"] += 1
                continue
            attackers = [s for s in uniq if cat_of[s] == "grid"]
            out[t][mode].append(
                {
                    "id": f"{rf}#{pseudo}#{k}",
                    "x": xn[sl],
                    "k": k,
                    "senders": uniq,
                    "msg_sender": snd,
                    "msg_id": merged["message_id"][sl],
                    "msg_rcv": merged["rcv_time"][sl],
                    "label": int(bool(attackers)),
                    "has_benign": any(cat_of[s] == "benign" for s in uniq),
                    "own_track": bool(attackers) and any(is_genuine(pseudo, s) for s in attackers),
                    "single_sender_id": f"{rf}#{pseudo}-{uniq[0]}#{k}" if len(kept) == 1 else "",
                    "n_test_msgs": n_test,
                }
            )


def process(path: str) -> dict:
    """Windows of one prepared receiver file in both modes, plus collision tallies."""
    ctx = _CTX
    rec = json.loads(Path(path).read_text())
    scenario = rec["run"].split("/", 1)[0]
    group = scenario.rsplit("_", 1)[1]
    rf = str(Path(path).relative_to(PREPARED))
    by_pseudo: dict[int, list[dict]] = {}
    tallies = Counter()
    for link in rec["links"]:
        sender = int(link["sender"])
        n = len(link["x"])
        if n == 0:
            continue
        cat = ctx.category(scenario, sender)
        in_test = f"{group}:{sender}" in ctx.test_vehicles
        x = np.asarray(link["x"], np.float64).reshape(-1, N_FEATURES)  # null -> nan
        entry = {
            "sender": sender,
            "pseudo": int(link["sender_pseudo"]),
            "cat": cat,
            "keep": in_test and cat in ("benign", "grid"),
            "in_test": in_test,
            "x": x,
            "rcv_time": np.asarray(link["rcv_time"], np.float64),
            "message_id": np.asarray(link["message_id"], np.int64),
        }
        by_pseudo.setdefault(entry["pseudo"], []).append(entry)
    out = {t: {m: [] for m in MODES} for t in ctx.windows}
    for pseudo, links in by_pseudo.items():
        kept = [l for l in links if l["keep"]]
        dropped = [l for l in links if not l["keep"]]
        if len(links) > 1:
            tallies["pseudonyms_with_several_senders_all"] += 1
            tallies[f"multi_sender_pseudonym_categories:{'+'.join(sorted({l['cat'] for l in links}))}"] += 1
            tallies[f"scenario:{scenario}:pseudonyms_with_several_senders_all"] += 1
        if kept and dropped:
            tallies["kept_pseudonyms_sharing_with_dropped"] += 1
            for l in dropped:
                why = "train_val_sender" if not l["in_test"] else l["cat"]
                tallies[f"dropped_messages_in_kept_pseudonym:{why}"] += len(l["x"])
        if not kept:
            continue
        cats = {l["cat"] for l in kept}
        if len(kept) > 1:
            tallies["kept_pseudonyms_with_several_kept_senders"] += 1
            tallies[f"kept_multi:{scenario}:{'+'.join(sorted(cats))}"] += 1
        # true mode: every kept link on its own (the all/T<T>_benign rule)
        for l in kept:
            for t in ctx.windows:
                xn = normalise(ctx, t, l["x"])
                for k, start in enumerate(range(0, len(xn), t)):
                    sl = slice(start, start + t)
                    out[t]["true"].append(
                        {
                            "id": f"{rf}#{l['pseudo']}-{l['sender']}#{k}",
                            "x": xn[sl],
                            "k": k,
                            "senders": (l["sender"],),
                            "msg_sender": np.full(len(xn[sl]), l["sender"]),
                            "msg_id": l["message_id"][sl],
                            "msg_rcv": l["rcv_time"][sl],
                            "label": int(l["cat"] == "grid"),
                            "has_benign": l["cat"] == "benign",
                            "own_track": l["cat"] == "grid" and is_genuine(l["pseudo"], l["sender"]),
                            "single_sender_id": f"{rf}#{l['pseudo']}-{l['sender']}#{k}",
                            "n_test_msgs": len(xn[sl]),
                        }
                    )
        # pseudo mode: kept links of one pseudonym merged (test senders only)
        pseudo_windows(ctx, rf, pseudo, kept, out, "pseudo", tallies)
        # pseudo_all mode (sensitivity): GridSybil attackers of every split merged, windows with a test sender kept
        kept_all = [l for l in links if l["keep"] or l["cat"] == "grid"]
        pseudo_windows(ctx, rf, pseudo, kept_all, out, "pseudo_all", tallies)
    return {"windows": out, "tallies": tallies, "scenario": scenario}


class WindowTable:
    """Collected windows of one (T, mode) as arrays."""

    def __init__(self, t: int, rows: list[dict], group_of_file) -> None:
        self.t = t
        n = len(rows)
        self.ids = np.asarray([r["id"] for r in rows])
        self.x = np.zeros((n, t, N_FEATURES), np.float32)
        self.x64 = np.zeros((n, t, N_FEATURES), np.float64)
        self.mask = np.zeros((n, t), bool)
        for i, r in enumerate(rows):
            m = len(r["x"])
            self.x64[i, :m] = r["x"]
            self.mask[i, :m] = True
        self.x[:] = self.x64
        self.n = self.mask.sum(1).astype(np.int64)
        self.k = np.asarray([r["k"] for r in rows], np.int64)
        self.label = np.asarray([r["label"] for r in rows], np.int8)
        self.has_benign = np.asarray([r["has_benign"] for r in rows], bool)
        self.own_track = np.asarray([r["own_track"] for r in rows], bool)
        self.n_senders = np.asarray([len(r["senders"]) for r in rows], np.int64)
        groups = [group_of_file(r["id"]) for r in rows]
        self.senders = np.asarray([";".join(f"{g}:{s}" for s in r["senders"]) for r, g in zip(rows, groups)])
        self.single_sender_id = np.asarray([r["single_sender_id"] for r in rows])
        self.n_test_msgs = np.asarray([r["n_test_msgs"] for r in rows], np.int64)
        lens = np.asarray([len(r["msg_sender"]) for r in rows], np.int64)
        self.msg_window = np.repeat(np.arange(n), lens)
        self.msg_sender = np.concatenate([r["msg_sender"] for r in rows]).astype(np.int64)
        self.msg_id = np.concatenate([r["msg_id"] for r in rows]).astype(np.int64)
        self.msg_rcv = np.concatenate([r["msg_rcv"] for r in rows]).astype(np.float64)
        if not np.array_equal(lens, self.n):
            raise AssertionError("message rows != window rows")

    def save(self, path: Path) -> None:
        np.savez(
            path, ids=self.ids, x=self.x, mask=self.mask, n=self.n, k=self.k, label=self.label,
            has_benign=self.has_benign, own_track=self.own_track, n_senders=self.n_senders, senders=self.senders,
            single_sender_id=self.single_sender_id, n_test_msgs=self.n_test_msgs, msg_window=self.msg_window, msg_sender=self.msg_sender,
            msg_id=self.msg_id, msg_rcv=self.msg_rcv,
        )


def _read_shard(path: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    windows = json.loads(Path(path).read_text())["windows"]
    return [w["id"] for w in windows], np.asarray([w["x"] for w in windows], np.float64), np.asarray(
        [w["mask"] for w in windows], bool
    )


def stored_windows(t: int, split: str, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ids, x (float64 as parsed from the JSON text) and mask of a stored all/T<T>_benign split."""
    files = sorted(p for p in glob.glob(str(INPUT_ROOT / f"T{t}_benign" / split / "b*" / "part-*.json"))
                   if not p.endswith("_info.json"))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        parts = pool.map(_read_shard, files)
    return (np.asarray([i for p in parts for i in p[0]]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]))


def compare_true_mode(t: int, table: WindowTable, workers: int) -> dict:
    """The true-key rebuild must equal stored test + test_gridsybil exactly (ids, float64 x, mask)."""
    report = {}
    for split, lab in (("test", 0), ("test_gridsybil", 1)):
        ids, x, mask = stored_windows(t, split, workers)
        pos = {i: k for k, i in enumerate(table.ids)}
        mine = np.asarray([pos.get(i, -1) for i in ids])
        sel = table.label == lab
        report[split] = {
            "stored_windows": int(len(ids)),
            "rebuilt_windows": int(sel.sum()),
            "missing_in_rebuild": int((mine < 0).sum()),
            "extra_in_rebuild": int(len(set(table.ids[sel]) - set(ids.tolist()))),
        }
        ok = mine >= 0
        report[split]["x_identical_float64"] = bool(np.array_equal(table.x64[mine[ok]], x[ok]))
        report[split]["mask_identical"] = bool(np.array_equal(table.mask[mine[ok]], mask[ok]))
        report[split]["max_abs_diff"] = float(np.abs(table.x64[mine[ok]] - x[ok]).max())
        report[split]["labels_consistent"] = bool((table.label[mine[ok]] == lab).all())
        if not (report[split]["missing_in_rebuild"] == report[split]["extra_in_rebuild"] == 0
                and report[split]["x_identical_float64"] and report[split]["mask_identical"]
                and report[split]["labels_consistent"]):
            raise AssertionError(f"T{t} true-key rebuild differs from stored {split}: {report[split]}")
    return report


def compare_benign(t: int, true: WindowTable, pseudo: WindowTable) -> dict:
    """Benign pseudonym-only windows vs the true-key ones: same windows, byte-identical x."""
    pos = {i: k for k, i in enumerate(true.ids)}
    ben = np.flatnonzero(pseudo.label == 0)
    single = pseudo.single_sender_id[ben] != ""
    match = np.asarray([pos.get(i, -1) for i in pseudo.single_sender_id[ben]])
    found = match >= 0
    identical = bool(np.array_equal(pseudo.x64[ben[found]], true.x64[match[found]])) and bool(
        np.array_equal(pseudo.mask[ben[found]], true.mask[match[found]]))
    true_benign = int((true.label == 0).sum())
    rep = {
        "benign_windows_pseudo": int(len(ben)),
        "benign_windows_true": true_benign,
        "benign_from_single_sender_link": int(single.sum()),
        "matched_to_true_key_window": int(found.sum()),
        "x_and_mask_byte_identical": identical,
        "benign_windows_with_several_senders": int((pseudo.n_senders[ben] > 1).sum()),
        "true_benign_windows_absorbed_into_attack_windows": true_benign - int(found.sum()),
    }
    rep["assert_passed"] = (rep["benign_windows_pseudo"] == true_benign == rep["matched_to_true_key_window"]
                            and identical)
    if not rep["assert_passed"]:
        print(f"WARNING T{t}: benign windows changed: {rep}", flush=True)
    return rep


def window_stats(tab: WindowTable) -> dict:
    out = {}
    for name, sel in (("benign", tab.label == 0), ("gridsybil", tab.label == 1)):
        s = sel.sum()
        out[name] = {
            "windows": int(s),
            "messages": int(tab.n[sel].sum()),
            "mixed_sender_windows": int((tab.n_senders[sel] > 1).sum()),
            "mixed_sender_share": float((tab.n_senders[sel] > 1).mean()) if s else None,
            "mixed_label_windows": int((tab.has_benign[sel] & (tab.label[sel] == 1)).sum()),
            "windows_1_3_rows": int((tab.n[sel] <= 3).sum()),
            "full_windows": int((tab.n[sel] == tab.t).sum()),
            "windows_with_non_test_messages": int((tab.n_test_msgs[sel] < tab.n[sel]).sum()),
            "messages_from_non_test_senders": int((tab.n[sel] - tab.n_test_msgs[sel]).sum()),
        }
        if name == "gridsybil":
            out[name]["own_track_windows"] = int(tab.own_track[sel].sum())
            out[name]["ghost_windows"] = int((~tab.own_track[sel]).sum())
            out[name]["mixed_label_share"] = float((tab.has_benign[sel]).mean()) if s else None
            ns = tab.n_senders[sel & ~tab.own_track]
            out[name]["ghost_senders_per_window"] = {"mean": float(ns.mean()), "max": int(ns.max()),
                                                     "share_gt1": float((ns > 1).mean())}
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    global _CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[32, 5])
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    windows = tuple(args.windows)
    _CTX = Context(windows)
    print(f"{len(_CTX.files):,} prepared files; {len(_CTX.test_vehicles)} test vehicles", flush=True)
    rows = {t: {m: [] for m in MODES} for t in windows}
    tallies = Counter()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap(process, _CTX.files, chunksize=16), 1):
            for t in windows:
                for m in MODES:
                    rows[t][m].extend(res["windows"][t][m])
            tallies.update(res["tallies"])
            if i % 4000 == 0:
                print(f"  {i:,}/{len(_CTX.files):,} files ({time.time() - t0:.0f}s)", flush=True)
    print(f"read all files ({time.time() - t0:.0f}s)", flush=True)
    summary = {
        "script": "baselinepaper/08-flairs/analysis/review_v3/pseudonym_only/build.py",
        "rule": __doc__.split("Outputs")[0].strip(),
        "tallies": dict(sorted(tallies.items())),
        "windows": {},
    }
    group_of_file = lambda wid: wid.split("/", 1)[0].rsplit("_", 1)[1]  # noqa: E731
    for t in windows:
        folder = safe_dir(CACHE_ROOT / f"T{t}")
        tabs = {m: WindowTable(t, rows[t][m], group_of_file) for m in MODES}
        rows[t] = None
        entry = {m: window_stats(tabs[m]) for m in MODES}
        entry["check_true_vs_stored"] = compare_true_mode(t, tabs["true"], args.workers)
        entry["check_benign_pseudo_vs_true"] = compare_benign(t, tabs["true"], tabs["pseudo"])
        entry["check_benign_pseudo_all_vs_true"] = compare_benign(t, tabs["true"], tabs["pseudo_all"])
        for m in MODES:
            tabs[m].save(folder / f"{m}.npz")
            entry[f"{m}_npz_sha256"] = sha256(folder / f"{m}.npz")
        summary["windows"][f"T{t}"] = entry
        print(f"T{t}: {json.dumps(entry, indent=None)[:1500]}", flush=True)
        del tabs
    summary["provenance"] = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "prepared_index_sha256": sha256(PREPARED / "index.json"),
        "metadata_sha256": {f"T{t}": sha256(INPUT_ROOT / f"T{t}_benign" / "metadata.json") for t in windows},
        "cache_dir": str(CACHE_ROOT.relative_to(REPO)),
        "seconds": round(time.time() - t0, 1),
    }
    (HERE / "build_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
