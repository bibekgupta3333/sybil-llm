"""F2MD plausibility checks re-run under the perturbations, per raw receiver stream, joined to the perturbed windows.

The repo's F2MD reproduction (`src/baselines/plausibility/`, variant `catch` = CaTCh checks + ThresholdApp
θ = 0.28125, unchanged; the detector of `simple_baselines/f2md_windows.py`) is a function of one receiver's message
stream: every check uses the message itself, the receiver's own GPS, and the node table keyed by the broadcast
pseudonym (previous message of the same pseudonym, other pseudonyms for the intersection check). It can therefore be
re-run honestly on a perturbed stream:

* rotation: every message of a benign sender's link (sender code 0 in `index.json`, never an attacker in its
  scenario folder: the pipeline's benign rule, applied to *all* senders of the stream, not only test vehicles) gets
  the pseudonym of its piece (`robust_common.perturb_rows`, the same hash draws as the window pipeline, so the same
  cut points); piece j > 0 of pseudonym p becomes the new integer -(p * 4096 + j). Old pseudonyms stay in the
  receiver's node table until evicted, as in F2MD. Attack senders keep their pseudonyms.
* packet loss: every received message of the stream (all senders) is removed with probability p (same draws as the
  window pipeline for messages that are rows of a prepared link; the 2 stream messages without a prepared row of the
  whole dataset get a draw from their own key).

The raw stream is read from `data/VeReMi-Dataset/` (read only, RULE 2), mapped to prepared link rows by
(pseudonym, sender, message id, rcv_time rounded to 1e-4 s) as in `f2md_windows.py`, perturbed, detected, and the
per-message flags are summed per perturbed window (windows re-built exactly as `robust_common.WindowBuilder`). Under
rotation the attack windows' inputs are unchanged but their F2MD flags may change (the node table holds the rotated
benign pseudonyms), so all test windows are re-scored.

Writes `scores/<condition tag>/f2md_T<T>.npz` (ids, n, n_flagged). Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/robustness/f2md_perturbed.py [--tags ...] [--workers 8]
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from robust_common import (
    PREPARED,
    REPO,
    SCORES,
    WINDOWS,
    Condition,
    LinkTable,
    condition_from_tag,
    f2md_pseudo,
    key_hash,
    perturb_rows,
    safe_dir,
    salt_of,
    uniform,
    LOSSES,
)

sys.path.insert(0, str(REPO))
from src.baselines.plausibility.config import HEADLINE_VARIANT, VARIANTS  # noqa: E402
from src.baselines.plausibility.detector import ThresholdDetector  # noqa: E402
from src.baselines.plausibility.parser import RunIndex, TraceReader  # noqa: E402

RAW = REPO / "data" / "VeReMi-Dataset"
TRACE_NAME = re.compile(r"^traceJSON-(\d+)-(\d+)-A(\d+)-")
DEFAULT_TAGS = ["clean"] + [f"{n}_s0" for n in ("rot_k2", "rot_k5", "rot_k10", "rot_k30", "rot_k300", "rot_geo10")] + [f"{n}_s{s}" for n in LOSSES for s in (0, 1, 2)]

_G: dict = {}


def _init(test_links: dict, benign: dict, tags: list[str]) -> None:
    _G["test_links"] = test_links
    _G["benign"] = benign
    _G["conds"] = [condition_from_tag(t) for t in tags]
    _G["det"] = ThresholdDetector(VARIANTS[HEADLINE_VARIANT])
    _G["index"] = {}


def benign_senders() -> dict[str, set[int]]:
    """Scenario folder -> benign sender ids (code 0 in index.json and never an attacker in the folder)."""
    index = json.load(open(PREPARED / "index.json"))
    out = {}
    for scenario, codes in index["labels"].items():
        attackers = {int(v) for v, c in codes.items() if int(c) not in (-1, 0)}
        for p in (PREPARED / scenario).glob("*/traceJSON-*.json"):
            m = TRACE_NAME.match(p.name)
            if int(m.group(3)) != 0:
                attackers.add(int(m.group(1)))
        out[scenario] = {int(v) for v, c in codes.items() if int(c) == 0} - attackers
    return out


def _job(rel: str) -> dict:
    raw_path = RAW / rel
    run_dir = str(raw_path.parent)
    if run_dir not in _G["index"]:
        _G["index"] = {run_dir: RunIndex.scan(raw_path.parent)}
    stream = TraceReader(_G["index"][run_dir]).read(raw_path)
    prep = json.load(open(PREPARED / rel))
    scenario = rel.split("/", 1)[0]
    benign = _G["benign"].get(scenario, set())
    # prepared rows, grouped by link
    lk_hash, lk_len, lk_rot, lk_meta, row_keys = [], [], [], [], []
    for link in prep["links"]:
        p, s = int(link["sender_pseudo"]), int(link["sender"])
        key = f"{rel}#{p}-{s}"
        lk_hash.append(key_hash(key))
        lk_len.append(len(link["message_id"]))
        lk_rot.append(s in benign)
        lk_meta.append((key, p, s, _G["test_links"].get(key)))
        row_keys.extend((p, s, int(m), round(float(t), 4)) for m, t in zip(link["message_id"], link["rcv_time"]))
    lens = np.asarray(lk_len, np.int64)
    row_link = np.repeat(np.arange(len(lens)), lens)
    offsets = np.r_[0, np.cumsum(lens)]
    row_idx = np.arange(len(row_link)) - offsets[:-1][row_link]
    row_hash = np.asarray(lk_hash, np.uint64)[row_link]
    row_rot = np.asarray(lk_rot, bool)[row_link]
    pos_of = {k: i for i, k in enumerate(row_keys)}
    s_row = np.asarray([pos_of.get((int(stream.pseudo[i]), int(stream.sender[i]), int(stream.message_id[i]), round(float(stream.rcv_time[i]), 4)), -1) for i in range(len(stream))], np.int64)
    unmatched = s_row < 0
    um_hash = np.asarray([key_hash(f"{rel}|{int(stream.pseudo[i])}|{int(stream.sender[i])}|{int(stream.message_id[i])}") for i in np.flatnonzero(unmatched)], np.uint64)
    # map prepared row -> stream index (every prepared row appears once in the stream)
    row_stream = np.full(len(row_keys), -1, np.int64)
    row_stream[s_row[~unmatched]] = np.flatnonzero(~unmatched)
    out = {"rel": rel, "messages": len(stream), "unmatched_stream": int(unmatched.sum()), "rows_without_stream": int((row_stream < 0).sum()), "windows": {}}
    test_link_ids = [i for i, m in enumerate(lk_meta) if m[3] is not None]
    for cond in _G["conds"]:
        keep_r, piece_r = perturb_rows(cond, row_hash, row_idx, lens[row_link], row_rot)
        keep_s = np.ones(len(stream), bool)
        pseudo_s = stream.pseudo.copy()
        keep_s[s_row[~unmatched]] = keep_r[s_row[~unmatched]]
        if cond.kind == "loss" and unmatched.any():
            keep_s[unmatched] = uniform(um_hash, np.zeros(len(um_hash), np.uint64), salt_of(cond.name, cond.seed)) >= LOSSES[cond.name]
        if cond.kind == "rotation":
            mi = np.flatnonzero(~unmatched)
            pr = piece_r[s_row[mi]]
            ch = pr > 0
            pseudo_s[mi[ch]] = [f2md_pseudo(int(p), int(j)) for p, j in zip(stream.pseudo[mi[ch]], pr[ch])]
        sel = np.flatnonzero(keep_s)
        sub = dataclasses.replace(stream, **{f.name: getattr(stream, f.name)[sel] for f in dataclasses.fields(stream) if isinstance(getattr(stream, f.name), np.ndarray)})
        sub.pseudo = pseudo_s[sel]
        flags_sub = _G["det"].detect(sub).flagged if len(sel) else np.zeros(0, bool)
        flag_s = np.zeros(len(stream), bool)
        flag_s[sel] = flags_sub
        res = {t: [] for t in WINDOWS}
        for li in test_link_ids:
            key, p, s, split = lk_meta[li]
            a, b = offsets[li], offsets[li + 1]
            kr, pc = keep_r[a:b], piece_r[a:b]
            idx = np.flatnonzero(kr)
            if len(idx) == 0:
                continue
            fl = flag_s[row_stream[a:b][idx]]
            pcs = pc[idx]
            seg_start = np.r_[True, pcs[1:] != pcs[:-1]]
            seg_id = np.cumsum(seg_start) - 1
            seg_first = np.flatnonzero(seg_start)
            pos = np.arange(len(idx)) - seg_first[seg_id]
            for t in WINDOWS:
                crop = pos // t
                wkey = seg_id * 100000 + crop
                _, first, inv = np.unique(wkey, return_index=True, return_inverse=True)
                nf = np.bincount(inv, weights=fl.astype(float)).astype(np.int64)
                nn = np.bincount(inv)
                for w, f0 in enumerate(first):
                    j = int(pcs[f0])
                    ps = f"{p}r{j}" if j > 0 else str(p)
                    res[t].append((f"{rel}#{ps}-{s}#{int(crop[f0])}", int(nn[w]), int(nf[w])))
        out["windows"][cond.tag] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prov", default="f2md_provenance.json", help="provenance file name under scores/")
    ap.add_argument("--limit", type=int, default=0, help="first N files only (smoke test; nothing written)")
    a = ap.parse_args()
    t0 = time.time()
    links = LinkTable.load()
    test_links = {f"{links.rf[i]}#{links.pseudo[i]}-{links.sender[i]}": str(links.split[i]) for i in range(links.n_links)}
    benign = benign_senders()
    files = sorted(str(Path(p).relative_to(PREPARED)) for p in glob.glob(str(PREPARED / "*" / "*" / "traceJSON-*.json")))
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} receiver files, {len(a.tags)} conditions", flush=True)
    acc = {tag: {t: [] for t in WINDOWS} for tag in a.tags}
    tot = {"messages": 0, "unmatched_stream": 0, "rows_without_stream": 0}
    with Pool(a.workers, initializer=_init, initargs=(test_links, benign, a.tags)) as pool:
        for k, res in enumerate(pool.imap_unordered(_job, files, chunksize=4), 1):
            for tag, per in res["windows"].items():
                for t in WINDOWS:
                    acc[tag][t].extend(per[t])
            for key in tot:
                tot[key] += res[key]
            if k % 1000 == 0:
                print(f"  {k}/{len(files)} files ({time.time() - t0:.0f}s)", flush=True)
    if a.limit:
        print({tag: {t: len(v) for t, v in per.items()} for tag, per in acc.items()}, tot)
        return
    for tag in a.tags:
        for t in WINDOWS:
            r = acc[tag][t]
            ids = np.asarray([x[0] for x in r])
            if len(set(ids.tolist())) != len(ids):
                raise ValueError(f"{tag} T{t}: duplicate window ids")
            np.savez_compressed(safe_dir(SCORES / tag) / f"f2md_T{t}.npz", ids=ids.astype("S"), n=np.asarray([x[1] for x in r], np.int32), n_flagged=np.asarray([x[2] for x in r], np.int32))
    meta = {"variant": HEADLINE_VARIANT, "tags": a.tags, "files": len(files), **tot, "seconds": round(time.time() - t0, 1), "workers": a.workers}
    (safe_dir(SCORES) / a.prov).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
