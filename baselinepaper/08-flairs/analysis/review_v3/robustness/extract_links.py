"""Extracts the test links of the paper's one-class inputs from `src/data/prepared_data/` and proves the re-build.

The needed links = the tracks (window id up to its last `#`) of every window of the benign `test` split and the four
`test_<attack>` splits of `all/T32_benign` (read from the `simple_baselines` npz cache of those splits). Every
prepared receiver file is read (read only); links in the needed set are kept with their raw rows.

Reproduction check (written to `parts/extract_check.json`): the clean condition re-built by `common.WindowBuilder`
must give, for T = 32 and T = 5 and every split, exactly the cached window ids, masks and x (float32, bit-equal), and
the log_dtau recomputed from rcv_time must equal the prepared value on (almost) every non-first row.

Run from the repo root:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/review_v3/robustness/extract_links.py
"""

from __future__ import annotations

import glob
import json
import time
from multiprocessing import Pool

import numpy as np

from robust_common import (
    HERE,
    LOG_DTAU,
    PREPARED,
    SB_CACHE,
    SPLITS,
    WINDOWS,
    Condition,
    LinkTable,
    Normaliser,
    WindowBuilder,
    recompute_log_dtau,
    safe_dir,
    write_json,
)

_NEEDED: dict[str, str] = {}


def _init(needed: dict[str, str]) -> None:
    global _NEEDED
    _NEEDED = needed


def _read(rel: str) -> list[tuple]:
    rec = json.load(open(PREPARED / rel))
    out = []
    for link in rec["links"]:
        key = f"{rel}#{link['sender_pseudo']}-{link['sender']}"
        split = _NEEDED.get(key)
        if split is None:
            continue
        x = np.array(link["x"], dtype=np.float64).reshape(-1, 13)
        out.append((rel, int(link["sender_pseudo"]), int(link["sender"]), split, x,
                    np.asarray(link["rcv_time"], np.float64), np.asarray(link["message_id"], np.int64)))
    return out


def cached(window: int, split: str) -> dict:
    z = np.load(SB_CACHE / f"T{window}" / f"{split}.npz", allow_pickle=False)
    return {"ids": z["ids"].astype(str), "x": z["x"], "mask": z["mask"]}


def main() -> None:
    t0 = time.time()
    needed: dict[str, str] = {}
    tracks_t5: dict[str, str] = {}
    for split in SPLITS:
        for i in cached(32, split)["ids"]:
            needed[i.rpartition("#")[0]] = split
        for i in cached(5, split)["ids"]:
            tracks_t5[i.rpartition("#")[0]] = split
    assert needed == tracks_t5, "T32 and T5 test windows come from different links"
    print(f"{len(needed):,} needed links ({time.time() - t0:.0f}s)", flush=True)
    files = sorted(str(__import__("pathlib").Path(p).relative_to(PREPARED)) for p in glob.glob(str(PREPARED / "*" / "*" / "traceJSON-*.json")))
    rows = []
    with Pool(10, initializer=_init, initargs=(needed,)) as pool:
        for k, res in enumerate(pool.imap_unordered(_read, files, chunksize=16), 1):
            rows.extend(res)
            if k % 4000 == 0:
                print(f"  {k}/{len(files)} files ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    keys = [f"{r[0]}#{r[1]}-{r[2]}" for r in rows]
    assert len(set(keys)) == len(keys) == len(needed), (len(set(keys)), len(keys), len(needed))
    lens = np.asarray([len(r[4]) for r in rows])
    links = LinkTable(
        rf=np.asarray([r[0] for r in rows]), pseudo=np.asarray([r[1] for r in rows], np.int64),
        sender=np.asarray([r[2] for r in rows], np.int64), split=np.asarray([r[3] for r in rows]),
        offset=np.r_[0, np.cumsum(lens)], x=np.concatenate([r[4] for r in rows]),
        rcv_time=np.concatenate([r[5] for r in rows]), message_id=np.concatenate([r[6] for r in rows]))
    links.save()
    print(f"saved {links.n_links:,} links, {len(links.x):,} rows ({time.time() - t0:.0f}s)", flush=True)

    check = {"links": links.n_links, "rows": int(len(links.x)), "links_per_split": {s: int((links.split == s).sum()) for s in SPLITS}}
    starts = np.zeros(len(links.x), bool)
    starts[links.offset[:-1]] = True
    rec = recompute_log_dtau(links.rcv_time, starts)
    stored = links.x[:, LOG_DTAU]
    ok = ~starts
    diff = np.abs(rec[ok] - stored[ok])
    check["log_dtau_recompute"] = {
        "first_rows_nan_stored": bool(np.isnan(stored[starts]).all()),
        "non_first_rows": int(ok.sum()),
        "exact_equal": int((diff == 0).sum()),
        "max_abs_diff": float(diff.max()),
        "rows_abs_diff_gt_1e-4": int((diff > 1.0001e-4).sum()),
    }
    builder = WindowBuilder(links)
    rows_clean = builder.perturbed_rows(Condition("clean"))
    for t in WINDOWS:
        w = builder.build(Condition("clean"), t, Normaliser(t), rows_clean)
        for split in SPLITS:
            c = cached(t, split)
            m = w.split == split
            pos = {i: k for k, i in enumerate(w.ids[m])}
            same_ids = set(pos) == set(c["ids"].tolist()) and len(pos) == len(c["ids"])
            order = np.asarray([pos[i] for i in c["ids"]]) if same_ids else None
            entry = {"windows_cached": int(len(c["ids"])), "windows_rebuilt": int(m.sum()), "same_ids": bool(same_ids)}
            if same_ids:
                xr, mr = w.x[m][order], w.mask[m][order]
                entry["mask_equal"] = bool(np.array_equal(mr, c["mask"]))
                entry["x_bit_equal_windows"] = int(np.all(xr == c["x"], axis=(1, 2)).sum())
                entry["x_max_abs_diff"] = float(np.abs(xr - c["x"]).max())
            check[f"T{t}/{split}"] = entry
            print(f"T{t} {split}: {entry}", flush=True)
    check["seconds"] = round(time.time() - t0, 1)
    write_json(safe_dir(HERE / "parts") / "extract_check.json", check)


if __name__ == "__main__":
    main()
