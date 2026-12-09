"""Link-start audit at T = 32 (reviewer question 4).

For each class (benign, GridSybil, DataReplay, DoSRandom, DoSDisruptive) and n_messages bin (1, 2, 3, >=4):

* share of windows whose first row is the first message of its link (``link_window_index == 0``);
* share of windows whose row-0 ``log_dtau`` is missing. In ``src/data/prepared_data`` only the first message of a
  link has no Δτ (``null``; asserted by the input builders), and the encoder inputs store it as 0 (= the train mean)
  with no flag. The script measures it two ways: from the window index (exact) and from the stored row-0 value
  (``log_dtau == 0.0``), which also shows how often a genuine Δτ is stored as exactly 0 (ambiguity);
* share of windows that hold the whole link (first and only window of the link).

Inputs: ``all/T32_benign`` (benign train / val / test + the four attack test splits) and ``all/T32_benign_grid``
(test). GridSybil rows are also split into ghost / own-track with ``ghost_flags_<input>.npz``.

Output: ``parts/link_start.json``.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict

import numpy as np

import audit_lib as lib

LOG_DTAU = 12
JOBS = {
    "all_T32_benign": (
        "all/T32_benign",
        ["train", "val", "test", "test_gridsybil", "test_datareplay", "test_dosrandom", "test_dosdisruptive"],
    ),
    "all_T32_benign_grid": ("all/T32_benign_grid", ["test"]),
}
CLASS_OF_SPLIT = {
    "test_gridsybil": "GridSybil",
    "test_datareplay": "DataReplaySybil",
    "test_dosrandom": "DoSRandomSybil",
    "test_dosdisruptive": "DoSDisruptiveSybil",
}


class LinkStartAudit:
    """Counts link starts, missing row-0 Δτ and whole-link windows for one input."""

    def __init__(self, name: str, input_name: str, splits: list[str], read_features: bool):
        self.name = name
        self.reader = lib.InfoReader(input_name)
        self.input_name = input_name
        self.splits = splits
        self.read_features = read_features
        ghost_path = os.path.join(lib.AUDIT_DIR, f"ghost_flags_{name}.npz")
        self.ghost: dict[str, str] = {}
        if os.path.exists(ghost_path):
            with np.load(ghost_path) as z:
                self.ghost = {i: ("ghost" if g else "own_track") for i, g in zip(z["ids"].tolist(), z["ghost"].tolist())}

    def run(self) -> dict:
        out = {}
        for split in self.splits:
            windows = list(self.reader.windows(split))
            per_link = Counter((w["receiver_file"], w["sender_pseudo"], w["sender"]) for w in windows)
            row0 = {}
            if self.read_features:
                row0 = {wid: (v, n) for wid, v, n in self.reader.first_rows(split, LOG_DTAU)}
            cells = defaultdict(lambda: Counter())
            for w in windows:
                cls = w["label_name"]
                groups = [cls]
                if cls == "GridSybil" and w["id"] in self.ghost:
                    groups.append(f"GridSybil:{self.ghost[w['id']]}")
                start = w["link_window_index"] == 0
                whole = start and per_link[(w["receiver_file"], w["sender_pseudo"], w["sender"])] == 1
                for g in groups:
                    for b in (lib.n_bin(int(w["n_messages"])), "all"):
                        c = cells[(g, b)]
                        c["windows"] += 1
                        c["first_row_is_link_start"] += start
                        c["whole_link"] += whole
                        if w["id"] in row0:
                            value, n_real = row0[w["id"]]
                            c["checked_row0"] += 1
                            c["row0_log_dtau_stored_0"] += value == 0.0
                            c["row0_stored_0_but_not_link_start"] += (value == 0.0) and not start
                            c["n_real_rows_mismatch"] += n_real != int(w["n_messages"])
            table = {}
            for (g, b), c in sorted(cells.items()):
                n = c["windows"]
                entry = {
                    "windows": n,
                    "share_first_row_is_link_start": c["first_row_is_link_start"] / n,
                    "share_row0_dtau_missing": c["first_row_is_link_start"] / n,
                    "share_whole_link": c["whole_link"] / n,
                }
                if c["checked_row0"]:
                    entry |= {
                        "share_row0_log_dtau_stored_as_0": c["row0_log_dtau_stored_0"] / c["checked_row0"],
                        "row0_stored_0_but_not_link_start": int(c["row0_stored_0_but_not_link_start"]),
                        "n_real_rows_mismatch": int(c["n_real_rows_mismatch"]),
                    }
                table.setdefault(g, {})[b] = entry
            out[split] = table
            print(self.name, split, {g: round(v["all"]["share_first_row_is_link_start"], 4) for g, v in table.items()}, flush=True)
        return {"input": self.input_name, "splits": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-features", action="store_true", help="skip reading feature shards (row-0 value check)")
    args = parser.parse_args()
    result = {"method": __doc__, "inputs": {}}
    for name, (input_name, splits) in JOBS.items():
        result["inputs"][name] = LinkStartAudit(name, input_name, splits, not args.no_features).run()
    lib.write_json(os.path.join(lib.PARTS_DIR, "link_start.json"), result)


if __name__ == "__main__":
    main()
