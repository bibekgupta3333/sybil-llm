"""Shared helpers for the FLAIRS data-validity audit (read-only on every input).

The audit answers reviewer questions about the GridSybil labels (ghost vs. the attacker's own track), how links are
formed, cross-family near-copies (F14) and link starts. Everything here only reads:

* ``data/VeReMi-Dataset/`` (raw ground truth, protected by RULE 2, read only),
* ``src/data/prepared_data/`` and ``src/data/encoder_input/`` (window info shards),
* score files written by other runs.

Parsed ground truth is cached as ``.npz`` under a cache directory outside the repository (the session scratchpad by
default), never under ``data/``.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Iterator

import numpy as np
from scipy.stats import rankdata

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
RAW_DIR = os.path.join(REPO, "data", "VeReMi-Dataset")
PREPARED_DIR = os.path.join(REPO, "src", "data", "prepared_data")
INPUT_DIR = os.path.join(REPO, "src", "data", "encoder_input")
AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))
PARTS_DIR = os.path.join(AUDIT_DIR, "parts")
DEFAULT_CACHE = os.environ.get("AUDIT_CACHE", "/private/tmp/claude-501/s/809153915917/scratchpad/audit_cache")

GRIDSYBIL_CODE = 16
_ID_RE = re.compile(r"^(?P<file>.+)#(?P<pseudo>-?\d+)-(?P<sender>-?\d+)#(?P<k>.+)$")


def ensure_dir(path: str) -> str:
    """Creates ``path`` if needed, refusing anything under the protected ``data/`` tree."""
    real = os.path.realpath(path)
    if real.startswith(os.path.realpath(os.path.join(REPO, "data")) + os.sep):
        raise PermissionError(f"refusing to write under data/: {path}")
    os.makedirs(path, exist_ok=True)
    return path


def write_json(path: str, obj: dict) -> None:
    """Writes ``obj`` as indented JSON (never under ``data/``)."""
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as handle:
        json.dump(obj, handle, indent=1, default=_json_default)
        handle.write("\n")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


@dataclass(frozen=True)
class WindowId:
    """A parsed window id ``<receiver_file>#<sender_pseudo>-<sender>#<window index>``."""

    receiver_file: str
    sender_pseudo: int
    sender: int
    window_index: int

    @property
    def scenario(self) -> str:
        return self.receiver_file.split("/")[0]

    @property
    def run(self) -> str:
        return "/".join(self.receiver_file.split("/")[:2])

    @classmethod
    def parse(cls, text: str | bytes) -> "WindowId":
        if isinstance(text, bytes):
            text = text.decode()
        match = _ID_RE.match(text)
        if match is None:
            raise ValueError(f"unexpected window id: {text}")
        k = match["k"].split("@")[0]
        return cls(match["file"], int(match["pseudo"]), int(match["sender"]), int(k))


class InfoReader:
    """Iterates the ``_info`` rows (labels, sender, link index, n_messages) of one encoder-input split."""

    def __init__(self, input_name: str):
        self.input_name = input_name
        self.root = os.path.join(INPUT_DIR, input_name)
        if not os.path.isdir(self.root):
            raise FileNotFoundError(self.root)

    def splits(self) -> list[str]:
        return sorted(d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d)))

    def info_files(self, split: str) -> list[str]:
        return sorted(glob.glob(os.path.join(self.root, split, "*", "part-*_info.json")))

    def feature_files(self, split: str) -> list[str]:
        return [f.replace("_info.json", ".json") for f in self.info_files(split)]

    def windows(self, split: str) -> Iterator[dict]:
        for path in self.info_files(split):
            with open(path) as handle:
                yield from json.load(handle)["windows"]

    def first_rows(self, split: str, column: int) -> Iterator[tuple[str, float, int]]:
        """Yields (id, value of ``column`` in the first real row, number of real rows) per window."""
        for path in self.feature_files(split):
            with open(path) as handle:
                shard = json.load(handle)
            for window in shard["windows"]:
                mask = window["mask"]
                first = mask.index(1) if 1 in mask else 0
                yield window["id"], window["x"][first][column], int(sum(mask))


class GroundTruthRun:
    """The ground truth of one raw run folder: per message the true sender, its genuine pseudonym, time and position."""

    def __init__(self, run: str, cache_dir: str = DEFAULT_CACHE):
        self.run = run
        self.cache_path = os.path.join(ensure_dir(cache_dir), run.replace("/", "__") + ".npz")
        self._arrays: dict[str, np.ndarray] | None = None

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        if self._arrays is None:
            if not os.path.exists(self.cache_path):
                self.build()
            with np.load(self.cache_path) as z:
                self._arrays = {k: z[k] for k in z.files}
        return self._arrays

    def build(self) -> None:
        files = glob.glob(os.path.join(RAW_DIR, self.run, "traceGroundTruthJSON-*.json"))
        if len(files) != 1:
            raise FileNotFoundError(f"{self.run}: expected one ground-truth file, found {len(files)}")
        sender, pseudo, mid, t, x, y = [], [], [], [], [], []
        with open(files[0]) as handle:
            for line in handle:
                row = json.loads(line)
                sender.append(row["sender"])
                pseudo.append(row["senderPseudo"])
                mid.append(row["messageID"])
                t.append(row["sendTime"])
                x.append(row["pos"][0])
                y.append(row["pos"][1])
        tmp = self.cache_path + ".tmp.npz"
        np.savez(
            tmp,
            sender=np.asarray(sender, np.int64),
            pseudo=np.asarray(pseudo, np.int64),
            message_id=np.asarray(mid, np.int64),
            t=np.asarray(t, np.float64),
            x=np.asarray(x, np.float64),
            y=np.asarray(y, np.float64),
        )
        os.replace(tmp, self.cache_path)

    def genuine_pseudonyms(self) -> dict[int, set[int]]:
        """Maps each sender vehicle to the pseudonym(s) the ground truth records for it."""
        a = self.arrays
        pairs = np.unique(np.stack([a["sender"], a["pseudo"]], axis=1), axis=0)
        out: dict[int, set[int]] = {}
        for s, p in pairs:
            out.setdefault(int(s), set()).add(int(p))
        return out

    def tracks(self) -> dict[int, np.ndarray]:
        """Per sender, its true trajectory as an (n, 3) array of (time, x, y), sorted and de-duplicated by time."""
        a = self.arrays
        order = np.lexsort((a["t"], a["sender"]))
        s, t, x, y = a["sender"][order], a["t"][order], a["x"][order], a["y"][order]
        cuts = np.flatnonzero(np.diff(s)) + 1
        out = {}
        for idx in np.split(np.arange(len(s)), cuts):
            if len(idx) == 0:
                continue
            tt = t[idx]
            keep = np.concatenate(([True], np.diff(tt) > 1e-6))
            out[int(s[idx[0]])] = np.stack([tt[keep], x[idx][keep], y[idx][keep]], axis=1)
        return out


def raw_runs(scenario_glob: str = "*") -> list[str]:
    """Run folders (``<scenario>/<run>``) that hold a ground-truth file."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, scenario_glob, "*"))):
        if glob.glob(os.path.join(path, "traceGroundTruthJSON-*.json")):
            runs.append(os.path.relpath(path, RAW_DIR))
    return runs


def _build_one(run: str) -> str:
    GroundTruthRun(run).arrays  # noqa: B018 (builds the cache)
    return run


def build_ground_truth_cache(runs: list[str], workers: int = 6) -> None:
    """Parses the ground truth of ``runs`` in parallel into the cache."""
    todo = [r for r in runs if not os.path.exists(GroundTruthRun(r).cache_path)]
    if todo:
        with Pool(min(workers, len(todo))) as pool:
            for run in pool.imap_unordered(_build_one, todo):
                print("ground truth cached:", run, flush=True)


def attack_codes(scenario: str) -> dict[int, int]:
    """Sender vehicle -> attack code from the raw trace-file names of every run of ``scenario``."""
    codes: dict[int, int] = {}
    for path in glob.glob(os.path.join(RAW_DIR, scenario, "*", "traceJSON-*.json")):
        parts = os.path.basename(path).split("-")
        codes[int(parts[1])] = int(parts[3].lstrip("A"))
    return codes


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC of higher-is-more-anomalous scores (Mann-Whitney U with mid-ranks for ties)."""
    pos = np.asarray(pos, np.float64)
    neg = np.asarray(neg, np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def n_bin(n: int) -> str:
    """The n_messages bin used in the tables: 1, 2, 3 or >=4."""
    return str(n) if n <= 3 else ">=4"
