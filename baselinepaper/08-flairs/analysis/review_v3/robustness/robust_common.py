"""Shared code of the robustness simulation (benign pseudonym rotation, packet loss) on the paper's test windows.

Everything is driven from the receiver-side links of `src/data/prepared_data/` (read only): a link =
(receiver file, sender pseudonym, sender) with its message rows in reception order (13 raw features, `rcv_time`,
`message_id`). The encoder-input windows of `all/T32_benign` / `all/T5_benign` are re-built from these links with
the pipeline's own rules (`src/pipeline/all/encoder_input_T32_benign.ipynb`, `LinkCropper.windows_of_file` +
`TrainNormaliser.apply`):

* log_dtau of a row = log(max(rcv_time_i - rcv_time_{i-1}, 1e-3)) rounded to 4 decimals (the prepared file's
  rounding); the first row of a link has no previous message: NaN -> 0 after normalisation (= link start);
* x_norm = round(nan_to_num((x - mean) / std, nan=0), 4) + 0.0 with the input's `metadata.json` normalisation;
* crop: windows at rows 0, T, 2T, ... of the link (stride T, no overlap), padded to T rows, prefix mask;
  window id `<receiver_file>#<pseudo>-<sender>#<crop index>`.

Perturbations (deterministic: every random draw is a counter-based hash of (condition seed, salt, link key, row), so
the window pipeline and the F2MD re-run (`f2md_perturbed.py`) perturb exactly the same messages):

* `rot_k<k>`: every benign link is cut into pieces of k messages with a random phase (first piece 1..k rows,
  phase uniform in {0..k-1}); each piece is a new link (new pseudonym `<pseudo>r<j>`, j = piece index; piece 0
  keeps the original pseudonym), so its first row's log_dtau becomes missing and it is cropped from its own row 0.
* `rot_geo10`: random period: a change before each row i >= 1 with probability 0.1 (geometric piece lengths, mean
  10 messages), independently per link.
  Only benign test links are rotated; attack links (GridSybil included) stay unchanged.
* `loss_p<p>`: every received message of every link (benign and attack) is dropped independently with probability
  p; log_dtau is recomputed from the surviving rcv_time (gaps grow); the first surviving row of a link starts it.

Nothing is written under the top-level `data/` (RULE 2); caches only under `src/data/cache/review_v3/`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
ANALYSIS = HERE.parents[1]
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("other_rescore_common", ANALYSIS / "other_rescore" / "common.py")
_oc = importlib.util.module_from_spec(_spec)
sys.modules["other_rescore_common"] = _oc
_spec.loader.exec_module(_oc)
BOOTSTRAP_SEED, ClusterBootstrap, RankAuc, WindowIds = _oc.BOOTSTRAP_SEED, _oc.ClusterBootstrap, _oc.RankAuc, _oc.WindowIds
as_str, ci, write_json = _oc.as_str, _oc.ci, _oc.write_json

PREPARED = REPO / "src" / "data" / "prepared_data"
INPUT_ROOT = REPO / "src" / "data" / "encoder_input" / "all"
CACHE = REPO / "src" / "data" / "cache" / "review_v3" / "robustness"
SB_CACHE = REPO / "src" / "data" / "cache" / "simple_baselines"
SCORES = HERE / "scores"
PROTECTED = (REPO / "data").resolve()

WINDOWS = (32, 5)
N_FEATURES = 13
LOG_DTAU = 12
MIN_DTAU = 1e-3
DECIMALS = 4
SPLITS = ("test", "test_gridsybil", "test_datareplay", "test_dosrandom", "test_dosdisruptive")
ATTACKS = {"GridSybil": "test_gridsybil", "DataReplay": "test_datareplay", "DoSRandom": "test_dosrandom", "DoSDisruptive": "test_dosdisruptive"}
RNG_SEEDS = (0, 1, 2)
ROTATIONS = {"rot_k2": 2, "rot_k5": 5, "rot_k10": 10, "rot_k30": 30, "rot_k300": 300, "rot_geo10": "geo10"}
LOSSES = {"loss_p0.1": 0.1, "loss_p0.3": 0.3}
PSEUDO_BASE = 4096  # F2MD stream: piece j > 0 of pseudonym p gets the integer -(p * PSEUDO_BASE + j)

__all__ = [
    "BOOTSTRAP_SEED", "ClusterBootstrap", "RankAuc", "WindowIds", "as_str", "ci", "write_json",
]


def safe_dir(path: Path) -> Path:
    """Creates `path`, refusing anything under the protected top-level `data/` tree (RULE 2)."""
    real = path.resolve()
    if real == PROTECTED or PROTECTED in real.parents:
        raise PermissionError(f"refusing to write under data/: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------------------------------------------ hashing RNG
_M1, _M2, _G = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB), np.uint64(0x9E3779B97F4A7C15)


def splitmix64(x: np.ndarray) -> np.ndarray:
    """Vectorised splitmix64 finaliser on uint64 (wrap-around arithmetic)."""
    with np.errstate(over="ignore"):
        z = (np.asarray(x, np.uint64) + _G).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def key_hash(text: str) -> int:
    """64-bit hash of a string (blake2b), stable across processes and platforms."""
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def salt_of(name: str, seed: int) -> np.uint64:
    return np.uint64(key_hash(f"{name}|{seed}"))


def uniform(link_hash: np.ndarray, row: np.ndarray, salt: np.uint64) -> np.ndarray:
    """U[0, 1) per (link, row) for one (condition, seed) salt."""
    with np.errstate(over="ignore"):
        h = splitmix64(splitmix64(np.asarray(link_hash, np.uint64) ^ salt) + np.asarray(row, np.uint64))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


# ------------------------------------------------------------------------------------------------ conditions
@dataclass(frozen=True)
class Condition:
    """One perturbation instance."""

    name: str  # "clean", "rot_k10", "loss_p0.1", ...
    seed: int = 0

    @property
    def tag(self) -> str:
        return "clean" if self.name == "clean" else f"{self.name}_s{self.seed}"

    @property
    def kind(self) -> str:
        return "clean" if self.name == "clean" else ("rotation" if self.name.startswith("rot") else "loss")


def all_conditions() -> list[Condition]:
    out = [Condition("clean")]
    out += [Condition(n, s) for n in ROTATIONS for s in RNG_SEEDS]
    out += [Condition(n, s) for n in LOSSES for s in RNG_SEEDS]
    return out


def condition_from_tag(tag: str) -> Condition:
    if tag == "clean":
        return Condition("clean")
    name, s = tag.rsplit("_s", 1)
    return Condition(name, int(s))


def perturb_rows(cond: Condition, link_hash: np.ndarray, row: np.ndarray, link_len: np.ndarray, rotate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per message row: (keep bool, piece index int64).

    Args:
        link_hash: (R,) uint64 hash of the row's link key.
        row: (R,) row index inside its original link.
        link_len: (R,) original length of the row's link.
        rotate: (R,) bool, the row's link is rotated (benign) under a rotation condition.
    """
    keep = np.ones(len(row), bool)
    piece = np.zeros(len(row), np.int64)
    if cond.kind == "clean":
        return keep, piece
    if cond.kind == "loss":
        p = LOSSES[cond.name]
        keep = uniform(link_hash, row, salt_of(cond.name, cond.seed)) >= p
        return keep, piece
    spec = ROTATIONS[cond.name]
    if spec == "geo10":
        change = (uniform(link_hash, row, salt_of(cond.name, cond.seed)) < 0.1) & (row > 0) & rotate
        # cumulative count of changes inside each link: rows are grouped by link and ordered by row
        start = row == 0
        csum = np.cumsum(change)
        base = np.maximum.accumulate(np.where(start, csum - change, 0))
        piece = csum - base
    else:
        k = int(spec)
        phase = np.floor(uniform(link_hash, np.full(len(row), 2**40, np.uint64), salt_of(cond.name, cond.seed)) * k).astype(np.int64)
        piece = np.where(rotate, (row + phase) // k, 0)
    return keep, piece.astype(np.int64)


# ------------------------------------------------------------------------------------------------ links
@dataclass
class LinkTable:
    """Test links (all rows concatenated, links contiguous, rows in reception order).

    Attributes:
        rf, pseudo, sender: (L,) receiver file, pseudonym, sender of each link.
        split: (L,) output split of the link ("test" = benign, "test_<attack>").
        offset: (L + 1,) row offsets.
        x: (R, 13) raw prepared features (log_dtau NaN on each link's first row).
        rcv_time: (R,) float64.
        message_id: (R,) int64.
    """

    rf: np.ndarray
    pseudo: np.ndarray
    sender: np.ndarray
    split: np.ndarray
    offset: np.ndarray
    x: np.ndarray
    rcv_time: np.ndarray
    message_id: np.ndarray
    _hash: np.ndarray | None = field(default=None, repr=False)

    PATH = CACHE / "test_links.npz"

    @property
    def n_links(self) -> int:
        return len(self.rf)

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offset)

    def key(self, i: int) -> str:
        return f"{self.rf[i]}#{self.pseudo[i]}-{self.sender[i]}"

    @property
    def link_hash(self) -> np.ndarray:
        if self._hash is None:
            self._hash = np.asarray([key_hash(self.key(i)) for i in range(self.n_links)], np.uint64)
        return self._hash

    def save(self) -> None:
        safe_dir(self.PATH.parent)
        np.savez(self.PATH, rf=self.rf, pseudo=self.pseudo, sender=self.sender, split=self.split, offset=self.offset,
                 x=self.x, rcv_time=self.rcv_time, message_id=self.message_id, link_hash=self.link_hash)

    @classmethod
    def load(cls) -> "LinkTable":
        z = np.load(cls.PATH, allow_pickle=False)
        t = cls(z["rf"], z["pseudo"], z["sender"], z["split"], z["offset"], z["x"], z["rcv_time"], z["message_id"])
        t._hash = z["link_hash"]
        return t


class Normaliser:
    """The input's train mean / std (`metadata.json`)."""

    def __init__(self, window: int) -> None:
        meta = json.load(open(INPUT_ROOT / f"T{window}_benign" / "metadata.json"))
        self.mean = np.asarray(meta["normalisation"]["mean"], np.float64)
        self.std = np.asarray(meta["normalisation"]["std"], np.float64)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.round(np.nan_to_num((x - self.mean) / self.std, nan=0.0), DECIMALS) + 0.0


@dataclass
class Windows:
    """Windows of one (condition, T): labels come from the link's split (benign test vs test_<attack>)."""

    ids: np.ndarray
    split: np.ndarray
    x: np.ndarray  # (N, T, 13) float32
    mask: np.ndarray  # (N, T) bool
    n: np.ndarray  # (N,) int64
    start: np.ndarray  # (N,) bool, crop index 0
    vehicle: np.ndarray  # (N,) "<group>:<sender>"
    first_row: np.ndarray  # (N,) row index (into the perturbed row arrays) of the window's first row
    row_key: dict = field(default_factory=dict)  # per surviving row: (link index, original row), for joins

    def select(self, m: np.ndarray) -> "Windows":
        return Windows(self.ids[m], self.split[m], self.x[m], self.mask[m], self.n[m], self.start[m], self.vehicle[m], self.first_row[m], self.row_key)


def recompute_log_dtau(t_new: np.ndarray, seg_start: np.ndarray) -> np.ndarray:
    """log(max(Δτ, 1e-3)) rounded to 4 decimals from consecutive rcv_time inside segments; NaN on a segment's first row."""
    d = np.r_[np.nan, np.diff(t_new)]
    d[seg_start] = np.nan
    with np.errstate(invalid="ignore"):
        out = np.round(np.log(np.maximum(d, MIN_DTAU)), DECIMALS)
    out[seg_start] = np.nan
    return out


class WindowBuilder:
    """Applies a condition to the link table and crops the windows of every split for one T."""

    def __init__(self, links: LinkTable) -> None:
        self.links = links
        L = links.n_links
        lens = links.lengths
        self.row_link = np.repeat(np.arange(L), lens)
        self.row_index = np.arange(len(self.row_link)) - links.offset[:-1][self.row_link]
        self.row_len = lens[self.row_link]
        self.row_hash = links.link_hash[self.row_link]
        self.row_benign = (links.split == "test")[self.row_link]
        groups = np.asarray([r.split("/", 1)[0].rsplit("_", 1)[1] for r in links.rf])
        self.link_vehicle = np.char.add(np.char.add(groups.astype(str), ":"), links.sender.astype(str))

    def perturbed_rows(self, cond: Condition) -> dict:
        """Surviving rows in order, their segment (new link) structure and recomputed raw features."""
        keep, piece = perturb_rows(cond, self.row_hash, self.row_index, self.row_len, self.row_benign)
        idx = np.flatnonzero(keep)
        link = self.row_link[idx]
        pc = piece[idx]
        seg_start = np.r_[True, (link[1:] != link[:-1]) | (pc[1:] != pc[:-1])]
        x = self.links.x[idx].copy()
        # rows whose log_dtau changes: segment starts (-> NaN) and rows whose predecessor in the link was dropped
        orig_row = self.row_index[idx]
        prev_dropped = np.r_[False, (link[1:] == link[:-1]) & (orig_row[1:] != orig_row[:-1] + 1)]
        prev_dropped[seg_start] = False
        first_kept_not_first = seg_start & (orig_row > 0)
        recomputed = recompute_log_dtau(self.links.rcv_time[idx], seg_start)
        change = prev_dropped | seg_start
        x[change, LOG_DTAU] = recomputed[change]
        return {"idx": idx, "link": link, "piece": pc, "seg_start": seg_start, "x": x,
                "n_recomputed_gap": int(prev_dropped.sum()), "n_segments": int(seg_start.sum()),
                "n_first_dropped_starts": int(first_kept_not_first.sum())}

    def build(self, cond: Condition, window: int, norm: Normaliser, rows: dict | None = None) -> Windows:
        rows = self.perturbed_rows(cond) if rows is None else rows
        seg_id = np.cumsum(rows["seg_start"]) - 1
        seg_first = np.flatnonzero(rows["seg_start"])
        pos = np.arange(len(seg_id)) - seg_first[seg_id]
        crop = pos // window
        in_win = pos % window
        win_start = in_win == 0
        win_id = np.cumsum(win_start) - 1
        n_win = int(win_start.sum())
        xn = norm.apply(rows["x"]).astype(np.float32)
        X = np.zeros((n_win, window, N_FEATURES), np.float32)
        M = np.zeros((n_win, window), bool)
        X[win_id, in_win] = xn
        M[win_id, in_win] = True
        first = np.flatnonzero(win_start)
        link = rows["link"][first]
        pc = rows["piece"][first]
        L = self.links
        pseudo = L.pseudo[link].astype(str)
        pseudo = np.where(pc > 0, np.char.add(np.char.add(pseudo, "r"), pc.astype(str)), pseudo)
        ids = np.asarray([f"{L.rf[l]}#{p}-{L.sender[l]}#{k}" for l, p, k in zip(link, pseudo, crop[first])])
        return Windows(ids, L.split[link], X, M, M.sum(1).astype(np.int64), crop[first] == 0, self.link_vehicle[link], first,
                       {"link": rows["link"], "orig_row": self.row_index[rows["idx"]]})


def f2md_pseudo(pseudo: int, piece: int) -> int:
    """Integer pseudonym of a rotated piece in the F2MD stream (piece 0 keeps the original)."""
    return pseudo if piece == 0 else -(pseudo * PSEUDO_BASE + piece)
