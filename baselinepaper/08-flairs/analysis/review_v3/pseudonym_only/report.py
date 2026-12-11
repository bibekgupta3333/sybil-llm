"""Writes results.md from results.json (analyze.py) and build_summary.json (build.py)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "convae": "One-class ConvAE recon (seeds 0-3)",
    "timesnet_knn5": "TimesNet pretrained kNN-5 (seed 0)",
    "timesnet_ri_knn5": "TimesNet random-init kNN-5 (seed 0)",
    "residual_mean": "Kinematic residual (mean)",
    "residual_max": "Kinematic residual (max)",
    "f2md_frac": "F2MD (share of flagged msgs)",
    "f2md_max": "F2MD (any msg flagged)",
    "length": "Length only (-n)",
}
MODE_NAMES = {
    "true": "true-sender links (paper)",
    "pseudo": "pseudonym-only, test senders",
    "pseudo_all": "pseudonym-only, all attackers merged",
}
READING = (HERE / "reading.md").read_text() if (HERE / "reading.md").exists() else "(reading.md missing)\n"


def f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def pm(s):
    if s["n"] > 1:
        return f"{s['mean']:.3f} ± {s['sd']:.3f}"
    return f(s["mean"])


def cell(e, key):
    c = e[f"ci_{key}"]
    return f"{pm(e[key])} [{c['lo']:.3f}, {c['hi']:.3f}]"


def delta(e, key):
    d = e["delta_vs_true"]
    c = d[f"ci_{key}"]
    return f"{d[key]:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"


def main() -> None:
    r = json.loads((HERE / "results.json").read_text())
    b = json.loads((HERE / "build_summary.json").read_text())
    L = ["# Pseudonym-only links: GridSybil vs benign test windows (reviewer question)", ""]
    L += [READING.strip(), ""]
    rep = r["_meta"]["reproduction_summary"]
    L += ["## Pipeline check (reproduction of the paper's true-sender numbers)", ""]
    L += [
        "The builder's `true` mode (links keyed by receiver, pseudonym and true sender) re-creates the stored "
        "`all/T32_benign` and `all/T5_benign` `test` + `test_gridsybil` windows exactly: same window ids, x equal in "
        "float64, same masks (asserted in `build.py`, `build_summary.json` → `check_true_vs_stored`). Scoring those "
        f"windows with this folder's code reproduces the stored scores and AUROCs: {rep['n']} comparisons, "
        f"{len(rep['failed'])} outside ±0.001, max |Δ| = {rep['max_abs_diff']:.2e}.",
        "",
        "| T | Check | Ours | Reference | |Δ| |",
        "|---|---|---|---|---|",
    ]
    for t in (32, 5):
        for row in r[f"T{t}"]["reproduction"]:
            L.append(f"| {t} | {row['what']} | {row['ours']:.6g} | {row['reference']:.6g} | {row['abs_diff']:.1e} |")
    L += [""]
    L += ["## Window counts", ""]
    L += ["| T | Mode | benign | GridSybil (ghost / own-track) | GridSybil windows with > 1 sender | "
          "benign windows with > 1 sender | bootstrap clusters |", "|---|---|---|---|---|---|---|"]
    for t in (32, 5):
        rt = r[f"T{t}"]
        for m in ("true", "pseudo", "pseudo_all"):
            c = rt["counts"][m]
            L.append(
                f"| {t} | {MODE_NAMES[m]} | {c['benign']:,} | {c['gridsybil']:,} ({c['ghost']:,} / {c['own_track']:,}) "
                f"| {c['gridsybil_multi_sender']:,} ({c['gridsybil_multi_sender'] / c['gridsybil']:.1%}) | "
                f"{c['benign_multi_sender']} | {rt['clusters']['n_clusters']:,} |"
            )
    L += [""]
    tal = b["tallies"]
    L += [
        "Link facts (`build_summary.json`): in the prepared receiver files, "
        f"{tal['pseudonyms_with_several_senders_all']:,} (receiver, pseudonym) pairs are heard from more than one "
        "sender, all in the two GridSybil folders, all between GridSybil attackers (12 also with an unlabelled "
        "GridSybil_0709 sender, dropped as in the paper); no benign sender ever shares a pseudonym. With the "
        f"test-sender filter applied before merging, {tal['pseudo:merged_links']:,} links merge "
        f"({tal['pseudo:merged_messages']:,} messages); without it (`pseudo_all`), {tal['pseudo_all:merged_links']:,} "
        f"links merge ({tal['pseudo_all:merged_messages']:,} messages), because "
        f"{tal['dropped_messages_in_kept_pseudonym:train_val_sender']:,} messages of train / val attackers share a "
        "pseudonym (mostly the sentinel 1) with a test attacker at the same receiver.",
        "",
        "Benign windows are byte-identical in every mode (60,142 at T = 32, 219,722 at T = 5; asserted). Mixed-label "
        "windows (benign + attacker messages): 0 in every mode.",
        "",
    ]
    for t in (32, 5):
        rt = r[f"T{t}"]
        L += [f"## T = {t}: AUROC, true-sender vs pseudonym-only", ""]
        L += ["Raw and length-matched (Eq. 1) window AUROC, GridSybil vs all benign test windows; 95% CI = "
              "vehicle-cluster bootstrap (ConvAE: of the seed mean). Δ = mode − true-sender, paired bootstrap.", ""]
        L += ["| Score | Mode | Raw [CI] | Length-matched [CI] | Δ raw [CI] | Δ LM [CI] |", "|---|---|---|---|---|---|"]
        for fam, e in rt["metrics"].items():
            for m in ("true", "pseudo", "pseudo_all"):
                a = e[m]["all"]
                dr = delta(a, "raw") if m != "true" else ""
                dl = delta(a, "lm") if m != "true" else ""
                lm = cell(a, "lm") if fam != "length" else "0.5 by construction"
                L.append(f"| {LABELS[fam]} | {MODE_NAMES[m]} | {cell(a, 'raw')} | {lm} | {dr} | {dl} |")
        L += [""]
        L += [f"### T = {t}: ghost vs own-track positives (negatives = all benign test windows)", ""]
        L += ["| Score | Mode | ghost raw [CI] | ghost LM | own-track raw [CI] | own-track LM | Δ ghost raw [CI] |",
              "|---|---|---|---|---|---|---|"]
        for fam, e in rt["metrics"].items():
            for m in ("true", "pseudo", "pseudo_all"):
                g, o = e[m]["ghost"], e[m]["own_track"]
                dg = delta(g, "raw") if m != "true" else ""
                L.append(f"| {LABELS[fam]} | {MODE_NAMES[m]} | {cell(g, 'raw')} | {pm(g['lm'])} | {cell(o, 'raw')} | "
                         f"{pm(o['lm'])} | {dg} |")
        L += [""]
    L += [
        "## Method",
        "",
        "* `build.py`: reads `src/data/prepared_data/` (read only) and the stored `all/T<T>_benign/metadata.json` "
        "(normalisation and vehicle split; nothing refitted). Same crop (stride T, last window short), padding, prefix "
        "mask, 4-decimal rounding as `src/pipeline/all/encoder_input_T32_benign.ipynb`. Pseudonym links: messages "
        "sorted by receive time (ties: sender id, position in the old link); log-Δτ kept where a message's "
        "predecessor is unchanged, recomputed as log(max(Δ rcv_time, 1e-3)) (rounded to 4 decimals like the prepared "
        "files) where it changed, missing (0 after normalisation) for the first message of the merged link. "
        "Messages kept: true sender is a test vehicle of `all/T32_benign` and benign (code 0, never an attacker in "
        "its folder) or GridSybil (code 16). This evaluation-hygiene filter uses the true sender, which a receiver "
        "does not have. In `pseudo` it is applied before merging; in `pseudo_all` GridSybil attackers of every "
        "split are merged first and windows with no test-vehicle message are dropped afterwards. Window label = "
        "attack if any message is from a GridSybil attacker; own-track = the pseudonym is the genuine k = 1 "
        "pseudonym of an attacker in the window (rule of `audit/ghost_audit.py`), ghost otherwise.",
        "* `score.py`: ConvAE with the package's own `Trainer.from_checkpoint` / `Trainer.score`; TimesNet kNN-5 with "
        "`evaluate.py`'s `_build`, `FrozenScorer`, `Rescaler` and `scoring.KNNScorer`, bank = z of the 200,000 "
        "stored `knn_bank_rows` of the benign train split (embedded here on MPS; the stored evaluation ran on CUDA); "
        "residual = `simple_baselines/score.py` formula; F2MD = `src/baselines/plausibility/` `catch` re-run on the "
        "raw receiver files (read only) and joined per message, as `simple_baselines/f2md_windows.py`.",
        "* `analyze.py`: metrics from `other_rescore/common.py` (`RankAuc`, `ci`), clusters = connected components of "
        "test-sender vehicle keys sharing a window in any mode (one draw for all modes → paired Δ CIs; train / val attackers in `pseudo_all` windows are not resampling units).",
        "* Nothing under top-level `data/` was written; no model was trained; no split was changed.",
        "",
    ]
    (HERE / "results.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
