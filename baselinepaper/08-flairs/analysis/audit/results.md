# FLAIRS data-validity audit (read-only)

Measured answers to the reviewers' data-validity questions on `baselinepaper/08-flairs/`. Nothing was trained, no
input or split was changed, nothing under `data/` was written (raw files only read; parsed ground truth cached in the
session scratchpad). Side analysis, not a thesis result (RULE 1). Full numbers: `results.json`; per-window flags:
`ghost_flags_<input>.npz`, `f14_flags_<input>__<rule>.npz`.

Run order (`.venv/bin/python`, from this folder): `ghost_audit.py` → `nearcopy_audit.py` → `link_start_audit.py` →
`score_audit.py` → `assemble_results.py` (≈ 2 min in total on the Mac, ground-truth cache built once).

## 1. Ghost vs. own-track GridSybil windows (F13, label noise)

**Rule.** VeReMi-Extension pseudonyms follow `p = k·10^(len(v)+2) + 10·v + d` for vehicle `v`. Benign vehicles use
only `k = 1`. A GridSybil attacker also broadcasts `k = 2, 3, …` and the shared pseudonym `1`. A GridSybil window
counts as **own-track** when its link's pseudonym is the attacker's `k = 1` pseudonym (its real beacons). Otherwise it
is a **ghost** (a made-up identity).

**Validation.**
- GridSybil_1416 ground truth: all 507 / 507 attackers have exactly one ground-truth pseudonym, and it is the `k = 1`
  pseudonym. In 300 sampled receiver files, 34,644 received `k = 1` messages have claimed position = true position
  (100% within 1 m). Ghost messages are 28–47 m off (median), and at most 0.6% fall within 1 m.
- GridSybil_0709 (the 2025 re-simulation) cannot be checked against its ground truth. Its ground-truth file records
  every message exactly as claimed, so 1,209 / 1,219 attackers show several "true" pseudonyms.
- Attacker's own GPS log (raw type-2 rows), both groups: the `k = 1` pseudonym has the smallest median gap between
  claimed position and own GPS for 96% (0709) and 92% (1416) of attackers. It has the same gap distribution in both
  groups: p50 4.6–5.6 m and p95 12.5–12.9 m, which is GPS noise. No attacker uses a pseudonym outside the pattern.

**Shares.** Window counts; message-weighted shares agree within 0.01.

| Input (test split) | GridSybil windows | Ghost | of which pseudonym 1 | of which k ≥ 2 | Own-track |
|---|---|---|---|---|---|
| all/T32_benign (`test_gridsybil`) | 28,087 | **79.8%** | 22.0% | 57.9% | **20.2%** |
| all/T32_benign_grid (`test`, label 1) | 21,652 | **80.2%** | 22.8% | 57.4% | **19.8%** |
| benign_gridsybil/T64 (`test`) | 25,685 | **78.9%** | 21.5% | 57.4% | **21.1%** |
| benign_gridsybil/T48_benign (`test_gridsybil`) | 27,064 | **79.0%** | 22.2% | 56.8% | **21.0%** |

By group (T32_benign): 0709 79.7% ghost / 20.3% own; 1416 80.6% / 19.4%. The shares hardly change with window length:
in 1–3-row windows 81–83% are ghosts, in ≥ 4-row windows 77–79%.

About 1 in 5 GridSybil positives is the attacker's own, physically genuine track, labelled attack only because labels
are given per sender vehicle. 221–445 GridSybil windows per input (0.8–1.7%) come from senders labelled 16 in
`index.json` that have no `-A16-` trace file of their own. They are classified by the same pseudonym rule.

**AUROC: ghost-only vs. all vs. own-track positives.** Benign test negatives unchanged. Mean over the seeds present
(n). Script: `score_audit.py`.

| Model (score) | T | n | All GridSybil | Ghost only | Own-track only | Length only (all / ghost / own) |
|---|---|---|---|---|---|---|
| Supervised ConvAE head (prob; other_rescore) | 32 grid | 3 | 0.929 | **0.999** | 0.643 | 0.560 / 0.561 / 0.555 |
| TimesNet one-class (kNN-5) | 32 | 1 | 0.886 | **0.966** | 0.571 | 0.559 / 0.561 / 0.551 |
| TimesNet one-class (Mahalanobis) | 32 | 1 | 0.880 | 0.963 | 0.550 | |
| TimesNet random-init (kNN-5) | 32 | 1 | 0.839 | 0.905 | 0.578 | |
| One-class ConvAE (recon; oneclass_rescore) | 32 | 4 | 0.734 | 0.778 | 0.556 | |
| One-class ConvAE (recon) | 20 / 10 / 5 | 4 | 0.756 / 0.759 / 0.782 | 0.806 / 0.811 / 0.841 | 0.561 / 0.558 / 0.549 | |
| One-class ConvAE (recon) | 48 | 4 | 0.682 | 0.727 | 0.514 | 0.530 / 0.533 / 0.519 |
| Masked AE TabResnet (masked recon) | 64 / 48 / 32 | 4 | 0.595 / 0.650 / 0.696 | 0.623 / 0.689 / 0.732 | 0.489 / 0.504 / 0.553 | |
| Masked AE TabResnet (masked recon) | 20 / 10 / 5 | 4 | 0.707 / 0.693 / 0.685 | 0.745 / 0.729 / 0.722 | 0.555 / 0.551 / 0.542 | |
| Masked AE TabMlp (masked recon) | 64 / 48 / 32 | 4 | 0.531 / 0.607 / 0.657 | 0.544 / 0.637 / 0.683 | 0.483 / 0.497 / 0.551 | |
| Unlabelled ConvAE (recon) | 32 grid | 4 | 0.612 | 0.629 | 0.543 | |
| Unlabelled ConvAE (recon) | 64 | 4 | 0.482 | 0.481 | 0.484 | |

Every Mahalanobis score and every other row is in `results.json` → `scores.summary`. The all-positive AUROCs
reproduce the documented values (one-class T32 0.734, TimesNet 0.886 / 0.880, TabResnet T32 0.696, supervised T32
0.929), which checks the label and id joins.

**Reading.**
- Every detector finds ghosts much better than own-track windows. Own-track AUROC is 0.49–0.64, close to the length
  control (0.52–0.56).
- The paper's GridSybil AUROCs therefore average a ghost-detection score (about 80% of positives) with an almost
  undetectable genuine-motion part (about 20%).
- The supervised head separates ghosts almost perfectly (0.999). Its 0.643 on own-track windows is above chance,
  but it is not evidence of detecting genuine motion. The ghost-vs-own split was not tested for leakage through
  per-vehicle traffic context.

## 2. How links are formed, and whether a real receiver could form them

**Definition.** `src/pipeline/input_representation.ipynb`, class `Link`: in each receiver's trace file, messages are
grouped by the pair **(sender pseudonym, true sender vehicle id)** and put in time order. The true sender id comes
from the raw `sender` field, which is simulator ground truth that a real receiver does not see. The notebook states
the reason: "Pairing with the true sender keeps GridSybil's shared pseudonym 1 apart per ghost-sending car."
`log_dtau` is the time since the previous message of the same link.

**What a real receiver sees.** A receiver keys only on the pseudonym.
- `k ≥ 2` ghost pseudonyms and every `k = 1` pseudonym contain the vehicle id. Each is used by exactly one sender, so
  pseudonym-only grouping gives the same links for them.
- The only pseudonym shared by several senders is the sentinel `1`. Across the GridSybil folders, 5,331 of 317,222
  (receiver, pseudonym) pairs have more than one sender, and every one of them is pseudonym 1. Median 7 senders per
  pair, p90 14, max 27.

**GridSybil windows that need the true sender id to be grouped.** These are windows whose (receiver, pseudonym) was
also used by another sender:

| Input | Sender-id-dependent | … and overlapping in time with another sender's same-pseudonym link | Share of ghosts | Own-track | Benign |
|---|---|---|---|---|---|
| all/T32_benign | 6,139 / 28,087 = **21.9%** | 19.7% | 27.4% | 0 | — |
| all/T32_benign_grid | 4,898 / 21,652 = **22.6%** | 20.5% | 28.2% | 0 | 0 / 11,962 benign test windows in GridSybil folders |
| benign_gridsybil/T64 | 5,494 / 25,685 = **21.4%** | 19.0% | 27.1% | 0 | — |
| benign_gridsybil/T48_benign | 5,980 / 27,064 = **22.1%** | 19.8% | 28.0% | 0 | — |

These are almost exactly the pseudonym-1 windows: 99.4% of them, since a few pseudonym-1 links have only one sender at
their receiver. A pseudonym-only receiver would merge them into one interleaved multi-ghost link per receiver.

**Kinematic coherence.** Measured on 600 sampled prepared files, 0709 + 1416: the residual |Δ claimed position −
claimed velocity · Δt| between consecutive messages ≤ 1.5 s apart.

| Kind | Median residual | Share > 5 m |
|---|---|---|
| `k = 1` links (benign + own-track) | 0.19 m | 1.8% |
| Ghost `k ≥ 2` | 11.1 m | 64% |
| Ghost pseudonym 1, grouped per true sender (pipeline) | 12.7 m | 86% |
| Ghost pseudonym 1, merged by pseudonym only (receiver view) | 13.3 m | 84% |

Ghost links are kinematically inconsistent in both groupings. The privileged grouping changes which messages share a
window and the Δτ values. It does not turn an incoherent ghost stream into a coherent one, so the main detection cue
does not come from the sender id. Whether the scores would change under receiver-realistic grouping was not measured,
because that needs new windows and new scoring.

## 3. F14 near-copies on the T ≤ 32 splits

**Code.** The code that produced the earlier 2.5–5.9% (1 m) / 8–10% (3 m) figure for the all/T24 split is not in the
repository: only the notes are (`docs/plan/research-plan.md`, `agent.md` §4). The all/T24 input is not on this
machine either, so that figure was not reproduced. `nearcopy_audit.py` re-implements the rule from the notes:

- tracks are true positions from the raw ground truth, `k = 1` messages only;
- a test track has a near-copy when a **train** track of another family in the same group and time window starts
  within **1 s and 10 m**, overlaps at least **50%** of the test track, and has a median gap of at most **3 m**. The
  stricter 1 m variant and a near-full copy (cover ≥ 0.9, ≤ 1 m) are also reported;
- as a sensitivity check, a **relaxed** start rule (30 s / 200 m, cover ≥ 0.3) is also run. The old figures are
  closer to it.

Benign test tracks with a near-copy in **train**. Track share; window share in brackets:

| Input | Family (0709) | Test tracks | Strict 3 m | Strict 1 m | Near-full | Relaxed 3 m | Relaxed 1 m |
|---|---|---|---|---|---|---|---|
| all/T32_benign (80/10/10) | **GridSybil_0709** | 286 | 2.1% (1.8%) | 1.0% (0.7%) | 2 | 5.9% (5.2%) | 3.1% (2.4%) |
| | DataReplay_0709 | 276 | 2.9% (3.2%) | 1.4% (1.8%) | 3 | 5.8% (7.5%) | 2.5% (3.0%) |
| | DoSDisruptive_0709 | 276 | 2.9% (4.0%) | 1.1% (1.4%) | 2 | 5.8% (7.7%) | 2.5% (3.0%) |
| | DoSRandom_0709 | 276 | 2.5% (3.2%) | 1.1% (1.4%) | 2 | 5.8% (7.8%) | 2.5% (3.0%) |
| all/T32_benign_grid (85/7.5/7.5) | **GridSybil_0709** | 217 | 1.8% (1.3%) | 1.4% (1.0%) | 2 | 6.0% (5.0%) | 3.2% (2.4%) |
| | DataReplay_0709 | 207 | 4.3% (4.7%) | 1.9% (2.4%) | 3 | 7.2% (8.8%) | 2.4% (3.5%) |
| | DoSDisruptive_0709 | 207 | 4.8% (6.5%) | 1.4% (2.1%) | 2 | 7.7% (10.5%) | 1.9% (3.2%) |
| | DoSRandom_0709 | 207 | 4.3% (5.4%) | 1.4% (2.1%) | 2 | 7.7% (10.7%) | 1.9% (3.2%) |
| | GridSybil_0709 attacker tracks (label 1) | 98 | 2.0% (3.1%) | 1.0% (2.7%) | 1 | 4.1% (5.6%) | 2.0% (4.1%) |

**What the table shows.**
- All 1416 families: 0 tracks flagged under every rule (no re-simulation).
- The leak is symmetric. The other 0709 families also have test cars whose GridSybil_0709 near-copy sits in train.
  The earlier note "1416 and the other 0709 families: 0%" does not hold for the 0709 families on these splits.
- Overall, benign test windows that have a near-copy in train:
  - all/T32_benign: 1,456 / 60,142 = 2.4% (strict 3 m); 3,369 = 5.6% (relaxed 3 m);
  - all/T32_benign_grid: 1,581 / 45,448 = 3.5% (strict 3 m); 3,125 = 6.9% (relaxed 3 m).
- Same-id check: a GridSybil_0709 track is never best-matched by the same vehicle id in DataReplay_0709. This confirms
  that a shared id is never the same car.

**AUROC with the flagged benign windows removed** (GridSybil vs benign test, mean over seeds):

| Model (score) | T | All | − strict 3 m | − relaxed 3 m | Ghost, − relaxed 3 m |
|---|---|---|---|---|---|
| One-class ConvAE (recon) | 32 | 0.734 | 0.731 | 0.727 | 0.773 |
| TimesNet (kNN-5) | 32 | 0.886 | 0.885 | 0.884 | 0.965 |
| Masked AE TabResnet (masked) | 32 | 0.696 | 0.693 | 0.690 | 0.726 |
| Supervised head (prob) | 32 grid | 0.929 | 0.929 | 0.930 | 0.999 |
| Unlabelled ConvAE (recon) | 32 grid | 0.612 | 0.607 | 0.602 | 0.619 |

Removing the flagged windows lowers the one-class and unlabelled AUROCs by 0.001–0.010; the supervised head does not move (0.929 → 0.929 / 0.930). Leaked benign windows score as "more normal"
than other benign test windows, so the leak slightly flatters the one-class numbers. The effect is far smaller than
the ghost / own-track effect. For T20 / T10 / T5, the T32_benign flags are mapped by track (same vehicle split); the
deltas are similar (see `results.json`).

## 4. Link starts at T = 32

Source: `link_start_audit.py`. Row-0 missing Δτ: only the first message of a link has no Δτ (asserted by the
builders), and the encoder inputs store it as 0 (= the train mean) with no flag. Checked on the stored values, row-0
`log_dtau == 0.0` happens **if and only if** the window starts its link: 0 exceptions across the 7 T32_benign splits
and the T32_benign_grid test split, which together hold 1,199,358 windows; `n_real_rows` = `n_messages` in every window. A model can therefore read "link
start" exactly from row 0.

Share of windows whose row 0 is the first message of the link (= share with missing row-0 Δτ). Whole link in
brackets (the window holds the entire link).

| Class (split) | n = 1 | n = 2 | n = 3 | n ≥ 4 | All |
|---|---|---|---|---|---|
| Benign (T32_benign test, 60,142) | 83.9% (83.9) | 81.2% (81.2) | 82.9% (82.9) | 79.7% (63.6) | 80.1% (66.2) |
| Benign (T32_benign train, 502,773) | 84.0% | 82.0% | 81.6% | 79.5% (63.6) | 80.0% (66.2) |
| GridSybil (test_gridsybil, 28,087) | 91.1% | 89.9% | 91.1% | 80.4% (65.4) | 82.5% (70.6) |
| — ghost (22,427) | 91.3% | 90.3% | 91.7% | 79.5% | 81.9% |
| — own-track (5,660) | 89.7% | 88.1% | 88.5% | 83.9% | 84.7% |
| DataReplay (76,283) | 100% | 100% | 100% | 100% | 100% (100) |
| DoSRandom (199,834) | 100% | 100% | 100% | 100% | 100% (100) |
| DoSDisruptive (199,826) | 100% | 100% | 100% | 100% | 100% (100) |
| T32_benign_grid test: benign / GridSybil | 83.3 / 91.0% | 80.7 / 90.9% | 83.4 / 91.5% | 79.5 / 79.9% | 79.9 / 82.1% |

Bin sizes:

| Class | n = 1 | n = 2 | n = 3 | n ≥ 4 |
|---|---|---|---|---|
| Benign test | 3,107 | 2,869 | 2,393 | 51,773 |
| GridSybil | 2,358 | 1,842 | 1,522 | 22,365 |
| DataReplay | 53,530 | 16,393 | 2,477 | 3,883 |
| DoSRandom | 177,476 | 17,582 | 4,253 | 523 |
| DoSDisruptive | 177,460 | 17,591 | 4,251 | 524 |

**Reading.**
- Every DataReplay / DoS window is a whole link that starts at its first message, because pseudonyms rotate every
  1–2 messages (F11).
- 16–19% of benign 1–3-row windows are tail crops of a longer link: they do not start the link and have a real
  row-0 Δτ. Among GridSybil short windows the share is 9–10%.
- So among short windows, "row-0 Δτ missing" (stored as exactly 0) and "whole link" separate DataReplay / DoS from
  benign with no learning: benign is 81–84% and DataReplay / DoS 100%. This adds to the window-length shortcut
  already documented (F11).

## Caveats

- The ghost rule rests on the pseudonym pattern. It is confirmed by ground truth only in 1416; 0709 rests on the same
  pattern plus the attacker's own GPS log (consistent, but noisy at about 5 m).
- The F14 rule thresholds come from the notes. The earlier T24 code and data are unavailable here, and the strict
  start rule gives lower shares than the old figure. Both strict and relaxed results are given. Pairs are searched
  only across families inside one group and time window.
- AUROCs come from score files present on 2026-12-05. Other agents' rescoring may add seeds: rerun `score_audit.py`
  and `assemble_results.py`. TimesNet has one seed.
- No change to splits or inputs. Repairing F13 / F14 (e.g. own-track relabelling, trajectory-linked split) would be a
  RULE 3 change and needs the user's decision.
