# RoadFM-Lite Research Plan

- **2026-12-22** — FLAIRS Tables S3–S5. At a retrospective 0.1% FPR cap, singleton recall was 0.970 for the physical rule and 0.178 for ConvAE (four-seed mean). Figure 4 shows raw and matched gains. On DoSRandom singletons a range, speed and acceleration rule scored 0.985 AUROC versus 0.987 for ConvAE. After matching query lengths, benign banks outscored mixed banks on all four attacks for both encoders and both seeds. Saved CPU evaluation and seed-level results in `baselinepaper/08-flairs/analysis/single_message/`. No split changes.

**2026-12-22 — FLAIRS reference audit.** Checked the 27 cited records and corrected attribution of prior metrics and dataset terminology. See `baselinepaper/08-flairs/reference-audit.md`. The seven-page PDF and ZIP pass verification. No experimental changes.

**2026-12-21 — FLAIRS manuscript clarification.** Separated T5/T32 ranking from T32 recall, documented the two spline diagnostics, added test prevalence to Table 4 and positioned the bank study against Latent Outlier Exposure and SoftPatch. No experiment or split changes.

**2026-12-21 — FLAIRS reporting revisions.** The abstract quantifies cross-scenario overlap and flags physical sender IDs unavailable to receivers. Table 4 compares mean within-fold recall with pooled recall at 1% FPR for all four attacks. Verified all 24 diagnostic values. No split or model changes.

**2026-12-21 — FLAIRS submission checks.** Independent internal review and public supplement rules recorded in `baselinepaper/08-flairs/SUBMISSION.md`. Review appendices may follow references. Separate HTML upload remains unconfirmed. No conference submission.

**2026-12-21 — CPU contamination pilot.** Frozen clean T32 TimesNet seed 1, DoSRandom cosine kNN-5. Replacing 100 of 10,000 benign references with training attacks reduced raw AUROC from 0.98381444 to 0.83308562 on the same 5,000 windows per class. Zero sampled train/test sender overlap. No split changes. This single pilot is separate from the 200,000-reference study. See `baselinepaper/08-flairs/analysis/bank_pilot/`.

**2026-12-21 — FLAIRS review 6.** The original supervised validation split overlapped the expanded transfer cohort. For all three rotating attacks, both classes now use only period–sender keys held out by both models. Training and validation overlap is zero after filtering. DoSRandom raw head AUROC is 0.726 versus 0.322. Only evaluation membership changed. Split assignments and model weights are unchanged. See `baselinepaper/08-flairs/analysis/revision5/overlap.csv`.

**2026-12-21 — FLAIRS review 5.** Updated the anonymous PDF, Overleaf ZIP and offline supplement. See `baselinepaper/08-flairs/analysis/revision5/README.md` for paired sender intervals and transfer, within-fold, period and decomposition checks. Review 6 supersedes the shared transfer comparison. At a 1% cap, within-fold recall was zero for metadata alone and 0.987 with ConvAE. No change to sender assignments, model training or submission status.

**2026-12-21 — Anonymous FLAIRS-40 review draft.** Use `baselinepaper/08-flairs/submission.pdf` and `flairs-overleaf.zip`. Six content pages with references starting on page six and ending on page seven. Verified against the conference kit and rebuilt with pdfLaTeX. Independent internal AI critique and statistical checks in `analysis/revision4/submission-audit.md`. T10 matched TabResnet SD corrected to 0.008 and unlabeled ghost ranges expanded to all six sizes. No split changes or submission.

**2026-12-21 — Four paper controls completed.** See `baselinepaper/experiments/controls/README.md` and `PROTOCOL.md`. Three Vertex Spot A100 jobs completed 39 fixed-budget ConvAE fits and three Gaussian projections. Original sender assignments unchanged. GridSybil T32 common-test AUROC was 0.678 for clean reconstruction, 0.605 for mixed reconstruction, 0.608 for supervised reconstruction and 0.916 for the classifier. GridSybil-only supervised replay scored 0.910 with oracle grouping and 0.904 with receiver grouping within each isolated fold. Gaussian kNN-5 scored 0.763. Fixed-link first-prefix reconstruction means ranged from 0.654 to 0.659. Keep these controls separate from the original sweeps. SHA-256 receipts, independent AUROCs and sampled CPU inference passed. Both manuscripts, Overleaf packages and the downloadable supplement now include these controls. All 82 files in the private HF archive `bibekgupta3333/roadfm-lite-timesnet/paper/paired-controls-20261221` at revision `e97cfe136d48bf45ea697d7a490bc614355a4dc8` passed download verification.

**Thesis:** *RoadFM-Lite — A Self-Supervised Foundation Model for Road-Network-Grounded Trajectory Representation with Application to Sybil Attack Detection*
**Student:** Bibek Gupta · Florida Polytechnic University · Fall 2025 – Spring 2026
**Companion documents:** `proposal/proposal-draft.md` (full proposal), `docs/planning/wbs.md` (proposal-phase WBS), `tracker.html` (live task tracker)

---

## Introduction

Vehicular crowdsensing systems reward vehicles for reporting traffic and environmental data, which makes them a target for **Sybil attacks**: one adversary forges many vehicle identities to inject fabricated Basic Safety Messages and claim unearned rewards. Forged messages often look locally plausible — position, speed, and heading fall in realistic ranges at each time step — while the fabrication only shows up as replay artifacts, temporal discontinuities, or physically unrealistic motion over longer windows.

This plan operationalizes the thesis proposal into six executable phases. The approach: pretrain a compact **Transformer encoder-decoder** on unlabeled VeReMi trajectory windows using two self-supervised objectives — **Masked Trajectory Reconstruction (MTR)** and **Trajectory Consistency Prediction (TCP)** over synthetic corruptions (replay, local shuffle, speed-scale, position-offset) — then discard the decoder and evaluate the encoder on Sybil detection. Because VeReMi is generated by SUMO on a real urban road network (Luxembourg scenario), the representations are *implicitly road-network-grounded* without needing an explicit road graph or map-matching.

### Research question

> Does a self-supervised trajectory foundation model trained on road-network-grounded vehicular message traces produce representations that improve Sybil detection relative to supervised-only baselines, particularly under few-shot supervision and scenario-holdout evaluation?

### Hypotheses

| ID | Hypothesis | Tested in |
|----|-----------|-----------|
| H1 | Self-supervised pretraining beats the *same encoder trained from scratch* on Sybil detection | Phase 5 (main comparison) |
| H2 | Pretraining improves **label efficiency** — the advantage is largest at small K (5/10/20-shot) | Phase 5 (few-shot protocol) |
| H3 | Pretraining reduces performance loss under **scenario holdout** (train 0709 → test 1416, and swap) | Phase 5 (holdout protocol) |
| H4 | MTR, TCP, delta features, and window length each contribute measurably (ablatable) | Phase 5 (ablation study) |

### Phase map

| Phase | Name | Goal | Status |
|-------|------|------|--------|
| 0 | **Proposal & Planning** | Idea, literature survey, gap/novelty analysis, proposal, defense | 🟡 In progress |
| 1 | **Data Understanding** | Know the benchmark cold: scenarios, fields, attacks, balance, leakage risks | 🟡 In progress |
| 2 | **Feature Engineering** | Leakage-safe windows, features, normalization, corruption operators | 🟡 In progress |
| 3 | **Methodology** | Encoder-decoder architecture, MTR + TCP pretraining, downstream heads | 🟡 In progress |
| 4 | **Baselines** | From-scratch encoder, feature-engineered RF, supervised BiLSTM | ⬜ Todo |
| 5 | **Experiments** | Few-shot, zero-shot, full supervision, scenario holdout, ablations | ⬜ Todo |
| 6 | **Results & Discussion** | Tables, figures, error analysis, thesis chapters, paper draft | ⬜ Todo |
| 7 | **Thesis Writing** | Chapters from Introduction through Conclusion, references, formatting | 🟡 In progress |
| 8 | **Defense & Submission** | Advisor/committee review, defense, final submission, code archive | ⬜ Todo |


### Pretraining plan — advisor's TimesNet SSL design (recorded 2026-09-30; corrected plan adopted 2026-10-05)

**2026-12-21 — T32 Mix10 evaluation completed.** Both paper formats now include the operating points, scoring comparisons and reference-bank results in Tables 4, 6 and 7. Table 5 reports three-seed TimesNet kNN-5 AUROC of 0.964 for ghosts and 0.571 for genuine tracks. The eight pretrained checkpoints and eight random controls for seeds 1–2 were scored on Vertex. Across seeds 0–2, kNN-5 AUROC dropped by 0.103 on GridSybil, 0.305 on DataReplay, 0.743 on DoSRandom and 0.443 on DoSDisruptive. The bank comparison uses seeds 1–2. Seed 0 agrees on scaling, counts and test IDs but its original training shards remain unverified. See `src/model/all_t32_benign/experiments/mix10_evaluation/` for the paired results, low-FPR metrics and sensitivity analysis.

**2026-12-21 — T32 Mix10 training completed.** Seeds 1 and 2 each finished all four attacks on Vertex. All eight runs reached 20 epochs. The training report checks 310,800 updates against the epoch histories and selected checkpoints. See `src/model/all_t32_benign/experiments/mix10_training.ipynb`. The evaluation above documents the input compatibility checks.

**2026-12-20 — FLAIRS evaluation revision.** See `baselinepaper/08-flairs/analysis/revision4/` and `supplement.html`. Recomputed 16 notebook-derived AUROCs at source precision. Reported T32 average precision, recall at deterministic test FPR caps, separate validation calibration, link and sender aggregation, genuine-track intervals and paired TimesNet neighborhood comparisons. Length gives zero recall under all three caps. No split changes. This revision initially reported only Mix10 seed 0.

**2026-12-20 — Mix10 seeds 1 and 2 started training.** Both initial jobs failed during staging before training. After fixing nested directory creation, all eight workers passed preflight on the retry. Two Vertex AI Spot A100 jobs in us-central1, one per seed, each running GridSybil, DataReplay, DoSRandom and DoSDisruptive concurrently with separate checkpoints. Each job has an 18-hour execution limit. The pinned HF revision `6cf717d8eb86ef31d622775b6c34d355a61aef86` contains regenerated inputs. Train and validation contain 558,637 and 72,570 windows per attack. Vehicle assignments match clean T32. Verify completion, evaluate against the matching input revision and check compatibility with seed 0 before aggregating. Private job specifications and IDs are in `src/runs/pretraining/all/mix10-vertex-20261220/`.

**2026-12-20 — Mix10 throughput benchmark only.** One Vertex Spot A100 40 GB, seed 1, short mode, one epoch per process. Each attack used a 10% mix sampled within its existing train and validation splits (20,000 and 10,000 windows). GridSybil alone completed 75 updates in 157.2 s. All four attacks together completed 284 updates in 159.4 s with no skips (3.74x aggregate updates/s relative to GridSybil alone, including setup and validation). Peak sampled device memory was 8,785 MiB and mean sampled GPU utilization was 90.7% during the concurrent phase. Different batch lengths and counts limit extrapolation. No full Mix10 seeds 1–2 trained. Local benchmark logs in `src/runs/pretraining/all/mix4-benchmark-20261220/`.

**2026-12-20** — Clean T32 seeds 1 and 2 finished on Vertex AI Spot A100 after the single-chip TPU timing trial was stopped. Both completed 20 epochs (37,220 updates each). The vehicle split and objectives are unchanged. Across seeds 0–2, GridSybil test window AUROC averaged 0.885 for kNN-5, 0.879 for Mahalanobis and 0.741 for reconstruction. Random-init kNN-5 averaged 0.840. Seed 0 used a T4 and a different PyTorch version. All 144 aggregate AUROCs were recomputed from saved scores.

The advisor proposed a revised method: a **TimesNet** encoder (4 TimesBlocks + global average pooling) over
13-feature BSM trajectories (sender-claimed and receiver-observed position/velocity, acceleration, time of day,
Δτ), pretrained without attack labels on **masked reconstruction + three physical-constraint heads +
SimCLR/InfoNCE contrastive learning**. Few-shot fine-tuning (supervised contrastive, then a memory bank with
FAISS kNN scoring) is deferred. Full WBS: `docs/plan/stage1-ssl-wbs.md` (pretraining ≈ 45 working days, 38 tasks, S1.0–S1.4; fine-tuning ≈ 14.5
days, 9 tasks, S2.0–S2.3, deferred; plus the hyperparameter sweep plan); corrected plan in the professor's format: `docs/plan/clarification.md`; interactive version: `stage1-plan.html` (plain-language review of 19 issues in the plan with measured evidence, fixes and questions for the advisor — added 2026-10-04; task tracker, a 12-slide presentation of steps 1–2, Step 1 pipeline diagrams and data charts, a TimesNet architecture diagram and an interactive FFT/fold explainer — added 2026-10-01; synthetic signals are labelled illustrative on screen).

This changes the method described in `proposal/main.tex` (Transformer encoder-decoder, MTR + TCP). **Decision
D9 (2026-10-05, student): the deviation is accepted** — the advisor's pretraining plan supersedes the proposal's
method, deviating from `main.tex` is not treated as an issue, and no `main.tex` revision is required before
pretraining work (former task S1.0.3 removed).

**Corrected plan adopted (2026-10-05, student decision):** `docs/plan/clarification.md` rewrites the advisor's
plan with every fix from the review, and decisions D1–D8 are adopted as written there:

| ID | Adopted (digest; full text in `stage1-ssl-wbs.md` §1) |
|---|---|
| D1 | Network-heard pseudonym sequences (de-duplicated by `messageID`), **T = 64** (128 as sensitivity), fixed length, equal windows per vehicle |
| D1′ | Revised 2026-10-06 (user): prepared data keeps the receiver's view as VeReMi recorded it — every received copy kept, one prepared file per raw trace file, links = what one receiver heard from one (pseudonym, sender) pair; fixed-T windows are cut later from links |
| D2 | "Receiver observed" = the receiver's own GPS position and velocity at rcvTime |
| D3 | sin/cos time of day **dropped**; replaced by range + bearing to the claimed position; log-Δτ kept (13 features; bearing = one wrapped angle, not sin/cos — 2026-10-06) |
| D4 | Physics heads **P1–P3 detect injected violations** (speed spike / position jump, speed without matching positions, impossible turn; p = 0.5); original H1–H3 rules are diagnostics only |
| D5 | **TCP dropped** (covered by the injected-violation heads) |
| D6 | Hard negatives: same 50 m grid cell, same group, different pseudonym, ≥ 10 min apart (β = 0.5) |
| D7 | Normalised losses; λ1 = 1, λ3–λ5 = 0.3, λ2 ∈ {0.1, 0.3, 1} + one uncertainty-weighting run; label-free checkpoint selection |
| D8 | **Re-split** on (scenario group, physical vehicle) across the 4 scenarios and the group's time windows — **RULE 3 split change, executed 2026-10-06** in `src/pipeline/input_representation.ipynb` |
| D8′ | ⚠ **RULE 3, 2026-10-08 (user):** benign + GridSybil encoder input split 90 / 10 train / test by sender vehicle (seed 0, stratified; 338,001 / 38,426 windows); pretraining check set = 10% of train vehicles; no val split; ⚠ **RULE 3, 2026-10-28:** `T48_tvt` = 80 / 10 / 10 train / val / test, test unchanged (see split record); ⚠ **RULE 3, 2026-10-29:** `all/T32_benign` = new 80 / 10 / 10 vehicle split over all 8 folders (see split record; F14 limitation); ⚠ **RULE 3, 2026-11-03:** `all/T32_benign_grid` = new 85 / 7.5 / 7.5 vehicle split over all 8 folders, benign + GridSybil for supervised training (see split record; F14 limitation) |
| D9 | Deviation from `proposal/main.tex` accepted |
| D10 | TimesNet d_ff = d = 128 (no bottleneck; 4,595,840 params) — **width part superseded by D12**; P1–P3 hidden width d stays (2026-10-08, student) |
| D11 | d = 512 (d_ff = 512, 73.4M-param encoder) — **superseded by D12**; TimesNet only in the code stays in force (2026-10-08, student) |
| D12 | **d = 128, d_ff = 64** — the professor's plan (encoder 2,301,312 params, 2,402,448 with heads); d_ff = 128 and d = 256 / 512 are ablations chosen only by evidence (2026-10-08, student) |
| D13 | Robust scaling (median / IQR + soft tail) for claimed_pos and range in pretraining; NT-Xent masks same-broadcast pairs (2026-10-08) |
| D14 | Pretraining speed: **length-bucketed batches** (shuffled within each window length, batch order shuffled per epoch, every train window once per epoch), batch 256; `npm run train:full` lifts the 8 h cap (2026-10-08, user) |

Updated 2026-10-06: the WBS now carries the adopted fine-tuning tasks (deferred until pretraining ends) and a sweep plan
stating, for each hyperparameter, whether it is chosen label-free in pretraining or on validation in fine-tuning.
**Prepared data rebuilt in the receiver's view (2026-10-06, D1′, user's instruction).** `src/pipeline/input_representation.ipynb`
now keeps **every received copy** (no de-duplication — VeReMi is designed as per-receiver logs) and writes one
prepared JSON per raw trace file, mirroring `data/VeReMi-Dataset/<Family>_<group>/<run>/`, plus `index.json`
(labels from file names, vehicle split over sender vehicles 4,730 / 526 / 1,126 / 1,126 — RULE 3, train-only
normalisation, counts, provenance). 23,032 files, 20,364,658 messages, 5,321,657 links, 2.9 GB, 66 s. Attack
messages are all present (e.g. DoSRandom_0709: 1.74 M messages) but DataReplay/DoS links are 1–2 messages long,
so no link of theirs reaches 64 — how to form encoder windows from links is the next decision. The earlier
de-duplicated T64/T128 output was replaced.

**Fixed T = 64 for every window (2026-10-06, user's choice; supersedes the bucketed layout below).** Same crop,
but every window is padded to 64 rows + mask (`buckets = (64,)`): 376,427 windows of 64 × 13, 71.0% padding,
1.8 GB in 39 shards (`<split>/b64/`). EDA (`src/eda/benign_gridsybil/eda_encoder_input_T64.ipynb`): no single feature separates the
classes (|AUC − 0.5| ≤ 0.04); length-only AUC 0.531; an unmasked mean leaks length (log_dtau AUC 0.492 → 0.442),
so the encoder must use the mask. Masking in the model is blocked on the torch env (S1.0.4).

**Encoder notebook (2026-10-07, no training):** `src/model/benign_gridsybil/encoder_T64.ipynb` builds the masked TimesNet encoder (2,301,312 params at d = 128, d_ff = 64, D12; 4,595,840 with d_ff = 128 under D10, superseded), the untrained heads (reconstruction, P1–P3, projection) and the loss definitions; checks pass (padding ignored exactly, batch-invariant, CPU = MPS). Training env pinned (`.venv-train`, torch 2.14.1).

**Encoder consolidated (2026-10-07):** one notebook `src/model/benign_gridsybil/encoder_T64.ipynb` builds the TimesNet encoder and the Transformer ablation with the same (x, mask) → (H, z) API and checks both (all pass); the draft pretraining script was removed at the user's request (S1.3 not started).

**⚠ RULE 3 split change (2026-10-08, student):** the benign + GridSybil encoder input (`src/pipeline/benign_gridsybil/encoder_input_T64.ipynb` → `src/data/encoder_input/benign_gridsybil/T64/`) now uses a **90 / 10 train / test split by sender vehicle**, seeded (0), stratified by (scenario group, class): 5,180 / 575 vehicles, 338,001 / 38,426 windows (89.8% / 10.2%), 0 vehicles in both. It replaces the four-way split (train / pretrain_val / val / test) from `index.json` for this data; `index.json` itself is unchanged. Reason: more training data. Pretraining's label-free check set is now 10% of the train sender vehicles (carved by `FeatureShards` in `src/model/benign_gridsybil/timesnet/data.py`), test is never opened in pretraining. Consequence: no separate val split — fine-tuning thresholds / few-shot model selection will need a vehicle-level hold-out from train (to decide).

**⚠ RULE 3 split change (2026-10-28): benign + GridSybil T48 train / val / test** (`src/pipeline/benign_gridsybil/encoder_input_T48_tvt.ipynb` → `src/data/encoder_input/benign_gridsybil/T48_tvt/`): **80 / 10 / 10 train / val / test by sender vehicle**, seeded (0), stratified by (scenario group, class), using the same shuffle as the 90 / 10 split: test = the first 10% of each stratum (**unchanged**: identical 574 test vehicles and 40,469 test window ids as T48), val = the next 10% (575 vehicles, 39,332 windows), train = the rest (4,603 vehicles, 316,050 windows); train ∪ val = the old T48 train, no vehicle in two splits; val share per stratum 9.98–10.06%. Normalisation is fitted on the new train only (mean shift ≤ 0.007 of the old std, std change ≤ 3.5%). **Why:** a fixed on-disk validation split for model selection and threshold calibration (closes the "no separate val split" consequence of D8′ for this input). The 90 / 10 trees (T64, T48, T46) keep their split. Verified read-only 2026-10-28 (all checks pass).

**⚠ RULE 3 split change (2026-10-29): benign-only all-folder T32 input** (`src/pipeline/all/encoder_input_T32_benign.ipynb` → `src/data/encoder_input/all/T32_benign/`): a **new 80 / 10 / 10 train / val / test split by vehicle key** `<group>:<sender vehicle>` (the T24 notebook's key, one split per key across the 4 families of a group, F1) over **all 8 folders**; strata = (group, class of the key = its known attack codes over the families), seeded (0) shuffle stratum after stratum, test = first 10%, val = next 10%, train = rest (the T48_tvt rule); 7,511 keys in 6 strata, val / test share 9.9–10.1% per stratum. Not the T24 split (90 / 10, T64 vehicles kept) and not T48_tvt's. train / val / test = benign windows only (senders with code 0, never attackers in their folder; 0 removed), 4,206 / 524 / 525 benign vehicles, 502,773 / 65,313 / 60,142 windows; `test_gridsybil` / `test_datareplay` / `test_dosrandom` / `test_dosdisruptive` = attack windows of test vehicles only. Normalisation from benign train real rows. **Why:** one-class (genuine-only) training on every family's benign traffic, with all four attacks for evaluation. **Limitation F14:** GridSybil_0709 is a re-simulation with different vehicle ids, so a key shared with another 0709 family is not the same car; near-copies of GridSybil_0709 cars can straddle splits (not measured here). Verified read-only 2026-10-29 (all checks pass: labels, attacker exclusion, split re-derived = metadata, message accounting, normalisation, shapes, 200-window spot check).

**⚠ RULE 3 split change (2026-11-03): supervised all-folder T32 input, benign + GridSybil** (`src/pipeline/all/encoder_input_T32_benign_grid.ipynb` → `src/data/encoder_input/all/T32_benign_grid/`): a **new 85 / 7.5 / 7.5 train / val / test split by vehicle key** `<group>:<sender vehicle>` (T24 / T32_benign key, one split per key across the 4 families of a group, F1) over all 8 folders; strata = (group, class of the key), seeded (0) shuffle stratum after stratum, test = first max(1, round(0.075 n)), val = next, train = rest; 7,511 keys → 6,383 / 564 / 564, val / test share 7.43–7.59% per stratum. Not T32_benign's 80 / 10 / 10 split. Content: benign windows (code 0, never attackers in their folder; 0 removed) from all 8 folders + GridSybil (code 16) windows of the 2 GridSybil folders, both in their vehicle's split; DataReplay / DoS attack windows and 306 unknown-label GridSybil_0709 windows dropped; `_info` label 0 Benign / 1 GridSybil (`attack_code` kept). train / val / test = 779,087 / 67,582 / 67,100 windows (GridSybil 31.3 / 30.0 / 32.3%). Normalisation from train real rows (benign + GridSybil). **Why:** supervised training (user, 2026-11-03) on every family's benign traffic vs GridSybil. **Limitation F14:** GridSybil_0709 near-copies of other 0709 cars can straddle splits (not measured). Verified read-only 2026-11-03 (27 / 27 checks: labels, attacker exclusion, split re-derived = metadata, every message in one window, normalisation, shapes, 200-window spot check).

**Decision (2026-11-15, user): TimesNet one-class pretraining on `all/T32_benign`** (`src/model/all_t32_benign/`, `src/pipeline/all_t32_benign/`, npm `t32b:*`, for EC2). Training data = the benign windows of all 8 folders, i.e. selected with attack labels (one-class / semi-supervised setting); the code never opens a label file in training, but this is **not** the label-free pretraining of `model-grid` / `model-all`. Reuses the on-disk 80 / 10 / 10 split of 2026-10-29 (**no RULE 3 change**); benign val = label-free checkpoint choice + thresholds; evaluation = one-class scores (recon, Mahalanobis, kNN) per attack split vs benign test, with length-only baseline and a random-init control, comparable with `task/autoencoder_benign_t32` (same test windows). Fixes over model-all: X1 (LR horizon = real updates), X9 (GPU provenance); X3 left as a flag, default off. Why T32: the one-class ConvAE scored best there (0.736), but that cell also differs in data source from T48 / T64 (benign of 2 vs 8 folders), so "best" is not established.

**Result (2026-11-16, seed 0, `model-t32b-seed0`):** 20 epochs, healthy (no NaN / overfitting / collapse, X1 fixed). Frozen-encoder one-class GridSybil window AUROC kNN k5 0.886 / Mahalanobis 0.880 vs random-init 0.839 / 0.673 vs length only 0.559 (holds within length bins); DataReplay / DoS decided by length (0.95–0.97), no pretraining gain. Independently recomputed. One seed; seeds 1, 2 pending. On HF (`runs/model-t32b-seed0`, `evaluations/…`). Details: `src/runs/evaluation/all/T32_benign/model-t32b-seed0/ANALYSIS.md`.

**Decision (2026-11-23): mix10 contamination inputs** (`src/pipeline/all/encoder_input_T32_mix10.ipynb` → `src/data/encoder_input/all/T32_mix10_<attack>/`, one per attack GridSybil / DataReplay / DoSRandom / DoSDisruptive): train and val = the `all/T32_benign` benign windows + attack windows of the **same split's vehicles** making up 10% (unlabelled contamination: training and checkpoint selection never read labels; labels only select the mix) — train 502,773 + 55,864, val 65,313 + 7,257; test splits unchanged (identical window ids, in order, `_info` sha256-equal); normalisation refit on the mixed train. **Split = `all/T32_benign`'s 80 / 10 / 10 vehicle-key split, no RULE 3 change** (judges: every contaminant vehicle key is in the same split in T32_benign, 0 vehicles in two splits, 0 test vehicles in train / val). Evaluation thresholds come from the mixed val (`evaluate.py --allow-val-attack CODE`, opt-in, default off). Why: how much an unlabelled contaminated "benign" training set hurts one-class detection. Side experiment (`src/model/all_t32_benign/experiments/`); F14 applies. **Inputs on HF (2026-12-16):** the four trees were rebuilt from the verified raw tree after the EC2 host that held them was gone — 245 files each, 3.44–3.48 GB, vehicle split / test counts / test window ids identical to `all/T32_benign`, train +55,864 and val +7,257 attack windows (10.00% each) — and are now at `all/T32_mix10_<attack>/` in private `bibekgupta3333/roadfm-lite-encoder-input` with `manifests/all/T32_mix10_<attack>.json` (fetch: `download-encoder-input --input all/T32_mix10_<attack>`, no raw data or rebuild needed).

**Result (2026-11-24, seed 0, `model-t32m10-<attack>-seed0`):** 4 runs, 20 epochs each, healthy (LR → 0, 0 skipped); every evaluation independently recomputed (max |Δ| = 0, PASS-WITH-NOTES). The contaminant's own window AUROC kNN k5 / Mahalanobis falls vs the clean run: GridSybil 0.778 / 0.732 (clean 0.886 / 0.880), DataReplay 0.525 / 0.852 (0.840 / 0.946), DoSRandom 0.208 / 0.244, below chance (0.971 / 0.960), DoSDisruptive 0.444 / 0.736 (0.859 / 0.954); the drop holds inside length bins. For GridSybil and DoSDisruptive the judges' subsample refits put nearly all of it on fitting the scorers (Mahalanobis, kNN bank) on the contaminated train — a benign-only fit with the mix10 encoder gives 0.887 / 0.878 and 0.989 / 0.928 (Maha / kNN-5); for DoSRandom encoder training adds a large second drop (random-init with mixed fit 0.698 kNN-5, trained 0.208). Short-window attacks spill onto each other (DataReplay → DoSDisruptive kNN 0.434); GridSybil contamination spills ≤ 0.03. Length alone still beats every learned score on DataReplay / DoS (F11). One seed, not a result; seeds 1, 2 not run. Benign-only scorer fit = out of scope until the user says so. Stale strings in `summary.md` / `summary.json` ("benign val" thresholds / recon fill: actually the mixed val). On HF (`runs/`, `evaluations/`, `judges/model-t32m10-<attack>-seed0`). Details: `src/model/all_t32_benign/experiments/README.md`.

**Decision (2026-11-25): small-window inputs T = 20 / 10 / 5** (`src/pipeline/all/encoder_input_T{20,10,5}_benign{,_grid}.ipynb` → `src/data/encoder_input/all/T{20,10,5}_benign{,_grid}/`, npm `pipeline:encoder-input:all-t{20,10,5}-benign{,-grid}`; copies of the T32 builders with `seq_len` = crop stride = T): **the `all/T32_benign` (80 / 10 / 10) and `all/T32_benign_grid` (85 / 7.5 / 7.5) vehicle-key splits are reused unchanged — no RULE 3 change** (verified per input against its T32 counterpart: same vehicle keys per split, every link in the same split with the same message count, identical normalisation; 55 / 35 checks PASS). F14 applies as for T32. On private HF `roadfm-lite-encoder-input` at `all/T<T>_<kind>`. Why: extend the baseline grid (T64 / T48 / T32) to short windows, closer to the 1–3-message links of DataReplay / DoS (F11).

**Result (2026-11-26, seeds 0–3, side experiments, not thesis results, judged: all PASS or PASS-WITH-NOTES):** the baseline grid extended to T20 / T10 / T5 — one-class ConvAE `task/autoencoder_benign_t{20,10,5}`, unlabelled `task/autoencoder_t{T}`, supervised `task/autoencoder_st_t{T}`, masked AE TabMlp / TabResnet (`task/masked_autoencoder`, `--window 20|10|5`); 60 runs on EC2, on private HF. GridSybil test window AUROC, mean ± sd, T20 / T10 / T5 (T32): one-class ConvAE recon 0.756 ± 0.010 / 0.759 ± 0.002 / 0.782 ± 0.002 (0.734); unlabelled ConvAE recon 0.619 / 0.636 / 0.643 (0.612), Mahalanobis 0.468 / 0.530 / 0.580 (0.421); supervised head 0.924 / 0.916 / 0.909 (0.929); masked AE masked recon TabMlp 0.667 / 0.668 / 0.653 (0.657), TabResnet 0.707 / 0.693 / 0.685 (0.696). Reading: one-class and unlabelled reconstruction improve as T shrinks, the masked AE peaks near T20 and stays below the one-class ConvAE, the supervised head drops slowly; DataReplay / DoS stay at or below length only (0.94–0.97) except DoSRandom reconstruction (0.98–0.99), as at T32 (F11). Window-level AUROCs at different T are on more, shorter windows of the same test vehicles. Tables: `baselinepaper/01-our-studies/inventory.md` section W, package READMEs.

**⚠ RULE 3 (2026-10-08): all-data T24 encoder input** (`src/pipeline/all/encoder_input_T24.ipynb` → `src/data/encoder_input/all/T24/`): 90 / 10 train / test by vehicle key across all 8 folders; vehicles of the T64 input keep their split (5,755, verified against disk), 1,756 others seeded (0) 90/10 stratified by group × attacker-in-any-family; 7,511 vehicles (6,760 / 751). **F14 (2026-10-08, open):** GridSybil_0709 is a separate re-simulation of the 0709 traffic (run folders dated 2025-11-15, different vehicle ids); a shared id is never the same car. In the all-data T24 input the vehicle-key split therefore lets 2.5–5.9% of GridSybil_0709 test benign identities have a near-copy in train within 1 m (≈ 8–10% within 3 m; near-full copies 0.4–1.0%). 1416 and the other 0709 families: 0% (no leak). Fix option: link cars across families by trajectory (same start ±1 s / 10 m, median gap ≤ 3 m over ≥ half the track), union-find, split by component (RULE 3 change). The benign + GridSybil T64 input is not affected (one family only).

**Status 2026-10-07:** input representation done for benign + GridSybil (S1.1.2–S1.1.5); S1.1.6 shortcut probes
partly done in the EDA (length AUC 0.531); next is S1.0.4 (torch env) → S1.2 TimesNet encoder with masked pooling
and masked losses. DataReplay / DoS windows (receiver time window) remain open.

Earlier — **Crop + length buckets + mask, max T = 64 (2026-10-06, adopted after research).** `src/pipeline/benign_gridsybil/encoder_input_T64.ipynb` now
cuts every benign / GridSybil link into non-overlapping pieces of at most 64 messages, assigns each piece to the
smallest bucket of {8, 16, 32, 64} that fits and pads only to that size with a mask (1 = real). All 6,980,356
messages are used once: 376,427 windows (train 236,432 / pretrain-val 28,406 / val 57,621 / test 53,968), 26.3%
padding (b08 50.7%, b16 23.7%, b32 28.0%, b64 19.5%; 71.0% if everything were padded to 64), 1.0 GB in 48 shards
(one split × bucket each). Rationale and references: `docs/plan/stage1-preprocessing-feature-engineering.md`.
Open: 1–3-message windows (benign 13.9% vs GridSybil 20.2% → possible length shortcut; `min_messages` floor
option); the encoder must use the mask (masked pooling and losses).

Earlier the same day — **Padding removed (2026-10-06, user's decision).** TimesNet's FFT and convolutions would read padding rows as
data, so the encoder input now keeps only full windows of exactly 64 real messages: 22,976 windows (train 4,776
benign + 9,349 GridSybil / pretrain-val 481 + 1,232 / val 1,066 + 2,569 / test 1,111 + 2,392), 153 MB, no mask.
Trade-off: only 1,470,464 of the 6,980,356 kept messages are used (benign 18.2%, GridSybil 22.8%); links shorter
than 64 are unused. Options if more data is needed: shorter T, overlapping windows (stride < 64), or masked padding.

Earlier the same day — **Encoder input, benign + GridSybil, T = 64 (2026-10-06, user's choice).** `src/pipeline/benign_gridsybil/encoder_input_T64.ipynb` reads the
two GridSybil scenario folders of the prepared data, keeps benign + GridSybil senders (271 unlabeled links dropped),
cuts every link into non-overlapping 64-row windows with **end padding + mask** (every message used once), splits by
sender vehicle (index.json), normalises with train-only statistics, and writes sharded JSON to
`src/data/encoder_input/benign_gridsybil/T64/`: 376,427 windows (train 236,432 / pretrain-val 28,406 / val 57,621 / test 53,968),
1.8 GB. Padding ≈ 69–72% of rows (median 12–15 real messages per window); a padding-only probe gives val AUC 0.531.

Earlier the same day: **S1.1 redone as a notebook (2026-10-06) — ⚠ RULE 3: the vehicle-grouped split is in force again.**
`src/pipeline/input_representation.ipynb` reads the whole raw dataset and writes the encoder input as JSON only into
`src/data/prepared_data/T64/` and `T128/` (`{train,pretrain_val,val,test}.json` = inputs only;
`*_info.json` = labels/vehicle for evaluation; `metadata.json` = train-only normalisation + provenance).
T = 64: 15,904 samples, split train 9,964 / pretrain-val 1,196 / val 2,365 / test 2,379 (5,356 vehicles, none
shared). S1.1.1 (leak audit script) and S1.1.6 (shortcut probes) are not part of the notebook.

Earlier the same day: **S1.1 removed (user's request).** The S1.1 code in `src/` and the prepared data (`src/data/`,
`data/prepared_receiver/`, incl. the new `idx_*_rx.npy` split) were deleted; S1.1 tasks are back to *not done* and
the **D8 split is not in force** (the v1 `idx_*` files were never touched). Kept as evidence from that run:
- **F1 confirmed by script:** 89.7% of benign test identities (2,283 / 2,546) — note
  `docs/research-notes/data_understanding/cross-scenario-leak.md`.
- **F11:** at T = 64, pseudonym-level sequences kept benign 70.5%, GridSybil 48.5%, DataReplay 1 sample, DoS 0
  (user decision at the time: keep pseudonym-level).
- **F12/F13:** primary-listener range 36 / 348 m; GridSybil ghosts share pseudonym 1 in every GridSybil run.
- **D8 refinement:** group key = (scenario group, physical vehicle) — vehicles cross time-window boundaries.
- Shortcut probe on that data: sequence length AUC 0.551, time of day 0.544, run id 0.886.

Few-shot fine-tuning defaults adopted at the same time: train on A16/A18/A19 (+ benign), hold out A17 DataReplay; memory bank
from unlabeled training embeddings with K, θ chosen on val; FL as deployment motivation only. The professor is
shown the corrected plan (S1.0.1); any objection is recorded as a change. Next executable steps: S1.1.1 (leak
audit) and S1.2.x (encoder) need nothing else; S1.1.2 needs the user's OK to write `data/prepared_receiver/`.
Findings from checking the plan against the data (details and evidence in the WBS §0):

- **F1 — cross-scenario train/test leak (RULE 3, see Known risks below).**
- **F2 — the existing TCP objective is trivial:** `models/transformer_model.ipynb` cell 7 uses all-zero TCP
  labels and applies no corruption; masks are shared across a batch. The v1 pilot is effectively MTR-only.
- **F3 — only A0 + A16–A19 exist locally** (A16 = GridSybil, A17 = DataReplay). Fine-tuning's A1–A4/A9 classes need
  the full 19-type VeReMi-Extension (new dataset, RULE 7); its "A16 data replay" hold-out is A17.
- **F4 — 1 Hz beacons** (Δτ median 1.000 s; `rcvTime == sendTime`), not 100 ms.
- **F5 — time of day separates 0709 from 1416 perfectly** → dropped (D3).
- **F8 — physical head H1 as specified is an attack-label proxy** (flags 0% of benign, 84–88% of DoS/Grid
  windows; P(attack | flag) = 1.000); H2 has no local map and no violations above 70 km/h; H3 fires on 33% of
  benign windows. Heads renamed **P1–P3** to avoid clashing with hypotheses H1–H4, and redesigned to detect
  injected violations (D4).

Task mapping (superseded / modified / kept / deferred) is in the WBS §3 and now applies; the phase tables below
keep their historical statuses, and pretraining progress is tracked in the WBS / `stage1-plan.html`.

---

## Phase 0 — Proposal & Planning

The pre-research phase: define the idea, position it against the literature, and get the proposal approved. Most artifacts already exist from the proposal effort.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 0.1 | Research idea & scope definition | ✅ Done | `docs/research-notes/research-idea-seed.txt` (superseded by proposal) |
| 0.2 | Literature survey (annotated related papers) | ✅ Done | `docs/research-notes/related-papers.md` (top-30 annotated) |
| 0.3 | Gap analysis vs existing literature | ✅ Done | `docs/research-notes/gap-analysis.md` (10 gaps) |
| 0.4 | Novelty analysis of RoadFM-Lite | ✅ Done | `docs/research-notes/novelty-analysis.md` |
| 0.5 | Work breakdown structure (WBS) | ✅ Done | `docs/planning/wbs.md` |
| 0.6 | Proposal document (main.tex + draft) | 🔶 Partial | `proposal/main.tex`, `proposal/proposal-draft.md` |
| 0.7 | Proposal presentation slides | 🔶 Partial | `proposal/thesis-proposal-presentation.html` |
| 0.8 | Proposal defense & committee approval | ⬜ Todo | Committee sign-off |
| 0.9 | Pretraining / fine-tuning WBS for the adopted TimesNet SSL plan (F1–F10, 38 + 9 tasks, sweep plan) | ✅ Done | `docs/plan/stage1-ssl-wbs.md` |
| 0.10 | Corrected plan in the professor's format + what changed and why + Q&A | ✅ Done | `docs/plan/clarification.md` (sharing it with the professor is S1.0.1) |
| 0.11 | Interactive pretraining / fine-tuning page (per-task ticks, plan review, diagrams, slides) | ✅ Done | `stage1-plan.html` |
| 0.12 | Decision record D1–D9 (adopted 2026-10-05) + task mapping | ✅ Done | "Pretraining plan" section above (= S1.0.2) |

---

## Phase 1 — Data Understanding

**Goal:** understand the VeReMi Sybil benchmark well enough that every later modeling and split decision is defensible in the thesis defense. The local dataset covers 4 Sybil attack families × 2 scenario groups (`0709`, `1416`), ~13 GB of raw line-delimited JSON traces.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 1.1 | VeReMi-Extension structure: scenarios, JSON message logs, ground-truth files | ✅ Done | `docs/research-notes/data_understanding/veremi-dataset-structure.md` |
| 1.2 | Characterize the 4 Sybil attack types (DataReplay, DoSDisruptive, DoSRandom, Grid) vs benign | ✅ Done | `docs/research-notes/data_understanding/attack-taxonomy.md`, `results/figures/eda/attack_trajectory_examples.png` |
| 1.3 | Message field semantics: `pos`, `spd`, `acl`, `hed`, noise model | ✅ Done | `docs/research-notes/data_understanding/field-reference.md` |
| 1.4 | Class balance per scenario and time window (0709 vs 1416) | ✅ Done | `docs/research-notes/data_understanding/class-balance.md` |
| 1.5 | Leakage audit: vehicle-level and scenario-level split design | ✅ Done | `docs/research-notes/data_understanding/split-protocol.md`, `scripts/audit_splits.py` (all checks pass) |
| 1.6 | EDA: trajectory lengths, speed/accel distributions, spatial coverage, time gaps | ✅ Done | `results/figures/eda/*`, `notebooks/eda_veremi.ipynb` |
| 1.7 | Data-quality checks: duplicates, gaps, coordinate frame | ✅ Done | `docs/research-notes/data_understanding/data-quality-checks.md`, QA cells appended to `notebooks/eda_veremi.ipynb` |
| 1.8 | Interactive window simulator — replay prepared windows (map, kinematics, tensor heatmap, physics consistency, Sybil multi-identity, scenario picker, window-index navigation, map zoom/pan, ground-truth-vs-attack window compare, prepared-vs-raw-VeReMi map compare, benign-vs-attack three-map view for all four attack types) | ✅ Done | `simulation/` (TypeScript + Vite, 39 unit tests), `scripts/export_simulation_sample.py` (+ 15 pytest), committed 6.4 MB sample in `simulation/public/data/`, `notebooks/benign_vs_attack_maps.ipynb` |

**All 7 Phase 1 tasks are now done.** One task surfaced a real defect during investigation — see
"GridSybil_0709 windowing defect" below, which must be resolved as part of Phase 2 task 2.6 before the current
`data/prepared_data/X_windows.npy` is treated as clean.

### Acceptance criteria

- **1.1** — Done when the folder layout (`{Family}_{Group}/VeReMi_<start>_<end>_.../` trace + ground-truth files) is documented with one worked example showing how a raw message maps to a labeled window. A newcomer can locate any scenario's data from the write-up alone.
- **1.2** — Done when each attack family has a one-paragraph mechanism description *plus* a plotted example trajectory contrasting it with a benign trace, so the "what signal should the model find?" question has a concrete answer per family.
- **1.3** — Done when every consumed field (`sendTime`, `sender`, `senderPseudo`, `pos`, `spd`, `acl`, `hed`) has documented units, coordinate frame, and noise-variant handling, and the decision to use main kinematic fields (not `*_noise`) is recorded with rationale.
- **1.4** — Done when a class × scenario-group count table exists for windows *and* unique sender pseudonyms, and the imbalance ratios are quantified (feeds loss weighting and metric choice in Phases 3/5).
- **1.5** — Done when the split protocol is written down and verified by script: overlapping windows from one sender subsequence never straddle splits; normalization stats computed on train only; scenario-group membership drives the holdout split.
- **1.6** — Done (existing): distribution figures for trajectory length, speed, acceleration, spatial coverage, temporal gaps, and vehicle counts are generated and stored under version control.
- **1.7** — Done when duplicate messages, non-monotonic `sendTime`, missing steps, and coordinate-frame sanity (SUMO local planar coords, Luxembourg extent) are each checked with a pass/fail cell and anomalies are counted.

### Findings worth carrying forward

- **Attacker-code mapping confirmed from data**: A16=GridSybil, A17=DataReplaySybil, A18=DoSRandomSybil,
  A19=DoSDisruptiveSybil (filename `traceJSON-<node>-<pseudo>-A<code>-...`); labels attach via
  `GT.sender == filename.node_id`, verified 100% overlap.
- **Class imbalance quantified**: 0709:1416 windows ≈ **2.16:1** overall; per-class imbalance ranges from
  **Benign:GridSybil ≈ 2.26:1** (mildest) to **Benign:DataReplaySybil ≈ 9.51:1** (worst), and the ratio itself
  shifts between scenario groups — feeds directly into the macro-F1 / class-weighting decision in Phase 3.
- **Leakage audit passes cleanly**: train/val/test and the 0709/1416 group split are both sender-disjoint and
  index-complete; committed normalization stats match a from-scratch train-only recomputation exactly
  (`scripts/audit_splits.py`, all checks green).
- **Data-quality checks pass on the 4 originally-scoped criteria** (0 duplicates, 0 non-monotonic `sendTime`,
  ordinary `dt` jitter, bounded/planar coordinates) — but see the defect below, which none of those 4 checks were
  designed to catch, and which motivates a 5th check going forward.
- **DoSDisruptiveSybil's real attack signature (message sparsity/timing irregularity) does not map cleanly onto
  any of the 4 planned SSL corruption types** (replay/shuffle/speed-scale/position-offset) — flag for Phase 2/3
  design: either add a timing-corruption operator or accept this as a known blind spot.
- **Two proposal figures are mislabeled** (found 2026-09-17 while building the slide deck; both live in
  `proposal/Figures/` and `PROPOSAL_2` is included by `proposal/main.tex`): `PROPOSAL_2_temporal_discriminator.png`
  is titled "message sending rate / DoS sends 2× faster" but its axes plot *average velocity (m/s)*;
  `PROPOSAL_3_spatial_grounding.png` labels its axes "Latitude/Longitude (normalized)" but the data are SUMO planar
  metres (`pos_x`/`pos_y`). Regenerate both from `notebooks/eda_veremi.ipynb` before the proposal is re-submitted
  (task 0.6). The correctly-labeled equivalents are `results/figures/eda/fig_time_gaps.png` and
  `proposal/Figures/fig_spatial_coverage.png`.
- **`dt == 0` sentinel scope corrected** (2026-09-17, verified while building the simulator exporter): deltas
  were computed over each identity's *full* sequence before windowing, so `dt = dpos = dspd = 0` occurs only at
  the first row of each identity — i.e. step 0 of windows with `window_start_idx == 0` (3,502 of 3,502 zero-`dt`
  cases in a 40k sample; ≈ 8.8% of windows), **not** step 0 of every window. Consecutive windows of one identity
  are bit-identical on their 10-step overlap. Wording fixed in `data-quality-checks.md` and the tracker deck.
- **`fig_traj_length_dist.png` is visual evidence of the GridSybil_0709 splice** — its x-axis runs to ~70,000
  messages for a single "sender"; no vehicle beacons 70k times in an hour. Re-plot after the task 2.6 fix.
- **Balance depends on the unit** (added 2026-09-17, from the Data Understanding slide deck in `tracker.html`):
  at the *window* level the binary problem is ~50/50 (142,925 benign vs 143,001 attack); at the *identity* level
  it is 61/39 (15,387 vs 9,807 `sender_uid`s); DoS attackers yield ~19 windows per identity vs ~9 for benign, so
  a window-level pretraining pool up-weights message-rate attacks purely by volume. Always state the unit with
  any balance figure; consider identity-level sampling for pretraining (decision 5 below).

### Decisions forced by the label-free constraint (advisor, recorded 2026-09-17)

Pretraining uses **no labels**; labels are consumed only by evaluation and optional downstream heads (linear
probe, K-shot). Consequences that change the plan, in priority order — each is presented on the closing slide of
the `tracker.html` Data Understanding deck for the advisor conversation:

1. **Fix the GridSybil_0709 splice before any cited pretraining run** (task 2.6). For a reconstruction objective
   the 14,764 spliced windows are worse than label noise — they teach impossible kinematics as normal.
2. **The pretext task reads `X[idx_train]` only** — never val/test windows, even though no labels are involved
   (transductive leakage). For 0709↔1416 transfer, pretraining reads the *source* group's train identities only.
   To be codified in task 3.7's frozen training config.
3. **"Benign memory bank" zero-shot conflicts with the constraint** — selecting benign windows uses labels. Task
   3.6 must either build the anomaly score from *unlabeled* train embeddings (threshold on val only) or relabel
   the protocol as label-consuming.
4. **Add a temporal-irregularity corruption** to TCP for DoSDisruptiveSybil (task 2.4), and ablate it, or
   declare that family a known blind spot in the limitations.
5. **Pretraining sampling unit**: window-level (rate-weighted) vs identity-level (balanced). Run both; default to
   identity-level unless results argue otherwise. Class-weighted losses / label-based resampling are **not**
   available in pretraining; a class-balanced *probe* is legitimate and must be described as a head-side choice.

### ⚠ GridSybil_0709 windowing defect (found during Phase 1, blocks a Phase 2 acceptance criterion)

**`scripts/prepare_data.py` (task 2.6) must fix this before regenerating `data/prepared_data/`.** The current
windowing code groups ground-truth messages by `senderPseudo`, but in `GridSybil_0709` the value
`senderPseudo == 1` is a shared sentinel across **653 different physical vehicles** (71,767 GT messages). Windowing
therefore splices unrelated vehicles' messages together by timestamp order, producing **14,764 windows (5.16% of
the entire 285,926-window dataset)** with physically meaningless `dt`/`dpos`/`dspd` values. Scoped entirely to
`GridSybil_0709` (both subfolders) — `GridSybil_1416` and every other family/group are unaffected. Full detail,
evidence, and the required fix (group by raw `sender`/`node_id`, not `senderPseudo`) are in
`docs/research-notes/data_understanding/gridsybil-windowing-defect.md`. Any number computed from the current `X_windows.npy` for
GridSybil_0709 (including the v1 pilot results in `models/results/`) carries this caveat until task 2.6 fixes it.

### Known risks

- **Class imbalance:** benign windows dominate; attack families differ in size across groups (0709 ≈ 2× the windows of 1416, now quantified as 2.16:1 — see class-balance.md). Unweighted training and accuracy-style metrics would mislead — mitigate with per-class metrics (macro-F1, per-family recall) and, if needed, class-weighted losses.
- **Per-scenario leakage via sender pseudonyms:** the same underlying vehicle contributes many overlapping windows; pseudonym reuse within a scenario means naive random window splits leak near-duplicates across train/test. All splits must be assigned at the sender-sequence level *before* window generation — verified for the existing `idx_*` files (task 1.5, `scripts/audit_splits.py`, all pass).
- **Simulator regularity:** SUMO traces are smoother than real telemetry; the model may key on simulation artifacts. Note as a limitation (Phase 6) and keep the noise-variant fields in reserve for a robustness check.
- **Windowing groupby key bug (new, see above):** `senderPseudo` is not a reliable per-vehicle key across the whole dataset — confirmed to break down specifically in `GridSybil_0709`. Must be fixed at the source (task 2.6) rather than patched downstream.
- **Cross-scenario vehicle duplication — split change required (found 2026-09-30, RULE 3):** the four attack
  scenarios reuse the same SUMO traffic, so each benign vehicle appears in all four scenario folders with the same
  pseudonym and positions within 0.21 m median (max 1.0 m). `sender_uid` is per scenario folder, so the current
  `idx_{train,val,test}` split keeps a vehicle's copies apart: **89.7% of test benign identities (2,283 / 2,546)
  have a near-copy in train** (GridSybil_0709 excluded; measured from `window_metadata.parquet` + `idx_*.npy`).
  `scripts/audit_splits.py` checks within-scenario disjointness only, so it passes. Every number from the current
  split — including `models/results/` — is optimistic until a re-split grouped on (time window, physical vehicle)
  across scenarios (pretraining tasks S1.1.1 / S1.1.5). **The split has not been changed yet**; that needs sign-off.

## Phase 2 — Feature Engineering

Turn raw VeReMi ground-truth messages into model-ready trajectory windows, and design the corruption/masking machinery the self-supervised objectives depend on. The windowing, kinematic features, and scenario group splits already exist in `data/prepared_data/` (built by `notebooks/eda_veremi.ipynb`); the SSL-specific pieces and a script-based pipeline are still to do.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 2.1 | Windowing pipeline (window=20, stride=10, min_seq_len=20) — verify + document | ✅ Done | `data/prepared_data/X_windows.npy` (285,926 × 20 × 13), `window_metadata.parquet`, `config.json` |
| 2.2 | The 13 kinematic features: definitions, units, normalization (z-score with saved mean/std) | ✅ Done | `config.json` (`feature_cols`, `norm_mean`, `norm_std`), `norm_mean.npy` / `norm_std.npy`; feature docs in `notebooks/eda_veremi.ipynb` §6 |
| 2.3 | Physical-plausibility features: speed–position consistency, heading-change rate, jerk | ⬜ Todo | extended feature columns + updated `config.json` |
| 2.4 | SSL corruption suite for TCP pretext task: replay, shuffle, speed-scale, positional-offset | ⬜ Todo | `scripts/corruptions.py` + unit tests |
| 2.5 | Masking strategy for Masked Trajectory Reconstruction (span vs random masking, mask ratio) | ⬜ Todo | masking module + ablation config |
| 2.6 | Extract data-prep out of the notebook into a reproducible script (`scripts/prepare_data.py`), fixing the GridSybil_0709 splice | 🔶 Partial | `scripts/prepare_data.py` (+ 16 pytest incl. a synthetic reproduction of the splice), verified end-to-end on synthetic data — **not yet run against the real 13 GB dataset** (needs the user's go-ahead per CLAUDE.md rule 2 before writing `data/prepared_data/`) |
| 2.7 | Group splits for cross-scenario transfer (`idx_group_0709` / `idx_group_1416`) — verify no vehicle leakage | ✅ Done | `idx_group_0709.npy` (195,551), `idx_group_1416.npy` (90,375); sender-level `GroupShuffleSplit` with leakage asserts in `eda_veremi.ipynb` §6 |

### Acceptance criteria

- **2.1** — Window construction is documented well enough to re-derive `n_windows=285,926` from the raw data: sort by `(family, group, subfolder, senderPseudo, sendTime)`, per-sender sliding windows of T=20 at stride 10, senders with <20 messages dropped. Shape and count assertions pass.
- **2.2** — Each of the 13 features (`pos_x/y`, `spd_x/y`, `acl_x/y`, `hed_x/y`, `dt`, `dpos_x/y`, `dspd_x/y`) has a written definition with units, and the stored `norm_mean`/`norm_std` reproduce when recomputed. **Normalization stats must be computed on the train split only** — verify the saved stats match train-only recomputation, not all-data stats.
- **2.3** — New plausibility features are computed per timestep (speed–position consistency: ‖Δpos/Δt − spd‖; heading-change rate: Δθ/Δt from the `hed` unit vector; jerk: Δacl/Δt), added without breaking the existing 13-feature contract (either appended columns with a new `feature_dim`, or a separate feature set behind a config flag), and shown in EDA to separate at least one attack class from benign.
- **2.4** — Each corruption is a pure function `(T, D) window → (T, D) corrupted window` with a fixed random seed interface; unit tests assert shape preservation, determinism under seed, and that the corruption actually changes the window. Corruptions operate on **unnormalized** features then renormalize, so magnitudes are physically meaningful.
- **2.5** — Masking is configurable between random-timestep and contiguous-span masking with a settable mask ratio; masked positions are recorded so the MTR loss is computed only on masked steps.
- **2.6** — `python scripts/prepare_data.py` regenerates prepared data from `data/VeReMi-Dataset/` with the same seeds, and the resulting `config.json` counts are close to (not byte-identical to — see below) the currently-committed one. Kills the run-from-repo-root footgun. **Fixes the GridSybil_0709 splice** by changing the sequence-grouping key from `(family, group, subfolder, senderPseudo)` to `(family, group, subfolder, sender, senderPseudo)` — `sender` (the physical vehicle, resolved 100%-reliably from trace filenames) always disambiguates the `senderPseudo == 1` collision documented in `gridsybil-windowing-defect.md`, while every previously-correct identity is untouched. Proven on synthetic data reproducing the exact collision (`scripts/tests/test_prepare_data.py::TestGridSybilSpliceFix`): the old key merges 5 physical vehicles into 1 group; the new key keeps them separate and the resulting max implied speed drops from a teleport-scale value to the real ~12 m/s driving speed. `WindowBuilder` also defensively asserts no sequence group ever mixes more than one physical sender. **Not yet run against the real 13 GB dataset** — that write targets a new `--out` directory by default (never `data/prepared_data/` unless explicitly requested), and regenerating the canonical prepared data needs the user's explicit go-ahead (CLAUDE.md rule 2) since it both takes a while and changes cited counts (GridSybil_0709 window count will drop from what the splice inflated it to).
- **2.7** — Re-assert zero sender-UID overlap between train/val/test, and additionally verify that no `senderPseudo` appears in both the 0709 and 1416 group index sets (transfer evaluation must be leakage-free at the vehicle level, not just the window level).

### Design notes — corruption parameters (decisions to make)

These are the knobs for the Trajectory Consistency Prediction (TCP) pretext task. Each needs a chosen range, justified against the EDA statistics, before pretraining runs:

- **Replay**: how far back to sample the replayed segment (same sender vs different sender; same scenario vs cross-scenario). Cross-sender replay most closely mimics `DataReplaySybil` — decide whether that overlap with the downstream label is a feature (task-aligned pretraining) or a leakage risk to document.
- **Shuffle**: permute all T=20 steps vs shuffle within sub-blocks (e.g. blocks of 5). Full shuffles may be too easy for the model; block shuffles preserve local smoothness and are harder.
- **Speed-scale**: multiplicative factor range on `spd_x/y` (and consistently on `dspd`, `dpos`). Candidate range 0.5×–2.0×; benign mean speed is ~10.2 m/s, so scales beyond ~2× leave the physically-plausible envelope and become trivially detectable.
- **Positional-offset**: additive offset magnitude on `pos_x/y` (and `dpos` at the corruption boundary). Candidate range 10–100 m; the map spans roughly ±1 km (pos std ≈ 335–421 m), so offsets ≫100 m teleport off-road and make the task trivial, offsets ≪10 m hide inside GPS-like noise.
- **Consistency of derived features**: every corruption must keep the derived deltas (`dt`, `dpos`, `dspd`) consistent with the corrupted primaries — recompute deltas after corrupting, never corrupt primaries and deltas independently.
- **Per-window corruption sampling**: probability of applying each corruption type per pretraining sample (uniform over the 4 types vs weighted), and whether "clean" (no corruption) is a 5th class for TCP. Recommend: uniform 4-way + clean class, revisit in the Phase 5 ablation.

## Phase 3 — Methodology

RoadFM-Lite is an encoder–decoder foundation model pretrained on unlabeled trajectory windows with two objectives — masked trajectory reconstruction (MTR) and trajectory consistency prediction (TCP) — after which the decoder is discarded and only the encoder transfers to downstream Sybil detection (few-shot contrastive, linear-probe, and zero-shot retrieval heads). A v1 exists in `models/transformer_model.ipynb` with checkpoints `models/roadfm_lite_pretrained.pt` / `models/roadfm_lite_final.pt`; this phase hardens that prototype into the thesis-grade method.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 3.1 | RoadFM-Lite architecture spec: transformer encoder (layers, heads, d_model, params) — document actual current config | 🔶 Partial | `models/roadfm_lite_config.json`, architecture section of thesis |
| 3.2 | Pretext task 1: Masked Trajectory Reconstruction (MTR) loss + implementation | 🔶 Partial | MTR module + unit test, loss-curve figure |
| 3.3 | Pretext task 2: Trajectory Consistency Prediction (TCP) over 4 corruption types | ⬜ Todo | Corruption operators `g ∈ {identity, replay, local-shuffle, speed-scale, position-offset}` + TCP head |
| 3.4 | Multi-task loss weighting between MTR and TCP | ⬜ Todo | λ₁/λ₂ sweep results, chosen weighting with justification |
| 3.5 | Fine-tuning heads: binary Sybil detection + 5-class attack classification | 🔶 Partial | Classification heads + evaluation script |
| 3.6 | Few-shot / zero-shot evaluation protocol definitions — **label-free zero-shot** | ⬜ Todo | Written protocol doc (K∈{5,10,20} support sets from train identities; zero-shot anomaly score from *unlabeled* train embeddings — no benign-only memory bank, see Phase 1 decision 3) |
| 3.7 | Training config: optimizer, LR schedule, batch size, epochs, hardware, seed policy, **pretraining data scope** | ⬜ Todo | Frozen training-config file + seed policy note; must state that the pretext task reads `X[idx_train]` only (Phase 1 decision 2) |

**Acceptance criteria**

- **3.1** — The thesis architecture section matches the running code exactly: input_dim=13, d_model=128, nhead=8, num_layers=6 (encoder and decoder), dim_feedforward=512, dropout=0.1, sinusoidal positional encoding, mean-pooled window embedding, learned mask token with cross-attention decoder. Parameter count reported. Any change to the config invalidates prior results and must be re-run.
- **3.2** — MTR masks a fraction of timesteps (currently mask_ratio=0.15), the decoder reconstructs masked feature vectors via cross-attention, and the loss is mean L2 over masked positions only. A unit test verifies loss is computed on masked positions and gradients reach the encoder.
- **3.3** — All four non-identity corruption operators are implemented and applied at pretraining time with corruption-class labels feeding the 5-way TCP softmax head. *Current v1 trains TCP only on identity (label 0) — the corruption operators are the main outstanding methodology work.* Each operator has a visual sanity-check figure (original vs. corrupted window).
- **3.4** — The pretraining loss is L = λ₁·L_MTR + λ₂·L_TCP (v1 uses λ₁=1.0, λ₂=0.5 untuned). A small sweep (e.g. λ₂ ∈ {0.1, 0.5, 1.0}) justifies the final weighting, judged on downstream validation F1, not pretraining loss.
- **3.5** — Both a binary (benign vs. Sybil) head and a 5-class (benign + 4 attack families) head run on frozen and fine-tuned encoder embeddings; the few-shot path uses supervised-contrastive (InfoNCE) fine-tuning followed by a linear classifier, per the proposal.
- **3.6** — The protocol document fixes, before experiments run: support-set sizes K∈{5,10,20} sampled from the training partition only (the *only* place labels are consumed for training a head); a zero-shot anomaly score built from **unlabeled** training-window embeddings (e.g. mean k-NN L2 distance to the train embedding pool, or reconstruction/consistency error from the pretext heads) — a benign-only memory bank would consume labels and violates the advisor's label-free constraint, so it is either dropped or explicitly reported as a labeled method; the threshold/k selection procedure uses validation data only.
- **3.7** — One frozen config records optimizer (AdamW, weight_decay=1e-5), scheduler (CosineAnnealingLR), lr=1e-3, batch_size=32, epochs (v1: 5 — expected to grow), device (MPS/M4 Pro or CUDA), the multi-seed policy (≥3 seeds, fixed list), **and the pretraining data scope: `X[idx_train]` only (source-group train identities for the 0709↔1416 transfer variant), plus the sampling unit (window- vs identity-level)**. Every reported number must trace to this config.

## Phase 4 — Baselines

The proposal commits to three baseline families: a **from-scratch encoder** (same architecture, no pretraining), a **feature-engineered Random Forest**, and a **supervised BiLSTM**. Tasks 4.2–4.3 generalize those slightly for robustness; 4.4 is the critical control that isolates the value of pretraining.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 4.1 | Literature baselines on VeReMi: collect published numbers + settings (from related-papers.md survey) | ⬜ Todo | Comparison table with citations, splits, and metrics per paper |
| 4.2 | Classical ML: Random Forest / XGBoost / SVM on flattened window features | ⬜ Todo | Trained models + metrics JSON per classifier |
| 4.3 | Sequence baselines: LSTM, GRU, 1D-CNN trained from scratch | ⬜ Todo | Trained models + metrics JSON per architecture (BiLSTM is the proposal-committed one) |
| 4.4 | Same-architecture transformer trained from scratch (no pretraining) — the critical ablation control | ⬜ Todo | From-scratch checkpoint + paired comparison vs. pretrained encoder |
| 4.5 | Reproduce one published baseline end-to-end for calibration | ✅ Done (2026-10-29) | VeReMi-Extension paper Table III (F2MD plausibility checks + ThresholdApp θ 0.28125, per received BSM, 8 Sybil subsets): `src/baselines/plausibility/` (README with paper-vs-ours table), spec `docs/research-notes/veremi-plausibility-baseline-spec.md`, results `src/runs/baselines/plausibility/summary.json`. Headline CaTCh checks: F1 within 0.05 on 6 / 8 subsets (GridSybil 0.727 / 0.692 vs 0.742 / 0.737, DataReplay 0.510 / 0.537 vs 0.510 / 0.524, DoSDisruptive 0.660 / 0.697 vs 0.664 / 0.691); DoSRandomSybil missed, 0.887 / 0.885 vs 0.989 / 0.988 (recall 0.80 vs 0.98; most likely the map check C10, no LuST map). Binary LegacyChecks overshoot DataReplay (+0.15 / +0.18 F1), so the paper most likely used CaTCh. GridSybil accuracy not comparable (local data 62–65% attack messages vs ≈ 46% implied by the paper). Verified independently (counts recomputed, 30 messages hand-checked, 0 mismatches) |

**Acceptance criteria**

- **4.1** — Table lists each prior VeReMi result with its exact dataset variant (VeReMi vs. VeReMi-Extension), attack subset, split scheme, and metric, so no cross-setting number is quoted as directly comparable. Papers P23–P30 in `docs/research-notes/related-papers.md` are the starting pool.
- **4.2** — Classical models consume the same 13-feature windows (flattened or summary-statistic features), tuned with a modest grid on validation only. Random Forest is mandatory (proposal-committed); XGBoost/SVM are supporting evidence.
- **4.3** — Each sequence baseline is capacity-matched within reason (comparable parameter budget), trained with the same splits, early stopping on validation, and the same seed policy as Phase 3.7. BiLSTM results are reported in the main body; GRU/1D-CNN may go to an appendix.
- **4.4** — The from-scratch control uses the *identical* encoder config, data splits, fine-tuning procedure, and seeds as the pretrained model — the only difference is random vs. pretrained initialization. This isolates the pretraining effect and directly answers research question 1.
- **4.5** — One published VeReMi baseline (preferably plausibility + ML, e.g. P25-style) is re-implemented and its reported numbers reproduced within a stated tolerance, or the deviation is documented, calibrating our pipeline against the literature.

> **Comparability rule:** baseline comparisons are only valid when every model sees identical windows, features, splits, and seeds. A baseline run on different preprocessing is a different experiment and must not appear in the headline table.

**Side-experiment status (autoencoder grid, `task/*`, outside the tasks above; inventory `baselinepaper/01-our-studies/inventory.md`):** **2026-11-16 — seed-3 reruns** of five grid cells on EC2 (g4dn T4, CUDA, git 0c104ef clean; same configs, only the seed changed), each checked by an independent CPU recompute from `best.pt`. Test window AUROC, GridSybil vs benign, seed 3 (seed 0): `task/encoder` one-class AE T64 reconstruction 0.6615 (3-seed mean 0.655 ± 0.002; seeds 0–3 pooled 0.6569 ± 0.0036), `task/autoencoder_st` 0.9253 (0.9289), `task/autoencoder_benign_t32` 0.730 (0.736), `task/autoencoder_benign_t48` 0.685 (0.689), `task/autoencoder_t64` 0.480 (0.482); verdicts PASS-WITH-NOTES ×4, PASS ×1 (notes: Mahalanobis on z is seed-sensitive outside GridSybil; `task/autoencoder_st` benign FPR at the val max-F1 threshold 0.078 vs 0.051). Runs uploaded to the private HF model repo under `baselines/<study>/seed3` (sha256 round trip verified); GitHub issue #14. **2026-11-17 — four seeds per cell** (user: "all baseline models must have seeds 0,1,2,3"): seeds 1, 2 for all eight cells, seed 3 for `task/autoencoder` (unlabelled T48), `task/autoencoder_t32` and `task/autoencoder_st_t32`, an extra seed 4 for the `task/encoder` AE (EC2 g4dn T4, git 6b08c39, dirty = `package.json` npm lines only, no code change since 0c104ef). For this the raw VeReMi data was re-downloaded from HF to the EC2 host (sha256 OK; user-authorised, RULE 2), `src/data/prepared_data/` rebuilt (23,032 files, 20,364,658 messages, 5,321,657 links, vehicle split 4,730 / 526 / 1,126 / 1,126 = the Mac build) and `benign_gridsybil/T48` (13 / 13 checks: 395,851 windows, normalisation = T64, test ids = T48_tvt test) and `all/T32_benign_grid` (12 / 12 checks: documented counts exact, benign ids = `all/T32_benign`) rebuilt and verified against the Mac builds, values within 1e-4 rounding — same seeded split rule, identical ids, **no split change (no RULE 3 change)**. Every run judged by an independent CPU recompute: all PASS or PASS-WITH-NOTES, no FAIL. Seeds 0–3, GridSybil test window AUROC mean ± sd: one-class T64 0.6569 ± 0.0036, T48 0.682 ± 0.006, T32 0.7335 ± 0.0029; unlabelled T64 0.482 ± 0.002, T48 0.485 ± 0.001, T32 0.612 ± 0.004; supervised T48_tvt 0.9278 ± 0.0019, T32 0.9289 ± 0.0018 (table: inventory "Four seeds per cell"; uploaded to HF `baselines/<package>/seed{1,2,3}`, `baselines/encoder/ae-seed4`). Not thesis results (RULE 1).

## Phase 5 — Experiments

Goal: execute the evaluation plan in `proposal/main.tex` — few-shot, zero-shot, full-supervision, and scenario-holdout — so every claim in the proposal is backed by a reproducible run. A v1 pilot exists (5+5 epochs on MPS: test accuracy 0.914, F1 0.900, precision 0.992, recall 0.824 — see `models/results/results_summary.json`), but it is a single-seed, single-split run and does not yet cover the few-shot, transfer, or ablation protocols.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 5.1 | SSL pretraining runs with loss curves + checkpoints | 🔶 Partial | `models/roadfm_lite_pretrained.pt`, `models/results/training_loss.png` (v1: 5 epochs; final run TBD) |
| 5.2 | Full-label fine-tuning: binary + 5-class heads | 🔶 Partial | `models/roadfm_lite_final.pt`, `models/results/results_summary.json` (v1: binary only) |
| 5.3 | Label-efficiency curves: fine-tune with 1%, 5%, 10%, 50%, 100% of labels vs from-scratch | ⬜ Todo | label-efficiency results table + curve data (also covers proposal's K∈{5,10,20}-shot protocol) |
| 5.4 | Cross-scenario transfer: train 0709 → test 1416 and reverse | ⬜ Todo | transfer results (both directions) + Δ_scenario degradation numbers — now S1.4.3, on the new vehicle-grouped split (F1/D8) with no time-of-day feature |
| 5.5 | Ablations: MTR-only vs TCP-only vs both; model-size sweep | ⬜ Todo | ablation results table (each variant at K=10 few-shot + full supervision) |
| 5.6 | Multi-seed runs (≥3 seeds) with mean±std and significance tests | ⬜ Todo | per-seed logs + aggregated mean±std tables |
| 5.7 | Representation analysis: t-SNE/UMAP of embeddings, attention-pattern inspection | 🔶 Partial | `models/results/embeddings_tsne.png` (v1); attention inspection TBD |

### Acceptance criteria

- **5.1** — Pretraining runs to convergence (not a fixed 5 epochs): MTR + TCP losses plateau on the validation split; loss curves saved per run; checkpoint + config JSON saved for every run with the seed in the filename or config. Training partition only feeds normalization stats (leakage rule).
- **5.2** — Both heads evaluated: binary benign-vs-Sybil AND 5-class family recognition (Benign, DataReplaySybil, DoSDisruptiveSybil, DoSRandomSybil, GridSybil). Precision, recall, F1, AUROC reported for each. From-scratch encoder (Baseline 1) run under the identical config so the pretraining delta is isolated.
- **5.3** — Curve computed for pretrained vs from-scratch at each label fraction {1%, 5%, 10%, 50%, 100%}; additionally the proposal's K-shot contrastive protocol (K∈{5,10,20}, InfoNCE fine-tune, 5 resampled support sets each, mean±std). Zero-shot retrieval against the benign memory bank included as the 0-label point.
- **5.4** — Both directions (0709→1416, 1416→0709) using `idx_group_0709.npy` / `idx_group_1416.npy`; Δ_scenario = (F1_standard − F1_holdout)/F1_standard reported for pretrained and from-scratch models.
- **5.5** — Minimum ablation grid: {MTR-only, TCP-only, MTR+TCP} × {small, base} model sizes; proposal also lists decoder removal, delta-feature removal, and window-length variation — include at least one of these if time permits, and log any dropped cell explicitly (no silent scope cuts). Each cell evaluated at K=10 few-shot and full supervision.
- **5.6** — Every headline number (5.2–5.5) backed by ≥3 seeds; report mean±std; paired significance test (e.g., paired t-test or Wilcoxon over seeds/support sets) for the central pretrained-vs-scratch comparison.
- **5.7** — t-SNE/UMAP of test-set embeddings colored by class for both pretrained and from-scratch encoders (side by side); attention maps inspected for ≥5 benign and ≥5 attack windows with a short written interpretation.

---

## Phase 6 — Results & Discussion

Goal: turn Phase 5 outputs into the thesis results chapter — every table and figure regenerable from a script, every claim traceable to a logged run.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 6.1 | Headline metrics tables: macro-F1, AUROC, per-class precision/recall | ⬜ Todo | results tables (binary + 5-class, all baselines vs RoadFM-Lite) |
| 6.2 | Label-efficiency figure (x=label fraction, y=F1, pretrained vs scratch) | ⬜ Todo | label-efficiency figure + generating script |
| 6.3 | Cross-scenario transfer matrix figure | ⬜ Todo | 2×2 transfer matrix (train group × test group) figure |
| 6.4 | Ablation results table | ⬜ Todo | ablation table (variant × metric, K=10 and full supervision) |
| 6.5 | Error analysis: confusion matrix deep-dive, hardest attack type, failure cases | ⬜ Todo | confusion matrices + qualitative FP/FN case write-up |
| 6.6 | Limitations & threats to validity (simulation-only data, single road network, label noise) | ⬜ Todo | limitations section draft |
| 6.7 | Thesis writing: results + discussion chapters | ⬜ Todo | thesis chapters (results, discussion) |

### Acceptance criteria

- **6.1** — One table per protocol (full-supervision, few-shot, zero-shot), rows = {RoadFM-Lite, from-scratch encoder, RF + features, BiLSTM}, columns = precision/recall/macro-F1/AUROC with mean±std over seeds. Per-class precision/recall broken out for the 5-class setting.
- **6.2** — Single figure with two curves (pretrained, from-scratch), error bands from seed/support-set variance; the gap at low label fractions is the headline claim — state it numerically in the caption.
- **6.3** — Matrix cells show F1 with Δ_scenario annotated; both model types shown (paired matrices or annotated deltas).
- **6.4** — Every ablation cell from 5.5 appears; each removed component gets one sentence of interpretation (what the number says about MTR vs TCP contribution).
- **6.5** — Confusion matrices for binary and 5-class; identify the hardest attack family (lowest recall) and show ≥3 concrete misclassified windows with trajectories plotted and a hypothesis for each failure.
- **6.6** — Covers at minimum: simulation-only data (VeReMi/SUMO, no real traces), single road network (one LuST-derived map), window-label noise (attack labels applied per sender, not per window), overlapping-window leakage risk and how the split protocol mitigates it, and compute limits on ablation breadth. Negative or null results reported, not hidden.
- **6.7** — Results chapter contains only findings backed by Phase 5 artifacts; discussion answers the research question and the three sub-questions from the proposal explicitly; advisor has reviewed a full draft.

## Phase 7 — Thesis Writing (Introduction → Conclusion)

The document itself, chapter by chapter. Chapters 3–6 depend on Phases 2–6 producing their artifacts; Chapters 1–2 can draft now from the existing research notes.

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 7.1 | Abstract | ⬜ Todo | Thesis abstract (write last, from final results) |
| 7.2 | Ch. 1: Introduction (problem, motivation, contributions) | 🔶 Partial | Draft from `docs/proposal/proposal-introduction-guide.md` + proposal intro |
| 7.3 | Ch. 2: Literature Review / Related Work | 🔶 Partial | Expand `docs/research-notes/related-papers.md` + `gap-analysis.md` into prose |
| 7.4 | Ch. 3: Methodology (data, features, model, protocols) | ⬜ Todo | Chapter matching Phase 2–3 artifacts exactly |
| 7.5 | Ch. 4: Results | ⬜ Todo | Chapter built from Phase 6 tables/figures only |
| 7.6 | Ch. 5: Discussion | ⬜ Todo | Answers research question + hypotheses H1–H4 explicitly |
| 7.7 | Ch. 6: Conclusion & Future Work | ⬜ Todo | Contributions recap, limitations, future directions |
| 7.8 | References & citations complete | 🔶 Partial | `proposal/references.bib` extended to all cited work |
| 7.9 | Florida Poly thesis formatting compliance | ⬜ Todo | Formatted per `docs/planning/thesis-format-manual.txt` |

**Acceptance criteria:** each chapter reviewed by the advisor before the next begins; every claim in Ch. 4–5 traces to a Phase 5/6 artifact; the abstract is written only after results are frozen; no citation appears in text without a `references.bib` entry and vice versa.

## Phase 8 — Defense & Submission

| ID | Task | Status | Artifact |
|----|------|--------|----------|
| 8.1 | Full thesis draft to advisor | ⬜ Todo | Complete draft PDF |
| 8.2 | Committee revisions incorporated | ⬜ Todo | Revision changelog |
| 8.3 | Defense presentation slides | ⬜ Todo | Defense deck |
| 8.4 | Thesis defense | ⬜ Todo | Committee approval |
| 8.5 | Final formatted submission to Graduate Studies | ⬜ Todo | Submitted thesis per Office of Graduate Studies requirements |
| 8.6 | Code & data archive (repo, README, reproducibility) | 🔶 Partial | This repo: reorganized, README + plan + tracker in place; needs pinned training env (S1.0.4), the receiver-centric prep script (S1.1.2) and per-run configs + seeds; `scripts/prepare_data.py` exists for the v1 prep |

**Acceptance criteria:** defense scheduled per the Graduate Studies timeline in `docs/planning/thesis-format-manual.txt`; the archived repo lets a third party regenerate `data/prepared_data/` and every reported number from committed code, configs, and seeds.

### Definition of done for the thesis

- [ ] Phases 1–6 all ✅ in this plan (no 🔶 remaining on tasks the proposal claims)
- [ ] Every number in the thesis reproducible from committed scripts + pinned seeds + `data/prepared_data` regeneration path
- [ ] Every figure regenerable by a single script run (no hand-edited images)
- [ ] All checkpoints, configs, and per-run logs archived under `models/` with seed + config recorded
- [ ] Baseline comparisons (from-scratch, RF, BiLSTM) run on identical splits and features as RoadFM-Lite
- [ ] Leakage-safe split rules verified: window-level split audit script passes; normalization stats from train split only
- [ ] Limitations section written and consistent with what was actually run
- [ ] Advisor sign-off on results + discussion chapters
