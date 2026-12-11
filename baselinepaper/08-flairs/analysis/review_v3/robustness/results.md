# Robustness to benign pseudonym rotation and packet loss (simulation on the paper's test windows)

Reviewer question: how robust are the RQ1 finding (window length + link start separate DataReplay / DoS at AUROC
0.95–0.99 because benign VeReMi vehicles never change pseudonym) and the detectors to (a) benign pseudonym rotation
and (b) packet loss? Side analysis for the FLAIRS paper, not a thesis result (RULE 1). **No training** (frozen
checkpoints only), no split change (RULE 3), nothing under `data/` written (RULE 2). The paper and all existing
files are unchanged.

**This is a simulation on VeReMi test windows, not real V2X data.** Rotation and loss are imposed on the receiver-side
links after the fact with simple stochastic rules (stated below); real pseudonym-change policies, channel loss and
attacker behaviour would differ.

## Plain-language reading

1. **Length still separates DataReplay / DoS under benign rotation, unless rotation is extremely fast.** The cue is
   not "benign vehicles never change pseudonym" alone but "attack windows are 1–2 messages long". A benign link cut
   every k messages still gives windows of up to k rows, so at T = 32 the length-only rule stays at 0.93 / 0.96
   (DataReplay / DoS) for k = 30, 0.92 / 0.95 for k = 10 and 0.90 / 0.94 for k = 5. It falls only when benign
   vehicles rotate about as fast as the attackers: 0.77 / 0.89 at k = 2, 0.87 / 0.91 for a random period with mean 10
   (many short pieces). At a realistic period (k = 300 messages ≈ 5 min at 1 Hz) nothing changes (0.949 / 0.966).
2. **The link-start cue does not survive rotation at T = 32.** With k ≤ 30 every benign window starts its link (100%,
   vs 80% clean), the same as every attack window, so the length + link-start logistic model collapses onto length
   alone (T = 32: DataReplay 0.959 → 0.933 at k = 30, 0.847 at k = 2). At T = 5 link start keeps some value while
   k > T (benign pieces still span several windows): 0.982 → 0.968 (k = 30), 0.939 (k = 10), 0.908 (k = 5).
3. **Packet loss barely touches the length / link-start cue** (DataReplay 0.952 → 0.943, DoS 0.967 → 0.959 at
   p = 0.3, T = 32), because attack windows are already 1–2 messages and benign links stay much longer.
4. **GridSybil scores under benign rotation.** Raw AUROC is misleading here: rotation makes benign windows short,
   and length changes the frozen scores (the length-only rule falls to 0.11 at k = 2 because GridSybil windows are now
   the *longer* ones). Length-matched (Eq. 1), every detector loses performance as k shrinks; at k = 30 the loss is
   small (one-class ConvAE 0.740 → 0.750, residual 0.821 → 0.812, TimesNet kNN-5 0.875 → 0.835, F2MD 0.845 → 0.830).
   At k = 2 all of them fall a lot (ConvAE 0.640, residual 0.574, TimesNet 0.649, F2MD 0.683): with ≤ 2 messages per
   link the kinematic history these scores rely on is gone. k = 300 leaves every GridSybil number within 0.005.
5. **GridSybil under packet loss.** TimesNet kNN-5 is the most robust (length-matched 0.875 → 0.873 → 0.857 at p = 0.1
   / 0.3), then the residual (0.821 → 0.812 → 0.787) and F2MD (0.845 → 0.837 → 0.811); the one-class ConvAE degrades
   most (0.740 → 0.709 → 0.657; raw 0.734 → 0.597). F2MD also loses on DoSRandom (0.906 → 0.786 raw at p = 0.3):
   longer gaps weaken its frequency / consistency checks.
6. **Answer to the key question.** Under benign rotation with any period of 5 messages or more, length still
   separates DataReplay / DoS at AUROC ≥ 0.90 (≥ 0.93 for k ≥ 30), so the RQ1 caveat is about the *link-start* part and
   about very fast rotation, not about the length cue as such. The GridSybil detectors keep their length-matched
   performance for slow rotation (k ≥ 30) and degrade steadily for faster rotation. These are frozen models trained on
   unrotated benign data; retraining on rotated data was not allowed here and might recover some of it.

## Assumptions (explicit)

* **Data:** the benign `test` windows and the four `test_<attack>` windows of `all/T32_benign` and `all/T5_benign`
  (same vehicle split as the paper), re-built from their 547,297 receiver-side links in `src/data/prepared_data/`.
* **Rotation (a):** applied to every *benign* test link (the pipeline's benign rule: sender code 0, never an attacker
  in its scenario folder); attack links, the GridSybil attacker's own genuine track included, are unchanged (DataReplay /
  DoS already churn every 1–2 messages). Counted in received messages per link (per receiver), with a random phase:
  `rot_k<k>` cuts every k messages, first piece 1..k rows; `rot_geo10` changes before each message with probability 0.1
  (geometric piece lengths, mean 10). Each piece is a new link: its first row's log Δτ is missing (stored as 0 after
  normalisation, exactly as the pipeline encodes a link start) and it is cropped from its own row 0 with the same rule
  (stride T, padded to T, prefix mask). k = 300 (≈ 5 min at 1 Hz) is an extra, closer to real change periods.
* **Packet loss (b):** every received message of every test link (benign and attack) is dropped independently with
  p ∈ {0.1, 0.3}; log Δτ = log(max(Δτ, 1e-3)) is recomputed from the surviving receive times (gaps grow); the first
  surviving message starts the link; windows are re-cropped. i.i.d. Bernoulli loss, no bursts, no distance dependence.
  log Δτ is recomputed from the prepared 4-decimal receive times (|Δ| ≤ 5e-4 in log Δτ vs. the stored values on
  unperturbed rows; only rows after a dropped message are recomputed).
* **Randomness:** counter-based hash draws (splitmix64 of blake2b(link key) × row, salted by condition and seed), so
  the window pipeline and the F2MD re-run perturb exactly the same messages. 3 RNG seeds per condition (0, 1, 2).
* **Detectors are frozen** and were trained / fitted on unperturbed benign train data (TimesNet's kNN bank = the
  original 200,000 benign train windows, unperturbed). The logistic length + link-start model is *refitted* under each
  condition, out of fold with labels (5-fold StratifiedGroupKFold by sender vehicle, as `controls_v2` part B): it
  measures how separable the classes are by length and link start, not a deployable detector — under rotation it
  learns "long = GridSybil" (0.96 at k = 2), an artefact of rotating benign links only.
* **F2MD** is recomputed honestly: the repo's detector (`src/baselines/plausibility/`, variant `catch`, θ 0.28125,
  unchanged) is a function of one receiver's stream keyed by the broadcast pseudonym, so it is re-run on each raw
  receiver stream (`data/VeReMi-Dataset/`, read only) after renaming the rotated pieces' pseudonyms (all benign senders
  of the stream, not only test vehicles; old pseudonyms stay in the node table until evicted) or dropping lost messages
  (all senders); per-message flags are summed per perturbed window. Under rotation the attack windows' F2MD flags are
  re-computed too (their inputs are unchanged, but the node table now holds rotated benign pseudonyms).
* **Coverage:** length, logistic, residual, ConvAE: all conditions × 3 RNG seeds, T = 32 and 5. F2MD: all conditions ×
  3 RNG seeds, T = 32 and 5. **TimesNet kNN-5: T = 32 only, RNG seed 0 only** (one model seed; MPS inference at ~280–
  500 windows/s on a shared machine made 3 seeds infeasible), so its cells have no ± sd. Not scored: Mahalanobis,
  masked AE, supervised head, unlabelled ConvAE.

## Reproduction of the paper's values (clean condition, our pipeline)

The clean re-build gives bit-identical windows to the cached inputs for every split at T = 32 and T = 5 (ids, masks
and x; `parts/extract_check.json`), and 72 published / controls values are reproduced within ±0.001 (max |Δ| =
3.3e-7): length only, length + link-start OOF AUROC (controls_v2 B), one-class ConvAE recon raw and Eq. (1)
(controls_v2 A, seed mean), kinematic residual and F2MD raw and length-matched (simple_baselines), TimesNet kNN-5 raw
and Eq. (1) (controls_v2), each for the 4 attacks (TimesNet T = 32 only). Rows: `results.json` → `reproduction_check`.

## Key numbers (T = 32, mean over 3 RNG seeds; TimesNet seed 0)

| Condition | Length only DR / DoSR | Len + start (OOF) DR / DoSR | GridSybil, length-matched: ConvAE / residual / TimesNet kNN-5 / F2MD |
|---|---|---|---|
| clean | 0.952 / 0.967 | 0.959 / 0.972 | 0.740 / 0.821 / 0.875 / 0.845 |
| rotation k = 300 | 0.949 / 0.966 | 0.956 / 0.970 | 0.745 / 0.823 / 0.870 / 0.845 |
| rotation k = 30 | 0.934 / 0.956 | 0.933 / 0.955 | 0.750 / 0.812 / 0.835 / 0.830 |
| rotation k = 10 | 0.922 / 0.948 | 0.922 / 0.947 | 0.733 / 0.771 / 0.797 / 0.802 |
| rotation k = 5 | 0.901 / 0.945 | 0.921 / 0.944 | 0.703 / 0.705 / 0.751 / 0.763 |
| rotation k = 2 | 0.767 / 0.887 | 0.847 / 0.909 | 0.640 / 0.574 / 0.649 / 0.683 |
| rotation random (mean 10) | 0.869 / 0.910 | 0.869 / 0.909 | 0.788 / 0.845 / 0.823 / 0.844 |
| packet loss p = 0.1 | 0.949 / 0.965 | 0.955 / 0.969 | 0.709 / 0.812 / 0.873 / 0.837 |
| packet loss p = 0.3 | 0.943 / 0.959 | 0.947 / 0.961 | 0.657 / 0.787 / 0.857 / 0.811 |

DoSDisruptive has the same window-length distribution as DoSRandom, so its length-only / logistic values are equal
to DoSRandom's. Sd over RNG seeds ≤ 0.007 everywhere (most ≤ 0.002). Full tables with CIs below.

## Files

* `robust_common.py` (perturbations, link table, window builder), `extract_links.py` (test links + bit-exact
  reproduction), `score_models.py` (length, residual, ConvAE, TimesNet), `f2md_perturbed.py` (F2MD re-run),
  `analyze.py` (AUROCs, bootstrap, reproduction check).
* `results.json` (`reproduction_check`, `summary` per T × condition × attack × scorer with per-seed values and CIs,
  `cells` per RNG seed with window statistics, `_meta`), `provenance.json` (checkpoint sha256, versions, runtimes),
  `parts/extract_check.json`, `parts/tables.md`, `logs/`.
* Gitignored: `scores/` (per-window scores, 580 MB), caches in `src/data/cache/review_v3/robustness/`.

## Full tables

### T = 32 · GridSybil

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | TimesNet kNN-5 (seed 0) | F2MD (share flagged) |
|---|---|---|---|---|---|---|---|
| clean (paper) | 16.6 / 0.05 / 0.80 | 0.559 [0.539, 0.580] | 0.561 [0.543, 0.580]<br>LM 0.485 [0.472, 0.498] | 0.790 [0.775, 0.805]<br>LM 0.821 [0.806, 0.834] | 0.734 [0.713, 0.753]<br>LM 0.740 [0.721, 0.760] | 0.886 [0.875, 0.896]<br>LM 0.875 [0.864, 0.884] | 0.842 [0.832, 0.853]<br>LM 0.845 [0.835, 0.855] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.110 ± 0.000 [0.100, 0.119] | 0.963 ± 0.000 [0.958, 0.968]<br>LM 0.530 ± 0.006 [0.472, 0.573] | 0.837 ± 0.000 [0.825, 0.848]<br>LM 0.574 ± 0.000 [0.558, 0.589] | 0.856 ± 0.000 [0.842, 0.870]<br>LM 0.640 ± 0.001 [0.622, 0.658] | 0.735 [0.717, 0.751]<br>LM 0.649 [0.627, 0.671] | 0.848 ± 0.000 [0.838, 0.858]<br>LM 0.683 ± 0.000 [0.669, 0.697] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.230 ± 0.000 [0.214, 0.246] | 0.941 ± 0.000 [0.933, 0.946]<br>LM 0.525 ± 0.003 [0.477, 0.567] | 0.821 ± 0.000 [0.808, 0.834]<br>LM 0.705 ± 0.000 [0.688, 0.722] | 0.826 ± 0.000 [0.811, 0.842]<br>LM 0.703 ± 0.001 [0.686, 0.719] | 0.781 [0.764, 0.796]<br>LM 0.751 [0.732, 0.768] | 0.847 ± 0.000 [0.837, 0.857]<br>LM 0.763 ± 0.000 [0.752, 0.773] |
| rotation k = 10 | 7.0 / 0.08 / 1.00 | 0.336 ± 0.000 [0.316, 0.357] | 0.877 ± 0.000 [0.867, 0.886]<br>LM 0.532 ± 0.003 [0.503, 0.560] | 0.810 ± 0.000 [0.796, 0.823]<br>LM 0.771 ± 0.000 [0.756, 0.785] | 0.799 ± 0.000 [0.782, 0.815]<br>LM 0.733 ± 0.000 [0.716, 0.748] | 0.822 [0.808, 0.836]<br>LM 0.797 [0.782, 0.812] | 0.846 ± 0.000 [0.836, 0.856]<br>LM 0.802 ± 0.000 [0.793, 0.812] |
| rotation k = 30 | 12.5 / 0.07 / 1.00 | 0.457 ± 0.000 [0.436, 0.478] | 0.707 ± 0.001 [0.693, 0.721]<br>LM 0.543 ± 0.001 [0.524, 0.561] | 0.797 ± 0.000 [0.782, 0.811]<br>LM 0.812 ± 0.000 [0.798, 0.825] | 0.760 ± 0.000 [0.742, 0.778]<br>LM 0.750 ± 0.001 [0.734, 0.767] | 0.852 [0.840, 0.864]<br>LM 0.835 [0.823, 0.846] | 0.844 ± 0.000 [0.834, 0.854]<br>LM 0.830 ± 0.000 [0.821, 0.841] |
| rotation k = 300 | 16.0 / 0.05 / 0.82 | 0.544 ± 0.000 [0.524, 0.565] | 0.551 ± 0.001 [0.538, 0.565]<br>LM 0.469 ± 0.003 [0.453, 0.486] | 0.791 ± 0.000 [0.776, 0.806]<br>LM 0.823 ± 0.000 [0.808, 0.836] | 0.738 ± 0.000 [0.718, 0.757]<br>LM 0.745 ± 0.000 [0.726, 0.764] | 0.881 [0.871, 0.891]<br>LM 0.870 [0.859, 0.880] | 0.843 ± 0.000 [0.832, 0.853]<br>LM 0.845 ± 0.000 [0.835, 0.855] |
| rotation random (geom., mean 10) | 6.9 / 0.15 / 0.99 | 0.305 ± 0.000 [0.289, 0.322] | 0.724 ± 0.001 [0.703, 0.742]<br>LM 0.557 ± 0.001 [0.539, 0.573] | 0.821 ± 0.000 [0.808, 0.833]<br>LM 0.845 ± 0.000 [0.832, 0.857] | 0.804 ± 0.000 [0.787, 0.820]<br>LM 0.788 ± 0.001 [0.770, 0.808] | 0.811 [0.796, 0.825]<br>LM 0.823 [0.809, 0.835] | 0.846 ± 0.000 [0.836, 0.856]<br>LM 0.844 ± 0.000 [0.834, 0.854] |
| packet loss p = 0.1 | 15.6 / 0.06 / 0.83 | 0.561 ± 0.001 [0.541, 0.581] | 0.562 ± 0.001 [0.545, 0.580]<br>LM 0.483 ± 0.005 [0.472, 0.497] | 0.779 ± 0.001 [0.764, 0.793]<br>LM 0.812 ± 0.000 [0.798, 0.824] | 0.676 ± 0.001 [0.661, 0.692]<br>LM 0.709 ± 0.001 [0.691, 0.726] | 0.884 [0.875, 0.894]<br>LM 0.873 [0.863, 0.883] | 0.835 ± 0.000 [0.824, 0.845]<br>LM 0.837 ± 0.000 [0.827, 0.848] |
| packet loss p = 0.3 | 13.2 / 0.07 / 0.89 | 0.563 ± 0.000 [0.543, 0.584] | 0.565 ± 0.001 [0.547, 0.581]<br>LM 0.473 ± 0.007 [0.452, 0.481] | 0.742 ± 0.002 [0.729, 0.759]<br>LM 0.787 ± 0.002 [0.775, 0.801] | 0.597 ± 0.000 [0.583, 0.610]<br>LM 0.657 ± 0.001 [0.639, 0.670] | 0.861 [0.850, 0.870]<br>LM 0.857 [0.847, 0.867] | 0.809 ± 0.001 [0.799, 0.819]<br>LM 0.811 ± 0.001 [0.802, 0.821] |

### T = 32 · DataReplay

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | TimesNet kNN-5 (seed 0) | F2MD (share flagged) |
|---|---|---|---|---|---|---|---|
| clean (paper) | 16.6 / 0.05 / 0.80 | 0.952 [0.948, 0.955] | 0.959 [0.956, 0.963]<br>LM 0.566 [0.531, 0.604] | 0.218 [0.207, 0.229]<br>LM 0.550 [0.539, 0.560] | 0.387 [0.368, 0.408]<br>LM 0.509 [0.489, 0.530] | 0.840 [0.828, 0.851]<br>LM 0.777 [0.760, 0.794] | 0.659 [0.649, 0.668]<br>LM 0.676 [0.666, 0.685] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.767 ± 0.000 [0.754, 0.779] | 0.847 ± 0.000 [0.833, 0.859]<br>LM 0.490 ± 0.002 [0.455, 0.525] | 0.263 ± 0.000 [0.252, 0.274]<br>LM 0.557 ± 0.000 [0.549, 0.565] | 0.575 ± 0.000 [0.557, 0.594]<br>LM 0.562 ± 0.001 [0.543, 0.581] | 0.409 [0.394, 0.424]<br>LM 0.611 [0.595, 0.628] | 0.674 ± 0.000 [0.664, 0.683]<br>LM 0.661 ± 0.000 [0.652, 0.668] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.901 ± 0.001 [0.891, 0.909] | 0.921 ± 0.001 [0.915, 0.926]<br>LM 0.487 ± 0.003 [0.440, 0.539] | 0.246 ± 0.000 [0.237, 0.258]<br>LM 0.555 ± 0.000 [0.546, 0.563] | 0.534 ± 0.000 [0.515, 0.555]<br>LM 0.540 ± 0.001 [0.524, 0.561] | 0.568 [0.551, 0.584]<br>LM 0.652 [0.638, 0.669] | 0.671 ± 0.000 [0.662, 0.680]<br>LM 0.670 ± 0.000 [0.661, 0.679] |
| rotation k = 10 | 7.0 / 0.08 / 1.00 | 0.922 ± 0.000 [0.917, 0.926] | 0.922 ± 0.000 [0.917, 0.927]<br>LM 0.488 ± 0.004 [0.450, 0.525] | 0.239 ± 0.000 [0.229, 0.250]<br>LM 0.550 ± 0.000 [0.540, 0.560] | 0.488 ± 0.000 [0.469, 0.509]<br>LM 0.531 ± 0.001 [0.512, 0.550] | 0.700 [0.686, 0.716]<br>LM 0.663 [0.648, 0.679] | 0.668 ± 0.000 [0.659, 0.677]<br>LM 0.673 ± 0.000 [0.664, 0.682] |
| rotation k = 30 | 12.5 / 0.07 / 1.00 | 0.934 ± 0.000 [0.930, 0.938] | 0.933 ± 0.000 [0.928, 0.939]<br>LM 0.483 ± 0.002 [0.427, 0.535] | 0.229 ± 0.000 [0.218, 0.239]<br>LM 0.550 ± 0.000 [0.539, 0.559] | 0.424 ± 0.001 [0.406, 0.445]<br>LM 0.520 ± 0.002 [0.503, 0.542] | 0.770 [0.757, 0.783]<br>LM 0.698 [0.683, 0.714] | 0.663 ± 0.000 [0.653, 0.672]<br>LM 0.674 ± 0.000 [0.665, 0.683] |
| rotation k = 300 | 16.0 / 0.05 / 0.82 | 0.949 ± 0.000 [0.945, 0.952] | 0.956 ± 0.000 [0.952, 0.960]<br>LM 0.557 ± 0.003 [0.514, 0.600] | 0.219 ± 0.000 [0.209, 0.231]<br>LM 0.550 ± 0.000 [0.540, 0.560] | 0.393 ± 0.000 [0.374, 0.413]<br>LM 0.513 ± 0.000 [0.493, 0.533] | 0.829 [0.818, 0.841]<br>LM 0.762 [0.746, 0.779] | 0.660 ± 0.000 [0.650, 0.669]<br>LM 0.675 ± 0.000 [0.666, 0.684] |
| rotation random (geom., mean 10) | 6.9 / 0.15 / 0.99 | 0.869 ± 0.000 [0.863, 0.874] | 0.869 ± 0.000 [0.862, 0.877]<br>LM 0.490 ± 0.001 [0.451, 0.529] | 0.268 ± 0.000 [0.258, 0.279]<br>LM 0.557 ± 0.000 [0.547, 0.567] | 0.493 ± 0.001 [0.475, 0.514]<br>LM 0.540 ± 0.001 [0.521, 0.560] | 0.655 [0.641, 0.670]<br>LM 0.592 [0.576, 0.608] | 0.668 ± 0.000 [0.659, 0.678]<br>LM 0.674 ± 0.000 [0.665, 0.683] |
| packet loss p = 0.1 | 15.6 / 0.06 / 0.83 | 0.949 ± 0.000 [0.946, 0.953] | 0.955 ± 0.000 [0.951, 0.959]<br>LM 0.547 ± 0.005 [0.498, 0.590] | 0.205 ± 0.001 [0.194, 0.215]<br>LM 0.547 ± 0.000 [0.538, 0.555] | 0.233 ± 0.000 [0.221, 0.246]<br>LM 0.501 ± 0.001 [0.482, 0.522] | 0.810 [0.798, 0.823]<br>LM 0.757 [0.739, 0.774] | 0.639 ± 0.000 [0.630, 0.648]<br>LM 0.654 ± 0.000 [0.646, 0.662] |
| packet loss p = 0.3 | 13.2 / 0.07 / 0.89 | 0.943 ± 0.000 [0.940, 0.947] | 0.947 ± 0.000 [0.942, 0.952]<br>LM 0.528 ± 0.001 [0.483, 0.573] | 0.185 ± 0.001 [0.176, 0.194]<br>LM 0.542 ± 0.001 [0.535, 0.549] | 0.146 ± 0.001 [0.136, 0.154]<br>LM 0.491 ± 0.002 [0.470, 0.508] | 0.674 [0.659, 0.690]<br>LM 0.709 [0.692, 0.727] | 0.599 ± 0.001 [0.591, 0.606]<br>LM 0.610 ± 0.001 [0.602, 0.616] |

### T = 32 · DoSRandom

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | TimesNet kNN-5 (seed 0) | F2MD (share flagged) |
|---|---|---|---|---|---|---|---|
| clean (paper) | 16.6 / 0.05 / 0.80 | 0.967 [0.965, 0.970] | 0.972 [0.968, 0.975]<br>LM 0.562 [0.509, 0.611] | 0.029 [0.027, 0.031]<br>LM 0.449 [0.442, 0.457] | 0.967 [0.964, 0.969]<br>LM 0.988 [0.985, 0.991] | 0.971 [0.968, 0.975]<br>LM 0.966 [0.960, 0.971] | 0.906 [0.903, 0.909]<br>LM 0.910 [0.907, 0.913] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.887 ± 0.000 [0.875, 0.898] | 0.909 ± 0.001 [0.901, 0.916]<br>LM 0.492 ± 0.004 [0.438, 0.545] | 0.056 ± 0.000 [0.054, 0.058]<br>LM 0.456 ± 0.000 [0.450, 0.462] | 0.990 ± 0.000 [0.989, 0.990]<br>LM 0.992 ± 0.000 [0.992, 0.993] | 0.739 [0.730, 0.748]<br>LM 0.924 [0.920, 0.929] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.905 ± 0.000 [0.901, 0.907] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.945 ± 0.000 [0.942, 0.947] | 0.944 ± 0.000 [0.938, 0.949]<br>LM 0.487 ± 0.004 [0.437, 0.549] | 0.047 ± 0.000 [0.046, 0.049]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.984 ± 0.000 [0.983, 0.985]<br>LM 0.992 ± 0.000 [0.992, 0.993] | 0.882 [0.876, 0.888]<br>LM 0.929 [0.925, 0.933] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.907 ± 0.000 [0.904, 0.910] |
| rotation k = 10 | 7.0 / 0.08 / 1.00 | 0.948 ± 0.000 [0.946, 0.950] | 0.947 ± 0.000 [0.942, 0.952]<br>LM 0.491 ± 0.002 [0.433, 0.541] | 0.045 ± 0.000 [0.043, 0.046]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.979 ± 0.000 [0.978, 0.981]<br>LM 0.992 ± 0.000 [0.992, 0.993] | 0.940 [0.936, 0.944]<br>LM 0.931 [0.926, 0.935] | 0.908 ± 0.000 [0.905, 0.911]<br>LM 0.907 ± 0.000 [0.904, 0.910] |
| rotation k = 30 | 12.5 / 0.07 / 1.00 | 0.956 ± 0.000 [0.954, 0.958] | 0.955 ± 0.000 [0.950, 0.959]<br>LM 0.487 ± 0.005 [0.433, 0.540] | 0.038 ± 0.000 [0.036, 0.040]<br>LM 0.448 ± 0.000 [0.440, 0.455] | 0.972 ± 0.000 [0.970, 0.974]<br>LM 0.992 ± 0.000 [0.991, 0.993] | 0.954 [0.950, 0.958]<br>LM 0.944 [0.939, 0.949] | 0.907 ± 0.000 [0.904, 0.910]<br>LM 0.908 ± 0.000 [0.905, 0.911] |
| rotation k = 300 | 16.0 / 0.05 / 0.82 | 0.966 ± 0.000 [0.963, 0.968] | 0.970 ± 0.000 [0.966, 0.973]<br>LM 0.562 ± 0.003 [0.511, 0.607] | 0.030 ± 0.000 [0.029, 0.032]<br>LM 0.449 ± 0.000 [0.441, 0.456] | 0.967 ± 0.000 [0.965, 0.970]<br>LM 0.989 ± 0.000 [0.986, 0.991] | 0.969 [0.965, 0.972]<br>LM 0.962 [0.956, 0.967] | 0.906 ± 0.000 [0.903, 0.909]<br>LM 0.909 ± 0.000 [0.906, 0.913] |
| rotation random (geom., mean 10) | 6.9 / 0.15 / 0.99 | 0.910 ± 0.000 [0.906, 0.913] | 0.909 ± 0.000 [0.901, 0.917]<br>LM 0.497 ± 0.002 [0.445, 0.549] | 0.076 ± 0.000 [0.075, 0.077]<br>LM 0.446 ± 0.000 [0.438, 0.454] | 0.980 ± 0.000 [0.979, 0.982]<br>LM 0.992 ± 0.000 [0.991, 0.992] | 0.910 [0.905, 0.914]<br>LM 0.904 [0.899, 0.909] | 0.908 ± 0.000 [0.905, 0.911]<br>LM 0.908 ± 0.000 [0.905, 0.911] |
| packet loss p = 0.1 | 15.6 / 0.06 / 0.83 | 0.965 ± 0.000 [0.963, 0.967] | 0.969 ± 0.000 [0.965, 0.972]<br>LM 0.548 ± 0.003 [0.502, 0.599] | 0.034 ± 0.000 [0.032, 0.036]<br>LM 0.457 ± 0.000 [0.450, 0.463] | 0.945 ± 0.000 [0.942, 0.947]<br>LM 0.986 ± 0.001 [0.982, 0.988] | 0.966 [0.962, 0.970]<br>LM 0.959 [0.953, 0.965] | 0.866 ± 0.000 [0.863, 0.870]<br>LM 0.872 ± 0.000 [0.868, 0.875] |
| packet loss p = 0.3 | 13.2 / 0.07 / 0.89 | 0.959 ± 0.000 [0.957, 0.961] | 0.961 ± 0.000 [0.957, 0.966]<br>LM 0.525 ± 0.002 [0.473, 0.582] | 0.050 ± 0.000 [0.048, 0.052]<br>LM 0.471 ± 0.000 [0.466, 0.476] | 0.898 ± 0.000 [0.894, 0.901]<br>LM 0.984 ± 0.001 [0.982, 0.986] | 0.929 [0.925, 0.934]<br>LM 0.943 [0.936, 0.950] | 0.786 ± 0.001 [0.783, 0.790]<br>LM 0.791 ± 0.001 [0.788, 0.795] |

### T = 32 · DoSDisruptive

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | TimesNet kNN-5 (seed 0) | F2MD (share flagged) |
|---|---|---|---|---|---|---|---|
| clean (paper) | 16.6 / 0.05 / 0.80 | 0.967 [0.965, 0.970] | 0.972 [0.969, 0.975]<br>LM 0.563 [0.516, 0.611] | 0.029 [0.027, 0.031]<br>LM 0.449 [0.442, 0.457] | 0.598 [0.580, 0.619]<br>LM 0.716 [0.699, 0.733] | 0.859 [0.848, 0.869]<br>LM 0.829 [0.814, 0.846] | 0.752 [0.743, 0.761]<br>LM 0.764 [0.755, 0.772] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.887 ± 0.000 [0.875, 0.898] | 0.909 ± 0.001 [0.897, 0.920]<br>LM 0.493 ± 0.002 [0.439, 0.549] | 0.056 ± 0.000 [0.054, 0.058]<br>LM 0.456 ± 0.000 [0.450, 0.462] | 0.740 ± 0.000 [0.724, 0.755]<br>LM 0.720 ± 0.001 [0.705, 0.735] | 0.467 [0.451, 0.483]<br>LM 0.706 [0.692, 0.720] | 0.762 ± 0.000 [0.754, 0.771]<br>LM 0.756 ± 0.000 [0.748, 0.764] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.945 ± 0.000 [0.942, 0.947] | 0.944 ± 0.000 [0.938, 0.950]<br>LM 0.489 ± 0.006 [0.440, 0.551] | 0.047 ± 0.000 [0.046, 0.049]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.708 ± 0.000 [0.691, 0.724]<br>LM 0.726 ± 0.001 [0.712, 0.743] | 0.618 [0.603, 0.633]<br>LM 0.723 [0.710, 0.736] | 0.760 ± 0.000 [0.752, 0.769]<br>LM 0.761 ± 0.000 [0.753, 0.770] |
| rotation k = 10 | 7.0 / 0.08 / 1.00 | 0.948 ± 0.000 [0.946, 0.950] | 0.947 ± 0.000 [0.943, 0.952]<br>LM 0.492 ± 0.002 [0.444, 0.539] | 0.045 ± 0.000 [0.043, 0.046]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.674 ± 0.000 [0.656, 0.692]<br>LM 0.724 ± 0.001 [0.710, 0.742] | 0.738 [0.726, 0.751]<br>LM 0.731 [0.718, 0.744] | 0.758 ± 0.000 [0.750, 0.767]<br>LM 0.761 ± 0.000 [0.753, 0.770] |
| rotation k = 30 | 12.5 / 0.07 / 1.00 | 0.956 ± 0.000 [0.954, 0.958] | 0.955 ± 0.000 [0.951, 0.959]<br>LM 0.485 ± 0.001 [0.439, 0.531] | 0.038 ± 0.000 [0.036, 0.040]<br>LM 0.448 ± 0.000 [0.440, 0.455] | 0.627 ± 0.001 [0.610, 0.647]<br>LM 0.720 ± 0.001 [0.706, 0.737] | 0.798 [0.786, 0.809]<br>LM 0.762 [0.748, 0.775] | 0.755 ± 0.000 [0.746, 0.764]<br>LM 0.762 ± 0.000 [0.753, 0.770] |
| rotation k = 300 | 16.0 / 0.05 / 0.82 | 0.966 ± 0.000 [0.963, 0.968] | 0.970 ± 0.000 [0.966, 0.973]<br>LM 0.553 ± 0.006 [0.509, 0.602] | 0.030 ± 0.000 [0.029, 0.032]<br>LM 0.449 ± 0.000 [0.441, 0.456] | 0.603 ± 0.000 [0.584, 0.624]<br>LM 0.718 ± 0.001 [0.701, 0.734] | 0.850 [0.839, 0.860]<br>LM 0.817 [0.802, 0.833] | 0.752 ± 0.000 [0.743, 0.761]<br>LM 0.763 ± 0.000 [0.755, 0.772] |
| rotation random (geom., mean 10) | 6.9 / 0.15 / 0.99 | 0.910 ± 0.000 [0.906, 0.913] | 0.909 ± 0.000 [0.902, 0.916]<br>LM 0.496 ± 0.002 [0.449, 0.540] | 0.076 ± 0.000 [0.075, 0.077]<br>LM 0.446 ± 0.000 [0.438, 0.454] | 0.678 ± 0.000 [0.662, 0.696]<br>LM 0.722 ± 0.001 [0.706, 0.737] | 0.696 [0.683, 0.709]<br>LM 0.667 [0.653, 0.682] | 0.758 ± 0.000 [0.750, 0.767]<br>LM 0.762 ± 0.000 [0.753, 0.770] |
| packet loss p = 0.1 | 15.6 / 0.06 / 0.83 | 0.965 ± 0.000 [0.963, 0.967] | 0.969 ± 0.001 [0.965, 0.972]<br>LM 0.551 ± 0.005 [0.498, 0.601] | 0.035 ± 0.000 [0.032, 0.036]<br>LM 0.457 ± 0.000 [0.450, 0.463] | 0.470 ± 0.000 [0.453, 0.490]<br>LM 0.709 ± 0.000 [0.692, 0.726] | 0.833 [0.822, 0.844]<br>LM 0.811 [0.794, 0.827] | 0.723 ± 0.000 [0.715, 0.732]<br>LM 0.735 ± 0.001 [0.727, 0.743] |
| packet loss p = 0.3 | 13.2 / 0.07 / 0.89 | 0.959 ± 0.000 [0.957, 0.961] | 0.961 ± 0.001 [0.956, 0.965]<br>LM 0.522 ± 0.004 [0.467, 0.573] | 0.050 ± 0.000 [0.048, 0.052]<br>LM 0.471 ± 0.000 [0.467, 0.476] | 0.362 ± 0.001 [0.343, 0.380]<br>LM 0.695 ± 0.001 [0.677, 0.712] | 0.709 [0.696, 0.724]<br>LM 0.772 [0.756, 0.788] | 0.669 ± 0.001 [0.662, 0.676]<br>LM 0.678 ± 0.000 [0.671, 0.684] |

### T = 5 · GridSybil

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | F2MD (share flagged) |
|---|---|---|---|---|---|---|
| clean (paper) | 4.5 / 0.05 / 0.22 | 0.517 [0.510, 0.525] | 0.520 [0.492, 0.550]<br>LM 0.512 [0.483, 0.544] | 0.801 [0.787, 0.814]<br>LM 0.823 [0.809, 0.837] | 0.782 [0.755, 0.809]<br>LM 0.776 [0.750, 0.804] | 0.832 [0.819, 0.845]<br>LM 0.833 [0.820, 0.845] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.084 ± 0.000 [0.079, 0.091] | 0.988 ± 0.000 [0.986, 0.990]<br>LM 0.815 ± 0.000 [0.796, 0.835] | 0.830 ± 0.000 [0.818, 0.841]<br>LM 0.606 ± 0.000 [0.595, 0.616] | 0.762 ± 0.000 [0.732, 0.793]<br>LM 0.703 ± 0.000 [0.679, 0.727] | 0.833 ± 0.000 [0.820, 0.845]<br>LM 0.751 ± 0.000 [0.739, 0.762] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.451 ± 0.000 [0.443, 0.460] | 0.877 ± 0.001 [0.864, 0.889]<br>LM 0.871 ± 0.001 [0.856, 0.886] | 0.808 ± 0.000 [0.794, 0.820]<br>LM 0.828 ± 0.000 [0.814, 0.841] | 0.771 ± 0.000 [0.743, 0.801]<br>LM 0.772 ± 0.000 [0.746, 0.801] | 0.832 ± 0.000 [0.819, 0.845]<br>LM 0.833 ± 0.000 [0.819, 0.845] |
| rotation k = 10 | 4.2 / 0.08 / 0.61 | 0.457 ± 0.000 [0.449, 0.466] | 0.694 ± 0.001 [0.680, 0.708]<br>LM 0.674 ± 0.002 [0.660, 0.688] | 0.808 ± 0.000 [0.794, 0.820]<br>LM 0.827 ± 0.000 [0.813, 0.840] | 0.776 ± 0.000 [0.749, 0.805]<br>LM 0.777 ± 0.000 [0.751, 0.805] | 0.832 ± 0.000 [0.819, 0.845]<br>LM 0.832 ± 0.000 [0.819, 0.845] |
| rotation k = 30 | 4.3 / 0.07 / 0.35 | 0.478 ± 0.000 [0.470, 0.486] | 0.561 ± 0.001 [0.541, 0.581]<br>LM 0.542 ± 0.002 [0.520, 0.565] | 0.806 ± 0.000 [0.792, 0.818]<br>LM 0.825 ± 0.000 [0.811, 0.839] | 0.780 ± 0.000 [0.753, 0.808]<br>LM 0.780 ± 0.000 [0.754, 0.808] | 0.832 ± 0.000 [0.819, 0.845]<br>LM 0.832 ± 0.000 [0.819, 0.845] |
| rotation k = 300 | 4.5 / 0.05 / 0.23 | 0.511 ± 0.000 [0.504, 0.520] | 0.511 ± 0.001 [0.482, 0.536]<br>LM 0.506 ± 0.002 [0.478, 0.531] | 0.801 ± 0.000 [0.787, 0.814]<br>LM 0.823 ± 0.000 [0.809, 0.837] | 0.781 ± 0.000 [0.755, 0.809]<br>LM 0.777 ± 0.000 [0.751, 0.805] | 0.832 ± 0.000 [0.819, 0.845]<br>LM 0.833 ± 0.000 [0.820, 0.845] |
| rotation random (geom., mean 10) | 3.8 / 0.14 / 0.54 | 0.374 ± 0.000 [0.367, 0.382] | 0.701 ± 0.001 [0.686, 0.714]<br>LM 0.638 ± 0.001 [0.622, 0.652] | 0.820 ± 0.000 [0.808, 0.832]<br>LM 0.828 ± 0.000 [0.814, 0.842] | 0.777 ± 0.000 [0.750, 0.807]<br>LM 0.783 ± 0.000 [0.757, 0.811] | 0.833 ± 0.000 [0.820, 0.845]<br>LM 0.832 ± 0.000 [0.819, 0.845] |
| packet loss p = 0.1 | 4.5 / 0.05 / 0.24 | 0.517 ± 0.000 [0.510, 0.526] | 0.521 ± 0.002 [0.491, 0.549]<br>LM 0.513 ± 0.002 [0.484, 0.543] | 0.791 ± 0.000 [0.777, 0.803]<br>LM 0.816 ± 0.001 [0.802, 0.829] | 0.747 ± 0.001 [0.723, 0.772]<br>LM 0.749 ± 0.001 [0.724, 0.774] | 0.827 ± 0.000 [0.814, 0.839]<br>LM 0.827 ± 0.000 [0.814, 0.839] |
| packet loss p = 0.3 | 4.4 / 0.07 / 0.29 | 0.520 ± 0.000 [0.511, 0.531] | 0.523 ± 0.001 [0.500, 0.548]<br>LM 0.515 ± 0.001 [0.493, 0.538] | 0.761 ± 0.000 [0.746, 0.773]<br>LM 0.793 ± 0.000 [0.779, 0.806] | 0.701 ± 0.000 [0.680, 0.720]<br>LM 0.714 ± 0.001 [0.691, 0.736] | 0.805 ± 0.000 [0.793, 0.816]<br>LM 0.805 ± 0.000 [0.794, 0.817] |

### T = 5 · DataReplay

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | F2MD (share flagged) |
|---|---|---|---|---|---|---|
| clean (paper) | 4.5 / 0.05 / 0.22 | 0.941 [0.935, 0.946] | 0.982 [0.979, 0.985]<br>LM 0.864 [0.849, 0.878] | 0.225 [0.214, 0.236]<br>LM 0.551 [0.541, 0.560] | 0.664 [0.645, 0.682]<br>LM 0.583 [0.562, 0.603] | 0.673 [0.663, 0.683]<br>LM 0.678 [0.669, 0.688] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.769 ± 0.000 [0.756, 0.781] | 0.850 ± 0.001 [0.836, 0.862]<br>LM 0.501 ± 0.003 [0.463, 0.532] | 0.259 ± 0.000 [0.249, 0.270]<br>LM 0.556 ± 0.000 [0.548, 0.563] | 0.587 ± 0.000 [0.566, 0.611]<br>LM 0.558 ± 0.000 [0.537, 0.582] | 0.676 ± 0.000 [0.666, 0.686]<br>LM 0.663 ± 0.000 [0.654, 0.671] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.909 ± 0.001 [0.901, 0.914] | 0.908 ± 0.001 [0.900, 0.915]<br>LM 0.497 ± 0.003 [0.456, 0.540] | 0.243 ± 0.000 [0.233, 0.254]<br>LM 0.552 ± 0.000 [0.543, 0.562] | 0.640 ± 0.000 [0.621, 0.660]<br>LM 0.527 ± 0.001 [0.506, 0.549] | 0.673 ± 0.000 [0.664, 0.683]<br>LM 0.675 ± 0.000 [0.666, 0.685] |
| rotation k = 10 | 4.2 / 0.08 / 0.61 | 0.911 ± 0.000 [0.905, 0.917] | 0.939 ± 0.000 [0.932, 0.946]<br>LM 0.680 ± 0.003 [0.657, 0.712] | 0.241 ± 0.000 [0.232, 0.252]<br>LM 0.553 ± 0.000 [0.544, 0.563] | 0.649 ± 0.000 [0.630, 0.669]<br>LM 0.557 ± 0.001 [0.538, 0.580] | 0.673 ± 0.000 [0.664, 0.683]<br>LM 0.676 ± 0.000 [0.667, 0.686] |
| rotation k = 30 | 4.3 / 0.07 / 0.35 | 0.921 ± 0.000 [0.915, 0.927] | 0.968 ± 0.000 [0.963, 0.972]<br>LM 0.813 ± 0.004 [0.797, 0.835] | 0.236 ± 0.000 [0.225, 0.246]<br>LM 0.554 ± 0.000 [0.545, 0.564] | 0.660 ± 0.000 [0.641, 0.678]<br>LM 0.591 ± 0.001 [0.572, 0.612] | 0.673 ± 0.000 [0.663, 0.683]<br>LM 0.677 ± 0.000 [0.668, 0.687] |
| rotation k = 300 | 4.5 / 0.05 / 0.23 | 0.938 ± 0.000 [0.932, 0.944] | 0.981 ± 0.000 [0.978, 0.983]<br>LM 0.859 ± 0.002 [0.844, 0.872] | 0.226 ± 0.000 [0.216, 0.237]<br>LM 0.551 ± 0.000 [0.542, 0.561] | 0.664 ± 0.000 [0.645, 0.682]<br>LM 0.585 ± 0.001 [0.565, 0.606] | 0.673 ± 0.000 [0.663, 0.683]<br>LM 0.678 ± 0.000 [0.669, 0.687] |
| rotation random (geom., mean 10) | 3.8 / 0.14 / 0.54 | 0.863 ± 0.000 [0.856, 0.870] | 0.917 ± 0.000 [0.909, 0.923]<br>LM 0.712 ± 0.002 [0.687, 0.735] | 0.269 ± 0.000 [0.259, 0.280]<br>LM 0.559 ± 0.000 [0.549, 0.568] | 0.648 ± 0.000 [0.629, 0.668]<br>LM 0.598 ± 0.001 [0.576, 0.620] | 0.674 ± 0.000 [0.664, 0.684]<br>LM 0.677 ± 0.000 [0.667, 0.686] |
| packet loss p = 0.1 | 4.5 / 0.05 / 0.24 | 0.939 ± 0.000 [0.934, 0.944] | 0.982 ± 0.000 [0.979, 0.984]<br>LM 0.860 ± 0.003 [0.848, 0.879] | 0.214 ± 0.001 [0.203, 0.223]<br>LM 0.550 ± 0.000 [0.541, 0.558] | 0.499 ± 0.000 [0.483, 0.513]<br>LM 0.542 ± 0.001 [0.522, 0.560] | 0.651 ± 0.000 [0.642, 0.660]<br>LM 0.656 ± 0.000 [0.647, 0.664] |
| packet loss p = 0.3 | 4.4 / 0.07 / 0.29 | 0.937 ± 0.000 [0.933, 0.942] | 0.979 ± 0.001 [0.976, 0.982]<br>LM 0.841 ± 0.003 [0.827, 0.858] | 0.197 ± 0.001 [0.189, 0.206]<br>LM 0.545 ± 0.001 [0.538, 0.551] | 0.286 ± 0.001 [0.273, 0.297]<br>LM 0.471 ± 0.001 [0.453, 0.488] | 0.607 ± 0.001 [0.599, 0.614]<br>LM 0.611 ± 0.001 [0.603, 0.617] |

### T = 5 · DoSRandom

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | F2MD (share flagged) |
|---|---|---|---|---|---|---|
| clean (paper) | 4.5 / 0.05 / 0.22 | 0.969 [0.967, 0.971] | 0.992 [0.991, 0.993]<br>LM 0.875 [0.860, 0.889] | 0.026 [0.025, 0.028]<br>LM 0.447 [0.439, 0.455] | 0.991 [0.991, 0.992]<br>LM 0.997 [0.997, 0.997] | 0.909 [0.906, 0.912]<br>LM 0.910 [0.907, 0.913] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.887 ± 0.000 [0.875, 0.898] | 0.909 ± 0.001 [0.901, 0.916]<br>LM 0.492 ± 0.004 [0.438, 0.545] | 0.056 ± 0.000 [0.054, 0.058]<br>LM 0.456 ± 0.000 [0.450, 0.462] | 0.995 ± 0.000 [0.994, 0.995]<br>LM 0.997 ± 0.000 [0.997, 0.997] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.905 ± 0.000 [0.901, 0.907] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.945 ± 0.000 [0.942, 0.947] | 0.944 ± 0.000 [0.938, 0.949]<br>LM 0.487 ± 0.004 [0.437, 0.549] | 0.047 ± 0.000 [0.046, 0.049]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.992 ± 0.000 [0.991, 0.993]<br>LM 0.997 ± 0.000 [0.997, 0.997] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.907 ± 0.000 [0.904, 0.910] |
| rotation k = 10 | 4.2 / 0.08 / 0.61 | 0.947 ± 0.000 [0.945, 0.949] | 0.968 ± 0.000 [0.965, 0.971]<br>LM 0.697 ± 0.003 [0.670, 0.727] | 0.045 ± 0.000 [0.043, 0.046]<br>LM 0.447 ± 0.000 [0.439, 0.454] | 0.992 ± 0.000 [0.991, 0.993]<br>LM 0.997 ± 0.000 [0.997, 0.997] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.908 ± 0.000 [0.905, 0.911] |
| rotation k = 30 | 4.3 / 0.07 / 0.35 | 0.954 ± 0.000 [0.952, 0.957] | 0.984 ± 0.000 [0.983, 0.986]<br>LM 0.825 ± 0.002 [0.807, 0.846] | 0.038 ± 0.000 [0.037, 0.040]<br>LM 0.447 ± 0.000 [0.439, 0.454] | 0.992 ± 0.000 [0.991, 0.992]<br>LM 0.997 ± 0.000 [0.997, 0.997] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.909 ± 0.000 [0.906, 0.912] |
| rotation k = 300 | 4.5 / 0.05 / 0.23 | 0.967 ± 0.000 [0.965, 0.969] | 0.991 ± 0.000 [0.990, 0.992]<br>LM 0.869 ± 0.000 [0.852, 0.885] | 0.028 ± 0.000 [0.027, 0.029]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.992 ± 0.000 [0.991, 0.992]<br>LM 0.997 ± 0.000 [0.997, 0.997] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.910 ± 0.000 [0.907, 0.913] |
| rotation random (geom., mean 10) | 3.8 / 0.14 / 0.54 | 0.910 ± 0.000 [0.907, 0.913] | 0.951 ± 0.000 [0.946, 0.955]<br>LM 0.724 ± 0.002 [0.698, 0.750] | 0.075 ± 0.000 [0.074, 0.076]<br>LM 0.446 ± 0.000 [0.438, 0.454] | 0.993 ± 0.000 [0.992, 0.993]<br>LM 0.997 ± 0.000 [0.997, 0.998] | 0.909 ± 0.000 [0.906, 0.912]<br>LM 0.908 ± 0.000 [0.905, 0.911] |
| packet loss p = 0.1 | 4.5 / 0.05 / 0.24 | 0.966 ± 0.000 [0.964, 0.968] | 0.991 ± 0.000 [0.990, 0.992]<br>LM 0.865 ± 0.001 [0.847, 0.882] | 0.032 ± 0.000 [0.031, 0.034]<br>LM 0.455 ± 0.000 [0.448, 0.462] | 0.984 ± 0.000 [0.983, 0.985]<br>LM 0.995 ± 0.000 [0.995, 0.996] | 0.870 ± 0.000 [0.867, 0.873]<br>LM 0.872 ± 0.000 [0.869, 0.875] |
| packet loss p = 0.3 | 4.4 / 0.07 / 0.29 | 0.959 ± 0.000 [0.957, 0.961] | 0.987 ± 0.000 [0.986, 0.989]<br>LM 0.843 ± 0.001 [0.824, 0.862] | 0.052 ± 0.000 [0.051, 0.054]<br>LM 0.470 ± 0.000 [0.465, 0.475] | 0.967 ± 0.000 [0.965, 0.969]<br>LM 0.993 ± 0.000 [0.992, 0.993] | 0.790 ± 0.001 [0.787, 0.793]<br>LM 0.792 ± 0.001 [0.789, 0.795] |

### T = 5 · DoSDisruptive

Raw AUROC / length-matched AUROC (Eq. 1); mean ± sd over 3 perturbation RNG seeds [95% vehicle-cluster CI, RNG seed 0].

| Condition | benign windows: mean n / n = 1 / link start | Length only (−n) | Length + link start (logistic, OOF) | Kinematic residual (mean) | One-class ConvAE recon (4 seeds) | F2MD (share flagged) |
|---|---|---|---|---|---|---|
| clean (paper) | 4.5 / 0.05 / 0.22 | 0.969 [0.967, 0.971] | 0.992 [0.991, 0.993]<br>LM 0.874 [0.858, 0.888] | 0.026 [0.025, 0.028]<br>LM 0.447 [0.439, 0.455] | 0.792 [0.778, 0.806]<br>LM 0.764 [0.750, 0.780] | 0.760 [0.752, 0.769]<br>LM 0.764 [0.755, 0.773] |
| rotation k = 2 | 1.9 / 0.09 / 1.00 | 0.887 ± 0.000 [0.875, 0.898] | 0.909 ± 0.001 [0.897, 0.920]<br>LM 0.493 ± 0.002 [0.439, 0.549] | 0.056 ± 0.000 [0.054, 0.058]<br>LM 0.456 ± 0.000 [0.450, 0.462] | 0.748 ± 0.000 [0.732, 0.765]<br>LM 0.715 ± 0.000 [0.699, 0.732] | 0.762 ± 0.000 [0.754, 0.771]<br>LM 0.756 ± 0.000 [0.748, 0.764] |
| rotation k = 5 | 4.2 / 0.09 / 1.00 | 0.945 ± 0.000 [0.942, 0.947] | 0.944 ± 0.000 [0.938, 0.950]<br>LM 0.489 ± 0.006 [0.440, 0.551] | 0.047 ± 0.000 [0.046, 0.049]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.778 ± 0.000 [0.764, 0.792]<br>LM 0.716 ± 0.000 [0.700, 0.733] | 0.760 ± 0.000 [0.752, 0.769]<br>LM 0.761 ± 0.000 [0.753, 0.770] |
| rotation k = 10 | 4.2 / 0.08 / 0.61 | 0.947 ± 0.000 [0.945, 0.949] | 0.968 ± 0.000 [0.965, 0.971]<br>LM 0.697 ± 0.002 [0.668, 0.728] | 0.045 ± 0.000 [0.043, 0.046]<br>LM 0.447 ± 0.000 [0.439, 0.454] | 0.783 ± 0.000 [0.770, 0.797]<br>LM 0.738 ± 0.001 [0.723, 0.756] | 0.760 ± 0.000 [0.752, 0.769]<br>LM 0.762 ± 0.000 [0.754, 0.771] |
| rotation k = 30 | 4.3 / 0.07 / 0.35 | 0.954 ± 0.000 [0.952, 0.957] | 0.984 ± 0.000 [0.983, 0.986]<br>LM 0.825 ± 0.001 [0.806, 0.845] | 0.038 ± 0.000 [0.037, 0.040]<br>LM 0.447 ± 0.000 [0.439, 0.454] | 0.789 ± 0.000 [0.776, 0.803]<br>LM 0.763 ± 0.001 [0.748, 0.778] | 0.760 ± 0.000 [0.752, 0.769]<br>LM 0.763 ± 0.000 [0.755, 0.772] |
| rotation k = 300 | 4.5 / 0.05 / 0.23 | 0.967 ± 0.000 [0.965, 0.969] | 0.991 ± 0.000 [0.990, 0.992]<br>LM 0.869 ± 0.001 [0.854, 0.885] | 0.028 ± 0.000 [0.027, 0.029]<br>LM 0.447 ± 0.000 [0.439, 0.455] | 0.792 ± 0.000 [0.778, 0.806]<br>LM 0.765 ± 0.001 [0.750, 0.781] | 0.760 ± 0.000 [0.752, 0.769]<br>LM 0.764 ± 0.000 [0.755, 0.772] |
| rotation random (geom., mean 10) | 3.8 / 0.14 / 0.54 | 0.910 ± 0.000 [0.907, 0.913] | 0.950 ± 0.000 [0.946, 0.955]<br>LM 0.723 ± 0.002 [0.699, 0.753] | 0.075 ± 0.000 [0.074, 0.076]<br>LM 0.446 ± 0.000 [0.438, 0.454] | 0.783 ± 0.000 [0.770, 0.798]<br>LM 0.759 ± 0.001 [0.743, 0.775] | 0.761 ± 0.000 [0.752, 0.769]<br>LM 0.762 ± 0.000 [0.754, 0.771] |
| packet loss p = 0.1 | 4.5 / 0.05 / 0.24 | 0.966 ± 0.000 [0.964, 0.968] | 0.991 ± 0.000 [0.990, 0.992]<br>LM 0.864 ± 0.003 [0.848, 0.881] | 0.032 ± 0.000 [0.031, 0.034]<br>LM 0.455 ± 0.000 [0.448, 0.462] | 0.677 ± 0.000 [0.663, 0.692]<br>LM 0.738 ± 0.001 [0.722, 0.753] | 0.732 ± 0.000 [0.724, 0.740]<br>LM 0.736 ± 0.001 [0.728, 0.744] |
| packet loss p = 0.3 | 4.4 / 0.07 / 0.29 | 0.959 ± 0.000 [0.957, 0.961] | 0.987 ± 0.000 [0.986, 0.989]<br>LM 0.842 ± 0.002 [0.824, 0.861] | 0.052 ± 0.000 [0.051, 0.054]<br>LM 0.470 ± 0.000 [0.465, 0.475] | 0.519 ± 0.001 [0.502, 0.537]<br>LM 0.686 ± 0.001 [0.669, 0.703] | 0.675 ± 0.001 [0.668, 0.681]<br>LM 0.678 ± 0.000 [0.671, 0.684] |