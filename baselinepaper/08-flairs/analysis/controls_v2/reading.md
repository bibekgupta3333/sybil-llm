## Plain-language reading

**A. What Eq. (1) is made of.** For DataReplay, DoSRandom and DoSDisruptive the length-matched AUROC of Eq. (1) is
mostly the n = 1 stratum: at T = 32 it carries 70% of the weight for DataReplay (53,530 attack vs 3,107 benign windows)
and 89% for both DoS attacks (≈177,500 vs 3,107). At T = 5 the shares are the same (n = 1 benign 10,745). For
GridSybil the n = 1 share is small (8.4% at T = 32, 6.2% at T = 5), so Eq. (1) is not dominated by one stratum there.
Re-weighting changes the unseen-attack conclusions in opposite directions:

- DoS: every reconstruction score is weakest at n = 1 and near-perfect at n ≥ 2. One-class ConvAE reconstruction on
  DoSDisruptive at T = 32: n = 1 0.681, n = 2 0.988, n = 3 0.996; Eq. (1) 0.716, n ≥ 2 0.990, benign-weighted 0.903,
  balanced 0.865. Length × link-start matching on n ≥ 2 keeps 0.99 for the one-class and masked models. So the paper's
  matched DoSDisruptive values (0.60–0.76) understate what the scores do on windows with ≥ 2 rows; the n ≥ 2 signal is
  plausibly the inter-arrival time of a flooding sender (untested here). DoSRandom stays ≥ 0.95 under every weighting for the one-class recon and masked scores.
- DataReplay: the n = 1 stratum is the only one where the one-class recon and masked scores are near or above chance
  (0.54–0.62 at T = 32; Mahalanobis 0.43); at n ≥ 2 every bin is below chance (0.26–0.45). Eq. (1) (0.40–0.58)
  therefore **overstates** them; restricted to n ≥ 2 it is 0.33–0.49 and with balanced weights 0.35–0.55 (T = 32 and 5). The paper's "DataReplay is not detected" holds under
  every weighting. TimesNet kNN-5 (pretrained 0.751–0.785 per bin, random-init 0.702–0.807) is the exception, as in Table 4.
- The supervised head is below chance on DoSRandom in every bin (0.23–0.34).

**B. Does the score add information beyond length and link start?** On GridSybil, yes, clearly: out-of-fold AUROC of
[one-hot n, link start] is 0.561 (T = 32) / 0.520 (T = 5); adding the rank-transformed score raises it by
+0.205 [0.185, 0.224] (one-class recon T32), +0.271 (T5), +0.14–0.16 (TabResnet), +0.08–0.14 (unlabelled), +0.332
[0.315, 0.349] (TimesNet kNN-5), +0.281 (TimesNet random-init kNN-5), +0.360 (supervised head). On DataReplay the base
model alone reaches 0.959 (T32) / 0.982 (T5); scores add +0.002–0.007 AUROC for the ConvAE / masked AE / supervised
models (log-loss −0.002 to −0.010 nats per window, CIs above 0 but tiny) and +0.016–0.017 for TimesNet kNN-5
(pretrained and random-init alike). On DoS the base model reaches 0.972 / 0.992 and every score adds +0.002–0.028
AUROC, up to ≈ 0.999 — consistent with A: the scores separate DoS windows with ≥ 2 rows almost perfectly, which length
and link start alone do not. TimesNet Mahalanobis adds almost nothing on DoS (+0.002–0.003).

**C. Ghost vs own-track.** Every GridSybil detector separates ghost windows far better than the attacker's own
genuine-track windows; own-track AUROC is 0.48–0.58 for every label-free score (length only 0.52–0.55), with CIs that
include or barely exclude 0.5–0.55, at every T. Examples (raw, ghost / own): one-class ConvAE recon T32 0.778 / 0.556,
T5 0.841 / 0.549; TabResnet T32 0.732 / 0.553; unlabelled T32 0.629 / 0.543; TimesNet kNN-5 0.966 / 0.571,
random-init 0.905 / 0.578; ConvAE-latent kNN-5 0.777 / 0.547. Only the supervised head is clearly above on own-track
(0.644 at T32, 0.663 at T64, CIs [0.617, 0.672], [0.642, 0.686]); ghost 0.999. Below-chance Mahalanobis at T64 / T48 is
a ghost effect (ghost 0.28–0.43, own 0.48–0.49).

**D. Is TimesNet's advantage the kNN scorer?** Partly, not wholly. kNN-5 on the 16-d one-class ConvAE latent (same
scorer class, same 200,000 bank windows) gives GridSybil raw 0.731 ± 0.006 (recon 0.734) but length-matched
0.796 ± 0.006 [0.781, 0.812] (recon 0.740): the scorer lifts the matched ConvAE value by ≈ 0.06, but stays below
TimesNet random-init (0.836 [0.822, 0.849]) and pretrained (0.875 [0.864, 0.884]) kNN-5, one seed each. Ghost-only:
0.777 vs 0.905 (random-init) and 0.966 (pretrained). So on GridSybil the ordering is ConvAE-kNN < untrained TimesNet
< pretrained TimesNet: the architecture / 128-d embedding accounts for more than the scorer, and pretraining adds
+0.04 on top (one seed). On the unseen attacks ConvAE-latent kNN is far below chance raw (DataReplay 0.318, DoSRandom
0.480, DoSDisruptive 0.338: short attack windows sit near short benign windows) but high when length-matched
(0.765 / 0.970 / 0.839), similar to TimesNet random-init (0.780 / 0.989 / 0.848).
