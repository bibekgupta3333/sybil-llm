## Plain-language reading

**Question.** The paper's links are keyed by (receiver, pseudonym, true sender). The true sender is not available to
a receiver, and GridSybil ghosts of different attackers share the sentinel pseudonym 1. What happens if links are
keyed only by what a receiver sees, (receiver, pseudonym)?

**Answer: no material change with the paper's test set, and every detector scores higher when the receiver's full
merge is kept.** Side analysis of existing models (no training,
no split change, RULE 1); one-class ConvAE four seeds, TimesNet one seed.

* Only GridSybil windows change. Benign vehicles never share a pseudonym, so all 60,142 (T = 32) / 219,722 (T = 5)
  benign test windows are byte-identical to the paper's (asserted). No window mixes benign and attacker messages. The
  attacker's own track (its genuine k = 1 pseudonym) is never shared either, so the own-track windows and their
  scores are unchanged (all detectors stay near chance on them, as in the paper).
* With the test-set filter applied before merging (`pseudo`: only messages of test vehicles, as the paper's test
  set), only 5.5% (T = 32) / 3.3% (T = 5) of GridSybil windows mix senders. Detector AUROCs move by at most 0.007 on all
  windows (0.013 on ghost windows), in both directions: T = 32 length-matched ConvAE 0.740 → 0.739 (Δ −0.002
  [−0.003, +0.001]), TimesNet kNN-5 0.875 → 0.873 (−0.002 [−0.003, −0.001]), residual 0.821 → 0.823 (+0.003
  [+0.001, +0.004]), F2MD 0.845 → 0.840 (−0.005 [−0.006, −0.003]); T = 5 changes are ≤ 0.005. Small but some CIs
  exclude 0; no conclusion of the paper depends on them.
* A real receiver would also merge in ghosts of attackers that our split puts in train / val (most of what pseudonym
  1 carries: 607,791 such messages share a pseudonym with a test attacker at the same receiver). With that merge
  (`pseudo_all`, then windows without a test-vehicle message dropped), 31% (T = 32) / 32% (T = 5) of GridSybil
  windows mix senders, and every detector scores *higher*: T = 32 length-matched ConvAE 0.740 → 0.788, TimesNet 0.875
  → 0.896, random-init TimesNet 0.836 → 0.863, residual 0.821 → 0.862, F2MD 0.845 → 0.868. Merged ghost streams
  interleave fabricated tracks of several attackers, which is even less consistent than one ghost track. Window length
  flips direction there (raw 0.437: merged ghost windows are longer than benign), so its raw AUROC is not
  comparable; length-matched numbers are.
* So the true-sender key in the paper is conservative for GridSybil ghost windows, not a source of inflated scores.
  The privileged information in the paper's test sets is in the labels and the test-vehicle filter, not in the
  grouping. Caveats: the `pseudo_all` windows contain messages of train / val attackers (harmless for these benign- or
  label-free-trained detectors, but the windows are no longer test-vehicle only); labels are still per sender vehicle
  (a window is attack if any message is from a GridSybil attacker); TimesNet is one seed; the TimesNet bank was
  re-embedded on MPS (stored run: CUDA), per-window kNN-5 differences ≤ 1.2e-3, window AUROC equal to 1e-6. Bootstrap clusters = connected components of test
  vehicles sharing a window in any mode (560 clusters, largest 31 vehicles), so CIs are close to, not identical with,
  the paper's per-vehicle CIs.
