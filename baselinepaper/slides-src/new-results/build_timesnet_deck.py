"""Build baselinepaper/timesnet-results-slides.html: the TimesNet one-class results deck (clean + mix10).

Usage (system python3, no third-party packages), from anywhere:
    python3 baselinepaper/slides-src/new-results/build_timesnet_deck.py

The deck reuses build_deck.py as a module: its helpers, its loaded value files (values_mix10.json,
values_baselines.json), its CSS / JS and eight of its slides (six contamination slides, the T32 comparison and the
all-results table). Importing build_deck runs it and rewrites baselinepaper/new-results-slides.html with identical,
deterministic output. Every number on a new slide is formatted from the value files, and every claim stated on a
slide is asserted below, so a changed value file fails the build instead of producing a wrong sentence.
TimesNet runs are one seed (0): side experiments, not thesis results (RULE 1).
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "timesnet-results-slides.html"


def _load_base_deck():
    """Imports build_deck.py with its default output path and returns the module."""
    sys.argv = [sys.argv[0]]
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import build_deck  # noqa: E402  (runs the base build; deterministic)

    return build_deck


bd = _load_base_deck()

ATT4 = ["GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"]
OFF_GRID = ["DataReplay", "DoSRandom", "DoSDisruptive"]
DOS = ["DoSRandom", "DoSDisruptive"]
BINS = ["n1", "n2", "n3", "n_ge_4"]
BIN_LABEL = {"n1": "n = 1", "n2": "n = 2", "n3": "n = 3", "n_ge_4": "n ≥ 4"}
SCORE_LABEL = {"knn_k5": "kNN-5", "mahalanobis": "Mahalanobis", "recon": "recon"}
STAGES = ["Model", "Clean results", "Contamination", "Comparison", "Wrap-up"]
Z_DIM = 128  # encoder width d = 128 (decision D12); the effective rank of z is read against it
TIE = 0.005  # |pretrained - random-init| below this is called a tie on the slides

CSS_TN = """
table.lb { font-size: 16px; } table.lb th { font-size: 13.5px; text-align: center; } table.lb td, table.lb th { padding: 5px 7px; white-space: nowrap; }
table.lb td.att { font-weight: 700; color: var(--accent); vertical-align: middle; }
table.lb td.up { background: var(--hl-bg); color: var(--hl-text); font-weight: 700; }
table.lb td.ri { color: var(--muted); } table.lb .gl0 { border-left: 2px solid var(--border); }
table.lb tr.sep td { border-top: 2px solid var(--border); }
table.cl td.up { background: var(--hl-bg); color: var(--hl-text); font-weight: 700; }
table.cl td.ri { color: var(--muted); } table.cl .gl0 { border-left: 2px solid var(--border); }
ul.mp { font-size: 19px; line-height: 1.38; padding-left: 22px; margin: 0; } ul.mp li { margin-bottom: 9px; }
ul.mp b { color: var(--text); } ul.mp code { font-size: 16.5px; }
.two h3.mt { margin-top: 14px; }
.hl6 .tile { padding: 14px 18px 12px; } .hl6 .num { font-size: 46px; margin: 2px 0 4px; } .hl6 .txt { font-size: 17px; line-height: 1.35; }
.hl6 .tile h3 { font-size: 19px; }
.tag { font-size: 12px; font-weight: 700; letter-spacing: 0.6px; text-transform: uppercase; color: var(--warm-text); margin-left: 6px; }
"""


class CleanEval:
    """Read access to the clean TimesNet evaluation and its random-init control in values_mix10.json."""

    def __init__(self, mix10):
        raw = mix10["raw_recompute_per_evaluation"]
        self.pre = raw["clean"]
        self.ri = raw["clean_random_init"]

    def _src(self, random_init):
        return self.ri if random_init else self.pre

    def auroc(self, attack, score, random_init=False):
        """Test window AUROC over all windows."""
        return self._src(random_init)["by_test_attack"][attack][score]["auroc_all"]

    def bins(self, attack, score, random_init=False):
        """AUROC per length bin (n = 1 / 2 / 3 / >= 4 real rows)."""
        return self._src(random_init)["by_test_attack"][attack][score]["auroc_by_length_bin"]

    def recall(self, attack, score):
        """Recall and benign test FPR at the benign-val p95 threshold (pretrained)."""
        d = self.pre["by_test_attack"][attack][score]
        return d["recall_at_p95"], d["benign_fpr_at_p95"]

    def length_only(self, attack):
        return self.pre["by_test_attack"][attack]["length_only"]["auroc_all"]

    def bins_won(self, attack, score):
        """Length bins where the pretrained encoder scores above the random-init control."""
        p, r = self.bins(attack, score), self.bins(attack, score, True)
        return [b for b in BINS if p[b] > r[b]]


class ReusedSlides:
    """Slides of build_deck.py, looked up by the start of their <h2> text and moved to a new stage."""

    STRIP_RE = re.compile(r'<div class="strip" aria-label="sections">.*?</div>', re.S)
    STAGE_RE = re.compile(r'data-stage="[^"]*"')
    H2_RE = re.compile(r"<h2[^>]*>(.*?)</h2>", re.S)

    def __init__(self, slides):
        self._slides = list(slides)

    def find(self, prefix):
        """Returns the one slide whose <h2> text starts with prefix."""
        hits = [s for s in self._slides if (m := self.H2_RE.search(s)) and m.group(1).startswith(prefix)]
        assert len(hits) == 1, (prefix, len(hits))
        return hits[0]

    def restaged(self, prefix, stage):
        """The slide with its progress strip and data-stage rebuilt for the TimesNet deck's stages."""
        html = self.find(prefix)
        html, n_strip = self.STRIP_RE.subn(lambda _: bd.strip(stage), html, count=1)
        html, n_stage = self.STAGE_RE.subn(f'data-stage="{stage}"', html, count=1)
        assert n_strip == 1 and n_stage == 1, prefix
        return html


class TimesNetDeck:
    """Builds the TimesNet results deck on top of build_deck's helpers, data handles and slides."""

    CONTAMINATION = ["mix10: the one-class TimesNet", "Contamination lowers", "Clean vs mix10", "Spill-over",
                     "Refit on benign windows only", "Without a refit (indicative only)"]
    COMPARISON = ["GridSybil, T32: TimesNet leads unsupervised models (seed 0)",
                  "All results in one table"]

    def __init__(self):
        self.reused = ReusedSlides(bd.SLIDES)
        self.clean = CleanEval(bd.M)
        self.tr = bd.TR["clean"]
        self.f11 = re.search(r"(\d+)-(\d+)% 1-3 rows", bd.M["notes"][6]).groups()
        bd.STAGES = STAGES
        bd.SLIDES = []
        self._check_sources()

    # ------------------------------------------------------------ consistency between the two views of the data
    def _check_sources(self):
        """The clean columns of table1 and the raw per-evaluation recompute must be the same numbers."""
        for a in ATT4:
            assert abs(bd.T1[a]["length_only"] - self.clean.length_only(a)) < 1e-9, a
            for s in SCORE_LABEL:
                assert bd.T1[a][s]["clean_pretrained"] == self.clean.auroc(a, s), (a, s)
                assert bd.T1[a][s]["clean_random_init"] == self.clean.auroc(a, s, True), (a, s)
            for s in ("knn_k5", "mahalanobis"):
                assert bd.T1[a][s]["by_length_bin_clean_pretrained"] == self.clean.bins(a, s), (a, s)
        assert max(bd.M["meta"]["recompute_max_abs_diff_vs_summary"].values()) == 0.0

    # ------------------------------------------------------------ slides
    def title(self):
        bd.SLIDES.append(f"""<section class="slide title-slide" data-stage="">
{bd.strip("")}
<div class="kicker">TimesNet · one-class · contamination</div>
<h1>TimesNet one-class: preliminary results (clean + {bd.SHARE}% contamination)</h1>
<p class="sub">Seed 0 · test window AUROC · side experiment, not yet a thesis result</p>
<p class="author">Bibek Gupta<br><span>Department of Computer Science, Florida Polytechnic University</span></p>
<p class="foot">2 December 2026 · press N for speaker notes</p>
<aside class="notes">This deck is only about the TimesNet. First the clean one-class model: how it trained and how it does on the four attacks, including inside window-length bins. Then the contamination experiment, where {bd.SHARE}% of the training data is unlabelled attack traffic. Then how it compares with the autoencoder baselines. Everything is seed 0 and test window AUROC, so these are side experiments, not thesis results yet.</aside>
</section>""")

    def model(self):
        tr, ce = self.tr, self.clean
        sn = bd.M["meta"]["score_names"]
        bank = ce.pre["knn_bank_size"]
        assert tr["train_benign"] == tr["train_windows_total"] and tr["train_attack"] == 0
        assert tr["val_benign"] == tr["val_windows_total"] and tr["val_attack"] == 0
        assert ce.pre["fit_train_windows"] == tr["train_windows_total"]
        assert f"{bank // 1000}k" in sn["knn_k5"] and "Mahalanobis on z" in sn["mahalanobis"]
        assert ce.pre["protocol_thresholds_from_string"].startswith("benign val") and ce.pre["thresholds_from_val_codes"] == []
        assert "T4" in bd.M["notes"][4] and f"{tr['wall_hours']:.2f} h" in bd.M["notes"][4]
        assert tr["real_updates"] == tr["planned_updates"] and tr["final_lr"] == 0 and tr["stop_reason"] == "max_epochs"
        assert tr["device"] == "cuda"
        knn_txt = sn["knn_k5"].split("(")[1].split(";")[0].replace("1 - ", "1 − ").replace("cos sim", "cosine similarity")
        bd.slide("Model", f"""<h2>Model and protocol: one-class TimesNet on <code>all/T32_benign</code></h2>
<div class="two">
<div><h3>Model and data</h3><ul class="mp">
<li><b>TimesNet</b> encoder + heads, <b>{bd.n0(tr['params_total'])}</b> parameters, pretrained self-supervised on <b>benign windows only</b> (the labels select the data; the training code never opens them).</li>
<li>Windows of all 8 folders, split by vehicle: train <b>{bd.n0(tr['train_windows_total'])}</b> · val <b>{bd.n0(tr['val_windows_total'])}</b> · test <b>{bd.N_BENIGN_TEST}</b> benign, plus the 4 attack test splits of the same test vehicles.</li>
<li>Losses: masked reconstruction · physics heads P1–P3 on <b>injected</b> violations · contrastive (InfoNCE).</li>
<li>Training: {tr['epochs_run']} epochs, {bd.n0(tr['real_updates'])} updates, {tr['wall_hours']:.2f} h on one T4, LR → {tr['final_lr']:g} at the last update.</li>
</ul></div>
<div><h3>Scores (anomaly = higher)</h3><ul class="mp">
<li><b>Reconstruction</b>: {sn['recon']}.</li>
<li><b>Mahalanobis on z</b> (z = the {Z_DIM}-d average-pooled embedding): mean / covariance fitted on the {bd.n0(ce.pre['fit_train_windows'])} train windows.</li>
<li><b>kNN-5</b>: {knn_txt}, a {bd.n0(bank)}-window benign-train bank.</li>
<li>Alarm thresholds: p95 / p99 of the <b>benign val</b> scores.</li>
</ul>
<h3 class="mt">Controls</h3><ul class="mp">
<li><b>Random-init</b>: same architecture and scorers, untrained weights.</li>
<li><b>Length only</b>: score = −(number of messages in the window), no model.</li>
</ul></div>
</div>
<p class="foot">Run <code>model-t32b-seed0</code>, one seed. Same benign test windows as the one-class ConvAE and masked AE at T32.</p>""",
                 f"This is the model. A TimesNet encoder with about {tr['params_total'] / 1e6:.1f} million parameters, trained only on benign windows from all eight folders. It never sees an attack label; the labels are only used to pick the benign data. Three self-supervised losses: fill in masked rows, spot physics violations that we inject ourselves, and a contrastive loss. It trained for {tr['epochs_run']} epochs on one T4 in about {tr['wall_hours']:.0f} hours. To detect attacks I use three scores: reconstruction error, Mahalanobis distance of the embedding, and the distance to the five nearest benign training windows. Two controls keep me honest: the same network with random weights, and simply counting the messages in a window.")

    def health(self):
        tr = self.tr
        le = tr["last_epoch"]
        ratio = tr["val_recon_at_best"] / tr["val_recon_interp_baseline_at_best"]
        assert tr["best_epoch"] == tr["epochs_run"], "best epoch is the last epoch (stated on the slide)"
        assert ratio < 1 and le["auroc_p1"] >= 0.998 and tr["skipped_steps_total"] == 0
        assert 0 < le["z_effective_rank"] < Z_DIM and le["length_probe_r2"] > 0.9
        run_dir = HERE.parents[2] / tr["run_dir"]
        assert (run_dir / "summary.json").is_file() and (run_dir / "history.jsonl").is_file(), run_dir
        tiles = [
            ("Best val_joint", f"{tr['best_val_joint']:.3f}",
             f"Joint validation loss; best epoch {tr['best_epoch']} of {tr['epochs_run']} (the last one)."),
            ("Val recon vs interpolation", f"{ratio:.2f}×",
             f"Masked reconstruction {tr['val_recon_at_best']:.3f} vs {tr['val_recon_interp_baseline_at_best']:.3f} for linear interpolation between neighbours."),
            ("z effective rank", f"{le['z_effective_rank']:.1f}<span style='font-size:0.5em'> / {Z_DIM}</span>",
             "Last epoch. The embedding spreads over most of its dimensions: not collapsed."),
            ("Length-probe R²", f"{le['length_probe_r2']:.3f}",
             "Last epoch. A linear probe reads the window length from z almost perfectly, so z carries length (F11: DataReplay / DoS windows are mostly 1–3 messages)."),
            ("P1 AUROC", f"{le['auroc_p1']:.4f}",
             "Last epoch, on injected violations. ≈ 0.999 means the injection task is <b>too easy</b>; it says little about real attacks."),
            ("Skipped steps", f"{tr['skipped_steps_total']}",
             f"{bd.n0(tr['real_updates'])} of {bd.n0(tr['planned_updates'])} updates ran; no batch skipped."),
        ]
        cards = "".join(f'<div class="card tile"><span class="lab">{lab}</span><div class="num k">{num}</div><p class="txt">{txt}</p></div>'
                        for lab, num, txt in tiles)
        bd.slide("Model", f"""<h2>Training health of the clean run: healthy, but the physics task is too easy</h2>
<div class="cards3 hl6">{cards}</div>
<p class="foot">Source: the run's own <code>{self.tr['run_dir']}/summary.json</code> + <code>history.jsonl</code> (via <code>values_mix10.json</code>). Val-based numbers are not comparable with the mix10 runs (different val sets).</p>""",
                 f"Training was healthy. The best validation loss came at the last epoch, so a longer schedule might help a little. Reconstruction error is about {ratio:.2f} of what simple interpolation gets. The embedding uses about {le['z_effective_rank']:.0f} of {Z_DIM} dimensions, so it did not collapse. Two warning signs. A linear probe recovers the window length from the embedding with R squared {le['length_probe_r2']:.2f}, so length is strongly encoded, which matters for the short-window attacks. And the physics head detects injected violations at {le['auroc_p1']:.3f}: that task is too easy and does not tell us much.")

    def clean_table(self):
        ce = self.clean
        rows, highlighted = "", set()
        for a in ATT4:
            length = ce.length_only(a)
            row = f"<tr><td>{a}</td>"
            for s in ("knn_k5", "mahalanobis", "recon"):
                v, r = ce.auroc(a, s), ce.auroc(a, s, True)
                up = v > length and v > r
                if up:
                    highlighted.add(a)
                row += f'<td class="n{" up" if up else ""}{" gl0" if s == "knn_k5" else ""}">{bd.f3(v)}</td>'
            for s in ("knn_k5", "mahalanobis"):
                row += f'<td class="n ri{" gl0" if s == "knn_k5" else ""}">{bd.f3(ce.auroc(a, s, True))}</td>'
            rec, fpr = ce.recall(a, "knn_k5")
            row += f'<td class="n gl0"><b>{bd.f3(length)}</b></td><td class="n gl0">{bd.f3(rec)} <span style="color:var(--muted)">(FPR {bd.f3(fpr)})</span></td></tr>'
            rows += row
        # claims on the slide
        assert highlighted == {"GridSybil"}, highlighted
        g = ce.auroc("GridSybil", "knn_k5")
        assert g - ce.length_only("GridSybil") > 0.3
        off_margin = max(ce.auroc(a, s) - ce.length_only(a) for a in OFF_GRID for s in SCORE_LABEL)
        assert off_margin < TIE
        assert all(ce.auroc("DataReplay", s) < ce.length_only("DataReplay") for s in SCORE_LABEL)
        for a in OFF_GRID:
            for s in ("knn_k5", "mahalanobis"):
                assert ce.auroc(a, s, True) >= ce.auroc(a, s) - TIE, (a, s)
        edge = max(((a, s) for a in OFF_GRID for s in SCORE_LABEL), key=lambda k: ce.auroc(*k) - ce.length_only(k[0]))
        assert edge == ("DoSRandom", "knn_k5")
        len_dos = [ce.length_only(a) for a in DOS]
        assert round(len_dos[0], 3) == round(len_dos[1], 3)
        bd.slide("Clean results", f"""<h2>Clean model on all four attacks: only GridSybil is clearly above length</h2>
<table class="t18 cl"><tr><th>Test attack</th><th class="n gl0">kNN-5</th><th class="n">Mahalanobis</th><th class="n">recon</th><th class="n gl0">random-init kNN-5</th><th class="n">random-init Maha</th><th class="n gl0">length only</th><th class="n gl0">kNN-5 recall @ p95</th></tr>{rows}</table>
<div class="two" style="margin-top: 16px">
<div><h3>Reading</h3><p class="cap3"><b>GridSybil</b>: kNN-5 {bd.f3(g)} vs length only {bd.f3(ce.length_only('GridSybil'))} and random-init {bd.f3(ce.auroc('GridSybil', 'knn_k5', True))}; Mahalanobis {bd.f3(ce.auroc('GridSybil', 'mahalanobis'))} vs random-init {bd.f3(ce.auroc('GridSybil', 'mahalanobis', True))}. Pretraining adds a gain here (seed 0; seeds 1–2 pending).</p></div>
<div><h3>DataReplay / DoS</h3><p class="cap3">Length only gives {bd.f3(ce.length_only('DataReplay'))} / {bd.f3(len_dos[0])}; ~{self.f11[0]}–{self.f11[1]}% of these test windows have 1–3 rows (F11). Random-init ties or beats pretrained. The one learned score past length, DoSRandom kNN-5 (+{ce.auroc(*edge) - ce.length_only('DoSRandom'):.3f}), is below its own random-init ({bd.f3(ce.auroc('DoSRandom', 'knn_k5', True))}).</p></div>
</div>
<p class="fnote">Seed 0, test window AUROC vs {bd.N_BENIGN_TEST} benign test windows. Highlighted = pretrained score above both length only and its own random-init control (recon's random-init: {', '.join(bd.f3(ce.auroc(a, 'recon', True)) for a in ATT4)}). Recall / FPR at the benign-val p95 threshold.</p>""",
                 f"One table for the clean model. GridSybil is the only attack where the pretrained scores are well above both controls: kNN-5 {bd.f3(g)}, against {bd.f3(ce.length_only('GridSybil'))} for counting messages and {bd.f3(ce.auroc('GridSybil', 'knn_k5', True))} for the untrained network. At the p95 threshold kNN-5 catches {ce.recall('GridSybil', 'knn_k5')[0] * 100:.0f}% of GridSybil windows. For DataReplay and the two DoS attacks almost every window has one to three messages, so counting messages already gives about {bd.f3(ce.length_only('DataReplay'))} to {bd.f3(len_dos[0])}, and the untrained network does as well as or better than the trained one. So on those three attacks I see no evidence that pretraining helps.")

    def length_bins(self):
        ce = self.clean
        groups = [("All windows", None)] + [(BIN_LABEL[b], b) for b in BINS]
        h1 = '<tr><th rowspan="2" style="text-align:left">Attack</th><th rowspan="2" style="text-align:left">Score</th>' + "".join(
            f'<th colspan="2" class="gl0">{lab}</th>' for lab, _ in groups) + "</tr>"
        h2 = "<tr>" + "".join('<th class="gl0">pre</th><th>RI</th>' for _ in groups) + "</tr>"
        rows = ""
        for a in ATT4:
            for i, s in enumerate(("knn_k5", "mahalanobis")):
                first = f'<td rowspan="2" class="att">{a}</td>' if i == 0 else ""
                row = f'<tr{" class=\"sep\"" if i == 0 else ""}>{first}<td>{SCORE_LABEL[s]}</td>'
                for _, b in groups:
                    p = ce.auroc(a, s) if b is None else ce.bins(a, s)[b]
                    r = ce.auroc(a, s, True) if b is None else ce.bins(a, s, True)[b]
                    row += f'<td class="n gl0{" up" if p > r else ""}">{bd.f3(p)}</td><td class="n ri">{bd.f3(r)}</td>'
                rows += row + "</tr>"
        # claims on the slide
        gk, gkr = ce.bins("GridSybil", "knn_k5"), ce.bins("GridSybil", "knn_k5", True)
        assert ce.bins_won("GridSybil", "knn_k5") == ["n2", "n3", "n_ge_4"] and gk["n1"] < gkr["n1"]
        assert ce.bins_won("GridSybil", "mahalanobis") == BINS
        for a in DOS:
            assert ce.bins_won(a, "knn_k5") == ["n2", "n3", "n_ge_4"], a
            assert "n1" not in ce.bins_won(a, "mahalanobis"), a
        maha_dos_miss = [(a, b) for a in DOS for b in BINS[1:] if b not in ce.bins_won(a, "mahalanobis")]
        assert maha_dos_miss == [("DoSRandom", "n3")], maha_dos_miss
        assert ce.bins_won("DataReplay", "knn_k5") == ["n2", "n3"] and ce.bins_won("DataReplay", "mahalanobis") == ["n2", "n3"]
        dr_max = max(max(ce.bins("DataReplay", s).values()) for s in ("knn_k5", "mahalanobis"))
        a_, b_ = maha_dos_miss[0]
        bd.slide("Clean results", f"""<h2>Length bins: the GridSybil gain holds; on DoS, n = 1 goes to random-init</h2>
<table class="lb">{h1}{h2}{rows}</table>
<div class="two" style="margin-top: 12px">
<div><h3>GridSybil</h3><p class="cap3">kNN-5 pretrained {bd.rng(list(gk.values()))} in every bin; above random-init at n ≥ 2 (n ≥ 4: {bd.f3(gk['n_ge_4'])} vs {bd.f3(gkr['n_ge_4'])}), slightly below at n = 1 ({bd.f3(gk['n1'])} vs {bd.f3(gkr['n1'])}). Mahalanobis beats random-init in all four bins. Not a length artefact.</p></div>
<div><h3>DataReplay / DoS</h3><p class="cap3">DoS: pretrained beats random-init at n ≥ 2 but is lower at n = 1 (Mahalanobis also at {a_} {BIN_LABEL[b_]}). The 1–3-row windows are ~{self.f11[0]}–{self.f11[1]}% of these test sets, so the short bins drive the all-window number. DataReplay: pretrained wins only at n = 2 / 3, every bin ≤ {bd.f3(dr_max)}.</p></div>
</div>
<p class="fnote">Seed 0. pre = pretrained, RI = random-init; highlighted = pretrained above random-init in that bin. AUROC of each bin's attack windows vs that bin's benign windows (<code>auroc_by_length_bin</code>, recomputed from the score files). n = number of real messages (rows) in the window.</p>""",
                 f"Here I split the test windows by how many messages they contain and compute AUROC inside each bin, so length cannot help. For GridSybil, kNN-5 stays between {bd.f3(min(gk.values()))} and {bd.f3(max(gk.values()))} in every bin, and Mahalanobis beats the untrained network in every bin. At one message, random-init kNN is slightly better. For the DoS attacks, the trained encoder wins once a window has two or more messages, but loses in the single-message bin, and those very short windows are most of the DoS test set. That is why random-init looks as good or better overall. DataReplay is weak in every bin.")

    def reuse(self, prefixes, stage):
        for p in prefixes:
            bd.SLIDES.append(self.reused.restaged(p, stage))

    def takeaways(self):
        ce, t1 = self.clean, bd.T1
        gain_k = ce.auroc("GridSybil", "knn_k5") - ce.auroc("GridSybil", "knn_k5", True)
        gain_m = ce.auroc("GridSybil", "mahalanobis") - ce.auroc("GridSybil", "mahalanobis", True)
        assert gain_k > 0.04 and gain_m > 0.2
        assert bd.MBEST[("GridSybil", "T32")] == ["tn"]
        assert min(ce.auroc("GridSybil", s_) for s_ in ("knn_k5", "mahalanobis")) > max(
            bd.mean(k, "T32") for k in bd.LABEL_FREE if bd.mean(k, "T32") is not None)
        rf_g, rf_d = bd.rf_g, bd.rf_d
        for rf in (rf_g, rf_d):
            for s in ("mahalanobis", "knn_k5"):
                assert rf["mix10_encoder_benign_only_fit"][s] > rf["mix10_encoder_mixed_fit"][s]
        drops = [t1[a]["knn_k5"]["delta_mix10_minus_clean"] for a in ATT4]
        assert all(d < 0 for d in drops)
        fprs = [t1[a][s]["benign_fpr_at_p95_mix10"] for a in ATT4 for s in SCORE_LABEL]
        sh = bd.TR["GridSybil"]["train_attack_by_scenario"]
        f14 = 100 * sh["GridSybil_0709"] / bd.TR["GridSybil"]["train_attack"]
        oc32, oc5 = bd.mean("oneclass_convae_recon", "T32"), bd.mean("oneclass_convae_recon", "T5")
        assert oc5 > oc32
        assert ce.bins_won("GridSybil", "mahalanobis") == BINS and ce.bins_won("GridSybil", "knn_k5") == BINS[1:]
        assert min(bd.spl["DoSRandom"][s]["encoder_training_part"] for s in ("knn_k5", "mahalanobis")) < -0.3
        bd.slide("Wrap-up", f"""<h2>Takeaways and next steps (TimesNet only)</h2>
<div class="two">
<div><h3>What the data say (seed 0)</h3><ol class="take" style="font-size: 18.5px !important; padding-left: 24px">
<li>On GridSybil the pretrained kNN-5 / Mahalanobis lead the unsupervised models (no attack labels) at T32: {bd.f3(ce.auroc('GridSybil', 'knn_k5'))} / {bd.f3(ce.auroc('GridSybil', 'mahalanobis'))}, <b>+{gain_k:.3f} / +{gain_m:.3f}</b> over random-init; the Mahalanobis gain holds in every length bin, the kNN-5 gain at n ≥ 2 (at n = 1 random-init is slightly higher).</li>
<li>DataReplay / DoS: no evidence of a pretraining gain at the window level; length only ({bd.f3(ce.length_only('DataReplay'))} / {bd.f3(ce.length_only('DoSRandom'))}) and random-init match or beat it.</li>
<li>{bd.SHARE}% unlabelled contamination lowers kNN-5 on the contaminating attack ({bd.fs(max(drops))} to {bd.fs(min(drops))}); for GridSybil and DoSDisruptive mainly through the <b>fitted scorer</b>: a benign-only refit recovers kNN-5 to {bd.f3(rf_g['mix10_encoder_benign_only_fit']['knn_k5'])} / {bd.f3(rf_d['mix10_encoder_benign_only_fit']['knn_k5'])} (subsample re-check). For DoSRandom, encoder training adds a second drop.</li>
</ol></div>
<div><h3>Next</h3><ul class="cv">
<li>Seeds 1 and 2 of the clean run, with the random-init control, before any number is quoted.</li>
<li>A benign-only reference set for Mahalanobis / kNN <span class="tag">out of scope until you approve</span></li>
<li>Choose T for the next run (now T32; the one-class ConvAE rises {bd.f3(oc32)} → {bd.f3(oc5)} from T32 to T5).</li>
</ul>
<h3 class="mt" style="margin-top: 14px">Caveats</h3><ul class="cv">
<li><b>One seed</b>; differences of ~0.01 are not evidence.</li>
<li><b>F11</b>: ~{self.f11[0]}–{self.f11[1]}% of DataReplay / DoS test windows have 1–3 rows.</li>
<li><b>F14</b>: {f14:.1f}% of GridSybil contaminants are GridSybil_0709 (near-copies can straddle the split).</li>
<li><b>mix10 thresholds</b> come from the mixed val (benign test FPR {bd.rng(fprs)}, not 0.05).</li>
</ul></div>
</div>""",
                 f"Three things the data say. On GridSybil the pretrained TimesNet with kNN or Mahalanobis is the best unsupervised detector we have, and pretraining adds {gain_k:.3f} and {gain_m:.3f} over the untrained network. For Mahalanobis that gain holds in every length bin; for kNN-5 from two messages up, while with single messages the untrained network is slightly better. On the short-window attacks I cannot show any pretraining gain. Contamination hurts GridSybil and DoSDisruptive mainly through the reference set the scorer is fitted on: an independent re-check that refitted it on benign windows only, on a subsample, recovers most of the loss. For DoSRandom, encoder training itself adds a second drop. Next: seeds 1 and 2 of the clean run, with the random-init control, before I quote anything; a benign-only reference set for the scorers, which I will only do if you agree; and I would like your view on which window size to use for the next run.")

    # ------------------------------------------------------------ assembly
    def build(self):
        self.title()
        self.model()
        self.health()
        self.clean_table()
        self.length_bins()
        self.reuse(self.CONTAMINATION, "Contamination")
        self.reuse(self.COMPARISON, "Comparison")
        self.takeaways()
        for s in bd.SLIDES:
            assert s.count('<aside class="notes">') == 1, s[:120]
        return bd.SLIDES

    def html(self):
        slides = self.build()
        js = bd.JS.replace("new-results-deck-theme", "timesnet-deck-theme")
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TimesNet Results</title>
<style>{bd.CSS}
{bd.CSS_EXTRA}
{CSS_TN}</style>
</head>
<body>
{bd.DEFS}
<div id="ui">
  <button id="prev" aria-label="Previous slide">&larr;</button>
  <button id="next" aria-label="Next slide">&rarr;</button>
  <button id="notes" aria-label="Toggle speaker notes (N)" aria-pressed="false">Notes</button>
  <button id="theme" aria-label="Toggle light or dark theme">Dark</button>
</div>
<div id="viewport"><div id="stage">
{chr(10).join(slides)}

<div id="counter"></div>
<div id="progress"></div>
</div></div>
<script>{js}</script>
</body>
</html>
"""


def main():
    html = TimesNetDeck().html()
    OUT.write_text(html)
    print(OUT, len(bd.SLIDES), "slides", len(html), "bytes")


if __name__ == "__main__":
    main()
