"""Build baselinepaper/new-results-slides.html from the two verified value files in this folder.

Usage (any Python 3, no third-party packages), from anywhere:
    python3 baselinepaper/slides-src/new-results/build_deck.py [out.html]
Default output: baselinepaper/new-results-slides.html

Inputs (read only these two data files; their .md companions document sources and caveats):
  values_baselines.json  autoencoder baselines across window sizes (extract_baselines.py)
  values_mix10.json      mix10 contamination of the one-class TimesNet (mix10_recompute.py + mix10_assemble.py)
Every number on a slide is formatted from these files; the claims stated on the slides are asserted below so a
changed value file fails the build instead of producing a wrong sentence. deck_style.py holds CSS / JS only.
Side experiments, not thesis results (RULE 1).
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deck_style import CSS, DEFS, JS  # noqa: E402

B = json.loads((HERE / "values_baselines.json").read_text())
M = json.loads((HERE / "values_mix10.json").read_text())
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "new-results-slides.html"

TS = ["T64", "T48", "T32", "T20", "T10", "T5"]
TSM = ["T32", "T20", "T10", "T5"]
ATT3 = ["DataReplay", "DoSRandom", "DoSDisruptive"]
ATT4 = ["GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"]
STAGES = ["Overview", "Window size", "Other attacks", "Contamination", "Wrap-up"]
MINUS = "−"

MT = B["main_table_gridsybil"]
ROWS = {r["key"]: r for r in MT["rows"]}
LEN1 = MT["length_only"]["one_class_and_masked_ae_test"]
LEN2 = MT["length_only"]["unlabelled_test"]
LM = MT["length_matched_gridsybil"]
OA = B["other_attacks_all_folder"]
OAR = {r["key"]: r for r in OA["rows"]}
CELLS = B["cells"]
T1 = {d["contaminant"]: d for d in M["table1_contaminant_own_attack"]}
X = M["table2_cross_matrix"]
DEC = M["table3_decomposition"]
TR = M["table4_training"]


# The table summaries in values_baselines.json store mean / sd rounded to 4 dp; formatting those to 3 dp rounds twice
# (e.g. 0.99149 -> 0.9915 -> "0.992"). Recompute every mean / sd from the full-precision per-seed values in `cells`.
def _seed_vals(ck):
    return [p["value"] if isinstance(p, dict) else p for p in CELLS[ck]["per_seed"]]


def _refresh(c, ck):
    if c.get("mean") is None or ck not in CELLS:
        return
    v = _seed_vals(ck)
    assert len(v) == c["n"] and abs(sum(v) / len(v) - c["mean"]) < 6e-5, ck
    m_ = sum(v) / len(v)
    c["mean"] = m_
    if len(v) > 1:
        c["sd"] = (sum((x - m_) ** 2 for x in v) / (len(v) - 1)) ** 0.5


for _r in MT["rows"]:
    for _t, _c in _r["cells"].items():
        _refresh(_c, f"{_r['key']}|{_t}|GridSybil")
for _k, _row in LM.items():
    for _t, _c in _row.items():
        _refresh(_c, f"{_k}|{_t}|GridSybil")
for _r in OA["rows"]:
    for _a, _byT in _r["cells"].items():
        for _t, _c in _byT.items():
            _refresh(_c, f"{_r['key']}|{_t}|{_a}")


# ---------------------------------------------------------------- formatting
def f3(x):
    return f"{x:.3f}"


def fs(x):
    """Signed 3 dp with a real minus sign."""
    s = f"{x:+.3f}"
    return s.replace("-", MINUS)


def ms(c):
    return f"{c['mean']:.3f} ± {c['sd']:.3f}"


def n0(x):
    return f"{x:,}"


def cell(key, t, att="GridSybil"):
    return CELLS[f"{key}|{t}|{att}"]


def mean(key, t):
    return ROWS[key]["cells"][t]["mean"]


def rng(vals):
    return f"{min(vals):.3f}–{max(vals):.3f}"


def pretty(s):
    s = re.sub(r"\d\.\d{4,}", lambda m_: f"{float(m_.group()):.3f}", s)  # value files keep 6 dp; display 3 dp
    return s.replace("<=", "≤").replace(">=", "≥").replace("->", "→").replace("|delta|", "|Δ|")


def judged(d):
    return ", ".join(f"{v} × {k}" for k, v in d.items())


# ---------------------------------------------------------------- assertions behind the slide claims
LABEL_FREE = ["oneclass_convae_recon", "oneclass_convae_maha", "unlabelled_convae_recon", "unlabelled_convae_maha",
              "mae_tabmlp_masked_recon", "mae_tabresnet_masked_recon"]
assert B["_meta"]["disagreements"] == [], "baseline extraction reported disagreements"
oc = [mean("oneclass_convae_recon", t) for t in TS]
assert all(a < b for a, b in zip(oc, oc[1:])), "one-class recon must rise at every step T64 -> T5"
sup = [mean("supervised_convae_head", t) for t in TS]
assert max(sup) == mean("supervised_convae_head", "T32") and sup[2] > sup[3] > sup[4] > sup[5]
BEST = {}
for t in TS:
    vals = {k: ROWS[k]["cells"][t]["mean"] for k in LABEL_FREE if ROWS[k]["cells"][t]["mean"] is not None}
    BEST[t] = max(vals, key=vals.get)
    assert BEST[t] == "oneclass_convae_recon", t
    assert min(sup) > max(vals.values())
for t in TS:
    assert mean("mae_tabresnet_masked_recon", t) > mean("mae_tabmlp_masked_recon", t)
    assert mean("mae_tabresnet_masked_recon", t) < mean("oneclass_convae_recon", t)
assert mean("mae_tabmlp_masked_recon", "T64") < LEN1["T64"]
for k in LABEL_FREE:
    assert mean(k, "T5") > mean(k, "T64"), k
assert ROWS["unlabelled_convae_recon"]["cells"]["T64"]["mean"] < 0.5 and ROWS["unlabelled_convae_recon"]["cells"]["T48"]["mean"] < 0.5
for t in ["T64", "T48", "T32"]:
    assert mean("oneclass_convae_maha", t) <= 0.505 + 1e-9
# other attacks: length only beats every learned score on DataReplay / DoSDisruptive
for att in ["DataReplay", "DoSDisruptive"]:
    for t in TSM:
        for r in OA["rows"]:
            assert r["cells"][att][t]["mean"] < OA["length_only"][att][t], (att, t, r["key"])
# DoSRandom: report the max learned margin over length
dosr_margin = max(r["cells"]["DoSRandom"][t]["mean"] - OA["length_only"]["DoSRandom"][t] for r in OA["rows"] for t in TSM)
# small-window runs and judge verdicts
PRIMARY = ["oneclass_convae_recon", "unlabelled_convae_recon", "supervised_convae_head", "mae_tabmlp_masked_recon",
           "mae_tabresnet_masked_recon"]
small = {"runs": 0}
for k in PRIMARY:
    for t in ["T20", "T10", "T5"]:
        c = ROWS[k]["cells"][t]
        small["runs"] += c["n"]
        for v, n in c["judge"].items():
            small[v] = small.get(v, 0) + n
assert small["runs"] == 60 and small.get("PASS") == 56 and small.get("PASS-WITH-NOTES") == 4, small
assert ROWS["unlabelled_convae_recon"]["cells"]["T20"]["judge"] == {"PASS-WITH-NOTES": 4}
mae_small = sum(ROWS[k]["cells"][t]["n"] for k in PRIMARY[3:] for t in ["T20", "T10", "T5"])
# mix10
for a in ATT4:
    assert T1[a]["knn_k5"]["mix10_pretrained"] < T1[a]["knn_k5"]["clean_pretrained"], a
assert T1["DoSRandom"]["knn_k5"]["mix10_pretrained"] < 0.5 and T1["DoSRandom"]["mahalanobis"]["mix10_pretrained"] < 0.5
assert all(v < 0.5 for v in T1["DoSRandom"]["knn_k5"]["by_length_bin_mix10_pretrained"].values())
for a in ATT4[1:]:
    assert round(abs(X["delta_vs_clean_knn_k5"][a]["GridSybil"]), 3) <= 0.012
assert M["readings_spillover_max_abs_delta_gridsybil_contamination"] <= 0.03
dos_hits = M["learned_scores_at_or_above_length_only_off_gridsybil"]
dos_margin = max(h["auroc"] - h["length_only"] for h in dos_hits)
assert len(dos_hits) == 15 and dos_margin <= 0.028 + 1e-9 and all(h["test_attack"] != "DataReplay" for h in dos_hits)
for a in ATT4[1:]:
    assert T1["DataReplay"]["length_only"] > max(T1["DataReplay"][s][c] for s in ("knn_k5", "mahalanobis", "recon")
                                                for c in ("mix10_pretrained", "clean_pretrained", "mix10_random_init",
                                                          "clean_random_init"))
rf_g = DEC["refit"]["contaminant_GridSybil"]["test_GridSybil"]
rf_d = DEC["refit"]["contaminant_DoSDisruptive"]["test_DoSDisruptive"]
for rf in (rf_g, rf_d):
    for s in ("mahalanobis", "knn_k5"):
        assert rf["mix10_encoder_benign_only_fit"][s] > rf["mix10_encoder_mixed_fit"][s]
assert abs(rf_g["mix10_encoder_mixed_fit"]["knn_k5"] - T1["GridSybil"]["knn_k5"]["mix10_pretrained"]) < 0.05  # "differ slightly"
assert DEC["refit"]["contaminant_GridSybil"]["subsample"]["train"] % 1000 == 0
spl = DEC["random_init_split_no_refit"]
for a in ATT4:
    for s in ("knn_k5", "mahalanobis"):
        d = spl[a][s]
        assert abs(d["fit_set_part_random_init_clean_to_mix"] + d["encoder_training_part"] - d["total_drop_pretrained"]) < 3e-6
assert round(spl["DataReplay"]["knn_k5"]["total_drop_pretrained"], 3) == -0.315
for _s in ("knn_k5", "mahalanobis"):  # slide title: DoSRandom's drop is also in the encoder (indicative)
    assert spl["DoSRandom"][_s]["encoder_training_part"] < -0.3, _s
# TimesNet clean = same test windows as the one-class ConvAE / masked AE at T32
assert "all/T32_benign" in M["meta"]["experiment"] and cell("oneclass_convae_recon", "T32")["input"].startswith("all/T32_benign (")
assert cell("mae_tabresnet_masked_recon", "T32")["input"].startswith("all/T32_benign (")
assert "T32_benign_grid" in cell("supervised_convae_head", "T32")["input"]
assert all(TR[a]["epochs_run"] == 20 for a in ATT4 + ["clean"])

import re  # noqa: E402
N_BENIGN_TEST = re.search(r"\(([\d,]+) benign windows", M["meta"]["metric"]).group(1)
assert "200k" in DEC["method"] and "85/7.5/7.5" in " ".join(B["_meta"]["comparability"])
for r in MT["rows"]:
    for t in TS:
        assert r["cells"][t]["mean"] is None or r["cells"][t]["n"] == 4, (r["key"], t)
SHARE = int(round(100 * TR["GridSybil"]["attack_share_train"]))
assert all(int(round(100 * TR[a]["attack_share_train"])) == SHARE for a in ATT4)
for s_ in ("knn_k5", "mahalanobis"):
    drops = {a: T1[a][s_]["delta_mix10_minus_clean"] for a in ATT4}
    assert max(drops["DoSRandom"], drops["DoSDisruptive"]) < min(drops["GridSybil"], drops["DataReplay"]), s_
for rf in (rf_g, rf_d):
    for s_ in ("mahalanobis", "knn_k5"):
        assert rf["mix10_encoder_benign_only_fit"][s_] >= rf["clean_encoder_benign_only_fit"][s_] - 0.01
        assert rf["clean_encoder_mixed_fit"][s_] <= rf["mix10_encoder_mixed_fit"][s_] + 0.01

for a in ATT4:
    assert T1[a]["mahalanobis"]["delta_mix10_minus_clean"] < 0, a  # slide 12 title: kNN-5 and Mahalanobis drop
assert any(h["test_attack"] == "DoSDisruptive" for h in dos_hits)  # TimesNet DoS hits are not DoSRandom only
assert all(OA["length_only"]["DoSDisruptive"][t] > OAR[k]["cells"]["DoSDisruptive"][t]["mean"] for k in OAR for t in TSM)

# ---------------------------------------------------------------- slide scaffolding
SLIDES = []


def strip(stage):
    parts = [f'<span class="on">{s}</span>' if s == stage else f"<span>{s}</span>" for s in STAGES]
    return '<div class="strip" aria-label="sections">' + "<i>&rsaquo;</i>".join(parts) + "</div>"


def slide(stage, body, notes, cls=""):
    c = f"slide {cls}".strip()
    SLIDES.append(f'<section class="{c}" data-stage="{stage}">\n{strip(stage)}\n{body}\n'
                  f'<aside class="notes">{notes}</aside>\n</section>')


def txt(o, x, y, s, fs_=15, anchor="start", cls="", weight=""):
    c = f' class="{cls}"' if cls else ""
    wt = f' font-weight="{weight}"' if weight else ""
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{fs_}" text-anchor="{anchor}"{c}{wt}>{s}</text>')


def spread(items, gap):
    """items: list of [y, label, cls]; push labels apart so neighbours are >= gap px (keeps order)."""
    items.sort(key=lambda it: it[0])
    for k in range(1, len(items)):
        if items[k][0] - items[k - 1][0] < gap:
            items[k][0] = items[k - 1][0] + gap
    return items


CSS_EXTRA = """
:root { --res: #c0398a; --tn: #8a4bbf; --mix: #b5452f; --bad: 214, 60, 60; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --res: #f28cc4; --tn: #c99ae6; --mix: #ff8a73; --bad: 255, 110, 110; } }
:root[data-theme="dark"] { --res: #f28cc4; --tn: #c99ae6; --mix: #ff8a73; --bad: 255, 110, 110; }
svg .l-res { stroke: var(--res); } svg .c-res { fill: var(--res); } svg .l-mae { stroke: var(--mae); } svg .c-mae { fill: var(--mae); }
svg .l-tn { stroke: var(--tn); } svg .c-tn { fill: var(--tn); } svg .c-mix { fill: var(--mix); } svg .l-mix { stroke: var(--mix); }
svg .ln { fill: none; stroke-width: 2.6; } svg .ln.dsh { stroke-dasharray: 7 5; stroke-width: 2; }
svg .pt-oc { fill: var(--oc); } svg .pt-ul { fill: var(--ul); } svg .pt-sup { fill: var(--sup); } svg .pt-res { fill: var(--res); }
svg .pt-mae { fill: var(--mae); } svg .ptr { stroke: var(--bg); stroke-width: 1.3; }
svg .ptd { fill: var(--bg); stroke-width: 2; }
svg .tl-oc { fill: var(--oc); } svg .tl-ul { fill: var(--ul); } svg .tl-sup { fill: var(--sup); } svg .tl-res { fill: var(--res); }
svg .tl-mae { fill: var(--mae); } svg .tl-tn { fill: var(--tn); } svg .tl-len { fill: var(--text); }
svg .bnd { stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 3 4; }
.sw.res { background: var(--res); } .sw.mae { background: var(--mae); } .sw.tn { background: var(--tn); } .sw.mix { background: var(--mix); }
.sw.len { background: none; border-top: 2.5px dashed var(--text); height: 0; border-radius: 0; width: 18px; vertical-align: 4px; }
table.big6 { font-size: 16px; } table.big6 th { font-size: 14.5px; } table.big6 td, table.big6 th { padding: 7px 7px; white-space: nowrap; }
table.big6 td:first-child { font-weight: 600; }
table.big6 td.bd, table.big6 th.bd { border-left: 2px dashed var(--muted); }
table.big6 tr.refrow td { background: var(--surface); color: var(--muted); }
table.big6 tr.suprow td { border-bottom: 2px solid var(--border); }
table.big6 td.best { background: var(--hl-bg); color: var(--hl-text); font-weight: 700; }
td.miss { color: var(--muted); text-align: center !important; }
table.cmp td { padding: 4px 8px !important; font-size: 15.5px; } table.cmp td.att { vertical-align: middle; font-weight: 700 !important; color: var(--accent); background: none !important; } table.cmp tr.sep td { border-top: 2px solid var(--border); } table.cmp td:first-child { font-weight: 400; }
table.cmp tr.refrow td:first-child { font-weight: 600; } table.cmp tr.grp td { padding-top: 6px !important; font-size: 12.5px; }
table.inp2 code { font-size: 14.5px; } table.inp2 td, table.inp2 th { padding: 5px 6px; }
sup.fn { font-size: 11px; color: var(--muted); margin-left: 2px; }
table.t16 { font-size: 16px; } table.t16 th { font-size: 14px; } table.t16 td, table.t16 th { padding: 5px 8px; white-space: nowrap; }
table.t16 td:first-child { font-weight: 600; }
table.t16 tr.grp td { font-size: 13px; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase; color: var(--accent);
  padding-top: 8px; border-bottom: 2px solid var(--border); background: none; }
table.t16 tr.refrow td { background: var(--surface); color: var(--muted); }
table.t16 td.win { font-weight: 700; }
table.t16 td.bd, table.t16 th.bd { border-left: 2px solid var(--border); }
table.t18 { font-size: 18px; } table.t18 th { font-size: 15px; } table.t18 td, table.t18 th { padding: 7px 9px; white-space: nowrap; }
table.t18 td:first-child { font-weight: 600; }
table.t18 tr.refrow td { background: var(--surface); color: var(--muted); }
table.hm { font-size: 17px; } table.hm th { font-size: 14.5px; } table.hm td, table.hm th { padding: 6px 7px; white-space: nowrap; text-align: center; }
table.hm td:first-child, table.hm th:first-child { text-align: left; font-weight: 600; }
table.hm td small { color: var(--muted); font-size: 13px; display: block; line-height: 1.1; }
table.hm td.dg { outline: 2px solid var(--text); outline-offset: -2px; }
table.hm tr.refrow td { background: var(--surface); color: var(--muted); }
table.rs td:first-child { font-weight: 400; } table.rs td[rowspan] { font-weight: 400; }
.fnote { font-size: 13.5px; color: var(--muted); line-height: 1.35; margin: 6px 0 0; }
.cap3 { font-size: 17px; color: var(--muted); line-height: 1.4; margin: 8px 0 0; }
.cap3 b { color: var(--text); }
.pill { display: inline-block; font-size: 12px; font-weight: 700; letter-spacing: 0.6px; text-transform: uppercase;
  border: 1px solid var(--border); border-radius: 999px; padding: 0 7px; color: var(--muted); vertical-align: 2px; }
.pill.ours { border-color: var(--val); color: var(--warm-text); }
.tiles4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
.tiles4 .tile .num { font-size: 50px; margin: 2px 0 6px; }
.tiles4 .tile .txt { font-size: 17.5px; }
.tiles4 .tile h3 { font-size: 20px; }
ul.cv { font-size: 17.5px; line-height: 1.38; padding-left: 22px; margin: 0; } ul.cv li { margin-bottom: 7px; }
ul.cv b { color: var(--text); }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; }
.sub2.sm2 { margin-top: 14px; } .sub2.sm2 h3 { font-size: 18px; } .sub2.sm2 p { font-size: 17px; line-height: 1.35; }
dl.gloss { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px 18px; margin: 14px 0 0; padding-top: 10px;
  border-top: 1px solid var(--border); font-size: 13.5px; line-height: 1.3; }
dl.gloss dt { font-weight: 700; color: var(--text); } dl.gloss dd { margin: 0; color: var(--muted); }
svg .bar-ri { fill: var(--bar-u); }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) svg .bar-ri { fill: #8a909a; } }
:root[data-theme="dark"] svg .bar-ri { fill: #8a909a; }
svg .chance2 { stroke: var(--muted); stroke-width: 1.2; stroke-dasharray: 2 3; }
svg .lenbar { fill: none; stroke: var(--text); stroke-width: 2; stroke-dasharray: 5 3; }
.two h3 { font-size: 19px; margin: 0 0 6px; color: var(--accent); }
"""

# ================================================================ 1 title
SLIDES.append(f"""<section class="slide title-slide" data-stage="">
{strip("")}
<div class="kicker">Baselines · window size · contamination</div>
<h1>New baseline results: window size + contamination</h1>
<p class="sub">Autoencoder baselines from T = 64 down to T = 5 (4 seeds per cell), and what {SHARE}% unlabelled attack traffic does to the one-class TimesNet (1 seed)</p>
<p class="author">Bibek Gupta<br><span>Department of Computer Science, Florida Polytechnic University</span></p>
<p class="foot">2 December 2026 · side experiments, not thesis results · test window AUROC throughout · press N for speaker notes</p>
<aside class="notes">Two new pieces since our last meeting. First, I pushed the autoencoder baselines down to very short windows, 20, 10 and 5 messages, with four seeds each, and added the missing supervised cell at T = 64. Second, I tested what happens to the one-class TimesNet when {SHARE}% of its training data is attack traffic it cannot see. All numbers are test window AUROC. None of this is a thesis result yet; these are side experiments.</aside>
</section>""")

# ================================================================ 2 what's new
sup64 = ROWS["supervised_convae_head"]["cells"]["T64"]
slide("Overview", f"""<h2>What is new since the last meeting</h2>
<div class="tiles4">
  <div class="card tile"><span class="lab">Small windows</span><div class="num k">{small['runs']}</div><h3>runs at T = 20 / 10 / 5</h3><p class="txt">5 models × 3 window sizes × 4 seeds. Independent judge: <b>{small['PASS']} PASS</b>, {small['PASS-WITH-NOTES']} PASS-WITH-NOTES (unlabelled ConvAE T20; its Mahalanobis is {f3(mean('unlabelled_convae_maha', 'T20'))}, below chance).</p></div>
  <div class="card tile"><span class="lab">Missing cell filled</span><div class="num k">{sup64['n']}</div><h3>seeds, supervised ConvAE T64</h3><p class="txt">GridSybil AUROC {ms(sup64)}. Recomputed from score files; no judge folder.</p></div>
  <div class="card tile"><span class="lab">Masked AE</span><div class="num k">{mae_small}</div><h3>runs at T = 20 / 10 / 5</h3><p class="txt">TabMlp and TabResnet, part of the {small['runs']}. The masked AE grid now covers T64 to T5.</p></div>
  <div class="card tile"><span class="lab warm">Contamination</span><div class="num w">4</div><h3>mix10 TimesNet runs</h3><p class="txt">One-class TimesNet with {SHARE}% of one attack in train + val, {TR['GridSybil']['epochs_run']} epochs each, <b>seed 0 only</b>, plus random-init controls.</p></div>
</div>
<div class="sub2 sm2">
  <div><h3>Metric</h3><p>Test window AUROC: attack windows vs benign test windows. Baselines: mean ± sd over seeds 0–3.</p></div>
  <div><h3>Checks</h3><p>Recomputed from run files ({len(B['_meta']['disagreements'])} disagreements with stored metrics), then re-checked by two independent recomputes (the “judge”).</p></div>
  <div><h3>Status</h3><p>Side experiments (<code>task/*</code>, mix10). Not thesis results.</p></div>
</div>
<dl class="gloss">
  <div><dt>AUROC</dt><dd>P(attack window scores above a benign one); 0.5 = chance, 1 = perfect</dd></div>
  <div><dt>Length only</dt><dd>reference score −(messages in the window), no model</dd></div>
  <div><dt>Length-matched</dt><dd>AUROC within each window length, averaged: removes the length effect</dd></div>
  <div><dt>Mahalanobis on z</dt><dd>distance of the latent code z from the train codes' mean / covariance</dd></div>
  <div><dt>kNN-5</dt><dd>1 − mean cosine similarity of z to its 5 nearest benign-train windows</dd></div>
  <div><dt>Random-init</dt><dd>control: same TimesNet and scorer, untrained weights</dd></div>
  <div><dt>mix10</dt><dd>one-class TimesNet trained with {SHARE}% unlabelled windows of one attack</dd></div>
  <div><dt>T</dt><dd>window size in messages (T64 … T5)</dd></div>
</dl>
""",
      "Four things are new. Sixty new runs at very short windows, all checked by an independent judge; four got notes, all the unlabelled model at T = 20, whose Mahalanobis score is below chance. The supervised ConvAE now has its T = 64 cell. The masked autoencoder is now also run at the short windows. And the contamination experiment: four TimesNet runs, one per attack, one seed each.")

# ================================================================ 3 setup
FAM = [("One-class ConvAE", "oneclass_convae_recon", "benign windows only", "no (labels select benign data)", "reconstruction error; Mahalanobis on z"),
       ("Unlabelled ConvAE", "unlabelled_convae_recon", "benign + GridSybil pooled", "no", "reconstruction error; Mahalanobis on z"),
       ("Supervised ConvAE", "supervised_convae_head", "benign + GridSybil", "yes (BCE head)", "classifier head probability"),
       ("Masked AE TabMlp", "mae_tabmlp_masked_recon", "benign windows only", "no (labels select benign data)", "masked-cell reconstruction"),
       ("Masked AE TabResnet", "mae_tabresnet_masked_recon", "benign windows only", "no (labels select benign data)", "masked-cell reconstruction")]


def inp(key, t):
    s = cell(key, t)["input"]
    return s.split(" (")[0]


rows = ""
for name, key, data, lab, score in FAM:
    ps = [ROWS[key]["cells"][t]["params"] for t in TS]
    rows += f"<tr><td>{name}</td><td>{data}</td><td>{lab}</td><td>{score}</td><td class='n'>{n0(min(ps))}–{n0(max(ps))}</td></tr>"
irows = ""
for name, key, *_ in FAM:
    irows += f"<tr><td>{name}</td>" + "".join(
        f"<td{' class=\"bd\"' if t == 'T32' else ''}><code>{inp(key, t).replace('benign_gridsybil/', 'bg/').replace('all/', 'all/')}</code></td>" for t in TS) + "</tr>"
cmp_ = B["_meta"]["comparability"]
slide("Overview", f"""<h2>Five baselines, six window sizes, two kinds of input</h2>
<table class="t16"><tr><th>Model</th><th>Trained on</th><th>Labels in training</th><th>Score</th><th class="n">Params (T64…T5)</th></tr>{rows}</table>
<table class="t16 inp2" style="margin-top: 12px"><tr><th>Input per T</th>{''.join(f'<th{chr(32) + "class=bd" if t == "T32" else ""}>{t}</th>' for t in TS)}</tr>{irows}</table>
<p class="fnote"><code>bg/</code> = <code>benign_gridsybil/</code> (GridSybil folders only). Vertical line: the input changes between T48 and T32. {cmp_[0].split('. ')[1] if '. ' in cmp_[0] else ''} {cmp_[1]}</p>
<p class="foot">All five are <code>task/*</code> side experiments, not the thesis TimesNet. Comparability notes: <code>values_baselines.json</code> <code>_meta.comparability</code>.</p>""",
      "Five baselines. Three share the same small convolutional autoencoder and differ only in the training data: benign only, benign plus GridSybil without labels, and benign plus GridSybil with labels. The two masked autoencoders are benign only. The important caveat is the input: T = 64 and 48 use only the GridSybil folders, while T = 32 and below use all eight folders with a different vehicle split. So the step from 48 to 32 changes more than the window size. The unlabelled and supervised models also have their own 85 / 7.5 / 7.5 split below T = 48.")

# ================================================================ 4 main table
FN = {}


def fn(reason):
    if reason not in FN:
        FN[reason] = "abcdefghij"[len(FN)]
    return FN[reason]


body = ""
order = ["supervised_convae_head", "supervised_convae_recon", "oneclass_convae_recon", "oneclass_convae_maha", "unlabelled_convae_recon",
         "unlabelled_convae_maha", "mae_tabmlp_masked_recon", "mae_tabresnet_masked_recon"]
for k in order:
    r = ROWS[k]
    cls = ' class="suprow"' if k == "supervised_convae_recon" else ""
    body += f"<tr{cls}><td>{r['label'].replace(' — ', ' · ').replace('masked reconstruction', 'masked recon').replace('classifier head', 'head')}</td>"
    for t in TS:
        c = r["cells"][t]
        bd = " bd" if t == "T32" else ""
        if c["mean"] is None:
            body += f'<td class="miss{bd}">—<sup class="fn">{fn(c["missing_reason"])}</sup></td>'
        else:
            best = " best" if BEST[t] == k else ""
            body += f'<td class="n{bd}{best}">{ms(c)}</td>'
    body += "</tr>"
sup_note = MT["length_only"]["note"].split("length-only:")[1].strip() if "length-only:" in MT["length_only"]["note"] else ""
for lab, L in (("Length only · one-class / masked AE test", LEN1), ("Length only · unlabelled / supervised test", LEN2)):
    body += f'<tr class="refrow"><td>{lab}</td>' + "".join(
        f'<td class="n{" bd" if t == "T32" else ""}">{f3(L[t])}</td>' for t in TS) + "</tr>"
fnotes = " · ".join(f"<b>{v}</b> {k.rstrip('.')}" for k, v in FN.items())
slide("Window size", f"""<h2>GridSybil: one-class ConvAE is the best unsupervised baseline at every T</h2>
<table class="big6"><tr><th>Model · score <span style="font-weight:400">(AUROC, mean ± sd, 4 seeds)</span></th>{''.join(f'<th class="n{" bd" if t == "T32" else ""}">{t}</th>' for t in TS)}</tr>{body}</table>
<p class="fnote">Highlighted = best unsupervised score in the column. Unsupervised = no attack labels in training (one-class models use labels only to pick the benign training windows; unlabelled pools everything). Supervised trains on labels. Dashed line = input changes (GridSybil folders → all 8 folders). Length only = score −n_messages (fixed rule). {fnotes}. Supervised T48 length only = 0.530 (same test windows as unlabelled T48; judge <code>verdict.md</code>).</p>
<p class="foot">Sources per cell: <code>values_baselines.json</code> <code>cells</code> (score files recomputed where they exist; else judge re-score or notebook printout).</p>""",
      f"This is the main table. Supervised, with labels, stays at {rng(sup)} at every window size. Among the unsupervised scores, the one-class ConvAE reconstruction wins in every column and rises from {f3(oc[0])} at T = 64 to {f3(oc[-1])} at T = 5. Mahalanobis on the latent code is weak, near or below chance at the long windows. The grey rows are the length-only baseline: just counting messages gives {rng(list(LEN1.values()))} on GridSybil, so the GridSybil scores are not mainly a length effect. Unlabelled T48 has no Mahalanobis because that package does not compute it.")

# ================================================================ 5 line chart
W_, H_ = 1160, 452
x0, x1, y0, y1 = 70, 930, 24, 392
lo, hi = 0.30, 1.00
XP = {t: x0 + i * (x1 - x0) / (len(TS) - 1) for i, t in enumerate(TS)}


def Y(v):
    return y1 - (v - lo) / (hi - lo) * (y1 - y0)


o = [f'<svg width="100%" viewBox="0 0 {W_} {H_}" role="img" aria-label="GridSybil AUROC versus window size for each baseline">']
for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" class="gl"/>')
    txt(o, x0 - 10, Y(v) + 5, f"{v:.1f}", 14, "end", "mut")
o.append(f'<line x1="{x0}" y1="{Y(0.5):.1f}" x2="{x1}" y2="{Y(0.5):.1f}" class="chance"/>')
txt(o, x1 - 4, Y(0.5) + 17, "chance", 13, "end", "mut")
xb = (XP["T48"] + XP["T32"]) / 2
o.append(f'<line x1="{xb:.1f}" y1="{y0}" x2="{xb:.1f}" y2="{y1}" class="bnd"/>')
txt(o, xb - 8, y0 + 14, "GridSybil folders", 13, "end", "mut")
txt(o, xb + 8, y0 + 14, "all 8 folders", 13, "start", "mut")
for t in TS:
    txt(o, XP[t], y1 + 24, t.replace("T", "T = "), 15, "middle")
txt(o, (x0 + x1) / 2, y1 + 50, "window size (messages per window)", 14, "middle", "mut")
SER = [("supervised_convae_head", "sup", False, "Supervised ConvAE"),
       ("oneclass_convae_recon", "oc", False, "One-class recon"),
       ("mae_tabresnet_masked_recon", "res", False, "Masked AE TabResnet"),
       ("mae_tabmlp_masked_recon", "mae", False, "Masked AE TabMlp"),
       ("unlabelled_convae_recon", "ul", False, "Unlabelled recon"),
       ("oneclass_convae_maha", "oc", True, "One-class Mahalanobis"),
       ("unlabelled_convae_maha", "ul", True, "Unlabelled Mahalanobis")]
labels = []
for key, c, dash, lab in SER:
    pts = [(XP[t], Y(ROWS[key]["cells"][t]["mean"])) for t in TS if ROWS[key]["cells"][t]["mean"] is not None]
    segs, cur = [], []
    for t in TS:
        m_ = ROWS[key]["cells"][t]["mean"]
        if m_ is None:
            if cur:
                segs.append(cur)
            cur = []
        else:
            cur.append((XP[t], Y(m_)))
    if cur:
        segs.append(cur)
    for sgm in segs:
        o.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in sgm)}" class="ln l-{c}{" dsh" if dash else ""}"/>')
    for a, b in pts:
        if dash:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" class="ptd l-{c}"/>')
        else:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="5" class="pt-{c} ptr"/>')
    labels.append([pts[-1][1], f"{lab} {f3(ROWS[key]['cells']['T5']['mean'])}", f"tl-{c}"])
lp = [(XP[t], Y(LEN1[t])) for t in TS]
o.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in lp)}" class="len" fill="none"/>')
for a, b in lp:
    o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" class="lenmk"/>')
labels.append([lp[-1][1], f"Length only {f3(LEN1['T5'])}", "tl-len"])
for yy, s, c in spread(labels, 19):
    txt(o, x1 + 18, yy + 5, s, 14.5, cls=c, weight="650")
# unlabelled Maha gap marker
gx = XP["T48"]
txt(o, gx, Y(0.36) + 4, "no Maha", 12, "middle", "mut")
o.append("</svg>")
slide("Window size", f"""<h2>Every unsupervised score is higher at T5 than at T64 <span style="font-size:0.6em;font-weight:400">(input changes at T32)</span></h2>
{''.join(o)}
<p class="fnote">Mean over 4 seeds (sd ≤ {max(ROWS[k]['cells'][t]['sd'] for k, *_ in SER for t in TS if ROWS[k]['cells'][t]['sd'] is not None):.3f}; per-cell sd in the table on the previous slide). Solid = reconstruction / head, dashed = Mahalanobis on z, dashed line with open dots = length only (one-class / masked AE test). Unlabelled ConvAE T48 has no Mahalanobis score.</p>""",
      "The same table as a picture. Read it left to right: windows get shorter. Almost every unsupervised line goes up, the one-class ConvAE most clearly. The supervised line is flat and slowly comes down. The masked autoencoders peak at T = 20 or 10. Mind the dashed vertical line: the input changes there, so part of the jump between T = 48 and T = 32 is the data, not the window size.")

# ================================================================ 6 one-class
r_ = ""
for t in TS:
    c, cm = ROWS["oneclass_convae_recon"]["cells"][t], ROWS["oneclass_convae_maha"]["cells"][t]
    lmc = LM["oneclass_convae_recon_length_matched"][t]
    lmt = ms(lmc) if lmc["mean"] is not None else "—"
    seeds = " · ".join(f3(v["value"] if isinstance(v, dict) else v) for v in cell("oneclass_convae_recon", t)["per_seed"])
    prec = "score files" if c["recomputed"] else "judge / notebook"
    r_ += (f"<tr><td>{t}</td><td class='n'><b>{ms(c)}</b></td><td class='n'>{seeds}</td><td class='n'>{lmt}</td>"
           f"<td class='n'>{ms(cm)}</td><td class='n'>{f3(LEN1[t])}</td><td class='n'>{n0(c['params'])}</td><td>{prec}</td></tr>")
gain = oc[-1] - oc[0]
slide("Window size", f"""<h2>One-class ConvAE: reconstruction AUROC rises from T64 to T5</h2>
<table class="t18"><tr><th>T</th><th class="n">Recon AUROC</th><th class="n">Seeds 0–3</th><th class="n">Length-matched</th><th class="n">Mahalanobis</th><th class="n">Length only</th><th class="n">Params</th><th>Values from</th></tr>{r_}</table>
<div class="two" style="margin-top: 14px">
<div><h3>Reading</h3><p class="cap3">{f3(oc[0])} → {f3(oc[-1])} (+{gain:.3f}). Seed spread is small (sd ≤ {max(ROWS['oneclass_convae_recon']['cells'][t]['sd'] for t in TS):.3f}). At T64 / T48, where score files exist, matching window length barely changes it ({f3(LM['oneclass_convae_recon_length_matched']['T64']['mean'])} / {f3(LM['oneclass_convae_recon_length_matched']['T48']['mean'])}).</p></div>
<div><h3>Caveat</h3><p class="cap3">T32–T5 have no per-window score files, so <b>no length-matched value</b> there. T32 seed 0 is a notebook printout (3 dp). The T48 → T32 step also changes the input; the T20 → T10 step (+{oc[4] - oc[3]:.3f}) is inside the T20 seed spread.</p></div>
</div>""",
      "The one-class autoencoder is the clearest pattern: the mean rises as the window shrinks. Two steps need care: T48 to T32 also changes the input, and T20 to T10 is within the seed spread. Where we can control for window length, at 64 and 48, the number does not change, so it is not just counting messages. Below T = 32 I cannot check that yet, because those packages did not save per-window scores.")

# ================================================================ 7 supervised
r_ = ""
for t in TS:
    c = ROWS["supervised_convae_head"]["cells"][t]
    seeds = " · ".join(f"{(v['value'] if isinstance(v, dict) else v):.4f}" for v in cell("supervised_convae_head", t)["per_seed"])
    r_ += (f"<tr><td>{t}</td><td class='n'><b>{ms(c)}</b></td><td class='n'>{seeds}</td><td class='n'>{ms(ROWS['supervised_convae_recon']['cells'][t])}</td><td><code>{inp('supervised_convae_head', t)}</code></td>"
           f"<td class='n'>{n0(c['params'])}</td><td>{judged(c['judge'])}</td></tr>")
st48 = [n for n in cell("supervised_convae_head", "T48")["notes"] if n.startswith("threshold")]
slide("Window size", f"""<h2>Supervised ConvAE: flat to T32, then a slow drop to T5</h2>
<table class="t18" style="font-size: 15px"><tr><th>T</th><th class="n">Head AUROC</th><th class="n">Head, seeds 0–3</th><th class="n">Recon AUROC</th><th>Input</th><th class="n">Params</th><th>Judge</th></tr>{r_}</table>
<div class="two" style="margin-top: 14px">
<div><h3>Reading</h3><p class="cap3">{f3(sup[0])} / {f3(sup[1])} / {f3(sup[2])} at T64–T32, then {f3(sup[3])} / {f3(sup[4])} / {f3(sup[5])}. With labels the model still leads every unsupervised baseline score by ≥ {round(min(sup), 3) - round(max(oc), 3):.3f} (lowest supervised {f3(min(sup))} vs best one-class {f3(max(oc))}; different test splits). Its own reconstruction error is weak ({rng([mean('supervised_convae_recon', t) for t in TS])}): the head, not the decoder, detects.</p></div>
<div><h3>Caveat</h3><p class="cap3">Labels in training: an upper reference, not a competitor. T48 uses <code>T48_tvt</code>; {st48[0] if st48 else ''}</p></div>
</div>""",
      f"With labels, the same small autoencoder plus a classifier head is at {rng(sup[:3])} down to T = 32 and falls to {f3(sup[-1])} by T = 5. Short windows carry less information for a classifier, while they help the one-class model. The supervised model is a reference point for what labels buy, not a fair competitor to the unsupervised ones.")

# ================================================================ 8 masked AE
r_ = ""
for t in TS:
    a, al = ROWS["mae_tabmlp_masked_recon"]["cells"][t], LM["mae_tabmlp_masked_recon_length_matched"][t]
    b, bl = ROWS["mae_tabresnet_masked_recon"]["cells"][t], LM["mae_tabresnet_masked_recon_length_matched"][t]
    r_ += (f"<tr><td>{t}</td><td class='n'>{ms(a)}</td><td class='n'>{ms(al)}</td><td class='n bd'><b>{ms(b)}</b></td><td class='n'>{ms(bl)}</td>"
           f"<td class='n bd'>{f3(LEN1[t])}</td><td class='n'>{f3(oc[TS.index(t)])}</td></tr>")
pk_m = max(TS, key=lambda t: mean("mae_tabmlp_masked_recon", t))
pk_r = max(TS, key=lambda t: mean("mae_tabresnet_masked_recon", t))
slide("Window size", f"""<h2>Masked AE: TabResnet &gt; TabMlp at every T; both below the one-class ConvAE</h2>
<table class="t16" style="font-size: 18px"><tr><th>T</th><th class="n">TabMlp masked recon</th><th class="n">TabMlp length-matched</th><th class="n bd">TabResnet masked recon</th><th class="n">TabResnet length-matched</th><th class="n bd">Length only</th><th class="n">One-class ConvAE (ref)</th></tr>{r_}</table>
<div class="two" style="margin-top: 16px">
<div><h3>Reading</h3><p class="cap3">Peak near T20 / T10, not at the smallest T: TabMlp {f3(mean('mae_tabmlp_masked_recon', 'T20'))} / {f3(mean('mae_tabmlp_masked_recon', 'T10'))} (a tie), TabResnet {f3(mean('mae_tabresnet_masked_recon', 'T20'))} / {f3(mean('mae_tabresnet_masked_recon', 'T10'))}. Length matching lowers both by {rng([mean(k, t) - LM[k + '_length_matched'][t]['mean'] for k in ('mae_tabmlp_masked_recon', 'mae_tabresnet_masked_recon') for t in TS])}: a small part of the score is window length.</p></div>
<div><h3>Caveat</h3><p class="cap3">TabMlp at T64 ({f3(mean('mae_tabmlp_masked_recon', 'T64'))}) does not beat length only ({f3(LEN1['T64'])}). Same windows as the one-class ConvAE at each T. T64–T32 runs were reviewer-recomputed, T20–T5 checked by the independent judge.</p></div>
</div>""",
      "The masked autoencoders are a negative result so far. The residual encoder is better than the plain MLP at every window size, but both stay under the one-class ConvAE on exactly the same windows. Both peak around T = 20 or 10. Length-matched AUROC is one to three points lower, so a little of their score is just window length.")

# ================================================================ 9 unlabelled + Mahalanobis
r_ = ""
for t in TS:
    u, ul_, um = ROWS["unlabelled_convae_recon"]["cells"][t], LM["unlabelled_convae_recon_length_matched"][t], ROWS["unlabelled_convae_maha"]["cells"][t]
    om = ROWS["oneclass_convae_maha"]["cells"][t]
    r_ += (f"<tr><td>{t}</td><td class='n'><b>{ms(u)}</b></td><td class='n'>{ms(ul_) if ul_['mean'] is not None else '—'}</td>"
           f"<td class='n'>{ms(um) if um['mean'] is not None else '—'}</td><td class='n bd'>{ms(om)}</td><td class='n'>{f3(LEN2[t])}</td><td class='n'>{f3(oc[TS.index(t)])}</td></tr>")
rd3 = B["readings"][2]
slide("Window size", f"""<h2>Unlabelled ConvAE and Mahalanobis on z: weak, near chance on long windows</h2>
<table class="t16" style="font-size: 18px"><tr><th>T</th><th class="n">Unlabelled recon</th><th class="n">Unlabelled length-matched</th><th class="n">Unlabelled Mahalanobis</th><th class="n bd">One-class Mahalanobis</th><th class="n">Length only</th><th class="n">One-class recon (ref)</th></tr>{r_}</table>
<div class="two" style="margin-top: 16px">
<div><h3>Unlabelled</h3><p class="cap3">{pretty(rd3)}</p></div>
<div><h3>Mahalanobis on z</h3><p class="cap3">{pretty(B['readings'][4])}</p></div>
</div>
<p class="fnote">Unlabelled T48 (<code>task/autoencoder</code>) computes reconstruction only and saves no per-window scores: no Mahalanobis, no length-matched value.</p>""",
      f"Without labels and with attack traffic mixed into training, the autoencoder learns to reconstruct GridSybil too. On the GridSybil-folder inputs, where most windows are GridSybil, it is below chance ({f3(mean('unlabelled_convae_recon', 'T64'))} / {f3(mean('unlabelled_convae_recon', 'T48'))}). On the all-folder inputs it reaches {rng([mean('unlabelled_convae_recon', t) for t in TSM])}. Mahalanobis on the latent code is weak in both regimes; it is highest for the one-class model at the two shortest windows.")

# ================================================================ 10 other attacks
OAROWS = [("oneclass_convae_recon", None, "One-class ConvAE · recon"),
          ("oneclass_convae_maha", None, "One-class ConvAE · Mahalanobis"),
          ("mae_tabmlp_masked_recon", "mae_tabmlp_masked_recon_length_matched", "Masked AE TabMlp · masked recon"),
          ("mae_tabresnet_masked_recon", "mae_tabresnet_masked_recon_length_matched", "Masked AE TabResnet · masked recon")]
r_ = ""
for att in ATT3:
    for i, (k, klm, lab) in enumerate(OAROWS):
        cells = ""
        for t in TSM:
            v = OAR[k]["cells"][att][t]["mean"]
            s_ = f3(v)
            if klm:
                s_ += f" <span style='color:var(--muted)'>({f3(OAR[klm]['cells'][att][t]['mean'])})</span>"
            w = " win" if v > OA["length_only"][att][t] else ""
            cells += f"<td class='n{w}'>{s_}</td>"
        first = f'<td rowspan="5" class="att">{att}</td>' if i == 0 else ""
        r_ += f"<tr{' class=\"sep\"' if i == 0 else ''}>{first}<td>{lab}</td>{cells}</tr>"
    r_ += f'<tr class="refrow"><td>Length only</td>' + "".join(f"<td class='n'><b>{f3(OA['length_only'][att][t])}</b></td>" for t in TSM) + "</tr>"
slide("Other attacks", f"""<h2>Other attacks: length alone wins, except a small margin on DoSRandom</h2>
<table class="t16 cmp"><tr><th>Attack</th><th>Score (mean, 4 seeds; masked AE: pooled (length-matched))</th>{''.join(f'<th class="n">{t}</th>' for t in TSM)}</tr>{r_}</table>
<p class="fnote">All-folder inputs (T32–T5), benign test windows of the one-class / masked AE input. <b>Bold</b> learned value = above length only (DoSRandom only; max margin {dosr_margin:.3f}). One-class ConvAE T32–T5: no per-window score files, so no length-matched value. sd per cell in <code>values_baselines.md</code>.</p>""",
      f"The other three attacks rotate pseudonyms every one or two messages, so their windows are tiny. Counting messages alone gives {rng([OA['length_only'][a][t] for a in ATT3 for t in TSM])}. On DataReplay and DoSDisruptive no learned score beats that, at any window size. Once we match lengths, the masked autoencoder's DataReplay score is {rng([OAR[k]['cells']['DataReplay'][t]['mean'] for k in ('mae_tabmlp_masked_recon_length_matched', 'mae_tabresnet_masked_recon_length_matched') for t in TSM])}, so it does not detect DataReplay. DoSRandom is the one exception, by at most {dosr_margin:.3f}.")

# ================================================================ 11 mix10 setup
r_ = ""
cols = ATT4 + ["clean"]
spec = [("Train windows benign / attack", lambda d: f"{n0(d['train_benign'])} / {n0(d['train_attack'])}"),
        ("Val windows benign / attack", lambda d: f"{n0(d['val_benign'])} / {n0(d['val_attack'])}"),
        ("Attack vehicles in train", lambda d: n0(d["train_attack_vehicles"]) if "train_attack_vehicles" in d else "—"),
        ("Epochs (best epoch)", lambda d: f"{d['epochs_run']} ({d['best_epoch']})"),
        ("Updates", lambda d: n0(d["real_updates"])),
        ("Wall hours (T4)", lambda d: f"{d['wall_hours']:.2f}"),
        ("Val recon / interpolation", lambda d: f"{d['val_recon_at_best']:.3f} / {d['val_recon_interp_baseline_at_best']:.3f}"),
        ("z effective rank · length R² (last epoch)", lambda d: f"{d['last_epoch']['z_effective_rank']:.1f} · {d['last_epoch']['length_probe_r2']:.3f}"),
        ("P1 AUROC, injected (last epoch)", lambda d: f"{d['last_epoch']['auroc_p1']:.4f}")]
for lab, f in spec:
    r_ += f"<tr><td>{lab}</td>" + "".join(f"<td class='n'>{f(TR[a])}</td>" for a in cols) + "</tr>"
sh = TR["GridSybil"]["train_attack_by_scenario"]
slide("Contamination", f"""<h2>mix10: the one-class TimesNet trained with {SHARE}% unlabelled attack windows</h2>
<p class="lead" style="font-size: 19px; margin-bottom: 8px">Same config as the clean run (<code>model-t32b-seed0</code>, all/T32_benign). Train + val get {int(round(100 * TR['GridSybil']['attack_share_train']))}% windows of ONE attack; the model never sees the label. Test windows identical to the clean run.</p>
<table class="t16" style="font-size: 17px"><tr><th></th>{''.join(f'<th class="n">{a if a != "clean" else "clean (reference)"}</th>' for a in cols)}</tr>{r_}</table>
<p class="fnote"><b>Seed 0 only per run.</b> Three mix10 runs shared one T4 (wall hours reflect sharing, not cost). GridSybil contaminants: {n0(sh['GridSybil_0709'])} from GridSybil_0709, {n0(sh['GridSybil_1416'])} from _1416 (F14). Val sets differ between runs, so val numbers are not comparable across columns.</p>""",
      f"This is the contamination test. A one-class detector assumes clean benign training data; in practice some attack traffic slips in. I took the clean TimesNet setup and added {int(round(100 * TR['GridSybil']['attack_share_train']))}% windows of one attack to train and validation, without labels, four runs, one per attack. Everything trained normally: {TR['GridSybil']['epochs_run']} epochs, the learning rate went to {TR['GridSybil']['final_lr']}, injected-violation heads are near perfect. One seed only, so small differences mean nothing.")

# ================================================================ 12 mix10 table
SC = [("knn_k5", "kNN-5"), ("mahalanobis", "Mahalanobis"), ("recon", "recon")]
r_ = ""
for a in ATT4:
    d = T1[a]
    for i, (s, lab) in enumerate(SC):
        e = d[s]
        first = f'<td rowspan="3" style="vertical-align: middle"><b>{a}</b></td>' if i == 0 else ""
        lenc = f'<td rowspan="3" class="n" style="vertical-align: middle">{f3(d["length_only"])}</td>' if i == 0 else ""
        dl = e["delta_mix10_minus_clean"]
        st = f' style="color: rgb(var(--bad)); font-weight: 700"' if dl <= -0.05 else ""
        r_ += (f"<tr{' class=\"sep\"' if i == 0 else ''}>{first}<td>{lab}</td><td class='n'><b>{f3(e['mix10_pretrained'])}</b></td>"
               f"<td class='n'>{f3(e['clean_pretrained'])}</td><td class='n'{st}>{fs(dl)}</td>"
               f"<td class='n bd'>{f3(e['mix10_random_init'])}</td><td class='n'>{f3(e['clean_random_init'])}</td>"
               f"<td class='n bd'>{f3(e['recall_at_p95_mix10'])} / {f3(e['recall_at_p95_clean'])}</td>{lenc}</tr>")
slide("Contamination", f"""<h2>Contamination lowers kNN-5 / Mahalanobis on its own attack in all four runs</h2>
<table class="t16 rs" style="font-size: 16.5px"><tr><th>Contaminant = test attack</th><th>Score</th><th class="n">mix10</th><th class="n">clean</th><th class="n">Δ</th><th class="n bd">mix10 rand-init</th><th class="n">clean rand-init</th><th class="n bd">recall @ p95 mix10 / clean</th><th class="n">length only</th></tr>{r_}</table>
<p class="fnote">TimesNet, seed 0, test window AUROC on the contaminant's own test split vs {N_BENIGN_TEST} benign test windows. Red Δ ≤ −0.05. mix10 p95 thresholds come from the <b>mixed</b> val (benign test FPR {rng([T1[a][s]['benign_fpr_at_p95_mix10'] for a in ATT4 for s, _ in SC])}, not 0.05).</p>""",
      f"Each row pair compares the contaminated model with the clean one on the attack that contaminated it. kNN and Mahalanobis drop in every case; DoSRandom falls far below chance. Recall at the p95 threshold collapses, for GridSybil kNN-5 from {f3(T1['GridSybil']['knn_k5']['recall_at_p95_clean'])} to {f3(T1['GridSybil']['knn_k5']['recall_at_p95_mix10'])}. The random-init columns are the control: an untrained encoder with the same scoring. Reconstruction barely moves on DoS because it was near chance to start with.")

# ================================================================ 13 bar chart
W_, H_ = 1160, 430
o = [f'<svg width="100%" viewBox="0 0 {W_} {H_}" role="img" aria-label="clean vs mix10 AUROC on the contaminating attack, kNN-5 and Mahalanobis">']
panels = [("knn_k5", "kNN-5", 50), ("mahalanobis", "Mahalanobis on z", 610)]
py0, py1 = 40, 350
for s, title, px in panels:
    pw = 520

    def YB(v):
        return py1 - v * (py1 - py0)

    txt(o, px + pw / 2, 20, title, 18, "middle", weight="700")
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line x1="{px}" y1="{YB(v):.1f}" x2="{px + pw}" y2="{YB(v):.1f}" class="gl"/>')
        txt(o, px - 6, YB(v) + 5, f"{v:.2f}".rstrip("0").rstrip(".") if v not in (0, 1) else f"{int(v)}", 13, "end", "mut")
    o.append(f'<line x1="{px}" y1="{YB(0.5):.1f}" x2="{px + pw}" y2="{YB(0.5):.1f}" class="chance2"/>')
    gw = pw / 4
    vlabels = []
    for gi, a in enumerate(ATT4):
        gx0 = px + gi * gw
        bw = 40
        for bi, (key, cls) in enumerate((("clean_pretrained", "c-tn"), ("mix10_pretrained", "c-mix"))):
            v = T1[a][s][key]
            bx = gx0 + gw / 2 - bw - 3 + bi * (bw + 6)
            o.append(f'<rect x="{bx:.1f}" y="{YB(v):.1f}" width="{bw}" height="{py1 - YB(v):.1f}" class="{cls}"/>')
            vlabels.append((bx + bw / 2, YB(v) - 7, f3(v)))
        L = T1[a]["length_only"]
        o.append(f'<line x1="{gx0 + 10:.1f}" y1="{YB(L):.1f}" x2="{gx0 + gw - 10:.1f}" y2="{YB(L):.1f}" class="len"/>')
        txt(o, gx0 + gw / 2, py1 + 22, a, 15, "middle")
    for lx_, ly_, s_ in vlabels:  # after the length lines, so the label halo sits on top of them
        txt(o, lx_, ly_, s_, 13.5, "middle", "v")
o.append(f'<rect x="380" y="{H_ - 34}" width="14" height="14" class="c-tn"/>')
txt(o, 400, H_ - 22, "clean TimesNet", 15)
o.append(f'<rect x="540" y="{H_ - 34}" width="14" height="14" class="c-mix"/>')
txt(o, 560, H_ - 22, f"mix10 ({SHARE}% of that attack)", 15)
o.append(f'<line x1="770" y1="{H_ - 27}" x2="800" y2="{H_ - 27}" class="len"/>')
txt(o, 808, H_ - 22, "length only", 15)
o.append(f'<line x1="920" y1="{H_ - 27}" x2="950" y2="{H_ - 27}" class="chance2"/>')
txt(o, 958, H_ - 22, "chance (0.5)", 15)
o.append("</svg>")
slide("Contamination", f"""<h2>Clean vs mix10 on the contaminating attack: the drop is largest for DoS</h2>
{''.join(o)}
<p class="fnote">Seed 0. Dashed = length only (−n_real_rows): {f3(T1['GridSybil']['length_only'])} on GridSybil, {f3(T1['DataReplay']['length_only'])} / {f3(T1['DoSRandom']['length_only'])} on DataReplay / DoS. Off GridSybil, the clean learned scores are close to or below length only.</p>""",
      f"Same numbers as the previous table, as a chart. Purple is the clean model, red the contaminated one, each tested on the attack it was contaminated with. GridSybil loses {-T1['GridSybil']['knn_k5']['delta_mix10_minus_clean']:.3f} (kNN-5) and {-T1['GridSybil']['mahalanobis']['delta_mix10_minus_clean']:.3f} (Mahalanobis). The DoS attacks lose much more, and DoSRandom ends below chance. The dashed line is length only: on the short-window attacks the clean model was not really ahead of it to begin with.")

# ================================================================ 14 cross matrix


def heat(score, title):
    m, dlt = X[score], X[f"delta_vs_clean_{score}"]
    h = f'<h3>{title}</h3><table class="hm"><tr><th>contaminant ↓ · test →</th>' + "".join(f"<th>{a}</th>" for a in X["cols_test_attack"]) + "</tr>"
    for rname in X["rows_contaminant"]:
        clean = rname.startswith("clean")
        h += f"<tr{' class=\"refrow\"' if clean else ''}><td>{'clean' if clean else rname}</td>"
        for a in X["cols_test_attack"]:
            v = m[rname][a]
            if clean:
                h += f"<td>{f3(v)}</td>"
                continue
            d = dlt[rname][a]
            alpha = min(0.62, max(0.0, -d) * 1.4)
            dg = " dg" if rname == a else ""
            h += f'<td class="{dg.strip()}" style="background: rgba(var(--bad), {alpha:.2f})">{f3(v)}<small>{fs(d)}</small></td>'
        h += "</tr>"
    return h + "</table>"


slide("Contamination", f"""<h2>Spill-over: GridSybil stays local; short-window attacks hurt each other</h2>
<div class="two">
<div>{heat('knn_k5', 'kNN-5')}</div>
<div>{heat('mahalanobis', 'Mahalanobis on z')}</div>
</div>
<p class="cap3">{pretty(M['readings'][4])}</p>
<p class="fnote">Seed 0, test window AUROC; small number = Δ vs clean (last row). Red shade grows with the drop; outlined = the contaminant's own attack. Random-init matrices in <code>values_mix10.json</code> <code>table2_cross_matrix</code>.</p>""",
      "Rows are which attack contaminated training, columns are which attack we test. The diagonal is the previous slide. Off the diagonal: GridSybil contamination does not hurt the other attacks, and the other contaminations do not hurt GridSybil detection. But DataReplay, DoSRandom and DoSDisruptive look alike, short windows, so contaminating with one of them hurts the others too.")

# ================================================================ 15 decomposition: refit
rf_rows = ""
for lab, rf, att in (("GridSybil", rf_g, "GridSybil"), ("DoSDisruptive", rf_d, "DoSDisruptive")):
    for s, sl in (("mahalanobis", "Mahalanobis"), ("knn_k5", "kNN-5")):
        rf_rows += (f"<tr><td>{lab}</td><td>{sl}</td><td class='n'>{f3(rf['mix10_encoder_mixed_fit'][s])}</td>"
                    f"<td class='n'><b>{f3(rf['mix10_encoder_benign_only_fit'][s])}</b></td>"
                    f"<td class='n bd'>{f3(rf['clean_encoder_mixed_fit'][s])}</td><td class='n'>{f3(rf['clean_encoder_benign_only_fit'][s])}</td></tr>")
ss = DEC["refit"]["contaminant_GridSybil"]["subsample"]
sd_ = DEC["refit"]["contaminant_DoSDisruptive"]["subsample"]
slide("Contamination", f"""<h2>Refit on benign windows only: GridSybil and DoSDisruptive detection comes back</h2>
<table class="t18"><tr><th>Contaminant = test</th><th>Score</th><th class="n">mix10 encoder, mixed fit</th><th class="n">mix10 encoder, benign-only fit</th><th class="n bd">clean encoder, mixed fit</th><th class="n">clean encoder, benign-only fit</th></tr>{rf_rows}</table>
<div class="two" style="margin-top: 10px">
<div><h3>Reading</h3><p class="cap3">Refitting Mahalanobis / the kNN bank on benign windows restores detection with the <b>contaminated encoder</b>; the clean encoder with a mixed fit drops just as far. So for these two, the loss sits in the <b>fit set / kNN bank</b>, not in the encoder.</p></div>
<div><h3>Caveats</h3><ul class="cv"><li>Independent re-check on a subsample (seed {ss['seed']}): {n0(ss['train'])} fit windows, {n0(ss['test_benign'])} benign + {n0(ss['test_gridsybil'])} / {n0(sd_['test_dosdisruptive'])} attack test, kNN bank = the fit windows: {n0(ss['train'])} mixed, {' / '.join(n0(DEC['refit'][c_]['subsample']['train'] - DEC['refit'][c_]['subsample']['train_attack']) for c_ in ('contaminant_GridSybil', 'contaminant_DoSDisruptive'))} benign-only (not 200k).</li><li>Subsample estimates, so the mixed-fit values differ slightly from the full evaluation (GridSybil kNN-5 {f3(rf_g['mix10_encoder_mixed_fit']['knn_k5'])} vs {f3(T1['GridSybil']['knn_k5']['mix10_pretrained'])}).</li><li>One seed; exists only for these two contaminations.</li><li>DoSDisruptive benign-only fit {f3(rf_d['mix10_encoder_benign_only_fit']['mahalanobis'])} / {f3(rf_d['mix10_encoder_benign_only_fit']['knn_k5'])} vs clean {f3(rf_d['clean_encoder_benign_only_fit']['mahalanobis'])} / {f3(rf_d['clean_encoder_benign_only_fit']['knn_k5'])}: "encoder improves" needs more seeds.</li></ul></div>
</div>
<p class="fnote">Mixed fit = Mahalanobis mean / covariance and kNN bank fitted on the mix10 train windows (benign + {SHARE}% attack); benign-only fit = the same windows with the attack windows removed.</p>""",
      "Why does detection drop? Two candidates: the encoder learned worse features, or the scorer, Mahalanobis and the kNN bank, was fitted on contaminated data. An independent re-check refitted the scorer on benign windows only. For GridSybil and DoSDisruptive, detection comes back almost fully with the contaminated encoder. So the problem is the reference set, which is fixable. This is on a subsample and one seed.")

# ================================================================ 16 decomposition: split
r_ = ""
who = {"DataReplay": ('<span class="pill">re-check</span>', "reproduces the DataReplay re-check"),
       "GridSybil": ('<span class="pill ours">ours</span>', ""), "DoSRandom": ('<span class="pill ours">ours</span>', ""),
       "DoSDisruptive": ('<span class="pill ours">ours</span>', "")}
for a in ATT4:
    for i, (s, sl) in enumerate((("knn_k5", "kNN-5"), ("mahalanobis", "Mahalanobis"))):
        d = spl[a][s]
        inn = d["inputs"]
        first = f'<td rowspan="2" style="vertical-align: middle"><b>{a}</b> {who[a][0]}</td>' if i == 0 else ""
        r_ += (f"<tr{' class=\"sep\"' if i == 0 else ''}>{first}<td>{sl}</td><td class='n'>{f3(inn['clean_random_init'])} → {f3(inn['mix10_random_init'])}</td>"
               f"<td class='n'>{f3(inn['clean_pretrained'])} → {f3(inn['mix10_pretrained'])}</td>"
               f"<td class='n bd'><b>{fs(d['total_drop_pretrained'])}</b></td><td class='n'>{fs(d['fit_set_part_random_init_clean_to_mix'])}</td>"
               f"<td class='n'>{fs(d['encoder_training_part'])}</td></tr>")
slide("Contamination", f"""<h2>Without a refit (indicative only): DoSRandom's drop is also in the encoder</h2>
<table class="t16 rs" style="font-size: 17px"><tr><th>Contaminant = test</th><th>Score</th><th class="n">random-init clean → mix10</th><th class="n">pretrained clean → mix10</th><th class="n bd">total drop</th><th class="n">fit-set part</th><th class="n">encoder-training part</th></tr>{r_}</table>
<p class="fnote">Full-eval AUROCs, no refit, seed 0. Fit-set part = random-init clean → random-init mix10 (same seed-fixed weights; includes a small normalisation difference); encoder part = the rest. <span class="pill">re-check</span> = independent recomputation from the saved scores; for DataReplay it made this split, here from full-precision AUROCs (its rounded arithmetic gives −0.248 / −0.067). <span class="pill ours">ours</span> = same arithmetic done by us; the DoSRandom re-check stated only {f3(spl['DoSRandom']['knn_k5']['inputs']['clean_random_init'])} → {f3(spl['DoSRandom']['knn_k5']['inputs']['mix10_random_init'])} → {f3(spl['DoSRandom']['knn_k5']['inputs']['mix10_pretrained'])}.</p>
<p class="cap3">{pretty(M['readings'][3])}</p>
<p class="fnote"><b>Read with care:</b> this split assumes the fit set affects a random and a trained encoder equally. Where a direct refit exists (GridSybil, DoSDisruptive, previous slide), it puts the loss in the fit set, not the encoder, so the "encoder-training part" here is not evidence of a worse encoder.</p>""",
      "For the two attacks without a refit I use the random-init control. With the same untrained weights, only the fit set changes, so that drop is the fit-set part; the rest is what encoder training added. For DataReplay and DoSDisruptive most of the drop is the fit set. For DoSRandom, encoder training adds a second large drop. DataReplay's split comes from the independent re-check; the other three use the same arithmetic but were done by us, so treat them as indicative.")

# ================================================================ 17 overall comparison at T32
tn = T1["GridSybil"]
OV = [("Supervised ConvAE · head", mean("supervised_convae_head", "T32"), ROWS["supervised_convae_head"]["cells"]["T32"]["sd"], 4, "c-sup", "labels; other split"),
      ("TimesNet clean · kNN-5", tn["knn_k5"]["clean_pretrained"], None, 1, "c-tn", "same test windows"),
      ("TimesNet clean · Mahalanobis", tn["mahalanobis"]["clean_pretrained"], None, 1, "c-tn", "same test windows"),
      ("TimesNet random-init · kNN-5", tn["knn_k5"]["clean_random_init"], None, 1, "bar-ri", "control, same windows"),
      ("TimesNet mix10-GridSybil · kNN-5", tn["knn_k5"]["mix10_pretrained"], None, 1, "c-mix", f"{SHARE}% contaminated"),
      ("TimesNet clean · recon", tn["recon"]["clean_pretrained"], None, 1, "c-tn", "same test windows"),
      ("One-class ConvAE · recon", mean("oneclass_convae_recon", "T32"), ROWS["oneclass_convae_recon"]["cells"]["T32"]["sd"], 4, "c-oc", "same test windows"),
      ("Masked AE TabResnet", mean("mae_tabresnet_masked_recon", "T32"), ROWS["mae_tabresnet_masked_recon"]["cells"]["T32"]["sd"], 4, "c-res", "same test windows"),
      ("Masked AE TabMlp", mean("mae_tabmlp_masked_recon", "T32"), ROWS["mae_tabmlp_masked_recon"]["cells"]["T32"]["sd"], 4, "c-mae", "same test windows"),
      ("Unlabelled ConvAE · recon", mean("unlabelled_convae_recon", "T32"), ROWS["unlabelled_convae_recon"]["cells"]["T32"]["sd"], 4, "c-ul", "other split"),
      ("Length only (no model)", LEN1["T32"], None, None, "lenbar", "same test windows")]
assert abs(tn["length_only"] - LEN1["T32"]) < 1e-6, "TimesNet and one-class T32 length-only must agree (same windows)"
OV.sort(key=lambda r: -r[1])
W_, rh = 1160, 36
H_ = 30 + rh * len(OV) + 30
lx, bx0, bx1 = 270, 280, 800


def XB(v):
    return bx0 + (v - 0.4) / 0.6 * (bx1 - bx0)


o = [f'<svg width="100%" viewBox="0 0 {W_} {H_}" role="img" aria-label="GridSybil AUROC at T32 for every model">']
for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    o.append(f'<line x1="{XB(v):.1f}" y1="20" x2="{XB(v):.1f}" y2="{H_ - 26}" class="gl"/>')
    txt(o, XB(v), H_ - 8, f"{v:.1f}", 13, "middle", "mut")
o.append(f'<line x1="{XB(0.5):.1f}" y1="20" x2="{XB(0.5):.1f}" y2="{H_ - 26}" class="chance"/>')
txt(o, XB(0.5) + 4, 14, "chance", 12.5, "start", "mut")
txt(o, bx0, 14, "axis starts at 0.4", 12.5, "end", "mut")
for i, (lab, v, sd, n, cls, note) in enumerate(OV):
    yy = 24 + i * rh
    txt(o, lx, yy + 20, lab, 15.5, "end", weight="600")
    o.append(f'<rect x="{bx0}" y="{yy + 6}" width="{XB(v) - bx0:.1f}" height="{rh - 12}" rx="3" class="{cls}"/>')
    lbl = f3(v) + (f" ± {sd:.3f}" if sd is not None else "")
    txt(o, XB(v) + 8, yy + 21, lbl, 14.5, weight="700")
    seeds = "" if n is None else (f"{n} seeds" if n > 1 else "seed 0")
    txt(o, 905, yy + 21, f"{seeds}{' · ' if seeds else ''}{note}", 13.5, "start", "mut")
o.append("</svg>")
gap = tn["knn_k5"]["clean_pretrained"] - mean("oneclass_convae_recon", "T32")
slide("Wrap-up", f"""<h2>GridSybil, T32: TimesNet leads unsupervised models (seed 0)</h2>
{''.join(o)}
<p class="fnote">TimesNet = one seed (0); baselines = mean ± sd over 4 seeds. "Same test windows" = <code>all/T32_benign</code> test (one-class ConvAE, masked AE, TimesNet). Supervised / unlabelled use <code>all/T32_benign_grid</code> (85 / 7.5 / 7.5 split). TimesNet clean kNN-5 − one-class ConvAE = {gap:.3f}, but the <b>untrained</b> (random-init) TimesNet with kNN-5 already reaches {f3(tn['knn_k5']['clean_random_init'])}: pretraining adds {tn['knn_k5']['clean_pretrained'] - tn['knn_k5']['clean_random_init']:.3f} (kNN-5) / {tn['mahalanobis']['clean_pretrained'] - tn['mahalanobis']['clean_random_init']:.3f} (Mahalanobis) on one seed.</p>""",
      f"Putting everything at T = 32 on GridSybil. With labels, the supervised ConvAE is on top. Without labels, the pretrained TimesNet with kNN or Mahalanobis is clearly ahead of every autoencoder baseline on the same test windows. Two honest qualifiers: TimesNet is one seed, and even the untrained TimesNet with kNN scores {f3(tn['knn_k5']['clean_random_init'])}, so a good part of the gain is the architecture plus the kNN scorer, not pretraining. And {SHARE}% contamination brings kNN-5 down to {f3(tn['knn_k5']['mix10_pretrained'])}, only {T1['GridSybil']['knn_k5']['mix10_pretrained'] - mean('oneclass_convae_recon', 'T32'):.3f} above the one-class ConvAE ({f3(mean('oneclass_convae_recon', 'T32'))}).")

# ================================================================ 17b master table: every model × window size × attack
# Rows = (test attack, window size); columns = models. Baselines: mean over seeds 0-3; TimesNet: seed 0, T32 only.
# The mix10 columns are the TimesNet trained with 10% of THAT row's attack (its own contaminant): a different model per row.
def _oa(key):
    def get(a, t):
        if a == "GridSybil":
            return mean(key, t)
        return OAR[key]["cells"][a][t]["mean"] if t in TSM else None
    return get


def _gs_only(key):
    return lambda a, t: mean(key, t) if a == "GridSybil" else None


def _tn(src, score, field):
    return lambda a, t: (src(a, score, field) if t == "T32" else None)


def _t1(a, score, field):
    return T1[a][score][field]


def _len(a, t):
    if a == "GridSybil":
        return LEN1[t]
    return OA["length_only"][a][t] if t in TSM else None


MCOLS = [  # (header, group, getter(attack, T) -> value or None)
    ("Head", "sup", _gs_only("supervised_convae_head")),
    ("Recon", "sup", _gs_only("supervised_convae_recon")),
    ("Recon", "oc", _oa("oneclass_convae_recon")),
    ("Maha", "oc", _oa("oneclass_convae_maha")),
    ("Recon", "ul", _gs_only("unlabelled_convae_recon")),
    ("Maha", "ul", _gs_only("unlabelled_convae_maha")),
    ("TabMlp", "mae", _oa("mae_tabmlp_masked_recon")),
    ("TabResnet", "mae", _oa("mae_tabresnet_masked_recon")),
    ("kNN-5", "tn", _tn(_t1, "knn_k5", "clean_pretrained")),
    ("Maha", "tn", _tn(_t1, "mahalanobis", "clean_pretrained")),
    ("kNN-5", "ri", _tn(_t1, "knn_k5", "clean_random_init")),
    ("Maha", "ri", _tn(_t1, "mahalanobis", "clean_random_init")),
    ("kNN-5", "mix", _tn(_t1, "knn_k5", "mix10_pretrained")),
    ("Maha", "mix", _tn(_t1, "mahalanobis", "mix10_pretrained")),
    ("−n_msg", "len", _len),
]
MGRP = [("sup", "Supervised ConvAE", "labels · 4 seeds"), ("oc", "One-class ConvAE", "4 seeds"),
        ("ul", "Unlabelled ConvAE", "4 seeds"), ("mae", "Masked AE", "4 seeds"),
        ("tn", "TimesNet clean", "seed 0"), ("ri", "TimesNet random-init", "seed 0 · control"),
        ("mix", "TimesNet mix10", "seed 0 · row's attack"), ("len", "Length only", "no model")]
LABEL_FREE_GRPS = {"oc", "ul", "mae", "tn", "mix"}  # random-init is a control, not a candidate for "best"
GL0 = {i for i, c in enumerate(MCOLS) if i == 0 or MCOLS[i - 1][1] != c[1]}

# Cross-checks between the two value files (same test windows → same numbers).
for _a in ATT4:
    assert X["knn_k5"]["clean (no contamination)"][_a] == T1[_a]["knn_k5"]["clean_pretrained"], _a
    assert X["mahalanobis"]["clean (no contamination)"][_a] == T1[_a]["mahalanobis"]["clean_pretrained"], _a
    assert X["knn_k5"][_a][_a] == T1[_a]["knn_k5"]["mix10_pretrained"], _a
    assert X["mahalanobis"][_a][_a] == T1[_a]["mahalanobis"]["mix10_pretrained"], _a
    assert abs(X["length_only"][_a] - T1[_a]["length_only"]) < 1e-9, _a
    assert abs(T1[_a]["length_only"] - _len(_a, "T32")) < 1e-6, f"TimesNet vs baseline length-only differ: {_a}"

MROWS = [(a, t) for a in ATT4 for t in (TS if a == "GridSybil" else TSM)]
mh1 = '<tr><th rowspan="2">Test attack</th><th rowspan="2" class="n">T</th>' + "".join(
    f'<th colspan="{sum(1 for c in MCOLS if c[1] == g)}" class="gh gl0">{lab}<br><span>{sub}</span></th>'
    for g, lab, sub in MGRP) + "</tr>"
mh2 = "<tr>" + "".join(f'<th class="n{" gl0" if i in GL0 else ""}">{h}</th>' for i, (h, g, _) in enumerate(MCOLS)) + "</tr>"
mbody = ""
MBEST = {}
for i, (a, t) in enumerate(MROWS):
    vals = [get(a, t) for _, _, get in MCOLS]
    cand = {j: v for j, v in enumerate(vals) if v is not None and MCOLS[j][1] in LABEL_FREE_GRPS}
    top = max(round(v, 3) for v in cand.values())
    MBEST[(a, t)] = [MCOLS[j][1] for j, v in cand.items() if round(v, 3) == top]
    lenv = vals[-1]
    first = i == 0 or MROWS[i - 1][0] != a
    sep = ' class="asep"' if first and i else ""
    att = f'<td rowspan="{sum(1 for r in MROWS if r[0] == a)}" class="att">{a}</td>' if first else ""
    mbody += f'<tr{sep}>{att}<td class="n tcol">{t}</td>'
    for j, v in enumerate(vals):
        g = MCOLS[j][1]
        gl = " gl0" if j in GL0 else ""
        if v is None:
            mbody += f'<td class="n nx{gl}">·</td>'
            continue
        cls = f"n g-{g}{gl}"
        if g in LABEL_FREE_GRPS and round(v, 3) == top:
            cls += " best"
        if g in LABEL_FREE_GRPS and round(v, 3) <= round(lenv, 3):
            cls += " lelen"
        mbody += f'<td class="{cls}">{f3(v)}</td>'
    mbody += "</tr>"
# claims in the speaker notes
assert all(MBEST[("GridSybil", t)] == ["oc"] for t in TS if t != "T32") and MBEST[("GridSybil", "T32")] == ["tn"]
for t in TS:
    assert mean("supervised_convae_head", t) > max(v for v in (g(a_, t) for a_ in ["GridSybil"] for _, grp, g in MCOLS
                                                               if grp in LABEL_FREE_GRPS) if v is not None)
for _a in ATT4:
    assert T1[_a]["knn_k5"]["mix10_pretrained"] < T1[_a]["knn_k5"]["clean_pretrained"]
    assert T1[_a]["mahalanobis"]["mix10_pretrained"] < T1[_a]["mahalanobis"]["clean_pretrained"]
CSS_EXTRA += """
table.mst { font-size: 15px; line-height: 1.2; } table.mst th { font-size: 12px; line-height: 1.15; padding: 3px 4px; text-align: center; vertical-align: bottom; }
table.mst th.gh span { font-weight: 400; font-size: 12px; } table.mst td { padding: 2px 6px; border-bottom: 1px solid var(--grid); }
table.mst td.att { font-weight: 700; color: var(--accent); vertical-align: middle; white-space: nowrap; border-bottom: 1px solid var(--border); }
table.mst tr.asep td { border-top: 2px solid var(--border); }
table.mst td.tcol { font-weight: 600; color: var(--muted); }
table.mst td.nx { color: var(--muted); opacity: 0.45; text-align: center; }
table.mst td.best { background: var(--hl-bg); color: var(--hl-text); font-weight: 700; }
table.mst td.lelen { color: var(--muted); font-style: italic; }
table.mst .gl0 { border-left: 2px solid var(--border); }
table.mst td.g-len { background: var(--surface); }
"""
slide("Wrap-up", f"""<h2 style="margin-bottom:8px">All results in one table: test window AUROC by model, window size and attack</h2>
<table class="mst">{mh1}{mh2}{mbody}</table>
<p class="fnote"><b>Highlighted</b> = best unsupervised score in the row; <i>italic</i> = at or below length only; · = not run; baselines = mean of 4 seeds, TimesNet = seed 0; T64 / T48 = GridSybil folders only, do not compare with T32–T5.</p>""",
      f"This is the single reference table: every number from the earlier slides in one place. Read down a column for the window-size trend, across a row to compare models on the same test data. On GridSybil, supervised is far ahead; among unsupervised models the one-class ConvAE wins at every window size, except T32 where TimesNet is better on one seed. On DataReplay and DoSDisruptive most learned scores are at or below simply counting messages, shown in grey italics. The mix10 columns show what happens to TimesNet when {SHARE}% of that row's attack leaks into training: every value drops, and DoSRandom falls below chance. Fine print. Highlighting leaves out supervised, random-init and length only. A dot means not run: the supervised and unlabelled models see benign plus GridSybil only; DataReplay and DoS exist only in the all-folder inputs, T32 to T5; TimesNet runs only at T32; and the unlabelled T48 package computes no Mahalanobis. Standard deviations are on the earlier slides. The mix10 columns are a different model per row, trained with that row's own attack. Masked AE is masked reconstruction, not length-matched. T64 and T48 use the GridSybil folders only, T32 to T5 all 8 folders. The unlabelled and supervised models at T32 to T5 use their own 85 / 7.5 / 7.5 test split, and length only is computed on the one-class, masked AE and TimesNet test windows.")


# ================================================================ 18 caveats
prec_cells = [f"{k.split('_')[0]} {t}" for k in ("oneclass_convae_recon", "unlabelled_convae_recon", "supervised_convae_head") for t in TS
              if not ROWS[k]["cells"][t]["recomputed"]]
slide("Wrap-up", f"""<h2>Caveats before quoting any of this</h2>
<div class="two">
<div><ul class="cv">
<li><b>Seeds.</b> Baselines: 4 seeds per cell. TimesNet clean and mix10: <b>seed 0 only</b>; differences of ~0.01 are not evidence.</li>
<li><b>Precision.</b> Some seed-0 values are notebook printouts (3–4 dp): one-class T32, unlabelled T48, supervised T48 / T32. Their means are exact only to that precision.</li>
<li><b>No length control for one-class T32–T5.</b> These packages saved no per-window scores; length-matched AUROC needs a re-score from <code>best.pt</code>.</li>
<li><b>Input boundary.</b> T64 / T48 use the GridSybil folders, T32–T5 all 8 folders with the T32 vehicle split; unlabelled / supervised use their own 85 / 7.5 / 7.5 split.</li>
</ul></div>
<div><ul class="cv">
<li><b>Stale strings in mix10 outputs.</b> Thresholds come from the mixed val, but <code>summary.md</code> / <code>protocol.thresholds_from</code> say "benign val"; <code>env.json</code> <code>data_selection</code> says benign only.</li>
<li><b>DoS length nuance.</b> {len(dos_hits)} TimesNet evaluation × score cells (10 evaluations × kNN-5 / kNN-20 / Mahalanobis) reach or exceed length only on DoS, but by ≤ {dos_margin:.3f}, and there random-init ties or beats pretrained. The earlier wording "length beats every learned score" holds for DataReplay only.</li>
<li><b>Decomposition.</b> The benign-only refit rests on an independent re-check on a subsample ({n0(ss['train'] // 1000)}k fit windows), one seed, GridSybil and DoSDisruptive only. The no-refit split (DoSRandom / DoSDisruptive / GridSybil) is our arithmetic and only indicative.</li>
<li><b>F14.</b> {100 * TR['GridSybil']['train_attack_by_scenario']['GridSybil_0709'] / TR['GridSybil']['train_attack']:.1f}% of GridSybil contaminants are GridSybil_0709 (near-copies can straddle the split).</li>
</ul></div>
</div>""",
      f"Before any of this goes into the paper: TimesNet numbers are one seed. Some baseline seed-0 values are only known to three or four decimals. For the short windows of the one-class model I cannot yet separate window length from the learned score. And a correction to my own earlier wording: on DoS, some learned scores do edge past length only, but by at most {dos_margin:.3f}, and the untrained control does as well.")

# ================================================================ 19 takeaways
slide("Wrap-up", f"""<h2>Takeaways and questions</h2>
<div class="two">
<div><h3>What the data say</h3><ol class="take" style="font-size: 18.5px !important; padding-left: 24px">
<li>One-class ConvAE GridSybil AUROC rises as windows shrink ({f3(oc[0])} → {f3(oc[-1])}; input changes at T32, no length control below T48); supervised drifts {f3(max(sup))} → {f3(sup[-1])}.</li>
<li>Masked AE and unlabelled AE stay below the one-class ConvAE at every T.</li>
<li>DataReplay / DoS: window length alone ({rng([OA['length_only'][a][t] for a in ATT3 for t in TSM])}) is the bar; no learned score clears it on DataReplay; on DoS only by ≤ {dosr_margin:.3f} (baselines, DoSRandom) / ≤ {dos_margin:.3f} (TimesNet, where random-init ties or beats pretrained).</li>
<li>{SHARE}% unlabelled contamination lowers kNN-5 on the contaminating attack ({MINUS}{-T1['GridSybil']['knn_k5']['delta_mix10_minus_clean']:.3f} to {MINUS}{-T1['DoSRandom']['knn_k5']['delta_mix10_minus_clean']:.3f}) and spills between the short-window attacks; for GridSybil / DoSDisruptive a benign-only refit recovers it (subsample, 1 seed).</li>
</ol></div>
<div><h3>Options to discuss (none started)</h3><ol class="take" style="font-size: 18.5px !important; padding-left: 24px">
<li>Fit the Mahalanobis / kNN reference on a benign-only set as the default scorer protocol?</li>
<li>Seeds 1, 2 for the clean TimesNet and the four mix10 runs before quoting them.</li>
<li>Re-score one-class T32–T5 from <code>best.pt</code> to get length-matched AUROC.</li>
<li>Which window size should the thesis TimesNet use, given T5–T20 help the baselines?</li>
</ol></div>
</div>
<p class="foot">Questions for you: is the contamination study worth more seeds and contamination levels, and which T should the next TimesNet run use?</p>""",
      "Four things the data say, four options. The most practical one is to fit the anomaly scorer on a benign-only reference set, since that is what recovers detection under contamination. Before I quote any TimesNet number I want two more seeds. And I would like your view on the window size for the next TimesNet run.")

# ---------------------------------------------------------------- assemble
html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>New Baseline Results</title>
<style>{CSS}
{CSS_EXTRA}</style>
</head>
<body>
{DEFS}
<div id="ui">
  <button id="prev" aria-label="Previous slide">&larr;</button>
  <button id="next" aria-label="Next slide">&rarr;</button>
  <button id="notes" aria-label="Toggle speaker notes (N)" aria-pressed="false">Notes</button>
  <button id="theme" aria-label="Toggle light or dark theme">Dark</button>
</div>
<div id="viewport"><div id="stage">
{chr(10).join(SLIDES)}

<div id="counter"></div>
<div id="progress"></div>
</div></div>
<script>{JS}</script>
</body>
</html>
"""
OUT.write_text(html)
print(OUT, len(SLIDES), "slides", len(html), "bytes")
