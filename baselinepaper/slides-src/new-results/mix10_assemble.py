"""Assemble values_mix10.json from the recompute + run / judge files."""

import json
import os

ROOT = "/Users/bibekgupta/Downloads/projects/sybil-llm"
os.chdir(ROOT)
S = os.environ["S"]
R = json.load(open(f"{S}/recompute.json"))
E = R["evaluations"]
ATTACKS = ["gridsybil", "datareplay", "dosrandom", "dosdisruptive"]
NAME = {"gridsybil": "GridSybil", "datareplay": "DataReplay", "dosrandom": "DoSRandom", "dosdisruptive": "DoSDisruptive"}
CODE = {"gridsybil": 16, "datareplay": 17, "dosrandom": 18, "dosdisruptive": 19}


def r3(x):
    return None if x is None else round(float(x), 6)


def g(key, att, score, field="auroc_all"):
    return E[key]["by_test_attack"][NAME[att]][score][field]


# 1. Contaminant's own attack.
main_rows = []
for a in ATTACKS:
    row = {"contaminant": NAME[a], "test_split": f"test_{a}", "length_only": g("clean", a, "length_only")}
    for s in ["knn_k5", "mahalanobis", "recon"]:
        row[s] = {
            "mix10_pretrained": g(f"mix10_{a}", a, s),
            "clean_pretrained": g("clean", a, s),
            "mix10_random_init": g(f"mix10_{a}_random_init", a, s),
            "clean_random_init": g("clean_random_init", a, s),
            "delta_mix10_minus_clean": r3(g(f"mix10_{a}", a, s) - g("clean", a, s)),
            "mix10_pretrained_n_ge_4": g(f"mix10_{a}", a, s, "auroc_n_ge_4"),
            "clean_pretrained_n_ge_4": g("clean", a, s, "auroc_n_ge_4"),
            "recall_at_p95_mix10": g(f"mix10_{a}", a, s, "recall_at_p95"),
            "benign_fpr_at_p95_mix10": g(f"mix10_{a}", a, s, "benign_fpr_at_p95"),
            "recall_at_p95_clean": g("clean", a, s, "recall_at_p95"),
            "benign_fpr_at_p95_clean": g("clean", a, s, "benign_fpr_at_p95"),
        }
        if s in ("knn_k5", "mahalanobis"):
            row[s]["by_length_bin_mix10_pretrained"] = E[f"mix10_{a}"]["by_test_attack"][NAME[a]][s]["auroc_by_length_bin"]
            row[s]["by_length_bin_clean_pretrained"] = E["clean"]["by_test_attack"][NAME[a]][s]["auroc_by_length_bin"]
    main_rows.append(row)

# 2. Cross matrix.
cross = {"rows_contaminant": [NAME[a] for a in ATTACKS] + ["clean (no contamination)"],
         "cols_test_attack": [NAME[a] for a in ATTACKS], "knn_k5": {}, "mahalanobis": {}, "recon": {},
         "knn_k5_random_init": {}, "mahalanobis_random_init": {}}
for c in ATTACKS + ["clean"]:
    key = f"mix10_{c}" if c != "clean" else "clean"
    rkey = f"mix10_{c}_random_init" if c != "clean" else "clean_random_init"
    rn = NAME.get(c, "clean (no contamination)")
    for s in ["knn_k5", "mahalanobis", "recon"]:
        cross[s][rn] = {NAME[t]: g(key, t, s) for t in ATTACKS}
    for s in ["knn_k5", "mahalanobis"]:
        cross[f"{s}_random_init"][rn] = {NAME[t]: g(rkey, t, s) for t in ATTACKS}
cross["delta_vs_clean_knn_k5"] = {NAME[c]: {NAME[t]: r3(g(f"mix10_{c}", t, "knn_k5") - g("clean", t, "knn_k5")) for t in ATTACKS} for c in ATTACKS}
cross["delta_vs_clean_mahalanobis"] = {NAME[c]: {NAME[t]: r3(g(f"mix10_{c}", t, "mahalanobis") - g("clean", t, "mahalanobis")) for t in ATTACKS} for c in ATTACKS}
cross["length_only"] = {NAME[t]: g("clean", t, "length_only") for t in ATTACKS}

# 3. Decomposition from judge files.
J = "src/runs/evaluation/all/T32_mix10_{a}/judge-model-t32m10-{a}-seed0"


def dcell(block, split=None):
    b = block if split is None else block[split]
    return {"mahalanobis": r3(b["mahalanobis"]["all"]), "knn_k5": r3(b["knn_k5"]["all"]), "knn_k20": r3(b["knn_k20"]["all"]),
            "mahalanobis_n1": r3(b["mahalanobis"]["n1-1"]), "knn_k5_n1": r3(b["knn_k5"]["n1-1"])}


decomp = {"method": "Judge refit (decompose.py): Mahalanobis + kNN refitted on a seeded subsample (seed 12345) of 40,000 mixed-train windows, either all of them (mixed fit, ~10% attack) or only their benign rows (benign-only fit); evaluated on 15,000 benign test + 10,000 (GridSybil) / 12,000 per attack (DoS) test windows; kNN bank = 40k, not the 200k bank of the full eval; both encoders re-embedded on CPU from best.pt; the clean encoder reads the mix10 cache (rescaled), so its stored-fit scores differ slightly (max rel diff 0.078 GridSybil, 0.006 DoSDisruptive) with AUROC unaffected.",
          "caveats": ["one seed (0)", "subsample, not the full test set", "only ~30 n>=4 attack windows per DoS attack in the subsample (n>=4 cells noisy)", "available only for the GridSybil and DoSDisruptive contaminations; DataReplay and DoSRandom judges did not refit"],
          "refit": {}}
for a, splits in [("gridsybil", [None]), ("dosdisruptive", ["test_dosdisruptive", "test_dosrandom"])]:
    d = json.load(open(J.format(a=a) + "/decompose.json"))
    entry = {"source": J.format(a=a) + "/decompose.json", "subsample": d["subsample"]}
    for sp in splits:
        tgt = NAME[a] if sp is None else NAME[sp.replace("test_", "")]
        entry[f"test_{tgt}"] = {
            "mix10_encoder_mixed_fit": dcell(d["mix10"]["mixed"], sp),
            "mix10_encoder_benign_only_fit": dcell(d["mix10"]["benign_only"], sp),
            "clean_encoder_mixed_fit": dcell(d["clean"]["mixed"], sp),
            "clean_encoder_benign_only_fit": dcell(d["clean"]["benign_only"], sp),
            "stored_full_fit_on_subsample_mix10": {k: r3(v) for k, v in (d["mix10"]["stored_full_fit_auroc_on_subsample"] if sp is None else d["mix10"]["stored_full_fit_auroc_on_subsample"][sp]).items()},
            "stored_full_fit_on_subsample_clean": {k: r3(v) for k, v in (d["clean"]["stored_full_fit_auroc_on_subsample"] if sp is None else d["clean"]["stored_full_fit_auroc_on_subsample"][sp]).items()},
        }
    decomp["refit"][f"contaminant_{NAME[a]}"] = entry


# Random-init split (no refit) for DataReplay / DoSRandom: computed from the full-eval AUROCs (same arithmetic as judges).
def split_drop(a, s):
    mp, mr = g(f"mix10_{a}", a, s), g(f"mix10_{a}_random_init", a, s)
    cp, cr = g("clean", a, s), g("clean_random_init", a, s)
    return {"total_drop_pretrained": r3(mp - cp), "fit_set_part_random_init_clean_to_mix": r3(mr - cr),
            "encoder_training_part": r3((mp - mr) - (cp - cr)),
            "inputs": {"mix10_pretrained": mp, "mix10_random_init": mr, "clean_pretrained": cp, "clean_random_init": cr}}


decomp["random_init_split_no_refit"] = {
    "method": "Full-eval AUROCs (no refit): fit-set part = random-init clean -> random-init mix10 (same seed-fixed weights, only the fit set / normalisation changes); encoder-training part = remainder. Arithmetic as in the DataReplay judge verdict. Note: random-init inputs are normalised with each run's own statistics, so the 'fit-set part' also contains a small normalisation difference.",
    **{NAME[a]: {s: split_drop(a, s) for s in ["knn_k5", "mahalanobis"]} for a in ATTACKS}}

# 4. Training facts.
train = {}
for a in ATTACKS + ["clean"]:
    rd = f"src/runs/pretraining/all/T32_mix10_{a}/model-t32m10-{a}-seed0" if a != "clean" else "src/runs/pretraining/all/T32_benign/model-t32b-seed0"
    sm = json.load(open(f"{rd}/summary.json"))
    hist = [json.loads(l) for l in open(f"{rd}/history.jsonl")]
    best = [h for h in hist if h.get("epoch") == sm["best_epoch"]][-1]
    last = hist[-1]
    t = {"run_dir": rd, "epochs_run": sm["epochs_run"], "stop_reason": sm["stop_reason"], "best_epoch": sm["best_epoch"],
         "best_val_joint": r3(sm["best_val_joint"]) if False else round(sm["best_val_joint"], 6),
         "val_recon_at_best": round(best["val_recon"], 6), "val_recon_interp_baseline_at_best": round(best["val_recon_interp_baseline"], 6),
         "real_updates": sm["real_updates"], "planned_updates": sm["planned_updates"], "final_lr": sm["final_lr"],
         "skipped_steps_total": sum(h.get("train_skipped", 0) or 0 for h in hist),
         "wall_hours": round(sm["wall_seconds"] / 3600, 2), "device": sm["device"],
         "train_windows_total": sm["train_windows"], "val_windows_total": sm["val_windows"],
         "last_epoch": {"z_effective_rank": round(last["z_effective_rank"], 1), "length_probe_r2": round(last["length_probe_r2"], 6),
                        "auroc_p1": round(last["auroc_p1"], 6), "epoch_seconds": last["epoch_seconds"]},
         "params_total": sm["params_total"]}
    if a != "clean":
        rc = json.load(open(J.format(a=a) + "/recompute.json"))["data"]
        t["train_benign"] = rc["train"]["labels"]["0"]
        t["train_attack"] = rc["train"]["labels"][str(CODE[a])]
        t["val_benign"] = rc["val"]["labels"]["0"]
        t["val_attack"] = rc["val"]["labels"][str(CODE[a])]
        t["train_attack_by_scenario"] = rc["train"].get("attack_by_scenario")
        t["train_attack_vehicles"] = rc["train"].get("attack_vehicles")
        t["counts_source"] = J.format(a=a) + "/recompute.json (data.train / data.val labels)"
        t["attack_share_train"] = round(t["train_attack"] / sm["train_windows"], 4)
        assert t["train_benign"] + t["train_attack"] == sm["train_windows"]
        assert t["val_benign"] + t["val_attack"] == sm["val_windows"]
    else:
        t["train_benign"], t["train_attack"], t["val_benign"], t["val_attack"] = sm["train_windows"], 0, sm["val_windows"], 0
    train[NAME.get(a, "clean")] = t

out = {
    "meta": {
        "experiment": "mix10 contamination: one-class TimesNet (seed 0, clean model-t32b-seed0 config) trained on all/T32_benign benign windows + 10% of ONE attack (unlabelled) in train and val; test windows identical to all/T32_benign's",
        "seeds": "ONE seed (0) per run; not a result until seeds 1, 2 exist (RULE 1); differences of ~0.01 are not evidence",
        "metric": "test window AUROC, attack test split vs benign test split (60,142 benign windows of the test vehicles), all windows unless stated; higher score = more anomalous; length_only = -n_real_rows (fixed direction), identical for every run",
        "generated": "2026-12-01",
        "recompute": "Every AUROC (all windows and n>=4, recon / mahalanobis / knn_k5 / knn_k20 / length_only, 4 attacks x 10 evaluations) recomputed from scores/*.npz with labels read from src/data/encoder_input/all/T32_benign/<split>/b32/*_info.json (aligned by id, n_messages == n_real_rows asserted, every attack split label == its code asserted); max |diff| vs summary.json = 0.0 for all 10 evaluations. Length-bin AUROCs computed by the same script. recall / FPR at p95 are taken from summary.json (stored thresholds, not recomputed here; the judges recomputed them, |diff| 0).",
        "recompute_max_abs_diff_vs_summary": R["meta"]["recompute_max_abs_diff_vs_summary"],
        "judges": "Each mix10 evaluation independently re-judged (verdict.md): PASS-WITH-NOTES x4, max |diff| 0.0",
        "score_names": {"knn_k5": "kNN cosine, K = 5 (1 - mean cos sim to 5 nearest bank windows; bank = 200k train windows, seed 0)", "mahalanobis": "Mahalanobis on z (fit on train windows)", "recon": "masked reconstruction MSE; windows with < 2 real rows filled with the val median", "knn_k20": "kNN K = 20"},
        "fit_set_note": "Mahalanobis mean/cov and the kNN bank are fitted on the run's own train split: for mix10 that is the mixed train (558,637 windows, 10% attack); for clean 502,773 benign windows.",
    },
    "table1_contaminant_own_attack": main_rows,
    "table2_cross_matrix": cross,
    "table3_decomposition": decomp,
    "table4_training": train,
    "notes": [
        "Thresholds (p95 / p99) and the recon fill value of the mix10 evaluations are computed on the MIXED val (all 72,570 val windows, 10% attack; evaluate.py --allow-val-attack CODE). summary.md ('thresholds from benign val') and summary.json protocol.thresholds_from say 'benign val': stale string, confirmed by all four judges. Benign test FPR at the mixed-val p95 is 0.035-0.056 across the 4 mix10 runs x 3 scores (not exactly 0.05; see benign_fpr_at_p95_mix10). Judges: benign-only val thresholds would move the contaminant's recall at p95 by <= 0.05 (DoSDisruptive Mahalanobis 0.19 -> 0.27).",
        "env.json 'data_selection' of the mix10 runs says train / val hold benign windows only: stale, wrong for these runs (10% attack).",
        "summary.md header 'Like-for-like with task/autoencoder_benign_t32' holds only for the clean run.",
        "Val-based numbers (best_val_joint, val_recon, thresholds) of mix10 and clean come from different val sets; only test AUROCs are on identical windows.",
        "Three mix10 runs (GridSybil, DataReplay, DoSRandom) trained in parallel on one T4 GPU (~25 h each); DoSDisruptive ran alone after them (10.6 h); the clean run took 8.18 h alone. Wall hours reflect GPU sharing, not model cost.",
        "Mix10 runs take more updates (37,760-41,280 vs 37,220) because train has 558,637 vs 502,773 windows.",
        "F11: DataReplay / DoS test windows are 95-100% 1-3 rows; length alone (0.952 / 0.967) beats every learned score on them, clean and contaminated. Only GridSybil is detected beyond length.",
        "F14: 79% of the GridSybil contaminants are GridSybil_0709 (near-copies can straddle the vehicle split); applies equally to the clean reference.",
        "Random-init controls use each run's own normalisation, so the mix10 and clean random-init columns are not the same network on the same inputs.",
    ],
}

# 5. Readings (checked against the numbers above).
gk = lambda k, a, s: g(k, a, s)
out["readings"] = [
    f"10% unlabelled contamination lowers the contaminant's own kNN-5 AUROC in all four cases: GridSybil {gk('clean','gridsybil','knn_k5')} -> {gk('mix10_gridsybil','gridsybil','knn_k5')}, DataReplay {gk('clean','datareplay','knn_k5')} -> {gk('mix10_datareplay','datareplay','knn_k5')}, DoSRandom {gk('clean','dosrandom','knn_k5')} -> {gk('mix10_dosrandom','dosrandom','knn_k5')}, DoSDisruptive {gk('clean','dosdisruptive','knn_k5')} -> {gk('mix10_dosdisruptive','dosdisruptive','knn_k5')} (one seed).",
    f"DoSRandom contamination drives its own detection below chance (kNN-5 {gk('mix10_dosrandom','dosrandom','knn_k5')}, Mahalanobis {gk('mix10_dosrandom','dosrandom','mahalanobis')}); the drop holds inside every length bin (kNN-5 n=1/2/3/>=4: " + "/".join(str(v) for v in E['mix10_dosrandom']['by_test_attack']['DoSRandom']['knn_k5']['auroc_by_length_bin'].values()) + ").",
    f"For GridSybil and DoSDisruptive the judges' benign-only refit on the mix10 encoder restores detection (GridSybil Maha / kNN-5 0.887 / 0.878 vs mixed fit 0.730 / 0.763; DoSDisruptive 0.989 / 0.928 vs 0.739 / 0.486): the loss comes from the contaminated fit set / kNN bank, not the encoder (subsample, one seed).",
    f"For DoSRandom (no refit) the random-init control already drops with the mixed fit (kNN-5 {gk('clean_random_init','dosrandom','knn_k5')} -> {gk('mix10_dosrandom_random_init','dosrandom','knn_k5')}) and the trained encoder drops further to {gk('mix10_dosrandom','dosrandom','knn_k5')}: here encoder training adds a second drop.",
    f"GridSybil contamination barely changes the other attacks (|delta| <= 0.03 kNN-5 / Mahalanobis), and GridSybil detection moves by <= 0.012 under DataReplay / DoS contamination (kNN-5 {gk('mix10_datareplay','gridsybil','knn_k5')} / {gk('mix10_dosrandom','gridsybil','knn_k5')} / {gk('mix10_dosdisruptive','gridsybil','knn_k5')} vs clean {gk('clean','gridsybil','knn_k5')}); the short-window attacks spill onto each other (DataReplay -> DoSDisruptive kNN-5 {gk('clean','dosdisruptive','knn_k5')} -> {gk('mix10_datareplay','dosdisruptive','knn_k5')}).",
    f"Window length alone is a strong baseline off GridSybil: on DataReplay it ({gk('clean','datareplay','length_only')}) beats every learned score, clean and mix10; on DoS ({gk('clean','dosrandom','length_only')}) the clean pretrained scores are within 0.01 of it or below (DoSRandom kNN-5 / Maha {gk('clean','dosrandom','knn_k5')} / {gk('clean','dosrandom','mahalanobis')}, DoSDisruptive {gk('clean','dosdisruptive','knn_k5')} / {gk('clean','dosdisruptive','mahalanobis')}) and the clean random-init control is >= pretrained (DoSRandom Maha {gk('clean_random_init','dosrandom','mahalanobis')} vs {gk('clean','dosrandom','mahalanobis')}); only GridSybil (length {gk('clean','gridsybil','length_only')}) is clearly detected beyond length (clean kNN-5 {gk('clean','gridsybil','knn_k5')}).",
]
# Sanity checks for readings.
spill = [abs(cross["delta_vs_clean_knn_k5"]["GridSybil"][t]) for t in ["DataReplay", "DoSRandom", "DoSDisruptive"]] + \
        [abs(cross["delta_vs_clean_mahalanobis"]["GridSybil"][t]) for t in ["DataReplay", "DoSRandom", "DoSDisruptive"]]
assert max(spill) <= 0.03, spill
for a in ATTACKS:
    assert gk(f"mix10_{a}", a, "knn_k5") < gk("clean", a, "knn_k5")
for k in [f"mix10_{c}" for c in ATTACKS] + ["clean", "clean_random_init"] + [f"mix10_{c}_random_init" for c in ATTACKS]:
    for sc in ["knn_k5", "mahalanobis", "recon", "knn_k20"]:
        assert g(k, "datareplay", sc) < gk("clean", "datareplay", "length_only")
for a in ["dosrandom", "dosdisruptive"]:
    for sc in ["knn_k5", "mahalanobis"]:
        assert g("clean_random_init", a, sc) >= g("clean", a, sc)
        assert g("clean", a, sc) <= gk("clean", a, "length_only") + 0.005
above = []
for k in E:
    for t in ["DataReplay", "DoSRandom", "DoSDisruptive"]:
        c = E[k]["by_test_attack"][t]
        for sc in ["knn_k5", "mahalanobis", "recon", "knn_k20"]:
            if c[sc]["auroc_all"] >= c["length_only"]["auroc_all"]:
                above.append({"evaluation": k, "test_attack": t, "score": sc, "auroc": c[sc]["auroc_all"], "length_only": c["length_only"]["auroc_all"]})
out["learned_scores_at_or_above_length_only_off_gridsybil"] = above
out["notes"].append("Correction to the experiments README / agent.md changelog wording 'length alone beats every learned score on DataReplay / DoS': true for DataReplay; NOT strictly true for DoS - " + str(len(above)) + " evaluation x score cells reach or exceed length-only (0.967), e.g. clean pretrained DoSRandom kNN-5 0.971, clean random-init DoSRandom Mahalanobis 0.995, mix10-GridSybil pretrained DoSRandom Mahalanobis 0.986; list in learned_scores_at_or_above_length_only_off_gridsybil. Margins over length are <= 0.028 and the random-init control ties or beats the pretrained encoder there, so the F11 reading (no evidence of a pretraining gain on DoS) is unchanged.")
out["readings_spillover_max_abs_delta_gridsybil_contamination"] = max(spill)
out["raw_recompute_per_evaluation"] = E
json.dump(out, open(os.environ["OUTJSON"], "w"), indent=1)
print(json.dumps(main_rows[0], indent=0)[:800])
for r in out["readings"]:
    print("-", r)
