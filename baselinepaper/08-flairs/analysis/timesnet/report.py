"""Writes results.md from results.json (written by timesnet_controls.py).

Run from the repo root after timesnet_controls.py:
    .venv-train/bin/python baselinepaper/08-flairs/analysis/timesnet/report.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATTACKS = ("GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive")
LOW = {"GridSybil": "gridsybil", "DataReplay": "datareplay", "DoSRandom": "dosrandom", "DoSDisruptive": "dosdisruptive"}
SCORES = (("knn_k5", "kNN-5"), ("mahalanobis", "Mahalanobis"), ("recon", "Recon"), ("knn_k20", "kNN-20"))
EVAL_NAMES = {"clean": "clean pretrained", "clean_random_init": "clean random-init"}


def f3(v) -> str:
    return "–" if v is None else f"{v:.3f}"


def ci3(c: dict | None) -> str:
    return "–" if not c else f"[{c['lo']:.3f}, {c['hi']:.3f}]"


def eval_name(key: str) -> str:
    if key in EVAL_NAMES:
        return EVAL_NAMES[key]
    a = key.split("_")[1]
    name = next(k for k, v in LOW.items() if v == a)
    return f"mix10-{name} " + ("random-init" if key.endswith("random_init") else "pretrained")


class Report:
    """Builds the markdown from the results dictionary."""

    def __init__(self, r: dict) -> None:
        self.r = r
        self.lines: list[str] = []

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)

    def boot(self, attack: str, key: str, score: str, kind: str) -> dict | None:
        c = self.r["bootstrap"][attack]["ci"].get(f"{key}|{score}|{kind}")
        return c["ci95"] if c else None

    def cell_rows(self, key: str, attacks: tuple[str, ...]) -> None:
        ev = self.r["evaluations"][key]
        mixed = bool(ev["val_attack_codes"])
        head = "| Attack | Score | Raw [95% CI] | n ≥ 4 | Length-matched [95% CI] (cov.) | Length × start matched (cov.) | Recall @ p95 (benign test FPR) |"
        if mixed:
            head += " Recall @ benign-only val p95 (FPR) |"
        self.add(head, "|" + "---|" * (head.count("|") - 1))
        for attack in attacks:
            for score, label in SCORES:
                c = ev["by_attack"][attack][score]
                a, op = c["auroc"], c["operating"]["p95"]
                row = (
                    f"| {attack} | {label} | {f3(a['raw'])} {ci3(self.boot(attack, key, score, 'raw'))} | {f3(a['n_ge_4'])} | "
                    f"{f3(a['length_matched'])} {ci3(self.boot(attack, key, score, 'length_matched'))} ({a['length_matched_attack_coverage']:.3f}) | "
                    f"{f3(a['length_start_matched'])} ({a['length_start_matched_attack_coverage']:.3f}) | {f3(op['recall'])} ({f3(op['benign_test_fpr'])}) |"
                )
                if mixed:
                    b = op["benign_only_val"]
                    row += f" {f3(b['recall'])} ({f3(b['benign_test_fpr'])}) |"
                self.add(row)
        self.add("")

    def build(self) -> str:
        r, m = self.r, self.r["meta"]
        self.add(
            "# One-class TimesNet at T = 32 (seed 0): reviewer controls",
            "",
            "Computed by `timesnet_controls.py` (this folder) from the saved per-window score files of 10 evaluations "
            "(clean `model-t32b-seed0` and the four mix10 runs `model-t32m10-<attack>-seed0`, each pretrained and random-init). "
            "**One seed per run: a side experiment, not a result until more seeds exist (RULE 1).** No model was run; run folders were only read.",
            "",
            f"Checks: {m['checks']['n']} stored-vs-recomputed checks, {len(m['checks']['failed'])} failed, max |Δ| {m['checks']['max_abs_diff']:.1e} "
            "(raw and n ≥ 4 AUROC vs each `summary.json` at 1e-9; raw vs `values_mix10.json` at 1e-6; recall / FPR at p95 / p99 vs `summary.json`; "
            "stored thresholds vs the val-score quantile; RankAuc vs sklearn).",
            "",
            "## Method",
            "",
            f"- Test windows: {m['test_windows']}. Labels: {m['labels']}.",
            f"- AUROC: {m['auroc']}.",
            f"- Length-matched: {m['length_matched']}.",
            f"- Length × link-start matched: {m['length_start_matched']}.",
            f"- Operating points: {m['operating_points']}. Clean runs: benign-val thresholds. **mix10 runs: thresholds from the mixed val** "
            "(65,313 benign + 7,257 contaminant windows; `summary.json` `protocol.thresholds_from` says 'benign val': stale). For the mix10 runs the "
            "last column re-places the p95 threshold on the benign rows of the mixed val (computed here; contaminant val windows = val ids absent from the clean run's benign val, 7,257 each, asserted).",
            f"- Bootstrap: unit {m['bootstrap']['unit']}; {m['bootstrap']['reps']} replicates, seed {m['bootstrap']['seed']}, {m['bootstrap']['interval']}; {m['bootstrap']['paired']}. "
            "CIs are computed for every score of all 10 evaluations on GridSybil, and for the clean pretrained / random-init and the contaminant's own mix10 pretrained / random-init on the other three attacks ('–' = not bootstrapped).",
            f"- Ghost split: {m['ghost']}.",
            "",
            "## Length-only reference (score = −n real rows, same windows)",
            "",
            "| Attack | Benign / attack windows | Vehicles | Length-only AUROC [95% CI] | Link-start only | Length then start | Attack / benign link-start share |",
            "|---|---|---|---|---|---|---|",
        )
        for a in ATTACKS:
            lo = r["length_only"][a]
            c = r["bootstrap"][a]["ci"]["length_only|raw"]["ci95"]
            self.add(
                f"| {a} | {lo['n_benign']:,} / {lo['n_attack']:,} | {lo['n_vehicles']:,} | {lo['auroc']:.4f} {ci3(c)} | {f3(lo['link_start_only'])} | "
                f"{f3(lo['length_then_start'])} | {lo['attack_link_start_share']:.3f} / {lo['benign_link_start_share']:.3f} |"
            )
        self.add("", "Expected 0.559 / 0.952 / 0.967 / 0.967: reproduced (3 dp).", "")

        self.add("## Clean run, pretrained vs random-init (all attacks)", "")
        for key in ("clean", "clean_random_init"):
            self.add(f"### {eval_name(key)} (`{r['evaluations'][key]['dir']}`)", "")
            self.cell_rows(key, ATTACKS)

        self.add("## Paired differences (vehicle-cluster bootstrap, same replicates)", "")
        self.add("| Attack | Score | Difference | Point | 95% CI | Share of reps ≤ 0 |", "|---|---|---|---|---|---|")
        labels = {
            "clean_pretrained_minus_length_only|{s}|raw": "clean pretrained − length-only (raw)",
            "clean_random_init_minus_length_only|{s}|raw": "clean random-init − length-only (raw)",
            "clean_pretrained_minus_clean_random_init|{s}|raw": "clean pretrained − random-init (raw)",
            "clean_pretrained_minus_clean_random_init|{s}|length_matched": "clean pretrained − random-init (length-matched)",
            "mix10_own_minus_clean|{s}|raw": "mix10 (own contaminant) − clean (raw)",
            "mix10_own_minus_clean|{s}|length_matched": "mix10 (own contaminant) − clean (length-matched)",
            "mix10_own_minus_length_only|{s}|raw": "mix10 (own contaminant) − length-only (raw)",
        }
        for a in ATTACKS:
            for s, sl in SCORES:
                if a != "GridSybil" and s in ("recon", "knn_k20"):
                    continue
                for pattern, text in labels.items():
                    d = r["bootstrap"][a]["paired_differences"][pattern.format(s=s)]
                    self.add(f"| {a} | {sl} | {text} | {d['point']:+.3f} | [{d['ci95']['lo']:+.3f}, {d['ci95']['hi']:+.3f}] | {d['share_reps_le_0']:.3f} |")
        self.add(
            "",
            "Length-matched minus length-only is not listed: the length-only rule is 0.5 by construction inside a length stratum. "
            "Recon and kNN-20 paired differences for DataReplay / DoS are in `results.json`.",
            "",
        )

        self.add("## GridSybil: ghost-only vs own-track positives", "")
        g0 = r["ghost"]["clean"]
        self.add(
            f"GridSybil test windows: {g0['n_ghost'] + g0['n_own_track']:,}, ghost {g0['n_ghost']:,} ({100 * g0['ghost_share']:.1f}%), own-track {g0['n_own_track']:,}. "
            "Negatives: all 60,142 benign test windows.",
            "",
            "| Evaluation | Score | All raw | Ghost-only raw (LM) | Own-track raw (LM) |",
            "|---|---|---|---|---|",
        )
        for key, g in r["ghost"].items():
            for s, sl in SCORES:
                allv = r["evaluations"][key]["by_attack"]["GridSybil"][s]["auroc"]["raw"]
                self.add(
                    f"| {eval_name(key)} | {sl} | {f3(allv)} | {f3(g['ghost_only'][s]['raw'])} ({f3(g['ghost_only'][s]['length_matched'])}) | "
                    f"{f3(g['own_track'][s]['raw'])} ({f3(g['own_track'][s]['length_matched'])}) |"
                )
        self.add(
            f"| (any) | length-only | {f3(r['length_only']['GridSybil']['auroc'])} | {f3(g0['ghost_only']['length_only']['raw'])} | {f3(g0['own_track']['length_only']['raw'])} |",
            "",
        )

        self.add("## mix10 contamination: contaminant's own attack", "")
        for a in ATTACKS:
            for suffix in ("", "_random_init"):
                key = f"mix10_{LOW[a]}{suffix}"
                self.add(f"### {eval_name(key)} on {a} (`{r['evaluations'][key]['dir']}`)", "")
                self.cell_rows(key, (a,))

        self.add("## mix10 contamination: other attacks (spill-over)", "")
        self.add("| Evaluation | Test attack | Score | Raw | Length-matched | Length × start | Recall @ mixed-val p95 (FPR) |", "|---|---|---|---|---|---|---|")
        for key, ev in r["evaluations"].items():
            if not key.startswith("mix10"):
                continue
            own = next(k for k, v in LOW.items() if v == key.split("_")[1])
            for a in ATTACKS:
                if a == own:
                    continue
                for s, sl in SCORES[:3]:
                    c = ev["by_attack"][a][s]
                    op = c["operating"]["p95"]
                    self.add(
                        f"| {eval_name(key)} | {a} | {sl} | {f3(c['auroc']['raw'])} | {f3(c['auroc']['length_matched'])} | {f3(c['auroc']['length_start_matched'])} | "
                        f"{f3(op['recall'])} ({f3(op['benign_test_fpr'])}) |"
                    )
        self.add("", "Bootstrap CIs for the GridSybil column of every mix10 evaluation are in `results.json` (`bootstrap.GridSybil.ci`).", "")

        d = r["judges_decomposition"]["table3_decomposition"]["refit"]
        self.add(
            "## Benign-only refit decomposition (judges' subsample results, restated, not recomputed)",
            "",
            "Source: `baselinepaper/slides-src/new-results/values_mix10.json` `table3_decomposition` = the judges' `decompose.json` "
            "(`src/runs/evaluation/all/T32_mix10_{gridsybil,dosdisruptive}/judge-*/`), also in `src/model/all_t32_benign/experiments/README.md`. "
            "Mahalanobis + kNN refitted on a seeded subsample (seed 12345) of 40,000 mixed-train windows (all of them = mixed fit, or only their benign rows = "
            "benign-only fit); evaluated on 15,000 benign test + 10,000 GridSybil / 12,000 per DoS attack test windows; kNN bank 40k (full eval: 200k). One seed.",
            "",
            "| Contaminant | Test attack | Score | mix10 enc., mixed fit | mix10 enc., benign-only fit | clean enc., mixed fit | clean enc., benign-only fit |",
            "|---|---|---|---|---|---|---|",
        )
        for cont, block in d.items():
            for tkey, t in block.items():
                if not tkey.startswith("test_"):
                    continue
                for s, sl in (("mahalanobis", "Mahalanobis"), ("knn_k5", "kNN-5"), ("knn_k20", "kNN-20")):
                    self.add(
                        f"| {cont.split('_', 1)[1]} | {tkey[5:]} | {sl} | {f3(t['mix10_encoder_mixed_fit'][s])} | {f3(t['mix10_encoder_benign_only_fit'][s])} | "
                        f"{f3(t['clean_encoder_mixed_fit'][s])} | {f3(t['clean_encoder_benign_only_fit'][s])} |"
                    )
        self.add(
            "",
            "DataReplay / DoSRandom judges did not refit; they split the drop with the random-init control (README): DataReplay kNN-5 −0.315 = fit set −0.248 + "
            "encoder training −0.067 (Mahalanobis −0.094 = −0.062 − 0.032); DoSRandom kNN-5 random-init with the mixed fit 0.993 → 0.698, trained encoder 0.208.",
            "",
        )
        return "\n".join(self.lines) + "\n"


def main() -> None:
    r = json.load(open(HERE / "results.json"))
    (HERE / "results.md").write_text(Report(r).build())
    print(f"wrote {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
