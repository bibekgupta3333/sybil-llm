import json

"""Regenerate supplemental tables from seed-level estimates."""

from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "figure-supplement.tex"
MARK = "% Single-message diagnostics"
s = DOC.read_text().split(MARK)[0].split(r"\end{document}")[0] + MARK + r"""
\newpage
\section*{Single messages and reference banks at $T=32$}
\subsection*{Can one message distinguish DoSRandom from benign traffic?}
All 177,476 DoSRandom singletons begin a link. Of 3,107 benign singletons, 2,606 begin a link and 501 end a longer link. Restricting both classes to link starts also fixes the interarrival convention used by ConvAE.

\begin{minipage}{\linewidth}\makeatletter\def\@captype{table}\makeatother
\centering
\begin{tabular}{llcc}
\toprule
Detector & Score & All singletons & Link starts only \\
\midrule
"""
df = pd.read_csv(HERE / "singleton.csv")
assert len(df) == 28 and not df.duplicated(["detector", "seed", "subset"]).any()
for key, label, score in [
    ("Physical", "Physical rule", "Maximum scaled magnitude"),
    ("Mahalanobis", "Gaussian", "Squared Mahalanobis distance"),
    ("IsolationForest", "Isolation Forest", "Negative sample score"),
    ("MLP-AE", "Shallow MLP", "Reconstruction MSE"),
    ("ConvAE", "One-class ConvAE", "Reconstruction MSE"),
]:
    row = [label, score]
    for subset, count in [("all", 3107), ("start", 2606)]:
        g = df[(df.detector == key) & (df.subset == subset)]
        assert g.benign.eq(count).all() and g.attack.eq(177476).all()
        assert sorted(g.seed) == ([-1] if key in ("Physical", "Mahalanobis") else list(range(4)))
        v = g.auroc
        row.append(f"{v.mean():.3f}" if len(v) == 1 else "$" + rf"{v.mean():.3f}\pm{v.std():.3f}$")
    s += " & ".join(row) + r" \\" + "\n"
s += r"""\bottomrule
\end{tabular}
\caption{DoSRandom singleton AUROC. Stochastic fits show mean and sample SD across seeds 0--3. Deterministic scores have one estimate. Both columns use the same fitted detectors.}
\end{minipage}

The four message baselines use 26,514 benign training singletons from the one-class split. They exclude interarrival time, padding, masks and identifiers. The physical rule takes the largest of range, claimed speed and claimed acceleration magnitude, each divided by its own benign training 99th percentile (406.36\,m, 16.40\,m/s and 4.50\,m/s$^2$). These are empirical scales.

The other three baselines use the 12 remaining standardized features. We estimate the Gaussian mean and covariance empirically. Isolation Forest uses 200 trees and 256 samples per tree. The MLP reconstructs the input through four ReLU units and a linear output (Adam, batch 256, at most 100 epochs). ConvAE uses the original full-window training and saved scores. These comparisons test whether instantaneous features suffice for high AUROC. They do not isolate architecture or identify which features ConvAE uses.

\subsection*{Does the bank effect persist within query lengths?}
\begin{minipage}{\linewidth}\makeatletter\def\@captype{table}\makeatother
\centering
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{2}{c}{Raw} & \multicolumn{2}{c}{Length matched} & \multicolumn{2}{c}{Singleton only}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Encoder & Attack & Benign & Mixed & Benign & Mixed & Benign & Mixed\\
"""
b = pd.read_csv(HERE / "banks.csv")
assert len(b) == 32 and b.supported.eq(b.positives).all()
for encoder, label in [("mixed", "Mix10"), ("clean", "Clean")]:
    s += "\\midrule\n"
    for attack in ["GridSybil", "DataReplay", "DoSRandom", "DoSDisruptive"]:
        g = b[(b.attack == attack.lower()) & (b.encoder == encoder)]
        row = [label, attack]
        for metric in ["raw", "matched", "singleton"]:
            p = g.pivot(index="seed", columns="bank", values=metric)
            assert list(p.index) == [1, 2] and p.notna().all().all()
            if metric == "matched":
                assert (p.clean > p.mixed).all()
            row.extend(f"{p[k].mean():.3f}" for k in ["clean", "mixed"])
        s += " & ".join(row) + r" \\" + "\n"
s += r"""\bottomrule
\end{tabular}
\caption{Mean cosine kNN-5 AUROC over seeds 1 and 2. Each pair of columns changes only the 200,000-window bank for a fixed encoder and test set. Mixed banks contain 10\% attack windows.}
\end{minipage}

For each seed, we compare attack and benign queries of equal real message count, then weight each stratum by its attack count as in Eq.~(1). All attack queries have support. Each seed favors the benign bank on all four attacks after matching. The singleton columns restrict both classes to one message. Query matching leaves the bank length distributions unchanged, so reference length and padding may still influence neighbor selection. The intervals in Table S2 apply only to raw differences.
\subsection*{DoSRandom singletons at fixed false-positive budgets}
\begin{minipage}{\linewidth}\makeatletter\def\@captype{table}\makeatother
\centering
\begin{tabular}{lccccc}
\toprule
 & & & \multicolumn{3}{c}{Maximum recall at false-positive cap}\\
\cmidrule(lr){4-6}
Score & AUROC & AP & 0.1\% & 1\% & 5\%\\
\midrule
"""
op = pd.read_csv(HERE / "operating.csv")
ci = json.loads((HERE / "paired.json").read_text())
assert list(op.seed) == [-1, 0, 1, 2, 3]
cols = ["auroc", "ap", "recall_1permil", "recall_10permil", "recall_50permil"]
for k, n in [(1, 3), (10, 31), (50, 155)]:
    assert (op[f"fpr_{k}permil"] * 3107 - n).abs().max() < 1e-9
for name, row in [("Physical rule", op.iloc[0]), ("ConvAE mean", op.iloc[1:][cols].mean())] + [
    (f"ConvAE seed {i}", op.iloc[i + 1]) for i in range(4)
]:
    s += name + " & " + " & ".join(f"{row[c]:.4f}" for c in cols) + r" \\" + "\n"
s += r"""\bottomrule
\end{tabular}
\caption{Retrospective thresholds keep ties intact. The caps permit 3, 31 and 155 false positives among 3,107 benign singletons. Attack prevalence is 98.3\%, so even a constant score has high average precision (AP). Each seed uses its own threshold.}
\end{minipage}

"""
s += rf"""ConvAE minus physical-rule AUROC is {ci['convae_minus_physical']:.4f} (95\% interval $[{ci['lo']:.4f},{ci['hi']:.4f}]$). We resampled {ci['senders']} period--sender keys jointly across scores in 1,000 draws, averaging ConvAE AUROC across fitted seeds within each draw. The interval does not establish equivalence. We proposed the rule after inspecting earlier results. Only benign training data entered its normalization.
\end{{document}}
"""
DOC.write_text(s)
