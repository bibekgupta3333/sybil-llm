# Figures for When Does Reconstruction Detect a Sybil?

Open contact-sheet.png for an overview. The paper uses Figures 1 to 4. The separate supplement contains Figures 5 to 7 and Tables S1 through S5. The tables preserve the full rotating-attack comparison and the encoder-by-bank experiment that Figures 3 and 4 summarize.

## Rebuild

From this directory run `python3 -m pip install -r requirements.txt` in a virtual environment, then `python3 -B source/render.py`. The included CSV files suffice. No GPU, network access or model files are needed to render. The renderer checks text boundaries and collisions at print size.

Use the PDF files for typesetting. The SVG files retain editable text in DejaVu Sans. PNG files are rendered at 600 dpi. The tex directory contains independent LaTeX floats with captions and alternative text. Put the figures directory beside main.tex and use graphicx and the FLAIRS accessibility package. For other classes without accessibility support, define `\providecommand{\alt}[1]{}` in the preamble. Keep Figure 1 at 3.3 inches and the others at 6.9 inches for 8 pt or larger labels.

## Evidence

| Figure | Inputs and interpretation |
|---|---|
| 1 | Programmatic illustration in source/mechanisms.py. Positions, pseudonyms and message arrows are schematic. |
| 2 | Model and evaluation diagram in source/mechanisms.py. Cell colors, feature maps and points illustrate tensor structure and scoring. Physical sender identity is privileged grouping information. |
| 3 | 03_lengths.csv records counts at every integer length, checked against the saved masks. 03_conditional.csv contains four one-class ConvAE seeds. Matching weights each supported stratum by attack count. The DoS curves nearly coincide. |
| 4 | 04_banks.csv uses analysis/revision5/banks.csv for raw gains and analysis/single_message/banks.csv for query-length-matched gains. Intervals apply to raw gains only. The paired sender-bootstrap intervals condition on seeds 1 and 2. The change is computed before rounding. The cartoon uses the same query and replaces three of 30 illustrative points. Its five connections show geometric neighbors in the sketch. The actual experiment uses cosine similarity in 128 dimensions and 200,000 references. |
| 5 | 05_operating.csv combines the revision4 operating summary, the original score audit and Mix10 windows.csv. Recall is retrospective with tied scores kept together. The length score has no fitted seeds. Both leading AUROCs round to 0.967. |
| 6 | 06_tracks.csv joins predictions to ghost flags by saved window ID. The supervised and one-class evaluations have different negative populations. Compare endpoints within a row. |
| 7 | 07_prefixes.csv combines values_baselines.json and experiments/controls/per_seed.csv. The original design uses four seeds and many windows per link. The paired design uses three seeds and one initial prefix per link. |

For an independent extraction in a copy of the original experiment workspace, run `python3 -B source/extract.py /path/to/experiment-root`. This requires the archived score files, caches and manifests in their original locations and regenerates the six figure CSVs. The portable archive contains the plotted data and code only. No test identities, raw messages or model checkpoints are packaged.
