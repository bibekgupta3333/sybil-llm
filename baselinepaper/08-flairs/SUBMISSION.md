# FLAIRS-40 review draft

Use [submission.pdf](submission.pdf) for review. The named Gupta.pdf is an older internal preview. Keep the named preview out of the anonymous submission. The [offline supplement](supplement.html) is separate from the PDF and contains 13 checked CSV downloads. Only include it if the venue permits it. [Overleaf ZIP](flairs-overleaf.zip) contains only the source, bibliography, official style files and four cited figures. Use [blind-overleaf.zip](blind-overleaf.zip) for anonymous source.

The [FLAIRS-40 call](https://easychair.org/cfp/FLAIRS-40) links to the [author kit](https://drive.google.com/file/d/1MZDlUkHPxAUVe4nenFm0_FoOtJPLNqsh/view). The sample has a 2026 filename. Both style files matched the downloaded kit byte for byte. The official style prints the build year automatically. Kit SHA-256 is 5a9fc4d63e9f065a1c3090510114cfdfa45fb6cf45135fe064498dadf30d1f09.

Build from the repository root with TeX Live 2023, pdfLaTeX, BibTeX, accessibility 2.0.3 and zip. Select TeX Live 2023 in Overleaf if available.

- `bash baselinepaper/08-flairs/build.sh blind` uses `main.tex` and creates `submission.pdf`, `blind.pdf` and `blind-overleaf.zip`.
- `bash baselinepaper/08-flairs/build.sh named` uses `flairs-overleaf/main.tex` and creates `named.pdf`, `named-overleaf.zip` and `flairs-overleaf.zip`. These files contain author details.
- Run `bash baselinepaper/08-flairs/build.sh supplement` for [supplementary figures and tables](figure-supplement.pdf) and the standalone [supplement source](figure-supplement-overleaf.zip). Check venue rules before attaching either supplement.
- See [figure sources](figures/README.md) for the seven-figure rebuild. After rendering, copy the first four PDFs from `figures/pdf/` into `flairs-overleaf/figures/pdf/` before rebuilding the named version.

The official accessibility package emits language and caption notices. The PDF is tagged, but no formal accessibility certification was performed.

The paper ends on page six. References span pages six and seven. The ZIP rebuilt with identical extracted text. Final checks covered all seven rendered pages, anonymous text and author metadata, US Letter, embedded fonts, no Type 3 fonts, no overfull boxes, no unresolved references and no PDF reader syntax warnings. See [audit and internal review](analysis/revision4/submission-audit.md).

Author approval and EasyChair registration/submission are separate. No submission was made.

The [Review 5 and 6 analyses](analysis/revision5/README.md) cover paired intervals, transfer, fold sensitivity and the period-specific singleton rate. The [overlap audit](analysis/revision5/overlap.csv) confirms zero training and validation overlap for both supervised models after restricting transfer evaluation to jointly held-out senders.

## Submission rules checked on 2026-12-21

The [official FLAIRS-40 call](https://easychair.org/cfp/FLAIRS-40) specifies double-blind PDF review, six pages excluding references for full submissions and a seven-page publication limit. An appendix may follow the references for review. Reviewers may skip it and accepted papers must omit it from the final version.

The public call does not confirm separate HTML uploads, supplementary links or a separate appendix page allowance. We did not inspect authenticated upload fields. Keep the HTML offline unless the venue confirms support. Page 6 describes prepared materials without implying an attached supplement. Keep identifying repository links out of the anonymous paper.

## Changes after the internal review

The abstract now reports residual trajectory overlap and the need for physical sender IDs. Page 6 identifies the models still untested under receiver-only grouping. Table 4 presents the mean within-fold diagnostic recall first alongside pooled recall at 1% FPR. The complete pooled diagnostic results remain in the offline supplement.

## Independent internal review of bcfd00e

An independent AI reviewer read the seven-page PDF and its seven tables. This working assessment for the authors found no material numerical contradiction. It did not reproduce training or independently validate raw scores. The reviewer recommended minor revisions. This is an internal assessment and carries no conference decision.

- **Pages 1, 2 and 6.** Qualify sender disjointness in the abstract. Similar tracks across scenarios still affect 2.4% of benign one-class and 3.5% of mixed test windows. Removing flagged tracks changed audited GridSybil AUROCs by at most 0.005.
- **Pages 1 and 6.** Surface the use of physical sender information earlier. Receiver-only results cover two ConvAE configurations. Clean TimesNet and one-class ConvAE lack this evaluation.
- **Table 4.** The caption discloses the pooling artifact. Prefer within-fold recall when discussing the supervised diagnostic. Pooled metadata recall of 0.176 on DoSRandom becomes zero within each fold. Neither diagnostic estimates deployed performance. Include attack prevalence when comparing average precision.
- **Pages 5–6.** Highlight the supervised transfer reversal on the common cohort (0.726 versus 0.322 AUROC). Limit bank attribution to the two fitted seeds and tested contamination setting. The separate 1% pilot uses a smaller bank and stays outside the manuscript.

## Anonymous artifact access

The code snapshot opened without login. The replacement [anonymous dataset](https://anonymous-hf.com/a/ybn9ffpbpd07/) opened without login, including the README and file listing. The code snapshot masks the owner, so the blind PDF links directly to the dataset and omits the automatic download command. The snapshot did not serve the new operating script. The separate revision-results.zip includes aggregate inputs for Tables S3 through S5 and figure-supplement.pdf. It does not contain private window scores.
