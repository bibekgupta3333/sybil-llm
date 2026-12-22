# FLAIRS-40 review draft

Use [submission.pdf](submission.pdf) for review. The named Gupta.pdf is an older internal preview. Keep the named preview out of the anonymous submission. The [offline supplement](supplement.html) is separate from the PDF and contains 13 checked CSV downloads. Only include it if the venue permits it. [Overleaf ZIP](flairs-overleaf.zip) contains only the source, bibliography, official style files and cited figure.

The [FLAIRS-40 call](https://easychair.org/cfp/FLAIRS-40) links to the [author kit](https://drive.google.com/file/d/1MZDlUkHPxAUVe4nenFm0_FoOtJPLNqsh/view). The sample has a 2026 filename. Both style files matched the downloaded kit byte for byte. The official style prints the build year automatically. Kit SHA-256 is 5a9fc4d63e9f065a1c3090510114cfdfa45fb6cf45135fe064498dadf30d1f09.

Run `bash baselinepaper/08-flairs/build.sh` with TeX Live 2023, pdfLaTeX, BibTeX, accessibility 2.0.3 and zip. Select TeX Live 2023 for Overleaf if available. The latest local TeX Live distribution lacked accessibility. The temporary local installation was under /private/tmp/flairs40work/historic/texlive/bin/universal-darwin. The official accessibility package emits language and caption notices. The PDF is tagged, but no formal accessibility certification was performed.

The paper ends on page six. References span pages six and seven. The ZIP rebuilt with identical extracted text. Final checks covered all seven rendered pages, anonymous text and author metadata, US Letter, 16 embedded fonts, no Type 3 fonts, no overfull boxes, no unresolved references and no PDF reader syntax warnings. See [audit and internal review](analysis/revision4/submission-audit.md).

Author approval and EasyChair registration/submission are separate. No submission was made.

The [Review 5 and 6 analyses](analysis/revision5/README.md) cover paired intervals, transfer, fold sensitivity and the period-specific singleton rate. The [overlap audit](analysis/revision5/overlap.csv) confirms zero training and validation overlap for both supervised models after restricting transfer evaluation to jointly held-out senders.
