#!/usr/bin/env bash
# Local preview build with tectonic (no pdfLaTeX on the Mac). The FLAIRS style needs pdfLaTeX (accessibility package,
# \pdfpagewidth, \pdfinfo), so this compiles a temp copy with those lines disabled; the files here stay unmodified
# for submission (Overleaf, compiler pdfLaTeX). Output: Gupta.pdf (FLAIRS asks for the last name as file name). The preview adds OT1 fontenc so XeTeX uses Times like pdfLaTeX.
set -euo pipefail
cd "$(dirname "$0")"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp -R main.tex flairs.sty flairs.bst references.bib figures "$TMP/"
sed -i.bak 's/^\\usepackage\[tagged, highstructure\]{accessibility}/%&/' "$TMP/flairs.sty"
sed -i.bak -e 's/^\\setlength{\\pdfpage/%&/' -e 's/^\\pdfinfo{/\\iffalse{/' -e 's/^\/Keywords (.*)}$/&\\fi/' -e 's/^\\usepackage{times}/\\usepackage[OT1]{fontenc}&/' "$TMP/main.tex"
(cd "$TMP" && tectonic -X compile main.tex 2>&1 | grep -E "error|Overfull" || true)
cp "$TMP/main.pdf" Gupta.pdf
echo "built Gupta.pdf"
