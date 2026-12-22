#!/usr/bin/env bash
# Use pdfLaTeX with the official FLAIRS-40 style and accessibility package.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/figures"
cp main.tex references.bib flairs.sty flairs.bst "$tmp/"
cp figures/length_confound.pdf "$tmp/figures/"
(
    cd "$tmp"
    compile() {
        pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex > engine.log || {
            tail -25 engine.log
            exit 1
        }
    }
    compile
    bibtex main
    compile
    compile
    compile
    if grep -E 'Overfull|undefined (references|citations)|multiply defined|Rerun to get cross-references' main.log; then
        exit 1
    fi
    grep -E 'Warning|Output written' main.log || true
    zip -q -X submission.zip main.tex references.bib flairs.sty flairs.bst figures/length_confound.pdf
)
cp "$tmp/main.pdf" submission.pdf
cp "$tmp/submission.zip" flairs-overleaf.zip
cp main.tex references.bib flairs.sty flairs.bst flairs-overleaf/
cp figures/length_confound.pdf flairs-overleaf/figures/
