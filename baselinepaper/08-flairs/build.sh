#!/usr/bin/env bash
# Use pdfLaTeX with the official FLAIRS-40 style and accessibility package.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-blind}" in
    blind) source_dir=. ;;
    named) source_dir=flairs-overleaf ;;
    supplement) source_dir=. ;;
    *) echo "Usage: bash build.sh [blind|named|supplement]" >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/figures/pdf"
if [[ "${1:-blind}" == supplement ]]; then
    cp figure-supplement.tex "$tmp/main.tex"
    cp figures/pdf/0[5-7]*.pdf "$tmp/figures/pdf/"
    (
        cd "$tmp"
        for pass in 1 2; do
            pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex > engine.log || {
                tail -25 engine.log
                exit 1
            }
        done
        if grep -E 'Overfull|undefined references|multiply defined|Rerun to get cross-references' main.log; then
            exit 1
        fi
        zip -q -X supplement.zip main.tex figures/pdf/*.pdf
    )
    cp "$tmp/main.pdf" figure-supplement.pdf
    cp "$tmp/supplement.zip" figure-supplement-overleaf.zip
    exit 0
fi
cp "$source_dir"/{main.tex,references.bib,flairs.sty,flairs.bst} "$tmp/"
cp "$source_dir"/figures/pdf/{01_attacks,02_architecture,03_length,04_bank}.pdf "$tmp/figures/pdf/"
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
    zip -q -X submission.zip main.tex references.bib flairs.sty flairs.bst figures/pdf/*.pdf
)
if [[ "$source_dir" == . ]]; then
    cp "$tmp/main.pdf" submission.pdf
    cp "$tmp/main.pdf" blind.pdf
    cp "$tmp/submission.zip" blind-overleaf.zip
else
    cp "$tmp/main.pdf" named.pdf
    cp "$tmp/submission.zip" named-overleaf.zip
    cp "$tmp/submission.zip" flairs-overleaf.zip
fi
