#!/usr/bin/env bash
# Build the report PDF (pdflatex + bibtex), failing fast on errors.
set -e
cd "$(dirname "$0")"
run() { timeout 120 pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 || { grep -A3 "^!" main.log | head -20; exit 1; }; }
run; bibtex main > /dev/null; run; run
grep -E "Overfull|undefined|multiply" main.log | head -20 || true
pdfinfo main.pdf | grep Pages
