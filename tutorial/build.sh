#!/usr/bin/env bash
# Build the tutorial figures and the five decks (overview, ED, purification, METTS, Lindblad).
# Auxiliary files go to _build/ (safe to delete); the PDFs are copied next to their sources.
# Generated plots are optional. A source-only checkout still builds the diagrams and decks.
# Needs pdflatex + latexmk (TeX Live with metropolis).
#   ./build.sh            figures and decks
#   ./build.sh decks      decks only
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p _build/figures
if [ "${1:-all}" != "decks" ]; then
  for f in figures/*.tex; do
    name=$(basename "$f" .tex)
    [ "$name" = figstyle ] && continue
    if [ "$name" = width_2d ] && [ ! -f ../experiments/2d/data/fig_cost_heisenberg_ancilla_chi128.dat ]; then
      echo "Skipping width_2d (no local width-scaling results)"
      continue
    fi
    (cd figures && latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=../_build/figures "$name.tex" > /dev/null)
    cp "_build/figures/$name.pdf" figures/
    echo "figure $name"
  done
fi
for deck in overview_tutorial ed_tutorial purification_tutorial metts_tutorial lindblad_tutorial; do
  latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=_build "$deck.tex" > /dev/null
  cp "_build/$deck.pdf" .
  pages=$(pdfinfo "$deck.pdf" | awk '/^Pages/ {print $2}')
  boxes=$(grep -c "Overfull\|Underfull" "_build/$deck.log" || true)
  echo "$deck: $pages pages, $boxes overfull/underfull boxes"
done
