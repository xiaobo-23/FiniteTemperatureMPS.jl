#!/usr/bin/env bash
# Build the benchmark plots from the tables in data/ (benchmarks/collect.jl writes them).
#   ./build.sh                 the default set: observables, errors, zscores of B5 (all methods)
#                              -> <plot>.pdf; width -> width.pdf; the B1 scans: dbeta of the
#                              --tag=grid scan -> dbeta_B1.pdf, truncation -> truncation_B1.pdf;
#                              z-scores of all cases: METTS -> zscores_all.pdf, typicality ->
#                              zscores_all_typicality.pdf
#   ./build.sh B6 ss_nn '$\langle \mathbf S_i\cdot\mathbf S_j\rangle$'
#                              the per-case plots for another case   ->  <plot>_B6.pdf
#                              (optional: the observable of the 4th panel and its label)
#   BENCHSCAN=grid ./build.sh B1   the dbeta plot of the scan run with --tag=grid
# Auxiliary files go to _build/. Needs pdflatex with pgfplots (TeX Live).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p _build
build() {  # build <source> <jobname> <preamble definitions>
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=_build -jobname="$2" "$3\input{$1.tex}" > /dev/null \
    || { echo "FAILED: $2 (see _build/$2.log)"; return 1; }
  cp "_build/$2.pdf" .
  boxes=$(grep -c "Overfull\|Underfull" "_build/$2.log" || true)
  echo "plot $2 ($boxes overfull/underfull boxes)"
}
floordef() {  # \benchfloor if the reference of case $1 has error bars (FTLM: W3, W4)
  local names
  names=$(sed -n '/^[^#]/{p;q}' "data/$1_reference.txt" 2>/dev/null || true)
  case " $names " in *" denergy "*) printf '%s' '\def\benchfloor{}' ;; esac
}
if [ $# -eq 0 ]; then
  for p in observables errors zscores width; do build "$p" "$p" "$(floordef B5)"; done
  build dbeta dbeta_B1 '\def\benchcase{B1}\def\benchscan{grid}'
  build truncation truncation_B1 '\def\benchcase{B1}'
  build zscores_all zscores_all ''
  [ -f data/zscores_typicality.txt ] && build zscores_all zscores_all_typicality '\def\benchmethod{typicality}'
else
  defs="\\def\\benchcase{$1}$(floordef "$1")"
  [ -n "${BENCHSCAN:-}" ] && defs="$defs\\def\\benchscan{$BENCHSCAN}"
  [ $# -ge 2 ] && defs="$defs\\def\\benchobs{$2}"
  [ $# -ge 3 ] && defs="$defs\\def\\benchobslabel{$3}"
  for p in observables errors dbeta truncation zscores; do build "$p" "${p}_$1" "$defs" || true; done
fi
