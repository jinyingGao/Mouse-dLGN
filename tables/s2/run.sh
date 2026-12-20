#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-outputs/table_s2}
case ${2:-archive} in
 archive) python -m tables.s2.build "$out" ;;
 simulate)
   for tid in 1100 1000 1200 2000 2100 2200 2300 2400 2500; do
     python -m tables.s2.simulate "$tid" "$out/spikes" --mechanisms "${MECHANISMS:-components/mechanisms}"
   done
   python -m tables.s2.build "$out" --spikes "$out/spikes" ;;
 *) echo 'Use archive or simulate' >&2; exit 2 ;;
esac
cd "$out"
for pass in 1 2; do
 pdflatex -halt-on-error -interaction=batchmode S2_Table.tex
done
