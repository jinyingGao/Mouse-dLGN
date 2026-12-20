#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-outputs/figure1}
mode=${2:-archive}
case "$mode" in
    archive) data=figures/figure1/recordings ;;
    simulate) data="$out/cells" ;;
    *) echo 'Use archive or simulate' >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
if [[ $mode == simulate ]]; then
    python -m figures.figure1.simulate "$data" --mechanisms "${MECHANISMS:-components/mechanisms}"
fi
python -m figures.figure1.population "$out"
python -m figures.figure1.plot "$out" --data "$data"
python -m figures.figure1.verify "$out" --data "$data"
