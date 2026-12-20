#!/usr/bin/env bash
# One independent pretraining run, then six classification runs.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "Usage: bash run_seed.sh SEED" >&2
  exit 2
fi
seed=$1
here=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python}
runs=${RUNS:-runs}
data=${DATA:-data}
devices=${DEVICES:-1}
if [[ $seed == 0 && -z ${DEVICES:-} ]]; then devices=2; fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
dir="$runs/seed_$seed"
mkdir -p "$dir"
exec 9>>"$dir/run.lock"
flock -n 9 || { echo "Seed $seed is already running" >&2; exit 1; }
if [[ ! -s $dir/shape/backbone.pt ]]; then
  "$py" "$here/pretrain.py" --seed "$seed" --devices "$devices" --runs "$runs" \
    --images "$data/shape"
fi
for ds in cifar10 mnist imagenet100; do
  for group in baseline pretrained; do
    csv="$dir/$ds/$group.csv"
    if [[ -e "$csv" ]]; then
      "$py" - "$csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
if ([int(r["epoch"]) for r in rows] != list(range(1, 101))
        or not all(0 <= float(r["test_acc"]) <= 1 for r in rows)):
    sys.exit("Incomplete run. Move the partial CSV aside before restarting: " + sys.argv[1])
PY
      continue
    fi
    "$py" "$here/classify.py" --seed "$seed" --runs "$runs" \
      --dataset "$ds" --condition "$group" --root "$data/$ds"
  done
done
