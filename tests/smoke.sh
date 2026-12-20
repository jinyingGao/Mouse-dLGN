#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
echo "Test directory: $work"
python -m tests.retina
python -m tests.weights networks/full_scale
python -m tests.make_example "$work/network"
python -m network_builder.triads "$work/network"
python -m tests.weights "$work/network"
mpiexec -n 2 python -m tests.mpi_transport
for n in 1 2; do
  mpiexec -n "$n" python -m dlgn.run "$work/network" "$work/network/input.h5" "$work/run$n" --duration 15 --mechanisms "${1:-components/mechanisms}"
done
python - "$work" <<'PY'
import json,sys,csv
from pathlib import Path
for n in [1,2]:
    folder=Path(sys.argv[1])/f'run{n}'
    assert json.loads((folder/'contact_audit.json').read_text()) == dict(nodes=2, retinal=2, local=1)
    s=json.loads((folder/'dendritic_transport_summary.json').read_text())
    assert s['expected_contacts']==s['active_receivers']==s['source_detectors']==1
    entries=[r for p in folder.glob('triad_audit_rank*.csv') for r in csv.DictReader(p.open())]
    assert len(entries)==1 and entries[0]['cross_rank']==str(n==2)
from dlgn.integrity import check
folder=Path(sys.argv[1])/'network'
from dlgn.contact_audit import compare, expected_counts
bad = list(expected_counts(folder).items())
bad[0][1][0] -= 1
bad[1][1][0] += 1
try:compare(folder, [bad])
except RuntimeError:print('PASS: displaced contact rejected despite unchanged total')
else:raise AssertionError('Incorrect target accepted')
with (folder/'approved_contact_allocation.csv').open('a') as f:f.write('\n')
try:check(folder)
except ValueError:print('PASS: inconsistent triad table rejected')
else:raise AssertionError('Stale table accepted')
PY
