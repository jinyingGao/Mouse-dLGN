"""Exercise the patched BMTK connection builder with a remote source lacking population."""

from pathlib import Path
from types import SimpleNamespace
import tempfile, numpy as np
from mpi4py import MPI
from neuron import h
from bmtk.simulator.bionet.biocell import BioCell
from dlgn.transport import DendriticTransport

h.nrnmpi_init()
h.load_file("stdrun.hoc")
comm = MPI.COMM_WORLD
assert comm.size == 2
pc = h.ParallelContext()


class Morph:
    def find_sections(self, *args, **kwargs):
        return np.array([0]), np.array([1.0])


class Edge:
    nsyns = 1
    edge_type_id = 103
    target_sections = ["basal"]
    target_distance = [0, 50]
    source_sections = ["basal"]
    source_distance = [0, 700]

    def __getitem__(self, key):
        return {"delay": 0.5}[key]

    def load_synapses(self, x, sec):
        syn = h.Exp2Syn(sec(x))
        syn.tau1 = 0.7
        syn.tau2 = 4.2
        syn.e = -80
        return syn


sec = h.Section(name="dend")
sec.L = 10
sec.diam = 10
sec.insert("pas")
sec.e_pas = -65
sec.g_pas = 0.001
secs = np.empty(1, dtype=object)
secs[0] = sec
cell = SimpleNamespace(
    node_id=comm.rank + 1,
    morphology=Morph(),
    _secs=secs,
    prng=np.random.RandomState(1),
    _synapses=[],
    _edge_type_ids=[],
    netcons=[],
    _connections=[],
)
cell.morphology.seg_props = SimpleNamespace(x=np.array([0.5]))
cell.connections = lambda: cell._connections
transport = DendriticTransport(comm, records=[(1, 2, 103, 1), (1, 1, 103, 1)])
transport.install()
if True:
    BioCell._set_connections(cell, Edge(), SimpleNamespace(node_id=1), np.array([0.01]))
    assert len(cell._connections) == 1
out = Path(tempfile.mkdtemp()) if comm.rank == 0 else None
out = comm.bcast(out, root=0)
out.mkdir(exist_ok=True)
transport.finalize([cell], out)
if comm.rank == 0:
    assert cell._connections[0]._connector.srcgid() >= 200000000
    local_g = h.Vector().record(cell._connections[0]._syn._ref_g)
    clamp = h.SEClamp(sec(0.5))
    clamp.rs = 0.001
    clamp.dur1 = 5
    clamp.amp1 = -65
    clamp.dur2 = 2
    clamp.amp2 = 0
    clamp.dur3 = 8
    clamp.amp3 = -65
else:
    c = cell._connections[0]
    v = h.Vector().record(c._syn._ref_g)
    assert hasattr(c, "_dend_site")
    assert c._dend_site["source_rank"] == 0
pc.set_maxstep(0.5)
h.dt = 0.025
h.finitialize(-65)
pc.psolve(15)
if comm.rank == 0:
    assert max(local_g) > 0
    print("PASS: same-rank dendritic event", flush=True)
if comm.rank == 1:
    assert max(v) > 0
    print(
        "PASS: actual BMTK builder retained remote dendritic contact and delivered local-voltage event, peak g="
        + str(max(v)),
        flush=True,
    )
comm.Barrier()
pc.done()
