"""Run one frozen dLGN network with an RGC spike input."""

import argparse, random
from pathlib import Path
import h5py, numpy as np
from mpi4py import MPI
from neuron import h
from bmtk.simulator import bionet
from .adapter import install
from .contact_audit import audit
from .integrity import check
from .transport import DendriticTransport
from .triad_pairing import apply_triad_pairing


def run():
    p = argparse.ArgumentParser()
    p.add_argument("network", type=Path)
    p.add_argument("spikes", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--mechanisms", type=Path, default=Path("components/mechanisms"))
    args = p.parse_args()
    comm = MPI.COMM_WORLD
    h.nrnmpi_init()
    pc = h.ParallelContext()
    if (int(pc.nhost()), int(pc.id())) != (comm.size, comm.rank):
        raise RuntimeError(
            "NEURON and mpi4py disagree on MPI ranks. Use the same MPI library "
            "for both, and set MPI_LIB_NRN_PATH to the shared library if needed."
        )
    folder = args.network.resolve()
    out = args.output.resolve()
    if comm.rank == 0:
        check(folder)
        out.mkdir(parents=True, exist_ok=False)
    comm.Barrier()
    root = Path(__file__).resolve().parents[1] / "components"
    components = {
        k + "_dir": str(root / k)
        for k in ("morphologies", "biophysical_neuron_models", "synaptic_models")
    }
    components["mechanisms_dir"] = str(args.mechanisms.resolve())
    nodes = []
    edges = []
    for name in ("rgc", "lgn"):
        nodes.append(
            dict(
                nodes_file=str(folder / (name + "_nodes.h5")),
                node_types_file=str(folder / (name + "_node_types.csv")),
            )
        )
        edges.append(
            dict(
                edges_file=str(folder / (name + "_lgn_edges.h5")),
                edge_types_file=str(folder / (name + "_lgn_edge_types.csv")),
            )
        )
    cfg = dict(
        target_simulator="NEURON",
        components=components,
        networks=dict(nodes=nodes, edges=edges),
        run=dict(
            tstart=0.0,
            tstop=args.duration,
            dt=0.1,
            dL=20.0,
            spike_threshold=-15.0,
            nsteps_block=5000,
            overwrite_output_dir=True,
        ),
        conditions=dict(celsius=34.0, v_init=-64.0),
        inputs=dict(
            rgc_spikes=dict(
                input_type="spikes",
                module="h5",
                input_file=str(args.spikes.resolve()),
                node_set="rgc",
            )
        ),
        output=dict(
            output_dir=str(out / "build"),
            overwrite_output_dir=True,
            spikes_file="unused_build_spikes.h5",
        ),
    )
    transport = DendriticTransport(
        comm, folder / "lgn_lgn_edges.h5", folder / "lgn_lgn_edge_types.csv"
    )
    install(transport, folder)
    random.seed(7112026 + comm.rank)
    np.random.seed(7112026 + comm.rank)
    conf = bionet.Config.from_dict(cfg)
    conf.build_env()
    net = bionet.BioNetwork.from_config(conf)
    sim = bionet.BioSimulator.from_config(conf, network=net, set_recordings=False)
    cells = list(net.get_local_cells().values())
    transport.finalize(cells, out)
    retained = apply_triad_pairing(
        net, cells, folder / "approved_contact_allocation.csv", out, comm
    )
    summary = audit(folder, cells, out, comm)
    actual = summary["retinal"] + summary["local"]
    pc.nthread(1)
    pc.set_maxstep(0.5)
    times = h.Vector()
    ids = h.Vector()
    pc.spike_record(-1, times, ids)
    h.dt = 0.1
    h.celsius = 34.0
    h.finitialize(-64)
    pc.psolve(args.duration)
    lookup = {int(c.gid): int(c.node_id) for c in cells}
    mask = np.array([int(i) in lookup for i in ids], dtype=bool)
    with h5py.File(out / f"rank{comm.rank:03d}.h5", "w") as f:
        f["spike_times_ms"] = np.asarray(times.to_python())[mask]
        f["node_ids"] = np.asarray(
            [lookup[int(i)] for i in ids if int(i) in lookup], dtype=int
        )
    comm.Barrier()
    if comm.rank == 0:
        print("Complete. Active contacts:", actual)
    pc.done()


if __name__ == "__main__":
    try:
        run()
    except Exception:
        import traceback

        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
