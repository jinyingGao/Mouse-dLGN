"""Recreate the isolated RGC-to-RC example for Fig. 3D."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data")
ROOT = DATA.parents[2]
WEIGHTS = (0.4, 0.13, 0.1)


def simulate(mechanisms):
    from neuron import h
    from bmtk.simulator.bionet.nrn import load_neuron_modules
    from bmtk.simulator.bionet.default_setters.cell_models import aibs_perisomatic

    load_neuron_modules(str(mechanisms.resolve()), None)
    row = (
        pd.read_csv(ROOT / "networks/full_scale/lgn_node_types.csv", sep=" ")
        .set_index("node_type_id")
        .loc[1000]
    )
    components = ROOT / "components"
    cell = h.Biophys1(str(components / "morphologies" / row.morphology))
    aibs_perisomatic(
        cell,
        None,
        json.loads(
            (components / "biophysical_neuron_models" / row.dynamics_params).read_text()
        ),
    )
    for sec in cell.all:
        sec.nseg = 1 + 2 * int(sec.L / 40)
    soma = cell.soma[0]
    h.distance(0, 0.5, sec=soma)
    site = cell.dend[66](0.5)
    np.testing.assert_allclose(h.distance(site), 19.788481912106075, atol=1e-6)
    params = json.loads((components / "synaptic_models/AMPA_ExcToExc.json").read_text())
    syn = h.Exp2Syn(site)
    syn.tau1 = params["tau1"]
    syn.tau2 = params["tau2"]
    syn.e = params["erev"]
    link = h.NetCon(None, syn)
    times = np.loadtxt(DATA / "rgc_ms.txt")
    v = h.Vector().record(soma(0.5)._ref_v)
    h.dt = 0.1
    h.celsius = 34
    pc = h.ParallelContext()
    pc.set_maxstep(10)
    traces = {}
    for w in WEIGHTS:
        link.weight[0] = 0.0335 * w
        h.finitialize(-67)
        for time in times:
            link.event(time + 1.2)
        pc.psolve(2500)
        traces[str(w)] = np.array(v)
    return traces


def verify(traces):
    with np.load(DATA / "soma.npz") as saved:
        for w, num in zip(WEIGHTS, [5, 1, 0]):
            v = traces[str(w)]
            if v.shape != (25001,) or not np.isfinite(v).all():
                raise ValueError(w)
            peaks = np.flatnonzero((v[:-1] <= 0) & (v[1:] > 0)) + 1
            if len(peaks) != num:
                raise ValueError((w, peaks))
            err = np.max(abs(v - saved[str(w)]))
            print(w, peaks * 0.1, "ms, max voltage error", err, "mV")
            np.testing.assert_allclose(v, saved[str(w)], atol=0.001, rtol=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--mechanisms", type=Path, default=ROOT / "components/mechanisms")
    a = p.parse_args()
    traces = simulate(a.mechanisms)
    a.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(a.output / "soma.npz", **traces)
    verify(traces)
