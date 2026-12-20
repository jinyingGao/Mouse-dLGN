"""Single-cell current steps for Fig. 1C-H."""

from pathlib import Path
import argparse, json
import pandas as pd
import numpy as np
from neuron import h
from bmtk.simulator.bionet.nrn import load_neuron_modules
from bmtk.simulator.bionet.default_setters.cell_models import aibs_perisomatic

ROOT = Path(__file__).resolve().parents[2]
from .protocol import TYPES, STEPS, FI


def simulate(row, steps):
    c = h.Biophys1(str(ROOT / "components/morphologies" / row.morphology))
    params = json.loads(
        (
            ROOT / "components/biophysical_neuron_models" / row.dynamics_params
        ).read_text()
    )
    aibs_perisomatic(c, None, params)
    for sec in c.all:
        sec.nseg = 1 + 2 * int(sec.L / 40)
    soma = c.soma[0]
    stim = h.IClamp(soma(0.5))
    stim.delay = 200
    stim.dur = 1000
    detector = h.NetCon(soma(0.5)._ref_v, None, sec=soma)
    detector.threshold = -20
    times = h.Vector()
    detector.record(times)
    voltage = h.Vector().record(soma(0.5)._ref_v)
    h.dt = 0.1
    h.celsius = 34
    result = {}
    for pa in steps:
        stim.amp = pa / 1000
        h.finitialize(-64)
        for _ in range(15000):
            h.fadvance()
        result["v" + str(pa)] = np.array(voltage)[1:]
        result["t" + str(pa)] = np.array(times.to_python())
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--type-id", type=int, choices=sum(TYPES, []))
    p.add_argument("--mechanisms", type=Path, default=ROOT / "components/mechanisms")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    load_neuron_modules(str(args.mechanisms.resolve()), None)
    table = pd.read_csv(
        ROOT / "networks/full_scale/lgn_node_types.csv", sep=" "
    ).set_index("node_type_id")
    for i, group in enumerate(TYPES):
        for tid in group:
            if args.type_id is not None and tid != args.type_id:
                continue
            print(tid, flush=True)
            result = simulate(table.loc[tid], sorted(set(STEPS[i] + FI[i])))
            np.savez(args.output / f"{tid}.npz", **result)


if __name__ == "__main__":
    main()
