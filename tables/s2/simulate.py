"""Simulate firing gain and adaptation for one S2 configuration."""

from figures.figure1.simulate import ROOT, h, load_neuron_modules, aibs_perisomatic
from scipy.signal import find_peaks
import argparse, json, numpy as np, pandas as pd
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tid", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--mechanisms", type=Path, default=ROOT / "components/mechanisms")
    args = p.parse_args()
    load_neuron_modules(str(args.mechanisms.resolve()), None)
    row = (
        pd.read_csv(ROOT / "networks/full_scale/lgn_node_types.csv", sep=" ")
        .set_index("node_type_id")
        .loc[args.tid]
    )
    c = h.Biophys1(str(ROOT / "components/morphologies" / row.morphology))
    aibs_perisomatic(
        c,
        None,
        json.loads(
            (
                ROOT / "components/biophysical_neuron_models" / row.dynamics_params
            ).read_text()
        ),
    )
    for sec in c.all:
        sec.nseg = 1 + 2 * int(sec.L / 40)
    rc = args.tid < 2000
    soma = c.soma[0](0.5)
    step = h.IClamp(soma)
    step.delay = 1e9
    step.dur = 500 if rc else 900
    h.dt = 0.025
    h.celsius = 34 if rc else 36
    h("proc advance() { fadvance() }")
    t = h.Vector().record(h._ref_t)
    v = h.Vector().record(soma._ref_v)
    h.finitialize(-64)
    h.continuerun(5000)
    state = h.SaveState()
    state.save()
    spikes = {}

    def run(pa):
        state.restore()
        step.delay = 5200
        step.amp = pa / 1000
        h.frecord_init()
        h.continuerun(5200 + step.dur + 20)
        volts = np.array(v)
        j = find_peaks(volts, height=-20, prominence=20)[0]
        times = np.array(t)[j] - 5200
        # The revised X-like run used discrete peaks. Other runs used quadratic interpolation.
        if args.tid != 1100:
            den = volts[j - 1] - 2 * volts[j] + volts[j + 1]
            times += (
                np.clip(0.5 * (volts[j - 1] - volts[j + 1]) / den, -0.5, 0.5) * h.dt
            )
        spikes[str(float(pa))] = times[(times >= 0) & (times < step.dur)].tolist()

    currents = json.loads(Path(__file__).with_name("responses.json").read_text())[
        str(args.tid)
    ]["currents_pA"]
    adaptation = 320 if rc else 70
    for pa in sorted(set(currents + [adaptation])):
        run(pa)
    result = dict(
        currents_pA=currents,
        counts=[len(spikes[str(float(a))]) for a in currents],
        adaptation_peaks_ms=spikes[str(float(adaptation))],
    )
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / f"{args.tid}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
