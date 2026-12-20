# S6 Figure · Single-cell responses

Run from the repository root.

```bash
python -m figures.s6.plot results/s6
```

This renders 54 archived simulation traces and recomputes rebound counts.
It does not rerun the current search or NEURON simulations. traces.npz
contains paired time (ms) and voltage (mV) arrays for nine configurations.
The X-like RC uses the corrected passive parameters (Ra 170 ohm cm,
Cm 0.7 microfarads per square centimeter). protocol.json lists step
onsets and current amplitudes in nA for the threshold and twice-threshold
traces and the target voltages and onsets for the rebound traces.

A aligns each threshold trace to its first action potential peak during
the 1,350 ms step. B shows a step of the same duration at twice threshold.
C compares a holding-only control with three 500 ms pulses targeting
−80, −90 and −100 mV. rebound.csv counts peaks in the first second
after release, using a minimum height of −20 mV and prominence of 20 mV.
The reference PDF uses Matplotlib 3.10.1.
