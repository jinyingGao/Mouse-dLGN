# Figure 3C–D

Run from the project root. The first command reads the saved somatic voltage traces. The next two commands independently simulate the three conditions and plot the result. Simulation requires the compiled NEURON mechanisms described in the project README and runs in a single process.

```bash
python -m figures.figure3.plot outputs/fig3_saved
python -m figures.figure3.simulate outputs/fig3_sim
python -m figures.figure3.plot outputs/fig3_sim --traces outputs/fig3_sim/soma.npz
```

Panel C evaluates the four Gaussian connection probability functions using network_builder/conn_props/lgn_conn_props.json. The dashed lines mark the 60 and 150 µm reference radii. The sampled curves are exported to probabilities.csv.

Panel D (left) illustrates the initial normalized weight distribution. The generator draws 10,000 uniform samples on [1, 10] with Python seed 42 and raises them to the power −1.6. The 100-bin histogram and its cumulative probabilities are saved in histogram.csv. These draws illustrate the underlying sampling law before pathway scaling and contact constraints.

Panel D (right) uses a single Y-like relay cell (type 1000) and the same 34 RGC event times from data/rgc_ms.txt for all three conditions. These times are in milliseconds. The example uses `dend[66](0.5)`, 19.7885 µm from the soma, a 1.2 ms delay and an Exp2Syn contact with the kinetics in AMPA_ExcToExc.json. The conductance in µS is 0.0335 times the displayed normalized weight. The contact and scale are fixed for this illustration. The simulation starts at −67 mV and runs for 2500 ms at 34 °C with a 0.1 ms step.

The simulation checks all 25,001 samples per trace against data/soma.npz with an absolute tolerance of 0.001 mV. The expected numbers of upward crossings of 0 mV are 5, 1 and 0 for weights 0.4, 0.13 and 0.1. The plotting command writes PNG, PDF, SVG and TIFF files. Panels A and B are excluded.

For pixel-level PNG reproduction, run the plot command using Matplotlib 3.10.1 in a separate plotting environment with NumPy and pandas. The simulation environment also renders the figure, with small differences in histogram edge rendering.
