# Figure 1B–H

Run from the project root. Choose a new output directory. Panel A is a schematic and is excluded.

```bash
bash figures/figure1/run.sh outputs/fig1_archive archive
bash figures/figure1/run.sh outputs/fig1_current simulate
```

Both modes render panel B from the full-scale SONATA network and SWC morphologies. The orthographic view includes all 31,000 relay cells (pink) and 3,096 interneurons (blue). Each morphology is centered on its soma, rotated about the y-axis and placed at the recorded node coordinates. Depth affects display contrast. The scale bar represents 200 µm.

To render only panel B, run the following command. This step requires no NEURON simulation. Install Liberation Sans to match the figure lettering.

```bash
python -m figures.figure1.population outputs/fig1b
```

`Fig1B.csv` lists each node's ID, type, population, position, rotation and tuning angle in SONATA row order.

Archive mode uses the soma voltages and spike times generated with the final network parameters in `recordings`, indexed by node type and current in pA. The arrays contain the 15,000 post-step voltage samples in mV and spike timestamps in ms. The 33 experimental points in experimental.csv were extracted from the analysis notebook used for the original figure. The manuscript cites Wijesinghe et al. (2013) for F and Halnes et al. (2011) for G and H.

Simulation mode requires the compiled mechanisms described in the main README. Set MECHANISMS to override the mechanism directory. Run in one process. Each current step starts from −64 mV at 34 °C. A 1000 ms somatic current pulse starts at 200 ms. Integration ends at 1500 ms with a 0.1 ms step. Spike detection uses −20 mV. Panels F–H count spikes from 200 ms inclusive to 1200 ms exclusive and divide by one second.

The outputs include Fig1B and Fig1C-H in PDF, SVG, PNG and TIFF formats. Fig1C-H.csv includes experimental and simulated values. rate_check.csv reports changes from reference_rates.csv in Hz. Both modes check the 102 model rates, 33 experimental data points, all node IDs and types, population labels, coordinates, angles and SHA-256 input checksums. Simulation mode also compares all 45 traces with the saved recordings. The validation tolerance is 0.001 mV per sample.
