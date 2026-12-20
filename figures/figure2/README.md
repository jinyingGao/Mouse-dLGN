# Figure 2C

See [Baden et al. (2016) data sources and processing](../../third_party/Baden.md).

Run from the project root with the project dependencies installed.

```bash
python -m figures.figure2.plot outputs/fig2c
python -m figures.figure2.plot outputs/fig2c_filters --rebuild-kernels
```

Both commands render panel C alone and write PDF, SVG, PNG, TIFF, a preview and selectivity.csv. Panels A and B are excluded. No external manuscript PDF is required.

The default reproduces the displayed spatial maps and temporal paths from the archived panel assets. The second command recalculates the kernels from the eight representative cells in data/center_cells.csv and exports kernels.npz. This uses the panel-specific temporal filter settings and a 31 by 31 spatial grid. Interpolation and styling can differ from the saved maps. The chirp stimulus strip is a saved illustration. Both modes plot the recorded model spike events in chirp.npz for 20 cells per class from trial 0. The chirp and grating populations have independent IDs.

The grating inputs are spike timestamps in ms and cell IDs for the eight displayed classes from the RGC test population. Each dg_*Hz.npz stores five trials at eight directions, with keys time_TRIAL_ANGLE and id_TRIAL_ANGLE. The spatial frequency is 0.08 cycles/degree. Transient classes use 10 Hz and sustained classes use 4 Hz. For each cell and direction, count spikes after 200 ms and average over trials with spikes in that window. A direction with no spikes receives zero. DSI is the normalized magnitude of the first circular moment. OSI averages opposite directions and uses doubled orientation angles.

The calculations use the spike arrays. The node IDs and class labels in reference.csv identify the sample. Its index values are used only for validation. Both modes compare 800 OSI and 800 DSI values and all 16 histograms with the archived data. The original bin edges run from 0 through 0.375 in increments of 0.025. Two ON-OFF_Large_S_DS values exceed the last edge. They remain in the exported table and are reported on the console.
