# Figure 4A–F

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

Run from the project root. The bundled inputs are sufficient to reproduce the plotted data without simulating the full circuit or downloading NWB sessions.

```bash
python -m figures.figure4.plot outputs/fig4
```

This writes Fig4.pdf, Fig4.svg, Fig4.png, Fig4.tif, a preview, per-cell results, the example neuron table and Fig4.csv with the finite sample sizes and similarity scores (one minus the two-sample Kolmogorov–Smirnov statistic). The default command checks the three scores, sample sizes, example IDs and tuning values against the paper tables. For pixel-level PNG replication the reference plotting environment used Matplotlib 3.10.1. The project simulation environment also reproduces the numerical results.

## Model data

The compact model.npz contains per-trial counts, the complete trial 0 dark flash raster and the three example rasters. The following rules apply to the 34,096 cells in the supplied network. All means include silent trials.

- A shows the 400 ms dark flash trial, including the first 50 ms of gray.
- B uses the five-trial mean count from 50 ms inclusive to 300 ms exclusive divided by 0.25 s. C uses the same window for both polarities. OOI is (ON − OFF) / (ON + OFF). Each polarity must have at least one spike across the five trials.
- D uses 0.08 cpd, 4 Hz drifting gratings. The three relay cells are selected by leave-one-trial-out tuning scores among cells with mean rates of 8–20 Hz. See examples() in prepare.py. The plotted tuning curves use all five trials.
- E uses the same condition as D and averages opposite directions before computing the normalized second circular moment. F uses 0.04 cpd, 8 Hz drifting gratings and the first circular moment. Both use spikes after 200 ms through the end of the 1200 ms recording. A mean model rate of at least 2 Hz is required for each comparison separately.

To rebuild the compact inputs from the original consolidated HDF5 outputs, supply the parent directory containing lgn_full_flash_on_off, lgn_full_DG_0p08cpd_4Hz and lgn_full_DG_0p04cpd_8Hz. Each contains trial00 through trial04. The command expects one file per trial and stimulus condition. The per-rank files written by dlgn.run require consolidation first.

```bash
python -m figures.figure4.prepare MODEL_OUTPUT_ROOT outputs/fig4_inputs/model.npz
python -m figures.figure4.plot outputs/fig4_rebuilt --model outputs/fig4_inputs/model.npz
```

## Allen LGd recordings

The experimental inputs come from Allen Brain Observatory Visual Coding Neuropixels. The analysis starts with processed presentation counts and condition rates. NWB unit selection and raw spike extraction are outside this module. The cohorts have independent row indices.

- B uses 67,200 retained dark flash presentation counts from 896 units. The preceding 500 ms baseline must be gray and both the baseline and 250 ms stimulus window must be valid. The plotted rates include zero counts and have no baseline subtraction.
- C uses the separate 742-unit bright and dark mean rate arrays.
- E uses 899 units, six static grating orientations spaced by 30° at 0.08 cpd and four phases averaged before computing OSI.
- F uses 899 units, eight drifting directions at 0.04 cpd and 8 Hz. The model rate threshold does not apply to Allen recordings.

The optional packing command expects the original LGd_flashes_data, LGd_DG_data and LGd_SG_data condition arrays under ALLEN_RATES and the paired flash count file. The standard plotting command reads the included allen.npz directly.

```bash
python -m figures.figure4.allen ALLEN_RATES per_trial_flash_window_counts.h5 outputs/fig4_inputs/allen.npz
```
