# S1 figure · 54 retinal ganglion cell classes

See [Baden et al. (2016) data sources and processing](../../third_party/Baden.md).

Run from the repository root. Use separate output directories.

```bash
python -m figures.s1.plot results/s1_archive
python -m figures.s1.plot results/s1_preferred --preferred
```

Both runs write a four-page PDF, individual page exports and indices.csv.
Spatial maps, temporal filter paths and the stimulus strip are archived
illustrations. chirp.npz contains trial 0 events for 20 units per class.
The separate grating test population has 100 cells per class.

The archived figure uses class-specific OSI frequencies and a fixed 4 Hz,
0.08 cycles/degree for DSI. The default analysis follows the archived
[trial selection](analyze.py) for each class and direction.
The preferred option uses all five input trials and
the same frequency pair for both indices (4 or 10 Hz for sustained or
transient cells and 0.08, 0.12 or 0.14 cycles/degree for large, medium or
small cells). Both calculations follow Figure 2C by averaging positive
trial counts per direction, using zero for a direction with no spikes.

The output columns tf and sf describe the preferred frequencies. DSI
is the archive value and DSI_preferred is the comparison value.
The archived indices are checked against reference.csv.

To extract counts again from the 240 original grating exports, run

```bash
python -m figures.s1.prepare /path/to/rgc_DG_test counts.npz
python -m figures.s1.plot results/s1_recount --counts counts.npz
```

Counts are indexed by temporal frequency, spatial frequency, trial,
direction (0 to 315 degrees in steps of 45) and node ID. The window is
(200, 1200] ms. The reference rendering uses Matplotlib 3.10.1.
