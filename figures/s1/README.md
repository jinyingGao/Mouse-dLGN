# S1 figure · 54 retinal ganglion cell classes

See [Baden et al. (2016) data sources and processing](../../third_party/Baden.md).

Run from the repository root.

```bash
python -m figures.s1.plot results/s1
```

The script writes a four-page PDF, individual page exports and indices.csv.
Spatial maps, temporal filter paths and the stimulus strip are archived
illustrations. chirp.npz contains trial 0 events for 20 units per class.
The separate grating test population has 100 cells per class.

For OSI, sustained and transient classes use 4 and 10 Hz, respectively.
Large, medium and small classes use 0.08, 0.12 and 0.14 cycles per degree,
respectively. The `tf` and `sf` columns in `indices.csv` give these OSI
frequencies. DSI uses 4 Hz and 0.08 cycles per degree for all classes.

For each direction, the analysis averages positive counts across five
trials and assigns zero when all counts are zero. To reproduce the archived
DSI for ON_Large_S_Uniform at 270 degrees, it uses trials 0, 2, 3 and 4.
The script checks both indices against `reference.csv` for all 5,400 cells.

To extract counts again from the 240 original grating exports, run

```bash
python -m figures.s1.prepare /path/to/rgc_DG_test counts.npz
python -m figures.s1.plot results/s1_recount --counts counts.npz
```

Counts are indexed by temporal frequency, spatial frequency, trial,
direction (0 to 315 degrees in steps of 45) and node ID. The window is
(200, 1200] ms. The reference rendering uses Matplotlib 3.10.1.
