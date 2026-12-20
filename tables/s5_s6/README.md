# S5 and S6 Tables

Run from the repository root with NumPy, pandas and SciPy installed.

```bash
python -m tables.s5_s6.build results/s5_s6
```

The bundled spike counts record 50 five-ms bins, the number of silent cells
and the preceding 500 ms baseline spike count for each trial, population
and flash polarity. Bright and dark windows start at 500 and 1250 ms
respectively and include the next 250 ms. FWHM uses Gaussian smoothing
with a 5 ms standard deviation, baseline subtraction and linear
interpolation at the half-height crossings around the main peak.

S5 averages three trials within each of three connection seeds before
computing the mean and sample SD across seeds. S6 computes the mean and
sample SD across three trials of seed 20261118. The S6 baseline is that
seed's p10 condition. The per-IN input counts in convergence.csv also
produce convergence_summary.csv.

To extract these inputs again when the original sensitivity simulation
archives are available, run the following commands.

```bash
python -m tables.s5_s6.prepare /path/to/revision_current results/sensitivity_inputs
python -m tables.s5_s6.build results/s5_s6 --inputs results/sensitivity_inputs
```

The optional extraction reads calibration_results.h5, realized_convergence.csv
and cell_selection.csv from the original sensitivity folders. The bundled
inputs support table generation from a checkout with no simulation archive.
