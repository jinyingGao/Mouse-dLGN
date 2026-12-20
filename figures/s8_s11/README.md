# S8–S11 Figures

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

From the repository root, run

```bash
python -m figures.s8_s11.plot results/s8_s11
```

The script renders PDF, PNG and SVG using the archived numerical panel
inputs in panel_data.npz. The reference PDFs use Matplotlib 3.10.1.

* S8 and S9 use arrays t followed by three indices. The first index runs
  from 0 to 6 for population peak latency, population FWHM, first-spike
  latency, single-cell PSTH peak, PSTH spread, late rate and spike span.
  The second index selects bright (0) or dark (1). The third selects
  model (0) or Allen LGd (1).
* S10 uses arrays p followed by a metric index (0 for receptive field
  area, 1 for baseline rate, 2 for transience index) and a group index
  (0 for model, 1 for Allen LGd).
* S11 uses arrays f for per-unit Fano slopes and n for noise correlation
  box summaries. The two indices select stimulus (0 flash, 1 drifting
  gratings, 2 natural images) and group (0 model, 1 Allen LGd). Each n
  array stores the 5th percentile, first quartile, median, third quartile
  and 95th percentile in that order.

These inputs correspond to the supplement's prepared distributions.
The entry point starts at the panel data stage. Spike processing,
receptive field estimation and pairwise correlation computations
belong to the upstream analyses.
