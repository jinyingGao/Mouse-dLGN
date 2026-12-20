# S13 and S14 Figures and S9 Table

From the repository root, run

```bash
python -m figures.s13_s14.plot results/s13_s14
```

S13 and S9 reuse the Figure 6 flash metrics on five paired recordings
from the intact circuit and the circuit without dendritic inhibition
onto RCs. Flash ON events come from figures/figure6/data. Flash OFF
events in dark/ include 500 ms before and 250 ms after the onset at
1250 ms. For the first-to-last spike interval, only shared trials with
at least two spikes under both conditions contribute. S13 reports
ablated minus intact per cell. S9 reports means and sample SD across
trials, including the paired differences before rounding.

S14 starts from the archived matched decoder draw accuracies in percent.
It computes the mean and interquartile range at each readout size and
the mean paired accuracy difference (intact minus variant). The plotting
entry point uses existing decoder results.

The command saves PDF, SVG, PNG and the S9 and S13 numerical summaries.
The reference render uses Matplotlib 3.10.1.
