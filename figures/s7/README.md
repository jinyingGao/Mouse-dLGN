# S7 Figure · Flash response distributions

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

From the repository root, run

```bash
python -m figures.s7.plot results/s7
```

The command writes PDF, SVG, PNG, CDF coordinates, per-trial distances
and the distance summary. The model input contains archived spike counts
for five trials, two polarities (bright then dark) and 34,096 cells in
node-ID order (31,000 RCs followed by 3,096 INs). Each count covers the
first 250 ms after flash onset. The Allen input contains the fitting and
validation split assignments and 32 fixed rate resamples per unit used
in the original fitting objective.

The curves average trial ECDFs and show one sample SD. Wasserstein
distances are computed on log(1 + rate), divided by log(13), then
averaged equally over the two cell populations and two polarities
within each trial. The final summary reports the mean and sample SD
across trials. The inputs allow regeneration from a repository checkout.
