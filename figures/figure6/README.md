# Figure 6D–F

Run the following command from the repository root to reproduce panels D–F.

```bash
python -m figures.figure6.plot results/figure6
```

This calculates D and E from the archived RC events and renders F from
the original paired decoder accuracies. Outputs include PDF, SVG, PNG,
trial changes, cell changes and summary quantiles. The reference PNG
was rendered using Matplotlib 3.10.1.

## D–E · Flash ON protocol for the ablation experiment

Both the intact network and the network without dendritic inhibition
received a 250 ms bright flash after a 500 ms baseline.
The ten event archives hold RC IDs and spike times
relative to onset for five paired trials. Changes are **ablated minus intact**.

* D uses 31,000 RCs per trial. Smooth 1 ms population bins with a 5 ms
  Gaussian, subtract the preceding baseline and interpolate both half-height
  crossings around the main peak. Peak latency uses the peak bin center.
  Late firing rate uses [100, 250) ms after onset.
* E pairs cells with defined measurements under both conditions. First-spike
  latency is the median over responding trials. Peak and central 50% area
  width use pooled 5 ms bins with 5 ms Gaussian smoothing. Late rates
  include silent trials. First-to-last intervals use shared trials with
  at least two spikes in both conditions.

## Retrain the decoder

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m figures.figure6.decode results/decode
python -m figures.figure6.plot results/refit --draws results/decode/paired_draws.csv
```

The two count archives cover [200, 1200) ms of 0.04 cpd, 8 Hz drifting
gratings. Each of 100 draws uses the same nested RC samples in both
conditions. Hold out one trial across eight directions and train on the
remaining four. Fit scaling on training data only, followed by L2 logistic
regression (C = 0.1). F shows mean accuracy with interquartile shading.
The inset reports **intact minus ablated** in percentage points.

## Optional extraction from original simulation exports

```bash
python -m figures.figure6.flash results/events --raw /path/to/flash_experiment
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m figures.figure6.decode results/dg --raw /path/to/output
python -m figures.figure6.plot results/from_raw --flash results/events --draws results/dg/paired_draws.csv
```

The flash extractor reads 90 rank files per directory from output,
output_ablations_trial1 and output_trials2_to5. The grating extractor
reads lgn_full_DG_0p04cpd_8Hz and lgn_full_DG_0p04cpd_8Hz_no_dend.
These commands analyze completed simulations.

## Verification

With the versions pinned in [requirements.txt](../../requirements.txt),
refitting reproduced all 7,000 fold accuracies and the paired draw CSV.
