# Retinal receptive fields and chirp stimulus

Baden T, Berens P, Franke K et al. (2016). The functional diversity of retinal
ganglion cells in the mouse. [Nature](https://doi.org/10.1038/nature16468).
The associated [Dryad dataset](https://doi.org/10.5061/dryad.d9v38) is
dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
This dedication applies to the deposited data. The journal article and the
project's model code and artwork have separate rights.

## Receptive-field measurements

The source file is `BadenEtAl_RGCs_2016_v1.mat`. We selected rows with
`group_idx` from 1 through 28, `rf_qi > 0.3` and both columns of
`rf_gauss_std` greater than 0 and at most 150 µm. This yielded 2,240 pairs.

- [S3 Figure](../figures/s2_s4/README.md) uses the paired widths in µm,
  stored at reduced decimal precision in `baden_widths.csv`.
- The [network builder](../network_builder/node_funcs.py) uses horizontal
  widths converted to degrees at 31 µm per degree. Sorting the full-precision
  widths in ascending order gives the three input arrays in
  [baden_size](../components/baden_size). Small, Medium and Large contain
  746, 746 and 748 values in `localRF.npy`, `MediumRF.npy` and `globalRF.npy`,
  respectively. The builder samples from a Gaussian kernel density estimate
  for each group.

## Stimulus and model outputs

The chirp illustration in [Figure 2C](../figures/figure2/README.md) and
[S1 Figure](../figures/s1/README.md) represents the dataset's `chirp_stim`
waveform over `chirp_stim_time`. The spatial maps and temporal kernels
illustrate the modeled filters. Spike responses and selectivity indices
in these panels and [S1 Table](../tables/s1/README.md) are model outputs.
The 18 JSON files in [filter_models](../components/filter_models) supply
temporal model parameters for the 54 classes across three spatial scales.
