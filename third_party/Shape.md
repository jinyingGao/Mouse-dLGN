# Shape stimuli

The stimulus design follows Tang et al. (2018), [Complex Pattern Selectivity
in Macaque Primary Visual Cortex Revealed by Large-Scale Two-Photon Imaging](https://doi.org/10.1016/j.cub.2017.11.039).
The article points to the [authors' project](https://github.com/Tangshm/V1-Pattern-Selectivity/projects/1).
This citation identifies the stimulus source and does not grant image redistribution rights.

The simulation selected every fifth pattern from 9,500, starting with the
first. In the local HDF5 array of shape (160, 160, 9500), the stimulus ID
is the one-based position along the last axis. For example, stimulus
`0006` uses `ShapeStimi[:, :, 5]` in Python. The [S15 analysis](../figures/s15/README.md)
uses the corresponding 1,900 simulated response vectors in ascending ID order.
