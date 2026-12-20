# Figure 5 · Natural scenes

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

From the repository root, with the full-scale SONATA network in
`networks/full_scale`, run

```bash
OPENBLAS_NUM_THREADS=1 python -m figures.figure5.plot results/figure5
python -m figures.figure5.sampling
```

The first command writes PDF, SVG, PNG, TIFF, a preview, per-cell metrics,
rates, distance matrices and RSA draws. The optional second command regenerates
the sampled neuron IDs and checks them against the archived draws.
The reference rendering uses Matplotlib 3.10.1 and DejaVu Sans.

## Inputs and analysis

* A shows the full 600 ms raster for scene 000, trial 00. For B–K the model
  count window is [100, 350) ms from simulation start. Each scale has 118
  images and five trials, including zero counts. The arrays in `data` are
  ordered by image, trial and neuron. Allen Brain Observatory LGd natural-scene
  counts are ordered by unit, image and repeat (899 × 118 × 50), with session
  and unit IDs. They cover 250 ms from stimulus onset.
* B averages over all images and five repeats. Only B subsamples Allen repeats,
  sharing the five choices per image within each session (seed 20261212).
  C shows the responses of node 23967 and labels four selected scenes.
  If a local image archive is present, C displays the corresponding crops
  with retinal footprints derived from direct RGC inputs.
* D–E use 50 Allen repeats. The model cutoff of 0.5 spikes per image is
  applied as 295 total spikes across 590 presentations to retain exact ties.
  The 26,548 retained neurons give 1 − KS scores of 0.8782 for SSI and
  0.6102 for lifetime sparsity.
* F–K use all neurons and all repeats. Trial means are standardized across
  images per neuron, with constant responses mapped to zero. Spearman
  correlation compares upper triangles of cosine distance matrices.
  H permutes image labels 10,000 times. I gives 0.3308, 0.3747 and 0.4070
  for 1/64, 1/16 and full scale. J–K use 1,000 samples of 532 neurons
  matched to the 1/64 subtype counts. Model-wide sampling is without replacement
  within each draw. Central sampling uses minimum-cost assignment with
  Gumbel perturbations within each subtype. Median correlations are 0.3506
  and 0.1238 respectively.

## Optional recount from simulation exports

```bash
python -m figures.figure5.prepare /path/to/output results/counts
python -m figures.figure5.plot results/recounted --counts results/counts
```

The input directory must contain lgn_full_SDK, lgn_1_16_SDK and lgn_1_64_SDK
with the consolidated HDF5 exports described in prepare.py. This replaces
the model counts and raster only. Allen counts and stimulus frames are
preprocessed inputs.

## Optional image insets for panel C

The repository excludes stimulus photographs. The default plot labels the
highlighted bars with scene IDs. All numerical results are independent of
the image archive. If you have the prepared grayscale stimulus PNGs, run

```bash
python -m figures.figure5.pack_frames PATH_TO_PNGS figures/figure5/data/frames.npz
```

The command expects files named `scene.021.gray_120x240.png` and similarly
for 057, 072 and 113. The plot reads `figures/figure5/data/frames.npz`.
The command leaves existing archives untouched.
