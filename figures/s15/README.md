# S15 Figure · Shape representations

See [shape stimulus provenance and indexing](../../third_party/Shape.md).

From the repository root, run

```bash
OPENBLAS_NUM_THREADS=2 python -m figures.s15.plot results/s15
```

The script writes PDF, PNG and SVG, the recomputed cosine distance matrix
and its stimulus order. The reference PDF uses Matplotlib 3.10.1.

Panel B uses 1,900 images and 34,096 neurons. The integers in `responses.npz` are summed spike counts across four presentations in the interval 50 ≤ t < 300 ms. Divide by four, normalize each population vector by its Euclidean norm and compute one minus the pairwise dot product. The script verifies stimulus order and compares all entries with the [ViT target](../../vit/reference/target_rdm.npy) at an absolute tolerance of 0.000002.

For panel A, supply an authorized HDF5 copy of the [Shape stimuli](../../third_party/Shape.md). The 101 zero-based source indices in `base_indices.txt` follow panel order. The regenerated thumbnails match the base silhouettes but may differ in edge intensity from the original artwork.

```bash
python -m figures.s15.plot results/s15_full --mat /path/to/ShapeStimi.mat
```
