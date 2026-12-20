# S2–S4 figures

See [Baden et al. (2016) data sources and processing](../../third_party/Baden.md).

Run from the repository root with the full-scale network in place.

```bash
python -m figures.s2_s4.plot results/s2_s4
```

The script writes PDF, SVG and PNG files for each figure. The reference
PDFs were rendered with Matplotlib 3.10.1. No manuscript files are required.

* S2 illustrates direction and orientation selectivity. The eight traces
  in data/curves.npy are archived schematic coordinates in drawing units.
  They do not represent recorded responses.
* S3 reads the first subfield of each of 43,016 RGCs from the full-scale
  SONATA network. The widths are sigma and sigma times ratio. The two
  columns of data/baden_widths.csv are the experimental Gaussian widths
  from the project subset of Baden et al. (2016), The functional diversity
  of retinal ganglion cells in the mouse. Divide by 31 to convert to degrees.
  A stable ascending sort by horizontal width assigns 746, 746 and 748
  observations to the Small, Medium and Large groups. Panel A overlays
  model density estimates on 35-bin experimental histograms. Panel B
  orders each pair from minor to major width.
* S4 illustrates sequential point placement. data/points.csv contains
  the marker centers from the four stages of the original schematic.
  The new column flags the point added at that stage. Drawing this
  illustration does not run the network placement algorithm.
