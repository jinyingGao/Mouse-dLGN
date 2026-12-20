# S1 Table · Full retinal population

See [Baden et al. (2016) data sources and processing](../../third_party/Baden.md).

From the repository root, run

```bash
python -m tables.s1.build results/table_s1
(cd results/table_s1 && pdflatex -halt-on-error S1_Table.tex)
```

The Python command writes a CSV and a standalone LaTeX table. The optional
PDF step uses pdfLaTeX and the packages listed in template.tex. Fonts and
page numbers can differ from the assembled supplement.

The 43,016 RGCs come from networks/full_scale. Spatial summaries are
computed per cell before taking class medians. The independent S1 figure
test population has 100 cells per class. The two analyses have different
sampling and trial averaging.

* dg stores counts by temporal frequency (4, 10 Hz), spatial frequency
  (0.08, 0.12, 0.14 cycles/degree), trial, direction (0 to 315 degrees
  in 45-degree steps) and node ID. Average all five trials in [200, 1200)
  ms, including zeros. Use 4 Hz for S, 10 Hz for T and increasing spatial
  frequency from Large to Small. OSI and DSI are normalized circular
  moment magnitudes at harmonics two and one.
* flash stores counts by polarity (bright, dark), trial and node ID.
  Ten [50, 300) ms windows give 2.5 seconds per polarity. Rates include
  baseline activity. OOI uses the difference divided by the sum of the
  two total counts. Undefined ratios are excluded from quantiles.

To regenerate the input from 240 grating and 20 flash HDF5 exports under
rgc_DG_multitrials and rgc_flash_multitrials, run

```bash
python -m tables.s1.prepare /path/to/output recounted.npz
python -m tables.s1.build results/table_s1_recount --counts recounted.npz
```
