# S3 and S4 Tables

Run from the repository root.

```bash
python -m tables.s3_s4.build results/s3_s4
cd results/s3_s4
pdflatex -halt-on-error S3_S4_Tables.tex
pdflatex -halt-on-error S3_S4_Tables.tex
```

S3 groups the full-scale network's retinal edges by RC and IN targets.
Each distinct source–target pair counts once for convergence and divergence.
The SONATA nsyns field gives the number of contacts per edge. All neurons
in the relevant population contribute to the medians and quartiles,
including RGCs with zero connections to that target group.

S4 reads sigma and recomputes the effective probability amplitude from
the local connectivity parameters in network_builder/conn_props.
The generated values match the supplement at its reported precision.
