# S12 Figure · Matched direction decoding

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

Run from the repository root.

```bash
python -m figures.s12.plot results/s12
```

The archived fold file contains the held-out number of correct
predictions for each model or Allen draw, session and trial fold.
The script sums the five folds (40 predictions per draw), averages
accuracy across draws within each session and plots the 20 matched
session pairs. It writes the session accuracies and PDF, SVG and PNG.
This command starts from existing decoder predictions.
