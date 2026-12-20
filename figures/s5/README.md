# S5 Figure · ON–OFF index

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

Run from the repository root.

```bash
python -m figures.s5.plot results/s5
```

The command uses the Figure 4 Allen flash rates, Figure 4 model trial
counts and the first five trials per polarity from tables/s1/counts.npz.
See the Figure 4 and S1 Table instructions for the underlying inputs.
For both model populations, average all five trials over [50, 300) ms,
including zeros. Require at least one spike per polarity across trials.
Calculate (bright − dark) / (bright + dark). The Allen and dLGN values
pass through CSV as in the original Figure 4 analysis because values at
histogram bin edges are sensitive to the last decimal place.

Class boundaries at ±0.5 belong to the ON–OFF group (tolerance 1e-12).
The grouped counts are in S5_counts.csv. The similarity score is one
minus the two-sample KS statistic for Allen LGd versus the dLGN model.
The reference PDF uses Matplotlib 3.10.1.
