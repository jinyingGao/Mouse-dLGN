# S2 Table · Single-cell electrophysiology

From the repository root, install the additional eFEL dependency into the
reference Python environment. PDF generation uses pdfLaTeX.

```bash
python -m pip install -r tables/s2/requirements.txt
bash tables/s2/run.sh outputs/table_s2
```

For CSV and LaTeX without a TeX installation, run
`python -m tables.s2.build outputs/table_s2`. The standalone PDF uses
the supplement's reference numbers and includes the five cited sources.

## Model measurements

* traces.npz contains the native resting, current-clamp, voltage-clamp
  (RC only) and threshold traces keyed by SONATA type ID. Use time in ms,
  voltage in mV and clamp current in nA. The build fits the charging
  response, measures input resistance, extracts AP features with eFEL
  and measures the plateau-referenced afterhyperpolarization.
* responses.json contains currents and spike counts used for the gain
  regression and peak times in ms relative to adaptation step onset.
  RCs received 320 pA for 500 ms at 34 °C. INs received 70 pA for
  900 ms at 36 °C. S6B uses a different step at twice threshold.
  P1 bigger fired once, so neither interval statistic is defined.
* To rerun gain and adaptation after compiling the mechanisms, run
  `bash tables/s2/run.sh outputs/table_s2_refit simulate`. Set MECHANISMS
  to the compiled mechanism directory if needed. This uses each model's
  original fit currents, with a 2–15 spike eligibility check for INs.
  It retains the archived passive and threshold recordings. Each cell
  runs in a separate process. X-like peaks use the recorded sample time.
  The other models use quadratic interpolation around the peak.

## Experimental comparisons

The table template retains published reference entries. The separate
experimental_checks.csv recomputes gain, SAi and ISI CV from the
derived observations in reference_inputs.json. Van Hook (2020) supplied
the seven warmed RC recordings. RC rate series and spike trains are
summarized separately. Halnes et al. (2011) IN1 and IN2 estimates use
horizontal peak positions digitized from Fig. 2 and paired spike counts
from Fig. 5. Constant scaling cancels in both interval ratios. Average
each marker pair before selecting the 2–15 spike range. The other
experimental references are literature summaries.
