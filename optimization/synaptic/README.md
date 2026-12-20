# Two-stage synaptic calibration

Experimental data from the Allen Brain Observatory. See [source, citation and terms](../../third_party/Allen.md).

Run from the repository root using the archived simulation responses.

```bash
python optimization/synaptic/stage1_feedforward/calibrate.py
python optimization/synaptic/stage2_joint/optimize.py
python optimization/synaptic/export.py --output fitted_scales.csv
```

## Feedforward drive

With inhibition disabled, average the bright and dark flash rates with equal weight. The Allen training reference contains 32 draws per unit for 671 units, aggregated by rate pair in reference.csv. The threshold is 120% of the training mean (10.5864 Hz). This leaves room for inhibition in the recurrent circuit.

Using candidate_rates.csv, select the smallest tested gain reaching the threshold for pooled relay cells and separately for each of six interneuron subtypes. Candidate names encode the RC and IN gains. Runs labelled fixed_IN contribute only to the RC scan. The seven selected gains are written to selected_gains.json.

## Joint calibration

The second stage reads the seven gains and verifies their compatibility with the saved runs. It varies two global retinal modifiers and four inhibitory gains. Three generations of eight candidates retain two elites per generation. Four repeated entries reuse prior scores. Each of the 20 distinct simulations contributes 300 relay cells and 302 central interneurons to rates.csv.

The loss gives equal weight to the normalized Wasserstein distances between log1p model and Allen training rates for both populations and both flash polarities. The script checks all 24 results against candidate_scores.csv and the winner against ../calibration.json.

These commands replay the archived search. Testing new candidates requires new NEURON simulations. The optional export verifies the fitted scales against all 27 builder entries and writes a fresh summary in microSiemens and nanoSiemens. The supplied network already contains the final conductances.

## Running new simulations

From the repository root, compile the NEURON mechanisms as described in the project README. Use one process on an allocated high-memory CPU node. The reference joint calibration used 40 NEURON threads. Do not launch this reduced-network command with multiple MPI ranks.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m optimization.synaptic.run outputs/new_fit --threads 40
```

Choose a fresh directory. The fixture contains the reduced SONATA circuit, the retinal input spike train, 34 selected triads and reference contact checks. This optimization uses the original input weights and edge seeds. Keep this fixture separate from the fitted full network. The model contains 300 RCs and 2,040 INs. Only the 302 central INs and 300 RCs enter the objective.

The input has 500 ms gray, 250 ms bright, 500 ms gray and 250 ms dark. Rates use the two 250 ms flash windows. The first stage disables recurrent weights and selects retinal drive. The second stage restores inhibition and scores new responses, with cached scores for repeated candidates. Candidate rates, selected gains, scores and the winner are saved under the output directory. Existing paper parameters are never updated by this command.

## Calibration checks

Run these checks from the repository root to test the archived responses and
a single extracted triad driven by synthetic spikes.

```bash
python -m tests.calibration
python -m tests.calibration_cell components/mechanisms
```

Validation in the portable environment covers the archived responses and
the extracted triad, but excludes the full 2,340-cell parameter search.
