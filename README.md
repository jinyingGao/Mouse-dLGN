# Mouse-dLGN

Research code for *Building a full-scale biophysical model of the mouse dorsal lateral geniculate nucleus* by Jinying Gao, Wenjie Chen, Zhiqiang Chen, Bo Lei, Shan Yu and Tiejun Huang.

The [saved network](networks/full_scale) contains 43,016 retinal ganglion cells, 31,000 relay cells and 3,096 interneurons. Use this snapshot to work with the paper topology. See [validation](docs/validation.md) for the separate scope of the network generator.

## Reproduce Table 1 without a GPU

Run the following from the repository root with Python 3.9 or later. This uses only the standard library and the archived epoch scores.

```bash
python3 vit/analyze.py
```

The [ViT workflow](vit/README.md) covers Figure 7 and Table 1, including the ten paired seeds, grayscale classification and statistical tests. It uses a separate training environment. The [S15 analysis](figures/s15/README.md) independently checks the training target from archived neural responses.

## Run the installation checks

Start at the project root on Linux with MPI, an MPI-enabled NEURON installation including nrnivmodl, a compiler and a Python environment compatible with the same MPI library. The reference environment used Python 3.8, NEURON 8.0.2 and Open MPI 5.0.7. The requirements list records key packages. A fresh Python 3.8 environment was also tested with the public BMTK 1.1.2 and NEURON 8.0.2 wheels and Open MPI 5.0.8. See [installation verification](docs/installation_verification.md).

```bash
python -m pip install -r requirements.txt
python components/mechanisms/prepare.py
(cd components/mechanisms && nrnivmodl modfiles)
bash tests/smoke.sh
```

The checks construct all 54 filter classes, check the saved weights, exercise local and remote dendritic events, run a 15 ms extracted triad with synthetic retinal spikes on one and two ranks and check rejection of a mismatched allocation. The test prints its temporary output directory. It changes no paper inputs.

See [mechanism sources and offline installation](third_party/Mechanisms.md) for the ModelDB dependencies.

## Run a single simulation

Supply SONATA retinal spikes in the rgc population matching the saved RGC IDs. Choose the duration in ms for the input. Use a new output directory. Full-scale simulation needs substantial CPU and memory. The following is an example for a 400 ms flash input on an allocated compute node.

```bash
mpiexec -n 90 python -m dlgn.run networks/full_scale input.h5 outputs/flash00 --duration 400
```

Each rank writes a file containing spike_times_ms and node_ids, plus transport and triad diagnostics. This runner is for the intact circuit. Do not run legacy calibration or weight scaling code on these files.

## Network construction

The supplied networks/full_scale folder contains the paper topology with the final contact weights. Both simulation and new network construction are independent of the optimizer. New builds read fitted pathway scales directly from network_builder/conn_props/edge_type.csv in microSiemens and save the sampled contact weights once. The network_builder package contains a draft topology generator, weight conversion and triad allocation. See [network notes](docs/validation.md) for provenance limits. Never reuse an allocation after changing edge or node identities.

## Data and third-party resources

See the source notes for [morphologies](third_party/NeuroMorpho.md), [mechanisms](third_party/Mechanisms.md), [retinal data](third_party/Baden.md), [Allen recordings](third_party/Allen.md) and [Shape stimuli](third_party/Shape.md). External images, trained checkpoints and the separate archive of 80 grating spike files are excluded. The [stimulus generator](stimuli/README.md) supports new simulations. Generated spikes can differ from historical trials.

The included BMTK component retains its [BSD notice](third_party/BMTK-LICENSE.txt). Original project code has no blanket reuse license assigned. Third-party materials retain their respective terms.

See [interneuron configurations](docs/interneurons.md) and [synaptic calibration replay](optimization/synaptic/README.md).

For drifting gratings, [run dLGN with archived RGC spikes](stimuli/README.md#run-dlgn-with-archived-rgc-spikes) or [generate RGC spikes from visual stimuli](stimuli/README.md#generate-rgc-spikes-from-visual-stimuli).

## Figure reproduction

[Figure 1B–H](figures/figure1/README.md) renders the full 3D dLGN population and reproduces single-cell responses from archived recordings or new simulations.

[Figure 2C](figures/figure2/README.md) covers RGC filters, chirp responses and grating selectivity.

[Figure 3C–D](figures/figure3/README.md) covers connectivity, synaptic weight sampling and isolated relay-cell responses.

[Figure 4A–F](figures/figure4/README.md) covers flash responses, direction tuning and model comparisons with Allen LGd recordings.
[Figure 5A–K](figures/figure5/README.md) reproduces natural-scene responses, selectivity and representational similarity across network scales.
[Figure 6D–F](figures/figure6/README.md) compares paired flash responses and direction decoding with and without dendritic inhibition onto relay cells.

[S1 Figure](figures/s1/README.md) covers the 54 RGC classes and the frequency comparison.

[S1 Table](tables/s1/README.md) reports spatial and response statistics for the full retinal population.

[S2–S4 Figures](figures/s2_s4/README.md) cover selectivity mechanisms, receptive-field geometry and the retinal mosaic schematic.

[S5 Figure](figures/s5/README.md) compares ON–OFF indices. [S6 Figure](figures/s6/README.md) shows action potentials, adaptation and rebound responses.

[S2 Table](tables/s2/README.md) reports single-cell electrophysiology and includes an optional rerun of firing gain and adaptation.

[S3–S4 Tables](tables/s3_s4/README.md) reproduce connectivity statistics and local inhibitory connection parameters.

[S5–S6 Tables](tables/s5_s6/README.md) summarize the sensitivity of flash responses to interneuron retinal convergence.

[S7 Table](tables/s7/README.md) exports the final synaptic weight parameters from the released network.

[S7 Figure](figures/s7/README.md) regenerates the flash rate ECDFs and normalized Wasserstein distances.

[S8–S11 Figures](figures/s8_s11/README.md) render the model and Allen response comparisons from archived panel data.

[S12 Figure](figures/s12/README.md) summarizes matched direction decoding. [S8 Table](tables/s8/README.md) reports network dimensions and population sizes.

[S13–S14 Figures and S9 Table](figures/s13_s14/README.md) cover dendritic inhibition and component decoding comparisons.

[S15 Figure](figures/s15/README.md) recomputes the shape RDM from archived model responses.
