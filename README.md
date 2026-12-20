# Mouse-dLGN

Mouse-dLGN is a full-scale biophysical model of the mouse dorsal lateral geniculate nucleus (dLGN). It links visual stimuli to retinal spike trains and simulates how relay cells and local interneurons transform those inputs. The model supports experiments on dendritic inhibition, response timing and population coding.

This repository accompanies *Building a full-scale biophysical model of the mouse dorsal lateral geniculate nucleus* by Jinying Gao, Wenjie Chen, Zhiqiang Chen, Bo Lei, Shan Yu and Tiejun Huang.

[Installation](#installation) · [Quick start](#quick-start) · [Full-scale simulation](#full-scale-simulation) · [Figures and tables](#figures-and-tables) · [ViT pretraining](#vision-transformer-pretraining)

## Model overview

The [network used in the study](networks/full_scale) contains **34,096 dLGN neurons** driven by **43,016 retinal ganglion cells (RGCs)**. The retinal model comprises 54 functional classes. The dLGN network includes 31,000 relay cells and 3,096 interneurons, with both axonal and dendritic inhibition. Simulations use BMTK and NEURON with MPI for parallel execution.

| Directory | Contents |
|---|---|
| [components](components) | Cell morphologies, biophysical parameters and ion channel mechanisms |
| [networks/full_scale](networks/full_scale) | Saved SONATA network with fitted synaptic weights and triad assignments |
| [network_builder](network_builder) | Network generation, synaptic weight assignment and triad allocation |
| [stimuli](stimuli/README.md) | Visual stimulus protocols and retinal spike generation |
| [dlgn](dlgn) | Parallel simulation and dendritic event transmission |
| [optimization](optimization/synaptic/README.md) | Synaptic weight calibration |
| [figures](figures) and [tables](tables) | Analysis scripts, archived measurements and plotting routines |
| [vit](vit/README.md) | Vision transformer pretraining, classification and statistical analysis |

## Installation

The simulation workflow was tested on Linux with Python 3.8, BMTK 1.1.2, NEURON 8.0.2 and Open MPI 5.0.8. Install Open MPI and a C/C++ compiler before creating the Python environment. NEURON and mpi4py must use compatible MPI libraries.

```bash
git clone https://github.com/jinyingGao/Mouse-dLGN.git
cd Mouse-dLGN
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install neuron==8.0.2 -r requirements.txt
python components/mechanisms/prepare.py
(cd components/mechanisms && nrnivmodl modfiles)
```

The preparation script retrieves channel mechanisms from ModelDB. See [mechanism sources and offline installation](third_party/Mechanisms.md) and [installation checks and MPI troubleshooting](docs/installation_verification.md). The ViT workflow uses a separate Python environment.

## Quick start

From the repository root, run the small circuit test before allocating resources for a full network simulation.

```bash
bash tests/smoke.sh
```

The test checks all 54 retinal filter classes and the saved synaptic weights, then simulates a synaptic triad for 15 ms with synthetic retinal input on one and two MPI processes. It also checks dendritic event transmission across processes. The script prints the temporary output directory and exits with a nonzero status if a check fails.

## Full-scale simulation

The following example generates retinal spikes for a drifting grating at 0.04 cycles per degree and 8 Hz, then simulates the intact dLGN network for 1,200 ms. Run it on a compute node with sufficient memory. The example uses four MPI processes for the retina and 90 for the dLGN. Adjust these counts to your allocation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p outputs
mpiexec -n 4 python -m mpi4py -m stimuli.generate dsi outputs/dsi_input.h5 --theta 0 --trial 0
mpiexec -n 90 python -m dlgn.run networks/full_scale outputs/dsi_input.h5 outputs/dsi00 --duration 1200
```

Each MPI process writes spike times in milliseconds and neuron IDs to the output directory. Use fresh paths for each trial. See the [stimulus guide](stimuli/README.md) for flashes, natural scenes, geometric shapes and archived retinal inputs.

### Network construction

Use the saved network to preserve the study's connectivity and fitted contact weights. To construct a new network, the builder reads [pathway scales](network_builder/conn_props/edge_type.csv) in microsiemens and samples the contact weights. Regenerate triad assignments whenever node or edge identities change.

The [validation notes](docs/validation.md) distinguish checks on the saved network from tests of the generator. Full-scale regeneration and equivalence of the resulting spike trains remain unverified. See also [interneuron configurations](docs/interneurons.md) and [synaptic calibration](optimization/synaptic/README.md).

## Figures and tables

Each guide identifies the inputs, commands and outputs for the corresponding analysis. Some panels use archived measurements, while others can be regenerated from simulations.

| Main figure or table | Analysis |
|---|---|
| [Figure 1B–H](figures/figure1/README.md) | Spatial organization and single-cell electrophysiology |
| [Figure 2C](figures/figure2/README.md) | Retinal filters, chirp responses and grating selectivity |
| [Figure 3C–D](figures/figure3/README.md) | Connectivity, synaptic weights and relay cell responses |
| [Figure 4A–F](figures/figure4/README.md) | Flash responses and grating tuning compared with Allen LGd recordings |
| [Figure 5A–K](figures/figure5/README.md) | Natural scene responses and representational similarity across network scales |
| [Figure 6D–F](figures/figure6/README.md) | Effects of dendritic inhibition on response timing and motion direction decoding |
| [Figure 7 and Table 1](vit/README.md) | Transfer of simulated dLGN representations to image classification |

<details>
<summary>Supporting figures and tables</summary>

| Supporting material | Analysis |
|---|---|
| [S1 Fig.](figures/s1/README.md) and [S1 Table](tables/s1/README.md) | Spatial properties and response statistics of the 54 RGC classes |
| [S2–S4 Figs.](figures/s2_s4/README.md) | Selectivity mechanisms, receptive fields and retinal mosaics |
| [S5 Fig.](figures/s5/README.md) | ON–OFF index distributions |
| [S6 Fig.](figures/s6/README.md) and [S2 Table](tables/s2/README.md) | Action potentials, adaptation and rebound responses |
| [S3–S4 Tables](tables/s3_s4/README.md) | Retinal convergence and local inhibitory connectivity |
| [S5–S6 Tables](tables/s5_s6/README.md) | Sensitivity to retinal convergence onto interneurons |
| [S7 Fig.](figures/s7/README.md) and [S7 Table](tables/s7/README.md) | Flash response distributions and fitted synaptic weights |
| [S8–S11 Figs.](figures/s8_s11/README.md) | Temporal responses, receptive fields, variability and noise correlations |
| [S12 Fig.](figures/s12/README.md) | Motion direction decoding in the model and Allen recordings |
| [S8 Table](tables/s8/README.md) | Network dimensions and cell counts |
| [S13–S14 Figs. and S9 Table](figures/s13_s14/README.md) | Effects of circuit components on response timing and decoding |
| [S15 Fig.](figures/s15/README.md) | Geometric shapes and the dLGN representational dissimilarity matrix |

</details>

## Vision transformer pretraining

We used simulated dLGN responses to 1,900 geometric shapes to guide the first three transformer blocks of a ViT-B/16. We then compared pretrained and randomly initialized models on grayscale CIFAR-10, MNIST and ImageNet-100 across ten paired random seeds.

The [ViT guide](vit/README.md) describes training and evaluation. The [S15 analysis](figures/s15/README.md) reconstructs the cosine distance matrix from four presentations per shape and checks it against the training target.

To recalculate Table 1 from the [archived epoch scores](vit/reference/epochs.csv), run the following from the repository root with Python 3.9 or later. This step computes summary statistics and paired tests without retraining the models.

```bash
python3 vit/analyze.py
```

## Data availability

The repository includes the fitted network, processed responses and archived classification scores. The original image datasets, trained checkpoints and separate archive of 80 grating spike files are excluded. The stimulus guide describes how to generate new retinal spike trains, which may differ from the original trials.

For data sources, identifiers and access instructions, see [retinal measurements](third_party/Baden.md), [Allen recordings and natural scenes](third_party/Allen.md), [Shape stimuli](third_party/Shape.md) and [classification datasets](vit/README.md).

## Attribution and licensing

The [cell morphologies](third_party/NeuroMorpho.md) and [channel mechanisms](third_party/Mechanisms.md) have separate provenance and terms. The included BMTK component retains the [Allen Institute BSD license](third_party/BMTK-LICENSE.txt). No project-wide license has been assigned to the original code.
