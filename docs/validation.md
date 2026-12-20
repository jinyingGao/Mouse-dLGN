# Network validation

## Reference network

Use [networks/full_scale](../networks/full_scale) for the topology and final
synaptic conductances used in the paper. The network contains 43,016 retinal
ganglion cells (RGCs), 31,000 relay cells and 3,096 interneurons.

| Input | SONATA edges | Synaptic contacts |
|---|---:|---:|
| RGC to dLGN | 618,425 | 4,211,448 |
| Local inhibition | 646,879 | 1,598,222 |
| Total | 1,265,304 | 5,809,670 |

Each edge file stores final conductances in µS as a contiguous float64 array
at `/dlgn/weights_uS`. The reader uses `edge_group_index` to look up
`contact_start` and `nsyns` in group 0. Simulation applies no additional scaling.
Preserve contiguous storage when repacking HDF5 files.

## Network construction and triads

The [builder](../network_builder/build_network.py) samples and caps contact
weights using the 27 fitted pathway scales in
[edge_type.csv](../network_builder/conn_props/edge_type.csv) (`weight_max`, µS).
It saves the conductances and generates a triad allocation for each new
topology. Before simulation, the runner checks the SHA-256 hashes of all eight
SONATA files and `approved_contact_allocation.csv` against `manifest.json`.

Run commands from the project root. For builder options, use
`python -m network_builder.build_network --help`. To process intermediate
SONATA files with `sample_final_uS` weights separately, specify a new output
directory. The full builder already performs the first two steps.

```bash
python -m network_builder.freeze INTERMEDIATE NEW_NETWORK
python -m network_builder.triads NEW_NETWORK --seed 20261118
python -m tests.weights NEW_NETWORK
```

## Runtime checks

The project registers retinal filters and per-contact synapse handling at
runtime with BMTK 1.1.2. The installed package remains unchanged.
The tested BMTK wheel has SHA-256
`0bb0859a1e5ebdc2b725932317d472a3474552e33664378e7d8b8c735194c20f`.

For dendritic inhibition, the MPI rank owning the source registers an event
detector before the target rank connects its receiver. The simulator checks
detector and receiver counts, paired segments, connectors and conductances.

After triad placement, the simulator compares retinal and local contact counts
for each target against SONATA and verifies that each dLGN cell occurs once.
A mismatch stops the run before integration. A successful check writes
`contact_audit.json`. The count check cannot detect source swaps that preserve
each target's totals within an input class.

## Verification results

| Command | Scope and result |
|---|---|
| `python -m tests.weights networks/full_scale` | Checked both contact arrays against the reference network dimensions above. |
| `python -m tests.rebuild_weights` | Recomputed all 5,809,670 conductances on the fixed topology. The maximum absolute difference was 3.47 × 10⁻¹⁸ µS. |
| `python -m tests.build_scales` | Checked all 27 pathway types on a compact BMTK network with synthetic connectivity. |
| `bash tests/smoke.sh` | Verified local and remote event delivery and ran an extracted triad on one and two MPI ranks. |

On the reference topology, seed `20261118` reproduced the allocation of
120,145 triads byte for byte. All three conductances per triad matched the
archived MPI placement records.

## Validation scope

We checked synaptic conductances and triad assignments on the full reference
network. The [installation tests](installation_verification.md) assessed
simulation on one and two MPI ranks using an extracted triad and a 75-cell
dLGN network. These tests did not rebuild the full topology, rerun the
full network with MPI or compare the resulting spike trains with the
archived simulation outputs.
