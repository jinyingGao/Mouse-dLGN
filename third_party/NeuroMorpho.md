# Neuronal morphologies

The SWC files in [components/morphologies](../components/morphologies) are
adapted from NeuroMorpho.Org (RRID:SCR_002145). The source reconstructions
are shared under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
See the [repository terms](https://cng.gmu.edu/useterm.jsp).
The links below identify the source records. Model IDs refer to the
[SONATA node types](../networks/full_scale/lgn_node_types.csv).

| Archive | Local SWC file | NeuroMorpho.Org ID | Model IDs |
|---|---|---|---|
| vonEngelhardt | 13032018P26-33KO1.CNG.swc | [NMO_194361](https://neuromorpho.org/api/neuron/id/194361) | 1000 |
| vonEngelhardt | 14032018P26-33WT1.CNG.swc | [NMO_194346](https://neuromorpho.org/api/neuron/id/194346) | 1100 |
| vonEngelhardt | 08022018P26-33WT2.CNG.swc | [NMO_194368](https://neuromorpho.org/api/neuron/id/194368) | 1200 |
| Halnes | Morf-default.CNG.swc | [NMO_35144](https://neuromorpho.org/api/neuron/id/35144) | 2000, 2300 |
| Halnes | Morf-smaller.CNG.swc | [NMO_35145](https://neuromorpho.org/api/neuron/id/35145) | 2100, 2400 |
| Halnes | Morf-bigger.CNG.swc | [NMO_35143](https://neuromorpho.org/api/neuron/id/35143) | 2200, 2500 |

## Adaptations

Relative to the NeuroMorpho.Org CNG files, the relay-cell models use
a single soma point, two axon points and an adjusted proximal dendritic
radius. The Default and Smaller interneuron files simplify the soma.
The Bigger file retains multiple soma points and changes a dendritic
attachment. All three interneuron files include two added axon points.
Use the supplied SWC files to reproduce the model geometry.

## References

- Hetsch F et al. (2022). [CKAMP44 controls synaptic function and strength of relay neurons during early development of the dorsal lateral geniculate nucleus](https://doi.org/10.1113/JP283172).
- Halnes G et al. (2011). [A multi-compartment model for interneurons in the dorsal lateral geniculate nucleus](https://doi.org/10.1371/journal.pcbi.1002160).
- Tecuatl C, Ljungquist B, Ascoli GA (2024). [Accelerating the continuous community sharing of digital neuromorphology data](https://doi.org/10.1096/fba.2024-00048).
