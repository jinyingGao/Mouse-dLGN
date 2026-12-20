# S7 Table · Final synaptic weight parameters

Run from the repository root.

```bash
python -m tables.s7.build results/s7
```

The command reads the full-scale SONATA edge type CSVs and converts
the pathway weight parameter from μS to nS. It checks that each
inhibitory pathway shares one parameter across its target subtypes.
The output preserves the network's stored precision. The manuscript
table uses rounded values. The simulation uses separately stored
per-contact weights generated from these pathway parameters.
