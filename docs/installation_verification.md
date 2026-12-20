# Installation verification

The release directory was copied to a temporary checkout without compiled
mechanisms or cached Python modules. The tests used a fresh Python 3.8
virtual environment with dependencies installed from requirements.txt
and the public NEURON 8.0.2 wheel. The BMTK wheel checksum matched the
one listed in validation.md. Open MPI 5.0.8 was supplied by the host.

## Building and running

- pip check passed. All 12 mechanism sources compiled with nrnivmodl.
- The compact BMTK fixture exercised all 27 pathway entries and matched
  the saved pathway scales and delays.
- A seeded topology built with the normal connection rules used the
  full retinal mosaic and 75 dLGN cells. The test called the builder
  functions with a reduced dLGN population, then froze weights and
  assigned 12 triad contacts. With synthetic retinal input, 15 ms runs
  on one and two ranks both retained 11,708 retinal and 124 local
  synaptic contacts. The two-rank run reported all 120 expected
  dendritic receivers and source detectors.
- The documented smoke test ran the extracted triad on one and two ranks.
  Its negative checks rejected a displaced contact and an inconsistent
  triad table.
- The 15 primary archive-based figure entry points and six standalone
  table entry points ran successfully. The S2 Table used its documented
  additional eFEL dependency and pdfLaTeX. These runs validate artifact
  generation under the installed dependencies. The archived analysis
  inputs and optional upstream workflows retain the scope stated in
  each figure's instructions.

## MPI setup

Build mpi4py with the MPI compiler wrapper for the same library used by
mpiexec and NEURON. On this host, a compiler flag inherited from the base
Python selected a linker from another Conda environment. Selecting the
system compiler and removing that inherited flag resolved the build.

Some MPI installations supply libmpi.so as a linker script. When NEURON's
dynamic loader cannot open it, point MPI_LIB_NRN_PATH to the actual MPI
shared library from the same installation. For example

```bash
export MPI_LIB_NRN_PATH=/path/to/mpi/lib/libmpi.so.40
```

On a headless worker with a stale forwarded DISPLAY, unset DISPLAY before
starting NEURON. The simulator checks that NEURON and mpi4py agree on rank
and process count before creating an output directory.

Both the extracted triad and the 75-cell dLGN network ran successfully
on one and two MPI ranks. See [network validation](validation.md#validation-scope)
for the checks performed on the full reference network.
