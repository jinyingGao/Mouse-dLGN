# Retinal inputs

Run from the project root using unmodified BMTK 1.1.2. The default network is networks/full_scale. The generators expect the full 43,016-cell RGC population. Set --network to a matching SONATA directory when working with a new network. Use a fresh output path for each condition and trial. The output contains spikes/rgc/node_ids and spikes/rgc/timestamps in milliseconds for dlgn.run.

## Run dLGN with archived RGC spikes

The [grating inventory](gratings.csv) lists the 80 RGC spike files used in the paper across eight directions, two frequency pairs and five trials per condition. Each file covers 1,200 ms. After compiling the mechanisms, verify the files and run trial 0 on a compute node.

```bash
python -m stimuli.verify ../Mouse-dLGN-data/gratings
mpiexec -n 90 python -m dlgn.run networks/full_scale ../Mouse-dLGN-data/gratings/trial00/tf8_sf0.04_theta0_phase0.h5 outputs/dsi00 --duration 1200
```

## Generate RGC spikes from visual stimuli

For a new simulation, generate retinal spikes and pass the resulting HDF5 file to the same dLGN runner. Use the archived inputs above when the exact spike trains used in the paper are required.

The `dsi` and `osi` presets use 0.04 cpd at 8 Hz and 0.08 cpd at 4 Hz, respectively. Set `--theta` in 45° increments from 0° to 315°. Grating and shape simulations derive a deterministic seed from the condition, trial and cell ID.

Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 for MPI jobs. Adjust the number of processes to the allocated resources. Single-process execution also works. Supply the images separately.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mpiexec -n 4 python -m mpi4py -m stimuli.generate dsi outputs/dsi_input.h5 --theta 0 --trial 0
mpiexec -n 90 python -m dlgn.run networks/full_scale outputs/dsi_input.h5 outputs/dsi_new00 --duration 1200
```

Other stimulus examples require only the retinal generator.

```bash
mpiexec -n 4 python -m mpi4py -m stimuli.generate flash_off outputs/off.h5 --trial 0
mpiexec -n 4 python -m mpi4py -m stimuli.generate flash_on outputs/on.h5 --trial 0
mpiexec -n 4 python -m mpi4py -m stimuli.generate sdk outputs/scene000.h5 --trial 0 --index 0 --image scene.000.gray_120x240.png
mpiexec -n 4 python -m mpi4py -m stimuli.generate shape outputs/shape0001.h5 --trial 0 --index 1 --image 0001.npy
mpiexec -n 4 python -m mpi4py -m stimuli.gabor --trial 0 --run-dir outputs/gabor00
```

| Condition | Background and stimulus | Input |
|---|---|---|
| Flash | 50 ms gray, 350 ms ON or OFF | Generated at 400 Hz |
| SDK | 100 ms gray, 500 ms image | 120 by 240 uint8 grayscale PNG or NumPy array, index 0–117 |
| Shape | 50 ms gray, 250 ms image | Prepared 120 by 240 contrast array in [-1,1] |
| Gabor | 100 ms gray, 250 ms patch | 81 positions, three orientations, trials 0–2 |

SDK and shape inputs also support NumPy movies sampled at 1,000 Hz that include the initial gray period. The analysis scripts define the response windows.

## Input checks

Use `python -m tests.stimuli --help` for comparisons with reference spike files. To check the Gabor filters without generating a trial, run

```bash
python -m stimuli.gabor --trial 0 --run-dir outputs/gabor00 --validate-only
```
