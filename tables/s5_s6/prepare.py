"""Extract sufficient spike counts from the archived sensitivity simulations."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SEEDS = (20261118, 20261119, 20261120)


def extract(root, output):
    rows = []
    convergence = []
    for seed in SEEDS:
        suffix = "2026-11-18" if seed == SEEDS[0] else f"seed{seed}"
        phase = root / f"R3_M4_phase1_250um_{suffix}"
        conditions = {name: phase / name for name in ("p00", "p10", "p20")}
        if seed == SEEDS[0]:
            ranges = root / f"R3_M4_convergence_ranges_250um_seed{seed}"
            conditions.update({name: ranges / name for name in ("low", "high")})
        for name, folder in conditions.items():
            cells = pd.read_csv(folder.parent / "cell_selection.csv")
            inputs = pd.read_csv(folder / "realized_convergence.csv")
            for cell in inputs.itertuples():
                convergence.append((seed, name, cell.node_id, cell.n_inputs))
            with h5py.File(folder / "calibration_results.h5") as source:
                keys = [key for key in source if key.endswith("_full")]
                assert len(keys) == 3
                for key in keys:
                    ids = source[key]["spike_node_ids"][:]
                    times = source[key]["spike_times_ms"][:]
                    for pop, is_rc, size in [("RC", True, 2448), ("IN", False, 256)]:
                        selected = cells.loc[cells.is_RC == is_rc, "node_id"]
                        assert len(selected) == size
                        keep = np.isin(ids, selected)
                        for stimulus, onset in [("bright", 500), ("dark", 1250)]:
                            events = keep & (times >= onset) & (times < onset + 250)
                            histogram = np.histogram(times[events] - onset, np.arange(0, 251, 5))[0]
                            baseline = np.count_nonzero(keep & (times >= onset - 500) & (times < onset))
                            silent = size - len(np.unique(ids[events]))
                            rows.append([seed, name, key, pop, stimulus, size, silent, baseline, *histogram])
    keys = ["seed", "condition", "trial", "population", "stimulus"]
    pd.DataFrame(rows, columns=keys + ["n_cells", "silent", "baseline"] + [f"bin_{i}" for i in range(50)]).to_csv(output / "spike_counts.csv", index=False)
    pd.DataFrame(convergence, columns=["seed", "condition", "node_id", "n_inputs"]).to_csv(output / "convergence.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    extract(args.archive, args.output)
