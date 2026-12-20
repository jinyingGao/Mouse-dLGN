"""Pack processed Allen LGd condition rates and flash presentation counts."""

import argparse
from pathlib import Path
import numpy as np
import h5py


def pack(root, flash_file, output):
    data = {}
    with h5py.File(flash_file) as f:
        mask = (
            (f["color"][:] == -1)
            & f["baseline_is_gray"][:].astype(bool)
            & ~f["invalid_baseline"][:].astype(bool)
            & ~f["invalid_stimulus"][:].astype(bool)
        )
        np.testing.assert_array_equal(
            mask, (f["color"][:] == -1) & f["valid_paired_windows"][:].astype(bool)
        )
        data["dark_units"] = f["unit_id"][:][mask]
        data["dark_counts"] = f["stimulus_count"][:][mask]

    def read(path):
        return np.load(root / path).ravel()

    data["flash"] = np.stack(
        [
            read(f"LGd_flashes_data/LGd_flashes_color{i}.0_firingrate.npy")
            for i in [1, -1]
        ]
    )
    data["dg"] = np.stack(
        [
            read(
                f"LGd_DG_data/LGd_DG_orientation{i}.0_spatial0.04_temporal8.0_firingrate.npy"
            )
            for i in range(0, 360, 45)
        ]
    )
    data["sg"] = np.stack(
        [
            [
                read(
                    f"LGd_SG_data/LGd_SG_orientation{i}.0_spatial0.08_phase{phase}_firingrate.npy"
                )
                for i in range(0, 180, 30)
            ]
            for phase in [0.0, 0.25, 0.5, 0.75]
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    print({k: v.shape for k, v in data.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rates", type=Path)
    p.add_argument("flash_file", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pack(args.rates, args.flash_file, args.output)
