"""Export dLGN dimensions and population sizes for S8 Table."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    network = HERE.parents[1] / "networks/full_scale"
    with h5py.File(network / "rgc_nodes.h5") as rgc, h5py.File(
        network / "lgn_nodes.h5"
    ) as lgn:
        n_rgc = len(rgc["nodes/rgc/node_id"])
        types = lgn["nodes/lgn/node_type_id"][:]
    with (HERE / "reduced_populations.csv").open(newline="") as reduced:
        header, *rows = csv.reader(reduced)
    full = [
        "Full scale",
        1000,
        700,
        500,
        n_rgc,
        np.count_nonzero(types < 2000),
        np.count_nonzero(types >= 2000),
    ]
    with (output / "S8_Table.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows([header, full, *rows])


if __name__ == "__main__":
    main()
