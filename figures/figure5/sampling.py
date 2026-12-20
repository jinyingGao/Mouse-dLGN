"""Regenerate and verify the two archived sets of readout IDs."""

import numpy as np
import h5py
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .plot import DATA, NETWORK


def centers(x, z):
    return np.rad2deg(np.tan(np.deg2rad(np.column_stack((0.128 * x, 0.13 * z)))))


def main():
    small = np.load(DATA / "geometry_1_64.npz")
    target = small["types"]
    with h5py.File(NETWORK / "lgn_nodes.h5") as f:
        g = f["nodes/lgn"]
        types = g["node_type_id"][:]
        ix = g["node_group_index"][:]
        x, z = (g["0/" + c][:][ix] for c in ["x", "z"])
    rng = np.random.default_rng(20261201)
    ids = np.empty((1000, len(target)), dtype=int)
    # Preserve the order of random draws in the three-scale experiment.
    for groups in [np.load(DATA / "geometry_1_16.npz")["types"], types]:
        for kind in np.unique(target):
            pool = np.flatnonzero(groups == kind)
            col = target == kind
            for row in ids:
                row[col] = rng.choice(pool, size=col.sum(), replace=False)
    archive = np.load(DATA / "samples.npz")
    np.testing.assert_array_equal(ids, archive["broad"])
    core = (abs(x) <= 62.5) & (abs(z) <= 43.75)
    rng = np.random.default_rng(20261129)
    for kind in np.unique(target):
        a = np.flatnonzero(target == kind)
        b = np.flatnonzero(core & (types == kind))
        costs = cdist(centers(small["x"], small["z"])[a], centers(x, z)[b])
        for row in ids:
            i, j = linear_sum_assignment(costs + rng.gumbel(scale=1, size=len(b)))
            row[a[i]] = b[j]
    np.testing.assert_array_equal(ids, archive["central"])
    print("Both sets of 1,000 draws verified.")


if __name__ == "__main__":
    main()
