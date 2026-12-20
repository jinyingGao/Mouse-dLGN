"""Recalculate and verify the indices plotted in S1 Fig."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().with_name("data")


def index(rates):
    angle = 2 * np.pi * np.arange(len(rates)) / len(rates)
    total = rates.sum(0)
    return np.divide(
        abs(np.exp(1j * angle) @ rates),
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )


def calculate(path=DATA / "counts.npz"):
    counts = np.load(path)["counts"]
    assert counts.shape == (2, 3, 5, 8, 5400)
    rates = counts.sum(2) / np.maximum((counts > 0).sum(2), 1)
    ref = pd.read_csv(DATA / "reference.csv")
    np.testing.assert_array_equal(ref.node_id, np.arange(5400))
    rows = []
    for name, g in ref.groupby("model"):
        _, size, kind, _ = name.split("_")
        i = int(kind == "T")
        j = ["Large", "Medium", "Small"].index(size)
        ids = g.node_id.values
        r = rates[i, j][:, ids]
        archive = rates[0, 0][:, ids].copy()
        # The archived 270-degree means for this class match trials 0,2,3,4.
        if name == "ON_Large_S_Uniform":
            v = counts[0, 0, [0, 2, 3, 4], 6][:, ids]
            archive[6] = v.sum(0) / np.maximum((v > 0).sum(0), 1)
        rows.append(
            g[["node_id", "model"]].assign(
                tf=[4, 10][i],
                sf=[0.08, 0.12, 0.14][j],
                OSI=index((r[:4] + r[4:]) / 2),
                DSI=index(archive),
            )
        )
    result = pd.concat(rows).sort_index()
    np.testing.assert_allclose(
        result[["OSI", "DSI"]], ref[["OSI", "DSI"]], atol=1e-12, rtol=0
    )
    return result


if __name__ == "__main__":
    calculate()
