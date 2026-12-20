"""Recalculate Fig. 2C selectivity from the RGC test-population spikes."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data")


def calculate():
    ref = pd.read_csv(DATA / "reference.csv")
    if (
        len(ref) != 800
        or not ref.node_id.is_unique
        or not (ref.groupby("pop_name").size() == 100).all()
    ):
        raise ValueError("Expected 100 cells per RGC class")
    groups = []
    for tf, group in ref.groupby("tf"):
        ids = group.node_id.to_numpy()
        counts = np.zeros((5, 8, len(ids)))
        with np.load(DATA / f"dg_{tf}Hz.npz") as events:
            for t in range(5):
                for j, angle in enumerate(range(0, 360, 45)):
                    key = f"{t}_{angle}"
                    cells = events["id_" + key]
                    times = events["time_" + key]
                    counts[t, j] = np.bincount(
                        cells[times > 200], minlength=ids.max() + 1
                    )[ids]
        n = (counts > 0).sum(0)
        rates = (counts.sum(0) / np.maximum(n, 1)).T
        out = group[["node_id", "pop_name", "tf"]].copy()
        for j, angle in enumerate(range(0, 360, 45)):
            out[f"count_{angle}"] = rates[:, j]
        for metric, matrix in [
            ("DSI", rates),
            ("OSI", (rates[:, :4] + rates[:, 4:]) / 2),
        ]:
            theta = np.arange(matrix.shape[1]) * 2 * np.pi / matrix.shape[1]
            total = matrix.sum(1)
            out[metric] = np.divide(
                abs(matrix @ np.exp(1j * theta)),
                total,
                out=np.zeros(len(ids)),
                where=total > 0,
            )
            print(
                tf,
                metric,
                "max absolute difference",
                abs(out[metric] - group[metric]).max(),
            )
        groups.append(out)
    out = pd.concat(groups).sort_index()
    np.testing.assert_allclose(
        out[["DSI", "OSI"]], ref[["DSI", "OSI"]], atol=1e-12, rtol=0
    )
    edges = np.arange(0, 0.4, 0.025)
    for name, sub in out.groupby("pop_name"):
        for k in ["DSI", "OSI"]:
            np.testing.assert_array_equal(
                np.histogram(sub[k], edges)[0],
                np.histogram(ref.loc[sub.index, k], edges)[0],
            )
    return out


if __name__ == "__main__":
    calculate()
