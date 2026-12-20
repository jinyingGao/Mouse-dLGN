"""Recompute S7 CDFs and normalized Wasserstein distances."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

HERE = Path(__file__).resolve().parent


def analyze(out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(HERE / "model_counts.npz") as model:
        rates = model["counts"].astype(np.int64) * 4
    e = pd.read_csv(HERE / "allen_resamples.csv")
    assert rates.shape == (5, 2, 34096)
    assert e.groupby(["session_id", "unit_id"]).size().eq(32).all()
    curves = []
    stats = []
    for j, col in enumerate(["bright", "dark"]):
        grid = np.unique(np.r_[0, rates[:, j].ravel(), e[col + "_hz"]])
        for split in ["train", "heldout"]:
            v = np.sort(e.loc[e.split == split, col + "_hz"].to_numpy())
            for x, y in zip(grid, np.searchsorted(v, grid, side="right") / len(v)):
                curves.append((col, "Allen " + split, x, y, np.nan))
            for pop, sl in [("RC", slice(0, 31000)), ("IN", slice(31000, None))]:
                block = rates[:, j, sl]
                for k, q in enumerate(block):
                    stats.append(
                        (
                            k + 1,
                            pop,
                            col,
                            split,
                            wasserstein_distance(np.log1p(q), np.log1p(v)) / np.log(13),
                        )
                    )
                if split == "heldout":
                    ys = np.array(
                        [
                            np.searchsorted(np.sort(q), grid, side="right") / len(q)
                            for q in block
                        ]
                    )
                    for x, y, sd in zip(grid, ys.mean(axis=0), ys.std(axis=0, ddof=1)):
                        curves.append((col, pop, x, y, sd))
    df = pd.DataFrame(
        curves, columns=["color", "series", "rate_hz", "mean_cdf", "sd_cdf"]
    )
    loss = pd.DataFrame(
        stats, columns=["trial", "population", "color", "split", "normalized_W1"]
    )

    df.to_csv(out / "S7_curves.csv", index=False)
    loss.to_csv(out / "S7_distances.csv", index=False)
    summary = (
        loss.groupby(["trial", "split"])
        .normalized_W1.mean()
        .groupby("split")
        .agg(["mean", "std"])
    )
    summary.to_csv(out / "S7_summary.csv")
    return df
