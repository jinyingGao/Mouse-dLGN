"""Rebuild S12 from archived matched decoder fold scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from figures.s8_s11.plot import ax, box, colors, names, offsets, save, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(Path(__file__).with_name("folds.csv.gz"))
    groups = folds.groupby(["session", "units", "draw", "source"])["n_correct"]
    assert groups.size().eq(5).all()
    accuracy = groups.sum() / 40
    paired = (
        accuracy.groupby(["session", "units", "source"]).mean().unstack().reset_index()
    )
    paired["model_minus_allen"] = paired["Full model"] - paired["Allen"]
    paired.to_csv(output / "paired_accuracy.csv", index=False)
    start(137, 143)
    a = ax(17, 8, 121, 113)
    q = paired[["Full model", "Allen"]].values * 100
    assert q.shape == (20, 2) and np.allclose(
        np.round(np.median(q, axis=0), 1), [59.8, 39.6]
    )
    for g in range(2):
        x = 0.08 if not g else 0.92
        box(a, q[:, g], x, g, "dots", 0.42)
        a.scatter(
            x + offsets(q[:, g]),
            q[:, g],
            s=20,
            c=colors[g],
            edgecolors="white",
            lw=0.5,
            zorder=4,
        )
    a.axhline(12.5, ls=":", c="#586675", lw=0.85)
    a.set(
        xlim=(-0.34, 1.34),
        ylim=(0, 100),
        yticks=np.arange(0, 101, 20),
        ylabel="Decoding accuracy (%)",
    )
    a.set_xticks([0.08, 0.92], names)
    save(12, output)


if __name__ == "__main__":
    main()
