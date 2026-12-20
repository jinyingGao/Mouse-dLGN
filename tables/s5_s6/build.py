"""Generate S5 and S6 from trial-level spike counts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
METRICS = ["rate_hz", "silent_pct", "FWHM_ms"]
GROUPS = ["population", "stimulus", "condition"]


def width(histogram, baseline, population_size):
    rates = gaussian_filter1d(histogram / population_size / .005, 1, mode="nearest")
    rates -= baseline / population_size / .5
    peak = left = right = rates.argmax()
    half = rates[peak] / 2
    while left > 0 and rates[left - 1] >= half:
        left -= 1
    while right < 49 and rates[right + 1] >= half:
        right += 1
    if half <= 0 or left == 0 or right == 49:
        return np.nan
    start = np.interp(half, rates[[left - 1, left]], 2.5 + 5 * np.array([left - 1, left]))
    stop = np.interp(half, rates[[right + 1, right]], 2.5 + 5 * np.array([right + 1, right]))
    return stop - start


def build(inputs, output):
    data = pd.read_csv(inputs / "spike_counts.csv")
    hist = data[[f"bin_{i}" for i in range(50)]].to_numpy()
    data["rate_hz"] = hist.sum(axis=1) / data.n_cells / .25
    data["silent_pct"] = 100 * data.silent / data.n_cells
    data["FWHM_ms"] = [width(h, b, n) for h, b, n in zip(hist, data.baseline, data.n_cells)]
    first = data[data.condition.isin(["p00", "p10", "p20"])]
    second = data[(data.seed == 20261118) & data.condition.isin(["low", "p10", "high"])]
    assert len(first) == 108 and len(second) == 36
    trials = [first.groupby(["seed", *GROUPS])[METRICS].mean().reset_index(), second]
    output.mkdir(parents=True, exist_ok=True)
    for number, frame in zip((5, 6), trials):
        table = frame.groupby(GROUPS)[METRICS].agg(["mean", "std"])
        table.columns = ["_".join(column) for column in table.columns]
        table.to_csv(output / f"S{number}_Table.csv", float_format="%.2f")
    convergence = pd.read_csv(inputs / "convergence.csv")
    convergence.groupby(["seed", "condition"]).n_inputs.agg(["count", "mean", "median"]).to_csv(
        output / "convergence_summary.csv", float_format="%.2f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=HERE)
    args = parser.parse_args()
    build(args.inputs, args.output)
