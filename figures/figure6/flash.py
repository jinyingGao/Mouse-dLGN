"""Extract RC events for Flash ON and compute paired response changes."""

from pathlib import Path
import argparse
import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

N = 31000
DATA = Path(__file__).resolve().with_name("data")


def extract(root, out, onset_ms=500):
    for trial in range(5):
        for cond in ["full", "no_dend_RC"]:
            folder = (
                "output_trials2_to5"
                if trial
                else "output"
                if cond == "full"
                else "output_ablations_trial1"
            )
            files = sorted((root / folder).glob("rank*.h5"))
            assert len(files) == 90
            ids, times = [], []
            for path in files:
                with h5py.File(path) as f:
                    g = f[f"trial{trial:02d}/{cond}"]
                    n, t = g["node_ids"][:], g["spike_times_ms"][:]
                    use = (n < N) & (t >= onset_ms - 500) & (t < onset_ms + 250)
                    ids.append(n[use].astype(np.uint16))
                    times.append(t[use] - onset_ms)
            np.savez_compressed(
                out / f"{cond}_{trial}.npz",
                ids=np.concatenate(ids),
                times=np.concatenate(times),
            )


def measure(folder, cond):
    hist = np.zeros((N, 50))
    first, span, late, pop = [], [], [], []
    for trial in range(5):
        with np.load(folder / f"{cond}_{trial}.npz") as data:
            ids, t = data["ids"], data["times"]
        base = (t < 0).sum() / N / 0.5
        ids, t = ids[t >= 0], t[t >= 0]
        r = gaussian_filter1d(
            np.histogram(t, np.arange(251))[0] / N / 0.001, 5, mode="nearest"
        )
        y = r - base
        i = y.argmax()
        level = y[i] / 2
        left = np.flatnonzero(y[:i] < level)[-1]
        right = i + 1 + np.flatnonzero(y[i + 1 :] < level)[0]

        def crossing(a, b):
            return np.interp(level, [y[a], y[b]], [a, b])

        width = crossing(right, right - 1) - crossing(left, left + 1)
        late.append(np.bincount(ids[t >= 100], minlength=N) / 0.15)
        pop.append([width, i + 0.5, late[-1].mean()])
        a, b = np.full(N, np.inf), np.full(N, -np.inf)
        np.minimum.at(a, ids, t)
        np.maximum.at(b, ids, t)
        a[np.isinf(a)] = np.nan
        first.append(a)
        span.append(np.where(np.bincount(ids, minlength=N) >= 2, b - a, np.nan))
        np.add.at(
            hist, (ids, np.searchsorted(np.arange(0, 251, 5), t, side="right") - 1), 1
        )
    sm = gaussian_filter1d(hist, 1, axis=1, mode="nearest")
    valid = sm.sum(1) > 0
    cum = sm[valid].cumsum(1)
    cum /= cum[:, -1, None]

    def quantile(q):
        k = (cum < q).sum(1)
        j = np.arange(len(k))
        prev = np.where(k, cum[j, k - 1], 0)
        return 5 * k + 5 * (q - prev) / (cum[j, k] - prev)

    cells = pd.DataFrame(
        dict(
            first_latency_ms=pd.DataFrame(first).median(axis=0),
            late_hz=np.mean(late, axis=0),
        )
    )
    cells.loc[valid, "PSTH_peak_ms"] = sm[valid].argmax(1) * 5 + 2.5
    cells.loc[valid, "PSTH_spread_ms"] = quantile(0.75) - quantile(0.25)
    return (
        pd.DataFrame(pop, columns=["FWHM_ms", "peak_time_ms", "late_hz"]),
        cells,
        np.array(span),
    )


def analyze(folder, out):
    p, c, s = measure(folder, "full")
    q, d, t = measure(folder, "no_dend_RC")
    population = (
        (q - p)
        .rename_axis("trial")
        .reset_index()
        .melt("trial", var_name="metric", value_name="change")
    )
    population.trial += 1
    population.change = population.change.round(6)
    population.to_csv(out / "population.csv", index=False)
    diff = d - c
    diff["spike_span_ms"] = pd.DataFrame(t - s).mean(axis=0)
    diff[diff.abs() < 1e-6] = 0
    diff.to_csv(out / "cell_changes.csv", index_label="node_id")
    summary = diff.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
    summary.columns = ["p05", "q25", "median", "q75", "p95"]
    summary["n_cells"] = diff.count()
    summary.to_csv(out / "single.csv", index_label="metric")
    print(summary)
    return population, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--raw", type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if a.raw:
        extract(a.raw, a.output)
    analyze(a.output if a.raw else DATA, a.output)
