"""Generate S13, S14 and S9 from archived model responses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from figures.figure6.flash import DATA, measure
from figures.s8_s11 import plot as style
from figures.s8_s11.plot import ax, blue, ink, label, save, start

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for color, folder in [("bright", DATA), ("dark", HERE / "dark")]:
        p, c, s = measure(folder, "full")
        q, d, t = measure(folder, "no_dend_RC")
        for name, frame in [("intact", p), ("ablated", q), ("difference", q - p)]:
            for metric in frame:
                rows.append(
                    (color, metric, name, frame[metric].mean(), frame[metric].std())
                )
    pd.DataFrame(rows, columns=["color", "metric", "condition", "mean", "sd"]).to_csv(
        output / "S9_Table.csv", index=False, float_format="%.2f"
    )
    diff = d - c
    diff["spike_span_ms"] = pd.DataFrame(t - s).mean(axis=0)
    diff[diff.abs() < 1e-6] = 0
    single = diff.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
    single.columns = ["p05", "q25", "median", "q75", "p95"]
    single["n_cells"] = diff.count()
    single.to_csv(output / "S13_quantiles.csv", index_label="metric")
    start(86)
    d = single
    for j in range(2):
        a = ax(45, 10, 70, 62) if not j else ax(131, 10, 41, 62)
        label(0.3 if not j else 120, 5, j)
        a.grid(False)
        a.grid(axis="x", lw=0.4, color="#e1e7eb")
        a.axvline(0, color=ink, ls="--", lw=0.8)
        keys = (
            ["first_latency_ms", "PSTH_peak_ms", "PSTH_spread_ms", "spike_span_ms"]
            if not j
            else ["late_hz"]
        )
        for i, key in enumerate(keys):
            r = d.loc[key]
            for x1, x2, lw in [(r.p05, r.p95, 1.1), (r.q25, r.q75, 4)]:
                a.plot([x1, x2], [i, i], lw=lw, c=blue, solid_capstyle="round")
            a.plot(r["median"], i, "o", ms=5.6, mec="white", mew=0.7, mfc=ink)
        a.set_ylim(len(keys) - 0.5, -0.5)
        if not j:
            a.set_yticks(
                range(4),
                [
                    "First-spike latency",
                    "PSTH peak time",
                    "PSTH spread",
                    "First-to-last spike\ninterval",
                ],
            )
            a.set(
                xlim=(-105, 60),
                xticks=np.arange(-100, 51, 25),
                xlabel="Change in timing (ms)",
            )
        else:
            a.set(
                yticks=[],
                xlim=(-2, 11),
                xticks=np.arange(-2, 11, 2),
                xlabel="Change in late firing rate (Hz)",
            )
    save(13, output)
    from matplotlib import ticker

    df = (
        pd.read_csv(HERE / "decoding_draws.csv")
        .query("n_RC>=25")
        .set_index(["n_RC", "draw"])
    )
    assert df.index.is_unique and df.groupby(level=0).size().eq(100).all()
    g = df.groupby(level=0)
    m = g.mean()
    lo, hi = g.quantile(0.25), g.quantile(0.75)
    gain = df.iloc[:, 1:].rsub(df.Intact, axis=0).groupby(level=0).mean()
    start(100)
    fig = style.f
    a = fig.add_axes([0.09, 0.14, 0.89, 0.72])
    b = a.inset_axes([0.492, 0.183, 0.495, 0.465])
    x = m.index.to_numpy()
    labels = ["25", "50", "100", "200", "500", "1k", "2k"]
    names = [
        "Intact",
        "Dendritic inhibition removed",
        "Uniform intrinsic parameters",
        "Local RGC shuffle",
    ]
    c = ["#21365D", "#DB6028", "#8463A8", "#008775"]
    for i, col in enumerate(m):
        a.fill_between(
            x, lo[col].to_numpy(), hi[col].to_numpy(), color=c[i], alpha=0.09, lw=0
        )
        a.plot(
            x,
            m[col],
            label=names[i],
            color=c[i],
            marker=["o", "s", "^", "D"][i],
            linestyle=["-", "--", (0, (4, 1.6, 1, 1.6)), (0, (1.4, 1.2))][i],
            lw=1.32 if not i else 1.1,
            ms=[3.8, 3.4, 4, 3.2][i],
            mec=c[i],
            mew=0.75,
            mfc="white" if i >= 2 else c[i],
            zorder=6 - i,
        )
    a.set_xscale("log")
    a.set_xticks(x, labels)
    a.xaxis.set_minor_locator(ticker.NullLocator())
    a.set(
        xlim=(22, 2340),
        ylim=(30, 104),
        yticks=[30, 50, 70, 90, 100],
        ylabel="Decoding accuracy (%)",
        xlabel="Number of RCs",
    )
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.53, 1.008),
        frameon=False,
        ncol=2,
        columnspacing=2.5,
        handlelength=2.6,
        handletextpad=0.55,
        labelspacing=0.45,
    )
    j = np.arange(len(x))
    for i, col in enumerate(gain):
        b.bar(j + (i - 1) * 0.235, gain[col], 0.209, color=c[i + 1], lw=0)
    b.axhline(0, color="#475363", lw=0.58)
    b.set_xticks(j, labels)
    b.set(ylim=(-3, 7), xlim=(-0.55, 6.5), yticks=[-2, 0, 2, 4, 6])
    b.set_title("Intact − variant (pp)", fontsize=8, pad=3)
    b.tick_params(pad=1.5)
    save(14, output)


if __name__ == "__main__":
    main()
