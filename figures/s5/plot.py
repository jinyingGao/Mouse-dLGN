"""S5. Compare flash polarity preferences across three populations."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, gaussian_kde
from figures.figure4.analyze import ooi
from figures.s2_s4 import plot as s

ROOT = Path(__file__).resolve().parents[2]


def responses():
    path = ROOT / "figures/figure4/data"
    with np.load(path / "allen.npz") as f:
        allen = ooi(*f["flash"])
    with np.load(path / "model.npz") as f:
        model = np.stack([f[k] for k in ("on", "off")])
    with np.load(ROOT / "tables/s1/counts.npz") as f:
        retina = f["flash"][:, :5]

    def paired(counts):
        on, off = counts.mean(1) / 0.25
        keep = (on > 0) & (off > 0)
        return ooi(on[keep], off[keep])

    return [allen[np.isfinite(allen)], paired(retina), paired(model)]


def categories(v):
    # Preserve raw OOI for histograms, ECDF and KS. Include both endpoints in the mixed group.
    edge = np.isclose(np.abs(v), 0.5, atol=1e-12, rtol=0)
    return np.where(edge, 1, np.where(v < -0.5, 0, np.where(v > 0.5, 2, 1)))


def frac(v):
    return np.bincount(categories(v), minlength=3) / len(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    out = p.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    data = responses()
    # Reproduce the Figure 4 CSV readback before binning boundary values.
    for i, name in [(0, "allen"), (2, "dlgn")]:
        path = out / (name + "_OOI.csv")
        pd.Series(data[i], name="OOI").to_csv(path, index=False)
        data[i] = pd.read_csv(path).OOI.values
    np.savez_compressed(out / "OOI.npz", allen=data[0], rgc=data[1], dlgn=data[2])
    print("Allen vs dLGN similarity", 1 - ks_2samp(data[0], data[2]).statistic)
    assert [len(v) for v in data] == [742, 39378, 27102]
    assert round(1 - ks_2samp(data[0], data[2]).statistic, 4) == 0.8950
    summary = []
    for name, v in zip(["Allen LGd", "RGC model", "dLGN model"], data):
        for label, k in zip(["OFF", "ON-OFF", "ON"], range(3)):
            n = int((categories(v) == k).sum())
            summary.append((name, label, len(v), n, n / len(v)))
    pd.DataFrame(
        summary, columns=["population", "class", "total", "count", "fraction"]
    ).to_csv(out / "S5_counts.csv", index=False)
    s.canvas(145)
    for i, (a, name, col) in enumerate(
        zip(
            data,
            ["Allen LGd", "RGC model", "dLGN model"],
            [s.orange, "#288C83", s.blue],
        )
    ):
        h = 48 * i
        s.panel(0, h + 3, chr(65 + i))
        s.txt(8, h + 3, name, True, "left")
        ax = s.axis(14, h + 9, 43, 29)
        b = s.axis(74, h + 9, 43, 29)
        c = s.axis(132, h + 9, 41, 29)
        x = np.linspace(-1.1, 1.1, 440)
        ax.hist(
            a,
            bins=np.linspace(-1, 1, 41),
            density=True,
            edgecolor="white",
            lw=0.3,
            color=col,
            alpha=0.42,
        )
        ax.plot(x, gaussian_kde(a)(x), c=col, lw=1.12)
        ax.set(ylabel="Density", ylim=(0, 2), yticks=[0, 1, 2])
        for v in (ax, b):
            v.axvline(0, ls="--", lw=0.55, c="#707070")
            v.set(
                xlim=(-1.1, 1.1),
                xticks=[-1, -0.5, 0, 0.5, 1],
                xticklabels=["−1", "−0.5", "0", "0.5", "1"],
            )
            if i == 2:
                v.set_xlabel("ON–OFF index")
        b.step(
            np.sort(a),
            np.arange(1, len(a) + 1) / len(a),
            color=col,
            lw=1.1,
            where="post",
        )
        b.set(
            ylabel="Cumulative fraction",
            ylim=(0, 1),
            yticks=[0, 0.5, 1],
            yticklabels=["0", "0.5", "1"],
        )
        f = frac(a)
        c.bar(range(3), f, color=col, width=0.62, alpha=0.76)
        c.set(
            ylim=(0, 1),
            yticks=[0, 0.5, 1],
            yticklabels=["0", "0.5", "1"],
            ylabel="Fraction",
            xticks=[0, 1, 2],
            xticklabels=["OFF", "ON–OFF", "ON"],
        )
        for j, val in enumerate(f):
            c.text(j, val + 0.04, f"{val:.1%}", ha="center", size=7.5)
    s.fig.savefig(out / "S5.svg", format="svg")
    s.fig.savefig(out / "S5.png", dpi=300)
    s.fig.savefig(out / "S5.pdf", dpi=450)


if __name__ == "__main__":
    main()
