"""Render the two S7 empirical CDF panels."""

from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import argparse
from .analyze import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    df = analyze(out)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(175 / 25.4, 83 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.094, right=0.985, top=0.873, bottom=0.254, wspace=0.18)
    styles = [
        ("RC", "Model RC", "#115B9A", "-", 1.22),
        ("IN", "Model IN", "#239FA8", "-", 1.17),
        ("Allen train", "Allen LGd (fitting)", "#E08A23", (0, (4.2, 2)), 1.05),
        ("Allen heldout", "Allen LGd (validation)", "#A34319", (0, (1.25, 1.6)), 1.1),
    ]
    for i, (ax, pol, title) in enumerate(
        zip(axes, ["bright", "dark"], ["Flash ON", "Flash OFF"])
    ):
        for key, name, c, ls, lw in styles:
            z = df[(df.color == pol) & (df.series == key)]
            x = np.log1p(z.rate_hz.to_numpy())
            y = z.mean_cdf.to_numpy()
            if key in ["RC", "IN"]:
                sd = z.sd_cdf.to_numpy()
                ax.fill_between(
                    x,
                    (y - sd).clip(0, 1),
                    (y + sd).clip(0, 1),
                    color=c,
                    lw=0,
                    alpha=0.25,
                    step="post",
                )
            ax.step(np.r_[0, x], np.r_[0, y], where="post", color=c, ls=ls, lw=lw)
        ticks = [0, 4, 10, 20, 50, 100]
        ax.set_xticks(np.log1p(ticks), ticks)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set(
            xlim=(-0.085, np.log1p(df.rate_hz.max()) + 0.06),
            ylim=(0, 1.04),
            xlabel="Firing rate (Hz)",
        )
        ax.set_title(title, pad=7)
        fig.text(
            0.003 if not i else 0.501,
            0.929,
            "AB"[i],
            va="center",
            fontsize=12,
            weight="bold",
        )
    axes[0].set_ylabel("Cumulative fraction")
    fig.legend(
        handles=[
            Line2D([], [], lw=lw, ls=ls, c=c, label=name)
            for _, name, c, ls, lw in styles
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.006),
        frameon=False,
        ncol=4,
        handlelength=2.65,
        handletextpad=0.55,
        columnspacing=1.7,
    )
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out / f"S7.{ext}", dpi=350)


if __name__ == "__main__":
    main()
