"""Draw a compact Figure 6D–F in a consistent manuscript style."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, GUIDE = "#28343A", "#515D65"
TRIAL, TRIAL_IQR = "#805572", "#AD899E"
CELL_IQR, CELL_RANGE = "#4B7187", "#A1B5C1"
INTACT, ABLATED = "#24345B", "#CF622D"

from .flash import DATA, analyze


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--draws", type=Path, default=DATA / "paired_draws.csv")
    p.add_argument("--flash", type=Path, default=DATA)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    stem = args.output / "Fig6DEF"
    population, single = analyze(args.flash, args.output)
    draws = pd.read_csv(args.draws)
    width_mm, height_mm = 175, 108
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))

    def y(mm_from_top):
        return 1 - (mm_from_top) / height_mm

    group_grid = fig.add_gridspec(
        2,
        1,
        left=0.153,
        right=0.425,
        top=y(12),
        bottom=y(45),
        hspace=0.9,
        height_ratios=[2, 1],
    )
    cell_grid = fig.add_gridspec(
        2,
        1,
        left=0.678,
        right=0.969,
        top=y(12),
        bottom=y(45),
        hspace=0.65,
        height_ratios=[3, 1],
    )
    timing_strips = group_grid[0].subgridspec(2, 1, hspace=0.37)
    d_fwhm, d_peak = [fig.add_subplot(timing_strips[i]) for i in range(2)]
    d_hz = fig.add_subplot(group_grid[1])
    e_ms, e_hz = [fig.add_subplot(cell_grid[i]) for i in range(2)]

    def draw_effects(ax, specs, limits, ticks, unit, population_level, show_x=True):
        ax.axvline(0, color="#87939B", linestyle="--", linewidth=0.65, zorder=1)
        positions = list(reversed(range(len(specs))))
        for pos, (key, _) in zip(positions, specs):
            if population_level:
                trials = population.loc[population.metric.eq(key)]
                assert sorted(trials.trial) == [1, 2, 3, 4, 5]
                differences = trials.change.to_numpy()
                bounds = np.quantile(differences, [0, 0.25, 0.5, 0.75, 1])
                # Only exact ties share a marker. Near ties keep their measured x values.
                values = np.unique(differences)
                clearance = 0.023 * (limits[1] - limits[0])
                lanes = np.zeros(len(values), dtype=int)
                for index, change in enumerate(values):
                    nearby = change - values[:index] < clearance
                    occupied = set(lanes[:index][nearby])
                    lanes[index] = next(
                        lane for lane in range(len(values)) if lane not in occupied
                    )
                levels = np.array([0.31, 0.46, 0.16, 0.61, 0.76])
                heights = pos + levels[lanes]
                ax.scatter(
                    values,
                    heights,
                    s=5.6,
                    facecolors="white",
                    edgecolors=TRIAL,
                    linewidths=0.65,
                    zorder=4,
                )
            else:
                cell = single.loc[key]
                bounds = cell[["p05", "q25", "median", "q75", "p95"]].to_numpy()
            low, q25, med, q75, high = bounds
            assert limits[0] <= low <= q25 <= med <= q75 <= high <= limits[1]
            ax.axhline(pos, color="#E6EBEE", linewidth=0.5, zorder=0)
            if not population_level:
                ax.hlines(pos, low, high, color=CELL_RANGE, linewidth=0.95, zorder=2)
            ax.hlines(
                pos,
                q25,
                q75,
                color=TRIAL_IQR if population_level else CELL_IQR,
                linewidth=1.8 if population_level else 3.0,
                zorder=3,
            )
            ax.plot(
                med,
                pos,
                "o",
                color=TRIAL if population_level else INK,
                markersize=2.8 if population_level else 3.3,
                zorder=4,
            )
        top_margin = 0.94 if population_level else 0.4
        ax.set(
            xlim=limits,
            ylim=(-0.4, positions[0] + top_margin),
            xticks=ticks,
            xlabel=f"Change ({unit})",
        )
        ax.set_yticks(positions, [label for _, label in specs])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=2.4, width=0.6, pad=2)
        ax.xaxis.labelpad = 1.5
        if not show_x:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
            ax.set_xlabel("")

    draw_effects(
        d_fwhm,
        [("FWHM_ms", "FWHM")],
        (-0.65, 10.4),
        [0, 5, 10],
        "ms",
        True,
        show_x=False,
    )
    draw_effects(
        d_peak,
        [("peak_time_ms", "Peak latency")],
        (-0.65, 10.4),
        [0, 5, 10],
        "ms",
        True,
    )
    draw_effects(
        d_hz, [("late_hz", "Late firing rate")], (-0.2, 2.72), [0, 1, 2], "Hz", True
    )
    draw_effects(
        e_ms,
        [
            ("first_latency_ms", "First-spike latency"),
            ("PSTH_peak_ms", "PSTH peak time"),
            ("PSTH_spread_ms", "PSTH spread"),
            ("spike_span_ms", "First-to-last spike interval"),
        ],
        (-105, 59),
        [-100, -50, 0, 50],
        "ms",
        False,
    )
    draw_effects(
        e_hz,
        [("late_hz", "Late firing rate")],
        (-4, 12),
        [-4, 0, 4, 8, 12],
        "Hz",
        False,
    )

    fig.text(0.025, y(8), "D", fontsize=12, weight="bold", va="center")
    fig.text(0.48, y(8), "E", fontsize=12, weight="bold", va="center")
    for axes, title in [
        (d_fwhm, "Population responses"),
        (e_ms, "Single-cell responses"),
    ]:
        box = axes.get_position()
        fig.text(
            (box.x0 + box.x1) / 2,
            y(8),
            title,
            fontsize=8,
            weight="bold",
            ha="center",
            va="center",
        )
    fig.text(0.025, y(60), "F", fontsize=12, weight="bold", va="center")
    decode_grid = fig.add_gridspec(
        1, 1, left=0.153, right=0.969, top=y(59), bottom=y(99)
    )
    ax = fig.add_subplot(decode_grid[0])
    draws = draws.loc[draws.window_ms.eq(1000) & draws.n_RC.between(25, 2000)]
    sizes = sorted(draws.n_RC.unique())
    assert sizes and min(sizes) > 0 and draws.groupby("n_RC").size().eq(100).all()
    for key, color, style, marker, label in [
        ("accuracy_full", INTACT, "-", "o", "Intact"),
        ("accuracy_no_dend", ABLATED, "--", "s", "Dendritic inhibition removed"),
    ]:
        result = draws.groupby("n_RC")[key]
        ax.fill_between(
            sizes,
            result.quantile(0.25) * 100,
            result.quantile(0.75) * 100,
            color=color,
            alpha=0.10,
            linewidth=0,
        )
        ax.plot(
            sizes,
            result.mean() * 100,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=3,
            linewidth=1.35,
            label=label,
        )
    ax.set_xscale("log")
    ax.set(
        xlim=(22, 2350),
        ylim=(30, 104),
        yticks=[30, 65, 100],
        xlabel="Number of RCs",
        ylabel="Accuracy (%)",
    )
    ax.set_xticks(sizes, ["25", "50", "100", "200", "500", "1k", "2k"])
    ax.minorticks_off()
    ax.tick_params(length=2.4, width=0.6, pad=1.8)
    ax.xaxis.labelpad = 1.5
    legend_position = {"loc": "upper left", "borderaxespad": 0.45}
    ax.legend(
        **legend_position,
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.3,
        handletextpad=0.4,
        columnspacing=0.9,
        labelspacing=0.25,
    )
    box = ax.get_position()
    fig.text(
        (box.x0 + box.x1) / 2,
        y(55.5),
        "Eight-direction decoding",
        fontsize=8,
        weight="bold",
        ha="center",
        va="center",
    )
    inset = ax.inset_axes([0.525, 0.235, 0.455, 0.37])
    deltas = (draws.accuracy_full - draws.accuracy_no_dend) * 100
    gains = deltas.groupby(draws.n_RC).mean().reindex(sizes)
    slots = np.arange(len(sizes))
    inset.bar(slots, gains, width=0.6, color="#52718A", linewidth=0)
    for slot, gain in zip(slots, gains):
        inset.annotate(
            f"{gain:.2f}",
            (slot, gain),
            xytext=(0, 2),
            textcoords="offset points",
            fontsize=8,
            ha="center",
            va="bottom",
            color=INK,
        )
    inset.set(xlim=(-0.55, len(slots) - 0.45), ylim=(0, 8), yticks=[0, 4, 8])
    inset.set_xticks(slots, ["25", "50", "100", "200", "500", "1k", "2k"])
    inset.set_title("Accuracy gain (pp)", fontsize=8, pad=3)
    inset.tick_params(axis="x", length=0, pad=2)
    inset.tick_params(axis="y", length=2, width=0.6, pad=2)

    for ext in [".pdf", ".svg", ".png"]:
        fig.savefig(stem.with_suffix(ext), dpi=600)


if __name__ == "__main__":
    main()
