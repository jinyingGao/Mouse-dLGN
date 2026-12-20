"""Three aligned rows: threshold, adaptation and three-target rebound, all nine configurations."""

from pathlib import Path
import argparse, json, csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    out = p.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    models = json.loads((HERE / "protocol.json").read_text())
    traces = np.load(HERE / "traces.npz")
    assert len(traces.files) == 108

    def load(key, condition):
        return {
            field: traces[f"{key}_{condition}_{field}"]
            for field in ("time_ms", "voltage_mV")
        }

    tts = {}
    ats = {}
    rts = {}
    for m in models:
        key = m["configuration"]
        tts[key] = load(key, "threshold")
        ats[key] = load(key, "twice_threshold")
        for c in ["sham", "target80mV", "target90mV", "target100mV"]:
            rts[key, c] = load(key, c)

    def bounds(traces):
        return (
            float(np.floor((min(z["voltage_mV"].min() for z in traces) - 5) / 10) * 10),
            float(np.ceil((max(z["voltage_mV"].max() for z in traces) + 5) / 10) * 10),
        )

    aylim = bounds(list(ats.values()) + list(tts.values()))
    rylim = bounds(list(rts.values()))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "path.simplify": False,
        }
    )
    fig, axes = plt.subplots(3, 9, figsize=(175 / 25.4, 170 / 25.4))
    fig.subplots_adjust(
        left=0.089, right=0.982, top=0.869, bottom=0.18, hspace=1.03, wspace=0.31
    )
    colors = {-80: "#4477AA", -90: "#228833", -100: "#AA3377"}
    rebound = []
    for i, m in enumerate(models):
        key = m["configuration"]
        th, a, b = axes[:, i]
        r = m["twice_threshold"]
        z = ats[key]
        qth = m["threshold"]
        zt = tts[key]
        from scipy.signal import find_peaks

        pp, _ = find_peaks(zt["voltage_mV"], height=-20, prominence=20)
        pp = pp[
            (zt["time_ms"][pp] >= qth["onset_ms"])
            & (zt["time_ms"][pp] < qth["onset_ms"] + 1350)
        ]
        assert len(pp) >= 1
        peak = zt["time_ms"][pp[0]]
        th.plot(zt["time_ms"] - peak, zt["voltage_mV"], color="#4477AA", lw=0.52)
        th.set(xlim=(-5, 15), ylim=(-90, 60), xticks=[0, 10], yticks=[-75, 0, 50])
        posth = th.get_position()
        fig.text(
            (posth.x0 + posth.x1) / 2,
            0.653,
            f'{qth["current_nA"]*1000:.1f} pA',
            ha="center",
            color="#444444",
            fontsize=7.2,
        )
        a.axvspan(0, 1.35, color="#F1F3F4", lw=0, zorder=-2)
        a.plot(
            (z["time_ms"] - r["onset_ms"]) / 1000,
            z["voltage_mV"],
            color="#B67832",
            lw=0.52,
        )
        a.set(xlim=(-0.2, 1.65), ylim=aylim, xticks=[0, 1.5], yticks=[-75, 0, 50])
        name = {"rc_14032": "X-like", "rc_13032": "Y-like", "rc_08022": "W-like"}.get(
            key, key.split("_")[-1]
        )
        th.set_title(name, pad=5)
        pos = a.get_position()
        fig.text(
            (pos.x0 + pos.x1) / 2,
            0.375,
            f'{r["current_nA"]*1000:.1f} pA',
            ha="center",
            color="#444444",
            fontsize=7.2,
        )
        b.axvspan(0, 0.5, color="#F1F3F4", lw=0, zorder=-2)
        for target, condition, onset in m["pulses"]:
            z = rts[key, condition]
            peaks = find_peaks(z["voltage_mV"], height=-20, prominence=20)[0]
            latency = z["time_ms"][peaks] - (onset + 500)
            rebound.append(
                (key, target, int(np.sum((latency >= 0) & (latency < 1000))))
            )
            b.plot(
                (z["time_ms"] - onset) / 1000,
                z["voltage_mV"],
                color=colors[target],
                lw=0.47,
            )
        z = rts[key, "sham"]
        b.plot(
            (z["time_ms"] - m["sham_onset"]) / 1000,
            z["voltage_mV"],
            color="#777777",
            ls="--",
            lw=0.5,
        )
        b.set(xlim=(-0.2, 1.5), ylim=rylim, xticks=[0, 1.5], yticks=[-100, -50, 0, 50])
        for ax in [th, a, b]:
            if i == 0:
                ax.set_ylabel("Voltage (mV)", labelpad=2)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)
    for start, stop, label in [(0, 2, "Relay cells"), (3, 5, "IN P1"), (6, 8, "IN P2")]:
        fig.text(
            (axes[0, start].get_position().x0 + axes[0, stop].get_position().x1) / 2,
            0.976,
            label,
            ha="center",
            fontsize=8,
            fontweight="normal",
        )
    fig.text(0.002, 0.933, "A", fontsize=12, fontweight="bold")
    fig.text(0.06, 0.933, "Threshold-current AP", fontsize=8)
    fig.text(
        0.987, 0.933, "Peak-aligned detail", fontsize=8, ha="right", color="#555555"
    )
    fig.text(0.002, 0.63, "B", fontsize=12, fontweight="bold")
    fig.text(0.06, 0.63, "Adaptation at twice-threshold current", fontsize=8)
    fig.text(0.987, 0.63, "1,350 ms", fontsize=8, ha="right", color="#555555")
    fig.text(0.002, 0.35, "C", fontsize=12, fontweight="bold")
    fig.text(0.06, 0.35, "Rebound responses", fontsize=8)
    fig.text(
        0.987,
        0.35,
        "Baseline −60 mV · 500 ms pulse",
        fontsize=8,
        ha="right",
        color="#555555",
    )
    fig.text(0.532, 0.686, "Time from AP peak (ms)", ha="center", fontsize=7)
    fig.text(0.532, 0.407, "Time from step onset (s)", ha="center", fontsize=7)
    fig.text(0.532, 0.128, "Time from pulse onset (s)", ha="center", fontsize=7)
    handles = [
        Line2D([], [], color=colors[t], lw=0.8, label=f"−{abs(t)} mV")
        for t in [-80, -90, -100]
    ] + [Line2D([], [], color="#777777", ls="--", lw=0.6, label="Holding-only control")]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.055),
        ncol=4,
        frameon=False,
        fontsize=8,
        handlelength=1.8,
        columnspacing=1.5,
    )
    # Group rules aligned to the three cell-class blocks.
    for start, stop in [(0, 2), (3, 5), (6, 8)]:
        x0 = axes[0, start].get_position().x0
        x1 = axes[0, stop].get_position().x1
        fig.add_artist(
            Line2D(
                [x0, x1],
                [0.957, 0.957],
                transform=fig.transFigure,
                color="#BBBBBB",
                lw=0.47,
            )
        )
    fig.text(
        0.06,
        0.018,
        "S2 Table   Adaptation protocol    RC  320 pA, 500 ms     IN  70 pA, 900 ms",
        fontsize=8,
        color="#555555",
    )

    assert len(rebound) == 27
    with (out / "rebound.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "target_mV", "spikes_first_second"])
        w.writerows(rebound)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / ("S6." + ext), dpi=300)


if __name__ == "__main__":
    main()
