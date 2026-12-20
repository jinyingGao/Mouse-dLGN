from pathlib import Path
import re, csv
import numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from PIL import Image
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--data", type=Path, default=Path(__file__).with_name("recordings"))
args = parser.parse_args()
data_dir = args.data
folder = args.output
folder.mkdir(exist_ok=True, parents=True)
R = Path(__file__).resolve().parents[2]
out = folder / "Fig1C-H"
import pandas as pd
from .protocol import TYPES, STEPS, FI

data = pd.read_csv(Path(__file__).with_name("experimental.csv"))
refs = [(g.pA.values, g.value.values) for _, g in data.groupby("panel")]
assert [len(x) for x, y in refs] == [16, 9, 8]
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.sans-serif": ["DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.labelpad": 2,
        "path.simplify": False,
    }
)
H = 140
fig = plt.figure(figsize=(175 / 25.4, H / 25.4))


def ax(x, t, w, h):
    return fig.add_axes([x / 175, 1 - (t + h) / H, w / 175, h / H])


def label(x, t, s, c="#202b35", fs=8, ha="center"):
    fig.text(
        x / 175,
        1 - t / H,
        s,
        ha=ha,
        va="center",
        color=c,
        fontsize=fs,
        weight="bold" if fs == 12 else "normal",
    )


def bar(x, t, w):
    fig.add_artist(
        plt.Line2D(
            [x / 175, (x + w) / 175],
            [1 - t / H] * 2,
            lw=0.85,
            color="#26303a",
            solid_capstyle="butt",
        )
    )


def morphology(name, x, t, scale, color, rotate):
    s = np.loadtxt(R / "components/morphologies" / name)
    xy = s[:, 2:4].copy()
    if rotate:
        xy = xy[:, ::-1] * [1, -1]
    xy = (xy - (xy.max(0) + xy.min(0)) / 2) * scale
    assert np.all(abs(xy) <= [15.8, 9.3])
    ids = {row[0]: i for i, row in enumerate(s)}
    segs = [(i, ids[r[6]]) for i, r in enumerate(s) if r[1] != 1 and r[6] in ids]
    a = ax(x - 16, t - 9.4, 32, 18.8)
    a.set(xlim=(-16, 16), ylim=(-9.4, 9.4))
    a.axis("off")
    a.add_collection(
        LineCollection(
            xy[segs],
            colors=color,
            linewidths=np.clip(
                s[np.array(segs)[:, 0], 5] * 2 * scale * 72 / 25.4, 0.34, 1.4
            ),
            capstyle="round",
        )
    )
    a.scatter(*xy[s[:, 1] == 1].mean(0), s=4, color=color)


records = []
for i, amps in enumerate(STEPS):
    t = [0, 51, 101][i]
    top = [23, 73.5, 105.5][i]
    pitch = 5.45
    shift = 13 if i == 2 else 0
    label(1, t + 3, "CDE"[i], "black", 12, "left")
    label(122, t + 3, "FGH"[i], "black", 12, "left")
    names = (
        ["Y-like", "X-like", "W-like"] if not i else ["Bigger", "Default", "Smaller"]
    )
    groups = (
        ["rc_13032", "rc_14032", "rc_08022"]
        if not i
        else [f"in_P{i}_" + x.lower() for x in names]
    )
    colors = (
        ["#f7adb0", "#f39d6e", "#f38ea0"]
        if not i
        else ["#2a80ba", "#80c5b6", "#3db2c0"]
    )
    sc = 0.067 if not i else 0.039
    label(12, t + (2.6 if shift else 5), ["RC", "IN P1", "IN P2"][i])
    if not shift:
        sx, sy = (24, t + 13) if i == 0 else (18, t + 13)
        bar(sx - 50 * sc, sy, 100 * sc)
        label(sx, sy + 2.8, "100 μm")
    label(23 if shift else 11, t + 2.6 if shift else top - 2, "I (pA)")
    for k, pa in enumerate(amps):
        y = top + (k + 0.58) * pitch
        label(10, y, str(pa).replace("-", "−"), ha="right")
        a = ax(11, y - 1.4, 9, 2.8)
        a.axis("off")
        a.plot(
            [0, 2, 2, 12, 12, 15],
            [0, 0, np.sign(pa), np.sign(pa), 0, 0],
            color="#52616d",
            lw=0.6,
        )
        a.set(xlim=(0, 15), ylim=(-1.3, 1.3))
    fi = ax(136, [9, 59, 101][i], 36, 29)
    xref, yref = refs[i]
    records.extend([["FGH"[i], "experiment", x, y] for x, y in zip(xref, yref)])
    for j, (name, cell, color) in enumerate(zip(names, groups, colors)):
        z = np.load(data_dir / f"{TYPES[i][j]}.npz")
        x = 38 + 33 * j
        if not shift:
            label(x, t + 2.6, name, color)
        swc = (
            next((R / "components/morphologies").glob(cell[3:] + "*swc")).name
            if i == 0
            else "Morf-" + name.lower() + ".CNG.swc"
        )
        if not shift:
            morphology(swc, x, t + 13.7 if i == 0 else t + 13.2, sc, color, i)
        tr = ax(x - 15.5, top, 31, 5 * pitch)
        tr.axis("off")
        for k, pa in enumerate(amps):
            v = z["v" + str(pa)]
            time = np.arange(len(v)) * 0.1
            tr.plot(time, v - k * 200, lw=0.5, color="#222933")
        tr.set(xlim=(0, 1500), ylim=(-950, 50))
        currents = FI[i]
        rates = []
        for pa in currents:
            times = z["t" + str(pa)]
            start, duration = 200, 1000
            rates.append(
                np.count_nonzero((times >= start) & (times < start + duration))
                / (duration / 1000)
            )
            records.append(["FGH"[i], cell, pa, rates[-1]])
        fi.plot(currents, rates, color=color, lw=1.2)
    fi.scatter(
        xref,
        yref,
        s=7,
        label="Exp.",
        facecolors="none",
        edgecolors="#212733",
        lw=0.65,
        zorder=5,
    )
    fi.set(
        xlabel="Input current (pA)" if i == 2 else "",
        ylabel="Firing rate (Hz)",
        xticks=[0, 100, 200, 300, 400] if not i else [0, 50, 100],
        xlim=(0, 420) if not i else (0, 104),
    )
    fi.tick_params(length=2.5, pad=2, width=0.65)
    if i:
        fi.set(ylim=(-2, 65), yticks=[0, 20, 40, 60])
    else:
        fi.legend(
            frameon=False,
            loc="upper left",
            handlelength=1,
            handletextpad=0.3,
            borderaxespad=0.25,
        )
# A shared calibration for all traces at 31 mm/1500 ms and pitch mm/200 mV.
x0, y0 = 106, 136
fig.add_artist(
    plt.Line2D(
        np.array([x0, x0, x0 + 31 / 3]) / 175,
        1 - np.array([y0 - pitch / 2, y0, y0]) / H,
        lw=0.85,
        color="#222933",
        solid_capstyle="butt",
    )
)
label(x0 - 1.4, y0 - pitch / 4, "100 mV", ha="right")
label(x0 + 31 / 6, y0 + 2.1, "500 ms")
with out.with_suffix(".csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["panel", "source", "pA", "model_hz_or_original_experimental_value"])
    w.writerows(records)
for ext in ["png", "svg", "pdf"]:
    fig.savefig(out.with_suffix("." + ext), dpi=600)
fig.savefig(out.with_name("Fig1C-H_preview.png"), dpi=155)
Image.open(out.with_suffix(".png")).convert("RGB").save(
    out.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600)
)
# Keep the full-resolution vector export and generate a lighter PowerPoint copy.
for axis in fig.axes:
    for line in axis.lines:
        if len(line.get_xdata()) > 1000:
            line.get_path().should_simplify = True
            line.get_path().simplify_threshold = 0.015
ppt = out.with_name("Fig1C-H_PPT.svg")
fig.savefig(ppt)


def font(m):
    return f'font-family="DejaVu Sans, Arial, sans-serif" font-weight="{700 if m[1] else 400}" font-size="{m[2]}" style="'


for svg in [ppt, out.with_suffix(".svg")]:
    svg.write_text(
        re.sub(
            r'<text style="(font-weight: 700; )?font-size: (\d+)px; font-family: [^;]+; ',
            lambda m: "<text " + font(m),
            svg.read_text(),
        )
    )
