from pathlib import Path
import json, random
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from .simulate import DATA, ROOT, WEIGHTS, verify
import argparse

p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
p.add_argument("--traces", type=Path, default=DATA / "soma.npz")
args = p.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
with np.load(args.traces) as z:
    traces = dict(z)
verify(traces)
mpl.rcParams.update(
    {
        "font.size": 8,
        "svg.fonttype": "none",
        "axes.linewidth": 0.55,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.labelpad": 2,
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(16.5 / 2.54, 5.0 / 2.54))
for x, s in [(0, "C"), (0.326, "D")]:
    fig.text(x, 0.915, s, weight="bold", fontsize=12)
a = fig.add_axes([0.076, 0.207, 0.227, 0.65])
d = np.linspace(0, 500, 2000)
curves = {"distance_um": d}
for (k, v), color in zip(
    json.loads(
        (ROOT / "network_builder/conn_props/lgn_conn_props.json").read_text()
    ).items(),
    ["#2786bb", "#ef8d38", "#299d71", "#d45059"],
):
    r = v["R0"] / v["sigma"]
    curves[k] = (
        v["A_literature"]
        * r**2
        / (1 - np.exp(-r * r))
        * np.exp(-((d / v["sigma"]) ** 2))
    )
    a.plot(d, curves[k], label=k, color=color, lw=1)
np.savetxt(
    out / "probabilities.csv",
    np.column_stack(list(curves.values())),
    delimiter=",",
    header=",".join(curves),
    comments="",
)
for x in (60, 150):
    a.axvline(x, ls="--", lw=0.5, color=".76", zorder=0)
    a.text(x + 6, 0.292, f"{x} μm", rotation=90, va="top", color=".3")
a.set(
    xlim=(0, 500),
    ylim=(0, 0.30),
    xlabel="Intersomatic distance (μm)",
    ylabel="Connection probability",
    yticks=[0, 0.1, 0.2, 0.3],
    xticks=[0, 100, 200, 300, 400, 500],
)
a.legend(
    frameon=False,
    handlelength=0.88,
    handletextpad=0.35,
    labelspacing=0.25,
    borderaxespad=0.1,
    loc="upper right",
)
b = fig.add_axes([0.405, 0.207, 0.184, 0.65])
rng = random.Random(42)
w = np.array([rng.uniform(1, 10) for _ in range(10000)]) ** -1.6
n, e, _ = b.hist(w, bins=100, color="#6badd4", lw=0.08, ec="white")
b.set(
    xlim=(0, 1),
    ylim=(0, 2200),
    xticks=[0, 0.25, 0.5, 0.75, 1],
    xlabel="Normalized weight",
    ylabel="Frequency",
)
b.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
c = b.twinx()
p = np.r_[0, n.cumsum() / n.sum()]
np.savetxt(
    out / "histogram.csv",
    np.column_stack([e[:-1], e[1:], n, p[1:]]),
    delimiter=",",
    header="lower,upper,frequency,cumulative",
    comments="",
)
c.step(e, p, where="post", color="#ed812c", lw=1)
c.axhline(0.7, color=".72", ls="--", lw=0.5)
x = [0.1, 0.13, 0.4]
c.scatter(
    x,
    p[np.searchsorted(e, x, "right") - 1],
    s=7,
    fc="white",
    ec="#c9453f",
    lw=0.65,
    zorder=5,
)
c.set(ylim=(0, 1.02), ylabel="Cumulative probability")
c.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
a.spines[["top", "right"]].set_visible(False)
b.spines[["top", "right"]].set_visible(False)
c.spines[["top", "left", "bottom"]].set_visible(False)
for axis, side, col in [(b, "left", "#217bad"), (c, "right", "#c65c12")]:
    axis.spines[side].set_color(col)
    axis.tick_params(axis="y", colors=col)
    axis.yaxis.label.set_color(col)
mpl.rcParams["path.simplify"] = False
for i, w in enumerate(WEIGHTS):
    v = traces[str(w)]
    ax = fig.add_axes([0.689, 0.207 + (2 - i) * 0.24, 0.287, 0.19])
    ax.plot(np.arange(len(v)) * 0.1, v, lw=0.78, color="#217bad")
    ax.set(
        xlim=(0, 2500),
        ylim=(-85, 60),
        yticks=[],
        xticks=[0, 500, 1000, 1500, 2000, 2500],
    )
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_visible(i == 2)
    ax.tick_params(axis="x", bottom=i == 2, labelbottom=i == 2)
    ax.text(0.99, 0.94, f"$w$ = {w}", ha="right", va="top", transform=ax.transAxes)
    if i == 2:
        ax.set_xlabel("Time (ms)")
ax.plot([40, 40], [-53, -3], color="#26323b", lw=1.1, solid_capstyle="butt")
ax.text(84, -28, "50 mV", va="center", color="#26323b")
for ext in ("png", "pdf", "svg", "tif"):
    fig.savefig(
        out / ("Fig3CD_165x50mm." + ext),
        dpi=600 if ext != "png" else 180,
        **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}),
    )
