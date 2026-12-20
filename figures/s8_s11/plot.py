from pathlib import Path
import argparse
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

blue, orange, ink = "#1477AD", "#D87219", "#263646"
names = ["Model", "Allen LGd"]
colors = [blue, orange]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.65,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def start(h, w=175):
    global f, H, W
    H, W = h, w
    f = plt.figure(figsize=(W / 25.4, H / 25.4))


def ax(x, y, w, h):
    a = f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.set_axisbelow(True)
    a.grid(axis="y", lw=0.42, color="#e1e7eb")
    return a


def label(x, y, i):
    f.text(x / W, 1 - y / H, chr(65 + i), fontsize=12, weight="bold", va="center")


def save(n, output):
    f.canvas.draw()
    for t in f.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text() and t.get_window_extent().width:
            bb = t.get_window_extent()
            if min(bb.x0, bb.y0, f.bbox.width - bb.x1, f.bbox.height - bb.y1) < -1:
                print("check", n, t.get_text(), bb.bounds)
    for ext in ["png", "svg", "pdf"]:
        f.savefig(output / f"S{n}.{ext}", dpi=350)
    plt.close(f)


def box(a, d, x, g, mode="normal", width=0.44):
    c = colors[g]
    w = dict(color=c, lw=0.78)
    opts = dict(
        positions=[x],
        widths=width,
        patch_artist=True,
        manage_ticks=False,
        showfliers=mode == "normal",
        boxprops=dict(facecolor=mpl.colors.to_rgba(c, 0.22), edgecolor=c, lw=0.84),
        medianprops=dict(color=ink, lw=1.14),
        whiskerprops=w,
        capprops=w,
        flierprops=dict(
            marker="o", mfc="none", mec=c, mew=0.4, ms=2.15, alpha=0.45, rasterized=True
        ),
    )
    if mode == "quantiles":
        a.bxp([dict(zip(["whislo", "q1", "med", "q3", "whishi"], d))], **opts)
    else:
        a.boxplot(d, **opts)


def offsets(d):
    off = np.zeros(len(d))
    for idx in np.argsort(d):
        taken = off[(np.abs(d - d[idx]) < np.ptp(d) * 0.045) & (off != 0)]
        off[idx] = next((j for k in range(1, 14) for j in [k, -k] if j not in taken), 1)
    return off * 0.037


def main():
    parser = argparse.ArgumentParser(description="Render supplementary Figures S8–S11.")
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    with np.load(Path(__file__).with_name("panel_data.npz")) as archive:
        v = {key: archive[key] for key in archive.files}
    for n, nrows, first in [(8, 2, 0), (9, 5, 2)]:
        start(171 if n == 8 else 218)
        for r in range(nrows):
            k = r + first
            for j in range(2):
                top = 13 + r * (81 if n == 8 else 42)
                a = ax(16 + 87 * j, top, 68, 63 if n == 8 else 32)
                label(0.2 + 87 * j, top - 6 if not r else top + 1, 2 * r + j)
                if not r:
                    a.set_title(["Flash ON", "Flash OFF"][j], pad=8)
                if not j:
                    a.set_ylabel(
                        [
                            "Peak latency (ms)",
                            "FWHM (ms)",
                            "First-spike\nlatency (ms)",
                            "PSTH peak\ntime (ms)",
                            "PSTH spread\n(ms)",
                            "Late firing\nrate (Hz)",
                            "First-to-last spike\ninterval (ms)",
                        ][k]
                    )
                for g in range(2):
                    z = v[f"t{k}{j}{g}"]
                    if n == 8:
                        if g == 1:
                            box(a, z, 1.02, g, "dots", 0.44)
                        a.scatter(
                            [0.08] if not g else 1.02 + offsets(z),
                            z,
                            s=32 if not g else 12,
                            facecolor=colors[g],
                            edgecolor="white",
                            lw=0.45,
                            zorder=4,
                        )
                    else:
                        box(a, z, g, g)
                a.set_xticks(
                    [0.08, 1.02] if n == 8 else [0, 1],
                    names if r == nrows - 1 else ["", ""],
                )
                a.set_xlim(-0.41, 1.59 if n == 8 else 1.41)
                ticks = (
                    [0, 15, 30, 45, 60, 75]
                    if k == 1
                    else [0, 25, 50, 75, 100]
                    if k == 5
                    else [0, 50, 100, 150, 200, 250]
                )
                a.set_yticks(ticks)
                a.set_ylim((-2, 76) if k == 1 else (-3, 120) if k == 5 else (-6, 256))
        save(n, output)
    start(74)
    for i in range(3):
        a = ax(17 + i * 58, 9, 40, 50)
        label(0.3 + 58 * i, 4, i)
        vals = [v[f"p{i}{g}"] for g in range(2)]
        for g, z in enumerate(vals):
            box(a, z, g, g)
        a.set_xticks(
            [0, 1], [f"{name}\n$n$ = {len(z):,}" for name, z in zip(names, vals)]
        )
        a.set_xlim(-0.48, 1.48)
        a.set_ylabel(
            [
                "Receptive field area (deg²)",
                "Baseline firing rate (Hz)",
                "Transience index",
            ][i]
        )
        if i == 0:
            a.set_yscale("log", base=2)
            a.set_yticks(
                [100, 200, 400, 800, 1600], ["100", "200", "400", "800", "1,600"]
            )
            a.set_ylim(85, 1800)
        if i == 1:
            a.set_yscale(
                "function",
                functions=(lambda x: np.log1p(np.maximum(x, -0.99)), np.expm1),
            )
            a.set_yticks([0, 1, 2, 5, 10, 20, 50])
            a.set_ylim(-0.1, 75)
        if i == 2:
            a.set_yticks([-1, -0.5, 0, 0.5, 1])
            a.set_ylim(-1.1, 1.1)
    save(10, output)
    start(81)
    for i in range(2):
        a = ax(15 + i * 88, 14, 69, 53)
        label(0.2 + 88 * i, 12, i)
        for j in range(3):
            for g in range(2):
                box(
                    a,
                    v[("f" if not i else "n") + str(j) + str(g)],
                    j + (0.18 if g else -0.18),
                    g,
                    "quantiles" if i else "normal",
                    0.30,
                )
        a.set_xlim(-0.56, 2.56)
        a.set_xticks([0, 1, 2], ["Flash", "Drifting\ngratings", "Natural\nimages"])
        if i:
            a.axhline(0, ls=":", color=ink, lw=0.8)
            a.set(
                ylim=(-1.05, 1.05),
                yticks=[-1, -0.5, 0, 0.5, 1],
                ylabel="Noise correlation (Pearson $r$)",
            )
        else:
            a.set(ylim=(-0.5, 4.25), yticks=[0, 1, 2, 3, 4], ylabel="Fano factor")
    f.legend(
        [Patch(facecolor=mpl.colors.to_rgba(c, 0.22), edgecolor=c) for c in colors],
        names,
        loc="upper center",
        bbox_to_anchor=(0.52, 1),
        ncol=2,
        handlelength=1.5,
    )
    save(11, output)


if __name__ == "__main__":
    main()
