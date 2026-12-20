from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
import pandas as pd
import argparse, h5py, numpy as np

DATA = Path(__file__).resolve().with_name("data")
NETWORK = DATA.parents[2] / "networks/full_scale"


def geometry():
    types = pd.read_csv(NETWORK / "rgc_node_types.csv", sep=" ").set_index(
        "node_type_id"
    )
    with h5py.File(NETWORK / "rgc_nodes.h5") as file:
        g = file["nodes/rgc"]
        ids = g["node_group_index"][:]
        names = types.loc[g["node_type_id"][:], "pop_name"].str.split("_", expand=True)
        x = g["0/sigma"][:][ids]
        y = x * g["0/ratio"][:][ids]
    model = pd.DataFrame(
        dict(
            size_class=names[1].values,
            feature_class=names[3].values,
            sf1_sigma_x_deg=x,
            sf1_sigma_y_deg=y,
        )
    )
    exp = pd.read_csv(DATA / "baden_widths.csv")
    order = np.argsort(exp.rf_std_x.values, kind="stable")
    groups = np.empty(len(exp), dtype=object)
    groups[order] = np.repeat(["Small", "Medium", "Large"], [746, 746, 748])
    exp["size_source_group"] = groups
    return model, exp


plt.rcParams.update(
    {
        "font.size": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelpad": 3,
    }
)
blue, orange, ink = "#087BB5", "#CF721A", "#252C35"


def canvas(h):
    global fig, H
    H = h
    fig = plt.figure(figsize=(175 / 25.4, h / 25.4))


def axis(x, y, w, h):
    return fig.add_axes([x / 175, 1 - (y + h) / H, w / 175, h / H])


def txt(x, y, t, b=False, ha="center", sz=8):
    fig.text(
        x / 175,
        1 - y / H,
        t,
        ha=ha,
        va="center",
        size=sz,
        weight="bold" if b else "normal",
    )


def panel(x, y, t):
    txt(x, y, t, True, "left", 12)


def save(n):
    fig.savefig(out / (n + ".pdf"), dpi=450)
    fig.savefig(out / (n + ".svg"), dpi=450)
    fig.savefig(out / (n + ".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    curves = np.load(DATA / "curves.npy")
    canvas(107)
    panel(0, 4, "A")
    txt(9, 4, "Direction selectivity", True, "left")
    a = axis(0, 14, 60, 36)
    a.axis("off")
    a.set(xlim=(0, 60), ylim=(0, 36))
    for x, c, xlab in [(25, orange, 15), (35, blue, 45)]:
        a.add_patch(Circle((x, 18), 10.3, facecolor=c + "22", edgecolor=c, lw=0.8))
        a.plot([xlab, x - 4 if xlab < 20 else x + 4], [32, 28.5], lw=0.7, c=c)
    txt(15, 14, "Longer latency")
    txt(45, 14, "Shorter latency")
    a.add_patch(Rectangle((15.3, 9), 1.8, 18, fc="white", ec=ink, lw=0.7))
    a.annotate(
        "",
        xy=(46, 3),
        xytext=(14, 3),
        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=ink),
    )
    for j, x in enumerate((71, 126)):
        a = axis(x, 19, 45, 29)
        a.axis("off")
        a.set(xlim=(0, 125), ylim=(-1, 82))
        for k, c in enumerate((orange, blue, ink)):
            a.plot(*curves[j * 3 + k], lw=1.25 if k == 2 else 1, c=c)
        txt(x + 22.5, 14, ["Preferred direction", "Opposite direction"][j])
        txt(x + 45, 51, "Time", ha="right")
        a.annotate(
            "",
            xy=(0.65 if not j else 0.35, 1.03),
            xytext=(0.35 if not j else 0.65, 1.03),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.75),
        )
    fig.text(65 / 175, 1 - 34 / H, "Response", rotation=90, ha="center", va="center")
    fig.legend(
        [Line2D([0], [0], color=c, lw=1.25) for c in [orange, blue, ink]],
        ["Subfield 1", "Subfield 2", "Sum"],
        loc="center",
        bbox_to_anchor=(0.675, 1 - 58 / H),
        frameon=False,
        ncol=3,
    )
    panel(0, 67, "B")
    txt(9, 67, "Orientation selectivity", True, "left")
    for i, x in enumerate([8, 96]):
        txt(x + 14, 76, ["Parallel", "Orthogonal"][i])
        a = axis(x, 79, 28, 25)
        a.set(xlim=(-14, 14), ylim=(-12.5, 12.5))
        a.axis("off")
        a.add_patch(
            Ellipse((0, 0), 9.4, 20.5, edgecolor=blue, facecolor=blue + "24", lw=0.7)
        )
        w, h = (2.1, 23) if i == 0 else (23, 2.1)
        a.add_patch(Rectangle((-w / 2, -h / 2), w, h, ec=ink, fc="white", lw=0.75))
        a = axis(x + 36, 83, 37, 18)
        a.set(xlim=(0, 98), ylim=(-1, 43))
        a.axis("off")
        a.plot(*curves[6 + i], lw=1.15, color=ink)
        txt(x + 73, 104, "Time", ha="right")
        fig.text(
            (x + 32) / 175,
            1 - 92 / H,
            "Response",
            rotation=90,
            ha="center",
            va="center",
        )
    save("S2")
    m, e = geometry()
    assert len(m) == 43016 and len(e) == 2240
    canvas(82)
    panel(0, 5, "A")
    panel(89, 5, "B")
    a = axis(15, 8, 67, 60)
    b = axis(104, 8, 68, 60)
    for size, c in zip(["Small", "Medium", "Large"], ["#2683A0", "#B58B29", "#9861AA"]):
        a.hist(
            e[e.size_source_group == size].rf_std_x / 31,
            bins=35,
            density=True,
            histtype="step",
            lw=0.8,
            color=c,
            alpha=0.65,
        )
        g = np.linspace(0.5, 6, 400)
        a.plot(
            g,
            gaussian_kde(m[m.size_class == size].sf1_sigma_x_deg)(g),
            c=c,
            lw=1.25,
            label=size,
        )
    handles = []
    for feat, c, name in [
        ("Uniform", "#579C81", "Model NS"),
        ("DS", "#3A7BA8", "Model DS"),
        ("OS", "#D0803A", "Model OS"),
    ]:
        z = m[m.feature_class == feat]
        x, y = z.sf1_sigma_x_deg, z.sf1_sigma_y_deg
        b.scatter(
            np.minimum(x, y),
            np.maximum(x, y),
            c=c,
            s=2,
            alpha=0.19,
            linewidths=0,
            rasterized=True,
        )
        handles.append(Line2D([], [], marker="o", ls="", ms=4, c=c, label=name))
    x = e.rf_std_x / 31
    y = e.rf_std_y / 31
    b.scatter(
        np.minimum(x, y),
        np.maximum(x, y),
        facecolors="none",
        edgecolors=ink,
        s=6,
        alpha=0.33,
        linewidths=0.35,
        rasterized=True,
    )
    handles.append(
        Line2D([], [], marker="o", ms=4, ls="", c=ink, mfc="none", label="Experiment")
    )
    a.set(
        xlabel=r"Gaussian width $\sigma_x$ (°)",
        ylabel="Probability density",
        xlim=(0.5, 6),
        ylim=(0, 4.6),
        yticks=range(5),
    )
    b.set(
        xlabel="Minor Gaussian width (°)",
        ylabel="Major Gaussian width (°)",
        xlim=(0, 6),
        ylim=(0, 11),
    )
    b.plot([0, 6], [0, 6], "--", c="#888888", lw=0.65)
    a.legend(frameon=False)
    b.legend(handles=handles, frameon=False, loc="upper left", handletextpad=0.25)
    save("S3")
    points = pd.read_csv(DATA / "points.csv")
    canvas(40)
    for i in range(4):
        ax = axis(1 + i * 46, 6, 35, 33)
        ax.set(xlim=(0, 640), ylim=(636, 0), xticks=[], yticks=[], aspect="equal")
        for sp in ax.spines.values():
            sp.set(visible=True, color="#939CA5", linewidth=0.6)
        for j in (0, 1):
            pts = points.loc[(points.stage == i) & (points.new == j), ["x", "y"]].values
            assert len(pts) == (1 if j else [0, 1, 8, 17][i])
            for x, y in pts:
                if not j:
                    ax.add_patch(Circle((x, y), 99, facecolor=blue, alpha=0.12, lw=0))
                ax.scatter(
                    x,
                    y,
                    s=15 if j else 8,
                    color="#D23E36" if j else blue,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=5,
                )
        txt(18.5 + i * 46, 2.7, ["Point 1", "Point 2", "Point $i$", "Point $N$"][i])
        if i:
            txt(41.5 + (i - 1) * 46, 22, "→" if i == 1 else "⋯", sz=11)
    save("S4")
