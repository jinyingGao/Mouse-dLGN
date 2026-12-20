"""Figure 5 with a common 250-ms Allen natural-scene spike count matrix."""

from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, ks_2samp

from scipy.spatial.distance import pdist, squareform
import argparse, h5py
from scipy.stats import zscore

DATA = Path(__file__).resolve().with_name("data")
NETWORK = DATA.parents[2] / "networks/full_scale"
EDGES = NETWORK / "rgc_lgn_edges.h5"
COLORS = [
    "#e83354",
    "#f0627c",
    "#f38ea0",
    "#0F4F79",
    "#1a6393",
    "#2c75a5",
    "#579dcb",
    "#7cbae3",
    "#c1dcee",
]
LABELS = [
    "RC-Y-like",
    "RC-X-like",
    "RC-W-like",
    "IN-default-P1",
    "IN-smaller-P1",
    "IN-bigger-P1",
    "IN-default-P2",
    "IN-smaller-P2",
    "IN-bigger-P2",
]


def draw_rate_boxes(ax, values, font_size, label_scale=1.35, manuscript=False):
    colors = [
        "#ff4d80",
        "#ff7198",
        "#ff99b5",
        "#007fa5",
        "#2498b8",
        "#43a8c7",
        "#67bedb",
        "#99d7ec",
        "#bce3f2",
        "#b3b3b3",
    ]
    line = {"color": "#333333", "linewidth": 0.65 if manuscript else 0.85}
    boxes = ax.boxplot(
        values,
        vert=False,
        widths=0.60 if manuscript else 0.51,
        patch_artist=True,
        showfliers=False,
        boxprops=line.copy(),
        whiskerprops=line,
        capprops=line,
        medianprops={"color": "#ff9631", "linewidth": 1.25},
    )
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#171717")
        spine.set_linewidth(0.75)
    ax.set_xlabel("Mean FR (Hz)", fontsize=font_size * label_scale)
    ax.tick_params(labelsize=font_size)
    ax.grid(axis="x", color="#ececec", linewidth=0.55)
    ax.set_axisbelow(True)


def retinal_footprint(node_id, shape):
    # Follow the 2-sigma ellipse convention in s_index.ipynb for direct retinal inputs.
    with h5py.File(EDGES) as f:
        edges = f["edges/rgc_to_lgn"]
        source_ids = np.unique(
            edges["source_node_id"][:][edges["target_node_id"][:] == node_id]
        )
    if source_ids.size == 0:
        raise ValueError(f"No direct retinal inputs for dLGN node {node_id}")
    with h5py.File(NETWORK / "rgc_nodes.h5") as f:
        g = f["nodes/rgc"]
        idx = g["node_group_index"][:][source_ids]
        rgcs = pd.DataFrame(
            {
                key: g["0"][key][:][idx]
                for key in "x y sigma ratio tuning_angle sf_sep sub_ratio".split()
            }
        )
        types = pd.read_csv(NETWORK / "rgc_node_types.csv", sep=" ").set_index(
            "node_type_id"
        )
        rgcs["pop_name"] = types.loc[
            g["node_type_id"][:][source_ids], "pop_name"
        ].values
    height, width = shape
    x = np.arange(-0.5, width, 0.25)
    y = np.arange(-0.5, height, 0.25)
    mask = np.zeros((len(y), len(x)), dtype=bool)
    for rgc in rgcs.itertuples():
        angle = np.deg2rad(rgc.tuning_angle)
        cos, sin = np.cos(angle), np.sin(angle)
        lobes = [(rgc.x, rgc.y, rgc.sigma)]
        if "ON-OFF" in rgc.pop_name:
            separation = rgc.sigma * rgc.sf_sep
            lobes.append(
                (
                    rgc.x + separation * cos,
                    rgc.y + separation * sin,
                    rgc.sigma * rgc.sub_ratio,
                )
            )
        for cx, cy, sigma in lobes:
            dx, dy = x[None, :] - cx, y[:, None] - cy
            u, v = dx * cos + dy * sin, -dx * sin + dy * cos
            mask |= (u / (2 * sigma)) ** 2 + (v / (2 * sigma * rgc.ratio)) ** 2 <= 1
    yy, xx = np.where(mask)
    margin = 3
    crop = (
        max(-0.5, x[xx.min()] - margin),
        min(width - 0.5, x[xx.max()] + margin),
        max(-0.5, y[yy.min()] - margin),
        min(height - 0.5, y[yy.max()] + margin),
    )
    return x, y, mask, crop, len(source_ids)


def standardize(x):
    return np.nan_to_num(zscore(x, axis=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--counts", type=Path, default=DATA)
    args = p.parse_args()
    figures = args.output
    figures.mkdir(exist_ok=True, parents=True)
    a = np.load(DATA / "allen.npz")
    units = pd.DataFrame({"session_id": a["sessions"]})
    allen_trials = a["counts"]
    counts = np.load(args.counts / "full.npz")["counts"]
    responses = counts.mean(axis=1)
    assert allen_trials.shape == (899, 118, 50)
    allen = allen_trials.mean(axis=2).T
    allen_rdm = squareform(
        pdist((allen - allen.mean(axis=0)) / allen.std(axis=0), "cosine")
    )
    ssi = np.array(
        [
            1
            - 2 * np.searchsorted(np.linspace(x.min(), x.max(), 1000), x).mean() / 1000
            for x in allen.T
        ]
    )
    sparsity = (1 - allen.mean(axis=0) ** 2 / (allen**2).mean(axis=0)) / (
        1 - 1 / len(allen)
    )
    pd.DataFrame(dict(unit=a["units"], SSI=ssi, lifetime_sparsity=sparsity)).to_csv(
        figures / "allen.csv", index=False
    )
    # Integer totals include exact threshold ties (0.5 spikes x 118 images x 5 trials).
    selected = np.flatnonzero(counts.sum(axis=(0, 1)) >= 295)
    v = responses[:, selected]
    model = pd.DataFrame(
        dict(
            node_id=selected,
            SSI=[
                1
                - 2
                * np.searchsorted(np.linspace(x.min(), x.max(), 1000), x).mean()
                / 1000
                for x in v.T
            ],
            lifetime_sparsity=(1 - v.mean(0) ** 2 / (v**2).mean(0)) / (1 - 1 / 118),
        )
    )
    model.to_csv(figures / "model.csv", index=False)
    life = model
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
        }
    )
    for key, observed, predicted in [
        ("SSI", ssi, model.SSI),
        ("Lifetime sparsity", sparsity, life.lifetime_sparsity),
    ]:
        print(
            key,
            "similarity",
            1 - ks_2samp(observed, predicted).statistic,
            "medians",
            np.median(predicted),
            np.median(observed),
        )
    with h5py.File(NETWORK / "lgn_nodes.h5") as f:
        groups = f["nodes/lgn/node_type_id"][:]
    raster = np.load(args.counts / "raster.npz")
    times, ids = raster["times"], raster["ids"]
    frame_path = DATA / "frames.npz"
    rates = counts.mean((0, 1)) / 0.25
    allen = allen_trials
    rng = np.random.default_rng(20261212)
    allen_rates = np.empty(len(units))
    for indices in units.groupby("session_id").indices.values():
        chosen = np.argpartition(rng.random((118, 50)), 4, axis=1)[:, :5]
        sampled = allen[indices][:, np.arange(118)[:, None], chosen]
        allen_rates[indices] = sampled.mean(axis=(1, 2)) / 0.25
    np.savez(
        figures / "rates.npz",
        model=rates,
        allen=allen_rates,
        node23967=counts[:, :, 23967].mean(1),
    )
    H = 178
    blue = "#1676b5"
    plt.rcParams.update(
        {
            "axes.labelpad": 2,
            "axes.titlesize": 8,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
        }
    )
    fig = plt.figure(figsize=(175 / 25.4, H / 25.4))

    def axis(name, x, t, w, h):
        return fig.add_axes([x / 175, 1 - (t + h) / H, w / 175, h / H], label=name)

    def letters(names, t, xs):
        for name, x in zip(names, xs):
            fig.text(x / 175, 1 - t / H, name, fontsize=12, weight="bold", va="top")

    letters("AB", 0.5, [1, 101])
    a = axis("A", 16, 6, 80, 31)
    b = axis("B", 127, 2, 46, 35)
    values = []
    for code, color in zip(
        [1000, 1100, 1200, 2000, 2100, 2200, 2300, 2400, 2500], COLORS
    ):
        idx = groups[ids.astype(int)] == code
        a.scatter(
            times[idx],
            ids[idx],
            marker="|",
            s=1.2,
            lw=0.10,
            c=color,
            alpha=0.8,
            rasterized=True,
        )
        values.append(rates[groups == code])
    a.set(xlim=(0, 600), ylim=(0, len(groups)), xlabel="Time (ms)", ylabel="Neuron ID")
    a.axvline(100, color="#888888", ls="--", lw=0.55)
    a.add_patch(
        plt.Rectangle(
            (100, 1.02),
            500,
            0.13,
            transform=a.get_xaxis_transform(),
            clip_on=False,
            color="#eaeef1",
        )
    )
    a.text(
        350,
        1.085,
        "Natural scene",
        ha="center",
        va="center",
        transform=a.get_xaxis_transform(),
    )
    draw_rate_boxes(b, values + [allen_rates], 8, label_scale=1, manuscript=True)
    b.set_yticks(range(1, 11), LABELS + ["Allen LGd"])
    b.spines[["top", "right"]].set_visible(False)
    for box in b.patches:
        box.set_linewidth(0.44)
    for line in b.lines:
        line.set_linewidth(0.95 if line.get_color() == "#ff9631" else 0.44)
    letters("CDE", 47, [1, 78, 128])
    c = axis("C", 13, 51, 62, 24)
    means = counts[:, :, 23967].mean(1)
    peaks = [21, 57, 72, 113]
    c.bar(
        np.arange(118),
        means,
        color=["#e83354" if i in peaks else "#c4ccd2" for i in range(118)],
    )
    c.set(
        xlim=(-1, 118),
        ylim=(0, 11),
        xticks=[0, 25, 50, 75, 100],
        yticks=[0, 4, 8],
        xlabel="Image index",
        ylabel="Mean spike counts",
    )
    if frame_path.is_file():
        with np.load(frame_path) as archive:
            frames = {str(i): archive[str(i)] for i in peaks}
        xx, yy, mask, crop, _ = retinal_footprint(23967, (120, 240))
        for scene, center in zip(peaks, [10, 43, 82.5, 102]):
            frame = frames[str(scene)]
            tile = c.inset_axes([(center + 1) / 119 - 0.074, 0.435, 0.148, 0.39])
            tile.imshow(frame, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            tile.contour(xx, yy, mask, levels=[0.5], colors=["#e83354"], linewidths=0.55)
            tile.set(xlim=crop[:2], ylim=crop[2:][::-1])
            tile.set(xticks=[], yticks=[])
            plt.setp(
                list(tile.spines.values()), visible=True, color="#bec6cc", linewidth=0.32
            )
            tile.set_title(f"{scene:03d}", pad=1)
    else:
        for scene in peaks:
            c.annotate(f"{scene:03d}", (scene, means[scene]), xytext=(0, 3),
                       textcoords="offset points", ha="center", va="bottom",
                       fontsize=8, color="#333333")
    axes = [axis("D", 90, 51, 35, 24), axis("E", 137, 51, 34, 24)]
    for ax, letter, label, observed, simulated, lo, high, step in [
        (axes[0], "D", "SSI", ssi, model.SSI.to_numpy(), -0.4, 3.1, 0.5),
        (
            axes[1],
            "E",
            "Lifetime sparsity",
            sparsity,
            life.lifetime_sparsity.to_numpy(),
            0,
            6.1,
            1,
        ),
    ]:
        bins = np.linspace(lo, 1, 41)
        grid = np.linspace(lo, 1, 500)
        for values, name, color in [
            (observed, "Allen LGd", "#ef8016"),
            (simulated, "Model", blue),
        ]:
            assert (
                np.isfinite(values).all() and values.min() >= lo and values.max() <= 1
            )
            ax.hist(
                values,
                bins=bins,
                density=True,
                color=to_rgba(color, 0.23),
                edgecolor="white",
                linewidth=0.35,
            )
            ax.plot(grid, gaussian_kde(values)(grid), color=color, lw=1.15, label=name)
        ax.set(xlim=(lo, 1), ylim=(0, high), xlabel=label)
    axes[0].set(xticks=[-0.4, 0, 0.4, 0.8], ylabel="Density")
    axes[1].set(xticks=[0, 0.5, 1])
    for ax in axes:
        ax.tick_params(axis="x", pad=3.5)
    axes[1].legend(frameon=False, handlelength=1, handletextpad=0.35, borderaxespad=0.1)
    letters("FGH", 86, [1, 51, 112])
    from scipy.stats import rankdata

    full = standardize(responses)
    model = squareform(pdist(full, "cosine"))
    pd.DataFrame(model).to_csv(figures / "model_rdm.csv")
    allen = allen_rdm
    pd.DataFrame(allen).to_csv(figures / "Fig5G_Allen_fixed250ms_zscore_cosine.csv")
    upper = np.triu_indices(118, 1)
    lo, hi = np.percentile(np.concatenate([model[upper], allen[upper]]), [1, 99])

    def unit_ranks(rdm):
        ranks = rankdata(rdm[upper])
        ranks -= ranks.mean()
        return ranks / np.linalg.norm(ranks)

    x, y = unit_ranks(model), unit_ranks(allen)
    rho = x @ y
    matrix = np.zeros_like(allen)
    matrix[upper] = y
    matrix += matrix.T
    rng = np.random.default_rng(20261212)
    null = np.empty(10000)
    for i in range(len(null)):
        order = rng.permutation(118)
        null[i] = x @ matrix[order[upper[0]], order[upper[1]]]
    print(rho, null.min(), null.max(), (1 + np.sum(null >= rho)) / (len(null) + 1))
    for name, start, title, data in [
        ("F", 13, "dLGN model", model),
        ("G", 60.3, "Allen LGd", allen),
    ]:
        ax = axis(name, start, 91, 39, 39)
        im = ax.imshow(
            np.ma.array(data, mask=np.eye(118, dtype=bool)),
            cmap="viridis",
            interpolation="nearest",
            vmin=lo,
            vmax=hi,
        )
        ax.set(
            xticks=[0, 50, 100], yticks=[0, 50, 100], xlabel="Image index", title=title
        )
        if name == "F":
            ax.set_ylabel("Image index")
    fig.colorbar(
        im,
        cax=axis("scale", 101.3, 91, 2, 39),
        extend="both",
        label="Cosine distance",
        ticks=[0.9, 1, 1.1],
    )
    left = axis("H", 128, 91, 27, 39)
    right = axis("observed", 157, 91, 16, 39)
    right.patch.set_visible(False)
    left.patch.set_visible(False)
    left.hist(null, bins=40, facecolor="#adbcc7", edgecolor="white", linewidth=0.25)
    left.set(xlim=(-0.075, 0.105), xticks=[-0.05, 0, 0.05], ylabel="Permutations")
    right.set(xlim=(0.375, 0.47), xticks=[0.41], yticks=[])
    for ax in [left, right]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 940)
        ax.set_xticklabels([f"{v:.2f}" for v in ax.get_xticks()])
    right.spines["left"].set_visible(False)
    right.axvline(rho, color=blue, lw=1.2, ymax=0.84)
    right.text(
        0.337,
        0.96,
        f"ρ = {rho:.3f}",
        ha="center",
        va="top",
        color="#383e43",
        weight="bold",
        transform=right.transAxes,
    )
    for ax, side in [(left, 1), (right, 0)]:
        ax.plot(
            [side],
            [0],
            marker=[(-1, -1), (1, 1)],
            markersize=4,
            markeredgewidth=0.7,
            color="black",
            clip_on=False,
            transform=ax.transAxes,
        )
    fig.text(150 / 175, 1 - 137 / H, "Spearman ρ", ha="center", va="center")

    def score(z):
        return unit_ranks(squareform(pdist(z, "cosine"))) @ y

    whole = [
        score(standardize(np.load(args.counts / (key + ".npz"))["counts"].mean(1)))
        for key in ("1_64", "1_16")
    ] + [rho]
    samples = np.load(DATA / "samples.npz")
    broad, central = [
        np.array([score(full[:, idx]) for idx in samples[key]])
        for key in ("broad", "central")
    ]
    np.savez(figures / "rsa.npz", whole=whole, broad=broad, central=central, null=null)
    print(whole, np.median(broad), np.median(central))
    letters("IJK", 141, [1, 61, 117])
    i, j, k = [axis(n, p, 147, 43, 24) for n, p in zip("IJK", [15, 73, 130])]
    navy = "#383e43"
    for ax, title in zip(
        [i, j, k], ["Network scale", "Matched neuron counts", "Sampling region"]
    ):
        ax.set_title(title, weight="normal")
        ax.set(ylim=(0.30, 0.44), yticks=[0.30, 0.34, 0.38, 0.42])
        ax.set_axisbelow(True)
    i.set(
        ylabel="Spearman ρ",
        xlim=(-0.4, 2.4),
        xticks=[0, 1, 2],
        xticklabels=["1/64", "1/16", "Full"],
    )
    i.plot(range(3), whole, "o-", color="#8294a3", mfc="white", ms=4, lw=1)
    i.plot(2, whole[2], "o", color=blue, ms=4, zorder=4)

    def value(ax, x, y, v):
        ax.text(x, y, f"{v:.3f}", ha="center", va="bottom", color=navy)

    for p, v in enumerate(whole):
        value(i, p, v + 0.013, v)
    j.axhline(whole[0], ls="--", color="#8998a4", lw=0.7)
    j.plot(0, whole[0], "o", color="#8294a3", mfc="white", ms=4)
    value(j, 0, whole[0] + 0.013, whole[0])
    for ax, names in [(j, ["1/64", "Full"]), (k, ["Model-wide", "Central"])]:
        ax.set(xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=names)
    k.set(ylim=(0.07, 0.47), yticks=[0.1, 0.2, 0.3, 0.4])

    for ax, p, arr, color in [
        (j, 1, broad, blue),
        (k, 0, broad, blue),
        (k, 1, central, "#164974"),
    ]:
        body = ax.violinplot(arr, [p], widths=0.67, showextrema=False)["bodies"][0]
        body.set_facecolor(color)
        body.set_edgecolor(color)
        low, med, high = np.quantile(arr, [0.025, 0.5, 0.975])
        ax.vlines(p, low, high, color=color, lw=1.25)
        ax.plot(p, med, "o", color=color, mec="white", ms=4)
        value(ax, p, max(arr) + np.ptp(ax.get_ylim()) * 0.035, med)
    out = figures / "Fig5_A-K_refined"
    fig.savefig(out.with_name("Fig5_refined_preview.png"), dpi=160)
    for ext in (".svg", ".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=600)
    # Store the bitmaps upright and use explicit text attributes for PowerPoint.
    import base64
    import io
    from PIL import Image

    def upright(match):
        tag = match[0]
        encoded = re.search(r'base64,([^"]+)', tag)[1]
        bitmap = Image.open(io.BytesIO(base64.b64decode(encoded)))
        stream = io.BytesIO()
        bitmap.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(stream, format="PNG")
        tag = re.sub(
            r'base64,[^"]+',
            "base64," + base64.b64encode(stream.getvalue()).decode(),
            tag,
        )
        return re.sub('transform="[^"]+"', "", tag).replace(' y="-', ' y="')

    def font(match):
        weight = 700 if match[1] else 400
        return f'font-family="DejaVu Sans, Arial, sans-serif" font-size="{match[2]}" font-weight="{weight}" style="'

    svg = out.with_suffix(".svg")
    content = re.sub(r"<image\b[^>]+>", upright, svg.read_text())
    content = re.sub(
        r"""style="(font-weight: 700; )?font-size: (\d+)px; font-family: 'DejaVu Sans', sans-serif; """,
        font,
        content,
    )
    svg.write_text(content)

    Image.open(out.with_suffix(".png")).convert("RGB").save(
        out.with_suffix(".tif"), dpi=(600, 600), compression="tiff_lzw"
    )


if __name__ == "__main__":
    main()
