import argparse, re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .prepare import examples
from .analyze import calculate

DATA = Path(__file__).with_name("data")
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--model", type=Path, default=DATA / "model.npz")
parser.add_argument("--allen", type=Path, default=DATA / "allen.npz")
args = parser.parse_args()
OUTPUT = args.output
OUTPUT.mkdir(parents=True, exist_ok=True)
with np.load(args.model) as src:
    m = dict(src)
with np.load(args.allen) as src:
    experimental = dict(src)
metrics, reference, allen_rates = calculate(m, experimental, OUTPUT)
CELL_GROUPS = (
    ("RC-Y-like", 0, 15190, "#e83354"),
    ("RC-X-like", 15190, 22010, "#f0627c"),
    ("RC-W-like", 22010, 31000, "#f38ea0"),
    ("IN-default-P1", 31000, 31516, "#0F4F79"),
    ("IN-smaller-P1", 31516, 32032, "#1a6393"),
    ("IN-bigger-P1", 32032, 32548, "#2c75a5"),
    ("IN-default-P2", 32548, 33064, "#579dcb"),
    ("IN-smaller-P2", 33064, 33580, "#7cbae3"),
    ("IN-bigger-P2", 33580, 34096, "#c1dcee"),
)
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


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
    }
)
H = 137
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


letters("ABC", 0.5, [1, 70, 128])
a = axis("A", 14.8, 6, 54, 31)
b = axis("B", 97, 1.5, 28, 35.5)
t = m["off_ms"]
ids = m["off_ids"]
for _, start, end, color in CELL_GROUPS:
    mask = (ids >= start) & (ids < end)
    a.scatter(
        t[mask],
        ids[mask],
        marker="|",
        s=1.2,
        lw=0.085,
        c=color,
        alpha=0.8,
        rasterized=True,
    )
values = [metrics.off_hz.values[start:end] for _, start, end, _ in CELL_GROUPS]
assert np.isfinite(allen_rates).all()
a.set(
    xlim=(0, 400),
    ylim=(0, 34096),
    xlabel="Time (ms)",
    ylabel="Neuron ID",
    xticks=np.arange(0, 401, 100),
)
a.axvline(50, color="#888888", ls="--", lw=0.55)
for x, w, label, shade in [(50, 350, "Flash OFF", "#eaeef1")]:
    a.add_patch(
        plt.Rectangle(
            (x, 1.02),
            w,
            0.13,
            transform=a.get_xaxis_transform(),
            clip_on=False,
            fc=shade,
        )
    )
    a.text(
        x + w / 2,
        1.085,
        label,
        ha="center",
        va="center",
        transform=a.get_xaxis_transform(),
        color="black",
    )
draw_rate_boxes(b, values + [allen_rates], 8, label_scale=1, manuscript=True)

b.set_yticks(range(1, 11), LABELS + ["Allen LGd"])
b.spines[["top", "right"]].set_visible(False)
b.tick_params(axis="y", pad=1.4)
b.spines[["bottom", "left"]].set_linewidth(0.65)
for box in b.patches:
    box.set_linewidth(0.44)
for line in b.lines:
    line.set_linewidth(0.95 if line.get_color() == "#ff9631" else 0.44)
out = OUTPUT / "Fig4_nodes"
angles = np.arange(0, 360, 45)
theta = np.deg2rad(angles)
c = m["dg4"]
r = c.mean(0)
nodes = examples(c)
np.testing.assert_array_equal(nodes, m["nodes"])
d, o = [abs(r @ np.exp(1j * h * theta)) / np.maximum(r.sum(-1), 1e-9) for h in (1, 2)]
labels = ["DS", "NS", "OS"]
table = pd.DataFrame(r[nodes], columns=[f"Hz_{a}" for a in angles])
table.insert(0, "node_id", nodes)
table.insert(0, "example", labels)
table["DSI"] = d[nodes]
table["OSI"] = o[nodes]
table.to_csv(out.with_suffix(".csv"), index=False)
spikes = {}
for k, node in enumerate(nodes):
    for j in range(8):
        for t in range(5):
            x = m[f"spikes_{k}_{j}_{t}"]
            if len(x) != c[t, node, j]:
                raise ValueError("Inconsistent raster")
            spikes[k, j, t] = x
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def txt(x, y, s, **kw):
    fig.text(x / 175, 1 - (48 + y) / H, s, ha="center", va="center", **kw)


letters("D", 46, [1])
for j, a in enumerate(angles):
    cx = 15.5 + j * 11.0
    txt(cx, 10.8, f"{a}°")
    u = np.array([np.cos(theta[j]), np.sin(theta[j])])
    v = np.array([-u[1], u[0]])
    icon = fig.add_axes(
        [(cx - 5) / 175, 1 - 57 / H, 10 / 175, 9 / H], xlim=(-5, 5), ylim=(-4.5, 4.5)
    )
    icon.axis("off")
    for shift in (-1.15, 0, 1.15):
        center = (shift - 1.35) * u
        icon.plot(
            *(np.array([center - 2.1 * v, center + 2.1 * v]).T),
            lw=1.1,
            color="#35414b",
            solid_capstyle="butt",
        )
    icon.arrow(
        *(u * 0.6),
        *(u * 3.45),
        width=0.22,
        head_width=1.6,
        head_length=1.45,
        length_includes_head=True,
        color="#121a20",
        lw=0,
    )
for k, label in enumerate(labels):
    y = 23.2 + 24.1 * k
    txt(5.2, y, label, weight="normal", color="#313c46")
    for j in range(8):
        ax = fig.add_axes(
            [(10.5 + j * 11.0) / 175, 1 - (48 + y + 8.7) / H, 10 / 175, 17.4 / H]
        )
        ax.set_facecolor("#f2f6f9")
        for t in range(5):
            x = spikes[k, j, t]
            ax.vlines(x, t - 0.20, t + 0.20, color="#19242c", lw=0.30)
        ax.set(xlim=(0, 1000), ylim=(-0.5, 4.5), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    p = fig.add_axes(
        [107.1 / 175, 1 - (48 + y + 9.5) / H, 19 / 175, 19 / H], projection="polar"
    )
    p.set(
        xticks=theta,
        xticklabels=[],
        yticks=[6.25, 12.5, 18.75, 25],
        yticklabels=[],
        ylim=(0, 25),
    )
    p.grid(color="#d7dfe5", lw=0.34)
    p.spines["polar"].set(color="#8da3b3", lw=0.45)
    a = np.r_[theta, 2 * np.pi]
    v = np.r_[r[nodes[k]], r[nodes[k], 0]]
    p.fill(a, v, color="#d62728", alpha=0.25)
    p.plot(a, v, "o-", ms=1.4, lw=0.65, color="#d62728")
    if k == 0:
        for x0, y0, s in [
            (129.6, y, "0°"),
            (116.6, y - 12.05, "90°"),
            (103.1, y, "180°"),
            (116.6, y + 12.05, "270°"),
        ]:
            txt(x0, y0, s)
fig.add_artist(
    plt.Line2D([10.5 / 175, 20.5 / 175], [1 - 132 / H] * 2, color="#263849", lw=1)
)
txt(25, 84, "1 s")
from matplotlib.colors import to_rgba
from scipy.stats import gaussian_kde, ks_2samp

out = OUTPUT / "Fig4"
results = []
for j, key in enumerate(["OOI", "OSI", "DSI"]):
    # The paper plotted CSV-reloaded model indices and Allen OOI.
    model = pd.read_csv(OUTPUT / "model.csv", usecols=[key])[key].values
    allen = (
        pd.read_csv(OUTPUT / "allen_OOI.csv")[key].values
        if key == "OOI"
        else reference[key]
    )
    model, allen = [v[np.isfinite(v)] for v in (model, allen)]
    results.append([key, len(model), len(allen), 1 - ks_2samp(model, allen).statistic])
    if j:
        letters("CEF"[j], 0.5 + 45.5 * j, [128])
    ax = axis(key, 141, 6 + 45.5 * j, 31, 31)
    lo = -1 if j == 0 else 0
    bins = np.linspace(lo, 1, 41)
    grid = np.linspace(lo, 1, 501)
    for values, label, color in [
        (allen, "Allen LGd", "#ef8016"),
        (model, "Model", "#1676b5"),
    ]:
        assert np.all((values >= lo - 1e-8) & (values <= 1 + 1e-8))
        ax.hist(
            values.clip(lo, 1),
            bins=bins,
            density=True,
            color=to_rgba(color, 0.16),
            edgecolor="white",
            linewidth=0.35,
        )
        ax.plot(grid, gaussian_kde(values)(grid), lw=1.0, color=color, label=label)
    ax.set(xlim=(lo, 1), xlabel=key, xticks=np.linspace(lo, 1, 5 if not j else 6))
    ax.tick_params(length=2.4, width=0.7, pad=2.5)
    if j != 0:
        ax.set(ylim=(0, 14), yticks=[0, 4, 8, 12])
    ax.set_ylabel("Density")
    if j:
        ax.set_xticks([0, 0.5, 1])
    if j == 1:
        ax.legend(frameon=False, handlelength=1, handletextpad=0.35, borderaxespad=0.1)
print(results)
pd.DataFrame(
    results, columns=["metric", "model_n", "allen_n", "similarity_1_minus_KS"]
).to_csv(out.with_suffix(".csv"), index=False)
if args.model == DATA / "model.npz" and args.allen == DATA / "allen.npz":
    for actual, expected in [
        (out.with_suffix(".csv"), "reference.csv"),
        (OUTPUT / "Fig4_nodes.csv", "examples.csv"),
    ]:
        pd.testing.assert_frame_equal(
            pd.read_csv(actual), pd.read_csv(DATA / expected), rtol=0, atol=1e-12
        )
fig.savefig(OUTPUT / "Fig4_preview.png", dpi=160)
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
        r'base64,[^"]+', "base64," + base64.b64encode(stream.getvalue()).decode(), tag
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
    out.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600)
)
