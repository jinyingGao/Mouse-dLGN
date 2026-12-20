from pathlib import Path
import numpy as np, pandas as pd, io, base64, re, xml.etree.ElementTree as ET
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import argparse
from .analyze import DATA, calculate
from matplotlib.backends.backend_pdf import PdfPages

parser = argparse.ArgumentParser(description="Render the four pages of S1.")
parser.add_argument("folder", type=Path)
parser.add_argument(
    "--preferred",
    action="store_true",
    help="Use class-specific frequencies for DSI as well as OSI",
)
parser.add_argument("--counts", type=Path, default=DATA / "counts.npz")
args = parser.parse_args()
folder = args.folder
folder.mkdir(exist_ok=True, parents=True)
result = calculate(args.counts)
result.to_csv(folder / "indices.csv", index=False)
chirps = np.load(DATA / "chirp.npz")
mpl.rcParams.update(
    {
        "font.size": 8,
        "font.sans-serif": ["DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.55,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
    }
)
W, H = 175, 171


def ax(x, t, w, h, blank=True):
    a = fig.add_axes([x / W, 1 - (t + h) / H, w / W, h / H])
    if blank:
        a.axis("off")
    return a


def txt(x, t, s, weight="normal", size=8, color="black", ha="center"):
    fig.text(
        x / W,
        1 - t / H,
        s,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        weight=weight,
    )


def kernel(name, x, y, size):
    svg = ET.parse(DATA / f"{name}.svg")
    a = ax(x, y, size, size)
    rec = svg.find(".//{*}clipPath/{*}rect")
    l, t, w, ht = [float(rec.get(k)) for k in ("x", "y", "width", "height")]
    a.set(xlim=(l, l + w), ylim=(t + ht, t))
    for p in svg.findall(".//{*}path[@clip-path]"):
        z = np.fromstring(
            p.get("d").replace("M", " ").replace("L", " "), sep=" "
        ).reshape(-1, 2)
        a.plot(*z.T, color=ink if "#000000" in p.get("style") else "#939ca5", lw=0.75)
    assert len(a.lines) > 0
    a.add_patch(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            transform=a.transAxes,
            fc="none",
            edgecolor="#888888",
            lw=0.4,
            clip_on=False,
        )
    )


def raster(name):
    return pd.DataFrame(
        dict(timestamps=chirps[name + "_time"], node_ids=chirps[name + "_id"])
    )


def save(out):
    fig.savefig(out.with_name(out.name + "_preview.png"), dpi=150)
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(out.with_suffix("." + ext), dpi=600)
    Image.open(out.with_suffix(".png")).convert("RGB").save(
        out.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600)
    )

    def upright(m):
        tag = m[0]
        data = re.search('base64,([^"]+)', tag)[1]
        b = io.BytesIO()
        Image.open(io.BytesIO(base64.b64decode(data))).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        ).save(b, format="PNG")
        tag = tag.replace(data, base64.b64encode(b.getvalue()).decode())
        if "scale(1 -1)" not in tag:
            return m[0]
        tag = re.sub('transform="[^"]+"', "", tag)
        return re.sub(' y="([^"]+)"', lambda z: f' y="{-float(z[1])}"', tag)

    svg = out.with_suffix(".svg")
    content = re.sub(r"<image\b[^>]+>", upright, svg.read_text())
    content = re.sub(
        r'<text style="(font-weight: 700; )?font-size: (\d+)px; font-family: [^;]+; ',
        lambda m: f'<text font-family="DejaVu Sans, Arial, sans-serif" font-weight="{700 if m[1] else 400}" font-size="{m[2]}" style="',
        content,
    )
    ET.fromstring(content)
    svg.write_text(content)
    plt.close(fig)


names = [
    f"{p}_{s}_{t}_{k}"
    for p in ["OFF", "ON", "ON-OFF"]
    for s in ["Large", "Medium", "Small"]
    for t in "ST"
    for k in ["DS", "OS", "Uniform"]
]
spatial = [Image.open(DATA / f"{n}.png") for n in names]
values = {}
for n in names:
    for k in ["OSI", "DSI"]:
        key = "DSI_preferred" if args.preferred and k == "DSI" else k
        values[n, k] = result.loc[result.model == n, key].values
limit = max(0.45, np.ceil(max(map(max, values.values())) * 40) / 40)
print("axis limit", limit, flush=True)
with PdfPages(folder / "FigS1_grouped_4p.pdf") as pdf:
    for page in range(4):
        rows = names[page * 14 : page * 14 + 14]
        # Add space at each change in temporal class, size and polarity.
        ypos = [9.15]
        for i in range(1, len(rows)):
            idx = 14 * page + i
            extra = (
                2.05
                if idx % 18 == 0
                else 1.45
                if idx % 6 == 0
                else 0.55
                if idx % 3 == 0
                else 0
            )
            ypos.append(ypos[-1] + 15.54 + extra)
        H = ypos[-1] + 16.5
        out = folder / f"FigS1_grouped_{page+1:02d}"
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        txt(0.5, 4.3, "S1", "bold", 12, ha="left")
        txt(173, 3.5, f"{page+1}/4", ha="right")
        for x, s in [
            (15.5, "Spatial\nkernel"),
            (38, "Temporal\nkernel"),
            (83, "‘Chirp’"),
            (131.5, "OSI"),
            (160, "DSI"),
        ]:
            txt(x, 4.05 if "\n" in s else 2.3, s)
        chirp = Image.open(DATA / "chirp.png")
        ax(52, 4.4, 62, 3.6).imshow(chirp, aspect="auto")
        ink = "black"
        for i, name in enumerate(rows):
            y = ypos[i]
            if i and (14 * page + i) % 6 == 0:
                polarity = (14 * page + i) % 18 == 0
                h = 1 - (y - (1.02 if polarity else 0.73)) / H
                fig.add_artist(
                    mpl.lines.Line2D(
                        [8.8 / W, 172 / W],
                        [h, h],
                        transform=fig.transFigure,
                        lw=0.55 if polarity else 0.35,
                        color="#939da5" if polarity else "#c3c9ce",
                    )
                )
            ax(9.675, y, 11.65, 11.65).imshow(
                spatial[14 * page + i], interpolation="bilinear"
            )
            kernel(name, 32.175, y, 11.65)
            txt(
                8.8,
                y + 13.48,
                name.replace("Uniform", "NS").replace("_", "-"),
                ha="left",
            )
            q = raster(name)
            assert q.node_ids.nunique() == 20
            a = ax(51, y, 65, 11.65, False)
            a.scatter(q.timestamps, q.node_ids, s=0.35, linewidths=0, color="black")
            a.margins(0.05)
            a.set(xticks=[], yticks=[])
            a.spines[["left", "right"]].set_visible(False)
            for side in ["top", "bottom"]:
                a.spines[side].set_color("#6a6a6a")
            for x, k in [(119.5, "OSI"), (148, "DSI")]:
                v = values[name, k]
                a = ax(x, y, 24, 11.65, False)
                bins = np.linspace(0, limit, round(limit * 40) + 1)
                counts, _, _ = a.hist(
                    v, bins=bins, color="#797d80", edgecolor="#282b2f", lw=0.35
                )
                assert counts.sum() == 100
                a.axvline(0.1, color="#333333", lw=0.52, ls="--")
                a.set(xlim=(0, limit), xticks=[0, 0.2, 0.4], yticks=[])
                a.tick_params(labelbottom=i == len(rows) - 1, length=1.6, width=0.45)
                if i == len(rows) - 1:
                    a.set_xticklabels(["0", "0.2", "0.4"])
                a.spines[["left", "top", "right"]].set_visible(False)
                a.spines["bottom"].set_color("#737373")
        pdf.savefig(fig, dpi=600)
        save(out)
        print("saved", page + 1, flush=True)
