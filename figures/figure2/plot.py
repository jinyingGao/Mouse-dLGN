from pathlib import Path
import numpy as np, pandas as pd, io, base64, re, xml.etree.ElementTree as ET
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import argparse
from .analyze import DATA, calculate

p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
p.add_argument("--rebuild-kernels", action="store_true")
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
out = args.output / "Fig2C"
metrics = calculate()
metrics.to_csv(args.output / "selectivity.csv", index=False)
names = metrics.pop_name.unique()
chirp = np.load(DATA / "chirp.npz")
if args.rebuild_kernels:
    from .kernels import build

    rebuilt = build()
    np.savez_compressed(args.output / "kernels.npz", **rebuilt)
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
W, H = 175, 151


def ax(x, t, w, h, blank=True):
    a = fig.add_axes([x / W, 1 - (t - 49 + h) / H, w / W, h / H])
    if blank:
        a.axis("off")
    return a


def txt(x, t, s, weight="normal", size=8, color="black", ha="center"):
    fig.text(
        x / W,
        1 - (t - 49) / H,
        s,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        weight=weight,
    )


def kernel(name, x, y, size, spatial):
    a = ax(x, y, size, size)
    if args.rebuild_kernels:
        if spatial:
            a.imshow(
                rebuilt[name + "_spatial"],
                cmap="RdBu_r",
                origin="lower",
                vmin=-0.05,
                vmax=0.05,
                interpolation="bilinear",
            )
        else:
            for part, color in [("dom", "black"), ("non_dom", "#939ca5")]:
                if name + "_" + part in rebuilt:
                    a.plot(*rebuilt[name + "_" + part], color=color, lw=0.75)
            a.set_xlim(0, 0.3)
    elif spatial:
        a.imshow(
            np.asarray(Image.open(DATA / f"{name}.png")),
            aspect="auto",
            interpolation="bilinear",
        )
        return
    else:
        svg = ET.parse(DATA / f"{name}.svg")
        rec = svg.find(".//{*}clipPath/{*}rect")
        l, t, w, ht = [float(rec.get(k)) for k in ("x", "y", "width", "height")]
        a.set(xlim=(l, l + w), ylim=(t + ht, t))
        for p in svg.findall(".//{*}path[@clip-path]"):
            z = np.fromstring(
                p.get("d").replace("M", " ").replace("L", " "), sep=" "
            ).reshape(-1, 2)
            a.plot(
                *z.T, color=ink if "#000000" in p.get("style") else "#939ca5", lw=0.75
            )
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


fig = plt.figure(figsize=(W / 25.4, H / 25.4))
txt(2.5, 53, "C", "bold", 12)
for x, s in [
    (15.5, "Spatial\nkernel"),
    (38, "Temporal\nkernel"),
    (83, "‘Chirp’"),
    (131.5, "OSI"),
    (160, "DSI"),
]:
    txt(x, 53.8 if "\n" in s else 52, s)
ax(52, 54.6, 62, 3.6).imshow(
    np.asarray(Image.open(DATA / "chirp.png")), aspect="auto", interpolation="bilinear"
)
ink = "black"
for i, name in enumerate(names):
    y = 59.5 + 17.55 * i
    kernel(name, 8.8, y, 13.4, True)
    kernel(name, 31.3, y, 13.4, False)
    txt(8.8, y + 15.42, name.replace("Uniform", "NS"), ha="left")
    q = pd.DataFrame(
        dict(timestamps=chirp[name + "_time"], node_ids=chirp[name + "_id"])
    )
    assert q.node_ids.nunique() == 20
    a = ax(51, y, 65, 13.4, False)
    a.scatter(q.timestamps, q.node_ids, s=0.35, linewidths=0, color="black")
    a.margins(0.05)
    a.set(xticks=[], yticks=[])
    a.spines[["left", "right"]].set_visible(False)
    for side in ["top", "bottom"]:
        a.spines[side].set_color("#6a6a6a")
    for x, k in [(119.5, "OSI"), (148, "DSI")]:
        v = metrics.loc[metrics.pop_name == name, k].values
        assert len(v) == 100
        a = ax(x, y, 24, 13.4, False)
        if max(v) > 0.375:
            print(name, k, "above histogram range:", v[v > 0.375])
        a.hist(
            v,
            bins=np.arange(0, 0.4, 0.025),
            color="#797d80",
            edgecolor="#282b2f",
            lw=0.35,
        )
        a.axvline(0.1, color="#333333", lw=0.52, ls="--")
        a.set(xlim=(0, 0.4), xticks=[0, 0.2, 0.4], yticks=[])
        a.tick_params(labelbottom=i == 7, length=1.6, width=0.45)
        if i == 7:
            a.set_xticklabels(["0", "0.2", "0.4"])
        a.spines[["left", "top", "right"]].set_visible(False)
        a.spines["bottom"].set_color("#737373")
save(out)
