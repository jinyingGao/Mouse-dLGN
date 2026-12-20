"""Render the full three-dimensional dLGN population in Figure 1B."""

import argparse
from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
AZIMUTH, ELEVATION = -0.48, 0.48  # radians
SIZE = 2360
SCALE = 1.26  # pixels per micrometre
CENTER = np.array([0.0, -350.0, 0.0])
POSITION = ("x", "y", "z", "rotation_angle_yaxis")


def load_network():
    """Resolve the SWC template, soma location and rotation for each SONATA node."""
    net = ROOT / "networks/full_scale"
    with h5py.File(net / "lgn_nodes.h5") as f:
        g = f["nodes/lgn"]
        if np.any(g["node_group_id"][:] != 0):
            raise ValueError("Expected a single node group in the full-scale network")
        idx = g["node_group_index"][:]
        nodes = pd.DataFrame(
            {"node_id": g["node_id"][:], "type_id": g["node_type_id"][:]}
        )
        for key in (*POSITION, "tuning_angle"):
            nodes[key] = g["0"][key][:][idx]
    types = pd.read_csv(net / "lgn_node_types.csv", sep=" ")
    templates = {}
    for row in types.itertuples():
        swc = np.loadtxt(ROOT / "components/morphologies" / row.morphology)
        xyz = swc[:, 2:5] - swc[swc[:, 1] == 1, 2:5].mean(0)
        index = {v: i for i, v in enumerate(swc[:, 0])}
        child = np.flatnonzero(swc[:, 6] != -1)
        parent = np.array([index[v] for v in swc[child, 6]])
        templates[row.node_type_id] = (xyz, child, parent)
    nodes["population"] = nodes.type_id.map(types.set_index("node_type_id").pop_name)
    if (
        nodes.population.value_counts().to_dict()
        != {"relaycell": 31000, "interneuron": 3096}
        or not nodes.node_id.is_unique
        or nodes.population.isna().any()
    ):
        raise ValueError("Unexpected dLGN population")
    shapes = [templates[i] for i in nodes.type_id]
    cells = np.column_stack(
        [nodes[k] for k in POSITION] + [nodes.population == "interneuron"]
    )
    return nodes, cells, shapes


def draw_batch(cells, shapes, a, b, sums, peaks):
    """Project each segment at subpixel intervals and distribute its weight bilinearly."""
    lengths = np.array([len(t[0]) for t in shapes])
    offsets = np.cumsum(lengths) - lengths
    px, py, pz = np.concatenate([t[0] for t in shapes]).T
    child = np.concatenate([t[1] + off for t, off in zip(shapes, offsets)])
    parent = np.concatenate([t[2] + off for t, off in zip(shapes, offsets)])
    x, y, z = (cells[:, :3] - CENTER).T
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    angle = cells[:, 3] + a
    q = z * ca - x * sa
    # Rotate about each soma and transform the result to camera coordinates.
    X = SIZE / 2 + (x * ca + z * sa) * SCALE
    Y = SIZE / 2 + (q * sb - y * cb) * SCALE
    D = q * cb + y * sb
    co, si, X, Y, D = np.repeat(
        [np.cos(angle), np.sin(angle), X, Y, D], lengths, axis=1
    )
    v = pz * co - px * si
    u = X + (px * co + pz * si) * SCALE
    t = Y + (v * sb - py * cb) * SCALE
    depth = D + v * cb + py * sb
    groups = np.repeat(cells[:, 4].astype(np.int64), lengths)[child]
    dx, dy = u[parent] - u[child], t[parent] - t[child]
    dist = np.hypot(dx, dy)
    n = np.ceil(dist).astype(np.int64)
    # Segments of zero projected length contribute no density.
    count = np.maximum(n, 1)
    seg = np.repeat(np.arange(len(n)), n)
    step = np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, n) + 0.5
    xx = u[child][seg] + step * (dx / count)[seg]
    yy = t[child][seg] + step * (dy / count)[seg]
    ok = (xx >= 0) & (yy >= 0) & (xx < SIZE - 1) & (yy < SIZE - 1)
    xx, yy, seg = xx[ok], yy[ok], seg[ok]
    ix, iy = xx.astype(np.int64), yy.astype(np.int64)
    fx, fy = xx - ix, yy - iy
    base = groups[seg] * SIZE**2 + iy * SIZE + ix
    zsum = depth[child] + depth[parent]
    weight = (np.exp(0.002 * zsum - 1.5) * dist / count)[seg]
    # Depth and interneuron contrast are display weights only.
    strength = np.where(groups == 1, 2.4, 1.0) * np.exp(0.004 * zsum - 4)
    np.maximum.at(peaks, base + (fx > 0.5) + SIZE * (fy > 0.5), strength[seg])
    low, high = weight * (1 - fy), weight * fy
    indices = np.stack([base, base + 1, base + SIZE, base + SIZE + 1], axis=1)
    weights = np.stack([low * (1 - fx), low * fx, high * (1 - fx), high * fx], axis=1)
    np.add.at(sums, indices.ravel(), weights.ravel())


def render(cells, shapes, a, b, batch):
    sums = np.zeros(2 * SIZE**2, dtype=np.float32)
    peaks = np.zeros_like(sums)
    # Fix accumulation order for reproducibility. Every cell is drawn.
    order = list(range(len(cells)))
    seed = 123
    for i in range(len(order) - 1, 0, -1):
        seed = (1664525 * seed + 1013904223) % 2**32
        j = seed * (i + 1) // 2**32
        order[i], order[j] = order[j], order[i]
    for start in range(0, len(order), batch):
        ids = order[start : start + batch]
        draw_batch(cells[ids], [shapes[i] for i in ids], a, b, sums, peaks)
        if start % (batch * 32) == 0:
            print(f"Rendered {start+len(ids):,} / {len(order):,}", flush=True)
    r, h = sums.reshape(2, SIZE, SIZE)
    pr, ph = peaks.reshape(2, SIZE, SIZE)
    u = r * 0.024 + np.sqrt(pr) * (pr >= ph) * 1.5
    v = h * 0.046 + np.sqrt(ph) * (ph > pr) * 1.25
    return u, v


def save_panel(out, u, v, a, b):
    """Composite RC and IN densities with a calibrated scale bar and camera axes."""
    ys, xs = np.where((u + v) > 0.002)
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    rgb = np.empty((SIZE, SIZE, 3), dtype="uint8")
    r, h = u, 1.12 * v
    for k, (x, y) in enumerate(zip([245, 45, 99], [17, 158, 205])):
        rgb[:, :, k] = 255 - ((255 - x) * r + (255 - y) * h) / (0.91 + r + h)
    fig = plt.figure(figsize=(202 / 72, 153 / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    lim = SIZE / 2 / SCALE
    ax.imshow(rgb, extent=(-lim, lim, -lim, lim), interpolation="none")
    ax.axis("off")
    cx = ((xs.max() + xs.min()) / 2 - SIZE / 2) / SCALE
    cy = (SIZE / 2 - (ys.max() + ys.min()) / 2) / SCALE
    H = (
        max((ys.max() - ys.min()) / SCALE, (xs.max() - xs.min()) / SCALE * 153 / 202)
        * 1.035
    )
    W = H * 202 / 153
    ax.set(xlim=(cx - W / 2, cx + W / 2), ylim=(cy - H / 2, cy + H / 2))
    ax.text(
        0.008,
        0.985,
        "B",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
    )
    ax.plot(
        [0.054, 0.054 + 200 / W],
        [0.043, 0.043],
        transform=ax.transAxes,
        lw=1.4,
        color="#171f27",
        solid_capstyle="butt",
    )
    ax.text(
        0.054 + 100 / W,
        0.065,
        "200 µm",
        ha="center",
        va="bottom",
        transform=ax.transAxes,
    )
    rot = np.array(
        [
            [np.cos(a), 0, np.sin(a)],
            [np.sin(a) * np.sin(b), np.cos(b), -np.cos(a) * np.sin(b)],
        ]
    )
    origin = np.array([0.868, 0.137])
    for e, label in zip(rot.T, "LDW"):
        vec = e / np.array([202, 153])
        ax.plot(
            *np.array([origin, origin + vec * 15.5]).T,
            transform=ax.transAxes,
            color="#273340",
            lw=0.88,
        )
        ax.text(
            *(origin + vec * 23),
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#172437",
        )
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(out / ("Fig1B." + ext), dpi=600)
    fig.savefig(out / "Fig1B_preview.png", dpi=270)
    plt.close(fig)
    with Image.open(out / "Fig1B.png") as image:
        image.convert("RGB").save(
            out / "Fig1B.tif", dpi=(600, 600), compression="tiff_lzw"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    nodes, cells, shapes = load_network()
    print(
        f"{len(nodes):,} cells, {sum(len(t[1]) for t in shapes):,} segments", flush=True
    )
    u, v = render(cells, shapes, AZIMUTH, ELEVATION, 64)
    save_panel(out, u, v, AZIMUTH, ELEVATION)
    nodes.to_csv(out / "Fig1B.csv", index=False)


if __name__ == "__main__":
    main()
