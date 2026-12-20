"""Build compact Fig. 4 inputs from 90 full-network output files."""

from pathlib import Path
import argparse
import numpy as np
import h5py

N = 34096
ANGLES = np.arange(0, 360, 45)


def examples(c):
    theta = np.deg2rad(ANGLES)
    r = c.mean(0)
    loo = (c.sum(0) - c) / 4

    def index(m, h):
        return abs(m @ np.exp(1j * h * theta)) / np.maximum(m.sum(-1), 1e-9)

    dl, ol = index(loo, 1), index(loo, 2)
    valid = (r.mean(1) >= 8) & (r.mean(1) <= 20) & (np.arange(len(r)) < 31000)
    scores = [
        dl.min(0) - ol.max(0) * 0.6,
        -loo.std(2).max(0) / np.maximum(r.mean(1), 1),
        ol.min(0) - dl.max(0) * 0.8,
    ]
    if not valid.any():
        raise ValueError("No eligible relay cells")
    return np.array([np.where(valid, s, -np.inf).argmax() for s in scores])


def read(path, metadata):
    with h5py.File(path) as f:
        if "n_cells" in f.attrs and f.attrs["n_cells"] != N:
            raise ValueError(path)
        if any(f.attrs[k] != v for k, v in metadata.items()):
            raise ValueError(path)
        if "spikes" in f:
            g = f["spikes/lgn"]
            times = g["timestamps"][:]
            ids = g["node_ids"][:]
        else:
            times = f["spike_times_ms"][:]
            ids = f["node_ids"][:]
        if ids.shape != times.shape or not np.all(
            (ids >= 0)
            & (ids < N)
            & (times >= 0)
            & (times <= metadata["duration_ms"] + 1e-6)
        ):
            raise ValueError(path)
        return times, ids.astype(int)


def prepare(root, out):
    data = {}
    for sign, name in [(1, "on"), (-1, "off")]:
        counts = []
        for t in range(5):
            path = root / f"lgn_full_flash_on_off/trial{t:02d}/flash_{name}.h5"
            x, n = read(
                path,
                dict(
                    trial=t,
                    contrast=sign,
                    duration_ms=400,
                    flash_onset_ms=50,
                    lgn_population_size=N,
                ),
            )
            counts.append(np.bincount(n[(x >= 50) & (x < 300)], minlength=N))
            if sign == -1 and t == 0:
                data.update(off_ids=n.astype("i4"), off_ms=x)
        data[name] = np.array(counts, dtype="i4")
    for tf, sf in [(4, "0.08"), (8, "0.04")]:
        folder = root / f"lgn_full_DG_{sf.replace('.','p')}cpd_{tf}Hz"
        counts = np.zeros((5, N, 8), dtype="i4")
        for t in range(5):
            for j, a in enumerate(ANGLES):
                scene = f"tf{tf}_sf{sf}_theta{a}_phase0"
                path = folder / f"trial{t:02d}/{scene}.h5"
                x, n = read(
                    path, dict(trial=t, scene=scene, duration_ms=1200, complete=True)
                )
                counts[t, :, j] = np.bincount(n[x > 200], minlength=N)
        data[f"dg{tf}"] = counts
    nodes = examples(data["dg4"])
    data["nodes"] = nodes
    for t in range(5):
        for j, a in enumerate(ANGLES):
            scene = f"tf4_sf0.08_theta{a}_phase0"
            path = root / f"lgn_full_DG_0p08cpd_4Hz/trial{t:02d}/{scene}.h5"
            x, n = read(
                path, dict(trial=t, scene=scene, duration_ms=1200, complete=True)
            )
            for k, node in enumerate(nodes):
                data[f"spikes_{k}_{j}_{t}"] = x[(x > 200) & (n == node)] - 200
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    print("Example IDs", nodes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.root, args.output)
