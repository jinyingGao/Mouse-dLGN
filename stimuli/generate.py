"""Generate a SONATA retinal spike file for one visual condition."""

import argparse, contextlib, hashlib, os
from pathlib import Path
import h5py
import numpy as np
from mpi4py import MPI
from bmtk.simulator.filternet.lgnmodel.movie import Movie, GratingMovie
from bmtk.simulator.filternet.modules.create_spikes import f_rate_to_spike_train
from bmtk.simulator.filternet.lgnmodel.poissongeneration import (
    generate_inhomogenous_poisson,
)
from dlgn.retina import default_cell_loader
from .gabor import Node, load_nodes, NET


def stimulus(kind, index=0, theta=0, image=None):
    if kind in ("flash_on", "flash_off"):
        contrast = 1 if kind == "flash_on" else -1
        frames = np.where(np.arange(161) < 20, 0, contrast)
        return (
            kind,
            400,
            Movie(
                np.broadcast_to(frames[:, None, None], (161, 120, 240)),
                frame_rate=400.0,
                y_dir="up",
            ),
        )
    if kind in ("dsi", "osi"):
        sf, tf = (0.04, 8) if kind == "dsi" else (0.08, 4)
        movie = GratingMovie(120, 240, frame_rate=1000.0, y_dir="up").create_movie(
            t_min=0.0,
            t_max=1.2,
            gray_screen_dur=0.0,
            cpd=sf,
            temporal_f=tf,
            contrast=1.0,
            theta=theta,
            phase=0.0,
        )
        return f"tf{tf}_sf{sf}_theta{theta}_phase0", 1200, movie
    if image is None:
        raise ValueError("Supply a prepared image or movie with --image")
    sdk = kind == "sdk"
    if sdk and not 0 <= index < 118:
        raise ValueError("SDK index must be 0..117")
    name, duration, onset, gray = (
        (f"scene.{index:03d}.gray", 600, 100, 128)
        if sdk
        else (f"shape.{index:04d}", 300, 50, 0)
    )
    if image.suffix == ".npy":
        data = np.load(image, allow_pickle=False)
    else:
        from PIL import Image

        with Image.open(image) as im:
            data = np.asarray(im.convert("L"))
    if data.shape == (120, 240):
        if not sdk and data.dtype == np.uint8:
            data = data.astype(float) / 127.5 - 1.0
        frames = np.full((duration, 120, 240), gray, dtype=data.dtype)
        frames[onset:] = data
        data = frames
    if (
        data.shape != (duration, 120, 240)
        or not np.all(data[:onset] == gray)
        or not np.all(data[onset:] == data[onset])
    ):
        raise ValueError("Unexpected image dimensions, onset or background")
    if sdk and data.dtype != np.uint8:
        raise ValueError("SDK expects uint8")
    if not sdk and not np.all((data >= -1) & (data <= 1)):
        raise ValueError("Shape contrast outside [-1,1]")
    return (
        name,
        duration,
        Movie(
            Movie.normalize_matrix(data, domain=True),
            frame_rate=1000.0,
            y_dir="up" if sdk else "down",
        ),
    )


def spikes(node, scene, duration, movie, trial):
    gid = int(node["node_id"])
    cell = default_cell_loader(Node(node), None, {})
    t, r = map(np.asarray, cell.evaluate(movie, downsample=1, separable=True))
    if not np.all(np.isfinite(r) & (r >= 0)):
        raise ValueError(f"Invalid rates for {gid}")
    ms = t * 1000
    if scene.startswith("flash_"):
        seed = (
            2026121100
            + (2 * trial + int(scene == "flash_off")) * 1000003
            + 104729 * gid
        ) % 2**32
        ms = np.arange(161) * 2.5
    else:
        prefix = "SDK20261120" if scene.startswith("scene.") else "Mouse-dLGN-v1"
        seed = int.from_bytes(
            hashlib.sha256(f"{prefix}:{scene}:{trial}:{gid}".encode()).digest()[:4],
            "little",
        )
    try:
        times = np.asarray(
            f_rate_to_spike_train(ms, r, seed, 0.0, duration, 0.1), dtype=float
        )
    except UnboundLocalError:
        times = 1000 * np.asarray(generate_inhomogenous_poisson(t, r, seed=seed))
    if not np.all((times >= 0) & (times < duration)):
        raise ValueError(f"Invalid spikes for {gid}")
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "kind", choices=["flash_on", "flash_off", "dsi", "osi", "sdk", "shape"]
    )
    p.add_argument("output", type=Path)
    p.add_argument("--network", type=Path, default=NET)
    p.add_argument("--trial", type=int, required=True, choices=range(5))
    p.add_argument("--theta", type=int, choices=range(0, 360, 45), default=0)
    p.add_argument("--index", type=int)
    p.add_argument("--image", type=Path)
    a = p.parse_args()
    if a.kind in ("sdk", "shape") and a.index is None:
        p.error("Specify --index")
    comm = MPI.COMM_WORLD
    if a.output.exists():
        raise FileExistsError(a.output)
    scene, duration, movie = stimulus(a.kind, a.index, a.theta, a.image)
    nodes = load_nodes(a.network)
    local = []
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        for node in nodes.iloc[comm.rank :: comm.size].to_dict("records"):
            local.append(
                (int(node["node_id"]), spikes(node, scene, duration, movie, a.trial))
            )
    parts = comm.gather(local, root=0)
    if comm.rank == 0:
        records = sorted(row for part in parts for row in part)
        if [i for i, _ in records] != nodes.node_id.tolist():
            raise RuntimeError("Incomplete RGC coverage")
        a.output.parent.mkdir(exist_ok=True, parents=True)
        with h5py.File(a.output, "x") as f:
            g = f.create_group("spikes/rgc")
            g.attrs["sorting"] = "by_id"
            g["node_ids"] = np.repeat(
                nodes.node_id.to_numpy(), [len(t) for _, t in records]
            )
            g["timestamps"] = np.concatenate([t for _, t in records])
            g["timestamps"].attrs["units"] = "ms"
            f.attrs.update(
                scene=scene,
                trial=a.trial,
                duration_ms=duration,
                population_size=len(nodes),
            )


if __name__ == "__main__":
    main()
