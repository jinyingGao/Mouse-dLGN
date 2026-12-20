"""Generate independent 350 ms Gabor RGC inputs using the original spatial basis."""

import argparse
import contextlib

import json
import os
from pathlib import Path


import h5py
from mpi4py import MPI
import numpy as np
import pandas as pd
from dlgn.retina import default_cell_loader
from bmtk.simulator.filternet.lgnmodel.movie import Movie
from scipy import sparse, signal

ROOT = Path(__file__).resolve().parent
NET = ROOT.parent / "networks/full_scale"
CONDITIONS = [
    (x, y, angle)
    for x in range(-40, 41, 10)
    for y in range(-40, 41, 10)
    for angle in (0, 45, 90)
]
GRAY_MS = 100
DURATION_MS = 350
N_RGC = 43016


class Node(dict):
    predefined_jitter = False
    non_dom_params = None

    def __getattr__(self, name):
        for key, prefix in (
            ("weights", "weight"),
            ("kpeaks", "kpeaks"),
            ("delays", "delay"),
        ):
            if name == key or name == key + "_non_dom":
                domain = "non_dom" if name.endswith("_non_dom") else "dom"
                return [self[f"{prefix}_{domain}_{i}"] for i in (0, 1)]
        raise AttributeError(name)


def stimulus_basis():
    yy, xx = np.mgrid[:120, :240]
    basis = sparse.lil_matrix((486, 120 * 240))
    for i, (x, y, angle) in enumerate(CONDITIONS):
        dx, dy = xx - (120 + x), yy - (60 + y)
        mask = dx**2 + dy**2 <= 100
        theta = np.deg2rad(angle)
        phase = 2 * np.pi * 0.08 * (dx[mask] * np.cos(theta) + dy[mask] * np.sin(theta))
        positions = np.flatnonzero(mask)
        basis[2 * i, positions] = 0.8 * np.sin(phase)
        basis[2 * i + 1, positions] = 0.8 * np.cos(phase)
    display_time = np.floor(np.arange(250) * 60 / 1000) / 60
    phase = 2 * np.pi * 4 * display_time
    temporal = np.pad([np.cos(phase), -np.sin(phase)], ((0, 0), (GRAY_MS, 0)))
    return basis.tocsr(), temporal


def load_nodes(folder=None):
    folder = folder or NET
    types = pd.read_csv(folder / "rgc_node_types.csv", sep=r"\s+")
    with h5py.File(folder / "rgc_nodes.h5") as f:
        g = f["nodes/rgc"]
        nodes = pd.DataFrame(
            {k: v[:][g["node_group_index"][:]] for k, v in g["0"].items()}
        )
        nodes["node_id"] = g["node_id"][:]
        nodes["node_type_id"] = g["node_type_id"][:]
    nodes = nodes.merge(types, on="node_type_id", validate="many_to_one").sort_values(
        "node_id"
    )
    if not np.array_equal(nodes.node_id.to_numpy(), np.arange(N_RGC)):
        raise ValueError("Unexpected RGC population or IDs")
    return nodes


def rates(node, basis, temporal, selected, cell=None):
    if cell is None:
        cell = default_cell_loader(Node(node), None, {})
    units = getattr(cell, "lnunit_list", [cell])
    drive = np.zeros((len(selected), DURATION_MS))
    for unit in units:
        linear = unit.linear_filter
        kernel = linear.spatial_filter.get_kernel(
            np.arange(120), np.arange(240), threshold=-1
        )
        coeff = np.asarray(
            basis[:, kernel.row_inds * 240 + kernel.col_inds].dot(kernel.kernel)
        )
        coeff = coeff.reshape(243, 2)[selected] * linear.amplitude
        tk = linear.temporal_filter.get_kernel(
            t_range=np.arange(DURATION_MS) * 0.001, threshold=0, reverse=True
        ).full()[::-1]
        filtered = np.stack(
            [signal.fftconvolve(row, tk)[:DURATION_MS] for row in temporal]
        )
        drive += coeff @ filtered
    return np.maximum(drive + float(node["spont_fr"]), 0)


def validate(nodes, basis, temporal):
    conditions = (0, 121, 242)
    movies = {
        i: Movie(
            (basis[2 * i : 2 * i + 2].T @ temporal)
            .T.reshape(DURATION_MS, 120, 240)
            .astype(np.float32),
            frame_rate=1000,
            y_dir="up",
        )
        for i in conditions
    }
    max_error = 0.0
    for _, group in nodes.groupby("pop_name"):
        for i in conditions:
            x, y, _ = CONDITIONS[i]
            node = group.loc[
                ((group.x - (120 + x)) ** 2 + (group.y - (60 + y)) ** 2).idxmin()
            ].to_dict()
            cell = default_cell_loader(Node(node), None, {})
            units = getattr(cell, "lnunit_list", [cell])
            exact = [
                np.asarray(u.evaluate(movies[i], separable=True)[1]) for u in units
            ]
            expected = np.asarray(
                cell.transfer_function(*exact) if len(exact) > 1 else exact[0]
            )
            actual = rates(node, basis, temporal, [i], cell)[0]
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-6)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return f"FilterNet validated across {nodes.pop_name.nunique()} RGC classes; max error {max_error:.6g} Hz"


def spike_times(hazard, n, rng):
    if not n:
        return np.empty(0)
    events = np.sort(rng.uniform(0, hazard[-1], n))
    ix = np.searchsorted(hazard, events, side="right")
    previous = np.r_[0, hazard[:-1]]
    return ix + (events - previous[ix]) / (hazard[ix] - previous[ix])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--network", type=Path, default=NET)
    ap.add_argument("--trial", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--limit", type=int, choices=range(1, 244), default=243)
    args = ap.parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.rank
    nodes = load_nodes(args.network)
    basis, temporal = stimulus_basis()
    if rank == 0:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            report = validate(nodes, basis, temporal)
        print(report, flush=True)
    comm.Barrier()
    if args.validate_only:
        return
    run = args.run_dir.resolve()
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
    comm.Barrier()
    inputs = run / "stimulus"
    inputs.mkdir(exist_ok=True)
    order = np.random.default_rng(1122026 + args.trial).permutation(len(CONDITIONS))
    rows = []
    order = order[: args.limit]
    for i in order:
        x, y, angle = CONDITIONS[i]
        scene = f"gabor_{i:03d}"
        rows.append(
            dict(
                trial=args.trial,
                scene=scene,
                input_file=f"stimulus/{scene}.h5",
                duration_ms=DURATION_MS,
                x_position=x,
                y_position=y,
                orientation=angle,
                stimulus_onset_ms=GRAY_MS,
            )
        )
    pending = (
        [i for i in range(len(rows)) if not (run / rows[i]["input_file"]).exists()]
        if rank == 0
        else None
    )
    pending = comm.bcast(pending, root=0)
    indices = order[pending]
    ids, stamps = ([[] for _ in pending] for _ in range(2))
    if pending:
        local = nodes.iloc[rank :: comm.size].to_dict("records")
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            for node in local:
                gid = int(node["node_id"])
                hazard = np.cumsum(
                    rates(node, basis, temporal, indices) * 0.001, axis=1
                )
                for j, condition in enumerate(indices):
                    rng = np.random.default_rng(
                        [112700000, args.trial, int(condition), gid]
                    )
                    times = spike_times(hazard[j], rng.poisson(hazard[j, -1]), rng)
                    if len(times):
                        ids[j].append(np.full(len(times), gid, dtype=np.uint32))
                        stamps[j].append(times)

        def merge(chunks, dtype):
            return np.concatenate(chunks) if chunks else np.empty(0, dtype=dtype)

        for j, i in enumerate(pending):
            parts = comm.gather((merge(ids[j], "u4"), merge(stamps[j], "f8")), root=0)
            if rank == 0:
                node_id, time = (np.concatenate(x) for x in zip(*parts))
                assert np.all(np.isfinite(time) & (time >= 0) & (time < DURATION_MS))
                sort = np.argsort(node_id, kind="stable")
                path = run / rows[i]["input_file"]
                tmp = path.with_suffix(".tmp")
                with h5py.File(tmp, "w") as f:
                    group = f.create_group("spikes/rgc")
                    group.attrs["sorting"] = "by_id"
                    group.create_dataset(
                        "node_ids", data=node_id[sort], compression="gzip"
                    )
                    group.create_dataset(
                        "timestamps", data=time[sort], compression="gzip"
                    ).attrs["units"] = "ms"
                    f.attrs.update(
                        trial=args.trial,
                        scene=rows[i]["scene"],
                        duration_ms=DURATION_MS,
                        complete=True,
                        protocol="gabor-independent-350ms-v1",
                    )
                tmp.replace(path)
                if (j + 1) % 20 == 0 or j + 1 == len(pending):
                    print(f"RGC inputs: {j+1}/{len(pending)} new files", flush=True)
    if rank == 0:
        for row in rows:
            with h5py.File(run / row["input_file"]) as f:
                for key in ("trial", "scene", "duration_ms"):
                    if f.attrs[key] != row[key]:
                        raise ValueError(f"Mismatched input {f.filename}: {key}")
                assert (
                    f.attrs["complete"]
                    and f.attrs["protocol"] == "gabor-independent-350ms-v1"
                )
        csv = run / "tasks.csv"
        tmp = csv.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(csv)
        (run / "input_complete.json").write_text(
            json.dumps(dict(trial=args.trial, tasks=len(rows), n_rgc=N_RGC))
        )


if __name__ == "__main__":
    main()
