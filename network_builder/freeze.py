"""Sample per-contact conductances directly from fitted pathway scales in microSiemens."""

import argparse, csv, hashlib, math, shutil
from pathlib import Path
import h5py
import numpy as np


def sample(rng, seed, n, w):
    rng.seed(seed)
    if n <= 5:
        k = math.ceil(0.30 * n)
        x = np.concatenate(
            [
                rng.uniform(1.0, 1.0 + 9.0 * 0.30, k),
                rng.uniform(1.0 + 9.0 * 0.30, 10.0, n - k),
            ]
        )
        rng.shuffle(x)
    else:
        x = rng.uniform(1.0, 10.0, n)
    weights = (x ** (-1.6)) * w
    expected = (10.0 ** (1.0 - 1.6) - 1.0) / (9.0 * (1.0 - 1.6))
    cap = w * 30 * expected
    total = np.sum(weights)
    if total > cap:
        weights = weights * (cap / total)
    return weights


def convert(src, out, name):
    table = name + "_lgn_edge_types.csv"
    with (src / table).open() as f:
        rows = list(csv.DictReader(f, delimiter=" "))
    rules = {}
    for row in rows:
        if row["weight_function"] != "sample_final_uS":
            raise ValueError(
                "Expected final pathway scales from the builder. Refusing legacy or already frozen inputs."
            )
        target = int(row["target_query"].split("'")[1])
        w = float(row["syn_weight"])
        if not math.isfinite(w) or w <= 0:
            raise ValueError("Expected a positive final pathway scale in uS")
        rules[int(row["edge_type_id"])] = (w, target)
        row["weight_function"] = "frozen_" + name
    with (out / table).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter=" ")
        writer.writeheader()
        writer.writerows(rows)
    path = out / (name + "_lgn_edges.h5")
    shutil.copyfile(src / path.name, path)
    with h5py.File(out / "lgn_nodes.h5") as f:
        nodes = f["nodes/lgn"]
        targets = dict(
            zip(nodes["node_id"][:].tolist(), nodes["node_type_id"][:].tolist())
        )
    rng = np.random.RandomState(0)
    with h5py.File(path, "r+") as f:
        g = f["edges/" + name + "_to_lgn"]
        ix = g["edge_group_index"][:].astype(int)
        ns = g["0/nsyns"][:].astype(int)
        if (
            np.any(g["edge_group_id"][:])
            or not np.array_equal(np.sort(ix), np.arange(len(ns)))
            or min(ns) < 1
        ):
            raise ValueError("Expected one contact group and positive counts")
        start = ns.cumsum() - ns
        g["0"].create_dataset("contact_start", data=start)
        weights = np.empty(ns.sum(), dtype=np.float64)
        for s, t, e, j in zip(
            g["source_node_id"][:], g["target_node_id"][:], g["edge_type_id"][:], ix
        ):
            w, typ = rules[int(e)]
            if targets[int(t)] != typ:
                raise ValueError("Unexpected target type")
            seed = int.from_bytes(
                hashlib.sha256(f"{s}:{t}:{e}".encode()).digest()[:4], "little"
            )
            weights[start[j] : start[j] + ns[j]] = sample(rng, seed, int(ns[j]), w)
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Invalid conductance")
        ds = f.create_dataset("dlgn/weights_uS", data=weights)
        ds.attrs["units"] = "uS"
        print(name, len(ns), len(weights), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    a.destination.mkdir(exist_ok=False, parents=True)
    for name in ("lgn", "rgc"):
        for suffix in ("_nodes.h5", "_node_types.csv"):
            shutil.copyfile(
                a.original / (name + suffix), a.destination / (name + suffix)
            )
    for name in ("lgn", "rgc"):
        convert(a.original, a.destination, name)
