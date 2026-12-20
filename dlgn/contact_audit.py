"""Compare active input counts with frozen SONATA contacts before integration."""

import json
import h5py
import numpy as np


def expected_counts(folder):
    with h5py.File(folder / "lgn_nodes.h5") as f:
        ids = f["nodes/lgn/node_id"][:].astype(np.int64)
    expected = np.zeros((len(ids), 2), dtype=np.int64)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if np.any(np.diff(sorted_ids) == 0):
        raise ValueError("Duplicate dLGN node IDs")
    for col, name in enumerate(("rgc", "lgn")):
        with h5py.File(folder / f"{name}_lgn_edges.h5") as f:
            g = f[f"edges/{name}_to_lgn"]
            targets = g["target_node_id"][:].astype(np.int64)
            pos = np.searchsorted(sorted_ids, targets)
            if np.any(pos == len(ids)) or not np.array_equal(sorted_ids[pos], targets):
                raise ValueError(f"Unknown target in {name} edges")
            counts = g["0/nsyns"][:][g["edge_group_index"][:]].astype(np.int64)
            np.add.at(expected[:, col], order[pos], counts)
    return dict(zip(ids.tolist(), expected.tolist()))


def compare(folder, parts):
    expected = expected_counts(folder)
    seen = set()
    totals = [0, 0]
    for part in parts:
        for node, counts in part:
            if node in seen or expected.get(node) != counts:
                raise RuntimeError(
                    f"Contact audit failed for node {node} (RGC, local): "
                    f"expected {expected.get(node)}, active {counts}, duplicate={node in seen}"
                )
            seen.add(node)
            for i in range(2):
                totals[i] += counts[i]
    if len(seen) != len(expected):
        raise RuntimeError(f"Missing dLGN nodes: {len(expected) - len(seen)}")
    return dict(nodes=len(seen), retinal=totals[0], local=totals[1])


def audit(folder, cells, out, comm):
    local = []
    for cell in cells:
        counts = [0, 0]
        for link in cell.connections():
            if link._connector.active():
                counts[0 if link.is_virtual else 1] += 1
        local.append((int(cell.node_id), counts))
    parts = comm.gather(local, root=0)
    summary = None
    if comm.rank == 0:
        summary = compare(folder, parts)
        (out / "contact_audit.json").write_text(json.dumps(summary, indent=2))
    return comm.bcast(summary, root=0)
