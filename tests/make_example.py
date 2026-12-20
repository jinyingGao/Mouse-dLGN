"""Extract a small real triad for installation testing. IDs are remapped locally."""

import shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
from bmtk.builder.index_builders import create_index_in_memory

src = Path("networks/full_scale")
out = Path(sys.argv[1])
out.mkdir(parents=True)
z = pd.read_csv(src / "approved_contact_allocation.csv").iloc[0]
for name, ids, rows in [
    ("rgc", [z.RGC_id], [z.RGC_RC_edge_row, z.RGC_IN_edge_row]),
    ("lgn", [z.RC_id, z.IN_id], [z.IN_RC_dend_edge_row]),
]:
    for suffix in ["_node_types.csv", "_lgn_edge_types.csv"]:
        shutil.copy(src / (name + suffix), out)
    filename = name + "_nodes.h5"
    with h5py.File(src / filename) as f, h5py.File(out / filename, "w") as o:
        o.attrs.update(f.attrs)
        g = f["nodes/" + name]
        a = o.create_group("nodes/" + name)
        for field in ["node_id", "node_group_id", "node_group_index", "node_type_id"]:
            a[field] = (
                g[field][:][ids]
                if field not in ("node_id", "node_group_index")
                else np.arange(len(ids), dtype=g[field].dtype)
            )
        for k, v in g["0"].items():
            a["0/" + k] = v[:][g["node_group_index"][:][ids]]
    filename = name + "_lgn_edges.h5"
    pop = "edges/" + name + "_to_lgn"
    with h5py.File(src / filename) as f, h5py.File(out / filename, "w") as o:
        o.attrs.update(f.attrs)
        g = f[pop]
        a = o.create_group(pop)
        for field, val in dict(
            source_node_id=[0, 0] if name == "rgc" else [1],
            target_node_id=[0, 1] if name == "rgc" else [0],
            edge_type_id=g["edge_type_id"][:][rows],
            edge_group_id=np.zeros(len(rows)),
            edge_group_index=np.arange(len(rows)),
        ).items():
            a[field] = np.asarray(val, dtype=g[field].dtype)
            a[field].attrs.update(g[field].attrs)
        idx = g["edge_group_index"][:][rows]
        ns = g["0/nsyns"][:][idx]
        a["0/nsyns"] = ns
        a["0/contact_start"] = np.cumsum(ns) - ns
        starts = g["0/contact_start"][:][idx]
        ds = o.create_dataset(
            "dlgn/weights_uS",
            data=np.concatenate(
                [
                    f["dlgn/weights_uS"][int(i) : int(i) + int(n)]
                    for i, n in zip(starts, ns)
                ]
            ),
        )
        ds.attrs["units"] = "uS"
    for typ in ["source", "target"]:
        create_index_in_memory(str(out / filename), pop, typ)
with h5py.File(out / "input.h5", "w") as f:
    g = f.create_group("spikes/rgc")
    g["node_ids"] = np.zeros(3, dtype=np.uint64)
    g["timestamps"] = [1.0, 4.0, 7.0]
    g["timestamps"].attrs["units"] = "ms"
