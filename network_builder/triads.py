from pathlib import Path
from collections import defaultdict, Counter
import h5py, numpy as np, pandas as pd
import argparse

p = argparse.ArgumentParser()
p.add_argument("network", type=Path)
p.add_argument("--seed", type=int, default=20261118)
args = p.parse_args()
N = D = args.network
if (D / "approved_contact_allocation.csv").exists():
    raise FileExistsError("Use a fresh network")
with h5py.File(N / "lgn_nodes.h5") as f:
    g = f["nodes/lgn"]
    rc_ids = set(g["node_id"][:][g["node_type_id"][:] < 2000])


def edges(name, group):
    with h5py.File(N / f"{name}_edges.h5") as f:
        g = f["edges/" + group]
        return (
            g["source_node_id"][:],
            g["target_node_id"][:],
            g["edge_type_id"][:],
            g["0/nsyns"][:][g["edge_group_index"][:]],
        )


s, t, e, n = edges("rgc_lgn", "rgc_to_lgn")
incoming = defaultdict(dict)
capacity = {}
duplicates = 0
for i, (a, b, c) in enumerate(zip(s, t, n)):
    if int(a) in incoming[int(b)]:
        duplicates += 1
    incoming[int(b)].setdefault(int(a), []).append(i)
    capacity[("r", i)] = int(c)
s2, t2, e2, n2 = edges("lgn_lgn", "lgn_to_lgn")
table = pd.read_csv(N / "lgn_lgn_edge_types.csv", sep=" ")
dtypes = set(table[table.source_sections.str.contains("basal")].edge_type_id)
candidates = []
usage = Counter()
structural = 0
for j, (ini, rc, typ, c) in enumerate(zip(s2, t2, e2, n2)):
    ini = int(ini)
    rc = int(rc)
    if typ not in dtypes or rc not in rc_ids:
        continue
    structural += 1
    capacity[("d", j)] = int(c)
    common = incoming[ini].keys() & incoming[rc].keys()
    for rgc in sorted(common):
        # retain edge identities even in a parallel-edge case
        for a in incoming[ini][rgc]:
            for b in incoming[rc][rgc]:
                keys = [("r", a), ("r", b), ("d", j)]
                upper = min(capacity[k] for k in keys)
                if upper <= 0:
                    continue
                candidates.append((ini, rc, rgc, a, b, j, upper))
                usage.update(keys)
cols = [
    "IN_id",
    "RC_id",
    "RGC_id",
    "RGC_IN_edge_row",
    "RGC_RC_edge_row",
    "IN_RC_dend_edge_row",
    "independent_contact_upper_bound",
]
a = pd.DataFrame(candidates, columns=cols)
if duplicates:
    raise ValueError("Ambiguous parallel retinal edges")

seed = args.seed
rng = np.random.default_rng(seed)


def caps(name, group):
    with h5py.File(N / f"{name}_edges.h5") as f:
        g = f["edges/" + group]
        return g["0/nsyns"][:][g["edge_group_index"][:]].astype(int)


r = caps("rgc_lgn", "rgc_to_lgn")
d = caps("lgn_lgn", "lgn_to_lgn")
rr = r.copy()
dd = d.copy()
rows = []
for index in rng.permutation(len(a)):
    z = a.iloc[index]
    i = int(z.RGC_IN_edge_row)
    j = int(z.RGC_RC_edge_row)
    k = int(z.IN_RC_dend_edge_row)
    count = int(min(rr[i], rr[j], dd[k]))
    if not count:
        continue
    for offset in range(count):
        rows.append(
            (
                int(z.IN_id),
                int(z.RC_id),
                int(z.RGC_id),
                i,
                j,
                k,
                int(r[i] - rr[i] + offset),
                int(r[j] - rr[j] + offset),
                int(d[k] - dd[k] + offset),
            )
        )
    rr[i] -= count
    rr[j] -= count
    dd[k] -= count
cols = [
    "IN_id",
    "RC_id",
    "RGC_id",
    "RGC_IN_edge_row",
    "RGC_RC_edge_row",
    "IN_RC_dend_edge_row",
    "RGC_IN_contact",
    "RGC_RC_contact",
    "IN_RC_dend_contact",
]
b = pd.DataFrame(rows, columns=cols)
for edge, contact in [
    ("RGC_IN_edge_row", "RGC_IN_contact"),
    ("RGC_RC_edge_row", "RGC_RC_contact"),
    ("IN_RC_dend_edge_row", "IN_RC_dend_contact"),
]:
    assert not b.duplicated([edge, contact]).any()
b.insert(0, "triad_id", np.arange(len(b)))
b.to_csv(D / "approved_contact_allocation.csv", index=False)
from dlgn.integrity import seal

seal(D, seed)
print("Triad contacts", len(b))
