"""Rebuild the retinogeniculate and local inhibitory connectivity tables."""
import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def retinal_rows(network):
    with h5py.File(network / "rgc_nodes.h5") as f:
        rgcs = f["nodes/rgc/node_id"][:]
    with h5py.File(network / "lgn_nodes.h5") as f:
        cells = f["nodes/lgn"]
        ids = cells["node_id"][:]
        types = cells["node_type_id"][:]
    np.testing.assert_array_equal(rgcs, np.arange(len(rgcs)))
    np.testing.assert_array_equal(ids, np.arange(len(ids)))
    with h5py.File(network / "rgc_lgn_edges.h5") as f:
        edges = f["edges/rgc_to_lgn"]
        source = edges["source_node_id"][:].astype(np.intp)
        target = edges["target_node_id"][:].astype(np.intp)
        assert np.all(edges["edge_group_id"][:] == 0)
        contacts = edges["0/nsyns"][:][edges["edge_group_index"][:]]
    pairs = np.unique(source * len(ids) + target)
    partners, recipients = np.divmod(pairs, len(ids))
    rows = [[] for _ in range(4)]
    for population in (types < 2000, types >= 2000):
        keep = population[target]
        distinct = population[recipients]
        measures = [
            np.bincount(target[keep], contacts[keep], minlength=len(ids))[population],
            np.bincount(recipients[distinct], minlength=len(ids))[population],
            np.bincount(partners[distinct], minlength=len(rgcs)),
            np.bincount(source[keep], contacts[keep], minlength=len(rgcs)),
        ]
        for row, values in zip(rows, measures):
            low, median, high = np.quantile(values, [.25, .5, .75])
            row.append(f"{median:g} [{low:g}, {high:g}]")
    return rows


def inhibitory_rows():
    path = ROOT / "network_builder/conn_props/lgn_conn_props.json"
    props = json.loads(path.read_text())
    rows = []
    for key in ("inDend-re", "inAxon-re", "inDend-in", "inAxon-in"):
        p = props[key]
        sigma = p["sigma"]
        scale = (p["R0"] / sigma) ** 2
        amplitude = min(1, p["A_literature"] * scale / -math.expm1(-scale))
        rows.append([f"{amplitude:.6f}", f"{sigma:g}"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    template = (HERE / "template.tex").read_text()
    tables = {
        "S3": (["RC", "IN"], retinal_rows(ROOT / "networks/full_scale")),
        "S4": (["A", "sigma_um"], inhibitory_rows()),
    }
    for name, (header, rows) in tables.items():
        labels = (HERE / (name + "_rows.txt")).read_text().splitlines()
        with (args.output / (name + "_Table.csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Measure"] + header)
            for label, row in zip(labels, rows):
                writer.writerow([label] + row)
                template = template.replace("@ROW@", " & ".join([label] + row) + r" \\", 1)
    (args.output / "S3_S4_Tables.tex").write_text(template)


if __name__ == "__main__":
    main()
