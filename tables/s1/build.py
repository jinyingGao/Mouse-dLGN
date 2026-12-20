"""Recompute S1 Table from the full network and trial spike counts."""

import argparse
from pathlib import Path
import h5py
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
NETWORK = HERE.parents[1] / "networks/full_scale"


def summarize(path):
    types = pd.read_csv(NETWORK / "rgc_node_types.csv", sep=" ").set_index(
        "node_type_id"
    )
    with h5py.File(NETWORK / "rgc_nodes.h5") as f:
        g = f["nodes/rgc"]
        np.testing.assert_array_equal(g["node_id"][:], np.arange(43016))
        labels = types.loc[g["node_type_id"][:], "pop_name"].values
        idx = g["node_group_index"][:]
        sigma, ratio, scale = [
            g["0/" + k][:][idx] for k in ["sigma", "ratio", "sub_ratio"]
        ]
    diameter = 4 * sigma * np.sqrt(ratio)
    with np.load(path) as data:
        # Equal exposure per polarity. Integer totals avoid rounding at OOI quartile ties.
        bright, dark = data["flash"].sum(1, dtype=np.int64)
        rates = data["dg"].mean(2)
    assert rates.shape == (2, 3, 8, 43016)
    theta = np.arange(8) * np.pi / 4
    rows = []
    for pol in ["OFF", "ON", "ON-OFF"]:
        for j, size in enumerate(["Large", "Medium", "Small"]):
            for i, time in enumerate(["S", "T"]):
                for tune in ["DS", "OS", "Uniform"]:
                    name = "_".join([pol, size, time, tune])
                    select = labels == name
                    assert select.any()
                    subfields = pol == "ON-OFF" or tune == "DS"
                    d = f"{np.median(diameter[select]):.2f}"
                    if subfields:
                        d += f"/{np.median((diameter*scale)[select]):.2f}"
                    row = dict(
                        Class=name.replace("_", "-").replace("Uniform", "NS"),
                        N=int(select.sum()),
                        Polarity=pol.replace("-", "/")
                        if pol == "ON-OFF" or not subfields
                        else pol + "/" + pol,
                        Diameter=d,
                        Ratio=f"{np.median(np.maximum(ratio,1/ratio)[select]):.2f}",
                    )
                    r = rates[i, j][:, select]
                    with np.errstate(invalid="ignore"):
                        osi, dsi = [
                            abs(np.exp(1j * k * theta) @ r) / r.sum(0) for k in [2, 1]
                        ]
                        on, off = bright[select], dark[select]
                        ooi = (on - off) / (on + off)
                    for key, v in zip(
                        ["OSI", "DSI", "OOI", "Bright_Hz", "Dark_Hz"],
                        [osi, dsi, ooi, on / 2.5, off / 2.5],
                    ):
                        q, m, h = np.nanquantile(v, [0.25, 0.5, 0.75])
                        row[key] = f"{m:.2f} [{q:.2f}, {h:.2f}]"
                    rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--counts", type=Path, default=HERE / "counts.npz")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    table = summarize(a.counts)
    assert table.N.sum() == 43016
    table.to_csv(a.output / "S1_Table.csv", index=False)
    tex = (HERE / "template.tex").read_text()
    assert tex.count("@ROW@") == len(table)
    for row in table.values.tolist():
        row[1] = f"{row[1]:,}"
        row[7] = row[7].replace("-", "$-$")
        tex = tex.replace("@ROW@", " & ".join(row) + chr(92) * 2, 1)
    (a.output / "S1_Table.tex").write_text(tex)


if __name__ == "__main__":
    main()
