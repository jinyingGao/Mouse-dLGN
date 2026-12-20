"""Hold topology fixed to compare direct sampling with the historical two-stage arithmetic."""

from pathlib import Path
import csv
import tempfile
import h5py
import numpy as np
import pandas as pd
from network_builder.freeze import convert
from dlgn.integrity import check


def compare():
    src = Path("networks/full_scale")
    check(src)
    rows = pd.read_csv(
        "network_builder/conn_props/edge_type.csv", float_precision="round_trip"
    )
    params = {
        (r.target_model_id, "RGC" if r.source_label == "RGC" else r.source_sections): r
        for r in rows.itertuples()
    }
    assert len(params) == len(rows) == 27
    with tempfile.TemporaryDirectory() as work:
        raw = Path(work) / "input"
        raw.mkdir()
        out = Path(work) / "output"
        out.mkdir()
        (out / "lgn_nodes.h5").symlink_to((src / "lgn_nodes.h5").resolve())
        for name in ("rgc", "lgn"):
            filename = f"{name}_lgn_edge_types.csv"
            with (src / filename).open() as f:
                types = list(csv.DictReader(f, delimiter=" "))
            for r in types:
                row = params.pop(
                    (
                        int(r["target_query"].split("'")[1]),
                        r.get("source_sections", "RGC"),
                    )
                )
                assert row.weight_max == float(r["syn_weight"]) and row.delay == float(
                    r["delay"]
                )
                r.update(
                    syn_weight=repr(float(row.weight_max)),
                    weight_function=row.weight_func,
                )
            with (raw / filename).open("w") as f:
                writer = csv.DictWriter(f, fieldnames=types[0], delimiter=" ")
                writer.writeheader()
                writer.writerows(types)
            graph = f"{name}_lgn_edges.h5"
            with h5py.File(src / graph) as f, h5py.File(raw / graph, "w") as g:
                f.copy("edges", g)
                del g[f"edges/{name}_to_lgn/0/contact_start"]
            convert(raw, out, name)
            with h5py.File(src / graph) as f, h5py.File(out / graph) as g:
                a = f["dlgn/weights_uS"][:]
                b = g["dlgn/weights_uS"][:]
                print(
                    name,
                    "max abs error (uS)",
                    np.max(abs(a - b)),
                    "max relative error",
                    np.max(abs(a - b) / a),
                    "unequal",
                    np.count_nonzero(a != b),
                    flush=True,
                )
                np.testing.assert_allclose(a, b, rtol=1e-14, atol=0)
        assert not params


if __name__ == "__main__":
    compare()
