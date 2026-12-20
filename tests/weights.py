"""Check weight arrays and optionally compare against the original MPI audit tables."""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import h5py
from dlgn.adapter import reader


def verify(path, audits=None):
    triads = pd.read_csv(path / "approved_contact_allocation.csv").set_index("triad_id")
    if audits:

        def read(pattern):
            return (
                pd.concat(
                    pd.read_csv(p, float_precision="round_trip")
                    for p in sorted(audits.glob(pattern))
                )
                .set_index("triad_id")
                .loc[triads.index]
            )

        rc = read("triad_audit_rank*.csv")
        src = read("triad_source_audit_rank*.csv")
        assert len(src) == len(rc) == len(triads)
    for name in ["rgc", "lgn"]:
        h5 = path / (name + "_lgn_edges.h5")
        with h5py.File(h5) as f:
            g = f["edges/" + name + "_to_lgn"]
            ix = g["edge_group_index"][:].astype(int)
            counts = g["0/nsyns"][:].astype(int)
            starts = g["0/contact_start"][:].astype(np.int64)
            weights = f["dlgn/weights_uS"][:]
            assert np.array_equal(starts, counts.cumsum() - counts)
            assert len(weights) == counts.sum() and np.all(
                np.isfinite(weights) & (weights > 0)
            )
            print(name, len(ix), len(weights))

            class Edge(dict):
                pass

            read_weight = reader(h5)
            for i in [0, len(ix) // 2, len(ix) - 1]:
                k = ix[i]
                edge = Edge(contact_start=starts[k])
                edge.nsyns = counts[k]
                np.testing.assert_array_equal(
                    read_weight(edge, None, None),
                    weights[starts[k] : starts[k] + counts[k]],
                )
            for prefix, x, y in (
                [("RGC_IN", "RGC_id", "IN_id"), ("RGC_RC", "RGC_id", "RC_id")]
                if name == "rgc"
                else [("IN_RC_dend", "IN_id", "RC_id")]
            ):
                rows = triads[prefix + "_edge_row"].to_numpy()
                ordinals = triads[prefix + "_contact"].to_numpy()
                assert np.array_equal(g["source_node_id"][:][rows], triads[x])
                assert np.array_equal(g["target_node_id"][:][rows], triads[y])
                assert np.all((ordinals >= 0) & (ordinals < counts[ix[rows]]))
                loc = starts[ix[rows]] + ordinals
                assert len(np.unique(loc)) == len(loc)
                if audits:
                    ref = {
                        "RGC_IN": src.weight_after,
                        "RGC_RC": rc.exc_weight_after,
                        "IN_RC_dend": rc.inh_weight_after,
                    }[prefix].to_numpy()
                    print(
                        prefix,
                        len(ref),
                        "max abs diff",
                        np.max(abs(weights[loc] - ref)),
                        "different",
                        np.sum(weights[loc] != ref),
                    )
                    np.testing.assert_allclose(weights[loc], ref, rtol=1e-13, atol=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("network", type=Path)
    p.add_argument("--audits", type=Path)
    args = p.parse_args()
    verify(args.network, args.audits)
