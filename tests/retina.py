"""Construct one retinal filter per paper class from the supplied node arrays."""

from pathlib import Path
import numpy as np, h5py, pandas as pd
from dlgn.retina import install
from bmtk.simulator.filternet.pyfunction_cache import py_modules
from bmtk.simulator.filternet.lgnmodel.movie import GratingMovie
import inspect


class Node(dict):
    non_dom_params = None
    predefined_jitter = False


def test():
    install()
    assert inspect.signature(GratingMovie.__init__).parameters["y_dir"].default == "up"
    folder = Path("networks/full_scale")
    types = pd.read_csv(folder / "rgc_node_types.csv", sep=" ")
    with h5py.File(folder / "rgc_nodes.h5") as f:
        g = f["nodes/rgc"]
        ids = g["node_type_id"][:]
        for row in types.itertuples():
            i = int(g["node_group_index"][np.flatnonzero(ids == row.node_type_id)[0]])
            node = Node({k: v[i] for k, v in g["0"].items()})
            node.update(pop_name=row.pop_name, spont_fr=row.spont_fr)
            for field, prefix in [
                ("weights", "weight"),
                ("kpeaks", "kpeaks"),
                ("delays", "delay"),
            ]:
                for suffix, kind in [("", "dom"), ("_non_dom", "non_dom")]:
                    setattr(
                        node,
                        field + suffix,
                        np.array([node[f"{prefix}_{kind}_{j}"] for j in [0, 1]]),
                    )
            assert py_modules.cell_processor("default")(node, None, {}) is not None
    print("RGC filter classes:", len(types))


if __name__ == "__main__":
    test()
