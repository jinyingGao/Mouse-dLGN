"""Compare trial 0 with externally supplied reference spikes or grating rates."""

import argparse, contextlib, os
from pathlib import Path
import h5py, numpy as np
from stimuli.generate import stimulus, spikes
from stimuli.gabor import load_nodes, Node
from dlgn.retina import default_cell_loader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["flash_on", "flash_off", "sdk", "osi", "dsi"])
    p.add_argument("reference", type=Path)
    p.add_argument("--image", type=Path)
    a = p.parse_args()
    nodes = load_nodes().groupby("node_type_id").head(1).to_dict("records")
    scene, duration, movie = stimulus(a.kind, image=a.image)
    error = 0.0
    with h5py.File(a.reference) as f, open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        if a.kind in ("osi", "dsi"):
            g = f["firing_rates/rgc"]
            ids = g["node_id"][:]
            col = np.array([np.flatnonzero(ids == n["node_id"]).item() for n in nodes])
            ref = g["firing_rates_Hz"][:, np.sort(col)][:, np.argsort(np.argsort(col))]
            for n, r in zip(nodes, ref.T):
                cell = default_cell_loader(Node(n), None, {})
                _, actual = cell.evaluate(movie, downsample=1, separable=True)
                error = max(error, float(np.max(np.abs(r - actual))))
                np.testing.assert_allclose(r, actual, rtol=1e-6, atol=1e-5)
        else:
            ids = f["spikes/rgc/node_ids"][:]
            times = f["spikes/rgc/timestamps"][:]
            for n in nodes:
                np.testing.assert_array_equal(
                    times[ids == n["node_id"]], spikes(n, scene, duration, movie, 0)
                )
    print(scene, len(nodes), "classes passed, max absolute error:", error)


if __name__ == "__main__":
    main()
