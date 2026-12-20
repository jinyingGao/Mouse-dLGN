"""Extract the six grating conditions and two flash polarities for S1 Table."""

from pathlib import Path
import argparse
import h5py
import numpy as np

N = 43016


def count(path, start, end):
    with h5py.File(path) as f:
        g = f["spikes/rgc"]
        ids = g["node_ids"][:].astype(int)
        t = g["timestamps"][:]
    assert (
        np.isfinite(t).all() and ids.shape == t.shape and ((ids >= 0) & (ids < N)).all()
    )
    c = np.bincount(ids[(t >= start) & (t < end)], minlength=N)
    assert c.max() < 65536
    return c


def extract(root, out):
    flash = np.empty((2, 10, N), dtype=np.uint16)
    dg = np.empty((2, 3, 5, 8, N), dtype=np.uint16)
    for i, pol in enumerate([1, -1]):
        for t in range(10):
            flash[i, t] = count(
                root / f"rgc_flash_multitrials/trial{t}/flash_intensity{pol}_spikes.h5",
                50,
                300,
            )
    for i, tf in enumerate([4, 10]):
        for j, sf in enumerate([0.08, 0.12, 0.14]):
            print(tf, sf, flush=True)
            for t in range(5):
                for k, a in enumerate(range(0, 360, 45)):
                    dg[i, j, t, k] = count(
                        root
                        / f"rgc_DG_multitrials/trial{t}/rgc_tf{tf}_sf{sf}_theta{a}_phase0_spikes.h5",
                        200,
                        1200,
                    )
    np.savez_compressed(out, flash=flash, dg=dg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    extract(a.root, a.output)
