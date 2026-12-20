"""Count spikes for S1 from the RGC grating test population."""

from pathlib import Path
import argparse
import h5py
import numpy as np


def count(root):
    counts = np.empty((2, 3, 5, 8, 5400), dtype=np.uint16)
    for i, tf in enumerate([4, 10]):
        for j, sf in enumerate([0.08, 0.12, 0.14]):
            print(tf, sf, flush=True)
            for t in range(5):
                for k, angle in enumerate(range(0, 360, 45)):
                    path = (
                        root
                        / f"trial{t}/rgc_tf{tf}_sf{sf}_theta{angle}_phase0_spikes.h5"
                    )
                    with h5py.File(path) as f:
                        g = f["spikes/rgc"]
                        times = g["timestamps"][:]
                        ids = g["node_ids"][:].astype(int)
                        assert times.min() >= 0 and times.max() <= 1200
                        c = np.bincount(ids[times > 200], minlength=5400)
                        assert c.max() < 65536
                        counts[i, j, t, k] = c
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    np.savez_compressed(a.output, counts=count(a.root))
