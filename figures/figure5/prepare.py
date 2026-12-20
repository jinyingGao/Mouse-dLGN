"""Count spikes in the three consolidated natural-scene simulation exports."""

from pathlib import Path
import argparse, h5py, numpy as np

SCENES = range(118)
TRIALS = range(5)


def spike_counts(root, scale, n_cells):
    source = root / f"lgn_{scale}_SDK"
    result = np.zeros((len(SCENES), len(TRIALS), n_cells), dtype=np.uint16)
    for trial in TRIALS:
        for scene in SCENES:
            if scale == "full":
                label = f"scene.{scene:03d}.gray"
                path = source / f"trial{trial:02d}" / f"{label}.h5"
            else:
                label = scene
                path = source / f"trial{trial}" / f"scene{scene:03d}.h5"
            with h5py.File(path, "r") as f:
                assert (f.attrs["scene"], f.attrs["trial"], f.attrs["duration_ms"]) == (
                    label,
                    trial,
                    600,
                ), path
                if "spikes/lgn" in f:
                    spikes = f["spikes/lgn"]
                    times = spikes["timestamps"]
                    assert times.attrs["units"] == "ms", path
                else:
                    assert f.attrs["complete"], path
                    if scale != "full":
                        assert f.attrs["population"] == "lgn", path
                        assert (f.attrs["n_cells"], f.attrs["stimulus_onset_ms"]) == (
                            n_cells,
                            100,
                        ), path
                    spikes = f
                    times = f["spike_times_ms"]
                    assert times.attrs.get("units", "ms") == "ms", path
                t, ids = times[:], spikes["node_ids"][:].astype(np.intp)
                assert (
                    t.ndim == 1 and t.shape == ids.shape and np.isfinite(t).all()
                ), path
                assert ((ids >= 0) & (ids < n_cells)).all() and (
                    (t >= 0) & (t <= 600)
                ).all(), path
                counts = np.bincount(ids[(t >= 100) & (t < 350)], minlength=n_cells)
                assert counts.max() <= np.iinfo(result.dtype).max, path
                result[scene, trial] = counts
    return result


def raster(root):
    with h5py.File(root / "lgn_full_SDK/trial00/scene.000.gray.h5") as f:
        if "spikes" in f:
            g = f["spikes/lgn"]
            return g["timestamps"][:], g["node_ids"][:]
        return f["spike_times_ms"][:], f["node_ids"][:]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for scale, n in [("1_64", 532), ("1_16", 2132), ("full", 34096)]:
        x = spike_counts(a.root, scale, n)
        print(scale, x.shape, flush=True)
        np.savez_compressed(a.output / (scale + ".npz"), counts=x)
    times, ids = raster(a.root)
    np.savez_compressed(a.output / "raster.npz", times=times, ids=ids)
