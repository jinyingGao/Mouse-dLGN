"""Decode eight grating directions from held-out full-network RC responses."""

import hashlib
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ANGLES = np.arange(0, 360, 45)
TRIALS = np.arange(5)
START_MS = 200
WINDOWS = (1000,)
SIZES = (25, 50, 100, 200, 500, 1000, 2000)
N_DRAWS = 100
SEED = 2026112901


def load_counts(INPUT, output):
    with h5py.File(
        Path(__file__).resolve().parents[2] / "networks/full_scale/lgn_nodes.h5"
    ) as f:
        g = f["nodes/lgn"]
        node_ids = g["node_id"][:]
        rc_ids = np.sort(node_ids[g["node_type_id"][:] < 2000])
    assert len(node_ids) == 34096 and len(rc_ids) == 31000
    assert np.array_equal(np.sort(node_ids), np.arange(len(node_ids)))
    rc_lookup = np.full(len(node_ids), -1, dtype=int)
    rc_lookup[rc_ids] = np.arange(len(rc_ids))
    counts = np.zeros(
        (len(WINDOWS), len(TRIALS), len(ANGLES), len(rc_ids)), dtype=np.int32
    )
    digests = set()
    for t in TRIALS:
        for j, angle in enumerate(ANGLES):
            scene = f"tf8_sf0.04_theta{angle}_phase0"
            path = INPUT / f"trial{t:02d}" / f"{scene}.h5"
            with h5py.File(path) as f:
                assert f.attrs["complete"] and f.attrs["duration_ms"] == 1200
                assert f.attrs["trial"] == t and f.attrs["scene"] == scene
                assert f.attrs.get("n_cells", f.attrs.get("lgn_cell_count")) == len(
                    node_ids
                )
                ids = f["node_ids"][:]
                times = f["spike_times_ms"][:]
            assert ids.shape == times.shape and np.isfinite(times).all()
            assert ((0 <= ids) & (ids < len(node_ids))).all()
            digest = hashlib.sha256(ids.tobytes() + times.tobytes()).hexdigest()
            assert digest not in digests, f"Duplicate spike output: {path}"
            digests.add(digest)
            mapped = rc_lookup[ids]
            for k, window in enumerate(WINDOWS):
                keep = (mapped >= 0) & (times >= START_MS) & (times < START_MS + window)
                counts[k, t, j] = np.bincount(mapped[keep], minlength=len(rc_ids))
        print(f"Trial {t + 1}/5: read eight directions", flush=True)
    assert np.all(np.diff(counts, axis=0) >= 0)
    np.savez_compressed(
        output,
        counts=counts,
        rc_ids=rc_ids,
        window_ms=WINDOWS,
        start_ms=START_MS,
        trial=TRIALS,
        angles=ANGLES,
    )
    return counts


def decode(counts, subset, sizes):
    n_cells = counts.shape[-1]
    permutation = np.random.default_rng(SEED + subset).permutation(n_cells)
    rows = []
    for size in sizes:
        for k, window in enumerate(WINDOWS):
            x = counts[k][..., permutation[:size]]
            for t in TRIALS:
                train = x[TRIALS != t].reshape(-1, size)
                decoder = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000),
                )
                decoder.fit(train, np.tile(ANGLES, len(TRIALS) - 1))
                predicted = decoder.predict(x[t])
                rows.append(
                    (subset, size, window, t + 1, int((predicted == ANGLES).sum()))
                )
    return rows


DATA = Path(__file__).resolve().with_name("data")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--raw", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    keys = ["draw", "n_RC", "window_ms", "test_trial"]
    result = []
    for suffix, name in [("", "full"), ("_no_dend", "no_dend")]:
        filename = name + ".npz"
        if args.raw:
            counts = load_counts(
                args.raw / ("lgn_full_DG_0p04cpd_8Hz" + suffix), args.output / filename
            )
        else:
            counts = np.load(DATA / filename)["counts"]
        assert counts.shape == (1, 5, 8, 31000)
        rows = [row for i in range(N_DRAWS) for row in decode(counts, i, SIZES)]
        frame = pd.DataFrame(rows, columns=keys + ["correct"]).set_index(keys)
        result.append((frame.correct / 8).rename("accuracy_" + name))
    folds = pd.concat(result, axis=1)
    folds.to_csv(args.output / "folds.csv")
    draws = folds.groupby(keys[:3]).mean()
    draws.to_csv(args.output / "paired_draws.csv")
    print(((draws.accuracy_full - draws.accuracy_no_dend) * 100).groupby("n_RC").mean())


if __name__ == "__main__":
    main()
