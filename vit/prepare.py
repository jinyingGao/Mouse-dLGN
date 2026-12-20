"""Prepare corrected Shape inputs and optionally reconstruct the dLGN target."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from analyze import REF

CELLS = 34096
FILES = {name: digest for digest, name in
         (line.split() for line in (REF / "shape.sha256").read_text().splitlines())}
if list(FILES) != [f"{5*j+1:04d}.png" for j in range(1900)]:
    raise ValueError("Unexpected Shape manifest order")


def check_image(im, name):
    if im.size != (160, 160) or sha256(im.convert("RGB").tobytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Incorrect Shape pixels for {name}. Verify the zero-based slice.")


def images(root, mat=None):
    if mat:
        root.mkdir(parents=True, exist_ok=True)
        with h5py.File(mat) as f:
            ds = f["ShapeStimi"]
            if ds.shape != (160, 160, 9500):
                raise ValueError("Expected ShapeStimi with axes (160,160,9500) in h5py")
            for j, name in enumerate(FILES):
                image = Image.fromarray(np.rint(ds[:, :, 5*j].astype(float)*255/64).astype("uint8"))
                check_image(image, name)
                if not (root / name).exists():
                    image.save(root / name)
    for name in FILES:
        with Image.open(root / name) as im:
            check_image(im, name)
    print("Verified all 1900 Shape images in RDM order.")


def counts(root, stem):
    total = np.zeros(CELLS)
    for t in range(4):
        with h5py.File(root / f"trial{t}" / stem / f"lgn_{stem}_spikes.h5") as f:
            spikes = f["spikes/lgn"]
            times = spikes["timestamps"][:]
            ids = spikes["node_ids"][:].astype(np.int64)
        if (times.shape != ids.shape or not np.isfinite(times).all()
                or np.any((ids < 0) | (ids >= CELLS))):
            raise ValueError(f"Invalid spike data at {stem}, trial {t}")
        total += np.bincount(ids[(times > 50) & (times < 300)], minlength=CELLS)
    return total / 4


def vector(root, raw, name):
    stem = Path(name).stem
    x = counts(root, stem) if raw else np.load(root / f"{stem}_ASC.npy", allow_pickle=False)
    if x.shape != (CELLS,) or not np.isfinite(x).all() or x.min() < 0 or not x.any():
        raise ValueError(f"Invalid population vector for {name}")
    return (x / np.linalg.norm(x)).astype(np.float32)


def rebuild(root, raw, workers=1):
    features = np.empty((len(FILES), CELLS), dtype=np.float32)
    fn = partial(vector, root, raw)
    if workers == 1:
        for i, name in enumerate(FILES):
            features[i] = fn(name)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(fn, FILES, chunksize=4)):
                features[i] = row
                if (i + 1) % 100 == 0:
                    print(f"{i+1} / {len(FILES)}", flush=True)
    rdm = np.clip(1 - features @ features.T, 0, 2)
    np.fill_diagonal(rdm, 0)
    return rdm


def target(path):
    x = np.load(path, allow_pickle=False)
    ref = np.load(REF / "target_rdm.npy", allow_pickle=False)
    if x.shape != (1900, 1900) or not np.allclose(x, x.T) or np.any(np.diag(x)):
        raise ValueError("Invalid RDM")
    np.testing.assert_allclose(x, ref, atol=5e-6, rtol=0)
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, default=Path("data/shape"))
    p.add_argument("--mat", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--asc", type=Path)
    source.add_argument("--trials", type=Path)
    p.add_argument("--output", type=Path, default=Path("data/rebuilt.npy"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    images(args.images, args.mat)
    ref = target(REF / "target_rdm.npy")
    if args.asc or args.trials:
        x = rebuild(args.asc or args.trials, args.trials is not None, args.workers)
        print("Maximum absolute discrepancy:", np.max(np.abs(x-ref)))
        np.testing.assert_allclose(x, ref, atol=5e-6, rtol=0)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            np.save(f, x, allow_pickle=False)
