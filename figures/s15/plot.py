"""Rebuild S15 from the four-trial model response means."""

import argparse
from pathlib import Path

import numpy as np
from figures.s8_s11 import plot as style
from figures.s8_s11.plot import ax, label, mpl, save, start

HERE = Path(__file__).resolve().parent


def distance(counts):
    responses = counts.astype(np.float64) / 4
    norm = np.linalg.norm(responses, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Undefined cosine distance for a zero response vector")
    responses /= norm
    rdm = np.clip(1 - responses @ responses.T, 0, 2)
    np.fill_diagonal(rdm, 0)
    return rdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mat", type=Path, help="Optional ShapeStimi.mat for panel A")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "responses.npz") as data:
        counts = data["counts"]
        assert counts.shape == (1900, 34096)
        stimuli = data["stimuli"]
    rdm = distance(counts)
    ref = HERE.parents[1] / "vit" / "reference"
    order = [line.split()[1] for line in (ref / "shape.sha256").read_text().splitlines()]
    if list(stimuli) != order:
        raise ValueError("Stimulus order differs from the ViT manifest")
    target = np.load(ref / "target_rdm.npy")
    np.testing.assert_allclose(rdm, target, rtol=0, atol=2e-6)
    print("Maximum absolute difference from training target:", np.max(abs(rdm - target)))
    np.save(output / "S15_RDM.npy", rdm)
    (output / "stimuli.txt").write_text("\n".join(stimuli) + "\n")
    start(90, 175 if args.mat else 89)
    fig = style.f
    if args.mat:
        import h5py
        with h5py.File(args.mat, "r") as source:
            ds = source["ShapeStimi"]
            if ds.shape != (160, 160, 9500):
                raise ValueError("Expected ShapeStimi with dimensions 160 x 160 x 9500")
            indices = np.loadtxt(HERE / "base_indices.txt", dtype=int)
            images = [np.rint(ds[:, :, k].astype(float) * 255 / 64).astype(np.uint8)
                      for k in indices]
        label(0.2, 4, 0)
        a = ax(1, 13, 84, 63)
        a.set_axis_off()
        mosaic = np.full((9 * 168, 12 * 168), 255, np.uint8)
        for idx, im in enumerate(images):
            y, x = np.array(divmod(idx, 12)) * 168
            mosaic[y : y + 168, x : x + 168] = np.pad(im, 4, constant_values=255)
            a.add_patch(
                mpl.patches.Rectangle(
                    (x + 1, y + 1), 166, 166, fill=False, edgecolor="#c7d0d6", lw=0.35
                )
            )
        a.imshow(mosaic, cmap="gray", vmin=0, vmax=255, interpolation="none")
        a.text(0.5, 1.08, "Base shapes", ha="center", transform=a.transAxes)
    offset = 86 if args.mat else 0
    label(offset + 0.2, 4, 1)
    fig.text((offset + 46) / style.W, 1 - 8 / 90, "Cosine distance", ha="center")
    b = ax(offset + 16, 13, 60, 60)
    b.grid(False)
    im = b.imshow(
        rdm,
        extent=(0.5, 1900.5, 1900.5, 0.5),
        vmin=0,
        vmax=0.30,
        cmap="viridis",
        interpolation="none",
    )
    ticks = [1, 500, 1000, 1500, 1900]
    b.set(xticks=ticks, yticks=ticks, xlabel="Stimulus index", ylabel="Stimulus index")
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([(offset + 78) / style.W, 17 / 90, 2.5 / style.W, 60 / 90]),
        orientation="vertical",
        ticks=np.arange(7) * 0.05,
    )
    cb.ax.tick_params(labelsize=8, pad=1, length=1.6)

    save(15, output)


if __name__ == "__main__":
    main()
