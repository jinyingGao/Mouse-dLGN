"""Pack the four prepared grayscale stimulus PNGs used for Figure 5C."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = {}
    for index in (21, 57, 72, 113):
        path = args.images / f"scene.{index:03d}.gray_120x240.png"
        with Image.open(path) as image:
            if image.size != (240, 120):
                parser.error(f"Expected a 240 by 120 pixel image at {path}")
            frames[str(index)] = np.array(image.convert("L"))
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **frames)


if __name__ == "__main__":
    main()
