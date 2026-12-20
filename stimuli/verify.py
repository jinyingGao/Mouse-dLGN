"""Validate archived grating inputs against the paper run inventory."""

import argparse, csv, hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with Path(__file__).with_name("gratings.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 80 or len({r["path"] for r in rows}) != 80:
        raise ValueError("Expected 80 distinct files")
    for row in rows:
        path = args.folder / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected grating input: {path}")
    print("Verified 80 archived grating inputs.")


if __name__ == "__main__":
    main()
