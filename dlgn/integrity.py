"""Bind a triad allocation to its exact SONATA network."""

import hashlib, json


def fingerprints(folder):
    paths = [
        folder / (name + suffix)
        for name in ("lgn", "rgc")
        for suffix in (
            "_nodes.h5",
            "_node_types.csv",
            "_lgn_edges.h5",
            "_lgn_edge_types.csv",
        )
    ]
    paths.append(folder / "approved_contact_allocation.csv")
    hashes = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
    return hashes


def seal(folder, seed):
    with (folder / "manifest.json").open("x") as f:
        json.dump(dict(triad_seed=seed, sha256=fingerprints(folder)), f, indent=2)


def check(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["sha256"] != fingerprints(folder):
        raise ValueError(
            "Network or triad allocation changed. Rebuild from a consistent network before simulation."
        )
