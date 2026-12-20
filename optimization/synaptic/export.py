"""Verify fitted pathway scales, optionally export a standalone summary."""

import argparse, json, csv
from pathlib import Path

D = Path(__file__).resolve().parent
root = D.parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output", type=Path)
args = p.parse_args()
scales = json.loads((D.parent / "calibration.json").read_text())["weight_scales_uS"]
types = {1000: "13032", 1100: "14032", 1200: "08022"}
records = []
with (root / "network_builder/conn_props/edge_type.csv").open() as stream:
    for r in csv.DictReader(stream):
        n = int(r["target_model_id"])
        kind = "RC" if n in types else "IN"
        if r["source_label"] == "RGC":
            key = f"RGC_to_{kind}_{types.get(n,n)}"
        else:
            key = (
                ("axon" if "axonal" in r["source_sections"] else "dend") + "_to_" + kind
            )
        if scales[key] != float(r["weight_max"]):
            raise ValueError((n, key))
        records.append(
            dict(
                target_model_id=n,
                pathway=key,
                weight_uS=scales[key],
                weight_nS=scales[key] * 1000,
            )
        )
if len(records) != 27 or set(scales) != {r["pathway"] for r in records}:
    raise ValueError("Incomplete pathway coverage")
if args.output:
    with args.output.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
print("Verified 27 pathway entries against the builder.")
