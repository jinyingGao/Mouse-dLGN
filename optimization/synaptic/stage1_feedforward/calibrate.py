"""Select minimum tested feedforward gains reaching 120% of the Allen mean."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
ref = pd.read_csv(D.parent / "reference.csv")
cols = ["bright_hz", "dark_hz"]
mean = np.average(ref[cols].mean(axis=1), weights=ref["count"])
target = 1.2 * mean


def select(table, in_only=False):
    groups = {"RGC_to_RC": table[table.population == "RC"]}
    for t in range(2000, 2600, 100):
        groups[f"RGC_to_IN_{t}"] = table[table.node_type_id == t]

    selected = {}
    print(f"Allen mean {mean:.6f} Hz, threshold {target:.6f} Hz")
    for key, group in groups.items():
        if in_only and key == "RGC_to_RC":
            continue
        eligible = []
        for name, sample in group.groupby("candidate"):
            if (
                sample.node_id.duplicated().any()
                or len(sample) != group.node_id.nunique()
            ):
                raise ValueError(f"Inconsistent cell set for {key}, {name}")
            if not np.isfinite(sample[cols]).all().all():
                raise ValueError("Invalid firing rate")
            if key == "RGC_to_RC":
                gain = float(name.split("_")[0][2:])
            elif name.endswith("_fixed_IN"):
                continue
            else:
                gain = float(name.split("_IN")[1])
            rate = sample[cols].mean().mean()
            if rate >= target:
                eligible.append((gain, rate))
        if not eligible:
            raise ValueError(f"No tested gain reached the target for {key}")
        gain, rate = min(eligible)
        selected[key] = gain
        print(f"{key}: {gain:g} ({rate:.4f} Hz)")
    return selected


if __name__ == "__main__":
    selected = select(pd.read_csv(D / "candidate_rates.csv"))
    (D / "selected_gains.json").write_text(json.dumps(selected, indent=2) + "\n")
