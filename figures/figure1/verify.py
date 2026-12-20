"""Validate Fig. 1 against the full-scale network and single-cell recordings."""

import argparse
import hashlib
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from .protocol import TYPES, STEPS

here = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("output", type=Path)
p.add_argument("--data", type=Path, default=here / "recordings")
a = p.parse_args()
for line in (here / "inputs.sha256").read_text().splitlines():
    expected, name = line.split("  ", 1)
    if hashlib.sha256((here.parents[1] / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Figure 1 input checksum mismatch: {name}")
pop = pd.read_csv(a.output / "Fig1B.csv")
network = here.parents[1] / "networks/full_scale"
types = pd.read_csv(network / "lgn_node_types.csv", sep=" ").set_index("node_type_id")
if not pop.node_id.is_unique or pop.population.value_counts().to_dict() != {
    "relaycell": 31000,
    "interneuron": 3096,
}:
    raise ValueError("Incomplete or duplicated Figure 1B population")
with h5py.File(network / "lgn_nodes.h5") as f:
    group = f["nodes/lgn"]
    np.testing.assert_array_equal(pop.node_id, group["node_id"][:])
    np.testing.assert_array_equal(pop.type_id, group["node_type_id"][:])
    np.testing.assert_array_equal(pop.population, types.loc[pop.type_id, "pop_name"])
    idx = group["node_group_index"][:]
    for key in ("x", "y", "z", "rotation_angle_yaxis", "tuning_angle"):
        np.testing.assert_allclose(
            pop[key], group["0"][key][:][idx], rtol=1e-7, atol=1e-12, err_msg=key
        )
print(f"Verified {len(pop):,} Figure 1B nodes against SONATA.")
ref = pd.read_csv(here / "reference_rates.csv")
rates = pd.read_csv(a.output / "Fig1C-H.csv")
experiment = rates.loc[rates.source == "experiment"].drop(columns="source")
experiment.columns = ["panel", "pA", "value"]
pd.testing.assert_frame_equal(
    experiment.reset_index(drop=True),
    pd.read_csv(here / "experimental.csv"),
    check_dtype=False,
)
rates = rates[rates.source != "experiment"].rename(
    columns={rates.columns[-1]: "new_hz"}
)
df = ref.merge(rates, on=["panel", "source", "pA"], how="outer", validate="one_to_one")
if df.isna().any().any():
    raise ValueError("Incomplete rate table")
df["delta_hz"] = df.new_hz - df.hz
df.to_csv(a.output / "rate_check.csv", index=False)
print("Matching rates:", (df.delta_hz == 0).sum(), "of", len(df))
if len(df) != 102 or (df.delta_hz != 0).any():
    raise ValueError("F–I mismatch. See rate_check.csv")
if a.data.resolve() == (here / "recordings").resolve():
    print("Verified saved recording checksums, cell IDs and experimental points.")
    raise SystemExit(0)
for i, group in enumerate(TYPES):
    for tid in group:
        with np.load(here / "recordings" / f"{tid}.npz") as ref, np.load(
            a.data / f"{tid}.npz"
        ) as z:
            err = max(np.max(abs(ref[f"v{pa}"] - z[f"v{pa}"])) for pa in STEPS[i])
            print(tid, "max voltage difference (mV)", err)
            if not np.isfinite(err) or err > 0.001:
                raise ValueError(f"Voltage difference exceeds 0.001 mV for type {tid}")
