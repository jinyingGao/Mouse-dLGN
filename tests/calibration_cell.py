"""Exercise the single-process calibration adapter on one extracted triad."""

import sys, json, h5py, tempfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from optimization.synaptic import simulate as s
from network_builder.freeze import sample
import subprocess

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    folder = root / "example"
    subprocess.run(
        [sys.executable, "-m", "tests.make_example", str(folder)], check=True
    )
    cfg = json.loads((s.F / "config.json").read_text())
    for entries in cfg["networks"].values():
        for item in entries:
            for k, v in item.items():
                item[k] = str(folder / Path(v).name)
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "input.h5").rename(folder / "spikes.h5")
    (folder / "explicit_triads.csv").write_text(
        "IN_id,RC_id,RGC_id,IN_section,IN_x\n1,0,0,dend[0],0.5\n"
    )
    with h5py.File(folder / "lgn_nodes.h5") as f:
        typ = int(f["nodes/lgn/node_type_id"][1])
    (folder / "cell_selection.csv").write_text(
        f"node_id,node_type_id,is_core,is_RC\n0,1000,True,True\n1,{typ},True,False\n"
    )
    gains = {"RGC_to_RC": 1, "RGC_to_IN_" + str(typ): 1, "dend_to_RC": 1}
    (folder / "pathway_contact_counts.json").write_text(json.dumps(gains))
    weights = {}
    for name in ["rgc", "lgn"]:
        path = folder / (name + "_lgn_edge_types.csv")
        path.write_text(
            path.read_text().replace("frozen_" + name, "DirectionRule_others")
        )
        table = pd.read_csv(path, sep=" ").set_index("edge_type_id")
        with h5py.File(folder / (name + "_lgn_edges.h5"), "r+") as f:
            g = f["edges/" + name + "_to_lgn"]
            g["0/weight_seed"] = np.ones(len(g["edge_type_id"]), dtype=int)
            for t, e in zip(g["target_node_id"][:], g["edge_type_id"][:]):
                weights[name, int(t)] = sample(
                    np.random.RandomState(1), 1, 1, table.loc[e, "syn_weight"]
                )[0]
    digest = hashlib.sha256(
        np.array([weights["lgn", 0], weights["rgc", 0], weights["rgc", 1]]).tobytes()
    ).hexdigest()
    (folder / "instantiated_synapse_audit.json").write_text(
        json.dumps(dict(weight_sha256=digest))
    )
    s.F = folder
    run = s.build(root, 1, sys.argv[1])
    assert len(run("test", gains)) == 2
    print("PASS: single-process triad")
