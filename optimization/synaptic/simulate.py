"""Single-process BioNet calibration with local dendritic voltage detectors."""

from pathlib import Path
import json, random, hashlib
import numpy as np
import pandas as pd
from neuron import h
from bmtk.simulator import bionet
from bmtk.simulator.core.pyfunction_cache import py_modules
from dlgn.adapter import install
from network_builder.freeze import sample
from .geometry import place

D = Path(__file__).resolve().parent
F = D / "fixture"
ROOT = D.parents[1]


class Local:
    def __init__(self):
        self.pc = h.ParallelContext()
        if self.pc.nhost() != 1:
            raise RuntimeError("Run calibration as one process")

    def connector(self, cell, edge, src, syn, i):
        gid = cell._network.gid_pool.get_gid(
            name=src.population_name, node_id=src.node_id
        )
        source = cell._network.get_local_cells()[gid]
        ids, _ = source.morphology.find_sections(
            edge.source_sections, edge.source_distance, cache=True
        )
        sec = source._secs[random.choice(ids.tolist())]
        return h.NetCon(sec(np.random.rand())._ref_v, syn, sec=sec)


def build(out, threads, mechanisms=None):
    random.seed(7112026)
    np.random.seed(7112026)
    rng = np.random.RandomState(0)
    local = Local()
    install(local)

    def rule(edge, src, trg):
        return sample(
            rng, int(edge["weight_seed"]), int(edge.nsyns), float(edge["syn_weight"])
        )

    py_modules.add_synaptic_weight("DirectionRule_others", rule, overwrite=True)
    cfg = json.loads((F / "config.json").read_text())
    for k, v in cfg["components"].items():
        cfg["components"][k] = str(ROOT / v)
    if mechanisms:
        cfg["components"]["mechanisms_dir"] = str(Path(mechanisms).resolve())
    for entries in cfg["networks"].values():
        for item in entries:
            for k, v in item.items():
                item[k] = str(ROOT / v)
    cfg["inputs"]["rgc_spikes"]["input_file"] = str(F / "spikes.h5")
    cfg["output"]["output_dir"] = str(out / "build")
    conf = bionet.Config.from_dict(cfg)
    conf.build_env()
    net = bionet.BioNetwork.from_config(conf)
    sim = bionet.BioSimulator.from_config(conf, network=net, set_recordings=False)
    cells = sorted(net.get_local_cells().values(), key=lambda c: c.node_id)
    byid = {int(c.node_id): c for c in cells}
    expected = json.loads((F / "pathway_contact_counts.json").read_text())
    pathways = {k: [] for k in expected}
    weights = []
    index = {}
    digest = hashlib.sha256()
    for c in cells:
        links = list(c.connections())
        w = np.array([link.syn_weight for link in links])
        digest.update(w.tobytes())
        weights.append((c, links, w, None))
        target = int(c.node_id)
        kind = "RC" if int(c._node["node_type_id"]) < 2000 else "IN"
        for link, value in zip(links, w):
            mode = (
                "RGC"
                if link.is_virtual
                else "axon"
                if link._connector.srcgid() >= 0
                else "dendrite"
            )
            index.setdefault((target, int(link.source_node.node_id), mode), []).append(
                link
            )
            key = ("dend" if mode == "dendrite" else mode) + "_to_" + kind
            if key == "RGC_to_IN":
                key += "_" + str(c._node["node_type_id"])
            pathways[key].append((link, float(value)))
    if {k: len(v) for k, v in pathways.items()} != expected:
        raise RuntimeError("Contact counts differ")
    if (
        digest.hexdigest()
        != json.loads((F / "instantiated_synapse_audit.json").read_text())[
            "weight_sha256"
        ]
    ):
        raise RuntimeError("Initial contact weights differ")
    keep = place(F, byid, index, weights, out)
    pc = local.pc
    pc.nthread(threads)
    pc.set_maxstep(10.0)
    st = h.Vector()
    sg = h.Vector()
    pc.spike_record(-1, st, sg)
    ids = np.array(sorted(byid))
    lookup = {int(c.gid): i for i, c in enumerate(cells)}
    selection = pd.read_csv(F / "cell_selection.csv").set_index("node_id").loc[ids]

    def run(name, gains):
        _retained = net, sim, keep
        for key, contacts in pathways.items():
            modifier = (
                gains.get("RGC_RC_global", 1.0)
                if key == "RGC_to_RC"
                else gains.get("RGC_IN_global", 1.0)
                if key.startswith("RGC_to_IN_")
                else 1.0
            )
            for link, w in contacts:
                link.syn_weight = w * gains[key] * modifier
        st.resize(0)
        sg.resize(0)
        h.dt = 0.1
        h.celsius = 34
        h.finitialize(-64)
        for stop in range(50, 1501, 50):
            pc.psolve(float(stop))
        times = np.asarray(st.to_python())
        indices = np.array([lookup.get(int(g), -1) for g in sg], dtype=int)
        table = extract(ids, selection, times, indices)
        table.to_csv(out / (name + ".csv"), index=False)
        return table

    return run


def extract(ids, selection, times, indices):
    result = selection[["node_type_id"]].copy()
    result["population"] = np.where(selection.is_RC, "RC", "IN")
    for k, start in [("bright_hz", 500), ("dark_hz", 1250)]:
        valid = (indices >= 0) & (times >= start) & (times < start + 250)
        result[k] = np.bincount(indices[valid], minlength=len(ids)) / 0.25
    return result[selection.is_core | selection.is_RC].reset_index()
