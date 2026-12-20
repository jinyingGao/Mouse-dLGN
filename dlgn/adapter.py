"""Process-local hooks for unmodified BMTK 1.1.2. Install before building BioNetwork."""

import ast
from pathlib import Path
import bmtk, h5py, numpy as np
from bmtk.simulator.bionet import biocell
from bmtk.simulator.core.pyfunction_cache import py_modules
from bmtk.simulator.bionet.sonata_adaptors import BioEdge
from neuron import h


def parse(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def reader(path):
    with h5py.File(path) as f:
        ds = f["dlgn/weights_uS"]
        offset = ds.id.get_offset()
        if offset is None or ds.dtype != np.float64 or ds.attrs["units"] != "uS":
            raise ValueError("Expected contiguous float64 contact conductances in uS")
        weights = np.memmap(
            path, mode="r", offset=offset, shape=ds.shape, dtype=ds.dtype
        )

    def read(edge, src_node, trg_node):
        start = int(edge["contact_start"])
        n = int(edge.nsyns)
        if start < 0 or n < 1 or start + n > weights.size:
            raise IndexError((start, n))
        return weights[start : start + n]

    return read


def install(transport, network=None):
    if bmtk.__version__ != "1.1.2":
        raise RuntimeError("Requires bmtk==1.1.2")
    if network is not None:
        for name in ("rgc", "lgn"):
            py_modules.add_synaptic_weight(
                "frozen_" + name,
                reader(Path(network) / (name + "_lgn_edges.h5")),
                overwrite=True,
            )
    for field in ("source_sections", "source_distance", "target_distance"):
        setattr(BioEdge, field, property(lambda e, k=field: parse(e[k])))

    def connect(cell, edge, src, syn_weight, stim=None):
        ids, prob = cell.morphology.find_sections(
            section_names=edge.target_sections,
            distance_range=edge.target_distance,
            cache=True,
        )
        n = int(edge.nsyns)
        if not len(ids) or len(syn_weight) != n:
            raise ValueError(
                ("Invalid target or weight count", src.node_id, cell.node_id)
            )
        idx = cell.prng.choice(ids, n, p=prob)
        sections = cell._secs[idx]
        positions = cell.morphology.seg_props.x[idx]
        syns = [edge.load_synapses(x, sec) for x, sec in zip(positions, sections)]
        cell._synapses.extend(syns)
        cell._edge_type_ids.extend([edge.edge_type_id] * n)
        for i, syn in enumerate(syns):
            if stim is not None:
                nc = h.NetCon(stim.hobj, syn)
            elif edge.source_sections == ["axonal"]:
                gid = cell._network.gid_pool.get_gid(
                    name=src.population_name, node_id=src.node_id
                )
                nc = transport.pc.gid_connect(gid, syn)
            else:
                nc = transport.connector(cell, edge, src, syn, i)
            nc.weight[0] = syn_weight[i]
            nc.delay = edge["delay"]
            cell.netcons.append(nc)
            cell._connections.append(
                biocell.ConnectionStruct(edge, src, syn, nc, stim is not None)
            )
        return n

    biocell.BioCell._set_connections = connect
