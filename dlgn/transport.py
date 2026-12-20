"""Process-local replacement for BMTK's local-only dendritic connector."""

from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd, h5py
from neuron import h


class DendriticTransport:
    def __init__(self, comm, edge_file=None, edge_table=None, records=None):
        self.comm = comm
        self.pc = h.ParallelContext()
        self.pending = []
        self.keep = []
        self.sites = {}
        self.placeholders = {}
        if records is None:
            with h5py.File(edge_file) as f:
                g = f["edges/lgn_to_lgn"]
                s = g["source_node_id"][:]
                t = g["target_node_id"][:]
                e = g["edge_type_id"][:]
                n = g["0/nsyns"][:][g["edge_group_index"][:]]
            table = pd.read_csv(edge_table, sep=" ")
            dt = set(table[table.source_sections.str.contains("basal")].edge_type_id)
            records = [
                (int(a), int(b), int(c), int(d))
                for a, b, c, d in zip(s, t, e, n)
                if c in dt
            ]
        self.offsets = {}
        offset = 0
        for src, trg, typ, n in records:
            key = (src, trg, typ)
            if key in self.offsets:
                raise RuntimeError(
                    "Parallel dendritic edge identity requires explicit row key"
                )
            self.offsets[key] = (offset, n)
            offset += n
        self.expected = offset

    def connector(self, cell, edge, src, syn, ordinal):
        key = (int(src.node_id), int(cell.node_id), int(edge.edge_type_id))
        offset, n = self.offsets[key]
        if not 0 <= ordinal < n:
            raise ValueError(key)
        gid = 200000000 + offset + ordinal
        nc = h.NetCon(None, syn)
        self.placeholders[id(nc)] = gid
        self.pending.append(
            dict(
                gid=gid,
                source=key[0],
                target=key[1],
                edge_type=key[2],
                ordinal=ordinal,
                sections=list(edge.source_sections),
                distance=list(edge.source_distance),
                target_rank=self.comm.rank,
            )
        )
        return nc

    def install(self):
        from .adapter import install

        install(self)

    def finalize(self, cells, outdir):
        local = {int(c.node_id): c for c in cells}
        owners = {}
        for part in self.comm.allgather({n: self.comm.rank for n in local}):
            for n, r in part.items():
                if n in owners:
                    raise RuntimeError("Duplicate cell owner")
                owners[n] = r
        outbound = [[] for _ in range(self.comm.size)]
        if self.comm.allreduce(sum(z["source"] not in owners for z in self.pending)):
            raise RuntimeError("Missing source owner")
        for z in self.pending:
            outbound[owners[z["source"]]].append(z)
        incoming = self.comm.alltoall(outbound)
        returns = [[] for _ in range(self.comm.size)]
        source_rows = []
        for batch in incoming:
            for z in batch:
                cell = local[z["source"]]
                ix, _ = cell.morphology.find_sections(
                    z["sections"], z["distance"], cache=True
                )
                if len(ix) == 0:
                    raise RuntimeError("No eligible source dendrite")
                seed = int.from_bytes(
                    hashlib.sha256(str(z["gid"]).encode()).digest()[:4], "little"
                )
                rng = np.random.default_rng(seed)
                sec = cell._secs[int(rng.choice(ix))]
                x = float(rng.random())
                self.pc.set_gid2node(z["gid"], self.comm.rank)
                det = h.NetCon(sec(x)._ref_v, None, sec=sec)
                det.threshold = -10.0
                self.pc.cell(z["gid"], det)
                self.keep.append(det)
                site = dict(
                    gid=z["gid"],
                    source=z["source"],
                    target=z["target"],
                    section=sec.name().split("].", 1)[-1],
                    x=x,
                    source_rank=self.comm.rank,
                    target_rank=z["target_rank"],
                    threshold_mV=float(det.threshold),
                )
                returns[z["target_rank"]].append(site)
                source_rows.append(site)
        for part in self.comm.alltoall(returns):
            for z in part:
                self.sites[z["gid"]] = z
        self.comm.Barrier()
        connected = set()
        for cell in cells:
            for c in cell.connections():
                gid = self.placeholders.get(id(c._connector))
                if gid is not None:
                    if gid in connected:
                        raise ValueError(gid)
                    connected.add(gid)
                    old = c._connector
                    w = float(old.weight[0])
                    old.active(False)
                    nc = self.pc.gid_connect(gid, c._syn)
                    nc.delay = 0.5
                    nc.weight[0] = w
                    c._connector = nc
                    cell.netcons.append(nc)
                    self.keep.extend([old, nc])
                    c._dend_site = self.sites[gid]
        nt = self.comm.allreduce(len(self.pending))
        ns = self.comm.allreduce(len(source_rows))
        nr = self.comm.allreduce(len(connected))
        if not nt == ns == nr == self.expected:
            raise RuntimeError((nt, ns, nr, self.expected))
        p = Path(outdir)
        pd.DataFrame(source_rows).to_csv(
            p / f"dendritic_transport_rank{self.comm.rank:03d}.csv", index=False
        )
        if self.comm.rank == 0:
            (p / "dendritic_transport_summary.json").write_text(
                json.dumps(
                    dict(
                        expected_contacts=self.expected,
                        target_contacts=nt,
                        active_receivers=nr,
                        source_detectors=ns,
                        all_contacts_present=True,
                    ),
                    indent=2,
                )
            )
        self.comm.Barrier()
        self.pc.set_maxstep(0.5)
