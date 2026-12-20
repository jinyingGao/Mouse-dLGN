"""Apply contact-exclusive triad placement after network construction.
Preserve the frozen contact conductance across connector replacement.
"""

from pathlib import Path
from collections import defaultdict
import json, pandas as pd
from neuron import h


def apply_triad_pairing(net, cells, allocation_file, outdir, comm):
    pc = h.ParallelContext()
    rank = comm.rank
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)
    a = pd.read_csv(allocation_file)
    local = {int(c.node_id): c for c in cells}
    owners = {}
    for part in comm.allgather({n: rank for n in local}):
        for n, r in part.items():
            if n in owners:
                raise RuntimeError("Multiple owners for neuron " + str(n))
            owners[n] = r
    # Candidates contain no parallel source-target records, checked by inventory.
    contacts = defaultdict(list)
    for cell in cells:
        for c in cell.connections():
            kind = (
                "RGC"
                if c.is_virtual
                else "dend"
                if hasattr(c, "_dend_site")
                else "axon"
            )
            contacts[(int(cell.node_id), int(c.source_node.node_id), kind)].append(c)
    retained = []
    requests = []
    audit = []
    source_audit = []
    pending_targets = []
    for z in a.itertuples():
        if z.RC_id not in local:
            continue
        rc = local[z.RC_id]
        exc = contacts[(z.RC_id, z.RGC_id, "RGC")][z.RGC_RC_contact]
        inh = contacts[(z.RC_id, z.IN_id, "dend")][z.IN_RC_dend_contact]
        old = inh._connector
        site = inh._dend_site
        ew_before = float(exc.syn_weight)
        iw_before = float(inh.syn_weight)
        secname = site["section"]
        px = site["x"]
        indexes, _ = rc.morphology.find_sections(
            ["basal", "apical"], [0, 50], cache=True
        )
        ix = min(indexes, key=lambda i: abs(rc.morphology.seg_props.dist[i] - 30.0))
        sec = rc._secs[int(ix)]
        x = float(rc.morphology.seg_props.x[ix])
        exc._syn.loc(x, sec=sec)
        inh._syn.loc(x, sec=sec)
        requests.append(
            dict(
                triad_id=int(z.triad_id),
                IN_id=int(z.IN_id),
                RC_id=int(z.RC_id),
                RGC_id=int(z.RGC_id),
                RGC_IN_contact=int(z.RGC_IN_contact),
                IN_section=secname,
                IN_x=px,
                source_rank=owners[z.IN_id],
                target_rank=rank,
            )
        )
        # The reserved event GID identifies this local dendritic detector, not soma.
        gid = 100000000 + int(z.triad_id)
        old.active(False)
        nc = h.NetCon(None, inh._syn)
        nc.delay = 0.5
        nc.weight[0] = old.weight[0]
        inh._connector = nc
        rc.netcons.append(nc)
        retained.extend([old, nc])
        pending_targets.append((rc, inh, nc, gid))
        audit.append(
            dict(
                triad_id=int(z.triad_id),
                RC_id=int(z.RC_id),
                IN_id=int(z.IN_id),
                RC_section=sec.name().split("].", 1)[1],
                RC_x=x,
                RC_distance_um=float(rc.morphology.seg_props.dist[ix]),
                RGC_id=int(z.RGC_id),
                source_rank=owners[z.IN_id],
                target_rank=rank,
                event_gid=gid,
                cross_rank=owners[z.IN_id] != rank,
                exc_weight_before=ew_before,
                exc_weight_after=float(exc.syn_weight),
                inh_weight_before=iw_before,
                inh_weight_after=float(inh.syn_weight),
                same_RC_segment=bool(exc._syn.get_segment() == inh._syn.get_segment()),
                delay_ms=float(nc.delay),
                old_connector_disabled=not bool(old.active()),
            )
        )
    # Register all dendritic event owners before integration.
    all_requests = [r for part in comm.allgather(requests) for r in part]
    for z in all_requests:
        gid = 100000000 + z["triad_id"]
        if z["source_rank"] != rank:
            continue
        cell = local[z["IN_id"]]
        secs = {s.name().split("].", 1)[1]: s for s in cell.hobj.all}
        sec = secs[z["IN_section"]]
        x = z["IN_x"]
        exc = contacts[(z["IN_id"], z["RGC_id"], "RGC")][z["RGC_IN_contact"]]
        w_before = float(exc.syn_weight)
        exc._syn.loc(x, sec=sec)
        pc.set_gid2node(gid, rank)
        det = h.NetCon(sec(x)._ref_v, None, sec=sec)
        det.threshold = -10.0
        pc.cell(gid, det)
        retained.append(det)
        source_audit.append(
            dict(
                triad_id=z["triad_id"],
                IN_id=z["IN_id"],
                RGC_id=z["RGC_id"],
                source_rank=rank,
                event_gid=gid,
                IN_section=sec.name().split("].", 1)[1],
                IN_x=x,
                same_IN_segment=bool(exc._syn.get_segment() == det.preseg()),
                weight_before=w_before,
                weight_after=float(exc.syn_weight),
                threshold_mV=float(det.threshold),
            )
        )
    comm.Barrier()
    for rc, inh, placeholder, gid in pending_targets:
        nc = pc.gid_connect(gid, inh._syn)
        nc.delay = 0.5
        nc.weight[0] = placeholder.weight[0]
        placeholder.active(False)
        inh._connector = nc
        rc.netcons.append(nc)
        retained.append(nc)
    comm.Barrier()
    pc.set_maxstep(0.5)
    pd.DataFrame(
        source_audit,
        columns=[
            "triad_id",
            "IN_id",
            "RGC_id",
            "source_rank",
            "event_gid",
            "IN_section",
            "IN_x",
            "same_IN_segment",
            "weight_before",
            "weight_after",
            "threshold_mV",
        ],
    ).to_csv(outdir / f"triad_source_audit_rank{rank:03d}.csv", index=False)
    pd.DataFrame(
        audit,
        columns=[
            "triad_id",
            "RC_id",
            "IN_id",
            "RC_section",
            "RC_x",
            "RC_distance_um",
            "RGC_id",
            "source_rank",
            "target_rank",
            "event_gid",
            "cross_rank",
            "exc_weight_before",
            "exc_weight_after",
            "inh_weight_before",
            "inh_weight_after",
            "same_RC_segment",
            "delay_ms",
            "old_connector_disabled",
        ],
    ).to_csv(outdir / f"triad_audit_rank{rank:03d}.csv", index=False)
    total = comm.allreduce(len(audit))
    sources = comm.allreduce(len(source_audit))
    if sources != total:
        raise RuntimeError("Incomplete triad source registration")
    if any(
        not z["same_IN_segment"] or z["weight_before"] != z["weight_after"]
        for z in source_audit
    ):
        raise RuntimeError("IN triad mismatch")
    if any(
        not z["same_RC_segment"]
        or not z["old_connector_disabled"]
        or z["exc_weight_before"] != z["exc_weight_after"]
        or z["inh_weight_before"] != z["inh_weight_after"]
        for z in audit
    ):
        raise RuntimeError("RC triad mismatch")
    for rc, inh, placeholder, gid in pending_targets:
        if (
            inh._connector.srcgid() != gid
            or not inh._connector.active()
            or inh._connector.weight[0] != placeholder.weight[0]
        ):
            raise RuntimeError("Missing or altered triad receiver")
    if total != len(a):
        raise RuntimeError("Incomplete triad placement")
    if rank == 0:
        (outdir / "triad_placement_summary.json").write_text(
            json.dumps(
                dict(
                    n_pairs=total,
                    threshold_mV=-10,
                    delay_ms=0.5,
                    RC_target_distance_um=30,
                    IN_site="Original selected presynaptic section and segment, resolved on true owning rank",
                    event_gid_base=100000000,
                ),
                indent=2,
            )
        )
    return retained
