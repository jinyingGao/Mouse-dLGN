"""Place the 34 selected contacts of the single-process calibration circuit."""

import pandas as pd
from neuron import h


def place(folder, byid, contact_index, weights, out):
    replacements = []
    pair_audit = []
    paired = pd.read_csv(folder / "explicit_triads.csv")
    altered = set()
    for _, row in paired.iterrows():
        ini, rc, rgc = int(row.IN_id), int(row.RC_id), int(row.RGC_id)
        icell = byid[ini]
        rcell = byid[rc]
        isec = next(
            s for s in icell.hobj.all if s.name().split("].", 1)[1] == row.IN_section
        )
        ix = float(row.IN_x)
        ri, _ = rcell.morphology.find_sections(["basal", "apical"], [0, 50], cache=True)
        rindex = min(ri, key=lambda i: abs(rcell.morphology.seg_props.dist[i] - 30.0))
        rsec = rcell._secs[int(rindex)]
        rx = float(rcell.morphology.seg_props.x[rindex])
        ie = contact_index[(ini, rgc, "RGC")][0]
        re = contact_index[(rc, rgc, "RGC")][0]
        inh = contact_index[(rc, ini, "dendrite")][0]
        key = (ini, rgc)
        if key not in altered:
            ie._syn.loc(ix, sec=isec)
            altered.add(key)
        re._syn.loc(rx, sec=rsec)
        inh._syn.loc(rx, sec=rsec)
        old = inh._connector
        weight = float(old.weight[0])
        old.active(False)
        new = h.NetCon(isec(ix)._ref_v, inh._syn, sec=isec)
        new.threshold = -10.0
        new.delay = 0.5
        new.weight[0] = weight
        inh._connector = new
        rcell.netcons.append(new)
        replacements.append((old, new))
        assert ie._syn.get_segment() == new.preseg()
        assert re._syn.get_segment() == inh._syn.get_segment()
        pair_audit.append(
            dict(
                IN_id=ini,
                RC_id=rc,
                RGC_id=rgc,
                IN_site=str(new.preseg()),
                RC_site=str(inh._syn.get_segment()),
                same_IN_segment=True,
                same_RC_segment=True,
                weight_preserved=True,
            )
        )
    for cell, cs, w, rec in weights:
        for c in cs:
            if c.is_virtual:
                continue
            if c._connector.srcgid() >= 0:
                c._connector.delay = 1.0
            else:
                c._connector.threshold = -10.0
                c._connector.delay = 0.5
    pd.DataFrame(pair_audit).to_csv(out / "instantiated_triad_audit.csv", index=False)
    return replacements
