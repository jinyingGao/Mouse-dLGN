"""Replay the joint search on archived simulations, excluding held-out data."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import wasserstein_distance

D = Path(__file__).resolve().parent
plan = json.loads((D / "search.json").read_text())
selected = json.loads((D.parent / "stage1_feedforward/selected_gains.json").read_text())
fixed = {"RGC_to_IN": 1.0, **selected}
if fixed != plan["fixed"]:
    raise ValueError("Archived responses require the original feedforward gains")
plan["fixed"] = fixed
for candidate in plan["initial"]:
    if any(candidate["gains"][k] != v for k, v in fixed.items()):
        raise ValueError("Initial candidate does not match feedforward gains")
    candidate["gains"].update(fixed)
keys = list(plan["bounds"])
bounds = np.array(list(plan["bounds"].values()))
rng = np.random.RandomState(plan["seed"])
candidates = plan["initial"].copy()
history = []
cache = {}


def signature(g):
    return tuple(round(float(g[k]), 10) for k in keys)


def advance_generation(n):
    if (n + 1) % 8 or n >= 23:
        return
    ranked = sorted(history[-8:], key=lambda x: x["training_loss"])
    elites = ranked[:2]
    gen = (n + 1) // 8 + 1
    children = []
    for j in range(8):
        if j < 2:
            g = dict(plan["fixed"])
            g.update({k: float(elites[j][k]) for k in keys})
        else:
            parents = rng.choice(len(ranked[:4]), 2, replace=True)
            a = np.log([ranked[parents[0]][k] for k in keys])
            b = np.log([ranked[parents[1]][k] for k in keys])
            v = np.where(rng.rand(len(keys)) < 0.5, a, b)
            mask = rng.rand(len(keys)) < 0.4
            if not mask.any():
                mask[rng.randint(len(keys))] = True
            v += mask * rng.normal(0, 0.25 if gen == 2 else 0.15, len(keys))
            g = dict(plan["fixed"])
            g.update(
                dict(zip(keys, np.clip(np.exp(v), bounds[:, 0], bounds[:, 1]).tolist()))
            )
        children.append(dict(id="g{}_member_{}".format(gen, j + 1), gains=g))
    candidates.extend(children)


def score(table, ref):
    loss = 0.0
    for k, scale in plan["scales"].items():
        for pop in ["RC", "IN"]:
            loss += (
                0.25
                * wasserstein_distance(
                    np.log1p(table.loc[table.population == pop, k]),
                    np.log1p(ref[k]),
                    v_weights=ref["count"],
                )
                / scale
            )
    return loss


def search(run, fixed_gains):
    history.clear()
    cache.clear()
    rng.seed(plan["seed"])
    plan["fixed"] = {"RGC_to_IN": 1.0, **fixed_gains}
    candidates[:] = plan["initial"].copy()
    for c in candidates:
        c["gains"].update(plan["fixed"])
    ref = pd.read_csv(D.parent / "reference.csv")
    for i, c in enumerate(candidates):
        g = c["gains"]
        sig = signature(g)
        if sig not in cache:
            cache[sig] = score(run(c["id"], g), ref)
        history.append(dict(candidate=c["id"], training_loss=cache[sig], **g))
        advance_generation(i)
    return min(history, key=lambda r: r["training_loss"])


if __name__ == "__main__":
    tables = dict(tuple(pd.read_csv(D / "rates.csv").groupby("candidate")))
    best = search(lambda name, g: tables[name], selected)
    calibration = json.loads((D.parent.parent / "calibration.json").read_text())
    if best["candidate"] != calibration["source_candidate"] or any(
        best[k] != v for k, v in calibration["gains"].items()
    ):
        raise ValueError("Selected gains differ")
    print(len(history), len(cache), best["candidate"], best["training_loss"])
    expected = (
        pd.read_csv(D / "candidate_scores.csv", float_precision="round_trip")
        .set_index("candidate")
        .sort_index()
    )
    observed = pd.DataFrame(history).set_index("candidate").sort_index()
    pd.testing.assert_frame_equal(
        observed, expected, check_dtype=False, check_exact=False, rtol=0, atol=1e-14
    )
