"""Compute model and Allen distributions from separate cohorts."""

import numpy as np
import pandas as pd
from .prepare import ANGLES, N


def ooi(on, off):
    return np.divide(
        on - off, on + off, out=np.full(len(on), np.nan), where=(on + off) > 1e-12
    )


def allen_index(rates, step, h):
    angles = np.deg2rad(np.arange(len(rates)) * step)
    den = rates.sum(0)
    return np.divide(
        abs((rates * np.exp(1j * h * angles)[:, None]).sum(0)),
        den,
        out=np.full(len(den), np.nan),
        where=den > 0,
    )


def calculate(m, a, out):
    on, off = [m[key].mean(0) / 0.25 for key in ("on", "off")]
    dark = (
        pd.DataFrame(dict(unit_id=a["dark_units"], counts=a["dark_counts"]))
        .groupby("unit_id")
        .counts.mean()
        / 0.25
    )
    dark.rename("dark_hz").to_csv(out / "allen_dark.csv")
    model = pd.DataFrame(
        dict(
            node_id=np.arange(N),
            on_hz=on,
            off_hz=off,
            OOI=np.where((on > 0) & (off > 0), ooi(on, off), np.nan),
        )
    )
    for key, tf, h in [("OSI", 4, 2), ("DSI", 8, 1)]:
        rates = m[f"dg{tf}"].mean(0)
        if h == 2:
            rates = (rates[:, :4] + rates[:, 4:]) / 2
        angles = ANGLES[: rates.shape[1]]
        for angle, column in zip(angles, rates.T):
            model[f"{key}_{angle}_Hz"] = column
        keep = rates.mean(1) >= 2 - 1e-12
        result = np.full(N, np.nan)
        result[keep] = abs(rates[keep] @ np.exp(1j * h * np.deg2rad(angles))) / rates[
            keep
        ].sum(1)
        model[key] = result
    model.to_csv(out / "model.csv", index=False)
    allen = {
        "OOI": ooi(*a["flash"]),
        "OSI": allen_index(a["sg"].mean(0), 30, 2),
        "DSI": allen_index(a["dg"], 45, 1),
    }
    for key, values in allen.items():
        pd.Series(values, name=key).to_csv(
            out / f"allen_{key}.csv", index_label="array_row"
        )
    return model, allen, dark.values
