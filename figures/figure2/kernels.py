"""Rebuild spatial and temporal kernels for the representative center cells."""

import numpy as np
import pandas as pd
from .analyze import DATA


def build():
    from dlgn.retina import createOneUnitOfTwoSubunitFilter
    from bmtk.simulator.filternet.filters import GaussianSpatialFilter

    result = {}
    for _, r in pd.read_csv(DATA / "center_cells.csv").iterrows():
        name = r["type"]
        transient = "_T_" in name
        pair = name.startswith("ON-OFF") or name.endswith("_DS")
        parts = ["dom", "non_dom"] if pair else ["dom"]
        spatial = None
        for k, part in enumerate(parts):
            params = [
                [r[f"{field}_{part}_{i}"] for i in range(2)]
                for field in ["weight", "kpeaks", "delay"]
            ]
            temporal, _ = createOneUnitOfTwoSubunitFilter(
                *params, ([45, 75] if transient else [75, 135])[k]
            )
            result[name + "_" + part] = np.vstack(
                [temporal.t_support, temporal.kernel_data]
            )
            angle = np.deg2rad(r.spatial_rotation)
            xy = (
                r.x + k * r.sf_sep * np.cos(angle),
                r.y + k * r.sf_sep * np.sin(angle),
            )
            sigma = r.sigma * (r.sub_ratio if k else 1)
            filt = GaussianSpatialFilter(
                sigma=(sigma, sigma * r.ratio),
                origin=(0.0, 0.0),
                translate=xy,
                rotation=r.spatial_rotation,
            )
            kernel = filt.get_kernel(
                range(31),
                range(15, 46),
                threshold=-1,
                amplitude=r.amplitude_non if k else r.amplitude,
            )
            spatial = kernel if k == 0 else spatial + kernel
        result[name + "_spatial"] = spatial.full()
    return result
