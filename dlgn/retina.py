# Adapted from BMTK 1.1.2. Copyright 2017 Allen Institute. See third_party/BMTK-LICENSE.txt.
import numpy as np
from sympy.abc import x as symbolic_x
from sympy.abc import y as symbolic_y

from bmtk.simulator.filternet.filters import (
    TemporalFilterCosineBump,
    GaussianSpatialFilter,
    SpatioTemporalFilter,
)
from bmtk.simulator.filternet.cell_models import TwoSubfieldLinearCell, OnUnit, OffUnit
from bmtk.simulator.filternet.transfer_functions import (
    ScalarTransferFunction,
    MultiTransferFunction,
)
from bmtk.simulator.filternet.utils import get_tcross_from_temporal_kernel
from bmtk.simulator.filternet.pyfunction_cache import py_modules


def create_two_sub_cell(
    dom_lf,
    non_dom_lf,
    dom_spont,
    non_dom_spont,
    onoff_axis_angle,
    subfield_separation,
    dom_location,
):
    dsp = str(dom_spont)
    ndsp = str(non_dom_spont)
    total_dsp = str(dom_spont + non_dom_spont)
    two_sub_transfer_fn = MultiTransferFunction(
        (symbolic_x, symbolic_y),
        "Heaviside(x + y + " + total_dsp + ") * (x + y + " + total_dsp + ")",
    )

    two_sub_cell = TwoSubfieldLinearCell(
        dom_lf,
        non_dom_lf,
        subfield_separation=subfield_separation,
        onoff_axis_angle=onoff_axis_angle,
        dominant_subfield_location=dom_location,
        transfer_function=two_sub_transfer_fn,
    )
    return two_sub_cell


def createOneUnitOfTwoSubunitFilter(weights, kpeaks, delays, ttp_exp):
    delays = np.array(delays)
    filt = TemporalFilterCosineBump(weights, kpeaks, delays)
    tcross_ind = get_tcross_from_temporal_kernel(filt.get_kernel(threshold=-1.0).kernel)
    filt_sum = filt.get_kernel(threshold=-1.0).kernel[:tcross_ind].sum()

    del_offset = ttp_exp - tcross_ind
    if del_offset >= 0:
        delays_updated = delays + del_offset
        filt_new = TemporalFilterCosineBump(weights, kpeaks, delays_updated)
    else:
        raise Exception("del_offset < 0")

    return filt_new, filt_sum


def get_tf_params(node, dynamics_params, non_dom_props=False):
    if not non_dom_props:
        weights = (
            node.weights if node.weights is not None else dynamics_params["opt_wts"]
        )
        kpeaks = (
            node.kpeaks if node.kpeaks is not None else dynamics_params["opt_kpeaks"]
        )
        delays = (
            node.delays if node.delays is not None else dynamics_params["opt_delays"]
        )
    else:
        dp = dynamics_params or {}
        weights = (
            node.weights_non_dom
            if node.weights_non_dom is not None
            else dp.get("opt_wts", None)
        )
        kpeaks = (
            node.kpeaks_non_dom
            if node.kpeaks_non_dom is not None
            else dp.get("opt_kpeaks", None)
        )
        delays = (
            node.delays_non_dom
            if node.delays_non_dom is not None
            else dp.get("opt_delays", None)
        )

    if node.predefined_jitter:
        jitter_fnc = lambda a: np.array(
            [np.random.uniform(x * node.jitter[0], x * node.jitter[1]) for x in a]
        )
        weights = jitter_fnc(weights) if weights is not None else weights
        kpeaks = jitter_fnc(kpeaks) if kpeaks is not None else kpeaks
        delays = jitter_fnc(delays) if delays is not None else delays

    return weights, kpeaks, delays


def resigma(sigma, ratio):
    sigma = (sigma, sigma * ratio)
    return sigma


def default_cell_loader(node, template_name, dynamics_params):
    """

    :param node:
    :param template_name:
    :param dynamics_params:
    :return:
    """
    origin = (0.0, 0.0)
    translate = (node["x"], node["y"])

    if "spatial_rotation" in node:
        rotation = node["spatial_rotation"]
    else:
        rotation = 0.0
    sub_ratio = node["sub_ratio"]

    if template_name:
        model_name = template_name[1]
    else:
        model_name = node["pop_name"]
    type_split = model_name.split("_")
    polarity = type_split[0]
    sf = type_split[1]
    tf = type_split[2]
    tuning = type_split[3]
    sigma = node["sigma"]
    ratio = node["ratio"]
    sigma = resigma(sigma, ratio)
    sigma_non = resigma(node["sigma"] * sub_ratio, ratio)
    spont = node["spont_fr"]
    if polarity == "ON-OFF" or tuning == "DS":
        t_weights, t_kpeaks, t_delays = get_tf_params(node, dynamics_params)
        t_weights_nd, t_kpeaks_nd, t_delays_nd = get_tf_params(
            node, node.non_dom_params, non_dom_props=True
        )
        if tf == "T":
            ttp_ON = 65.0
            ttp_OFF = 95.0
        else:
            ttp_ON = 85.0
            ttp_OFF = 145.0
        ON_filt_new, ON_sum = createOneUnitOfTwoSubunitFilter(
            t_weights, t_kpeaks, t_delays, ttp_ON
        )
        OFF_filt_new, OFF_sum = createOneUnitOfTwoSubunitFilter(
            t_weights_nd, t_kpeaks_nd, t_delays_nd, ttp_OFF
        )
        sf_sep = node["sf_sep"]
        tuning_angle = np.deg2rad(rotation)
        x = translate[0] + sf_sep * np.cos(tuning_angle)
        y = translate[1] + sf_sep * np.sin(tuning_angle)
        spatial_filter = GaussianSpatialFilter(
            sigma=sigma, origin=origin, translate=translate, rotation=rotation
        )
        spatial_filter_non = GaussianSpatialFilter(
            sigma=sigma_non, origin=origin, translate=(x, y), rotation=rotation
        )
        linear_filter = SpatioTemporalFilter(
            spatial_filter, ON_filt_new, amplitude=node["amplitude"]
        )
        linear_filter_non = SpatioTemporalFilter(
            spatial_filter_non, OFF_filt_new, amplitude=node["amplitude_non"]
        )
        cell = create_two_sub_cell(
            linear_filter,
            linear_filter_non,
            0.5 * spont,
            0.5 * spont,
            rotation,
            sf_sep,
            translate,
        )
    else:
        t_weights, t_kpeaks, t_delays = get_tf_params(node, dynamics_params)
        if tf == "T":
            ttp = 65.0
        else:
            ttp = 85.0
        temporal_filter, temporal_sum = createOneUnitOfTwoSubunitFilter(
            t_weights, t_kpeaks, t_delays, ttp
        )
        transfer_function = ScalarTransferFunction(
            "Heaviside(s+{})*(s+{})".format(spont, spont)
        )
        spatial_filter = GaussianSpatialFilter(
            sigma=sigma, origin=origin, translate=translate, rotation=rotation
        )
        linear_filter = SpatioTemporalFilter(
            spatial_filter, temporal_filter, amplitude=node["amplitude"]
        )
        if polarity == "ON":
            cell = OnUnit(linear_filter, transfer_function)
        elif polarity == "OFF":
            cell = OffUnit(linear_filter, transfer_function)

    return cell


def install():
    from bmtk.simulator.filternet.lgnmodel.movie import GratingMovie

    if not getattr(GratingMovie, "_dlgn_up", False):
        original = GratingMovie.__init__

        def init(self, row_size, col_size, frame_rate=1000.0, y_dir="up"):
            original(self, row_size, col_size, frame_rate, y_dir)

        GratingMovie.__init__ = init
        GratingMovie._dlgn_up = True
    for name in ("default", "preset_params"):
        py_modules.add_cell_processor(name, default_cell_loader, overwrite=True)
