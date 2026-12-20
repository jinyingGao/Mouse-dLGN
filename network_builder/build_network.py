from pathlib import Path

BASE = Path(__file__).resolve().parent


import sys

import json
import numpy as np
import pandas as pd
import argparse
import random
from .node_funcs import (
    get_filter_spatial_size,
    get_filter_temporal_params,
    make_mosaic,
    get_CF_num,
    generate_points_in_rectangular_prism,
)
from .edge_funcs import compute_pair_type_parameters, connect_cells, select_rgc_sources
from bmtk.builder import NetworkBuilder


def add_nodes_rgc(X_len, Y_len):
    rgc_models = json.load(open(str(BASE / "node_props/rgc_model.json"), "r"))
    rgc = NetworkBuilder("rgc")
    num = 0
    for model, params in rgc_models.items():
        polarity = model.split("_")[0]
        sf = model.split("_")[1]
        tf = model.split("_")[2]
        prefer = model.split("_")[3]
        if sf == "Small":
            CF = 1.5
        else:
            CF = 2.0
        if "N" not in params:
            a = params["size"][0] * 2 / 31
            if len(params["sf_sep"]) == 1:
                sep = 0
            else:
                sep = a * params["sf_sep"][1]
            total_N = int(get_CF_num(CF, X_len, Y_len, a, params["ratio"][0], sep))
        else:
            total_N = params["N"]

        print(f"{polarity}_{sf}_{tf}_{prefer}:", total_N)

        num += total_N
        positions = make_mosaic(X_len, Y_len, total_N)
        x = positions[:, 0]
        y = positions[:, 1]

        ratio = np.random.normal(params["ratio"][0], params["ratio"][1], total_N)
        minor_sigma = get_filter_spatial_size(sf, total_N)

        if len(params["axis_ratio"]) == 1:
            sub_ratio = np.ones(total_N)
        else:
            sub_ratio = np.random.uniform(
                params["axis_ratio"][0], params["axis_ratio"][1], total_N
            )
        if polarity == "ON-OFF":
            amplitude = [random.choice([-2, 2]) for _ in range(total_N)]
            amplitude_non = [amp * (-1) for amp in amplitude]
        else:
            amplitude = [2 * params["amplitude"]] * total_N
            amplitude_non = [2 * params["amplitude_non"]] * total_N

        angle = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

        rotation = random.choices(angle, k=total_N)

        tuning_angle = rotation

        filter_params = get_filter_temporal_params(total_N, model)

        if len(params["sf_sep"]) == 1:
            sf_sep = np.zeros(total_N)
        else:
            sf_sep = np.random.triangular(2.5, 3.0, 3.5, total_N)

        rgc.add_nodes(
            N=total_N,
            pop_name=model,
            model_type="virtual",
            ei="e",
            location="rgc",
            x=x,
            y=y,
            sigma=minor_sigma,
            kpeaks_dom_0=filter_params[:, 0],
            kpeaks_dom_1=filter_params[:, 1],
            weight_dom_0=filter_params[:, 2],
            weight_dom_1=filter_params[:, 3],
            delay_dom_0=filter_params[:, 4],
            delay_dom_1=filter_params[:, 5],
            kpeaks_non_dom_0=filter_params[:, 6],
            kpeaks_non_dom_1=filter_params[:, 7],
            weight_non_dom_0=filter_params[:, 8],
            weight_non_dom_1=filter_params[:, 9],
            delay_non_dom_0=filter_params[:, 10],
            delay_non_dom_1=filter_params[:, 11],
            spont_fr=5,
            tuning_angle=tuning_angle,
            amplitude=amplitude,
            amplitude_non=amplitude_non,
            spatial_rotation=rotation,
            ratio=ratio,
            sf_sep=sf_sep,
            sub_ratio=sub_ratio,
        )
    print(f"rgc_num:{num}")
    return rgc


def add_nodes_lgn(
    fraction=1.0,
    node_props=str(BASE / "node_props/lgn_models.json"),
    length=[-125, 125],
    width=[-87.5, 87.5],
):
    lgn_models = json.load(open(node_props, "r"))
    net = NetworkBuilder("lgn")
    depth_range = np.array(lgn_models["depth_range"], dtype=float)
    length_range = np.array(length, dtype=float)
    width_range = np.array(width, dtype=float)
    cell_num = 0
    for cell_type, cell_dict in lgn_models["cell_type"].items():
        print(cell_type)
        ei = cell_dict["ei"]

        for model in cell_dict["models"]:
            if fraction != 1.0:
                model["N"] = int(np.ceil(fraction * model["N"]))
            N = model["N"]
            cell_num += N
            center_std = (
                (length_range[1] - (length_range[0])) / 3,
                500 / 3,
                (width_range[1] - width_range[0]) / 3,
            )
            positions = generate_points_in_rectangular_prism(
                N, depth_range, length_range, width_range, center_std
            )
            node_props = {
                "N": N,
                "node_type_id": model["node_type_id"],
                "model_type": model["model_type"],
                "model_template": model["model_template"],
                "dynamics_params": model["dynamics_params"],
                "ei": ei,
                "pop_name": cell_type,
                "population": "lgn",
                "x": positions[:, 0],
                "y": positions[:, 1],
                "z": positions[:, 2],
                "tuning_angle": np.linspace(0.0, 360.0, N, endpoint=False),
                "rotation_angle_xaxis": np.zeros(N),
                "rotation_angle_yaxis": 2 * np.pi * np.random.random(N),
                "rotation_angle_zaxis": np.zeros(N),
                "model_processing": model["model_processing"],
                "morphology": model["morphology"],
            }
            net.add_nodes(**node_props)
    print("cell_num", cell_num)
    return net


def add_rgc_lgn_edges(lgn_net, rgc_net, x_len=240.0, y_len=120.0):
    conn_weight_df = pd.read_csv(
        str(BASE / "conn_props/edge_type.csv"), float_precision="round_trip"
    )
    conn_weight_df = conn_weight_df[(conn_weight_df["source_label"] == "RGC")]
    rgc_mean = (x_len / 2.0, y_len / 2.0)
    rgc_models = json.load(open(str(BASE / "node_props/rgc_model.json"), "r"))

    for _, row in conn_weight_df.iterrows():
        src_type = row["source_label"]
        trg_type = row["target_label"]
        target_node_type = row["target_model_id"]
        edge_params = {
            "source": rgc_net.nodes(),
            "target": lgn_net.nodes(node_type_id=target_node_type),
            "iterator": "all_to_one",
            "connection_rule": select_rgc_sources,
            "connection_params": {"rgc_mean": rgc_mean, "rgc_models": rgc_models},
            "dynamics_params": row["params_file"],
            "syn_weight": row["weight_max"],
            "delay": row["delay"],
            "weight_function": row["weight_func"],
            "weight_sigma": row["weight_sigma"],
            "target_sections": row["target_sections"],
            "target_distance": row["target_distance"],
            "model_template": row["model_template"],
        }
        rgc_net.add_edges(**edge_params)
    return rgc_net


def add_edges_lgn(net):
    conn_weight_df = pd.read_csv(
        str(BASE / "conn_props/edge_type.csv"), float_precision="round_trip"
    )
    conn_weight_df = conn_weight_df[~(conn_weight_df["source_label"] == "RGC")]
    for _, row in conn_weight_df.iterrows():
        node_type_id = row["target_model_id"]
        src_type = row["source_label"]
        trg_type = row["target_label"]
        source_sections = row["source_sections"]
        src_trg_params = compute_pair_type_parameters(
            src_type, trg_type, source_sections
        )
        weight_fnc = row["weight_func"]
        weight_sigma = row["weight_sigma"]

        if src_trg_params["A_new"] > 0.0:
            net.add_edges(
                source={"pop_name": src_type},
                target={"node_type_id": node_type_id},
                iterator="all_to_one",
                connection_rule=connect_cells,
                connection_params={"params": src_trg_params},
                dynamics_params=row["params_file"],
                syn_weight=row["weight_max"],
                delay=row["delay"],
                weight_function=weight_fnc,
                weight_sigma=weight_sigma,
                target_distance=row["target_distance"],
                source_distance=row["source_distance"],
                target_sections=row["target_sections"],
                source_sections=row["source_sections"],
                model_template=row["model_template"],
            )
    return net


def build(output, seed):
    """Generate a new realization. Reassign contacts after every build."""
    import subprocess
    import tempfile

    np.random.seed(seed)
    random.seed(seed)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as tmp:
        rgc = add_nodes_rgc(X_len=240.0, Y_len=120.0)
        lgn = add_nodes_lgn(fraction=1.0, length=[-500.0, 500.0], width=[-350.0, 350.0])
        lgn = add_edges_lgn(lgn)
        lgn.build()
        lgn.save(tmp)
        rgc = add_rgc_lgn_edges(lgn, rgc, x_len=240.0, y_len=120.0)
        rgc.build()
        rgc.save(tmp)
        subprocess.run(
            [sys.executable, "-m", "network_builder.freeze", tmp, str(output)],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "network_builder.triads",
            str(output),
            "--seed",
            str(seed),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    build(args.output, args.seed)
