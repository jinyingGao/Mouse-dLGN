from pathlib import Path

BASE = Path(__file__).resolve().parent
import json
import numpy as np

import scipy.stats as stats
import random
import matplotlib.pyplot as plt

cc_prob_dict = json.load(open(str(BASE / "conn_props/lgn_conn_props.json"), "r"))
rgc_params = json.load(open(str(BASE / "node_props/rgc_params.json"), "r"))


def compute_pair_type_parameters(source_type, target_type, source_section):
    """Takes in two strings for the source and target type. It determined the connectivity parameters needed based on
    distance dependence and orientation tuning dependence and returns a dictionary of these parameters. A description
    of the calculation and resulting formulas used herein can be found in the accompanying documentation. Note that the
    source and target can be the same as this function works on cell TYPES and not individual nodes. The first step of
    this function is getting the parameters that determine the connectivity probabilities reported in the literature.
    From there the calculation proceed based on adapting these values to our model implementation.

    :param source_type: string of the cell type that will be the source (pre-synaptic)
    :param target_type: string of the cell type that will be the targer (post-synaptic)
    :return: dictionary with the values to be used for distance dependent connectivity
             and orientation tuning dependent connectivity (when applicable, else nans populate the dictionary).
    """
    src_tmp = source_type[0:2]
    trg_tmp = target_type[0:2]
    if source_section == "['axonal']":
        cc_props = cc_prob_dict[src_tmp + "Axon-" + trg_tmp]
    else:
        cc_props = cc_prob_dict[src_tmp + "Dend-" + trg_tmp]

    A_literature = cc_props["A_literature"]

    R0 = cc_props["R0"]

    sigma = cc_props["sigma"]

    A_new = A_literature / ((sigma / R0) ** 2 * (1 - np.exp(-((R0 / sigma) ** 2))))

    if A_new > 1.0:
        A_new = 1.0

    B1 = np.NaN
    G = np.NaN

    return {
        "A_new": A_new,
        "sigma": sigma,
        "gradient": G,
        "intercept": B1,
        "nsyn_range": cc_props["nsyn_range"],
    }


def connect_cells(sources, target, params):
    """This function determined which nodes are connected based on the parameters in the dictionary params. The
    function iterates through every cell pair when called and hence no for loop is seen iterating pairwise
    although this is still happening.

    By iterating though every cell pair, a decision is made whether or not two cells are connected and this
    information is returned by the function. This function calculates these probabilities based on the distance between
    two nodes and (if applicable) the orientation tuning angle difference.

    :param sid: the id of the source node
    :param source: the attributes of the source node
    :param tid: the id of the target node
    :param target: the attributes of the target node
    :param params: parameters dictionary for probability of connection (see function: compute_pair_type_parameters)
    :return: if two cells are deemed to be connected, the return function automatically returns the source id
             and the target id for that connection. The code further returns the number of synapses between
             those two neurons
    """

    sources_x = np.array([s["x"] for s in sources])
    sources_y = np.array([s["y"] for s in sources])
    sources_z = np.array([s["z"] for s in sources])
    sources_tuning_angle = [s["tuning_angle"] for s in sources]

    tid = target["node_type_id"]

    A_new = params["A_new"]
    sigma = params["sigma"]
    nsyn_range = params["nsyn_range"]

    intersomatic_distance = np.sqrt(
        (sources_x - target["x"]) ** 2
        + (sources_y - target["y"]) ** 2
        + (sources_z - target["z"]) ** 2
    )

    p_connect = A_new * np.exp(-((intersomatic_distance / sigma) ** 2))

    if 0.0 in intersomatic_distance:
        p_connect[np.where(intersomatic_distance == 0.0)[0][0]] = 0.007

    p_connected = np.random.binomial(1, p_connect)

    print(
        f'TypeID {tid} TargetID {target["node_id"]} connected {p_connected.sum()} cells'
    )
    random_choice = np.random.rand(*p_connected.shape)
    p_connected[(p_connected == 1) & (random_choice < 0.4)] = np.random.randint(
        nsyn_range[0],
        nsyn_range[1],
        len(p_connected[(p_connected == 1) & (random_choice < 0.4)]),
    )
    p_connected[(p_connected == 1) & (random_choice >= 0.4)] = 1
    print(f'targetID {target["node_id"]} has {p_connected.sum()} synapses')
    nsyns_ret = [Nsyn if Nsyn != 0 else None for Nsyn in p_connected]
    return nsyns_ret


def get_selection_probability(src_type, rgc_models_subtypes_dictionary):
    current_model_subtypes = rgc_models_subtypes_dictionary[src_type[0:4]]["sub_types"]
    current_model_probabilities = rgc_models_subtypes_dictionary[src_type[0:4]][
        "probabilities"
    ]
    rgc_model_idx = [
        i for i, model in enumerate(current_model_subtypes) if src_type == model
    ][0]
    return current_model_probabilities[rgc_model_idx]


def convert_x_to_lindegs(xcoords):
    return np.tan(0.128 * np.array(xcoords) * np.pi / 180.0) * 180.0 / np.pi


def convert_z_to_lindegs(zcoords):
    return np.tan(0.13 * np.array(zcoords) * np.pi / 180.0) * 180.0 / np.pi


def is_point_in_ellipse(x_coords, y_coords, center_x, center_y, a, b, theta):
    """Check if points are inside a rotated ellipse.

    :param x_coords: x-coordinates of points
    :param y_coords: y-coordinates of points
    :param center_x: x-coordinate of the ellipse center
    :param center_y: y-coordinate of the ellipse center
    :param a: semi-major axis length
    :param b: semi-minor axis length
    :param theta: rotation angle in radians
    :return: Boolean array indicating which points are inside the ellipse
    """

    x_prime = x_coords - center_x
    y_prime = y_coords - center_y

    theta_rad = np.radians(theta)
    cos_theta = np.cos(theta_rad)
    sin_theta = np.sin(theta_rad)

    x_rotated = cos_theta * x_prime + sin_theta * y_prime + center_x
    y_rotated = -sin_theta * x_prime + cos_theta * y_prime + center_y

    return ((x_rotated - center_x) ** 2) / (a**2) + ((y_rotated - center_y) ** 2) / (
        b**2
    ) <= 1


def plot_rotated_ellipse(x_coords, y_coords, center_x, center_y, a, b, theta):
    t = np.linspace(0, 2 * np.pi, 100)

    x_ellipse = a * np.cos(t)
    y_ellipse = b * np.sin(t)

    theta_rad = np.radians(theta)
    cos_theta = np.cos(theta_rad)
    sin_theta = np.sin(theta_rad)

    x_rotated = cos_theta * x_ellipse - sin_theta * y_ellipse + center_x
    y_rotated = sin_theta * x_ellipse + cos_theta * y_ellipse + center_y

    radius = max(a, b) + 3

    plt.plot(x_rotated, y_rotated, label="Rotated Ellipse")
    plt.scatter(x_coords, y_coords, color="red", label="Point (x, y)")

    plt.scatter(center_x, center_y, color="blue", label="Center")
    plt.xlim(center_x - radius, center_x + radius)
    plt.ylim(center_y - radius, center_y + radius)

    plt.gca().set_aspect("equal", adjustable="box")
    plt.title("Rotated Ellipse and Point")
    plt.legend()
    plt.grid()


def selected_cell(
    cell_type_dict, target_x, target_y, ellipse_a0, ellipse_b0, target_theta
):
    """Select cells within a specified ellipse."""
    src_cells_selected = {
        src_type: [
            src_id
            for src_id, src_dict in src_dicts
            if is_point_in_ellipse(
                src_dict["x"],
                src_dict["y"],
                target_x,
                target_y,
                ellipse_a0,
                ellipse_b0,
                target_theta,
            )
        ]
        for src_type, src_dicts in cell_type_dict.items()
    }
    return src_cells_selected


def find_top_indices(arr, num):
    """Find indices of the top 'num' elements in 'arr'."""
    return np.argsort(arr)[:num].tolist()


def get_ellipse_ab(radius_min, radius_mean, radius_max, ratio_min, ratio_max):
    radius_mu = radius_mean
    radius_sigma = (radius_max - radius_min) / (2 * stats.norm.ppf(0.875))
    radius = np.random.normal(radius_mu, radius_sigma, 1)

    ratio_mu = (ratio_max + ratio_min) / 2
    ratio_sigma = (ratio_max - ratio_min) / (2 * stats.norm.ppf(0.875))
    ratio = np.random.normal(ratio_mu, ratio_sigma, 1)

    ellipse_a = (2 * radius) / (1 + ratio)
    ellipse_b = ratio * ellipse_a
    return ellipse_a, ellipse_b


def calculate_connection_probabilities(distances):
    """根据距离计算连接概率（距离越近，概率越大）"""
    distances += 1e-10
    probabilities = 1 / distances
    probabilities /= np.sum(probabilities)
    return probabilities


def select_connections(probabilities, num_connections):
    """根据连接概率选择连接的点"""
    chosen_indices = np.random.choice(
        len(probabilities), size=num_connections, p=probabilities, replace=False
    )
    return chosen_indices


def select_rgc_sources(sources, target, rgc_mean, rgc_models):
    """Select RGC sources based on target parameters and random factors."""
    target_id = target.node_id
    target_x = rgc_mean[0] + convert_x_to_lindegs(target["x"])
    target_y = rgc_mean[1] + convert_z_to_lindegs(target["z"])
    target_theta = target["tuning_angle"]

    parametersDictionary = rgc_params
    pop_name = next(key for key in parametersDictionary if key in target["pop_name"])
    if pop_name == "interneuron":
        print(pop_name)
    params = parametersDictionary[pop_name]

    ellipse_a, ellipse_b = get_ellipse_ab(
        params["radius_min"],
        params["radius_mean"],
        params["radius_max"],
        params["ratio_min"],
        params["ratio_max"],
    )

    cell_type_dict = {
        rgc_model: [(s.node_id, s) for s in sources if s["pop_name"] == rgc_model]
        for rgc_model in rgc_models
    }

    src_cells_selected = selected_cell(
        cell_type_dict, target_x, target_y, ellipse_a, ellipse_b, target_theta
    )
    center_cells_selected = selected_cell(
        cell_type_dict,
        target_x,
        target_y,
        convert_x_to_lindegs(10),
        convert_z_to_lindegs(10),
        target_theta,
    )

    differences = {
        key: [
            item
            for item in src_cells_selected[key]
            if item not in center_cells_selected.get(key, [])
        ]
        for key in src_cells_selected
    }
    rand = np.random.random()
    if rand > params["probability"]:
        mode = "combination"
    else:
        mode = "relay"

    cell_keys = [key for key, value in center_cells_selected.items() if value]
    relay_max_num = params["relay_max_num"]
    combination_max_num = params["combination_max_num"]
    cell_ids = []
    if mode == "relay":
        if not cell_keys:
            print("relay cell_keys is empty!")
            return np.array([None for _ in sources])
        key = random.choice(cell_keys)
        cell_ids = center_cells_selected[key]
        if len(src_cells_selected[key]) > relay_max_num:
            random_value = random.randint(0, (relay_max_num - 1))
            src_ids = random.sample(differences[key], random_value)
        else:
            src_ids = differences[key]
        cell_ids.extend(src_ids)
        nsyns_ret = np.array(
            [
                random.randint(params["N_syn"][0], params["N_syn"][1])
                if id in cell_ids
                else None
                for id in [s.node_id for s in sources]
            ]
        )

    else:
        if not cell_keys:
            print("combination cell_keys is empty!")

        else:
            subtype = {}
            subtype["ON"] = [cell for cell in cell_keys if "ON_" in cell]
            subtype["OFF"] = [cell for cell in cell_keys if cell.startswith("OFF_")]
            subtype["ON-OFF"] = [cell for cell in cell_keys if "ON-OFF" in cell]
            subtype["Large"] = [cell for cell in cell_keys if "Large" in cell]
            subtype["Medium"] = [cell for cell in cell_keys if "Medium" in cell]
            subtype["Small"] = [cell for cell in cell_keys if "Small" in cell]
            subtype["T"] = [cell for cell in cell_keys if "T_" in cell]
            subtype["S"] = [cell for cell in cell_keys if "S_" in cell]
            subtype["Uniform"] = [cell for cell in cell_keys if "Uniform" in cell]
            subtype["OS"] = [cell for cell in cell_keys if "OS" in cell]
            subtype["DS"] = [cell for cell in cell_keys if "DS" in cell]
            subkey = random.choice([key for key, value in subtype.items() if value])

            for key in subtype[subkey]:
                cell_ids.extend(center_cells_selected[key])

        if (len(cell_ids) + 1) >= combination_max_num[1]:
            random_value = random.randint(
                len(cell_ids) + 1, combination_max_num[2]
            ) - len(cell_ids)
        else:
            random_value = int(
                np.random.triangular(
                    len(cell_ids) + 1, combination_max_num[1], combination_max_num[2]
                )
            ) - len(cell_ids)

        ls = [item for sublist in differences.values() for item in sublist]
        sub_x = np.array([[s["x"], s["y"]] for s in sources if s.node_id in ls])
        sub_tuning = [s["tuning_angle"] for s in sources if s.node_id in ls]
        if sub_x.size == 0:
            print("ls is empty!")
            nsyns_ret = np.array(
                [
                    random.randint(params["N_syn"][0], params["N_syn"][1])
                    if id in cell_ids
                    else None
                    for id in [s.node_id for s in sources]
                ]
            )

        else:
            dis = np.linalg.norm(sub_x - np.array([target_x, target_y]), axis=1)
            index = find_top_indices(dis, min(random_value, len(dis)))
            src_ids = [ls[ix] for ix in index]

            cell_ids.extend(src_ids)
            nsyns_ret = np.array(
                [
                    random.randint(params["N_syn"][0], params["N_syn"][1])
                    if id in cell_ids
                    else None
                    for id in [s.node_id for s in sources]
                ]
            )
            random_choice = np.random.rand(len(sources))

            mask = (nsyns_ret != None) & (random_choice >= 0.3)
            source_ids = [s.node_id for s in sources]
            in_src_ids = np.array([sid in src_ids for sid in source_ids])
            final_mask = mask & in_src_ids
            nsyns_ret[final_mask] = 1

    print(f"targetID {target_id} connected {len(cell_ids)} cells")
    nsyns = sum(x for x in nsyns_ret if x is not None)
    print(f"targetID {target_id} has {nsyns} synapses")
    return nsyns_ret
