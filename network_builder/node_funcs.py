from pathlib import Path

BASE = Path(__file__).resolve().parent
import numpy as np
import os
import json
from scipy.stats import gaussian_kde
from math import sqrt, pi
from scipy.integrate import quad


def y_half_range_at_x(x, xc, yc, a, b):
    """返回椭圆在 x 处的上、下 y 值 (y_plus, y_minus)；若 x 超出椭圆水平投影则返回 (None,None)."""
    dx = x - xc
    if abs(dx) > a:
        return (None, None)
    val = 1.0 - (dx * dx) / (a * a)

    if val < 0 and val > -1e-14:
        val = 0.0
    if val < 0:
        return (None, None)
    dy = b * sqrt(val)
    return (yc + dy, yc - dy)


def overlap_length_at_x(x, e1, e2):
    """
    e1,e2 are tuples (xc,yc,a,b).
    返回在 x 处的竖直重叠长度（>=0）。
    """
    y1p, y1m = y_half_range_at_x(x, *e1)
    y2p, y2m = y_half_range_at_x(x, *e2)
    if y1p is None or y2p is None:
        return 0.0
    top = min(y1p, y2p)
    bot = max(y1m, y2m)
    return max(0.0, top - bot)


def intersection_area_axis_aligned(e1, e2, tol=1e-8):
    """
    计算两个轴平行椭圆的交集面积（数值积分）。
    e1,e2: (xc, yc, a, b) with a,b > 0
    """

    x_min = min(e1[0] - e1[2], e2[0] - e2[2])
    x_max = max(e1[0] + e1[2], e2[0] + e2[2])

    integrand = lambda x: overlap_length_at_x(x, e1, e2)
    area, err = quad(integrand, x_min, x_max, epsabs=tol, epsrel=tol, limit=200)
    return area


def union_area_axis_aligned(e1, e2, tol=1e-8):
    a1 = pi * e1[2] * e1[3]
    a2 = pi * e2[2] * e2[3]
    inter = intersection_area_axis_aligned(e1, e2, tol=tol)
    union = a1 + a2 - inter
    return union


def generate_random_positions(N, depth_range, length_range, width_range):
    x = (length_range[1] - length_range[0]) * np.random.random([N]) + length_range[0]
    z = (width_range[1] - width_range[0]) * np.random.random([N]) + width_range[0]

    layer_start = depth_range[0]
    layer_end = depth_range[1]

    y = (layer_end - layer_start) * np.random.random([N]) + layer_start

    positions = np.column_stack((x, y, z))

    return positions


def generate_points_in_rectangular_prism(
    N, depth_range, length_range, width_range, center_std
):
    """
    在矩形立方体中生成随机点，靠近中心的点密度更高。

    参数:
        N (int): 点的数量
        depth_range (tuple): 深度范围 (y_min, y_max)
        length_range (tuple): 长度范围 (x_min, x_max)
        width_range (tuple): 宽度范围 (z_min, z_max)
        center_std (tuple): 高斯分布的标准差 (std_x, std_y, std_z)，控制点的集中程度

    返回:
        points (np.array): 生成的点的坐标，形状为 (N, 3)
    """

    center = np.array([0, -350, 0])

    points = []
    while len(points) < N:
        x = np.random.normal(loc=0, scale=center_std[0], size=N)
        z = np.random.normal(loc=0, scale=center_std[2], size=N)
        y = np.random.uniform(depth_range[0], depth_range[1], size=N)
        new_points = np.column_stack((x, y, z))

        mask = (
            (new_points[:, 0] >= length_range[0])
            & (new_points[:, 0] <= length_range[1])
            & (new_points[:, 1] >= depth_range[0])
            & (new_points[:, 1] <= depth_range[1])
            & (new_points[:, 2] >= width_range[0])
            & (new_points[:, 2] <= width_range[1])
        )
        filtered_points = new_points[mask]

        points.extend(filtered_points)

    points = np.array(points[:N])

    return points


def generate_positions_grids(N, x_grids, y_grids, x_len, y_len):
    widthPerTile = x_len / x_grids
    heightPerTile = y_len / y_grids

    X = np.zeros(N * x_grids * y_grids)
    Y = np.zeros(N * x_grids * y_grids)

    counter = 0
    for i in range(x_grids):
        for j in range(y_grids):
            x_tile = np.random.uniform(i * widthPerTile, (i + 1) * widthPerTile, N)
            y_tile = np.random.uniform(j * heightPerTile, (j + 1) * heightPerTile, N)
            X[counter * N : (counter + 1) * N] = x_tile
            Y[counter * N : (counter + 1) * N] = y_tile
            counter = counter + 1
    return np.column_stack((X, Y))


def make_density(dim, overlap):
    a = dim * (1 - overlap)
    density = 1 / (a**2 * np.math.sqrt(3) / 2)
    return density


def make_num(density, X_len, Y_len):
    num = round(density * Y_len * X_len * 0.031 * 0.031)
    return num


def get_CF_num(CF, X_len, Y_len, a, ratio, sep):
    if sep > 0:
        scan = Y_len * X_len
        e1 = (0.0, 0.0, a, a * ratio)
        e2 = (sep, 0.0, a, a * ratio)
        area = union_area_axis_aligned(e1, e2)
        num = scan * CF / area
    else:
        scan = Y_len * X_len
        area = np.pi * a * a * ratio
        num = scan * CF / area
    return num


def h_on_on_fun(x, delta_onon):
    x[x <= delta_onon] = 0
    x[x > delta_onon] = 1
    return x


def make_mosaic(W, H, num):
    area = W * H
    gridsize = [W, H]

    jitter = 0.15

    exc_homotypic_sf = 0.80
    exc_mean = pow(pow(4 / 3, 0.5) / (num / area), 0.5) * exc_homotypic_sf

    exc_std = exc_mean * jitter

    pos = np.random.random((1, 2)) * gridsize
    for nc in range(num - 1):
        temp_pos = np.random.random((1, 2)) * gridsize
        dists = np.sqrt(np.sum(np.asarray(temp_pos - pos) ** 2, axis=1))
        delta = np.random.normal(loc=exc_mean, scale=exc_std)
        x = h_on_on_fun(dists, delta)
        while int(np.sum(x)) != dists.size:
            temp_pos = np.random.random((1, 2)) * gridsize
            dists = np.sqrt(np.sum(np.asarray(temp_pos - pos) ** 2, axis=1))
            delta = np.random.normal(loc=exc_mean, scale=exc_std)
            x = h_on_on_fun(dists, delta)
        pos = np.vstack((pos, temp_pos))
    return pos


def get_filter_spatial_size(sf, total_N):
    if sf == "Small":
        data = np.load(str(BASE / "../components/baden_size/localRF.npy"))
    elif sf == "Medium":
        data = np.load(str(BASE / "../components/baden_size/MediumRF.npy"))
    else:
        data = np.load(str(BASE / "../components/baden_size/globalRF.npy"))
    kde = gaussian_kde(data, bw_method=0.5)
    random_samples = kde.resample(size=total_N)
    sigma = random_samples.flatten()

    return sigma


import numpy as np

from scipy.stats import gaussian_kde


def get_filter_temporal_params(N, model):
    N_total = N
    tf = model.split("_")[2]
    polarity = model.split("_")[0]
    tuning = model.split("_")[3]

    jitter = 0.025
    lower_jitter = 1 - jitter
    upper_jitter = 1 + jitter

    basepath = str(BASE / "../components/filter_models")

    prs = json.load(
        open(os.path.join(basepath, "%s_%s_%s.json" % (polarity, tf, tuning)), "r")
    )
    print("keys", prs.keys())
    kpeaks = prs["opt_kpeaks"]
    kpeaks_dom_0 = np.random.uniform(
        lower_jitter * kpeaks[0], upper_jitter * kpeaks[0], N_total
    )
    kpeaks_dom_1 = np.random.uniform(
        lower_jitter * kpeaks[1], upper_jitter * kpeaks[1], N_total
    )
    if "opt_kpeaks_non" in prs.keys():
        kpeaks = prs["opt_kpeaks_non"]
        kpeaks_non_dom_0 = np.random.uniform(
            lower_jitter * kpeaks[0], upper_jitter * kpeaks[0], N_total
        )
        kpeaks_non_dom_1 = np.random.uniform(
            lower_jitter * kpeaks[1], upper_jitter * kpeaks[1], N_total
        )
    else:
        kpeaks_non_dom_0 = np.nan * np.zeros(N_total)
        kpeaks_non_dom_1 = np.nan * np.zeros(N_total)

    wts = prs["opt_wts"]
    wts_dom_0 = np.random.uniform(lower_jitter * wts[0], upper_jitter * wts[0], N_total)
    wts_dom_1 = np.random.uniform(lower_jitter * wts[1], upper_jitter * wts[1], N_total)
    if "opt_wts_non" in prs.keys():
        wts = prs["opt_wts_non"]
        wts_non_dom_0 = np.random.uniform(
            lower_jitter * wts[0], upper_jitter * wts[0], N_total
        )
        wts_non_dom_1 = np.random.uniform(
            lower_jitter * wts[1], upper_jitter * wts[1], N_total
        )
    else:
        wts_non_dom_0 = np.nan * np.zeros(N_total)
        wts_non_dom_1 = np.nan * np.zeros(N_total)

    delays = prs["opt_delays"]
    delays_dom_0 = np.random.uniform(
        lower_jitter * delays[0], upper_jitter * delays[0], N_total
    )
    delays_dom_1 = np.random.uniform(
        lower_jitter * delays[1], upper_jitter * delays[1], N_total
    )
    if "opt_delays_non" in prs.keys():
        delays = prs["opt_delays_non"]
        delays_non_dom_0 = np.random.uniform(
            lower_jitter * delays[0], upper_jitter * delays[0], N_total
        )
        delays_non_dom_1 = np.random.uniform(
            lower_jitter * delays[1], upper_jitter * delays[1], N_total
        )
    else:
        delays_non_dom_0 = np.nan * np.zeros(N_total)
        delays_non_dom_1 = np.nan * np.zeros(N_total)

    spont_fr = prs["spont_fr"]
    spont_fr = np.random.uniform(
        lower_jitter * spont_fr, upper_jitter * spont_fr, N_total
    )

    return np.column_stack(
        (
            kpeaks_dom_0,
            kpeaks_dom_1,
            wts_dom_0,
            wts_dom_1,
            delays_dom_0,
            delays_dom_1,
            kpeaks_non_dom_0,
            kpeaks_non_dom_1,
            wts_non_dom_0,
            wts_non_dom_1,
            delays_non_dom_0,
            delays_non_dom_1,
            spont_fr,
        )
    )
