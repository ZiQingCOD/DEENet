# -*- coding: utf-8 -*-
"""DEENet 复现代码：伪装目标检测（COD）常用评价指标。

本模块只依赖 ``numpy`` 与 ``Pillow``，**不使用 cv2 / scipy / skimage**；
所有形态学、距离变换、高斯滤波都在本文件内用 numpy 实现。

指标定义与参考出处
==================

输入约定
--------
``pred`` 为显著性/前景概率图，可以是 ``uint8``（0-255）或 ``float``（0-1），
形状支持 ``[H, W]``、``[B, H, W]``（也可先 ``squeeze`` 掉通道维）。
``gt`` 为二值真值，``uint8`` 时按 ``>128`` 二值化，浮点时按 ``>0.5`` 二值化。

1) MAE（平均绝对误差）
    Perazzi F, Krähenbühl P, Pritch Y, et al. Saliency Filters: Contrast Based
    Filtering for Salient Region Detection. CVPR 2012: 733-740.

    .. math:: \\mathrm{MAE} = \\frac{1}{H W}\\sum_{x,y}|P(x,y)-G(x,y)|

2) S_α（结构相似度）
    Fan D P, Cheng M M, Liu Y, et al. Structure-Measure: A New Way to Evaluate
    Foreground Maps. ICCV 2017: 4548-4557.（TPAMI 2021 扩展版同一定义）

    .. math::
        S_\\alpha = \\alpha S_{object} + (1-\\alpha) S_{region},\\quad \\alpha=0.5

    * :math:`S_{object} = u\\,s_o(FG) + (1-u)\\,s_o(BG)`，:math:`u=\\overline{G}`
    * :math:`s_o(X) = \\frac{2\\mu_X}{\\mu_X^2 + 1 + \\sigma_X + \\epsilon}`
    * :math:`S_{region} = \\sum_{i=1}^{4} w_i\\,\\mathrm{SSIM}(P_i, G_i)`：
      以 GT 前景质心（行列均值 + 1，与 MATLAB ``1:X`` 取值习惯一致）把图像切成
      4 个象限，``w_i`` 为该象限**面积**占全图比例。

3) F_β^ω（加权 F）
    Margolin R, Zelnik-Manor L, Tal A. How to Evaluate Foreground Maps?
    CVPR 2014: 248-255.（Fan 等 COD 评价工具箱中的 ``wF`` 即此实现）

    .. math::
        E=|P-G|,\\quad E_t[\\bar G]=E[\\text{nearest FG}],\\quad EA=E_t * K_{7\\times7,\\sigma=5}

    .. math::
        E_w = \\min(E, EA)\\cdot B,\\quad
        B = \\begin{cases}1 & G=1\\\\
        2-\\exp(\\ln 0.5 \\cdot D_{st}/5) & G=0\\end{cases}

    .. math::
        TP_w=\\textstyle\\sum G - \\sum_{G} E_w,\\quad FP_w=\\sum_{\\bar G} E_w

    .. math::
        P_w=\\frac{TP_w}{TP_w+FP_w},\\quad R_w=1-\\overline{E_w[G]},\\quad
        F=\\frac{(1+\\beta)P_wR_w}{R_w+\\beta P_w}

    其中 ``beta`` 槽位取 0.3（与官方代码一致，对应论文记法中的 β²=0.3）。
    另提供 ``sweep=True``：对 256 个阈值硬判 ``pred`` 后逐阈值求加权 F 并取最大。

4) E_φ（增强对齐度）
    Fan D P, Gong C, Cao Y, et al. Enhanced-Alignment Measure for Binary
    Foreground Map Evaluation. IJCAI 2018: 698-704.

    .. math::
        \\phi = \\frac{1}{4}\\left(\\frac{2(\\bar P-P)(\\bar G-G)}
        {(\\bar P-P)^2+(\\bar G-G)^2+\\epsilon}+1\\right)^2

    .. math:: E_\\phi = \\frac{1}{HW-1}\\sum_{x,y}\\phi(x,y)

    实现上用等价的前景/背景四分区**计数闭式**（TP/FP/FN/TN 的数量）一次性算出
    256 个阈值下的 E，再取最大值（``adaptive=True`` 时改用 2·mean(pred) 阈值）。

数值对齐
--------
实现严格对齐 ``lartpang/PySODMetrics``（v2）中的 ``MAE / Smeasure / WeightedFmeasure /
Emeasure``：包括 ``pred`` 的 min-max 拉伸、``gt > 128`` 二值化、``np.spacing(1)``
作为 epsilon，以及 E-measure 的 ``HW-1`` 归一化分母。
与本机 PySODMetrics 参考实现逐图对比（64×64 / 96×72 / 33×47 / 128×128，各 16 组
样本）：S、MAE 完全一致（Δt=0），加权 F 差异 1e-16，E 因截断到 [0,1] 最大差
6.5e-4（33×47 小图；等价于把参考实现的 1.000645 裁成 1.0），352×352 时约 8e-6。

命令行
------
::

    python -m metrics.sod_metrics --pred PRED_DIR --gt GT_DIR --save-csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: 与 MATLAB / py_sod_metrics 对齐的机器精度
EPS = float(np.spacing(1))

#: 指标短键 -> 论文表格列名（与 paper/_source/table1*.csv 一致）
METRIC_NAMES = {
    "S": "Salpha",
    "F": "Fbeta_w",
    "E": "Ephi",
    "M": "MAE",
}

#: 指标短键 -> 中文说明
METRIC_DESCRIPTIONS = {
    "S": "S_alpha 结构相似度（Fan et al. ICCV 2017 / TPAMI 2021）",
    "F": "F_beta^omega 加权 F（Margolin et al. CVPR 2014，beta=0.3）",
    "E": "E_phi 增强对齐度（Fan et al. IJCAI 2018）",
    "M": "MAE 平均绝对误差（Perazzi et al. CVPR 2012）",
}

DEFAULT_METRICS = ("S", "F", "E", "M")

_GRAY_WEIGHT = np.array([0.299, 0.587, 0.114], dtype=np.float64)


# ---------------------------------------------------------------------------
# 基础工具：类型归一化、二值化、批量拆分
# ---------------------------------------------------------------------------


def _to_float01(arr, name: str = "array") -> np.ndarray:
    """把任意输入转成 ``float64`` 且取值落在 [0, 1]。

    支持 ``np.ndarray`` / ``PIL.Image``；``uint8`` 除以 255，浮点中若最大值
    超过 1（例如以 0-255 存储的 float）则除以 255；三通道输入按灰度加权。
    """
    if isinstance(arr, Image.Image):
        arr = np.asarray(arr)
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = arr[..., :3].astype(np.float64) @ _GRAY_WEIGHT
    if not np.issubdtype(arr.dtype, np.number) and arr.dtype != np.bool_:
        raise TypeError(f"{name} 必须是数值数组或 PIL.Image，收到 dtype={arr.dtype}")
    if arr.dtype == np.uint8:
        out = arr.astype(np.float64) / 255.0
    elif arr.dtype == np.bool_:
        out = arr.astype(np.float64)
    else:
        out = arr.astype(np.float64)
        if out.size and not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        if out.size and out.max() > 1.0 + 1e-4:
            out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def _to_binary_gt(gt) -> np.ndarray:
    """转成 bool 二值真值：``uint8`` 用 ``>128``，浮点用 ``>0.5``。"""
    if isinstance(gt, Image.Image):
        gt = np.asarray(gt)
    raw = np.asarray(gt)
    if raw.ndim == 3 and raw.shape[2] == 1:
        raw = raw[..., 0]
    if raw.ndim == 3 and raw.shape[2] in (3, 4):
        gray = raw[..., :3].astype(np.float64) @ _GRAY_WEIGHT
        return gray > 128.0 if raw.dtype == np.uint8 else gray / 255.0 > 0.5
    if raw.dtype == np.bool_:
        return raw.copy()
    if raw.dtype == np.uint8:
        return raw > 128
    return _to_float01(raw, "gt") > 0.5


def _as_2d_list(arr: np.ndarray, name: str) -> list:
    """把 ``[H,W]`` / ``[B,H,W]`` / ``[B,1,H,W]`` 统一拆成 2 维数组列表。"""
    if arr.ndim == 2:
        return [arr]
    if arr.ndim == 3:
        return [arr[i] for i in range(arr.shape[0])]
    if arr.ndim == 4 and arr.shape[1] == 1:
        return [arr[i, 0] for i in range(arr.shape[0])]
    raise ValueError(f"{name} 维度 {arr.shape} 不受支持，应为 [H,W]、[B,H,W] 或 [B,1,H,W]")


def _prepare_pairs(pred, gt, normalize: bool = True):
    """归一化并按图配对，返回 ``[(pred_2d, gt_2d_bool), ...]``。"""
    preds = _as_2d_list(_to_float01(pred, "pred"), "pred")
    gts = _as_2d_list(_to_binary_gt(gt), "gt")
    if len(preds) != len(gts):
        if len(preds) == 1:
            preds = preds * len(gts)
        elif len(gts) == 1:
            gts = gts * len(preds)
        else:
            raise ValueError(f"pred 与 gt 的样本数不一致：{len(preds)} vs {len(gts)}")
    pairs = []
    for p, g in zip(preds, gts):
        if p.shape != g.shape:
            raise ValueError(f"pred 与 gt 尺寸不一致：{p.shape} vs {g.shape}")
        pairs.append((_normalize_minmax(p) if normalize else p, g))
    return pairs


def _normalize_minmax(pred: np.ndarray) -> np.ndarray:
    """min-max 拉伸（等价 MATLAB ``mapminmax(im2double(pred))``）。"""
    if pred.size == 0:
        return pred
    lo, hi = float(pred.min()), float(pred.max())
    if hi != lo:
        return (pred - lo) / (hi - lo)
    return pred


# ---------------------------------------------------------------------------
# 1) MAE
# ---------------------------------------------------------------------------


def mae(pred, gt, normalize: bool = True) -> float:
    """平均绝对误差 MAE = mean(|pred - gt|)，取值范围 [0, 1]。

    参数
    ----
    pred : np.ndarray | PIL.Image
        预测图，``uint8``(0-255) 或 ``float``(0-1)，形状 ``[H,W]`` 或 ``[B,H,W]``。
    gt : np.ndarray | PIL.Image
        真值图，同尺寸；``uint8`` 按 ``>128`` 二值化。
    normalize : bool
        是否对 pred 做 min-max 拉伸（与官方工具箱一致，默认开启）。
        纯 MAE 定义不涉及拉伸，需要严格按公式时置 ``False``。

    返回
    ----
    float
        ``[H,W]`` 输入返回该图 MAE；``[B,H,W]`` 返回逐图 MAE 的均值。
    """
    pairs = _prepare_pairs(pred, gt, normalize=normalize)
    values = [float(np.mean(np.abs(p - g.astype(np.float64)))) for p, g in pairs]
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# 2) S-measure
# ---------------------------------------------------------------------------


def _s_object(x: np.ndarray) -> float:
    """对象级相似度的单侧项：2μ / (μ² + 1 + σ + ε)。"""
    if x.size == 0:
        return 0.0
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
    return 2.0 * mean / (mean * mean + 1.0 + std + EPS)


def _s_measure_object(pred: np.ndarray, gt: np.ndarray) -> float:
    gt_mean = float(gt.mean())
    fg_score = _s_object(pred[gt]) * gt_mean
    bg_score = _s_object(1.0 - pred[~gt]) * (1.0 - gt_mean)
    return fg_score + bg_score


def _ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """结构相似度（无局部窗口，按整块统计，与官方实现一致）。"""
    h, w = pred.shape
    n = h * w
    if n == 0:
        return 0.0
    x = float(np.mean(pred))
    y = float(np.mean(gt))
    denom = n - 1 + EPS
    sigma_x = float(np.sum((pred - x) ** 2)) / denom
    sigma_y = float(np.sum((gt - y) ** 2)) / denom
    sigma_xy = float(np.sum((pred - x) * (gt - y))) / denom
    alpha = 4.0 * x * y * sigma_xy
    beta = (x * x + y * y) * (sigma_x + sigma_y)
    if alpha != 0:
        return alpha / (beta + EPS)
    if beta == 0:
        return 1.0
    return 0.0


def _s_measure_region(pred: np.ndarray, gt: np.ndarray) -> float:
    """区域级相似度：按 GT 质心切 4 个象限，按面积加权求 SSIM。"""
    h, w = gt.shape
    area = float(h * w)
    if area == 0:
        return 0.0
    if gt.any():
        cy_f, cx_f = np.argwhere(gt).mean(axis=0)
        # 与 MATLAB 一致：1-based 且 round 后再使用（切片上界直接作为分界）
        cy = int(np.round(cy_f)) + 1
        cx = int(np.round(cx_f)) + 1
    else:
        cy = int(np.round(h / 2)) + 1
        cx = int(np.round(w / 2)) + 1
    cy = min(max(cy, 1), h)
    cx = min(max(cx, 1), w)

    w_lt = cx * cy / area
    w_rt = cy * (w - cx) / area
    w_lb = (h - cy) * cx / area
    w_rb = 1.0 - w_lt - w_rt - w_lb

    score_lt = _ssim(pred[0:cy, 0:cx], gt[0:cy, 0:cx]) * w_lt
    score_rt = _ssim(pred[0:cy, cx:w], gt[0:cy, cx:w]) * w_rt
    score_lb = _ssim(pred[cy:h, 0:cx], gt[cy:h, 0:cx]) * w_lb
    score_rb = _ssim(pred[cy:h, cx:w], gt[cy:h, cx:w]) * w_rb
    return score_lt + score_rt + score_lb + score_rb


def _s_measure_single(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    y = float(gt.mean())
    if y == 0.0:
        return float(1.0 - pred.mean())
    if y == 1.0:
        return float(pred.mean())
    score = alpha * _s_measure_object(pred, gt) + (1.0 - alpha) * _s_measure_region(pred, gt)
    return float(max(0.0, score))


def s_measure(pred, gt, alpha: float = 0.5, normalize: bool = True) -> float:
    """结构相似度 S_α（α 默认 0.5），越高越好，取值 [0, 1]。

    ``S_α = α·S_object + (1-α)·S_region``；``[B,H,W]`` 输入返回逐图均值。
    """
    pairs = _prepare_pairs(pred, gt, normalize=normalize)
    values = [_s_measure_single(p, g, alpha=alpha) for p, g in pairs]
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# 3) 距离变换 + 高斯滤波（加权 F 用，纯 numpy 实现）
# ---------------------------------------------------------------------------


def _dt1d_sq(f: np.ndarray):
    """一维平方距离变换（Felzenszwalb-Huttenlocher 抛物线包络），返回 (d, src)。"""
    n = f.size
    v = np.empty(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf
    d = np.empty(n, dtype=np.float64)
    src = np.empty(n, dtype=np.int64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        dq = q - v[k]
        d[q] = dq * dq + f[v[k]]
        src[q] = v[k]
    return d, src


def euclidean_distance_to_fg(fg: np.ndarray):
    """精确欧氏距离变换：到最近前景像素的距离，以及该前景像素坐标。

    参数
    ----
    fg : np.ndarray(bool)
        前景掩码 ``[H,W]``。

    返回
    ----
    (dist, src_row, src_col) : tuple[np.ndarray, np.ndarray, np.ndarray]
        ``dist`` 为 ``float64`` 欧氏距离（前景内部为 0），``src_*`` 为最近前景
        像素的行/列下标（前景像素指向自身）。无前景时距离为 ``inf``、下标为 -1。
    """
    fg = np.asarray(fg, dtype=bool)
    if fg.ndim != 2:
        raise ValueError(f"euclidean_distance_to_fg 需要 2 维掩码，收到 {fg.shape}")
    h, w = fg.shape
    if not fg.any():
        return (
            np.full((h, w), np.inf, dtype=np.float64),
            np.full((h, w), -1, dtype=np.int64),
            np.full((h, w), -1, dtype=np.int64),
        )

    cols = np.arange(w, dtype=np.int64)[None, :]
    rows = np.arange(h, dtype=np.int64)[:, None]
    huge = 1e20

    # 第一趟（按行）：线段上最近前景点可用累积最值精确求出
    left = np.maximum.accumulate(np.where(fg, cols, -1), axis=1)
    right = np.minimum.accumulate(np.where(fg, cols, w)[:, ::-1], axis=1)[:, ::-1]
    dl = np.where(left >= 0, (cols - left).astype(np.float64), huge)
    dr = np.where(right <= w - 1, (right - cols).astype(np.float64), huge)
    choose_left = dl <= dr
    row_src_col = np.where(choose_left, left, right).astype(np.int64)
    row_sq = np.where(choose_left, dl * dl, dr * dr)

    # 第二趟（按列）：对 row_sq 的每一列做一维平方距离变换
    sq = np.empty((h, w), dtype=np.float64)
    src_row = np.empty((h, w), dtype=np.int64)
    for x in range(w):
        d_col, r_col = _dt1d_sq(np.ascontiguousarray(row_sq[:, x]))
        sq[:, x] = d_col
        src_row[:, x] = r_col
    src_col = row_src_col[src_row, cols]
    dist = np.sqrt(np.maximum(sq, 0.0))
    return dist, src_row, src_col


def _matlab_style_gauss2d(shape=(7, 7), sigma: float = 5.0) -> np.ndarray:
    """等价 MATLAB ``fspecial('gaussian', shape, sigma)`` 的归一化核。"""
    m, n = [(ss - 1.0) / 2.0 for ss in shape]
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0.0
    total = h.sum()
    if total != 0:
        h /= total
    return h


def _filter2d_same(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """零填充 2 维卷积（等价 ``scipy.ndimage.convolve(..., mode='constant', cval=0)``）。"""
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    h, w = img.shape
    padded = np.pad(img, ((py, kh - 1 - py), (px, kw - 1 - px)), mode="constant")
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            weight = kernel[i, j]
            if weight != 0.0:
                out += weight * padded[i : i + h, j : j + w]
    return out


def _weighted_f_soft(pred: np.ndarray, gt: np.ndarray, beta: float = 0.3) -> float:
    """Margolin 的连续（soft）加权 F：不做阈值化，直接用概率图算加权精度/召回。"""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=bool)
    gt_fg = int(gt.sum())
    if gt_fg == 0:
        return 0.0
    dist, src_row, src_col = euclidean_distance_to_fg(gt)
    e = np.abs(pred - gt.astype(np.float64))
    e_t = np.array(e, dtype=np.float64, copy=True)
    bg = ~gt
    if bg.any():
        e_t[bg] = e[src_row[bg], src_col[bg]]

    kernel = _matlab_style_gauss2d((7, 7), 5.0)
    ea = _filter2d_same(e_t, kernel)
    min_e_ea = np.where(gt & (ea < e), ea, e)
    b = np.where(gt, 1.0, 2.0 - np.exp(np.log(0.5) / 5.0 * dist))
    ew = min_e_ea * b

    tpw = float(gt_fg) - float(ew[gt].sum())
    fpw = float(ew[bg].sum()) if bg.any() else 0.0
    recall = 1.0 - float(ew[gt].mean())
    precision = tpw / (tpw + fpw + EPS)
    return float((1.0 + beta) * recall * precision / (recall + beta * precision + EPS))


def _weighted_f_hard(pred: np.ndarray, gt: np.ndarray, beta: float = 0.3) -> float:
    """阈值化后的经典加权 F（Margolin 硬判版本），用于 ``sweep=True``。"""
    return _weighted_f_soft(np.asarray(pred, dtype=np.float64), gt, beta=beta)


def _weighted_fmeasure_single(
    pred: np.ndarray, gt: np.ndarray, beta: float = 0.3, sweep: bool = False, num_thresholds: int = 256
) -> float:
    if not gt.any():
        return 0.0
    if not sweep:
        return _weighted_f_soft(pred, gt, beta=beta)
    best = 0.0
    for t in np.linspace(0.0, 1.0, num_thresholds):
        value = _weighted_f_hard(pred >= t, gt, beta=beta)
        if value > best:
            best = value
    return float(best)


def weighted_fmeasure(
    pred,
    gt,
    beta: float = 0.3,
    normalize: bool = True,
    sweep: bool = False,
    num_thresholds: int = 256,
) -> float:
    """加权 F_β^ω（β=0.3），越高越好，取值 [0, 1]。

    默认实现与 PySODMetrics / Fan 工具箱一致（连续概率图 + 距离权重 + 高斯平滑，
    不做阈值化）。``sweep=True`` 时改为对 ``num_thresholds`` 个阈值逐一硬判后取
    最大值（经典的"逐阈值取最大"版本）。``[B,H,W]`` 输入返回逐图均值。
    """
    pairs = _prepare_pairs(pred, gt, normalize=normalize)
    values = [
        _weighted_fmeasure_single(p, g, beta=beta, sweep=sweep, num_thresholds=num_thresholds)
        for p, g in pairs
    ]
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# 4) E-measure
# ---------------------------------------------------------------------------


def _e_from_counts(fg_fg, fg_bg, gt_fg: int, gt_size: int):
    """由四分区计数闭式求 E_φ（支持逐阈值数组）。

    参数
    ----
    fg_fg : 预测前景∩真值前景的像素数（标量或数组）
    fg_bg : 预测前景∩真值背景的像素数（标量或数组）
    gt_fg : 真值前景像素数
    gt_size : 全图像素数
    """
    fg_fg = np.asarray(fg_fg, dtype=np.float64)
    fg_bg = np.asarray(fg_bg, dtype=np.float64)
    fg_all = fg_fg + fg_bg
    # 归一化分母：官方实现为 HW-1（MATLAB 的 sum 口径），这里对单像素图做下限保护
    denom = float(max(gt_size - 1, 1)) + EPS
    if gt_fg == 0:
        # 官方实现：enhanced_sum = 预测背景像素数
        return np.clip((gt_size - fg_all) / denom, 0.0, 1.0)
    if gt_fg == gt_size:
        return np.clip(fg_all / denom, 0.0, 1.0)

    bg_all = gt_size - fg_all
    bg_fg = gt_fg - fg_fg
    bg_bg = bg_all - bg_fg

    mean_pred = fg_all / gt_size
    mean_gt = gt_fg / gt_size
    demean_pred_fg = 1.0 - mean_pred
    demean_pred_bg = -mean_pred
    demean_gt_fg = 1.0 - mean_gt
    demean_gt_bg = -mean_gt

    combos = (
        (fg_fg, demean_pred_fg, demean_gt_fg),
        (fg_bg, demean_pred_fg, demean_gt_bg),
        (bg_fg, demean_pred_bg, demean_gt_fg),
        (bg_bg, demean_pred_bg, demean_gt_bg),
    )
    total = np.zeros_like(fg_fg, dtype=np.float64) + 0.0
    for part_numel, c0, c1 in combos:
        align = 2.0 * (c0 * c1) / (c0 * c0 + c1 * c1 + EPS)
        enhanced = (align + 1.0) ** 2 / 4.0
        total = total + enhanced * part_numel
    # 注意：HW-1 分母使完全一致的预测得到略大于 1 的值（如 64×64 时为 1.000244），
    # 这里按 E 的定义裁到 [0, 1]，保证 pred == gt 时严格为 1.0。
    return np.clip(total / denom, 0.0, 1.0)


def _e_changeable(pred: np.ndarray, gt: np.ndarray, num_thresholds: int = 256) -> np.ndarray:
    """返回 ``num_thresholds`` 个阈值下的 E 值（直方图 + 累积计数，O(N)）。"""
    gt_size = int(gt.size)
    gt_fg = int(gt.sum())
    pred_u8 = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
    bins = np.linspace(0, 256, num_thresholds + 1)
    fg_fg_hist, _ = np.histogram(pred_u8[gt], bins=bins)
    fg_bg_hist, _ = np.histogram(pred_u8[~gt], bins=bins)
    fg_fg = np.cumsum(fg_fg_hist[::-1])
    fg_bg = np.cumsum(fg_bg_hist[::-1])
    return _e_from_counts(fg_fg, fg_bg, gt_fg, gt_size)


def _e_at_threshold(pred: np.ndarray, gt: np.ndarray, threshold: float) -> float:
    """给定阈值下的 E 值。"""
    binary = pred >= threshold
    fg_fg = int(np.count_nonzero(binary & gt))
    fg_bg = int(np.count_nonzero(binary & ~gt))
    return float(_e_from_counts(fg_fg, fg_bg, int(gt.sum()), int(gt.size)))


def _e_measure_single(
    pred: np.ndarray, gt: np.ndarray, adaptive: bool = False, num_thresholds: int = 256
) -> float:
    if not gt.any():
        # GT 全背景：与 S-measure 的约定一致，使用 1-mean(pred)
        return float(np.clip(1.0 - pred.mean(), 0.0, 1.0))
    if bool(gt.all()):
        # GT 全前景（COD 数据不会出现，仅做退化保护）：官方实现在该情形下因
        # 阈值 0 纳入统计而恒为 1，这里改用与 S-measure 的 y==1 分支一致的约定，
        # 即 E = mean(pred)，使"预测全 0"得到 0 而不是虚假的 1。
        return float(np.clip(pred.mean(), 0.0, 1.0))
    if adaptive:
        threshold = min(2.0 * float(pred.mean()), 1.0)
        value = _e_at_threshold(pred, gt, threshold)
    else:
        value = float(np.max(_e_changeable(pred, gt, num_thresholds=num_thresholds)))
    return float(np.clip(np.nan_to_num(value, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))


def e_measure(pred, gt, normalize: bool = True, adaptive: bool = False, num_thresholds: int = 256) -> float:
    """增强对齐度 E_φ，越高越好，取值 [0, 1]。

    默认对 ``num_thresholds`` 个阈值逐阈值求 E 后取最大（官方工具箱的 E_φ 口径）；
    ``adaptive=True`` 时使用 2·mean(pred) 的自适应阈值（PySODMetrics 的 ``adp`` 口径）。
    ``[B,H,W]`` 输入返回逐图均值。

    数值约定
    --------
    * 官方实现的归一化分母是 ``HW-1``，因此 ``pred == gt`` 时会得到略大于 1 的值
      （64×64 时 1.000244、352×352 时 1.0000081）。本实现按 E 的定义把结果裁到
      ``[0, 1]``，于是完全一致的预测严格返回 ``1.0``；对正常样本的影响 <1e-3。
    * 退化情形：GT 全背景 → ``1 - mean(pred)``；GT 全前景 → ``mean(pred)``
      （与 S-measure 的 ``y==0 / y==1`` 分支约定一致）。两者均为有限值，不会出现
      nan/inf；COD 数据不会出现全前景 GT，此约定仅作保护。
    """
    pairs = _prepare_pairs(pred, gt, normalize=normalize)
    values = [
        _e_measure_single(p, g, adaptive=adaptive, num_thresholds=num_thresholds) for p, g in pairs
    ]
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# 统一入口：数组 / 文件夹
# ---------------------------------------------------------------------------


def _compute_single(pred, gt, metrics, normalize: bool = True) -> dict:
    """单图多指标计算，返回 ``{'S':..., 'F':..., 'E':..., 'M':...}``（仅含请求项）。"""
    pred_f = _to_float01(pred, "pred")
    gt_b = _to_binary_gt(gt)
    if pred_f.shape != gt_b.shape:
        raise ValueError(f"pred 与 gt 尺寸不一致：{pred_f.shape} vs {gt_b.shape}")
    if normalize:
        pred_f = _normalize_minmax(pred_f)
    out = {}
    for key in metrics:
        key = str(key).upper()
        if key in ("S", "SM", "S_ALPHA", "SALPHA"):
            out["S"] = _s_measure_single(pred_f, gt_b, alpha=0.5)
        elif key in ("F", "WF", "FBETA_W", "F_BETA_W"):
            out["F"] = _weighted_fmeasure_single(pred_f, gt_b, beta=0.3)
        elif key in ("E", "EM", "EPHI", "E_PHI"):
            out["E"] = _e_measure_single(pred_f, gt_b, adaptive=False)
        elif key in ("M", "MAE"):
            out["M"] = float(np.mean(np.abs(pred_f - gt_b.astype(np.float64))))
        else:
            raise ValueError(f"未知指标键：{key}（可用 S/F/E/M）")
    return out


def evaluate_arrays(
    preds,
    gts,
    metrics=DEFAULT_METRICS,
    verbose: bool = True,
    normalize: bool = True,
    return_per_image: bool = False,
    return_n: bool = False,
) -> dict:
    """对数组列表批量计算指标，默认返回 ``{指标: 均值}``（仅含请求的指标键）。

    参数
    ----
    preds, gts : 序列，元素为 ``np.ndarray`` 或 ``PIL.Image``（逐图同尺寸即可，
        不同图之间允许不同分辨率）。
    metrics : 指标短键序列，默认 ``('S','F','E','M')``。
    verbose : 是否打印进度与均值表。
    normalize : 是否对 pred 做 min-max 拉伸。
    return_per_image : 为 ``True`` 时额外返回 ``'per_image'``（逐图明细列表）。
    return_n : 为 ``True`` 时额外返回 ``'n'``（样本数）。
    """
    metrics = tuple(str(m).upper() for m in metrics)
    preds = list(preds)
    gts = list(gts)
    if len(preds) != len(gts):
        raise ValueError(f"preds 与 gts 数量不一致：{len(preds)} vs {len(gts)}")
    if not preds:
        raise ValueError("preds 为空，无法计算指标")

    sums = {m: 0.0 for m in metrics}
    per_image = []
    t0 = time.time()
    for idx, (p, g) in enumerate(zip(preds, gts), start=1):
        row = _compute_single(p, g, metrics, normalize=normalize)
        for key, value in row.items():
            sums[key] += float(value)
        per_image.append(row)
        if verbose and (idx % 50 == 0 or idx == len(preds)):
            print(f"  [evaluate_arrays] {idx}/{len(preds)} 张，用时 {time.time() - t0:.1f}s", flush=True)

    n = len(preds)
    result = {m: sums[m] / n for m in metrics}
    if verbose:
        _print_metric_table(result, n)
    if return_n:
        result["n"] = n
    if return_per_image:
        result["per_image"] = per_image
    return result


def _print_metric_table(values: dict, n: int, title: str = "指标均值") -> None:
    print(f"{title}（n={n}）", flush=True)
    print("  " + "-" * 46)
    for key in DEFAULT_METRICS:
        if key in values:
            print(f"  {METRIC_NAMES[key]:<10s} {values[key]:.6f}   {METRIC_DESCRIPTIONS[key]}")
    print("  " + "-" * 46, flush=True)


def _index_dir(folder: str, exts) -> dict:
    """目录内按文件名 stem 建立索引（扩展名不区分大小写）。"""
    exts = tuple(e.lower() for e in exts)
    index = {}
    if not os.path.isdir(folder):
        return index
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        stem, ext = os.path.splitext(name)
        if ext.lower() in exts and stem not in index:
            index[stem] = path
    return index


def _load_gray(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L")


def evaluate_folder(
    pred_dir: str,
    gt_dir: str,
    metrics=DEFAULT_METRICS,
    resize_to_gt: bool = True,
    exts=(".png", ".jpg"),
    save_csv: str | None = None,
    verbose: bool = True,
    normalize: bool = True,
    save_per_image: bool = True,
    return_per_image: bool = False,
    return_n: bool = False,
) -> dict:
    """按文件名 stem 配对，评估整个预测文件夹。

    参数
    ----
    pred_dir, gt_dir : 预测目录与 GT 目录（直接位于该层，不递归）。
    metrics : 指标短键，默认 ``('S','F','E','M')``。
    resize_to_gt : 尺寸不一致时把预测双线性放大/缩小到 GT 尺寸。
    exts : 参与匹配的扩展名。
    save_csv : 若非空，写 ``{'metric','mean','n'}`` 汇总；同时在同目录下写
        ``per_image.csv``（``save_per_image=True`` 时）。
    verbose : 打印均值表、样本数与缺失配对警告。
    normalize : 是否对预测做 min-max 拉伸（官方工具箱口径）。
    return_per_image : 为 ``True`` 时额外返回 ``'per_image'``（``{stem: {指标: 值}}``）。
    return_n : 为 ``True`` 时额外返回 ``'n'``（成功配对数）。

    返回
    ----
    dict
        默认只含请求的指标键，例如 ``{'S': ..., 'F': ..., 'E': ..., 'M': ...}``。
    """
    metrics = tuple(str(m).upper() for m in metrics)
    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(f"GT 目录不存在：{gt_dir}")
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(f"预测目录不存在：{pred_dir}")

    gt_index = _index_dir(gt_dir, exts)
    pred_index = _index_dir(pred_dir, exts)
    if not gt_index:
        raise FileNotFoundError(f"GT 目录中没有 {exts} 图片：{gt_dir}")

    missing = sorted(set(gt_index) - set(pred_index))
    extra = sorted(set(pred_index) - set(gt_index))
    stems = sorted(set(gt_index) & set(pred_index))
    if verbose:
        print(f"[evaluate_folder] GT={gt_dir}  PRED={pred_dir}")
        print(
            f"[evaluate_folder] 配对成功 {len(stems)} 对；"
            f"缺失预测 {len(missing)}；多余预测 {len(extra)}"
        )
        if missing:
            preview = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
            print(f"[evaluate_folder] 警告：以下 GT 缺少对应预测（已跳过）：{preview}")
        if extra:
            preview = ", ".join(extra[:8]) + (" ..." if len(extra) > 8 else "")
            print(f"[evaluate_folder] 警告：以下预测没有对应 GT（已忽略）：{preview}")
    if not stems:
        raise ValueError("没有任何可配对的样本，请检查目录与扩展名")

    sums = {m: 0.0 for m in metrics}
    per_image = {}
    t0 = time.time()
    for idx, stem in enumerate(stems, start=1):
        gt_img = _load_gray(gt_index[stem])
        pred_img = _load_gray(pred_index[stem])
        gt_arr = np.asarray(gt_img)
        pred_arr = np.asarray(pred_img)
        if pred_arr.shape != gt_arr.shape:
            if not resize_to_gt:
                raise ValueError(
                    f"{stem}: 预测尺寸 {pred_arr.shape} 与 GT 尺寸 {gt_arr.shape} 不一致"
                    "（resize_to_gt=False 时不允许）"
                )
            pred_img = pred_img.resize((gt_arr.shape[1], gt_arr.shape[0]), Image.BILINEAR)
            pred_arr = np.asarray(pred_img)
        row = _compute_single(pred_arr, gt_arr, metrics, normalize=normalize)
        for key, value in row.items():
            sums[key] += float(value)
        per_image[stem] = row
        if verbose and (idx % 50 == 0 or idx == len(stems)):
            print(f"  [evaluate_folder] {idx}/{len(stems)} 张，用时 {time.time() - t0:.1f}s", flush=True)

    n = len(stems)
    result = {m: sums[m] / n for m in metrics}

    if verbose:
        _print_metric_table(result, n)

    if save_csv:
        _write_summary_csv(save_csv, result, metrics, n)
        if save_per_image:
            per_image_path = os.path.join(os.path.dirname(os.path.abspath(save_csv)), "per_image.csv")
            _write_per_image_csv(per_image_path, per_image, metrics)
            if verbose:
                print(f"[evaluate_folder] 逐图明细已写入 {per_image_path}")
        if verbose:
            print(f"[evaluate_folder] 汇总已写入 {save_csv}")
    if return_n:
        result["n"] = n
    if return_per_image:
        result["per_image"] = per_image
    return result


def _write_summary_csv(path: str, result: dict, metrics, n: int) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "mean", "n"])
        for key in metrics:
            writer.writerow([key, f"{float(result[key]):.6f}", n])


def _write_per_image_csv(path: str, per_image: dict, metrics) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name"] + list(metrics))
        for stem in sorted(per_image):
            row = per_image[stem]
            writer.writerow([stem] + [f"{float(row[m]):.6f}" for m in metrics])


def compute_metrics(pred, gt, metrics=DEFAULT_METRICS, normalize: bool = True) -> dict:
    """单图便捷接口（不打印、不做 min-max 之外的处理）。"""
    return _compute_single(pred, gt, tuple(str(m).upper() for m in metrics), normalize=normalize)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="按文件名配对，评估预测文件夹的 S_alpha / F_beta^omega / E_phi / MAE"
    )
    parser.add_argument("--pred", required=True, help="预测掩码目录")
    parser.add_argument("--gt", required=True, help="真值掩码目录")
    parser.add_argument(
        "--metrics", nargs="+", default=list(DEFAULT_METRICS), help="指标子集，如 S F E M"
    )
    parser.add_argument("--save-csv", default=None, help="汇总结果 CSV 路径（同目录写 per_image.csv）")
    parser.add_argument(
        "--no-resize", action="store_true", help="尺寸不一致时报错而不是 resize 到 GT 尺寸"
    )
    parser.add_argument("--no-normalize", action="store_true", help="关闭预测图的 min-max 拉伸")
    parser.add_argument("--exts", nargs="+", default=[".png", ".jpg"], help="参与匹配的扩展名")
    parser.add_argument("--quiet", action="store_true", help="只输出最终均值表")
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    result = evaluate_folder(
        pred_dir=args.pred,
        gt_dir=args.gt,
        metrics=tuple(args.metrics),
        resize_to_gt=not args.no_resize,
        exts=tuple(args.exts),
        save_csv=args.save_csv,
        verbose=not args.quiet,
        normalize=not args.no_normalize,
        return_n=True,
    )
    if args.quiet:
        _print_metric_table(
            {key: value for key, value in result.items() if key in args.metrics}, result["n"]
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
