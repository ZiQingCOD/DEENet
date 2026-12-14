# -*- coding: utf-8 -*-
"""DEENet 数据管线与评价指标的单元测试。

* 兼容 pytest：``cd code && pytest tests/test_datasets_metrics.py``
* 也可直接运行（不需要 pytest）：``cd code && python tests/test_datasets_metrics.py``
* 无 torch 环境下：metrics / 数据集布局 / 边缘生成相关测试**真跑**，
  只有需要张量的 ``CODDataset`` 断言会被 skip（改用 numpy 回退断言代替）。

覆盖内容
--------
1. ``build_edge_from_mask``：全 0 掩码 → 全 0；实心方块 → 闭合边缘、边缘像素数
   随面积线性增长；``refine=True`` 得到 1px 细化边缘。
2. 指标性质：``pred == gt`` 时 S>0.98 / F>0.99 / E>0.99 / MAE<1e-6；
   ``pred`` 全 0 或全 1 时 MAE 等于前景/背景比例；随机预测的 S 明显更低。
3. 退化情形：GT 全 0、预测全 0/全 1、1×1 图像不产生 nan/inf。
4. ``evaluate_folder`` 端到端：临时目录 3 组 64×64 图，检查返回键、数值范围与 CSV。
5. 距离变换与暴力实现逐像素一致（加权 F 的正确性前提）。
6. 目录布局解析（5 种模式 + 大小写不敏感）。
7. torch 可用时 ``CODDataset`` 真跑一条样本；不可用时断言 numpy 回退与
   loader 的 RuntimeError。
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 让 ``python tests/test_datasets_metrics.py`` 也能 import 到 code/ 下的包
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_HERE)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from datasets import (  # noqa: E402
    DATASET_LAYOUTS,
    HAS_TORCH,
    CODDataset,
    build_dataset,
    build_edge_from_mask,
    build_test_loaders,
    build_train_loader,
    build_train_validation_loaders,
    list_pairs,
)
from metrics import (  # noqa: E402
    e_measure,
    evaluate_arrays,
    evaluate_folder,
    mae,
    s_measure,
    weighted_fmeasure,
)
from metrics.sod_metrics import euclidean_distance_to_fg, main as metrics_cli_main  # noqa: E402

import contextlib


@contextlib.contextmanager
def expect_raises(exc_type):
    """断言代码块抛出指定异常（不依赖 pytest）。"""
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"预期抛出 {exc_type.__name__}，但代码正常返回")


try:  # pragma: no cover - 取决于运行环境
    import pytest

    _HAS_PYTEST = True
except ImportError:  # pragma: no cover
    pytest = None
    _HAS_PYTEST = False


class _SkipTest(Exception):
    """无 pytest 时的 skip 信号。"""


def skip(reason: str):
    """pytest 下用 ``pytest.skip``，否则抛内部异常由 main() 统计。"""
    if _HAS_PYTEST:
        pytest.skip(reason)
    raise _SkipTest(reason)


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


def _make_gt(h: int = 64, w: int = 64, box=(16, 48, 20, 44)) -> np.ndarray:
    """构造 ``uint8`` 0/255 的矩形前景 GT。"""
    gt = np.zeros((h, w), dtype=np.uint8)
    r0, r1, c0, c1 = box
    gt[r0:r1, c0:c1] = 255
    return gt


def _tmpdir() -> str:
    return tempfile.mkdtemp(prefix="deenet_test_")


def _write_gray(path: str, array: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)


def _flood_from_border(free: np.ndarray) -> np.ndarray:
    """从图像边界做 4 连通泛洪（纯 numpy），用于验证边缘是否是闭合曲线。"""
    reached = np.zeros_like(free, dtype=bool)
    reached[0, :] = free[0, :]
    reached[-1, :] = free[-1, :]
    reached[:, 0] |= free[:, 0]
    reached[:, -1] |= free[:, -1]
    for _ in range(free.size):
        padded = np.pad(reached, 1)
        grown = (
            reached
            | padded[0:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, 0:-2]
            | padded[1:-1, 2:]
        ) & free
        if np.array_equal(grown, reached):
            return reached
        reached = grown
    return reached


def _edge_count(mask: np.ndarray, **kwargs) -> int:
    return int((build_edge_from_mask(mask, **kwargs) > 0).sum())


def _pair_layout_dir(root: str, pattern: str, n: int = 3, edge: bool = False) -> None:
    """按指定布局在 ``root`` 下写入 ``n`` 组合成图 + 掩码。"""
    for i in range(n):
        stem = f"img{i:02d}"
        mask = _make_gt(48, 56, (12, 36, 14, 42))
        image = (np.stack([mask] * 3, axis=-1) * 0.6 + 40).astype(np.uint8)
        if pattern == "A":  # root/Imgs/<split> + root/GT/<split>
            img_path = os.path.join(root, "Imgs", "Train", stem + ".jpg")
            gt_path = os.path.join(root, "GT", "Train", stem + ".png")
            edge_path = os.path.join(root, "Edge", "Train", stem + ".png")
        elif pattern == "B":  # root/Imgs + root/GT
            img_path = os.path.join(root, "Imgs", stem + ".jpg")
            gt_path = os.path.join(root, "GT", stem + ".png")
            edge_path = os.path.join(root, "Edge", stem + ".png")
        elif pattern == "C":  # root/<split>/Imgs + root/<split>/GT
            img_path = os.path.join(root, "train", "Imgs", stem + ".jpg")
            gt_path = os.path.join(root, "train", "GT", stem + ".png")
            edge_path = os.path.join(root, "train", "Edge", stem + ".png")
        elif pattern == "D":  # root/<split>/*.jpg + root/<split>/GT
            img_path = os.path.join(root, "train", stem + ".jpg")
            gt_path = os.path.join(root, "train", "GT", stem + ".png")
            edge_path = os.path.join(root, "train", "Edge", stem + ".png")
        elif pattern == "E":  # root/*.jpg + root/GT
            img_path = os.path.join(root, stem + ".jpg")
            gt_path = os.path.join(root, "GT", stem + ".png")
            edge_path = os.path.join(root, "Edge", stem + ".png")
        elif pattern == "CI":  # 大小写不敏感：imgs/ + gt/
            img_path = os.path.join(root, "imgs", stem + ".jpg")
            gt_path = os.path.join(root, "gt", stem + ".png")
            edge_path = os.path.join(root, "edge", stem + ".png")
        else:
            raise ValueError(pattern)
        _write_gray(img_path, image)
        _write_gray(gt_path, mask)
        if edge:
            _write_gray(edge_path, build_edge_from_mask(mask))


# ---------------------------------------------------------------------------
# 1. build_edge_from_mask
# ---------------------------------------------------------------------------


def test_build_edge_from_mask_zero_mask():
    """全 0 掩码 → 全 0 边缘，且 dtype/取值正确。"""
    mask = np.zeros((40, 50), dtype=np.uint8)
    edge = build_edge_from_mask(mask)
    assert edge.shape == mask.shape
    assert edge.dtype == np.uint8
    assert edge.max() == 0
    assert set(np.unique(edge)).issubset({0, 255})

    # 0/1 形式的输入也应可用
    edge01 = build_edge_from_mask(np.zeros((40, 50), dtype=np.uint8), kernel_size=5)
    assert edge01.sum() == 0


def test_build_edge_from_mask_solid_square():
    """实心方块 → 闭合边缘；边缘像素数随面积线性增长。"""
    mask = _make_gt(64, 64, (16, 48, 20, 44))
    edge = build_edge_from_mask(mask, kernel_size=3)
    pixels = edge > 0
    fg = mask > 0

    # (a) 基本形状：边缘非空、取值只有 0/255、全部落在膨胀与腐蚀之间
    assert pixels.any()
    assert set(np.unique(edge)).issubset({0, 255})
    assert not np.any(pixels & ~_dilate_bool(fg, 1))
    assert not np.any(pixels & _erode_bool(fg, 1))

    # (b) 每个边缘像素 8 邻域内同时存在前景与背景 → 是"包围"的轮廓
    padded_fg = np.pad(fg, 1)
    neigh = np.stack(
        [
            padded_fg[dy : dy + fg.shape[0], dx : dx + fg.shape[1]]
            for dy in range(3)
            for dx in range(3)
            if not (dy == 1 and dx == 1)
        ],
        axis=0,
    )
    assert np.all(np.any(neigh, axis=0)[pixels]), "存在没有前景邻居的边缘像素"
    assert np.all(np.any(~neigh, axis=0)[pixels]), "存在没有背景邻居的边缘像素"

    # (c) 闭合性：从边界泛洪无法到达被边缘包围的内部
    free = ~pixels
    reached = _flood_from_border(free)
    interior = fg & ~pixels
    assert interior.any()
    assert not np.any(reached[interior]), "边缘未闭合，背景泛洪渗入目标内部"

    # (d) 内部扫描线上左右各出现一条边缘（3×3 结构元下每侧 2px）
    for row in range(24, 40, 4):
        cols = np.flatnonzero(pixels[row])
        assert cols.size == 4, f"第 {row} 行边缘像素数 {cols.size} != 4"
    for col in range(24, 40, 4):
        rows = np.flatnonzero(pixels[:, col])
        assert rows.size == 4

    # (e) 尺寸为 s 的孤立方块：边缘像素数 = 8s（(s+2)²-(s-2)²），即随面积线性增长
    for side in (10, 20, 30):
        canvas = np.zeros((80, 80), dtype=np.uint8)
        canvas[28 : 28 + side, 28 : 28 + side] = 255
        assert _edge_count(canvas) == 8 * side, f"side={side} 边缘数不符合 8s"

    # (f) n 个互不相连的方块 → 边缘像素数与总面积严格线性
    counts = []
    for n in (1, 2, 3, 4):
        canvas = np.zeros((160, 200), dtype=np.uint8)
        for i in range(n):
            r, c = 10 + (i // 5) * 32, 10 + (i % 5) * 36
            canvas[r : r + 20, c : c + 20] = 255
        counts.append(_edge_count(canvas))
    diffs = np.diff(counts)
    assert np.all(diffs == diffs[0]) and diffs[0] > 0, f"边缘像素数非严格线性：{counts}"
    assert counts == [8 * 20 * n for n in (1, 2, 3, 4)], counts


def _dilate_bool(fg: np.ndarray, r: int) -> np.ndarray:
    out = np.zeros_like(fg)
    padded = np.pad(fg, ((r, r), (r, r)), constant_values=False)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= padded[dy : dy + fg.shape[0], dx : dx + fg.shape[1]]
    return out


def _erode_bool(fg: np.ndarray, r: int) -> np.ndarray:
    out = np.ones_like(fg)
    padded = np.pad(fg, ((r, r), (r, r)), constant_values=True)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out &= padded[dy : dy + fg.shape[0], dx : dx + fg.shape[1]]
    return out


def test_build_edge_from_mask_refine_and_errors():
    """refine=True 的 1px 细化仍然闭合；非法输入报错。"""
    mask = _make_gt(64, 64, (16, 48, 20, 44))
    coarse = build_edge_from_mask(mask, kernel_size=3)
    fine = build_edge_from_mask(mask, kernel_size=3, refine=True)
    assert 0 < int((fine > 0).sum()) < int((coarse > 0).sum())
    assert not np.any(_flood_from_border(~(fine > 0))[mask.astype(bool) & ~(fine > 0)])
    with expect_raises(ValueError):
        build_edge_from_mask(np.zeros((4,), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 2. 指标性质
# ---------------------------------------------------------------------------


def test_mae_extremes():
    """pred 全 0 / 全 1 时 MAE 等于前景 / 背景比例。"""
    gt = _make_gt(64, 64)
    fg_ratio = float((gt > 128).mean())
    bg_ratio = 1.0 - fg_ratio
    zeros = np.zeros((64, 64), dtype=np.uint8)
    ones = np.full((64, 64), 255, dtype=np.uint8)
    assert abs(mae(zeros, gt) - fg_ratio) < 1e-9, (mae(zeros, gt), fg_ratio)
    assert abs(mae(ones, gt) - bg_ratio) < 1e-9, (mae(ones, gt), bg_ratio)
    assert mae(gt.astype(np.float32) / 255.0, gt) < 1e-6
    # 批量输入 [B,H,W] 返回逐图均值
    batch = np.stack([zeros, ones]).astype(np.uint8)
    assert abs(mae(batch, np.stack([gt, gt])) - 0.5) < 1e-9


def test_perfect_prediction_metrics():
    """pred == gt 时 S>0.98、F>0.99、E>0.99、MAE<1e-6。"""
    gt = _make_gt(64, 64)
    pred = gt.astype(np.float64) / 255.0
    s = s_measure(pred, gt)
    f = weighted_fmeasure(pred, gt)
    e = e_measure(pred, gt)
    m = mae(pred, gt)
    print(f"    pred==gt: S={s:.6f} F={f:.6f} E={e:.6f} MAE={m:.2e}")
    assert s > 0.98, s
    assert f > 0.99, f
    assert e > 0.99, e
    assert m < 1e-6, m


def test_random_prediction_lower_s_measure():
    """随机预测的 S 明显低于完美预测；F/E 同样更低。"""
    rng = np.random.default_rng(7)
    gt = _make_gt(64, 64)
    perfect = s_measure(gt.astype(np.float64) / 255.0, gt)
    noise = rng.random((64, 64))
    s_noise = s_measure(noise, gt)
    f_noise = weighted_fmeasure(noise, gt)
    e_noise = e_measure(noise, gt)
    print(f"    随机预测: S={s_noise:.4f}（完美 {perfect:.4f}） F={f_noise:.4f} E={e_noise:.4f}")
    assert s_noise < perfect - 0.05
    assert s_noise < 0.9
    assert f_noise < 0.99
    assert 0.0 <= e_noise <= 1.0 and e_noise < 0.99


def test_weighted_fmeasure_properties():
    """加权 F：完美=1、全 0 预测=0、取值有界。"""
    gt = _make_gt(64, 64)
    perfect = gt.astype(np.float64) / 255.0
    assert abs(weighted_fmeasure(perfect, gt) - 1.0) < 1e-6
    assert weighted_fmeasure(np.zeros((64, 64)), gt) == 0.0
    half = np.zeros((64, 64), dtype=np.float64)
    half[16:32, 20:44] = 0.5
    value = weighted_fmeasure(half, gt)
    assert 0.0 <= value <= 1.0
    # beta 槽位默认 0.3；sweep=True 的"逐阈值取最大"版本也应落在 [0,1]
    sweep = weighted_fmeasure(half, gt, sweep=True, num_thresholds=64)
    assert 0.0 <= sweep <= 1.0


def test_e_measure_perfect_equals_one():
    """e_measure(pred==gt) 必须严格等于 1.0（误差 <1e-9），不再出现 1.000244。"""
    gt = _make_gt(64, 64)
    pred = gt.astype(np.float64) / 255.0
    value = e_measure(pred, gt)
    print(f"    e_measure(g, g) = {value!r}   |v-1| = {abs(value - 1.0):.2e}")
    assert abs(value - 1.0) < 1e-9, value
    assert value <= 1.0 + 1e-12

    # adaptive 口径同样为 1
    assert abs(e_measure(pred, gt, adaptive=True) - 1.0) < 1e-9
    # 多尺寸/批量
    for hw in (1, 8, 33, 96):
        g = _make_gt(hw, hw, (hw // 4, max(hw // 4 + 1, 3 * hw // 4), hw // 4, max(hw // 4 + 1, 3 * hw // 4)))
        v = e_measure(g.astype(np.float64) / 255.0, g)
        assert abs(v - 1.0) < 1e-9, (hw, v)
    batch = np.stack([pred, pred])
    gts = np.stack([gt, gt])
    assert abs(e_measure(batch, gts) - 1.0) < 1e-9


def test_degenerate_cases_finite():
    """GT 全 0 / 预测全 0 / 全 1 / 1×1 图像：不产生 nan/inf，且落在 [0,1]。"""
    zeros = np.zeros((32, 32), dtype=np.uint8)
    ones = np.full((32, 32), 255, dtype=np.uint8)
    rng = np.random.default_rng(3)
    soft = rng.random((32, 32))

    cases = [
        ("GT 全 0 + 预测全 0", zeros, zeros),
        ("GT 全 0 + 预测全 1", ones, zeros),
        ("GT 全 0 + 软预测", soft, zeros),
        ("GT 全 1 + 预测全 0", zeros, ones),
        ("GT 全 1 + 预测全 1", ones, ones),
        ("GT 全 1 + 软预测", soft, ones),
        ("单像素", np.array([[255]], dtype=np.uint8), np.array([[255]], dtype=np.uint8)),
        ("单像素全 0", np.zeros((1, 1), dtype=np.uint8), np.zeros((1, 1), dtype=np.uint8)),
    ]
    for label, pred, gt in cases:
        values = {
            "S": s_measure(pred, gt),
            "F": weighted_fmeasure(pred, gt),
            "E": e_measure(pred, gt),
            "M": mae(pred, gt),
        }
        for key, val in values.items():
            assert np.isfinite(val), f"{label} 的 {key} 不是有限值：{val}"
            assert -1e-12 <= val <= 1.0 + 1e-12, f"{label} 的 {key} 越界：{val}"
        print(f"    {label:<16s} S={values['S']:.4f} F={values['F']:.4f} E={values['E']:.4f} M={values['M']:.4f}")

    # GT 全 0 时的显式约定
    assert abs(e_measure(zeros, zeros) - 1.0) < 1e-9
    assert abs(e_measure(ones, zeros) - 0.0) < 1e-9
    assert abs(s_measure(zeros, zeros) - 1.0) < 1e-9


def test_evaluate_arrays_keys():
    """evaluate_arrays 默认只返回四个指标键；per_image / n 为可选。"""
    gt = _make_gt(48, 48)
    preds = [gt.astype(np.float64) / 255.0, np.zeros((48, 48))]
    gts = [gt, gt]
    result = evaluate_arrays(preds, gts, verbose=False)
    print(f"    evaluate_arrays(...).keys() = {sorted(result.keys())}")
    assert set(result.keys()) == {"S", "F", "E", "M"}, result.keys()
    assert all(0.0 <= result[key] <= 1.0 for key in result)
    assert abs(result["S"] - (s_measure(preds[0], gts[0]) + s_measure(preds[1], gts[1])) / 2) < 1e-9

    with_detail = evaluate_arrays(preds, gts, verbose=False, return_per_image=True, return_n=True)
    assert set(with_detail.keys()) == {"S", "F", "E", "M", "n", "per_image"}
    assert with_detail["n"] == 2 and len(with_detail["per_image"]) == 2
    # 只请求部分指标
    partial = evaluate_arrays(preds, gts, metrics=("S", "M"), verbose=False)
    assert set(partial.keys()) == {"S", "M"}


# ---------------------------------------------------------------------------
# 3. 距离变换正确性（加权 F 的前提）
# ---------------------------------------------------------------------------


def test_edt_matches_bruteforce():
    """欧氏距离变换与暴力最近邻搜索一致（距离与源点都校验）。"""
    rng = np.random.default_rng(11)
    for shape, density in [((24, 20), 0.05), ((24, 20), 0.3), ((17, 31), 0.1), ((9, 9), 0.6)]:
        fg = rng.random(shape) < density
        if not fg.any():
            fg[0, 0] = True
        dist, sy, sx = euclidean_distance_to_fg(fg)
        fg_idx = np.argwhere(fg)
        ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]]
        best = np.full(shape, np.inf)
        for r, c in fg_idx:
            best = np.minimum(best, np.hypot(ys - r, xs - c))
        assert np.allclose(dist, best, atol=1e-9), np.abs(dist - best).max()
        assert np.all(fg[sy, sx]), "源点必须落在前景上"
        assert np.allclose(np.hypot(ys - sy, xs - sx), dist, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. evaluate_folder / CLI 端到端
# ---------------------------------------------------------------------------


def test_evaluate_folder_end_to_end():
    """临时目录造 3 组 64×64 图，检查返回 dict、数值范围、CSV 写出。"""
    root = _tmpdir()
    try:
        pred_dir = os.path.join(root, "pred")
        gt_dir = os.path.join(root, "gt")
        rng = np.random.default_rng(21)
        for i in range(3):
            gt = _make_gt(64, 64, (8 + 4 * i, 40 + 4 * i, 10, 50))
            _write_gray(os.path.join(gt_dir, f"case{i}.png"), gt)
            if i == 0:
                pred = gt.copy()  # 完美预测
            elif i == 1:
                pred = (rng.random((64, 64)) * 255).astype(np.uint8)  # 随机预测
            else:
                pred = np.roll(gt, 6, axis=1)  # 偏移预测，尺寸仍一致
            _write_gray(os.path.join(pred_dir, f"case{i}.png"), pred)
        csv_path = os.path.join(root, "out", "summary.csv")
        result = evaluate_folder(pred_dir, gt_dir, save_csv=csv_path, verbose=False)
        print(f"    evaluate_folder 返回键 = {sorted(result.keys())}")
        print(f"    数值：{ {k: round(v, 4) for k, v in result.items()} }")
        assert set(result.keys()) == {"S", "F", "E", "M"}, result.keys()
        for key, value in result.items():
            assert np.isfinite(value)
            assert 0.0 <= value <= 1.0, (key, value)
        # 完美 + 随机 + 平移 → S 应该在 (0, 1) 之间且合理
        assert 0.2 < result["S"] < 1.0
        assert 0.0 < result["M"] < 0.6

        assert os.path.isfile(csv_path), "汇总 CSV 未写出"
        with open(csv_path, "r", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["metric", "mean", "n"]
        assert [row[0] for row in rows[1:]] == ["S", "F", "E", "M"]
        assert all(row[2] == "3" for row in rows[1:])
        per_image = os.path.join(os.path.dirname(csv_path), "per_image.csv")
        assert os.path.isfile(per_image)
        with open(per_image, "r", encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        assert header == ["name", "S", "F", "E", "M"]

        # 尺寸不一致时自动 resize 到 GT 尺寸
        small_dir = os.path.join(root, "pred_small")
        for i in range(3):
            _write_gray(os.path.join(small_dir, f"case{i}.png"), np.zeros((32, 32), dtype=np.uint8))
        resized = evaluate_folder(small_dir, gt_dir, verbose=False)
        assert set(resized.keys()) == {"S", "F", "E", "M"}

        # 只用部分指标 + return_n
        partial = evaluate_folder(pred_dir, gt_dir, metrics=("S", "M"), verbose=False, return_n=True)
        assert set(partial.keys()) == {"S", "M", "n"} and partial["n"] == 3

        # 缺失配对：GT 多一个文件 → 只评估 3 对，不报错
        _write_gray(os.path.join(gt_dir, "case9.png"), _make_gt(64, 64))
        again = evaluate_folder(pred_dir, gt_dir, verbose=False)
        assert set(again.keys()) == {"S", "F", "E", "M"}

        # CLI 入口
        cli_csv = os.path.join(root, "cli", "summary.csv")
        code = metrics_cli_main(["--pred", pred_dir, "--gt", gt_dir, "--save-csv", cli_csv, "--quiet"])
        assert code == 0 and os.path.isfile(cli_csv)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. 目录布局解析
# ---------------------------------------------------------------------------


def test_list_pairs_layouts():
    """5 种官方布局 + 大小写不敏感目录都能解析出配对。"""
    assert set(DATASET_LAYOUTS) >= {"CAMO", "COD10K", "NC4K"}
    for pattern in ("A", "B", "C", "D", "E", "CI"):
        root = _tmpdir()
        try:
            _pair_layout_dir(root, pattern, n=3, edge=True)
            pairs = list_pairs(root, "train")
            assert len(pairs) == 3, (pattern, len(pairs))
            for image_path, mask_path, edge_path in pairs:
                assert os.path.isfile(image_path) and os.path.isfile(mask_path)
                assert edge_path is not None and os.path.isfile(edge_path), (
                    f"布局 {pattern} 未识别预计算边缘：{edge_path}"
                )
                assert os.path.splitext(os.path.basename(image_path))[0] == os.path.splitext(
                    os.path.basename(mask_path)
                )[0]
            print(f"    布局 {pattern}: {len(pairs)} 组配对，边缘目录已识别")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    # 没有 Edge 目录时 edge 为 None（由掩码现算）
    root = _tmpdir()
    try:
        _pair_layout_dir(root, "B", n=2, edge=False)
        pairs = list_pairs(root, "train")
        assert len(pairs) == 2 and all(edge is None for _, _, edge in pairs)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    # 目录不存在时报错
    with expect_raises(FileNotFoundError):
        list_pairs(os.path.join(_tmpdir(), "not_exist"), "train")


# ---------------------------------------------------------------------------
# 6. CODDataset
# ---------------------------------------------------------------------------


def _make_dataset_root(n_train: int = 2, n_test: int = 1) -> str:
    root = _tmpdir()
    for split, n in (("Train", n_train), ("Test", n_test)):
        for i in range(n):
            mask = _make_gt(48, 56, (10, 38, 12, 44))
            image = (np.stack([mask] * 3, axis=-1) * 0.5 + 60).astype(np.uint8)
            _write_gray(os.path.join(root, "Imgs", split, f"{split.lower()}_{i}.jpg"), image)
            _write_gray(os.path.join(root, "GT", split, f"{split.lower()}_{i}.png"), mask)
    return root


def test_cod_dataset_numpy_fallback():
    """无 torch 时 CODDataset 返回 numpy 数组，形状/取值仍然正确。"""
    root = _make_dataset_root()
    try:
        dataset = CODDataset(root, split="test", size=352)
        assert len(dataset) == 1
        sample = dataset[0]
        assert set(sample.keys()) == {"image", "mask", "edge", "name"}
        raw = (sample["image"], sample["mask"], sample["edge"])
        if HAS_TORCH:  # torch 环境下 CODDataset 返回张量，先转 numpy 再校验数值
            import torch

            for arr in raw:
                assert isinstance(arr, torch.Tensor), type(arr)
                assert arr.dtype == torch.float32
        else:
            for arr in raw:
                assert isinstance(arr, np.ndarray), type(arr)
                assert arr.dtype == np.float32
        image, mask, edge = [a.detach().cpu().numpy() if HAS_TORCH else a for a in raw]
        assert image.shape == (3, 352, 352)
        assert mask.shape == (1, 352, 352)
        assert edge.shape == (1, 352, 352)
        assert set(np.unique(mask)).issubset({0.0, 1.0})
        assert set(np.unique(edge)).issubset({0.0, 1.0})
        assert np.isfinite(image).all()
        assert sample["name"] == "test_0"

        # 训练增强后形状不变
        train_set = CODDataset(root, split="train", size=352, augment=True)
        aug = train_set[0]
        assert tuple(aug["image"].shape) == (3, 352, 352)
        assert tuple(aug["mask"].shape) == (1, 352, 352)
        assert set(np.unique(aug["mask"])).issubset({0.0, 1.0})

        # size=None 保持原分辨率
        raw = CODDataset(root, split="train", size=None)
        assert tuple(raw[0]["image"].shape) == (3, 48, 56)

        # build_dataset 便捷函数
        built = build_dataset(root, split="train", size=64, augment=False)
        assert isinstance(built, CODDataset) and len(built) == 2
        assert tuple(built[0]["image"].shape) == (3, 64, 64)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_augmentation_syncs_mask_and_edge():
    """增强时 image / mask / edge 三者同步：增强后的边缘仍贴着增强后掩码的轮廓。

    做法：用带预计算 Edge 的布局，``augment=True`` 取若干样本，把其中的 edge 与
    "由同一张增强后 mask 现算的边缘" 比距离（翻转/旋转/缩放裁剪应同时作用于三者）。
    """
    root = _tmpdir()
    try:
        _pair_layout_dir(root, "A", n=4, edge=True)
        for index in range(4):
            dataset = CODDataset(root, split="train", size=128, augment=True)
            sample = dataset[index]
            mask = np.asarray(sample["mask"])[0] > 0.5
            edge = np.asarray(sample["edge"])[0] > 0.5
            ref = build_edge_from_mask((mask.astype(np.uint8) * 255)) > 0
            assert edge.any() and ref.any(), "增强后边缘/掩码为空，无法校验同步性"
            dist, _, _ = euclidean_distance_to_fg(ref)
            values = dist[edge]
            ys, xs = np.nonzero(edge)
            ys_ref, xs_ref = np.nonzero(ref)
            centroid_shift = float(np.hypot(ys.mean() - ys_ref.mean(), xs.mean() - xs_ref.mean()))
            print(
                f"    样本 {index}: edge→mask轮廓 平均距离 {values.mean():.2f}px "
                f"(p90 {np.percentile(values, 90):.1f}px)，质心偏移 {centroid_shift:.2f}px"
            )
            assert values.mean() < 2.5, "边缘与掩码轮廓偏移过大，几何变换可能未同步"
            assert np.percentile(values, 90) <= 4.0
            assert centroid_shift < 2.0
            assert set(np.unique(sample["mask"])).issubset({0.0, 1.0})
            assert set(np.unique(sample["edge"])).issubset({0.0, 1.0})
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_augmentation_changes_across_epochs():
    """同一图像应随 epoch 重新增强，同时在固定 epoch 内保持可复现。"""
    root = _tmpdir()
    try:
        _pair_layout_dir(root, "A", n=4, edge=True)
        dataset = CODDataset(root, split="train", size=96, augment=True, seed=17)
        dataset.set_epoch(0)
        epoch0 = [np.asarray(dataset[i]["image"], dtype=np.float32).copy() for i in range(4)]
        dataset.set_epoch(0)
        epoch0_repeat = [np.asarray(dataset[i]["image"], dtype=np.float32) for i in range(4)]
        dataset.set_epoch(1)
        epoch1 = [np.asarray(dataset[i]["image"], dtype=np.float32) for i in range(4)]
        assert all(np.array_equal(a, b) for a, b in zip(epoch0, epoch0_repeat))
        assert any(not np.array_equal(a, b) for a, b in zip(epoch0, epoch1))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cod_dataset_torch_sample():
    """torch 可用时真跑一条样本：形状 / 值域 / mask∈{0,1}；否则 skip。"""
    if not HAS_TORCH:
        skip("未安装 torch，跳过基于张量的 CODDataset 断言（numpy 回退已在其它用例覆盖）")
    root = _make_dataset_root(n_train=2, n_test=1)
    try:
        import torch

        dataset = CODDataset(root, split="test", size=352)
        sample = dataset[0]
        image, mask, edge = sample["image"], sample["mask"], sample["edge"]
        assert isinstance(image, torch.Tensor) and image.dtype == torch.float32
        assert tuple(image.shape) == (3, 352, 352)
        assert tuple(mask.shape) == (1, 352, 352)
        assert tuple(edge.shape) == (1, 352, 352)
        assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
        assert set(torch.unique(edge).tolist()).issubset({0.0, 1.0})
        assert torch.isfinite(image).all()
        loader = build_train_loader(root, size=352, batch_size=2, num_workers=0, augment=False)
        batch = next(iter(loader))
        assert tuple(batch["image"].shape) == (2, 3, 352, 352)
        assert len(batch["name"]) == 2
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_builders_behaviour():
    """loader 构建函数：无 torch 时明确报错；torch 存在时 extra_roots 合并、空 cfg 跳过。"""
    root = _make_dataset_root(n_train=2, n_test=1)
    extra = _make_dataset_root(n_train=3, n_test=1)
    try:
        if HAS_TORCH:
            loader = build_train_loader(
                root, size=64, batch_size=2, num_workers=0, augment=False, extra_roots=[extra]
            )
            assert len(loader.dataset) == 5, len(loader.dataset)
            loaders = build_test_loaders(
                {"cam": {"root": root}, "nope": {"root": "/tmp/not_here"}}, num_workers=0, size=64
            )
            assert "CAMO" in loaders and "NOPE" not in loaders
            batch = next(iter(loaders["CAMO"]))
            assert "name" in batch and tuple(batch["mask"].shape[1:]) == (1, 64, 64)
            assert build_test_loaders({}, num_workers=0) == {}
        else:
            for func, kwargs in (
                (build_train_loader, dict(root=root)),
                (build_test_loaders, dict(cfg={"cam": {"root": root}})),
            ):
                try:
                    func(**kwargs)
                except RuntimeError as exc:
                    assert "torch" in str(exc)
                else:  # pragma: no cover
                    raise AssertionError(f"{func.__name__} 在无 torch 时应抛 RuntimeError")
            assert build_test_loaders({}, num_workers=0) == {}
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(extra, ignore_errors=True)


def test_train_validation_holdout_is_disjoint():
    """The holdout is deterministic, disjoint, and never consults test files."""
    root = _make_dataset_root(n_train=10, n_test=1)
    try:
        if not HAS_TORCH:
            skip("未安装 torch，跳过 train/validation DataLoader 划分")
        train_loader, val_loader = build_train_validation_loaders(
            root,
            size=64,
            batch_size=2,
            num_workers=0,
            validation_fraction=0.2,
            validation_seed=7,
        )
        train_names = {
            name
            for batch in train_loader
            for name in list(batch["name"])
        }
        val_names = {
            name
            for batch in val_loader
            for name in list(batch["name"])
        }
        assert len(train_names) == 8
        assert len(val_names) == 2
        assert train_names.isdisjoint(val_names)
        assert all(name.startswith("train_") for name in train_names | val_names)

        train_loader_2, val_loader_2 = build_train_validation_loaders(
            root,
            size=64,
            batch_size=2,
            num_workers=0,
            validation_fraction=0.2,
            validation_seed=7,
        )
        train_names_2 = {
            name
            for batch in train_loader_2
            for name in list(batch["name"])
        }
        val_names_2 = {
            name
            for batch in val_loader_2
            for name in list(batch["name"])
        }
        assert train_names == train_names_2
        assert val_names == val_names_2
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 直接运行入口（无 pytest 时的简易 runner）
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    print("=" * 78)
    print(
        f"运行 {len(tests)} 个测试"
        f"（pytest={_HAS_PYTEST}, torch={HAS_TORCH}, python={sys.version.split()[0]}）"
    )
    print("=" * 78)
    passed = failed = skipped = 0
    failures = []
    t_start = time.time()
    for name, func in tests:
        t0 = time.time()
        try:
            func()
        except _SkipTest as exc:
            skipped += 1
            print(f"[SKIP] {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            failures.append((name, exc))
            print(f"[FAIL] {name}: {exc.__class__.__name__}: {exc}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"[PASS] {name}  ({time.time() - t0:.2f}s)")
    total = time.time() - t_start
    print("-" * 78)
    print(f"总计 {len(tests)}：通过 {passed}，跳过 {skipped}，失败 {failed}，用时 {total:.2f}s")
    if failures:
        print("失败用例：")
        for name, exc in failures:
            print(f"  - {name}: {exc.__class__.__name__}: {exc}")
    print("=" * 78)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
