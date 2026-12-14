# -*- coding: utf-8 -*-
"""DEENet 复现代码的评价指标包（纯 numpy + Pillow 实现）。

对外接口
--------
- :func:`mae`              平均绝对误差
- :func:`s_measure`        S_α 结构相似度
- :func:`weighted_fmeasure` 加权 F_β^ω（β=0.3）
- :func:`e_measure`        E_φ 增强对齐度
- :func:`evaluate_arrays`  数组级批量评估
- :func:`evaluate_folder`  文件夹级评估（按 stem 配对，可写 CSV）
- :data:`METRIC_NAMES`     指标短键 → 论文表格列名（Salpha / Fbeta_w / Ephi / MAE）

命令行::

    python -m metrics.sod_metrics --pred PRED_DIR --gt GT_DIR --save-csv out.csv

实现说明：为让 ``python -m metrics.sod_metrics`` 的输出保持干净（避免 runpy 的
``found in sys.modules`` 警告），子模块用模块级 ``__getattr__`` 惰性导入；
``from metrics import mae`` 与 ``metrics.mae`` 两种写法都正常。
"""

from __future__ import annotations

import importlib

__all__ = [
    "mae",
    "s_measure",
    "weighted_fmeasure",
    "e_measure",
    "evaluate_folder",
    "evaluate_arrays",
    "compute_metrics",
    "euclidean_distance_to_fg",
    "METRIC_NAMES",
    "METRIC_DESCRIPTIONS",
    "DEFAULT_METRICS",
]

_EXPORTS = set(__all__)


def __getattr__(name: str):
    if name == "sod_metrics":
        return importlib.import_module(".sod_metrics", __name__)
    if name in _EXPORTS:
        return getattr(importlib.import_module(".sod_metrics", __name__), name)
    raise AttributeError(f"模块 {__name__!r} 没有属性 {name!r}")


def __dir__():
    return sorted(set(globals()) | _EXPORTS)
