# -*- coding: utf-8 -*-
"""DEENet 复现代码的数据管线包（纯 numpy + Pillow，无 cv2 依赖）。

对外接口
--------
- :class:`CODDataset`            伪装目标检测数据集（返回 image / mask / edge / name）
- :func:`list_pairs`             解析目录布局，返回 ``(image, mask, edge_or_None)`` 配对
- :func:`build_edge_from_mask`   由掩码生成边缘图（形态学膨胀 − 腐蚀，可选 1px 细化）
- :func:`build_train_loader`     训练 DataLoader（支持 ``extra_roots`` 联合训练）
- :func:`build_train_validation_loaders` 仅从训练源构造独立训练/验证 DataLoader
- :func:`build_test_loaders`     多个测试集 DataLoader（``{'CAMO': loader, ...}``）
- :func:`build_dataset`          便捷构造 ``CODDataset``
- :data:`DATASET_LAYOUTS`        各数据集官方目录结构说明

说明
----
未安装 torch 时本包仍可正常 ``import``：``CODDataset`` 会返回等价的 numpy 数组，
``build_train_loader`` / ``build_test_loaders`` 会给出明确的 ``RuntimeError``。

子模块采用惰性导入，保证 ``python -m datasets.cod_dataset`` 的输出不出现
runpy 的 ``found in sys.modules`` 警告。
"""

from __future__ import annotations

import importlib

__all__ = [
    "CODDataset",
    "build_edge_from_mask",
    "build_train_loader",
    "build_train_validation_loaders",
    "build_test_loaders",
    "build_dataset",
    "list_pairs",
    "make_fake_dataset",
    "DATASET_LAYOUTS",
    "HAS_TORCH",
]

_EXPORTS = set(__all__)


def __getattr__(name: str):
    if name == "cod_dataset":
        return importlib.import_module(".cod_dataset", __name__)
    if name in _EXPORTS:
        return getattr(importlib.import_module(".cod_dataset", __name__), name)
    raise AttributeError(f"模块 {__name__!r} 没有属性 {name!r}")


def __dir__():
    return sorted(set(globals()) | _EXPORTS)
