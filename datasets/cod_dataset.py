# -*- coding: utf-8 -*-
"""DEENet 复现代码：伪装目标检测（COD）数据管线。

特性
----
* **纯 numpy + Pillow**，不依赖 cv2 / scipy / torchvision。
* ``import`` 阶段不强依赖 torch：未安装 torch 时数据集依然可导入、可枚举、
  可返回 numpy 数组（仅供自检/调试），安装 torch 后自动返回 ``FloatTensor``。
* 数据增强（仅训练）严格同步 image / mask / edge：随机水平翻转、垂直翻转、
  ±10° 旋转、随机缩放裁剪到 ``size``，颜色抖动只作用于 image。
* 边缘真值：优先读取数据集自带的 ``Edge`` 目录；否则由掩码用形态学
  "膨胀 − 腐蚀" 现算（可选 1px 细化）。

支持的目录布局（见 :data:`DATASET_LAYOUTS`）
--------------------------------------------
1. ``root/Imgs/{Train,Test}/*.jpg`` + ``root/GT/{Train,Test}/*.png``   （CAMO、COD10K）
2. ``root/Imgs/*.jpg`` + ``root/GT/*.png``                              （NC4K）
3. ``root/{split}/Imgs/*.jpg`` + ``root/{split}/GT/*.png``              （按 split 分目录）
4. ``root/{split}/*.jpg`` + ``root/{split}/GT/*.png``                   （图片直接在 split 目录下）
5. ``root/*.jpg`` + ``root/GT/*.png``                                   （root 是叶子目录）
目录名大小写不敏感（``Imgs`` / ``imgs`` / ``Images``、``GT`` / ``gt`` / ``Masks`` 均可）。

命令行自检
----------
::

    # 在临时目录造一份合成数据
    python -m datasets.cod_dataset --root /tmp/fake_cod --make-fake --self-test

    # 对已有数据集做一次自检（打印 shape/dtype/取值范围）
    python -m datasets.cod_dataset --root /data/COD/CAMO --self-test --split test
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import warnings
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# torch 可选依赖：缺失时数据集仍可导入（返回 numpy 数组），只是不能构建 DataLoader
# ---------------------------------------------------------------------------

try:  # pragma: no cover - 取决于运行环境
    import torch
    from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    ConcatDataset = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Subset = None  # type: ignore[assignment]
    HAS_TORCH = False

    class Dataset:  # type: ignore[no-redef]
        """无 torch 环境下的占位基类，仅用于维持继承关系，不参与运行。

        :class:`CODDataset` 自身实现了 ``__len__`` / ``__getitem__``，因此这里的空
        基类不会影响任何功能；类体只有 docstring 是合法的 Python 写法。
        """

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MASK_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_SPLIT_ALIASES = {
    "train": ("Train", "train", "TRAIN", "Tr", "tr", "TR", "training", "Training"),
    "test": ("Test", "test", "TEST", "Te", "te", "TE", "testing", "Testing"),
    "val": ("Val", "val", "VAL", "Valid", "valid", "Validation", "validation"),
    "trainval": ("TrainVal", "trainval", "Trainval", "TRAINVAL"),
}

_IMG_DIR_NAMES = (
    "Imgs",
    "imgs",
    "Images",
    "images",
    "Image",
    "image",
    "JPEGImages",
    "jpegimages",
    "img",
    "Img",
)
_GT_DIR_NAMES = (
    "GT",
    "gt",
    "GTs",
    "gts",
    "Masks",
    "masks",
    "Mask",
    "mask",
    "Annotations",
    "annotations",
    "ground_truth",
    "GroundTruth",
)
_EDGE_DIR_NAMES = ("Edge", "edge", "Edges", "edges", "EdgeMaps", "edge_maps", "boundary", "Boundary")

#: 各数据集官方目录结构说明（供 README / 文档引用）
DATASET_LAYOUTS = {
    "CAMO": {
        "official": "datasets/CAMO/{Imgs,GT}/{Train,Test}",
        "train": "root/Imgs/Train/*.jpg  <->  root/GT/Train/*.png",
        "test": "root/Imgs/Test/*.jpg   <->  root/GT/Test/*.png",
        "counts": {"train": 1000, "test": 250},
        "notes": (
            "CAMO 官方共 1250 张（1000 训练 / 250 测试），jpg 图像 + png 掩码；"
            "图像与掩码同 stem，掩码为 0/255 单通道。原始数据无边缘标注，"
            "边缘图由 build_edge_from_mask 依据掩码现算。"
        ),
    },
    "COD10K": {
        "official": "datasets/COD10K/{Imgs,GT}/{Train,Test}",
        "train": "root/Imgs/Train/*.jpg  <->  root/GT/Train/*.png",
        "test": "root/Imgs/Test/*.jpg   <->  root/GT/Test/*.png",
        "counts": {"train": 3040, "test": 2026},
        "notes": (
            "COD10K 官方共 5066 张图像（3040 训练 / 2026 测试），"
            "含 5 个大类 / 78 个子类的类别标注文件；本管线不使用类别标签。"
        ),
    },
    "NC4K": {
        "official": "datasets/NC4K/{Imgs,GT}",
        "train": "（NC4K 仅提供测试集，通常与 CAMO-Train + COD10K-Train 联合训练）",
        "test": "root/Imgs/*.jpg  <->  root/GT/*.png",
        "counts": {"train": 0, "test": 4121},
        "notes": "NC4K 共 4121 张测试图，扁平布局（无 Train/Test 子目录）。",
    },
    "_patterns": {
        "A": "root/Imgs/{split}  + root/GT/{split}   （CAMO / COD10K）",
        "B": "root/Imgs          + root/GT           （NC4K）",
        "C": "root/{split}/Imgs  + root/{split}/GT   （按 split 分目录）",
        "D": "root/{split}       + root/{split}/GT   （图片直接在 split 目录）",
        "E": "root               + root/GT           （root 即叶子目录）",
        "edge": "root/Edge/{split}、root/Edge、root/{split}/Edge 若存在则使用预计算边缘",
    },
}

_WARNED_NUMPY_FALLBACK = False


# ---------------------------------------------------------------------------
# 路径与布局解析
# ---------------------------------------------------------------------------


def _norm_split(split: str) -> str:
    """split 归一化：小写，``Train`` / ``tr`` 也识别为 ``train``。"""
    key = str(split).strip().lower()
    if key in ("tr", "training"):
        return "train"
    if key in ("te", "testing"):
        return "test"
    if key in ("valid", "validation"):
        return "val"
    return key


def _split_dir_names(split: str) -> Tuple[str, ...]:
    key = _norm_split(split)
    return _SPLIT_ALIASES.get(key, (split, str(split).capitalize(), str(split).upper()))


def _is_dir(path: Optional[str]) -> bool:
    return bool(path) and os.path.isdir(path)


def _ci_child(base: str, name: str) -> Optional[str]:
    """大小写不敏感地在 ``base`` 下查找名为 ``name`` 的子目录。"""
    if not _is_dir(base):
        return None
    try:
        entries = os.listdir(base)
    except OSError:
        return None
    if name in entries and os.path.isdir(os.path.join(base, name)):
        return os.path.join(base, name)
    low = name.lower()
    for entry in entries:
        if entry.lower() == low and os.path.isdir(os.path.join(base, entry)):
            return os.path.join(base, entry)
    return None


def _ci_children(base: str, names: Iterable[str]) -> List[str]:
    """按 ``names`` 顺序返回 ``base`` 下命中的子目录（去重、大小写不敏感）。"""
    found: List[str] = []
    for name in names:
        path = _ci_child(base, name)
        if path and path not in found:
            found.append(path)
    return found


def _image_paths(folder: Optional[str], exts: Sequence[str] = IMAGE_EXTS) -> List[str]:
    """列出目录下的图片文件（不递归，扩展名不区分大小写）。"""
    if not _is_dir(folder):
        return []
    lower = tuple(e.lower() for e in exts)
    out = []
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    for name in names:
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in lower:
            out.append(path)
    return out


def _index_by_stem(folder: Optional[str], exts: Sequence[str]) -> dict:
    index = {}
    for path in _image_paths(folder, exts):
        stem = os.path.splitext(os.path.basename(path))[0]
        index.setdefault(stem, path)
    return index


def _mask_candidates(root: str, image_dir: str, split: str) -> List[str]:
    """给定图像目录，按优先级给出可能的掩码目录。"""
    names = _split_dir_names(split)
    parent = os.path.dirname(image_dir.rstrip(os.sep))
    cands: List[str] = []

    def add(path: Optional[str]) -> None:
        if path and path not in cands:
            cands.append(path)

    # 1) 与图像目录同级的 GT（例如 root/Imgs/Train -> root/GT/Train）
    for gt_name in _GT_DIR_NAMES:
        gt_dir = _ci_child(parent, gt_name) if parent else None
        if gt_dir:
            for name in names:
                add(_ci_child(gt_dir, name))
            add(gt_dir)
    # 2) 图像目录内部再套一层 GT（例如 root/Train/Imgs -> root/Train/GT）
    for gt_name in _GT_DIR_NAMES:
        add(_ci_child(image_dir, gt_name))
    # 3) root/GT/<split> 与 root/GT
    for gt_name in _GT_DIR_NAMES:
        gt_dir = _ci_child(root, gt_name)
        if gt_dir:
            for name in names:
                add(_ci_child(gt_dir, name))
            add(gt_dir)
    # 4) root/<split>/GT
    for name in names:
        split_dir = _ci_child(root, name)
        if split_dir:
            for gt_name in _GT_DIR_NAMES:
                add(_ci_child(split_dir, gt_name))
    return cands


def _image_dir_candidates(root: str, split: str) -> List[str]:
    """按优先级给出可能的图像目录。"""
    names = _split_dir_names(split)
    cands: List[str] = []

    def add(path: Optional[str]) -> None:
        if path and path not in cands:
            cands.append(path)

    # 1) root/Imgs/<split>，2) root/Imgs
    for img_root in _ci_children(root, _IMG_DIR_NAMES):
        for name in names:
            add(_ci_child(img_root, name))
        add(img_root)
    # 3) root/<split>/Imgs，4) root/<split>
    for name in names:
        split_dir = _ci_child(root, name)
        if split_dir:
            for img_dir in _ci_children(split_dir, _IMG_DIR_NAMES):
                add(img_dir)
            add(split_dir)
    # 5) root 本身（叶子目录）
    add(root)
    return cands


def _resolve_split_dirs(root: str, split: str) -> Tuple[str, str]:
    """解析出 ``(图像目录, 掩码目录)``；找不到时抛出 ``FileNotFoundError``。"""
    root = os.path.abspath(root)
    if not _is_dir(root):
        raise FileNotFoundError(f"数据集目录不存在：{root}")
    tried = []
    for image_dir in _image_dir_candidates(root, split):
        if not _image_paths(image_dir):
            tried.append(f"{image_dir}（无图片）")
            continue
        for mask_dir in _mask_candidates(root, image_dir, split):
            if _image_paths(mask_dir, MASK_EXTS):
                return image_dir, mask_dir
        tried.append(f"{image_dir}（未找到配套 GT 目录）")
    detail = "\n  ".join(tried) if tried else "（无候选目录）"
    raise FileNotFoundError(
        f"无法在 {root} 中解析 split='{split}' 的图像/掩码目录，已尝试：\n  {detail}\n"
        "请参考 DATASET_LAYOUTS 中的目录布局。"
    )


def _resolve_edge_dir(root: str, split: str, image_dir: str) -> Optional[str]:
    """查找预计算边缘目录（存在且有图像时返回路径）。"""
    names = _split_dir_names(split)
    parent = os.path.dirname(image_dir.rstrip(os.sep))
    cands: List[str] = []
    for base in (root, parent, image_dir):
        for edge_name in _EDGE_DIR_NAMES:
            edge_dir = _ci_child(base, edge_name)
            if not edge_dir:
                continue
            for name in names:
                sub = _ci_child(edge_dir, name)
                if sub:
                    cands.append(sub)
            cands.append(edge_dir)
    for cand in cands:
        if _image_paths(cand, MASK_EXTS):
            return cand
    return None


def list_pairs(root: str, split: str = "train") -> List[Tuple[str, str, Optional[str]]]:
    """返回 ``[(image_path, mask_path, edge_path_or_None), ...]``，按 stem 配对。

    参数
    ----
    root : str
        数据集根目录（如 ``/data/COD/CAMO``）。
    split : str
        ``'train'`` / ``'test'``（大小写、``Train`` / ``Tr`` 等等价写法均可）。

    说明
    ----
    * 兼容 ``root/Imgs[/<split>]`` + ``root/GT[/<split>]``、``root/<split>/Imgs`` +
      ``root/<split>/GT``、扁平 ``root/Imgs`` + ``root/GT`` 等布局；
    * 若存在 ``root/Edge[/<split>]``（或 ``Edge`` 与图像目录同级），则第三项返回其路径，
      否则返回 ``None``，由 :class:`CODDataset` 依据掩码现算边缘。
    """
    image_dir, mask_dir = _resolve_split_dirs(root, split)
    edge_dir = _resolve_edge_dir(os.path.abspath(root), split, image_dir)
    mask_index = _index_by_stem(mask_dir, MASK_EXTS)
    edge_index = _index_by_stem(edge_dir, MASK_EXTS) if edge_dir else {}
    pairs: List[Tuple[str, str, Optional[str]]] = []
    for image_path in _image_paths(image_dir):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        mask_path = mask_index.get(stem)
        if mask_path is None:
            continue
        pairs.append((image_path, mask_path, edge_index.get(stem)))
    pairs.sort(key=lambda item: item[0])
    return pairs


# ---------------------------------------------------------------------------
# 边缘生成：形态学膨胀 − 腐蚀（可选细化）
# ---------------------------------------------------------------------------


def _morph(fg: np.ndarray, radius: int, dilate: bool) -> np.ndarray:
    """方形结构元的膨胀 / 腐蚀（纯 numpy，移位或运算）。"""
    h, w = fg.shape
    pad = int(radius)
    padded = np.pad(fg, ((pad, pad), (pad, pad)), mode="constant", constant_values=not dilate)
    out = np.zeros_like(fg) if dilate else np.ones_like(fg)
    size = 2 * pad + 1
    for dy in range(size):
        for dx in range(size):
            window = padded[dy : dy + h, dx : dx + w]
            if dilate:
                out |= window
            else:
                out &= window
    return out


def _zhang_suen_thin(binary: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """Zhang-Suen 细化，把 2~3px 宽的边缘压缩到 1px（对边缘响应做非极大抑制）。"""
    img = (binary > 0).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            padded = np.pad(img, 1)
            p2 = padded[0:-2, 1:-1]
            p3 = padded[0:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, 0:-2]
            p8 = padded[1:-1, 0:-2]
            p9 = padded[0:-2, 0:-2]
            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            transitions = np.zeros_like(img)
            for i in range(8):
                transitions += ((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8)
            if step == 0:
                cond = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            remove = (img == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def build_edge_from_mask(
    mask: np.ndarray,
    kernel_size: int = 3,
    refine: bool = False,
    nms: Optional[bool] = None,
) -> np.ndarray:
    """由二值掩码生成边缘图：形态学梯度 ``dilate(mask) - erode(mask)``。

    参数
    ----
    mask : np.ndarray
        ``H×W``，取值 0/255（或任意 0/1 二值），非零视为前景。
    kernel_size : int
        结构元边长（奇数等价于半径 ``kernel_size // 2``），默认 3，对应 EGM 等
        COD 方法中 ``cv2.dilate - cv2.erode`` 的常规设置（边缘约 2px 宽）。
    refine : bool
        是否做 1px 细化（Zhang-Suen），得到更细的闭合轮廓。
    nms : bool | None
        ``refine`` 的同义开关（"对边缘响应做非极大抑制"），为 ``None`` 时忽略。

    返回
    ----
    np.ndarray
        ``H×W`` ``uint8``，取值 {0, 255}；全 0 掩码返回全 0 边缘。
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"build_edge_from_mask 需要 H×W 二维掩码，收到 shape={arr.shape}")
    if kernel_size < 2:
        raise ValueError(f"kernel_size 需 ≥2，收到 {kernel_size}")
    fg = arr > 0
    out = np.zeros(arr.shape, dtype=np.uint8)
    if not fg.any():
        return out
    radius = max(1, int(kernel_size) // 2)
    dilated = _morph(fg, radius, dilate=True)
    eroded = _morph(fg, radius, dilate=False)
    edge = dilated & ~eroded
    if refine or (nms is not None and bool(nms)):
        edge = _zhang_suen_thin(edge)
    out[edge] = 255
    return out


# ---------------------------------------------------------------------------
# 图像读写与几何变换
# ---------------------------------------------------------------------------


def _load_image_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _load_mask_l(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L")


def _mask_to_uint8(pil_mask: Image.Image) -> np.ndarray:
    """掩码二值化成 ``uint8`` {0,255}。"""
    arr = np.asarray(pil_mask)
    return (arr > 127).astype(np.uint8) * 255


def _parse_size(size) -> Optional[Tuple[int, int]]:
    """``352`` → ``(352, 352)``；``(h, w)`` 直接使用；``None`` 保持原分辨率。"""
    if size is None:
        return None
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"size 需要 (H, W)，收到 {size}")
        return int(size[0]), int(size[1])
    value = int(size)
    if value <= 0:
        raise ValueError(f"size 必须为正整数，收到 {size}")
    return value, value


def _resize_all(
    img: Image.Image,
    mask: Image.Image,
    edge: Optional[Image.Image],
    target_hw: Tuple[int, int],
) -> Tuple[Image.Image, Image.Image, Optional[Image.Image]]:
    """把 image / mask / edge 一起 resize 到 ``target_hw``（H, W）。"""
    h, w = target_hw
    img = img.resize((w, h), Image.BILINEAR)
    mask = mask.resize((w, h), Image.NEAREST)
    if edge is not None:
        edge = edge.resize((w, h), Image.NEAREST)
    return img, mask, edge


def _random_resized_crop(
    img: Image.Image,
    mask: Image.Image,
    edge: Optional[Image.Image],
    target_hw: Tuple[int, int],
    scale_range: Tuple[float, float],
    ratio_range: Tuple[float, float],
    rng: np.random.Generator,
):
    """随机缩放裁剪：按 (scale, ratio) 随机裁剪一块，再缩放到目标尺寸。

    裁剪窗口大小由目标尺寸与 (scale, ratio) 共同决定；原图比窗口小则先等比放大再
    裁剪，保证 image / mask / edge 三者几何完全同步。
    """
    th, tw = target_hw
    width, height = img.size
    scale = float(rng.uniform(*scale_range))
    ratio = float(rng.uniform(*ratio_range))
    crop_h = int(round(th * math.sqrt(scale / ratio)))
    crop_w = int(round(tw * math.sqrt(scale * ratio)))
    # 需要放大多少才能同时满足「能裁出 crop 窗口」与「至少能裁到目标尺寸」
    need = max(crop_h / height, crop_w / width, th / height, tw / width, 1.0)
    if need > 1.0:
        new_w = max(1, int(round(width * need)))
        new_h = max(1, int(round(height * need)))
        img, mask, edge = _resize_all(img, mask, edge, (new_h, new_w))
        width, height = new_w, new_h
    crop_h = max(1, min(crop_h, height))
    crop_w = max(1, min(crop_w, width))
    top = int(rng.integers(0, height - crop_h + 1))
    left = int(rng.integers(0, width - crop_w + 1))
    box = (left, top, left + crop_w, top + crop_h)
    return _resize_all(img.crop(box), mask.crop(box), None if edge is None else edge.crop(box), target_hw)


def _color_jitter(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """亮度 / 对比度 / 饱和度抖动（仅作用于图像，输入输出均为 HWC float [0,1]）。"""
    order = rng.permutation(3)
    for idx in order:
        factor = float(rng.uniform(0.7, 1.3))
        if idx == 0:  # 亮度
            image = image * factor
        elif idx == 1:  # 对比度
            mean = image.mean()
            image = (image - mean) * factor + mean
        else:  # 饱和度
            gray = image @ np.array([0.299, 0.587, 0.114], dtype=image.dtype)
            image = gray[..., None] + (image - gray[..., None]) * factor
    return np.clip(image, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class CODDataset(Dataset):
    """伪装目标检测数据集。

    参数
    ----
    root : str
        数据集根目录。目录布局见 :data:`DATASET_LAYOUTS`。
    split : str
        ``'train'`` / ``'test'``。
    size : int | tuple | None
        输出分辨率（正方形边长，或 ``(H, W)``）；``None`` 保持原分辨率。
    augment : bool
        是否启用训练增强（翻转 / 旋转 / 缩放裁剪 / 颜色抖动）。
    edge_dir : str | None
        自定义边缘目录；为 ``None`` 时自动查找 ``root/Edge``、``root/<split>/Edge`` 等，
        都没有则由掩码现算。
    mean, std : tuple
        图像归一化参数（默认 ImageNet）。
    max_items : int | None
        只取前 N 个样本（调试用）。

    返回（``__getitem__``）
    ----------------------
    dict
        ``{'image': FloatTensor[3,H,W], 'mask': FloatTensor[1,H,W]∈{0,1},
        'edge': FloatTensor[1,H,W]∈{0,1}, 'name': str}``；
        未安装 torch 时返回同形状的 ``np.ndarray(float32)``。
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        size=352,
        augment: bool = False,
        edge_dir: Optional[str] = None,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        max_items: Optional[int] = None,
        scale_range: Tuple[float, float] = (0.7, 1.0),
        ratio_range: Tuple[float, float] = (0.9, 1.1),
        rotation: float = 10.0,
        seed: int = 42,
    ) -> None:
        self.root = os.path.abspath(root)
        self.split = _norm_split(split)
        self.size = _parse_size(size)
        self.augment = bool(augment)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
        self.scale_range = scale_range
        self.ratio_range = ratio_range
        self.rotation = float(rotation)
        self.seed = int(seed)
        self.epoch = 0
        self.edge_dir = os.path.abspath(edge_dir) if edge_dir else None

        self.pairs = list_pairs(self.root, self.split)
        if self.edge_dir:
            self.pairs = [
                (img, mask, self._lookup_edge(self.edge_dir, img)) for img, mask, _ in self.pairs
            ]
        if max_items is not None:
            self.pairs = self.pairs[: int(max_items)]
        if not self.pairs:
            raise RuntimeError(
                f"{self.root} (split={self.split}) 中没有解析到任何 (image, mask) 配对；"
                "请检查目录布局，见 DATASET_LAYOUTS。"
            )

    # -- 基本信息 ---------------------------------------------------------
    @property
    def names(self) -> List[str]:
        return [os.path.splitext(os.path.basename(pair[0]))[0] for pair in self.pairs]

    def __len__(self) -> int:
        return len(self.pairs)

    def __repr__(self) -> str:  # pragma: no cover - 便于调试
        size = "原分辨率" if self.size is None else f"{self.size[0]}x{self.size[1]}"
        return (
            f"CODDataset(root={self.root!r}, split={self.split!r}, n={len(self)}, "
            f"size={size}, augment={self.augment})"
        )

    # -- 内部工具 ---------------------------------------------------------
    @staticmethod
    def _lookup_edge(edge_dir: str, image_path: str) -> Optional[str]:
        stem = os.path.splitext(os.path.basename(image_path))[0]
        for ext in MASK_EXTS:
            path = os.path.join(edge_dir, stem + ext)
            if os.path.isfile(path):
                return path
        return None

    def _rng(self, index: int) -> np.random.Generator:
        """每个 epoch 和样本使用可复现且不相同的随机源。"""
        seed = (
            int(self.seed)
            + int(self.epoch) * 1_000_003
            + index * 2_654_435_761
            + len(self.pairs)
        ) % (2**32)
        return np.random.default_rng(seed)

    def set_epoch(self, epoch: int) -> None:
        """由训练循环更新，确保同一图像在后续 epoch 重新随机增强。"""
        self.epoch = int(epoch)

    # -- 单样本 -----------------------------------------------------------
    def __getitem__(self, index: int) -> dict:
        image_path, mask_path, edge_path = self.pairs[index]
        name = os.path.splitext(os.path.basename(image_path))[0]

        img = _load_image_rgb(image_path)
        mask = _load_mask_l(mask_path)
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.NEAREST)
        edge = _load_mask_l(edge_path) if edge_path else None
        if edge is not None and edge.size != img.size:
            edge = edge.resize(img.size, Image.NEAREST)

        rng = self._rng(index)
        if self.augment:
            img, mask, edge = self._augment(img, mask, edge, rng)
        if self.size is not None:
            img, mask, edge = _resize_all(img, mask, edge, self.size)

        image_np = np.asarray(img, dtype=np.float32) / 255.0
        mask_np = _mask_to_uint8(mask)
        if edge is not None:
            edge_np = _mask_to_uint8(edge)
            if edge_np.size and edge_np.max() == 0:
                edge_np = None
        else:
            edge_np = None
        if edge_np is None:
            edge_np = build_edge_from_mask(mask_np)

        if self.augment:
            image_np = _color_jitter(image_np, rng)

        image_np = (image_np - self.mean.transpose(1, 2, 0)) / self.std.transpose(1, 2, 0)
        image_chw = np.ascontiguousarray(image_np.transpose(2, 0, 1)).astype(np.float32)
        mask_1hw = (mask_np[None] > 127).astype(np.float32)
        edge_1hw = (edge_np[None] > 127).astype(np.float32)
        return {
            "image": _as_tensor(image_chw),
            "mask": _as_tensor(mask_1hw),
            "edge": _as_tensor(edge_1hw),
            "name": name,
        }

    def _augment(
        self,
        img: Image.Image,
        mask: Image.Image,
        edge: Optional[Image.Image],
        rng: np.random.Generator,
    ):
        """同步几何变换 + 缩放裁剪（颜色抖动在调用方处理）。"""
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            edge = edge.transpose(Image.FLIP_LEFT_RIGHT) if edge is not None else None
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            edge = edge.transpose(Image.FLIP_TOP_BOTTOM) if edge is not None else None

        if self.rotation > 0:
            angle = float(rng.uniform(-self.rotation, self.rotation))
            if abs(angle) > 0.5:
                img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)
                mask = mask.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=0)
                if edge is not None:
                    edge = edge.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=0)

        target = self.size if self.size is not None else (img.size[1], img.size[0])
        if target != (img.size[1], img.size[0]):
            img, mask, edge = _random_resized_crop(
                img, mask, edge, target, self.scale_range, self.ratio_range, rng
            )
        return img, mask, edge


def _as_tensor(array: np.ndarray):
    """torch 可用时转 ``FloatTensor``；否则返回 numpy 数组并提示一次。"""
    global _WARNED_NUMPY_FALLBACK
    if HAS_TORCH:
        return torch.from_numpy(np.ascontiguousarray(array)).float()
    if not _WARNED_NUMPY_FALLBACK:
        warnings.warn(
            "未检测到 torch，CODDataset 返回 numpy(float32) 数组而不是张量；"
            "安装 torch 后自动切换到 FloatTensor。",
            RuntimeWarning,
            stacklevel=2,
        )
        _WARNED_NUMPY_FALLBACK = True
    return np.ascontiguousarray(array, dtype=np.float32)


# ---------------------------------------------------------------------------
# 构建函数
# ---------------------------------------------------------------------------


def build_dataset(root: str, split: str = "train", size=352, augment: bool = False) -> CODDataset:
    """便捷构造：``CODDataset(root, split=split, size=size, augment=augment)``。"""
    return CODDataset(root, split=split, size=size, augment=augment)


def build_train_loader(
    root: str,
    size=352,
    batch_size: int = 12,
    num_workers: int = 8,
    augment: bool = True,
    extra_roots: Optional[Sequence[str]] = None,
    **kw,
):
    """构建训练 ``DataLoader``。

    参数
    ----
    root : str
        主训练集根目录（通常为 COD10K-Train）。
    extra_roots : list[str] | None
        额外的训练集根目录（常见做法：``[CAMO/Imgs 的 root]``），非空时用
        ``torch.utils.data.ConcatDataset`` 与 ``root`` 合并，``len(loader.dataset)``
        即为合并后的样本总数。
    **kw
        数据集参数（``mean`` / ``std`` / ``edge_dir`` / ``max_items`` / ``split`` 等）
        与 ``DataLoader`` 参数（``shuffle`` / ``drop_last`` / ``pin_memory`` 等）。

    返回
    ----
    torch.utils.data.DataLoader
        batch 为 ``{'image': [B,3,H,W], 'mask': [B,1,H,W], 'edge': [B,1,H,W], 'name': [B]}``。
    """
    if not HAS_TORCH:
        raise RuntimeError("build_train_loader 需要 torch：请先安装 torch（pip install torch）")

    dataset_keys = (
        "mean",
        "std",
        "edge_dir",
        "max_items",
        "split",
        "scale_range",
        "ratio_range",
        "rotation",
        "seed",
    )
    dataset_kw = {key: kw.pop(key) for key in list(kw) if key in dataset_keys}
    dataset_kw.setdefault("split", "train")
    if "max_items" in dataset_kw and dataset_kw["max_items"] is None:
        dataset_kw.pop("max_items")

    parts = [CODDataset(root, size=size, augment=augment, **dataset_kw)]
    for extra in [r for r in (extra_roots or []) if r]:
        try:
            parts.append(CODDataset(extra, size=size, augment=augment, **dataset_kw))
        except (FileNotFoundError, RuntimeError) as exc:
            # 主 root 缺失属于致命错误（上面已抛出）；额外的训练集缺失只跳过并告警
            warnings.warn(f"[build_train_loader] 跳过额外训练集 {extra!r}：{exc}", RuntimeWarning)
    dataset = parts[0] if len(parts) == 1 else ConcatDataset(parts)

    num_workers = int(num_workers)
    loader_kw = dict(
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=bool(HAS_TORCH and torch.cuda.is_available()),
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        loader_kw["prefetch_factor"] = 2
    loader_kw.update(kw)
    return DataLoader(dataset, **loader_kw)


def _stable_split_indices(dataset, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Deterministically split dataset indices without using any test data."""
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError("validation_fraction 必须位于 (0, 1) 区间")
    import hashlib

    n = len(dataset)
    if n < 2:
        raise ValueError("独立验证集划分至少需要两个训练样本")
    keys = []
    for index in range(n):
        names = getattr(dataset, "names", None)
        name = names[index] if names is not None else str(index)
        token = f"{int(seed)}:{index}:{name}".encode("utf-8")
        keys.append((hashlib.sha256(token).hexdigest(), index))
    keys.sort()
    n_val = max(1, min(n - 1, int(round(n * float(val_fraction)))))
    val_indices = sorted(index for _, index in keys[:n_val])
    val_set = set(val_indices)
    train_indices = [index for index in range(n) if index not in val_set]
    return train_indices, val_indices


def build_train_validation_loaders(
    root: str,
    size=352,
    batch_size: int = 12,
    num_workers: int = 8,
    extra_roots: Optional[Sequence[str]] = None,
    validation_fraction: float = 0.1,
    validation_seed: int = 42,
    validation_batch_size: Optional[int] = None,
    validation_num_workers: Optional[int] = None,
    **kw,
):
    """Build train and held-out loaders from the training source only.

    The held-out examples are selected by a stable hash of image name and index.
    Training images retain augmentation; validation images do not. Returned
    validation names are disjoint from the training names, and no test split is
    consulted during construction or model selection.
    """
    if not HAS_TORCH:
        raise RuntimeError("build_train_validation_loaders 需要 torch")

    dataset_keys = (
        "mean",
        "std",
        "edge_dir",
        "max_items",
        "split",
        "scale_range",
        "ratio_range",
        "rotation",
        "seed",
    )
    dataset_kw = {key: kw.pop(key) for key in list(kw) if key in dataset_keys}
    dataset_kw.setdefault("split", "train")
    if dataset_kw.get("max_items") is None:
        dataset_kw.pop("max_items", None)

    roots = [root] + [r for r in (extra_roots or []) if r]
    augment_parts = []
    eval_parts = []
    for part_root in roots:
        try:
            augment_parts.append(
                CODDataset(part_root, size=size, augment=True, **dataset_kw)
            )
            eval_parts.append(
                CODDataset(part_root, size=size, augment=False, **dataset_kw)
            )
        except (FileNotFoundError, RuntimeError) as exc:
            if part_root == root:
                raise
            warnings.warn(
                f"[build_train_validation_loaders] 跳过额外训练集 {part_root!r}：{exc}",
                RuntimeWarning,
            )

    augment_dataset = (
        augment_parts[0]
        if len(augment_parts) == 1
        else ConcatDataset(augment_parts)
    )
    eval_dataset = (
        eval_parts[0]
        if len(eval_parts) == 1
        else ConcatDataset(eval_parts)
    )
    train_indices, val_indices = _stable_split_indices(
        eval_dataset, validation_fraction, validation_seed
    )

    train_dataset = Subset(augment_dataset, train_indices)
    val_dataset = Subset(eval_dataset, val_indices)
    seed = int(dataset_kw.get("seed", 42))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader_kw = dict(
        dataset=train_dataset,
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        num_workers=int(num_workers),
        drop_last=False,
        pin_memory=bool(torch.cuda.is_available()),
        persistent_workers=int(num_workers) > 0,
    )
    if int(num_workers) > 0:
        train_loader_kw["prefetch_factor"] = 2
    train_loader = DataLoader(**train_loader_kw)
    val_workers = (
        int(validation_num_workers)
        if validation_num_workers is not None
        else int(num_workers)
    )
    val_loader_kw = dict(
        dataset=val_dataset,
        batch_size=int(validation_batch_size or batch_size),
        shuffle=False,
        num_workers=val_workers,
        drop_last=False,
        pin_memory=bool(torch.cuda.is_available()),
        persistent_workers=val_workers > 0,
    )
    if val_workers > 0:
        val_loader_kw["prefetch_factor"] = 2
    val_loader = DataLoader(**val_loader_kw)
    return train_loader, val_loader


_DISPLAY_NAMES = {
    "cam": "CAMO",
    "camo": "CAMO",
    "cam-te": "CAMO",
    "cam_test": "CAMO",
    "cod": "COD10K",
    "cod10k": "COD10K",
    "nc4k": "NC4K",
}


def build_test_loaders(cfg: dict, num_workers: int = 4, size=352) -> dict:
    """按配置构建多个测试集 ``DataLoader``，返回 ``{'CAMO': loader, 'COD10K': loader, ...}``。

    参数
    ----
    cfg : dict
        形如 ``{'cam': {'root': '/data/COD/CAMO', 'split': 'Test'},
        'cod10k': {'root': '/data/COD/COD10K'}, 'nc4k': {'root': '/data/COD/NC4K'}}``；
        值也可以直接是目录字符串。键名小写，返回值键名为大写数据集名。
    num_workers : int
        ``DataLoader`` 的进程数。
    size : int | tuple | None
        测试分辨率（默认 352）；单项可用 ``{'size': ...}`` 覆盖。

    说明
    ----
    配置为空、或某个数据集目录不存在/解析不到配对时，跳过该项并打印 warning，
    不抛异常。每个 batch 必含 ``name``（文件名 stem）与 ``mask``（0/1 浮点张量，
    分辨率为 ``size``），便于把预测 resize 回 GT 尺寸做评测。
    """
    loaders: dict = {}
    if not cfg:
        warnings.warn("build_test_loaders 收到空的 cfg，返回空字典", RuntimeWarning)
        return loaders
    if not HAS_TORCH:
        raise RuntimeError("build_test_loaders 需要 torch：请先安装 torch（pip install torch）")

    for key, spec in cfg.items():
        name = _DISPLAY_NAMES.get(str(key).lower(), str(key).upper())
        if isinstance(spec, str):
            spec = {"root": spec}
        root = (spec or {}).get("root")
        split = (spec or {}).get("split", "test")
        item_size = (spec or {}).get("size", size)
        if not root or not os.path.isdir(root):
            warnings.warn(f"[build_test_loaders] 跳过 {name}：目录不存在 {root!r}", RuntimeWarning)
            continue
        try:
            dataset = CODDataset(
                root,
                split=split,
                size=item_size,
                augment=False,
                edge_dir=(spec or {}).get("edge_dir"),
                max_items=(spec or {}).get("max_items"),
            )
        except (FileNotFoundError, RuntimeError) as exc:
            warnings.warn(f"[build_test_loaders] 跳过 {name}：{exc}", RuntimeWarning)
            continue
        num = int(num_workers)
        loaders[name] = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num,
            drop_last=False,
            pin_memory=bool(torch.cuda.is_available()),
            persistent_workers=num > 0,
        )
        print(f"[build_test_loaders] {name}: n={len(dataset)}  root={os.path.abspath(root)}")
    return loaders


# ---------------------------------------------------------------------------
# 合成数据 + 自检（CLI）
# ---------------------------------------------------------------------------


def make_fake_dataset(root: str, n_train: int = 4, n_test: int = 2, height: int = 96, width: int = 128) -> str:
    """在 ``root`` 下造一份 CAMO 风格的合成数据集（另附 NC4K 风格子集）。"""
    root = os.path.abspath(root)
    rng = np.random.default_rng(20240501)

    def _write_pair(img_dir: str, gt_dir: str, edge_dir: Optional[str], stem: str) -> None:
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(gt_dir, exist_ok=True)
        if edge_dir:
            os.makedirs(edge_dir, exist_ok=True)
        yy, xx = np.mgrid[0:height, 0:width]
        cy, cx = rng.uniform(height * 0.3, height * 0.7), rng.uniform(width * 0.3, width * 0.7)
        ry, rx = rng.uniform(height * 0.15, height * 0.35), rng.uniform(width * 0.15, width * 0.35)
        mask = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
        bg = rng.normal(0.5, 0.12, size=(height, width, 3)).clip(0, 1)
        noise = rng.normal(0, 0.03, size=(height, width, 3))
        img = np.where(mask[..., None], bg * 0.85 + 0.1, bg + noise).clip(0, 1)
        img_u8 = (img * 255).astype(np.uint8)
        mask_u8 = (mask.astype(np.uint8)) * 255
        Image.fromarray(img_u8).save(os.path.join(img_dir, stem + ".jpg"), quality=95)
        Image.fromarray(mask_u8).save(os.path.join(gt_dir, stem + ".png"))
        if edge_dir:
            edge = build_edge_from_mask(mask_u8)
            Image.fromarray(edge).save(os.path.join(edge_dir, stem + ".png"))

    for i in range(int(n_train)):
        _write_pair(
            os.path.join(root, "Imgs", "Train"),
            os.path.join(root, "GT", "Train"),
            None,
            f"train_{i:03d}",
        )
    for i in range(int(n_test)):
        _write_pair(
            os.path.join(root, "Imgs", "Test"),
            os.path.join(root, "GT", "Test"),
            os.path.join(root, "Edge", "Test"),
            f"test_{i:03d}",
        )
    # 另造一份 NC4K 风格扁平布局，便于验证 list_pairs 的第二种模式
    for i in range(2):
        _write_pair(
            os.path.join(root, "NC4K", "Imgs"),
            os.path.join(root, "NC4K", "GT"),
            None,
            f"nc4k_{i:03d}",
        )
    print(f"[make_fake_dataset] 已生成合成数据集：{root}")
    return root


def _summary(arr, name: str) -> str:
    arr = np.asarray(arr)
    kind = type(arr).__name__
    return (
        f"    {name:<6s} type={kind:<8s} shape={tuple(arr.shape)} dtype={arr.dtype} "
        f"min={float(arr.min()):+.4f} max={float(arr.max()):+.4f} mean={float(arr.mean()):+.4f}"
    )


def _self_test(root: str, splits: Sequence[str] = ("train", "test"), samples: int = 2, augment: bool = False) -> int:
    """对 ``root`` 上的若干样本做 shape / dtype / 取值域自检，返回失败数。"""
    failures = 0
    print(f"[self-test] torch 可用：{HAS_TORCH}（{'张量' if HAS_TORCH else 'numpy 数组回退'}）")
    for split in splits:
        try:
            pairs = list_pairs(root, split)
        except FileNotFoundError as exc:
            print(f"[self-test] split={split}: 跳过（{exc.__class__.__name__}）")
            continue
        print(f"[self-test] split={split}: 配对 {len(pairs)} 组，前 3 组：")
        for image_path, mask_path, edge_path in pairs[:3]:
            print(
                f"    image={os.path.relpath(image_path, root)}  "
                f"mask={os.path.relpath(mask_path, root)}  "
                f"edge={os.path.relpath(edge_path, root) if edge_path else '（现算）'}"
            )
        dataset = CODDataset(root, split=split, size=352, augment=augment, max_items=max(samples, 1))
        for idx in range(len(dataset)):
            sample = dataset[idx]
            image, mask, edge = sample["image"], sample["mask"], sample["edge"]
            print(f"  [sample {idx}] name={sample['name']}")
            print(_summary(image, "image"))
            print(_summary(mask, "mask"))
            print(_summary(edge, "edge"))
            checks = [
                ("image 形状", tuple(image.shape) == (3, 352, 352)),
                ("mask 形状", tuple(mask.shape) == (1, 352, 352)),
                ("edge 形状", tuple(edge.shape) == (1, 352, 352)),
                ("mask ∈{0,1}", bool(np.isin(np.asarray(mask), (0.0, 1.0)).all())),
                ("edge ∈{0,1}", bool(np.isin(np.asarray(edge), (0.0, 1.0)).all())),
                ("image 有限", bool(np.isfinite(np.asarray(image)).all())),
            ]
            for label, ok in checks:
                if not ok:
                    failures += 1
                    print(f"    [FAIL] {label}")
            if not all(ok for _, ok in checks):
                print("    [FAIL] 该样本未通过自检")
            else:
                print("    [OK] 形状/取值域检查通过")
            mask_ratio = float(np.asarray(mask).mean())
            edge_ratio = float(np.asarray(edge).mean())
            print(f"    前景占比 mask={mask_ratio:.4f}  edge={edge_ratio:.4f}")
    print(f"[self-test] 完成，失败项 {failures}")
    return failures


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="COD 数据集自检（CODDataset / list_pairs / build_edge_from_mask）"
    )
    parser.add_argument("--root", required=True, help="数据集根目录")
    parser.add_argument("--split", nargs="+", default=["train", "test"], help="要自检的 split，默认 train test")
    parser.add_argument("--size", type=int, default=352, help="自检时的输出分辨率（默认 352）")
    parser.add_argument("--samples", type=int, default=2, help="每个 split 打印的样本数")
    parser.add_argument("--augment", action="store_true", help="自检时启用训练增强")
    parser.add_argument("--make-fake", action="store_true", help="在 --root 下生成合成数据集供自检")
    parser.add_argument("--self-test", action="store_true", help="执行自检并打印 shape/dtype/取值范围")
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    root = os.path.abspath(args.root)
    if args.make_fake:
        make_fake_dataset(root)
    if not os.path.isdir(root):
        print(f"[error] 目录不存在：{root}（可加 --make-fake 生成合成数据）", file=sys.stderr)
        return 2
    # 打印解析结果，便于确认布局
    for split in args.split:
        try:
            pairs = list_pairs(root, split)
        except FileNotFoundError as exc:
            print(f"[layout] split={split}: {exc}")
            continue
        print(f"[layout] split={split}: 找到 {len(pairs)} 组 (image, mask, edge) 配对")
    if args.self_test:
        failures = _self_test(root, splits=args.split, samples=args.samples, augment=args.augment)
        return 0 if failures == 0 else 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
