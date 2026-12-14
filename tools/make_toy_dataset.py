"""生成合成 COD 小数据集，用于在无真实数据时端到端跑通训练/评测链路。

目录结构（与 CAMO/COD10K 官方布局一致）：

    <out>/train/Imgs/*.jpg     <out>/train/GT/*.png     <out>/train/Edge/*.png
    <out>/test/Imgs/*.jpg      <out>/test/GT/*.png      <out>/test/Edge/*.png

用法：
    python tools/make_toy_dataset.py --out data/toy --n-train 8 --n-test 4 --size 352
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = ["generate_split"]


def _background(size: int, rng: random.Random) -> Image.Image:
    base = Image.new("RGB", (size, size), tuple(rng.randint(60, 200) for _ in range(3)))
    draw = ImageDraw.Draw(base)
    for _ in range(40):  # 条纹 + 斑点，模拟自然纹理
        x0, y0 = rng.randint(0, size), rng.randint(0, size)
        length = rng.randint(size // 8, size // 2)
        width = rng.randint(1, 5)
        color = tuple(rng.randint(30, 230) for _ in range(3))
        if rng.random() < 0.5:
            draw.line([(x0, y0), (x0 + length, y0 + rng.randint(-20, 20))], fill=color, width=width)
        else:
            draw.line([(x0, y0), (x0 + rng.randint(-20, 20), y0 + length)], fill=color, width=width)
    base = base.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.2)))
    return base


def _mask(size: int, rng: random.Random) -> Image.Image:
    m = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(m)
    kind = rng.choice(["ellipse", "polygon", "rect"])
    cx, cy = rng.randint(size // 4, 3 * size // 4), rng.randint(size // 4, 3 * size // 4)
    rx, ry = rng.randint(size // 10, size // 4), rng.randint(size // 10, size // 4)
    if kind == "ellipse":
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    elif kind == "rect":
        draw.rectangle([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    else:
        k = rng.randint(5, 9)
        pts = []
        for i in range(k):
            ang = 2 * math.pi * i / k
            r = rng.uniform(0.5, 1.0)
            pts.append((cx + rx * r * math.cos(ang), cy + ry * r * math.sin(ang)))
        draw.polygon(pts, fill=255)
    return m


def _camouflage_object(bg: Image.Image, mask: Image.Image, rng: random.Random) -> Image.Image:
    """用背景颜色统计 + 轻微纹理扰动绘制目标，使目标与背景高度相似（伪装的本质）。"""
    nprng = np.random.default_rng(rng.randint(0, 10**6))
    arr = np.asarray(bg).astype(np.float32)
    m = np.asarray(mask).astype(np.float32)[..., None] / 255.0
    color = arr[m[..., 0] > 0.5].mean(axis=0) if (m > 0.5).any() else arr.reshape(-1, 3).mean(axis=0)
    obj = np.ones_like(arr) * color + nprng.uniform(-12, 12, size=arr.shape)
    out = arr * (1 - m) + obj * m
    noise = nprng.normal(0, 4, size=arr.shape)
    out = np.clip(out + noise * m, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _edge_from_mask(mask: Image.Image, k: int = 3) -> Image.Image:
    arr = np.asarray(mask).astype(np.uint8)
    dil = np.asarray(mask.filter(ImageFilter.MaxFilter(k))).astype(np.int16)
    ero = np.asarray(mask.filter(ImageFilter.MinFilter(k))).astype(np.int16)
    edge = ((dil - ero) > 0).astype(np.uint8) * 255
    return Image.fromarray(edge)


def generate_split(out_dir: Path, n: int, size: int, seed: int) -> None:
    (out_dir / "Imgs").mkdir(parents=True, exist_ok=True)
    (out_dir / "GT").mkdir(parents=True, exist_ok=True)
    (out_dir / "Edge").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for i in range(n):
        bg = _background(size, rng)
        mask = _mask(size, rng)
        img = _camouflage_object(bg, mask, rng)
        edge = _edge_from_mask(mask)
        name = f"toy_{seed}_{i:04d}"
        img.save(out_dir / "Imgs" / f"{name}.jpg", quality=95)
        mask.save(out_dir / "GT" / f"{name}.png")
        edge.save(out_dir / "Edge" / f"{name}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--n-train", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--size", type=int, default=352)
    args = ap.parse_args()

    out = Path(args.out)
    generate_split(out / "train", args.n_train, args.size, seed=1)
    generate_split(out / "test", args.n_test, args.size, seed=2)
    print(f"已生成合成数据集：{out}（train={args.n_train}, test={args.n_test}, size={args.size}）")
    print("训练：python train.py --config configs/debug_cpu.json --data-root data/toy --save-dir runs/toy")


if __name__ == "__main__":
    main()
