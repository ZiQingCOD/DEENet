"""可视化：输入 / GT / 预测掩码 / 边缘图 / 梯度门控 的对比图（对应论文图 1、图 4）。

用法：
    python tools/visualize.py --config configs/deenet_r50_eb4_352.json \
        --checkpoint runs/deenet/best.pth --image demo.jpg --mask demo.png --out vis/demo.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.deenet import build_deenet  # noqa: E402
from tools.utils import load_config, resolve_device, torch_load_checkpoint  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()


def to_heat(prob: np.ndarray) -> Image.Image:
    """单通道概率图 → 伪彩色热力图（Jet 近似）。"""
    p = np.clip(prob, 0, 1)
    r = np.clip(1.5 - np.abs(4 * p - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * p - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * p - 1), 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="不提供则用随机初始化（仅测试流程）")
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--out", default="vis/pred.png")
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--allow-partial-checkpoint", action="store_true")
    ap.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    args = ap.parse_args()

    device = resolve_device(args.device)
    cfg = load_config(args.config)
    model = build_deenet(dict(cfg.get("model", {})))
    if args.checkpoint:
        ckpt = torch_load_checkpoint(args.checkpoint, map_location="cpu")
        state = {k.replace("module.", ""): v for k, v in ckpt.get("model", ckpt).items()}
        model.load_state_dict(state, strict=not args.allow_partial_checkpoint)
    model.to(device).eval()

    img = Image.open(args.image)
    x = to_tensor(img, args.size).to(device)
    with torch.no_grad():
        out = model(x)
        mask = torch.sigmoid(out["mask"])[0, 0].cpu().numpy()
        edge = torch.sigmoid(out["edge"])[0, 0].cpu().numpy()
        gate = out["gate"][0, 0].cpu().numpy()

    tiles = [img.convert("RGB").resize((args.size, args.size), Image.BILINEAR),
             Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB"),
             to_heat(mask).resize((args.size, args.size), Image.NEAREST),
             Image.fromarray((edge * 255).astype(np.uint8)).convert("RGB"),
             to_heat(gate).resize((args.size, args.size), Image.NEAREST)]
    if args.mask:
        gt = Image.open(args.mask).convert("L").resize((args.size, args.size), Image.NEAREST)
        tiles.insert(1, gt.convert("RGB"))

    w, h = args.size, args.size
    canvas = Image.new("RGB", (w * len(tiles), h), "white")
    for i, t in enumerate(tiles):
        canvas.paste(t, (i * w, 0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"已保存：{args.out}（列顺序：输入 | GT(可选) | 预测掩码 | 掩码热力图 | 边缘预测 | 梯度门控）")


if __name__ == "__main__":
    main()
