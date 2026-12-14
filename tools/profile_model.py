"""参数量 / 计算量统计（对应论文建议补充的效率对比：Params、FLOPs、FPS）。

用法：
    python tools/profile_model.py --config configs/deenet_r50_eb4_352.json --size 352
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.deenet import build_deenet  # noqa: E402
from tools.utils import count_parameters, load_config, resolve_device  # noqa: E402


def count_macs(model: nn.Module, size: int = 352, device: str = "cpu") -> float:
    """用前向 hook 统计 Conv2d/Linear 的 MACs（乘加次数）。"""
    total = {"macs": 0}

    def conv_hook(module: nn.Conv2d, inputs, output):  # noqa: ANN001
        out = output[0] if isinstance(output, (tuple, list)) else output
        k = module.kernel_size[0] * module.kernel_size[1]
        total["macs"] += int(out.numel() * (module.in_channels / module.groups) * k)

    def linear_hook(module: nn.Linear, inputs, output):  # noqa: ANN001
        total["macs"] += int(output.numel() * module.in_features)

    handles = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size, device=device))
    for h in handles:
        h.remove()
    return float(total["macs"])


def measure_fps(model: nn.Module, size: int = 352, device: str = "cpu", warmup: int = 3, iters: int = 10) -> float:
    model.eval()
    x = torch.zeros(1, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elif str(device) == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        for _ in range(iters):
            model(x)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elif str(device) == "mps":
            torch.mps.synchronize()
    return iters / (time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    ap.add_argument("--fps", action="store_true", help="同时测 FPS（CPU 上较慢）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    model_cfg = dict(cfg.get("model", {}))
    model_cfg["pretrained"] = False  # 统计结构指标不需要权重
    model = build_deenet(model_cfg).to(device)

    total = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)
    backbone = count_parameters(model.edge_backbone) + count_parameters(model.sfe.encoder)
    macs = count_macs(model, args.size, str(device))

    report: Dict[str, float] = {
        "params_M": total / 1e6,
        "trainable_M": trainable / 1e6,
        "backbone_M": backbone / 1e6,
        "head_M": (total - backbone) / 1e6,
        "macs_G": macs / 1e9,
        "flops_G": 2 * macs / 1e9,
    }
    for k, v in report.items():
        print(f"{k:>14}: {v:.3f}")
    if args.fps:
        print(
            f"{'fps':>14}: {measure_fps(model, args.size, str(device)):.2f} ({device})"
        )
    print("\n注：FLOPs 按 1 MAC = 2 FLOPs 折算，仅统计 Conv2d/Linear，未计入注意力中的矩阵乘。")


if __name__ == "__main__":
    main()
