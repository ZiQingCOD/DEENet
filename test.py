"""测试/评测脚本：加载权重，在 CAMO / COD10K / NC4K 上计算 S_α、加权 F、E_φ、MAE。

用法：
    python test.py --config configs/deenet_r50_eb4_352.json \
        --checkpoint runs/deenet_r50_eb4_352/best.pth --save-preds preds/deenet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.cod_dataset import build_test_loaders  # noqa: E402
from models.deenet import build_deenet  # noqa: E402
from metrics.sod_metrics import evaluate_folder  # noqa: E402
from tools.eval_utils import collect_predictions  # noqa: E402
from tools.utils import (  # noqa: E402
    count_parameters,
    format_seconds,
    load_config,
    resolve_device,
    save_json,
    torch_load_checkpoint,
)

try:  # 保存预测图需要 PIL
    from PIL import Image
except Exception:  # noqa: BLE001
    Image = None  # type: ignore[assignment]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("DEENet 测试")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--save-preds", default=None, help="保存预测概率图的根目录（可选）")
    p.add_argument("--out", default=None, help="指标结果 json 路径")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--size", type=int, default=None,
                   help="测试时的缩放尺寸；缺省 None 表示保持原始分辨率，指标在原生真值上计算")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument(
        "--allow-partial-checkpoint",
        action="store_true",
        help="允许不完整或键名不匹配的权重；默认拒绝，以避免产生无效指标",
    )
    p.add_argument("--datasets", nargs="*", default=None, help="只评测指定数据集，如 cam cod10k nc4k")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="计算设备；auto 依次选择 CUDA、MPS、CPU",
    )
    return p.parse_args()


def load_model(path: str, cfg: dict, device: torch.device, allow_partial: bool = False) -> torch.nn.Module:
    ckpt = torch_load_checkpoint(path, map_location="cpu")
    model_cfg = ckpt.get("cfg", cfg).get("model", cfg.get("model", {}))
    model = build_deenet(model_cfg)
    state = ckpt.get("model", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=not allow_partial)
    if missing or unexpected:
        print(f"[warn] 权重未完全匹配：missing={len(missing)}, unexpected={len(unexpected)}")
    model.to(device).eval()
    epoch = ckpt.get("epoch", "?")
    print(f"[model] 参数量 {count_parameters(model) / 1e6:.2f} M（来自 {path}，epoch={epoch}）")
    return model


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = dict(cfg.get("data", {}))
    if args.data_root:
        old_root = data_cfg.get("root")
        data_cfg["root"] = args.data_root
        for split_cfg in data_cfg.get("test", {}).values():
            if not isinstance(split_cfg, dict):
                continue
            split_root = split_cfg.get("root", "")
            if (
                isinstance(split_root, str)
                and old_root
                and split_root.startswith(str(old_root))
            ):
                split_cfg["root"] = args.data_root + split_root[len(str(old_root)) :]
    if args.datasets:
        keep = {k.lower() for k in args.datasets}
        data_cfg["test"] = {k: v for k, v in data_cfg.get("test", {}).items() if k.lower() in keep}

    device = resolve_device(args.device)
    model = load_model(args.checkpoint, cfg, device, allow_partial=args.allow_partial_checkpoint)

    # 论文 4.1.3：指标在原始分辨率真值上计算。模型输入由 dataset 内部 resize 到 352，
    # 但 mask/edge 与指标计算保持原图尺寸（size=None），预测再插值回 GT 尺寸。
    size = args.size  # 默认 None：真值与指标保持原始分辨率
    model_input = int(cfg.get("train", {}).get("input_size", 352))
    loaders = build_test_loaders(data_cfg.get("test", {}), num_workers=args.num_workers, size=size)
    if not loaders:
        raise SystemExit("没有可用的测试集，请检查配置 data.test 与 --data-root")

    results: Dict[str, Dict[str, float]] = {}
    for name, loader in loaders.items():
        t0 = time.time()
        preds, gts, names = collect_predictions(model, loader, device, use_amp=not args.no_amp, input_size=model_input)
        elapsed = time.time() - t0
        from metrics.sod_metrics import evaluate_arrays

        metrics = evaluate_arrays(preds, gts)
        results[name] = metrics
        fps = len(preds) / elapsed if elapsed > 0 else float("nan")
        print(
            f"[{name}] n={len(preds):4d}  " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()) + f"   ({fps:.1f} img/s, {format_seconds(elapsed)})"
        )

        if args.save_preds and Image is not None:
            out_dir = Path(args.save_preds) / name
            out_dir.mkdir(parents=True, exist_ok=True)
            for p, n in zip(preds, names):
                arr = (np.clip(p, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(arr).save(out_dir / f"{n}.png")
            print(f"  预测图已保存到 {out_dir}")

    if results:
        print("\n==== 汇总 ====")
        header = f"{'dataset':<8}" + "".join(f"{k:>8}" for k in ("S", "F", "E", "M"))
        print(header)
        for name, m in results.items():
            print(f"{name:<8}" + "".join(f"{m.get(k, float('nan')):>8.3f}" for k in ("S", "F", "E", "M")))
        out = args.out or str(Path(args.checkpoint).with_suffix("")) + "_metrics.json"
        save_json(results, out)
        print(f"\n指标已写入 {out}")
        print("\n若用 --save-preds 保存了预测图，也可独立复核：")
        print(f"  python -m metrics.sod_metrics --pred {Path(args.save_preds or 'preds')} --gt <对应 GT 目录>")


if __name__ == "__main__":
    main()
