"""训练/测试共用的推理与评测工具。"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["collect_predictions", "evaluate_loader", "resize_prob_to"]


def resize_prob_to(prob: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """把概率图 (B,1,H,W) 双线性缩放到指定尺寸。"""
    if tuple(prob.shape[-2:]) == tuple(size):
        return prob
    return F.interpolate(prob, size=size, mode="bilinear", align_corners=False)


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
    use_amp: bool = True,
    quantize_8bit: bool = True,
    input_size: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    """遍历 dataloader，返回 (预测概率列表, GT 列表, 文件名列表)。

    ``quantize_8bit=True`` 时把概率量化到 1/255 的网格，与 ``test.py --save-preds``
    写出的 8 位 PNG 完全一致，保证「落盘预测 → 指标」可被第三方逐位复核。
    """
    was_training = model.training
    model.eval()
    preds: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    names: List[str] = []

    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        if input_size and tuple(images.shape[-2:]) != (input_size, input_size):
            images = F.interpolate(images, size=(input_size, input_size), mode="bilinear", align_corners=False)
        masks = batch["mask"]
        with torch.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda")):
            prob = model.predict(images)["mask"].float()
        prob = resize_prob_to(prob, masks.shape[-2:]).cpu()
        for j in range(prob.shape[0]):
            p = prob[j, 0].numpy()
            if quantize_8bit:
                p = np.round(np.clip(p, 0.0, 1.0) * 255.0) / 255.0
            preds.append(p)
            gts.append(masks[j, 0].numpy())
            names.append(str(batch["name"][j]))
        if max_batches is not None and (i + 1) >= max_batches:
            break

    if was_training:
        model.train()
    return preds, gts, names


def evaluate_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    metrics: Sequence[str] = ("S", "F", "E", "M"),
    max_batches: Optional[int] = None,
    use_amp: bool = True,
    verbose: bool = False,
    input_size: Optional[int] = None,
) -> Dict[str, float]:
    """在一个 dataloader 上计算 SOD 指标，返回 ``{'S':..., 'F':..., 'E':..., 'M':...}``。"""
    from metrics.sod_metrics import evaluate_arrays

    preds, gts, _ = collect_predictions(model, loader, device, max_batches=max_batches, use_amp=use_amp, input_size=input_size)
    if not preds:
        return {}
    result = evaluate_arrays(preds, gts, metrics=metrics, verbose=verbose)
    return {k: v for k, v in result.items() if isinstance(v, (int, float))}
