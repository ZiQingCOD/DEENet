"""多任务损失（论文 3.6 节，式(5)(6)）。

掩码分支：``L = L_iou^w + L_bce^w``
    * ``L_iou^w``  —— 加权 IoU 损失（区域重叠约束）
    * ``L_bce^w``  —— 加权二元交叉熵（像素级分类约束），权重图
      ``w = 1 + 5·|AvgPool(Z_o) − Z_o|``，用于压制背景、强调边界带
边缘分支：``L_mse = MSE(σ(P_e), Z_e)``
总损失：``L_total = L(P_o, Z_o) + λ_edge · L_mse(P_e, Z_e)``（论文取 λ_edge = 1）

所有预测均为 **logit**；内部用 ``binary_cross_entropy_with_logits`` 保证数值稳定。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["WeightedIoULoss", "WeightedBCELoss", "EdgeMSELoss", "DEENetLoss"]


class WeightedIoULoss(nn.Module):
    """加权 IoU 损失：1 − Σ(I·w) / Σ(U·w)。"""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        if weight is None:
            weight = torch.ones_like(target)
        inter = (prob * target * weight).sum(dim=(1, 2, 3))
        union = ((prob + target - prob * target) * weight).sum(dim=(1, 2, 3))
        iou = (inter + self.eps) / (union + self.eps)
        return (1.0 - iou).mean()


class WeightedBCELoss(nn.Module):
    """加权二元交叉熵：w = 1 + 5·|AvgPool(Z_o) − Z_o|。"""

    def __init__(self, kernel_size: int = 31, gain: float = 5.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.gain = gain

    def forward(self, logits: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        if weight is None:
            pad = self.kernel_size // 2
            avg = F.avg_pool2d(target, self.kernel_size, stride=1, padding=pad, count_include_pad=False)
            weight = 1.0 + self.gain * torch.abs(avg - target)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return (loss * weight).mean()


class EdgeMSELoss(nn.Module):
    """边缘均方误差：MSE(σ(P_e), Z_e)。"""

    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.weight * F.mse_loss(torch.sigmoid(logits), target)


class DEENetLoss(nn.Module):
    """组合损失，返回总损失与各分项（便于日志记录）。"""

    def __init__(self, edge_weight: float = 1.0, use_gated_mask: bool = True, bce_kernel: int = 31) -> None:
        super().__init__()
        self.iou = WeightedIoULoss()
        self.bce = WeightedBCELoss(kernel_size=bce_kernel)
        self.edge = EdgeMSELoss(weight=edge_weight)
        self.use_gated_mask = use_gated_mask

    def forward(self, pred: Dict[str, torch.Tensor], target_mask: torch.Tensor, target_edge: torch.Tensor) -> Dict[str, torch.Tensor]:
        mask_logit = pred["mask"] if self.use_gated_mask else pred["mask_coarse"]
        loss_iou = self.iou(mask_logit, target_mask)
        loss_bce = self.bce(mask_logit, target_mask)
        loss_edge = self.edge(pred["edge"], target_edge)
        loss = loss_iou + loss_bce + loss_edge
        return {
            "loss": loss,
            "loss_iou": loss_iou.detach(),
            "loss_bce": loss_bce.detach(),
            "loss_edge": loss_edge.detach(),
        }
