"""近邻连接解码器 NCD（论文 3.5 节）。

自顶向下的跨级连接：

* ``F45  = Conv3x3BN([Up(F5^T), F4^T])``
* ``F345 = Conv3x3BN([Up(F45),  F3^T])``
* ``P_row = 1×1 Conv(Up(F345 → 输入分辨率))``            —— 初始掩码预测
* ``P_c   = P_row ⊙ Up(Edge(f_e))``                     —— 边缘门控后的最终预测
* 边缘分支 ``P_e = 1×1 Conv(Conv3x3BN(f_e))``            —— 边缘预测（MSE 监督）

实现口径：
* 论文 3.5 写“F5^T 上采样至 H/4 再与 F4^T 拼接”，但 3.3 又把 X4/X5 都对齐到了
  H/8，两处矛盾。这里按"与下一级特征同分辨率"实现（``F45`` 与 ``F4^T`` 同分辨率），
  因此在 ``align='native'`` 时依次为 H/16、H/8；``align='h8'`` 时两级都在 H/8。
* ``P_c = P_row ⊙ P_e`` 在**概率域**完成：``σ(logit_c) = σ(logit_row) · σ(logit_e)``，
  再把乘积转回 logit（``log p − log(1−p)``，裁到 [1e-6, 1−1e-6]）。
  这样网络对外仍输出 logit（损失用 ``BCEWithLogits``、评测统一 sigmoid），
  同时保证门控关系严格成立且数值稳定。
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["NeighborConnectionDecoder"]


def _conv_bn(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class NeighborConnectionDecoder(nn.Module):
    def __init__(self, in_ch: int = 64, edge_ch: int = 32, mid_ch: int = 64) -> None:
        super().__init__()
        self.conv45 = _conv_bn(in_ch * 2, mid_ch)
        self.conv345 = _conv_bn(mid_ch + in_ch, mid_ch)
        self.mask_head = nn.Conv2d(mid_ch, 1, 1)
        self.edge_head = nn.Sequential(
            nn.Conv2d(edge_ch, edge_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(edge_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(edge_ch, 1, 1),
        )

    def forward(
        self,
        f3: torch.Tensor,
        f4: torch.Tensor,
        f5: torch.Tensor,
        f_e: torch.Tensor,
        input_size: Tuple[int, int] | None = None,
    ) -> Dict[str, torch.Tensor]:
        f45 = self.conv45(torch.cat([F.interpolate(f5, size=f4.shape[-2:], mode="bilinear", align_corners=False), f4], dim=1))
        f345 = self.conv345(torch.cat([F.interpolate(f45, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))

        if input_size is None:
            input_size = (f_e.shape[-2] * 8, f_e.shape[-1] * 8)
        mask_logit = self.mask_head(F.interpolate(f345, size=input_size, mode="bilinear", align_corners=False))

        edge_logit = self.edge_head(f_e)
        edge_logit = F.interpolate(edge_logit, size=input_size, mode="bilinear", align_corners=False)

        gate = torch.sigmoid(edge_logit)
        prob = (torch.sigmoid(mask_logit) * gate).clamp(1e-6, 1.0 - 1e-6)
        mask_logit_gated = torch.log(prob) - torch.log1p(-prob)

        return {
            "mask": mask_logit_gated,      # P_c（logit）
            "mask_coarse": mask_logit,     # P_row（logit）
            "edge": edge_logit,            # P_e（logit）
            "gate": gate,
        }
