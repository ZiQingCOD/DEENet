"""EfficientNet-B4 主干（语义特征提取分支 SFE 的输入来源）。

对应论文 3.3 节：SFE 采用 EfficientNet-B4[19] 获取五个阶段特征，取其中
三个高层特征 X3 / X4 / X5，分辨率依次为 H/8、H/16、H/32。

实现口径说明
------------
* 使用 ``torchvision.models.efficientnet_b4`` 的 ``features`` 子网络，
  在 ``out_indices=(3, 5, 8)`` 处截取特征，对应 stride 8 / 16 / 32。
* torchvision 的 B4 在这三处的通道数为 **56 / 160 / 1792**。代码在
  ``probe_out_channels`` 中实测通道数并返回，配置元数据与正文使用同一组值。
  下游 ``ConvBR`` 会把三路特征统一压到 64 通道，因此实测通道数不影响结构。
* ImageNet 预训练权重默认加载；``pretrained=False`` 时随机初始化，
  可在离线/无网络环境下跑通形状自检。
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

__all__ = ["EfficientNetB4Encoder", "efficientnet_b4_encoder", "probe_out_channels"]

try:  # torchvision 为可选依赖：缺省时仍可 import 本模块（仅不能实例化）
    from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4
except Exception:  # noqa: BLE001
    EfficientNet_B4_Weights = None  # type: ignore[assignment]
    efficientnet_b4 = None  # type: ignore[assignment]


class EfficientNetB4Encoder(nn.Module):
    """返回三个高层特征（stride 8 / 16 / 32）的 EfficientNet-B4 编码器。"""

    def __init__(
        self,
        pretrained: bool = True,
        out_indices: Sequence[int] = (3, 5, 8),
        frozen_stages: int = 0,
    ) -> None:
        super().__init__()
        if efficientnet_b4 is None:
            raise ImportError("需要 torchvision>=0.13 才能构建 EfficientNet-B4 编码器")
        self.out_indices: Tuple[int, ...] = tuple(out_indices)

        try:
            weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
            model = efficientnet_b4(weights=weights)
        except Exception as exc:  # noqa: BLE001 - 无网络时退回随机初始化
            if pretrained:
                warnings.warn(
                    f"EfficientNet-B4 ImageNet 权重加载失败（{exc.__class__.__name__}）；退回随机初始化。",
                    RuntimeWarning,
                )
            model = efficientnet_b4(weights=None)

        self.features = model.features
        self.out_channels: List[int] = probe_out_channels(self.features, self.out_indices)
        self._freeze(frozen_stages)

    def _freeze(self, frozen_stages: int) -> None:
        if frozen_stages <= 0:
            return
        for idx, block in enumerate(self.features):
            requires_grad = idx >= frozen_stages
            for param in block.parameters():
                param.requires_grad = requires_grad

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        for idx, block in enumerate(self.features):
            x = block(x)
            if idx in self.out_indices:
                outs.append(x)
        return outs


@torch.no_grad()
def probe_out_channels(features: nn.Sequential, out_indices: Sequence[int], size: int = 128) -> List[int]:
    """用一次前向实测指定索引处的通道数（不依赖硬编码）。"""
    was_training = features.training
    features.eval()
    dummy = torch.zeros(1, 3, size, size)
    outs: List[int] = []
    for idx, block in enumerate(features):
        dummy = block(dummy)
        if idx in out_indices:
            outs.append(int(dummy.shape[1]))
    features.train(was_training)
    return outs


def efficientnet_b4_encoder(pretrained: bool = True, out_indices: Sequence[int] = (3, 5, 8), frozen_stages: int = 0) -> EfficientNetB4Encoder:
    return EfficientNetB4Encoder(pretrained=pretrained, out_indices=out_indices, frozen_stages=frozen_stages)
