"""语义特征提取模块 SFE（论文 3.3 节）。

EfficientNet-B4 的三层高层特征 ``X3 / X4 / X5``（stride 8/16/32）经 ``ConvBR``
（3×3 卷积 + BN + ReLU）统一降到 64 通道，随后按 ``align`` 选项对齐：

* ``align='h8'``（论文正文口径）：把 ``X4^R``、``X5^R`` 双线性上采样到 H/8，
  与 ``f_e`` 空间分辨率一致，供 GIT 直接逐像素拼接；
* ``align='native'``（层级口径）：保留 stride 8/16/32，GIT 中用插值把梯度权重
  对齐到各层分辨率，NCD 按层级自顶向下逐级上采样（与 3.5 节的解码描述一致）。

两种口径都实现是因为原稿 3.3 与 3.5 对分辨率的前后描述互相矛盾（见
``docs/IMPLEMENTATION_NOTES_EN.md``）；默认配置使用 ``align='h8'``。
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.efficientnet import EfficientNetB4Encoder

__all__ = ["ConvBR", "SemanticFeatureExtraction"]

SCALE_NAMES = ("x3", "x4", "x5")


class ConvBR(nn.Module):
    """3×3 卷积 + BatchNorm + ReLU，用于把通道数统一压到 ``out_ch``。"""

    def __init__(self, in_ch: int, out_ch: int = 64) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SemanticFeatureExtraction(nn.Module):
    """SFE：EfficientNet-B4 编码 + 通道统一 + 分辨率对齐。"""

    def __init__(
        self,
        pretrained: bool = True,
        out_ch: int = 64,
        align: str = "native",
        paper_channels: Sequence[int] = (56, 160, 1792),
        frozen_stages: int = 0,
    ) -> None:
        super().__init__()
        assert align in ("h8", "native"), "align 只能是 'h8' 或 'native'"
        self.encoder = EfficientNetB4Encoder(pretrained=pretrained, frozen_stages=frozen_stages)
        real_channels: List[int] = list(self.encoder.out_channels)
        self.reducers = nn.ModuleList([ConvBR(ch, out_ch) for ch in real_channels])
        self.align = align
        self.out_channels = out_ch
        self.paper_channels = tuple(int(c) for c in paper_channels)
        self.real_channels = tuple(real_channels)

    @property
    def channel_mismatch(self) -> bool:
        return self.real_channels != self.paper_channels

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x)                     # [C3@H/8, C4@H/16, C5@H/32]
        reduced = [red(f) for red, f in zip(self.reducers, feats)]
        if self.align == "h8":
            target = reduced[0].shape[-2:]
            reduced = [
                reduced[0],
                F.interpolate(reduced[1], size=target, mode="bilinear", align_corners=False),
                F.interpolate(reduced[2], size=target, mode="bilinear", align_corners=False),
            ]
        return {"x3": reduced[0], "x4": reduced[1], "x5": reduced[2], "input_size": torch.tensor(x.shape[-2:])}
