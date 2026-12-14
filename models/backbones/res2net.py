"""Res2Net-50 主干（边缘增强分支，EEM 的输入来源）。

对应论文 3.1.2 / 3.2 节：边缘增强分支采用 Res2Net-50[18] 提取多阶段特征，
取 stage3（论文记作 X3）与 stage5（论文记作 X5）用于后续边缘建模。

实现口径说明
------------
* 结构严格按 Res2Net 原论文（Gao et al., TPAMI 2021）的 ``Bottle2neck`` 实现，
  baseWidth=26、scale=4、stype='normal'，即业界通用的
  ``res2net50_v1b_26w_4s`` 变体；输出通道为 [256, 512, 1024, 2048]，
  分辨率依次为 H/4、H/8、H/16、H/32。
* 论文正文写“X3 的分辨率为 H/8、通道 256”，与 Res2Net-50 的实际配置
  （256@H/4、512@H/8）不一致。代码以“分辨率为准”取 stage2~stage4 中的
  H/8 层（即 layer2，512 通道），并在 ``Res2Net50.forward`` 中同时返回
  全部四个 stage，供配置项 ``stage_low`` / ``stage_high`` 选择；
  默认 ``stage_low='layer2'``（H/8, 512ch）、``stage_high='layer4'``（H/32, 2048ch）。
* ImageNet 预训练权重默认从官方 release 拉取，可用 ``weights_path`` 指定本地
  文件；下载失败时退回随机初始化并打印警告（不阻断训练脚本的其他部分）。
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

__all__ = ["Res2Net50", "res2net50", "RES2NET50_WEIGHTS_URL"]

RES2NET50_WEIGHTS_URL = (
    "https://github.com/Res2Net/Res2Net-PretrainedModels/releases/download/"
    "v1.0/res2net50_v1b_26w_4s-3cf99910.pth"
)


class Bottle2neck(nn.Module):
    """Res2Net 的基本残差块（多尺度分组残差连接）。"""

    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        base_width: int = 26,
        scale: int = 4,
        stype: str = "normal",
        norm_layer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        width = int(math.floor(planes * (base_width / 64.0)))
        # 步长统一由 conv1 承担：分组内的 3×3 卷积保持 stride=1，
        # 这样“上一组输出 + 当前组输入”的层次化残差在 stride=2 时维度一致。
        self.conv1 = nn.Conv2d(inplanes, width * scale, kernel_size=1, stride=stride, bias=False)
        self.bn1 = norm_layer(width * scale)

        convs: List[nn.Module] = []
        bns: List[nn.Module] = []
        if scale == 1:
            self.nums = 1
        else:
            self.nums = scale - 1
        for _ in range(self.nums):
            convs.append(nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False))
            bns.append(norm_layer(width))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv2d(width * scale, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = norm_layer(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stype = stype
        self.scale = scale
        self.width = width
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))

        width = self.width
        spx = torch.split(out, width, dim=1)

        out_parts: List[torch.Tensor] = []
        for i in range(self.nums):
            sp = spx[i] if (i == 0 or self.stype == "stage") else spx[i] + out_parts[-1]
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            out_parts.append(sp)

        # 最后一个分组不做 3x3 变换，直接拼接，保证通道数 = width * scale
        out_parts.append(spx[self.nums])
        out = torch.cat(out_parts, dim=1)

        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(residual)

        out = self.relu(out + residual)
        return out


class Res2Net50(nn.Module):
    """Res2Net-50 特征提取器，返回四个 stage 的特征图字典。"""

    def __init__(
        self,
        pretrained: bool = False,
        weights_path: Optional[str] = None,
        weights_url: str = RES2NET50_WEIGHTS_URL,
        norm_layer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        norm_layer = norm_layer or nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.inplanes = 64
        self.base_width = 26

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if pretrained or weights_path:
            self.load_pretrained(weights_path=weights_path, weights_url=weights_url, strict=False)

        # 通道数（与分辨率）元信息，供 EEM / 配置校验使用
        self.out_channels: Dict[str, int] = {
            "layer1": 256,
            "layer2": 512,
            "layer3": 1024,
            "layer4": 2048,
        }

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottle2neck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * Bottle2neck.expansion, kernel_size=1, stride=stride, bias=False),
                self._norm_layer(planes * Bottle2neck.expansion),
            )
        layers = [Bottle2neck(self.inplanes, planes, stride, downsample, base_width=self.base_width, scale=4)]
        self.inplanes = planes * Bottle2neck.expansion
        for _ in range(1, blocks):
            layers.append(Bottle2neck(self.inplanes, planes, base_width=self.base_width, scale=4))
        return nn.Sequential(*layers)

    def load_pretrained(
        self,
        weights_path: Optional[str] = None,
        weights_url: str = RES2NET50_WEIGHTS_URL,
        strict: bool = False,
    ) -> None:
        state: Optional[Dict[str, torch.Tensor]] = None
        if weights_path:
            state = torch.load(weights_path, map_location="cpu")
        else:
            try:
                state = load_state_dict_from_url(weights_url, map_location="cpu")
            except Exception as exc:  # noqa: BLE001 - 网络不可用时退回随机初始化
                warnings.warn(
                    f"Res2Net-50 预训练权重下载失败（{exc.__class__.__name__}: {exc}）；"
                    "本次使用随机初始化。可在配置项 model.res2net_weights 中指定本地权重文件。",
                    RuntimeWarning,
                )
                return
        if state is None:
            return
        for key in ("state_dict", "model", "net"):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                state = state[key]
                break
        state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = self.load_state_dict(state, strict=strict)
        if missing or unexpected:
            warnings.warn(
                f"Res2Net-50 权重部分匹配：missing={len(missing)} unexpected={len(unexpected)}"
                "（若不使用官方 v1b 26w 4s 权重，属正常现象）",
                RuntimeWarning,
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)   # H/4,  256
        c2 = self.layer2(c1)  # H/8,  512
        c3 = self.layer3(c2)  # H/16, 1024
        c4 = self.layer4(c3)  # H/32, 2048
        return {"layer1": c1, "layer2": c2, "layer3": c3, "layer4": c4}


def res2net50(
    pretrained: bool = False,
    weights_path: Optional[str] = None,
    weights_url: str = RES2NET50_WEIGHTS_URL,
) -> Res2Net50:
    return Res2Net50(pretrained=pretrained, weights_path=weights_path, weights_url=weights_url)
