"""梯度诱导转换模块 GIT（论文 3.4 节，式(3)(4)）。

流程：

1. 梯度信号生成（3.4.1）
   对边缘特征 ``f_e ∈ R^{32×H/8×W/8}`` 分别用 Sobel 算子计算水平梯度 ``G_h``
   与垂直梯度 ``G_v``，再取通道方向 L2 范数得到两张单通道图，
   ``G_w = σ(‖G_h‖₂ + ‖G_v‖₂)``  —— 式(3)
2. 梯度诱导特征分组（3.4.2）
   语义特征 ``X_i^R``（64 通道）与 ``G_w`` 拼接成 65 通道张量 ``T_i``，
   用 **5 组**分组卷积（3×3, stride 1, padding 1）得到分组张量 ``B_i^M``。
   实现注意：分组卷积要求输入/输出通道都能被 5 整除。65 = 5×13 可以整除，
   但目标输出 64 不能，故分组卷积保持 65→65（每组 13 通道），再用 1×1 卷积
   把 65 通道压到 64。原稿未交代该细节，这里显式实现并在
   ``docs/IMPLEMENTATION_NOTES_EN.md`` 的 Gradient-induced transformation 节。
3. 软分组融合与残差连接（3.4.3）
   ``F_i^T = X_i^R + G_w ⊙ (W_g B_i^M)``，``W_g ∈ R^{64×64}``，Xavier 均匀初始化 —— 式(4)
   注意 ``G_w`` 以**乘性空间门控**作用于融合增量：梯度弱的位置残差分支被压制，
   ``F`` 趋近原始语义特征 ``X_i^R``。这是"梯度作为空间选择信号"在算子层面的实现，
   也是与"把梯度图当普通输入通道"做法的区别。
   ``W_g`` 为通道混合矩阵，实现上用 ``einsum('bchw,cd->bdhw')``，
   等价于一个无偏置 1×1 卷积，但参数矩阵显式暴露、便于做初始化消融。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SobelGradient", "GradientInducedTransformation"]


class SobelGradient(nn.Module):
    """Sobel 梯度算子，输出单通道梯度幅值图 ``G_h``、``G_v``。"""

    def __init__(self, normalize: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)
        self.normalize = normalize
        self.eps = eps

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        x_ = x.reshape(b * c, 1, h, w)
        gh = F.conv2d(x_, self.sobel_x.to(dtype=x.dtype), padding=1).reshape(b, c, h, w)
        gv = F.conv2d(x_, self.sobel_y.to(dtype=x.dtype), padding=1).reshape(b, c, h, w)
        g_h = torch.linalg.vector_norm(gh, ord=2, dim=1, keepdim=True)   # (B,1,H,W)
        g_v = torch.linalg.vector_norm(gv, ord=2, dim=1, keepdim=True)
        if self.normalize:
            # 逐图归一化到 [0,1]：除以 (G_h + G_v) 的空间最大值，使 σ(κ·x) 的取值区间
            # 与特征幅值无关；平坦区域 x≈0 → G_w≈0.5，强边缘 x≈1 → G_w≈σ(κ)。
            denom = (g_h + g_v).amax(dim=(2, 3), keepdim=True) + self.eps
            g_h = g_h / denom
            g_v = g_v / denom
        return g_h, g_v


class GradientInducedTransformation(nn.Module):
    """GIT：把梯度软先验注入语义特征的跨源分组融合。"""

    def __init__(
        self,
        sem_ch: int = 64,
        groups: int = 5,
        wg_init: str = "xavier",
        gradient_norm: bool = True,
        gate_scale: float = 4.0,
        gate_mode: str = "mul",
        gate_value: float = 0.5,
        use_gradient_channel: bool = True,
    ) -> None:
        super().__init__()
        if gate_mode not in {"mul", "add", "constant", "permute"}:
            raise ValueError(
                "gate_mode 必须是 'mul'、'add'、'constant' 或 'permute'"
            )
        in_ch = sem_ch + 1                       # 64 + 1 = 65 = 5 × 13
        assert in_ch % groups == 0, f"{in_ch} 通道不能被 {groups} 组整除，请改用补零版本的实现"
        self.in_ch = in_ch
        self.sem_ch = sem_ch
        self.groups = groups

        # 5 组分组卷积：65 → 65（每组 13 通道）
        self.group_conv = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(in_ch)
        self.act = nn.ReLU(inplace=True)
        # 1×1 卷积：65 → 64，得到 B_i^M
        self.compress = nn.Conv2d(in_ch, sem_ch, 1, bias=False)

        self.wg = nn.Parameter(torch.empty(sem_ch, sem_ch))
        self._init_wg(wg_init)
        self.sobel = SobelGradient(normalize=gradient_norm)
        # κ：σ(κ·x) 的斜率，固定为 4 时 G_w∈[0.5, 0.982]。
        self.gate_scale = float(gate_scale)
        self.gate_mode = gate_mode
        self.gate_value = float(gate_value)
        self.use_gradient_channel = bool(use_gradient_channel)

    def _init_wg(self, mode: str) -> None:
        if mode == "xavier":
            nn.init.xavier_uniform_(self.wg)
        elif mode == "identity":
            with torch.no_grad():
                self.wg.copy_(torch.eye(self.wg.shape[0]))
        elif mode == "zeros":
            nn.init.zeros_(self.wg)
        else:
            raise ValueError(f"未知的 W_g 初始化方式: {mode}")

    def forward(self, x_sem: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
        g_h, g_v = self.sobel(f_e)
        g_w = self._align_gate(
            torch.sigmoid(self.gate_scale * (g_h + g_v)), x_sem.shape[-2:]
        )

        gradient_channel = g_w if self.use_gradient_channel else torch.zeros_like(g_w)
        t = torch.cat([x_sem, gradient_channel], dim=1)      # 65 通道
        b = self.act(self.bn(self.group_conv(t)))
        b = self.compress(b)                                # 64 通道，B_i^M

        mixed = torch.einsum("bchw,cd->bdhw", b, self.wg)    # W_g B_i^M
        if self.gate_mode == "mul":
            mixed = mixed * g_w                              # 梯度空间门控
        elif self.gate_mode == "constant":
            mixed = mixed * self.gate_value
        elif self.gate_mode == "permute":
            mixed = mixed * self._spatially_permute(g_w)
        return x_sem + mixed                                 # 式(4)

    def gradient_weight(self, f_e: torch.Tensor) -> torch.Tensor:
        """外部可视化/分析用：返回 ``G_w``。"""
        g_h, g_v = self.sobel(f_e)
        return torch.sigmoid(self.gate_scale * (g_h + g_v))

    @staticmethod
    def _align_gate(gate: torch.Tensor, size) -> torch.Tensor:
        if gate.shape[-2:] != size:
            gate = F.interpolate(
                gate, size=size, mode="bilinear", align_corners=False
            )
        return gate

    @staticmethod
    def _spatially_permute(gate: torch.Tensor) -> torch.Tensor:
        """Break gate-edge alignment while preserving each map's value histogram."""
        b, _, h, w = gate.shape
        flat = gate.flatten(2)
        offsets = torch.arange(1, b + 1, device=gate.device, dtype=torch.long)
        offsets = (offsets * max(1, (h * w // 3))) % (h * w)
        shifted = []
        for index in range(b):
            shifted.append(torch.roll(flat[index], shifts=int(offsets[index]), dims=1))
        return torch.stack(shifted, dim=0).reshape_as(gate)
