"""边缘增强模块 EEM（论文 3.2 节，图 3）。

结构（严格对应正文叙述）：

1. 特征筛选与降维对齐
   Res2Net-50 的 ``X3``（H/8）用 1×1 卷积降到 64 通道 → ``f3``；
   ``X5``（H/32）用 1×1 卷积降到 256 通道 → ``f5``，再双线性上采样到 H/8。
2. 拼接融合
   ``f3`` 与上采样后的 ``f5`` 沿通道拼接得到 320 通道特征，依次经过
   ``3×3 conv(stride=1, padding=1) + ReLU + 1×1 conv``，通道降到 32，
   得到初始边缘特征 ``f_init``。
3. Clo 模块（低频 + 高频双分支）
   * 低频分支：标准多头注意力，K/V 先做平均池化（``Pool(·)``）以控制算力、
     扩大有效感受野：``X_low = Attn(Q_l, Pool(K_l), Pool(V_l))``  —— 式(1)
   * 高频分支：AttnConv，``Attn_t = FC(Swish(FC(Q_h ⊙ K_h)))``，
     ``Attn = tanh(Attn_t / sqrt(d))``，``X_high = Attn ⊙ V_h``  —— 式(2)
   * 融合：``f_e = X_low + X_high``
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CloModule", "EdgeEnhancementModule"]


class _LowFrequencyAttention(nn.Module):
    """低频分支：K/V 池化后的标准缩放点积多头注意力。"""

    def __init__(self, dim: int = 32, num_heads: int = 4, pool_ratio: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.pool_ratio = pool_ratio

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, C, H/r, W/r)
        r = self.pool_ratio
        h = max(1, x.shape[-2] // r)
        w = max(1, x.shape[-1] // r)
        return F.adaptive_avg_pool2d(x, (h, w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.q(x.flatten(2).transpose(1, 2))          # (B, N, C)
        k = self.k(self._pool(x).flatten(2).transpose(1, 2))
        v = self.v(self._pool(x).flatten(2).transpose(1, 2))

        q = q.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v)    # (B, heads, N, head_dim)
        attn = attn.transpose(1, 2).reshape(b, h * w, c)
        out = self.proj(attn).transpose(1, 2).reshape(b, c, h, w)
        return out


class _HighFrequencyAttnConv(nn.Module):
    """高频分支：AttnConv（Q⊙K 生成注意力，再门控 V）。

    对应式(2)：``Attn_t = FC(Swish(FC(Q_h ⊙ K_h)))``，
    ``Attn = tanh(Attn_t / sqrt(d))``，``X_high = Attn ⊙ V_h``。
    其中在两次 FC 之间加入一个 3×3 深度可分离卷积（TransXNet 的局部性补偿），
    由 ``use_dwconv`` 控制，默认开启并在 README 中说明。
    """

    def __init__(
        self,
        dim: int = 32,
        num_heads: int = 4,
        expand: int = 2,
        use_dwconv: bool = True,
        learnable_temperature: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Conv2d(dim, dim, 1)
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)

        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim) if use_dwconv else nn.Identity()
        self.fc1 = nn.Conv2d(dim, dim * expand, 1)
        self.act = nn.SiLU(inplace=True)   # Swish
        self.fc2 = nn.Conv2d(dim * expand, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        base = float(self.head_dim) ** 0.5
        if learnable_temperature:
            self.temperature = nn.Parameter(torch.tensor(base))
        else:
            self.register_buffer("temperature", torch.tensor(base))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q(x), self.k(x), self.v(x)
        a = self.dwconv(q * k)          # Q_h ⊙ K_h
        a = self.fc2(self.act(self.fc1(a)))
        a = torch.tanh(a / self.temperature.clamp_min(1e-6))
        out = a * v
        return self.proj(out)


class CloModule(nn.Module):
    """低频/高频双分支边缘增强（论文图 3 的 Clo 模块）。"""

    def __init__(
        self,
        dim: int = 32,
        num_heads: int = 4,
        pool_ratio: int = 4,
        use_dwconv: bool = True,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.low = _LowFrequencyAttention(dim, num_heads, pool_ratio)
        self.high = _HighFrequencyAttnConv(dim, num_heads, use_dwconv=use_dwconv)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_e = self.low(x) + self.high(x)
        if self.residual:
            f_e = f_e + x
        return f_e


class EdgeEnhancementModule(nn.Module):
    """EEM：Res2Net 双尺度特征 → 32 通道边缘特征 ``f_e``。"""

    def __init__(
        self,
        in_ch_low: int = 512,
        in_ch_high: int = 2048,
        mid_ch_low: int = 64,
        mid_ch_high: int = 256,
        out_ch: int = 32,
        num_heads: int = 4,
        pool_ratio: int = 4,
        use_dwconv: bool = True,
    ) -> None:
        super().__init__()
        self.reduce_low = nn.Sequential(nn.Conv2d(in_ch_low, mid_ch_low, 1, bias=False), nn.BatchNorm2d(mid_ch_low), nn.ReLU(inplace=True))
        self.reduce_high = nn.Sequential(nn.Conv2d(in_ch_high, mid_ch_high, 1, bias=False), nn.BatchNorm2d(mid_ch_high), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch_low + mid_ch_high, out_ch, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
        )
        self.clo = CloModule(dim=out_ch, num_heads=num_heads, pool_ratio=pool_ratio, use_dwconv=use_dwconv)
        self.out_channels = out_ch

    def forward(self, x_low: torch.Tensor, x_high: torch.Tensor) -> torch.Tensor:
        f3 = self.reduce_low(x_low)
        f5 = self.reduce_high(x_high)
        if f5.shape[-2:] != f3.shape[-2:]:
            f5 = F.interpolate(f5, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([f3, f5], dim=1)
        f_init = self.fuse(cat)
        return self.clo(f_init)
