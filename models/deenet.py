"""DEENet 整体模型：双分支边缘/语义提取 + 梯度诱导融合 + 近邻连接解码。

论文 3.1 节整体架构：

    image ──► Res2Net-50 ──► EEM(Clo) ──► f_e (32×H/8×W/8)
      │                                        │
      └──────► EfficientNet-B4 ──► SFE ──► X3/X4/X5^R (64ch)
                                               │
                                    GIT(f_e, X_i^R) ──► F3^T, F4^T, F5^T
                                               │
                                             NCD ──► P_row, P_c, P_e

输出为 dict：

* ``mask``        —— 最终掩码预测（logit，已用边缘概率门控，对应 P_c）
* ``mask_coarse`` —— 门控前的掩码预测（logit，对应 P_row），供分析/消融
* ``edge``        —— 边缘预测（logit，对应 P_e）
* ``gate``        —— 边缘门控图（用于可视化）

评测时统一 ``torch.sigmoid`` 后再与 GT 比较（见 ``predict`` 与 ``test.py``）。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.res2net import res2net50
from .eem import EdgeEnhancementModule
from .git import GradientInducedTransformation
from .ncd import NeighborConnectionDecoder
from .sfe import SemanticFeatureExtraction

__all__ = ["DEENet", "build_deenet"]


DEFAULT_MODEL_CFG: Dict[str, Any] = {
    "pretrained": True,
    "res2net_weights": "",
    "input_size": [352, 352],
    "edge": {
        "stage_low": "layer2",
        "stage_high": "layer4",
        "mid_ch_low": 64,
        "mid_ch_high": 256,
        "out_ch": 32,
        "num_heads": 4,
        "pool_ratio": 4,
        "use_dwconv": True,
    },
    "semantic": {
        "out_ch": 64,
        "align": "h8",
        "paper_channels": [56, 160, 1792],
        "frozen_stages": 0,
    },
    "git": {
        "groups": 5,
        "wg_init": "xavier",
        "gradient_norm": True,
        "gate_mode": "mul",
        "gate_value": 0.5,
        "use_gradient_channel": True,
    },
    "decoder": {"mid_ch": 64},
}


def _merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(base)
    if override:
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = _merge(out[k], v)
            else:
                out[k] = v
    return out


class DEENet(nn.Module):
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        self.cfg = _merge(DEFAULT_MODEL_CFG, cfg)

        edge_cfg = self.cfg["edge"]
        sem_cfg = self.cfg["semantic"]
        git_cfg = self.cfg["git"]

        self.edge_backbone = res2net50(
            pretrained=bool(self.cfg["pretrained"]),
            weights_path=self.cfg.get("res2net_weights") or None,
        )
        self.edge_stage_low: str = edge_cfg["stage_low"]
        self.edge_stage_high: str = edge_cfg["stage_high"]
        ch_low = self.edge_backbone.out_channels[self.edge_stage_low]
        ch_high = self.edge_backbone.out_channels[self.edge_stage_high]

        self.eem = EdgeEnhancementModule(
            in_ch_low=ch_low,
            in_ch_high=ch_high,
            mid_ch_low=edge_cfg["mid_ch_low"],
            mid_ch_high=edge_cfg["mid_ch_high"],
            out_ch=edge_cfg["out_ch"],
            num_heads=edge_cfg["num_heads"],
            pool_ratio=edge_cfg["pool_ratio"],
            use_dwconv=edge_cfg["use_dwconv"],
        )
        self.sfe = SemanticFeatureExtraction(
            pretrained=bool(self.cfg["pretrained"]),
            out_ch=sem_cfg["out_ch"],
            align=sem_cfg["align"],
            paper_channels=sem_cfg["paper_channels"],
            frozen_stages=int(sem_cfg.get("frozen_stages", 0)),
        )
        self.git = GradientInducedTransformation(
            sem_ch=sem_cfg["out_ch"],
            groups=git_cfg["groups"],
            wg_init=git_cfg["wg_init"],
            gradient_norm=git_cfg["gradient_norm"],
            gate_mode=git_cfg.get("gate_mode", "mul"),
            gate_value=float(git_cfg.get("gate_value", 0.5)),
            use_gradient_channel=bool(
                git_cfg.get("use_gradient_channel", True)
            ),
        )
        self.ncd = NeighborConnectionDecoder(
            in_ch=sem_cfg["out_ch"],
            edge_ch=edge_cfg["out_ch"],
            mid_ch=self.cfg["decoder"]["mid_ch"],
        )

    # ------------------------------------------------------------------ utils
    def channel_report(self) -> Dict[str, Any]:
        """返回主干通道数的“论文声明值 vs 实测值”，供日志与一致性核查。"""
        return {
            "edge_stage_low": {"stage": self.edge_stage_low, "channels": self.edge_backbone.out_channels[self.edge_stage_low]},
            "edge_stage_high": {"stage": self.edge_stage_high, "channels": self.edge_backbone.out_channels[self.edge_stage_high]},
            "semantic_paper": self.sfe.paper_channels,
            "semantic_real": self.sfe.real_channels,
            "semantic_mismatch": self.sfe.channel_mismatch,
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size: Tuple[int, int] = (x.shape[-2], x.shape[-1])

        edge_feats = self.edge_backbone(x)
        f_e = self.eem(edge_feats[self.edge_stage_low], edge_feats[self.edge_stage_high])

        sem = self.sfe(x)
        f3 = self.git(sem["x3"], f_e)
        f4 = self.git(sem["x4"], f_e)
        f5 = self.git(sem["x5"], f_e)

        return self.ncd(f3, f4, f5, f_e, input_size=input_size)

    # --------------------------------------------------------------- inference
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """返回概率图（0~1），供测试/可视化直接使用。"""
        out = self.forward(x)
        return {
            "mask": torch.sigmoid(out["mask"]),
            "mask_coarse": torch.sigmoid(out["mask_coarse"]),
            "edge": torch.sigmoid(out["edge"]),
        }

    def parameter_groups(self, lr_backbone: float, lr_head: float) -> list:
        """主干用小学习率、其余模块用主学习率（可选训练策略）。"""
        backbone_ids = {id(p) for p in list(self.edge_backbone.parameters()) + list(self.sfe.encoder.parameters())}
        groups = [
            {"params": [p for p in self.parameters() if id(p) in backbone_ids and p.requires_grad], "lr": lr_backbone},
            {"params": [p for p in self.parameters() if id(p) not in backbone_ids and p.requires_grad], "lr": lr_head},
        ]
        return [g for g in groups if g["params"]]


def build_deenet(cfg: Optional[Dict[str, Any]] = None) -> DEENet:
    return DEENet(cfg)
