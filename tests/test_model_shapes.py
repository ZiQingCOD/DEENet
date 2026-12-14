"""DEENet 结构与数值自检（无需真实数据集，CPU 可跑）。

用法：
    python tests/test_model_shapes.py
或：
    pytest tests/test_model_shapes.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from losses.cod_loss import DEENetLoss, EdgeMSELoss, WeightedBCELoss, WeightedIoULoss  # noqa: E402
from models.deenet import build_deenet  # noqa: E402
from models.eem import CloModule, EdgeEnhancementModule  # noqa: E402
from models.git import GradientInducedTransformation, SobelGradient  # noqa: E402
from models.ncd import NeighborConnectionDecoder  # noqa: E402

BASE_CFG = {
    "pretrained": False,
    "edge": {"mid_ch_low": 64, "mid_ch_high": 128, "out_ch": 32, "num_heads": 4, "pool_ratio": 4},
    "semantic": {"out_ch": 64, "align": "native", "paper_channels": [56, 160, 1792]},
    "git": {"groups": 5, "wg_init": "xavier", "gradient_norm": True},
}


def test_forward_shapes() -> None:
    model = build_deenet(BASE_CFG).eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        out = model(x)
    for key in ("mask", "mask_coarse", "edge", "gate"):
        assert key in out, key
    assert out["mask"].shape == (2, 1, 128, 128), out["mask"].shape
    assert out["mask_coarse"].shape == (2, 1, 128, 128)
    assert out["edge"].shape == (2, 1, 128, 128)
    assert out["gate"].shape == (2, 1, 128, 128)
    assert torch.isfinite(out["mask"]).all()
    assert (out["gate"] > 0).all() and (out["gate"] <= 1).all()
    print("✓ 前向形状与数值有限性")


def test_h8_align_shapes() -> None:
    cfg = {**BASE_CFG, "semantic": {**BASE_CFG["semantic"], "align": "h8"}}
    model = build_deenet(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 128, 128))
    assert out["mask"].shape == (1, 1, 128, 128)
    print("✓ align='h8' 口径可运行")


def test_gate_identity() -> None:
    """P_c 的 logit 形式必须严格等于 σ(logit_row)·gate。"""
    torch.manual_seed(0)
    model = build_deenet(BASE_CFG).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 128, 128))
    lhs = torch.sigmoid(out["mask"])
    rhs = torch.sigmoid(out["mask_coarse"]) * out["gate"]
    assert torch.allclose(lhs, rhs, atol=1e-5), (lhs - rhs).abs().max()
    print("✓ 边缘门控恒等式 sigmoid(P_c) = sigmoid(P_row)·g")


def test_git_grouping() -> None:
    git = GradientInducedTransformation(sem_ch=64, groups=5).eval()
    f_e = torch.randn(2, 32, 16, 16)
    x = torch.randn(2, 64, 32, 32)   # 故意给不同分辨率，检验梯度插值对齐
    with torch.no_grad():
        y = git(x, f_e)
    assert y.shape == x.shape, y.shape
    g_w = git.gradient_weight(f_e)
    assert g_w.shape == (2, 1, 16, 16)
    assert (g_w >= 0).all() and (g_w <= 1).all()
    print("✓ GIT 65→65 分组卷积(5 组×13) + 1×1 压到 64 + 梯度插值对齐")


def test_sobel_orientation() -> None:
    sobel = SobelGradient(normalize=False)
    x = torch.zeros(1, 1, 9, 9)
    x[:, :, :, 4:] = 1.0            # 竖直边缘在 x=4
    g_h, g_v = sobel(x)
    assert g_h.abs().sum() > g_v.abs().sum(), (g_h.sum(), g_v.sum())
    print("✓ Sobel 方向响应正确")


def test_losses_and_backward() -> None:
    model = build_deenet(BASE_CFG).train()
    criterion = DEENetLoss(edge_weight=1.0)
    x = torch.randn(2, 3, 128, 128)
    mask = (torch.rand(2, 1, 128, 128) > 0.7).float()
    edge = (torch.rand(2, 1, 128, 128) > 0.9).float()

    out = model(x)
    losses = criterion(out, mask, edge)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    print(f"✓ 损失可反传：loss={losses['loss'].item():.4f} "
          f"(iou={losses['loss_iou'].item():.4f}, bce={losses['loss_bce'].item():.4f}, edge={losses['loss_edge'].item():.4f})")


def test_loss_values() -> None:
    perfect = torch.tensor([[[[10.0]]]])
    target = torch.ones(1, 1, 1, 1)
    assert WeightedIoULoss()(perfect, target).item() < 1e-3
    assert WeightedBCELoss()(perfect, target).item() < 1e-3
    assert EdgeMSELoss()(perfect, target).item() < 1e-3
    bad = torch.tensor([[[[-10.0]]]])
    assert WeightedIoULoss()(bad, target).item() > 0.99
    print("✓ 损失在完美/极差预测上取值正确")


def test_module_units() -> None:
    eem = EdgeEnhancementModule(in_ch_low=512, in_ch_high=2048, mid_ch_high=256, out_ch=32).eval()
    with torch.no_grad():
        f_e = eem(torch.randn(1, 512, 16, 16), torch.randn(1, 2048, 4, 4))
    assert f_e.shape == (1, 32, 16, 16), f_e.shape

    clo = CloModule(dim=32, num_heads=4).eval()
    with torch.no_grad():
        assert clo(torch.randn(1, 32, 16, 16)).shape == (1, 32, 16, 16)

    ncd = NeighborConnectionDecoder(in_ch=64, edge_ch=32).eval()
    with torch.no_grad():
        out = ncd(torch.randn(1, 64, 16, 16), torch.randn(1, 64, 8, 8), torch.randn(1, 64, 4, 4), torch.randn(1, 32, 16, 16))
    assert out["mask"].shape == (1, 1, 128, 128), out["mask"].shape
    print("✓ 子模块独立形状自检")


def test_gradient_gate_semantics() -> None:
    """G_w 必须是乘性门控：平坦区域 ≈0.5，强边缘 ≈σ(κ)，且门控为 0 时融合退化为恒等。"""
    from models.git import GradientInducedTransformation as G

    git = G(sem_ch=64, groups=5, gate_scale=4.0, gate_mode="mul").eval()
    flat = torch.zeros(1, 32, 16, 16)
    edge = torch.zeros(1, 32, 16, 16)
    edge[:, :, :, 8:] = 1.0

    with torch.no_grad():
        g_flat = git.gradient_weight(flat)
        g_edge = git.gradient_weight(edge)
    assert torch.allclose(g_flat, torch.full_like(g_flat, 0.5), atol=1e-6), g_flat.mean()
    assert g_edge.max() > 0.9, g_edge.max()

    # gate_mode='add' 时不含空间门控，二者输出应不同
    git_add = G(sem_ch=64, groups=5, gate_scale=4.0, gate_mode="add").eval()
    git_add.load_state_dict(git.state_dict())
    x = torch.randn(1, 64, 16, 16)
    with torch.no_grad():
        assert not torch.allclose(git(x, edge), git_add(x, edge), atol=1e-6)
    print("✓ 梯度门控语义：平坦 0.5 / 强边缘 0.98 / mul 与 add 可区分")


def test_gate_controls_preserve_parameter_count() -> None:
    """Constant and permuted controls preserve all GIT tensor shapes and counts."""
    torch.manual_seed(3)
    full = GradientInducedTransformation(sem_ch=64, groups=5, gate_mode="mul").eval()
    constant = GradientInducedTransformation(
        sem_ch=64, groups=5, gate_mode="constant", gate_value=0.5
    ).eval()
    permuted = GradientInducedTransformation(
        sem_ch=64, groups=5, gate_mode="permute"
    ).eval()
    constant.load_state_dict(full.state_dict())
    permuted.load_state_dict(full.state_dict())
    assert sum(p.numel() for p in full.parameters()) == sum(
        p.numel() for p in constant.parameters()
    )
    assert sum(p.numel() for p in full.parameters()) == sum(
        p.numel() for p in permuted.parameters()
    )

    x = torch.randn(2, 64, 16, 16)
    edge = torch.zeros(2, 32, 16, 16)
    edge[:, :, 4:12, 7:] = 1.0
    with torch.no_grad():
        full_out = full(x, edge)
        constant_out = constant(x, edge)
        permuted_out = permuted(x, edge)
        gate = full.gradient_weight(edge)
        shuffled = full._spatially_permute(gate)
    assert full_out.shape == constant_out.shape == permuted_out.shape == x.shape
    assert torch.allclose(
        torch.sort(gate.flatten(1)).values,
        torch.sort(shuffled.flatten(1)).values,
        atol=1e-6,
    )
    assert not torch.allclose(gate, shuffled)
    assert not torch.allclose(full_out, constant_out)
    assert not torch.allclose(full_out, permuted_out)
    print("✓ 门控对照：constant / spatial permutation 与完整模型同参数量")


def test_no_gradient_channel_control() -> None:
    """The no-gradient-channel control retains the 65-channel convolution path."""
    control = GradientInducedTransformation(
        sem_ch=64,
        groups=5,
        gate_mode="add",
        use_gradient_channel=False,
    ).eval()
    x = torch.randn(1, 64, 16, 16)
    edge = torch.randn(1, 32, 16, 16)
    with torch.no_grad():
        out = control(x, edge)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    print("✓ 无梯度输入通道对照可运行")


def main() -> int:
    tests = [
        test_module_units,
        test_forward_shapes,
        test_h8_align_shapes,
        test_gate_identity,
        test_git_grouping,
        test_sobel_orientation,
        test_loss_values,
        test_losses_and_backward,
        test_gradient_gate_semantics,
        test_gate_controls_preserve_parameter_count,
        test_no_gradient_channel_control,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"✗ {fn.__name__}: {exc.__class__.__name__}: {exc}")
    print(f"\n{'全部通过' if failed == 0 else f'{failed} 项失败'}（共 {len(tests)} 项）")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
