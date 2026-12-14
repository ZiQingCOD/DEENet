"""训练脚本（论文 4.1.1 实现细节）。

默认超参与论文一致：
    * 优化器 Adam(β1=0.9, β2=0.99)，weight_decay = 0（论文未给，脚本默认 0）
    * 余弦退火：lr 1e-4 → 1e-5（``CosineAnnealingLR(T_max=epochs, eta_min=min_lr)``）
    * epochs = 100，batch_size = 12，输入 352×352
    * 损失：加权 IoU + 加权 BCE + 边缘 MSE（λ_edge = 1）
    * 测试阶段不做额外后处理

用法：
    python train.py --config configs/deenet_r50_eb4_352.json \
        --data-root /data/COD --save-dir runs/deenet_r50_eb4_352
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.cod_dataset import (  # noqa: E402
    build_test_loaders,
    build_train_loader,
    build_train_validation_loaders,
)
from losses.cod_loss import DEENetLoss  # noqa: E402
from models.deenet import build_deenet  # noqa: E402
from tools.eval_utils import evaluate_loader  # noqa: E402
from tools.utils import (  # noqa: E402
    AverageMeter,
    capture_rng_state,
    count_parameters,
    format_seconds,
    load_config,
    merge_dict,
    resolve_device,
    restore_rng_state,
    save_json,
    set_seed,
    torch_load_checkpoint,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("DEENet 训练")
    p.add_argument("--config", required=True, help="配置文件（json/yaml）")
    p.add_argument("--data-root", default=None, help="数据集根目录，覆盖配置中的 data.root")
    p.add_argument("--train-root", default=None, help="训练集根目录，覆盖配置中的 data.train_root")
    p.add_argument("--save-dir", default="runs/deenet", help="权重与日志目录")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None, help="断点权重路径")
    p.add_argument("--start-epoch", type=int, default=0)
    p.add_argument(
        "--allow-partial-checkpoint",
        action="store_true",
        help="允许恢复时权重键不完全匹配；仅用于明确知道原因的诊断场景",
    )
    p.add_argument("--eval-every", type=int, default=None, help="每 N 个 epoch 评测一次")
    p.add_argument("--eval-max-batches", type=int, default=None, help="评测时每个数据集最多用多少个 batch")
    p.add_argument("--no-amp", action="store_true", help="关闭混合精度")
    p.add_argument("--multi-gpu", action="store_true", help="使用 DataParallel（单机多卡）")
    p.add_argument("--no-pretrained", action="store_true", help="不加载 ImageNet 预训练权重")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--print-freq", type=int, default=20)
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="计算设备；auto 依次选择 CUDA、MPS、CPU",
    )
    p.add_argument(
        "--val-fraction",
        type=float,
        default=None,
        help="从训练源稳定划出的验证集比例，覆盖 data.validation_from_train.fraction",
    )
    p.add_argument("--val-seed", type=int, default=None, help="独立验证集划分种子")
    p.add_argument(
        "--gate-mode",
        choices=["mul", "add", "constant", "permute"],
        default=None,
        help="GIT 门控对照：完整乘性、加法、常数门控或空间置换门控",
    )
    p.add_argument("--gate-value", type=float, default=None, help="constant 门控值")
    p.add_argument(
        "--no-gradient-channel",
        action="store_true",
        help="保留 65 通道卷积但将梯度输入通道置零",
    )
    return p.parse_args()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, backbone_lr_ratio: float = 1.0) -> torch.optim.Optimizer:
    betas = (0.9, 0.99)
    if backbone_lr_ratio == 1.0:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)
    groups = model.parameter_groups(lr_backbone=lr * backbone_lr_ratio, lr_head=lr)
    return torch.optim.Adam(groups, lr=lr, betas=betas, weight_decay=weight_decay)


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, min_lr: float, warmup_epochs: int = 0):
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=min_lr)
    if warmup_epochs <= 0:
        return cosine

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        return 1.0

    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


class CSVLogger:
    def __init__(self, path: str, fieldnames: List[str]) -> None:
        self.path = path
        self.fieldnames = fieldnames
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if not Path(path).exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: Dict[str, object]) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


def selection_score(metrics: Dict[str, float]) -> float:
    """模型选择准则：S + F + E − MAE（越大越好）。"""
    if not metrics:
        return float("-inf")
    return metrics.get("S", 0.0) + metrics.get("F", 0.0) + metrics.get("E", 0.0) - metrics.get("M", 1.0)


def set_dataset_epoch(dataset, epoch: int) -> None:
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
    elif isinstance(dataset, Subset):
        set_dataset_epoch(dataset.dataset, epoch)
    elif isinstance(dataset, ConcatDataset):
        for part in dataset.datasets:
            set_dataset_epoch(part, epoch)


def load_checkpoint(model: nn.Module, path: str, strict: bool = True) -> Dict:
    ckpt = torch_load_checkpoint(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing or unexpected:
        print(f"[warn] 权重部分匹配: missing={len(missing)}, unexpected={len(unexpected)}")
    return ckpt


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    train_cfg = merge_dict(
        {
            "epochs": 100,
            "batch_size": 12,
            "lr": 1e-4,
            "min_lr": 1e-5,
            "weight_decay": 0.0,
            "num_workers": 8,
            "eval_every": 5,
            "warmup_epochs": 0,
            "backbone_lr_ratio": 1.0,
            "edge_loss_weight": 1.0,
            "use_gated_mask": True,
            "amp": True,
            "input_size": 352,
        },
        cfg.get("train", {}),
    )
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "eval_every": args.eval_every,
    }
    for k, v in overrides.items():
        if v is not None:
            train_cfg[k] = v
    if args.no_amp:
        train_cfg["amp"] = False

    data_cfg = dict(cfg.get("data", {}))
    if args.data_root:
        old_root = data_cfg.get("root")
        data_cfg["root"] = args.data_root
        configured_train = data_cfg.get("train_root")
        if (
            args.train_root is None
            and configured_train
            and old_root
            and str(configured_train).startswith(str(old_root))
        ):
            suffix = str(configured_train)[len(str(old_root)) :]
            data_cfg["train_root"] = args.data_root + suffix
        elif args.train_root is None and configured_train in (None, "/data/COD/COD10K"):
            data_cfg["train_root"] = os.path.join(args.data_root, "COD10K")
        for split_cfg in data_cfg.get("test", {}).values():
            if not isinstance(split_cfg, dict):
                continue
            split_root = split_cfg.get("root", "")
            if (
                isinstance(split_root, str)
                and old_root
                and split_root.startswith(str(old_root))
            ):
                split_cfg["root"] = args.data_root + split_root[len(str(old_root)) :]
    if args.train_root:
        data_cfg["train_root"] = args.train_root
    data_root = data_cfg.get("root")
    if not data_root:
        raise SystemExit("配置缺少 data.root，且未提供 --data-root")

    model_cfg = dict(cfg.get("model", {}))
    if args.no_pretrained:
        model_cfg["pretrained"] = False
    model_cfg["git"] = dict(model_cfg.get("git", {}))
    if args.gate_mode is not None:
        model_cfg["git"]["gate_mode"] = args.gate_mode
    if args.gate_value is not None:
        model_cfg["git"]["gate_value"] = args.gate_value
    if args.no_gradient_channel:
        model_cfg["git"]["use_gradient_channel"] = False

    set_seed(args.seed, deterministic=args.deterministic)
    device = resolve_device(args.device)
    print(f"[device] {device}")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_json({"config": cfg, "resolved_train": train_cfg, "args": vars(args)}, save_dir / "config_resolved.json")

    # ---------------------------------------------------------------- data
    size = int(train_cfg["input_size"])
    train_root = data_cfg.get("train_root") or os.path.join(data_root, "COD10K")
    extra_train_roots = [os.path.join(data_root, s) for s in data_cfg.get("extra_train_sets", ["CAMO"])]

    validation_loaders: Dict[str, DataLoader] = {}
    holdout_cfg = data_cfg.get("validation_from_train", {})
    if args.val_fraction is not None:
        holdout_cfg = dict(holdout_cfg or {"seed": args.seed})
        holdout_cfg["fraction"] = args.val_fraction
    if args.val_seed is not None:
        holdout_cfg = dict(holdout_cfg or {"fraction": 0.1})
        holdout_cfg["seed"] = args.val_seed
    if holdout_cfg:
        train_loader, val_loader = build_train_validation_loaders(
            train_root,
            size=size,
            batch_size=int(train_cfg["batch_size"]),
            num_workers=int(train_cfg["num_workers"]),
            extra_roots=extra_train_roots,
            validation_fraction=float(holdout_cfg.get("fraction", 0.1)),
            validation_seed=int(holdout_cfg.get("seed", args.seed)),
            validation_batch_size=int(
                holdout_cfg.get("batch_size", train_cfg["batch_size"])
            ),
            validation_num_workers=int(
                holdout_cfg.get("num_workers", train_cfg["num_workers"])
            ),
            seed=args.seed,
        )
        validation_loaders = {"train_holdout": val_loader}
    else:
        train_loader = build_train_loader(
            train_root,
            size=size,
            batch_size=int(train_cfg["batch_size"]),
            num_workers=int(train_cfg["num_workers"]),
            extra_roots=extra_train_roots,
            seed=args.seed,
        )
    print(
        f"[data] 训练样本数: {len(train_loader.dataset)}  "
        f"(root={train_root}, extra={extra_train_roots})"
    )

    validation_cfg = data_cfg.get("validation", {})
    if validation_cfg and not validation_loaders:
        validation_loaders = build_test_loaders(
            validation_cfg,
            num_workers=int(train_cfg["num_workers"]),
            size=None,
        )
    if not validation_loaders:
        print(
            "[warn] 未配置独立验证集；训练中不读取测试集。将只保存每轮 last.pth，"
            "不会依据测试分数选择 best.pth。请在 data.validation 中配置验证集后重训。"
        )

    # --------------------------------------------------------------- model
    model = build_deenet(model_cfg)
    report = model.channel_report()
    print(f"[model] 边缘分支: {report['edge_stage_low']} / {report['edge_stage_high']}")
    print(f"[model] 语义分支通道（论文声明）: {report['semantic_paper']}；实测: {report['semantic_real']}")
    if report["semantic_mismatch"]:
        print("[warn] 论文声明的 EfficientNet-B4 通道数与实测不一致，代码以实测为准（见 docs/IMPLEMENTATION_NOTES_EN.md）")
    print(f"[model] 可训练参数: {count_parameters(model, True) / 1e6:.2f} M / 全部: {count_parameters(model) / 1e6:.2f} M")

    if args.multi_gpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    criterion = DEENetLoss(edge_weight=float(train_cfg["edge_loss_weight"]), use_gated_mask=bool(train_cfg["use_gated_mask"]))
    optimizer = build_optimizer(
        model.module if isinstance(model, nn.DataParallel) else model,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
        backbone_lr_ratio=float(train_cfg["backbone_lr_ratio"]),
    )
    scheduler = build_scheduler(
        optimizer,
        int(train_cfg["epochs"]),
        float(train_cfg["min_lr"]),
        int(train_cfg["warmup_epochs"]),
    )
    use_amp = bool(train_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = args.start_epoch
    best_score = float("-inf")
    best_metrics: Dict[str, float] = {}
    if args.resume:
        ckpt = load_checkpoint(model, args.resume, strict=not args.allow_partial_checkpoint)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            print("[warn] 断点不含优化器状态；仅恢复模型权重，优化器将重新初始化")
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            print("[warn] 断点不含学习率调度器状态；学习率调度将重新初始化")
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        restore_rng_state(ckpt.get("rng_state", ckpt))
        start_epoch = int(ckpt.get("epoch", start_epoch)) + 1
        best_score = float(ckpt.get("best_score", best_score))
        best_metrics = dict(ckpt.get("best_metrics", best_metrics))
        print(f"[resume] 从 {args.resume} 恢复，epoch={start_epoch}")

    logger = CSVLogger(
        str(save_dir / "train_log.csv"),
        ["epoch", "lr", "loss", "loss_iou", "loss_bce", "loss_edge", "eval", "time_s"],
    )

    for epoch in range(start_epoch, int(train_cfg["epochs"])):
        set_dataset_epoch(train_loader.dataset, epoch)
        model.train()
        t0 = time.time()
        meters = {k: AverageMeter() for k in ("loss", "loss_iou", "loss_bce", "loss_edge")}

        for step, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            edges = batch["edge"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(images)
                losses = criterion(pred, masks, edges)
                loss = losses["loss"]

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            bs = images.shape[0]
            for k in meters:
                meters[k].update(losses[k].item(), bs)
            if (step + 1) % args.print_freq == 0:
                print(
                    f"[epoch {epoch + 1}/{train_cfg['epochs']}] step {step + 1}/{len(train_loader)} "
                    f"loss={meters['loss'].avg:.4f} (iou={meters['loss_iou'].avg:.4f}, "
                    f"bce={meters['loss_bce'].avg:.4f}, edge={meters['loss_edge'].avg:.4f}) "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} elapsed={format_seconds(time.time() - t0)}",
                    flush=True,
                )

        scheduler.step()
        record: Dict[str, object] = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": round(meters["loss"].avg, 6),
            "loss_iou": round(meters["loss_iou"].avg, 6),
            "loss_bce": round(meters["loss_bce"].avg, 6),
            "loss_edge": round(meters["loss_edge"].avg, 6),
            "eval": "",
            "time_s": round(time.time() - t0, 1),
        }
        print(f"[epoch {epoch + 1}] 完成：loss={meters['loss'].avg:.4f}，用时 {format_seconds(time.time() - t0)}", flush=True)

        eval_every = int(train_cfg["eval_every"])
        if validation_loaders and eval_every > 0 and ((epoch + 1) % eval_every == 0 or epoch + 1 == int(train_cfg["epochs"])):
            metrics_all: Dict[str, Dict[str, float]] = {}
            for name, loader in validation_loaders.items():
                metrics_all[name] = evaluate_loader(
                    model,
                    loader,
                    device,
                    max_batches=args.eval_max_batches,
                    input_size=size,
                )
                print(f"  [validation {name}] " + " ".join(f"{k}={v:.3f}" for k, v in metrics_all[name].items() if isinstance(v, (int, float))), flush=True)
            mean_metrics = _mean_metrics(metrics_all)
            score = selection_score(mean_metrics)
            print(f"  [validation mean] " + " ".join(f"{k}={v:.3f}" for k, v in mean_metrics.items() if isinstance(v, (int, float))) + f"  score={score:.4f}", flush=True)
            state = {
                "format_version": 2,
                "model": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "cfg": cfg,
                "resolved_train": train_cfg,
                "epoch": epoch,
                "metrics": metrics_all,
                "mean_metrics": mean_metrics,
                "best_score": best_score,
                "best_metrics": best_metrics,
                "rng_state": capture_rng_state(),
            }
            if score > best_score:
                best_score = score
                best_metrics = mean_metrics
                state["best_score"] = best_score
                state["best_metrics"] = best_metrics
                torch.save(state, save_dir / "best.pth")
                print(f"  [save] 新的最优模型 -> {save_dir / 'best.pth'} (score={score:.4f})", flush=True)
            state["best_score"] = best_score
            state["best_metrics"] = best_metrics
            torch.save(state, save_dir / "last.pth")
            record["eval"] = ";".join(f"{n}:{v.get('S', 0):.3f}" for n, v in metrics_all.items())
        else:
            torch.save(
                {
                    "format_version": 2,
                    "model": (model.module if isinstance(model, nn.DataParallel) else model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "cfg": cfg,
                    "resolved_train": train_cfg,
                    "epoch": epoch,
                    "mean_metrics": best_metrics,
                    "best_score": best_score,
                    "best_metrics": best_metrics,
                    "rng_state": capture_rng_state(),
                },
                save_dir / "last.pth",
            )
        logger.log(record)

    print("[done] 训练结束。最优平均指标: " + ", ".join(f"{k}={v:.3f}" for k, v in best_metrics.items() if isinstance(v, (int, float))))
    save_json({"best_score": best_score, "best_metrics": best_metrics}, save_dir / "summary.json")


def _mean_metrics(metrics_all: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    keys = set()
    for m in metrics_all.values():
        keys.update(m.keys())
    out = {}
    for k in sorted(keys):
        vals = [m[k] for m in metrics_all.values() if isinstance(m.get(k), (int, float))]
        if vals:
            out[k] = sum(vals) / len(vals)
    return out


if __name__ == "__main__":
    main()
