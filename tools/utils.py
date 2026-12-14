"""工具函数：配置加载、随机种子、指标累计、参数量统计等。"""

from __future__ import annotations

import json
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

__all__ = [
    "load_config",
    "merge_dict",
    "save_json",
    "set_seed",
    "resolve_device",
    "capture_rng_state",
    "restore_rng_state",
    "torch_load_checkpoint",
    "AverageMeter",
    "count_parameters",
    "format_seconds",
    "ensure_dir",
]


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    """加载配置。支持 .json；若安装了 PyYAML 也支持 .yaml/.yml。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("读取 YAML 配置需要 PyYAML：pip install pyyaml；或改用 .json 配置") from exc
        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    cfg["_config_path"] = str(p.resolve())
    return cfg


def merge_dict(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(base)
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a device string, preferring CUDA, then Apple MPS, then CPU."""
    value = str(spec).strip().lower()
    if value == "auto":
        if torch.cuda.is_available():
            value = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            value = "mps"
        else:
            value = "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但当前 PyTorch 环境没有可用的 CUDA 设备")
    if value == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("请求了 Apple MPS，但当前 PyTorch 环境不支持可用的 MPS 设备")
    if value not in {"cpu", "mps"} and not value.startswith("cuda"):
        raise ValueError(f"未知设备: {spec}")
    return torch.device(value)


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy and available accelerator RNG state for exact resume."""
    numpy_state = np.random.get_state()
    state: Dict[str, Any] = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": {
            "name": str(numpy_state[0]),
            "keys": numpy_state[1].astype(np.uint32).tobytes(),
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        state["mps_rng_state"] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore RNG state saved by :func:`capture_rng_state`."""
    if "python_rng_state" in state:
        random.setstate(state["python_rng_state"])
    if "numpy_rng_state" in state:
        numpy_state = state["numpy_rng_state"]
        if isinstance(numpy_state, dict) and "keys" in numpy_state:
            np.random.set_state(
                (
                    numpy_state["name"],
                    np.frombuffer(numpy_state["keys"], dtype=np.uint32),
                    numpy_state["pos"],
                    numpy_state["has_gauss"],
                    numpy_state["cached_gaussian"],
                )
            )
        else:
            # Backward compatibility with checkpoints saved before v1.4.
            np.random.set_state(numpy_state)
    if "torch_rng_state" in state:
        torch.set_rng_state(state["torch_rng_state"])
    if "cuda_rng_state_all" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
    if (
        "mps_rng_state" in state
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.set_rng_state(state["mps_rng_state"])


def torch_load_checkpoint(path: str | os.PathLike, map_location: str = "cpu"):
    """Load a trusted local checkpoint while preferring PyTorch safe loading."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception as exc:
        warnings.warn(
            "Checkpoint contains non-tensor metadata that is unavailable in "
            f"safe-loading mode ({exc.__class__.__name__}); loading as a trusted "
            "local file. Only use checkpoints from sources you trust.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


class AverageMeter:
    """滑动平均累计器。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))


def format_seconds(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def ensure_dir(path: str | os.PathLike) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)


class Timer:
    def __init__(self) -> None:
        self.start = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.start
