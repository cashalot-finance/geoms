from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def json_load(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def state_dict_to_cpu_half(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(torch.float16)
        output[key] = tensor
    return output


def tree_manifest(root: str | Path, include_suffixes: Iterable[str] | None = None) -> list[dict[str, Any]]:
    root = Path(root)
    allowed = set(include_suffixes) if include_suffixes is not None else None
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if allowed is not None and path.suffix.lower() not in allowed:
            continue
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def autocast_context(device: torch.device, dtype_name: str):
    from contextlib import nullcontext

    if device.type != "cuda" or dtype_name == "float32":
        return nullcontext()
    dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_grad_scaler(
    enabled: bool,
    *,
    init_scale: float = 4096.0,
    growth_interval: int = 1000,
):
    """Create a conservative CUDA GradScaler for full-vocabulary decoders.

    PyTorch defaults to an initial scale of 65536. That scale can overflow the
    direct geometric decoder gradient on Pascal/P100 before dynamic scaling has
    a chance to adapt. The lower default is still large enough to protect small
    float16 gradients and is allowed to grow after stable optimizer steps.
    """
    kwargs = {
        "enabled": bool(enabled),
        "init_scale": float(init_scale),
        "growth_interval": int(growth_interval),
    }
    try:
        return torch.amp.GradScaler("cuda", **kwargs)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(**kwargs)


def get_environment() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python": os.sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        payload.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_capability": list(torch.cuda.get_device_capability(0)),
                "gpu_arch_list": torch.cuda.get_arch_list(),
                "gpu_total_memory": torch.cuda.get_device_properties(0).total_memory,
            }
        )
    return payload
