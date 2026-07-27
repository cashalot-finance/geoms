from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from frsqon_final.data import TokenMemmapDataset
from frsqon_final.model import GPTLanguageModel
from frsqon_final.utils import autocast_context, json_dump, make_grad_scaler
from .run_utils import load_json, train_config_from_dict


def run_preflight(task_path: Path) -> dict:
    task = load_json(task_path)
    cfg = train_config_from_dict(task["config"])
    output_path = Path(task["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    dataset = TokenMemmapDataset(cfg.data_dir, Path(cfg.data_dir) / "tokenizer.model")
    model = GPTLanguageModel(cfg.model, frequencies=dataset.frequencies).to(device)
    model.train()
    generator = torch.Generator(device="cpu").manual_seed(600_000 + cfg.seed)
    x, y = dataset.get_batch(
        "train",
        batch_size=min(4, cfg.batch_size),
        block_size=min(64, cfg.model.block_size),
        device=device,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = make_grad_scaler(
        enabled=(cfg.dtype == "float16"),
        init_scale=cfg.grad_scaler_init_scale,
        growth_interval=cfg.grad_scaler_growth_interval,
    )
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, cfg.dtype):
        logits, loss = model(x, y)
    if loss is None or not torch.isfinite(loss.float()):
        raise FloatingPointError(f"{cfg.name}: non-finite preflight loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    bad = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if bad:
        raise FloatingPointError(f"{cfg.name}: non-finite preflight gradients: {bad[:12]}")
    if not torch.isfinite(logits.float()).all():
        raise FloatingPointError(f"{cfg.name}: non-finite preflight logits")
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    scaler.step(optimizer)
    scaler.update()

    model.eval()
    model.token_module.clear_output_cache()
    with torch.no_grad(), autocast_context(device, cfg.dtype):
        cold_logits, _ = model(x[:1], None)
        warm_logits, _ = model(x[:1], None)
    if not torch.isfinite(cold_logits.float()).all() or not torch.isfinite(warm_logits.float()).all():
        raise FloatingPointError(f"{cfg.name}: non-finite cached inference logits")
    max_delta = float((cold_logits.float() - warm_logits.float()).abs().max().cpu())
    if max_delta > 1e-5:
        raise RuntimeError(f"{cfg.name}: cold/warm exact-logit mismatch {max_delta}")

    row = {
        "name": cfg.name,
        "seed": cfg.seed,
        "model_kind": cfg.model.token_kind,
        "observer": cfg.observer_design,
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "autocast_dtype": cfg.dtype,
        "logits_dtype": str(logits.dtype),
        "loss": float(loss.detach().float().cpu()),
        "max_cold_warm_logit_delta": max_delta,
        "grad_scaler_scale": float(scaler.get_scale()),
        "finite_gradients": True,
        "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated(device) / 2**20),
    }
    json_dump(output_path, row)
    print(json.dumps(row, sort_keys=True), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    run_preflight(args.task)


if __name__ == "__main__":
    main()
