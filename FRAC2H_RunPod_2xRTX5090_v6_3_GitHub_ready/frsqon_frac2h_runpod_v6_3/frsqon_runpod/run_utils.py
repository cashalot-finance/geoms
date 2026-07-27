from __future__ import annotations

import json
import math
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from frsqon_final.config import ModelConfig, TrainConfig
from frsqon_final.training import train_run
from frsqon_final.utils import json_dump, sha256_file


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=list)


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def train_config_from_dict(payload: dict[str, Any]) -> TrainConfig:
    data = dict(payload)
    model_payload = dict(data.pop("model"))
    data["model"] = ModelConfig(**model_payload)
    # JSON converts tuples to lists. Restore the fields whose semantic contract is a tuple.
    for key in ("prefit_stage_fractions", "observer_refresh_fractions"):
        if key in data:
            data[key] = tuple(data[key])
    cfg = TrainConfig(**data)
    cfg.validate()
    return cfg


def write_task(path: str | Path, cfg: TrainConfig, require_test: bool, force_retrain: bool) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    json_dump(
        target,
        {
            "config": cfg.to_dict(),
            "require_test": bool(require_test),
            "force_retrain": bool(force_retrain),
        },
    )
    return target


def run_is_valid(run_dir: Path, cfg: TrainConfig, require_test: bool) -> tuple[bool, str]:
    required = [
        run_dir / "RUN_COMPLETE",
        run_dir / "summary.json",
        run_dir / "config.json",
        run_dir / "best_weights.pt",
        run_dir / "valid_block_nll.npy",
    ]
    if require_test:
        required.append(run_dir / "test_block_nll.npy")
    missing = [path.name for path in required if not path.exists()]
    if missing:
        return False, f"missing: {missing}"
    try:
        saved_cfg = load_json(run_dir / "config.json")
        if canonical_json(saved_cfg) != canonical_json(cfg.to_dict()):
            return False, "config mismatch"
        summary = load_json(run_dir / "summary.json")
        if int(summary.get("successful_optimizer_steps", -1)) != int(cfg.max_steps):
            return False, "optimizer step mismatch"
        if int(summary.get("requested_steps", -1)) != int(cfg.max_steps):
            return False, "requested step mismatch"
        if bool(summary.get("truncated_by_wall_limit")):
            return False, "truncated by wall"
        recoveries = int(summary.get("nonfinite_gradient_steps", -1))
        max_consecutive = int(summary.get("max_consecutive_nonfinite_attempts", -1))
        if recoveries < 0 or recoveries > int(cfg.max_nonfinite_recoveries):
            return False, f"mixed-precision recovery count out of bounds: {recoveries}"
        if max_consecutive < 0 or max_consecutive > int(cfg.max_nonfinite_retries_per_step):
            return False, f"consecutive mixed-precision recoveries out of bounds: {max_consecutive}"
        if float(summary.get("optimization_wall_seconds_including_prefit", math.inf)) >= 30 * 60:
            return False, "30-minute training wall violated"
        if summary.get("best_weights_sha256") != sha256_file(run_dir / "best_weights.pt"):
            return False, "weight SHA mismatch"
        finite_required = [
            "valid_exact_loss",
            "inference_warm_tokens_per_second",
            "inference_cold_rebuild_tokens_per_second",
            "inference_cache_build_seconds",
            "inference_batch1_warm_latency_ms",
            "checkpoint_bytes",
            "grad_scaler_initial_scale",
            "grad_scaler_final_scale",
        ]
        if require_test:
            finite_required.append("test_exact_loss")
        for key in finite_required:
            value = float(summary.get(key, np.nan))
            if not np.isfinite(value) or value < 0:
                return False, f"invalid metric: {key}"
    except Exception as exc:
        return False, f"validation exception: {type(exc).__name__}: {exc}"
    return True, "ok"


def quarantine(run_dir: Path, run_root: Path, reason: str) -> Path | None:
    if not run_dir.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        relative = run_dir.relative_to(run_root)
    except ValueError:
        relative = Path(run_dir.name)
    parent = run_root / "quarantine" / relative.parent
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / f"{relative.name}.invalid.{stamp}"
    counter = 1
    while target.exists():
        target = parent / f"{relative.name}.invalid.{stamp}.{counter}"
        counter += 1
    run_dir.rename(target)
    (target / "INVALID_REASON.txt").write_text(reason + "\n", encoding="utf-8")
    return target


def execute_task(task_path: str | Path) -> dict[str, Any]:
    task = load_json(task_path)
    cfg = train_config_from_dict(task["config"])
    require_test = bool(task["require_test"])
    force_retrain = bool(task.get("force_retrain", False))
    run_dir = Path(cfg.out_dir)
    # The run root is three levels above the normal stage output. Use the explicit
    # tag when present and fall back to a conservative ancestor.
    run_root = Path(cfg.tags.get("run_root", run_dir.parents[2] if len(run_dir.parents) >= 3 else run_dir.parent))

    valid, reason = run_is_valid(run_dir, cfg, require_test=require_test)
    if valid and not force_retrain:
        print(f"SKIP valid run: {cfg.name} seed={cfg.seed}", flush=True)
        return load_json(run_dir / "summary.json")
    if run_dir.exists():
        moved = quarantine(run_dir, run_root, "FORCE_RETRAIN" if force_retrain else reason)
        print(f"Quarantined invalid run to {moved}", flush=True)

    print(f"RUN {cfg.name} seed={cfg.seed} -> {run_dir}", flush=True)
    try:
        summary = train_run(cfg)
    except Exception as exc:
        run_dir.mkdir(parents=True, exist_ok=True)
        json_dump(
            run_dir / "RUN_FAILED.json",
            {
                "name": cfg.name,
                "seed": cfg.seed,
                "exception": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        raise
    valid, reason = run_is_valid(run_dir, cfg, require_test=require_test)
    if not valid:
        raise RuntimeError(f"Run completed but failed integrity validation: {reason}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
