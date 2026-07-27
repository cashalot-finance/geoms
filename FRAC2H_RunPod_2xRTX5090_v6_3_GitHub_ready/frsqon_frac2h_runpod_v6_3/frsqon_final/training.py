from __future__ import annotations

import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig, TrainConfig
from .data import TokenMemmapDataset
from .model import (
    AdaptiveTieredTokenModule,
    FRACAdaptiveTokenModule,
    GPTLanguageModel,
    GeometricTokenModule,
    HashAdaptiveTokenModule,
    LinearFactorizedTokenModule,
    model_config_from_dict,
)
from .observer import ObserverSelection, select_observer
from .relations import RelationCandidates
from .utils import (
    append_jsonl,
    autocast_context,
    get_environment,
    json_dump,
    make_grad_scaler,
    resolve_device,
    set_seed,
    sha256_file,
    state_dict_to_cpu_half,
)


def _console(cfg: TrainConfig, message: str) -> None:
    if not cfg.console_progress:
        return
    gpu = os.environ.get("FRSQON_GPU_SLOT", os.environ.get("CUDA_VISIBLE_DEVICES", "?"))
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] [gpu={gpu}] [{cfg.name} seed={cfg.seed}] {message}", flush=True)


class LossBalancer:
    """Keep auxiliary losses at a pre-registered fraction of LM loss."""

    def __init__(self, target_fraction: float, decay: float, minimum: float, maximum: float) -> None:
        self.target_fraction = float(target_fraction)
        self.decay = float(decay)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.lm_ema: float | None = None
        self.aux_ema: float | None = None

    def update(self, language: torch.Tensor, auxiliary: torch.Tensor) -> float:
        lm = float(language.detach().float().cpu())
        aux = float(auxiliary.detach().float().cpu())
        if self.lm_ema is None:
            self.lm_ema = lm
            self.aux_ema = aux
        else:
            self.lm_ema = self.decay * self.lm_ema + (1.0 - self.decay) * lm
            self.aux_ema = self.decay * self.aux_ema + (1.0 - self.decay) * aux
        if self.target_fraction <= 0.0 or self.aux_ema is None or self.aux_ema <= 1e-12:
            return 0.0
        scale = self.target_fraction * self.lm_ema / self.aux_ema
        return float(np.clip(scale, self.minimum, self.maximum))


def cosine_learning_rate(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr / cfg.learning_rate
    ratio = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coefficient = 0.5 * (1.0 + math.cos(math.pi * ratio))
    value = cfg.min_lr + coefficient * (cfg.learning_rate - cfg.min_lr)
    return value / cfg.learning_rate


def configure_optimizer(model: GPTLanguageModel, cfg: TrainConfig) -> torch.optim.Optimizer:
    token_ids = {id(parameter) for parameter in model.token_module.parameters()}
    groups: list[dict[str, Any]] = []
    for is_token, base_lr in ((False, cfg.learning_rate), (True, cfg.token_learning_rate)):
        parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and ((id(parameter) in token_ids) == is_token)
        ]
        decay = [parameter for parameter in parameters if parameter.dim() >= 2]
        no_decay = [parameter for parameter in parameters if parameter.dim() < 2]
        if decay:
            groups.append(
                {
                    "params": decay,
                    "weight_decay": cfg.weight_decay,
                    "base_lr": base_lr,
                    "is_token": is_token,
                }
            )
        if no_decay:
            groups.append(
                {
                    "params": no_decay,
                    "weight_decay": 0.0,
                    "base_lr": base_lr,
                    "is_token": is_token,
                }
            )
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))


def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _teacher_parts(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, ModelConfig, dict[str, Any]]:
    payload = _load_checkpoint(checkpoint_path)
    teacher_cfg = model_config_from_dict(payload["model_config"])
    if teacher_cfg.token_kind != "baseline":
        raise ValueError("the factorization teacher must use the standard tied token module")
    teacher = GPTLanguageModel(teacher_cfg)
    teacher.load_state_dict(payload["model_state"], strict=True)
    teacher.eval().to(device)
    with torch.no_grad():
        teacher_weight = teacher.token_module.output_weight().detach().float().clone()
    body = teacher.body_state_dict()
    teacher.to("cpu")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return body, teacher_weight.to(device), teacher_cfg, payload


def _weighted_row_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    normalized = weights / weights.mean().clamp_min(1e-8)
    return (normalized * values).mean()


@torch.no_grad()
def _reconstruction_metrics(
    model: GPTLanguageModel,
    teacher_weight: torch.Tensor,
    frequencies: np.ndarray | None = None,
) -> dict[str, float]:
    input_weight = model.token_module.full_input_weight().float()
    output_weight = model.token_module.output_weight().float()
    target = teacher_weight.float()
    input_row_mse = (input_weight - target).pow(2).mean(dim=-1)
    output_row_mse = (output_weight - target).pow(2).mean(dim=-1)
    input_cosine = F.cosine_similarity(input_weight, target, dim=-1)
    output_cosine = F.cosine_similarity(output_weight, target, dim=-1)
    output = {
        "teacher_input_rmse": float(input_row_mse.mean().sqrt().cpu()),
        "teacher_output_rmse": float(output_row_mse.mean().sqrt().cpu()),
        "teacher_input_cosine": float(input_cosine.mean().cpu()),
        "teacher_output_cosine": float(output_cosine.mean().cpu()),
    }
    if frequencies is not None:
        weight = torch.from_numpy(np.sqrt(np.asarray(frequencies, dtype=np.float64) + 1.0)).to(
            target.device, dtype=torch.float32
        )
        output.update(
            {
                "teacher_frequency_weighted_input_rmse": float(
                    _weighted_row_mean(input_row_mse, weight).sqrt().cpu()
                ),
                "teacher_frequency_weighted_output_rmse": float(
                    _weighted_row_mean(output_row_mse, weight).sqrt().cpu()
                ),
                "teacher_frequency_weighted_input_cosine": float(
                    _weighted_row_mean(input_cosine, weight).cpu()
                ),
                "teacher_frequency_weighted_output_cosine": float(
                    _weighted_row_mean(output_cosine, weight).cpu()
                ),
            }
        )
    return output


def _make_prefit_optimizer(module: torch.nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in module.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("prefit stage has no trainable parameters")
    return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)


def prefit_token_module(
    model: GPTLanguageModel,
    teacher_weight: torch.Tensor,
    frequencies: np.ndarray,
    cfg: TrainConfig,
    out_dir: Path,
) -> dict[str, Any]:
    """Multi-stage frequency-weighted teacher factorization.

    The FRAC factorizer first learns the global manifold, then activates its compact
    hash sketch, and finally the exact high/mid-frequency residual tiers. This makes
    each added degree of freedom explain the residual left by the previous stage.
    """
    token_module = model.token_module
    if isinstance(
        token_module,
        (LinearFactorizedTokenModule, AdaptiveTieredTokenModule, HashAdaptiveTokenModule),
    ):
        token_module.initialize_from_teacher(teacher_weight)
    if isinstance(token_module, GeometricTokenModule):
        token_module.initialize_coordinates_from_teacher(teacher_weight)

    before = _reconstruction_metrics(model, teacher_weight, frequencies)
    if cfg.prefit_steps <= 0 or cfg.model.token_kind == "baseline":
        return {"steps": 0, "seconds": 0.0, "before": before, "after": before}

    frequency = torch.from_numpy(
        np.power(np.asarray(frequencies, dtype=np.float64) + 1.0, cfg.prefit_frequency_power)
    ).to(teacher_weight.device, dtype=torch.float32)
    frequency /= frequency.mean().clamp_min(1e-8)
    vocab_size = teacher_weight.shape[0]
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 991)
    first_boundary = int(round(cfg.prefit_stage_fractions[0] * cfg.prefit_steps))
    second_boundary = int(round(cfg.prefit_stage_fractions[1] * cfg.prefit_steps))

    current_stage = -1
    optimizer: torch.optim.Optimizer | None = None
    best = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stage_best: dict[int, float] = {}
    start = time.perf_counter()

    for step in range(cfg.prefit_steps):
        if isinstance(token_module, (FRACAdaptiveTokenModule, HashAdaptiveTokenModule)):
            stage = 0 if step < first_boundary else (1 if step < second_boundary else 2)
            if stage != current_stage:
                token_module.set_prefit_stage(stage)
                optimizer = _make_prefit_optimizer(token_module, cfg.prefit_lr)
                current_stage = stage
        elif optimizer is None:
            optimizer = _make_prefit_optimizer(token_module, cfg.prefit_lr)
            current_stage = 0
        assert optimizer is not None
        optimizer.zero_grad(set_to_none=True)

        if cfg.prefit_batch_tokens and cfg.prefit_batch_tokens < vocab_size:
            probabilities = frequency.detach().cpu()
            ids = torch.multinomial(
                probabilities,
                cfg.prefit_batch_tokens,
                replacement=True,
                generator=generator,
            ).to(teacher_weight.device)
        else:
            ids = torch.arange(vocab_size, device=teacher_weight.device)

        input_weight = token_module.input_embedding(ids).float()
        output_weight = token_module.output_rows(ids).float()
        target = teacher_weight[ids]
        row_weight = frequency[ids]
        input_mse = (input_weight - target).pow(2).mean(dim=-1)
        output_mse = (output_weight - target).pow(2).mean(dim=-1)
        mse = 0.5 * (
            _weighted_row_mean(input_mse, row_weight)
            + _weighted_row_mean(output_mse, row_weight)
        )
        input_cos = 1.0 - F.cosine_similarity(input_weight, target, dim=-1)
        output_cos = 1.0 - F.cosine_similarity(output_weight, target, dim=-1)
        cosine = 0.5 * (
            _weighted_row_mean(input_cos, row_weight)
            + _weighted_row_mean(output_cos, row_weight)
        )
        loss = mse + 0.01 * cosine
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite token prefit loss")
        loss.backward()
        bad = [
            name
            for name, parameter in token_module.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if bad:
            raise FloatingPointError(f"non-finite prefit gradients: {bad[:10]}")
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in token_module.parameters() if parameter.requires_grad],
            5.0,
        )
        optimizer.step()
        value = float(loss.detach().cpu())
        stage_best[current_stage] = min(stage_best.get(current_stage, float("inf")), value)
        if value < best:
            best = value
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in token_module.state_dict().items()
            }
        if step % 40 == 0 or step + 1 == cfg.prefit_steps:
            append_jsonl(
                out_dir / "prefit_metrics.jsonl",
                {
                    "step": step + 1,
                    "stage": current_stage,
                    "loss": value,
                    "best_loss": best,
                },
            )

    if isinstance(token_module, (FRACAdaptiveTokenModule, HashAdaptiveTokenModule)):
        token_module.set_prefit_stage(2)
    if best_state is not None:
        token_module.load_state_dict(best_state)
    after = _reconstruction_metrics(model, teacher_weight, frequencies)
    return {
        "steps": cfg.prefit_steps,
        "seconds": time.perf_counter() - start,
        "best_loss": best,
        "stage_best": {str(key): value for key, value in stage_best.items()},
        "before": before,
        "after": after,
    }


@torch.no_grad()
def evaluate_sampled(
    model: GPTLanguageModel,
    dataset: TokenMemmapDataset,
    cfg: TrainConfig,
    device: torch.device,
    generator: torch.Generator,
) -> dict[str, float]:
    model.eval()
    output: dict[str, float] = {}
    for split in ("train", "valid"):
        losses: list[float] = []
        for _ in range(cfg.eval_batches):
            x, y = dataset.get_batch(
                split,
                cfg.batch_size,
                cfg.model.block_size,
                device,
                generator,
            )
            with autocast_context(device, cfg.dtype):
                _, loss = model(x, y)
            assert loss is not None
            losses.append(float(loss.float().cpu()))
        mean_loss = float(np.mean(losses))
        output[f"{split}_loss"] = mean_loss
        output[f"{split}_perplexity"] = float(math.exp(min(20.0, mean_loss)))
    model.train()
    return output


@torch.no_grad()
def evaluate_exact(
    model: GPTLanguageModel,
    dataset: TokenMemmapDataset,
    split: str,
    batch_size: int,
    block_size: int,
    device: torch.device,
    dtype: str,
) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    total_loss = 0.0
    total_tokens = 0
    block_losses: list[float] = []
    for x, y, count in dataset.sequential_batches(split, batch_size, block_size, device):
        with autocast_context(device, dtype):
            logits, _ = model(x)
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="none",
            )
        losses = losses.float().reshape(y.shape)
        total_loss += float(losses.sum().cpu())
        total_tokens += count
        block_losses.extend(losses.mean(dim=1).cpu().numpy().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    mean_loss = total_loss / max(1, total_tokens)
    return (
        {
            f"{split}_exact_loss": mean_loss,
            f"{split}_exact_perplexity": float(math.exp(min(20.0, mean_loss))),
            f"{split}_exact_tokens": total_tokens,
            f"{split}_evaluation_seconds": seconds,
            f"{split}_inference_tokens_per_second": total_tokens / max(seconds, 1e-9),
        },
        np.asarray(block_losses, dtype=np.float32),
    )


@torch.no_grad()
def benchmark_inference_modes(
    model: GPTLanguageModel,
    dataset: TokenMemmapDataset,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Measure cache construction, warm throughput and cold-rebuild cost.

    The probe uses one deterministic validation batch and exact full-vocabulary
    logits. ``warm`` reuses the materialized output matrix; ``cold`` clears it
    before every forward. GPU memory deltas expose the resident cost of the exact
    output cache, which parameter counts alone do not capture.
    """

    model.eval()
    iterator = dataset.sequential_batches(
        "valid", cfg.batch_size, cfg.model.block_size, device
    )
    try:
        x, _, _ = next(iterator)
    except StopIteration as exc:
        raise RuntimeError("validation split is too short for inference benchmark") from exc

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    token_module = model.token_module
    token_module.clear_output_cache()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        memory_before = float(torch.cuda.memory_allocated(device) / 2**20)
    else:
        memory_before = 0.0

    synchronize()
    materialize_start = time.perf_counter()
    output_cache = token_module.output_weight_for_forward()
    synchronize()
    cache_build_seconds = time.perf_counter() - materialize_start
    cache_logical_bytes = int(output_cache.numel() * output_cache.element_size())
    if device.type == "cuda":
        memory_after = float(torch.cuda.memory_allocated(device) / 2**20)
    else:
        memory_after = 0.0

    # Warm-up the Transformer kernels without rebuilding the output matrix.
    for _ in range(3):
        with autocast_context(device, cfg.dtype):
            model(x)
    synchronize()

    warm_start = time.perf_counter()
    for _ in range(cfg.inference_benchmark_repeats):
        with autocast_context(device, cfg.dtype):
            model(x)
    synchronize()
    warm_seconds = time.perf_counter() - warm_start
    warm_tokens = int(x.numel()) * cfg.inference_benchmark_repeats

    x_single = x[:1]
    single_start = time.perf_counter()
    for _ in range(cfg.inference_benchmark_repeats):
        with autocast_context(device, cfg.dtype):
            model(x_single)
    synchronize()
    single_seconds = time.perf_counter() - single_start

    cold_times: list[float] = []
    for _ in range(cfg.inference_cold_repeats):
        token_module.clear_output_cache()
        synchronize()
        start = time.perf_counter()
        with autocast_context(device, cfg.dtype):
            model(x)
        synchronize()
        cold_times.append(time.perf_counter() - start)
    cold_seconds = float(np.median(cold_times))
    cold_tokens_per_second = int(x.numel()) / max(cold_seconds, 1e-9)

    # Leave the model in the warm state for any subsequent exact evaluation.
    token_module.clear_output_cache()
    token_module.output_weight_for_forward()
    synchronize()
    if device.type == "cuda":
        peak_memory = float(torch.cuda.max_memory_allocated(device) / 2**20)
    else:
        peak_memory = 0.0
    parameter_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    )
    return {
        "inference_cache_build_seconds": float(cache_build_seconds),
        "inference_output_cache_logical_bytes": float(cache_logical_bytes),
        "inference_parameter_resident_bytes": float(parameter_bytes),
        "inference_gpu_memory_before_cache_mb": memory_before,
        "inference_gpu_memory_after_cache_mb": memory_after,
        "inference_gpu_cache_delta_mb": memory_after - memory_before,
        "inference_gpu_peak_mb": peak_memory,
        "inference_warm_tokens_per_second": warm_tokens / max(warm_seconds, 1e-9),
        "inference_cold_rebuild_tokens_per_second": cold_tokens_per_second,
        "inference_batch1_warm_latency_ms": 1000.0
        * single_seconds
        / cfg.inference_benchmark_repeats,
        "inference_probe_batch_tokens": float(x.numel()),
    }


@torch.no_grad()
def relation_holdout_metrics(
    model: GPTLanguageModel,
    relation: RelationCandidates | None,
    device: torch.device,
) -> dict[str, float]:
    if relation is None or not isinstance(model.token_module, GeometricTokenModule):
        return {}
    edges = torch.from_numpy(relation.holdout_edges).to(device)
    targets = torch.from_numpy(relation.holdout_targets).to(device)
    confidence = torch.from_numpy(relation.holdout_confidence).to(device)
    model.eval()
    coordinates = model.token_module.normalized_coordinates()
    dot = (coordinates[edges[:, 0]] * coordinates[edges[:, 1]]).sum(dim=-1)
    distance = torch.acos(dot.float().clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    sigma = model.token_module.log_sigma.float().exp().clamp(0.1, 5.0)
    predicted = torch.exp(-(distance * distance) / (2.0 * sigma * sigma))
    weight = confidence.float() / confidence.float().mean().clamp_min(1e-8)
    rmse = torch.sqrt((weight * (predicted - targets).pow(2)).mean())
    if float(predicted.std().cpu()) > 1e-12 and float(targets.float().std().cpu()) > 1e-12:
        correlation = torch.corrcoef(torch.stack([predicted, targets.float()]))[0, 1]
        correlation_value = float(correlation.cpu())
    else:
        correlation_value = float("nan")
    return {
        "relation_holdout_rmse": float(rmse.cpu()),
        "relation_holdout_correlation": correlation_value,
        "learned_kernel_sigma": float(sigma.cpu()),
    }


def _save_model_checkpoint(
    path: Path,
    model: GPTLanguageModel,
    cfg: TrainConfig,
    step: int,
    validation_loss: float,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "format_version": 2,
        "name": cfg.name,
        "seed": cfg.seed,
        "step": step,
        "validation_loss": validation_loss,
        "model_config": asdict(cfg.model),
        "train_config": cfg.to_dict(),
        "model_state": state_dict_to_cpu_half(model.state_dict()),
        "extra": extra or {},
    }
    torch.save(payload, path)


def _parameter_snapshot(model: GPTLanguageModel) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().float().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _parameter_delta(model: GPTLanguageModel, before: dict[str, torch.Tensor]) -> float:
    total = 0.0
    for name, parameter in model.named_parameters():
        if name in before:
            difference = parameter.detach().cpu().float() - before[name]
            total += float(torch.sum(difference * difference))
    return math.sqrt(total)


def _set_group_learning_rates(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    step: int,
) -> None:
    multiplier = cosine_learning_rate(step, cfg)
    for group in optimizer.param_groups:
        base_lr = float(group["base_lr"])
        if not bool(group["is_token"]) and step < cfg.freeze_body_steps:
            group["lr"] = 0.0
        else:
            group["lr"] = base_lr * multiplier


def _observer_selection(
    model: GPTLanguageModel,
    cfg: TrainConfig,
    relation: RelationCandidates,
    frequencies: np.ndarray,
    seed: int,
    coord_fisher: torch.Tensor | None,
) -> ObserverSelection:
    coordinates_parameter = model.token_module.coordinates_tensor()
    if coordinates_parameter is None:
        raise RuntimeError("observer selection requires coordinates")
    coordinates = F.normalize(coordinates_parameter.detach().float(), dim=-1).cpu().numpy()
    frequency_importance = np.sqrt(np.asarray(frequencies, dtype=np.float64) + 1.0)
    if coord_fisher is not None:
        fisher = coord_fisher.detach().float().cpu().numpy() + 1e-8
        fisher /= max(float(np.median(fisher[fisher > 0])), 1e-8)
        importance = frequency_importance * np.sqrt(fisher)
    else:
        importance = frequency_importance
    edge_budget = int(round(cfg.observer_edge_factor * cfg.model.vocab_size))
    if cfg.observer_kernel_sigma_mode == "learned":
        if not isinstance(model.token_module, GeometricTokenModule):
            raise RuntimeError("learned observer sigma requires a geometric token module")
        kernel_sigma = float(
            model.token_module.log_sigma.detach().float().exp().clamp(0.1, 5.0).cpu()
        )
    else:
        kernel_sigma = float(cfg.observer_fixed_sigma)
    return select_observer(
        relation,
        coordinates,
        cfg.observer_design,
        edge_budget=edge_budget,
        seed=seed,
        token_importance=importance,
        kernel_sigma=kernel_sigma,
    )


def _observer_to_tensors(
    observer: ObserverSelection,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(observer.edges).to(device),
        torch.from_numpy(observer.targets).to(device),
        torch.from_numpy(observer.confidence).to(device),
    )


def _sample_observer_edges(
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    maximum: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    edges, targets, confidence = tensors
    if len(edges) <= maximum:
        return edges, targets, confidence
    ids = torch.randint(0, len(edges), (maximum,), generator=generator).to(edges.device)
    return edges[ids], targets[ids], confidence[ids]


def train_run(cfg: TrainConfig) -> dict[str, Any]:
    cfg.validate()
    set_seed(cfg.seed, cfg.deterministic)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = not cfg.deterministic
    _console(
        cfg,
        f"START device={device} dtype={cfg.dtype} steps={cfg.max_steps} "
        f"batch={cfg.batch_size} accum={cfg.gradient_accumulation_steps}",
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_dump(out_dir / "config.json", cfg.to_dict())
    json_dump(out_dir / "environment.json", get_environment())

    dataset = TokenMemmapDataset(cfg.data_dir, Path(cfg.data_dir) / "tokenizer.model")
    if dataset.vocab_size != cfg.model.vocab_size:
        raise ValueError(
            f"dataset vocab {dataset.vocab_size} != model vocab {cfg.model.vocab_size}"
        )
    model = GPTLanguageModel(cfg.model, frequencies=dataset.frequencies).to(device)
    teacher_weight: torch.Tensor | None = None
    teacher_payload: dict[str, Any] | None = None
    if cfg.teacher_checkpoint:
        body, teacher_weight, teacher_cfg, teacher_payload = _teacher_parts(
            cfg.teacher_checkpoint, device
        )
        if (
            teacher_cfg.vocab_size != cfg.model.vocab_size
            or teacher_cfg.block_size != cfg.model.block_size
            or teacher_cfg.n_layer != cfg.model.n_layer
            or teacher_cfg.n_head != cfg.model.n_head
            or teacher_cfg.n_embd != cfg.model.n_embd
        ):
            raise ValueError("teacher and student Transformer shapes do not match")
        if cfg.init_mode == "continuation":
            model.load_state_dict(teacher_payload["model_state"], strict=True)
        elif cfg.init_mode == "teacher":
            model.load_body_state_dict(body)

    run_start = time.perf_counter()
    prefit: dict[str, Any] = {"steps": 0, "seconds": 0.0}
    if cfg.init_mode == "teacher":
        assert teacher_weight is not None
        prefit = prefit_token_module(
            model, teacher_weight, dataset.frequencies, cfg, out_dir
        )
    json_dump(out_dir / "prefit_summary.json", prefit)
    if int(prefit.get("steps", 0)) > 0:
        _console(
            cfg,
            f"PREFIT complete steps={int(prefit.get('steps', 0))} "
            f"seconds={float(prefit.get('seconds', 0.0)):.1f}",
        )

    relation = RelationCandidates(cfg.relation_file) if cfg.relation_file else None
    observer: ObserverSelection | None = None
    coord_fisher: torch.Tensor | None = None
    if isinstance(model.token_module, GeometricTokenModule):
        coord_fisher = torch.ones(cfg.model.vocab_size, device=device)
    observer_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    observer_history: list[dict[str, Any]] = []
    if cfg.observer_design != "none":
        assert relation is not None
        observer = _observer_selection(
            model,
            cfg,
            relation,
            dataset.frequencies,
            cfg.seed + 1000,
            coord_fisher=None,
        )
        observer_tensors = _observer_to_tensors(observer, device)
        initial_observer = {"step": 0, **observer.diagnostics.to_dict()}
        observer_history.append(initial_observer)
        json_dump(out_dir / "observer_initial.json", initial_observer)

    optimizer = configure_optimizer(model, cfg)
    scaler = make_grad_scaler(
        device.type == "cuda" and cfg.dtype == "float16",
        init_scale=cfg.grad_scaler_init_scale,
        growth_interval=cfg.grad_scaler_growth_interval,
    )
    train_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 17)
    eval_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 23)
    anchor_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 31)
    observer_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 47)
    balancer = LossBalancer(
        cfg.relation_target_fraction,
        cfg.relation_ema_decay,
        cfg.relation_scale_min,
        cfg.relation_scale_max,
    )
    before = _parameter_snapshot(model)
    counts = model.parameter_counts()
    json_dump(out_dir / "parameter_counts.json", counts)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    best_val = float("inf")
    best_step = -1
    successful_steps = 0
    nonfinite_steps = 0
    consecutive_nonfinite = 0
    max_consecutive_nonfinite = 0
    scaler_initial_scale = float(scaler.get_scale())
    truncated = False
    performed_refresh_steps: set[int] = set()
    refresh_steps = {
        max(1, int(round(fraction * cfg.max_steps)))
        for fraction in cfg.observer_refresh_fractions
    }

    initial_metrics = evaluate_sampled(model, dataset, cfg, device, eval_generator)
    append_jsonl(
        out_dir / "metrics.jsonl",
        {"step": 0, "elapsed_seconds": time.perf_counter() - run_start, **initial_metrics},
    )

    model.train()
    while successful_steps < cfg.max_steps:
        # A recovered mixed-precision overflow retries the same logical optimizer
        # step. Therefore every completed model receives the pre-registered number
        # of successful updates rather than silently losing training budget.
        step = successful_steps
        elapsed_training = time.perf_counter() - run_start
        if elapsed_training >= cfg.hard_wall_seconds:
            truncated = True
            break

        if (
            observer is not None
            and step in refresh_steps
            and step not in performed_refresh_steps
            and relation is not None
        ):
            observer = _observer_selection(
                model,
                cfg,
                relation,
                dataset.frequencies,
                cfg.seed + 1000 + step,
                coord_fisher=coord_fisher,
            )
            observer_tensors = _observer_to_tensors(observer, device)
            record = {"step": step, **observer.diagnostics.to_dict()}
            observer_history.append(record)
            json_dump(out_dir / f"observer_step_{step}.json", record)
            performed_refresh_steps.add(step)

        _set_group_learning_rates(optimizer, cfg, step)
        optimizer.zero_grad(set_to_none=True)
        accumulation_sums = {
            "language_loss": 0.0,
            "relation_raw": 0.0,
            "isotropy": 0.0,
            "isometry": 0.0,
            "relation_scale": 0.0,
            "teacher_anchor": 0.0,
            "total_loss": 0.0,
        }
        for _ in range(cfg.gradient_accumulation_steps):
            x, y = dataset.get_batch(
                "train",
                cfg.batch_size,
                cfg.model.block_size,
                device,
                train_generator,
            )
            with autocast_context(device, cfg.dtype):
                _, language_loss = model(x, y)
                assert language_loss is not None

                relation_raw = language_loss * 0.0
                isotropy = language_loss * 0.0
                isometry = language_loss * 0.0
                relation_scale = 0.0
                if observer is not None:
                    assert observer_tensors is not None
                    edges, targets, confidence = _sample_observer_edges(
                        observer_tensors,
                        cfg.observer_batch_edges,
                        observer_generator,
                    )
                    geometry = model.token_module.geometry_losses(edges, targets, confidence)
                    relation_raw = geometry["relation"]
                    isotropy = geometry["isotropy"]
                    isometry = geometry["isometry"]
                    auxiliary = (
                        relation_raw
                        + cfg.isotropy_weight * isotropy
                        + cfg.decoder_isometry_weight * isometry
                    )
                    relation_scale = balancer.update(language_loss, auxiliary)
                else:
                    auxiliary = relation_raw

                anchor_loss = language_loss * 0.0
                if teacher_weight is not None and cfg.teacher_anchor_weight > 0.0:
                    sample_size = min(cfg.teacher_anchor_sample, cfg.model.vocab_size)
                    ids = torch.randint(
                        0,
                        cfg.model.vocab_size,
                        (sample_size,),
                        generator=anchor_generator,
                    ).to(device)
                    student_input = model.token_module.input_embedding(ids).float()
                    student_output = model.token_module.output_rows(ids).float()
                    target = teacher_weight[ids]
                    anchor_loss = 0.5 * (
                        F.mse_loss(student_input, target)
                        + F.mse_loss(student_output, target)
                    )

                unscaled_total = (
                    language_loss
                    + relation_scale * auxiliary
                    + cfg.teacher_anchor_weight * anchor_loss
                )
                total_loss = unscaled_total / cfg.gradient_accumulation_steps
            scaler.scale(total_loss).backward()
            values = {
                "language_loss": language_loss,
                "relation_raw": relation_raw,
                "isotropy": isotropy,
                "isometry": isometry,
                "teacher_anchor": anchor_loss,
                "total_loss": unscaled_total,
            }
            for key, tensor in values.items():
                accumulation_sums[key] += float(tensor.detach().float().cpu())
            accumulation_sums["relation_scale"] += float(relation_scale)

        scaler.unscale_(optimizer)
        bad_parameters = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if bad_parameters:
            nonfinite_steps += 1
            consecutive_nonfinite += 1
            max_consecutive_nonfinite = max(
                max_consecutive_nonfinite, consecutive_nonfinite
            )
            if not scaler.is_enabled():
                raise FloatingPointError(
                    f"non-finite gradients without an active GradScaler at step {step}: "
                    f"{bad_parameters[:12]}"
                )
            previous_scale = float(scaler.get_scale())
            # GradScaler has already recorded the non-finite values during
            # unscale_. Calling step() is safe: it skips the AdamW update.
            scaler.step(optimizer)
            scaler.update()
            new_scale = float(scaler.get_scale())
            append_jsonl(
                out_dir / "numerical_recovery.jsonl",
                {
                    "logical_step": step + 1,
                    "attempt": consecutive_nonfinite,
                    "total_recoveries": nonfinite_steps,
                    "bad_parameters": bad_parameters[:12],
                    "scale_before": previous_scale,
                    "scale_after": new_scale,
                    "elapsed_seconds": time.perf_counter() - run_start,
                },
            )
            if new_scale >= previous_scale:
                raise FloatingPointError(
                    f"GradScaler failed to reduce scale after non-finite gradients "
                    f"at step {step}: {previous_scale} -> {new_scale}"
                )
            if (
                consecutive_nonfinite > cfg.max_nonfinite_retries_per_step
                or nonfinite_steps > cfg.max_nonfinite_recoveries
            ):
                raise FloatingPointError(
                    f"mixed-precision recovery budget exhausted at step {step}: "
                    f"consecutive={consecutive_nonfinite}, total={nonfinite_steps}, "
                    f"bad={bad_parameters[:12]}"
                )
            optimizer.zero_grad(set_to_none=True)
            continue

        coordinates = model.token_module.coordinates_tensor()
        if coordinates is not None and coordinates.grad is not None and coord_fisher is not None:
            grad_score = coordinates.grad.detach().float().pow(2).sum(dim=-1)
            coord_fisher.mul_(cfg.coord_fisher_decay).add_(
                grad_score, alpha=1.0 - cfg.coord_fisher_decay
            )

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).detach().cpu()
        )
        previous_scale = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        new_scale = float(scaler.get_scale())
        if new_scale < previous_scale:
            raise FloatingPointError(
                f"GradScaler detected an unclassified overflow at step {step}; "
                f"scale {previous_scale} -> {new_scale}"
            )
        successful_steps += 1
        consecutive_nonfinite = 0

        if step % cfg.log_interval == 0 or step + 1 == cfg.max_steps:
            divisor = float(cfg.gradient_accumulation_steps)
            elapsed_now = time.perf_counter() - run_start
            step_row = {
                "step": step + 1,
                "elapsed_seconds": elapsed_now,
                "grad_norm": grad_norm,
                "scaler": new_scale,
                "successful_steps": successful_steps,
                **{key: value / divisor for key, value in accumulation_sums.items()},
            }
            append_jsonl(out_dir / "train_steps.jsonl", step_row)
            if (step + 1) % cfg.console_log_interval == 0 or step + 1 == cfg.max_steps:
                rate = (step + 1) / max(elapsed_now, 1e-9)
                remaining = max(0, cfg.max_steps - step - 1) / max(rate, 1e-9)
                _console(
                    cfg,
                    f"STEP {step + 1}/{cfg.max_steps} "
                    f"lm={step_row['language_loss']:.4f} total={step_row['total_loss']:.4f} "
                    f"grad={grad_norm:.3f} elapsed={elapsed_now/60:.1f}m "
                    f"eta={remaining/60:.1f}m mem={torch.cuda.max_memory_allocated(device)/2**30:.2f}GiB"
                    if device.type == "cuda"
                    else f"STEP {step + 1}/{cfg.max_steps} lm={step_row['language_loss']:.4f} "
                    f"elapsed={elapsed_now/60:.1f}m eta={remaining/60:.1f}m",
                )

        should_evaluate = (
            (step + 1) % cfg.eval_interval == 0 or step + 1 == cfg.max_steps
        )
        if should_evaluate:
            # Use exactly the same deterministic evaluation batches at every
            # checkpoint so best-model selection is comparable rather than
            # dominated by changing Monte Carlo validation samples.
            eval_generator.manual_seed(cfg.seed + 23)
            metrics = evaluate_sampled(model, dataset, cfg, device, eval_generator)
            row = {
                "step": step + 1,
                "elapsed_seconds": time.perf_counter() - run_start,
                "tokens_seen": successful_steps
                * cfg.batch_size
                * cfg.model.block_size
                * cfg.gradient_accumulation_steps,
                **metrics,
            }
            append_jsonl(out_dir / "metrics.jsonl", row)
            _console(
                cfg,
                f"EVAL step={step + 1} train={metrics['train_loss']:.4f} "
                f"valid={metrics['valid_loss']:.4f} best={min(best_val, metrics['valid_loss']):.4f}",
            )
            if metrics["valid_loss"] < best_val:
                best_val = metrics["valid_loss"]
                best_step = step + 1
                _save_model_checkpoint(
                    out_dir / "best_weights.pt",
                    model,
                    cfg,
                    step=best_step,
                    validation_loss=best_val,
                )
            model.train()

        if cfg.sample_interval > 0 and (step + 1) % cfg.sample_interval == 0:
            cpu_state = torch.random.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            prefix = torch.tensor([[1]], dtype=torch.long, device=device)
            sample = model.generate(prefix, cfg.sample_tokens)
            (out_dir / f"sample_{step + 1}.txt").write_text(
                dataset.decode(sample[0]), encoding="utf-8"
            )
            torch.random.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            model.train()

    optimization_seconds = time.perf_counter() - run_start
    if best_step < 0:
        eval_generator.manual_seed(cfg.seed + 23)
        metrics = evaluate_sampled(model, dataset, cfg, device, eval_generator)
        best_val = metrics["valid_loss"]
        best_step = successful_steps
        _save_model_checkpoint(
            out_dir / "best_weights.pt",
            model,
            cfg,
            step=best_step,
            validation_loss=best_val,
        )

    if cfg.save_resume_checkpoint:
        torch.save(
            {
                "model_state": state_dict_to_cpu_half(model.state_dict()),
                "model_config": asdict(cfg.model),
                "train_config": cfg.to_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "successful_steps": successful_steps,
            },
            out_dir / "resume_checkpoint.pt",
        )

    best_path = out_dir / "best_weights.pt"
    best_payload = _load_checkpoint(best_path)
    model.load_state_dict(best_payload["model_state"], strict=True)
    model.to(device)
    validation_exact, validation_blocks = evaluate_exact(
        model,
        dataset,
        "valid",
        cfg.batch_size,
        cfg.model.block_size,
        device,
        cfg.dtype,
    )
    test_exact: dict[str, float] = {}
    test_blocks = np.asarray([], dtype=np.float32)
    if cfg.evaluate_test:
        test_exact, test_blocks = evaluate_exact(
            model,
            dataset,
            "test",
            cfg.batch_size,
            cfg.model.block_size,
            device,
            cfg.dtype,
        )
    np.save(out_dir / "valid_block_nll.npy", validation_blocks)
    if cfg.evaluate_test:
        np.save(out_dir / "test_block_nll.npy", test_blocks)

    inference_metrics = benchmark_inference_modes(model, dataset, cfg, device)
    inference_metrics["checkpoint_bytes"] = float(best_path.stat().st_size)

    # A final sample is always generated from the selected best checkpoint.
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    prefix = torch.tensor([[1]], dtype=torch.long, device=device)
    final_sample = model.generate(prefix, cfg.sample_tokens)
    (out_dir / "sample_best.txt").write_text(
        dataset.decode(final_sample[0]), encoding="utf-8"
    )
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)

    reconstruction = (
        _reconstruction_metrics(model, teacher_weight, dataset.frequencies)
        if teacher_weight is not None
        else {}
    )
    relation_metrics = relation_holdout_metrics(model, relation, device)
    parameter_delta = _parameter_delta(model, before)
    peak_memory = (
        torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    )
    total_tokens = (
        successful_steps
        * cfg.batch_size
        * cfg.model.block_size
        * cfg.gradient_accumulation_steps
    )
    total_run_seconds = time.perf_counter() - run_start
    summary: dict[str, Any] = {
        "name": cfg.name,
        "seed": cfg.seed,
        "model_kind": cfg.model.token_kind,
        "init_mode": cfg.init_mode,
        "observer_design": cfg.observer_design,
        "successful_optimizer_steps": successful_steps,
        "nonfinite_gradient_steps": nonfinite_steps,
        "max_consecutive_nonfinite_attempts": max_consecutive_nonfinite,
        "numerical_recovery_used": bool(nonfinite_steps),
        "grad_scaler_initial_scale": scaler_initial_scale,
        "grad_scaler_final_scale": float(scaler.get_scale()),
        "truncated_by_wall_limit": truncated,
        "requested_steps": cfg.max_steps,
        "best_step": best_step,
        "best_sampled_valid_loss": best_val,
        "optimization_wall_seconds_including_prefit": optimization_seconds,
        "total_run_seconds_including_exact_evaluation": total_run_seconds,
        "prefit_seconds": float(prefit.get("seconds", 0.0)),
        "tokens_seen": total_tokens,
        "optimization_tokens_per_second": total_tokens / max(optimization_seconds, 1e-9),
        "parameter_delta_l2": parameter_delta,
        "peak_gpu_memory_mb": peak_memory,
        "parameter_counts": counts,
        "observer": observer.diagnostics.to_dict() if observer is not None else None,
        "observer_history": observer_history,
        "best_weights_sha256": sha256_file(best_path),
        **validation_exact,
        **test_exact,
        **reconstruction,
        **relation_metrics,
        **inference_metrics,
    }
    json_dump(out_dir / "summary.json", summary)
    (out_dir / "RUN_COMPLETE").write_text("ok\n", encoding="utf-8")
    _console(
        cfg,
        f"DONE valid={summary['valid_exact_loss']:.5f} "
        + (f"test={summary['test_exact_loss']:.5f} " if cfg.evaluate_test else "")
        + f"train_minutes={optimization_seconds/60:.2f} total_minutes={total_run_seconds/60:.2f}",
    )
    return summary


def benchmark_train_step(
    model: GPTLanguageModel,
    dataset: TokenMemmapDataset,
    cfg: TrainConfig,
    steps: int = 10,
    relation: RelationCandidates | None = None,
) -> dict[str, float]:
    """Benchmark a complete optimizer step, including accumulation and geometry."""
    device = resolve_device(cfg.device)
    model = model.to(device)
    optimizer = configure_optimizer(model, cfg)
    scaler = make_grad_scaler(
        device.type == "cuda" and cfg.dtype == "float16",
        init_scale=cfg.grad_scaler_init_scale,
        growth_interval=cfg.grad_scaler_growth_interval,
    )
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 6001)
    observer_generator = torch.Generator(device="cpu").manual_seed(cfg.seed + 6002)
    observer_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if cfg.observer_design != "none":
        if relation is None:
            raise ValueError("relation is required to benchmark an observer design")
        observer = _observer_selection(
            model,
            cfg,
            relation,
            dataset.frequencies,
            cfg.seed + 6003,
            coord_fisher=None,
        )
        observer_tensors = _observer_to_tensors(observer, device)
    times: list[float] = []
    successful = 0
    recoveries = 0
    consecutive_nonfinite = 0
    initial_scale = float(scaler.get_scale())
    model.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    while successful < steps:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.gradient_accumulation_steps):
            x, y = dataset.get_batch(
                "train", cfg.batch_size, cfg.model.block_size, device, generator
            )
            with autocast_context(device, cfg.dtype):
                _, language_loss = model(x, y)
                assert language_loss is not None
                auxiliary = language_loss * 0.0
                if observer_tensors is not None:
                    edges, targets, confidence = _sample_observer_edges(
                        observer_tensors, cfg.observer_batch_edges, observer_generator
                    )
                    geometry = model.token_module.geometry_losses(edges, targets, confidence)
                    auxiliary = (
                        geometry["relation"]
                        + cfg.isotropy_weight * geometry["isotropy"]
                        + cfg.decoder_isometry_weight * geometry["isometry"]
                    )
                loss = (
                    language_loss + cfg.relation_target_fraction * auxiliary
                ) / cfg.gradient_accumulation_steps
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        bad = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        if bad:
            recoveries += 1
            consecutive_nonfinite += 1
            if not scaler.is_enabled():
                raise FloatingPointError(
                    f"benchmark produced non-finite gradients without GradScaler: {bad[:8]}"
                )
            previous_scale = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            new_scale = float(scaler.get_scale())
            if new_scale >= previous_scale:
                raise FloatingPointError(
                    f"benchmark GradScaler failed to reduce scale: "
                    f"{previous_scale} -> {new_scale}; bad={bad[:8]}"
                )
            if (
                consecutive_nonfinite > cfg.max_nonfinite_retries_per_step
                or recoveries > cfg.max_nonfinite_recoveries
            ):
                raise FloatingPointError(
                    f"benchmark recovery budget exhausted: consecutive={consecutive_nonfinite}, "
                    f"total={recoveries}, bad={bad[:8]}"
                )
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        previous_scale = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        new_scale = float(scaler.get_scale())
        if new_scale < previous_scale:
            raise FloatingPointError(
                f"benchmark detected an unclassified overflow: "
                f"{previous_scale} -> {new_scale}"
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if successful >= 3:
            times.append(time.perf_counter() - start)
        successful += 1
        consecutive_nonfinite = 0
    if not times:
        raise RuntimeError("benchmark requires at least four successful optimizer steps")
    seconds = float(np.median(times))
    tokens = cfg.batch_size * cfg.model.block_size * cfg.gradient_accumulation_steps
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
    return {
        "seconds_per_optimizer_step": seconds,
        "tokens_per_second": tokens / max(seconds, 1e-9),
        "peak_gpu_memory_mb": float(peak),
        "numerical_recoveries": float(recoveries),
        "grad_scaler_initial_scale": initial_scale,
        "grad_scaler_final_scale": float(scaler.get_scale()),
    }
