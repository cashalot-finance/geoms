from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    """Architecture configuration shared by every experimental model."""

    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    use_sdpa: bool = True

    # baseline | lowrank | adaptive | hash | geo | frac
    token_kind: str = "baseline"
    factor_rank: int = 40
    geo_dim: int = 16
    geo_hidden: int = 128
    geo_tied: bool = False

    # Frequency-adaptive tiers. For FRAC/hash these are exact residual tiers;
    # for the adaptive control they are the complete tier ranks.
    head_cutoff: int = 1024
    mid_cutoff: int = 4096
    head_rank: int = 32
    mid_rank: int = 16
    tail_rank: int = 8

    # Multi-hash residual sketch.
    hash_buckets: int = 1024
    hash_rank: int = 8
    hash_count: int = 2
    use_radial_feature: bool = True
    use_frequency_feature: bool = True

    def validate(self) -> None:
        if self.vocab_size <= 4:
            raise ValueError("vocab_size must exceed the four reserved SentencePiece IDs")
        if self.block_size <= 0 or self.n_layer <= 0 or self.n_embd <= 0:
            raise ValueError("block_size, n_layer and n_embd must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.token_kind not in {"baseline", "lowrank", "adaptive", "hash", "geo", "frac"}:
            raise ValueError(f"unsupported token_kind: {self.token_kind}")
        if self.factor_rank <= 0:
            raise ValueError("factor_rank must be positive")
        if self.geo_dim < 2:
            raise ValueError("geo_dim must be at least 2")
        if self.geo_hidden <= 0:
            raise ValueError("geo_hidden must be positive")
        if not (0 < self.head_cutoff <= self.mid_cutoff <= self.vocab_size):
            raise ValueError("invalid adaptive residual cutoffs")
        if min(
            self.head_rank,
            self.mid_rank,
            self.tail_rank,
            self.hash_rank,
            self.hash_buckets,
        ) <= 0:
            raise ValueError("all ranks and hash_buckets must be positive")
        if self.hash_count not in {1, 2, 3, 4}:
            raise ValueError("hash_count must be between one and four")


@dataclass
class TrainConfig:
    """One fully specified training run.

    The wall timer begins before teacher factorization/prefit, so all student-side
    preparation is charged to the model under test. Exact final evaluation and the
    separately reported cold/warm inference benchmark are outside the optimization
    wall limit.
    """

    name: str
    seed: int
    model: ModelConfig
    data_dir: str
    out_dir: str

    init_mode: str = "teacher"  # scratch | teacher | continuation
    teacher_checkpoint: str | None = None
    # ``task_fisher`` remains an input alias for backward compatibility; v6 output
    # always labels the method ``local_task_fisher`` because the D-optimal matrices
    # are per-node tangent blocks rather than the full global rigidity matrix.
    observer_design: str = "none"  # none | random | knn | local_task_fisher
    relation_file: str | None = None
    observer_kernel_sigma_mode: str = "learned"  # learned | fixed
    observer_fixed_sigma: float = 1.0

    batch_size: int = 24
    gradient_accumulation_steps: int = 2
    max_steps: int = 2200
    warmup_steps: int = 100
    learning_rate: float = 6e-4
    token_learning_rate: float = 1.2e-3
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    freeze_body_steps: int = 100

    dtype: str = "float16"
    device: str = "cuda"
    deterministic: bool = False

    # Mixed-precision safety. The full-vocabulary geometric decoder can overflow
    # at PyTorch's default initial loss scale on Pascal/P100. Recovered attempts
    # do not count as optimizer steps and are recorded in every run summary.
    grad_scaler_init_scale: float = 4096.0
    grad_scaler_growth_interval: int = 1000
    max_nonfinite_retries_per_step: int = 4
    max_nonfinite_recoveries: int = 16

    eval_interval: int = 200
    eval_batches: int = 32
    log_interval: int = 10
    console_log_interval: int = 50
    console_progress: bool = True
    sample_interval: int = 700
    sample_tokens: int = 300
    hard_wall_seconds: float = 1560.0

    # Multi-stage teacher factorization. Stage boundaries are fractions of
    # prefit_steps: global/shared representation -> hash sketch -> exact tiers.
    prefit_steps: int = 600
    prefit_lr: float = 3e-3
    prefit_batch_tokens: int = 0  # 0 means the full vocabulary
    prefit_frequency_power: float = 0.35
    prefit_stage_fractions: tuple[float, float] = (0.35, 0.68)
    teacher_anchor_weight: float = 0.02
    teacher_anchor_sample: int = 1024

    # Relation objective and scalable observer minibatching.
    relation_target_fraction: float = 0.010
    relation_scale_min: float = 0.0
    relation_scale_max: float = 10.0
    relation_ema_decay: float = 0.98
    isotropy_weight: float = 0.02
    decoder_isometry_weight: float = 0.05
    observer_edge_factor: float = 10.0
    observer_batch_edges: int = 4096
    observer_refresh_fractions: tuple[float, ...] = (0.40, 0.72)
    coord_fisher_decay: float = 0.98

    # Exact inference accounting. These are intentionally small repeated probes;
    # the full test split remains the quality evaluation.
    inference_benchmark_repeats: int = 12
    inference_cold_repeats: int = 3

    save_resume_checkpoint: bool = True
    evaluate_test: bool = True
    tags: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.model.validate()
        if self.init_mode not in {"scratch", "teacher", "continuation"}:
            raise ValueError(f"unsupported init_mode: {self.init_mode}")
        if self.observer_design == "task_fisher":
            self.observer_design = "local_task_fisher"
        if self.observer_design not in {"none", "random", "knn", "local_task_fisher"}:
            raise ValueError(f"unsupported observer_design: {self.observer_design}")
        if self.observer_kernel_sigma_mode not in {"learned", "fixed"}:
            raise ValueError("observer_kernel_sigma_mode must be learned or fixed")
        if self.observer_fixed_sigma <= 0:
            raise ValueError("observer_fixed_sigma must be positive")
        if self.init_mode in {"teacher", "continuation"} and not self.teacher_checkpoint:
            raise ValueError("teacher_checkpoint is required for teacher initialization")
        if self.observer_design != "none" and self.model.token_kind not in {"geo", "frac"}:
            raise ValueError("observer losses require a geometric token module")
        if self.observer_design != "none" and not self.relation_file:
            raise ValueError("observer losses require relation_file")
        if self.max_steps <= 0 or self.batch_size <= 0:
            raise ValueError("max_steps and batch_size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"unsupported dtype: {self.dtype}")
        if self.grad_scaler_init_scale <= 0:
            raise ValueError("grad_scaler_init_scale must be positive")
        if self.grad_scaler_growth_interval <= 0:
            raise ValueError("grad_scaler_growth_interval must be positive")
        if self.max_nonfinite_retries_per_step < 0:
            raise ValueError("max_nonfinite_retries_per_step must be non-negative")
        if self.max_nonfinite_recoveries < 0:
            raise ValueError("max_nonfinite_recoveries must be non-negative")
        if self.hard_wall_seconds <= 0:
            raise ValueError("hard_wall_seconds must be positive")
        if self.observer_batch_edges <= 0:
            raise ValueError("observer_batch_edges must be positive")
        if self.console_log_interval <= 0:
            raise ValueError("console_log_interval must be positive")
        if self.inference_benchmark_repeats <= 0 or self.inference_cold_repeats <= 0:
            raise ValueError("inference benchmark repeat counts must be positive")
        first, second = self.prefit_stage_fractions
        if not (0.0 <= first <= second <= 1.0):
            raise ValueError("prefit_stage_fractions must satisfy 0 <= a <= b <= 1")
        if self.prefit_frequency_power < 0:
            raise ValueError("prefit_frequency_power must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
