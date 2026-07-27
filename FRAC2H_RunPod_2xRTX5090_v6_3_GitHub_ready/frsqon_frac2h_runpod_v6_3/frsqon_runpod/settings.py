from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int_list(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    value = os.environ.get(name)
    if not value:
        return default
    parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not parsed:
        raise ValueError(f"{name} must contain at least one integer GPU id")
    return parsed


@dataclass(frozen=True)
class RunpodSettings:
    """Locked RunPod execution settings for the FRAC-2H v6.3 experiment.

    Independent model/seed runs are distributed across GPUs. A single scientific
    run always stays on one GPU, preserving its batch size, optimizer trajectory,
    and token budget. This is intentionally job-level parallelism rather than DDP.
    """

    artifact_version: str = "6.3.0-runpod"
    experiment_name: str = "frsqon_frac2h_wikitext103_runpod_v6_3"

    # Persistent paths. RunPod's standard templates commonly mount the pod volume
    # at /workspace. Override FRSQON_WORKSPACE if a different mount is configured.
    workspace: Path = field(
        default_factory=lambda: Path(os.environ.get("FRSQON_WORKSPACE", "/workspace")).expanduser()
    )

    screen_seeds: tuple[int, ...] = (1103, 2203)
    confirmatory_seeds: tuple[int, ...] = (1337, 2027, 3407, 4513, 5651, 6781, 7907)
    vocab_size: int = 8192

    # Fixed scientific work budget. These values do not depend on GPU throughput.
    teacher_steps: int = 3000
    final_steps: int = 2400
    screen_steps: int = 450
    final_prefit_steps: int = 300
    screen_prefit_steps: int = 120

    batch_size: int = 32
    gradient_accumulation_steps: int = 2
    dtype: str = field(default_factory=lambda: os.environ.get("FRSQON_DTYPE", "float16"))

    # Two independent workers for a 2x RTX 5090 pod by default.
    gpu_ids: tuple[int, ...] = field(
        default_factory=lambda: _env_int_list("FRSQON_GPU_IDS", (0, 1))
    )
    max_parallel_runs: int = field(
        default_factory=lambda: int(os.environ.get("FRSQON_MAX_PARALLEL_RUNS", "2"))
    )

    force_retrain: bool = field(
        default_factory=lambda: _env_bool("FRSQON_FORCE_RETRAIN", False)
    )
    save_resume_checkpoints: bool = field(
        default_factory=lambda: _env_bool("FRSQON_SAVE_RESUME_CHECKPOINTS", False)
    )
    archive_resume_checkpoints: bool = field(
        default_factory=lambda: _env_bool("FRSQON_ARCHIVE_RESUME_CHECKPOINTS", False)
    )

    model_hard_wall_seconds: int = 26 * 60
    screen_hard_wall_seconds: int = 8 * 60

    relation_token_limit: int = 8_000_000
    relation_positive_factor: int = 16
    relation_negative_factor: int = 8
    relation_per_token_positive: int = 6
    negative_sampling_mode: str = "exclude_observed_positive"

    primary_alpha: float = 0.05
    observer_noninferiority_margin: float = 0.002
    bootstrap_superblock_size: int = 32
    screen_variance_penalty: float = 0.25

    # Console behavior.
    console_log_interval: int = 50

    @property
    def all_teacher_seeds(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.screen_seeds + self.confirmatory_seeds)))

    @property
    def run_root(self) -> Path:
        return self.workspace / "frsqon_runs" / self.experiment_name

    @property
    def data_root(self) -> Path:
        return self.workspace / "frsqon_data" / "wikitext103_full_v1"

    @property
    def artifacts_root(self) -> Path:
        return self.workspace / "frsqon_artifacts"

    @property
    def logs_root(self) -> Path:
        return self.run_root / "orchestrator_logs"

    @property
    def confirmatory_model_count(self) -> int:
        return 11

    @property
    def tokens_per_teacher_run(self) -> int:
        return (
            self.teacher_steps
            * self.batch_size
            * 256
            * self.gradient_accumulation_steps
        )

    @property
    def tokens_per_final_run(self) -> int:
        return (
            self.final_steps
            * self.batch_size
            * 256
            * self.gradient_accumulation_steps
        )

    def validate(self) -> None:
        if set(self.screen_seeds) & set(self.confirmatory_seeds):
            raise ValueError("screening and confirmatory seeds must be disjoint")
        if len(self.screen_seeds) < 2:
            raise ValueError("at least two screening seeds are required")
        if len(self.confirmatory_seeds) < 7:
            raise ValueError("at least seven confirmatory seeds are required")
        if self.max_parallel_runs <= 0:
            raise ValueError("max_parallel_runs must be positive")
        if self.max_parallel_runs > len(self.gpu_ids):
            raise ValueError("max_parallel_runs cannot exceed the number of configured GPU ids")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError(f"unsupported dtype: {self.dtype}")
        if min(
            self.teacher_steps,
            self.final_steps,
            self.screen_steps,
            self.final_prefit_steps,
            self.screen_prefit_steps,
            self.batch_size,
            self.gradient_accumulation_steps,
        ) <= 0:
            raise ValueError("all fixed work-budget values must be positive")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["workspace"] = str(self.workspace)
        payload["run_root"] = str(self.run_root)
        payload["data_root"] = str(self.data_root)
        payload["artifacts_root"] = str(self.artifacts_root)
        payload["all_teacher_seeds"] = list(self.all_teacher_seeds)
        payload["tokens_per_teacher_run"] = self.tokens_per_teacher_run
        payload["tokens_per_final_run"] = self.tokens_per_final_run
        return payload


SETTINGS = RunpodSettings()
