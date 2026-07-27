from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from frsqon_final.analysis import (
    aggregate_runs,
    build_hypothesis_report,
    collect_summaries,
    hierarchical_superblock_bootstrap,
    paired_seed_statistics,
    pareto_flags,
    write_hypothesis_report,
)
from frsqon_final.config import ModelConfig, TrainConfig
from frsqon_final.data import (
    TokenMemmapDataset,
    encode_wikitext103,
    prepare_wikitext103,
    train_sentencepiece_tokenizer,
)
from frsqon_final.model import GPTLanguageModel, model_config_from_dict
from frsqon_final.relations import RelationCandidates, build_relation_candidates
from frsqon_final.utils import json_dump, sha256_file

from .run_utils import load_json, run_is_valid, write_task
from .scheduler import GpuJobScheduler, ScheduledTask
from .settings import SETTINGS, RunpodSettings


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Pipeline:
    def __init__(self, settings: RunpodSettings) -> None:
        self.s = settings
        self.s.validate()
        self.run_root = settings.run_root.resolve()
        self.env_root = self.run_root / "environment"
        self.teachers_root = self.run_root / "teachers"
        self.screen_root = self.run_root / "screen"
        self.results_root = self.run_root / "confirmatory"
        self.analysis_root = self.run_root / "analysis"
        self.data_artifacts_root = self.run_root / "data_artifacts"
        self.tasks_root = self.run_root / "tasks"
        self.project_snapshot_root = self.run_root / "project_snapshot"
        self.tokenizer_dir = self.s.data_root / f"tokenizer_bpe_{self.s.vocab_size}"
        self.encoded_dir = self.s.data_root / f"encoded_bpe_{self.s.vocab_size}"
        self.tokenizer_model = self.encoded_dir / "tokenizer.model"
        self.tokenizer_vocab = self.encoded_dir / "tokenizer.vocab"
        self.relation_dir = self.s.data_root / "relations"
        self.relation_file = self.relation_dir / f"npmi_relations_runpod_v6_3_{self.s.vocab_size}.npz"
        for path in (
            self.run_root,
            self.env_root,
            self.teachers_root,
            self.screen_root,
            self.results_root,
            self.analysis_root,
            self.data_artifacts_root,
            self.tasks_root,
            self.s.data_root,
            self.s.artifacts_root,
            self.s.logs_root,
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.scheduler = GpuJobScheduler(
            self.s.gpu_ids,
            self.s.max_parallel_runs,
            self.s.logs_root,
            self.run_root / "RUNPOD_STATUS.json",
        )
        self.dataset: TokenMemmapDataset | None = None
        self.relation: RelationCandidates | None = None
        self.pre_registration_sha256 = ""
        self.final_lock_sha256 = ""
        self.base_model = self._base_model()
        self.frac_candidates = self._frac_candidates()
        self.teacher_checkpoints: dict[int, Path] = {}
        self.selected_label = ""
        self.selected_candidate: dict[str, Any] = {}
        self.selected_frac_cfg: ModelConfig | None = None
        self.matched_lowrank_rank = 0
        self.matched_adaptive_cfg: ModelConfig | None = None
        self.matched_hash_cfg: ModelConfig | None = None
        self.names = {
            "baseline": "baseline_continuation",
            "lowrank": "lowrank_matched",
            "adaptive": "adaptive_tier_matched",
            "hash": "hash_only_matched",
            "geo_tied": "geo_tied",
            "geo_dual": "geo_dual",
            "frac_none": "frac_no_graph",
            "frac_random": "frac_random",
            "frac_knn": "frac_knn",
            "frac_fisher": "frac_local_task_fisher",
            "frac_scratch": "frac_local_task_fisher_scratch",
        }
        if len(self.names) != self.s.confirmatory_model_count:
            raise AssertionError("confirmatory model count mismatch")

    @staticmethod
    def _base_model() -> ModelConfig:
        return ModelConfig(
            vocab_size=8192,
            block_size=256,
            n_layer=4,
            n_head=8,
            n_embd=256,
            dropout=0.10,
            bias=False,
            use_sdpa=True,
            token_kind="baseline",
            head_cutoff=1024,
            mid_cutoff=4096,
            hash_buckets=1024,
            hash_count=2,
        )

    @staticmethod
    def _frac_candidates() -> list[dict[str, Any]]:
        return [
            {"label": "frac_d8_h96_r24_12_hash8", "geo_dim": 8, "geo_hidden": 96, "head_rank": 24, "mid_rank": 12, "hash_rank": 8},
            {"label": "frac_d10_h128_r24_12_hash8", "geo_dim": 10, "geo_hidden": 128, "head_rank": 24, "mid_rank": 12, "hash_rank": 8},
            {"label": "frac_d12_h128_r20_10_hash8", "geo_dim": 12, "geo_hidden": 128, "head_rank": 20, "mid_rank": 10, "hash_rank": 8},
            {"label": "frac_d8_h128_r32_16_hash8", "geo_dim": 8, "geo_hidden": 128, "head_rank": 32, "mid_rank": 16, "hash_rank": 8},
            {"label": "frac_d10_h96_r20_10_hash12", "geo_dim": 10, "geo_hidden": 96, "head_rank": 20, "mid_rank": 10, "hash_rank": 12},
        ]

    def _print_frame(self, title: str, frame: pd.DataFrame, rows: int = 30) -> None:
        print(f"\n--- {title} ---", flush=True)
        if frame.empty:
            print("<empty>", flush=True)
        else:
            print(frame.head(rows).to_string(index=False), flush=True)

    def source_tree_sha256(self) -> str:
        included: list[Path] = []
        for relative in (
            "frsqon_final",
            "frsqon_runpod",
            "scripts",
            "configs",
            "docs",
            "tests",
            ".github",
        ):
            base = PROJECT_ROOT / relative
            if base.exists():
                included.extend(path for path in base.rglob("*") if path.is_file())
        for name in (
            "pyproject.toml",
            "README.md",
            "RUNPOD_QUICKSTART_RU.md",
            "VALIDATION.md",
            "RELEASE_NOTES.md",
            "LICENSE",
            ".gitignore",
            ".gitattributes",
        ):
            path = PROJECT_ROOT / name
            if path.exists():
                included.append(path)
        digest = hashlib.sha256()
        for path in sorted(set(included), key=lambda value: value.relative_to(PROJECT_ROOT).as_posix()):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            relative = path.relative_to(PROJECT_ROOT).as_posix().encode()
            digest.update(len(relative).to_bytes(8, "little"))
            digest.update(relative)
            digest.update(bytes.fromhex(sha256_file(path)))
        return digest.hexdigest()

    def git_info(self) -> dict[str, Any]:
        def run(*args: str) -> str:
            completed = subprocess.run(
                ["git", "-C", str(PROJECT_ROOT), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            return completed.stdout.strip() if completed.returncode == 0 else ""

        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "remote": run("config", "--get", "remote.origin.url"),
            "dirty": bool(run("status", "--porcelain")),
        }

    def hardware_preflight(self) -> dict[str, Any]:
        print("\n=== Hardware preflight: 2x RTX 5090 / Blackwell ===", flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        visible = torch.cuda.device_count()
        invalid_gpu_ids = [gpu_id for gpu_id in self.s.gpu_ids if gpu_id < 0 or gpu_id >= visible]
        if invalid_gpu_ids:
            raise RuntimeError(
                f"Configured GPU ids {self.s.gpu_ids}, but only visible CUDA indices "
                f"0..{max(visible - 1, 0)} are available; invalid ids={invalid_gpu_ids}"
            )
        cuda_version = torch.version.cuda or "0.0"
        try:
            major_minor = tuple(int(part) for part in cuda_version.split(".")[:2])
        except ValueError:
            major_minor = (0, 0)
        if major_minor < (12, 8):
            raise RuntimeError(
                f"RTX 5090/Blackwell requires a PyTorch CUDA build >=12.8; found {cuda_version}"
            )
        arch_list = torch.cuda.get_arch_list()
        devices = []
        for gpu_id in self.s.gpu_ids:
            props = torch.cuda.get_device_properties(gpu_id)
            torch.cuda.set_device(gpu_id)
            x = torch.randn(2048, 2048, device=f"cuda:{gpu_id}", dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize(gpu_id)
            if not torch.isfinite(y).all():
                raise FloatingPointError(f"GPU {gpu_id} failed FP16 matmul smoke test")
            row = {
                "id": gpu_id,
                "name": props.name,
                "total_memory_gib": props.total_memory / 2**30,
                "capability": list(torch.cuda.get_device_capability(gpu_id)),
                "multi_processor_count": props.multi_processor_count,
            }
            if row["total_memory_gib"] < 24:
                raise RuntimeError(f"GPU {gpu_id} has insufficient VRAM: {row['total_memory_gib']:.1f} GiB")
            devices.append(row)
            print(json.dumps(row, indent=2), flush=True)
            del x, y
        if any(tuple(row["capability"]) == (12, 0) for row in devices) and "sm_120" not in arch_list:
            raise RuntimeError(
                f"PyTorch build does not include sm_120. Compiled architectures: {arch_list}"
            )
        torch.cuda.set_device(self.s.gpu_ids[0])
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
        (self.env_root / "nvidia-smi.txt").write_text(smi.stdout + "\n" + smi.stderr, encoding="utf-8")
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        (self.env_root / "pip-freeze.txt").write_text(freeze, encoding="utf-8")
        (self.env_root / "python.txt").write_text(
            sys.version + "\n" + platform.platform() + "\n", encoding="utf-8"
        )
        payload = {
            "torch_version": torch.__version__,
            "torch_cuda_version": cuda_version,
            "compiled_architectures": arch_list,
            "device_count": visible,
            "configured_gpu_ids": list(self.s.gpu_ids),
            "max_parallel_runs": self.s.max_parallel_runs,
            "parallelism": "independent one-GPU jobs; no DDP; fixed per-run token budget",
            "devices": devices,
            "fixed_work_budget": {
                "teacher_steps": self.s.teacher_steps,
                "final_steps": self.s.final_steps,
                "screen_steps": self.s.screen_steps,
                "final_prefit_steps": self.s.final_prefit_steps,
                "screen_prefit_steps": self.s.screen_prefit_steps,
                "batch_size": self.s.batch_size,
                "gradient_accumulation_steps": self.s.gradient_accumulation_steps,
            },
        }
        json_dump(self.env_root / "hardware_preflight.json", payload)
        return payload

    def run_tests(self) -> None:
        print("\n=== CPU unit/integration tests ===", flush=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(PROJECT_ROOT / "tests")],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        log = completed.stdout + "\n" + completed.stderr
        (self.env_root / "pytest.txt").write_text(log, encoding="utf-8")
        print(log, flush=True)
        if completed.returncode != 0:
            raise RuntimeError("Pre-flight test suite failed")

    def prepare_data(self) -> None:
        print("\n=== Prepare WikiText-103, BPE-8192 and relation candidates ===", flush=True)
        source_env = os.environ.get("FRSQON_DATA_SOURCE")
        source = Path(source_env).expanduser().resolve() if source_env else None
        split_files = prepare_wikitext103(self.s.data_root, source=source)
        source_model = train_sentencepiece_tokenizer(
            split_files["train"], self.tokenizer_dir, vocab_size=self.s.vocab_size
        )
        self.encoded_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_model, self.tokenizer_model)
        shutil.copy2(source_model.with_suffix(".vocab"), self.tokenizer_vocab)
        encoded_paths = encode_wikitext103(
            split_files,
            self.tokenizer_model,
            self.encoded_dir,
            vocab_size=self.s.vocab_size,
        )
        self.relation_dir.mkdir(parents=True, exist_ok=True)
        build_relation_candidates(
            train_bin=encoded_paths["train"],
            train_frequencies=self.encoded_dir / "train_frequencies.npy",
            output_file=self.relation_file,
            vocab_size=self.s.vocab_size,
            dtype_name="uint16",
            token_limit=self.s.relation_token_limit,
            window=2,
            positive_factor=self.s.relation_positive_factor,
            negative_factor=self.s.relation_negative_factor,
            per_token_positive=self.s.relation_per_token_positive,
            holdout_fraction=0.10,
            negative_sampling_mode=self.s.negative_sampling_mode,
            seed=20260727,
        )
        self.dataset = TokenMemmapDataset(self.encoded_dir, self.tokenizer_model)
        self.relation = RelationCandidates(self.relation_file)
        relation_manifest = load_json(self.relation_file.with_suffix(".json"))
        if int(relation_manifest.get("negative_positive_conflicts", -1)) != 0:
            raise RuntimeError("Relation negative-sampling integrity failure")
        for split in ("train", "valid", "test"):
            print(f"{split:5s}: {len(self.dataset.arrays[split]):,} encoded tokens", flush=True)
        print(f"Relation train candidates: {len(self.relation.train_edges):,}", flush=True)
        print(f"Relation holdout candidates: {len(self.relation.holdout_edges):,}", flush=True)

    def write_pre_registration(self, hardware: dict[str, Any]) -> None:
        assert self.dataset is not None
        source_hash = self.source_tree_sha256()
        prereg = {
            "artifact_version": self.s.artifact_version,
            "architecture_name": "FRAC-2H",
            "scope": "classical neural-network vocabulary representation/compression",
            "execution_platform": "RunPod single-node 2x RTX 5090",
            "parallel_execution": {
                "strategy": "job-level parallelism",
                "workers": self.s.max_parallel_runs,
                "gpu_ids": list(self.s.gpu_ids),
                "ddp": False,
                "reason": (
                    "independent model/seed runs are scheduled one per GPU so each run "
                    "retains the same batch, RNG, optimizer steps and token budget"
                ),
            },
            "fixed_work_budget": {
                "teacher_steps": self.s.teacher_steps,
                "final_steps": self.s.final_steps,
                "screen_steps": self.s.screen_steps,
                "final_prefit_steps": self.s.final_prefit_steps,
                "screen_prefit_steps": self.s.screen_prefit_steps,
                "batch_size": self.s.batch_size,
                "gradient_accumulation_steps": self.s.gradient_accumulation_steps,
                "teacher_tokens_per_run": self.s.tokens_per_teacher_run,
                "final_tokens_per_run": self.s.tokens_per_final_run,
            },
            "required_flags": {
                "force_retrain": self.s.force_retrain,
                "save_resume_checkpoints": self.s.save_resume_checkpoints,
                "archive_resume_checkpoints": self.s.archive_resume_checkpoints,
            },
            "mixed_precision": {
                "dtype": self.s.dtype,
                "grad_scaler_init_scale": 4096.0,
                "fp32_geometric_skip_projection": True,
            },
            "dataset": "WikiText-103 raw v1, full official splits",
            "tokenizer": {"type": "deterministic SentencePiece BPE", "vocab_size": self.s.vocab_size},
            "body_model": asdict(self.base_model),
            "screen_candidates": self.frac_candidates,
            "screen_seeds": list(self.s.screen_seeds),
            "confirmatory_seeds": list(self.s.confirmatory_seeds),
            "confirmatory_models": list(self.names.values()),
            "screen_selection_rule": (
                "mean(valid_exact_loss + 0.03*frequency_weighted_teacher_output_rmse "
                "+ 0.01*token_parameter_ratio) + 0.25*SD(run_score)"
            ),
            "test_blinding": "teacher acquisition and screening use evaluate_test=False",
            "observer_scope": "local per-token tangent-block D-optimal approximation; not global rigidity",
            "statistics": {
                "independent_unit": "training seed",
                "alpha": self.s.primary_alpha,
                "observer_noninferiority_margin": self.s.observer_noninferiority_margin,
                "secondary_bootstrap_superblock_size": self.s.bootstrap_superblock_size,
            },
            "hypotheses": {
                "H1": "FRAC no-graph is non-inferior to the strongest matched classical compression control",
                "H2": "dual geometric decoder removes the tied bottleneck",
                "H3": "local task-Fisher is non-inferior to graph controls and superior to at least one",
                "H4": "teacher factorization improves over identical FRAC from scratch",
                "H5_primary": (
                    "<=1.5% relative test-loss gap, >=15% parameter reduction, >=80% warm "
                    "throughput, seed and superblock upper deltas <=0.04"
                ),
            },
            "source_tree_sha256": source_hash,
            "git": self.git_info(),
            "hardware_preflight_sha256": sha256_file(self.env_root / "hardware_preflight.json"),
            "dataset_manifest_sha256": sha256_file(self.s.data_root / "dataset_manifest.json"),
            "encoded_manifest_sha256": sha256_file(self.encoded_dir / "encoded_manifest.json"),
            "relation_sha256": sha256_file(self.relation_file),
            "hardware": hardware,
        }
        path = self.run_root / "PRE_REGISTERED_PROTOCOL.json"
        json_dump(path, prereg)
        self.pre_registration_sha256 = sha256_file(path)
        (self.run_root / "PRE_REGISTERED_PROTOCOL.sha256").write_text(
            f"{self.pre_registration_sha256}  {path.name}\n", encoding="utf-8"
        )
        print("Pre-registration SHA-256:", self.pre_registration_sha256, flush=True)

    def _common_tags(self, stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "artifact_version": self.s.artifact_version,
            "pre_registration_sha256": self.pre_registration_sha256,
            "run_root": str(self.run_root),
            "execution_strategy": "one independent run per GPU",
        }

    def _task(self, stage: str, label: str, cfg: TrainConfig, require_test: bool) -> ScheduledTask:
        task_path = self.tasks_root / stage / f"{label}.json"
        write_task(task_path, cfg, require_test=require_test, force_retrain=self.s.force_retrain)
        return ScheduledTask(label=label, task_path=task_path, run_dir=Path(cfg.out_dir))

    def teacher_configs(self) -> list[TrainConfig]:
        configs = []
        for paired_seed in self.s.all_teacher_seeds:
            teacher_dir = self.teachers_root / "baseline_teacher" / f"seed_{paired_seed}"
            configs.append(
                TrainConfig(
                    name="baseline_teacher",
                    seed=paired_seed + 50_000,
                    model=replace(self.base_model, token_kind="baseline"),
                    data_dir=str(self.encoded_dir),
                    out_dir=str(teacher_dir),
                    init_mode="scratch",
                    batch_size=self.s.batch_size,
                    gradient_accumulation_steps=self.s.gradient_accumulation_steps,
                    max_steps=self.s.teacher_steps,
                    warmup_steps=max(20, self.s.teacher_steps // 20),
                    learning_rate=6e-4,
                    token_learning_rate=6e-4,
                    min_lr=6e-5,
                    weight_decay=0.1,
                    grad_clip=1.0,
                    freeze_body_steps=0,
                    dtype=self.s.dtype,
                    device="cuda",
                    eval_interval=max(50, self.s.teacher_steps // 5),
                    eval_batches=24,
                    log_interval=10,
                    console_log_interval=self.s.console_log_interval,
                    sample_interval=0,
                    sample_tokens=256,
                    hard_wall_seconds=self.s.model_hard_wall_seconds,
                    prefit_steps=0,
                    teacher_anchor_weight=0.0,
                    save_resume_checkpoint=self.s.save_resume_checkpoints,
                    evaluate_test=False,
                    tags={
                        **self._common_tags("teacher"),
                        "paired_seed": paired_seed,
                        "seed_role": "screen" if paired_seed in self.s.screen_seeds else "confirmatory",
                    },
                )
            )
        return configs

    def run_teachers(self) -> None:
        configs = self.teacher_configs()
        tasks = [
            self._task("teachers", f"teacher_seed_{seed}", cfg, require_test=False)
            for seed, cfg in zip(self.s.all_teacher_seeds, configs)
        ]
        self.scheduler.run(tasks, "teachers")
        rows = []
        for seed, cfg in zip(self.s.all_teacher_seeds, configs):
            run_dir = Path(cfg.out_dir)
            valid, reason = run_is_valid(run_dir, cfg, require_test=False)
            if not valid:
                raise RuntimeError(f"Teacher seed {seed} failed validation: {reason}")
            summary = load_json(run_dir / "summary.json")
            self.teacher_checkpoints[seed] = run_dir / "best_weights.pt"
            rows.append({"paired_seed": seed, **summary})
        frame = pd.DataFrame(rows)
        frame.to_csv(self.run_root / "TEACHER_SUMMARIES.csv", index=False)
        self._print_frame(
            "Teacher summaries",
            frame[[
                "paired_seed",
                "best_sampled_valid_loss",
                "valid_exact_loss",
                "successful_optimizer_steps",
                "optimization_wall_seconds_including_prefit",
            ]],
        )

    def screen_configs(self) -> list[tuple[dict[str, Any], int, TrainConfig]]:
        configs: list[tuple[dict[str, Any], int, TrainConfig]] = []
        for candidate in self.frac_candidates:
            model_cfg = replace(
                self.base_model,
                token_kind="frac",
                geo_dim=int(candidate["geo_dim"]),
                geo_hidden=int(candidate["geo_hidden"]),
                head_rank=int(candidate["head_rank"]),
                mid_rank=int(candidate["mid_rank"]),
                hash_rank=int(candidate["hash_rank"]),
            )
            for seed in self.s.screen_seeds:
                out_dir = self.screen_root / candidate["label"] / f"seed_{seed}"
                cfg = TrainConfig(
                    name=candidate["label"],
                    seed=seed,
                    model=model_cfg,
                    data_dir=str(self.encoded_dir),
                    out_dir=str(out_dir),
                    init_mode="teacher",
                    teacher_checkpoint=str(self.teacher_checkpoints[seed]),
                    observer_design="none",
                    batch_size=self.s.batch_size,
                    gradient_accumulation_steps=self.s.gradient_accumulation_steps,
                    max_steps=self.s.screen_steps,
                    warmup_steps=max(10, self.s.screen_steps // 15),
                    learning_rate=4e-4,
                    token_learning_rate=8e-4,
                    min_lr=4e-5,
                    weight_decay=0.1,
                    grad_clip=1.0,
                    freeze_body_steps=min(40, max(0, self.s.screen_steps // 8)),
                    dtype=self.s.dtype,
                    device="cuda",
                    eval_interval=max(25, self.s.screen_steps // 3),
                    eval_batches=24,
                    log_interval=10,
                    console_log_interval=self.s.console_log_interval,
                    sample_interval=0,
                    sample_tokens=192,
                    hard_wall_seconds=self.s.screen_hard_wall_seconds,
                    prefit_steps=self.s.screen_prefit_steps,
                    prefit_lr=3e-3,
                    prefit_frequency_power=0.35,
                    teacher_anchor_weight=0.02,
                    teacher_anchor_sample=1024,
                    save_resume_checkpoint=self.s.save_resume_checkpoints,
                    evaluate_test=False,
                    tags={
                        **self._common_tags("validation_screen"),
                        "candidate": candidate,
                        "screen_seed": seed,
                    },
                )
                configs.append((candidate, seed, cfg))
        return configs

    def run_screen(self) -> None:
        assert self.dataset is not None
        entries = self.screen_configs()
        tasks = [
            self._task("screen", f"{candidate['label']}_seed_{seed}", cfg, require_test=False)
            for candidate, seed, cfg in entries
        ]
        self.scheduler.run(tasks, "screen")
        base_token_parameters = GPTLanguageModel(
            replace(self.base_model, token_kind="baseline"), frequencies=self.dataset.frequencies
        ).parameter_counts()["token_module"]
        rows = []
        for candidate, seed, cfg in entries:
            summary = load_json(Path(cfg.out_dir) / "summary.json")
            token_ratio = summary["parameter_counts"]["token_module"] / base_token_parameters
            reconstruction = float(summary.get("teacher_frequency_weighted_output_rmse", 1.0))
            run_score = float(summary["valid_exact_loss"] + 0.03 * reconstruction + 0.01 * token_ratio)
            rows.append(
                {
                    **candidate,
                    "screen_seed": seed,
                    "run_score": run_score,
                    "valid_exact_loss": summary["valid_exact_loss"],
                    "teacher_frequency_weighted_output_rmse": reconstruction,
                    "token_parameter_ratio": token_ratio,
                    "params_total": summary["parameter_counts"]["total"],
                    "params_token_module": summary["parameter_counts"]["token_module"],
                    "training_seconds": summary["optimization_wall_seconds_including_prefit"],
                }
            )
        run_frame = pd.DataFrame(rows)
        run_csv = self.run_root / "VALIDATION_SCREEN_RUNS.csv"
        run_frame.to_csv(run_csv, index=False)
        candidate_columns = ["label", "geo_dim", "geo_hidden", "head_rank", "mid_rank", "hash_rank"]
        summary_frame = run_frame.groupby(candidate_columns, as_index=False).agg(
            run_score_mean=("run_score", "mean"),
            run_score_std=("run_score", "std"),
            valid_exact_loss_mean=("valid_exact_loss", "mean"),
            valid_exact_loss_std=("valid_exact_loss", "std"),
            teacher_rmse_mean=("teacher_frequency_weighted_output_rmse", "mean"),
            token_parameter_ratio=("token_parameter_ratio", "mean"),
            params_total=("params_total", "mean"),
            params_token_module=("params_token_module", "mean"),
            training_seconds=("training_seconds", "sum"),
        )
        summary_frame["run_score_std"] = summary_frame["run_score_std"].fillna(0.0)
        summary_frame["selection_score"] = (
            summary_frame["run_score_mean"]
            + self.s.screen_variance_penalty * summary_frame["run_score_std"]
        )
        summary_frame = summary_frame.sort_values(
            ["selection_score", "params_token_module"]
        ).reset_index(drop=True)
        summary_csv = self.run_root / "VALIDATION_SCREEN_SUMMARY.csv"
        summary_frame.to_csv(summary_csv, index=False)
        self.selected_label = str(summary_frame.iloc[0]["label"])
        self.selected_candidate = next(
            row for row in self.frac_candidates if row["label"] == self.selected_label
        )
        json_dump(
            self.run_root / "SELECTED_FRAC_CONFIG.json",
            {
                "selected": self.selected_candidate,
                "selection_score": float(summary_frame.iloc[0]["selection_score"]),
                "screen_seeds": list(self.s.screen_seeds),
                "screen_runs_csv_sha256": sha256_file(run_csv),
                "screen_summary_csv_sha256": sha256_file(summary_csv),
                "test_metrics_used": False,
            },
        )
        self._print_frame("Screen runs", run_frame.sort_values(["label", "screen_seed"]))
        self._print_frame("Screen summary", summary_frame)
        print("SELECTED FRAC-2H:", self.selected_candidate, flush=True)

    def _token_parameter_count(self, cfg: ModelConfig) -> int:
        assert self.dataset is not None
        model = GPTLanguageModel(cfg, frequencies=self.dataset.frequencies)
        count = model.parameter_counts()["token_module"]
        del model
        return int(count)

    @staticmethod
    def _choose_not_smaller(frame: pd.DataFrame, target: int, tie_columns: list[str]) -> pd.Series:
        frame = frame.copy()
        frame["delta"] = frame["token_parameters"] - target
        eligible = frame.loc[frame["delta"] >= 0]
        if not eligible.empty:
            return eligible.sort_values(["delta", *tie_columns]).iloc[0]
        return frame.iloc[frame["delta"].abs().argmin()]

    def match_controls_and_lock(self, hardware: dict[str, Any]) -> None:
        self.selected_frac_cfg = replace(
            self.base_model,
            token_kind="frac",
            geo_dim=int(self.selected_candidate["geo_dim"]),
            geo_hidden=int(self.selected_candidate["geo_hidden"]),
            head_rank=int(self.selected_candidate["head_rank"]),
            mid_rank=int(self.selected_candidate["mid_rank"]),
            hash_rank=int(self.selected_candidate["hash_rank"]),
        )
        selected_params = self._token_parameter_count(self.selected_frac_cfg)
        lowrank = pd.DataFrame(
            [
                {
                    "rank": rank,
                    "token_parameters": self._token_parameter_count(
                        replace(self.base_model, token_kind="lowrank", factor_rank=rank)
                    ),
                }
                for rank in range(4, 161)
            ]
        )
        matched = self._choose_not_smaller(lowrank, selected_params, ["rank"])
        self.matched_lowrank_rank = int(matched["rank"])
        matched_lowrank_parameters = int(matched["token_parameters"])

        adaptive_rows = []
        for head_rank in [24, 32, 40, 48, 56, 64, 72, 80]:
            for mid_rank in [8, 12, 16, 20, 24, 28, 32, 40]:
                for tail_rank in [4, 8, 12, 16, 20, 24]:
                    if not (head_rank >= mid_rank >= tail_rank):
                        continue
                    cfg = replace(
                        self.base_model,
                        token_kind="adaptive",
                        head_rank=head_rank,
                        mid_rank=mid_rank,
                        tail_rank=tail_rank,
                    )
                    adaptive_rows.append(
                        {
                            "head_rank": head_rank,
                            "mid_rank": mid_rank,
                            "tail_rank": tail_rank,
                            "token_parameters": self._token_parameter_count(cfg),
                        }
                    )
        adaptive = pd.DataFrame(adaptive_rows).drop_duplicates("token_parameters")
        matched = self._choose_not_smaller(
            adaptive, selected_params, ["head_rank", "mid_rank", "tail_rank"]
        )
        self.matched_adaptive_cfg = replace(
            self.base_model,
            token_kind="adaptive",
            head_rank=int(matched["head_rank"]),
            mid_rank=int(matched["mid_rank"]),
            tail_rank=int(matched["tail_rank"]),
        )
        matched_adaptive_parameters = int(matched["token_parameters"])

        hash_rows = []
        for hidden in [64, 96, 128, 160, 192]:
            for buckets in [512, 1024, 2048, 3072]:
                for hash_rank in [4, 8, 12, 16, 20, 24]:
                    cfg = replace(
                        self.base_model,
                        token_kind="hash",
                        geo_hidden=hidden,
                        head_rank=self.selected_frac_cfg.head_rank,
                        mid_rank=self.selected_frac_cfg.mid_rank,
                        hash_buckets=buckets,
                        hash_rank=hash_rank,
                        hash_count=2,
                    )
                    hash_rows.append(
                        {
                            "geo_hidden": hidden,
                            "hash_buckets": buckets,
                            "hash_rank": hash_rank,
                            "token_parameters": self._token_parameter_count(cfg),
                        }
                    )
        hashes = pd.DataFrame(hash_rows).drop_duplicates("token_parameters")
        matched = self._choose_not_smaller(
            hashes, selected_params, ["geo_hidden", "hash_buckets", "hash_rank"]
        )
        self.matched_hash_cfg = replace(
            self.base_model,
            token_kind="hash",
            geo_hidden=int(matched["geo_hidden"]),
            head_rank=self.selected_frac_cfg.head_rank,
            mid_rank=self.selected_frac_cfg.mid_rank,
            hash_buckets=int(matched["hash_buckets"]),
            hash_rank=int(matched["hash_rank"]),
            hash_count=2,
        )
        matched_hash_parameters = int(matched["token_parameters"])

        lock = {
            "pre_registration_sha256": self.pre_registration_sha256,
            "artifact_version": self.s.artifact_version,
            "selected_frac": asdict(self.selected_frac_cfg),
            "selected_frac_screen_label": self.selected_label,
            "selected_frac_token_parameters": selected_params,
            "matched_controls": {
                "lowrank": {
                    "rank": self.matched_lowrank_rank,
                    "token_parameters": matched_lowrank_parameters,
                },
                "adaptive": {
                    "config": asdict(self.matched_adaptive_cfg),
                    "token_parameters": matched_adaptive_parameters,
                },
                "hash": {
                    "config": asdict(self.matched_hash_cfg),
                    "token_parameters": matched_hash_parameters,
                },
            },
            "names": self.names,
            "screen_seeds": list(self.s.screen_seeds),
            "confirmatory_seeds": list(self.s.confirmatory_seeds),
            "execution_strategy": "two concurrent independent one-GPU runs; no DDP",
            "gpu_ids": list(self.s.gpu_ids),
            "batch_size": self.s.batch_size,
            "gradient_accumulation_steps": self.s.gradient_accumulation_steps,
            "teacher_steps": self.s.teacher_steps,
            "screen_steps": self.s.screen_steps,
            "max_steps": self.s.final_steps,
            "tokens_per_run": self.s.tokens_per_final_run,
            "prefit_steps": self.s.final_prefit_steps,
            "dtype": self.s.dtype,
            "hard_wall_seconds": self.s.model_hard_wall_seconds,
            "observer_design": "local_task_fisher",
            "observer_scope": "per-token tangent-block D-optimal approximation; not global rigidity",
            "observer_kernel_sigma_mode": "learned",
            "observer_edge_factor": float(self.selected_frac_cfg.geo_dim + 2.0),
            "observer_edge_budget": int(round((self.selected_frac_cfg.geo_dim + 2.0) * self.s.vocab_size)),
            "observer_noninferiority_margin": self.s.observer_noninferiority_margin,
            "primary_alpha": self.s.primary_alpha,
            "bootstrap_superblock_size": self.s.bootstrap_superblock_size,
            "relation_target_fraction": 0.02,
            "relation_scale_max": 50.0,
            "relation_negative_sampling": self.s.negative_sampling_mode,
            "test_evaluation": "enabled only after this lock",
            "source_tree_sha256": self.source_tree_sha256(),
            "hardware_preflight_sha256": sha256_file(self.env_root / "hardware_preflight.json"),
            "screen_runs_sha256": sha256_file(self.run_root / "VALIDATION_SCREEN_RUNS.csv"),
            "screen_summary_sha256": sha256_file(self.run_root / "VALIDATION_SCREEN_SUMMARY.csv"),
            "hardware": hardware,
        }
        path = self.run_root / "FINAL_PROTOCOL_LOCK.json"
        json_dump(path, lock)
        self.final_lock_sha256 = sha256_file(path)
        (self.run_root / "FINAL_PROTOCOL_LOCK.sha256").write_text(
            f"{self.final_lock_sha256}  {path.name}\n", encoding="utf-8"
        )
        table = pd.DataFrame(
            [
                {"control": "FRAC selected", "token_parameters": selected_params},
                {"control": "lowrank", "token_parameters": matched_lowrank_parameters},
                {"control": "adaptive", "token_parameters": matched_adaptive_parameters},
                {"control": "hash-only", "token_parameters": matched_hash_parameters},
            ]
        )
        table.to_csv(self.run_root / "MATCHED_CONTROL_PARAMETERS.csv", index=False)
        self._print_frame("Matched control parameters", table)
        print("Final protocol lock SHA-256:", self.final_lock_sha256, flush=True)

    def make_final_config(self, name: str, paired_seed: int) -> TrainConfig:
        assert self.selected_frac_cfg is not None
        assert self.matched_adaptive_cfg is not None
        assert self.matched_hash_cfg is not None
        teacher = str(self.teacher_checkpoints[paired_seed])
        common = dict(
            seed=paired_seed,
            data_dir=str(self.encoded_dir),
            out_dir=str(self.results_root / name / f"seed_{paired_seed}"),
            batch_size=self.s.batch_size,
            gradient_accumulation_steps=self.s.gradient_accumulation_steps,
            max_steps=self.s.final_steps,
            warmup_steps=max(20, self.s.final_steps // 20),
            learning_rate=4e-4,
            token_learning_rate=8e-4,
            min_lr=4e-5,
            weight_decay=0.1,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            dtype=self.s.dtype,
            device="cuda",
            eval_interval=max(50, self.s.final_steps // 5),
            eval_batches=32,
            log_interval=10,
            console_log_interval=self.s.console_log_interval,
            sample_interval=0,
            sample_tokens=300,
            hard_wall_seconds=self.s.model_hard_wall_seconds,
            prefit_steps=self.s.final_prefit_steps,
            prefit_lr=3e-3,
            prefit_frequency_power=0.35,
            teacher_anchor_weight=0.02,
            teacher_anchor_sample=1024,
            relation_target_fraction=0.02,
            relation_scale_min=0.0,
            relation_scale_max=50.0,
            relation_ema_decay=0.98,
            isotropy_weight=0.02,
            decoder_isometry_weight=0.05,
            observer_edge_factor=float(self.selected_frac_cfg.geo_dim + 2.0),
            observer_batch_edges=4096,
            observer_refresh_fractions=(0.45, 0.75),
            coord_fisher_decay=0.98,
            observer_kernel_sigma_mode="learned",
            inference_benchmark_repeats=12,
            inference_cold_repeats=3,
            save_resume_checkpoint=self.s.save_resume_checkpoints,
            evaluate_test=True,
            tags={
                **self._common_tags("confirmatory"),
                "paired_seed": paired_seed,
                "final_protocol_lock_sha256": self.final_lock_sha256,
            },
        )
        if name == self.names["baseline"]:
            return TrainConfig(
                name=name,
                model=replace(self.base_model, token_kind="baseline"),
                init_mode="continuation",
                teacher_checkpoint=teacher,
                observer_design="none",
                relation_file=None,
                freeze_body_steps=0,
                prefit_steps=0,
                teacher_anchor_weight=0.0,
                learning_rate=3e-4,
                token_learning_rate=3e-4,
                min_lr=3e-5,
                **{
                    key: value
                    for key, value in common.items()
                    if key
                    not in {
                        "prefit_steps",
                        "teacher_anchor_weight",
                        "learning_rate",
                        "token_learning_rate",
                        "min_lr",
                    }
                },
            )
        if name == self.names["lowrank"]:
            model_cfg = replace(
                self.base_model, token_kind="lowrank", factor_rank=self.matched_lowrank_rank
            )
            observer = "none"
        elif name == self.names["adaptive"]:
            model_cfg = self.matched_adaptive_cfg
            observer = "none"
        elif name == self.names["hash"]:
            model_cfg = self.matched_hash_cfg
            observer = "none"
        elif name == self.names["geo_tied"]:
            model_cfg = replace(
                self.base_model,
                token_kind="geo",
                geo_dim=self.selected_frac_cfg.geo_dim,
                geo_hidden=self.selected_frac_cfg.geo_hidden,
                geo_tied=True,
            )
            observer = "none"
        elif name == self.names["geo_dual"]:
            model_cfg = replace(
                self.base_model,
                token_kind="geo",
                geo_dim=self.selected_frac_cfg.geo_dim,
                geo_hidden=self.selected_frac_cfg.geo_hidden,
                geo_tied=False,
            )
            observer = "none"
        elif name == self.names["frac_none"]:
            model_cfg = self.selected_frac_cfg
            observer = "none"
        elif name == self.names["frac_random"]:
            model_cfg = self.selected_frac_cfg
            observer = "random"
        elif name == self.names["frac_knn"]:
            model_cfg = self.selected_frac_cfg
            observer = "knn"
        elif name == self.names["frac_fisher"]:
            model_cfg = self.selected_frac_cfg
            observer = "local_task_fisher"
        elif name == self.names["frac_scratch"]:
            return TrainConfig(
                name=name,
                model=self.selected_frac_cfg,
                init_mode="scratch",
                teacher_checkpoint=None,
                observer_design="local_task_fisher",
                relation_file=str(self.relation_file),
                freeze_body_steps=0,
                prefit_steps=0,
                teacher_anchor_weight=0.0,
                **{
                    key: value
                    for key, value in common.items()
                    if key not in {"prefit_steps", "teacher_anchor_weight"}
                },
            )
        else:
            raise KeyError(name)
        return TrainConfig(
            name=name,
            model=model_cfg,
            init_mode="teacher",
            teacher_checkpoint=teacher,
            observer_design=observer,
            relation_file=str(self.relation_file) if observer != "none" else None,
            freeze_body_steps=min(100, max(0, self.s.final_steps // 10)),
            **common,
        )

    def final_configs(self) -> list[TrainConfig]:
        return [
            self.make_final_config(name, seed)
            for seed in self.s.confirmatory_seeds
            for name in self.names.values()
        ]

    def run_model_preflight(self, configs: list[TrainConfig]) -> None:
        representatives = [next(cfg for cfg in configs if cfg.name == name) for name in self.names.values()]
        tasks = []
        for cfg in representatives:
            path = self.tasks_root / "model_preflight" / f"{cfg.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            json_dump(
                path,
                {
                    "config": cfg.to_dict(),
                    "output_path": str(self.env_root / "model_preflight" / f"{cfg.name}.json"),
                },
            )
            tasks.append(ScheduledTask(cfg.name, path, Path(cfg.out_dir)))
        self.scheduler.run(
            tasks,
            "model_preflight",
            worker_module="frsqon_runpod.preflight_worker",
        )
        rows = [load_json(self.env_root / "model_preflight" / f"{name}.json") for name in self.names.values()]
        frame = pd.DataFrame(rows)
        frame.to_csv(self.run_root / "FINAL_MODEL_MIXED_PRECISION_PREFLIGHT.csv", index=False)
        if len(frame) != self.s.confirmatory_model_count or not bool(frame.finite_gradients.all()):
            raise RuntimeError("Final-model mixed-precision preflight did not pass")
        self._print_frame("Final model GPU preflight", frame)

    def write_run_plan(self, configs: list[TrainConfig]) -> None:
        assert self.dataset is not None
        rows = []
        for cfg in configs:
            model = GPTLanguageModel(cfg.model, frequencies=self.dataset.frequencies)
            rows.append(
                {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "model_kind": cfg.model.token_kind,
                    "observer": cfg.observer_design,
                    "init_mode": cfg.init_mode,
                    "max_steps": cfg.max_steps,
                    "batch_size": cfg.batch_size,
                    "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                    "tokens": cfg.max_steps * cfg.batch_size * cfg.model.block_size * cfg.gradient_accumulation_steps,
                    "hard_wall_seconds": cfg.hard_wall_seconds,
                    "params_total_pre_run": model.parameter_counts()["total"],
                }
            )
            del model
        frame = pd.DataFrame(rows)
        frame.to_csv(self.run_root / "FINAL_RUN_PLAN.csv", index=False)
        self._print_frame("Final run plan", frame, rows=15)

    def run_confirmatory(self, configs: list[TrainConfig]) -> None:
        tasks = [
            self._task("confirmatory", f"{cfg.name}_seed_{cfg.seed}", cfg, require_test=True)
            for cfg in configs
        ]
        self.scheduler.run(tasks, "confirmatory")
        progress = []
        for cfg in configs:
            summary = load_json(Path(cfg.out_dir) / "summary.json")
            progress.append(
                {
                    "name": cfg.name,
                    "seed": cfg.seed,
                    "test_exact_loss": summary["test_exact_loss"],
                    "valid_exact_loss": summary["valid_exact_loss"],
                    "params_total": summary["parameter_counts"]["total"],
                    "training_seconds": summary["optimization_wall_seconds_including_prefit"],
                    "tokens_seen": summary["tokens_seen"],
                }
            )
        frame = pd.DataFrame(progress)
        frame.to_csv(self.run_root / "CONFIRMATORY_PROGRESS.csv", index=False)
        self._print_frame("Confirmatory results collected", frame, rows=20)

    def audit(self, configs: list[TrainConfig]) -> dict[str, Any]:
        assert self.dataset is not None
        print("\n=== Integrity audit ===", flush=True)
        rows = []
        for index, cfg in enumerate(configs, start=1):
            run_dir = Path(cfg.out_dir)
            valid, reason = run_is_valid(run_dir, cfg, require_test=True)
            row: dict[str, Any] = {
                "name": cfg.name,
                "seed": cfg.seed,
                "run_dir": str(run_dir),
                "valid": valid,
                "reason": reason,
            }
            if valid:
                summary = load_json(run_dir / "summary.json")
                payload = torch.load(run_dir / "best_weights.pt", map_location="cpu", weights_only=False)
                checkpoint_cfg = model_config_from_dict(payload["model_config"])
                model = GPTLanguageModel(checkpoint_cfg, frequencies=self.dataset.frequencies)
                model.load_state_dict(payload["model_state"], strict=True)
                model.eval()
                with torch.no_grad():
                    probe_ids = torch.randint(0, self.s.vocab_size, (1, 8))
                    logits, _ = model(probe_ids)
                valid_blocks = np.load(run_dir / "valid_block_nll.npy")
                test_blocks = np.load(run_dir / "test_block_nll.npy")
                row.update(
                    {
                        "finite_forward": bool(torch.isfinite(logits).all()),
                        "optimization_seconds": summary["optimization_wall_seconds_including_prefit"],
                        "successful_steps": summary["successful_optimizer_steps"],
                        "requested_steps": summary["requested_steps"],
                        "test_exact_loss": summary["test_exact_loss"],
                        "valid_exact_loss": summary["valid_exact_loss"],
                        "test_blocks": len(test_blocks),
                        "valid_blocks": len(valid_blocks),
                        "warm_tps": summary["inference_warm_tokens_per_second"],
                        "cold_tps": summary["inference_cold_rebuild_tokens_per_second"],
                        "cache_build_seconds": summary["inference_cache_build_seconds"],
                        "cache_delta_mb": summary["inference_gpu_cache_delta_mb"],
                        "checkpoint_bytes": summary["checkpoint_bytes"],
                        "numerical_recoveries": int(summary.get("nonfinite_gradient_steps", 0)),
                        "max_consecutive_recoveries": int(summary.get("max_consecutive_nonfinite_attempts", 0)),
                        "weights_sha256": summary["best_weights_sha256"],
                        "forward_ok": bool(torch.isfinite(logits).all()),
                    }
                )
                del model, payload, logits
            rows.append(row)
            if index % 10 == 0 or index == len(configs):
                print(f"Audit {index}/{len(configs)}", flush=True)
        frame = pd.DataFrame(rows)
        expected = len(self.names) * len(self.s.confirmatory_seeds)
        expected_names = set(self.names.values())
        counts = frame.groupby("name").size().to_dict() if not frame.empty else {}

        # Keep the audit report writable even when one or more runs are invalid.
        # Missing metrics must make the audit fail cleanly, not trigger a secondary
        # KeyError that hides the original failed run and its reason.
        numeric_defaults = {
            "optimization_seconds": np.nan,
            "successful_steps": -1,
            "requested_steps": -2,
            "test_exact_loss": np.nan,
            "valid_exact_loss": np.nan,
            "warm_tps": np.nan,
            "cold_tps": np.nan,
            "cache_build_seconds": np.nan,
            "cache_delta_mb": np.nan,
            "checkpoint_bytes": np.nan,
            "numerical_recoveries": 0,
            "max_consecutive_recoveries": 0,
        }
        for column, default in numeric_defaults.items():
            if column not in frame:
                frame[column] = default
            else:
                frame[column] = frame[column].fillna(default)
        for column in ("valid", "forward_ok"):
            if column not in frame:
                frame[column] = False
            else:
                frame[column] = frame[column].fillna(False).astype(bool)

        finite_columns = [
            "test_exact_loss",
            "valid_exact_loss",
            "warm_tps",
            "cold_tps",
            "cache_build_seconds",
            "cache_delta_mb",
            "checkpoint_bytes",
        ]
        checks = bool(
            len(frame) == expected
            and set(counts) == expected_names
            and all(
                counts.get(name, 0) == len(self.s.confirmatory_seeds)
                for name in expected_names
            )
            and frame["valid"].all()
            and frame["forward_ok"].all()
            and (frame["successful_steps"] == frame["requested_steps"]).all()
            and (frame["optimization_seconds"] < 30 * 60).all()
            and np.isfinite(frame[finite_columns].to_numpy(float)).all()
        )
        data_checks = {
            "dataset_manifest_sha256": sha256_file(self.s.data_root / "dataset_manifest.json"),
            "encoded_manifest_sha256": sha256_file(self.encoded_dir / "encoded_manifest.json"),
            "tokenizer_sha256": sha256_file(self.tokenizer_model),
            "relation_sha256": sha256_file(self.relation_file),
            "final_protocol_lock_sha256": sha256_file(self.run_root / "FINAL_PROTOCOL_LOCK.json"),
            "pre_registration_sha256": sha256_file(self.run_root / "PRE_REGISTERED_PROTOCOL.json"),
            "negative_positive_conflicts": int(
                load_json(self.relation_file.with_suffix(".json")).get("negative_positive_conflicts", -1)
            ),
        }
        checks = checks and data_checks["final_protocol_lock_sha256"] == self.final_lock_sha256
        checks = checks and data_checks["pre_registration_sha256"] == self.pre_registration_sha256
        checks = checks and data_checks["negative_positive_conflicts"] == 0
        audit = {
            "passed": bool(checks),
            "expected_runs": expected,
            "audited_runs": len(frame),
            "counts_by_model": counts,
            "data_checks": data_checks,
            "numerical_recoveries_total": int(frame["numerical_recoveries"].sum()),
            "maximum_consecutive_recoveries": int(frame["max_consecutive_recoveries"].max()),
        }
        frame.to_csv(self.analysis_root / "integrity_audit.csv", index=False)
        json_dump(self.analysis_root / "integrity_audit.json", audit)
        print(json.dumps(audit, indent=2), flush=True)
        if not checks:
            raise RuntimeError("Final integrity audit failed; scientific analysis is blocked")
        return audit

    def analyze(self, audit: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        print("\n=== Statistical analysis and figures ===", flush=True)
        frame = collect_summaries(self.results_root)
        expected = len(self.names) * len(self.s.confirmatory_seeds)
        if len(frame) != expected:
            raise RuntimeError(f"Expected {expected} summaries, found {len(frame)}")
        frame["pareto_optimal_run"] = pareto_flags(frame)
        aggregate = aggregate_runs(frame)
        paired = paired_seed_statistics(frame, self.names["baseline"], metric="test_exact_loss")
        bootstrap_rows = [
            {
                "name": name,
                **hierarchical_superblock_bootstrap(
                    self.results_root,
                    name,
                    self.names["baseline"],
                    draws=20_000 if name == self.names["frac_fisher"] else 10_000,
                    superblock_size=self.s.bootstrap_superblock_size,
                    seed=20260727,
                ),
            }
            for name in self.names.values()
        ]
        bootstrap_frame = pd.DataFrame(bootstrap_rows)
        report = build_hypothesis_report(
            frame,
            self.results_root,
            self.names,
            alpha=self.s.primary_alpha,
            observer_noninferiority_margin=self.s.observer_noninferiority_margin,
            superblock_size=self.s.bootstrap_superblock_size,
        )
        write_hypothesis_report(
            report,
            self.analysis_root / "hypothesis_report.json",
            self.analysis_root / "hypothesis_report.md",
        )
        model_table = frame.groupby("name", sort=False).agg(
            test_loss_mean=("test_exact_loss", "mean"),
            test_loss_std=("test_exact_loss", "std"),
            valid_loss_mean=("valid_exact_loss", "mean"),
            params_total=("params_total", "mean"),
            params_token=("params_token_module", "mean"),
            warm_tps=("inference_warm_tokens_per_second", "mean"),
            cold_tps=("inference_cold_rebuild_tokens_per_second", "mean"),
            cache_build_s=("inference_cache_build_seconds", "mean"),
            cache_delta_mb=("inference_gpu_cache_delta_mb", "mean"),
            cache_logical_bytes=("inference_output_cache_logical_bytes", "mean"),
            parameter_resident_bytes=("inference_parameter_resident_bytes", "mean"),
            batch1_warm_ms=("inference_batch1_warm_latency_ms", "mean"),
            checkpoint_bytes=("checkpoint_bytes", "mean"),
            optimization_tps=("optimization_tokens_per_second", "mean"),
            train_seconds=("optimization_wall_seconds_including_prefit", "mean"),
            peak_gpu_mb=("peak_gpu_memory_mb", "mean"),
            numerical_recoveries=("nonfinite_gradient_steps", "sum"),
            max_consecutive_recoveries=("max_consecutive_nonfinite_attempts", "max"),
        ).reset_index()
        base = model_table.loc[model_table.name == self.names["baseline"]].iloc[0]
        model_table["relative_loss_gap"] = (
            model_table.test_loss_mean - base.test_loss_mean
        ) / base.test_loss_mean
        model_table["total_parameter_reduction"] = 1.0 - model_table.params_total / base.params_total
        model_table["warm_throughput_ratio"] = model_table.warm_tps / base.warm_tps
        model_table["cold_throughput_ratio"] = model_table.cold_tps / base.cold_tps
        model_table["checkpoint_reduction"] = 1.0 - model_table.checkpoint_bytes / base.checkpoint_bytes
        model_table["pareto_optimal_mean"] = pareto_flags(
            model_table.rename(columns={"test_loss_mean": "test_exact_loss"})
        )
        frame.to_csv(self.analysis_root / "run_level_results.csv", index=False)
        aggregate.to_csv(self.analysis_root / "aggregate_results.csv", index=False)
        paired.to_csv(self.analysis_root / "paired_seed_statistics.csv", index=False)
        bootstrap_frame.to_csv(self.analysis_root / "hierarchical_superblock_bootstrap.csv", index=False)
        model_table.to_csv(self.analysis_root / "model_summary.csv", index=False)
        self._make_figures(frame, model_table)
        final_report = self._write_final_report(model_table, report, audit)
        print("PRIMARY PARETO SUCCESS:", report["primary_pareto_success"], flush=True)
        self._print_frame("Model summary", model_table.sort_values("test_loss_mean"))
        return report, final_report

    def _make_figures(self, frame: pd.DataFrame, model_table: pd.DataFrame) -> None:
        order = model_table.sort_values("test_loss_mean")["name"].tolist()
        positions = np.arange(len(order))
        means = [model_table.loc[model_table.name == name, "test_loss_mean"].iloc[0] for name in order]
        stds = [model_table.loc[model_table.name == name, "test_loss_std"].iloc[0] for name in order]
        fig = plt.figure(figsize=(13, 6))
        plt.errorbar(positions, means, yerr=stds, fmt="o", capsize=4, label="mean ± SD")
        for position, name in zip(positions, order):
            values = frame.loc[frame.name == name, "test_exact_loss"].to_numpy()
            plt.scatter(position + np.linspace(-0.10, 0.10, len(values)), values, s=30)
        plt.xticks(positions, order, rotation=38, ha="right")
        plt.ylabel("Exact WikiText-103 test cross-entropy")
        plt.title("Confirmatory exact-test loss across seven paired seeds")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.analysis_root / "test_loss_paired.png", dpi=180)
        plt.close(fig)

        fig = plt.figure(figsize=(10, 6))
        for _, row in model_table.iterrows():
            plt.scatter(row["params_total"], row["test_loss_mean"], s=80)
            plt.annotate(row["name"], (row["params_total"], row["test_loss_mean"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
        plt.xlabel("Total trainable parameters")
        plt.ylabel("Mean exact test cross-entropy")
        plt.title("Quality–parameter plane")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.analysis_root / "quality_parameter_pareto.png", dpi=180)
        plt.close(fig)

        throughput = model_table.sort_values("warm_tps", ascending=False).reset_index(drop=True)
        positions = np.arange(len(throughput))
        fig = plt.figure(figsize=(13, 6))
        plt.bar(positions - 0.19, throughput.warm_tps, width=0.38, label="warm cache")
        plt.bar(positions + 0.19, throughput.cold_tps, width=0.38, label="cold rebuild")
        plt.xticks(positions, throughput.name, rotation=38, ha="right")
        plt.ylabel("Exact-logit tokens/s")
        plt.title("Warm and cold inference throughput")
        plt.legend()
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.analysis_root / "inference_warm_cold.png", dpi=180)
        plt.close(fig)

        checkpoint = model_table.sort_values("checkpoint_bytes")
        fig = plt.figure(figsize=(13, 6))
        plt.bar(checkpoint.name, checkpoint.checkpoint_bytes / 2**20)
        plt.xticks(rotation=38, ha="right")
        plt.ylabel("Checkpoint MiB")
        plt.title("Serialized checkpoint size")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.analysis_root / "checkpoint_size.png", dpi=180)
        plt.close(fig)

        fig = plt.figure(figsize=(11, 6))
        for name in self.names.values():
            curves = []
            for seed in self.s.confirmatory_seeds:
                path = self.results_root / name / f"seed_{seed}" / "metrics.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                curves.append(pd.DataFrame(rows)[["step", "valid_loss"]])
            merged = curves[0].rename(columns={"valid_loss": "v0"})
            for index, curve in enumerate(curves[1:], start=1):
                merged = merged.merge(curve.rename(columns={"valid_loss": f"v{index}"}), on="step", how="inner")
            columns = [column for column in merged if column.startswith("v")]
            plt.plot(merged.step, merged[columns].mean(axis=1), label=name)
        plt.xlabel("Optimizer step")
        plt.ylabel("Sampled validation cross-entropy")
        plt.title("Mean learning curves")
        plt.legend(fontsize=7)
        plt.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.analysis_root / "learning_curves.png", dpi=180)
        plt.close(fig)

    def _write_final_report(
        self,
        model_table: pd.DataFrame,
        report: dict[str, Any],
        audit: dict[str, Any],
    ) -> Path:
        def fmt(value: Any, digits: int = 5) -> str:
            try:
                number = float(value)
                return "nan" if not np.isfinite(number) else f"{number:.{digits}f}"
            except Exception:
                return str(value)

        lines = [
            "# FRAC-2H v6.3 RunPod final confirmatory report",
            "",
            "## Scope",
            "",
            "Classical neural-network vocabulary representation/compression experiment inspired by FR-SQON.",
            "",
            "## Execution lock",
            "",
            f"- Pre-registration SHA-256: `{self.pre_registration_sha256}`",
            f"- Final protocol lock SHA-256: `{self.final_lock_sha256}`",
            f"- Source-tree SHA-256: `{self.source_tree_sha256()}`",
            f"- Dataset manifest SHA-256: `{sha256_file(self.s.data_root / 'dataset_manifest.json')}`",
            f"- Tokenizer SHA-256: `{sha256_file(self.tokenizer_model)}`",
            f"- Relation graph SHA-256: `{sha256_file(self.relation_file)}`",
            f"- GPU execution: `{self.s.max_parallel_runs}` independent one-GPU workers on GPU ids `{self.s.gpu_ids}`",
            f"- Fixed steps: teacher `{self.s.teacher_steps}`, screen `{self.s.screen_steps}`, final `{self.s.final_steps}`",
            f"- Fixed prefits: screen `{self.s.screen_prefit_steps}`, final `{self.s.final_prefit_steps}`",
            f"- Fixed batch/accumulation: `{self.s.batch_size}` / `{self.s.gradient_accumulation_steps}`",
            "",
            "## Selected architecture",
            "",
            f"- Screen winner: `{self.selected_label}`",
            f"- Selected FRAC config: `{json.dumps(self.selected_candidate, sort_keys=True)}`",
            f"- Matched low-rank rank: `{self.matched_lowrank_rank}`",
            f"- Matched adaptive config: `{asdict(self.matched_adaptive_cfg)}`",
            f"- Matched hash-only config: `{asdict(self.matched_hash_cfg)}`",
            "",
            "## Model-level results",
            "",
            "| Model | Test loss mean ± SD | Params | Param reduction | Warm ratio | Cold ratio | Checkpoint reduction | Cache build s | Recoveries | Train min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, row in model_table.sort_values("test_loss_mean").iterrows():
            lines.append(
                f"| {row['name']} | {fmt(row['test_loss_mean'])} ± {fmt(row['test_loss_std'])} "
                f"| {int(row['params_total']):,} | {100*row['total_parameter_reduction']:.2f}% "
                f"| {row['warm_throughput_ratio']:.3f} | {row['cold_throughput_ratio']:.3f} "
                f"| {100*row['checkpoint_reduction']:.2f}% | {row['cache_build_s']:.4f} "
                f"| {int(row['numerical_recoveries'])} | {row['train_seconds']/60:.2f} |"
            )
        lines.extend(["", "## Pre-registered hypothesis decisions", ""])
        for key, value in report["hypotheses"].items():
            lines.extend(
                [
                    f"### {key}",
                    "",
                    f"- Supported: **{value['supported']}**",
                    f"- Criterion: {value['criterion']}",
                ]
            )
            for metric, observed in value.items():
                if metric not in {"supported", "criterion"}:
                    lines.append(f"- {metric}: `{observed}`")
            lines.append("")
        lines.extend(
            [
                "## Final decision",
                "",
                f"**Pre-registered primary Pareto success: {report['primary_pareto_success']}**",
                "",
                "## Interpretation limits",
                "",
                "- One dataset, vocabulary and Transformer scale do not establish universal superiority.",
                "- The observer is a local tangent-block D-optimal approximation, not global rigidity.",
                "- Independent seed is the confirmatory unit; superblock bootstrap is secondary.",
                "- RunPod parallelism changes wall time only: each run has a locked batch, step and token budget.",
                "",
                "## Integrity",
                "",
                f"- Confirmatory runs audited: `{audit['audited_runs']}`",
                f"- Integrity audit passed: `{audit['passed']}`",
                f"- Numerical recoveries total: `{audit['numerical_recoveries_total']}`",
                f"- Maximum consecutive recoveries: `{audit['maximum_consecutive_recoveries']}`",
            ]
        )
        path = self.analysis_root / "FINAL_REPORT.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(path.read_text(encoding="utf-8"), flush=True)
        return path

    def snapshot_project(self) -> None:
        if self.project_snapshot_root.exists():
            shutil.rmtree(self.project_snapshot_root)
        self.project_snapshot_root.mkdir(parents=True)
        for name in (
            "frsqon_final",
            "frsqon_runpod",
            "scripts",
            "configs",
            "docs",
            "tests",
            ".github",
        ):
            source = PROJECT_ROOT / name
            if source.exists():
                shutil.copytree(
                    source,
                    self.project_snapshot_root / name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                )
        for name in (
            "README.md",
            "RUNPOD_QUICKSTART_RU.md",
            "VALIDATION.md",
            "RELEASE_NOTES.md",
            "pyproject.toml",
            "LICENSE",
            ".gitignore",
            ".gitattributes",
        ):
            source = PROJECT_ROOT / name
            if source.exists():
                shutil.copy2(source, self.project_snapshot_root / name)

    def archive(self, final_report: Path, report: dict[str, Any]) -> Path:
        print("\n=== Build reproducibility archive ===", flush=True)
        self.snapshot_project()
        for source in (
            self.s.data_root / "dataset_manifest.json",
            self.encoded_dir / "encoded_manifest.json",
            self.encoded_dir / "train_frequencies.npy",
            self.tokenizer_model,
            self.tokenizer_vocab,
            self.relation_file,
            self.relation_file.with_suffix(".json"),
            self.tokenizer_dir / "tokenizer_manifest.json",
        ):
            if source.exists():
                shutil.copy2(source, self.data_artifacts_root / source.name)
        shutil.copy2(final_report, self.run_root / "FINAL_REPORT.md")
        shutil.copy2(self.analysis_root / "hypothesis_report.md", self.run_root / "HYPOTHESIS_DECISIONS.md")

        def include(path: Path) -> bool:
            relative = path.relative_to(self.run_root)
            parts = set(relative.parts)
            if "__pycache__" in parts or ".pytest_cache" in parts or "quarantine" in parts:
                return False
            if path.suffix == ".pyc" or path.name.endswith(".partial"):
                return False
            if path.name == "resume_checkpoint.pt" and not self.s.archive_resume_checkpoints:
                return False
            return path.is_file()

        lines = []
        for path in sorted(self.run_root.rglob("*")):
            if include(path) and path.name != "SHA256_MANIFEST.txt":
                lines.append(f"{sha256_file(path)}  {path.relative_to(self.run_root).as_posix()}")
        (self.run_root / "SHA256_MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        archive_path = self.s.artifacts_root / f"{self.s.experiment_name}_complete_artifact.zip"
        archive_path.unlink(missing_ok=True)
        stored = {".pt", ".npy", ".npz", ".png", ".model", ".zip"}
        with zipfile.ZipFile(archive_path, "w", allowZip64=True) as archive_file:
            for path in sorted(self.run_root.rglob("*")):
                if not include(path):
                    continue
                relative = Path(self.s.experiment_name) / path.relative_to(self.run_root)
                compression = zipfile.ZIP_STORED if path.suffix.lower() in stored else zipfile.ZIP_DEFLATED
                archive_file.write(path, arcname=relative.as_posix(), compress_type=compression)
        with zipfile.ZipFile(archive_path) as archive_file:
            bad = archive_file.testzip()
            if bad is not None:
                raise RuntimeError(f"Final archive CRC failure: {bad}")
        info = {
            "archive": str(archive_path),
            "artifact_version": self.s.artifact_version,
            "bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
            "crc_ok": True,
            "resume_checkpoints_included": self.s.archive_resume_checkpoints,
            "primary_pareto_success": report["primary_pareto_success"],
            "final_protocol_lock_sha256": self.final_lock_sha256,
        }
        json_dump(self.s.artifacts_root / f"{self.s.experiment_name}_archive_info.json", info)
        (archive_path.with_suffix(archive_path.suffix + ".sha256")).write_text(
            f"{info['sha256']}  {archive_path.name}\n", encoding="utf-8"
        )
        print(json.dumps(info, indent=2), flush=True)
        return archive_path

    def run_all(self) -> None:
        started = time.perf_counter()
        if self.s.force_retrain or self.s.save_resume_checkpoints or self.s.archive_resume_checkpoints:
            print(
                "WARNING: requested flags differ from the locked defaults: "
                f"force={self.s.force_retrain}, save_resume={self.s.save_resume_checkpoints}, "
                f"archive_resume={self.s.archive_resume_checkpoints}",
                flush=True,
            )
        json_dump(self.run_root / "RUNPOD_SETTINGS.json", self.s.to_dict())
        hardware = self.hardware_preflight()
        self.run_tests()
        self.prepare_data()
        self.write_pre_registration(hardware)
        self.run_teachers()
        self.run_screen()
        self.match_controls_and_lock(hardware)
        configs = self.final_configs()
        self.write_run_plan(configs)
        self.run_model_preflight(configs)
        self.run_confirmatory(configs)
        audit = self.audit(configs)
        report, final_report = self.analyze(audit)
        archive = self.archive(final_report, report)
        elapsed = time.perf_counter() - started
        print("\n=== COMPLETE ===", flush=True)
        print(f"Total pipeline wall time: {elapsed/3600:.2f} h", flush=True)
        print(f"Final report: {final_report}", flush=True)
        print(f"Final archive: {archive}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="FRAC-2H RunPod 2x RTX 5090 pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate environment/settings and print the locked workload without downloading data or training",
    )
    args = parser.parse_args()
    pipeline = Pipeline(SETTINGS)
    json_dump(pipeline.run_root / "RUNPOD_SETTINGS.json", SETTINGS.to_dict())
    hardware = pipeline.hardware_preflight()
    pipeline.run_tests()
    if args.dry_run:
        print(json.dumps({"settings": SETTINGS.to_dict(), "hardware": hardware}, indent=2), flush=True)
        return
    pipeline.prepare_data()
    pipeline.write_pre_registration(hardware)
    pipeline.run_teachers()
    pipeline.run_screen()
    pipeline.match_controls_and_lock(hardware)
    configs = pipeline.final_configs()
    pipeline.write_run_plan(configs)
    pipeline.run_model_preflight(configs)
    pipeline.run_confirmatory(configs)
    audit = pipeline.audit(configs)
    report, final_report = pipeline.analyze(audit)
    archive = pipeline.archive(final_report, report)
    print(f"FINAL REPORT: {final_report}", flush=True)
    print(f"FINAL ARCHIVE: {archive}", flush=True)


if __name__ == "__main__":
    main()
