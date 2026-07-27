from __future__ import annotations

import threading
import time
from pathlib import Path
from types import MethodType

import pytest

from frsqon_final.config import ModelConfig, TrainConfig
from frsqon_runpod.run_utils import train_config_from_dict
from frsqon_runpod.scheduler import GpuJobScheduler, ScheduledTask, TaskResult
from frsqon_runpod.settings import RunpodSettings


def test_runpod_settings_use_locked_fixed_work_budget(tmp_path: Path) -> None:
    settings = RunpodSettings(workspace=tmp_path)
    settings.validate()
    assert settings.teacher_steps == 3000
    assert settings.final_steps == 2400
    assert settings.screen_steps == 450
    assert settings.final_prefit_steps == 300
    assert settings.screen_prefit_steps == 120
    assert settings.batch_size == 32
    assert settings.gradient_accumulation_steps == 2
    assert settings.force_retrain is False
    assert settings.save_resume_checkpoints is False
    assert settings.archive_resume_checkpoints is False
    assert settings.tokens_per_final_run == 2400 * 32 * 256 * 2


def test_train_config_json_roundtrip_restores_tuples(tmp_path: Path) -> None:
    config = TrainConfig(
        name="roundtrip",
        seed=7,
        model=ModelConfig(
            vocab_size=128,
            block_size=16,
            n_layer=1,
            n_head=2,
            n_embd=16,
            token_kind="baseline",
            head_cutoff=32,
            mid_cutoff=96,
        ),
        data_dir=str(tmp_path / "data"),
        out_dir=str(tmp_path / "out"),
        init_mode="scratch",
        max_steps=3,
        batch_size=2,
        device="cpu",
        dtype="float32",
        prefit_stage_fractions=(0.2, 0.8),
        observer_refresh_fractions=(0.3, 0.9),
        save_resume_checkpoint=False,
    )
    restored = train_config_from_dict(config.to_dict())
    assert restored.to_dict() == config.to_dict()
    assert isinstance(restored.prefit_stage_fractions, tuple)
    assert isinstance(restored.observer_refresh_fractions, tuple)


def test_scheduler_stops_submitting_new_jobs_after_failure(tmp_path: Path) -> None:
    scheduler = GpuJobScheduler(
        gpu_ids=(0, 1),
        max_parallel=2,
        logs_root=tmp_path / "logs",
        status_path=tmp_path / "status.json",
    )
    started: list[str] = []
    lock = threading.Lock()

    def fake_run_one(self, task, stage, worker_module):  # noqa: ANN001
        with lock:
            started.append(task.label)
        if task.label == "task0":
            return TaskResult(task.label, 0, 1, 0.001, tmp_path / "task0.log")
        time.sleep(0.05)
        return TaskResult(task.label, 1, 0, 0.05, tmp_path / f"{task.label}.log")

    scheduler._run_one = MethodType(fake_run_one, scheduler)
    tasks = [
        ScheduledTask(f"task{index}", tmp_path / f"task{index}.json", tmp_path / f"run{index}")
        for index in range(6)
    ]
    with pytest.raises(RuntimeError, match="stopped after"):
        scheduler.run(tasks, "dummy")
    assert set(started).issubset({"task0", "task1"})


def test_existing_dataset_manifest_preserves_original_source_url(tmp_path: Path, monkeypatch) -> None:
    from frsqon_final import data as data_module
    from frsqon_final.utils import json_dump, json_load

    monkeypatch.setattr(
        data_module,
        "MINIMUM_BYTES",
        {"train": 1, "valid": 1, "test": 1},
    )
    raw = tmp_path / "raw" / "wikitext-103-raw"
    raw.mkdir(parents=True)
    for split, filename in data_module.EXPECTED_FILES.items():
        (raw / filename).write_text(f"{split}\n", encoding="utf-8")
    manifest = tmp_path / "dataset_manifest.json"
    json_dump(manifest, {"source_url": "https://example.invalid/original.zip"})

    data_module.prepare_wikitext103(tmp_path)
    rewritten = json_load(manifest)
    assert rewritten["source_url"] == "https://example.invalid/original.zip"
