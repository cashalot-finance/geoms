from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from frsqon_final.utils import json_dump


@dataclass(frozen=True)
class ScheduledTask:
    label: str
    task_path: Path
    run_dir: Path


@dataclass(frozen=True)
class TaskResult:
    label: str
    gpu_id: int
    returncode: int
    seconds: float
    log_path: Path


class GpuJobScheduler:
    """Run independent scientific jobs concurrently, one process per GPU.

    This is deliberately not DDP. Each model/seed run retains its locked batch
    size, accumulation count, optimizer steps, RNG seed and token budget. The
    second GPU shortens the experiment matrix wall time without changing an
    individual optimization trajectory.
    """

    def __init__(
        self,
        gpu_ids: Iterable[int],
        max_parallel: int,
        logs_root: Path,
        status_path: Path,
    ) -> None:
        self.gpu_ids = tuple(int(value) for value in gpu_ids)
        if not self.gpu_ids:
            raise ValueError("at least one GPU id is required")
        if max_parallel <= 0 or max_parallel > len(self.gpu_ids):
            raise ValueError("max_parallel must be between one and the number of GPU ids")
        self.max_parallel = int(max_parallel)
        self.logs_root = Path(logs_root)
        self.logs_root.mkdir(parents=True, exist_ok=True)
        self.status_path = Path(status_path)
        self._gpu_queue: queue.Queue[int] = queue.Queue()
        for gpu_id in self.gpu_ids[: self.max_parallel]:
            self._gpu_queue.put(gpu_id)
        self._print_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._status: dict = {}

    def _print(self, text: str) -> None:
        with self._print_lock:
            print(text, flush=True)

    def _write_status(self) -> None:
        with self._status_lock:
            json_dump(self.status_path, self._status)

    def _run_one(self, task: ScheduledTask, stage: str, worker_module: str) -> TaskResult:
        gpu_id = self._gpu_queue.get()
        started = time.perf_counter()
        safe_label = "".join(
            char if char.isalnum() or char in "-_." else "_" for char in task.label
        )
        log_path = self.logs_root / stage / f"{safe_label}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = f"[{stage}] [GPU {gpu_id}] [{task.label}]"
        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": str(gpu_id),
                "FRSQON_GPU_SLOT": str(gpu_id),
                "PYTHONUNBUFFERED": "1",
                "PYTHONHASHSEED": "0",
            }
        )
        command = [sys.executable, "-u", "-m", worker_module, "--task", str(task.task_path)]
        self._print(f"{prefix} START")
        with self._status_lock:
            self._status.setdefault("active", {})[task.label] = {
                "gpu": gpu_id,
                "stage": stage,
                "task": str(task.task_path),
                "run_dir": str(task.run_dir),
                "started_unix": time.time(),
                "log": str(log_path),
            }
        self._write_status()

        returncode = 127
        launch_error = ""
        try:
            with log_path.open("a", encoding="utf-8", buffering=1) as log:
                log.write(f"COMMAND: {' '.join(command)}\n")
                try:
                    process = subprocess.Popen(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        env=env,
                    )
                    assert process.stdout is not None
                    for line in process.stdout:
                        line = line.rstrip("\n")
                        log.write(line + "\n")
                        self._print(f"{prefix} {line}")
                    returncode = process.wait()
                except Exception as exc:  # capture worker-launch failures in stage status
                    launch_error = f"{type(exc).__name__}: {exc}"
                    log.write(launch_error + "\n")
                    log.write(traceback.format_exc() + "\n")
                    self._print(f"{prefix} LAUNCH ERROR {launch_error}")
        finally:
            self._gpu_queue.put(gpu_id)

        seconds = time.perf_counter() - started
        with self._status_lock:
            self._status.setdefault("active", {}).pop(task.label, None)
            bucket = "completed" if returncode == 0 else "failed"
            self._status.setdefault(bucket, {})[task.label] = {
                "gpu": gpu_id,
                "stage": stage,
                "seconds": seconds,
                "returncode": returncode,
                "log": str(log_path),
                "run_dir": str(task.run_dir),
                "launch_error": launch_error,
            }
        self._write_status()
        if returncode == 0:
            self._print(f"{prefix} DONE in {seconds/60:.2f} min")
        else:
            self._print(f"{prefix} FAILED exit={returncode}; log={log_path}")
        return TaskResult(task.label, gpu_id, returncode, seconds, log_path)

    def run(
        self,
        tasks: Iterable[ScheduledTask],
        stage: str,
        worker_module: str = "frsqon_runpod.worker",
    ) -> list[TaskResult]:
        """Execute a stage with at most ``max_parallel`` in-flight jobs.

        Submission is incremental. After the first failed job, no new task is
        started; any already-running sibling job is allowed to finish cleanly.
        This prevents an early configuration failure from consuming the rest of
        the expensive stage budget.
        """

        task_list = list(tasks)
        if not task_list:
            return []
        stage_start = time.perf_counter()
        self._status = {
            "stage": stage,
            "total": len(task_list),
            "started_unix": time.time(),
            "active": {},
            "completed": {},
            "failed": {},
            "not_started_after_failure": {},
        }
        self._write_status()
        self._print(
            f"\n=== STAGE {stage}: {len(task_list)} tasks, "
            f"GPUs={self.gpu_ids[:self.max_parallel]} ==="
        )

        results: list[TaskResult] = []
        failures: list[TaskResult] = []
        next_index = 0
        halted = False

        with ThreadPoolExecutor(
            max_workers=self.max_parallel,
            thread_name_prefix=f"frsqon-{stage}",
        ) as pool:
            futures: dict[Future[TaskResult], ScheduledTask] = {}

            def submit_one() -> bool:
                nonlocal next_index
                if next_index >= len(task_list):
                    return False
                task = task_list[next_index]
                next_index += 1
                futures[pool.submit(self._run_one, task, stage, worker_module)] = task
                return True

            for _ in range(min(self.max_parallel, len(task_list))):
                submit_one()

            while futures:
                future = next(as_completed(tuple(futures)))
                task = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # defensive: _run_one should return a failure result
                    fallback_log = self.logs_root / stage / f"{task.label}.scheduler_error.log"
                    fallback_log.parent.mkdir(parents=True, exist_ok=True)
                    fallback_log.write_text(traceback.format_exc(), encoding="utf-8")
                    result = TaskResult(task.label, -1, 126, 0.0, fallback_log)
                    self._print(
                        f"[{stage}] [{task.label}] scheduler exception: "
                        f"{type(exc).__name__}: {exc}"
                    )
                results.append(result)
                if result.returncode != 0:
                    failures.append(result)
                    halted = True
                if not halted:
                    submit_one()

                elapsed = time.perf_counter() - stage_start
                completed_count = len(results)
                mean = sum(value.seconds for value in results) / max(1, completed_count)
                remaining = len(task_list) - completed_count
                eta = mean * remaining / max(1, self.max_parallel)
                self._print(
                    f"=== {stage} progress {completed_count}/{len(task_list)}; "
                    f"elapsed={elapsed/3600:.2f}h ETA~{eta/3600:.2f}h ==="
                )

        if halted and next_index < len(task_list):
            with self._status_lock:
                for task in task_list[next_index:]:
                    self._status["not_started_after_failure"][task.label] = {
                        "stage": stage,
                        "task": str(task.task_path),
                        "run_dir": str(task.run_dir),
                    }
            self._write_status()

        if failures:
            details = ", ".join(
                f"{item.label} (GPU {item.gpu_id}, {item.log_path})" for item in failures
            )
            raise RuntimeError(
                f"Stage {stage} stopped after {len(failures)} failed task(s): {details}"
            )
        self._print(
            f"=== STAGE {stage} COMPLETE in "
            f"{(time.perf_counter()-stage_start)/3600:.2f}h ===\n"
        )
        return sorted(results, key=lambda item: item.label)
