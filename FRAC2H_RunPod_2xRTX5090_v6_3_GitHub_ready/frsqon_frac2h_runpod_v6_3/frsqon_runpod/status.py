from __future__ import annotations

import json
from pathlib import Path

from .settings import SETTINGS


def main() -> None:
    status_path = SETTINGS.run_root / "RUNPOD_STATUS.json"
    print(f"Experiment: {SETTINGS.experiment_name}")
    print(f"Run root:   {SETTINGS.run_root}")
    print(f"Artifacts:  {SETTINGS.artifacts_root}")
    if not status_path.exists():
        print("No status file yet. The pipeline may not have started.")
        return
    status = json.loads(status_path.read_text(encoding="utf-8"))
    print(f"Stage:      {status.get('stage')}")
    print(f"Total:      {status.get('total')}")
    completed = status.get("completed", {})
    failed = status.get("failed", {})
    active = status.get("active", {})
    print(f"Completed:  {len(completed)}")
    print(f"Active:     {len(active)}")
    print(f"Failed:     {len(failed)}")
    for label, row in active.items():
        print(f"  ACTIVE GPU {row.get('gpu')}: {label} -> {row.get('log')}")
    for label, row in failed.items():
        print(f"  FAILED GPU {row.get('gpu')}: {label} -> {row.get('log')}")


if __name__ == "__main__":
    main()
