from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from torch.distributed.elastic.multiprocessing.errors import record

from .run_utils import execute_task


@record
def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one FRAC-2H scientific run on one visible GPU")
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    summary = execute_task(args.task)
    print(
        json.dumps(
            {
                "status": "complete",
                "name": summary.get("name"),
                "seed": summary.get("seed"),
                "valid_exact_loss": summary.get("valid_exact_loss"),
                "test_exact_loss": summary.get("test_exact_loss"),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
