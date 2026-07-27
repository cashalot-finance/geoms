from __future__ import annotations

import numpy as np
import pandas as pd

from frsqon_final.analysis import holm_adjust, paired_delta_statistics


def test_paired_delta_statistics_and_holm() -> None:
    seeds = [1, 2, 3, 4, 5]
    frame = pd.DataFrame(
        [
            *[{"name": "base", "seed": seed, "test_exact_loss": 3.0 + 0.01 * index} for index, seed in enumerate(seeds)],
            *[{"name": "model", "seed": seed, "test_exact_loss": 2.97 + 0.01 * index} for index, seed in enumerate(seeds)],
        ]
    )
    result = paired_delta_statistics(
        frame, "model", "base", bootstrap_draws=2000, seed=4, null_margin=0.002
    )
    assert result["n"] == 5
    assert result["delta_mean"] < 0
    assert result["bootstrap_ci_high"] < 0
    adjusted = holm_adjust({"a": 0.01, "b": 0.03, "c": 0.2})
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"]
    assert np.isfinite(adjusted["a"])
