from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from frsqon_final.relations import build_relation_candidates


def test_negative_sampling_excludes_observed_positive_npmi(tmp_path: Path) -> None:
    vocab = 16
    # Tokens 4 and 5 co-occur far more often than expected and must never be
    # introduced as a zero-target negative edge.
    sequence = np.asarray(([4, 5] * 2000) + list(range(6, 16)) * 20, dtype=np.uint16)
    train_bin = tmp_path / "train.bin"
    sequence.tofile(train_bin)
    frequencies = np.bincount(sequence.astype(np.int64), minlength=vocab)
    frequency_path = tmp_path / "freq.npy"
    np.save(frequency_path, frequencies)
    output = build_relation_candidates(
        train_bin,
        frequency_path,
        tmp_path / "relations.npz",
        vocab_size=vocab,
        token_limit=len(sequence),
        window=1,
        positive_factor=2,
        negative_factor=2,
        per_token_positive=1,
        negative_sampling_mode="exclude_observed_positive",
        holdout_fraction=0.2,
        seed=7,
    )
    data = np.load(output)
    all_edges = np.concatenate([data["train_edges"], data["holdout_edges"]])
    all_targets = np.concatenate([data["train_targets"], data["holdout_targets"]])
    negatives = {tuple(map(int, edge)) for edge in all_edges[all_targets == 0.0]}
    assert (4, 5) not in negatives
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["negative_positive_conflicts"] == 0
