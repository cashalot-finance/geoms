from __future__ import annotations

from pathlib import Path

import numpy as np

from frsqon_final.observer import select_observer
from frsqon_final.relations import RelationCandidates


def _relation_file(path: Path, vocab: int = 64) -> Path:
    rng = np.random.default_rng(1)
    edge_set: set[tuple[int, int]] = set()
    while len(edge_set) < 800:
        i, j = rng.integers(0, vocab, size=2)
        if i != j:
            edge_set.add(tuple(sorted((int(i), int(j)))))
    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    targets = rng.random(len(edges)).astype(np.float32)
    confidence = (0.2 + rng.random(len(edges))).astype(np.float32)
    positive = targets > 0.5
    split = 700
    np.savez_compressed(
        path,
        train_edges=edges[:split],
        train_targets=targets[:split],
        train_confidence=confidence[:split],
        train_positive=positive[:split],
        holdout_edges=edges[split:],
        holdout_targets=targets[split:],
        holdout_confidence=confidence[split:],
        holdout_positive=positive[split:],
    )
    return path


def test_observer_designs(tmp_path: Path) -> None:
    relation = RelationCandidates(_relation_file(tmp_path / "relations.npz"))
    rng = np.random.default_rng(2)
    coords = rng.normal(size=(64, 6))
    importance = rng.random(64) + 0.1
    for design in ["random", "knn", "local_task_fisher"]:
        selection = select_observer(
            relation,
            coords,
            design,
            edge_budget=128,
            seed=7,
            token_importance=importance,
            kernel_sigma=0.7,
        )
        assert selection.edges.shape == (128, 2)
        assert np.isfinite(selection.confidence).all()
        assert selection.diagnostics.edge_count == 128
        assert selection.diagnostics.isolated_nodes == 0
        assert selection.diagnostics.kernel_sigma == 0.7
        assert "not global rigidity" in selection.diagnostics.design_scope


def test_fisher_sigma_changes_information(tmp_path: Path) -> None:
    relation = RelationCandidates(_relation_file(tmp_path / "relations_sigma.npz"))
    rng = np.random.default_rng(3)
    coords = rng.normal(size=(64, 6))
    small = select_observer(
        relation, coords, "local_task_fisher", edge_budget=128, seed=9, kernel_sigma=0.35
    )
    large = select_observer(
        relation, coords, "local_task_fisher", edge_budget=128, seed=9, kernel_sigma=1.4
    )
    assert small.diagnostics.fisher_information_median != large.diagnostics.fisher_information_median
