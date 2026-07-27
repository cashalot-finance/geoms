from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .utils import json_dump, sha256_file


def _sample_segments(data: np.memmap, token_limit: int, segments: int) -> list[np.ndarray]:
    total = len(data)
    token_limit = min(token_limit, total)
    segments = max(1, min(segments, token_limit // 1024 if token_limit >= 1024 else 1))
    per_segment = max(2, token_limit // segments)
    if total <= token_limit:
        return [np.asarray(data, dtype=np.int64)]
    starts = np.linspace(0, max(0, total - per_segment - 1), segments, dtype=np.int64)
    return [np.asarray(data[start : start + per_segment], dtype=np.int64) for start in starts]


def _pair_counts(
    data: np.memmap,
    vocab_size: int,
    token_limit: int,
    window: int,
    segments: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    codes: list[np.ndarray] = []
    total_pairs = 0
    for segment in _sample_segments(data, token_limit, segments):
        for offset in range(1, window + 1):
            if len(segment) <= offset:
                continue
            left = segment[:-offset]
            right = segment[offset:]
            lo = np.minimum(left, right)
            hi = np.maximum(left, right)
            mask = lo != hi
            encoded = lo[mask] * vocab_size + hi[mask]
            codes.append(encoded.astype(np.int64, copy=False))
            total_pairs += int(mask.sum())
    if not codes:
        raise RuntimeError("not enough tokens to build relation statistics")
    all_codes = np.concatenate(codes)
    unique, counts = np.unique(all_codes, return_counts=True)
    return unique, counts.astype(np.int64), total_pairs


def _add_edge(
    edge_set: set[tuple[int, int]],
    edges: list[tuple[int, int]],
    i: int,
    j: int,
) -> bool:
    if i == j:
        return False
    edge = (i, j) if i < j else (j, i)
    if edge in edge_set:
        return False
    edge_set.add(edge)
    edges.append(edge)
    return True


def build_relation_candidates(
    train_bin: str | Path,
    train_frequencies: str | Path,
    output_file: str | Path,
    vocab_size: int,
    dtype_name: str = "uint16",
    token_limit: int = 6_000_000,
    window: int = 2,
    positive_factor: int = 10,
    negative_factor: int = 5,
    per_token_positive: int = 4,
    holdout_fraction: float = 0.10,
    negative_sampling_mode: str = "exclude_observed_positive",
    seed: int = 20260727,
) -> Path:
    output_file = Path(output_file)
    manifest_file = output_file.with_suffix(".json")
    train_hash = sha256_file(train_bin)
    frequency_hash = sha256_file(train_frequencies)
    expected_settings = {
        "train_bin_sha256": train_hash,
        "frequency_sha256": frequency_hash,
        "vocab_size": int(vocab_size),
        "dtype": dtype_name,
        "sample_token_limit": int(token_limit),
        "window": int(window),
        "positive_factor": int(positive_factor),
        "negative_factor": int(negative_factor),
        "per_token_positive": int(per_token_positive),
        "holdout_fraction": float(holdout_fraction),
        "negative_sampling_mode": str(negative_sampling_mode),
        "seed": int(seed),
    }
    if output_file.exists() and manifest_file.exists():
        import json
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        settings_match = all(manifest.get(key) == value for key, value in expected_settings.items())
        if settings_match and manifest.get("npz_sha256") == sha256_file(output_file):
            return output_file
        output_file.unlink(missing_ok=True)
        manifest_file.unlink(missing_ok=True)

    data = np.memmap(train_bin, mode="r", dtype=np.dtype(dtype_name))
    frequencies = np.load(train_frequencies).astype(np.float64)
    unique, counts, total_pairs = _pair_counts(
        data, vocab_size, token_limit=token_limit, window=window, segments=32
    )
    left = unique // vocab_size
    right = unique % vocab_size
    pair_probability = counts / max(1.0, float(total_pairs))
    token_probability = frequencies / max(1.0, frequencies.sum())
    expected = token_probability[left] * token_probability[right]
    pmi = np.log((pair_probability + 1e-15) / (expected + 1e-15))
    npmi = pmi / np.maximum(1e-12, -np.log(pair_probability + 1e-15))
    npmi = np.clip(npmi, -1.0, 1.0)
    if negative_sampling_mode not in {"exclude_observed_positive", "unobserved_only"}:
        raise ValueError(
            "negative_sampling_mode must be exclude_observed_positive or unobserved_only"
        )
    observed_positive_codes = np.sort(unique[npmi > 0.0])
    observed_codes = np.sort(unique)
    positive_score = np.maximum(npmi, 0.0) * np.log1p(counts)

    target_positive = min(len(unique), positive_factor * vocab_size)
    pool_size = min(len(unique), max(target_positive * 4, target_positive))
    if pool_size < len(unique):
        pool_ids = np.argpartition(positive_score, -pool_size)[-pool_size:]
    else:
        pool_ids = np.arange(len(unique))
    pool_ids = pool_ids[np.argsort(positive_score[pool_ids])[::-1]]

    selected_ids: list[int] = []
    degree = np.zeros(vocab_size, dtype=np.int32)
    used_ids: set[int] = set()
    for index in pool_ids:
        i = int(left[index])
        j = int(right[index])
        if degree[i] < per_token_positive or degree[j] < per_token_positive:
            selected_ids.append(int(index))
            used_ids.add(int(index))
            degree[i] += 1
            degree[j] += 1
            if len(selected_ids) >= target_positive:
                break
    if len(selected_ids) < target_positive:
        for index in pool_ids:
            index = int(index)
            if index in used_ids:
                continue
            selected_ids.append(index)
            used_ids.add(index)
            if len(selected_ids) >= target_positive:
                break

    positive_edges = np.stack([left[selected_ids], right[selected_ids]], axis=1).astype(np.int64)
    positive_targets = np.clip(npmi[selected_ids], 0.0, 1.0).astype(np.float32)
    positive_confidence = np.sqrt(counts[selected_ids].astype(np.float64))
    median = float(np.median(positive_confidence[positive_confidence > 0]))
    positive_confidence = np.clip(positive_confidence / max(median, 1e-8), 0.25, 8.0).astype(np.float32)

    rng = np.random.default_rng(seed)
    probability = np.sqrt(frequencies + 1.0)
    probability /= probability.sum()
    edge_set = {tuple(map(int, edge)) for edge in positive_edges}
    negative_edges: list[tuple[int, int]] = []
    target_negative = negative_factor * vocab_size
    attempts = 0
    rejected_observed_positive = 0
    rejected_observed_any = 0

    def contains_sorted(values: np.ndarray, code: int) -> bool:
        position = int(np.searchsorted(values, code))
        return position < len(values) and int(values[position]) == int(code)

    while len(negative_edges) < target_negative and attempts < target_negative * 150:
        batch = max(1024, target_negative - len(negative_edges))
        first = rng.choice(vocab_size, size=batch, replace=True, p=probability)
        second = rng.choice(vocab_size, size=batch, replace=True, p=probability)
        for i, j in zip(first.tolist(), second.tolist()):
            i = int(i)
            j = int(j)
            if i == j:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            code = lo * vocab_size + hi
            if contains_sorted(observed_positive_codes, code):
                rejected_observed_positive += 1
                continue
            if negative_sampling_mode == "unobserved_only" and contains_sorted(observed_codes, code):
                rejected_observed_any += 1
                continue
            _add_edge(edge_set, negative_edges, lo, hi)
            if len(negative_edges) >= target_negative:
                break
        attempts += batch
    if len(negative_edges) < target_negative:
        raise RuntimeError("could not sample enough non-conflicting negative relation edges")

    negative_array = np.asarray(negative_edges, dtype=np.int64)
    negative_codes = negative_array[:, 0] * vocab_size + negative_array[:, 1]
    positive_conflicts = int(
        np.sum(
            np.isin(negative_codes, observed_positive_codes, assume_unique=False)
        )
    )
    if positive_conflicts:
        raise RuntimeError(
            f"negative relation set contains {positive_conflicts} observed positive-NPMI pairs"
        )

    all_edges = np.concatenate(
        [positive_edges, negative_array], axis=0
    )
    all_targets = np.concatenate(
        [positive_targets, np.zeros(len(negative_edges), dtype=np.float32)]
    )
    all_confidence = np.concatenate(
        [positive_confidence, np.full(len(negative_edges), 0.35, dtype=np.float32)]
    )
    all_positive = np.concatenate(
        [np.ones(len(positive_edges), dtype=np.bool_), np.zeros(len(negative_edges), dtype=np.bool_)]
    )

    train_ids: list[int] = []
    holdout_ids: list[int] = []
    for label in (False, True):
        ids = np.flatnonzero(all_positive == label)
        rng.shuffle(ids)
        holdout_count = max(1, int(round(len(ids) * holdout_fraction)))
        holdout_ids.extend(ids[:holdout_count].tolist())
        train_ids.extend(ids[holdout_count:].tolist())
    rng.shuffle(train_ids)
    rng.shuffle(holdout_ids)
    train_ids_array = np.asarray(train_ids, dtype=np.int64)
    holdout_ids_array = np.asarray(holdout_ids, dtype=np.int64)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        train_edges=all_edges[train_ids_array],
        train_targets=all_targets[train_ids_array],
        train_confidence=all_confidence[train_ids_array],
        train_positive=all_positive[train_ids_array],
        holdout_edges=all_edges[holdout_ids_array],
        holdout_targets=all_targets[holdout_ids_array],
        holdout_confidence=all_confidence[holdout_ids_array],
        holdout_positive=all_positive[holdout_ids_array],
    )
    json_dump(
        output_file.with_suffix(".json"),
        {
            "train_bin": str(Path(train_bin).resolve()),
            **expected_settings,
            "total_sampled_pairs": total_pairs,
            "unique_observed_pairs": int(len(unique)),
            "positive_candidates": int(len(positive_edges)),
            "negative_candidates": int(len(negative_edges)),
            "observed_positive_pairs_excluded_from_negatives": int(len(observed_positive_codes)),
            "negative_positive_conflicts": positive_conflicts,
            "rejected_observed_positive_draws": int(rejected_observed_positive),
            "rejected_observed_any_draws": int(rejected_observed_any),
            "train_candidates": int(len(train_ids_array)),
            "holdout_candidates": int(len(holdout_ids_array)),
            "seed": seed,
            "npz_sha256": sha256_file(output_file),
        },
    )
    return output_file


class RelationCandidates:
    def __init__(self, path: str | Path) -> None:
        data = np.load(path)
        self.train_edges = data["train_edges"].astype(np.int64)
        self.train_targets = data["train_targets"].astype(np.float32)
        self.train_confidence = data["train_confidence"].astype(np.float32)
        self.train_positive = data["train_positive"].astype(np.bool_)
        self.holdout_edges = data["holdout_edges"].astype(np.int64)
        self.holdout_targets = data["holdout_targets"].astype(np.float32)
        self.holdout_confidence = data["holdout_confidence"].astype(np.float32)
        self.holdout_positive = data["holdout_positive"].astype(np.bool_)

    def subset(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.train_edges[ids],
            self.train_targets[ids],
            self.train_confidence[ids],
        )
