from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .utils import json_dump


def _flatten_summary(summary: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    row = dict(summary)
    counts = row.pop("parameter_counts", {}) or {}
    observer = row.pop("observer", {}) or {}
    row.pop("observer_history", None)
    row.update({f"params_{key}": value for key, value in counts.items()})
    row.update({f"observer_{key}": value for key, value in observer.items()})
    row["run_dir"] = str(run_dir)
    return row


def collect_summaries(results_root: str | Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(results_root).rglob("summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows.append(_flatten_summary(summary, path.parent))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["name", "seed"]).reset_index(drop=True)


def aggregate_runs(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column != "seed"
    ]
    grouped = frame.groupby("name", sort=True)[numeric].agg(["mean", "std", "count"])
    grouped.columns = [f"{column}_{stat}" for column, stat in grouped.columns]
    return grouped.reset_index()


def _bootstrap_mean_interval(
    values: np.ndarray,
    draws: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan")
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(samples, [tail, 1.0 - tail])
    return float(low), float(high)


def _exact_signflip_pvalue(delta: np.ndarray, null_mean: float = 0.0) -> float:
    """Exact paired sign-flip p-value for the one-sided alternative mean < null."""
    centered = np.asarray(delta, dtype=np.float64) - float(null_mean)
    n = len(centered)
    if n == 0:
        return float("nan")
    observed = float(centered.mean())
    if n <= 20:
        values = []
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            values.append(float(np.mean(centered * np.asarray(signs))))
        values_array = np.asarray(values)
        return float((np.sum(values_array <= observed + 1e-15) + 1) / (len(values_array) + 1))
    rng = np.random.default_rng(918273)
    signs = rng.choice((-1.0, 1.0), size=(200_000, n))
    values = (signs * centered[None, :]).mean(axis=1)
    return float((np.sum(values <= observed + 1e-15) + 1) / (len(values) + 1))


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    finite = [(key, float(value)) for key, value in p_values.items() if np.isfinite(value)]
    finite.sort(key=lambda item: item[1])
    adjusted: dict[str, float] = {key: float("nan") for key in p_values}
    running = 0.0
    count = len(finite)
    for rank, (key, value) in enumerate(finite):
        candidate = min(1.0, (count - rank) * value)
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def paired_delta_statistics(
    frame: pd.DataFrame,
    model_name: str,
    baseline_name: str,
    metric: str = "test_exact_loss",
    bootstrap_draws: int = 50_000,
    seed: int = 20260727,
    ci_level: float = 0.95,
    null_margin: float = 0.0,
) -> dict[str, float | int]:
    model = frame.loc[frame.name == model_name, ["seed", metric]].rename(
        columns={metric: "model"}
    )
    baseline = frame.loc[frame.name == baseline_name, ["seed", metric]].rename(
        columns={metric: "baseline"}
    )
    paired = model.merge(baseline, on="seed", how="inner", validate="one_to_one")
    delta = paired["model"].to_numpy(float) - paired["baseline"].to_numpy(float)
    rng = np.random.default_rng(seed)
    low, high = _bootstrap_mean_interval(delta, bootstrap_draws, rng, level=ci_level)
    if len(delta) >= 2:
        t_two = float(stats.ttest_1samp(delta, popmean=0.0).pvalue)
        t_less = float(stats.ttest_1samp(delta, popmean=0.0, alternative="less").pvalue)
        t_ni = float(
            stats.ttest_1samp(delta, popmean=float(null_margin), alternative="less").pvalue
        )
        try:
            wilcoxon = float(stats.wilcoxon(delta).pvalue)
        except ValueError:
            wilcoxon = float("nan")
    else:
        t_two = t_less = t_ni = wilcoxon = float("nan")
    return {
        "model": model_name,
        "baseline": baseline_name,
        "metric": metric,
        "n": int(len(delta)),
        "delta_mean": float(delta.mean()) if len(delta) else float("nan"),
        "delta_std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
        "ci_level": float(ci_level),
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
        "paired_t_two_sided_p": t_two,
        "paired_t_superiority_p_less": t_less,
        "paired_t_noninferiority_p_less": t_ni,
        "exact_signflip_superiority_p_less": _exact_signflip_pvalue(delta, 0.0),
        "exact_signflip_noninferiority_p_less": _exact_signflip_pvalue(
            delta, null_margin
        ),
        "wilcoxon_two_sided_p": wilcoxon,
        "wins": int(np.sum(delta < 0.0)),
        "noninferiority_margin": float(null_margin),
    }


def paired_seed_statistics(
    frame: pd.DataFrame,
    baseline_name: str,
    metric: str = "test_exact_loss",
    bootstrap_draws: int = 50_000,
    seed: int = 20260727,
) -> pd.DataFrame:
    rows = []
    for index, name in enumerate(sorted(frame.name.unique())):
        rows.append(
            paired_delta_statistics(
                frame,
                name,
                baseline_name,
                metric=metric,
                bootstrap_draws=bootstrap_draws,
                seed=seed + index,
            )
        )
    return pd.DataFrame(rows).sort_values("delta_mean").reset_index(drop=True)


def _contiguous_superblocks(values: np.ndarray, size: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if size <= 0:
        raise ValueError("superblock size must be positive")
    if len(values) == 0:
        return values
    return np.asarray(
        [values[start : start + size].mean() for start in range(0, len(values), size)],
        dtype=np.float64,
    )


def hierarchical_superblock_bootstrap(
    results_root: str | Path,
    model_name: str,
    baseline_name: str,
    draws: int = 20_000,
    superblock_size: int = 32,
    seed: int = 20260727,
) -> dict[str, float | int]:
    """Resample independent training seeds, then contiguous test superblocks.

    Adjacent 256-token evaluation blocks are correlated. Grouping them before
    resampling is more conservative than treating every block as independent.
    Training seed remains the highest-level experimental unit.
    """

    root = Path(results_root)
    model_dirs = {
        int(path.name.split("_")[-1]): path
        for path in (root / model_name).glob("seed_*")
        if (path / "test_block_nll.npy").exists()
    }
    baseline_dirs = {
        int(path.name.split("_")[-1]): path
        for path in (root / baseline_name).glob("seed_*")
        if (path / "test_block_nll.npy").exists()
    }
    common = sorted(set(model_dirs) & set(baseline_dirs))
    differences: list[np.ndarray] = []
    for run_seed in common:
        model = np.load(model_dirs[run_seed] / "test_block_nll.npy")
        baseline = np.load(baseline_dirs[run_seed] / "test_block_nll.npy")
        n = min(len(model), len(baseline))
        if n == 0:
            continue
        block_delta = model[:n].astype(np.float64) - baseline[:n].astype(np.float64)
        differences.append(_contiguous_superblocks(block_delta, superblock_size))
    if not differences:
        return {
            "mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "draws": 0,
            "seeds": 0,
            "superblock_size": int(superblock_size),
            "superblocks": 0,
        }
    rng = np.random.default_rng(seed)
    sample_means = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        seed_ids = rng.integers(0, len(differences), size=len(differences))
        seed_values: list[float] = []
        for index in seed_ids:
            superblocks = differences[int(index)]
            ids = rng.integers(0, len(superblocks), size=len(superblocks))
            seed_values.append(float(superblocks[ids].mean()))
        sample_means[draw] = float(np.mean(seed_values))
    observed = float(np.mean([value.mean() for value in differences]))
    low, high = np.quantile(sample_means, [0.025, 0.975])
    return {
        "mean": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "draws": int(draws),
        "seeds": int(len(differences)),
        "superblock_size": int(superblock_size),
        "superblocks": int(sum(len(value) for value in differences)),
    }


# Backward-compatible alias for callers outside the v6 notebook.
def hierarchical_block_bootstrap(*args, **kwargs):
    kwargs.setdefault("superblock_size", 1)
    return hierarchical_superblock_bootstrap(*args, **kwargs)


def _mean(frame: pd.DataFrame, name: str, column: str) -> float:
    if column not in frame.columns:
        return float("nan")
    values = frame.loc[frame.name == name, column].astype(float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def pareto_flags(
    frame: pd.DataFrame,
    loss_column: str = "test_exact_loss",
    parameter_column: str = "params_total",
) -> pd.Series:
    """True for non-dominated runs when both loss and parameters are minimized."""
    losses = frame[loss_column].to_numpy(float)
    parameters = frame[parameter_column].to_numpy(float)
    flags = np.ones(len(frame), dtype=bool)
    for index in range(len(frame)):
        dominates = (
            (losses <= losses[index])
            & (parameters <= parameters[index])
            & ((losses < losses[index]) | (parameters < parameters[index]))
        )
        dominates[index] = False
        if np.any(dominates):
            flags[index] = False
    return pd.Series(flags, index=frame.index, name="pareto_optimal")


def build_hypothesis_report(
    frame: pd.DataFrame,
    results_root: str | Path,
    names: dict[str, str],
    alpha: float = 0.05,
    observer_noninferiority_margin: float = 0.002,
    superblock_size: int = 32,
) -> dict[str, Any]:
    metric = "test_exact_loss"
    baseline = names["baseline"]
    frac_none = names["frac_none"]
    frac_fisher = names["frac_fisher"]
    frac_scratch = names["frac_scratch"]
    classical_controls = [names["lowrank"], names["adaptive"], names["hash"]]
    strongest_classical = min(classical_controls, key=lambda name: _mean(frame, name, metric))

    h1_stats = paired_delta_statistics(
        frame, frac_none, strongest_classical, metric=metric, seed=20260728
    )
    h2_stats = paired_delta_statistics(
        frame, names["geo_dual"], names["geo_tied"], metric=metric, seed=20260729
    )
    h4_stats = paired_delta_statistics(
        frame, frac_fisher, frac_scratch, metric=metric, seed=20260730
    )
    primary_seed_stats = paired_delta_statistics(
        frame, frac_fisher, baseline, metric=metric, seed=20260731
    )
    primary_superblock = hierarchical_superblock_bootstrap(
        results_root,
        frac_fisher,
        baseline,
        draws=20_000,
        superblock_size=superblock_size,
        seed=20260732,
    )

    observer_controls = {
        "random": names["frac_random"],
        "knn": names["frac_knn"],
        "no_graph": names["frac_none"],
    }
    observer_stats: dict[str, dict[str, Any]] = {}
    raw_p: dict[str, float] = {}
    simultaneous_ci_level = 1.0 - alpha / max(1, len(observer_controls))
    for index, (label, control) in enumerate(observer_controls.items()):
        result = paired_delta_statistics(
            frame,
            frac_fisher,
            control,
            metric=metric,
            null_margin=observer_noninferiority_margin,
            ci_level=simultaneous_ci_level,
            seed=20260740 + index,
        )
        observer_stats[label] = result
        # With seven independent paired seeds, the exact sign-flip test can attain
        # a Holm-adjusted family-wise alpha of 0.05. The paired t-test remains
        # descriptive but is not the confirmatory multiplicity decision.
        raw_p[label] = float(result["exact_signflip_superiority_p_less"])
    adjusted = holm_adjust(raw_p)
    for label in observer_stats:
        observer_stats[label]["holm_superiority_p"] = adjusted[label]
        observer_stats[label]["noninferior_by_ci"] = bool(
            observer_stats[label]["bootstrap_ci_high"] <= observer_noninferiority_margin
        )
        observer_stats[label]["superior_by_ci"] = bool(
            observer_stats[label]["bootstrap_ci_high"] < 0.0
        )

    baseline_loss = _mean(frame, baseline, metric)
    fisher_loss = _mean(frame, frac_fisher, metric)
    baseline_params = _mean(frame, baseline, "params_total")
    fisher_params = _mean(frame, frac_fisher, "params_total")
    baseline_speed = _mean(frame, baseline, "inference_warm_tokens_per_second")
    fisher_speed = _mean(frame, frac_fisher, "inference_warm_tokens_per_second")
    baseline_checkpoint = _mean(frame, baseline, "checkpoint_bytes")
    fisher_checkpoint = _mean(frame, frac_fisher, "checkpoint_bytes")

    hypotheses: dict[str, dict[str, Any]] = {
        "H1_adaptive_nonlinear_codebook": {
            "criterion": (
                "FRAC no-graph is non-inferior to the strongest parameter-matched "
                "classical compression control: 95% seed-bootstrap upper loss delta "
                "<=0.02, with no more token parameters"
            ),
            "strongest_classical_control": strongest_classical,
            "paired_statistics": h1_stats,
            "token_parameter_delta": _mean(frame, frac_none, "params_token_module")
            - _mean(frame, strongest_classical, "params_token_module"),
        },
        "H2_dual_decoder_removes_tied_bottleneck": {
            "criterion": (
                "Dual geometry improves over tied geometry by at least 0.05 loss: "
                "95% upper CI for dual-minus-tied <= -0.05"
            ),
            "paired_statistics": h2_stats,
        },
        "H3_local_task_fisher_observer": {
            "criterion": (
                "Local task-Fisher is non-inferior to random, kNN and no-graph "
                f"using Bonferroni-adjusted seed-bootstrap intervals (upper CI <= "
                f"{observer_noninferiority_margin}) and is superior to at least one "
                f"control by the adjusted interval and Holm-corrected exact paired "
                f"sign-flip test at family-wise alpha={alpha}"
            ),
            "comparisons": observer_stats,
        },
        "H4_teacher_factorization": {
            "criterion": (
                "Teacher-initialized local task-Fisher FRAC improves over identical "
                "from-scratch FRAC by at least 0.02: upper CI <= -0.02"
            ),
            "paired_statistics": h4_stats,
        },
        "H5_primary_pareto": {
            "criterion": (
                "<=1.5% relative mean test-loss gap, >=15% total parameter reduction, "
                ">=80% warm exact-logit throughput, and both seed-level and contiguous-"
                "superblock 95% upper absolute loss deltas <=0.04"
            ),
            "relative_loss_gap": (fisher_loss - baseline_loss) / baseline_loss,
            "parameter_reduction": 1.0 - fisher_params / baseline_params,
            "warm_inference_throughput_ratio": fisher_speed / baseline_speed,
            "checkpoint_size_reduction": 1.0 - fisher_checkpoint / baseline_checkpoint,
            "seed_level": primary_seed_stats,
            "contiguous_superblock": primary_superblock,
            "cache_build_seconds": _mean(frame, frac_fisher, "inference_cache_build_seconds"),
            "cache_memory_delta_mb": _mean(frame, frac_fisher, "inference_gpu_cache_delta_mb"),
            "cold_rebuild_throughput_ratio": _mean(
                frame, frac_fisher, "inference_cold_rebuild_tokens_per_second"
            )
            / _mean(frame, baseline, "inference_cold_rebuild_tokens_per_second"),
        },
    }

    h1 = hypotheses["H1_adaptive_nonlinear_codebook"]
    h1["supported"] = bool(
        h1_stats["bootstrap_ci_high"] <= 0.02 and h1["token_parameter_delta"] <= 0
    )
    hypotheses["H2_dual_decoder_removes_tied_bottleneck"]["supported"] = bool(
        h2_stats["bootstrap_ci_high"] <= -0.05
    )
    h3 = hypotheses["H3_local_task_fisher_observer"]
    all_noninferior = all(value["noninferior_by_ci"] for value in observer_stats.values())
    significant_superior = [
        label
        for label, value in observer_stats.items()
        if value["superior_by_ci"]
        and np.isfinite(value["holm_superiority_p"])
        and value["holm_superiority_p"] < alpha
    ]
    h3["all_noninferior"] = bool(all_noninferior)
    h3["holm_significant_superior_controls"] = significant_superior
    h3["supported"] = bool(all_noninferior and len(significant_superior) >= 1)
    hypotheses["H4_teacher_factorization"]["supported"] = bool(
        h4_stats["bootstrap_ci_high"] <= -0.02
    )
    h5 = hypotheses["H5_primary_pareto"]
    h5["supported"] = bool(
        h5["relative_loss_gap"] <= 0.015
        and h5["parameter_reduction"] >= 0.15
        and h5["warm_inference_throughput_ratio"] >= 0.80
        and primary_seed_stats["bootstrap_ci_high"] <= 0.04
        and primary_superblock["ci_high"] <= 0.04
    )
    return {
        "metric": metric,
        "alpha": alpha,
        "model_names": names,
        "hypotheses": hypotheses,
        "primary_pareto_success": bool(h5["supported"]),
        "inference_note": (
            f"The independent training seed is the primary unit (n={int(primary_seed_stats['n'])}). "
            f"The secondary hierarchical interval resamples contiguous groups of {superblock_size} "
            "evaluation sequences rather than treating adjacent 256-token blocks as independent. "
            "No test metric was used for architecture selection."
        ),
    }


def write_hypothesis_report(
    report: dict[str, Any],
    json_path: str | Path,
    markdown_path: str | Path,
) -> None:
    json_dump(json_path, report)
    lines = ["# Pre-registered hypothesis decisions", ""]
    for key, value in report["hypotheses"].items():
        lines.append(f"## {key}")
        lines.append("")
        lines.append(f"- Criterion: {value['criterion']}")
        lines.append(f"- Supported: **{value['supported']}**")
        for metric, observed in value.items():
            if metric in {"criterion", "supported"}:
                continue
            lines.append(f"- {metric}: `{observed}`")
        lines.append("")
    lines.append(report.get("inference_note", ""))
    lines.append("")
    lines.append(
        "The pre-registered primary Pareto criterion is satisfied: "
        f"**{report['primary_pareto_success']}**."
    )
    Path(markdown_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
