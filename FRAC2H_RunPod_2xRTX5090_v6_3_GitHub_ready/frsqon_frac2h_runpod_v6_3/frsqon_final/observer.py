from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigsh

from .relations import RelationCandidates


@dataclass
class ObserverDiagnostics:
    design: str
    design_scope: str
    edge_count: int
    candidate_count: int
    connected_components: int
    isolated_nodes: int
    degree_min: int
    degree_mean: float
    degree_max: int
    graph_algebraic_connectivity: float
    local_full_rank_rate: float
    local_min_positive_eigenvalue: float
    local_median_condition: float
    positive_edge_fraction: float
    kernel_sigma: float
    fisher_information_median: float
    fisher_information_p10: float
    fisher_information_p90: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ObserverSelection:
    ids: np.ndarray
    edges: np.ndarray
    targets: np.ndarray
    confidence: np.ndarray
    diagnostics: ObserverDiagnostics


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)
        self.rank = np.zeros(n, dtype=np.int8)
        self.component_count = int(n)

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.component_count -= 1
        return True

    def components(self) -> int:
        return self.component_count


def _normalize(coords: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(coords, axis=1, keepdims=True)
    return coords / np.maximum(norm, 1e-12)


def _edge_geometry(coords: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = _normalize(coords.astype(np.float64, copy=False))
    xi = x[edges[:, 0]]
    xj = x[edges[:, 1]]
    dot = np.sum(xi * xj, axis=1)
    dot = np.clip(dot, -1.0 + 1e-8, 1.0 - 1e-8)
    distance = np.arccos(dot)
    ui = xj - dot[:, None] * xi
    uj = xi - dot[:, None] * xj
    ui /= np.maximum(np.linalg.norm(ui, axis=1, keepdims=True), 1e-12)
    uj /= np.maximum(np.linalg.norm(uj, axis=1, keepdims=True), 1e-12)
    return distance, ui, uj


def rbf_fisher_information(distance: np.ndarray, sigma: float) -> np.ndarray:
    """Bernoulli Fisher information for p(d)=exp(-d^2/(2 sigma^2))."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("kernel sigma must be positive and finite")
    probability = np.exp(-(distance * distance) / (2.0 * sigma * sigma))
    probability = np.clip(probability, 1e-7, 1.0 - 1e-7)
    derivative = -(distance / (sigma * sigma)) * probability
    return derivative * derivative / (probability * (1.0 - probability))


def _coverage_seed(base_score: np.ndarray, edges: np.ndarray, vocab_size: int, budget: int) -> list[int]:
    """Seed a design with a high-score spanning forest and node coverage."""
    order = np.argsort(base_score)[::-1]
    degree = np.zeros(vocab_size, dtype=np.int32)
    selected: list[int] = []
    union_find = _UnionFind(vocab_size)
    for index in order:
        i, j = map(int, edges[index])
        connects = union_find.find(i) != union_find.find(j)
        covers = degree[i] == 0 or degree[j] == 0
        if connects or covers:
            selected.append(int(index))
            union_find.union(i, j)
            degree[i] += 1
            degree[j] += 1
            if len(selected) >= budget:
                break
            if union_find.components() == 1 and np.all(degree > 0):
                break
    return selected


def _update_information(
    info: np.ndarray,
    edges: np.ndarray,
    ui: np.ndarray,
    uj: np.ndarray,
    weights: np.ndarray,
    selected: list[int] | np.ndarray,
) -> None:
    for index in selected:
        index = int(index)
        i, j = map(int, edges[index])
        weight = float(max(weights[index], 1e-10))
        info[i] += weight * np.outer(ui[index], ui[index])
        info[j] += weight * np.outer(uj[index], uj[index])


def _choose_top(
    score: np.ndarray,
    edges: np.ndarray,
    selected_mask: np.ndarray,
    degree: np.ndarray,
    count: int,
    max_degree: int,
) -> list[int]:
    if count <= 0:
        return []
    available = np.flatnonzero(~selected_mask)
    if len(available) == 0:
        return []
    probe = min(len(available), max(count * 8, count + 1024))
    local_score = score[available]
    if probe < len(available):
        top_local = np.argpartition(local_score, -probe)[-probe:]
        candidates = available[top_local]
    else:
        candidates = available
    candidates = candidates[np.argsort(score[candidates])[::-1]]
    chosen: list[int] = []
    for index in candidates:
        i, j = map(int, edges[index])
        if degree[i] >= max_degree or degree[j] >= max_degree:
            continue
        chosen.append(int(index))
        degree[i] += 1
        degree[j] += 1
        if len(chosen) >= count:
            break
    if len(chosen) < count:
        chosen_set = set(chosen)
        for index in candidates:
            index = int(index)
            if index in chosen_set:
                continue
            chosen.append(index)
            if len(chosen) >= count:
                break
    return chosen


def _algebraic_connectivity(
    vocab_size: int,
    edges: np.ndarray,
    weights: np.ndarray,
    connected_components: int,
) -> float:
    if vocab_size < 2 or connected_components != 1 or len(edges) == 0:
        return 0.0
    weight = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    values = np.concatenate([weight, weight])
    adjacency = sparse.coo_matrix((values, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
    laplacian = csgraph.laplacian(adjacency, normed=True)
    try:
        eigenvalues = eigsh(
            laplacian,
            k=2,
            which="SM",
            return_eigenvectors=False,
            tol=1e-3,
            maxiter=max(2000, vocab_size * 2),
        )
        eigenvalues = np.sort(np.real(eigenvalues))
        return float(max(0.0, eigenvalues[1]))
    except Exception:
        return float("nan")


def _diagnostics(
    design: str,
    coords: np.ndarray,
    edges: np.ndarray,
    confidence: np.ndarray,
    positive: np.ndarray,
    candidate_count: int,
    kernel_sigma: float,
) -> ObserverDiagnostics:
    vocab_size, ambient = coords.shape
    degree = np.zeros(vocab_size, dtype=np.int32)
    union_find = _UnionFind(vocab_size)
    for i, j in edges:
        i = int(i)
        j = int(j)
        degree[i] += 1
        degree[j] += 1
        union_find.union(i, j)
    components = union_find.components()
    distance, ui, uj = _edge_geometry(coords, edges)
    fisher = rbf_fisher_information(distance, kernel_sigma)
    information_weight = np.asarray(confidence, dtype=np.float64) * fisher
    info = np.zeros((vocab_size, ambient, ambient), dtype=np.float64)
    _update_information(
        info,
        edges,
        ui,
        uj,
        information_weight,
        np.arange(len(edges)),
    )
    full_rank = 0
    min_positive: list[float] = []
    conditions: list[float] = []
    expected_rank = ambient - 1
    for matrix in info:
        eigen = np.linalg.eigvalsh(matrix)
        threshold = max(1e-10, float(eigen.max()) * 1e-7)
        positive_eigen = eigen[eigen > threshold]
        if len(positive_eigen) >= expected_rank:
            full_rank += 1
        if len(positive_eigen):
            min_positive.append(float(positive_eigen.min()))
            conditions.append(float(positive_eigen.max() / positive_eigen.min()))
    if len(fisher):
        fisher_median = float(np.median(fisher))
        fisher_p10, fisher_p90 = map(float, np.quantile(fisher, [0.10, 0.90]))
    else:
        fisher_median = fisher_p10 = fisher_p90 = 0.0
    return ObserverDiagnostics(
        design=design,
        design_scope="per-token tangent-block D-optimal approximation; not global rigidity",
        edge_count=int(len(edges)),
        candidate_count=int(candidate_count),
        connected_components=components,
        isolated_nodes=int(np.sum(degree == 0)),
        degree_min=int(degree.min()) if len(degree) else 0,
        degree_mean=float(degree.mean()) if len(degree) else 0.0,
        degree_max=int(degree.max()) if len(degree) else 0,
        graph_algebraic_connectivity=_algebraic_connectivity(
            vocab_size, edges, information_weight, components
        ),
        local_full_rank_rate=float(full_rank / max(1, vocab_size)),
        local_min_positive_eigenvalue=float(min(min_positive)) if min_positive else 0.0,
        local_median_condition=float(np.median(conditions)) if conditions else float("inf"),
        positive_edge_fraction=float(np.mean(positive)) if len(positive) else 0.0,
        kernel_sigma=float(kernel_sigma),
        fisher_information_median=fisher_median,
        fisher_information_p10=fisher_p10,
        fisher_information_p90=fisher_p90,
    )


def select_observer(
    relation: RelationCandidates,
    coords: np.ndarray,
    design: str,
    edge_budget: int,
    seed: int,
    token_importance: np.ndarray | None = None,
    kernel_sigma: float = 1.0,
) -> ObserverSelection:
    if design == "task_fisher":
        design = "local_task_fisher"
    edges = relation.train_edges
    targets = relation.train_targets
    confidence = relation.train_confidence
    positive = relation.train_positive
    if edge_budget <= 0:
        raise ValueError("edge_budget must be positive")
    edge_budget = min(edge_budget, len(edges))
    rng = np.random.default_rng(seed)
    vocab_size = len(coords)
    distance, ui, uj = _edge_geometry(coords, edges)

    if design == "random":
        random_score = rng.random(len(edges))
        chosen = _coverage_seed(random_score, edges, vocab_size, edge_budget)
        selected_mask = np.zeros(len(edges), dtype=bool)
        selected_mask[chosen] = True
        if len(chosen) < edge_budget:
            remaining = np.flatnonzero(~selected_mask)
            fill = rng.choice(remaining, size=edge_budget - len(chosen), replace=False)
            chosen.extend(fill.tolist())
        ids = np.asarray(chosen[:edge_budget], dtype=np.int64)

    elif design == "knn":
        base = -distance + 0.01 * np.log1p(confidence)
        selected = _coverage_seed(base, edges, vocab_size, edge_budget)
        selected_mask = np.zeros(len(edges), dtype=bool)
        selected_mask[selected] = True
        if len(selected) < edge_budget:
            order = np.argsort(distance)
            for index in order:
                if not selected_mask[index]:
                    selected.append(int(index))
                    selected_mask[index] = True
                    if len(selected) >= edge_budget:
                        break
        ids = np.asarray(selected[:edge_budget], dtype=np.int64)

    elif design == "local_task_fisher":
        importance = (
            np.ones(vocab_size, dtype=np.float64)
            if token_importance is None
            else np.asarray(token_importance, dtype=np.float64)
        )
        importance = np.maximum(importance, 1e-8)
        importance /= float(np.median(importance[importance > 0]))
        task_weight = np.sqrt(importance[edges[:, 0]] * importance[edges[:, 1]])
        fisher = rbf_fisher_information(distance, kernel_sigma)
        information_weight = (
            confidence.astype(np.float64) * task_weight * np.maximum(fisher, 1e-12)
        )
        coverage_score = np.sqrt(information_weight + 1e-12)

        selected = _coverage_seed(coverage_score, edges, vocab_size, edge_budget)
        selected_mask = np.zeros(len(edges), dtype=bool)
        selected_mask[selected] = True
        degree = np.zeros(vocab_size, dtype=np.int32)
        for index in selected:
            i, j = map(int, edges[index])
            degree[i] += 1
            degree[j] += 1

        ambient = coords.shape[1]
        info = np.eye(ambient, dtype=np.float64)[None, :, :] * 1e-3
        info = np.repeat(info, vocab_size, axis=0)
        _update_information(info, edges, ui, uj, information_weight, selected)
        max_degree = max(ambient * 3, int(np.ceil(4.0 * edge_budget / vocab_size)))

        # Three block-D-optimal refinement rounds. This is an O(V d^3 + M d^2)
        # local approximation. The notebook and diagnostics deliberately avoid
        # calling it a full global rigidity optimization.
        for round_index in range(3):
            remaining = edge_budget - len(selected)
            if remaining <= 0:
                break
            inv_info = np.linalg.inv(info)
            leverage_i = np.einsum(
                "mi,mij,mj->m", ui, inv_info[edges[:, 0]], ui, optimize=True
            )
            leverage_j = np.einsum(
                "mi,mij,mj->m", uj, inv_info[edges[:, 1]], uj, optimize=True
            )
            score = information_weight * (leverage_i + leverage_j)
            score /= np.sqrt((degree[edges[:, 0]] + 1.0) * (degree[edges[:, 1]] + 1.0))
            chunk = (
                remaining
                if round_index == 2
                else max(1, int(math.ceil(remaining / (3 - round_index))))
            )
            chosen = _choose_top(
                score, edges, selected_mask, degree, chunk, max_degree=max_degree
            )
            if not chosen:
                break
            selected.extend(chosen)
            selected_mask[chosen] = True
            _update_information(info, edges, ui, uj, information_weight, chosen)

        if len(selected) < edge_budget:
            available = np.flatnonzero(~selected_mask)
            fill = rng.choice(available, size=edge_budget - len(selected), replace=False)
            selected.extend(fill.tolist())
        ids = np.asarray(selected[:edge_budget], dtype=np.int64)

    else:
        raise ValueError(f"unsupported observer design: {design}")

    chosen_edges = edges[ids]
    chosen_targets = targets[ids]
    chosen_confidence = confidence[ids]
    chosen_positive = positive[ids]
    diagnostics = _diagnostics(
        design,
        coords,
        chosen_edges,
        chosen_confidence,
        chosen_positive,
        candidate_count=len(edges),
        kernel_sigma=kernel_sigma,
    )
    return ObserverSelection(
        ids=ids,
        edges=chosen_edges,
        targets=chosen_targets,
        confidence=chosen_confidence,
        diagnostics=diagnostics,
    )
