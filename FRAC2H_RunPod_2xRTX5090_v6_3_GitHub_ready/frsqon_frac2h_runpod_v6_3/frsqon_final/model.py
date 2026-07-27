from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

GEOMETRY_EPS = 1e-6


def normalize_sphere(x: torch.Tensor) -> torch.Tensor:
    """Normalize in float32 so P100 mixed precision never evaluates acos(1)."""
    return F.normalize(x.float(), dim=-1, eps=GEOMETRY_EPS)


def safe_acos(x: torch.Tensor) -> torch.Tensor:
    work = x.float()
    eps = max(GEOMETRY_EPS, 8.0 * torch.finfo(work.dtype).eps)
    return torch.acos(work.clamp(-1.0 + eps, 1.0 - eps))


class LayerNorm(nn.Module):
    def __init__(self, dim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.use_sdpa = cfg.use_sdpa and hasattr(F, "scaled_dot_product_attention")
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool)).view(
                1, 1, cfg.block_size, cfg.block_size
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels = x.shape
        head_dim = channels // self.n_head
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(batch, time, self.n_head, head_dim).transpose(1, 2)
        k = k.view(batch, time, self.n_head, head_dim).transpose(1, 2)
        v = v.view(batch, time, self.n_head, head_dim).transpose(1, 2)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            score = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
            score = score.masked_fill(
                ~self.causal_mask[:, :, :time, :time], float("-inf")
            )
            attention = self.attn_dropout(F.softmax(score, dim=-1))
            y = attention @ v
        y = y.transpose(1, 2).contiguous().view(batch, time, channels)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TokenModule(nn.Module):
    vocab_size: int

    def __init__(self) -> None:
        super().__init__()
        # Compressed token modules are expanded to the exact output matrix once
        # per no-grad evaluation phase. Training always recomputes the matrix so
        # gradients remain exact; inference amortizes decoder/hash materialization.
        self._eval_output_weight_cache: torch.Tensor | None = None

    def clear_output_cache(self) -> None:
        self._eval_output_weight_cache = None

    def train(self, mode: bool = True):
        if mode:
            self.clear_output_cache()
        return super().train(mode)

    def _apply(self, fn):
        self.clear_output_cache()
        return super()._apply(fn)

    def output_weight_for_forward(self) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            return self.output_weight()
        cached = self._eval_output_weight_cache
        if cached is None:
            cached = self.output_weight().detach()
            self._eval_output_weight_cache = cached
        return cached

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def output_weight(self) -> torch.Tensor:
        raise NotImplementedError

    def output_bias(self) -> torch.Tensor | None:
        return None

    def output_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self.output_weight()[ids]

    def full_input_weight(self) -> torch.Tensor:
        device = next(self.parameters()).device
        ids = torch.arange(self.vocab_size, device=device)
        return self.input_embedding(ids)

    def coordinates_tensor(self) -> torch.Tensor | None:
        return None

    def geometry_losses(
        self,
        edges: torch.Tensor,
        targets: torch.Tensor,
        confidence: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zero = self.output_weight().sum() * 0.0
        return {"relation": zero, "isotropy": zero, "isometry": zero}

    def token_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class StandardTiedTokenModule(TokenModule):
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids)

    def output_weight(self) -> torch.Tensor:
        return self.embedding.weight


class LinearFactorizedTokenModule(TokenModule):
    def __init__(self, vocab_size: int, embedding_dim: int, rank: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.codes = nn.Embedding(vocab_size, rank)
        self.input_projection = nn.Linear(rank, embedding_dim, bias=False)
        self.output_projection = nn.Linear(rank, embedding_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.codes.weight, std=0.02)
        nn.init.normal_(self.input_projection.weight, std=0.02)
        nn.init.normal_(self.output_projection.weight, std=0.02)

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        return self.input_projection(self.codes(ids))

    def output_weight(self) -> torch.Tensor:
        return self.output_projection(self.codes.weight)

    def output_bias(self) -> torch.Tensor:
        return self.bias

    def output_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self.output_projection(self.codes(ids))

    @torch.no_grad()
    def initialize_from_teacher(self, teacher_weight: torch.Tensor) -> None:
        work = teacher_weight.float()
        q = min(self.codes.embedding_dim, min(work.shape) - 1)
        u, singular, vectors = torch.pca_lowrank(work, q=q, center=False, niter=4)
        root = torch.sqrt(singular.clamp_min(1e-12))
        codes = u[:, :q] * root[:q]
        projection = root[:q, None] * vectors[:, :q].transpose(0, 1)
        self.codes.weight[:, :q].copy_(codes.to(self.codes.weight.dtype))
        projected = projection.transpose(0, 1).to(self.input_projection.weight.dtype)
        self.input_projection.weight[:, :q].copy_(projected)
        self.output_projection.weight[:, :q].copy_(projected)


class AdaptiveTieredTokenModule(TokenModule):
    """Frequency-adaptive linear codebook control with exact full logits.

    Tokens are partitioned by training frequency into head, middle and tail tiers.
    Each tier has its own code dimension and separate input/output projections.
    This is a strong parameter-matched classical control for the nonlinear FRAC
    generator while retaining the same Transformer body and exact vocabulary loss.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        frequencies: np.ndarray,
        head_cutoff: int,
        mid_cutoff: int,
        head_rank: int,
        mid_rank: int,
        tail_rank: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        frequency_array = np.asarray(frequencies, dtype=np.float64)
        if frequency_array.shape != (vocab_size,):
            raise ValueError("frequencies must have shape (vocab_size,)")
        order = np.argsort(-frequency_array, kind="stable")
        tier_ids = [order[:head_cutoff], order[head_cutoff:mid_cutoff], order[mid_cutoff:]]
        ranks = [head_rank, mid_rank, tail_rank]
        self.tier_codes = nn.ModuleList()
        self.tier_input = nn.ModuleList()
        self.tier_output = nn.ModuleList()
        maps = []
        for index, (ids, rank) in enumerate(zip(tier_ids, ranks)):
            local_map = np.full(vocab_size, -1, dtype=np.int64)
            local_map[ids] = np.arange(len(ids), dtype=np.int64)
            self.register_buffer(f"tier_ids_{index}", torch.from_numpy(ids.astype(np.int64)))
            self.register_buffer(f"tier_map_{index}", torch.from_numpy(local_map))
            codes = nn.Embedding(max(1, len(ids)), rank)
            input_projection = nn.Linear(rank, embedding_dim, bias=False)
            output_projection = nn.Linear(rank, embedding_dim, bias=False)
            nn.init.normal_(codes.weight, std=0.02)
            nn.init.normal_(input_projection.weight, std=0.02)
            nn.init.normal_(output_projection.weight, std=0.02)
            self.tier_codes.append(codes)
            self.tier_input.append(input_projection)
            self.tier_output.append(output_projection)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def _rows(self, ids: torch.Tensor, output: bool) -> torch.Tensor:
        """Materialize requested rows without assuming the autocast dtype.

        CUDA/CPU autocast can return FP16/BF16 from ``nn.Linear`` even though the
        parameter dtype remains FP32.  Preallocating from ``weight.dtype`` and
        then using indexed assignment therefore raises ``Index put requires the
        source and destination dtypes match``.  The first non-empty tier now
        determines the runtime result dtype; later tiers are explicitly aligned
        to it.  Outside autocast the result remains FP32, so this changes neither
        the mathematical parameterization nor the exact logits.
        """
        shape = ids.shape
        flat = ids.reshape(-1)
        projections = self.tier_output if output else self.tier_input
        assigned = torch.zeros(flat.numel(), dtype=torch.bool, device=ids.device)
        result: torch.Tensor | None = None

        for index, (codes, projection) in enumerate(zip(self.tier_codes, projections)):
            local_map = getattr(self, f"tier_map_{index}")
            local = local_map[flat]
            mask = local >= 0
            if mask.any():
                value = projection(codes(local[mask]))
                if result is None:
                    result = torch.empty(
                        (flat.numel(), self.embedding_dim),
                        device=ids.device,
                        dtype=value.dtype,
                    )
                elif value.dtype != result.dtype:
                    value = value.to(result.dtype)
                result[mask] = value
                assigned |= mask

        if flat.numel() == 0:
            # Empty indexing is rare but should remain a valid tensor operation.
            return torch.empty(
                (*shape, self.embedding_dim),
                device=ids.device,
                dtype=self.tier_input[0].weight.dtype,
            )
        if result is None or not bool(assigned.all()):
            raise RuntimeError("adaptive tier map did not cover every token")
        return result.view(*shape, self.embedding_dim)

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        return self._rows(ids, output=False)

    def output_weight(self) -> torch.Tensor:
        ids = torch.arange(self.vocab_size, device=self.bias.device)
        return self._rows(ids, output=True)

    def output_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self._rows(ids, output=True)

    def output_bias(self) -> torch.Tensor:
        return self.bias

    @torch.no_grad()
    def initialize_from_teacher(self, teacher_weight: torch.Tensor) -> None:
        for index, (codes, input_projection, output_projection) in enumerate(
            zip(self.tier_codes, self.tier_input, self.tier_output)
        ):
            ids = getattr(self, f"tier_ids_{index}")
            if len(ids) == 0:
                continue
            target = teacher_weight[ids].float()
            q = min(codes.embedding_dim, target.shape[0], target.shape[1])
            if q <= 0:
                continue
            u, singular, vectors = torch.pca_lowrank(target, q=q, center=False, niter=4)
            root = torch.sqrt(singular[:q].clamp_min(1e-12))
            code_values = u[:, :q] * root
            projection = root[:, None] * vectors[:, :q].transpose(0, 1)
            codes.weight.zero_()
            input_projection.weight.zero_()
            output_projection.weight.zero_()
            codes.weight[:, :q].copy_(code_values.to(codes.weight.dtype))
            projected = projection.transpose(0, 1).to(input_projection.weight.dtype)
            input_projection.weight[:, :q].copy_(projected)
            output_projection.weight[:, :q].copy_(projected)


class GeoDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden: int, output_dim: int) -> None:
        super().__init__()
        self.skip = nn.Linear(latent_dim, output_dim, bias=False)
        self.fc1 = nn.Linear(latent_dim, hidden)
        self.fc2 = nn.Linear(hidden, output_dim)
        nn.init.normal_(self.skip.weight, std=0.02)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        # The direct branch aggregates gradients over the full vocabulary. Under
        # CUDA float16 autocast, the default GradScaler scale can overflow this
        # matmul on Pascal/P100 even when the unscaled gradient is well behaved.
        # Keep only the small direct projection and the residual addition in FP32;
        # the substantially larger nonlinear branch remains autocast-eligible.
        with torch.autocast(device_type=latent.device.type, enabled=False):
            skip = F.linear(latent.float(), self.skip.weight.float(), None)
        nonlinear = self.fc2(F.silu(self.fc1(latent)))
        return skip + nonlinear.float()


class HashAdaptiveTokenModule(TokenModule):
    """Two-hash compositional codebook without spherical coordinates.

    The module keeps the same frequency feature, optional learned radial scalar,
    exact head/middle residual tiers and multi-hash sketch as FRAC, but removes the
    spherical manifold. It therefore isolates the contribution of the geometric
    generator from the contribution of compositional hashing and adaptive tiers.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden: int,
        frequencies: np.ndarray,
        head_cutoff: int,
        mid_cutoff: int,
        head_rank: int,
        mid_rank: int,
        hash_buckets: int,
        hash_rank: int,
        hash_count: int,
        use_radial_feature: bool,
        use_frequency_feature: bool,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.use_radial_feature = bool(use_radial_feature)
        self.use_frequency_feature = bool(use_frequency_feature)
        frequency_array = np.asarray(frequencies, dtype=np.float64)
        if frequency_array.shape != (vocab_size,):
            raise ValueError("frequencies must have shape (vocab_size,)")
        order = np.argsort(-frequency_array, kind="stable")
        head_ids = order[:head_cutoff]
        mid_ids = order[head_cutoff:mid_cutoff]
        head_map = np.full(vocab_size, -1, dtype=np.int64)
        mid_map = np.full(vocab_size, -1, dtype=np.int64)
        head_map[head_ids] = np.arange(len(head_ids), dtype=np.int64)
        mid_map[mid_ids] = np.arange(len(mid_ids), dtype=np.int64)
        self.register_buffer("head_ids", torch.from_numpy(head_ids.astype(np.int64)))
        self.register_buffer("mid_ids", torch.from_numpy(mid_ids.astype(np.int64)))
        self.register_buffer("head_map", torch.from_numpy(head_map))
        self.register_buffer("mid_map", torch.from_numpy(mid_map))

        log_frequency = np.log1p(frequency_array)
        log_frequency = (log_frequency - log_frequency.mean()) / max(log_frequency.std(), 1e-8)
        log_frequency = np.clip(log_frequency, -4.0, 4.0).astype(np.float32)
        self.register_buffer("frequency_feature", torch.from_numpy(log_frequency[:, None]))
        self.radial = nn.Parameter(torch.zeros(vocab_size, 1))
        latent_dim = int(self.use_radial_feature) + int(self.use_frequency_feature)
        if latent_dim == 0:
            latent_dim = 1
            self.register_buffer("constant_feature", torch.ones(vocab_size, 1))
        self.input_decoder = GeoDecoder(latent_dim, hidden, embedding_dim)
        self.output_decoder = GeoDecoder(latent_dim, hidden, embedding_dim)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

        self.head_codes = nn.Embedding(len(head_ids), head_rank)
        self.mid_codes = nn.Embedding(len(mid_ids), mid_rank)
        self.head_input = nn.Linear(head_rank, embedding_dim, bias=False)
        self.head_output = nn.Linear(head_rank, embedding_dim, bias=False)
        self.mid_input = nn.Linear(mid_rank, embedding_dim, bias=False)
        self.mid_output = nn.Linear(mid_rank, embedding_dim, bias=False)

        token_ids = np.arange(vocab_size, dtype=np.uint64)
        hash_ids: list[np.ndarray] = []
        hash_signs: list[np.ndarray] = []
        primes = [
            11400714819323198485,
            14029467366897019727,
            1609587929392839161,
            9650029242287828579,
        ]
        offsets = [
            0x9E3779B97F4A7C15,
            0xD1B54A32D192ED03,
            0x94D049BB133111EB,
            0xBF58476D1CE4E5B9,
        ]
        for index in range(hash_count):
            mixed = token_ids * np.uint64(primes[index]) + np.uint64(offsets[index])
            mixed ^= mixed >> np.uint64(29 + index)
            hash_ids.append((mixed % np.uint64(hash_buckets)).astype(np.int64))
            signs = np.where(
                ((mixed >> np.uint64(17 + index)) & np.uint64(1)) == 0,
                -1.0,
                1.0,
            )
            hash_signs.append(signs.astype(np.float32))
        self.register_buffer("hash_ids", torch.from_numpy(np.stack(hash_ids, axis=0)))
        self.register_buffer("hash_signs", torch.from_numpy(np.stack(hash_signs, axis=0)))
        self.hash_codes = nn.ModuleList(
            [nn.Embedding(hash_buckets, hash_rank) for _ in range(hash_count)]
        )
        self.hash_input = nn.ModuleList(
            [nn.Linear(hash_rank, embedding_dim, bias=False) for _ in range(hash_count)]
        )
        self.hash_output = nn.ModuleList(
            [nn.Linear(hash_rank, embedding_dim, bias=False) for _ in range(hash_count)]
        )
        for module in [
            self.head_codes,
            self.mid_codes,
            self.head_input,
            self.head_output,
            self.mid_input,
            self.mid_output,
            *self.hash_codes,
            *self.hash_input,
            *self.hash_output,
        ]:
            if hasattr(module, "weight"):
                nn.init.normal_(module.weight, std=0.008)

    def _latent_features(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        features: list[torch.Tensor] = []
        if self.use_radial_feature:
            radial = 2.0 * torch.tanh(self.radial)
            features.append(radial if ids is None else radial[ids])
        if self.use_frequency_feature:
            frequency = self.frequency_feature.float()
            features.append(frequency if ids is None else frequency[ids])
        if not features:
            constant = self.constant_feature.float()
            features.append(constant if ids is None else constant[ids])
        return torch.cat(features, dim=-1)

    def _hash_residual(self, ids: torch.Tensor, output: bool) -> torch.Tensor:
        result: torch.Tensor | None = None
        projections = self.hash_output if output else self.hash_input
        for index, (codes, projection) in enumerate(zip(self.hash_codes, projections)):
            local = self.hash_ids[index][ids]
            sign = self.hash_signs[index][ids].unsqueeze(-1)
            value = sign * projection(codes(local))
            result = value if result is None else result + value
        assert result is not None
        return result / math.sqrt(len(self.hash_codes))

    def _add_residual_ids(self, base: torch.Tensor, ids: torch.Tensor, output: bool) -> torch.Tensor:
        result = base + self._hash_residual(ids, output=output)
        head_local = self.head_map[ids]
        head_mask = head_local >= 0
        if head_mask.any():
            projection = self.head_output if output else self.head_input
            result = result.clone()
            result[head_mask] = result[head_mask] + projection(self.head_codes(head_local[head_mask]))
        mid_local = self.mid_map[ids]
        mid_mask = mid_local >= 0
        if mid_mask.any():
            projection = self.mid_output if output else self.mid_input
            result = result.clone()
            result[mid_mask] = result[mid_mask] + projection(self.mid_codes(mid_local[mid_mask]))
        return result

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        latent = self._latent_features(ids)
        base = self.input_decoder(latent.to(self.radial.dtype))
        return self._add_residual_ids(base, ids, output=False)

    def output_weight(self) -> torch.Tensor:
        ids = torch.arange(self.vocab_size, device=self.radial.device)
        latent = self._latent_features(None)
        base = self.output_decoder(latent.to(self.radial.dtype))
        return self._add_residual_ids(base, ids, output=True)

    def output_rows(self, ids: torch.Tensor) -> torch.Tensor:
        latent = self._latent_features(ids)
        base = self.output_decoder(latent.to(self.radial.dtype))
        return self._add_residual_ids(base, ids, output=True)

    def output_bias(self) -> torch.Tensor:
        return self.bias

    @torch.no_grad()
    def initialize_from_teacher(self, teacher_weight: torch.Tensor) -> None:
        if self.use_radial_feature:
            log_norm = torch.log(teacher_weight.float().norm(dim=-1).clamp_min(1e-8))
            z = (log_norm - log_norm.mean()) / log_norm.std().clamp_min(1e-6)
            target = (z / 2.0).clamp(-0.95, 0.95)
            self.radial.copy_(torch.atanh(target).unsqueeze(-1).to(self.radial.dtype))

    def set_prefit_stage(self, stage: int) -> None:
        if stage not in {0, 1, 2}:
            raise ValueError("hash prefit stage must be 0, 1 or 2")
        hash_modules = [*self.hash_codes, *self.hash_input, *self.hash_output]
        exact_modules = [
            self.head_codes,
            self.mid_codes,
            self.head_input,
            self.head_output,
            self.mid_input,
            self.mid_output,
        ]
        for module in hash_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(stage >= 1)
        for module in exact_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(stage >= 2)


class GeometricTokenModule(TokenModule):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        geo_dim: int,
        hidden: int,
        tied_decoder: bool = False,
        decoder_extra_dim: int = 0,
    ) -> None:
        super().__init__()
        ambient = geo_dim + 1
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.ambient = ambient
        self.decoder_extra_dim = decoder_extra_dim
        self.coordinates = nn.Parameter(torch.randn(vocab_size, ambient))
        latent_dim = ambient + decoder_extra_dim
        self.input_decoder = GeoDecoder(latent_dim, hidden, embedding_dim)
        self.output_decoder = (
            self.input_decoder
            if tied_decoder
            else GeoDecoder(latent_dim, hidden, embedding_dim)
        )
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        with torch.no_grad():
            self.coordinates.copy_(normalize_sphere(self.coordinates))

    def normalized_coordinates(self) -> torch.Tensor:
        return normalize_sphere(self.coordinates)

    def _latent_features(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        coordinates = self.normalized_coordinates()
        return coordinates if ids is None else coordinates[ids]

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        latent = self._latent_features(ids)
        return self.input_decoder(latent.to(self.coordinates.dtype))

    def output_weight(self) -> torch.Tensor:
        latent = self._latent_features(None)
        return self.output_decoder(latent.to(self.coordinates.dtype))

    def output_bias(self) -> torch.Tensor:
        return self.bias

    def output_rows(self, ids: torch.Tensor) -> torch.Tensor:
        return self._endpoint_weights(ids, output=True).to(self.coordinates.dtype)

    def coordinates_tensor(self) -> torch.Tensor:
        return self.coordinates

    def _endpoint_weights(self, ids: torch.Tensor, output: bool) -> torch.Tensor:
        latent = self._latent_features(ids)
        decoder = self.output_decoder if output else self.input_decoder
        return decoder(latent.to(self.coordinates.dtype)).float()

    def geometry_losses(
        self,
        edges: torch.Tensor,
        targets: torch.Tensor,
        confidence: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # All geometry is deliberately evaluated in FP32. The diagonal never enters
        # the graph because observer edges are required to have distinct endpoints.
        device_type = self.coordinates.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            edges = edges.long()
            coordinates = self.normalized_coordinates()
            xi = coordinates[edges[:, 0]]
            xj = coordinates[edges[:, 1]]
            distance = safe_acos((xi * xj).sum(dim=-1))
            sigma = self.log_sigma.float().exp().clamp(0.1, 5.0)
            predicted = torch.exp(-(distance * distance) / (2.0 * sigma * sigma))
            weight = confidence.float() / confidence.float().mean().clamp_min(1e-8)
            relation = (weight * (predicted - targets.float()).pow(2)).mean()

            centered = coordinates - coordinates.mean(dim=0, keepdim=True)
            covariance = centered.transpose(0, 1) @ centered / coordinates.shape[0]
            target_covariance = torch.eye(
                covariance.shape[0], device=covariance.device, dtype=covariance.dtype
            ) / covariance.shape[0]
            isotropy = F.mse_loss(covariance, target_covariance)

            input_i = F.normalize(self._endpoint_weights(edges[:, 0], output=False), dim=-1)
            input_j = F.normalize(self._endpoint_weights(edges[:, 1], output=False), dim=-1)
            output_i = F.normalize(self._endpoint_weights(edges[:, 0], output=True), dim=-1)
            output_j = F.normalize(self._endpoint_weights(edges[:, 1], output=True), dim=-1)
            target_cosine = 2.0 * predicted.detach() - 1.0
            input_cosine = (input_i * input_j).sum(dim=-1)
            output_cosine = (output_i * output_j).sum(dim=-1)
            isometry = 0.5 * (
                (weight * (input_cosine - target_cosine).pow(2)).mean()
                + (weight * (output_cosine - target_cosine).pow(2)).mean()
            )
        return {"relation": relation, "isotropy": isotropy, "isometry": isometry}

    @torch.no_grad()
    def initialize_coordinates_from_teacher(self, teacher_weight: torch.Tensor) -> None:
        q = self.coordinates.shape[1]
        work = teacher_weight.float()
        u, singular, _ = torch.pca_lowrank(work, q=q, center=True, niter=4)
        latent = u[:, :q] * singular[:q]
        self.coordinates.copy_(normalize_sphere(latent).to(self.coordinates.dtype))


class FRACAdaptiveTokenModule(GeometricTokenModule):
    """Fisher-Rigidity Adaptive Codebook with a two-hash tail sketch (FRAC-2H).

    Every token receives a global spherical direction. A learned radial feature and
    fixed log-frequency feature restore information intentionally removed by unit
    normalization. Separate nonlinear input/output decoders eliminate the pure-tied
    bottleneck. Frequent and medium-frequency tokens receive exact residual codes;
    every token also receives a compact multi-hash residual sketch, giving the tail
    collision-tolerant capacity without a full V x d table.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        geo_dim: int,
        hidden: int,
        frequencies: np.ndarray,
        head_cutoff: int,
        mid_cutoff: int,
        head_rank: int,
        mid_rank: int,
        hash_buckets: int,
        hash_rank: int,
        hash_count: int,
        use_radial_feature: bool,
        use_frequency_feature: bool,
    ) -> None:
        self.use_radial_feature = bool(use_radial_feature)
        self.use_frequency_feature = bool(use_frequency_feature)
        extra = int(self.use_radial_feature) + int(self.use_frequency_feature)
        super().__init__(
            vocab_size,
            embedding_dim,
            geo_dim,
            hidden,
            tied_decoder=False,
            decoder_extra_dim=extra,
        )
        frequency_array = np.asarray(frequencies, dtype=np.float64)
        if frequency_array.shape != (vocab_size,):
            raise ValueError("frequencies must have shape (vocab_size,)")
        order = np.argsort(-frequency_array, kind="stable")
        head_ids = order[:head_cutoff]
        mid_ids = order[head_cutoff:mid_cutoff]
        head_map = np.full(vocab_size, -1, dtype=np.int64)
        mid_map = np.full(vocab_size, -1, dtype=np.int64)
        head_map[head_ids] = np.arange(len(head_ids), dtype=np.int64)
        mid_map[mid_ids] = np.arange(len(mid_ids), dtype=np.int64)
        self.register_buffer("head_ids", torch.from_numpy(head_ids.astype(np.int64)))
        self.register_buffer("mid_ids", torch.from_numpy(mid_ids.astype(np.int64)))
        self.register_buffer("head_map", torch.from_numpy(head_map))
        self.register_buffer("mid_map", torch.from_numpy(mid_map))

        log_frequency = np.log1p(frequency_array)
        log_frequency = (log_frequency - log_frequency.mean()) / max(log_frequency.std(), 1e-8)
        log_frequency = np.clip(log_frequency, -4.0, 4.0).astype(np.float32)
        self.register_buffer("frequency_feature", torch.from_numpy(log_frequency[:, None]))
        self.radial = nn.Parameter(torch.zeros(vocab_size, 1))

        self.head_codes = nn.Embedding(len(head_ids), head_rank)
        self.mid_codes = nn.Embedding(len(mid_ids), mid_rank)
        self.head_input = nn.Linear(head_rank, embedding_dim, bias=False)
        self.head_output = nn.Linear(head_rank, embedding_dim, bias=False)
        self.mid_input = nn.Linear(mid_rank, embedding_dim, bias=False)
        self.mid_output = nn.Linear(mid_rank, embedding_dim, bias=False)

        # Deterministic universal-hash maps. Multiple small tables are cheaper than
        # one per-token tail table while greatly reducing destructive collisions.
        token_ids = np.arange(vocab_size, dtype=np.uint64)
        hash_ids: list[np.ndarray] = []
        hash_signs: list[np.ndarray] = []
        primes = [11400714819323198485, 14029467366897019727, 1609587929392839161, 9650029242287828579]
        offsets = [0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9]
        for index in range(hash_count):
            mixed = token_ids * np.uint64(primes[index]) + np.uint64(offsets[index])
            mixed ^= mixed >> np.uint64(29 + index)
            hash_ids.append((mixed % np.uint64(hash_buckets)).astype(np.int64))
            signs = np.where(((mixed >> np.uint64(17 + index)) & np.uint64(1)) == 0, -1.0, 1.0)
            hash_signs.append(signs.astype(np.float32))
        self.register_buffer("hash_ids", torch.from_numpy(np.stack(hash_ids, axis=0)))
        self.register_buffer("hash_signs", torch.from_numpy(np.stack(hash_signs, axis=0)))
        self.hash_codes = nn.ModuleList(
            [nn.Embedding(hash_buckets, hash_rank) for _ in range(hash_count)]
        )
        self.hash_input = nn.ModuleList(
            [nn.Linear(hash_rank, embedding_dim, bias=False) for _ in range(hash_count)]
        )
        self.hash_output = nn.ModuleList(
            [nn.Linear(hash_rank, embedding_dim, bias=False) for _ in range(hash_count)]
        )

        for module in [
            self.head_codes,
            self.mid_codes,
            self.head_input,
            self.head_output,
            self.mid_input,
            self.mid_output,
            *self.hash_codes,
            *self.hash_input,
            *self.hash_output,
        ]:
            if hasattr(module, "weight"):
                nn.init.normal_(module.weight, std=0.008)

    def _latent_features(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        coordinates = self.normalized_coordinates()
        if ids is not None:
            coordinates = coordinates[ids]
        features = [coordinates]
        if self.use_radial_feature:
            radial = 2.0 * torch.tanh(self.radial)
            features.append(radial if ids is None else radial[ids])
        if self.use_frequency_feature:
            frequency = self.frequency_feature.float()
            features.append(frequency if ids is None else frequency[ids])
        return torch.cat(features, dim=-1)

    def _hash_residual(self, ids: torch.Tensor, output: bool) -> torch.Tensor:
        result: torch.Tensor | None = None
        projections = self.hash_output if output else self.hash_input
        for index, (codes, projection) in enumerate(zip(self.hash_codes, projections)):
            local = self.hash_ids[index][ids]
            sign = self.hash_signs[index][ids].unsqueeze(-1)
            value = sign * projection(codes(local))
            result = value if result is None else result + value
        assert result is not None
        return result / math.sqrt(len(self.hash_codes))

    def _add_residual_ids(self, base: torch.Tensor, ids: torch.Tensor, output: bool) -> torch.Tensor:
        result = base + self._hash_residual(ids, output=output)
        head_local = self.head_map[ids]
        head_mask = head_local >= 0
        if head_mask.any():
            projection = self.head_output if output else self.head_input
            residual = projection(self.head_codes(head_local[head_mask]))
            result = result.clone()
            result[head_mask] = result[head_mask] + residual
        mid_local = self.mid_map[ids]
        mid_mask = mid_local >= 0
        if mid_mask.any():
            projection = self.mid_output if output else self.mid_input
            residual = projection(self.mid_codes(mid_local[mid_mask]))
            result = result.clone()
            result[mid_mask] = result[mid_mask] + residual
        return result

    def input_embedding(self, ids: torch.Tensor) -> torch.Tensor:
        latent = self._latent_features(ids)
        base = self.input_decoder(latent.to(self.coordinates.dtype))
        return self._add_residual_ids(base, ids, output=False)

    def output_weight(self) -> torch.Tensor:
        device = self.coordinates.device
        ids = torch.arange(self.vocab_size, device=device)
        latent = self._latent_features(None)
        base = self.output_decoder(latent.to(self.coordinates.dtype))
        return self._add_residual_ids(base, ids, output=True)

    def _endpoint_weights(self, ids: torch.Tensor, output: bool) -> torch.Tensor:
        latent = self._latent_features(ids)
        decoder = self.output_decoder if output else self.input_decoder
        base = decoder(latent.to(self.coordinates.dtype))
        return self._add_residual_ids(base, ids, output=output).float()

    @torch.no_grad()
    def initialize_coordinates_from_teacher(self, teacher_weight: torch.Tensor) -> None:
        super().initialize_coordinates_from_teacher(teacher_weight)
        if self.use_radial_feature:
            log_norm = torch.log(teacher_weight.float().norm(dim=-1).clamp_min(1e-8))
            z = (log_norm - log_norm.mean()) / log_norm.std().clamp_min(1e-6)
            target = (z / 2.0).clamp(-0.95, 0.95)
            self.radial.copy_(torch.atanh(target).unsqueeze(-1).to(self.radial.dtype))

    def set_prefit_stage(self, stage: int) -> None:
        """Stage 0: manifold; stage 1: +hash sketch; stage 2: +exact tiers."""
        if stage not in {0, 1, 2}:
            raise ValueError("FRAC prefit stage must be 0, 1 or 2")
        hash_modules = [*self.hash_codes, *self.hash_input, *self.hash_output]
        exact_modules = [
            self.head_codes,
            self.mid_codes,
            self.head_input,
            self.head_output,
            self.mid_input,
            self.mid_output,
        ]
        for module in hash_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(stage >= 1)
        for module in exact_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(stage >= 2)


class GPTLanguageModel(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        frequencies: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        if cfg.token_kind == "baseline":
            self.token_module: TokenModule = StandardTiedTokenModule(cfg.vocab_size, cfg.n_embd)
        elif cfg.token_kind == "lowrank":
            self.token_module = LinearFactorizedTokenModule(
                cfg.vocab_size, cfg.n_embd, cfg.factor_rank
            )
        elif cfg.token_kind == "adaptive":
            if frequencies is None:
                raise ValueError("adaptive token module requires token frequencies")
            self.token_module = AdaptiveTieredTokenModule(
                cfg.vocab_size,
                cfg.n_embd,
                frequencies,
                cfg.head_cutoff,
                cfg.mid_cutoff,
                cfg.head_rank,
                cfg.mid_rank,
                cfg.tail_rank,
            )
        elif cfg.token_kind == "hash":
            if frequencies is None:
                raise ValueError("hash token module requires token frequencies")
            self.token_module = HashAdaptiveTokenModule(
                cfg.vocab_size,
                cfg.n_embd,
                cfg.geo_hidden,
                frequencies,
                cfg.head_cutoff,
                cfg.mid_cutoff,
                cfg.head_rank,
                cfg.mid_rank,
                cfg.hash_buckets,
                cfg.hash_rank,
                cfg.hash_count,
                cfg.use_radial_feature,
                cfg.use_frequency_feature,
            )
        elif cfg.token_kind == "geo":
            self.token_module = GeometricTokenModule(
                cfg.vocab_size,
                cfg.n_embd,
                cfg.geo_dim,
                cfg.geo_hidden,
                tied_decoder=cfg.geo_tied,
            )
        elif cfg.token_kind == "frac":
            if frequencies is None:
                raise ValueError("FRAC requires token frequencies")
            self.token_module = FRACAdaptiveTokenModule(
                cfg.vocab_size,
                cfg.n_embd,
                cfg.geo_dim,
                cfg.geo_hidden,
                frequencies,
                cfg.head_cutoff,
                cfg.mid_cutoff,
                cfg.head_rank,
                cfg.mid_rank,
                cfg.hash_buckets,
                cfg.hash_rank,
                cfg.hash_count,
                cfg.use_radial_feature,
                cfg.use_frequency_feature,
            )
        else:
            raise AssertionError(cfg.token_kind)

        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = LayerNorm(cfg.n_embd, cfg.bias)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(parameter, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, time = ids.shape
        if time > self.cfg.block_size:
            raise ValueError("sequence exceeds block_size")
        positions = torch.arange(time, device=ids.device)
        x = self.drop(self.token_module.input_embedding(ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = F.linear(
            x,
            self.token_module.output_weight_for_forward(),
            self.token_module.output_bias(),
        )
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.token_module.clear_output_cache()
        return result

    def body_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("token_module.")
        }

    def load_body_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        unexpected_body = [key for key in unexpected if not key.startswith("token_module.")]
        missing_body = [key for key in missing if not key.startswith("token_module.")]
        if unexpected_body or missing_body:
            raise RuntimeError(
                f"body state mismatch: missing={missing_body}, unexpected={unexpected_body}"
            )

    def parameter_counts(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        token = self.token_module.token_parameter_count()
        return {"total": total, "trainable": trainable, "token_module": token, "body": total - token}

    @torch.no_grad()
    def generate(
        self,
        prefix: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        ids = prefix
        for _ in range(max_new_tokens):
            context = ids[:, -self.cfg.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / max(temperature, 1e-4)
            if top_k > 0:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                next_logits = next_logits.masked_fill(
                    next_logits < values[:, [-1]], float("-inf")
                )
            probability = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probability, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
        self.train(was_training)
        return ids


def model_config_from_dict(payload: dict[str, Any]) -> ModelConfig:
    return ModelConfig(**payload)
