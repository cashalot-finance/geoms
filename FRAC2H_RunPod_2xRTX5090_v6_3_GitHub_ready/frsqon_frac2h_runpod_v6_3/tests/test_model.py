from __future__ import annotations

import numpy as np
import torch

from frsqon_final.config import ModelConfig
from frsqon_final.model import GPTLanguageModel


def _config(kind: str, tied: bool = False) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        token_kind=kind,
        factor_rank=8,
        geo_dim=4,
        geo_hidden=16,
        geo_tied=tied,
        head_cutoff=16,
        mid_cutoff=64,
        head_rank=8,
        mid_rank=4,
        hash_buckets=32,
        hash_rank=4,
        hash_count=2,
        tail_rank=3,
    )


def test_all_token_modules_forward_backward() -> None:
    frequencies = np.arange(128, 0, -1)
    for kind in ["baseline", "lowrank", "adaptive", "hash", "geo", "frac"]:
        model = GPTLanguageModel(_config(kind), frequencies=frequencies)
        x = torch.randint(0, 128, (3, 16))
        y = torch.randint(0, 128, (3, 16))
        logits, loss = model(x, y)
        assert logits.shape == (3, 16, 128)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )


def test_geometry_losses_are_finite() -> None:
    frequencies = np.arange(128, 0, -1)
    model = GPTLanguageModel(_config("frac"), frequencies=frequencies)
    edges = torch.randint(0, 128, (256, 2))
    edges = edges[edges[:, 0] != edges[:, 1]]
    targets = torch.rand(len(edges))
    confidence = torch.rand(len(edges)) + 0.1
    losses = model.token_module.geometry_losses(edges, targets, confidence)
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    coordinates = model.token_module.coordinates_tensor()
    assert coordinates is not None
    assert coordinates.grad is not None
    assert torch.isfinite(coordinates.grad).all()


def test_frac_reduces_large_vocabulary_token_parameters() -> None:
    frequencies = np.arange(8192, 0, -1)
    base = ModelConfig(vocab_size=8192, token_kind="baseline")
    frac = ModelConfig(vocab_size=8192, token_kind="frac")
    base_model = GPTLanguageModel(base, frequencies=frequencies)
    frac_model = GPTLanguageModel(frac, frequencies=frequencies)
    assert frac_model.parameter_counts()["token_module"] < 0.25 * base_model.parameter_counts()["token_module"]


def test_eval_output_materialization_cache_is_exact_and_invalidated() -> None:
    frequencies = np.arange(128, 0, -1)
    model = GPTLanguageModel(_config("frac"), frequencies=frequencies)
    x = torch.randint(0, 128, (2, 8))
    model.eval()
    with torch.no_grad():
        first, _ = model(x)
        cached = model.token_module._eval_output_weight_cache
        second, _ = model(x)
    assert cached is not None
    assert model.token_module._eval_output_weight_cache is cached
    assert torch.equal(first, second)
    model.train()
    assert model.token_module._eval_output_weight_cache is None


def test_geo_decoder_is_stable_under_large_mixed_precision_loss_scale() -> None:
    """Regression test for the P100 calibration overflow reported in v6.0."""
    from frsqon_final.model import GeoDecoder

    torch.manual_seed(123)
    decoder = GeoDecoder(latent_dim=12, hidden=32, output_dim=64)
    latent = torch.randn(512, 12)
    try:
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            output = decoder(latent)
            scaled_loss = output.square().mean() * 65536.0
    except RuntimeError as exc:
        # A few old CPU builds do not implement float16 autocast. The CUDA path
        # is covered by the same explicit FP32 skip projection in GeoDecoder.
        if "not implemented" in str(exc).lower():
            return
        raise
    scaled_loss.backward()
    assert output.dtype == torch.float32
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in decoder.parameters()
    )


def test_adaptive_tier_autocast_forward_backward_dtype_safe() -> None:
    """Regression for mixed-dtype indexed assembly under autocast.

    CPU bfloat16 autocast reproduces the same PyTorch index-put contract that
    failed with CUDA float16 on P100, so the test remains runnable in CPU-only CI.
    """
    frequencies = np.arange(1, 65, dtype=np.int64)
    cfg = ModelConfig(
        vocab_size=64,
        block_size=12,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        token_kind="adaptive",
        head_cutoff=8,
        mid_cutoff=32,
        head_rank=8,
        mid_rank=4,
        tail_rank=2,
    )
    model = GPTLanguageModel(cfg, frequencies=frequencies)
    ids = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    targets = torch.randint(0, cfg.vocab_size, ids.shape)

    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits, loss = model(ids, targets)
    except RuntimeError as exc:
        # Some old CPU builds do not implement all bfloat16 kernels.  Do not hide
        # dtype-mismatch failures, which are the exact regression target.
        if "not implemented" in str(exc).lower():
            return
        raise

    assert loss is not None
    assert torch.isfinite(logits.float()).all()
    assert torch.isfinite(loss.float())
    loss.float().backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
