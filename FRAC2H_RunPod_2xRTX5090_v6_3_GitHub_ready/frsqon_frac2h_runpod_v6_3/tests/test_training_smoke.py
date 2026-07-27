from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm

from frsqon_final.config import ModelConfig, TrainConfig
from frsqon_final.training import train_run


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_data(root: Path, vocab_size: int = 320) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    text = ("This is a small deterministic language modeling corpus.\n" * 500)
    train_text = root / "tiny.txt"
    train_text.write_text(text, encoding="utf-8")
    prefix = root / "tiny_sp"
    spm.SentencePieceTrainer.train(
        input=str(train_text),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        shuffle_input_sentence=False,
        input_sentence_size=0,
        num_threads=1,
        normalization_rule_name="identity",
        hard_vocab_limit=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        minloglevel=2,
    )
    tokenizer = root / "tokenizer.model"
    tokenizer.write_bytes(prefix.with_suffix(".model").read_bytes())
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer))
    ids = np.asarray(processor.encode(text, out_type=int), dtype=np.uint16)
    for split in ["train", "valid", "test"]:
        repeats = 4 if split == "train" else 1
        np.tile(ids, repeats).tofile(root / f"{split}.bin")
    frequencies = np.bincount(np.tile(ids, 4).astype(np.int64), minlength=vocab_size)
    np.save(root / "train_frequencies.npy", frequencies)
    manifest = {
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "tokenizer_sha256": _sha(tokenizer),
        "splits": {
            split: {"tokens": int((root / f"{split}.bin").stat().st_size // 2)}
            for split in ["train", "valid", "test"]
        },
    }
    (root / "encoded_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_teacher_and_lowrank_student_smoke(tmp_path: Path) -> None:
    data_dir = _make_data(tmp_path / "data")
    base_model = ModelConfig(
        vocab_size=320,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        token_kind="baseline",
        head_cutoff=32,
        mid_cutoff=128,
        hash_buckets=64,
        hash_rank=4,
    )
    teacher_cfg = TrainConfig(
        name="teacher",
        seed=1,
        model=base_model,
        data_dir=str(data_dir),
        out_dir=str(tmp_path / "teacher"),
        init_mode="scratch",
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=2,
        warmup_steps=1,
        eval_interval=1,
        eval_batches=1,
        sample_interval=0,
        sample_tokens=8,
        hard_wall_seconds=120,
        dtype="float32",
        device="cpu",
        freeze_body_steps=0,
        save_resume_checkpoint=False,
        evaluate_test=False,
    )
    teacher_summary = train_run(teacher_cfg)
    assert teacher_summary["successful_optimizer_steps"] == 2
    checkpoint = tmp_path / "teacher" / "best_weights.pt"
    assert checkpoint.exists()

    student_model = ModelConfig(**{**base_model.__dict__, "token_kind": "lowrank", "factor_rank": 8})
    student_cfg = TrainConfig(
        name="student",
        seed=2,
        model=student_model,
        data_dir=str(data_dir),
        out_dir=str(tmp_path / "student"),
        init_mode="teacher",
        teacher_checkpoint=str(checkpoint),
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=2,
        warmup_steps=1,
        eval_interval=1,
        eval_batches=1,
        sample_interval=0,
        sample_tokens=8,
        hard_wall_seconds=120,
        dtype="float32",
        device="cpu",
        prefit_steps=2,
        freeze_body_steps=0,
        save_resume_checkpoint=False,
    )
    student_summary = train_run(student_cfg)
    assert student_summary["successful_optimizer_steps"] == 2
    assert student_summary["parameter_delta_l2"] > 0
    assert np.isfinite(student_summary["test_exact_loss"])
    assert student_summary["inference_warm_tokens_per_second"] > 0
    assert student_summary["checkpoint_bytes"] > 0
    assert (tmp_path / "student" / "RUN_COMPLETE").exists()

    # The two new parameter-matched classical controls must support the same
    # teacher initialization, exact vocabulary objective and inference audit.
    for kind in ["adaptive", "hash"]:
        control_model = ModelConfig(
            **{
                **base_model.__dict__,
                "token_kind": kind,
                "geo_hidden": 16,
                "head_rank": 8,
                "mid_rank": 4,
                "tail_rank": 3,
                "hash_buckets": 64,
                "hash_rank": 4,
                "hash_count": 2,
            }
        )
        control_cfg = TrainConfig(
            name=f"{kind}_student",
            seed=20 if kind == "adaptive" else 21,
            model=control_model,
            data_dir=str(data_dir),
            out_dir=str(tmp_path / f"{kind}_student"),
            init_mode="teacher",
            teacher_checkpoint=str(checkpoint),
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=2,
            warmup_steps=1,
            eval_interval=1,
            eval_batches=1,
            sample_interval=0,
            sample_tokens=8,
            hard_wall_seconds=120,
            dtype="float32",
            device="cpu",
            prefit_steps=3,
            freeze_body_steps=0,
            save_resume_checkpoint=False,
        )
        control_summary = train_run(control_cfg)
        assert control_summary["successful_optimizer_steps"] == 2
        assert np.isfinite(control_summary["test_exact_loss"])
        assert control_summary["inference_warm_tokens_per_second"] > 0
        assert control_summary["checkpoint_bytes"] > 0


def test_frac_observer_training_smoke(tmp_path: Path) -> None:
    data_dir = _make_data(tmp_path / "data_frac")
    vocab_size = 320
    base_model = ModelConfig(
        vocab_size=vocab_size,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        token_kind="baseline",
        head_cutoff=32,
        mid_cutoff=128,
        hash_buckets=64,
        hash_rank=4,
    )
    teacher_dir = tmp_path / "teacher_frac"
    train_run(
        TrainConfig(
            name="teacher_frac",
            seed=3,
            model=base_model,
            data_dir=str(data_dir),
            out_dir=str(teacher_dir),
            init_mode="scratch",
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=1,
            warmup_steps=1,
            eval_interval=1,
            eval_batches=1,
            sample_interval=0,
            sample_tokens=8,
            hard_wall_seconds=120,
            dtype="float32",
            device="cpu",
            freeze_body_steps=0,
            save_resume_checkpoint=False,
            evaluate_test=False,
        )
    )

    rng = np.random.default_rng(7)
    edge_set: set[tuple[int, int]] = set()
    while len(edge_set) < 1400:
        a, b = rng.integers(0, vocab_size, size=2)
        if a != b:
            edge_set.add(tuple(sorted((int(a), int(b)))))
    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    targets = rng.random(len(edges)).astype(np.float32)
    confidence = (0.2 + rng.random(len(edges))).astype(np.float32)
    positive = targets > 0.5
    relation_path = tmp_path / "relations.npz"
    np.savez_compressed(
        relation_path,
        train_edges=edges[:1200],
        train_targets=targets[:1200],
        train_confidence=confidence[:1200],
        train_positive=positive[:1200],
        holdout_edges=edges[1200:],
        holdout_targets=targets[1200:],
        holdout_confidence=confidence[1200:],
        holdout_positive=positive[1200:],
    )
    frac_model = ModelConfig(
        **{
            **base_model.__dict__,
            "token_kind": "frac",
            "geo_dim": 4,
            "geo_hidden": 16,
            "head_rank": 8,
            "mid_rank": 4,
        }
    )
    summary = train_run(
        TrainConfig(
            name="frac_observer",
            seed=4,
            model=frac_model,
            data_dir=str(data_dir),
            out_dir=str(tmp_path / "frac_observer"),
            init_mode="teacher",
            teacher_checkpoint=str(teacher_dir / "best_weights.pt"),
            observer_design="local_task_fisher",
            relation_file=str(relation_path),
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=2,
            warmup_steps=1,
            eval_interval=1,
            eval_batches=1,
            sample_interval=0,
            sample_tokens=8,
            hard_wall_seconds=120,
            dtype="float32",
            device="cpu",
            prefit_steps=3,
            freeze_body_steps=0,
            observer_edge_factor=1.5,
            observer_batch_edges=64,
            save_resume_checkpoint=False,
        )
    )
    assert summary["successful_optimizer_steps"] == 2
    assert summary["nonfinite_gradient_steps"] == 0
    assert summary["observer"]["edge_count"] == int(round(1.5 * vocab_size))
    assert np.isfinite(summary["test_exact_loss"])
    assert summary["observer"]["kernel_sigma"] == summary["observer_history"][-1]["kernel_sigma"]
    assert summary["inference_warm_tokens_per_second"] > 0
