from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .utils import json_dump, json_load, sha256_file

# The first URL is the canonical release endpoint; the mirror is used only if the
# original endpoint is temporarily unavailable.
WIKITEXT103_URLS = [
    "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip",
    "https://wikitext.smerity.com/wikitext-103-raw-v1.zip",
]
EXPECTED_ARCHIVE_BYTES = 191_984_949
EXPECTED_ARCHIVE_SHA256 = "91c00ae287f0d699e18605c84afc9e45c192bc6b7797ff8837e5474655a33794"

EXPECTED_FILES = {
    "train": "wiki.train.raw",
    "valid": "wiki.valid.raw",
    "test": "wiki.test.raw",
}
MINIMUM_BYTES = {"train": 100_000_000, "valid": 100_000, "test": 100_000}


def _safe_extract(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"CRC failure: {bad}")
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise RuntimeError(f"unsafe zip member: {member.filename}")
        archive.extractall(destination)


def _discover_raw(base: Path) -> dict[str, Path] | None:
    found: dict[str, Path] = {}
    for split, name in EXPECTED_FILES.items():
        matches = sorted(base.rglob(name))
        if not matches:
            return None
        path = matches[0]
        if path.stat().st_size < MINIMUM_BYTES[split]:
            return None
        found[split] = path
    return found


def _download_first_available(urls: list[str], destination: Path) -> str:
    errors: list[str] = []
    temporary = destination.with_suffix(destination.suffix + ".partial")
    temporary.unlink(missing_ok=True)
    for url in urls:
        try:
            print(f"Downloading WikiText-103 from {url}")
            request = urllib.request.Request(url, headers={"User-Agent": "frsqon-final/0.5"})
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as writer:
                shutil.copyfileobj(response, writer, length=1024 * 1024)
            if temporary.stat().st_size != EXPECTED_ARCHIVE_BYTES:
                raise RuntimeError(
                    f"unexpected WikiText archive size: {temporary.stat().st_size}"
                )
            if sha256_file(temporary) != EXPECTED_ARCHIVE_SHA256:
                raise RuntimeError("WikiText archive SHA-256 mismatch")
            with zipfile.ZipFile(temporary) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise zipfile.BadZipFile(f"CRC failure: {bad}")
            temporary.replace(destination)
            return url
        except Exception as exc:  # pragma: no cover - network-specific
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            temporary.unlink(missing_ok=True)
    raise RuntimeError("all WikiText-103 download sources failed:\n" + "\n".join(errors))


def prepare_wikitext103(data_root: str | Path, source: str | Path | None = None) -> dict[str, str]:
    root = Path(data_root)
    raw_root = root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    existing = _discover_raw(raw_root)
    source_path = Path(source).expanduser().resolve() if source else None
    archive_path = root / "wikitext-103-raw-v1.zip"
    manifest_path = root / "dataset_manifest.json"
    source_url: str | None = None
    if manifest_path.exists():
        try:
            previous_manifest = json_load(manifest_path)
            source_url = previous_manifest.get("source_url")
        except Exception:
            # A malformed manifest is regenerated from the verified local files.
            source_url = None

    if existing is None and source_path is not None:
        if source_path.is_dir():
            found = _discover_raw(source_path)
            if found is None:
                raise FileNotFoundError("source directory does not contain complete WikiText-103 raw files")
            target_dir = raw_root / "wikitext-103-raw"
            target_dir.mkdir(parents=True, exist_ok=True)
            for split, path in found.items():
                shutil.copy2(path, target_dir / EXPECTED_FILES[split])
        elif source_path.is_file() and source_path.suffix.lower() == ".zip":
            if source_path != archive_path:
                shutil.copy2(source_path, archive_path)
            if archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
                raise RuntimeError(
                    f"provided WikiText archive has unexpected size: {archive_path.stat().st_size}"
                )
            if sha256_file(archive_path) != EXPECTED_ARCHIVE_SHA256:
                raise RuntimeError("provided WikiText archive SHA-256 mismatch")
            _safe_extract(archive_path, raw_root)
        else:
            raise FileNotFoundError(f"unsupported DATA_SOURCE: {source_path}")
        existing = _discover_raw(raw_root)

    if existing is None:
        if archive_path.exists() and (
            archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES
            or sha256_file(archive_path) != EXPECTED_ARCHIVE_SHA256
        ):
            archive_path.unlink(missing_ok=True)
        if not archive_path.exists():
            source_url = _download_first_available(WIKITEXT103_URLS, archive_path)
        try:
            _safe_extract(archive_path, raw_root)
        except (zipfile.BadZipFile, RuntimeError):
            # A stale partial archive should not poison a one-shot run.
            archive_path.unlink(missing_ok=True)
            source_url = _download_first_available(WIKITEXT103_URLS, archive_path)
            _safe_extract(archive_path, raw_root)
        existing = _discover_raw(raw_root)

    if existing is None:
        raise RuntimeError("WikiText-103 extraction completed but the full official splits were not found")

    manifest = {
        "dataset": "WikiText-103 raw v1",
        "source_url": source_url,
        "known_urls": WIKITEXT103_URLS,
        "expected_archive_bytes": EXPECTED_ARCHIVE_BYTES,
        "expected_archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "archive_path": str(archive_path.resolve()) if archive_path.exists() else None,
        "archive_sha256": sha256_file(archive_path) if archive_path.exists() else None,
        "splits": {
            split: {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for split, path in existing.items()
        },
    }
    json_dump(manifest_path, manifest)
    return {split: str(path.resolve()) for split, path in existing.items()}


def train_sentencepiece_tokenizer(
    train_file: str | Path,
    output_dir: str | Path,
    vocab_size: int = 8192,
) -> Path:
    import sentencepiece as spm

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f"sp_bpe_{vocab_size}"
    model_path = prefix.with_suffix(".model")
    vocab_path = prefix.with_suffix(".vocab")
    manifest_path = output_dir / "tokenizer_manifest.json"
    train_hash = sha256_file(train_file)

    if model_path.exists() and vocab_path.exists() and manifest_path.exists():
        manifest = json_load(manifest_path)
        processor = spm.SentencePieceProcessor(model_file=str(model_path))
        valid = (
            processor.vocab_size() == vocab_size
            and manifest.get("vocab_size") == vocab_size
            and manifest.get("train_sha256") == train_hash
            and manifest.get("model_sha256") == sha256_file(model_path)
            and manifest.get("vocab_sha256") == sha256_file(vocab_path)
        )
        if valid:
            return model_path
        model_path.unlink(missing_ok=True)
        vocab_path.unlink(missing_ok=True)

    spm.SentencePieceTrainer.train(
        input=str(Path(train_file).resolve()),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        split_digits=True,
        split_by_unicode_script=True,
        split_by_whitespace=True,
        split_by_number=True,
        max_sentencepiece_length=16,
        add_dummy_prefix=True,
        allow_whitespace_only_pieces=True,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        shuffle_input_sentence=False,
        input_sentence_size=0,
        max_sentence_length=32768,
        seed_sentencepiece_size=1_000_000,
        num_threads=1,
        train_extremely_large_corpus=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        hard_vocab_limit=True,
    )
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    if processor.vocab_size() != vocab_size:
        raise RuntimeError(
            f"tokenizer vocabulary mismatch: {processor.vocab_size()} != {vocab_size}"
        )
    json_dump(
        manifest_path,
        {
            "library": "sentencepiece",
            "library_version": getattr(spm, "__version__", "unknown"),
            "model_type": "bpe",
            "vocab_size": vocab_size,
            "train_sha256": train_hash,
            "model_path": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
            "vocab_path": str(vocab_path.resolve()),
            "vocab_sha256": sha256_file(vocab_path),
            "deterministic_settings": {
                "shuffle_input_sentence": False,
                "num_threads": 1,
                "normalization_rule_name": "identity",
                "input_sentence_size": 0,
            },
        },
    )
    return model_path


def _encode_text_file(
    source: Path,
    destination: Path,
    model_path: Path,
    vocab_size: int,
    collect_frequencies: bool,
) -> tuple[int, np.ndarray | None]:
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    dtype = np.uint16 if vocab_size <= np.iinfo(np.uint16).max else np.uint32
    frequencies = np.zeros(vocab_size, dtype=np.int64) if collect_frequencies else None
    total = 0
    chunk: list[int] = []
    flush_at = 1_000_000
    temporary = destination.with_suffix(destination.suffix + ".partial")
    temporary.unlink(missing_ok=True)
    with source.open("r", encoding="utf-8") as reader, temporary.open("wb") as writer:
        for line in reader:
            ids = processor.encode(line.rstrip("\n"), out_type=int)
            ids.append(processor.eos_id())
            chunk.extend(ids)
            if len(chunk) >= flush_at:
                array = np.asarray(chunk, dtype=dtype)
                array.tofile(writer)
                if frequencies is not None:
                    frequencies += np.bincount(array.astype(np.int64), minlength=vocab_size)
                total += len(array)
                chunk.clear()
        if chunk:
            array = np.asarray(chunk, dtype=dtype)
            array.tofile(writer)
            if frequencies is not None:
                frequencies += np.bincount(array.astype(np.int64), minlength=vocab_size)
            total += len(array)
    temporary.replace(destination)
    return total, frequencies


def encode_wikitext103(
    split_files: dict[str, str],
    tokenizer_model: str | Path,
    output_dir: str | Path,
    vocab_size: int,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(tokenizer_model)
    dtype_name = "uint16" if vocab_size <= np.iinfo(np.uint16).max else "uint32"
    manifest_path = output_dir / "encoded_manifest.json"
    tokenizer_hash = sha256_file(model_path)
    source_hashes = {split: sha256_file(path) for split, path in split_files.items()}
    old = json_load(manifest_path) if manifest_path.exists() else {}
    paths: dict[str, str] = {}
    metadata: dict[str, object] = {
        "vocab_size": vocab_size,
        "dtype": dtype_name,
        "tokenizer_model": str(model_path.resolve()),
        "tokenizer_sha256": tokenizer_hash,
        "splits": {},
    }
    frequencies: np.ndarray | None = None

    for split in ("train", "valid", "test"):
        source = Path(split_files[split])
        destination = output_dir / f"{split}.bin"
        old_split = old.get("splits", {}).get(split, {}) if isinstance(old, dict) else {}
        can_reuse = (
            destination.exists()
            and old.get("vocab_size") == vocab_size
            and old.get("dtype") == dtype_name
            and old.get("tokenizer_sha256") == tokenizer_hash
            and old_split.get("source_sha256") == source_hashes[split]
            and int(old_split.get("encoded_bytes", -1)) == destination.stat().st_size
            and old_split.get("encoded_sha256") == sha256_file(destination)
        )
        if can_reuse:
            metadata["splits"][split] = old_split
            paths[split] = str(destination.resolve())
            continue

        total, split_frequencies = _encode_text_file(
            source,
            destination,
            model_path,
            vocab_size,
            collect_frequencies=(split == "train"),
        )
        if split_frequencies is not None:
            frequencies = split_frequencies
        metadata["splits"][split] = {
            "source_path": str(source.resolve()),
            "source_sha256": source_hashes[split],
            "encoded_path": str(destination.resolve()),
            "encoded_bytes": destination.stat().st_size,
            "tokens": total,
            "encoded_sha256": sha256_file(destination),
        }
        paths[split] = str(destination.resolve())
        json_dump(manifest_path, metadata)

    frequency_path = output_dir / "train_frequencies.npy"
    if (
        frequencies is None
        and frequency_path.exists()
        and can_reuse
        and old.get("frequency_sha256") == sha256_file(frequency_path)
    ):
        frequencies = np.load(frequency_path)
    if frequencies is None:
        train_path = Path(paths["train"])
        train = np.memmap(train_path, mode="r", dtype=np.dtype(dtype_name))
        frequencies = np.bincount(np.asarray(train, dtype=np.int64), minlength=vocab_size)
    np.save(frequency_path, frequencies)
    metadata["frequency_path"] = str(frequency_path.resolve())
    metadata["frequency_sha256"] = sha256_file(frequency_path)
    json_dump(manifest_path, metadata)
    return paths


class TokenMemmapDataset:
    def __init__(self, encoded_dir: str | Path, tokenizer_model: str | Path) -> None:
        import sentencepiece as spm

        self.encoded_dir = Path(encoded_dir)
        self.manifest = json_load(self.encoded_dir / "encoded_manifest.json")
        self.vocab_size = int(self.manifest["vocab_size"])
        self.dtype = np.dtype(self.manifest["dtype"])
        tokenizer_model = Path(tokenizer_model)
        if self.manifest.get("tokenizer_sha256") != sha256_file(tokenizer_model):
            raise RuntimeError("tokenizer.model does not match encoded_manifest.json")
        self.arrays = {
            split: np.memmap(
                self.encoded_dir / f"{split}.bin", mode="r", dtype=self.dtype
            )
            for split in ("train", "valid", "test")
        }
        self.frequencies = np.load(self.encoded_dir / "train_frequencies.npy")
        if self.frequencies.shape != (self.vocab_size,):
            raise RuntimeError("train_frequencies.npy has the wrong shape")
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_model))
        if self.tokenizer.vocab_size() != self.vocab_size:
            raise RuntimeError("tokenizer vocabulary does not match encoded data")

    def get_batch(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        device: torch.device,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.arrays[split]
        if len(data) <= block_size + 1:
            raise ValueError(f"split {split} is too small for block_size={block_size}")
        starts = torch.randint(
            0,
            len(data) - block_size - 1,
            (batch_size,),
            generator=generator,
        ).numpy()
        offsets = starts[:, None] + np.arange(block_size + 1, dtype=np.int64)[None, :]
        batch = np.asarray(data[offsets], dtype=np.int64)
        tensor = torch.from_numpy(batch)
        x = tensor[:, :-1]
        y = tensor[:, 1:]
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
            y = y.to(device)
        return x, y

    def sequential_batches(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        device: torch.device,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, int]]:
        data = self.arrays[split]
        usable = ((len(data) - 1) // block_size) * block_size
        if usable <= 0:
            return
        starts = np.arange(0, usable, block_size, dtype=np.int64)
        for offset in range(0, len(starts), batch_size):
            group = starts[offset : offset + batch_size]
            indices = group[:, None] + np.arange(block_size + 1, dtype=np.int64)[None, :]
            batch = np.asarray(data[indices], dtype=np.int64)
            tensor = torch.from_numpy(batch)
            x = tensor[:, :-1]
            y = tensor[:, 1:]
            if device.type == "cuda":
                x = x.pin_memory().to(device, non_blocking=True)
                y = y.pin_memory().to(device, non_blocking=True)
            else:
                x = x.to(device)
                y = y.to(device)
            yield x, y, int(y.numel())

    def decode(self, ids: torch.Tensor | list[int]) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        return self.tokenizer.decode([int(value) for value in ids])
