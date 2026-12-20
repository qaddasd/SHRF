"""High-throughput binary uint16/uint32 mmap streaming dataset for SHRF training.

Provides:
- ``BinaryMmapShardWriter``: packs variable-length tokenized documents into
  little-endian ``uint16``/``uint32`` ``.bin`` token shards with ``uint64``
  ``.idx`` document-boundary offsets and an atomic ``manifest.json``.
- ``BinaryMmapCorpus``: zero-copy ``np.memmap`` reader yielding packed
  fixed-length ``(input_ids, labels, reset_mask)`` tensors with O(1) seekable
  deterministic per-rank sharding and resume, O(log D) document-boundary
  ``reset_mask`` / cross-document label masking, and ``weights_only=True``-safe
  checkpoints.
- ``BinaryMmapIterableDataset`` / ``make_binary_dataloader``: picklable
  ``torch.utils.data.DataLoader`` integration supporting ``num_workers`` and
  ``pin_memory=True``.
"""
from __future__ import annotations

import json
import os
import random
import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

MANIFEST_FORMAT = "shrf-binary-mmap-1"
_UINT16_MAX = 65535
_UINT32_MAX = 4294967295
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _mix64(x: int) -> int:
    """SplitMix64 finalizer: fast, deterministic 64-bit avalanche mixer."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _derive_seed(seed: int, epoch: int, salt: int) -> int:
    h = _mix64(seed & _MASK64)
    h = _mix64(h ^ (epoch & _MASK64))
    return _mix64(h ^ (salt & _MASK64))


def _feistel_perm(idx: int, n: int, key: int) -> int:
    """O(1) bijective cycle-walking balanced Feistel permutation on ``[0, n)``."""
    if n <= 1:
        return 0
    if idx < 0 or idx >= n:
        raise IndexError(f"Permutation index {idx} out of range for size {n}")
    bits = (n - 1).bit_length()
    if bits < 2:
        bits = 2
    elif bits & 1:
        bits += 1
    half = bits >> 1
    half_mask = (1 << half) - 1
    x = idx
    k0 = _mix64(key ^ 0xA0761D6478BD642F)
    k1 = _mix64(key ^ 0xE7037ED1A0B428DB)
    k2 = _mix64(key ^ 0x8EBC6AF09C88C6E3)
    k3 = _mix64(key ^ 0x589965CC75374CC3)
    while True:
        left = x >> half
        right = x & half_mask
        left, right = right, left ^ (_mix64(right ^ k0) & half_mask)
        left, right = right, left ^ (_mix64(right ^ k1) & half_mask)
        left, right = right, left ^ (_mix64(right ^ k2) & half_mask)
        left, right = right, left ^ (_mix64(right ^ k3) & half_mask)
        x = (left << half) | right
        if x < n:
            return x


def _resolve_dtype(dtype: str | np.dtype | type | None, vocab_size: int | None) -> tuple[str, np.dtype, int]:
    if dtype is None:
        if vocab_size is not None and vocab_size <= _UINT16_MAX + 1:
            return "uint16", np.dtype("<u2"), _UINT16_MAX
        return "uint32", np.dtype("<u4"), _UINT32_MAX
    np_dt = np.dtype(dtype)
    if np_dt == np.dtype(np.uint16):
        if vocab_size is not None and vocab_size > _UINT16_MAX + 1:
            raise ValueError(f"vocab_size={vocab_size} exceeds uint16 capacity (65536); use dtype='uint32'")
        return "uint16", np.dtype("<u2"), _UINT16_MAX
    if np_dt == np.dtype(np.uint32):
        return "uint32", np.dtype("<u4"), _UINT32_MAX
    raise ValueError(f"Unsupported binary shard dtype {dtype!r}; expected 'uint16' or 'uint32'")


def _close_memmap(mm: np.memmap | None) -> None:
    if mm is None:
        return
    underlying = getattr(mm, "_mmap", None)
    if underlying is not None:
        try:
            underlying.close()
        except Exception:
            pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class ShardInfo:
    """Metadata describing a single ``.bin`` + ``.idx`` binary mmap shard."""

    bin_path: Path
    idx_path: Path
    tokens: int
    documents: int
    windows: int


class BinaryMmapShardWriter:
    """Stream tokenized documents into fixed-dtype ``.bin`` + ``.idx`` mmap shards.

    Each shard consists of:
    - ``{prefix}_{idx:05d}.bin``: packed little-endian ``uint16`` or ``uint32`` token IDs.
    - ``{prefix}_{idx:05d}.idx``: little-endian ``uint64`` cumulative document offsets
      of length ``num_documents + 1``, starting at ``0`` and ending at ``num_tokens``.

    Calling :meth:`finalize` (or exiting a ``with`` block) atomically writes
    ``manifest.json`` describing all shards and optional corpus metadata.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        dtype: str | np.dtype | type | None = None,
        vocab_size: int | None = None,
        shard_max_tokens: int = 100_000_000,
        prefix: str = "shard",
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        append_eos: bool = True,
        metadata: dict[str, Any] | None = None,
        words: list[str] | None = None,
        validation: dict[str, Any] | None = None,
    ) -> None:
        if vocab_size is not None and (type(vocab_size) is not int or vocab_size < 1):
            raise ValueError("vocab_size must be a positive integer")
        if type(shard_max_tokens) is not int or shard_max_tokens < 1:
            raise ValueError("shard_max_tokens must be a positive integer")
        if not prefix:
            raise ValueError("prefix must be non-empty")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dtype_name, self._np_dtype, self._dtype_max = _resolve_dtype(dtype, vocab_size)
        self.vocab_size = vocab_size
        self.shard_max_tokens = shard_max_tokens
        self.prefix = prefix
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.append_eos = bool(append_eos)
        self.metadata = dict(metadata) if metadata is not None else {}
        self.words = list(words) if words is not None else []
        self.validation = dict(validation) if validation is not None else {}

        if eos_token_id is not None:
            self._validate_token_id(eos_token_id, "eos_token_id")
        if pad_token_id is not None:
            self._validate_token_id(pad_token_id, "pad_token_id")

        self._shard_idx = 0
        self._bin_fh = None
        self._idx_fh = None
        self._current_bin_name = ""
        self._current_idx_name = ""
        self._current_bin_tmp: Path | None = None
        self._current_idx_tmp: Path | None = None
        self._shard_tokens = 0
        self._shard_docs = 0
        self._shards: list[dict[str, Any]] = []
        self._total_tokens = 0
        self._total_documents = 0
        self._max_seen_token = -1
        self._finalized = False

    def _validate_token_id(self, tok_id: int, label: str) -> None:
        if tok_id < 0 or tok_id > self._dtype_max:
            raise ValueError(f"{label}={tok_id} out of range for {self.dtype_name}")
        if self.vocab_size is not None and tok_id >= self.vocab_size:
            raise ValueError(f"{label}={tok_id} >= vocab_size={self.vocab_size}")

    def _open_new_shard(self) -> None:
        if self._bin_fh is not None:
            return
        self._current_bin_name = f"{self.prefix}_{self._shard_idx:05d}.bin"
        self._current_idx_name = f"{self.prefix}_{self._shard_idx:05d}.idx"
        suffix = f".{os.getpid()}.{uuid4().hex}.tmp"
        self._current_bin_tmp = self.output_dir / f".{self._current_bin_name}{suffix}"
        self._current_idx_tmp = self.output_dir / f".{self._current_idx_name}{suffix}"
        self._bin_fh = self._current_bin_tmp.open("wb")
        try:
            self._idx_fh = self._current_idx_tmp.open("wb")
            self._idx_fh.write(struct.pack("<Q", 0))
        except BaseException:
            self.close()
            raise
        self._shard_tokens = 0
        self._shard_docs = 0

    def _flush_current_shard(self) -> None:
        if self._bin_fh is None:
            return
        bin_tmp = self._current_bin_tmp
        idx_tmp = self._current_idx_tmp
        self._bin_fh.flush()
        self._bin_fh.close()
        self._bin_fh = None
        if self._idx_fh is not None:
            self._idx_fh.flush()
            self._idx_fh.close()
            self._idx_fh = None
        self._current_bin_tmp = None
        self._current_idx_tmp = None
        if self._shard_tokens == 0:
            if bin_tmp is not None:
                bin_tmp.unlink(missing_ok=True)
            if idx_tmp is not None:
                idx_tmp.unlink(missing_ok=True)
            return
        assert bin_tmp is not None and idx_tmp is not None
        os.replace(bin_tmp, self.output_dir / self._current_bin_name)
        os.replace(idx_tmp, self.output_dir / self._current_idx_name)
        self._shards.append({
            "bin": self._current_bin_name,
            "idx": self._current_idx_name,
            "tokens": self._shard_tokens,
            "documents": self._shard_docs,
        })
        self._shard_idx += 1
        self._shard_tokens = 0
        self._shard_docs = 0

    def add_document(self, tokens: Sequence[int] | np.ndarray | torch.Tensor) -> int:
        """Append one tokenized document; returns number of tokens written."""
        if self._finalized:
            raise RuntimeError("Cannot add documents after finalize()")
        if isinstance(tokens, torch.Tensor):
            arr = tokens.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        elif isinstance(tokens, np.ndarray):
            arr = tokens.reshape(-1).astype(np.int64, copy=False)
        else:
            arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            return 0
        if self.eos_token_id is not None and self.append_eos and int(arr[-1]) != self.eos_token_id:
            arr = np.concatenate((arr, np.asarray([self.eos_token_id], dtype=np.int64)))

        lo = int(arr.min())
        hi = int(arr.max())
        if lo < 0 or hi > self._dtype_max:
            raise ValueError(f"Token IDs [{lo}, {hi}] out of range for {self.dtype_name}")
        if self.vocab_size is not None and hi >= self.vocab_size:
            raise ValueError(f"Token ID {hi} >= vocab_size={self.vocab_size}")
        if hi > self._max_seen_token:
            self._max_seen_token = hi

        if self._shard_tokens > 0 and self._shard_tokens + int(arr.size) > self.shard_max_tokens:
            self._flush_current_shard()
        self._open_new_shard()
        self._bin_fh.write(arr.astype(self._np_dtype, copy=False).tobytes())
        n = int(arr.size)
        self._shard_tokens += n
        self._shard_docs += 1
        self._idx_fh.write(struct.pack("<Q", self._shard_tokens))
        self._total_tokens += n
        self._total_documents += 1
        if self._shard_tokens >= self.shard_max_tokens:
            self._flush_current_shard()
        return n

    def add_documents(self, documents: Iterable[Sequence[int] | np.ndarray | torch.Tensor]) -> int:
        """Append an iterable of tokenized documents; returns total tokens written."""
        written = 0
        for doc in documents:
            written += self.add_document(doc)
        return written

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def total_documents(self) -> int:
        return self._total_documents

    def finalize(self) -> Path:
        """Flush any open shard and atomically write ``manifest.json``."""
        manifest_path = self.output_dir / "manifest.json"
        if self._finalized:
            return manifest_path
        self._flush_current_shard()
        inferred_vocab = (
            self.vocab_size
            if self.vocab_size is not None
            else (self._max_seen_token + 1 if self._max_seen_token >= 0 else 0)
        )
        meta = dict(self.metadata)
        if inferred_vocab > 0:
            meta.setdefault("vocab_size", inferred_vocab)
        payload = {
            "format": MANIFEST_FORMAT,
            "dtype": self.dtype_name,
            "vocab_size": inferred_vocab,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "total_tokens": self._total_tokens,
            "total_documents": self._total_documents,
            "shards": self._shards,
            "metadata": meta,
            "words": self.words,
            "validation": self.validation,
        }
        _atomic_write_json(manifest_path, payload)
        self._finalized = True
        return manifest_path

    def close(self) -> None:
        if self._bin_fh is not None:
            self._bin_fh.close()
            self._bin_fh = None
        if self._idx_fh is not None:
            self._idx_fh.close()
            self._idx_fh = None
        if self._current_bin_tmp is not None:
            self._current_bin_tmp.unlink(missing_ok=True)
            self._current_bin_tmp = None
        if self._current_idx_tmp is not None:
            self._current_idx_tmp.unlink(missing_ok=True)
            self._current_idx_tmp = None

    def __enter__(self) -> BinaryMmapShardWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finalize()
        else:
            self.close()


class BinaryMmapCorpus:
    """Zero-copy memory-mapped packed token corpus with O(1) deterministic per-rank resume.

    Yields fixed-length packed ``(input_ids, labels, reset_mask)`` tensors:
    - ``input_ids``: ``int64`` tensor of shape ``[seq_len]`` (or ``[B, seq_len]`` from :meth:`next_batch`)
    - ``labels``: ``int64`` next-token targets aligned to ``input_ids[t] -> labels[t]``;
      positions crossing a document boundary (or shard end) are masked to ``ignore_index``
      when ``mask_cross_doc_labels=True``
    - ``reset_mask``: ``bool`` tensor where ``True`` marks the exact start token of a
      document according to the ``.idx`` document offsets
    """

    def __init__(
        self,
        path: str | Path,
        *,
        seq_len: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        shuffle: bool = True,
        ignore_index: int = -100,
        mask_cross_doc_labels: bool = True,
        pre_shifted: bool = True,
    ) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if rank < 0 or rank >= world_size:
            raise ValueError(f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank}")

        raw_path = Path(path)
        if raw_path.is_dir():
            manifest_path = raw_path / "manifest.json"
            base_dir = raw_path
        else:
            manifest_path = raw_path
            base_dir = raw_path.parent
        if not manifest_path.is_file():
            raise FileNotFoundError(f"BinaryMmapCorpus requires manifest file at {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"Unsupported binary shard manifest format: {manifest.get('format')!r}")

        self.path = base_dir
        self.manifest_path = manifest_path
        self.dtype_name, self._np_dtype, _ = _resolve_dtype(manifest["dtype"], None)
        self.vocab_size = int(manifest.get("vocab_size") or manifest.get("metadata", {}).get("vocab_size", 0))
        self.eos_token_id = manifest.get("eos_token_id")
        self.pad_token_id = manifest.get("pad_token_id")

        meta = dict(manifest.get("metadata") or {})
        words = list(manifest.get("words") or [])
        validation = dict(manifest.get("validation") or {})
        meta_sidecar = base_dir / "metadata.json"
        if meta_sidecar.is_file() and (not words or not validation or "context" not in meta):
            sidecar = json.loads(meta_sidecar.read_text(encoding="utf-8"))
            for k, v in (sidecar.get("metadata") or {}).items():
                meta.setdefault(k, v)
            if not words and sidecar.get("words"):
                words = list(sidecar["words"])
            if not validation and sidecar.get("validation"):
                validation = dict(sidecar["validation"])

        resolved_seq_len = seq_len if seq_len is not None else meta.get("context")
        if resolved_seq_len is None or type(resolved_seq_len) is not int or resolved_seq_len < 1:
            raise ValueError("seq_len must be a positive integer (or specified in manifest metadata['context'])")

        self.seq_len = resolved_seq_len
        meta["context"] = self.seq_len
        if self.vocab_size > 0:
            meta.setdefault("vocab_size", self.vocab_size)
        self.metadata = meta
        self.words = words
        self.validation = validation

        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.ignore_index = int(ignore_index)
        self.mask_cross_doc_labels = bool(mask_cross_doc_labels)
        self.pre_shifted = bool(pre_shifted)

        shards: list[ShardInfo] = []
        total_tokens = 0
        total_docs = 0
        for entry in manifest.get("shards", ()):
            bin_p = base_dir / entry["bin"]
            idx_p = base_dir / entry["idx"]
            if not bin_p.is_file() or not idx_p.is_file():
                raise FileNotFoundError(f"Missing shard files: {bin_p} / {idx_p}")
            n_tok = int(entry["tokens"])
            n_doc = int(entry["documents"])
            n_win = n_tok // self.seq_len
            total_tokens += n_tok
            total_docs += n_doc
            if n_win > 0:
                shards.append(ShardInfo(bin_p, idx_p, n_tok, n_doc, n_win))

        if not shards:
            raise ValueError(f"No shards in {base_dir} have at least seq_len={self.seq_len} tokens")
        self.shards: tuple[ShardInfo, ...] = tuple(shards)
        self.total_tokens = total_tokens
        self.total_documents = total_docs
        self.total_windows = sum(s.windows for s in self.shards)
        self._windows_per_rank = self.total_windows // self.world_size
        if self._windows_per_rank < 1:
            raise ValueError(
                f"Rank {self.rank}/{self.world_size} received 0 packed windows of length {self.seq_len} "
                f"(total_windows={self.total_windows}); add more tokens or reduce seq_len/world_size"
            )

        self._active_shard_id: int | None = None
        self._tokens_mm: np.memmap | None = None
        self._offsets_mm: np.memmap | None = None

        self._epoch = 0
        self._epoch_shards: list[int] = []
        self._epoch_shard_starts: list[int] = []
        self._epoch_shard_windows: list[int] = []
        self._epoch_prefix_windows: list[int] = [0]
        self._shard_cursor = 0
        self._window_cursor = 0
        self._windows_consumed = 0
        self._prepare_epoch(0)

    def _prepare_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        order = list(range(len(self.shards)))
        if self.shuffle:
            random.Random(_derive_seed(self.seed, epoch, 0)).shuffle(order)

        # Partition total_windows into world_size strictly disjoint, equal-sized contiguous
        # global slices so every rank has identical windows_per_epoch and stays epoch-locked.
        rank_start = self.rank * self._windows_per_rank
        rank_end = rank_start + self._windows_per_rank

        epoch_shards: list[int] = []
        shard_starts: list[int] = []
        shard_wins: list[int] = []
        prefix: list[int] = [0]
        g_pos = 0
        for sid in order:
            w_cnt = self.shards[sid].windows
            g_next = g_pos + w_cnt
            ov_start = max(g_pos, rank_start)
            ov_end = min(g_next, rank_end)
            if ov_end > ov_start:
                local_start = ov_start - g_pos
                local_cnt = ov_end - ov_start
                epoch_shards.append(sid)
                shard_starts.append(local_start)
                shard_wins.append(local_cnt)
                prefix.append(prefix[-1] + local_cnt)
            g_pos = g_next
            if g_pos >= rank_end:
                break

        if not epoch_shards:
            raise ValueError(
                f"Rank {self.rank}/{self.world_size} received 0 packed windows of length {self.seq_len}; "
                "add more tokens or reduce seq_len/world_size"
            )
        self._epoch = epoch
        self._epoch_shards = epoch_shards
        self._epoch_shard_starts = shard_starts
        self._epoch_shard_windows = shard_wins
        self._epoch_prefix_windows = prefix
        self._shard_cursor = 0
        self._window_cursor = 0

    @property
    def windows_per_epoch(self) -> int:
        return self._epoch_prefix_windows[-1]

    def __len__(self) -> int:
        return self.windows_per_epoch

    def close(self) -> None:
        _close_memmap(self._tokens_mm)
        _close_memmap(self._offsets_mm)
        self._tokens_mm = None
        self._offsets_mm = None
        self._active_shard_id = None

    def __enter__(self) -> BinaryMmapCorpus:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_shard_open(self, shard_id: int) -> tuple[np.memmap, np.memmap]:
        if self._active_shard_id == shard_id and self._tokens_mm is not None and self._offsets_mm is not None:
            return self._tokens_mm, self._offsets_mm
        self.close()
        info = self.shards[shard_id]
        expected_bin_bytes = info.tokens * self._np_dtype.itemsize
        actual_bin_bytes = info.bin_path.stat().st_size
        if actual_bin_bytes < expected_bin_bytes:
            raise ValueError(
                f"Truncated binary shard {info.bin_path}: size {actual_bin_bytes} bytes "
                f"< expected {expected_bin_bytes} bytes for {info.tokens} {self.dtype_name} tokens"
            )
        expected_idx_bytes = (info.documents + 1) * 8
        actual_idx_bytes = info.idx_path.stat().st_size
        if actual_idx_bytes < expected_idx_bytes:
            raise ValueError(
                f"Truncated index file {info.idx_path}: size {actual_idx_bytes} bytes "
                f"< expected {expected_idx_bytes} bytes for {info.documents} documents"
            )
        tokens_mm = np.memmap(info.bin_path, dtype=self._np_dtype, mode="r", shape=(info.tokens,))
        offsets_mm = np.memmap(info.idx_path, dtype=np.dtype("<u8"), mode="r", shape=(info.documents + 1,))
        self._tokens_mm = tokens_mm
        self._offsets_mm = offsets_mm
        self._active_shard_id = shard_id
        return tokens_mm, offsets_mm

    def _read_window_arrays(
        self,
        epoch: int,
        shard_id: int,
        slot: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        info = self.shards[shard_id]
        if self.shuffle:
            phys_w = _feistel_perm(slot, info.windows, _derive_seed(self.seed, epoch, shard_id + 1))
        else:
            phys_w = slot

        tokens_mm, offsets_mm = self._ensure_shard_open(shard_id)
        seq_len = self.seq_len
        start = phys_w * seq_len
        end = start + seq_len

        inp = np.asarray(tokens_mm[start:end], dtype=np.int64)
        reset = np.zeros(seq_len, dtype=np.bool_)
        lo = int(np.searchsorted(offsets_mm, start, side="left"))
        hi = int(np.searchsorted(offsets_mm, end, side="right"))
        bounds = np.asarray(offsets_mm[lo:hi], dtype=np.int64) if hi > lo else None
        if bounds is not None:
            r_pos = bounds[bounds < end] - start
            if r_pos.size:
                reset[r_pos] = True

        if self.pre_shifted:
            if end < info.tokens:
                lbl = np.asarray(tokens_mm[start + 1 : end + 1], dtype=np.int64)
            else:
                lbl = np.empty(seq_len, dtype=np.int64)
                if seq_len > 1:
                    lbl[:-1] = tokens_mm[start + 1 : end]
                lbl[-1] = self.ignore_index
            if self.mask_cross_doc_labels and bounds is not None:
                l_pos = bounds[bounds > start] - start - 1
                if l_pos.size:
                    lbl[l_pos] = self.ignore_index
        else:
            lbl = inp.copy()
            if self.mask_cross_doc_labels:
                lbl[reset] = self.ignore_index
        return inp, lbl, reset

    def _advance_cursor(self) -> None:
        self._window_cursor += 1
        self._windows_consumed += 1
        if self._window_cursor >= self._epoch_shard_windows[self._shard_cursor]:
            self._window_cursor = 0
            self._shard_cursor += 1
            if self._shard_cursor >= len(self._epoch_shards):
                self._prepare_epoch(self._epoch + 1)

    def get_window_at(
        self,
        epoch: int,
        shard_cursor: int,
        window_cursor: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) random-access read of a specific ``(epoch, shard_cursor, window_cursor)``."""
        if epoch != self._epoch:
            saved_state = self.state_dict()
            try:
                self._prepare_epoch(epoch)
                sid = self._epoch_shards[shard_cursor]
                slot = self._epoch_shard_starts[shard_cursor] + window_cursor
                inp, lbl, rst = self._read_window_arrays(epoch, sid, slot)
                return torch.from_numpy(inp.copy()), torch.from_numpy(lbl.copy()), torch.from_numpy(rst.copy())
            finally:
                self.load_state_dict(saved_state)
        sid = self._epoch_shards[shard_cursor]
        slot = self._epoch_shard_starts[shard_cursor] + window_cursor
        inp, lbl, rst = self._read_window_arrays(epoch, sid, slot)
        return torch.from_numpy(inp.copy()), torch.from_numpy(lbl.copy()), torch.from_numpy(rst.copy())

    def seek(self, epoch: int, shard_cursor: int = 0, window_cursor: int = 0) -> None:
        """O(1) seek directly to ``(epoch, shard_cursor, window_cursor)``."""
        if epoch < 0 or shard_cursor < 0 or window_cursor < 0:
            raise ValueError("Seek coordinates must be non-negative")
        self._prepare_epoch(epoch)
        if shard_cursor >= len(self._epoch_shards):
            self._prepare_epoch(epoch + 1)
            self._windows_consumed = self._epoch * self.windows_per_epoch
            return
        if window_cursor >= self._epoch_shard_windows[shard_cursor]:
            shard_cursor += 1
            window_cursor = 0
            if shard_cursor >= len(self._epoch_shards):
                self._prepare_epoch(epoch + 1)
                self._windows_consumed = self._epoch * self.windows_per_epoch
                return
        self._shard_cursor = shard_cursor
        self._window_cursor = window_cursor
        self._windows_consumed = (
            self._epoch * self.windows_per_epoch
            + self._epoch_prefix_windows[self._shard_cursor]
            + self._window_cursor
        )

    def _seek_in_current_epoch(self, in_epoch_offset: int) -> None:
        if in_epoch_offset < 0 or in_epoch_offset >= self.windows_per_epoch:
            raise IndexError(f"in_epoch_offset {in_epoch_offset} out of range [0, {self.windows_per_epoch})")
        lo, hi = 0, len(self._epoch_shards) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._epoch_prefix_windows[mid] <= in_epoch_offset:
                lo = mid
            else:
                hi = mid - 1
        self._shard_cursor = lo
        self._window_cursor = in_epoch_offset - self._epoch_prefix_windows[lo]

    def seek_global_window(self, window_index: int) -> None:
        """Seek to an absolute per-rank window index across epochs."""
        if window_index < 0:
            raise ValueError("window_index must be non-negative")
        per_epoch = self.windows_per_epoch
        epoch, rem = divmod(window_index, per_epoch)
        self._prepare_epoch(epoch)
        self._seek_in_current_epoch(rem)
        self._windows_consumed = window_index

    def next_window(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the next packed ``(input_ids, labels, reset_mask)`` window."""
        sid = self._epoch_shards[self._shard_cursor]
        slot = self._epoch_shard_starts[self._shard_cursor] + self._window_cursor
        inp, lbl, rst = self._read_window_arrays(self._epoch, sid, slot)
        self._advance_cursor()
        return torch.from_numpy(inp.copy()), torch.from_numpy(lbl.copy()), torch.from_numpy(rst.copy())

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a contiguous packed batch ``(input_ids, labels, reset_mask)`` of shape ``[B, seq_len]``."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        ids_np = np.empty((batch_size, self.seq_len), dtype=np.int64)
        lbl_np = np.empty((batch_size, self.seq_len), dtype=np.int64)
        rst_np = np.empty((batch_size, self.seq_len), dtype=np.bool_)
        for i in range(batch_size):
            sid = self._epoch_shards[self._shard_cursor]
            slot = self._epoch_shard_starts[self._shard_cursor] + self._window_cursor
            inp, lbl, rst = self._read_window_arrays(self._epoch, sid, slot)
            ids_np[i] = inp
            lbl_np[i] = lbl
            rst_np[i] = rst
            self._advance_cursor()
        return torch.from_numpy(ids_np), torch.from_numpy(lbl_np), torch.from_numpy(rst_np)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        while True:
            yield self.next_window()

    def state_dict(self) -> dict[str, Any]:
        """Return a compact, ``weights_only=True``-safe checkpoint state."""
        in_epoch_offset = self._epoch_prefix_windows[self._shard_cursor] + self._window_cursor
        return {
            "version": 1,
            "epoch": self._epoch,
            "shard_cursor": self._shard_cursor,
            "window_cursor": self._window_cursor,
            "windows_consumed": self._windows_consumed,
            "epoch_offset": in_epoch_offset,
            "epoch_windows": self.windows_per_epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "seq_len": self.seq_len,
            "seed": self.seed,
            "shuffle": self.shuffle,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore cursor state in O(1); gracefully adapts if ``world_size``/``seq_len`` changed."""
        epoch = int(state.get("epoch", 0))
        saved_ws = int(state.get("world_size", self.world_size))
        saved_rank = int(state.get("rank", self.rank))
        saved_seq_len = int(state.get("seq_len", self.seq_len))
        if saved_ws == self.world_size and saved_rank == self.rank and saved_seq_len == self.seq_len:
            self.seek(epoch, int(state.get("shard_cursor", 0)), int(state.get("window_cursor", 0)))
            self._windows_consumed = int(state.get("windows_consumed", self._windows_consumed))
            return

        # Topology or seq_len changed: map epoch progress proportionally into this rank's
        # disjoint partition so all new ranks remain strictly non-overlapping.
        saved_epoch_windows = max(1, int(state.get("epoch_windows", 1)))
        saved_epoch_offset = max(0, int(state.get("epoch_offset", 0)))
        frac = min(1.0, saved_epoch_offset / saved_epoch_windows)
        self._prepare_epoch(epoch)
        target_in_epoch = min(self.windows_per_epoch - 1, int(frac * self.windows_per_epoch))
        self._seek_in_current_epoch(target_in_epoch)
        self._windows_consumed = epoch * self.windows_per_epoch + target_in_epoch

    def to_dataloader(
        self,
        batch_size: int,
        *,
        num_workers: int = 0,
        pin_memory: bool = False,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        drop_last: bool = True,
        max_batches: int | None = None,
    ) -> DataLoader:
        """Wrap this corpus in a ``torch.utils.data.DataLoader``."""
        return make_binary_dataloader(
            self.manifest_path,
            seq_len=self.seq_len,
            batch_size=batch_size,
            rank=self.rank,
            world_size=self.world_size,
            seed=self.seed,
            shuffle=self.shuffle,
            ignore_index=self.ignore_index,
            mask_cross_doc_labels=self.mask_cross_doc_labels,
            pre_shifted=self.pre_shifted,
            start_state=self.state_dict(),
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            drop_last=drop_last,
            max_batches=max_batches,
        )


class BinaryMmapIterableDataset(IterableDataset):
    """Picklable ``IterableDataset`` backing ``DataLoader(..., num_workers>0, pin_memory=True)``.

    Uses ``num_workers``-independent strided batch scheduling over the rank's exact
    ``BinaryMmapCorpus(rank, world_size)`` stream so ``num_workers=0, 1, 2, 4...`` produce
    identical batch order and support exact deterministic ``state_dict()`` / ``load_state_dict()``
    resume across worker-count changes.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        seq_len: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        shuffle: bool = True,
        ignore_index: int = -100,
        mask_cross_doc_labels: bool = True,
        pre_shifted: bool = True,
        start_state: dict[str, Any] | None = None,
        max_windows: int | None = None,
        batch_size_hint: int = 1,
        infinite: bool = False,
    ) -> None:
        super().__init__()
        self.path = str(path)
        self.seq_len = seq_len
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.ignore_index = int(ignore_index)
        self.mask_cross_doc_labels = bool(mask_cross_doc_labels)
        self.pre_shifted = bool(pre_shifted)
        self.start_state = dict(start_state) if start_state is not None else None
        self.max_windows = max_windows
        self.batch_size_hint = max(1, int(batch_size_hint))
        self.infinite = bool(infinite)
        self._windows_consumed = 0
        self._last_state: dict[str, Any] | None = None
        if self.start_state is not None:
            self.load_state_dict(self.start_state)

    def advance(self, n_windows: int) -> None:
        """Advance main-process resume cursor (useful when consuming batches from ``num_workers > 0``)."""
        if n_windows < 0:
            raise ValueError(f"n_windows must be non-negative, got {n_windows}")
        self._windows_consumed += int(n_windows)
        self._last_state = None

    def state_dict(self) -> dict[str, Any]:
        """Return a deterministic, ``num_workers``-independent checkpoint state."""
        if self._last_state is not None and int(self._last_state.get("windows_consumed", -1)) == self._windows_consumed:
            return dict(self._last_state)
        corpus = BinaryMmapCorpus(
            self.path,
            seq_len=self.seq_len,
            rank=self.rank,
            world_size=self.world_size,
            seed=self.seed,
            shuffle=self.shuffle,
            ignore_index=self.ignore_index,
            mask_cross_doc_labels=self.mask_cross_doc_labels,
            pre_shifted=self.pre_shifted,
        )
        try:
            corpus.seek_global_window(self._windows_consumed)
            st = corpus.state_dict()
            self._last_state = dict(st)
            return st
        finally:
            corpus.close()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact resume cursor regardless of ``num_workers``."""
        self.start_state = dict(state)
        corpus = BinaryMmapCorpus(
            self.path,
            seq_len=self.seq_len,
            rank=self.rank,
            world_size=self.world_size,
            seed=self.seed,
            shuffle=self.shuffle,
            ignore_index=self.ignore_index,
            mask_cross_doc_labels=self.mask_cross_doc_labels,
            pre_shifted=self.pre_shifted,
        )
        try:
            corpus.load_state_dict(state)
            self._windows_consumed = int(corpus._windows_consumed)
            self._last_state = corpus.state_dict()
        finally:
            corpus.close()

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        worker = get_worker_info()
        corpus = BinaryMmapCorpus(
            self.path,
            seq_len=self.seq_len,
            rank=self.rank,
            world_size=self.world_size,
            seed=self.seed,
            shuffle=self.shuffle,
            ignore_index=self.ignore_index,
            mask_cross_doc_labels=self.mask_cross_doc_labels,
            pre_shifted=self.pre_shifted,
        )
        try:
            base_offset = self._windows_consumed
            if self.max_windows is not None:
                eff_limit: int | None = int(self.max_windows)
            elif self.infinite:
                eff_limit = None
            else:
                per_epoch = corpus.windows_per_epoch
                epoch_end = ((base_offset // per_epoch) + 1) * per_epoch
                eff_limit = max(0, epoch_end - base_offset)

            if worker is None:
                corpus.seek_global_window(base_offset)
                yielded = 0
                while eff_limit is None or yielded < eff_limit:
                    win = corpus.next_window()
                    yielded += 1
                    self._windows_consumed = base_offset + yielded
                    self._last_state = corpus.state_dict()
                    yield win
            else:
                bs = self.batch_size_hint
                n_workers = worker.num_workers
                wid = worker.id
                batch_idx = wid
                while True:
                    rel_start = batch_idx * bs
                    if eff_limit is not None and rel_start >= eff_limit:
                        break
                    count = bs if eff_limit is None else min(bs, eff_limit - rel_start)
                    corpus.seek_global_window(base_offset + rel_start)
                    for _ in range(count):
                        yield corpus.next_window()
                    batch_idx += n_workers
        finally:
            corpus.close()


def make_binary_dataloader(
    path: str | Path,
    *,
    seq_len: int | None = None,
    batch_size: int = 1,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
    shuffle: bool = True,
    ignore_index: int = -100,
    mask_cross_doc_labels: bool = True,
    pre_shifted: bool = True,
    start_state: dict[str, Any] | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int | None = None,
    persistent_workers: bool = False,
    drop_last: bool = True,
    max_batches: int | None = None,
) -> DataLoader:
    """Create a ``torch.utils.data.DataLoader`` over binary mmap shards."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    max_windows = None if max_batches is None else int(max_batches) * int(batch_size)
    dataset = BinaryMmapIterableDataset(
        path,
        seq_len=seq_len,
        rank=rank,
        world_size=world_size,
        seed=seed,
        shuffle=shuffle,
        ignore_index=ignore_index,
        mask_cross_doc_labels=mask_cross_doc_labels,
        pre_shifted=pre_shifted,
        start_state=start_state,
        max_windows=max_windows,
        batch_size_hint=batch_size,
    )
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = persistent_workers
    return DataLoader(dataset, **kwargs)


__all__ = [
    "MANIFEST_FORMAT",
    "BinaryMmapCorpus",
    "BinaryMmapIterableDataset",
    "BinaryMmapShardWriter",
    "ShardInfo",
    "make_binary_dataloader",
]
