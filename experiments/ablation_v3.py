"""Parameter-matched SOTA ablation suite: Pure GQA vs Omega-v2 vs Omega-v3 vs Hybrid-v3.

Evaluates 4 honest, non-toy benchmarks without single-token ``pos+1`` shortcuts:
  A. State-Tracking (Mod-2 Parity & Mod-4 Running Sum, 64 -> 128 length extrapolation)
  B. Multi-Token Needle-In-A-Haystack (3 needles, 3-tok key + 2-tok sep + 3-tok val, T=256 & T=512)
  C. Real-Code Packed LM (Python stdlib .py files: Val PPL, Val BPB, tok/s, VRAM, Router Entropy)
  D. Exact Multi-Token Copy / Phonebook Lookup (4 entries, 2-tok cue -> 6-tok string)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from shrf._stream import fast_mode  # noqa: E402
from shrf.delta import SHRFDeltaLayer, _topk_softmax  # noqa: E402
from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig  # noqa: E402
from shrf.integration import optimizer_param_groups  # noqa: E402

ARCHITECTURES: tuple[str, ...] = ("gqa", "omega_v2", "omega_v3", "hybrid_v3")
BENCHMARKS: tuple[str, ...] = ("state_tracking", "multi_niah", "code_lm", "phonebook_copy")

# --- Vocabulary layouts for synthetic tasks ---
# Benchmark A: State-Tracking (Mod-2 & Mod-4)
ST_PAD = 0
ST_TASK_MOD2 = 1
ST_TASK_MOD4 = 2
ST_OP_OFFSET = 3       # OP_0..OP_3 = 3..6
ST_STATE_OFFSET = 7    # STATE_0..STATE_3 = 7..10
ST_VOCAB_SIZE = 11

# Benchmark B: Multi-Token NIAH (3-tok key + 2-tok sep + 3-tok value)
NIAH_PAD = 0
NIAH_SEP0 = 1
NIAH_SEP1 = 2
NIAH_QUERY = 3
NIAH_KEY_OFFSET = 4
NIAH_KEY_VOCAB = 6     # 4..9 (6^3 = 216 3-token keys; natural partial overlaps)
NIAH_VAL_OFFSET = 10
NIAH_VAL_VOCAB = 16    # 10..25 (16^3 = 4096 3-token values)
NIAH_NOISE_OFFSET = 26
NIAH_NOISE_VOCAB = 32  # 26..57
NIAH_VOCAB_SIZE = 58

# Benchmark C: Byte-level packed stdlib code LM
CODE_BOS = 256
CODE_EOS = 257
CODE_PAD = 258
CODE_VOCAB_SIZE = 259

# Benchmark D: Phonebook Copy (2-tok cue -> 6-tok string)
COPY_PAD = 0
COPY_ENTRY_SEP = 1
COPY_COLON = 2
COPY_QUERY = 3
COPY_CUE_OFFSET = 4
COPY_CUE_VOCAB = 12    # 4..15 (12^2 = 144 2-token cues)
COPY_VAL_OFFSET = 16
COPY_VAL_VOCAB = 16    # 16..31 (16^6 = 16.7M 6-token strings)
COPY_VOCAB_SIZE = 32


# =============================================================================
# Architecture configs & exact FFN parameter matching
# =============================================================================

def omega_v2_delta_config(width: int) -> dict[str, Any]:
    """Explicit legacy SHRF-Omega v2 configuration (write_lag=1, beta_scale=1.0, J=16)."""
    r_k = 12 if width >= 32 else max(4, width - (width % 2))
    d_v = 16 if width >= 32 else max(4, width)
    return {
        "sem_heads": 2,
        "assoc_heads": 2,
        "assoc_slots": 16,
        "assoc_top_k": 2,
        "r_key": r_k,
        "d_value": d_v,
        "write_lag": 1,
        "beta_scale": 1.0,
        "prior_surprise": False,
        "use_rope": True,
        "surprise_gate": True,
        "use_short_conv": True,
        "use_output_norm": True,
        "use_output_gate": False,
        "assoc_decay": False,
        "decay_bias_range": (-2.0, 5.5),
        "load_balance_weight": 0.01,
        "route_tau": 0.1,
    }


def omega_v3_delta_config(width: int) -> dict[str, Any]:
    """Explicit upgraded SHRF-Omega v3 configuration (beta_scale=2.0, write_lag=0, prior_surprise)."""
    if width >= 256:
        r_k, d_v = 64, 64
    elif width >= 128:
        r_k, d_v = 32, 32
    elif width >= 64:
        r_k, d_v = 16, 16
    else:
        r_k = max(4, (width // 2) - ((width // 2) % 2))
        d_v = max(4, width // 2)
    return {
        "sem_heads": max(2, width // 128),
        "assoc_heads": 2,
        "assoc_slots": 4,
        "assoc_top_k": 2,
        "r_key": r_k,
        "d_value": d_v,
        "write_lag": 0,
        "beta_scale": 2.0,
        "prior_surprise": True,
        "use_rope": True,
        "surprise_gate": True,
        "use_short_conv": True,
        "use_output_norm": True,
        "use_output_gate": True,
        "assoc_decay": False,
        "decay_bias_range": (-2.0, 5.5),
        "load_balance_weight": 0.01,
        "route_tau": 0.1,
    }


def hybrid_layer_types(num_layers: int) -> list[str]:
    """Return 3:1 hybrid layout (3 Omega blocks per 1 GQA block; last layer GQA if < 4)."""
    if num_layers < 1:
        raise ValueError("num_layers must be positive")
    if num_layers == 1:
        return ["omega"]
    return [
        "gqa" if (i + 1) % 4 == 0 or (num_layers < 4 and i == num_layers - 1) else "omega"
        for i in range(num_layers)
    ]


def _attention_heads_for_width(width: int) -> tuple[int, int]:
    """Choose GQA (num_heads, num_kv_heads) dividing width with even head_dim for RoPE."""
    if width >= 64:
        n_heads = max(2, width // 32)
        while n_heads > 1 and (width % n_heads != 0 or (width // n_heads) % 2 != 0):
            n_heads -= 1
    else:
        n_heads = min(4, max(1, width // 8))
        while n_heads > 1 and (width % n_heads != 0 or (width // n_heads) % 2 != 0):
            n_heads -= 1
    n_kv = max(1, n_heads // 2) if n_heads >= 2 else 1
    return n_heads, n_kv


def build_model_config(
    arch: str,
    *,
    vocab_size: int,
    width: int,
    layers: int,
    intermediate_size: int,
    max_position_embeddings: int = 1024,
    chunk_size: int = 256,
) -> SHRFUniversalConfig:
    """Build an explicit SHRFUniversalConfig for one of the 4 ablation architectures."""
    n_heads, n_kv = _attention_heads_for_width(width)
    local_rank = min(32, max(8, width // 4))
    common = {
        "vocab_size": vocab_size,
        "hidden_size": width,
        "num_hidden_layers": layers,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_position_embeddings,
        "chunk_size": min(chunk_size, max_position_embeddings),
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "local_lags": 3,
        "local_rank": local_rank,
        "tie_word_embeddings": True,
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": 0,
    }
    if arch == "gqa":
        return SHRFUniversalConfig(layer_types="gqa", delta_config={}, **common)
    if arch == "omega_v2":
        return SHRFUniversalConfig(
            layer_types="omega",
            delta_config=omega_v2_delta_config(width),
            **common,
        )
    if arch == "omega_v3":
        return SHRFUniversalConfig(
            layer_types="omega",
            delta_config=omega_v3_delta_config(width),
            **common,
        )
    if arch == "hybrid_v3":
        return SHRFUniversalConfig(
            layer_types=hybrid_layer_types(layers),
            delta_config=omega_v3_delta_config(width),
            **common,
        )
    raise ValueError(f"Unknown architecture {arch!r}; expected one of {ARCHITECTURES}")


def match_intermediate_sizes(
    archs: Sequence[str],
    *,
    vocab_size: int,
    width: int,
    layers: int,
    base_intermediate: int | None = None,
    max_position_embeddings: int = 1024,
) -> tuple[dict[str, int], dict[str, int]]:
    """Compute FFN widths so all architectures have tightly matched total parameter counts."""
    base = (2 * width) if base_intermediate is None else int(base_intermediate)
    increment = 3 * width * layers  # SwiGLU w1, w3, w2 per hidden unit across all layers
    raw_counts: dict[str, int] = {}
    with torch.random.fork_rng(devices=[]):
        for arch in archs:
            cfg = build_model_config(
                arch,
                vocab_size=vocab_size,
                width=width,
                layers=layers,
                intermediate_size=base,
                max_position_embeddings=max_position_embeddings,
            )
            model = SHRFForCausalLM(cfg)
            raw_counts[arch] = sum(p.numel() for p in model.parameters())

    target = max(raw_counts.values())
    ffn_widths: dict[str, int] = {}
    matched_counts: dict[str, int] = {}
    with torch.random.fork_rng(devices=[]):
        for arch in archs:
            ffn = max(16, base + round((target - raw_counts[arch]) / increment))
            ffn_widths[arch] = ffn
            cfg = build_model_config(
                arch,
                vocab_size=vocab_size,
                width=width,
                layers=layers,
                intermediate_size=ffn,
                max_position_embeddings=max_position_embeddings,
            )
            model = SHRFForCausalLM(cfg)
            matched_counts[arch] = sum(p.numel() for p in model.parameters())
    return ffn_widths, matched_counts


# =============================================================================
# Benchmark A: State-Tracking (Mod-2 Parity & Mod-4 Running Sum, 64 -> 128)
# =============================================================================

def _sequence_split_hash(ops: Tensor) -> Tensor:
    """Deterministic polynomial hash over op sequences for disjoint train/eval partitioning."""
    length = ops.shape[1]
    idx = torch.arange(1, length + 1, dtype=torch.int64, device=ops.device)
    weights = (idx * 2654435761) % 1000003
    return ((ops.to(torch.int64) + 1) * weights.unsqueeze(0)).sum(dim=1) % 5


def generate_state_tracking_batch(
    batch_size: int,
    seq_len: int,
    *,
    mode: str = "mixed",
    split: str = "train",
    rng: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Generate causal Mod-2 parity and/or Mod-4 running-sum state-tracking sequences.

    Input sequence: ``[TASK_TOK, op_0, op_1, ..., op_{L-1}]`` (length ``L + 1``).
    Targets at every step ``t = 1..L``: cumulative state ``(sum_{i<t} op_i) mod M`` mapped
    into disjoint state tokens ``STATE_0..STATE_3`` (no teacher-forced state feedback!).
    Train/eval sequences are strictly partitioned by polynomial hash ``mod 5``.
    """
    if mode not in ("mixed", "mod2", "mod4"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if split not in ("train", "eval"):
        raise ValueError(f"Unsupported split {split!r}")
    if seq_len < 1 or batch_size < 1:
        raise ValueError("batch_size and seq_len must be positive")

    if mode == "mod2":
        is_mod4 = torch.zeros(batch_size, dtype=torch.bool)
    elif mode == "mod4":
        is_mod4 = torch.ones(batch_size, dtype=torch.bool)
    else:
        half = batch_size // 2
        is_mod4 = torch.cat(
            (torch.zeros(half, dtype=torch.bool), torch.ones(batch_size - half, dtype=torch.bool)),
            dim=0,
        )

    def _sample_ops(count: int, modulus: int) -> Tensor:
        collected: list[Tensor] = []
        need = count
        while need > 0:
            draw = max(need * 6, 32)
            cand = torch.randint(0, modulus, (draw, seq_len), generator=rng, dtype=torch.long)
            h = _sequence_split_hash(cand)
            keep = (h == 0) if split == "eval" else (h != 0)
            chosen = cand[keep]
            if chosen.shape[0] > 0:
                collected.append(chosen[:need])
                need -= min(need, chosen.shape[0])
        return torch.cat(collected, dim=0)

    n_mod4 = int(is_mod4.sum().item())
    n_mod2 = batch_size - n_mod4
    ops = torch.empty((batch_size, seq_len), dtype=torch.long)
    if n_mod2 > 0:
        ops[~is_mod4] = _sample_ops(n_mod2, 2)
    if n_mod4 > 0:
        ops[is_mod4] = _sample_ops(n_mod4, 4)

    is_mod4_col = is_mod4.unsqueeze(1)
    task_tok = torch.where(
        is_mod4_col,
        torch.full((batch_size, 1), ST_TASK_MOD4, dtype=torch.long),
        torch.full((batch_size, 1), ST_TASK_MOD2, dtype=torch.long),
    )
    input_ids = torch.cat((task_tok, ops + ST_OP_OFFSET), dim=1)

    moduli = torch.where(is_mod4_col, torch.full((batch_size, 1), 4), torch.full((batch_size, 1), 2))
    states = ops.cumsum(dim=1) % moduli
    targets = torch.full((batch_size, seq_len + 1), -100, dtype=torch.long)
    targets[:, 1:] = states + ST_STATE_OFFSET
    eval_mask = torch.zeros((batch_size, seq_len + 1), dtype=torch.bool)
    eval_mask[:, 1:] = True

    meta = {"is_mod4": is_mod4.to(device)}
    return input_ids.to(device), targets.to(device), eval_mask.to(device), meta


# =============================================================================
# Benchmark B: Multi-Token Needle-In-A-Haystack (3 needles, 3-tok K + 2-tok S + 3-tok V)
# =============================================================================

_NIAH_POOLS: dict[str, Tensor] = {}


def _get_niah_key_pool(split: str) -> Tensor:
    """Return strictly disjoint 3-token key pool for train (80%) vs eval (20%) splits."""
    if split not in _NIAH_POOLS:
        k = torch.arange(NIAH_KEY_VOCAB, dtype=torch.long)
        grid = torch.cartesian_prod(k, k, k)  # [216, 3]
        key_ids = grid[:, 0] * (NIAH_KEY_VOCAB * NIAH_KEY_VOCAB) + grid[:, 1] * NIAH_KEY_VOCAB + grid[:, 2]
        mask = (key_ids % 5 == 0) if split == "eval" else (key_ids % 5 != 0)
        _NIAH_POOLS[split] = grid[mask] + NIAH_KEY_OFFSET
    return _NIAH_POOLS[split]


def generate_multi_niah_batch(
    batch_size: int,
    ctx_len: int = 256,
    *,
    n_needles: int = 3,
    n_queries: int = 1,
    split: str = "train",
    rng: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    """Generate Multi-Token NIAH episodes breaking ``write_lag=1`` shortcuts.

    Each of the 3 needles has exact 8-token layout embedded in random filler noise:
      ``[K0, K1, K2, SEP0, SEP1, V0, V1, V2]``
    When ``n_queries=1`` (eval), the suffix is ``[QUERY, qK0, qK1, qK2, SEP0, SEP1, qV0, qV1]``
    and the last 3 targets are ``[qV0, qV1, qV2]``. When ``n_queries=3`` (train), all 3 needles
    are queried in random order to provide 3x denser retrieval gradients without changing structure.
    Train and eval 3-token keys are strictly disjoint.
    """
    if split not in ("train", "eval"):
        raise ValueError(f"Unsupported split {split!r}")
    if n_needles != 3:
        raise ValueError("Multi-NIAH benchmark requires n_needles=3")
    if not 1 <= n_queries <= n_needles:
        raise ValueError("n_queries must be in [1, n_needles]")

    needle_len = 8
    query_block_len = 9  # [QUERY, K0, K1, K2, SEP0, SEP1, V0, V1, V2]
    total_query_tokens = n_queries * query_block_len
    haystack_len = (ctx_len + 1) - total_query_tokens
    n_blocks = haystack_len // needle_len
    if n_blocks < n_needles:
        raise ValueError(f"ctx_len={ctx_len} too short to embed {n_needles} needles with {n_queries} queries")

    pool = _get_niah_key_pool(split)
    n_pool = int(pool.shape[0])
    key_idx = torch.rand(batch_size, n_pool, generator=rng).argsort(dim=-1)[:, :n_needles]
    keys = pool[key_idx]  # [B, 3, 3] — distinct 3-token keys per episode
    vals = torch.randint(
        NIAH_VAL_OFFSET,
        NIAH_VAL_OFFSET + NIAH_VAL_VOCAB,
        (batch_size, n_needles, 3),
        generator=rng,
        dtype=torch.long,
    )

    hay = torch.randint(
        NIAH_NOISE_OFFSET,
        NIAH_NOISE_OFFSET + NIAH_NOISE_VOCAB,
        (batch_size, haystack_len),
        generator=rng,
        dtype=torch.long,
    )
    sep = torch.tensor([NIAH_SEP0, NIAH_SEP1], dtype=torch.long).view(1, 1, 2).expand(batch_size, n_needles, 2)
    needles = torch.cat((keys, sep, vals), dim=-1)  # [B, 3, 8]

    block_order = torch.rand(batch_size, n_blocks, generator=rng).argsort(dim=-1)[:, :n_needles]
    max_jitter = max(0, haystack_len - n_blocks * needle_len)
    jitter = torch.randint(0, max_jitter + 1, (batch_size, 1), generator=rng) if max_jitter > 0 else 0
    starts = block_order * needle_len + jitter  # [B, 3]
    offsets = torch.arange(needle_len, dtype=torch.long).view(1, 1, needle_len)
    scatter_pos = (starts.unsqueeze(-1) + offsets).reshape(batch_size, n_needles * needle_len)
    hay.scatter_(1, scatter_pos, needles.reshape(batch_size, n_needles * needle_len))

    q_order = torch.rand(batch_size, n_needles, generator=rng).argsort(dim=-1)[:, :n_queries]
    q_keys = keys.gather(1, q_order.unsqueeze(-1).expand(-1, -1, 3))
    q_vals = vals.gather(1, q_order.unsqueeze(-1).expand(-1, -1, 3))
    q_sep = sep[:, :n_queries]
    q_tok = torch.full((batch_size, n_queries, 1), NIAH_QUERY, dtype=torch.long)
    q_blocks = torch.cat((q_tok, q_keys, q_sep, q_vals), dim=-1).reshape(batch_size, total_query_tokens)

    full = torch.cat((hay, q_blocks), dim=1)  # [B, ctx_len + 1]
    input_ids = full[:, :-1]  # [B, ctx_len]
    targets = torch.full_like(input_ids, -100)
    eval_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for q_idx in range(n_queries):
        # At haystack_len + q_idx * 9 + 5, input token is SEP1 -> predicts V0; +6 -> V1; +7 -> V2
        s = haystack_len + q_idx * query_block_len + 5
        targets[:, s : s + 3] = full[:, s + 1 : s + 4]
        eval_mask[:, s : s + 3] = True

    meta = {
        "query_keys": q_keys[:, 0] if n_queries == 1 else q_keys,
        "needle_keys": keys,
        "query_values": q_vals[:, 0] if n_queries == 1 else q_vals,
        "needle_starts": starts,
        "query_order": q_order,
    }
    return input_ids.to(device), targets.to(device), eval_mask.to(device), meta


# =============================================================================
# Benchmark C: Real-Code Packed Python Stdlib Corpus
# =============================================================================

@dataclass
class StdlibCodeCorpus:
    """Strictly file-disjoint packed byte-level corpus from Python standard library .py files."""

    train_tokens: Tensor
    val_tokens: Tensor
    train_files: list[str]
    val_files: list[str]
    train_hashes: set[str]
    val_hashes: set[str]
    metadata: dict[str, Any]

    @classmethod
    def load(
        cls,
        *,
        min_bytes: int = 1024,
        max_bytes: int = 200_000,
        val_fraction: float = 0.18,
        max_files: int | None = None,
    ) -> StdlibCodeCorpus:
        stdlib_dir = Path(sysconfig.get_paths()["stdlib"])
        unique: dict[str, tuple[str, bytes]] = {}
        for path in sorted(stdlib_dir.glob("*.py")):
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if not (min_bytes <= len(raw) <= max_bytes):
                continue
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            unique.setdefault(digest, (path.name, raw))

        ordered = sorted(unique.items(), key=lambda item: item[0])
        if max_files is not None:
            ordered = ordered[:max_files]
        if len(ordered) < 4:
            raise RuntimeError("Insufficient Python stdlib .py files found for train/val split")

        n_val = max(2, int(round(len(ordered) * val_fraction)))
        val_items = ordered[:n_val]
        train_items = ordered[n_val:]

        def _pack(items: list[tuple[str, tuple[str, bytes]]]) -> tuple[Tensor, int]:
            buf: list[int] = []
            content_bytes = 0
            for _, (_, raw) in items:
                buf.extend(raw)
                buf.append(CODE_EOS)
                content_bytes += len(raw)
            return torch.tensor(buf, dtype=torch.int16), content_bytes

        train_toks, train_bytes = _pack(train_items)
        val_toks, val_bytes = _pack(val_items)
        train_files = [name for _, (name, _) in train_items]
        val_files = [name for _, (name, _) in val_items]
        train_hashes = {digest for digest, _ in train_items}
        val_hashes = {digest for digest, _ in val_items}

        meta = {
            "stdlib_dir": str(stdlib_dir),
            "n_train_files": len(train_files),
            "n_val_files": len(val_files),
            "train_bytes": train_bytes,
            "val_bytes": val_bytes,
            "train_tokens": int(train_toks.numel()),
            "val_tokens": int(val_toks.numel()),
            "val_files_sample": val_files[:8],
            "corpus_sha256": hashlib.sha256(
                "".join(sorted(train_hashes | val_hashes)).encode("ascii")
            ).hexdigest()[:16],
        }
        return cls(
            train_tokens=train_toks,
            val_tokens=val_toks,
            train_files=train_files,
            val_files=val_files,
            train_hashes=train_hashes,
            val_hashes=val_hashes,
            metadata=meta,
        )

    def sample_train_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: torch.Generator,
        device: str | torch.device,
    ) -> tuple[Tensor, Tensor]:
        max_start = int(self.train_tokens.numel()) - (seq_len + 1)
        if max_start <= 0:
            raise ValueError("Train stream shorter than seq_len + 1")
        starts = torch.randint(0, max_start, (batch_size,), generator=rng)
        offsets = torch.arange(seq_len + 1, dtype=torch.long)
        win = self.train_tokens[starts.unsqueeze(1) + offsets.unsqueeze(0)].to(device=device, dtype=torch.long)
        return win[:, :-1], win[:, 1:]

    def val_batches(
        self,
        batch_size: int,
        seq_len: int,
        max_chunks: int = 64,
        device: str | torch.device = "cpu",
    ) -> list[tuple[Tensor, Tensor]]:
        n_total = (int(self.val_tokens.numel()) - 1) // seq_len
        n_chunks = min(max_chunks, n_total)
        if n_chunks < 1:
            raise ValueError("Validation stream shorter than seq_len + 1")
        chunks_in = []
        chunks_tgt = []
        for idx in range(n_chunks):
            start = idx * seq_len
            sl = self.val_tokens[start : start + seq_len + 1].to(dtype=torch.long)
            chunks_in.append(sl[:-1])
            chunks_tgt.append(sl[1:])
        all_in = torch.stack(chunks_in, dim=0)
        all_tgt = torch.stack(chunks_tgt, dim=0)
        batches: list[tuple[Tensor, Tensor]] = []
        for start in range(0, n_chunks, batch_size):
            end = min(start + batch_size, n_chunks)
            batches.append((all_in[start:end].to(device), all_tgt[start:end].to(device)))
        return batches


# =============================================================================
# Benchmark D: Exact Multi-Token Copy / Phonebook Lookup (2-tok cue -> 6-tok string)
# =============================================================================

_COPY_POOLS: dict[str, Tensor] = {}


def _get_copy_cue_pool(split: str) -> Tensor:
    """Return strictly disjoint 2-token cue pool for train (80%) vs eval (20%) splits."""
    if split not in _COPY_POOLS:
        c = torch.arange(COPY_CUE_VOCAB, dtype=torch.long)
        grid = torch.cartesian_prod(c, c)  # [144, 2]
        cue_ids = grid[:, 0] * COPY_CUE_VOCAB + grid[:, 1]
        mask = (cue_ids % 5 == 0) if split == "eval" else (cue_ids % 5 != 0)
        _COPY_POOLS[split] = grid[mask] + COPY_CUE_OFFSET
    return _COPY_POOLS[split]


def generate_phonebook_copy_batch(
    batch_size: int,
    *,
    n_entries: int = 4,
    payload_len: int = 6,
    n_queries: int = 1,
    split: str = "train",
    rng: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    """Generate multi-entry phonebook lookup episodes: 2-token cue -> 6-token string copy.

    Each entry is ``[ENTRY_SEP, C0, C1, COLON, P0..P5]`` (10 tokens).
    When ``n_queries=1`` (eval), suffix is ``[QUERY, qC0, qC1, COLON, qP0..qP4]`` and targets at
    the last 6 positions are ``[qP0..qP5]``. When ``n_queries > 1`` (train), distinct entries are
    queried sequentially for denser induction gradients. Train/eval 2-token cues are strictly disjoint.
    """
    if split not in ("train", "eval"):
        raise ValueError(f"Unsupported split {split!r}")
    if n_entries < 2 or payload_len < 1 or not 1 <= n_queries <= n_entries:
        raise ValueError("Require n_entries >= 2, payload_len >= 1, and 1 <= n_queries <= n_entries")

    pool = _get_copy_cue_pool(split)
    n_pool = int(pool.shape[0])
    cue_idx = torch.rand(batch_size, n_pool, generator=rng).argsort(dim=-1)[:, :n_entries]
    cues = pool[cue_idx]  # [B, n_entries, 2]
    payloads = torch.randint(
        COPY_VAL_OFFSET,
        COPY_VAL_OFFSET + COPY_VAL_VOCAB,
        (batch_size, n_entries, payload_len),
        generator=rng,
        dtype=torch.long,
    )

    sep = torch.full((batch_size, n_entries, 1), COPY_ENTRY_SEP, dtype=torch.long)
    colon = torch.full((batch_size, n_entries, 1), COPY_COLON, dtype=torch.long)
    entries = torch.cat((sep, cues, colon, payloads), dim=-1).reshape(batch_size, -1)

    q_order = torch.rand(batch_size, n_entries, generator=rng).argsort(dim=-1)[:, :n_queries]
    q_cues = cues.gather(1, q_order.unsqueeze(-1).expand(-1, -1, 2))
    q_payloads = payloads.gather(1, q_order.unsqueeze(-1).expand(-1, -1, payload_len))
    q_tok = torch.full((batch_size, n_queries, 1), COPY_QUERY, dtype=torch.long)
    q_col = torch.full((batch_size, n_queries, 1), COPY_COLON, dtype=torch.long)
    q_block_len = 4 + payload_len
    q_blocks = torch.cat((q_tok, q_cues, q_col, q_payloads), dim=-1).reshape(batch_size, n_queries * q_block_len)

    full = torch.cat((entries, q_blocks), dim=1)
    input_ids = full[:, :-1]
    targets = torch.full_like(input_ids, -100)
    eval_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    base = int(entries.shape[1])
    for q_idx in range(n_queries):
        s = base + q_idx * q_block_len + 3  # COLON position predicts P0
        targets[:, s : s + payload_len] = full[:, s + 1 : s + 1 + payload_len]
        eval_mask[:, s : s + payload_len] = True

    meta = {
        "query_cues": q_cues[:, 0] if n_queries == 1 else q_cues,
        "entry_cues": cues,
        "query_payloads": q_payloads[:, 0] if n_queries == 1 else q_payloads,
        "prompt_len": base + 4,  # up through first query COLON
    }
    return input_ids.to(device), targets.to(device), eval_mask.to(device), meta


# =============================================================================
# Delta-Forest Slot Routing Entropy Diagnostic (H / log(J))
# =============================================================================

@torch.no_grad()
def measure_router_entropy(
    model: nn.Module,
    input_batches: Sequence[Tensor],
    device: str | torch.device,
) -> dict[str, Any] | None:
    """Measure normalized Delta-Forest slot routing entropy ``H / log(J)`` without editing ``shrf/``.

    Returns ``None`` if the model contains no ``SHRFDeltaLayer`` modules (e.g., Pure GQA).
    Otherwise computes per-layer and aggregate normalized Shannon entropy over token-averaged
    top-k routed slot utilization ``f_slot = 0.5 * (r_read + r_write)``, dead-slot fraction
    (slots with marginal share ``< 0.01 / J``), and max single-slot share.
    """
    delta_layers: list[tuple[str, SHRFDeltaLayer]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, SHRFDeltaLayer)
    ]
    if not delta_layers:
        return None

    accum: dict[str, dict[str, Any]] = {}
    hooks = []

    def _make_hook(layer_name: str, layer: SHRFDeltaLayer):
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            x: Tensor = args[0]
            c = layer.cfg
            ah, r = c.assoc_heads, c.r_key
            B, T, _ = x.shape
            if B == 0 or T == 0:
                return
            x_f = x.detach()
            ak_raw_h = layer.ak(x_f).float().unflatten(-1, (ah, r))
            ak = F.normalize(ak_raw_h, dim=-1, eps=1e-6)
            aq = F.normalize(ak_raw_h + layer.aq_delta(x_f).float().unflatten(-1, (ah, r)), dim=-1, eps=1e-6)
            if c.write_lag:
                ak_w = torch.cat((torch.zeros_like(ak[:, :1]), ak[:, :-1]), dim=1)
                write_valid = torch.ones((B, T), device=x.device, dtype=torch.float32)
                write_valid[:, 0] = 0.0
            else:
                ak_w = ak
                write_valid = torch.ones((B, T), device=x.device, dtype=torch.float32)

            route_dir = F.normalize(layer.a_route.detach().float(), dim=-1, eps=1e-6)
            route_bias = layer.a_rbias.detach().float()
            inv_tau = 1.0 / c.route_tau
            if ah == 1:
                r_read_logits = ((aq[:, :, 0] @ route_dir.T + route_bias) * inv_tau).unsqueeze(2)
                r_write_logits = ((ak_w[:, :, 0] @ route_dir.T + route_bias) * inv_tau).unsqueeze(2)
            else:
                rd_t = route_dir.transpose(-1, -2)  # [ah, r, J]
                qa_cat = torch.cat((aq, ak_w), dim=1).transpose(1, 2)  # [B, ah, 2*T, r]
                rw_logits = (torch.matmul(qa_cat, rd_t).transpose(1, 2) + route_bias) * inv_tau
                r_read_logits, r_write_logits = rw_logits.chunk(2, dim=1)

            r_read = _topk_softmax(r_read_logits, c.assoc_top_k)   # [B, T, ah, J]
            r_write = _topk_softmax(r_write_logits, c.assoc_top_k)  # [B, T, ah, J]
            read_sum = r_read.sum(dim=(0, 1))  # [ah, J]
            write_sum = (r_write * write_valid[:, :, None, None]).sum(dim=(0, 1))  # [ah, J]
            read_n = float(B * T)
            write_n = float(write_valid.sum().item())

            st = accum[layer_name]
            st["read_sum"] = read_sum.cpu() if st["read_sum"] is None else (st["read_sum"] + read_sum.cpu())
            st["write_sum"] = write_sum.cpu() if st["write_sum"] is None else (st["write_sum"] + write_sum.cpu())
            st["read_n"] += read_n
            st["write_n"] += write_n

        return _pre_hook

    was_training = model.training
    model.eval()
    try:
        for name, layer in delta_layers:
            accum[name] = {
                "read_sum": None,
                "write_sum": None,
                "read_n": 0.0,
                "write_n": 0.0,
                "assoc_slots": layer.cfg.assoc_slots,
                "assoc_heads": layer.cfg.assoc_heads,
            }
            hooks.append(layer.register_forward_pre_hook(_make_hook(name, layer)))

        with fast_mode(True):
            for batch in input_batches:
                ids = batch.to(device)
                model(ids, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    per_layer: list[dict[str, Any]] = []
    all_entropies: list[float] = []
    total_slots = 0
    dead_slots_total = 0
    max_share_overall = 0.0

    for name, _ in delta_layers:
        st = accum[name]
        J = int(st["assoc_slots"])
        ah = int(st["assoc_heads"])
        read_dist = st["read_sum"] / max(st["read_n"], 1.0)
        if st["write_n"] > 0:
            write_dist = st["write_sum"] / st["write_n"]
            dist = 0.5 * (read_dist + write_dist)
        else:
            dist = read_dist
        dist = dist / dist.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if J == 1:
            norm_h = torch.ones(ah, dtype=torch.float32)
        else:
            ent = -(dist * dist.clamp_min(1e-12).log()).sum(dim=-1)
            norm_h = ent / math.log(J)

        dead_thresh = 0.01 / J
        dead_cnt = int((dist < dead_thresh).sum().item())
        max_share = float(dist.max().item())
        total_slots += ah * J
        dead_slots_total += dead_cnt
        max_share_overall = max(max_share_overall, max_share)
        head_ents = [float(v) for v in norm_h.tolist()]
        all_entropies.extend(head_ents)
        per_layer.append(
            {
                "layer": name,
                "assoc_slots": J,
                "assoc_heads": ah,
                "norm_entropy": sum(head_ents) / len(head_ents),
                "min_head_entropy": min(head_ents),
                "max_slot_share": max_share,
                "dead_slots": dead_cnt,
            }
        )

    return {
        "mean_norm_entropy": sum(all_entropies) / max(len(all_entropies), 1),
        "min_norm_entropy": min(all_entropies) if all_entropies else 0.0,
        "dead_slot_frac": dead_slots_total / max(total_slots, 1),
        "dead_slots": dead_slots_total,
        "total_slots": total_slots,
        "max_slot_share": max_share_overall,
        "per_layer": per_layer,
    }


# =============================================================================
# Shared training helpers (cosine + warmup, FP16 AMP on CUDA, fast_mode)
# =============================================================================

def _make_optimizer_and_scheduler(
    model: nn.Module,
    *,
    lr: float,
    steps: int,
    device: str,
    weight_decay: float = 0.01,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    groups = optimizer_param_groups(model, weight_decay=weight_decay)
    use_fused = device == "cuda"
    try:
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=use_fused)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))

    warmup = max(1, int(0.08 * steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if steps <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, steps - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    return opt, sched


def _train_step(
    model: SHRFForCausalLM,
    input_ids: Tensor,
    targets: Tensor,
    *,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    vocab_size: int,
) -> float:
    opt.zero_grad(set_to_none=True)
    seq_len = input_ids.shape[1]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else torch.amp.autocast("cpu", enabled=False)
    with amp_ctx:
        out = model(input_ids, logits_to_keep=seq_len)
        logits = out.logits
        ce = F.cross_entropy(logits.reshape(-1, vocab_size).float(), targets.reshape(-1), ignore_index=-100)
        aux = out.aux_loss if out.aux_loss is not None else logits.new_zeros(())
        loss = ce + aux
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sched.step()
    return float(ce.detach().item())


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


# =============================================================================
# Per-Benchmark Runners
# =============================================================================

def run_state_tracking(
    archs: Sequence[str],
    *,
    width: int,
    layers: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    train_len: int = 64,
    extrap_len: int = 128,
    eval_batches: int = 8,
) -> dict[str, Any]:
    """Benchmark A: Mod-2 Parity & Mod-4 Running State with 64 -> 128 length extrapolation."""
    ffns, param_counts = match_intermediate_sizes(
        archs, vocab_size=ST_VOCAB_SIZE, width=width, layers=layers, max_position_embeddings=max(256, extrap_len + 16),
    )
    use_amp = device == "cuda"
    results: dict[str, Any] = {
        "ffn_widths": ffns,
        "parameters": param_counts,
        "train_len": train_len,
        "extrap_len": extrap_len,
        "models": {},
    }

    eval_rng = torch.Generator().manual_seed(seed + 10_001)
    eval_sets = {
        "mod2_64": [generate_state_tracking_batch(batch_size, train_len, mode="mod2", split="eval", rng=eval_rng, device="cpu") for _ in range(eval_batches)],
        "mod2_128": [generate_state_tracking_batch(batch_size, extrap_len, mode="mod2", split="eval", rng=eval_rng, device="cpu") for _ in range(eval_batches)],
        "mod4_64": [generate_state_tracking_batch(batch_size, train_len, mode="mod4", split="eval", rng=eval_rng, device="cpu") for _ in range(eval_batches)],
        "mod4_128": [generate_state_tracking_batch(batch_size, extrap_len, mode="mod4", split="eval", rng=eval_rng, device="cpu") for _ in range(eval_batches)],
    }
    short_len = max(8, train_len // 2)
    curr_cut = int(0.35 * steps)

    for arch in archs:
        torch.manual_seed(seed)
        cfg = build_model_config(
            arch,
            vocab_size=ST_VOCAB_SIZE,
            width=width,
            layers=layers,
            intermediate_size=ffns[arch],
            max_position_embeddings=max(256, extrap_len + 16),
            chunk_size=max(128, extrap_len + 16),
        )
        model = SHRFForCausalLM(cfg).to(device)
        model.model.set_fast_mode(True)
        opt, sched = _make_optimizer_and_scheduler(model, lr=lr, steps=steps, device=device)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        train_rng = torch.Generator().manual_seed(seed + 100)

        _sync(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        with fast_mode(True):
            model.train()
            for step_idx in range(steps):
                cur_len = short_len if step_idx < curr_cut else train_len
                inp, tgt, _, _ = generate_state_tracking_batch(
                    batch_size, cur_len, mode="mixed", split="train", rng=train_rng, device=device,
                )
                last_loss = _train_step(
                    model, inp, tgt, opt=opt, sched=sched, scaler=scaler,
                    use_amp=use_amp, vocab_size=ST_VOCAB_SIZE,
                )
        _sync(device)
        train_sec = time.perf_counter() - t0

        model.eval()
        metrics: dict[str, float] = {}
        with torch.no_grad(), fast_mode(True):
            for key, batches in eval_sets.items():
                correct_all = 0
                total_all = 0
                correct_tail = 0
                total_tail = 0
                for inp_c, tgt_c, _, _ in batches:
                    inp = inp_c.to(device)
                    tgt = tgt_c.to(device)
                    out = model(inp, logits_to_keep=inp.shape[1])
                    preds = out.logits.argmax(dim=-1)
                    valid = tgt != -100
                    correct_all += int(((preds == tgt) & valid).sum().item())
                    total_all += int(valid.sum().item())
                    if inp.shape[1] > train_len + 1:
                        tail_valid = valid[:, train_len + 1 :]
                        correct_tail += int(((preds[:, train_len + 1 :] == tgt[:, train_len + 1 :]) & tail_valid).sum().item())
                        total_tail += int(tail_valid.sum().item())
                metrics[f"{key}_acc"] = correct_all / max(total_all, 1)
                if total_tail > 0:
                    metrics[f"{key}_tail_acc"] = correct_tail / max(total_tail, 1)

        metrics["train_loss"] = last_loss
        metrics["train_seconds"] = train_sec
        metrics["parameters"] = param_counts[arch]
        results["models"][arch] = metrics
        print(
            f"[StateTrack] {arch:10s} | mod2@64={metrics['mod2_64_acc']*100:5.1f}% "
            f"mod2@128={metrics['mod2_128_acc']*100:5.1f}% (tail {metrics['mod2_128_tail_acc']*100:5.1f}%) | "
            f"mod4@64={metrics['mod4_64_acc']*100:5.1f}% mod4@128={metrics['mod4_128_acc']*100:5.1f}% "
            f"(tail {metrics['mod4_128_tail_acc']*100:5.1f}%) | {train_sec:.1f}s",
            flush=True,
        )
    return results


def run_multi_niah(
    archs: Sequence[str],
    *,
    width: int,
    layers: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    eval_lengths: tuple[int, ...] = (256, 512),
    eval_batches: int = 8,
) -> dict[str, Any]:
    """Benchmark B: Multi-Token NIAH (3 needles, 3-tok key + 2-tok sep + 3-tok val)."""
    max_len = max(eval_lengths)
    ffns, param_counts = match_intermediate_sizes(
        archs, vocab_size=NIAH_VOCAB_SIZE, width=width, layers=layers, max_position_embeddings=max(512, max_len),
    )
    use_amp = device == "cuda"
    results: dict[str, Any] = {
        "ffn_widths": ffns,
        "parameters": param_counts,
        "eval_lengths": list(eval_lengths),
        "models": {},
    }

    eval_rng = torch.Generator().manual_seed(seed + 20_001)
    eval_sets = {
        length: [
            generate_multi_niah_batch(
                max(4, batch_size if length <= 256 else batch_size // 2),
                ctx_len=length,
                n_queries=1,
                split="eval",
                rng=eval_rng,
                device="cpu",
            )
            for _ in range(eval_batches)
        ]
        for length in eval_lengths
    }
    stage1_len = min(64, max_len)
    stage2_lens = tuple(L for L in (96, 128) if L <= max_len) or (max_len,)
    stage3_lens = tuple(L for L in (128, 192, 256) if L <= max_len) or (max_len,)
    cut1 = int(0.35 * steps)
    cut2 = int(0.65 * steps)

    for arch in archs:
        torch.manual_seed(seed)
        cfg = build_model_config(
            arch,
            vocab_size=NIAH_VOCAB_SIZE,
            width=width,
            layers=layers,
            intermediate_size=ffns[arch],
            max_position_embeddings=max(512, max_len),
            chunk_size=min(256, max_len),
        )
        model = SHRFForCausalLM(cfg).to(device)
        model.model.set_fast_mode(True)
        opt, sched = _make_optimizer_and_scheduler(model, lr=lr, steps=steps, device=device)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        train_rng = torch.Generator().manual_seed(seed + 200)

        _sync(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        with fast_mode(True):
            model.train()
            for step_idx in range(steps):
                if step_idx < cut1:
                    cur_len = stage1_len
                elif step_idx < cut2:
                    cur_len = stage2_lens[step_idx % len(stage2_lens)]
                else:
                    cur_len = stage3_lens[step_idx % len(stage3_lens)]
                inp, tgt, _, _ = generate_multi_niah_batch(
                    batch_size, ctx_len=cur_len, n_queries=3, split="train", rng=train_rng, device=device,
                )
                last_loss = _train_step(
                    model, inp, tgt, opt=opt, sched=sched, scaler=scaler,
                    use_amp=use_amp, vocab_size=NIAH_VOCAB_SIZE,
                )
        _sync(device)
        train_sec = time.perf_counter() - t0

        model.eval()
        metrics: dict[str, float] = {}
        with torch.no_grad(), fast_mode(True):
            for length, batches in eval_sets.items():
                exact_hits = 0
                total_eps = 0
                tok_hits = 0
                total_toks = 0
                for inp_c, tgt_c, _, _ in batches:
                    inp = inp_c.to(device)
                    tgt = tgt_c.to(device)
                    out = model(inp, logits_to_keep=3)
                    preds = out.logits.argmax(dim=-1)  # [B, 3]
                    gold = tgt[:, -3:]
                    match = preds == gold
                    exact_hits += int(match.all(dim=-1).sum().item())
                    total_eps += int(gold.shape[0])
                    tok_hits += int(match.sum().item())
                    total_toks += int(gold.numel())
                metrics[f"exact_match_T{length}"] = exact_hits / max(total_eps, 1)
                metrics[f"token_acc_T{length}"] = tok_hits / max(total_toks, 1)

        metrics["train_loss"] = last_loss
        metrics["train_seconds"] = train_sec
        metrics["parameters"] = param_counts[arch]
        results["models"][arch] = metrics
        summary_str = " | ".join(
            f"T={L}: EM={metrics[f'exact_match_T{L}']*100:5.1f}% (tok={metrics[f'token_acc_T{L}']*100:5.1f}%)"
            for L in eval_lengths
        )
        print(f"[Multi-NIAH] {arch:10s} | {summary_str} | {train_sec:.1f}s", flush=True)
    return results


def run_code_lm(
    archs: Sequence[str],
    *,
    width: int,
    layers: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    seed: int,
    device: str,
    val_chunks: int = 64,
    corpus: StdlibCodeCorpus | None = None,
) -> dict[str, Any]:
    """Benchmark C: Packed Python stdlib Code LM (Val PPL, BPB, tok/s, peak VRAM, Router Entropy)."""
    if corpus is None:
        corpus = StdlibCodeCorpus.load()
    ffns, param_counts = match_intermediate_sizes(
        archs, vocab_size=CODE_VOCAB_SIZE, width=width, layers=layers, max_position_embeddings=max(512, seq_len),
    )
    use_amp = device == "cuda"
    val_batches_cpu = corpus.val_batches(batch_size=batch_size, seq_len=seq_len, max_chunks=val_chunks, device="cpu")
    results: dict[str, Any] = {
        "ffn_widths": ffns,
        "parameters": param_counts,
        "seq_len": seq_len,
        "corpus": corpus.metadata,
        "models": {},
    }

    for arch in archs:
        torch.manual_seed(seed)
        cfg = build_model_config(
            arch,
            vocab_size=CODE_VOCAB_SIZE,
            width=width,
            layers=layers,
            intermediate_size=ffns[arch],
            max_position_embeddings=max(512, seq_len),
            chunk_size=seq_len,
        )
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        model = SHRFForCausalLM(cfg).to(device)
        model.model.set_fast_mode(True)
        opt, sched = _make_optimizer_and_scheduler(model, lr=lr, steps=steps, device=device)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        train_rng = torch.Generator().manual_seed(seed + 300)

        warmup_timed = min(5, max(0, steps // 10))
        measured_tokens = 0
        t_start_all = time.perf_counter()
        t_steady = t_start_all
        last_loss = 0.0
        with fast_mode(True):
            model.train()
            for step_idx in range(steps):
                if step_idx == warmup_timed:
                    _sync(device)
                    t_steady = time.perf_counter()
                inp, tgt = corpus.sample_train_batch(batch_size, seq_len, train_rng, device)
                last_loss = _train_step(
                    model, inp, tgt, opt=opt, sched=sched, scaler=scaler,
                    use_amp=use_amp, vocab_size=CODE_VOCAB_SIZE,
                )
                if step_idx >= warmup_timed:
                    measured_tokens += int(inp.numel())
        _sync(device)
        t_end = time.perf_counter()
        steady_sec = max(t_end - t_steady, 1e-6)
        total_sec = max(t_end - t_start_all, 1e-6)
        tok_per_sec = measured_tokens / steady_sec
        peak_vram_mib = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if device == "cuda"
            else None
        )

        model.eval()
        total_nll = 0.0
        total_tok = 0
        byte_nll = 0.0
        byte_tok = 0
        with torch.no_grad(), fast_mode(True):
            for inp_c, tgt_c in val_batches_cpu:
                inp = inp_c.to(device)
                tgt = tgt_c.to(device)
                out = model(inp, logits_to_keep=inp.shape[1])
                per_tok = F.cross_entropy(
                    out.logits.reshape(-1, CODE_VOCAB_SIZE).float(),
                    tgt.reshape(-1),
                    reduction="none",
                )
                total_nll += float(per_tok.sum().item())
                total_tok += int(tgt.numel())
                is_byte = tgt.reshape(-1) < 256
                byte_nll += float(per_tok[is_byte].sum().item())
                byte_tok += int(is_byte.sum().item())

        val_loss = total_nll / max(total_tok, 1)
        val_ppl = math.exp(min(val_loss, 20.0))
        val_bpb = (byte_nll / max(byte_tok, 1)) / math.log(2.0)

        router_stats = measure_router_entropy(
            model, [inp_c for inp_c, _ in val_batches_cpu], device=device,
        )

        metrics: dict[str, Any] = {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "val_bpb": val_bpb,
            "train_loss": last_loss,
            "train_tok_per_sec": tok_per_sec,
            "peak_vram_mib": peak_vram_mib,
            "train_seconds": total_sec,
            "parameters": param_counts[arch],
            "router_entropy": router_stats,
        }
        results["models"][arch] = metrics
        ent_str = (
            "N/A"
            if router_stats is None
            else f"{router_stats['mean_norm_entropy']:.3f} (min={router_stats['min_norm_entropy']:.3f}, dead={router_stats['dead_slots']}/{router_stats['total_slots']})"
        )
        vram_str = "CPU" if peak_vram_mib is None else f"{peak_vram_mib:.1f} MiB"
        print(
            f"[Code-LM]    {arch:10s} | PPL={val_ppl:6.2f} BPB={val_bpb:.3f} | "
            f"{tok_per_sec:7,.0f} tok/s | VRAM={vram_str} | H/logJ={ent_str} | {total_sec:.1f}s",
            flush=True,
        )
    return results


def run_phonebook_copy(
    archs: Sequence[str],
    *,
    width: int,
    layers: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    n_entries: int = 4,
    payload_len: int = 6,
    train_queries: int = 3,
    eval_batches: int = 8,
) -> dict[str, Any]:
    """Benchmark D: Exact Multi-Token Copy / Phonebook Lookup (2-tok cue -> 6-tok string)."""
    train_seq_len = n_entries * (4 + payload_len) + train_queries * (4 + payload_len) - 1
    eval_seq_len = n_entries * (4 + payload_len) + (3 + payload_len)
    ffns, param_counts = match_intermediate_sizes(
        archs, vocab_size=COPY_VOCAB_SIZE, width=width, layers=layers, max_position_embeddings=max(256, train_seq_len + 16),
    )
    use_amp = device == "cuda"
    results: dict[str, Any] = {
        "ffn_widths": ffns,
        "parameters": param_counts,
        "n_entries": n_entries,
        "payload_len": payload_len,
        "train_queries": train_queries,
        "eval_seq_len": eval_seq_len,
        "models": {},
    }

    eval_rng = torch.Generator().manual_seed(seed + 40_001)
    eval_set = [
        generate_phonebook_copy_batch(
            batch_size, n_entries=n_entries, payload_len=payload_len, n_queries=1,
            split="eval", rng=eval_rng, device="cpu",
        )
        for _ in range(eval_batches)
    ]

    for arch in archs:
        torch.manual_seed(seed)
        cfg = build_model_config(
            arch,
            vocab_size=COPY_VOCAB_SIZE,
            width=width,
            layers=layers,
            intermediate_size=ffns[arch],
            max_position_embeddings=max(256, train_seq_len + 16),
            chunk_size=max(128, train_seq_len + 16),
        )
        model = SHRFForCausalLM(cfg).to(device)
        model.model.set_fast_mode(True)
        opt, sched = _make_optimizer_and_scheduler(model, lr=lr, steps=steps, device=device)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        train_rng = torch.Generator().manual_seed(seed + 400)

        _sync(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        with fast_mode(True):
            model.train()
            for _ in range(steps):
                inp, tgt, _, _ = generate_phonebook_copy_batch(
                    batch_size, n_entries=n_entries, payload_len=payload_len, n_queries=train_queries,
                    split="train", rng=train_rng, device=device,
                )
                last_loss = _train_step(
                    model, inp, tgt, opt=opt, sched=sched, scaler=scaler,
                    use_amp=use_amp, vocab_size=COPY_VOCAB_SIZE,
                )
        _sync(device)
        train_sec = time.perf_counter() - t0

        model.eval()
        exact_hits = 0
        total_eps = 0
        tok_hits = 0
        rollout_tok_hits = 0
        total_toks = 0
        with torch.no_grad(), fast_mode(True):
            for inp_c, tgt_c, _, meta in eval_set:
                inp = inp_c.to(device)
                tgt = tgt_c.to(device)
                gold = tgt[:, -payload_len:]
                out = model(inp, logits_to_keep=payload_len)
                preds = out.logits.argmax(dim=-1)
                match = preds == gold
                exact_hits += int(match.all(dim=-1).sum().item())
                tok_hits += int(match.sum().item())
                total_eps += int(gold.shape[0])
                total_toks += int(gold.numel())

                prompt_len = int(meta["prompt_len"])
                gen = model.generate(inp[:, :prompt_len], max_new_tokens=payload_len, temperature=0.0, fast=True)
                rollout_preds = gen[:, prompt_len : prompt_len + payload_len]
                rollout_tok_hits += int((rollout_preds == gold).sum().item())

        metrics = {
            "exact_copy_acc": exact_hits / max(total_eps, 1),
            "token_copy_acc": tok_hits / max(total_toks, 1),
            "rollout_token_acc": rollout_tok_hits / max(total_toks, 1),
            "train_loss": last_loss,
            "train_seconds": train_sec,
            "parameters": param_counts[arch],
        }
        results["models"][arch] = metrics
        print(
            f"[Phonebook]  {arch:10s} | Exact6={metrics['exact_copy_acc']*100:5.1f}% "
            f"| Tok={metrics['token_copy_acc']*100:5.1f}% | RolloutTok={metrics['rollout_token_acc']*100:5.1f}% "
            f"| {train_sec:.1f}s",
            flush=True,
        )
    return results


# =============================================================================
# Report serialization, summary table & CLI
# =============================================================================

def _git_metadata() -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=False, capture_output=True, text=True, timeout=5,
        )
        head = commit.stdout.strip() if commit.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        head = None
    return {"commit": head}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def format_comparison_table(report: dict[str, Any]) -> str:
    """Render an honest markdown summary table comparing all evaluated architectures."""
    archs = report["config"]["models"]
    b = report["benchmarks"]
    lines = [
        "| Architecture | Params | Mod2@64 | Mod2@128 (tail) | Mod4@64 | Mod4@128 (tail) | NIAH-256 EM (tok) | NIAH-512 EM (tok) | Code PPL | Code BPB | Router H/logJ | Copy-6 EM (rollout) | tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arch in archs:
        st = b.get("state_tracking", {}).get("models", {}).get(arch, {})
        nh = b.get("multi_niah", {}).get("models", {}).get(arch, {})
        cl = b.get("code_lm", {}).get("models", {}).get(arch, {})
        cp = b.get("phonebook_copy", {}).get("models", {}).get(arch, {})

        params = cl.get("parameters") or st.get("parameters") or nh.get("parameters") or cp.get("parameters") or 0
        m2_64 = f"{st['mod2_64_acc']*100:.1f}%" if "mod2_64_acc" in st else "-"
        m2_128 = (
            f"{st['mod2_128_acc']*100:.1f}% ({st['mod2_128_tail_acc']*100:.1f}%)"
            if "mod2_128_acc" in st
            else "-"
        )
        m4_64 = f"{st['mod4_64_acc']*100:.1f}%" if "mod4_64_acc" in st else "-"
        m4_128 = (
            f"{st['mod4_128_acc']*100:.1f}% ({st['mod4_128_tail_acc']*100:.1f}%)"
            if "mod4_128_acc" in st
            else "-"
        )
        n256 = (
            f"{nh['exact_match_T256']*100:.1f}% ({nh['token_acc_T256']*100:.1f}%)"
            if "exact_match_T256" in nh
            else "-"
        )
        n512 = (
            f"{nh['exact_match_T512']*100:.1f}% ({nh['token_acc_T512']*100:.1f}%)"
            if "exact_match_T512" in nh
            else "-"
        )
        ppl = f"{cl['val_ppl']:.2f}" if "val_ppl" in cl else "-"
        bpb = f"{cl['val_bpb']:.3f}" if "val_bpb" in cl else "-"
        re_info = cl.get("router_entropy")
        ent = f"{re_info['mean_norm_entropy']:.3f}" if isinstance(re_info, dict) else "N/A"
        cpy = (
            f"{cp['exact_copy_acc']*100:.1f}% ({cp['rollout_token_acc']*100:.1f}%)"
            if "exact_copy_acc" in cp
            else "-"
        )
        tps = f"{cl['train_tok_per_sec']:,.0f}" if "train_tok_per_sec" in cl else "-"
        lines.append(
            f"| `{arch}` | {params:,} | {m2_64} | {m2_128} | {m4_64} | {m4_128} | {n256} | {n512} | {ppl} | {bpb} | {ent} | {cpy} | {tps} |"
        )
    return "\n".join(lines)


def run_ablation_suite(
    *,
    device: str = "cpu",
    models: Sequence[str] = ARCHITECTURES,
    benchmarks: Sequence[str] = BENCHMARKS,
    width: int = 128,
    layers: int = 4,
    seed: int = 42,
    lr: float = 3.5e-3,
    state_steps: int = 260,
    niah_steps: int = 260,
    code_steps: int = 180,
    copy_steps: int = 300,
    state_batch: int = 16,
    niah_batch: int = 12,
    code_batch: int = 8,
    copy_batch: int = 24,
    code_seq_len: int = 256,
    niah_eval_lengths: tuple[int, ...] = (256, 512),
    state_train_len: int = 64,
    state_extrap_len: int = 128,
    eval_batches: int = 8,
    val_chunks: int = 64,
    output: Path | None = None,
) -> dict[str, Any]:
    """Execute the full parameter-matched ablation benchmark suite and return structured results."""
    t_suite = time.perf_counter()
    report: dict[str, Any] = {
        "status": "running",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None,
        "source": _git_metadata(),
        "config": {
            "models": list(models),
            "benchmarks": list(benchmarks),
            "width": width,
            "layers": layers,
            "seed": seed,
            "lr": lr,
            "state_steps": state_steps,
            "niah_steps": niah_steps,
            "code_steps": code_steps,
            "copy_steps": copy_steps,
            "state_batch": state_batch,
            "niah_batch": niah_batch,
            "code_batch": code_batch,
            "copy_batch": copy_batch,
            "code_seq_len": code_seq_len,
            "niah_eval_lengths": list(niah_eval_lengths),
            "state_train_len": state_train_len,
            "state_extrap_len": state_extrap_len,
        },
        "benchmarks": {},
    }
    if output is not None:
        _atomic_write_json(output, report)

    if "state_tracking" in benchmarks:
        report["benchmarks"]["state_tracking"] = run_state_tracking(
            models,
            width=width,
            layers=layers,
            steps=state_steps,
            batch_size=state_batch,
            lr=min(4e-3, lr * 1.15),
            seed=seed,
            device=device,
            train_len=state_train_len,
            extrap_len=state_extrap_len,
            eval_batches=eval_batches,
        )
        if output is not None:
            _atomic_write_json(output, report)

    if "multi_niah" in benchmarks:
        report["benchmarks"]["multi_niah"] = run_multi_niah(
            models,
            width=width,
            layers=layers,
            steps=niah_steps,
            batch_size=niah_batch,
            lr=lr,
            seed=seed,
            device=device,
            eval_lengths=niah_eval_lengths,
            eval_batches=eval_batches,
        )
        if output is not None:
            _atomic_write_json(output, report)

    if "code_lm" in benchmarks:
        report["benchmarks"]["code_lm"] = run_code_lm(
            models,
            width=width,
            layers=layers,
            steps=code_steps,
            batch_size=code_batch,
            seq_len=code_seq_len,
            lr=min(3e-3, lr),
            seed=seed,
            device=device,
            val_chunks=val_chunks,
        )
        if output is not None:
            _atomic_write_json(output, report)

    if "phonebook_copy" in benchmarks:
        report["benchmarks"]["phonebook_copy"] = run_phonebook_copy(
            models,
            width=width,
            layers=layers,
            steps=copy_steps,
            batch_size=copy_batch,
            lr=min(3e-3, lr),
            seed=seed,
            device=device,
            eval_batches=eval_batches,
        )
        if output is not None:
            _atomic_write_json(output, report)

    report["total_seconds"] = time.perf_counter() - t_suite
    report["status"] = "complete"
    if output is not None:
        _atomic_write_json(output, report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Fast smoke/preview preset")
    mode_group.add_argument("--full", action="store_true", help="Longer higher-step preset")
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="Override step count for all benchmarks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3.5e-3)
    parser.add_argument("--output", type=Path, default=Path("ablation_v3_results.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested via --device cuda, but torch.cuda.is_available() is False")

    if args.quick:
        preset = {
            "width": 64,
            "layers": 2,
            "state_steps": 60,
            "niah_steps": 60,
            "code_steps": 60,
            "copy_steps": 60,
            "state_batch": 16,
            "niah_batch": 8,
            "code_batch": 8,
            "copy_batch": 16,
            "code_seq_len": 128,
            "niah_eval_lengths": (128, 256),
            "eval_batches": 4,
            "val_chunks": 24,
        }
    elif args.full:
        preset = {
            "width": 128,
            "layers": 4,
            "state_steps": 500,
            "niah_steps": 500,
            "code_steps": 400,
            "copy_steps": 500,
            "state_batch": 24,
            "niah_batch": 16,
            "code_batch": 12,
            "copy_batch": 32,
            "code_seq_len": 256,
            "niah_eval_lengths": (256, 512),
            "eval_batches": 12,
            "val_chunks": 96,
        }
    else:
        # Balanced default: 4 layers, d=128, ~3.5-4 min on GTX 1650 with strong, converged signal
        preset = {
            "width": 128,
            "layers": 4,
            "state_steps": 260,
            "niah_steps": 260,
            "code_steps": 180,
            "copy_steps": 300,
            "state_batch": 16,
            "niah_batch": 12,
            "code_batch": 8,
            "copy_batch": 24,
            "code_seq_len": 256,
            "niah_eval_lengths": (256, 512),
            "eval_batches": 8,
            "val_chunks": 64,
        }

    if args.width is not None:
        preset["width"] = args.width
    if args.layers is not None:
        preset["layers"] = args.layers
    if args.steps is not None:
        preset["state_steps"] = args.steps
        preset["niah_steps"] = args.steps
        preset["code_steps"] = args.steps
        preset["copy_steps"] = args.steps

    if args.device == "cpu":
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))

    report = run_ablation_suite(
        device=args.device,
        models=args.models,
        benchmarks=args.benchmarks,
        seed=args.seed,
        lr=args.lr,
        output=args.output,
        **preset,
    )
    print("\n=== Honest Ablation Summary ===", flush=True)
    print(format_comparison_table(report), flush=True)
    print(f"\nTotal runtime: {report['total_seconds']:.1f}s | Saved: {args.output}", flush=True)
    return report


if __name__ == "__main__":
    main()
