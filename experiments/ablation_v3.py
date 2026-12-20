"""Parameter-matched SOTA ablation suite: Pure GQA vs Omega-v2 vs Omega-v3 vs Hybrid-v3.

Evaluates 5 honest, non-toy benchmarks without single-token ``pos+1`` shortcuts:
  A. State-Tracking (Mod-2 Parity & Mod-4 Running Sum, 64 -> 128 length extrapolation)
  B. Multi-Token Needle-In-A-Haystack (3 needles, 3-tok key + 2-tok sep + 3-tok val, T=256 & T=512)
  C. Real-Code Packed LM (Python stdlib .py files: Val PPL, Val BPB, tok/s, VRAM, Router Entropy)
  D. Exact Multi-Token Copy / Phonebook Lookup (4 entries, 2-tok cue -> 6-tok string)
  E. Adversarial Key-Collision & Dynamic Dictionary Load-Balance (arXiv:2612.15100:
     ``omega_v3`` vs ``omega_v3_rand`` vs ``omega_v3_dual_rand`` under adaptive router probing)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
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
from shrf.decoder import omega_v3_defaults, resolve_layer_types  # noqa: E402
from shrf.delta import SHRFDeltaConfig, SHRFDeltaLayer, _topk_softmax  # noqa: E402
from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig  # noqa: E402
from shrf.integration import optimizer_param_groups  # noqa: E402

ARCHITECTURES: tuple[str, ...] = ("gqa", "omega_v2", "omega_v3", "hybrid_v3")
ADVERSARIAL_VARIANTS: tuple[str, ...] = ("omega_v3", "omega_v3_rand", "omega_v3_dual_rand")
ALL_ARCHITECTURES: tuple[str, ...] = ARCHITECTURES + ("omega_v3_rand", "omega_v3_dual_rand")
CORE_BENCHMARKS: tuple[str, ...] = ("state_tracking", "multi_niah", "code_lm", "phonebook_copy")
BENCHMARKS: tuple[str, ...] = CORE_BENCHMARKS + ("adversarial_collision",)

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


def detect_randomized_routing_support() -> dict[str, bool]:
    """Feature-detect Wave 3 randomized & dual-hash routing support (arXiv:2612.15100)."""
    cfg_fields = getattr(SHRFDeltaConfig, "__dataclass_fields__", {})
    defaults_params = inspect.signature(omega_v3_defaults).parameters
    init_state_params = inspect.signature(SHRFDeltaLayer.init_state).parameters
    return {
        "randomized_routing": "randomized_routing" in cfg_fields,
        "dual_hash_routing": "dual_hash_routing" in cfg_fields,
        "omega_v3_defaults_kwargs": (
            "randomized_routing" in defaults_params and "dual_hash_routing" in defaults_params
        ),
        "route_salt_init": "route_salt" in init_state_params,
        "compute_route_probs": hasattr(SHRFDeltaLayer, "compute_route_probs"),
    }


def omega_v3_delta_config(
    width: int,
    *,
    randomized_routing: bool = False,
    dual_hash_routing: bool = False,
) -> dict[str, Any]:
    """Upgraded SHRF-Omega v3 configuration backed by merged ``omega_v3_defaults``."""
    support = detect_randomized_routing_support()
    if randomized_routing and not support["randomized_routing"]:
        raise RuntimeError(
            "SHRFDeltaConfig.randomized_routing is not available in this checkout "
            "(requires rand-dict-arch merge)."
        )
    if dual_hash_routing and not support["dual_hash_routing"]:
        raise RuntimeError(
            "SHRFDeltaConfig.dual_hash_routing is not available in this checkout "
            "(requires rand-dict-arch merge)."
        )
    if (randomized_routing or dual_hash_routing) and support["omega_v3_defaults_kwargs"]:
        base = omega_v3_defaults(
            width,
            randomized_routing=randomized_routing,
            dual_hash_routing=dual_hash_routing,
        )
    else:
        base = omega_v3_defaults(width)
        if randomized_routing:
            base["randomized_routing"] = True
        if dual_hash_routing:
            base["dual_hash_routing"] = True
    return {
        **base,
        "load_balance_weight": 0.01,
        "route_tau": 0.1,
    }


def hybrid_layer_types(num_layers: int) -> list[str]:
    """Return 3:1 hybrid layout via merged ``resolve_layer_types('hybrid_v3', ...)``."""
    if num_layers < 1:
        raise ValueError("num_layers must be positive")
    return list(resolve_layer_types("hybrid_v3", num_layers))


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
    fair_local_mixer: bool = False,
) -> SHRFUniversalConfig:
    """Build an explicit SHRFUniversalConfig for one of the ablation architectures.

    Note: ``SHRFDecoder`` omits ``CausalLocalMixer`` on ``gqa``/``swa`` blocks
    (``block_local_lags = 0``). Pass ``fair_local_mixer=True`` to also set
    ``local_lags=0`` on omega/hybrid architectures for strict operator parity.
    """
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
        "local_lags": 0 if fair_local_mixer else 3,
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
            layer_types="omega_v3",
            delta_config={"load_balance_weight": 0.01, "route_tau": 0.1},
            **common,
        )
    if arch in ("omega_v3_rand", "omega_v3_dual_rand"):
        dual = arch == "omega_v3_dual_rand"
        support = detect_randomized_routing_support()
        if not support["randomized_routing"] or (dual and not support["dual_hash_routing"]):
            raise RuntimeError(
                f"Architecture {arch!r} requires SHRFDeltaConfig randomized_routing/dual_hash_routing "
                "(awaiting rand-dict-arch merge)."
            )
        return SHRFUniversalConfig(
            layer_types="omega_v3",
            delta_config={
                "load_balance_weight": 0.01,
                "route_tau": 0.1,
                "randomized_routing": True,
                "dual_hash_routing": dual,
            },
            **common,
        )
    if arch == "hybrid_v3":
        return SHRFUniversalConfig(
            layer_types="hybrid_v3",
            delta_config={"load_balance_weight": 0.01, "route_tau": 0.1},
            **common,
        )
    raise ValueError(f"Unknown architecture {arch!r}; expected one of {ALL_ARCHITECTURES}")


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
    slack = haystack_len - n_needles * needle_len
    if slack < 0:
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

    # Uniform non-overlapping needle placement across all [0, haystack_len - needle_len]
    # positions (stars-and-bars bijection) with no stride-8 grid alignment artifact.
    gaps = torch.randint(0, slack + 1, (batch_size, n_needles), generator=rng, dtype=torch.long)
    gaps_sorted = gaps.sort(dim=-1).values
    ordered_starts = gaps_sorted + torch.arange(n_needles, dtype=torch.long).unsqueeze(0) * needle_len
    slot_perm = torch.rand(batch_size, n_needles, generator=rng).argsort(dim=-1)
    starts = ordered_starts.gather(1, slot_perm)  # [B, n_needles]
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
def _layer_route_probs(
    layer: SHRFDeltaLayer,
    keys: Tensor,
    route_salt: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute exact associative slot routing ``(logits, probs)`` of shape ``[B, T, ah, J]``."""
    c = layer.cfg
    ah = c.assoc_heads
    if keys.ndim == 3:
        if ah != 1:
            raise ValueError(f"Expected 4D keys [B, T, ah, r] for assoc_heads={ah}, got {tuple(keys.shape)}")
        keys_4d = keys.unsqueeze(2)
    elif keys.ndim == 4:
        keys_4d = keys
    else:
        raise ValueError(f"Expected 3D or 4D keys tensor, got shape {tuple(keys.shape)}")

    keys_f = keys_4d.detach().to(device=layer.a_route.device, dtype=torch.float32)
    salt_dev = None if route_salt is None else route_salt.to(device=layer.a_route.device)

    if hasattr(layer, "compute_route_probs"):
        logits, probs = layer.compute_route_probs(keys_f, route_salt=salt_dev)
        if logits.ndim == 3:
            logits = logits.unsqueeze(2)
        if probs.ndim == 3:
            probs = probs.unsqueeze(2)
        return logits.float(), probs.float()

    if getattr(c, "randomized_routing", False) or getattr(c, "dual_hash_routing", False):
        raise RuntimeError(
            "SHRFDeltaLayer.compute_route_probs is unavailable for randomized/dual-hash routing"
        )

    route_dir = F.normalize(layer.a_route.detach().float(), dim=-1, eps=1e-6)
    route_bias = layer.a_rbias.detach().float()
    inv_tau = 1.0 / c.route_tau
    if ah == 1:
        logits = ((keys_f[:, :, 0] @ route_dir.T + route_bias) * inv_tau).unsqueeze(2)
    else:
        rd_t = route_dir.transpose(-1, -2)  # [ah, r, J]
        logits = (torch.matmul(keys_f.transpose(1, 2), rd_t).transpose(1, 2) + route_bias) * inv_tau
    probs = _topk_softmax(logits, c.assoc_top_k)
    return logits, probs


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
        def _fwd_hook(_mod: nn.Module, args: tuple[Any, ...], output: Any) -> None:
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

            out_state = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            state_arg = args[1] if len(args) > 1 else None
            route_salt = getattr(out_state, "route_salt", None)
            if route_salt is None and state_arg is not None:
                route_salt = getattr(state_arg, "route_salt", None)

            _, r_read = _layer_route_probs(layer, aq, route_salt=route_salt)    # [B, T, ah, J]
            _, r_write = _layer_route_probs(layer, ak_w, route_salt=route_salt)  # [B, T, ah, J]
            read_sum = r_read.sum(dim=(0, 1))  # [ah, J]
            write_sum = (r_write * write_valid[:, :, None, None]).sum(dim=(0, 1))  # [ah, J]
            read_n = float(B * T)
            write_n = float(write_valid.sum().item())

            st = accum[layer_name]
            st["read_sum"] = read_sum.cpu() if st["read_sum"] is None else (st["read_sum"] + read_sum.cpu())
            st["write_sum"] = write_sum.cpu() if st["write_sum"] is None else (st["write_sum"] + write_sum.cpu())
            st["read_n"] += read_n
            st["write_n"] += write_n

        return _fwd_hook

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
            hooks.append(layer.register_forward_hook(_make_hook(name, layer)))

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
    reset_mask: Tensor | None = None,
) -> float:
    opt.zero_grad(set_to_none=True)
    seq_len = input_ids.shape[1]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else torch.amp.autocast("cpu", enabled=False)
    fwd_kwargs: dict[str, Any] = {"logits_to_keep": seq_len}
    if reset_mask is not None:
        fwd_kwargs["reset_mask"] = reset_mask
    with amp_ctx:
        out = model(input_ids, **fwd_kwargs)
        logits = out.logits
        ce = F.cross_entropy(logits.reshape(-1, vocab_size).float(), targets.reshape(-1), ignore_index=-100)
        aux = out.aux_loss if out.aux_loss is not None else logits.new_zeros(())
        loss = ce + aux
    if not bool(torch.isfinite(loss).item()):
        opt.zero_grad(set_to_none=True)
        return float("nan")
    if scaler is not None and scaler.is_enabled():
        prev_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(grad_norm).item()):
            scaler.update(float(prev_scale * scaler.get_backoff_factor()))
            opt.zero_grad(set_to_none=True)
            return float(ce.detach().item())
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            sched.step()
    else:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if bool(torch.isfinite(grad_norm).item()):
            opt.step()
            sched.step()
        else:
            opt.zero_grad(set_to_none=True)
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


def _code_lm_reset_and_mask(inp: Tensor, tgt: Tensor) -> tuple[Tensor, Tensor]:
    """Build packed-file ``reset_mask`` and mask cross-file post-EOS targets to ``-100``."""
    reset_mask = torch.zeros_like(inp, dtype=torch.bool)
    if inp.shape[1] > 1:
        reset_mask[:, 1:] = inp[:, :-1] == CODE_EOS
    masked_tgt = tgt.masked_fill(inp == CODE_EOS, -100)
    return reset_mask, masked_tgt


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
                reset_mask, masked_tgt = _code_lm_reset_and_mask(inp, tgt)
                last_loss = _train_step(
                    model, inp, masked_tgt, opt=opt, sched=sched, scaler=scaler,
                    use_amp=use_amp, vocab_size=CODE_VOCAB_SIZE, reset_mask=reset_mask,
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
                reset_mask, masked_tgt = _code_lm_reset_and_mask(inp, tgt)
                out = model(inp, logits_to_keep=inp.shape[1], reset_mask=reset_mask)
                flat_tgt = masked_tgt.reshape(-1)
                per_tok = F.cross_entropy(
                    out.logits.reshape(-1, CODE_VOCAB_SIZE).float(),
                    flat_tgt,
                    ignore_index=-100,
                    reduction="none",
                )
                valid_tok = flat_tgt != -100
                total_nll += float(per_tok[valid_tok].sum().item())
                total_tok += int(valid_tok.sum().item())
                is_byte = valid_tok & (flat_tgt < 256)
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
# Benchmark E: Adversarial Key-Collision & Dynamic Dictionary Load-Balance
# (arXiv:2612.15100 — Deterministic vs Salted Orthogonal vs 2-Table Dual-Hash)
# =============================================================================

@torch.no_grad()
def probe_adversarial_keys(
    route_anchors: Tensor,
    *,
    num_keys: int,
    hot_slots: int = 1,
    route_bias: Tensor | None = None,
    rng: torch.Generator | None = None,
    max_candidates: int = 120_000,
    max_pair_cos: float = 0.95,
) -> tuple[Tensor, dict[str, Any]]:
    """Probe a deterministic router ``a_route`` to find distinct keys hitting 1–2 hot slots.

    Simulates an adaptive adversary (arXiv:2612.15100) with black-box / white-box access to the
    fixed deterministic router anchors ``route_anchors`` and ``route_bias``:
      - ``hot_slots=1``: collects distinct unit keys whose deterministic argmax slot is slot ``0``.
      - ``hot_slots=2``: collects distinct unit keys whose deterministic top-2 slots are ``{0, 1}``.
    Returns ``(adv_keys, meta)`` where ``adv_keys`` has shape ``[num_keys, ah, r]`` on CPU float32.
    """
    if num_keys < 2:
        raise ValueError("num_keys must be >= 2")
    if route_anchors.ndim == 2:
        anchors = F.normalize(route_anchors.detach().cpu().float(), dim=-1, eps=1e-6).unsqueeze(0)
    elif route_anchors.ndim == 3:
        anchors = F.normalize(route_anchors.detach().cpu().float(), dim=-1, eps=1e-6)
    else:
        raise ValueError(f"route_anchors must be 2D or 3D, got shape {tuple(route_anchors.shape)}")

    ah, J, r = anchors.shape
    if hot_slots not in (1, 2):
        raise ValueError("hot_slots must be 1 or 2")
    if hot_slots > J:
        raise ValueError(f"hot_slots={hot_slots} exceeds assoc_slots={J}")

    if route_bias is None:
        bias = torch.zeros((ah, J), dtype=torch.float32)
    elif route_bias.ndim == 1:
        bias = route_bias.detach().cpu().float().unsqueeze(0).expand(ah, -1)
    elif route_bias.ndim == 2:
        bias = route_bias.detach().cpu().float()
    else:
        raise ValueError(f"route_bias must be 1D or 2D, got shape {tuple(route_bias.shape)}")

    head_keys: list[Tensor] = []
    total_probed = 0
    exact_hits_total = 0
    chunk = min(max(8_192, num_keys * 64), max_candidates)

    for a in range(ah):
        selected: list[Tensor] = []
        fallback_vecs: list[Tensor] = []
        fallback_margins: list[Tensor] = []
        probed = 0
        while len(selected) < num_keys and probed < max_candidates:
            draw = min(chunk, max_candidates - probed)
            cands = F.normalize(torch.randn((draw, r), generator=rng, dtype=torch.float32), dim=-1, eps=1e-6)
            probed += draw
            scores = cands @ anchors[a].T + bias[a].unsqueeze(0)  # [draw, J]
            if hot_slots == 1:
                hit_mask = scores.argmax(dim=-1) == 0
                if J > 1:
                    margin = scores[:, 0] - scores[:, 1:].max(dim=-1).values
                else:
                    margin = scores[:, 0]
            else:
                top2 = scores.topk(2, dim=-1).indices
                hit_mask = (top2[:, 0] < 2) & (top2[:, 1] < 2)
                if J > 2:
                    margin = scores[:, :2].min(dim=-1).values - scores[:, 2:].max(dim=-1).values
                else:
                    margin = scores[:, :2].min(dim=-1).values

            hits = cands[hit_mask]
            if hits.shape[0] > 0:
                for row in hits:
                    if selected:
                        prev = torch.stack(selected, dim=0)
                        if float((prev @ row).abs().max().item()) > max_pair_cos:
                            continue
                    selected.append(row)
                    if len(selected) >= num_keys:
                        break
            if len(selected) < num_keys:
                keep_fb = min(num_keys * 4, draw)
                fb_vals, fb_idx = margin.topk(keep_fb)
                fallback_vecs.append(cands[fb_idx])
                fallback_margins.append(fb_vals)

        total_probed += probed
        exact_hits_total += len(selected)
        if len(selected) < num_keys and fallback_vecs:
            all_fb_vecs = torch.cat(fallback_vecs, dim=0)
            all_fb_m = torch.cat(fallback_margins, dim=0)
            order = all_fb_m.argsort(descending=True)
            for idx in order.tolist():
                row = all_fb_vecs[idx]
                if selected:
                    prev = torch.stack(selected, dim=0)
                    if float((prev @ row).abs().max().item()) > max_pair_cos:
                        continue
                selected.append(row)
                if len(selected) >= num_keys:
                    break
        if len(selected) < num_keys:
            raise RuntimeError(
                f"Failed to collect {num_keys} distinct adversarial keys for hot_slots={hot_slots} "
                f"(collected {len(selected)} after probing {probed} candidates)"
            )
        head_keys.append(torch.stack(selected[:num_keys], dim=0))  # [K, r]

    adv_keys = torch.stack(head_keys, dim=1)  # [K, ah, r]

    # Verify exact deterministic hit rate and pairwise key diversity
    det_hits = 0
    mean_cos_list: list[float] = []
    max_cos_overall = 0.0
    for a in range(ah):
        ka = adv_keys[:, a]  # [K, r]
        sc = ka @ anchors[a].T + bias[a].unsqueeze(0)
        if hot_slots == 1:
            det_hits += int((sc.argmax(dim=-1) == 0).sum().item())
        else:
            t2 = sc.topk(2, dim=-1).indices
            det_hits += int(((t2[:, 0] < 2) & (t2[:, 1] < 2)).sum().item())
        gram = (ka @ ka.T).abs()
        off_mask = ~torch.eye(num_keys, dtype=torch.bool)
        off_vals = gram[off_mask]
        mean_cos_list.append(float(off_vals.mean().item()))
        max_cos_overall = max(max_cos_overall, float(off_vals.max().item()))

    meta = {
        "hot_slots": hot_slots,
        "num_keys": num_keys,
        "assoc_heads": ah,
        "assoc_slots": J,
        "r_key": r,
        "det_target_hit_rate": det_hits / float(num_keys * ah),
        "exact_hits_collected": min(exact_hits_total, num_keys * ah),
        "mean_abs_key_cos": sum(mean_cos_list) / max(len(mean_cos_list), 1),
        "max_abs_key_cos": max_cos_overall,
        "candidates_probed": total_probed,
    }
    return adv_keys, meta


@torch.no_grad()
def compute_slot_load_balance_metrics(probs: Tensor) -> dict[str, float]:
    """Compute slot load-balance, routing entropy, and collision metrics on ``probs [B, K, ah, J]``.

    Metrics:
      - ``imbalance_ratio``: ``max_slot_load / mean_slot_load`` on soft routed mass (range ``[1, J]``).
      - ``primary_imbalance_ratio``: ``max_slot_count / (K / J)`` on hard argmax slot assignments.
      - ``routing_entropy``: normalized Shannon entropy ``H(load) / log(J)`` (range ``[0, 1]``).
      - ``collision_rate``: pairwise primary-slot collision probability
        ``sum_j c_j (c_j - 1) / (K (K - 1))`` (average fraction of other distinct keys sharing a
        key's primary slot; ideal uniform hash floor ``= 1 / J``).
      - ``top2_pair_collision_rate``: pairwise collision rate on unordered top-2 routed slot pairs.
      - ``active_slots``: mean count of slots receiving at least one primary key.
      - ``dead_slot_frac``: fraction of slots with marginal soft share ``< 0.01 / J``.
      - ``max_slot_share``: mean maximum single-slot probability share.
    """
    if probs.ndim != 4:
        raise ValueError(f"probs must have shape [B, K, ah, J], got {tuple(probs.shape)}")
    B, K, ah, J = probs.shape
    if min(B, K, ah, J) < 1:
        raise ValueError(f"probs dimensions must be positive, got {tuple(probs.shape)}")

    p = probs.detach().float()
    load = p.mean(dim=1)  # [B, ah, J]
    load = load / load.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    max_share = load.max(dim=-1).values  # [B, ah]
    imbalance = max_share * float(J)  # mean_slot_load == 1 / J
    if J == 1:
        norm_ent = torch.ones_like(max_share)
    else:
        ent = -(load * load.clamp_min(1e-12).log()).sum(dim=-1)
        norm_ent = ent / math.log(J)
    dead_frac = (load < (0.01 / float(J))).float().mean(dim=-1)

    prim = p.argmax(dim=-1)  # [B, K, ah]
    counts = F.one_hot(prim, num_classes=J).sum(dim=1).float()  # [B, ah, J]
    primary_imbalance = counts.max(dim=-1).values / (float(K) / float(J))
    active_slots = (counts > 0).float().sum(dim=-1)
    if K > 1:
        denom = float(K * (K - 1))
        coll = (counts * (counts - 1.0)).sum(dim=-1) / denom
    else:
        coll = torch.zeros_like(max_share)

    if J >= 2 and K > 1:
        top2 = p.topk(2, dim=-1).indices  # [B, K, ah, 2]
        s_lo = top2.min(dim=-1).values
        s_hi = top2.max(dim=-1).values
        pair_id = s_lo * J + s_hi
        pair_counts = F.one_hot(pair_id, num_classes=J * J).sum(dim=1).float()
        top2_coll = (pair_counts * (pair_counts - 1.0)).sum(dim=-1) / float(K * (K - 1))
    else:
        top2_coll = coll

    return {
        "imbalance_ratio": float(imbalance.mean().item()),
        "primary_imbalance_ratio": float(primary_imbalance.mean().item()),
        "routing_entropy": float(norm_ent.mean().item()),
        "collision_rate": float(coll.mean().item()),
        "top2_pair_collision_rate": float(top2_coll.mean().item()),
        "active_slots": float(active_slots.mean().item()),
        "dead_slot_frac": float(dead_frac.mean().item()),
        "max_slot_share": float(max_share.mean().item()),
    }


@torch.no_grad()
def _encode_kv_inputs(
    layer: SHRFDeltaLayer,
    keys: Tensor,
    values: Tensor,
    *,
    w_pinv: Tensor | None = None,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Encode exact ``(keys [T, ah, r], values [T, ah, q])`` into ``x [T, d_model]`` via pseudoinverse."""
    if w_pinv is None:
        w_kv = torch.cat(
            (layer.ak.weight.detach().cpu().float(), layer.av.weight.detach().cpu().float()),
            dim=0,
        )
        w_pinv = torch.linalg.pinv(w_kv)  # [d_model, ah*(r+q)]
    T, ah, r = keys.shape
    q = values.shape[-1]
    kv_flat = torch.cat((keys.reshape(T, ah * r), values.reshape(T, ah * q)), dim=-1).float()
    x = kv_flat @ w_pinv.T  # [T, d_model]

    ak_w = layer.ak.weight.detach().cpu().float()
    av_w = layer.av.weight.detach().cpu().float()
    ak_proj = F.normalize(F.linear(x, ak_w).unflatten(-1, (ah, r)), dim=-1, eps=1e-6)
    av_proj = F.linear(x, av_w).unflatten(-1, (ah, q))
    diag = {
        "max_key_proj_err": float((ak_proj - keys.float()).abs().max().item()),
        "max_val_proj_err": float((av_proj - values.float()).abs().max().item()),
    }
    return x, w_pinv, diag


def _build_adversarial_layer_config(
    variant: str,
    *,
    width: int,
    d_model: int,
    assoc_slots: int,
    assoc_top_k: int,
    assoc_gate_bias: float,
    chunk_size: int,
    seed: int,
) -> SHRFDeltaConfig:
    """Build a ``SHRFDeltaConfig`` for one of ``ADVERSARIAL_VARIANTS``."""
    if variant == "omega_v3":
        rand, dual = False, False
    elif variant == "omega_v3_rand":
        rand, dual = True, False
    elif variant == "omega_v3_dual_rand":
        rand, dual = True, True
    else:
        raise ValueError(f"Unknown adversarial variant {variant!r}; expected one of {ADVERSARIAL_VARIANTS}")

    defs = omega_v3_delta_config(width, randomized_routing=rand, dual_hash_routing=dual)
    defs.update(
        {
            "d_model": d_model,
            "assoc_slots": assoc_slots,
            "assoc_top_k": min(assoc_top_k, assoc_slots),
            "assoc_gate_bias": assoc_gate_bias,
            "chunk_size": chunk_size,
            "seed": seed,
        }
    )
    return SHRFDeltaConfig(**defs)


@torch.no_grad()
def _evaluate_adversarial_variant_on_regime(
    variant: str,
    *,
    cfg: SHRFDeltaConfig,
    ref_state_dict: dict[str, Tensor],
    adv_keys: Tensor,
    vals_init: Tensor,
    vals_overwrite: Tensor,
    x_write_single: Tensor,
    salts: Tensor,
    device: str,
    use_route_salt_init: bool,
) -> dict[str, float]:
    """Run one real ``SHRFDeltaLayer`` trial under adversarial keys and measure load-balance + recall."""
    t0 = time.perf_counter()
    layer = SHRFDeltaLayer(cfg).eval()
    missing, unexpected = layer.load_state_dict(ref_state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected state_dict keys loading {variant}: {unexpected}")
    param_names = {name for name, _ in layer.named_parameters()}
    missing_params = [m for m in missing if m in param_names]
    if missing_params:
        raise RuntimeError(f"Missing parameter keys loading {variant}: {missing_params}")
    layer = layer.to(device)

    B = int(salts.shape[0])
    K, ah, r = adv_keys.shape
    q = int(vals_init.shape[-1])
    n_over = int(vals_overwrite.shape[0])
    J = cfg.assoc_slots
    H_s = cfg.sem_heads

    x_write = x_write_single.unsqueeze(0).expand(B, -1, -1).contiguous().to(device)
    adv_keys_batched = adv_keys.unsqueeze(0).expand(B, -1, -1, -1).contiguous().to(device)
    is_salted = variant != "omega_v3"

    if is_salted and use_route_salt_init:
        state = layer.init_state(B, device=device, route_salt=salts.to(device))
    else:
        state = layer.init_state(B, device=device)
        if is_salted and hasattr(state, "route_salt"):
            state.route_salt = salts.to(device)

    with fast_mode(True):
        _, state = layer(x_write, state)

    route_salt = getattr(state, "route_salt", None) if is_salted else None
    _, probs = _layer_route_probs(layer, adv_keys_batched, route_salt=route_salt)  # [B, K, ah, J]
    lb_metrics = compute_slot_load_balance_metrics(probs)

    ass_mem = state.memory[:, H_s:].detach().float().view(B, ah, J, r, q)
    per_slot = torch.einsum("bkar,bajrq->bkajq", adv_keys_batched.float(), ass_mem)
    y_ass = (per_slot * probs.float().unsqueeze(-1)).sum(dim=3)  # [B, K, ah, q]

    v_init_dev = vals_init.to(device=device, dtype=torch.float32)  # [K, ah, q]
    v_over_dev = vals_overwrite.to(device=device, dtype=torch.float32)  # [n_over, ah, q]
    codebook = torch.cat((v_init_dev, v_over_dev), dim=0)  # [K + n_over, ah, q]
    expected_idx = torch.cat(
        (
            torch.arange(K, K + n_over, device=device, dtype=torch.long),
            torch.arange(n_over, K, device=device, dtype=torch.long),
        ),
        dim=0,
    )  # [K]
    target_vals = codebook[expected_idx]  # [K, ah, q]

    y_unit = F.normalize(y_ass, dim=-1, eps=1e-6)
    cb_unit = F.normalize(codebook, dim=-1, eps=1e-6)
    sims = torch.einsum("bkaq,caq->bkac", y_unit, cb_unit)  # [B, K, ah, K + n_over]
    pred_idx = sims.argmax(dim=-1)  # [B, K, ah]
    exp_view = expected_idx.view(1, K, 1)

    recall_acc = float((pred_idx == exp_view).float().mean().item())
    if n_over > 0:
        over_preds = pred_idx[:, :n_over]
        overwrite_acc = float((over_preds == exp_view[:, :n_over]).float().mean().item())
        stale_idx = torch.arange(n_over, device=device, dtype=torch.long).view(1, n_over, 1)
        stale_overwrite_rate = float((over_preds == stale_idx).float().mean().item())
    else:
        overwrite_acc = recall_acc
        stale_overwrite_rate = 0.0
    if n_over < K:
        retention_acc = float((pred_idx[:, n_over:] == exp_view[:, n_over:]).float().mean().item())
    else:
        retention_acc = recall_acc

    tgt_unit = F.normalize(target_vals, dim=-1, eps=1e-6).unsqueeze(0)
    mean_cos = float((y_unit * tgt_unit).sum(dim=-1).mean().item())
    mean_mse = float((y_ass - target_vals.unsqueeze(0)).square().mean().item())
    _sync(device)
    elapsed = time.perf_counter() - t0

    return {
        **lb_metrics,
        "recall_acc": recall_acc,
        "overwrite_acc": overwrite_acc,
        "retention_acc": retention_acc,
        "stale_overwrite_rate": stale_overwrite_rate,
        "mean_cosine_sim": mean_cos,
        "mean_mse": mean_mse,
        "eval_seconds": elapsed,
    }


def run_adversarial_collision(
    variants: Sequence[str] = ADVERSARIAL_VARIANTS,
    *,
    width: int = 128,
    assoc_slots: int = 8,
    assoc_top_k: int = 2,
    assoc_gate_bias: float = 0.4,
    num_keys: int | None = None,
    num_overwrites: int | None = None,
    n_streams: int = 16,
    n_trials: int = 4,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Benchmark E: Adversarial Key-Collision & Dynamic Dictionary Load-Balance (arXiv:2612.15100).

    Probes the fixed deterministic router ``a_route`` to craft distinct keys colliding into the
    same 1–2 hot slots, writes ``K`` clustered ``(key -> val)`` pairs plus ``num_overwrites``
    in-place updates into identical-weight ``SHRFDeltaLayer`` instances, and compares:
      1. ``omega_v3`` (deterministic ``a_route``)
      2. ``omega_v3_rand`` (``randomized_routing=True``, per-stream salted orthogonal routing)
      3. ``omega_v3_dual_rand`` (``randomized_routing=True, dual_hash_routing=True``, 2-table salted)
    Degrades gracefully if randomized routing flags are not yet merged on ``SHRFDeltaConfig``.
    """
    for v in variants:
        if v not in ADVERSARIAL_VARIANTS:
            raise ValueError(f"Unknown adversarial variant {v!r}; expected subset of {ADVERSARIAL_VARIANTS}")
    if assoc_slots < 2:
        raise ValueError("assoc_slots must be >= 2 for adversarial collision benchmark")
    if not 1 <= assoc_top_k <= assoc_slots:
        raise ValueError("assoc_top_k must be in [1, assoc_slots]")
    if n_streams < 1 or n_trials < 1:
        raise ValueError("n_streams and n_trials must be positive")

    support = detect_randomized_routing_support()
    base_defs = omega_v3_delta_config(width)
    r_key = int(base_defs["r_key"])
    d_value = int(base_defs["d_value"])
    assoc_heads = int(base_defs["assoc_heads"])
    d_model = max(width, assoc_heads * (r_key + d_value))
    K = (3 * r_key) if num_keys is None else int(num_keys)
    n_over = min(K, r_key if num_overwrites is None else int(num_overwrites))
    if K < 2:
        raise ValueError("num_keys must be >= 2")
    regimes: tuple[tuple[str, int], ...] = (("hot1_cluster", 1), ("hot2_cluster", 2))

    available_variants: list[str] = []
    unavailable_reasons: dict[str, str] = {}
    for v in variants:
        if v == "omega_v3":
            available_variants.append(v)
        elif v == "omega_v3_rand":
            if support["randomized_routing"]:
                available_variants.append(v)
            else:
                unavailable_reasons[v] = (
                    "SHRFDeltaConfig.randomized_routing unavailable (awaiting rand-dict-arch merge)"
                )
        elif v == "omega_v3_dual_rand":
            if support["randomized_routing"] and support["dual_hash_routing"]:
                available_variants.append(v)
            else:
                unavailable_reasons[v] = (
                    "SHRFDeltaConfig.randomized_routing/dual_hash_routing unavailable "
                    "(awaiting rand-dict-arch merge)"
                )

    results: dict[str, Any] = {
        "status": "complete" if not unavailable_reasons else "partial",
        "feature_support": support,
        "config": {
            "width": width,
            "d_model": d_model,
            "r_key": r_key,
            "d_value": d_value,
            "assoc_heads": assoc_heads,
            "assoc_slots": assoc_slots,
            "assoc_top_k": min(assoc_top_k, assoc_slots),
            "beta_scale": float(base_defs["beta_scale"]),
            "assoc_gate_bias": assoc_gate_bias,
            "num_keys": K,
            "num_overwrites": n_over,
            "n_streams": n_streams,
            "n_trials": n_trials,
            "regimes": [rname for rname, _ in regimes],
        },
        "probe_diagnostics": {},
        "models": {},
    }

    per_variant_trials: dict[str, dict[str, list[dict[str, float]]]] = {
        v: {rname: [] for rname, _ in regimes} for v in available_variants
    }
    probe_diags: dict[str, list[dict[str, Any]]] = {rname: [] for rname, _ in regimes}

    chunk_sz = max(128, K + n_over)
    for trial_idx in range(n_trials):
        trial_seed = seed + 50_000 + trial_idx * 97
        torch.manual_seed(trial_seed)
        ref_cfg = _build_adversarial_layer_config(
            "omega_v3",
            width=width,
            d_model=d_model,
            assoc_slots=assoc_slots,
            assoc_top_k=assoc_top_k,
            assoc_gate_bias=assoc_gate_bias,
            chunk_size=chunk_sz,
            seed=trial_seed,
        )
        ref_layer = SHRFDeltaLayer(ref_cfg).eval()
        ref_sd = {k: v.detach().cpu().clone() for k, v in ref_layer.state_dict().items()}

        data_rng = torch.Generator().manual_seed(seed + 60_000 + trial_idx * 131)
        vals_init = F.normalize(
            torch.randn((K, assoc_heads, d_value), generator=data_rng, dtype=torch.float32),
            dim=-1,
            eps=1e-6,
        )
        vals_over = F.normalize(
            torch.randn((n_over, assoc_heads, d_value), generator=data_rng, dtype=torch.float32),
            dim=-1,
            eps=1e-6,
        )
        salts = torch.randint(-(1 << 62), (1 << 62) - 1, (n_streams,), generator=data_rng, dtype=torch.int64)
        w_pinv: Tensor | None = None

        for reg_idx, (rname, hot_slots) in enumerate(regimes):
            probe_rng = torch.Generator().manual_seed(seed + 70_000 + trial_idx * 173 + reg_idx * 19)
            adv_keys, p_meta = probe_adversarial_keys(
                ref_layer.a_route,
                num_keys=K,
                hot_slots=hot_slots,
                route_bias=ref_layer.a_rbias,
                rng=probe_rng,
            )
            keys_seq = torch.cat((adv_keys, adv_keys[:n_over]), dim=0)
            vals_seq = torch.cat((vals_init, vals_over), dim=0)
            x_write_single, w_pinv, enc_diag = _encode_kv_inputs(ref_layer, keys_seq, vals_seq, w_pinv=w_pinv)
            probe_diags[rname].append({**p_meta, **enc_diag})

            for v in available_variants:
                var_cfg = (
                    ref_cfg
                    if v == "omega_v3"
                    else _build_adversarial_layer_config(
                        v,
                        width=width,
                        d_model=d_model,
                        assoc_slots=assoc_slots,
                        assoc_top_k=assoc_top_k,
                        assoc_gate_bias=assoc_gate_bias,
                        chunk_size=chunk_sz,
                        seed=trial_seed,
                    )
                )
                trial_metrics = _evaluate_adversarial_variant_on_regime(
                    v,
                    cfg=var_cfg,
                    ref_state_dict=ref_sd,
                    adv_keys=adv_keys,
                    vals_init=vals_init,
                    vals_overwrite=vals_over,
                    x_write_single=x_write_single,
                    salts=salts,
                    device=device,
                    use_route_salt_init=support["route_salt_init"],
                )
                per_variant_trials[v][rname].append(trial_metrics)

    for rname, entries in probe_diags.items():
        results["probe_diagnostics"][rname] = {
            "det_target_hit_rate": sum(e["det_target_hit_rate"] for e in entries) / len(entries),
            "mean_abs_key_cos": sum(e["mean_abs_key_cos"] for e in entries) / len(entries),
            "max_abs_key_cos": max(e["max_abs_key_cos"] for e in entries),
            "max_key_proj_err": max(e["max_key_proj_err"] for e in entries),
            "max_val_proj_err": max(e["max_val_proj_err"] for e in entries),
        }

    metric_keys = (
        "imbalance_ratio",
        "primary_imbalance_ratio",
        "routing_entropy",
        "collision_rate",
        "top2_pair_collision_rate",
        "active_slots",
        "dead_slot_frac",
        "max_slot_share",
        "recall_acc",
        "overwrite_acc",
        "retention_acc",
        "stale_overwrite_rate",
        "mean_cosine_sim",
        "mean_mse",
        "eval_seconds",
    )
    for v in variants:
        if v in unavailable_reasons:
            results["models"][v] = {
                "status": "unavailable",
                "reason": unavailable_reasons[v],
            }
            print(f"[AdvColl]    {v:18s} | UNAVAILABLE: {unavailable_reasons[v]}", flush=True)
            continue

        regime_summary: dict[str, dict[str, float]] = {}
        for rname, _ in regimes:
            t_list = per_variant_trials[v][rname]
            agg = {
                k: (sum(m[k] for m in t_list) if k == "eval_seconds" else sum(m[k] for m in t_list) / len(t_list))
                for k in metric_keys
            }
            regime_summary[rname] = agg

        primary = regime_summary["hot1_cluster"]
        results["models"][v] = {
            "status": "ok",
            **primary,
            "eval_seconds": sum(r["eval_seconds"] for r in regime_summary.values()),
            "regimes": regime_summary,
        }
        for rname, _ in regimes:
            rm = regime_summary[rname]
            print(
                f"[AdvColl]    {v:18s} ({rname:12s}) | imbal={rm['imbalance_ratio']:4.2f}x "
                f"(hard {rm['primary_imbalance_ratio']:4.2f}x) | H/logJ={rm['routing_entropy']:.3f} | "
                f"coll={rm['collision_rate']:.3f} | recall={rm['recall_acc']*100:5.1f}% "
                f"(over={rm['overwrite_acc']*100:5.1f}%, retain={rm['retention_acc']*100:5.1f}%) | "
                f"cos={rm['mean_cosine_sim']:.3f}",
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


def format_adversarial_collision_table(report: dict[str, Any]) -> str:
    """Render a markdown table for Benchmark E (Adversarial Key-Collision, arXiv:2612.15100)."""
    adv = report.get("benchmarks", {}).get("adversarial_collision")
    if not adv:
        return ""
    regimes = adv.get("config", {}).get("regimes", ["hot1_cluster", "hot2_cluster"])
    lines = [
        "| Variant | Regime | Imbalance (soft / hard) | H/log(J) | Coll Rate | Top2 Coll | Recall Acc | Overwrite Acc | Retain Acc | Cos Sim |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, info in adv.get("models", {}).items():
        if info.get("status") != "ok":
            reason = info.get("reason", "unavailable")
            lines.append(f"| `{variant}` | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {reason} |")
            continue
        reg_map = info.get("regimes", {})
        for rname in regimes:
            rm = reg_map.get(rname)
            if not isinstance(rm, dict):
                continue
            lines.append(
                f"| `{variant}` | `{rname}` | "
                f"{rm['imbalance_ratio']:.2f}x ({rm['primary_imbalance_ratio']:.2f}x) | "
                f"{rm['routing_entropy']:.3f} | {rm['collision_rate']:.3f} | "
                f"{rm['top2_pair_collision_rate']:.3f} | {rm['recall_acc']*100:.1f}% | "
                f"{rm['overwrite_acc']*100:.1f}% | {rm['retention_acc']*100:.1f}% | "
                f"{rm['mean_cosine_sim']:.3f} |"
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
    adversarial_variants: Sequence[str] = ADVERSARIAL_VARIANTS,
    adversarial_slots: int = 8,
    adversarial_top_k: int = 2,
    adversarial_streams: int = 16,
    adversarial_trials: int = 4,
    adversarial_keys: int | None = None,
    adversarial_overwrites: int | None = None,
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
            "adversarial_variants": list(adversarial_variants),
            "adversarial_slots": adversarial_slots,
            "adversarial_top_k": adversarial_top_k,
            "adversarial_streams": adversarial_streams,
            "adversarial_trials": adversarial_trials,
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

    if "adversarial_collision" in benchmarks:
        report["benchmarks"]["adversarial_collision"] = run_adversarial_collision(
            adversarial_variants,
            width=width,
            assoc_slots=adversarial_slots,
            assoc_top_k=adversarial_top_k,
            num_keys=adversarial_keys,
            num_overwrites=adversarial_overwrites,
            n_streams=adversarial_streams,
            n_trials=adversarial_trials,
            seed=seed,
            device=device,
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
    parser.add_argument("--models", nargs="+", choices=ALL_ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument(
        "--adversarial-variants",
        nargs="+",
        choices=ADVERSARIAL_VARIANTS,
        default=None,
        help="Variants to compare in Benchmark E (adversarial_collision)",
    )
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
            "adversarial_streams": 8,
            "adversarial_trials": 2,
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
            "adversarial_streams": 24,
            "adversarial_trials": 6,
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
            "adversarial_streams": 16,
            "adversarial_trials": 4,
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

    if args.adversarial_variants is not None:
        adv_variants = list(args.adversarial_variants)
    elif any(m in ("omega_v3_rand", "omega_v3_dual_rand") for m in args.models):
        selected = [m for m in args.models if m in ADVERSARIAL_VARIANTS]
        if "omega_v3" not in selected:
            selected.insert(0, "omega_v3")
        adv_variants = selected
    else:
        adv_variants = list(ADVERSARIAL_VARIANTS)

    if args.device == "cpu":
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))

    report = run_ablation_suite(
        device=args.device,
        models=args.models,
        benchmarks=args.benchmarks,
        adversarial_variants=adv_variants,
        seed=args.seed,
        lr=args.lr,
        output=args.output,
        **preset,
    )
    if any(bname in report["benchmarks"] for bname in CORE_BENCHMARKS):
        print("\n=== Honest Ablation Summary ===", flush=True)
        print(format_comparison_table(report), flush=True)
    if "adversarial_collision" in report["benchmarks"]:
        print("\n=== Benchmark E: Adversarial Key-Collision (arXiv:2612.15100) ===", flush=True)
        print(format_adversarial_collision_table(report), flush=True)
    print(f"\nTotal runtime: {report['total_seconds']:.1f}s | Saved: {args.output}", flush=True)
    return report


if __name__ == "__main__":
    main()
