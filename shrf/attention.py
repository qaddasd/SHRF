"""Grouped-Query Attention, Sliding-Window Attention, RoPE, and Gated Local mixers."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._stream import (
    compact_mask,
    gather_time,
    is_fast_mode,
    mask_spans,
    normalize_mask,
    stream_transaction,
    tensor_stamp,
)


@dataclass
class AttentionConfig:
    """Configuration for Full GQA or Sliding-Window GQA with optional RoPE & head gating."""

    d_model: int = 128
    num_heads: int = 4
    num_kv_heads: int | None = None
    head_dim: int | None = None
    window_size: int | None = None
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0
    rope_layout: str = "interleaved"
    qk_norm: bool = False
    head_gate: bool = False
    bias: bool = False
    norm_eps: float = 1e-6
    strict_checks: bool = True

    def __post_init__(self):
        if type(self.d_model) is not int or self.d_model < 1:
            raise ValueError("d_model must be a positive integer")
        if type(self.num_heads) is not int or self.num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        elif type(self.num_kv_heads) is not int or self.num_kv_heads < 1:
            raise ValueError("num_kv_heads must be a positive integer")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim is None:
            if self.d_model % self.num_heads != 0:
                raise ValueError("d_model must be divisible by num_heads when head_dim is omitted")
            self.head_dim = self.d_model // self.num_heads
        elif type(self.head_dim) is not int or self.head_dim < 1:
            raise ValueError("head_dim must be a positive integer")
        if self.window_size is not None and (type(self.window_size) is not int or self.window_size < 1):
            raise ValueError("window_size must be None or a positive integer")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if not math.isfinite(self.partial_rotary_factor) or not 0.0 <= self.partial_rotary_factor <= 1.0:
            raise ValueError("partial_rotary_factor must be in [0, 1]")
        if self.rope_layout not in ("interleaved", "half"):
            raise ValueError("rope_layout must be 'interleaved' or 'half'")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("norm_eps must be finite and positive")


@dataclass
class LocalConfig:
    """Configuration for standalone causal local mixers (FIR or double-gated short conv)."""

    d_model: int = 128
    lags: int = 3
    rank: int = 32
    gated: bool = False
    include_current: bool = False
    bias: bool = False
    strict_checks: bool = True

    def __post_init__(self):
        for name in ("d_model", "lags", "rank"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class AttentionState:
    k_cache: Tensor
    v_cache: Tensor
    count: Tensor
    tape: None = None


@dataclass
class LocalState:
    history: Tensor
    count: Tensor
    tape: None = None


class RotaryEmbedding(nn.Module):
    """Cached real-arithmetic Rotary Position Embedding supporting interleaved & HF split-half zero-tail layouts."""

    def __init__(self, head_dim: int, theta: float = 10000.0, partial_factor: float = 1.0,
                 layout: str = "interleaved"):
        super().__init__()
        self.layout = layout
        self.head_dim = head_dim
        self.theta = theta
        if layout == "half":
            rope_angles = int(partial_factor * head_dim) // 2
            if rope_angles > 0:
                freqs = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
                inv_freq = torch.cat((freqs, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)))
            else:
                inv_freq = torch.zeros(head_dim // 2, dtype=torch.float32)
            self.rotary_dim = head_dim
        else:
            raw_dim = int(head_dim * partial_factor)
            self.rotary_dim = raw_dim - (raw_dim % 2)
            if self.rotary_dim > 0:
                inv_freq = 1.0 / (theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
            else:
                inv_freq = torch.empty(0, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply(self, q: Tensor, k: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Apply RoPE to q, k of shape [B, H, T, D] at integer positions [B, T]."""
        if self.inv_freq.numel() == 0 or positions.numel() == 0:
            return q, k
        inv_freq = self.inv_freq if self.inv_freq.device == q.device else self.inv_freq.to(q.device)
        freqs = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq
        if self.layout == "half":
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().unsqueeze(1)
            sin = emb.sin().unsqueeze(1)

            def _rotate_half(x: Tensor) -> Tensor:
                x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
                return torch.cat((-x2, x1), dim=-1)

            qf, kf = q.float(), k.float()
            q_out = (qf * cos) + (_rotate_half(qf) * sin)
            k_out = (kf * cos) + (_rotate_half(kf) * sin)
            return q_out.to(q.dtype), k_out.to(k.dtype)

        qf, kf = q.float(), k.float()
        cos = freqs.cos().unsqueeze(1)
        sin = freqs.sin().unsqueeze(1)

        def _rotate_interleaved(x: Tensor, out_dtype: torch.dtype) -> Tensor:
            x_rot = x[..., : self.rotary_dim]
            x_pass = x[..., self.rotary_dim :]
            x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
            rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
            res = torch.cat((rotated, x_pass), dim=-1) if x_pass.shape[-1] else rotated
            return res.to(out_dtype)

        return _rotate_interleaved(qf, q.dtype), _rotate_interleaved(kf, k.dtype)


class AttentionLayer(nn.Module):
    """Streaming Grouped-Query & Sliding-Window Attention with RoPE and transaction safety."""

    def __init__(self, cfg: AttentionConfig):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(cfg.d_model, cfg.num_heads * cfg.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.d_model, bias=cfg.bias)
        self.q_norm = nn.Parameter(torch.ones(cfg.head_dim)) if cfg.qk_norm else None
        self.k_norm = nn.Parameter(torch.ones(cfg.head_dim)) if cfg.qk_norm else None
        self.gate_proj = nn.Linear(cfg.d_model, cfg.num_heads, bias=cfg.bias) if cfg.head_gate else None
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta, cfg.partial_rotary_factor, cfg.rope_layout)
        self._stream_owner = uuid4().hex
        self.last_aux = 0.0

    def _stream_stamp(self):
        tensors = [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.o_proj.weight]
        if self.q_norm is not None:
            tensors.extend((self.q_norm, self.k_norm))
        if self.gate_proj is not None:
            tensors.append(self.gate_proj.weight)
        versions = tuple(tensor_stamp(t) for t in tensors)
        config = tuple(sorted(vars(self.cfg).items()))
        return config, versions

    def _bind_state(self, state: AttentionState):
        state._owner = self._stream_owner
        state._stamp = self._stream_stamp()

    def _check_owner(self, state: AttentionState):
        owner = getattr(state, "_owner", None)
        if owner is not None and owner != self._stream_owner:
            raise ValueError("Recurrent state belongs to a different attention layer")
        if owner is not None and state._stamp != self._stream_stamp():
            raise ValueError("Attention parameters changed. Initialize an empty state.")

    def state_bytes(self, batch: int = 1, dtype: torch.dtype | None = None) -> int:
        if type(batch) is not int or batch < 0:
            raise ValueError("Batch size must be a non-negative integer")
        dtype = self.q_proj.weight.dtype if dtype is None else dtype
        cap = (self.cfg.window_size - 1) if self.cfg.window_size is not None else 0
        elems = 2 * batch * self.cfg.num_kv_heads * cap * self.cfg.head_dim
        return elems * torch.empty((), dtype=dtype).element_size() + batch * 8

    def init_state(self, batch: int, device=None, dtype: torch.dtype | None = None) -> AttentionState:
        c = self.cfg
        device = self.q_proj.weight.device if device is None else device
        dtype = self.q_proj.weight.dtype if dtype is None else dtype
        k_cache = torch.empty((batch, c.num_kv_heads, 0, c.head_dim), device=device, dtype=dtype)
        v_cache = torch.empty((batch, c.num_kv_heads, 0, c.head_dim), device=device, dtype=dtype)
        count = torch.zeros(batch, device=device, dtype=torch.long)
        state = AttentionState(k_cache=k_cache, v_cache=v_cache, count=count)
        state._has_left_pad = False
        self._bind_state(state)
        return state

    def _rms_head(self, x: Tensor, weight: Tensor | None) -> Tensor:
        if weight is None:
            return x
        f = x.float()
        normed = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        return normed.to(x.dtype) * weight.to(x.dtype)

    @staticmethod
    def _expand_kv(k: Tensor, v: Tensor, groups: int) -> tuple[Tensor, Tensor]:
        if groups == 1:
            return k, v
        b, nkv, length, head_dim = k.shape
        return (
            k.unsqueeze(2).expand(b, nkv, groups, length, head_dim).reshape(b, nkv * groups, length, head_dim),
            v.unsqueeze(2).expand(b, nkv, groups, length, head_dim).reshape(b, nkv * groups, length, head_dim),
        )

    def _span(self, x: Tensor, state: AttentionState, valid_batch: Tensor | None) -> Tensor:
        c = self.cfg
        B, T, _ = x.shape
        q = self.q_proj(x).unflatten(-1, (c.num_heads, c.head_dim)).transpose(1, 2)
        k = self.k_proj(x).unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2)
        q = self._rms_head(q, self.q_norm)
        k = self._rms_head(k, self.k_norm)

        rel = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0)
        positions = state.count.unsqueeze(1) + rel
        q, k = self.rope.apply(q, k, positions)

        past_len = state.k_cache.shape[2]
        left_padded = getattr(state, "_has_left_pad", True) and past_len > 0
        strict = c.strict_checks and not is_fast_mode()
        use_static_buf = (
            not strict
            and valid_batch is None
            and not left_padded
            and not torch.jit.is_tracing()
            and not torch.is_grad_enabled()
        )
        used_static_buf = False
        if use_static_buf:
            cache_dtype = state.k_cache.dtype
            buf_k = getattr(state, "_k_buf", None)
            buf_v = getattr(state, "_v_buf", None)
            buf_s = getattr(state, "_buf_start", 0)
            buf_e = getattr(state, "_buf_end", 0)
            valid_buf = (
                buf_k is not None
                and buf_v is not None
                and not getattr(state, "_cow_shared", False)
                and state.k_cache is getattr(state, "_buf_k_ref", None)
                and state.v_cache is getattr(state, "_buf_v_ref", None)
                and buf_e - buf_s == past_len
                and buf_k.shape[:2] == (B, c.num_kv_heads)
                and buf_k.shape[3] == c.head_dim
                and buf_k.device == k.device
            )
            if c.window_size is None:
                need_cap = past_len + T
                if not valid_buf or buf_s != 0 or buf_k.shape[2] < need_cap:
                    new_cap = max(64, 1 << (max(1, need_cap) - 1).bit_length())
                    new_bk = torch.empty((B, c.num_kv_heads, new_cap, c.head_dim), device=k.device, dtype=cache_dtype)
                    new_bv = torch.empty_like(new_bk)
                    if past_len > 0:
                        new_bk[:, :, :past_len].copy_(state.k_cache)
                        new_bv[:, :, :past_len].copy_(state.v_cache)
                    buf_k, buf_v, buf_s, buf_e = new_bk, new_bv, 0, past_len
            else:
                w = c.window_size
                if valid_buf and buf_e + T <= buf_k.shape[2]:
                    pass
                elif valid_buf and past_len + T <= buf_k.shape[2]:
                    if past_len > 0:
                        src_k = state.k_cache if buf_s >= past_len else state.k_cache.clone()
                        src_v = state.v_cache if buf_s >= past_len else state.v_cache.clone()
                        buf_k[:, :, :past_len].copy_(src_k)
                        buf_v[:, :, :past_len].copy_(src_v)
                    buf_s, buf_e = 0, past_len
                else:
                    need_cap = max(64, 2 * w, past_len + T + w)
                    new_cap = 1 << (need_cap - 1).bit_length()
                    new_bk = torch.empty((B, c.num_kv_heads, new_cap, c.head_dim), device=k.device, dtype=cache_dtype)
                    new_bv = torch.empty_like(new_bk)
                    if past_len > 0:
                        new_bk[:, :, :past_len].copy_(state.k_cache)
                        new_bv[:, :, :past_len].copy_(state.v_cache)
                    buf_k, buf_v, buf_s, buf_e = new_bk, new_bv, 0, past_len

            buf_k[:, :, buf_e : buf_e + T].copy_(k)
            buf_v[:, :, buf_e : buf_e + T].copy_(v)
            end_all = buf_e + T
            k_view = buf_k[:, :, buf_s:end_all]
            v_view = buf_v[:, :, buf_s:end_all]
            k_all = k_view if k_view.dtype == k.dtype else k_view.to(k.dtype)
            v_all = v_view if v_view.dtype == v.dtype else v_view.to(v.dtype)
            used_static_buf = True
        else:
            k_all = torch.cat((state.k_cache.to(k.dtype), k), dim=2)
            v_all = torch.cat((state.v_cache.to(v.dtype), v), dim=2)
        total_len = k_all.shape[2]

        groups = c.num_heads // c.num_kv_heads
        k_exp, v_exp = self._expand_kv(k_all, v_all, groups)

        if c.window_size is None and past_len == 0 and valid_batch is None:
            attn = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, is_causal=True,
            )
        elif (
            T == 1
            and not torch.jit.is_tracing()
            and valid_batch is None
            and not left_padded
            and (c.window_size is None or total_len <= c.window_size)
        ):
            attn = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, is_causal=False,
            )
        elif c.window_size == 1 and valid_batch is None:
            _, v_cur = self._expand_kv(k, v, groups)
            attn = v_cur
        elif c.window_size is not None and valid_batch is None and not left_padded and not torch.jit.is_tracing() and T > max(c.window_size, 256):
            # O(T * W) chunked sliding-window attention without materializing [1, 1, T, total_len].
            w = c.window_size
            q_chunk = max(w, 256)
            attn_chunks: list[Tensor] = []
            for start in range(0, T, q_chunk):
                end = min(start + q_chunk, T)
                k_lo = max(0, past_len + start - (w - 1))
                k_hi = past_len + end
                q_pos = torch.arange(past_len + start, past_len + end, device=x.device).unsqueeze(1)
                k_pos = torch.arange(k_lo, k_hi, device=x.device).unsqueeze(0)
                local_mask = ((k_pos <= q_pos) & ((q_pos - k_pos) < w)).unsqueeze(0).unsqueeze(0)
                attn_chunks.append(
                    F.scaled_dot_product_attention(
                        q[:, :, start:end], k_exp[:, :, k_lo:k_hi], v_exp[:, :, k_lo:k_hi],
                        attn_mask=local_mask,
                    )
                )
            attn = torch.cat(attn_chunks, dim=2)
        else:
            q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            allowed = k_pos <= q_pos
            if c.window_size is not None:
                allowed = allowed & ((q_pos - k_pos) < c.window_size)
            allowed = allowed.unsqueeze(0)  # [1, T, total_len]
            if valid_batch is not None or left_padded:
                kept_start = (past_len - state.count.clamp(max=past_len)).view(B, 1, 1)
                allowed = allowed & (k_pos.view(1, 1, total_len) >= kept_start)
                if valid_batch is not None:
                    diag = (k_pos == q_pos).view(1, T, total_len) & (~valid_batch.view(B, 1, 1))
                    allowed = allowed | diag
            attn = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=allowed.unsqueeze(1),
            )
        if self.gate_proj is not None:
            attn = attn * self.gate_proj(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        out = self.o_proj(attn.transpose(1, 2).flatten(-2))

        if used_static_buf:
            if c.window_size is not None:
                keep = max(0, c.window_size - 1)
                next_s = max(buf_s, end_all - keep) if keep else end_all
            else:
                next_s = 0
            next_k = buf_k[:, :, next_s:end_all]
            next_v = buf_v[:, :, next_s:end_all]
            state.count = state.count + T
            state.k_cache = next_k
            state.v_cache = next_v
            state._k_buf = buf_k
            state._v_buf = buf_v
            state._buf_start = next_s
            state._buf_end = end_all
            state._buf_k_ref = next_k
            state._buf_v_ref = next_v
            state._cow_shared = False
            return out

        if c.window_size is not None:
            keep = max(0, c.window_size - 1)
            next_k = k_all[:, :, -keep:] if keep else k_all[:, :, :0]
            next_v = v_all[:, :, -keep:] if keep else v_all[:, :, :0]
        else:
            next_k, next_v = k_all, v_all

        if valid_batch is not None:
            out = out.masked_fill(~valid_batch[:, None, None], 0)
            if c.window_size is not None:
                if next_k.shape[2] > past_len:
                    pad_left = next_k.shape[2] - past_len
                    old_k = F.pad(state.k_cache.to(next_k.dtype), (0, 0, pad_left, 0))
                    old_v = F.pad(state.v_cache.to(next_v.dtype), (0, 0, pad_left, 0))
                    state._has_left_pad = True
                else:
                    old_k = state.k_cache.to(next_k.dtype)[:, :, -next_k.shape[2]:] if next_k.shape[2] else next_k
                    old_v = state.v_cache.to(next_v.dtype)[:, :, -next_v.shape[2]:] if next_v.shape[2] else next_v
                if next_k.shape[2] > 0:
                    next_k = torch.where(valid_batch[:, None, None, None], next_k, old_k)
                    next_v = torch.where(valid_batch[:, None, None, None], next_v, old_v)
            elif next_k.shape[2] > past_len:
                old_k = F.pad(state.k_cache.to(next_k.dtype), (0, 0, T, 0))
                old_v = F.pad(state.v_cache.to(next_v.dtype), (0, 0, T, 0))
                next_k = torch.where(valid_batch[:, None, None, None], next_k, old_k)
                next_v = torch.where(valid_batch[:, None, None, None], next_v, old_v)
                state._has_left_pad = True
            state.count = state.count + T * valid_batch.to(state.count.dtype)
        else:
            state.count = state.count + T

        state.k_cache = next_k.to(state.k_cache.dtype)
        state.v_cache = next_v.to(state.v_cache.dtype)
        state._k_buf = None
        state._v_buf = None
        return out

    def forward(self, x: Tensor, state: AttentionState | None = None,
                return_aux: bool = False, *, write_weight=None, valid_mask=None):
        del write_weight
        if x.ndim != 3 or x.shape[-1] != self.cfg.d_model:
            raise ValueError("Expected x with shape [batch, time, d_model]")
        B, T, _ = x.shape
        c = self.cfg
        strict = c.strict_checks and not is_fast_mode()
        supplied = state is not None
        if state is None:
            state = self.init_state(B, device=x.device, dtype=x.dtype)
        elif strict:
            self._check_owner(state)
        if strict and (not isinstance(state, AttentionState)
                or state.k_cache.ndim != 4 or state.v_cache.shape != state.k_cache.shape
                or state.k_cache.shape[0] != B or state.k_cache.shape[1] != c.num_kv_heads
                or state.k_cache.shape[3] != c.head_dim
                or state.count.shape != (B,) or state.count.dtype != torch.long
                or state.k_cache.device != x.device):
            raise ValueError("Invalid recurrent KV storage for attention layer")
        valid_mask = normalize_mask(valid_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if strict else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                aux = self.last_aux = x.new_zeros(())
            return (x, state, aux) if return_aux else (x, state)

        if strict and not bool(torch.isfinite(x).all()):
            raise ValueError("Attention inputs must be finite")

        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            x = gather_time(x, order)

        # Fallback: when valid_mask has heterogeneous active lengths across the batch with full KV cache,
        # step-level masking prevents inactive positions from polluting active keys in the same batch row.
        outputs = []
        with (stream_transaction() if strict else nullcontext()) as transaction:
            if supplied and transaction is not None:
                transaction.watch(state)
                if getattr(state, "_owner", None) is None:
                    self._bind_state(state)
            if valid_mask is not None and c.window_size is None:
                # For full GQA with heterogeneous row lengths, run row-masked causal attention so unused tail
                # tokens never enter another row's attended positions, and advance count strictly per row.
                out = self._masked_full_forward(x, state, valid_mask)
                outputs.append(out)
            else:
                for left, right, valid_batch, any_valid in mask_spans(valid_mask, T):
                    if not any_valid:
                        outputs.append(x.new_zeros((B, right - left, c.d_model)))
                        continue
                    outputs.append(self._span(x[:, left:right], state, valid_batch))
            y = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
            if order is not None:
                y = gather_time(y, order.argsort(dim=1))
            if strict and not bool(torch.isfinite(y).all()):
                raise ValueError("Attention layer produced non-finite output")
            if transaction is not None:
                transaction.watch_aux(self)
            aux = self.last_aux = y.new_zeros(())
        return (y, state, aux) if return_aux else (y, state)

    def _masked_full_forward(self, x: Tensor, state: AttentionState, valid_mask: Tensor) -> Tensor:
        """Exact heterogeneous-length masked full GQA step preserving per-row invariance."""
        c = self.cfg
        B, T, _ = x.shape
        q = self.q_proj(x).unflatten(-1, (c.num_heads, c.head_dim)).transpose(1, 2)
        k = self.k_proj(x).unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2)
        q = self._rms_head(q, self.q_norm)
        k = self._rms_head(k, self.k_norm)

        rel = valid_mask.to(torch.long).cumsum(dim=1) - 1
        positions = (state.count.unsqueeze(1) + rel).clamp_min(0)
        q, k = self.rope.apply(q, k, positions)

        past_len = state.k_cache.shape[2]
        past_valid = (
            (torch.arange(past_len, device=x.device).unsqueeze(0) >= (past_len - state.count).unsqueeze(1))
            if past_len > 0
            else torch.empty((B, 0), device=x.device, dtype=torch.bool)
        )
        all_valid = torch.cat((past_valid, valid_mask), dim=1)  # [B, past_len + T]

        k_all = torch.cat((state.k_cache.to(k.dtype), k), dim=2)
        v_all = torch.cat((state.v_cache.to(v.dtype), v), dim=2)
        groups = c.num_heads // c.num_kv_heads

        total_len = k_all.shape[2]
        q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
        k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
        causal = (k_pos <= q_pos).unsqueeze(0)  # [1, T, total_len]
        key_valid = all_valid.unsqueeze(1)  # [B, 1, total_len]
        # Allow self-attention at invalid query rows so softmax never divides 0/0; outputs at ~valid_mask are zeroed.
        diag_fallback = (k_pos == q_pos).unsqueeze(0) & (~valid_mask.unsqueeze(-1))
        mask = ((causal & key_valid) | diag_fallback).unsqueeze(1)  # [B, 1, T, total_len]

        k_exp, v_exp = self._expand_kv(k_all, v_all, groups)
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)
        if self.gate_proj is not None:
            attn = attn * self.gate_proj(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        out = self.o_proj(attn.transpose(1, 2).flatten(-2))
        out = out.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        # Compact left-padded KV cache: keep valid tokens right-aligned in [max_len - new_count : max_len]
        # so subsequent unmasked decode via torch.cat stays contiguous with _span's left-pad contract.
        added_counts = valid_mask.sum(dim=1)
        new_counts = state.count + added_counts
        if B > 0:
            min_len, max_len = (int(v) for v in torch.stack((new_counts.min(), new_counts.max())).tolist())
        else:
            min_len = max_len = 0
        if max_len == 0:
            state.k_cache = state.k_cache[:, :, :0]
            state.v_cache = state.v_cache[:, :, :0]
            state._has_left_pad = False
        else:
            packed_k = k.new_zeros((B, c.num_kv_heads, max_len + 1, c.head_dim))
            packed_v = v.new_zeros((B, c.num_kv_heads, max_len + 1, c.head_dim))
            if past_len > 0:
                p_idx = torch.arange(past_len, device=x.device).unsqueeze(0)
                past_keep = p_idx >= (past_len - state.count).unsqueeze(1)
                dst_old = torch.where(
                    past_keep,
                    (max_len - added_counts - past_len).unsqueeze(1) + p_idx,
                    max_len,
                )
                dst_old_exp = dst_old[:, None, :, None].expand(B, c.num_kv_heads, past_len, c.head_dim)
                packed_k.scatter_(2, dst_old_exp, state.k_cache.to(packed_k.dtype))
                packed_v.scatter_(2, dst_old_exp, state.v_cache.to(packed_v.dtype))
            # valid_mask was already compacted left by compact_mask; route invalid rows to dummy slot max_len.
            pos_t = torch.arange(T, device=x.device).unsqueeze(0)
            dst_new = torch.where(valid_mask, (max_len - added_counts).unsqueeze(1) + pos_t, max_len)
            dst_exp = dst_new[:, None, :, None].expand(B, c.num_kv_heads, T, c.head_dim)
            packed_k.scatter_(2, dst_exp, k)
            packed_v.scatter_(2, dst_exp, v)
            state.k_cache = packed_k[:, :, :max_len].to(state.k_cache.dtype)
            state.v_cache = packed_v[:, :, :max_len].to(state.v_cache.dtype)
            state._has_left_pad = min_len < max_len
        state.count = new_counts
        return out


class LocalLayer(nn.Module):
    """Standalone Causal Local or Double-Gated Short Convolution layer (LFM-style)."""

    def __init__(self, cfg: LocalConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.gated:
            # Double-gated causal short conv: in_proj(B, C, x) -> B * x -> depthwise conv -> C * out -> o_proj
            self.in_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
            self.taps = nn.Parameter(torch.zeros(cfg.lags, cfg.d_model))
            self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        else:
            self.reduce = nn.Linear(cfg.d_model, cfg.rank, bias=cfg.bias)
            self.expand = nn.Linear(cfg.rank, cfg.d_model, bias=cfg.bias)
            self.taps = nn.Parameter(torch.zeros(cfg.lags, cfg.rank))
        self._stream_owner = uuid4().hex
        self.last_aux = 0.0

    @property
    def width(self) -> int:
        return self.cfg.d_model if self.cfg.gated else self.cfg.rank

    @property
    def history_len(self) -> int:
        return (self.cfg.lags - 1) if self.cfg.include_current else self.cfg.lags

    def _stream_stamp(self):
        tensors = (
            (self.in_proj.weight, self.taps, self.out_proj.weight)
            if self.cfg.gated
            else (self.reduce.weight, self.taps, self.expand.weight)
        )
        return tuple(sorted(vars(self.cfg).items())), tuple(tensor_stamp(t) for t in tensors)

    def _bind_state(self, state: LocalState):
        state._owner = self._stream_owner
        state._stamp = self._stream_stamp()

    def _check_owner(self, state: LocalState):
        owner = getattr(state, "_owner", None)
        if owner is not None and owner != self._stream_owner:
            raise ValueError("Recurrent state belongs to a different local layer")
        if owner is not None and state._stamp != self._stream_stamp():
            raise ValueError("Local layer parameters changed. Initialize an empty state.")

    def state_bytes(self, batch: int = 1, dtype: torch.dtype | None = None) -> int:
        if type(batch) is not int or batch < 0:
            raise ValueError("Batch size must be a non-negative integer")
        ref = self.taps
        dtype = ref.dtype if dtype is None else dtype
        return batch * self.history_len * self.width * torch.empty((), dtype=dtype).element_size() + batch * 8

    def init_state(self, batch: int, device=None, dtype: torch.dtype | None = None) -> LocalState:
        ref = self.taps
        device = ref.device if device is None else device
        dtype = ref.dtype if dtype is None else dtype
        history = torch.zeros((batch, self.history_len, self.width), device=device, dtype=dtype)
        count = torch.zeros(batch, device=device, dtype=torch.long)
        state = LocalState(history=history, count=count)
        self._bind_state(state)
        return state

    def forward(self, x: Tensor, state: LocalState | None = None,
                return_aux: bool = False, *, write_weight=None, valid_mask=None):
        del write_weight
        if x.ndim != 3 or x.shape[-1] != self.cfg.d_model:
            raise ValueError("Expected x with shape [batch, time, d_model]")
        B, T, _ = x.shape
        strict = self.cfg.strict_checks and not is_fast_mode()
        supplied = state is not None
        if state is None:
            state = self.init_state(B, device=x.device, dtype=x.dtype)
        elif strict:
            self._check_owner(state)
        hlen = self.history_len
        if strict and (not isinstance(state, LocalState)
                or state.history.shape != (B, hlen, self.width)
                or state.count.shape != (B,) or state.count.dtype != torch.long
                or state.history.device != x.device):
            raise ValueError("Invalid recurrent history for local layer")
        valid_mask = normalize_mask(valid_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if strict else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                aux = self.last_aux = x.new_zeros(())
            return (x, state, aux) if return_aux else (x, state)
        if strict and not bool(torch.isfinite(x).all()):
            raise ValueError("Local layer inputs must be finite")

        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            x = gather_time(x, order)

        if self.cfg.gated:
            b_gate, c_gate, raw = self.in_proj(x).chunk(3, dim=-1)
            seq = b_gate * raw
        else:
            seq = self.reduce(x)
            c_gate = None

        columns = []
        taps = self.taps.to(seq.dtype)
        conv_w = (taps if self.cfg.include_current else taps.flip(0)).T.unsqueeze(1)
        hist = state.history
        count = state.count
        with (stream_transaction() if strict else nullcontext()) as transaction:
            if supplied and transaction is not None:
                transaction.watch(state)
                if getattr(state, "_owner", None) is None:
                    self._bind_state(state)
            for left, right, valid, any_valid in mask_spans(valid_mask, T):
                current = seq[:, left:right]
                span_len = right - left
                if any_valid:
                    past = torch.cat((hist.to(current.dtype), current), dim=1)
                    if self.cfg.include_current:
                        conv_in = past.transpose(1, 2)
                        mixed = F.conv1d(conv_in, conv_w, groups=self.width).transpose(1, 2)
                    else:
                        conv_in = past[:, :-1].transpose(1, 2)
                        mixed = F.conv1d(conv_in, conv_w, groups=self.width).transpose(1, 2)
                    tail = past[:, -hlen:].to(hist.dtype) if hlen > 0 else hist[:, :0]
                    if valid is None:
                        hist = tail
                        count = count + span_len
                    else:
                        hist = torch.where(valid[:, None, None], tail, hist)
                        count = count + span_len * valid.to(count.dtype)
                        mixed = mixed.masked_fill(~valid[:, None, None], 0)
                else:
                    mixed = torch.zeros_like(current)
                columns.append(mixed)
            out = torch.cat(columns, dim=1) if len(columns) > 1 else columns[0]
            if c_gate is not None:
                out = self.out_proj(out * c_gate)
                if valid_mask is not None:
                    out = out.masked_fill(~valid_mask.unsqueeze(-1), 0)
            else:
                out = self.expand(out)
                if valid_mask is not None:
                    out = out.masked_fill(~valid_mask.unsqueeze(-1), 0)
            state.history = hist
            state.count = count
            if order is not None:
                out = gather_time(out, order.argsort(dim=1))
            if strict and not bool(torch.isfinite(out).all() & torch.isfinite(state.history).all()):
                raise ValueError("Local layer produced non-finite output or history")
            if transaction is not None:
                transaction.watch_aux(self)
            aux = self.last_aux = out.new_zeros(())
        return (out, state, aux) if return_aux else (out, state)
