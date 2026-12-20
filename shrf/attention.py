"""Grouped-Query Attention, Sliding-Window Attention, RoPE, and Gated Local mixers."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._cuda_ops import (
    cuda_static_kv_decode,
    is_cuda_static_kv_decode_available,
)
from ._stream import (
    compact_mask,
    gather_time,
    is_fast_mode,
    mask_spans,
    normalize_mask,
    stream_transaction,
    tensor_stamp,
)

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _create_block_mask,
    )
    from torch.nn.attention.flex_attention import (
        flex_attention as _flex_attention_eager,
    )

    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover - PyTorch < 2.5
    _create_block_mask = None
    _flex_attention_eager = None
    _HAS_FLEX_ATTENTION = False

try:
    import triton as _triton  # noqa: F401

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_FLEX_ATTN_COMPILED = None


def _get_flex_attention():
    global _FLEX_ATTN_COMPILED
    if torch.compiler.is_compiling():
        return _flex_attention_eager
    if _FLEX_ATTN_COMPILED is None:
        _FLEX_ATTN_COMPILED = torch.compile(_flex_attention_eager)
    return _FLEX_ATTN_COMPILED


def build_doc_block_mask(reset_mask: Tensor):
    """Build a reusable FlexAttention BlockMask for packed causal documents on CUDA+Triton."""
    if (
        not _HAS_FLEX_ATTENTION
        or not _HAS_TRITON
        or not reset_mask.is_cuda
        or reset_mask.ndim != 2
        or reset_mask.shape[1] < 128
    ):
        return None
    B, T = reset_mask.shape
    doc_id = reset_mask.to(torch.long).cumsum(dim=1)

    def _doc_causal(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_id[b, q_idx] == doc_id[b, kv_idx])

    return _create_block_mask(
        _doc_causal,
        B=B,
        H=None,
        Q_LEN=T,
        KV_LEN=T,
        device=reset_mask.device,
        _compile=True,
    )


def _should_bypass_fp16_cuda(
    x: Tensor,
    weight: Tensor | None = None,
    *,
    require_multi_token: bool = True,
    seq_dim: int = 1,
) -> bool:
    """Return True on non-Tensor-Core GPUs where multi-token FP16 cuBLAS/SDPA is slower than FP32."""
    if not x.is_cuda:
        return False
    if require_multi_token and x.ndim > seq_dim and x.shape[seq_dim] <= 1:
        return False
    is_amp_fp16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    is_native_fp16 = (x.dtype == torch.float16) and (weight is None or weight.dtype == torch.float16)
    if not is_amp_fp16 and not is_native_fp16:
        return False
    from ._cuda_ops import cuda_fp16_gemm_faster

    return not cuda_fp16_gemm_faster(x.device)


def _linear_fp32_guard(x: Tensor, linear: nn.Linear, *, require_multi_token: bool = True) -> Tensor:
    """Run ``linear(x)`` in FP32 when FP16 GEMM is empirically slower on the current GPU."""
    if _should_bypass_fp16_cuda(x, linear.weight, require_multi_token=require_multi_token):
        out_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else linear.weight.dtype
        with torch.autocast(device_type="cuda", enabled=False):
            w = linear.weight if linear.weight.dtype == torch.float32 else linear.weight.float()
            b = None if linear.bias is None else (
                linear.bias if linear.bias.dtype == torch.float32 else linear.bias.float()
            )
            out = F.linear(x.float(), w, b)
            return out.to(out_dt) if out.dtype != out_dt else out
    if not torch.is_autocast_enabled("cuda") and x.dtype != linear.weight.dtype:
        x = x.to(linear.weight.dtype)
    return linear(x)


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
        if self.partial_rotary_factor > 0.0 and self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even when partial_rotary_factor > 0")
        if self.rope_layout not in ("interleaved", "half", "half_zerotail"):
            raise ValueError("rope_layout must be 'interleaved', 'half', or 'half_zerotail'")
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
    """Cached real-arithmetic RoPE supporting interleaved, HF split-half, and LFM3 zero-tail layouts."""

    def __init__(self, head_dim: int, theta: float = 10000.0, partial_factor: float = 1.0,
                 layout: str = "interleaved"):
        super().__init__()
        if layout not in ("interleaved", "half", "half_zerotail"):
            raise ValueError("rope_layout must be 'interleaved', 'half', or 'half_zerotail'")
        if partial_factor > 0.0 and head_dim % 2 != 0:
            raise ValueError("head_dim must be even when partial_rotary_factor > 0")
        self.layout = layout
        self.head_dim = head_dim
        self.theta = theta
        self.partial_factor = partial_factor
        if layout == "half_zerotail":
            rope_angles = int(partial_factor * head_dim) // 2
            self.rotary_dim = head_dim if rope_angles > 0 else 0
        else:
            raw_dim = int(head_dim * partial_factor)
            self.rotary_dim = raw_dim - (raw_dim % 2)
        self.register_buffer("inv_freq", self._build_inv_freq(), persistent=False)
        # Plain attributes (not registered buffers) so dynamic growth never invalidates decoder cache bindings.
        self._cos_cache: Tensor | None = None
        self._sin_cache: Tensor | None = None
        self._cache_len: int = 0
        self._inv_freq_64_cache: tuple[tuple, Tensor] | None = None

    def _build_inv_freq_f64(self, device: torch.device | str | None = None) -> Tensor:
        if self.layout == "half_zerotail":
            rope_angles = int(self.partial_factor * self.head_dim) // 2
            if rope_angles > 0:
                freqs = 1.0 / (
                    self.theta
                    ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float64) / self.head_dim)
                )
                return torch.cat(
                    (freqs, torch.zeros(self.head_dim // 2 - rope_angles, device=device, dtype=torch.float64))
                )
            return torch.empty(0, device=device, dtype=torch.float64)
        if self.rotary_dim > 0:
            return 1.0 / (
                self.theta
                ** (torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float64) / self.rotary_dim)
            )
        return torch.empty(0, device=device, dtype=torch.float64)

    def _build_inv_freq(self, device: torch.device | str | None = None) -> Tensor:
        return self._build_inv_freq_f64(device=device).to(torch.float32)

    def _inv_freq_f64(self, device: torch.device) -> Tensor:
        """Return exact float64 inverse frequencies on ``device`` (preserving custom inv_freq if mutated)."""
        if (
            torch.compiler.is_compiling()
            or torch.jit.is_tracing()
            or torch.onnx.is_in_onnx_export()
            or device.type == "meta"
        ):
            return self._build_inv_freq_f64(device=device)
        inv_f = self.inv_freq
        sig = (device, id(inv_f), inv_f.data_ptr(), inv_f._version, inv_f.dtype)
        cached = self._inv_freq_64_cache
        if cached is not None and cached[0] == sig:
            return cached[1]
        capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if capturing:
            return self._build_inv_freq_f64(device=device)
        with torch.inference_mode(False), torch.no_grad():
            if inv_f.dtype == torch.float64:
                out = inv_f.to(device=device)
            else:
                f64 = self._build_inv_freq_f64(device=device)
                inv_dev = inv_f if inv_f.device == device else inv_f.to(device=device)
                if inv_dev.shape == f64.shape and torch.equal(inv_dev, f64.to(inv_dev.dtype)):
                    out = f64
                else:
                    out = inv_dev.to(torch.float64)
            self._inv_freq_64_cache = (sig, out)
        return out

    def reset_inv_freq(self, device: torch.device | str | None = None) -> None:
        """Materialize the non-persistent inv_freq buffer on `device` (e.g. after meta-device init)."""
        self.inv_freq = self._build_inv_freq(device=device)
        self._cos_cache = None
        self._sin_cache = None
        self._cache_len = 0
        self._inv_freq_64_cache = None

    def _ensure_cache(self, needed_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if (
            self._cos_cache is None
            or self._sin_cache is None
            or self._cos_cache.device != device
            or self._cache_len < needed_len
        ):
            cap = max(256, 1 << (max(1, needed_len) - 1).bit_length())
            with torch.inference_mode(False), torch.no_grad():
                inv_freq = self._inv_freq_f64(device)
                if inv_freq.is_inference():
                    inv_freq = inv_freq.clone()
                pos = torch.arange(cap, device=device, dtype=torch.float64)
                freqs = torch.outer(pos, inv_freq)
                self._cos_cache = freqs.cos().to(torch.float32)
                self._sin_cache = freqs.sin().to(torch.float32)
                self._cache_len = cap
        return self._cos_cache, self._sin_cache

    def prewarm_cache(self, max_len: int, device: torch.device | str | None = None) -> tuple[Tensor, Tensor]:
        """Pre-allocate cos/sin lookup tables up to `max_len` for CUDA-Graph-safe indexing."""
        if type(max_len) is not int or max_len < 1:
            raise ValueError("max_len must be a positive integer")
        target = self.inv_freq.device if device is None else torch.device(device)
        return self._ensure_cache(max_len, target)

    def _cos_sin(self, positions: Tensor | None, q_len: int, device: torch.device,
                 offset: int | None, out_dtype: torch.dtype = torch.float32) -> tuple[Tensor, Tensor]:
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        compiling = torch.compiler.is_compiling()
        capturing = (not compiling) and device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if out_dtype == torch.float64:
            if positions is None:
                start = 0 if offset is None else offset
                positions = torch.arange(start, start + q_len, device=device, dtype=torch.long).unsqueeze(0)
            freqs = positions.to(dtype=torch.float64).unsqueeze(-1) * self._inv_freq_f64(device)
            return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)
        if capturing:
            if (
                self._cos_cache is None
                or self._sin_cache is None
                or self._cache_len <= 0
                or self._cos_cache.device != device
            ):
                raise RuntimeError(
                    "RotaryEmbedding cache must be prewarmed on the target device via "
                    "`prewarm_cache(max_len, device)` before CUDA Graph capture."
                )
            if positions is not None:
                # Compute exact FP64-phase trig directly on GPU: CUDA-Graph-safe with zero silent clamping!
                freqs = positions.to(dtype=torch.float64).unsqueeze(-1) * self._inv_freq_f64(device)
                return freqs.cos().to(torch.float32).unsqueeze(1), freqs.sin().to(torch.float32).unsqueeze(1)
            start = 0 if offset is None else offset
            if start < 0 or start + q_len > self._cache_len:
                raise RuntimeError(
                    f"RotaryEmbedding prewarmed cache length ({self._cache_len}) is smaller than "
                    f"required span [{start}, {start + q_len}) during CUDA Graph capture; "
                    f"call `prewarm_cache(max_len, device)` with a larger max_len."
                )
            return (
                self._cos_cache[start : start + q_len].unsqueeze(0).unsqueeze(0),
                self._sin_cache[start : start + q_len].unsqueeze(0).unsqueeze(0),
            )
        if compiling:
            if (
                positions is None
                and offset is not None
                and offset >= 0
                and self._cos_cache is not None
                and self._sin_cache is not None
                and self._cache_len >= offset + q_len
                and self._cos_cache.device == device
            ):
                return (
                    self._cos_cache[offset : offset + q_len].unsqueeze(0).unsqueeze(0),
                    self._sin_cache[offset : offset + q_len].unsqueeze(0).unsqueeze(0),
                )
            if positions is None:
                start = 0 if offset is None else offset
                positions = torch.arange(start, start + q_len, device=device, dtype=torch.long).unsqueeze(0)
            freqs = positions.to(dtype=torch.float64).unsqueeze(-1) * self._inv_freq_f64(device)
            return freqs.cos().to(torch.float32).unsqueeze(1), freqs.sin().to(torch.float32).unsqueeze(1)
        if not tracing and offset is not None and offset >= 0:
            cos_tbl, sin_tbl = self._ensure_cache(offset + q_len, device)
            return (
                cos_tbl[offset : offset + q_len].unsqueeze(0).unsqueeze(0),
                sin_tbl[offset : offset + q_len].unsqueeze(0).unsqueeze(0),
            )
        if not tracing and positions is not None and (positions.device.type == "cpu" or not is_fast_mode()):
            min_p, max_p = (int(v) for v in torch.stack((positions.min(), positions.max())).tolist())
            if 0 <= min_p and max_p < 131072:
                cos_tbl, sin_tbl = self._ensure_cache(max_p + 1, device)
                return cos_tbl[positions].unsqueeze(1), sin_tbl[positions].unsqueeze(1)
        if positions is None:
            start = 0 if offset is None else offset
            positions = torch.arange(start, start + q_len, device=device, dtype=torch.long).unsqueeze(0)
        freqs = positions.to(dtype=torch.float64).unsqueeze(-1) * self._inv_freq_f64(device)
        return freqs.cos().to(torch.float32).unsqueeze(1), freqs.sin().to(torch.float32).unsqueeze(1)

    def apply(self, q, k: Tensor | None = None, positions: Tensor | None = None,
              *, offset: int | None = None):
        """Apply RoPE to q, k of shape [B, H, T, D], or delegate `nn.Module.apply(fn)` for callables."""
        if k is None and callable(q):
            return super().apply(q)
        if k is None:
            raise TypeError("RotaryEmbedding.apply() missing 1 required positional argument: 'k'")
        if self.inv_freq.numel() == 0 or q.shape[2] == 0 or (positions is not None and positions.numel() == 0):
            return q, k
        work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        cos, sin = self._cos_sin(positions, q.shape[2], q.device, offset, out_dtype=work_dtype)
        rdim = self.rotary_dim

        if self.layout in ("half", "half_zerotail"):
            half = rdim // 2

            def _rotate_half_part(x: Tensor) -> Tensor:
                wdt = torch.float64 if x.dtype == torch.float64 else torch.float32
                c_t = cos if cos.dtype == wdt else cos.to(wdt)
                s_t = sin if sin.dtype == wdt else sin.to(wdt)
                if rdim < self.head_dim:
                    x_rot = x[..., :rdim].to(wdt)
                    x1, x2 = x_rot[..., :half], x_rot[..., half:]
                    rotated = torch.cat((x1 * c_t - x2 * s_t, x2 * c_t + x1 * s_t), dim=-1).to(x.dtype)
                    return torch.cat((rotated, x[..., rdim:]), dim=-1)
                xf = x.to(wdt)
                x1, x2 = xf[..., :half], xf[..., half:]
                return torch.cat((x1 * c_t - x2 * s_t, x2 * c_t + x1 * s_t), dim=-1).to(x.dtype)

            return _rotate_half_part(q), _rotate_half_part(k)

        def _rotate_interleaved(x: Tensor) -> Tensor:
            wdt = torch.float64 if x.dtype == torch.float64 else torch.float32
            c_t = cos if cos.dtype == wdt else cos.to(wdt)
            s_t = sin if sin.dtype == wdt else sin.to(wdt)
            if rdim < self.head_dim:
                x_rot = x[..., :rdim].to(wdt)
                x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
                rotated = torch.stack((x1 * c_t - x2 * s_t, x1 * s_t + x2 * c_t), dim=-1).flatten(-2).to(x.dtype)
                return torch.cat((rotated, x[..., rdim:]), dim=-1)
            xf = x.to(wdt)
            x1, x2 = xf[..., 0::2], xf[..., 1::2]
            return torch.stack((x1 * c_t - x2 * s_t, x1 * s_t + x2 * c_t), dim=-1).flatten(-2).to(x.dtype)

        return _rotate_interleaved(q), _rotate_interleaved(k)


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
        self._qkv_cache: tuple | None = None
        self.last_aux = 0.0

    def _stream_stamp(self):
        tensors = [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.o_proj.weight]
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            if proj.bias is not None:
                tensors.append(proj.bias)
        if self.q_norm is not None:
            tensors.extend((self.q_norm, self.k_norm))
        if self.gate_proj is not None:
            tensors.append(self.gate_proj.weight)
            if self.gate_proj.bias is not None:
                tensors.append(self.gate_proj.bias)
        versions = tuple(tensor_stamp(t) for t in tensors)
        c = self.cfg
        config = (
            c.d_model,
            c.num_heads,
            c.num_kv_heads,
            c.head_dim,
            c.window_size,
            c.rope_theta,
            c.partial_rotary_factor,
            c.rope_layout,
            c.qk_norm,
            c.head_gate,
            c.bias,
            c.norm_eps,
        )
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
        state._uniform_pos = 0
        if not torch.compiler.is_compiling():
            self._bind_state(state)
        return state

    def _rms_head(self, x: Tensor, weight: Tensor | None) -> Tensor:
        if weight is None:
            return x
        f = x if x.dtype == torch.float64 else x.float()
        normed = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.cfg.norm_eps)
        return normed.to(x.dtype) * weight.to(x.dtype)

    def _qkv_proj(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        c = self.cfg
        q_dim = c.num_heads * c.head_dim
        kv_dim = c.num_kv_heads * c.head_dim
        if _should_bypass_fp16_cuda(x, self.q_proj.weight, require_multi_token=True):
            out_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            with torch.autocast(device_type="cuda", enabled=False):
                xf = x.float()

                def _f32(lin: nn.Linear) -> Tensor:
                    w = lin.weight if lin.weight.dtype == torch.float32 else lin.weight.float()
                    b = None if lin.bias is None else (
                        lin.bias if lin.bias.dtype == torch.float32 else lin.bias.float()
                    )
                    out = F.linear(xf, w, b)
                    return out.to(out_dt) if out.dtype != out_dt else out

                q = _f32(self.q_proj)
                k = _f32(self.k_proj)
                v = _f32(self.v_proj)
                return (
                    q.unflatten(-1, (c.num_heads, c.head_dim)).transpose(1, 2),
                    k.unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2),
                    v.unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2),
                )
        if (
            not torch.is_grad_enabled()
            and not torch.jit.is_tracing()
            and not torch.onnx.is_in_onnx_export()
            and not torch.compiler.is_compiling()
        ):
            weights = (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight)
            biases = (self.q_proj.bias, self.k_proj.bias, self.v_proj.bias)
            has_bias = biases[0] is not None
            tensors = (*weights, *biases) if has_bias else weights
            if not any(t.is_inference() for t in tensors):
                key = tuple((t.data_ptr(), t._version, t.dtype, t.device) for t in tensors)
                cached = self._qkv_cache
                if cached is not None and cached[0] == key:
                    w_qkv, b_qkv = cached[1], cached[2]
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        w_qkv = torch.cat(weights, dim=0)
                        b_qkv = torch.cat(biases, dim=0) if has_bias else None
                    self._qkv_cache = (key, w_qkv, b_qkv)
                qkv = F.linear(x, w_qkv, b_qkv)
                q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                return (
                    q.unflatten(-1, (c.num_heads, c.head_dim)).transpose(1, 2),
                    k.unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2),
                    v.unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2),
                )
        q = self.q_proj(x).unflatten(-1, (c.num_heads, c.head_dim)).transpose(1, 2)
        k = self.k_proj(x).unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (c.num_kv_heads, c.head_dim)).transpose(1, 2)
        return q, k, v

    @staticmethod
    def _expand_kv(k: Tensor, v: Tensor, groups: int) -> tuple[Tensor, Tensor]:
        if groups == 1:
            return k, v
        return (
            k.unsqueeze(2).expand(-1, -1, groups, -1, -1).flatten(1, 2),
            v.unsqueeze(2).expand(-1, -1, groups, -1, -1).flatten(1, 2),
        )

    @staticmethod
    def _sdpa(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        groups: int,
        *,
        attn_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        upcast_f32 = _should_bypass_fp16_cuda(q, None, require_multi_token=True, seq_dim=2)
        orig_dtype = q.dtype
        if upcast_f32:
            q_in, k_in, v_in = q.float(), k.float(), v.float()
        else:
            q_in, k_in, v_in = q, k, v
        ctx = torch.autocast(device_type="cuda", enabled=False) if upcast_f32 else nullcontext()
        with ctx:
            if groups == 1:
                out = F.scaled_dot_product_attention(q_in, k_in, v_in, attn_mask=attn_mask, is_causal=is_causal)
            elif torch.jit.is_tracing() or torch.onnx.is_in_onnx_export():
                k_exp, v_exp = AttentionLayer._expand_kv(k_in, v_in, groups)
                out = F.scaled_dot_product_attention(q_in, k_exp, v_exp, attn_mask=attn_mask, is_causal=is_causal)
            else:
                # Zero-copy 4D GQA broadcast: keeps Memory-Efficient & Flash SDPA active without groups-x KV copy.
                B, H, Tq, D = q_in.shape
                KV = k_in.shape[1]
                Tk = k_in.shape[2]
                qv = q_in.reshape(B * KV, groups, Tq, D)
                kv = k_in.reshape(B * KV, 1, Tk, D).expand(B * KV, groups, Tk, D)
                vv = v_in.reshape(B * KV, 1, Tk, D).expand(B * KV, groups, Tk, D)
                am = attn_mask
                if am is not None and am.ndim == 4 and am.shape[0] > 1:
                    am = am.repeat_interleave(KV, dim=0)
                out = F.scaled_dot_product_attention(qv, kv, vv, attn_mask=am, is_causal=is_causal)
                out = out.reshape(B, H, Tq, D)
        return out.to(orig_dtype) if (upcast_f32 and out.dtype != orig_dtype) else out

    @classmethod
    def _swa_batched(cls, q: Tensor, k_all: Tensor, v_all: Tensor, w: int, past_len: int, groups: int) -> Tensor:
        """O(T * W) batched sliding-window SDPA using unfold views and a single shared band mask."""
        B, H, T, D = q.shape
        KV = k_all.shape[1]
        C = max(w, 64)
        chunks: list[Tensor] = []
        if past_len < w - 1:
            c0 = min(T, C)
            k_hi0 = past_len + c0
            if past_len == 0 and c0 <= w:
                o0 = cls._sdpa(q[:, :, :c0], k_all[:, :, :k_hi0], v_all[:, :, :k_hi0], groups, is_causal=True)
            else:
                qp = torch.arange(past_len, past_len + c0, device=q.device).unsqueeze(1)
                kp = torch.arange(0, k_hi0, device=q.device).unsqueeze(0)
                m0 = ((kp <= qp) & ((qp - kp) < w)).unsqueeze(0).unsqueeze(0)
                o0 = cls._sdpa(q[:, :, :c0], k_all[:, :, :k_hi0], v_all[:, :, :k_hi0], groups, attn_mask=m0)
            chunks.append(o0)
            rem_start = c0
        else:
            rem_start = 0

        rem_len = T - rem_start
        n_full = rem_len // C
        if n_full > 0:
            win_len = C + w - 1
            qp = torch.arange(w - 1, w - 1 + C, device=q.device).unsqueeze(1)
            kp = torch.arange(win_len, device=q.device).unsqueeze(0)
            mb = ((kp <= qp) & ((qp - kp) < w)).unsqueeze(0).unsqueeze(0)
            max_batch_chunks = max(1, 256 // max(1, B))
            for chunk_off in range(0, n_full, max_batch_chunks):
                nc = min(max_batch_chunks, n_full - chunk_off)
                seg_start = rem_start + chunk_off * C
                seg_end = seg_start + nc * C
                k_lo = past_len + seg_start - (w - 1)
                k_hi = past_len + seg_end
                k_sub = k_all[:, :, k_lo:k_hi]
                v_sub = v_all[:, :, k_lo:k_hi]
                k_w = k_sub.unfold(2, win_len, C).permute(0, 2, 1, 4, 3).reshape(B * nc, KV, win_len, D)
                v_w = v_sub.unfold(2, win_len, C).permute(0, 2, 1, 4, 3).reshape(B * nc, KV, win_len, D)
                q_w = q[:, :, seg_start:seg_end].reshape(B, H, nc, C, D).permute(0, 2, 1, 3, 4).reshape(B * nc, H, C, D)
                o_w = cls._sdpa(q_w, k_w, v_w, groups, attn_mask=mb)
                chunks.append(o_w.reshape(B, nc, H, C, D).permute(0, 2, 1, 3, 4).reshape(B, H, nc * C, D))
            rem_start += n_full * C

        if rem_start < T:
            k_lo = max(0, past_len + rem_start - (w - 1))
            k_hi = past_len + T
            qp = torch.arange(past_len + rem_start, past_len + T, device=q.device).unsqueeze(1)
            kp = torch.arange(k_lo, k_hi, device=q.device).unsqueeze(0)
            mt = ((kp <= qp) & ((qp - kp) < w)).unsqueeze(0).unsqueeze(0)
            chunks.append(cls._sdpa(q[:, :, rem_start:T], k_all[:, :, k_lo:k_hi], v_all[:, :, k_lo:k_hi], groups, attn_mask=mt))

        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)

    def _span(self, x: Tensor, state: AttentionState, valid_batch: Tensor | None, *, fresh_state: bool = False) -> Tensor:
        c = self.cfg
        B, T, _ = x.shape
        q, k, v = self._qkv_proj(x)
        q = self._rms_head(q, self.q_norm)
        k = self._rms_head(k, self.k_norm)

        past_len = state.k_cache.shape[2]
        left_padded = getattr(state, "_has_left_pad", True) and past_len > 0
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        capturing = (not torch.compiler.is_compiling()) and x.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        u_pos = getattr(state, "_uniform_pos", None)
        if (
            not tracing
            and not capturing
            and valid_batch is None
            and not left_padded
            and (fresh_state or (is_fast_mode() and u_pos is not None))
        ):
            q, k = self.rope.apply(q, k, offset=0 if fresh_state else u_pos)
        else:
            if tracing:
                rel = torch.ones_like(x[0, :, 0], dtype=torch.long).cumsum(0) - 1
                positions = state.count.unsqueeze(1) + rel.unsqueeze(0)
            elif not tracing and T == 1:
                positions = state.count.unsqueeze(1)
            else:
                rel = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0)
                positions = state.count.unsqueeze(1) + rel
            q, k = self.rope.apply(q, k, positions)

        strict = c.strict_checks and not is_fast_mode()
        use_static_buf = (
            not strict
            and valid_batch is None
            and not tracing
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
                and not (not torch.is_inference_mode_enabled() and (buf_k.is_inference() or buf_v.is_inference()))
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
                    with torch.inference_mode(False), torch.no_grad():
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
                    with torch.inference_mode(False), torch.no_grad():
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
        elif past_len == 0 and not (tracing and not fresh_state):
            k_all, v_all = k, v
        else:
            k_all = torch.cat((state.k_cache.to(k.dtype), k), dim=2)
            v_all = torch.cat((state.v_cache.to(v.dtype), v), dim=2)
        total_len = k_all.shape[2]

        groups = c.num_heads // c.num_kv_heads

        if c.window_size is None and past_len == 0 and valid_batch is None and not (tracing and not fresh_state):
            attn = self._sdpa(q, k_all, v_all, groups, attn_mask=None, is_causal=True)
        elif (
            not tracing
            and T == 1
            and valid_batch is None
            and not left_padded
            and (c.window_size is None or total_len <= c.window_size)
        ):
            if (
                q.is_cuda
                and not torch.is_grad_enabled()
                and c.head_dim <= 256
                and not torch.compiler.is_compiling()
                and is_cuda_static_kv_decode_available()
            ):
                wp = getattr(state, "_write_pos", None)
                if (
                    wp is None
                    or getattr(state, "_cow_shared", False)
                    or wp.device != q.device
                    or (not torch.is_inference_mode_enabled() and wp.is_inference())
                ):
                    with torch.inference_mode(False), torch.no_grad():
                        wp = torch.empty(1, device=q.device, dtype=torch.long)
                    state._write_pos = wp
                if used_static_buf and buf_s == 0:
                    wp.fill_(end_all - 1)
                    attn = cuda_static_kv_decode(q, buf_k, buf_v, wp, window_size=0)
                else:
                    wp.fill_(total_len - 1)
                    attn = cuda_static_kv_decode(q, k_all, v_all, wp, window_size=0)
            else:
                attn = self._sdpa(q, k_all, v_all, groups, attn_mask=None, is_causal=False)
        elif c.window_size == 1 and valid_batch is None:
            _, attn = self._expand_kv(k, v, groups)
        elif tracing and valid_batch is None and not left_padded:
            k_pos = torch.ones_like(k_all[0, 0, :, 0], dtype=torch.long).cumsum(0) - 1
            if fresh_state:
                q_pos = k_pos.unsqueeze(1)
            else:
                q_rel = torch.ones_like(q[0, 0, :, 0], dtype=torch.long).cumsum(0) - 1
                p_len = torch.ones_like(state.k_cache[0, 0, :, 0], dtype=torch.long).sum()
                q_pos = (q_rel + p_len).unsqueeze(1)
            allowed = k_pos.unsqueeze(0) <= q_pos
            if c.window_size is not None:
                allowed = allowed & ((q_pos - k_pos.unsqueeze(0)) < c.window_size)
            attn = self._sdpa(q, k_all, v_all, groups, attn_mask=allowed.unsqueeze(0).unsqueeze(0))
        elif c.window_size is not None and valid_batch is None and not left_padded and not tracing and T > max(c.window_size, 128):
            attn = self._swa_batched(q, k_all, v_all, c.window_size, past_len, groups)
        elif c.window_size is None and past_len > 0 and valid_batch is None and not left_padded and not tracing and T > 1 and T * total_len > 2_000_000:
            # Chunked GQA prefill when past_len > 0 to avoid huge [1, 1, T, total_len] bool masks.
            q_chunk = 1024
            attn_chunks: list[Tensor] = []
            for start in range(0, T, q_chunk):
                end = min(start + q_chunk, T)
                k_hi = past_len + end
                q_pos = torch.arange(past_len + start, past_len + end, device=x.device).unsqueeze(1)
                k_pos = torch.arange(k_hi, device=x.device).unsqueeze(0)
                local_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                attn_chunks.append(self._sdpa(q[:, :, start:end], k_all[:, :, :k_hi], v_all[:, :, :k_hi], groups, attn_mask=local_mask))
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
            attn = self._sdpa(q, k_all, v_all, groups, attn_mask=allowed.unsqueeze(1))
        if self.gate_proj is not None:
            attn = attn * _linear_fp32_guard(x, self.gate_proj).sigmoid().transpose(1, 2).unsqueeze(-1)
        attn_flat = attn.transpose(1, 2).flatten(-2)
        out = _linear_fp32_guard(attn_flat, self.o_proj)

        if used_static_buf:
            if c.window_size is not None:
                keep = max(0, c.window_size - 1)
                next_s = max(buf_s, end_all - keep) if keep else end_all
            else:
                next_s = 0
            next_k = buf_k[:, :, next_s:end_all]
            next_v = buf_v[:, :, next_s:end_all]
            state.count = state.count + T
            state._uniform_pos = (u_pos + T) if (u_pos is not None and not left_padded) else None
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
            state._uniform_pos = None
        else:
            step_t = (torch.ones_like(x[0, :, 0], dtype=torch.long).sum() if tracing else T)
            state.count = state.count + step_t
            state._uniform_pos = (u_pos + T) if (u_pos is not None and not left_padded) else None

        state.k_cache = next_k.to(state.k_cache.dtype)
        state.v_cache = next_v.to(state.v_cache.dtype)
        state._k_buf = None
        state._v_buf = None
        return out

    def forward(self, x: Tensor, state: AttentionState | None = None,
                return_aux: bool = False, *, write_weight=None, valid_mask=None,
                reset_mask: Tensor | None = None, flex_block_mask=None):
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
        if reset_mask is not None:
            if reset_mask.shape != (B, T):
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if strict else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                aux = self.last_aux = x.new_zeros(())
            return (x, state, aux) if return_aux else (x, state)

        if strict and not bool(torch.isfinite(x).all()):
            raise ValueError("Attention inputs must be finite")

        if reset_mask is not None and valid_mask is not None:
            reset_mask = reset_mask & valid_mask

        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            x = gather_time(x, order)
            if reset_mask is not None:
                reset_mask = gather_time(reset_mask, order)

        # Fallback: when valid_mask has heterogeneous active lengths across the batch with full KV cache,
        # step-level masking prevents inactive positions from polluting active keys in the same batch row.
        outputs = []
        with (stream_transaction() if strict else nullcontext()) as transaction:
            if supplied and transaction is not None:
                transaction.watch(state)
                if getattr(state, "_owner", None) is None:
                    self._bind_state(state)
            if reset_mask is not None:
                outputs.append(
                    self._reset_forward(
                        x, state, reset_mask, valid_mask, flex_block_mask=flex_block_mask,
                    )
                )
            elif valid_mask is not None and c.window_size is None:
                # For full GQA with heterogeneous row lengths, run row-masked causal attention so unused tail
                # tokens never enter another row's attended positions, and advance count strictly per row.
                out = self._masked_full_forward(x, state, valid_mask)
                outputs.append(out)
            else:
                fresh = not supplied
                for left, right, valid_batch, any_valid in mask_spans(valid_mask, T):
                    if not any_valid:
                        outputs.append(x.new_zeros((B, right - left, c.d_model)))
                        continue
                    outputs.append(self._span(x[:, left:right], state, valid_batch, fresh_state=fresh))
                    fresh = False
            y = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
            if order is not None:
                y = gather_time(y, order.argsort(dim=1))
            if strict and not bool(torch.isfinite(y).all()):
                raise ValueError("Attention layer produced non-finite output")
            if transaction is not None:
                transaction.watch_aux(self)
            aux = self.last_aux = y.new_zeros(())
        return (y, state, aux) if return_aux else (y, state)

    def _reset_forward(
        self,
        x: Tensor,
        state: AttentionState,
        reset_mask: Tensor,
        valid_mask: Tensor | None,
        *,
        flex_block_mask=None,
    ) -> Tensor:
        """Document-isolated causal GQA/SWA with per-document RoPE positions and KV cache resets."""
        c = self.cfg
        B, T, _ = x.shape
        q, k, v = self._qkv_proj(x)
        q = self._rms_head(q, self.q_norm)
        k = self._rms_head(k, self.k_norm)

        # Compute per-document RoPE positions: reset to 0 on every reset_mask=True boundary.
        t_idx = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        reset_pos = torch.where(reset_mask, t_idx, torch.full_like(t_idx, -1))
        last_reset, _ = reset_pos.cummax(dim=1)
        positions = torch.where(last_reset >= 0, t_idx - last_reset, state.count.unsqueeze(1) + t_idx)
        q, k = self.rope.apply(q, k, positions)

        if valid_mask is None:
            new_count = positions[:, -1] + 1
        else:
            n_valid = valid_mask.sum(dim=1)
            last_v = (n_valid - 1).clamp_min(0)
            last_pos_plus1 = positions.gather(1, last_v.unsqueeze(1)).squeeze(1) + 1
            new_count = torch.where(n_valid > 0, last_pos_plus1, state.count)

        past_len = state.k_cache.shape[2]
        cur_doc_id = reset_mask.to(torch.long).cumsum(dim=1)  # [B, T]
        cur_key_doc = cur_doc_id if valid_mask is None else cur_doc_id.masked_fill(~valid_mask, -1)
        if past_len > 0:
            past_idx = torch.arange(past_len, device=x.device, dtype=torch.long).unsqueeze(0)
            kept_start = (past_len - state.count.clamp(max=past_len)).unsqueeze(1)
            past_valid = past_idx >= kept_start
            past_doc_id = torch.where(
                past_valid,
                torch.zeros((B, past_len), device=x.device, dtype=torch.long),
                torch.full((B, past_len), -1, device=x.device, dtype=torch.long),
            )
            key_doc_id = torch.cat((past_doc_id, cur_key_doc), dim=1)
            k_all = torch.cat((state.k_cache.to(k.dtype), k), dim=2)
            v_all = torch.cat((state.v_cache.to(v.dtype), v), dim=2)
        else:
            key_doc_id = cur_key_doc
            k_all, v_all = k, v

        total_len = k_all.shape[2]
        groups = c.num_heads // c.num_kv_heads
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        capturing = (not torch.compiler.is_compiling()) and x.device.type == "cuda" and torch.cuda.is_current_stream_capturing()

        if (
            flex_block_mask is not None
            and _HAS_FLEX_ATTENTION
            and past_len == 0
            and valid_mask is None
            and c.window_size is None
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.shape[-1] in (16, 32, 64, 128, 256)
            and not tracing
        ):
            attn = _get_flex_attention()(
                q, k_all, v_all, block_mask=flex_block_mask, enable_gqa=(groups > 1),
            )
        elif T > 1 and not tracing and T * total_len > 2_000_000:
            q_chunk = 1024
            attn_chunks: list[Tensor] = []
            for start in range(0, T, q_chunk):
                end = min(start + q_chunk, T)
                k_lo = max(0, past_len + start - (c.window_size - 1)) if c.window_size is not None else 0
                k_hi = past_len + end
                q_pos = torch.arange(past_len + start, past_len + end, device=x.device).unsqueeze(1)
                k_pos = torch.arange(k_lo, k_hi, device=x.device).unsqueeze(0)
                allowed = k_pos <= q_pos
                if c.window_size is not None:
                    allowed = allowed & ((q_pos - k_pos) < c.window_size)
                same_doc = cur_doc_id[:, start:end].unsqueeze(2) == key_doc_id[:, k_lo:k_hi].unsqueeze(1)
                local_mask = allowed.unsqueeze(0) & same_doc
                if valid_mask is not None:
                    diag = (k_pos == q_pos).unsqueeze(0) & (~valid_mask[:, start:end].unsqueeze(-1))
                    local_mask = local_mask | diag
                attn_chunks.append(
                    self._sdpa(
                        q[:, :, start:end],
                        k_all[:, :, k_lo:k_hi],
                        v_all[:, :, k_lo:k_hi],
                        groups,
                        attn_mask=local_mask.unsqueeze(1),
                    )
                )
            attn = torch.cat(attn_chunks, dim=2)
        else:
            q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            allowed = k_pos <= q_pos
            if c.window_size is not None:
                allowed = allowed & ((q_pos - k_pos) < c.window_size)
            same_doc = cur_doc_id.unsqueeze(2) == key_doc_id.unsqueeze(1)
            mask = allowed.unsqueeze(0) & same_doc
            if valid_mask is not None:
                diag = (k_pos == q_pos).unsqueeze(0) & (~valid_mask.unsqueeze(-1))
                mask = mask | diag
            attn = self._sdpa(q, k_all, v_all, groups, attn_mask=mask.unsqueeze(1))

        if self.gate_proj is not None:
            attn = attn * _linear_fp32_guard(x, self.gate_proj).sigmoid().transpose(1, 2).unsqueeze(-1)
        attn_flat = attn.transpose(1, 2).flatten(-2)
        out = _linear_fp32_guard(attn_flat, self.o_proj)
        if valid_mask is not None:
            out = out.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        cap = max(0, c.window_size - 1) if c.window_size is not None else total_len
        if valid_mask is None:
            if (
                not tracing
                and not capturing
                and not torch.compiler.is_compiling()
                and not (is_fast_mode() and torch.is_grad_enabled())
            ):
                min_cnt, max_cnt = (int(v) for v in torch.stack((new_count.min(), new_count.max())).tolist())
                keep = min(cap, max_cnt)
                next_k = k_all[:, :, -keep:] if keep > 0 else k_all[:, :, :0]
                next_v = v_all[:, :, -keep:] if keep > 0 else v_all[:, :, :0]
                state._has_left_pad = min(cap, min_cnt) < keep
            else:
                keep = min(cap, total_len)
                next_k = k_all[:, :, -keep:] if keep > 0 else k_all[:, :, :0]
                next_v = v_all[:, :, -keep:] if keep > 0 else v_all[:, :, :0]
                state._has_left_pad = keep > 0
            state.k_cache = next_k.to(state.k_cache.dtype)
            state.v_cache = next_v.to(state.v_cache.dtype)
        else:
            # Compact only the active (final) document's valid keys right-aligned into k_cache/v_cache.
            final_doc_id = cur_doc_id[:, -1]
            active_mask = key_doc_id == final_doc_id.unsqueeze(1)
            act_counts = active_mask.sum(dim=1)
            rank_in_active = active_mask.to(torch.long).cumsum(dim=1) - 1
            if c.window_size is not None:
                drop = (act_counts - cap).clamp_min(0)
                keep_mask = active_mask & (rank_in_active >= drop.unsqueeze(1))
                kept_counts = act_counts.clamp(max=cap)
                local_rank = rank_in_active - drop.unsqueeze(1)
            else:
                keep_mask = active_mask
                kept_counts = act_counts
                local_rank = rank_in_active
            min_len, max_len = (int(v) for v in torch.stack((kept_counts.min(), kept_counts.max())).tolist())
            if max_len == 0:
                state.k_cache = state.k_cache[:, :, :0]
                state.v_cache = state.v_cache[:, :, :0]
                state._has_left_pad = False
            else:
                packed_k = k.new_zeros((B, c.num_kv_heads, max_len + 1, c.head_dim))
                packed_v = v.new_zeros((B, c.num_kv_heads, max_len + 1, c.head_dim))
                dst = torch.where(keep_mask, (max_len - kept_counts).unsqueeze(1) + local_rank, max_len)
                dst_exp = dst[:, None, :, None].expand(B, c.num_kv_heads, total_len, c.head_dim)
                packed_k.scatter_(2, dst_exp, k_all)
                packed_v.scatter_(2, dst_exp, v_all)
                state.k_cache = packed_k[:, :, :max_len].to(state.k_cache.dtype)
                state.v_cache = packed_v[:, :, :max_len].to(state.v_cache.dtype)
                state._has_left_pad = min_len < max_len

        state.count = new_count
        state._uniform_pos = None
        state._k_buf = None
        state._v_buf = None
        state._cow_shared = False
        return out

    def _masked_full_forward(self, x: Tensor, state: AttentionState, valid_mask: Tensor) -> Tensor:
        """Exact heterogeneous-length masked full GQA step preserving per-row invariance."""
        c = self.cfg
        B, T, _ = x.shape
        q, k, v = self._qkv_proj(x)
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

        attn = self._sdpa(q, k_all, v_all, groups, attn_mask=mask)
        if self.gate_proj is not None:
            attn = attn * _linear_fp32_guard(x, self.gate_proj).sigmoid().transpose(1, 2).unsqueeze(-1)
        attn_flat = attn.transpose(1, 2).flatten(-2)
        out = _linear_fp32_guard(attn_flat, self.o_proj)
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
        state._uniform_pos = None
        state._k_buf = None
        state._v_buf = None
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
        if self.cfg.gated:
            mods = (self.in_proj, self.out_proj)
        else:
            mods = (self.reduce, self.expand)
        tensors = [mods[0].weight, self.taps, mods[1].weight]
        for m in mods:
            if m.bias is not None:
                tensors.append(m.bias)
        c = self.cfg
        config = (
            c.d_model,
            c.lags,
            c.rank,
            c.gated,
            c.include_current,
            c.bias,
        )
        return config, tuple(tensor_stamp(t) for t in tensors)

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
        if not torch.compiler.is_compiling():
            self._bind_state(state)
        return state

    def forward(self, x: Tensor, state: LocalState | None = None,
                return_aux: bool = False, *, write_weight=None, valid_mask=None,
                reset_mask: Tensor | None = None):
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
        if reset_mask is not None:
            if reset_mask.shape != (B, T):
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if strict else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                aux = self.last_aux = x.new_zeros(())
            return (x, state, aux) if return_aux else (x, state)
        if strict and not bool(torch.isfinite(x).all()):
            raise ValueError("Local layer inputs must be finite")

        if reset_mask is not None and valid_mask is not None:
            reset_mask = reset_mask & valid_mask

        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            x = gather_time(x, order)
            if reset_mask is not None:
                reset_mask = gather_time(reset_mask, order)

        if self.cfg.gated:
            b_gate, c_gate, raw = _linear_fp32_guard(x, self.in_proj).chunk(3, dim=-1)
            seq = b_gate * raw
        else:
            seq = _linear_fp32_guard(x, self.reduce)
            c_gate = None

        columns = []
        taps = self.taps.to(seq.dtype)
        conv_taps = taps if self.cfg.include_current else taps.flip(0)
        conv_w = conv_taps.T.unsqueeze(1)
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
                    if reset_mask is None:
                        if self.cfg.include_current:
                            conv_in = past.transpose(1, 2)
                            mixed = F.conv1d(conv_in, conv_w, groups=self.width).transpose(1, 2)
                        else:
                            conv_in = past[:, :-1].transpose(1, 2)
                            mixed = F.conv1d(conv_in, conv_w, groups=self.width).transpose(1, 2)
                        tail = past[:, -hlen:].to(hist.dtype) if hlen > 0 else hist[:, :0]
                        if valid is None:
                            hist = tail
                            step_len = (
                                torch.ones_like(current[0, :, 0], dtype=torch.long).sum()
                                if (torch.jit.is_tracing() or torch.onnx.is_in_onnx_export())
                                else span_len
                            )
                            count = count + step_len
                        else:
                            hist = torch.where(valid[:, None, None], tail, hist)
                            count = count + span_len * valid.to(count.dtype)
                            mixed = mixed.masked_fill(~valid[:, None, None], 0)
                    else:
                        span_reset = reset_mask[:, left:right]
                        cur_doc = span_reset.to(torch.long).cumsum(dim=1)
                        if hlen > 0:
                            h_idx = torch.arange(hlen, device=x.device, dtype=torch.long).unsqueeze(0)
                            h_valid = h_idx >= (hlen - count.clamp(max=hlen)).unsqueeze(1)
                            hist_doc = torch.where(
                                h_valid,
                                torch.zeros((B, hlen), device=x.device, dtype=torch.long),
                                torch.full((B, hlen), -1, device=x.device, dtype=torch.long),
                            )
                            all_doc = torch.cat((hist_doc, cur_doc), dim=1)
                        else:
                            all_doc = cur_doc
                        mixed = torch.zeros_like(current)
                        for j in range(self.cfg.lags):
                            same_j = all_doc[:, j : j + span_len] == cur_doc
                            mixed = mixed + past[:, j : j + span_len] * same_j.unsqueeze(-1).to(current.dtype) * conv_taps[j]
                        if hlen > 0:
                            tail = past[:, -hlen:]
                            tail_doc = all_doc[:, -hlen:]
                            final_doc = cur_doc[:, -1:]
                            next_hist = tail.masked_fill((tail_doc != final_doc).unsqueeze(-1), 0).to(hist.dtype)
                        else:
                            next_hist = hist[:, :0]
                        t_idx = torch.arange(span_len, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, span_len)
                        r_pos = torch.where(span_reset, t_idx, torch.full_like(t_idx, -1))
                        last_r = r_pos.max(dim=1).values
                        new_count = torch.where(last_r >= 0, span_len - last_r, count + span_len)
                        if valid is None:
                            hist = next_hist
                            count = new_count
                        else:
                            hist = torch.where(valid[:, None, None], next_hist, hist)
                            count = torch.where(valid, new_count, count)
                            mixed = mixed.masked_fill(~valid[:, None, None], 0)
                else:
                    mixed = torch.zeros_like(current)
                columns.append(mixed)
            out = torch.cat(columns, dim=1) if len(columns) > 1 else columns[0]
            if c_gate is not None:
                out = _linear_fp32_guard(out * c_gate, self.out_proj)
                if valid_mask is not None:
                    out = out.masked_fill(~valid_mask.unsqueeze(-1), 0)
            else:
                out = _linear_fp32_guard(out, self.expand)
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
