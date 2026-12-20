"""A causal language model with modular SHRF, SHRF-Omega, Attention, Local, Episodic, MoE, and Ponder blocks."""

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import Any
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import _snapshot
from ._cuda_ops import cuda_fp16_gemm_faster
from ._stream import (
    fast_mode,
    hoisted_mask_plan,
    is_fast_mode,
    normalize_mask,
    stream_transaction,
    tensor_stamp,
)
from .attention import (
    _HAS_TRITON,
    AttentionConfig,
    AttentionLayer,
    LocalConfig,
    build_doc_block_mask,
)
from .cache import RecurrentCache, _memory_state
from .config import SHRFConfig
from .delta import SHRFDeltaConfig, SHRFDeltaLayer
from .episodic import EpisodicTier
from .integration import LlamaSHRFBlock, RMSNorm, SwiGLUMoE
from .layer import SHRFLayer
from .multimodal import UniversalInputAdapter, UniversalModalityConfig

_UNSET = object()

_LAYER_ALIASES = {
    "shrf": "shrf",
    "omega": "omega",
    "gqa": "gqa",
    "attention": "gqa",
    "swa": "swa",
    "sliding": "swa",
    "local": "local",
    "gated_local": "gated_local",
}


def omega_v2_defaults(width: int) -> dict[str, Any]:
    """Return canonical SHRFDeltaConfig overrides for omega_v2 / foundation / universal presets."""
    r_k = 12 if width >= 32 else max(4, width - (width % 2))
    d_v = 16 if width >= 32 else max(4, width)
    return {
        "sem_heads": 2,
        "assoc_heads": 2,
        "assoc_slots": 16,
        "assoc_top_k": 2,
        "r_key": r_k,
        "d_value": d_v,
        "use_rope": True,
        "surprise_gate": True,
        "use_short_conv": True,
        "use_output_norm": True,
        "assoc_decay": False,
        "decay_bias_range": (-2.0, 5.5),
    }


def omega_v3_defaults(
    width: int,
    *,
    randomized_routing: bool = False,
    dual_hash_routing: bool = False,
) -> dict[str, Any]:
    """Return scalable SHRFDeltaConfig overrides for omega_v3 / hybrid_v3 presets."""
    if width >= 256:
        r_k, d_v = 64, 64
    elif width >= 64:
        r_k = 32 if width >= 128 else 16
        d_v = 32 if width >= 128 else 16
    else:
        r_k = 12 if width >= 32 else max(4, width - (width % 2))
        d_v = 16 if width >= 32 else max(4, width)
    return {
        "sem_heads": max(2, width // 128),
        "assoc_heads": max(1, width // 256),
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
        "randomized_routing": bool(randomized_routing),
        "dual_hash_routing": bool(dual_hash_routing),
    }


def omega_v4_defaults(
    width: int,
    *,
    randomized_routing: bool = False,
    dual_hash_routing: bool = False,
) -> dict[str, Any]:
    """Return SHRF-v4 SHRFDeltaConfig overrides (log-space decay, SiLU gate, norm surprise, DeltaProduct)."""
    base = omega_v3_defaults(
        width,
        randomized_routing=randomized_routing,
        dual_hash_routing=dual_hash_routing,
    )
    base.update({
        "decay_mode": "log_space",
        "output_gate_act": "silu",
        "surprise_mode": "norm",
        "conv_all_proj": True,
        "n_householder": 2,
        "aux_loss_free_balance": True,
    })
    return base


def resolve_layer_types(layer_types: Sequence[str] | str | None, layers: int,
                        memory_mode: str = "shrf") -> tuple[str, ...]:
    """Resolve a preset string or per-layer list into normalized block types."""
    if layers < 1:
        raise ValueError("Decoder layers must be positive")
    if layer_types is None:
        return (memory_mode,) * layers
    if isinstance(layer_types, str):
        key = layer_types.lower()
        if key in _LAYER_ALIASES:
            return (_LAYER_ALIASES[key],) * layers
        if key in ("omega_v2", "omega_v3", "omega_v4"):
            return ("omega",) * layers
        if key in ("hybrid", "hybrid_4_1", "hybrid_v3", "hybrid_v4"):
            if layers == 1:
                return ("omega",)
            return tuple("gqa" if (i + 1) % 4 == 0 or (layers < 4 and i == layers - 1) else "omega"
                         for i in range(layers))
        if key == "hybrid_8_1":
            if layers == 1:
                return ("omega",)
            return tuple("gqa" if (i + 1) % 8 == 0 or (layers < 8 and i == layers - 1) else "omega"
                         for i in range(layers))
        if key in ("hybrid_swa", "foundation", "universal"):
            if layers == 1:
                return ("omega",)
            result = []
            for i in range(layers):
                if (i + 1) % 4 == 0 or (layers < 4 and i == layers - 1):
                    result.append("gqa")
                elif (i + 1) % 2 == 0:
                    result.append("swa")
                else:
                    result.append("omega")
            return tuple(result)
        if key == "lfm_hybrid":
            pattern = ("gated_local", "omega", "swa", "gqa")
            return tuple(pattern[i % len(pattern)] for i in range(layers))
        raise ValueError(f"Unknown layer_types preset {layer_types!r}")
    if len(layer_types) != layers:
        raise ValueError(f"Expected {layers} entries in layer_types, got {len(layer_types)}")
    resolved = []
    for item in layer_types:
        if not isinstance(item, str) or item.lower() not in _LAYER_ALIASES:
            raise ValueError(f"Unsupported block type {item!r}")
        resolved.append(_LAYER_ALIASES[item.lower()])
    return tuple(resolved)


def _resolve_gemm_dtype(a: Tensor, b: Tensor) -> torch.dtype:
    device_type = a.device.type
    if torch.is_autocast_enabled(device_type):
        amp_dtype = torch.get_autocast_dtype(device_type)
        if (
            device_type == "cuda"
            and amp_dtype == torch.float16
            and a.dtype == torch.float32
            and b.dtype == torch.float32
            and a.shape[0] > 1
            and not cuda_fp16_gemm_faster(a.device)
        ):
            return torch.float32
        return amp_dtype
    if a.dtype != b.dtype:
        return torch.promote_types(a.dtype, b.dtype)
    return a.dtype


def _effective_chunk_tokens(chunk_tokens: int, vocab_size: int, max_elems: int = 8 * 1024 * 1024) -> int:
    """Cap per-chunk [C, V] logits buffer to fit VRAM cleanly even for 128k+ vocabularies."""
    return min(chunk_tokens, max(64, max_elems // max(1, vocab_size)))


def _vram_aware_max_elems(device: torch.device) -> int:
    if device.type == "cuda":
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if total_gb >= 32.0:
            return 128 * 1024 * 1024
        if total_gb >= 14.0:
            return 64 * 1024 * 1024
    return 8 * 1024 * 1024


def _ce_fwd_chunk_eager(logits_raw: Tensor, targets: Tensor, ignore_index: int) -> Tensor:
    return F.cross_entropy(logits_raw.float(), targets, ignore_index=ignore_index, reduction="sum")


def _ce_bwd_chunk_eager(logits_raw: Tensor, safe_t: Tensor, tok_w_norm: Tensor) -> Tensor:
    lf = logits_raw.float()
    probs = torch.softmax(lf, dim=-1)
    target_mask = torch.arange(lf.shape[-1], device=lf.device).unsqueeze(0) == safe_t.unsqueeze(1)
    return ((probs - target_mask.to(lf.dtype)) * tok_w_norm).to(logits_raw.dtype)


_CE_FWD_COMPILED = None
_CE_BWD_COMPILED = None


def _get_ce_compiled():
    global _CE_FWD_COMPILED, _CE_BWD_COMPILED
    if _CE_FWD_COMPILED is None:
        _CE_FWD_COMPILED = torch.compile(_ce_fwd_chunk_eager, dynamic=True)
        _CE_BWD_COMPILED = torch.compile(_ce_bwd_chunk_eager, dynamic=True)
    return _CE_FWD_COMPILED, _CE_BWD_COMPILED


class _ChunkedCrossEntropyFn(torch.autograd.Function):
    """O(chunk_tokens * V) exact cross-entropy forward & backward with zero [N, V] retention."""

    @staticmethod
    def forward(
        ctx,
        flat_h: Tensor,
        weight: Tensor,
        flat_t: Tensor,
        flat_w: Tensor | None,
        ignore_index: int,
        chunk_tokens: int,
        reduction: str,
    ) -> Tensor:
        gemm_dtype = _resolve_gemm_dtype(flat_h, weight)
        acc_dtype = torch.float64 if gemm_dtype == torch.float64 else torch.float32
        n_tok = flat_h.shape[0]
        eff_chunk = _effective_chunk_tokens(
            chunk_tokens, weight.shape[0], max_elems=_vram_aware_max_elems(flat_h.device),
        )
        use_fused_ce = (
            _HAS_TRITON
            and flat_h.is_cuda
            and acc_dtype == torch.float32
            and flat_w is None
            and not torch.compiler.is_compiling()
        )
        ce_fwd_fn = _get_ce_compiled()[0] if use_fused_ce else None
        with torch.no_grad():
            w_mm = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
            valid = flat_t != ignore_index
            total_loss = torch.zeros((), device=flat_h.device, dtype=acc_dtype)
            for start in range(0, n_tok, eff_chunk):
                end = min(start + eff_chunk, n_tok)
                h_c = flat_h[start:end]
                h_mm = h_c if h_c.dtype == gemm_dtype else h_c.to(gemm_dtype)
                t_c = flat_t[start:end]
                if ce_fwd_fn is not None:
                    logits_raw = F.linear(h_mm, w_mm)
                    total_loss = total_loss + ce_fwd_fn(logits_raw, t_c, ignore_index)
                    del logits_raw
                    continue
                logits = F.linear(h_mm, w_mm).to(acc_dtype)
                if flat_w is None:
                    total_loss = total_loss + F.cross_entropy(
                        logits, t_c, ignore_index=ignore_index, reduction="sum",
                    )
                else:
                    v_c = valid[start:end]
                    safe_t = t_c.masked_fill(~v_c, 0)
                    ce = F.cross_entropy(logits, safe_t, reduction="none") * v_c.to(acc_dtype)
                    total_loss = total_loss + (ce * flat_w[start:end].to(acc_dtype)).sum()
                del logits

            if reduction == "sum":
                inv_denom = torch.ones((), device=flat_h.device, dtype=acc_dtype)
                loss = total_loss
            elif flat_w is not None:
                w_sum = (flat_w.to(acc_dtype) * valid.to(acc_dtype)).sum()
                inv_denom = valid.any().to(acc_dtype) / w_sum.clamp_min(1e-8)
                loss = total_loss * inv_denom
            else:
                v_sum = valid.to(acc_dtype).sum()
                inv_denom = (v_sum > 0).to(acc_dtype) / v_sum.clamp_min(1.0)
                loss = total_loss * inv_denom

        ctx.save_for_backward(flat_h, weight, flat_t, flat_w, inv_denom, loss)
        ctx.ignore_index = ignore_index
        ctx.chunk_tokens = eff_chunk
        ctx.reduction = reduction
        ctx.gemm_dtype = gemm_dtype
        ctx.acc_dtype = acc_dtype
        return loss

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        flat_h, weight, flat_t, flat_w, inv_denom, loss_val = ctx.saved_tensors
        need_h, need_w, _, need_tw = ctx.needs_input_grad[:4]
        if not (need_h or need_w or need_tw):
            return None, None, None, None, None, None, None

        gemm_dtype = ctx.gemm_dtype
        acc_dtype = ctx.acc_dtype
        n_tok = flat_h.shape[0]
        w_mm = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
        grad_h = torch.empty_like(flat_h) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_tw = torch.zeros_like(flat_w) if (need_tw and flat_w is not None) else None

        valid = flat_t != ctx.ignore_index
        g_out = grad_output.to(acc_dtype)
        g_scale = g_out * inv_denom
        w_clamped = (
            (flat_w.to(acc_dtype) * valid.to(acc_dtype)).sum() <= 1e-8
            if (need_tw and flat_w is not None and ctx.reduction == "mean")
            else None
        )
        if flat_w is not None:
            global_w_max = (flat_w.to(acc_dtype) * valid.to(acc_dtype)).abs().amax()
            global_w_scale = torch.where(global_w_max > 0, global_w_max, torch.ones_like(global_w_max))
        else:
            global_w_scale = None
        # Keep unscaled FP16 grad_w accumulation safely below 65504 even for huge N without
        # allocating an extra [V, D] FP32 buffer.
        w_accum_div = float(max(1.0, n_tok / 4096.0)) if (grad_w is not None and grad_w.dtype == torch.float16) else 1.0

        use_fused_ce_bwd = (
            _HAS_TRITON
            and flat_h.is_cuda
            and acc_dtype == torch.float32
            and grad_tw is None
            and not torch.compiler.is_compiling()
        )
        ce_bwd_fn = _get_ce_compiled()[1] if use_fused_ce_bwd else None

        for start in range(0, n_tok, ctx.chunk_tokens):
            end = min(start + ctx.chunk_tokens, n_tok)
            c_len = end - start
            h_c = flat_h[start:end]
            h_mm = h_c if h_c.dtype == gemm_dtype else h_c.to(gemm_dtype)
            t_c = flat_t[start:end]
            v_c = valid[start:end]
            safe_t = t_c.masked_fill(~v_c, 0)
            # Factor g_scale (and per-chunk token weight scale) OUTSIDE the FP16 cast/GEMM
            # so dlogits stays in [-1, 1]: prevents large-N FP16 underflow and GradScaler overflow.
            if flat_w is None:
                tok_w_norm = v_c.to(acc_dtype).unsqueeze(-1)
                chunk_scale = None
                post_scale = g_scale
            else:
                tok_w = v_c.to(acc_dtype) * flat_w[start:end].to(acc_dtype)
                tok_w_max = tok_w.abs().amax()
                chunk_scale = torch.where(tok_w_max > 0, tok_w_max, torch.ones_like(tok_w_max))
                tok_w_norm = (tok_w / chunk_scale).unsqueeze(-1)
                post_scale = g_scale * chunk_scale

            if ce_bwd_fn is not None:
                logits_raw = F.linear(h_mm, w_mm)
                dlogits_mm = ce_bwd_fn(logits_raw, safe_t, tok_w_norm)
                del logits_raw
            else:
                logits = F.linear(h_mm, w_mm).to(acc_dtype)
                row_idx = torch.arange(c_len, device=logits.device)
                logits.sub_(logits.amax(dim=-1, keepdim=True))
                if grad_tw is not None:
                    target_shifted = logits[row_idx, safe_t]
                logits.exp_()
                sum_exp = logits.sum(dim=-1, keepdim=True)
                if grad_tw is not None:
                    ce_c = sum_exp.squeeze(-1).log() - target_shifted
                    if ctx.reduction == "sum":
                        grad_tw[start:end] = (g_out * ce_c * v_c.to(acc_dtype)).to(flat_w.dtype)
                    else:
                        eff_ce = torch.where(w_clamped, ce_c, ce_c - loss_val)
                        grad_tw[start:end] = (g_scale * eff_ce * v_c.to(acc_dtype)).to(flat_w.dtype)
                logits.div_(sum_exp)
                logits[row_idx, safe_t] -= 1.0
                logits.mul_(tok_w_norm)
                dlogits_mm = logits if logits.dtype == gemm_dtype else logits.to(gemm_dtype)
                del logits
            if grad_h is not None:
                gh_c = torch.mm(dlogits_mm, w_mm).to(acc_dtype) * post_scale
                grad_h[start:end] = gh_c if gh_c.dtype == flat_h.dtype else gh_c.to(flat_h.dtype)
            if grad_w is not None:
                if chunk_scale is not None or w_accum_div != 1.0:
                    h_scale = (chunk_scale / global_w_scale) if chunk_scale is not None else 1.0
                    h_w = (h_c.to(acc_dtype) * (h_scale / w_accum_div)).to(gemm_dtype)
                else:
                    h_w = h_mm
                if grad_w.dtype == gemm_dtype:
                    grad_w.addmm_(dlogits_mm.T, h_w)
                else:
                    grad_w.add_(torch.mm(dlogits_mm.T, h_w))
            del dlogits_mm

        if grad_w is not None:
            final_w_scale = g_scale if global_w_scale is None else (g_scale * global_w_scale)
            if w_accum_div != 1.0:
                final_w_scale = final_w_scale * w_accum_div
            if grad_w.dtype == acc_dtype:
                grad_w.mul_(final_w_scale)
            else:
                # Row-strip scale in acc_dtype to preserve FP32 precision with O(strip * D) VRAM.
                strip = 4096
                for v_start in range(0, grad_w.shape[0], strip):
                    v_end = min(v_start + strip, grad_w.shape[0])
                    grad_w[v_start:v_end] = (
                        grad_w[v_start:v_end].to(acc_dtype) * final_w_scale
                    ).to(grad_w.dtype)

        return grad_h, grad_w, None, grad_tw, None, None, None


def chunked_cross_entropy(hidden: Tensor, weight: Tensor, targets: Tensor, *,
                          ignore_index: int = -100, chunk_tokens: int = 512,
                          token_weights: Tensor | None = None,
                          reduction: str = "mean") -> Tensor:
    """Memory-bounded O(chunk_tokens * V) exact cross-entropy over large vocabularies."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    if flat_h.shape[0] != flat_t.shape[0]:
        raise ValueError("Hidden states and targets must have matching batch*time length")
    flat_w = None if token_weights is None else token_weights.reshape(-1)
    if flat_h.shape[0] == 0:
        zero = (flat_h * 0.0).sum().float() + (weight * 0.0).sum().float()
        if flat_w is not None:
            zero = zero + (flat_w * 0.0).sum().float()
        return zero
    return _ChunkedCrossEntropyFn.apply(
        flat_h, weight, flat_t, flat_w, ignore_index, chunk_tokens, reduction,
    )


class _ChunkedKLDivergenceFn(torch.autograd.Function):
    """O(chunk_tokens * V) exact forward KL(teacher || student) with zero [N, V] retention."""

    @staticmethod
    def forward(
        ctx,
        flat_s: Tensor,
        student_weight: Tensor,
        flat_t: Tensor,
        teacher_weight: Tensor,
        flat_m: Tensor | None,
        temperature: float,
        chunk_tokens: int,
    ) -> Tensor:
        s_gemm = _resolve_gemm_dtype(flat_s, student_weight)
        t_gemm = _resolve_gemm_dtype(flat_t, teacher_weight)
        acc_dtype = torch.float64 if (s_gemm == torch.float64 or t_gemm == torch.float64) else torch.float32
        inv_temp = 1.0 / temperature
        n_tok = flat_s.shape[0]
        eff_chunk = _effective_chunk_tokens(chunk_tokens, student_weight.shape[0], max_elems=4 * 1024 * 1024)
        with torch.no_grad():
            sw_mm = student_weight if student_weight.dtype == s_gemm else student_weight.to(s_gemm)
            tw_mm = teacher_weight if teacher_weight.dtype == t_gemm else teacher_weight.to(t_gemm)
            total_kl = torch.zeros((), device=flat_s.device, dtype=acc_dtype)
            for start in range(0, n_tok, eff_chunk):
                end = min(start + eff_chunk, n_tok)
                s_c = flat_s[start:end]
                t_c = flat_t[start:end]
                s_mm = s_c if s_c.dtype == s_gemm else s_c.to(s_gemm)
                t_mm = t_c if t_c.dtype == t_gemm else t_c.to(t_gemm)
                s_logp = F.log_softmax(F.linear(s_mm, sw_mm).to(acc_dtype) * inv_temp, dim=-1)
                t_logp = F.log_softmax(F.linear(t_mm, tw_mm).to(acc_dtype) * inv_temp, dim=-1)
                if flat_m is None:
                    total_kl = total_kl + F.kl_div(s_logp, t_logp, reduction="sum", log_target=True)
                else:
                    m_c = flat_m[start:end].to(acc_dtype).unsqueeze(-1)
                    total_kl = total_kl + (F.kl_div(s_logp, t_logp, reduction="none", log_target=True) * m_c).sum()
                del s_logp, t_logp

            if flat_m is None:
                inv_denom = torch.full((), 1.0 / n_tok, device=flat_s.device, dtype=acc_dtype)
            else:
                m_sum = flat_m.to(acc_dtype).sum()
                inv_denom = (m_sum > 0).to(acc_dtype) / m_sum.clamp_min(1.0)
            loss = total_kl * inv_denom * (temperature * temperature)

        ctx.save_for_backward(flat_s, student_weight, flat_t, teacher_weight, flat_m, inv_denom)
        ctx.temperature = temperature
        ctx.chunk_tokens = eff_chunk
        ctx.s_gemm = s_gemm
        ctx.t_gemm = t_gemm
        ctx.acc_dtype = acc_dtype
        return loss

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        flat_s, student_weight, flat_t, teacher_weight, flat_m, inv_denom = ctx.saved_tensors
        need_sh, need_sw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_sh or need_sw):
            return None, None, None, None, None, None, None

        s_gemm = ctx.s_gemm
        t_gemm = ctx.t_gemm
        acc_dtype = ctx.acc_dtype
        inv_temp = 1.0 / ctx.temperature
        n_tok = flat_s.shape[0]
        sw_mm = student_weight if student_weight.dtype == s_gemm else student_weight.to(s_gemm)
        tw_mm = teacher_weight if teacher_weight.dtype == t_gemm else teacher_weight.to(t_gemm)
        grad_sh = torch.empty_like(flat_s) if need_sh else None
        grad_sw = torch.zeros_like(student_weight) if need_sw else None
        # d(T^2 * KL(p_t || p_s)) / d(z_s) = T * (p_s - p_t)
        g_scale = grad_output.to(acc_dtype) * ctx.temperature * inv_denom
        w_accum_div = float(max(1.0, n_tok / 4096.0)) if (grad_sw is not None and grad_sw.dtype == torch.float16) else 1.0
        use_kl_rescaling = s_gemm == torch.float16
        w_ref_scale = (
            torch.zeros((), device=flat_s.device, dtype=acc_dtype)
            if (use_kl_rescaling and grad_sw is not None)
            else None
        )

        for start in range(0, n_tok, ctx.chunk_tokens):
            end = min(start + ctx.chunk_tokens, n_tok)
            s_c = flat_s[start:end]
            t_c = flat_t[start:end]
            s_mm = s_c if s_c.dtype == s_gemm else s_c.to(s_gemm)
            t_mm = t_c if t_c.dtype == t_gemm else t_c.to(t_gemm)

            s_buf = F.linear(s_mm, sw_mm).to(acc_dtype)
            s_buf.mul_(inv_temp)
            s_buf.sub_(s_buf.amax(dim=-1, keepdim=True))
            s_buf.exp_()
            s_buf.div_(s_buf.sum(dim=-1, keepdim=True))

            t_buf = F.linear(t_mm, tw_mm).to(acc_dtype)
            t_buf.mul_(inv_temp)
            t_buf.sub_(t_buf.amax(dim=-1, keepdim=True))
            t_buf.exp_()
            t_buf.div_(t_buf.sum(dim=-1, keepdim=True))

            s_buf.sub_(t_buf)
            del t_buf
            if flat_m is not None:
                s_buf.mul_(flat_m[start:end].to(acc_dtype).unsqueeze(-1))

            # Factor g_scale (and for FP16, per-chunk amax of p_s - p_t, which is O(1/(V*T)) and
            # otherwise falls into FP16 subnormals for large vocabularies) outside the FP16 cast/GEMM.
            if use_kl_rescaling:
                buf_max = s_buf.abs().amax()
                kl_scale = torch.where(buf_max > 0, buf_max, torch.ones_like(buf_max))
                s_buf.div_(kl_scale)
                dlogits_mm = s_buf.to(s_gemm)
                sh_scale = g_scale * kl_scale
            else:
                buf_max = None
                dlogits_mm = s_buf if s_buf.dtype == s_gemm else s_buf.to(s_gemm)
                sh_scale = g_scale
            del s_buf
            if grad_sh is not None:
                gsh_c = torch.mm(dlogits_mm, sw_mm).to(acc_dtype) * sh_scale
                grad_sh[start:end] = gsh_c if gsh_c.dtype == flat_s.dtype else gsh_c.to(flat_s.dtype)
            if grad_sw is not None:
                if w_ref_scale is not None and buf_max is not None:
                    is_first_active = (w_ref_scale == 0) & (buf_max > 0)
                    w_ref_scale = torch.where(is_first_active, buf_max, w_ref_scale)
                    safe_ref = torch.where(w_ref_scale > 0, w_ref_scale, torch.ones_like(w_ref_scale))
                    ratio = torch.where(buf_max > 0, buf_max / safe_ref, torch.zeros_like(buf_max))
                    s_w = (s_c.to(acc_dtype) * (ratio / w_accum_div)).to(s_gemm)
                elif w_accum_div != 1.0:
                    s_w = (s_c.to(acc_dtype) / w_accum_div).to(s_gemm)
                else:
                    s_w = s_mm
                if grad_sw.dtype == s_gemm:
                    grad_sw.addmm_(dlogits_mm.T, s_w)
                else:
                    grad_sw.add_(torch.mm(dlogits_mm.T, s_w))
            del dlogits_mm

        if grad_sw is not None:
            final_sw_scale = g_scale if w_ref_scale is None else (g_scale * w_ref_scale)
            if w_accum_div != 1.0:
                final_sw_scale = final_sw_scale * w_accum_div
            if grad_sw.dtype == acc_dtype:
                grad_sw.mul_(final_sw_scale)
            else:
                strip = 4096
                for v_start in range(0, grad_sw.shape[0], strip):
                    v_end = min(v_start + strip, grad_sw.shape[0])
                    grad_sw[v_start:v_end] = (
                        grad_sw[v_start:v_end].to(acc_dtype) * final_sw_scale
                    ).to(grad_sw.dtype)

        return grad_sh, grad_sw, None, None, None, None, None


def chunked_kl_divergence(
    student_hidden: Tensor,
    student_weight: Tensor,
    teacher_hidden: Tensor,
    teacher_weight: Tensor,
    *,
    mask: Tensor | None = None,
    temperature: float = 1.0,
    chunk_tokens: int = 256,
) -> Tensor:
    """Memory-bounded O(chunk_tokens * V) exact forward KL(teacher || student) over 128k+ vocabularies."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    flat_s = student_hidden.reshape(-1, student_hidden.shape[-1])
    flat_t = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    if flat_s.shape[0] != flat_t.shape[0]:
        raise ValueError("Student and teacher hidden states must have matching token counts")
    flat_m = None if mask is None else mask.reshape(-1).bool()
    if flat_s.shape[0] == 0:
        return (flat_s * 0.0).sum().float() + (student_weight * 0.0).sum().float()
    return _ChunkedKLDivergenceFn.apply(
        flat_s, student_weight, flat_t.detach(), teacher_weight.detach(),
        flat_m, float(temperature), chunk_tokens,
    )


class EpisodicBridge(nn.Module):
    """Differentiable bounded-memory causal bridge coupling hidden states to EpisodicTier."""

    def __init__(self, width: int, ep_dim: int = 64, top_k: int = 2,
                 tau: float = 0.1, write_threshold: float = 0.5,
                 block_size: int = 128, carry_top_k: int = 16, max_carry: int = 128):
        super().__init__()
        self.ep_dim = ep_dim
        self.top_k = top_k
        self.tau = tau
        self.write_threshold = write_threshold
        self.block_size = block_size
        self.carry_top_k = carry_top_k
        self.max_carry = max_carry
        self.ep_q = nn.Linear(width, ep_dim, bias=False)
        self.ep_k = nn.Linear(width, ep_dim, bias=False)
        self.ep_v = nn.Linear(width, ep_dim, bias=False)
        self.ep_wgate = nn.Linear(width, 1)
        self.ep_rgate = nn.Linear(width, 1)
        nn.init.constant_(self.ep_rgate.bias, -2.0)
        self.ep_out = nn.Linear(ep_dim, width, bias=False)
        nn.init.normal_(self.ep_out.weight, std=1e-3)

    def _export_batched_banks(
        self,
        batch: int,
        episodic: EpisodicTier | None,
        row_episodic: Sequence[EpisodicTier] | None,
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, int]:
        global_k = global_v = None
        if episodic is not None and len(episodic) > 0:
            gk, gv = episodic.export_bank(self.ep_dim, self.ep_dim, device=device, dtype=torch.float32)
            if gk.shape[0] > 0:
                global_k = F.normalize(gk, dim=-1, eps=1e-6)
                global_v = gv

        row_k = row_v = row_valid = None
        if row_episodic is not None and len(row_episodic) == batch:
            exported = []
            for tier in row_episodic:
                # Sequence-tagged neural keys have shape [N, ep_dim + 2] so identical keys never
                # collapse into a single revision; fall back to untagged [N, ep_dim] for legacy snapshots.
                rk, rv = tier.export_bank(self.ep_dim + 2, self.ep_dim, device=device, dtype=torch.float32)
                if rk.shape[0] > 0:
                    rk = rk[:, : self.ep_dim]
                else:
                    rk, rv = tier.export_bank(self.ep_dim, self.ep_dim, device=device, dtype=torch.float32)
                exported.append((rk, rv))
            max_n = max((rk.shape[0] for rk, _ in exported), default=0)
            if max_n > 0:
                row_k = torch.zeros((batch, max_n, self.ep_dim), device=device, dtype=torch.float32)
                row_v = torch.zeros((batch, max_n, self.ep_dim), device=device, dtype=torch.float32)
                row_valid = torch.zeros((batch, max_n), device=device, dtype=torch.bool)
                for b, (rk, rv) in enumerate(exported):
                    n_b = rk.shape[0]
                    if n_b > 0:
                        row_k[b, :n_b] = F.normalize(rk, dim=-1, eps=1e-6)
                        row_v[b, :n_b] = rv
                        row_valid[b, :n_b] = True

        if global_k is None and row_k is None:
            return None, None, None, 0
        if global_k is not None and row_k is None:
            n_g = global_k.shape[0]
            return (
                global_k.unsqueeze(0).expand(batch, -1, -1),
                global_v.unsqueeze(0).expand(batch, -1, -1),
                torch.ones((batch, n_g), device=device, dtype=torch.bool),
                n_g,
            )
        if global_k is None:
            return row_k, row_v, row_valid, 0
        n_g = global_k.shape[0]
        return (
            torch.cat((global_k.unsqueeze(0).expand(batch, -1, -1), row_k), dim=1),
            torch.cat((global_v.unsqueeze(0).expand(batch, -1, -1), row_v), dim=1),
            torch.cat((torch.ones((batch, n_g), device=device, dtype=torch.bool), row_valid), dim=1),
            n_g,
        )

    def _attend_chunk(
        self,
        q_c: Tensor,
        k_c: Tensor,
        v_c: Tensor,
        w_c: Tensor,
        mask_c: Tensor | None,
        bank_k: Tensor | None,
        bank_v: Tensor | None,
        bank_valid: Tensor | None,
        carry_k: Tensor | None,
        carry_v: Tensor | None,
        carry_valid: Tensor | None,
        doc_c: Tensor | None = None,
        carry_doc: Tensor | None = None,
        *,
        n_global: int = 0,
        cap: int | None = None,
        prior_writes: Tensor | None = None,
    ) -> Tensor:
        B, C, _ = q_c.shape
        with torch.amp.autocast(device_type=q_c.device.type, enabled=False):
            q_f = q_c.float()
            k_f = k_c.float()
            v_f = v_c.float()
            w_f = w_c.float()
            accepted = w_f[..., 0] >= self.write_threshold
            if mask_c is not None:
                accepted = accepted & mask_c
            causal_mask = torch.tril(torch.ones((C, C), device=q_f.device, dtype=torch.bool), diagonal=-1)
            key_ok = causal_mask.unsqueeze(0) & accepted.unsqueeze(1)
            if doc_c is not None:
                key_ok = key_ok & (doc_c.unsqueeze(2) == doc_c.unsqueeze(1))
            acc_cs: Tensor | None = None
            acc_before: Tensor | None = None
            if cap is not None and cap > 0:
                acc_cs = accepted.to(torch.long).cumsum(dim=1)
                acc_before = acc_cs - accepted.to(torch.long)
                key_ok = key_ok & ((acc_before.unsqueeze(2) - acc_cs.unsqueeze(1)) < cap)

            scores_parts = []
            vals_parts = []
            if bank_k is not None:
                sb = torch.bmm(q_f, bank_k.float().transpose(1, 2)) / self.tau
                if bank_valid is not None:
                    sb = sb.masked_fill(~bank_valid.unsqueeze(1), -1e9)
                n_row = bank_k.shape[1] - n_global
                if n_row > 0:
                    row_sb = sb[:, :, n_global:]
                    if doc_c is not None:
                        row_sb = row_sb.masked_fill((doc_c != 0).unsqueeze(-1), -1e9)
                    if cap is not None and cap > 0 and acc_before is not None and bank_valid is not None:
                        # Row-bank entries are stored in chronological FIFO order at indices [0..n_b-1].
                        row_v_mask = bank_valid[:, n_global:]
                        n_row_b = row_v_mask.to(torch.long).sum(dim=1, keepdim=True)
                        pos_r = torch.arange(n_row, device=q_f.device, dtype=torch.long).unsqueeze(0)
                        later_in_row = (n_row_b - 1 - pos_r).clamp_min(0)
                        total_before = acc_before if prior_writes is None else (prior_writes + acc_before)
                        evicted_r = (later_in_row.unsqueeze(1) + total_before.unsqueeze(2)) >= cap
                        row_sb = row_sb.masked_fill(evicted_r, -1e9)
                    sb = torch.cat((sb[:, :, :n_global], row_sb), dim=-1) if n_global > 0 else row_sb
                scores_parts.append(sb)
                vals_parts.append(bank_v.float())
            if carry_k is not None:
                sc = torch.bmm(q_f, carry_k.float().transpose(1, 2)) / self.tau
                if carry_valid is not None:
                    sc = sc.masked_fill(~carry_valid.unsqueeze(1), -1e9)
                if doc_c is not None and carry_doc is not None:
                    sc = sc.masked_fill(doc_c.unsqueeze(2) != carry_doc.unsqueeze(1), -1e9)
                if cap is not None and cap > 0 and acc_before is not None and carry_valid is not None:
                    n_carry = carry_k.shape[1]
                    n_carry_b = carry_valid.to(torch.long).sum(dim=1, keepdim=True)
                    pos_c = torch.arange(n_carry, device=q_f.device, dtype=torch.long).unsqueeze(0)
                    later_in_carry = (n_carry_b - 1 - pos_c).clamp_min(0)
                    evicted_c = (later_in_carry.unsqueeze(1) + acc_before.unsqueeze(2)) >= cap
                    sc = sc.masked_fill(evicted_c, -1e9)
                scores_parts.append(sc)
                vals_parts.append(carry_v.float())

            scores_seq = torch.matmul(q_f, k_f.transpose(-1, -2)) / self.tau
            scores_seq = scores_seq.masked_fill(~key_ok, -1e9)
            vals_seq = v_f * w_f
            scores_parts.append(scores_seq)
            vals_parts.append(vals_seq)

            all_scores = torch.cat(scores_parts, dim=-1) if len(scores_parts) > 1 else scores_parts[0]
            all_vals = torch.cat(vals_parts, dim=1) if len(vals_parts) > 1 else vals_parts[0]

            k_sel = min(self.top_k, all_scores.shape[-1])
            top_scores, top_idx = all_scores.topk(k_sel, dim=-1)
            valid_top = top_scores > -1e8
            weights = top_scores.softmax(dim=-1).masked_fill(~valid_top, 0.0)
            gathered = torch.gather(
                all_vals.unsqueeze(1).expand(-1, C, -1, -1),
                2,
                top_idx.unsqueeze(-1).expand(-1, -1, -1, self.ep_dim),
            )
            recalled = (weights.unsqueeze(-1) * gathered).sum(dim=2)
            if mask_c is not None:
                recalled = recalled.masked_fill(~mask_c.unsqueeze(-1), 0.0)
            return recalled

    def forward(
        self,
        hidden: Tensor,
        episodic: EpisodicTier | None = None,
        *,
        valid_mask: Tensor | None = None,
        reset_mask: Tensor | None = None,
        write_back: bool = False,
        cache: RecurrentCache | None = None,
        episodic_capacity: int = 1024,
        episodic_revisions: int | None = None,
    ) -> Tensor:
        B, T, _ = hidden.shape
        if T == 0 or B == 0:
            return hidden
        if reset_mask is not None:
            if reset_mask.shape != (B, T):
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, (B, T), hidden.device)
            if valid_mask is not None:
                reset_mask = reset_mask & valid_mask
            doc_id = reset_mask.to(torch.long).cumsum(dim=1)
        else:
            doc_id = None
        q = F.normalize(self.ep_q(hidden).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.ep_k(hidden).float(), dim=-1, eps=1e-6)
        v = self.ep_v(hidden).float()
        w_gate = self.ep_wgate(hidden).float().sigmoid()  # [B, T, 1]
        r_gate = self.ep_rgate(hidden).sigmoid()           # [B, T, 1]
        if valid_mask is not None:
            w_gate = w_gate * valid_mask.unsqueeze(-1).to(w_gate.dtype)

        row_tiers = cache.row_episodic if cache is not None else None
        bank_k, bank_v, bank_valid, n_global = self._export_batched_banks(B, episodic, row_tiers, hidden.device)
        cap = episodic.capacity if episodic is not None else episodic_capacity

        if T <= self.block_size:
            recalled = self._attend_chunk(
                q, k, v, w_gate, valid_mask, bank_k, bank_v, bank_valid, None, None, None,
                doc_c=doc_id, carry_doc=None, n_global=n_global, cap=cap,
            ).to(hidden.dtype)
        else:
            recalled_chunks: list[Tensor] = []
            carry_k = carry_v = carry_valid = carry_doc = None
            prior_writes = torch.zeros((B, 1), device=hidden.device, dtype=torch.long)
            for start in range(0, T, self.block_size):
                end = min(start + self.block_size, T)
                mask_c = None if valid_mask is None else valid_mask[:, start:end]
                doc_c = None if doc_id is None else doc_id[:, start:end]
                rec_c = self._attend_chunk(
                    q[:, start:end], k[:, start:end], v[:, start:end], w_gate[:, start:end],
                    mask_c, bank_k, bank_v, bank_valid, carry_k, carry_v, carry_valid,
                    doc_c=doc_c, carry_doc=carry_doc, n_global=n_global, cap=cap,
                    prior_writes=prior_writes,
                )
                recalled_chunks.append(rec_c.to(hidden.dtype))
                if end < T:
                    # Unified train/eval per-row chronological FIFO carry bounded by `cap`.
                    # Compacts valid entries per row independently so padding in one row never
                    # evicts valid entries of another row.
                    eligible = w_gate[:, start:end, 0] >= self.write_threshold
                    if mask_c is not None:
                        eligible = eligible & mask_c
                    doc0_elig = eligible if doc_c is None else (eligible & (doc_c == 0))
                    prior_writes = prior_writes + doc0_elig.to(torch.long).sum(dim=1, keepdim=True)
                    chunk_k = k[:, start:end]
                    chunk_v = v[:, start:end] * w_gate[:, start:end]
                    if carry_k is None:
                        comb_k, comb_v, comb_ok = chunk_k, chunk_v, eligible
                        comb_doc = doc_c
                    else:
                        comb_k = torch.cat((carry_k, chunk_k), dim=1)
                        comb_v = torch.cat((carry_v, chunk_v), dim=1)
                        comb_ok = torch.cat((carry_valid, eligible), dim=1)
                        comb_doc = None if doc_c is None else torch.cat((carry_doc, doc_c), dim=1)
                    if comb_doc is not None:
                        end_doc = doc_id[:, end - 1 : end]
                        comb_ok = comb_ok & (comb_doc == end_doc)
                    counts = comb_ok.sum(dim=1)
                    tracing = (
                        torch.jit.is_tracing()
                        or torch.onnx.is_in_onnx_export()
                        or torch.compiler.is_compiling()
                    )
                    max_count = comb_ok.shape[1] if tracing else int(counts.max().item())
                    if max_count == 0:
                        carry_k = carry_v = carry_valid = carry_doc = None
                    else:
                        cs = comb_ok.to(torch.long).cumsum(dim=1)
                        drop = (counts - cap).clamp_min(0).unsqueeze(1)
                        keep_mask = comb_ok & (cs > drop)
                        keep_len = min(max_count, cap)
                        order_e = (~keep_mask).to(torch.long).argsort(dim=1, stable=True)[:, :keep_len]
                        pos_exp = order_e.unsqueeze(-1).expand(-1, -1, self.ep_dim)
                        carry_k = comb_k.gather(1, pos_exp)
                        carry_v = comb_v.gather(1, pos_exp)
                        carry_valid = keep_mask.gather(1, order_e)
                        carry_doc = None if comb_doc is None else comb_doc.gather(1, order_e)
            recalled = torch.cat(recalled_chunks, dim=1)

        if self.training and torch.is_grad_enabled() and T > 1:
            # Zero-forward-error, chunk-boundary-invariant straight-through estimator for rejected
            # write gates so ep_wgate can recover even when every token falls below write_threshold.
            accepted_all = w_gate[..., 0] >= self.write_threshold
            if valid_mask is not None:
                accepted_all = accepted_all & valid_mask
            prev_rej = ~accepted_all[:, :-1]
            if valid_mask is not None:
                prev_rej = prev_rej & valid_mask[:, :-1] & valid_mask[:, 1:]
            if doc_id is not None:
                prev_rej = prev_rej & (doc_id[:, :-1] == doc_id[:, 1:])
            sim_prev = torch.sigmoid(
                (q[:, 1:] * k[:, :-1]).sum(dim=-1, keepdim=True).detach() / self.tau
            )
            ste_w = (w_gate[:, :-1] - w_gate[:, :-1].detach()) * prev_rej.unsqueeze(-1).to(w_gate.dtype)
            ste_delta = (ste_w * sim_prev * v[:, :-1].detach()).to(recalled.dtype)
            recalled = torch.cat((recalled[:, :1], recalled[:, 1:] + ste_delta), dim=1)

        out = hidden + r_gate * self.ep_out(recalled)

        if write_back and not torch.is_grad_enabled():
            with torch.no_grad():
                if cache is not None:
                    if cache.row_episodic is None or len(cache.row_episodic) != B:
                        cap = episodic.capacity if episodic is not None else episodic_capacity
                        revs = episodic.revisions_per_key if episodic is not None else episodic_revisions
                        cache.row_episodic = [
                            EpisodicTier(cap, revisions_per_key=revs) for _ in range(B)
                        ]
                    for b in range(B):
                        if doc_id is not None and bool(reset_mask[b].any()):
                            cache.row_episodic[b].clear()
                        mask_w = w_gate[b, :, 0] >= self.write_threshold
                        if valid_mask is not None:
                            mask_w = mask_w & valid_mask[b]
                        if doc_id is not None:
                            mask_w = mask_w & (doc_id[b] == doc_id[b, -1])
                        if bool(mask_w.any()):
                            tier = cache.row_episodic[b]
                            k_w = k[b, mask_w].detach()
                            v_w = (v[b, mask_w] * w_gate[b, mask_w]).detach()
                            base_seq = int(getattr(tier, "_next_sequence", tier.revision_count))
                            seq_ids = torch.arange(
                                base_seq, base_seq + k_w.shape[0], device=k_w.device, dtype=torch.int64,
                            )
                            tag = torch.stack(
                                (
                                    (seq_ids % 16_777_216).to(k_w.dtype),
                                    (seq_ids // 16_777_216).to(k_w.dtype),
                                ),
                                dim=-1,
                            )
                            tier.write(torch.cat((k_w, tag), dim=-1), v_w)
                elif episodic is not None and B == 1:
                    if doc_id is not None and bool(reset_mask[0].any()):
                        episodic.clear()
                    mask_w = w_gate[0, :, 0] >= self.write_threshold
                    if valid_mask is not None:
                        mask_w = mask_w & valid_mask[0]
                    if doc_id is not None:
                        mask_w = mask_w & (doc_id[0] == doc_id[0, -1])
                    if bool(mask_w.any()):
                        episodic.write(k[0, mask_w].detach(), (v[0, mask_w] * w_gate[0, mask_w]).detach())
        return out


class SHRFDecoder(nn.Module):
    def __init__(self, vocab_size=4096, width=1024, layers=14, mlp_hidden=2176, context=256,
                 vision=False, *, cfg: SHRFConfig | SHRFDeltaConfig | None = None,
                 delta_cfg: SHRFDeltaConfig | dict | None = None,
                 shrf_cfg: SHRFConfig | dict | None = None,
                 memory_mode: str = "shrf", local_lags: int = 3,
                 local_rank: int = 32, memory_gate_bias: float | None = _UNSET,
                 episodic_capacity: int | None = None, episodic_revisions: int | None = None,
                 layer_types: Sequence[str] | str | None = None,
                 tie_word_embeddings: bool = True,
                 attention_cfg: AttentionConfig | dict | None = None,
                 sliding_attention_cfg: AttentionConfig | dict | None = None,
                 local_cfg: LocalConfig | dict | None = None,
                 rms_norm_eps: float = 1e-6,
                 sandwich_norm: bool = False,
                 num_experts: int = 1,
                 num_experts_per_tok: int = 2,
                 moe_aux_weight: float = 0.01,
                 moe_aux_loss_free: bool = False,
                 moe_aux_free_bias_lr: float = 0.001,
                 moe_shared_expert: bool = False,
                 episodic_retrieval: bool = False,
                 episodic_top_k: int = 2,
                 episodic_dim: int | None = None,
                 episodic_write_threshold: float = 0.5,
                 ponder_steps: int = 1,
                 ponder_threshold: float = 0.99,
                 ponder_aux_weight: float = 0.0,
                 strict_checks: bool = True,
                 modality_cfg: UniversalModalityConfig | dict | None = None):
        super().__init__()
        if min(vocab_size, width, layers, mlp_hidden, context, ponder_steps) < 1:
            raise ValueError("Decoder dimensions and ponder_steps must be positive")
        if memory_mode not in ("shrf", "omega"):
            raise ValueError("memory_mode must be 'shrf' or 'omega'")
        is_v2_preset = isinstance(layer_types, str) and layer_types.lower() in ("omega_v2", "foundation", "universal")
        is_v3_preset = isinstance(layer_types, str) and layer_types.lower() in ("omega_v3", "hybrid_v3")
        is_v4_preset = isinstance(layer_types, str) and layer_types.lower() in ("omega_v4", "hybrid_v4")
        inferred_mode = "omega" if isinstance(cfg, SHRFDeltaConfig) else memory_mode
        self.layer_types = resolve_layer_types(layer_types, layers, memory_mode=inferred_mode)
        if memory_gate_bias is _UNSET:
            memory_gate_bias = -2. if all(t == "shrf" for t in self.layer_types) else None
        self.context = context
        self.memory_mode = ("omega" if all(t == "omega" for t in self.layer_types)
                            else ("shrf" if all(t == "shrf" for t in self.layer_types) else "hybrid"))
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.episodic_capacity = episodic_capacity
        self.episodic_revisions = episodic_revisions
        self.strict_checks = bool(strict_checks)
        self.ponder_steps = ponder_steps
        self.ponder_threshold = ponder_threshold
        self.ponder_aux_weight = float(ponder_aux_weight)
        self._cache_owner = uuid4().hex
        self._binding_dicts_cache = None
        self.embed = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embed.weight, std=width**-0.5)
        self.lm_head = None if self.tie_word_embeddings else nn.Linear(width, vocab_size, bias=False)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, std=width**-0.5)

        if isinstance(attention_cfg, dict):
            attn_kw = {k: v for k, v in attention_cfg.items() if k not in ("d_model", "norm_eps", "strict_checks")}
            attn_eps = float(attention_cfg.get("norm_eps", rms_norm_eps))
            attn_strict = bool(attention_cfg.get("strict_checks", strict_checks))
            base_attn = AttentionConfig(d_model=width, norm_eps=attn_eps, strict_checks=attn_strict, **attn_kw)
        elif isinstance(attention_cfg, AttentionConfig):
            base_attn = replace(attention_cfg, d_model=width, strict_checks=strict_checks)
        else:
            n_heads = max(1, width // 64) if width >= 64 else max(1, min(4, width // max(1, width // 4)))
            while n_heads > 1 and width % n_heads != 0:
                n_heads -= 1
            base_attn = AttentionConfig(d_model=width, num_heads=n_heads, norm_eps=rms_norm_eps, strict_checks=strict_checks)

        if isinstance(sliding_attention_cfg, dict):
            swa_kw = {k: v for k, v in sliding_attention_cfg.items() if k not in ("d_model", "norm_eps", "strict_checks")}
            swa_eps = float(sliding_attention_cfg.get("norm_eps", rms_norm_eps))
            swa_strict = bool(sliding_attention_cfg.get("strict_checks", strict_checks))
            swa_attn = AttentionConfig(d_model=width, norm_eps=swa_eps, strict_checks=swa_strict, **swa_kw)
        elif isinstance(sliding_attention_cfg, AttentionConfig):
            swa_attn = replace(sliding_attention_cfg, d_model=width, strict_checks=strict_checks)
        else:
            swa_attn = base_attn

        if isinstance(local_cfg, dict):
            loc_kw = {k: v for k, v in local_cfg.items() if k not in ("d_model", "strict_checks")}
            loc_strict = bool(local_cfg.get("strict_checks", strict_checks))
            base_local = LocalConfig(d_model=width, strict_checks=loc_strict, **loc_kw)
        elif isinstance(local_cfg, LocalConfig):
            base_local = replace(local_cfg, d_model=width, strict_checks=strict_checks)
        else:
            base_local = LocalConfig(d_model=width, lags=max(1, local_lags), rank=local_rank, gated=False, strict_checks=strict_checks)

        self.blocks = nn.ModuleList()
        delta_base = (
            omega_v4_defaults(width)
            if is_v4_preset
            else (omega_v3_defaults(width) if is_v3_preset else (omega_v2_defaults(width) if is_v2_preset else {}))
        )
        delta_strict = (
            bool(delta_cfg["strict_checks"])
            if isinstance(delta_cfg, dict) and "strict_checks" in delta_cfg
            else strict_checks
        )
        delta_user = (
            {k: v for k, v in delta_cfg.items() if k not in ("d_model", "chunk_size", "strict_checks")}
            if isinstance(delta_cfg, dict)
            else None
        )
        resolved_delta_cfg = delta_cfg if not isinstance(delta_cfg, dict) else None
        resolved_shrf_cfg = (
            SHRFConfig(d_model=width, **{k: v for k, v in shrf_cfg.items() if k != "d_model"})
            if isinstance(shrf_cfg, dict)
            else shrf_cfg
        )
        for index, block_kind in enumerate(self.layer_types):
            block_local_lags = local_lags
            block_gate = memory_gate_bias
            if block_kind == "omega":
                if delta_user is not None:
                    base_seed = int(delta_user.get("seed", 0))
                    merged = {**delta_base, **delta_user, "seed": base_seed + index}
                    memory = SHRFDeltaConfig(d_model=width, chunk_size=context, **merged, strict_checks=delta_strict)
                elif resolved_delta_cfg is not None:
                    memory = replace(resolved_delta_cfg, seed=resolved_delta_cfg.seed + index, strict_checks=strict_checks)
                elif isinstance(cfg, SHRFDeltaConfig):
                    memory = replace(cfg, seed=cfg.seed + index, strict_checks=strict_checks)
                elif is_v2_preset or is_v3_preset or is_v4_preset:
                    memory = SHRFDeltaConfig(
                        d_model=width, chunk_size=context, seed=index,
                        strict_checks=strict_checks, **delta_base,
                    )
                else:
                    r_k = 12 if width >= 32 else max(4, width)
                    d_v = 16 if width >= 32 else max(4, width)
                    memory = SHRFDeltaConfig(d_model=width, r_key=r_k, d_value=d_v, chunk_size=context, seed=index, strict_checks=strict_checks)
            elif block_kind == "shrf":
                if resolved_shrf_cfg is not None:
                    memory = replace(resolved_shrf_cfg, seed=resolved_shrf_cfg.seed + index)
                elif isinstance(cfg, SHRFConfig):
                    memory = replace(cfg, seed=cfg.seed + index)
                else:
                    memory = SHRFConfig(d_model=width, n_trees=2, depth=3, r_key=8, d_value=48,
                                        sketch_rank=8, beam=2, chunk_size=context, context_lags=2,
                                        seed=index)
            elif block_kind == "gqa":
                memory = replace(base_attn, window_size=None)
                block_local_lags = 0
                block_gate = None
            elif block_kind == "swa":
                win = swa_attn.window_size if swa_attn.window_size is not None else max(4, min(context, 256))
                memory = replace(swa_attn, window_size=win)
                block_local_lags = 0
                block_gate = None
            elif block_kind in ("local", "gated_local"):
                memory = replace(base_local, gated=(block_kind == "gated_local" or base_local.gated),
                                 lags=max(base_local.lags, 7 if block_kind == "gated_local" else base_local.lags))
                block_local_lags = 0
                block_gate = None
            else:
                raise ValueError(f"Unsupported block kind {block_kind!r}")
            block = LlamaSHRFBlock(
                width, memory, mlp_hidden, local_lags=block_local_lags,
                local_rank=local_rank, memory_gate_bias=block_gate,
                norm_eps=rms_norm_eps, sandwich_norm=sandwich_norm,
                num_experts=num_experts, num_experts_per_tok=num_experts_per_tok,
                moe_aux_weight=moe_aux_weight,
                moe_aux_loss_free=moe_aux_loss_free,
                moe_aux_free_bias_lr=moe_aux_free_bias_lr,
                moe_shared_expert=moe_shared_expert,
            )
            if num_experts == 1:
                nn.init.normal_(block.mlp.w2.weight, std=0.02 / math.sqrt(2 * layers))
            else:
                for expert in block.mlp.experts:
                    nn.init.normal_(expert.w2.weight, std=0.02 / math.sqrt(2 * layers))
                if getattr(block.mlp, "shared_expert", None) is not None:
                    nn.init.normal_(block.mlp.shared_expert.w2.weight, std=0.02 / math.sqrt(2 * layers))
            out_scale = 1.0 / math.sqrt(2 * layers)
            with torch.no_grad():
                for out_name in ("W_o", "o_proj", "out_proj", "expand"):
                    mod = getattr(block.mem, out_name, None)
                    if mod is not None and hasattr(mod, "weight"):
                        mod.weight.mul_(out_scale)
            self.blocks.append(block)

        self.episodic_bridge = (
            EpisodicBridge(
                width,
                ep_dim=episodic_dim or min(64, width),
                top_k=episodic_top_k,
                write_threshold=episodic_write_threshold,
            )
            if episodic_retrieval else None
        )
        if ponder_steps > 1:
            self.ponder_norm = RMSNorm(width, eps=rms_norm_eps)
            self.ponder_proj = nn.Linear(width, width, bias=False)
            nn.init.normal_(self.ponder_proj.weight, std=0.02 / math.sqrt(2 * layers))
            self.ponder_halt = nn.Linear(width, 1)
            nn.init.zeros_(self.ponder_halt.weight)
            nn.init.zeros_(self.ponder_halt.bias)
        else:
            self.ponder_norm = self.ponder_proj = self.ponder_halt = None

        if isinstance(modality_cfg, dict):
            self.modality = UniversalInputAdapter(UniversalModalityConfig(d_model=width, **modality_cfg))
        elif isinstance(modality_cfg, UniversalModalityConfig):
            self.modality = UniversalInputAdapter(replace(modality_cfg, d_model=width))
        else:
            self.modality = None

        self.final = RMSNorm(width, eps=rms_norm_eps)
        self.vision = None
        if vision:
            self.vision = nn.Sequential(nn.Conv2d(3, 64, 8, stride=8), nn.GELU(),
                                        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                                        nn.Conv2d(128, width, 1))
            self.image_positions = nn.Parameter(torch.empty(64, width))
            nn.init.normal_(self.image_positions, std=width**-0.5)

    def set_fast_mode(self, enabled: bool = True) -> None:
        """Toggle strict per-token host sync checks across the decoder and all layers."""
        self.strict_checks = not enabled
        for block in self.blocks:
            if hasattr(block.mem, "cfg") and hasattr(block.mem.cfg, "strict_checks"):
                block.mem.cfg.strict_checks = not enabled

    def step_aux_free_balance(self) -> None:
        """Flush deferred aux-loss-free load-balancing bias updates across all blocks."""
        for mod in self.modules():
            if mod is not self and hasattr(mod, "step_aux_free_balance"):
                mod.step_aux_free_balance()

    @staticmethod
    def _train_block(block, hidden, write_weight, valid_mask, reset_mask, fast, flex_block_mask=None):
        with fast_mode(fast):
            hidden, _ = block(
                hidden, write_weight=write_weight, valid_mask=valid_mask,
                reset_mask=reset_mask, flex_block_mask=flex_block_mask,
            )
            return hidden, getattr(block, "last_aux", block.mem.last_aux)

    @staticmethod
    def _expanded_mlp_keys(layers):
        for index in range(layers):
            stem = f"blocks.{index}.mlp"
            yield f"{stem}.w1.weight", f"{stem}.w3.weight", f"{stem}.w2.weight"

    def _binding_tensor_dicts(self):
        key = (
            self.embed,
            self.lm_head,
            self.episodic_bridge,
            self.ponder_proj,
            self.modality,
            self.vision,
            tuple((b.mem, b.mlp, b.local) for b in self.blocks),
        )
        cached = getattr(self, "_binding_dicts_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        param_dicts = tuple(m._parameters for m in self.modules() if m._parameters)
        buf_dicts = tuple(m._buffers for m in self.modules() if m._buffers)
        self._binding_dicts_cache = (key, param_dicts, buf_dicts)
        return param_dicts, buf_dicts

    def _cache_binding(self):
        param_dicts, buf_dicts = self._binding_tensor_dicts()
        norms = (self.final.eps, *((block.ln1.eps, block.ln2.eps) for block in self.blocks))
        seen: set[int] = set()
        versions = []
        for dicts in (param_dicts, buf_dicts):
            for d in dicts:
                for t in d.values():
                    if t is not None:
                        tid = id(t)
                        if tid not in seen:
                            seen.add(tid)
                            versions.append(tensor_stamp(t))
        return self._cache_owner, norms, tuple(versions)

    def _check_cache_binding(self, states):
        bindings = [getattr(_memory_state(state), "_decoder_binding", None) for state in states]
        binding = bindings[0]
        if any(other != binding for other in bindings[1:]):
            raise ValueError("Recurrent cache contains states from different decoder streams")
        if binding is not None and binding[0] != self._cache_binding():
            raise ValueError("Recurrent cache belongs to different decoder weights. Rebuild the cache.")

    def _bind_cache(self, states):
        binding = self._cache_binding(), uuid4().hex
        for state in states:
            _memory_state(state)._decoder_binding = binding

    def state_bytes(self, batch_size=1):
        """Estimate initial stream capacity across all decoder layers."""
        total = 0
        for block in self.blocks:
            total += block.mem.state_bytes(batch_size)
            if block.local is not None:
                total += (batch_size * block.local.lags * block.local.reduce.out_features
                          * self.embed.weight.element_size())
        return total

    def new_cache(self, batch_size, *, tape=None, archive_layer=0, max_total_bytes=None):
        """Allocate an empty cache on the decoder device, optionally archiving one block."""
        if type(archive_layer) is not int or not 0 <= archive_layer < len(self.blocks):
            raise ValueError("archive_layer must identify a decoder block")
        if max_total_bytes is not None:
            if type(max_total_bytes) is not int or max_total_bytes < 1:
                raise ValueError("max_total_bytes must be a positive integer")
            required = self.state_bytes(batch_size)
            if required > max_total_bytes:
                raise ValueError(f"Decoder cache needs {required:,} bytes, above max_total_bytes={max_total_bytes:,}")
        states = []
        for index, block in enumerate(self.blocks):
            if isinstance(block.mem, SHRFLayer):
                mem = block.mem.init_state(batch_size, tape=tape if index == archive_layer else None)
            else:
                if tape is not None and index == archive_layer:
                    raise ValueError("IDTape archival is only supported on SHRFLayer blocks")
                mem = block.mem.init_state(batch_size)
            if block.local is None:
                states.append(mem)
            else:
                local = block.local
                history = self.embed.weight.new_zeros((batch_size, local.lags, local.reduce.out_features))
                states.append((mem, history))
        if self.strict_checks:
            self._bind_cache(states)
        ep_cap = self.episodic_capacity
        if ep_cap is None and self.episodic_bridge is not None:
            ep_cap = 1024
        episodic = (EpisodicTier(ep_cap, revisions_per_key=self.episodic_revisions)
                    if ep_cap is not None else None)
        return RecurrentCache(states, episodic=episodic)

    def _ensure_episodic(self, cache: RecurrentCache) -> EpisodicTier:
        if not isinstance(cache, RecurrentCache):
            raise TypeError("Expected a RecurrentCache")
        if cache.episodic is None:
            capacity = 1024 if self.episodic_capacity is None else self.episodic_capacity
            cache.episodic = EpisodicTier(capacity, revisions_per_key=self.episodic_revisions)
        return cache.episodic

    def memorize(self, key: torch.Tensor, value: torch.Tensor, cache: RecurrentCache, *,
                 timestamps=None, versions=None):
        """Write exact versioned associations into the cache's episodic tier."""
        return self._ensure_episodic(cache).write(key, value, timestamps=timestamps, versions=versions)

    def recall(self, key: torch.Tensor, cache: RecurrentCache, *, occurrence: int = -1,
               top_k: int | None = None, tolerance: float | None = None, cosine: bool = False):
        """Retrieve exact or nearest episodic facts from the cache."""
        if not isinstance(cache, RecurrentCache):
            raise TypeError("Expected a RecurrentCache")
        if cache.episodic is None:
            return () if top_k is not None else None
        if top_k is not None:
            return cache.episodic.nearest(key, top_k=top_k, tolerance=tolerance, cosine=cosine)
        return cache.episodic.query(key, occurrence=occurrence)

    def snapshot_stream(self, states):
        """Return CPU tensors and primitive metadata for torch.save."""
        return _snapshot.snapshot(self, states)

    def restore_stream(self, checkpoint):
        """Resume the same model's stream from a weights-only-loaded checkpoint."""
        return _snapshot.restore(self, checkpoint)

    @torch.inference_mode()
    def prefill(self, ids=None, states=None, *, valid_mask=None, write_weight=None,
                reset_mask: Tensor | None = None,
                pixels=None, audio=None, actions=None, rewards=None, dones=None,
                obs_embeds=None, chunk_size=None, inputs_embeds=None):
        """Stream a prompt in bounded chunks and return each row's last valid logits."""
        if (ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of ids or inputs_embeds")
        seq = inputs_embeds if ids is None else ids
        if ids is not None and (ids.ndim != 2 or ids.shape[1] == 0):
            raise ValueError("Expected a nonempty prompt with shape [batch, time]")
        if inputs_embeds is not None and (inputs_embeds.ndim != 3 or inputs_embeds.shape[1] == 0):
            raise ValueError("Expected nonempty inputs_embeds with shape [batch, time, width]")
        if chunk_size is None:
            chunk_size = self.context
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        mask = normalize_mask(valid_mask, seq.shape[:2], seq.device)
        if reset_mask is not None:
            if reset_mask.shape != seq.shape[:2]:
                raise ValueError("Expected reset_mask with shape [batch, time]")
            rmask = normalize_mask(reset_mask, seq.shape[:2], seq.device)
        else:
            rmask = None
        if write_weight is not None and write_weight.shape != seq.shape[:2]:
            raise ValueError("Expected write_weight with the same [batch, time] shape")
        caller_cache = states if isinstance(states, RecurrentCache) else None
        if caller_cache is not None:
            states = list(states)
        elif self.episodic_bridge is not None or self.episodic_capacity is not None:
            caller_cache = self.new_cache(seq.shape[0])
            states = list(caller_cache)
        strict = self.strict_checks and not is_fast_mode()
        with (stream_transaction() if (states is not None and strict) else nullcontext()) as transaction:
            if caller_cache is not None and transaction is not None:
                transaction.watch_cache(caller_cache)
            logits = None
            for start in range(0, seq.shape[1], chunk_size):
                end = start + chunk_size
                valid = None if mask is None else mask[:, start:end]
                rst = None if rmask is None else rmask[:, start:end]
                weight = None if write_weight is None else write_weight[:, start:end]
                chunk_ids = None if ids is None else ids[:, start:end]
                chunk_emb = None if inputs_embeds is None else inputs_embeds[:, start:end]
                current, states, _ = self(
                    chunk_ids, caller_cache if caller_cache is not None else states,
                    valid_mask=valid, write_weight=weight, reset_mask=rst,
                    pixels=pixels if start == 0 else None,
                    audio=audio if start == 0 else None,
                    actions=actions if start == 0 else None,
                    rewards=rewards if start == 0 else None,
                    dones=dones if start == 0 else None,
                    obs_embeds=obs_embeds if start == 0 else None,
                    return_last_logits=True, inputs_embeds=chunk_emb,
                )
                if caller_cache is not None:
                    states = list(caller_cache)
                if logits is None or valid is None:
                    logits = current
                else:
                    logits = torch.where(valid.any(1)[:, None, None], current, logits)
        if caller_cache is not None:
            caller_cache.states[:] = states
            return logits, caller_cache
        ep_cap = self.episodic_capacity if self.episodic_capacity is not None else (
            1024 if self.episodic_bridge is not None else None
        )
        episodic = (EpisodicTier(ep_cap, revisions_per_key=self.episodic_revisions)
                    if ep_cap is not None else None)
        return logits, RecurrentCache(states, episodic=episodic)

    def load_wider_ffn(self, weights):
        """Copy a narrower checkpoint and start new FFN channels with zero output."""
        current = self.state_dict()
        expanded = {key: tensor for key, tensor in current.items()
                    if key.startswith("vision.") or key == "image_positions"}
        expanded.update(weights)
        if expanded.keys() != current.keys() or any(
                not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_meta
                for tensor in expanded.values()):
            raise ValueError("FFN warm-start requires compatible dense tensors for every model weight")
        for input_key, gate_key, output_key in self._expanded_mlp_keys(len(self.blocks)):
            if weights[input_key].ndim != 2:
                raise ValueError("FFN warm-start requires rank-two projections")
            old_hidden = weights[input_key].shape[0]
            new_hidden = current[input_key].shape[0]
            width = current[input_key].shape[1]
            if (not 0 < old_hidden < new_hidden
                    or weights[input_key].shape != (old_hidden, width)
                    or weights[gate_key].shape != (old_hidden, width)
                    or weights[output_key].shape != (width, old_hidden)):
                raise ValueError("FFN warm-start must strictly widen compatible layers")
            for key in (input_key, gate_key):
                expanded[key] = current[key].clone()
                expanded[key][:old_hidden].copy_(weights[key])
            expanded[output_key] = current[output_key].new_zeros((width, new_hidden))
            expanded[output_key][:, :old_hidden].copy_(weights[output_key])
        if any(tensor.shape != current[key].shape for key, tensor in expanded.items()):
            raise ValueError("FFN warm-start includes an incompatible non-FFN tensor")
        self.load_state_dict(expanded, strict=True)

    def _output_weight(self) -> Tensor:
        override = getattr(self, "_amp_output_weight_override", None)
        if override is not None:
            return override
        return self.embed.weight if self.tie_word_embeddings else self.lm_head.weight

    def compute_loss(self, hidden: Tensor, targets: Tensor, *,
                     ignore_index: int = -100, chunk_tokens: int = 512) -> Tensor:
        """Compute memory-bounded cross-entropy loss directly from decoder hidden states."""
        return chunked_cross_entropy(
            self.final(hidden), self._output_weight(), targets,
            ignore_index=ignore_index, chunk_tokens=chunk_tokens,
        )

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        """Resize vocabulary embeddings (and untied LM head) preserving existing rows."""
        if type(new_vocab_size) is not int or new_vocab_size < 1:
            raise ValueError("new_vocab_size must be a positive integer")
        old_vocab, width = self.embed.weight.shape
        if new_vocab_size == old_vocab:
            return
        keep = min(old_vocab, new_vocab_size)
        new_embed = nn.Embedding(
            new_vocab_size, width, device=self.embed.weight.device, dtype=self.embed.weight.dtype,
        )
        nn.init.normal_(new_embed.weight, std=width**-0.5)
        with torch.no_grad():
            new_embed.weight[:keep].copy_(self.embed.weight[:keep])
        self.embed = new_embed
        if self.lm_head is not None:
            new_head = nn.Linear(
                width, new_vocab_size, bias=False,
                device=self.lm_head.weight.device, dtype=self.lm_head.weight.dtype,
            )
            nn.init.normal_(new_head.weight, std=width**-0.5)
            with torch.no_grad():
                new_head.weight[:keep].copy_(self.lm_head.weight[:keep])
            self.lm_head = new_head
        self._binding_dicts_cache = None

    def _apply_ponder(self, hidden: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Exact fixed-step PonderNet latent reasoning loop with log-space censored Geometric prior KL.

        Note: ``self.ponder_threshold`` is preserved for config/checkpoint/FFI compatibility;
        all modes evaluate the exact fixed-step PonderNet mixture to maintain bit-close
        train/eval/streaming/Rust parity.
        """
        acc_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        acc = torch.zeros_like(hidden)
        remaining = torch.ones_like(hidden[..., :1])
        ponder_cost = hidden.new_zeros((), dtype=acc_dtype)
        if valid_mask is not None:
            v_mask = valid_mask.unsqueeze(-1).to(acc_dtype)
            v_denom = v_mask.sum().clamp_min(1.0)
            has_valid = (v_mask.sum() > 0).to(acc_dtype)
        else:
            v_mask = None
        cur = hidden
        n_steps = self.ponder_steps
        lam_p = 0.5
        # Censored Geometric(lam_p) prior on {0, ..., n_steps - 1}:
        # q_t = (1 - lam_p)^t * lam_p for t < n_steps - 1, q_{n_steps-1} = (1 - lam_p)^{n_steps-1}.
        # Matches the exact horizon censoring `weight = remaining` so KL(p || q) = 0 iff h_t == lam_p.
        log_q = [
            math.log(((1.0 - lam_p) ** t) * (1.0 if t == n_steps - 1 else lam_p))
            for t in range(n_steps)
        ]
        has_tokens = torch.jit.is_tracing() or remaining.numel() > 0
        kl_tok = hidden.new_zeros(remaining.shape, dtype=acc_dtype) if has_tokens else None
        log_rem = hidden.new_zeros(remaining.shape, dtype=acc_dtype) if has_tokens else None
        for step in range(n_steps):
            if step == n_steps - 1:
                weight = remaining
                if kl_tok is not None and log_rem is not None:
                    log_p_t = log_rem
                    p_t = log_p_t.exp()
                    kl_term = torch.where(
                        p_t > 0, p_t * (log_p_t - log_q[step]), torch.zeros_like(p_t),
                    )
                    kl_tok = kl_tok + kl_term
            else:
                halt_logit = self.ponder_halt(cur)
                halt_p = halt_logit.sigmoid()
                weight = remaining * halt_p
                if kl_tok is not None and log_rem is not None:
                    hl_acc = halt_logit.to(acc_dtype)
                    log_h = F.logsigmoid(hl_acc)
                    log_1m_h = F.logsigmoid(-hl_acc)
                    log_p_t = log_rem + log_h
                    p_t = log_p_t.exp()
                    kl_term = torch.where(
                        p_t > 0, p_t * (log_p_t - log_q[step]), torch.zeros_like(p_t),
                    )
                    kl_tok = kl_tok + kl_term
                    log_rem = log_rem + log_1m_h
            cur = cur + F.silu(self.ponder_proj(self.ponder_norm(cur)))
            acc = acc + weight * cur
            if step < n_steps - 1:
                remaining = remaining * (1.0 - halt_p)
        if kl_tok is not None:
            if v_mask is not None:
                ponder_cost = has_valid * (kl_tok * v_mask).sum() / v_denom
            else:
                ponder_cost = kl_tok.mean()
        if valid_mask is not None:
            acc = acc.masked_fill(~valid_mask.unsqueeze(-1), 0)
        return acc, ponder_cost

    def forward(self, ids=None, states=None, *, write_weight=None, valid_mask=None,
                reset_mask: Tensor | None = None,
                checkpoint_blocks=False, pixels=None, audio=None, actions=None,
                rewards=None, dones=None, obs_embeds=None, logits_to_keep=None,
                return_last_logits=False, return_hidden=False, inputs_embeds=None,
                labels: Tensor | None = None, ignore_index: int = -100,
                chunk_loss_tokens: int = 512, shift_labels: bool = True,
                _hidden_states: list[Tensor] | None = None):
        if (ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of ids or inputs_embeds")
        if ids is not None:
            if ids.ndim != 2:
                raise ValueError("Expected ids with shape [batch, time]")
            batch_size, seq_len = ids.shape
            seq_device = ids.device
            hidden = self.embed(ids)
            if self.modality is not None:
                hidden = self.modality._tag_modality(hidden, 0)
        else:
            if inputs_embeds.ndim != 3 or inputs_embeds.shape[-1] != self.embed.weight.shape[1]:
                raise ValueError("Expected inputs_embeds with shape [batch, time, width]")
            batch_size, seq_len, _ = inputs_embeds.shape
            seq_device = inputs_embeds.device
            hidden = inputs_embeds

        strict = self.strict_checks and not is_fast_mode()
        if checkpoint_blocks and states is not None:
            raise ValueError("Checkpointed training requires fresh state for each sequence")
        if states is not None and len(states) != len(self.blocks):
            raise ValueError("Expected one recurrent state per decoder block")
        if states is not None and strict:
            self._check_cache_binding(states)
        if return_last_logits:
            if logits_to_keep is not None:
                raise ValueError("return_last_logits and logits_to_keep are mutually exclusive")
            logits_to_keep = 1
        if logits_to_keep is not None and (not isinstance(logits_to_keep, int) or logits_to_keep < 0):
            raise ValueError("logits_to_keep must be a non-negative integer")
        if write_weight is not None and write_weight.shape != (batch_size, seq_len):
            raise ValueError("Expected write_weight with the same [batch, time] shape as ids")
        text_mask = valid_mask = normalize_mask(valid_mask, (batch_size, seq_len), seq_device)
        if reset_mask is not None:
            if reset_mask.shape != (batch_size, seq_len):
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, (batch_size, seq_len), seq_device)

        prefix_parts: list[Tensor] = []
        if pixels is not None:
            if states is not None:
                raise ValueError("Expected a fresh vision prefill without existing recurrent state")
            if self.vision is not None:
                if pixels.shape != (batch_size, 3, 128, 128):
                    raise ValueError("Expected a fresh vision prefill with pixels [batch, 3, 128, 128]")
                prefix = self.vision(pixels).flatten(2).transpose(1, 2)
                prefix_parts.append(prefix + self.image_positions.to(prefix.dtype))
            elif self.modality is not None:
                if pixels.shape[0] != batch_size:
                    raise ValueError("Expected pixels batch size to match inputs")
                prefix_parts.append(self.modality.encode_vision(pixels))
            else:
                raise ValueError("Vision inputs require vision=True or modality_cfg")
        if audio is not None:
            if self.modality is None or states is not None or audio.shape[0] != batch_size:
                raise ValueError("Audio inputs require modality_cfg and a fresh stream")
            prefix_parts.append(self.modality.encode_audio(audio))
        if actions is not None:
            if self.modality is None or states is not None or obs_embeds is None:
                raise ValueError("Action transitions require modality_cfg, obs_embeds, and a fresh stream")
            prefix_parts.append(self.modality.encode_transition(obs_embeds, actions, rewards=rewards, dones=dones))

        prefix_length = 0
        if prefix_parts:
            prefix = torch.cat(prefix_parts, dim=1) if len(prefix_parts) > 1 else prefix_parts[0]
            prefix_length = prefix.shape[1]
            hidden = torch.cat((prefix.to(hidden.dtype), hidden), dim=1)
            if write_weight is not None:
                write_weight = F.pad(write_weight, (prefix_length, 0), value=1.)
            if valid_mask is not None:
                valid_mask = F.pad(valid_mask, (prefix_length, 0), value=True)
            if reset_mask is not None:
                reset_mask = F.pad(reset_mask, (prefix_length, 0), value=False)
        aux = hidden.new_zeros(())
        n_router_blocks = max(
            1,
            sum(
                1
                for block in self.blocks
                if isinstance(block.mem, (SHRFDeltaLayer, SHRFLayer)) or isinstance(block.mlp, SwiGLUMoE)
            ),
        )
        ckpt_stride = 0
        if isinstance(checkpoint_blocks, bool):
            ckpt_stride = 1 if checkpoint_blocks else 0
        elif isinstance(checkpoint_blocks, int):
            if checkpoint_blocks < 0:
                raise ValueError("checkpoint_blocks stride must be non-negative")
            ckpt_stride = checkpoint_blocks
        else:
            raise ValueError("checkpoint_blocks must be a bool or non-negative int stride")
        next_states = None if ckpt_stride > 0 else []
        cache_obj = states if isinstance(states, RecurrentCache) else None
        ep_tier = cache_obj.episodic if cache_obj is not None else None
        if _hidden_states is not None:
            _hidden_states.append(hidden[:, prefix_length:])
        flex_bm = None
        if (
            reset_mask is not None
            and states is None
            and valid_mask is None
            and not torch.compiler.is_compiling()
            and hidden.is_cuda
            and any(isinstance(b.mem, AttentionLayer) and b.mem.cfg.window_size is None for b in self.blocks)
        ):
            flex_bm = build_doc_block_mask(reset_mask)
        with (stream_transaction() if strict else nullcontext()) as transaction, hoisted_mask_plan(valid_mask):
            if cache_obj is not None and transaction is not None:
                transaction.watch_cache(cache_obj)
            for index, block in enumerate(self.blocks):
                bm_arg = flex_bm if (flex_bm is not None and isinstance(block.mem, AttentionLayer)) else None
                if ckpt_stride > 0 and (index % ckpt_stride == 0):
                    hidden, balance = checkpoint(
                        self._train_block, block, hidden, write_weight,
                        valid_mask, reset_mask, is_fast_mode(), bm_arg, use_reentrant=False,
                    )
                else:
                    hidden, state = block(
                        hidden, None if states is None else states[index],
                        write_weight=write_weight, valid_mask=valid_mask,
                        reset_mask=reset_mask, flex_block_mask=bm_arg,
                    )
                    balance = getattr(block, "last_aux", block.mem.last_aux)
                    if next_states is not None:
                        next_states.append(state)
                if _hidden_states is not None:
                    _hidden_states.append(hidden[:, prefix_length:])
                aux = aux + balance
            aux = aux / n_router_blocks
            if self.episodic_bridge is not None:
                hidden = self.episodic_bridge(
                    hidden, ep_tier, valid_mask=valid_mask, reset_mask=reset_mask,
                    write_back=(cache_obj is not None and not torch.is_grad_enabled()),
                    cache=cache_obj,
                    episodic_capacity=self.episodic_capacity or 1024,
                    episodic_revisions=self.episodic_revisions,
                )
            if self.ponder_halt is not None:
                hidden, ponder_cost = self._apply_ponder(hidden, valid_mask=valid_mask)
                if self.ponder_aux_weight > 0.0:
                    aux = aux + self.ponder_aux_weight * ponder_cost
            text_hidden = hidden[:, prefix_length:]
            if labels is not None:
                if labels.shape != (batch_size, seq_len):
                    raise ValueError("Expected labels with shape [batch, time]")
                if logits_to_keep is not None:
                    raise ValueError("labels cannot be combined with logits_to_keep in SHRFDecoder.forward")
                normed_hidden = self.final(text_hidden)
                out_w = self._output_weight()
                if shift_labels:
                    if text_hidden.shape[1] >= 2:
                        shift_h = normed_hidden[:, :-1]
                        shift_l = labels[:, 1:]
                        if text_mask is not None:
                            shift_l = shift_l.masked_fill(~text_mask[:, :-1], ignore_index)
                        logits = chunked_cross_entropy(
                            shift_h, out_w, shift_l,
                            ignore_index=ignore_index, chunk_tokens=chunk_loss_tokens,
                        )
                    else:
                        logits = (normed_hidden * 0.0).sum().float() + (out_w * 0.0).sum().float()
                else:
                    eff_l = labels if text_mask is None else labels.masked_fill(~text_mask, ignore_index)
                    logits = chunked_cross_entropy(
                        normed_hidden, out_w, eff_l,
                        ignore_index=ignore_index, chunk_tokens=chunk_loss_tokens,
                    )
                if strict and not bool(torch.isfinite(logits).all()):
                    raise ValueError("SHRF decoder produced non-finite loss")
            else:
                if logits_to_keep is not None:
                    keep = min(logits_to_keep, text_hidden.shape[1])
                    if keep == 0:
                        text_hidden = text_hidden[:, :0]
                    elif text_mask is None:
                        text_hidden = text_hidden[:, -keep:]
                    else:
                        positions = torch.arange(text_hidden.shape[1], device=text_hidden.device)
                        indices = positions.expand_as(text_mask).masked_fill(~text_mask, -1)
                        indices = indices.topk(keep, dim=1, sorted=True).values.flip(1)
                        gather = indices.clamp_min(0)[..., None].expand(-1, -1, text_hidden.shape[-1])
                        text_hidden = text_hidden.gather(1, gather).masked_fill(indices[..., None] < 0, 0)
                if return_hidden:
                    if strict and not bool(torch.isfinite(text_hidden).all()):
                        raise ValueError("SHRF decoder produced non-finite hidden states")
                    logits = text_hidden
                else:
                    logits = F.linear(self.final(text_hidden), self._output_weight())
                    if strict and not bool(torch.isfinite(logits).all()):
                        raise ValueError("SHRF decoder produced non-finite logits")
        if isinstance(states, RecurrentCache):
            states.states[:] = next_states
        if next_states is not None and strict:
            self._bind_cache(next_states)
        return logits, next_states, aux
