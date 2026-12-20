"""RMSNorm/SwiGLU decoder block with SHRF in the attention slot."""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from ._stream import (
    apply_aux_free_step,
    checkpoint_phase,
    compact_mask,
    gather_time,
    is_aux_free_deferred,
    is_fast_mode,
    mask_spans,
    normalize_mask,
    queue_aux_free_post_backward,
    stream_transaction,
    sync_aux_free_load,
)
from .attention import AttentionConfig, AttentionLayer, LocalConfig, LocalLayer
from .config import SHRFConfig
from .delta import SHRFDeltaConfig, SHRFDeltaLayer
from .layer import SHRFLayer


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("RMSNorm epsilon must be finite and positive")
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        if x.dtype == torch.float16 and hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, self.weight.shape, w, self.eps)
        if is_fast_mode() and hasattr(F, "rms_norm") and self.eps <= 1.0:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            # Prevent x^2 overflow on extreme FP32/BF16 values (e.g. 1e22) without host sync:
            # scale is identically 1.0 for all normal activations (|x| <= 1e15).
            inv_lim = 1e-140 if x.dtype == torch.float64 else 1e-15
            amax = x.detach().abs().amax(-1, keepdim=True)
            if x.dtype == torch.bfloat16:
                scale = (amax.float() * inv_lim).clamp_min(1.0).to(x.dtype)
            else:
                scale = (amax * inv_lim).clamp_min(1.0)
            return F.rms_norm(x / scale, self.weight.shape, w, self.eps)
        norm_input = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        floor = math.sqrt(self.eps)
        scale = norm_input.detach().abs().amax(-1, keepdim=True).clamp_min(floor)
        scaled = norm_input / scale
        inverse_rms = torch.rsqrt(scaled.square().mean(-1, keepdim=True) + (floor / scale).square())
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return w * (scaled * inverse_rms).to(x.dtype)


_NO_DECAY_EXACT = frozenset((
    "bias",
    "a_route",
    "a_rbias",
    "o_norm",
    "q_norm",
    "k_norm",
    "short_conv.weight",
    "taps",
    "image_positions",
    "embed.weight",
    "lm_head.weight",
    "s_alpha.weight",
    "s_beta.weight",
    "a_beta.weight",
    "a_alpha.weight",
    "routing.dirs",
    "routing.theta",
    "A_log",
    "dt_bias",
))
_NO_DECAY_SUFFIXES = (
    ".bias",
    ".a_route",
    ".a_rbias",
    ".o_norm",
    ".q_norm",
    ".k_norm",
    ".short_conv.weight",
    ".taps",
    ".image_positions",
    ".embed.weight",
    ".lm_head.weight",
    ".s_alpha.weight",
    ".s_beta.weight",
    ".a_beta.weight",
    ".a_alpha.weight",
    ".routing.dirs",
    ".routing.theta",
    ".A_log",
    ".dt_bias",
)


def optimizer_param_groups(
    module: nn.Module,
    weight_decay: float,
    *,
    allowed_params=None,
) -> list[dict[str, object]]:
    """Split trainable module parameters into decay and no-decay AdamW groups."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    norm_params = {
        id(p)
        for m in module.modules()
        if isinstance(m, (RMSNorm, nn.LayerNorm, nn.Embedding))
        for p in m.parameters(recurse=False)
    }
    allowed_ids = None if allowed_params is None else {id(p) for p in allowed_params}
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if allowed_ids is not None and id(param) not in allowed_ids:
            continue
        if (
            param.ndim < 2
            or id(param) in norm_params
            or name in _NO_DECAY_EXACT
            or name.endswith(_NO_DECAY_SUFFIXES)
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _use_fp32_amp_gemm_tensor(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if (
        not x.is_cuda
        or x.ndim < 3
        or x.shape[1] <= 1
        or weight.dtype != torch.float32
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.float16
    ):
        return False
    from ._cuda_ops import cuda_fp16_gemm_faster

    return not cuda_fp16_gemm_faster(x.device)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        if _use_fp32_amp_gemm_tensor(x, self.w1.weight):
            with torch.autocast(device_type="cuda", enabled=False):
                xf = x.float()
                return self.w2(nn.functional.silu(self.w1(xf)) * self.w3(xf))
        return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))


class SwiGLUMoE(nn.Module):
    """Sparse Mixture-of-Experts SwiGLU FFN with Switch-style or aux-loss-free routing."""

    def __init__(
        self,
        d: int,
        hidden: int,
        num_experts: int = 4,
        top_k: int = 2,
        aux_weight: float = 0.01,
        aux_loss_free: bool = False,
        aux_free_bias_lr: float = 0.001,
        shared_expert: bool = False,
    ):
        super().__init__()
        if num_experts < 2 or not 1 <= top_k <= num_experts:
            raise ValueError("MoE requires num_experts >= 2 and 1 <= top_k <= num_experts")
        if not math.isfinite(aux_free_bias_lr) or aux_free_bias_lr < 0.0:
            raise ValueError("aux_free_bias_lr must be finite and non-negative")
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_weight = aux_weight
        self.aux_loss_free = bool(aux_loss_free)
        self.aux_free_bias_lr = float(aux_free_bias_lr)
        self.router = nn.Linear(d, num_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d, hidden) for _ in range(num_experts))
        if self.aux_loss_free:
            self.register_buffer("router_bias", torch.zeros(num_experts, dtype=torch.float32))
        else:
            self.register_buffer("router_bias", None)
        self.shared_expert = SwiGLU(d, hidden) if shared_expert else None
        self.last_aux = 0.0
        self._expert_cache: tuple[tuple, torch.Tensor, torch.Tensor] | None = None
        self._pending_load_sum: torch.Tensor | None = None
        self._pending_count_sum: torch.Tensor | None = None

    def step_aux_free_balance(self) -> None:
        """Flush deferred aux-loss-free load statistics into router_bias (DDP-synced, zero-centered)."""
        if (
            not self.aux_loss_free
            or self.router_bias is None
            or self.aux_free_bias_lr <= 0.0
            or self._pending_load_sum is None
            or self._pending_count_sum is None
        ):
            self._pending_load_sum = None
            self._pending_count_sum = None
            return
        with torch.no_grad():
            load_sum, count_sum = sync_aux_free_load(self._pending_load_sum, self._pending_count_sum)
            self._pending_load_sum = None
            self._pending_count_sum = None
            has_valid = (count_sum > 0).to(torch.float32)
            load_e = load_sum / count_sum.clamp_min(1.0)
            target_load = 1.0 / self.num_experts
            delta = torch.sign(target_load - load_e) * (self.aux_free_bias_lr * has_valid)
            apply_aux_free_step(self.router_bias, delta, zero_center=True)

    def _get_stacked_experts(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        weights = [p for e in self.experts for p in (e.w1.weight, e.w3.weight, e.w2.weight)]
        if any(w.is_inference() for w in weights):
            return None
        key = tuple((w.data_ptr(), w._version, w.dtype, w.device) for w in weights)
        cached = self._expert_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        with torch.inference_mode(False), torch.no_grad():
            w13 = torch.stack(
                [torch.cat((e.w1.weight, e.w3.weight), dim=0) for e in self.experts], dim=0
            )
            w2 = torch.stack([e.w2.weight for e in self.experts], dim=0)
        self._expert_cache = (key, w13, w2)
        return w13, w2

    def forward(self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        logits = self.router(flat)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        probs = logits.softmax(dim=-1)
        if self.aux_loss_free and self.router_bias is not None:
            # DeepSeek-V3 aux-loss-free routing: bias adjusts top-k selection only, not gating weights top_w.
            sel_scores = probs + self.router_bias.detach().to(dtype=probs.dtype)
            _, top_idx = sel_scores.topk(self.top_k, dim=-1)
            top_w = probs.gather(-1, top_idx)
        else:
            top_w, top_idx = probs.topk(self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(x.dtype)

        flat_valid = None if valid_mask is None else valid_mask.reshape(-1)
        if flat_valid is not None:
            w_tok = flat_valid.to(probs.dtype).unsqueeze(-1)
            top_w = top_w * w_tok.to(top_w.dtype)

        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        compiling = torch.compiler.is_compiling()
        pending_post_bwd_delta: torch.Tensor | None = None
        if self.aux_loss_free:
            self.last_aux = x.new_zeros(())
            if (
                self.training
                and torch.is_grad_enabled()
                and self.router_bias is not None
                and self.aux_free_bias_lr > 0.0
                and not tracing
                and flat.shape[0] > 0
            ):
                phase = checkpoint_phase()
                if phase != "recompute":
                    with torch.no_grad():
                        one_hot = F.one_hot(top_idx, self.num_experts).to(torch.float32).mean(dim=1)
                        if flat_valid is not None:
                            w_tok_f = flat_valid.to(torch.float32).unsqueeze(-1)
                            load_sum = (one_hot * w_tok_f).sum(dim=0)
                            count_sum = w_tok_f.sum()
                        else:
                            load_sum = one_hot.sum(dim=0)
                            count_sum = torch.tensor(
                                float(flat.shape[0]), device=flat.device, dtype=torch.float32,
                            )
                        if is_aux_free_deferred():
                            if self._pending_load_sum is None:
                                self._pending_load_sum = load_sum.clone()
                                self._pending_count_sum = count_sum.clone()
                            else:
                                self._pending_load_sum = self._pending_load_sum + load_sum
                                self._pending_count_sum = self._pending_count_sum + count_sum
                        else:
                            load_sync, count_sync = sync_aux_free_load(load_sum, count_sum)
                            has_valid = (count_sync > 0).to(torch.float32)
                            load_e = load_sync / count_sync.clamp_min(1.0)
                            target_load = 1.0 / self.num_experts
                            delta = torch.sign(target_load - load_e) * (self.aux_free_bias_lr * has_valid)
                            if phase == "forward":
                                pending_post_bwd_delta = delta
                            else:
                                apply_aux_free_step(self.router_bias, delta, zero_center=True)
        elif self.aux_weight != 0.0 and not tracing and flat.shape[0] > 0:
            # Load-balancing loss: N * sum_e(f_e * P_e), excluding padding tokens when valid_mask is given.
            one_hot = F.one_hot(top_idx, self.num_experts).to(probs.dtype).mean(dim=1)
            if flat_valid is not None:
                w_tok = flat_valid.to(probs.dtype).unsqueeze(-1)
                denom = w_tok.sum().clamp_min(1.0)
                has_valid = (w_tok.sum() > 0).to(probs.dtype)
                f_e = (one_hot * w_tok).sum(dim=0) / denom
                p_e = (probs * w_tok).sum(dim=0) / denom
                self.last_aux = has_valid * self.aux_weight * self.num_experts * (f_e * p_e).sum()
            else:
                f_e = one_hot.mean(dim=0)
                p_e = probs.mean(dim=0)
                self.last_aux = self.aux_weight * self.num_experts * (f_e * p_e).sum()
        else:
            self.last_aux = x.new_zeros(())

        routed: torch.Tensor | None = None
        if tracing or compiling:
            # Static trace/ONNX/compile-safe dispatch: no bincount/tolist, works for any dynamic (B, T) and routing.
            expert_w = (
                F.one_hot(top_idx, self.num_experts).to(top_w.dtype) * top_w.unsqueeze(-1)
            ).sum(dim=1)
            out_flat = self.experts[0](flat) * expert_w[:, 0:1]
            for e_id in range(1, self.num_experts):
                out_flat = out_flat + self.experts[e_id](flat) * expert_w[:, e_id : e_id + 1]
            routed = out_flat.reshape_as(x)
        else:
            capturing = (not compiling) and x.is_cuda and torch.cuda.is_current_stream_capturing()
            if (
                not torch.is_grad_enabled()
                and x.is_cuda
                and flat.shape[0] > 0
                and (capturing or flat.shape[0] * self.top_k <= 16)
            ):
                stacked = self._get_stacked_experts()
                if stacked is not None:
                    w13, w2 = stacked
                    n_tok, d_in = flat.shape
                    if self.num_experts <= 3 * n_tok * self.top_k:
                        # Roofline-optimal zero-copy dense batched dispatch: reads each expert weight once
                        # (avoids 3x index_select memcpy traffic) and stays 100% CUDA-Graph compatible.
                        e_cnt = self.num_experts
                        h_dim = w2.shape[2]
                        h13 = F.linear(flat.to(w13.dtype), w13.reshape(e_cnt * 2 * h_dim, d_in)).view(
                            n_tok, e_cnt, 2, h_dim
                        )
                        mid = F.silu(h13[:, :, 0, :]) * h13[:, :, 1, :]  # [N, E, H]
                        y_all = torch.bmm(mid.transpose(0, 1), w2.transpose(1, 2)).transpose(0, 1)  # [N, E, D]
                        y_sel = y_all.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, d_in))
                        out_acc = (y_sel * top_w.to(y_sel.dtype).unsqueeze(-1)).sum(dim=1)
                        routed = out_acc.to(x.dtype).reshape_as(x)
                    else:
                        idx_flat = top_idx.reshape(-1)
                        w13_sel = w13.index_select(0, idx_flat)
                        w2_sel = w2.index_select(0, idx_flat)
                        x_rep = flat.to(w13_sel.dtype).repeat_interleave(self.top_k, dim=0).unsqueeze(1)
                        h13 = torch.bmm(x_rep, w13_sel.transpose(1, 2)).squeeze(1)
                        h1, h3 = h13.chunk(2, dim=-1)
                        mid = (F.silu(h1) * h3).unsqueeze(1)
                        y_sel = torch.bmm(mid, w2_sel.transpose(1, 2)).squeeze(1)
                        out_acc = (y_sel.view(n_tok, self.top_k, d_in) * top_w.to(y_sel.dtype).unsqueeze(-1)).sum(dim=1)
                        routed = out_acc.to(x.dtype).reshape_as(x)

            if routed is None and flat.shape[0] == 1 and not torch.is_grad_enabled():
                chosen = top_idx[0].tolist()
                out_acc = self.experts[chosen[0]](flat) * top_w[0, 0]
                for k_slot in range(1, self.top_k):
                    out_acc = out_acc + self.experts[chosen[k_slot]](flat) * top_w[0, k_slot]
                routed = out_acc.reshape_as(x)

            if routed is None:
                out = torch.zeros_like(flat)
                flat_idx = top_idx.reshape(-1)
                flat_w = top_w.reshape(-1, 1)
                tok_idx = torch.arange(flat.shape[0], device=flat.device).repeat_interleave(self.top_k)
                if flat_valid is not None:
                    keep = flat_valid.repeat_interleave(self.top_k)
                    flat_idx = flat_idx[keep]
                    flat_w = flat_w[keep]
                    tok_idx = tok_idx[keep]
                if flat_idx.numel() > 0:
                    order = flat_idx.argsort(stable=False)
                    sorted_exp = flat_idx[order]
                    sorted_tok = tok_idx[order]
                    sorted_w = flat_w[order]
                    counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
                    sorted_in = flat.index_select(0, sorted_tok)
                    expert_outs = []
                    offset = 0
                    for e_id, count in enumerate(counts):
                        if count > 0:
                            expert_outs.append(
                                self.experts[e_id](sorted_in[offset : offset + count])
                                * sorted_w[offset : offset + count]
                            )
                            offset += count
                    if expert_outs:
                        out.index_add_(0, sorted_tok, torch.cat(expert_outs, dim=0))
                routed = out.reshape_as(x)

        if self.shared_expert is not None:
            shared_out = self.shared_expert(x)
            if valid_mask is not None:
                shared_out = shared_out.masked_fill(~valid_mask.reshape(x.shape[:-1]).unsqueeze(-1), 0)
            routed = routed + shared_out
        if pending_post_bwd_delta is not None and self.router_bias is not None:
            rb = self.router_bias
            d_commit = pending_post_bwd_delta
            queue_aux_free_post_backward(
                routed, lambda: apply_aux_free_step(rb, d_commit, zero_center=True),
            )
        return routed


class CausalLocalMixer(nn.Module):
    """Learned low-rank FIR for the most recent inputs (vectorized depthwise conv1d)."""
    def __init__(self, width, lags=3, rank=32):
        super().__init__()
        if lags < 1 or rank < 1:
            raise ValueError("Local lag and rank must be positive")
        self.lags = lags
        self.reduce = nn.Linear(width, rank, bias=False)
        self.expand = nn.Linear(rank, width, bias=False)
        self.taps = nn.Parameter(torch.zeros(lags, rank))

    def forward(self, x, state=None, *, valid_mask=None, reset_mask=None):
        fast = is_fast_mode()
        if _use_fp32_amp_gemm_tensor(x, self.reduce.weight):
            with torch.autocast(device_type="cuda", enabled=False):
                raw = self.reduce(x.float())
        else:
            raw = self.reduce(x)
        if reset_mask is not None:
            if reset_mask.shape != x.shape[:2]:
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, x.shape[:2], x.device)
        if (
            not torch.jit.is_tracing()
            and x.shape[1] == 1
            and valid_mask is None
            and reset_mask is None
            and not (torch.is_grad_enabled() or x.requires_grad)
        ):
            if state is None:
                state = raw.new_zeros((x.shape[0], self.lags, raw.shape[-1]))
            elif not fast and (not isinstance(state, torch.Tensor)
                  or state.shape != (x.shape[0], self.lags, raw.shape[-1])
                  or state.device != x.device or not state.is_floating_point()):
                raise ValueError("Invalid local mixer history state")
            taps_rev = self.taps.flip(0).to(raw.dtype)
            mixed = (state.to(raw.dtype) * taps_rev.unsqueeze(0)).sum(dim=1, keepdim=True)
            next_state = raw if self.lags == 1 else torch.cat((state[:, 1:].to(raw.dtype), raw), dim=1)
            output = self.expand(mixed)
            if not fast and not bool(torch.isfinite(output).all() & torch.isfinite(next_state).all()):
                raise ValueError("Local mixer produced non-finite output or history")
            return output, (next_state if fast else next_state.clone())
        valid_mask = normalize_mask(valid_mask, x.shape[:2], x.device)
        if reset_mask is not None and valid_mask is not None:
            reset_mask = reset_mask & valid_mask
        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            raw = gather_time(raw, order)
            if reset_mask is not None:
                reset_mask = gather_time(reset_mask, order)
        if state is None:
            state = raw.new_zeros((x.shape[0], self.lags, raw.shape[-1]))
        elif not fast and (not isinstance(state, torch.Tensor)
              or state.shape != (x.shape[0], self.lags, raw.shape[-1])
              or state.device != x.device or not state.is_floating_point()):
            raise ValueError("Invalid local mixer history state")
        if not torch.jit.is_tracing() and x.shape[1] == 0:
            return self.expand(raw), state.clone()
        columns = []
        taps = self.taps.to(raw.dtype)
        taps_rev = taps.flip(0)
        conv_w = taps_rev.T.unsqueeze(1)
        rank = raw.shape[-1]
        for start, end, valid, any_valid in mask_spans(valid_mask, x.shape[1]):
            current = raw[:, start:end]
            if any_valid:
                past = torch.cat((state.to(current.dtype), current), dim=1)
                if reset_mask is None:
                    mixed = F.conv1d(past[:, :-1].transpose(1, 2), conv_w, groups=rank).transpose(1, 2)
                    tail = past[:, -self.lags:]
                    if valid is None:
                        state = tail
                    else:
                        state = torch.where(valid[:, None, None], tail, state.to(tail.dtype))
                        mixed = mixed.masked_fill(~valid[:, None, None], 0)
                else:
                    span_len = end - start
                    span_reset = reset_mask[:, start:end]
                    cur_doc = span_reset.to(torch.long).cumsum(dim=1)
                    hist_doc = torch.zeros((x.shape[0], self.lags), device=x.device, dtype=torch.long)
                    all_doc = torch.cat((hist_doc, cur_doc), dim=1)
                    mixed = torch.zeros_like(current)
                    for j in range(self.lags):
                        same_j = all_doc[:, j : j + span_len] == cur_doc
                        mixed = mixed + past[:, j : j + span_len] * same_j.unsqueeze(-1).to(current.dtype) * taps_rev[j]
                    tail = past[:, -self.lags:]
                    tail_doc = all_doc[:, -self.lags:]
                    final_doc = cur_doc[:, -1:]
                    next_state = tail.masked_fill((tail_doc != final_doc).unsqueeze(-1), 0)
                    if valid is None:
                        state = next_state
                    else:
                        state = torch.where(valid[:, None, None], next_state, state.to(next_state.dtype))
                        mixed = mixed.masked_fill(~valid[:, None, None], 0)
            else:
                mixed = torch.zeros_like(current)
            columns.append(mixed)
        merged = torch.cat(columns, dim=1) if len(columns) > 1 else columns[0]
        if _use_fp32_amp_gemm_tensor(merged, self.expand.weight):
            with torch.autocast(device_type="cuda", enabled=False):
                output = self.expand(merged.float())
        else:
            output = self.expand(merged)
        if not fast and not bool(torch.isfinite(output).all() & torch.isfinite(state).all()):
            raise ValueError("Local mixer produced non-finite output or history")
        if order is not None:
            output = gather_time(output, order.argsort(dim=1))
        return output, (state if fast else state.clone())


def memory_output_gate(width, bias):
    gate = nn.Linear(width, 1)
    nn.init.zeros_(gate.weight)
    nn.init.constant_(gate.bias, bias)
    return gate


class LlamaSHRFBlock(nn.Module):
    """Llama/LFM3-style block with SHRF, SHRF-Omega, GQA/SWA attention, or local short-conv memory."""
    def __init__(self, d: int, cfg: SHRFConfig | SHRFDeltaConfig | AttentionConfig | LocalConfig,
                 mlp_hidden: int | None = None, *, local_lags: int = 0, local_rank: int = 32,
                 memory_gate_bias: float | None = None, norm_eps: float = 1e-6,
                 sandwich_norm: bool = False, num_experts: int = 1,
                 num_experts_per_tok: int = 2, moe_aux_weight: float = 0.01,
                 moe_aux_loss_free: bool = False, moe_aux_free_bias_lr: float = 0.001,
                 moe_shared_expert: bool = False):
        super().__init__()
        if cfg.d_model != d:
            raise ValueError("Decoder width must equal the SHRF projection input width")
        self.ln1 = RMSNorm(d, eps=norm_eps)
        if isinstance(cfg, SHRFDeltaConfig):
            self.mem = SHRFDeltaLayer(cfg)
        elif isinstance(cfg, AttentionConfig):
            self.mem = AttentionLayer(cfg)
        elif isinstance(cfg, LocalConfig):
            self.mem = LocalLayer(cfg)
        else:
            self.mem = SHRFLayer(cfg)
        self.local = CausalLocalMixer(d, local_lags, local_rank) if local_lags else None
        self.memory_gate = (memory_output_gate(d, memory_gate_bias)
                            if memory_gate_bias is not None else None)
        self.post_ln1 = RMSNorm(d, eps=norm_eps) if sandwich_norm else None
        self.ln2 = RMSNorm(d, eps=norm_eps)
        hidden = mlp_hidden or int(2.7 * d)
        self.mlp = (
            SwiGLUMoE(
                d,
                hidden,
                num_experts=num_experts,
                top_k=num_experts_per_tok,
                aux_weight=moe_aux_weight,
                aux_loss_free=moe_aux_loss_free,
                aux_free_bias_lr=moe_aux_free_bias_lr,
                shared_expert=moe_shared_expert,
            )
            if num_experts > 1 else SwiGLU(d, hidden)
        )
        self.post_ln2 = RMSNorm(d, eps=norm_eps) if sandwich_norm else None
        self.last_aux = 0.0

    def forward(self, x, state=None, *, write_weight=None, valid_mask=None, reset_mask=None, flex_block_mask=None):
        fast = is_fast_mode()
        valid_mask = normalize_mask(valid_mask, x.shape[:2], x.device)
        if reset_mask is not None:
            if reset_mask.shape != x.shape[:2]:
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, x.shape[:2], x.device)
        normalized = self.ln1(x)
        if self.local is None or state is None:
            mem_state, local_state = state, None
        else:
            mem_state, local_state = state
        with (nullcontext() if fast else stream_transaction()):
            if isinstance(self.mem, SHRFLayer):
                if reset_mask is not None:
                    raise ValueError("reset_mask is not supported for classic SHRFLayer blocks")
                h, state = self.mem(normalized, mem_state, write_weight=write_weight, valid_mask=valid_mask)
            elif isinstance(self.mem, AttentionLayer):
                h, state = self.mem(
                    normalized, mem_state, write_weight=write_weight,
                    valid_mask=valid_mask, reset_mask=reset_mask,
                    flex_block_mask=flex_block_mask,
                )
            else:
                h, state = self.mem(
                    normalized, mem_state, write_weight=write_weight,
                    valid_mask=valid_mask, reset_mask=reset_mask,
                )
            if self.memory_gate is not None:
                h = h * self.memory_gate(normalized).sigmoid()
            if self.local is not None:
                local, local_state = self.local(
                    normalized, local_state, valid_mask=valid_mask, reset_mask=reset_mask,
                )
                h = h + local
                state = (state, local_state)
            if self.post_ln1 is not None:
                h = self.post_ln1(h)
            x = x + h
            ffn_in = self.ln2(x)
            ffn_out = self.mlp(ffn_in, valid_mask=valid_mask) if isinstance(self.mlp, SwiGLUMoE) else self.mlp(ffn_in)
            if self.post_ln2 is not None:
                ffn_out = self.post_ln2(ffn_out)
            x = x + ffn_out
            if not fast and not bool(torch.isfinite(x).all()):
                raise ValueError("SHRF block produced non-finite hidden states")
            mlp_aux = getattr(self.mlp, "last_aux", 0.0)
            mem_aux = getattr(self.mem, "last_aux", 0.0)
            self.last_aux = mem_aux + mlp_aux
        return x, state


def shrf_llama_config(d: int = 512, depth: int = 8, n_trees: int = 4,
                      r: int = 8, q: int = 64) -> SHRFConfig:
    return SHRFConfig(d_model=d, n_trees=n_trees, depth=depth, r_key=r,
                      d_value=q, sketch_rank=8, beam=2, chunk_size=32, tau=0.2)


if __name__ == "__main__":
    cfg = shrf_llama_config(d=128, depth=6)
    blk = LlamaSHRFBlock(128, cfg)
    x = torch.randn(2, 32, 128)
    y, st = blk(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    print("LlamaSHRFBlock OK:", tuple(y.shape), "params", sum(p.numel() for p in blk.parameters()))
