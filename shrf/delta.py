"""SHRF-Omega: Dual-mode routed Delta-Forest memory with O(1) recurrent state."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ._cuda_ops import (
    _cuda_module_available,
    cuda_delta_assoc_sparse_inplace,
    cuda_delta_assoc_wy,
    cuda_delta_assoc_wy_available,
    cuda_delta_salted_route,
    cuda_delta_scan,
    cuda_delta_scan_available,
    cuda_delta_scan_wy,
    cuda_delta_step,
    cuda_delta_step_available,
    cuda_delta_step_inplace,
    cuda_delta_t1_post,
    cuda_delta_t1_prep,
    cuda_fp16_gemm_faster,
)
from ._stream import (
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
    tensor_stamp,
)
from .attention import RotaryEmbedding


@dataclass
class SHRFDeltaConfig:
    """Hyperparameters for the dual-mode semantic + associative Delta-Forest layer."""

    d_model: int = 128
    sem_heads: int = 2
    assoc_slots: int = 4
    r_key: int = 12
    d_value: int = 16
    chunk_size: int = 48
    write_lag: int = 1
    gate_power: float = 1.0
    route_tau: float = 0.1
    assoc_gate_bias: float = -1.0
    load_balance_weight: float = 0.01
    seed: int = 0
    assoc_heads: int = 1
    assoc_top_k: int | None = None
    use_rope: bool = False
    rope_theta: float = 10000.0
    surprise_gate: bool = False
    use_output_gate: bool = False
    strict_checks: bool = True
    use_short_conv: bool = False
    short_conv_size: int = 4
    use_output_norm: bool = False
    assoc_decay: bool = False
    decay_bias_range: tuple[float, float] = (1.5, 5.5)
    beta_scale: float = 1.0
    prior_surprise: bool = False
    randomized_routing: bool = False
    dual_hash_routing: bool = False
    aux_loss_free_balance: bool = False
    aux_free_bias_lr: float = 0.001
    # Opt-in SHRF-v4 knobs (defaults preserve exact v3 behavior)
    decay_mode: str = "sigmoid"
    output_gate_act: str = "sigmoid"
    surprise_mode: str = "linear"
    conv_all_proj: bool = False
    n_householder: int = 1

    def __post_init__(self):
        for name in ("d_model", "sem_heads", "assoc_slots", "r_key", "d_value",
                     "chunk_size", "write_lag", "seed", "assoc_heads", "short_conv_size"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an integer")
        if min(self.d_model, self.sem_heads, self.assoc_slots, self.r_key,
               self.d_value, self.chunk_size, self.assoc_heads) < 1:
            raise ValueError("Model dimensions, head/slot counts, and chunk_size must be positive")
        if self.write_lag not in (0, 1):
            raise ValueError("write_lag must be 0 or 1")
        if self.assoc_top_k is not None:
            if type(self.assoc_top_k) is not int or not 1 <= self.assoc_top_k <= self.assoc_slots:
                raise ValueError("assoc_top_k must be None or an integer in [1, assoc_slots]")
        if not math.isfinite(self.route_tau) or self.route_tau <= 0:
            raise ValueError("route_tau must be finite and positive")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if self.use_rope and self.r_key % 2 != 0:
            raise ValueError("r_key must be even when use_rope=True")
        if not math.isfinite(self.gate_power) or not 1 <= self.gate_power <= 16:
            raise ValueError("gate_power must be finite and in [1, 16]")
        if not math.isfinite(self.assoc_gate_bias):
            raise ValueError("assoc_gate_bias must be finite")
        if not math.isfinite(self.load_balance_weight) or self.load_balance_weight < 0:
            raise ValueError("load_balance_weight must be finite and non-negative")
        if self.short_conv_size < 1:
            raise ValueError("short_conv_size must be positive")
        if isinstance(self.decay_bias_range, list):
            self.decay_bias_range = tuple(float(v) for v in self.decay_bias_range)
        if (
            not isinstance(self.decay_bias_range, tuple)
            or len(self.decay_bias_range) != 2
            or not all(math.isfinite(float(v)) for v in self.decay_bias_range)
            or float(self.decay_bias_range[0]) > float(self.decay_bias_range[1])
        ):
            raise ValueError("decay_bias_range must be an ordered pair of finite floats")
        if not math.isfinite(self.beta_scale) or not 0.0 < self.beta_scale <= 2.0:
            raise ValueError("beta_scale must be finite and in (0, 2]")
        self.randomized_routing = bool(self.randomized_routing)
        self.dual_hash_routing = bool(self.dual_hash_routing)
        if self.dual_hash_routing:
            if self.assoc_slots < 2:
                raise ValueError("dual_hash_routing requires assoc_slots >= 2")
            if self.assoc_top_k is not None and self.assoc_top_k < 2:
                raise ValueError("dual_hash_routing requires assoc_top_k is None or >= 2")
        self.aux_loss_free_balance = bool(self.aux_loss_free_balance)
        if not math.isfinite(self.aux_free_bias_lr) or self.aux_free_bias_lr < 0.0:
            raise ValueError("aux_free_bias_lr must be finite and non-negative")
        if self.decay_mode not in ("sigmoid", "log_space"):
            raise ValueError("decay_mode must be 'sigmoid' or 'log_space'")
        if self.output_gate_act not in ("sigmoid", "silu"):
            raise ValueError("output_gate_act must be 'sigmoid' or 'silu'")
        if self.surprise_mode not in ("linear", "norm"):
            raise ValueError("surprise_mode must be 'linear' or 'norm'")
        self.conv_all_proj = bool(self.conv_all_proj)
        if type(self.n_householder) is not int or self.n_householder not in (1, 2):
            raise ValueError("n_householder must be 1 or 2")

    @property
    def total_heads(self) -> int:
        return self.sem_heads + self.assoc_heads * self.assoc_slots


@dataclass
class SHRFDeltaState:
    memory: Tensor
    previous_key: Tensor
    count: Tensor
    tape: None = None  # Compatibility marker for StreamTransaction.watch
    conv_state: Tensor | None = None
    route_salt: Tensor | None = None


def _prefix_prod_small(x: Tensor) -> Tensor:
    """Exact prefix product along dim -2 for small lengths (<= 8) without cumprod NaN at 0."""
    n = x.shape[-2]
    if n <= 1:
        return x
    p = x
    step = 1
    while step < n:
        ones = x.new_ones((*p.shape[:-2], step, p.shape[-1]))
        shifted = torch.cat((ones, p[..., :-step, :]), dim=-2)
        p = p * shifted
        step *= 2
    return p


def _subchunk_decay_mats(kc: Tensor, qc: Tensor, ac: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build exact chunk decay prefixes and intra-chunk dot matrices without log/exp/clamp."""
    c = kc.shape[-2]
    dec0 = _prefix_prod_small(ac)
    end_dec = dec0[..., -1:, :]
    ones = ac.new_ones((*ac.shape[:-2], 1, ac.shape[-1]))
    if c == 1:
        w_end_dec = ones
    else:
        tail_prod = _prefix_prod_small(ac[..., 1:, :].flip(-2)).flip(-2)
        w_end_dec = torch.cat((tail_prod, ones), dim=-2)

    qk = torch.diag_embed((qc * kc).sum(dim=-1), offset=0)
    kk = qk.new_zeros(qk.shape)
    k_shift = kc
    for d in range(1, c):
        k_shift = k_shift[..., :-1, :] * ac[..., d:, :]
        kk = kk + torch.diag_embed((kc[..., d:, :] * k_shift).sum(dim=-1), offset=-d)
        qk = qk + torch.diag_embed((qc[..., d:, :] * k_shift).sum(dim=-1), offset=-d)
    return dec0, end_dec, w_end_dec, kk, qk


def _delta_scan_chunk(
    kc: Tensor,
    vc: Tensor,
    qc: Tensor,
    ac: Tensor,
    bc: Tensor,
    cur: Tensor,
    eye: Tensor,
) -> tuple[Tensor, Tensor]:
    c = kc.shape[2]
    dec0, end_dec, w_end_dec, kk, qk = _subchunk_decay_mats(kc, qc, ac)
    mat_a = kk * bc.unsqueeze(-1)
    pred0 = torch.matmul(kc * dec0, cur)
    rhs = bc.unsqueeze(-1) * (vc - pred0)
    lhs = eye[:c, :c] + mat_a
    if lhs.dtype != torch.float64:
        w = torch.linalg.solve_triangular(
            lhs.to(torch.float64), rhs.to(torch.float64), upper=False, unitriangular=True,
        ).to(rhs.dtype)
    else:
        w = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    y_c = torch.matmul(qc * dec0, cur) + torch.matmul(qk, w)
    cur = cur * end_dec.transpose(-1, -2) + torch.matmul((kc * w_end_dec).transpose(-1, -2), w)
    return y_c, cur


def _wy_chunk_decay_mats(kc: Tensor, qc: Tensor, ac: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build exact chunk decay prefixes and intra-chunk dot matrices for chunk length C in {<=8, 8*G}."""
    c = kc.shape[-2]
    if c <= 8:
        return _subchunk_decay_mats(kc, qc, ac)
    if c % 8 == 0:
        b = 8
    elif c % 4 == 0:
        b = 4
    else:
        return _subchunk_decay_mats(kc, qc, ac)
    g_cnt = c // b
    r = kc.shape[-1]

    kc_g = kc.unflatten(-2, (g_cnt, b))
    qc_g = qc.unflatten(-2, (g_cnt, b))
    ac_g = ac.unflatten(-2, (g_cnt, b))
    d_sub, p_sub, e_sub, kk_diag, qk_diag = _subchunk_decay_mats(kc_g, qc_g, ac_g)

    p_flat = p_sub.squeeze(-2)  # [..., G, r]
    p_pref = _prefix_prod_small(p_flat)
    ones_g = p_flat.new_ones((*p_flat.shape[:-2], 1, r))
    p_excl_pref = torch.cat((ones_g, p_pref[..., :-1, :]), dim=-2)
    p_excl_suff = (
        torch.cat((_prefix_prod_small(p_flat[..., 1:, :].flip(-2)).flip(-2), ones_g), dim=-2)
        if g_cnt > 1 else ones_g
    )

    dec0 = (d_sub * p_excl_pref.unsqueeze(-2)).flatten(-3, -2)
    end_dec = p_pref[..., -1:, :]
    w_end_dec = (e_sub * p_excl_suff.unsqueeze(-2)).flatten(-3, -2)

    k_in = kc_g * d_sub
    q_in = qc_g * d_sub
    k_out = kc_g * e_sub
    zero_blk = kk_diag.new_zeros((*kk_diag.shape[:-3], b, b))

    kk_grid: list[list[Tensor]] = [[zero_blk] * g_cnt for _ in range(g_cnt)]
    qk_grid: list[list[Tensor]] = [[zero_blk] * g_cnt for _ in range(g_cnt)]
    for g in range(g_cnt):
        kk_grid[g][g] = kk_diag[..., g, :, :]
        qk_grid[g][g] = qk_diag[..., g, :, :]

    ko_prop = k_out[..., :-1, :, :]
    for delta in range(1, g_cnt):
        if delta > 1:
            ko_prop = ko_prop[..., :-1, :, :] * p_sub[..., delta - 1 : g_cnt - 1, :, :]
        ko_t = ko_prop.transpose(-1, -2)
        kk_d = torch.matmul(k_in[..., delta:, :, :], ko_t)
        qk_d = torch.matmul(q_in[..., delta:, :, :], ko_t)
        for idx in range(g_cnt - delta):
            kk_grid[idx + delta][idx] = kk_d[..., idx, :, :]
            qk_grid[idx + delta][idx] = qk_d[..., idx, :, :]

    kk = torch.cat([torch.cat(row, dim=-1) for row in kk_grid], dim=-2)
    qk = torch.cat([torch.cat(row, dim=-1) for row in qk_grid], dim=-2)
    return dec0, end_dec, w_end_dec, kk, qk


def _wy_superchunk(
    ks: Tensor,
    vs: Tensor,
    qs: Tensor,
    as_: Tensor,
    bs: Tensor,
    s0: Tensor,
    eye: Tensor,
    chunk: int,
) -> tuple[Tensor, Tensor]:
    batch, heads, length, r = ks.shape
    q_dim = vs.shape[-1]
    n_chunks = length // chunk
    kc = ks.view(batch, heads, n_chunks, chunk, r)
    vc = vs.view(batch, heads, n_chunks, chunk, q_dim)
    qc = qs.view(batch, heads, n_chunks, chunk, r)
    ac = as_.view(batch, heads, n_chunks, chunk, r)
    bc = bs.view(batch, heads, n_chunks, chunk)

    dec0, end_dec, w_end_dec, kk, qk = _wy_chunk_decay_mats(kc, qc, ac)
    bc_u = bc.unsqueeze(-1)
    mat_a = kk * bc_u
    kc_dec0 = kc * dec0
    qc_dec0 = qc * dec0
    rhs_cat = torch.cat((bc_u * vc, bc_u * kc_dec0), dim=-1)
    lhs = eye + mat_a
    if lhs.dtype != torch.float64:
        sol = torch.linalg.solve_triangular(
            lhs.to(torch.float64), rhs_cat.to(torch.float64), upper=False, unitriangular=True,
        ).to(rhs_cat.dtype)
    else:
        sol = torch.linalg.solve_triangular(lhs, rhs_cat, upper=False, unitriangular=True)
    u_tilde, w_tilde = sol.split((q_dim, r), dim=-1)
    k_end_t = (kc * w_end_dec).transpose(-1, -2)  # [B, H, n_chunks, r, chunk]
    end_dec_t = end_dec.transpose(-1, -2)         # [B, H, n_chunks, r, 1]

    cur = s0
    states_list: list[Tensor] = []
    w_list: list[Tensor] = []
    for n in range(n_chunks):
        states_list.append(cur)
        w_n = u_tilde[:, :, n] - torch.matmul(w_tilde[:, :, n], cur)
        w_list.append(w_n)
        cur = cur * end_dec_t[:, :, n] + torch.matmul(k_end_t[:, :, n], w_n)

    states_in = torch.stack(states_list, dim=2)
    w_all = torch.stack(w_list, dim=2)
    y_part = (torch.matmul(qc_dec0, states_in) + torch.matmul(qk, w_all)).reshape(
        batch, heads, length, q_dim,
    )
    return y_part, cur


def _delta_scan_vec_assoc(
    k: Tensor,
    v: Tensor,
    q: Tensor,
    alpha: Tensor,
    beta: Tensor,
    cur: Tensor,
    sub: int = 32,
) -> tuple[Tensor, Tensor]:
    """Chunkwise WY-representation scan with O(T*C*r + T*r*q) FLOPs and O(T*r + T*q) memory.

    Avoids materializing [B, H, n_chunks, r, r] transition matrices and remains exact
    (including gradients) at zero decay alpha=0.0 without log/exp/clamp.
    """
    del sub
    batch, heads, length, r = k.shape
    if length >= 32:
        chunk = 32
    elif length >= 16:
        chunk = 16
    elif length >= 8:
        chunk = 8
    else:
        chunk = length

    n_full = length // chunk
    rem = length - n_full * chunk
    outs: list[Tensor] = []

    if n_full > 0:
        end_full = n_full * chunk
        eye = torch.eye(chunk, device=k.device, dtype=k.dtype)
        super_len = chunk * 8  # Bound temporary working set to 256 tokens per super-chunk
        use_ckpt = (
            torch.is_grad_enabled()
            and not torch.jit.is_tracing()
            and (batch * heads * end_full * r >= 262144)
            and any(t.requires_grad for t in (k, v, q, alpha, beta, cur))
        )
        for start in range(0, end_full, super_len):
            end = min(start + super_len, end_full)
            ks = k[:, :, start:end]
            vs = v[:, :, start:end]
            qs = q[:, :, start:end]
            as_ = alpha[:, :, start:end]
            bs = beta[:, :, start:end]
            if use_ckpt:
                y_part, cur = checkpoint(
                    _wy_superchunk, ks, vs, qs, as_, bs, cur, eye, chunk,
                    use_reentrant=False,
                )
            else:
                y_part, cur = _wy_superchunk(ks, vs, qs, as_, bs, cur, eye, chunk)
            outs.append(y_part)

    if rem > 0:
        if rem > 8:
            y_rem, cur = _delta_scan_vec_assoc(
                k[:, :, n_full * chunk :], v[:, :, n_full * chunk :], q[:, :, n_full * chunk :],
                alpha[:, :, n_full * chunk :], beta[:, :, n_full * chunk :],
                cur, sub=min(rem, 32),
            )
        else:
            eye_r = torch.eye(rem, device=k.device, dtype=k.dtype)
            y_rem, cur = _delta_scan_chunk(
                k[:, :, n_full * chunk :], v[:, :, n_full * chunk :], q[:, :, n_full * chunk :],
                alpha[:, :, n_full * chunk :], beta[:, :, n_full * chunk :],
                cur, eye_r,
            )
        outs.append(y_rem)

    return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)), cur


@torch.jit.script
def _delta_scan_jit(
    k: Tensor,
    v: Tensor,
    q: Tensor,
    alpha: Tensor,
    beta: Tensor,
    cur: Tensor,
) -> tuple[Tensor, Tensor]:
    length = k.shape[2]
    ys: list[Tensor] = []
    for t in range(length):
        decayed = cur * alpha[:, :, t].unsqueeze(-1)
        kc = k[:, :, t]
        vc = v[:, :, t]
        qc = q[:, :, t]
        pred = torch.matmul(kc.unsqueeze(-2), decayed).squeeze(-2)
        w = beta[:, :, t].unsqueeze(-1) * (vc - pred)
        cur = decayed + kc.unsqueeze(-1) * w.unsqueeze(-2)
        ys.append(torch.matmul(qc.unsqueeze(-2), cur).squeeze(-2))
    return torch.stack(ys, dim=2), cur


def delta_scan(
    k: Tensor,
    v: Tensor,
    q: Tensor,
    alpha: Tensor,
    beta: Tensor,
    state: Tensor | None = None,
    chunk_size: int = 48,
) -> tuple[Tensor, Tensor]:
    """Exact chunkwise parallel & single-step recurrent channel-gated DeltaNet scan.

    Shapes:
      k, q, alpha: [B, H, T, r]
      v:           [B, H, T, q_dim]
      beta:        [B, H, T]
      state:       [B, H, r, q_dim] or None
    """
    batch, heads, length, r = k.shape
    q_dim = v.shape[-1]
    work_dtype = torch.float64 if (
        (state is not None and state.dtype == torch.float64) or k.dtype == torch.float64
    ) else torch.float32
    if state is None:
        state = k.new_zeros((batch, heads, r, q_dim), dtype=work_dtype)
    if length == 0:
        return v.new_empty((batch, heads, 0, q_dim)), state.to(work_dtype)

    orig_dtype = v.dtype
    k, v, q, alpha, beta = (t.to(work_dtype) for t in (k, v, q, alpha, beta))
    cur = state.to(work_dtype)

    if torch.jit.is_tracing():
        y_jit, next_state = _delta_scan_jit(k, v, q, alpha, beta, cur)
        return y_jit.to(orig_dtype), next_state

    # Single-token fast path avoids building C x C triangular matrices.
    if length == 1:
        if not torch.is_grad_enabled() and cuda_delta_step_available(k, v, cur):
            y_cu, next_state = cuda_delta_step(
                k[:, :, 0], v[:, :, 0], q[:, :, 0], alpha[:, :, 0], beta[:, :, 0], cur,
            )
            return y_cu.to(orig_dtype), next_state
        kc = k[:, :, 0]
        vc = v[:, :, 0]
        qc = q[:, :, 0]
        ac = alpha[:, :, 0]
        bc = beta[:, :, 0]
        decayed = cur * ac.unsqueeze(-1)
        pred = torch.matmul(kc.unsqueeze(-2), decayed).squeeze(-2)
        w = bc.unsqueeze(-1) * (vc - pred)
        next_state = decayed + kc.unsqueeze(-1) * w.unsqueeze(-2)
        out = torch.matmul(qc.unsqueeze(-2), next_state)
        return out.to(orig_dtype), next_state

    # Use fused CUDA kernel when available (float32 exact step recurrence in registers).
    if cuda_delta_scan_available(k, v, cur):
        y_cu, next_state = cuda_delta_scan(k, v, q, alpha, beta, cur)
        return y_cu.to(orig_dtype), next_state

    if length >= 16:
        y_all, cur = _delta_scan_vec_assoc(k, v, q, alpha, beta, cur, min(max(chunk_size, 32), 64))
        return y_all.to(orig_dtype), cur

    block = min(chunk_size, 8)
    outputs = []
    eye = torch.eye(block, device=k.device, dtype=work_dtype)

    for start in range(0, length, block):
        end = min(start + block, length)
        y_c, cur = _delta_scan_chunk(
            k[:, :, start:end], v[:, :, start:end], q[:, :, start:end],
            alpha[:, :, start:end], beta[:, :, start:end],
            cur, eye,
        )
        outputs.append(y_c.to(orig_dtype))

    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)), cur


def _topk_softmax(logits: Tensor, top_k: int | None) -> Tensor:
    if top_k is None or top_k >= logits.shape[-1]:
        return logits.softmax(dim=-1)
    vals, idx = logits.topk(top_k, dim=-1)
    probs = vals.softmax(dim=-1)
    out = torch.zeros_like(logits)
    return out.scatter(-1, idx, probs)


def _dual_hash_topk(logits: Tensor, top_k: int) -> tuple[Tensor, Tensor]:
    """Select top-(k//2) slots from table 0 [0, J//2) and top-(k - k//2) from table 1 [J//2, J)."""
    j_total = logits.shape[-1]
    j0 = j_total // 2
    k0 = top_k // 2
    k1 = top_k - k0
    v0, i0 = logits[..., :j0].topk(k0, dim=-1)
    v1, i1 = logits[..., j0:].topk(k1, dim=-1)
    return torch.cat((v0, v1), dim=-1), torch.cat((i0, i1 + j0), dim=-1)


def _route_probs(
    logits: Tensor,
    top_k: int | None,
    dual_hash: bool = False,
    sel_logits: Tensor | None = None,
) -> Tensor:
    """Compute sparse routing probabilities (single-table top-k or 2-table Power-of-Two-Choices).

    When ``sel_logits`` is provided (aux-loss-free balancing), slot indices are chosen using
    ``sel_logits`` while softmax weights are computed exclusively from unbiased ``logits``.
    """
    if top_k is None or top_k >= logits.shape[-1]:
        return (logits if sel_logits is None else sel_logits).softmax(dim=-1)
    score_for_sel = logits if sel_logits is None else sel_logits
    if dual_hash:
        vals, idx = _dual_hash_topk(score_for_sel, top_k)
    else:
        vals, idx = score_for_sel.topk(top_k, dim=-1)
    if sel_logits is not None:
        vals = logits.gather(-1, idx)
    probs = vals.softmax(dim=-1)
    out = torch.zeros_like(logits)
    return out.scatter(-1, idx, probs)


def _balance_probs(logits: Tensor, dual_hash: bool, top_k: int | None = None) -> Tensor:
    """Compute differentiable routing probabilities matching single-table or 2-table top-k."""
    if dual_hash:
        j_total = logits.shape[-1]
        half = j_total // 2
        if top_k is not None and top_k < j_total:
            k0 = top_k // 2
            w0 = float(k0) / float(top_k)
            w1 = 1.0 - w0
        else:
            w0 = w1 = 0.5
        return torch.cat(
            (w0 * logits[..., :half].softmax(dim=-1), w1 * logits[..., half:].softmax(dim=-1)),
            dim=-1,
        )
    return logits.softmax(dim=-1)


def _mix32(x: Tensor) -> Tensor:
    """Bijective 32-bit unsigned integer hash mixer computed safely inside non-negative int64."""
    x = ((x ^ (x >> 16)) * 0x045D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x045D9F3B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def _route_signs(route_salt: Tensor, ah: int, table_idx: int, r: int, dtype: torch.dtype) -> Tensor:
    """Derive deterministic Rademacher {-1, +1} signs of shape [B, ah, 3, r] from int64 route_salt."""
    lo = route_salt & 0xFFFFFFFF
    hi = (route_salt >> 32) & 0xFFFFFFFF
    dev = route_salt.device
    a = torch.arange(ah, device=dev, dtype=torch.int64)[:, None, None]
    m = torch.arange(3, device=dev, dtype=torch.int64)[None, :, None]
    d = torch.arange(r, device=dev, dtype=torch.int64)[None, None, :]
    idx = (((a * 2 + table_idx) * 3 + m) * r + d) & 0xFFFFFFFF
    tag = (idx * 0x09E3779B + 0x7F4A7C15) & 0xFFFFFFFF
    h = _mix32((_mix32((lo[:, None, None, None] ^ tag[None]) & 0xFFFFFFFF) ^ hi[:, None, None, None]) & 0xFFFFFFFF)
    return torch.where((h & 1) == 0, 1.0, -1.0).to(dtype)


def _fwht_norm(v: Tensor) -> Tensor:
    """Exact normalized Fast Walsh-Hadamard Transform along last power-of-2 dimension."""
    p = int(v.shape[-1])
    if p <= 1:
        return v
    h = v
    stride = 1
    while stride < p:
        h2 = h.reshape(*h.shape[:-1], p // (2 * stride), 2, stride)
        a, b = h2[..., 0, :], h2[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(h.shape)
        stride *= 2
    return h * (1.0 / math.sqrt(float(p)))


def apply_salted_orthogonal(x: Tensor, route_salt: Tensor, *, table_idx: int = 0) -> Tensor:
    """Apply exact 3-round overlapping-WHT SORF orthogonal transform Q(salt, head, table) to x.

    Supports arbitrary last-dim ``r >= 1`` (power-of-2 and non-power-of-2 such as ``r = 12``),
    is exact orthogonal (``Q^T Q = I``), fully differentiable w.r.t. ``x``, CUDA-Graph-safe,
    and bit-exact reproducible across PyTorch CPU/CUDA and native Rust.

    Args:
      x: Tensor of shape ``[ah, J, r]`` or ``[B, ah, J, r]``.
      route_salt: Tensor of shape ``[B]`` with ``int64`` per-stream salts.
      table_idx: Independent table index in ``{0, 1}`` (used by ``dual_hash_routing``).
    """
    if x.ndim == 3:
        x_in = x.unsqueeze(0).expand(route_salt.shape[0], -1, -1, -1)
    elif x.ndim == 4:
        x_in = x
    else:
        raise ValueError("apply_salted_orthogonal expects x with shape [ah, J, r] or [B, ah, J, r]")
    ah = int(x_in.shape[1])
    r = int(x_in.shape[-1])
    signs = _route_signs(route_salt, ah, table_idx, r, x_in.dtype)  # [B, ah, 3, r]
    p = 1 << (r.bit_length() - 1)
    y = x_in
    for m in range(3):
        y = y * signs[:, :, m : m + 1, :]
        if p > 1:
            if p == r:
                y = _fwht_norm(y)
            else:
                y = torch.cat((_fwht_norm(y[..., :p]), y[..., p:]), dim=-1)
                y = torch.cat((y[..., : r - p], _fwht_norm(y[..., r - p :])), dim=-1)
    return y


class _FP32LinearFn(torch.autograd.Function):
    """FP32 SGEMM linear forward & backward immune to outer FP16-AMP/native non-Tensor-Core slowdown."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, bias: Tensor | None, out_dtype: torch.dtype | None) -> Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = None if bias is None else bias.dtype
        with torch.amp.autocast("cuda", enabled=False):
            wf = weight if weight.dtype == torch.float32 else weight.float()
            bf = None if bias is None else (bias if bias.dtype == torch.float32 else bias.float())
            out = F.linear(x.float(), wf, bf)
            if out_dtype is not None and out.dtype != out_dtype:
                out = out.to(out_dtype)
            return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, weight = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        with torch.amp.autocast("cuda", enabled=False):
            g_f = grad_out.float()
            g2 = g_f.reshape(-1, g_f.shape[-1])
            wf = weight if weight.dtype == torch.float32 else weight.float()
            gx = torch.mm(g2, wf).reshape_as(x).to(x.dtype) if need_x else None
            gw = torch.mm(g2.T, x.float().reshape(-1, x.shape[-1])).to(weight.dtype) if need_w else None
            gb = g2.sum(dim=0).to(ctx.bias_dtype) if (ctx.has_bias and need_b) else None
        return gx, gw, gb, None


def _fp32_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None, out_dtype: torch.dtype | None = None) -> Tensor:
    if not torch.is_grad_enabled() or torch.jit.is_tracing():
        with torch.amp.autocast("cuda", enabled=False):
            wf = weight if weight.dtype == torch.float32 else weight.float()
            bf = None if bias is None else (bias if bias.dtype == torch.float32 else bias.float())
            out = F.linear(x.float(), wf, bf)
            return out if (out_dtype is None or out.dtype == out_dtype) else out.to(out_dtype)
    return _FP32LinearFn.apply(x, weight, bias, out_dtype)


def _use_fp32_amp_gemm(x: Tensor, weight: Tensor) -> bool:
    """Return True when bypassing FP16 GEMM (AMP or native half) avoids non-Tensor-Core slowdown."""
    if not x.is_cuda or x.ndim < 2 or x.shape[1] <= 1:
        return False
    is_amp_fp16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
    is_native_fp16 = weight.dtype == torch.float16 and x.dtype == torch.float16
    if is_amp_fp16 or is_native_fp16:
        return not cuda_fp16_gemm_faster(x.device)
    return False


class SHRFDeltaLayer(nn.Module):
    """Dual-Mode Routed Delta-Forest sequence memory layer.

    Combines:
      1. Multi-timescale semantic KDA heads (lag=0, channel-wise decay, optional RoPE, delta rule).
      2. Persistent key-routed associative delta leaves (lag=1 successor binding,
         shared key manifold with zero-init query offset, write-gated persistence,
         multi-head & optional sparse top-k Mixture-of-Memory-Slots, optional surprise modulation,
         and exact delta overwrite).
    """

    def __init__(self, cfg: SHRFDeltaConfig):
        super().__init__()
        self.cfg = cfg
        gen = torch.Generator().manual_seed(cfg.seed)
        ah = cfg.assoc_heads

        # Semantic branch (lag=0, channel-wise multi-timescale forgetting)
        self.sq = nn.Linear(cfg.d_model, cfg.sem_heads * cfg.r_key, bias=False)
        self.sk = nn.Linear(cfg.d_model, cfg.sem_heads * cfg.r_key, bias=False)
        self.sv = nn.Linear(cfg.d_model, cfg.sem_heads * cfg.d_value, bias=False)
        self.s_alpha = nn.Linear(cfg.d_model, cfg.sem_heads * cfg.r_key)
        nn.init.zeros_(self.s_alpha.weight)
        lo_bias, hi_bias = float(cfg.decay_bias_range[0]), float(cfg.decay_bias_range[1])
        if cfg.decay_mode == "log_space":
            nn.init.zeros_(self.s_alpha.bias)
            if cfg.use_rope and cfg.r_key % 2 == 0:
                a_log_1d = -torch.linspace(math.log(4.0), math.log(16384.0), cfg.r_key // 2).repeat(2)
            else:
                a_log_1d = -torch.linspace(math.log(4.0), math.log(16384.0), cfg.r_key)
            self.s_A_log = nn.Parameter(a_log_1d.unsqueeze(0).repeat(cfg.sem_heads, 1))
            self.s_dt_bias = nn.Parameter(torch.zeros(cfg.sem_heads, cfg.r_key))
        else:
            with torch.no_grad():
                if cfg.use_rope and cfg.r_key % 2 == 0:
                    half_bias = torch.linspace(lo_bias, hi_bias, cfg.r_key // 2)
                    self.s_alpha.bias.copy_(half_bias.repeat(2).repeat(cfg.sem_heads))
                else:
                    self.s_alpha.bias.copy_(torch.linspace(lo_bias, hi_bias, cfg.r_key).repeat(cfg.sem_heads))
            self.s_A_log = None
            self.s_dt_bias = None
        self.s_beta = nn.Linear(cfg.d_model, cfg.sem_heads)
        nn.init.zeros_(self.s_beta.weight)
        nn.init.constant_(self.s_beta.bias, 0.0)
        if cfg.n_householder == 2:
            self.sk2 = nn.Linear(cfg.d_model, cfg.sem_heads * cfg.r_key, bias=False)
            self.sv2 = nn.Linear(cfg.d_model, cfg.sem_heads * cfg.d_value, bias=False)
            self.s_beta2 = nn.Linear(cfg.d_model, cfg.sem_heads)
            nn.init.zeros_(self.s_beta2.weight)
            nn.init.constant_(self.s_beta2.bias, 0.0)
        else:
            self.sk2 = None
            self.sv2 = None
            self.s_beta2 = None

        # Associative branch (lag=1 successor binding, shared key manifold, persistent state)
        self.ak = nn.Linear(cfg.d_model, ah * cfg.r_key, bias=False)
        self.aq_delta = nn.Linear(cfg.d_model, ah * cfg.r_key, bias=False)
        nn.init.zeros_(self.aq_delta.weight)
        self.av = nn.Linear(cfg.d_model, ah * cfg.d_value, bias=False)
        if ah == 1:
            route_init = F.normalize(torch.randn(cfg.assoc_slots, cfg.r_key, generator=gen), dim=-1)
            self.a_route = nn.Parameter(route_init)
            self.a_rbias = nn.Parameter(torch.zeros(cfg.assoc_slots))
        else:
            route_init = F.normalize(torch.randn(ah, cfg.assoc_slots, cfg.r_key, generator=gen), dim=-1)
            self.a_route = nn.Parameter(route_init)
            self.a_rbias = nn.Parameter(torch.zeros(ah, cfg.assoc_slots))
        self.a_beta = nn.Linear(cfg.d_model, ah)
        nn.init.zeros_(self.a_beta.weight)
        nn.init.constant_(self.a_beta.bias, cfg.assoc_gate_bias)
        if cfg.assoc_decay:
            self.a_alpha = nn.Linear(cfg.d_model, ah * cfg.r_key)
            nn.init.zeros_(self.a_alpha.weight)
            with torch.no_grad():
                self.a_alpha.bias.copy_(torch.linspace(max(lo_bias, 0.5), hi_bias, cfg.r_key).repeat(ah))
        else:
            self.a_alpha = None

        if cfg.use_short_conv:
            conv_dim = self._conv_dim()
            self.short_conv = nn.Conv1d(conv_dim, conv_dim, kernel_size=cfg.short_conv_size, groups=conv_dim, bias=True)
        else:
            self.short_conv = None

        self.sem_rope = RotaryEmbedding(cfg.r_key, cfg.rope_theta, 1.0, "half") if cfg.use_rope else None
        if cfg.surprise_gate or cfg.prior_surprise:
            if cfg.surprise_mode == "norm":
                self.a_surprise = None
                self.a_surprise_scale = nn.Parameter(torch.zeros(ah))
            else:
                self.a_surprise = nn.Linear(cfg.sem_heads * cfg.d_value, ah, bias=False)
                nn.init.zeros_(self.a_surprise.weight)
                self.a_surprise_scale = None
        else:
            self.a_surprise = None
            self.a_surprise_scale = None

        self.o_norm = nn.Parameter(torch.ones(cfg.sem_heads + ah, cfg.d_value)) if cfg.use_output_norm else None

        if cfg.use_output_gate:
            self.o_gate = nn.Linear(cfg.d_model, (cfg.sem_heads + ah) * cfg.d_value, bias=True)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
        else:
            self.o_gate = None

        self.W_o = nn.Linear((cfg.sem_heads + ah) * cfg.d_value, cfg.d_model, bias=False)
        self._stream_owner = uuid4().hex
        self._cfg_stamp = tuple(
            (name, value)
            for name, value in vars(cfg).items()
            if name not in ("chunk_size", "strict_checks")
        )
        self.last_aux = 0.0
        self._w_cat_cache = None
        self._route_cache = None
        self._base_route_cache = None
        self._pending_load_sum: Tensor | None = None
        self._pending_weight_sum: Tensor | None = None

    def _conv_dim(self) -> int:
        c = self.cfg
        base = 2 * c.sem_heads * c.r_key
        if c.conv_all_proj:
            return base + c.sem_heads * c.d_value + 2 * c.assoc_heads * c.r_key + c.assoc_heads * c.d_value
        return base

    def _stream_stamp(self):
        tensors = [
            self.sq.weight, self.sk.weight, self.sv.weight,
            self.s_alpha.weight, self.s_alpha.bias, self.s_beta.weight, self.s_beta.bias,
            self.ak.weight, self.aq_delta.weight, self.av.weight,
            self.a_route, self.a_rbias, self.a_beta.weight, self.a_beta.bias,
        ]
        if self.s_A_log is not None:
            tensors.extend((self.s_A_log, self.s_dt_bias))
        if self.sk2 is not None:
            tensors.extend((self.sk2.weight, self.sv2.weight, self.s_beta2.weight, self.s_beta2.bias))
        if self.a_alpha is not None:
            tensors.extend((self.a_alpha.weight, self.a_alpha.bias))
        if self.short_conv is not None:
            tensors.append(self.short_conv.weight)
            if self.short_conv.bias is not None:
                tensors.append(self.short_conv.bias)
        if self.o_norm is not None:
            tensors.append(self.o_norm)
        if self.a_surprise is not None:
            tensors.append(self.a_surprise.weight)
        if self.a_surprise_scale is not None:
            tensors.append(self.a_surprise_scale)
        if self.o_gate is not None:
            tensors.extend((self.o_gate.weight, self.o_gate.bias))
        versions = tuple(tensor_stamp(t) for t in tensors)
        return self._cfg_stamp, versions

    def _bind_state(self, state: SHRFDeltaState):
        state._owner = self._stream_owner
        state._stamp = self._stream_stamp()

    def _check_owner(self, state: SHRFDeltaState):
        owner = getattr(state, "_owner", None)
        if owner is not None and owner != self._stream_owner:
            raise ValueError("Recurrent state belongs to a different SHRF delta layer")
        if owner is not None and state._stamp != self._stream_stamp():
            raise ValueError("Memory parameters changed. Initialize an empty state.")

    def state_bytes(self, batch: int = 1, dtype: torch.dtype | None = None) -> int:
        if type(batch) is not int or batch < 0:
            raise ValueError("Batch size must be a non-negative integer")
        if dtype is None:
            dtype = torch.float64 if self.ak.weight.dtype == torch.float64 else torch.float32
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("SHRF delta accumulators require float32 or float64")
        c = self.cfg
        elem_size = 8 if dtype == torch.float64 else 4
        floats = c.total_heads * c.r_key * c.d_value + c.assoc_heads * c.r_key
        conv_floats = (
            self._conv_dim() * (c.short_conv_size - 1)
            if (c.use_short_conv and c.short_conv_size > 1) else 0
        )
        conv_elem_size = self.ak.weight.element_size()
        salt_bytes = 8 if (c.randomized_routing or c.dual_hash_routing) else 0
        return batch * (floats * elem_size + conv_floats * conv_elem_size + 8 + salt_bytes)

    def init_state(
        self,
        B: int,
        device=None,
        dtype=None,
        *,
        bind: bool = True,
        route_salt: Tensor | None = None,
    ) -> SHRFDeltaState:
        c = self.cfg
        device = self.ak.weight.device if device is None else device
        dtype = (torch.float64 if self.ak.weight.dtype == torch.float64 else torch.float32) if dtype is None else dtype
        memory = torch.zeros((B, c.total_heads, c.r_key, c.d_value), device=device, dtype=dtype)
        previous_key = torch.zeros((B, c.assoc_heads, c.r_key), device=device, dtype=dtype)
        count = torch.zeros(B, device=device, dtype=torch.long)
        conv_state = (
            torch.zeros(
                (B, self._conv_dim(), c.short_conv_size - 1),
                device=device,
                dtype=self.ak.weight.dtype,
            )
            if (c.use_short_conv and c.short_conv_size > 1) else None
        )
        if c.randomized_routing or c.dual_hash_routing:
            if route_salt is None:
                if self.training:
                    salt = torch.randint(-(1 << 63), (1 << 63) - 1, (B,), device=device, dtype=torch.int64)
                else:
                    row = torch.arange(B, device=device, dtype=torch.int64)
                    seed_i = int(c.seed) & 0xFFFFFFFF
                    lo = _mix32((row ^ (seed_i ^ 0x5A5A5A5A)) & 0xFFFFFFFF)
                    hi = _mix32(((row * 0x9E3779B1 + 1) ^ (seed_i ^ 0x3C6EF372)) & 0xFFFFFFFF)
                    salt = lo | ((hi & 0x7FFFFFFF) << 32)
            else:
                if (
                    not isinstance(route_salt, Tensor)
                    or route_salt.shape != (B,)
                    or route_salt.is_floating_point()
                    or route_salt.is_complex()
                ):
                    raise ValueError("route_salt must be an integer tensor with shape [batch]")
                salt = route_salt.to(device=device, dtype=torch.int64).clone()
        else:
            salt = None
        state = SHRFDeltaState(
            memory=memory, previous_key=previous_key, count=count, conv_state=conv_state, route_salt=salt,
        )
        if bind and not torch.compiler.is_compiling():
            self._bind_state(state)
        return state

    def _collect_proj_weights_and_biases(self):
        c = self.cfg
        H_s, ah, r, q = c.sem_heads, c.assoc_heads, c.r_key, c.d_value
        weights: list[Tensor] = [
            self.sq.weight,
            self.sk.weight,
            self.sv.weight,
            self.ak.weight,
            self.aq_delta.weight,
            self.av.weight,
            self.s_alpha.weight,
            self.s_beta.weight,
            self.a_beta.weight,
        ]
        splits: list[int] = [H_s * r, H_s * r, H_s * q, ah * r, ah * r, ah * q, H_s * r, H_s, ah]
        biases: list[Tensor] = [self.s_alpha.bias, self.s_beta.bias, self.a_beta.bias]
        if self.a_alpha is not None:
            weights.append(self.a_alpha.weight)
            splits.append(ah * r)
            biases.append(self.a_alpha.bias)
        if self.o_gate is not None:
            weights.append(self.o_gate.weight)
            splits.append((H_s + ah) * q)
            biases.append(self.o_gate.bias)
        return weights, biases, splits

    def _build_b_cat(self, ref: Tensor, biases: list[Tensor], splits: list[int]) -> Tensor:
        zero_prefix = sum(splits[:6])
        return torch.cat([ref.new_zeros(zero_prefix), *(b.to(ref.dtype) for b in biases)], dim=0)

    def _fused_proj_tensor(self, x: Tensor):
        weights, biases, splits = self._collect_proj_weights_and_biases()
        tracked = (*weights, *biases)
        fp32_amp = _use_fp32_amp_gemm(x, weights[0])
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not any(t.is_inference() for t in tracked)
        ):
            key = (x.device, tuple((id(t), t.data_ptr(), t._version, t.dtype) for t in tracked))
            cached = self._w_cat_cache
            if cached is not None and cached[0] == key:
                w_cat, b_cat = cached[1], cached[2]
            else:
                capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
                if not capturing:
                    with torch.inference_mode(False), torch.no_grad():
                        w_cat = torch.cat(weights, dim=0)
                        b_cat = self._build_b_cat(w_cat, biases, splits)
                    self._w_cat_cache = (key, w_cat, b_cat)
                else:
                    w_cat = torch.cat(weights, dim=0)
                    b_cat = self._build_b_cat(w_cat, biases, splits)
            if fp32_amp:
                return _fp32_linear(x, w_cat, b_cat, out_dtype=None), splits
            return F.linear(x, w_cat, b_cat), splits
        w_cat = torch.cat(weights, dim=0)
        b_cat = self._build_b_cat(w_cat, biases, splits)
        if fp32_amp:
            return _fp32_linear(x, w_cat, b_cat, out_dtype=None), splits
        return F.linear(x, w_cat, b_cat), splits

    def _fused_projections(self, x: Tensor):
        proj, splits = self._fused_proj_tensor(x)
        parts = proj.split(splits, dim=-1)
        sq_r, sk_r, sv_r, ak_raw, aq_d, av_r, sa_r, sb_r, ab_r = parts[:9]
        idx = 9
        a_alpha_r = None
        if self.a_alpha is not None:
            a_alpha_r = parts[idx]
            idx += 1
        o_gate_r = None
        if self.o_gate is not None:
            o_gate_r = parts[idx]
        conv_cat = proj[:, :, : self._conv_dim()]
        return sq_r, sk_r, sv_r, ak_raw, aq_d, av_r, sa_r, sb_r, ab_r, a_alpha_r, o_gate_r, conv_cat

    def _get_scaled_route_params(self, dtype: torch.dtype):
        c = self.cfg
        inv_tau = 1.0 / c.route_tau
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not self.a_route.is_inference()
            and not self.a_rbias.is_inference()
        ):
            key = (
                self.a_route.device,
                dtype,
                id(self.a_route), self.a_route.data_ptr(), self.a_route._version,
                id(self.a_rbias), self.a_rbias.data_ptr(), self.a_rbias._version,
                c.route_tau,
            )
            cached = self._route_cache
            if cached is not None and cached[0] == key:
                return cached[1], cached[2]
            capturing = self.a_route.is_cuda and torch.cuda.is_current_stream_capturing()
            if not capturing:
                with torch.inference_mode(False), torch.no_grad():
                    rd_t = F.normalize(self.a_route.to(dtype), dim=-1, eps=1e-6).transpose(-1, -2).contiguous() * inv_tau
                    rb = self.a_rbias.to(dtype) * inv_tau
                self._route_cache = (key, rd_t, rb)
            else:
                rd_t = F.normalize(self.a_route.to(dtype), dim=-1, eps=1e-6).transpose(-1, -2).contiguous() * inv_tau
                rb = self.a_rbias.to(dtype) * inv_tau
            return rd_t, rb
        rd_t = F.normalize(self.a_route.to(dtype), dim=-1, eps=1e-6).transpose(-1, -2) * inv_tau
        rb = self.a_rbias.to(dtype) * inv_tau
        return rd_t, rb

    def _get_base_route_params(self, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """Return normalized [ah, J, r] base routing anchors and scaled [ah, J] bias."""
        c = self.cfg
        inv_tau = 1.0 / c.route_tau
        ah = c.assoc_heads
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not self.a_route.is_inference()
            and not self.a_rbias.is_inference()
        ):
            key = (
                self.a_route.device,
                dtype,
                id(self.a_route), self.a_route.data_ptr(), self.a_route._version,
                id(self.a_rbias), self.a_rbias.data_ptr(), self.a_rbias._version,
                c.route_tau,
            )
            cached = self._base_route_cache
            if cached is not None and cached[0] == key:
                return cached[1], cached[2]
            capturing = self.a_route.is_cuda and torch.cuda.is_current_stream_capturing()
            if not capturing:
                with torch.inference_mode(False), torch.no_grad():
                    base = F.normalize(self.a_route.to(dtype), dim=-1, eps=1e-6)
                    base_3d = (base.unsqueeze(0) if ah == 1 else base).contiguous()
                    rb = (self.a_rbias.to(dtype).unsqueeze(0) if ah == 1 else self.a_rbias.to(dtype)).contiguous() * inv_tau
                self._base_route_cache = (key, base_3d, rb)
            else:
                base = F.normalize(self.a_route.to(dtype), dim=-1, eps=1e-6)
                base_3d = (base.unsqueeze(0) if ah == 1 else base).contiguous()
                rb = (self.a_rbias.to(dtype).unsqueeze(0) if ah == 1 else self.a_rbias.to(dtype)).contiguous() * inv_tau
            return base_3d, rb
        base = F.normalize(self.a_route.to(dtype), dim=-1, eps=1e-6)
        base_3d = base.unsqueeze(0) if ah == 1 else base
        rb = (self.a_rbias.to(dtype).unsqueeze(0) if ah == 1 else self.a_rbias.to(dtype)) * inv_tau
        return base_3d, rb

    def effective_route_params(
        self,
        route_salt: Tensor | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return unit-norm effective routing anchors and unscaled biases for deterministic or salted routing.

        Returns:
          ``(route_dir, route_bias)`` where ``route_bias`` has shape ``[ah, J]`` and ``route_dir``
          has shape ``[B, ah, J, r]`` when salted (``randomized_routing`` or ``dual_hash_routing``
          with non-None ``route_salt``) or ``[ah, J, r]`` when deterministic.
        """
        c = self.cfg
        ah = c.assoc_heads
        target_dtype = (
            (torch.float64 if self.a_route.dtype == torch.float64 else torch.float32)
            if dtype is None else dtype
        )
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            base_3d, _ = self._get_base_route_params(target_dtype)
        else:
            base = F.normalize(self.a_route.to(target_dtype), dim=-1, eps=1e-6)
            base_3d = base.unsqueeze(0) if ah == 1 else base
        rb_2d = self.a_rbias.to(target_dtype).unsqueeze(0) if ah == 1 else self.a_rbias.to(target_dtype)
        if not (c.randomized_routing or c.dual_hash_routing) or route_salt is None:
            return base_3d, rb_2d
        if (
            not torch.is_grad_enabled()
            and not torch.jit.is_tracing()
            and not torch.compiler.is_compiling()
            and base_3d.is_cuda
            and route_salt.is_cuda
            and target_dtype == torch.float32
            and c.r_key <= 128
            and _cuda_module_available()
        ):
            return cuda_delta_salted_route(base_3d, route_salt, c.dual_hash_routing, 1.0), rb_2d
        if c.dual_hash_routing:
            j0 = c.assoc_slots // 2
            rd0 = apply_salted_orthogonal(base_3d[:, :j0], route_salt, table_idx=0)
            rd1 = apply_salted_orthogonal(base_3d[:, j0:], route_salt, table_idx=1)
            return torch.cat((rd0, rd1), dim=-2), rb_2d
        return apply_salted_orthogonal(base_3d, route_salt, table_idx=0), rb_2d

    def compute_route_probs(
        self,
        keys: Tensor,
        route_salt: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute exact routing logits and sparse slot probabilities ``[B, T, ah, J]`` for ``keys``.

        Accepts ``keys`` of shape ``[B, T, ah, r]`` (or ``[B, T, r]`` when ``assoc_heads == 1``).
        """
        c = self.cfg
        ah = c.assoc_heads
        if keys.ndim == 3 and ah == 1:
            k_4d = keys.unsqueeze(2)
        elif keys.ndim == 4 and keys.shape[2] == ah:
            k_4d = keys
        else:
            raise ValueError(f"Expected keys of shape [B, T, {ah}, {c.r_key}]")
        work_dtype = torch.float32 if k_4d.dtype in (torch.float16, torch.bfloat16) else k_4d.dtype
        k_norm = F.normalize(k_4d.to(work_dtype), dim=-1, eps=1e-6)
        with torch.autocast(device_type=keys.device.type, enabled=False):
            route_dir, route_bias = self.effective_route_params(route_salt, dtype=work_dtype)
            inv_tau = 1.0 / c.route_tau
            base_logits = torch.matmul(k_norm.transpose(1, 2), route_dir.transpose(-1, -2)).transpose(1, 2) * inv_tau
            if c.aux_loss_free_balance:
                sel_logits = base_logits + route_bias.detach().clone() * inv_tau
                probs = _route_probs(base_logits, c.assoc_top_k, c.dual_hash_routing, sel_logits=sel_logits)
                logits = sel_logits
            else:
                logits = base_logits + route_bias * inv_tau
                probs = _route_probs(logits, c.assoc_top_k, c.dual_hash_routing)
        return logits, probs

    def _prewarm_fused_projections(self) -> None:
        """Populate non-inference _w_cat_cache and _route_cache before CUDA Graph capture."""
        weights, biases, splits = self._collect_proj_weights_and_biases()
        if weights[0].is_cuda:
            cuda_fp16_gemm_faster(weights[0].device)
        tracked = (*weights, *biases)
        if not any(t.is_inference() for t in tracked):
            key = (weights[0].device, tuple((id(t), t.data_ptr(), t._version, t.dtype) for t in tracked))
            cached = self._w_cat_cache
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    w_cat = torch.cat(weights, dim=0)
                    b_cat = self._build_b_cat(w_cat, biases, splits)
                    self._w_cat_cache = (key, w_cat, b_cat)
        if not self.a_route.is_inference() and not self.a_rbias.is_inference():
            work_dtype = torch.float64 if self.ak.weight.dtype == torch.float64 else torch.float32
            inv_tau = 1.0 / self.cfg.route_tau
            rkey = (
                self.a_route.device,
                work_dtype,
                id(self.a_route), self.a_route.data_ptr(), self.a_route._version,
                id(self.a_rbias), self.a_rbias.data_ptr(), self.a_rbias._version,
                self.cfg.route_tau,
            )
            rcached = self._route_cache
            if rcached is None or rcached[0] != rkey:
                with (
                    torch.inference_mode(False),
                    torch.no_grad(),
                    torch.autocast(device_type=self.a_route.device.type, enabled=False),
                ):
                    rd_t = (
                        F.normalize(self.a_route.to(work_dtype), dim=-1, eps=1e-6).transpose(-1, -2).contiguous()
                        * inv_tau
                    )
                    rb = self.a_rbias.to(work_dtype) * inv_tau
                    self._route_cache = (rkey, rd_t, rb)
            bcached = self._base_route_cache
            if bcached is None or bcached[0] != rkey:
                with (
                    torch.inference_mode(False),
                    torch.no_grad(),
                    torch.autocast(device_type=self.a_route.device.type, enabled=False),
                ):
                    ah = self.cfg.assoc_heads
                    base = F.normalize(self.a_route.to(work_dtype), dim=-1, eps=1e-6)
                    base_3d = (base.unsqueeze(0) if ah == 1 else base).contiguous()
                    rb_2d = (
                        self.a_rbias.to(work_dtype).unsqueeze(0) if ah == 1 else self.a_rbias.to(work_dtype)
                    ).contiguous() * inv_tau
                    self._base_route_cache = (rkey, base_3d, rb_2d)

    @staticmethod
    def _ensure_mutable_state(state: SHRFDeltaState) -> None:
        """Clone state tensors if copy-on-write shared or created under inference_mode outside it."""
        cow = getattr(state, "_cow_shared", False)
        need_inf_clone = (not torch.is_inference_mode_enabled()) and (
            state.memory.is_inference()
            or state.previous_key.is_inference()
            or state.count.is_inference()
            or (state.conv_state is not None and state.conv_state.is_inference())
            or (state.route_salt is not None and state.route_salt.is_inference())
        )
        if cow or need_inf_clone:
            state.memory = state.memory.clone()
            state.previous_key = state.previous_key.clone()
            state.count = state.count.clone()
            if state.conv_state is not None:
                state.conv_state = state.conv_state.clone()
            if state.route_salt is not None:
                state.route_salt = state.route_salt.clone()
            state._cow_shared = False

    def _span_t1_fused_cuda(self, x: Tensor, state: SHRFDeltaState):
        """Ultra-low-launch-overhead T=1 CUDA fast path (CUDA-Graph-safe, strictly in-place)."""
        c = self.cfg
        H_s, ah, J, r, q = c.sem_heads, c.assoc_heads, c.assoc_slots, c.r_key, c.d_value

        self._ensure_mutable_state(state)

        proj_3d, splits = self._fused_proj_tensor(x)
        proj = proj_3d[:, 0]

        k_sz = c.short_conv_size if self.short_conv is not None else 0
        conv_w = self.short_conv.weight.squeeze(1) if self.short_conv is not None else None
        conv_b = self.short_conv.bias if self.short_conv is not None else None
        if k_sz > 0 and proj.dtype != conv_w.dtype:
            proj = proj.to(conv_w.dtype)
        inv_freq = None
        if self.sem_rope is not None:
            inv_freq = self.sem_rope.inv_freq
            if inv_freq.dtype != torch.float32:
                inv_freq = inv_freq.float()

        sq_s, sk_s, sv_s, sa_s, sb_s, ak_s, aq_s, av_s, ab_r, a_alpha_s = cuda_delta_t1_prep(
            proj,
            state.conv_state if k_sz > 1 else None,
            conv_w,
            conv_b,
            inv_freq,
            state.count,
            H_s, ah, r, q, k_sz, c.beta_scale, self.a_alpha is not None,
        )

        if self.a_surprise is not None:
            if c.prior_surprise:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    pred_0 = torch.matmul((sk_s * sa_s).unsqueeze(-2), state.memory[:, :H_s]).squeeze(-2)
                y_sem_t = cuda_delta_step_inplace(sk_s, sv_s, sq_s, sa_s, sb_s, state.memory, 0)
                surprise_err = (sv_s - pred_0).flatten(1)
            else:
                y_sem_t = cuda_delta_step_inplace(sk_s, sv_s, sq_s, sa_s, sb_s, state.memory, 0)
                surprise_err = (sv_s - y_sem_t[:, :, 0]).flatten(1)
            if _use_fp32_amp_gemm(surprise_err, self.a_surprise.weight):
                ab_r = ab_r + _fp32_linear(surprise_err, self.a_surprise.weight, self.a_surprise.bias, out_dtype=ab_r.dtype)
            else:
                ab_r = ab_r + self.a_surprise(surprise_err.to(self.a_surprise.weight.dtype)).to(ab_r.dtype)
        else:
            y_sem_t = cuda_delta_step_inplace(sk_s, sv_s, sq_s, sa_s, sb_s, state.memory, 0)

        abeta = ab_r.sigmoid()
        if c.gate_power != 1.0:
            abeta = abeta.pow(c.gate_power)
        if c.beta_scale != 1.0:
            abeta = abeta * c.beta_scale
        if c.write_lag:
            ak_w = state.previous_key
            abeta = abeta * (state.count > 0).to(abeta.dtype).unsqueeze(-1)
        else:
            ak_w = ak_s

        with torch.autocast(device_type=x.device.type, enabled=False):
            k_top = c.assoc_top_k
            if c.randomized_routing or c.dual_hash_routing:
                base_3d, rb_2d = self._get_base_route_params(torch.float32)
                inv_tau = 1.0 / c.route_tau
                rd_eff = cuda_delta_salted_route(
                    base_3d, state.route_salt, c.dual_hash_routing, inv_tau,
                )  # [B, ah, J, r]
                qa_cat = torch.stack((aq_s, ak_w), dim=2)  # [B, ah, 2, r]
                rw_base = torch.matmul(qa_cat, rd_eff.transpose(-1, -2))
                rw = rw_base + rb_2d.unsqueeze(0).unsqueeze(2)
                if c.dual_hash_routing:
                    r_vals, r_idx = _dual_hash_topk(rw[:, :, 0], k_top)
                    w_vals, w_idx = _dual_hash_topk(rw[:, :, 1], k_top)
                else:
                    r_vals, r_idx = rw[:, :, 0].topk(k_top, dim=-1)
                    w_vals, w_idx = rw[:, :, 1].topk(k_top, dim=-1)
                if c.aux_loss_free_balance:
                    r_vals = rw_base[:, :, 0].gather(-1, r_idx)
                    w_vals = rw_base[:, :, 1].gather(-1, w_idx)
            else:
                rd_t, rb = self._get_scaled_route_params(torch.float32)
                if ah == 1:
                    qa_cat = torch.stack((aq_s[:, 0], ak_w[:, 0]), dim=1)  # [B, 2, r]
                    rw_base = torch.matmul(qa_cat, rd_t)  # [B, 2, J]
                    rw = rw_base + rb
                    r_vals, r_idx = rw[:, 0:1].topk(k_top, dim=-1)  # [B, 1, k_top]
                    w_vals, w_idx = rw[:, 1:2].topk(k_top, dim=-1)
                    if c.aux_loss_free_balance:
                        r_vals = rw_base[:, 0:1].gather(-1, r_idx)
                        w_vals = rw_base[:, 1:2].gather(-1, w_idx)
                else:
                    qa_cat = torch.stack((aq_s, ak_w), dim=2)  # [B, ah, 2, r]
                    rw_base = torch.matmul(qa_cat, rd_t)  # [B, ah, 2, J]
                    rw = rw_base + rb.unsqueeze(1)
                    r_vals, r_idx = rw[:, :, 0].topk(k_top, dim=-1)  # [B, ah, k_top]
                    w_vals, w_idx = rw[:, :, 1].topk(k_top, dim=-1)
                    if c.aux_loss_free_balance:
                        r_vals = rw_base[:, :, 0].gather(-1, r_idx)
                        w_vals = rw_base[:, :, 1].gather(-1, w_idx)
            r_probs = r_vals.softmax(dim=-1)
            w_probs = w_vals.softmax(dim=-1)
            w_beta = abeta.unsqueeze(-1) * w_probs

        y_ass_h = cuda_delta_assoc_sparse_inplace(
            ak_w,
            av_s,
            aq_s,
            a_alpha_s if self.a_alpha is not None else None,
            w_idx,
            w_beta,
            r_idx,
            r_probs,
            state.memory,
            H_s,
            J,
        )

        o_gate_r = proj[:, -splits[-1]:] if self.o_gate is not None else None
        y_cat = cuda_delta_t1_post(
            y_sem_t,
            y_ass_h,
            self.o_norm,
            o_gate_r,
            ak_s,
            state.previous_key,
            state.count,
            self.W_o.weight,
        )
        if _use_fp32_amp_gemm(y_cat, self.W_o.weight):
            out_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else self.W_o.weight.dtype
            return _fp32_linear(y_cat, self.W_o.weight, self.W_o.bias, out_dtype=out_dt), None
        return self.W_o(y_cat), None

    def _span(self, x, state, write_weight, valid_batch, balance, reset_mask=None):
        c = self.cfg
        B, T, _ = x.shape
        H_s, ah, J, r, q = c.sem_heads, c.assoc_heads, c.assoc_slots, c.r_key, c.d_value

        strict = c.strict_checks and not is_fast_mode() and not torch.compiler.is_compiling()
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        can_inplace_cuda = (
            not tracing
            and not torch.compiler.is_compiling()
            and T == 1
            and reset_mask is None
            and c.n_householder == 1
            and not strict
            and not torch.is_grad_enabled()
            and valid_batch is None
            and state.memory.is_cuda
            and state.memory.dtype == torch.float32
            and state.previous_key.dtype == torch.float32
            and state.previous_key.is_contiguous()
            and state.count.is_contiguous()
            and state.memory.stride(-1) == 1
            and state.memory.stride(-2) == q
            and r <= 128
            and q <= 128
            and _cuda_module_available()
        )
        if (
            can_inplace_cuda
            and write_weight is None
            and not balance
            and c.decay_mode == "sigmoid"
            and c.output_gate_act == "sigmoid"
            and c.surprise_mode == "linear"
            and not c.conv_all_proj
            and c.assoc_top_k is not None
            and c.assoc_top_k < J
            and (
                not (c.randomized_routing or c.dual_hash_routing)
                or (
                    state.route_salt is not None
                    and state.route_salt.is_cuda
                    and state.route_salt.dtype == torch.int64
                    and state.route_salt.is_contiguous()
                )
            )
            and (
                self.short_conv is None
                or (
                    (self.short_conv.bias is None or self.short_conv.bias.dtype == self.short_conv.weight.dtype)
                    and (
                        state.conv_state is None
                        or (
                            state.conv_state.dtype == self.short_conv.weight.dtype
                            and state.conv_state.is_contiguous()
                        )
                    )
                )
            )
        ):
            return self._span_t1_fused_cuda(x, state)

        doc_id = reset_mask.to(torch.long).cumsum(dim=1) if reset_mask is not None else None
        keep_reset = (~reset_mask) if reset_mask is not None else None

        fp32_amp = _use_fp32_amp_gemm(x, self.sq.weight)
        sq_r, sk_r, sv_r, ak_raw, aq_d, av_r, sa_r, sb_r, ab_r, a_alpha_r, o_gate_r, conv_cat = (
            self._fused_projections(x)
        )

        next_conv = None
        if self.short_conv is not None:
            conv_dim = self._conv_dim()
            qk_in = conv_cat.transpose(1, 2)  # [B, conv_dim, T] without extra torch.cat
            k_sz = c.short_conv_size
            raw_b = self.short_conv.bias
            if k_sz == 1:
                w_c = self.short_conv.weight.to(qk_in.dtype)
                b_c = None if raw_b is None else raw_b.to(qk_in.dtype)
                y_c = F.conv1d(qk_in, w_c, b_c, groups=conv_dim)
            elif reset_mask is not None:
                full_c = torch.cat((state.conv_state.to(qk_in.dtype), qk_in), dim=-1)
                full_doc = torch.cat((doc_id.new_zeros((B, k_sz - 1)), doc_id), dim=1)
                w_c = self.short_conv.weight.squeeze(1).to(qk_in.dtype)
                y_c = qk_in * w_c[:, -1].view(1, conv_dim, 1)
                if raw_b is not None:
                    y_c = y_c + raw_b.to(qk_in.dtype).view(1, conv_dim, 1)
                zero_c = qk_in.new_zeros(())
                for d in range(1, k_sz):
                    off = k_sz - 1 - d
                    tap = full_c[:, :, off : off + T]
                    same_doc = (full_doc[:, off : off + T] == doc_id).unsqueeze(1)
                    y_c = y_c + torch.where(same_doc, tap, zero_c) * w_c[:, off].view(1, conv_dim, 1)
                tail_c = full_c[:, :, -(k_sz - 1):]
                tail_doc = full_doc[:, -(k_sz - 1):]
                next_conv = torch.where(
                    (tail_doc == doc_id[:, -1:]).unsqueeze(1),
                    tail_c,
                    zero_c,
                ).to(state.conv_state.dtype).contiguous()
            elif not tracing and T == 1 and not (torch.is_grad_enabled() or x.requires_grad):
                conv_prev = state.conv_state.to(qk_in.dtype)
                w_c = self.short_conv.weight.squeeze(1).to(qk_in.dtype)
                y_c = (
                    (conv_prev * w_c[:, :-1].unsqueeze(0)).sum(dim=-1)
                    + qk_in[:, :, 0] * w_c[:, -1].unsqueeze(0)
                )
                if raw_b is not None:
                    y_c = y_c + raw_b.to(qk_in.dtype).unsqueeze(0)
                y_c = y_c.unsqueeze(-1)
                next_conv = (
                    torch.cat((state.conv_state[:, :, 1:], qk_in.to(state.conv_state.dtype)), dim=-1)
                    if k_sz > 2
                    else qk_in.to(state.conv_state.dtype)
                )
            else:
                full_c = torch.cat((state.conv_state.to(qk_in.dtype), qk_in), dim=-1)
                w_c = self.short_conv.weight.to(full_c.dtype)
                b_c = None if raw_b is None else raw_b.to(full_c.dtype)
                y_c = F.conv1d(full_c, w_c, b_c, groups=conv_dim)
                next_conv = full_c[:, :, -(k_sz - 1):].to(state.conv_state.dtype).contiguous()
            y_act = F.silu(y_c).transpose(1, 2)
            if c.conv_all_proj:
                sq_r, sk_r, sv_r, ak_raw, aq_d, av_r = y_act.split(
                    (H_s * r, H_s * r, H_s * q, ah * r, ah * r, ah * q), dim=-1,
                )
            else:
                sq_r, sk_r = y_act.split(H_s * r, dim=-1)

        work_dtype = torch.float32 if sq_r.dtype in (torch.float16, torch.bfloat16) else sq_r.dtype
        sq = F.normalize(sq_r.to(work_dtype).unflatten(-1, (H_s, r)).transpose(1, 2), dim=-1, eps=1e-6)
        sk = F.normalize(sk_r.to(work_dtype).unflatten(-1, (H_s, r)).transpose(1, 2), dim=-1, eps=1e-6)
        sv = sv_r.unflatten(-1, (H_s, q)).transpose(1, 2)
        sa_h = sa_r.to(work_dtype).unflatten(-1, (H_s, r))
        if c.decay_mode == "log_space":
            dt = F.softplus(sa_h + self.s_dt_bias.to(work_dtype))
            log_alpha = -torch.exp(self.s_A_log.to(work_dtype).clamp(-20.0, 10.0)) * dt
            if c.use_rope and r % 2 == 0:
                half = r // 2
                la_half = 0.5 * (log_alpha[..., :half] + log_alpha[..., half:])
                log_alpha = torch.cat((la_half, la_half), dim=-1)
            s_alpha = torch.exp(log_alpha).transpose(1, 2)
        else:
            if c.use_rope and r % 2 == 0:
                half = r // 2
                sa_half = 0.5 * (sa_h[..., :half] + sa_h[..., half:])
                sa_h = torch.cat((sa_half, sa_half), dim=-1)
            s_alpha = sa_h.sigmoid().transpose(1, 2)
        if keep_reset is not None:
            s_alpha = torch.where(keep_reset[:, None, :, None], s_alpha, s_alpha.new_zeros(()))
        s_beta = sb_r.to(work_dtype).sigmoid().transpose(1, 2)
        if c.beta_scale != 1.0:
            s_beta = s_beta * c.beta_scale

        sk2 = sv2 = s_beta2 = None
        if self.sk2 is not None:
            if fp32_amp:
                sk2_r = _fp32_linear(x, self.sk2.weight, None, out_dtype=None)
                sv2_r = _fp32_linear(x, self.sv2.weight, None, out_dtype=None)
                sb2_r = _fp32_linear(x, self.s_beta2.weight, self.s_beta2.bias, out_dtype=None)
            else:
                sk2_r = self.sk2(x)
                sv2_r = self.sv2(x)
                sb2_r = self.s_beta2(x)
            sk2 = F.normalize(sk2_r.to(work_dtype).unflatten(-1, (H_s, r)).transpose(1, 2), dim=-1, eps=1e-6)
            sv2 = sv2_r.unflatten(-1, (H_s, q)).transpose(1, 2)
            s_beta2 = sb2_r.to(work_dtype).sigmoid().transpose(1, 2)
            if c.beta_scale != 1.0:
                s_beta2 = s_beta2 * c.beta_scale

        positions = None
        if reset_mask is not None:
            t_idx = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, T)
            doc_start = torch.where(reset_mask, t_idx, torch.zeros_like(t_idx)).cummax(dim=1).values
            positions = (t_idx - doc_start) + torch.where(
                doc_id == 0, state.count.unsqueeze(1), torch.zeros_like(doc_id),
            )
        if self.sem_rope is not None:
            if positions is None:
                if not tracing and T == 1:
                    positions = state.count.unsqueeze(1)
                else:
                    rel_pos = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0)
                    positions = state.count.unsqueeze(1) + rel_pos
            sq, sk = self.sem_rope.apply(sq, sk, positions)
            if sk2 is not None:
                _, sk2 = self.sem_rope.apply(sk2, sk2, positions)

        if write_weight is not None:
            ww_s = write_weight.unsqueeze(1).to(s_beta.dtype)
            s_beta = s_beta * ww_s
            if s_beta2 is not None:
                s_beta2 = s_beta2 * ww_s

        ak_raw_h = ak_raw.to(work_dtype).unflatten(-1, (ah, r))  # [B, T, ah, r]
        ak = F.normalize(ak_raw_h, dim=-1, eps=1e-6)
        aq = F.normalize(ak_raw_h + aq_d.to(work_dtype).unflatten(-1, (ah, r)), dim=-1, eps=1e-6)
        av = av_r.unflatten(-1, (ah, q))  # [B, T, ah, q]

        if can_inplace_cuda:
            self._ensure_mutable_state(state)

        has_surprise = (self.a_surprise is not None) or (self.a_surprise_scale is not None)
        if self.sk2 is not None:
            sk_2t = torch.stack((sk, sk2), dim=3).reshape(B, H_s, 2 * T, r)
            sv_2t = torch.stack((sv, sv2.to(sv.dtype)), dim=3).reshape(B, H_s, 2 * T, q)
            sq_2t = torch.stack((sq.new_zeros(sq.shape), sq), dim=3).reshape(B, H_s, 2 * T, r)
            sa_2t = torch.stack((s_alpha, s_alpha.new_ones(s_alpha.shape)), dim=3).reshape(B, H_s, 2 * T, r)
            sb_2t = torch.stack((s_beta, s_beta2), dim=3).reshape(B, H_s, 2 * T)
            if has_surprise and c.prior_surprise:
                prior_dtype = torch.float64 if state.memory.dtype == torch.float64 else work_dtype
                if not tracing and T == 1:
                    ka0 = (sk[:, :, 0] * s_alpha[:, :, 0]).to(prior_dtype)
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        pred_0 = torch.matmul(
                            ka0.unsqueeze(-2), state.memory[:, :H_s].to(prior_dtype),
                        ).squeeze(-2).unsqueeze(2)
                        y_2t, next_sem_mem = delta_scan(
                            sk_2t, sv_2t, sq_2t, sa_2t, sb_2t, state.memory[:, :H_s], chunk_size=c.chunk_size,
                        )
                    y_sem_t = y_2t[:, :, 1::2]
                    pred_prior = pred_0
                elif (
                    not tracing
                    and work_dtype == torch.float32
                    and state.memory.dtype == torch.float32
                    and cuda_delta_scan_available(sk_2t, sv_2t.to(torch.float32), state.memory[:, :H_s])
                ):
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_2t, next_sem_mem, pred_2t = cuda_delta_scan_wy(
                            sk_2t, sv_2t.to(torch.float32), sq_2t, sa_2t, sb_2t, state.memory[:, :H_s],
                            return_pred=True,
                        )
                    y_sem_t = y_2t[:, :, 1::2]
                    pred_prior = pred_2t[:, :, 0::2]
                else:
                    ka0 = (sk[:, :, 0] * s_alpha[:, :, 0]).to(prior_dtype)
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        pred_0 = torch.matmul(
                            ka0.unsqueeze(-2), state.memory[:, :H_s].to(prior_dtype),
                        ).squeeze(-2).unsqueeze(2)
                    q_prior_2t = torch.cat((sk_2t[:, :, 1:] * sa_2t[:, :, 1:], sk_2t.new_zeros((B, H_s, 1, r))), dim=2)
                    sem_init = state.memory[:, :H_s]
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_both, mem_both = delta_scan(
                            torch.cat((sk_2t, sk_2t), dim=1),
                            torch.cat((sv_2t, sv_2t), dim=1),
                            torch.cat((sq_2t, q_prior_2t), dim=1),
                            torch.cat((sa_2t, sa_2t), dim=1),
                            torch.cat((sb_2t, sb_2t), dim=1),
                            torch.cat((sem_init, sem_init), dim=1),
                            chunk_size=c.chunk_size,
                        )
                    y_sem_t = y_both[:, :H_s, 1::2]
                    next_sem_mem = mem_both[:, :H_s]
                    pred_prior = torch.cat((pred_0.to(y_both.dtype), y_both[:, H_s:, 1:-1:2]), dim=2)
                y_sem = y_sem_t.transpose(1, 2).flatten(-2)
                surprise_err = sv.transpose(1, 2).flatten(-2) - pred_prior.transpose(1, 2).flatten(-2).to(sv.dtype)
            else:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    y_2t, next_sem_mem = delta_scan(
                        sk_2t, sv_2t, sq_2t, sa_2t, sb_2t, state.memory[:, :H_s], chunk_size=c.chunk_size,
                    )
                y_sem_t = y_2t[:, :, 1::2]
                y_sem = y_sem_t.transpose(1, 2).flatten(-2)
                surprise_err = (sv.transpose(1, 2).flatten(-2) - y_sem.to(sv.dtype)) if has_surprise else None
            if has_surprise:
                if self.a_surprise_scale is not None:
                    err_norm = torch.sqrt(
                        surprise_err.to(work_dtype).square().mean(dim=-1, keepdim=True) + 1e-6,
                    )
                    ab_r = ab_r + (err_norm * self.a_surprise_scale.to(work_dtype)).to(ab_r.dtype)
                elif _use_fp32_amp_gemm(surprise_err, self.a_surprise.weight):
                    ab_r = ab_r + _fp32_linear(surprise_err, self.a_surprise.weight, self.a_surprise.bias, out_dtype=ab_r.dtype)
                else:
                    ab_r = ab_r + self.a_surprise(surprise_err.to(self.a_surprise.weight.dtype)).to(ab_r.dtype)
        elif has_surprise:
            # Causal two-stage scan so surprise uses exact semantic causal predictions
            if c.prior_surprise:
                prior_dtype = torch.float64 if state.memory.dtype == torch.float64 else work_dtype
                if not tracing and T == 1:
                    ka0 = (sk[:, :, 0] * s_alpha[:, :, 0]).to(prior_dtype)
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        pred_0 = torch.matmul(
                            ka0.unsqueeze(-2), state.memory[:, :H_s].to(prior_dtype),
                        ).squeeze(-2).unsqueeze(2)  # [B, H_s, 1, q]
                    if can_inplace_cuda:
                        sv_step = sv[:, :, 0].to(work_dtype)
                        y_sem_t = cuda_delta_step_inplace(
                            sk[:, :, 0], sv_step, sq[:, :, 0], s_alpha[:, :, 0], s_beta[:, :, 0], state.memory, 0,
                        )
                        next_sem_mem = state.memory[:, :H_s]
                    else:
                        with torch.autocast(device_type=x.device.type, enabled=False):
                            y_sem_t, next_sem_mem = delta_scan(
                                sk, sv, sq, s_alpha, s_beta, state.memory[:, :H_s], chunk_size=c.chunk_size,
                            )
                    pred_prior = pred_0
                elif (
                    not tracing
                    and work_dtype == torch.float32
                    and state.memory.dtype == torch.float32
                    and cuda_delta_scan_available(sk, sv.to(torch.float32), state.memory[:, :H_s])
                ):
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_sem_t, next_sem_mem, pred_prior = cuda_delta_scan_wy(
                            sk, sv.to(torch.float32), sq, s_alpha, s_beta, state.memory[:, :H_s],
                            return_pred=True,
                        )
                else:
                    ka0 = (sk[:, :, 0] * s_alpha[:, :, 0]).to(prior_dtype)
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        pred_0 = torch.matmul(
                            ka0.unsqueeze(-2), state.memory[:, :H_s].to(prior_dtype),
                        ).squeeze(-2).unsqueeze(2)  # [B, H_s, 1, q]
                    q_prior = torch.cat((sk[:, :, 1:] * s_alpha[:, :, 1:], sk.new_zeros((B, H_s, 1, r))), dim=2)
                    sem_init = state.memory[:, :H_s]
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_both, mem_both = delta_scan(
                            torch.cat((sk, sk), dim=1),
                            torch.cat((sv, sv), dim=1),
                            torch.cat((sq, q_prior), dim=1),
                            torch.cat((s_alpha, s_alpha), dim=1),
                            torch.cat((s_beta, s_beta), dim=1),
                            torch.cat((sem_init, sem_init), dim=1),
                            chunk_size=c.chunk_size,
                        )
                    y_sem_t = y_both[:, :H_s]
                    next_sem_mem = mem_both[:, :H_s]
                    pred_prior = torch.cat((pred_0.to(y_both.dtype), y_both[:, H_s:, :-1]), dim=2)
                y_sem = y_sem_t.transpose(1, 2).flatten(-2)
                surprise_err = sv.transpose(1, 2).flatten(-2) - pred_prior.transpose(1, 2).flatten(-2).to(sv.dtype)
            else:
                if can_inplace_cuda:
                    sv_step = sv[:, :, 0].to(work_dtype)
                    y_sem_t = cuda_delta_step_inplace(
                        sk[:, :, 0], sv_step, sq[:, :, 0], s_alpha[:, :, 0], s_beta[:, :, 0], state.memory, 0,
                    )
                    next_sem_mem = state.memory[:, :H_s]
                else:
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_sem_t, next_sem_mem = delta_scan(
                            sk, sv, sq, s_alpha, s_beta, state.memory[:, :H_s], chunk_size=c.chunk_size,
                        )
                y_sem = y_sem_t.transpose(1, 2).flatten(-2)
                surprise_err = sv.transpose(1, 2).flatten(-2) - y_sem.to(sv.dtype)
            if self.a_surprise_scale is not None:
                err_norm = torch.sqrt(
                    surprise_err.to(work_dtype).square().mean(dim=-1, keepdim=True) + 1e-6,
                )
                ab_r = ab_r + (err_norm * self.a_surprise_scale.to(work_dtype)).to(ab_r.dtype)
            elif _use_fp32_amp_gemm(surprise_err, self.a_surprise.weight):
                ab_r = ab_r + _fp32_linear(surprise_err, self.a_surprise.weight, self.a_surprise.bias, out_dtype=ab_r.dtype)
            else:
                ab_r = ab_r + self.a_surprise(surprise_err.to(self.a_surprise.weight.dtype)).to(ab_r.dtype)
        else:
            y_sem_t = next_sem_mem = None

        abeta = ab_r.to(work_dtype).sigmoid()  # [B, T, ah]
        if c.gate_power != 1.0:
            abeta = abeta.pow(c.gate_power)
        if c.beta_scale != 1.0:
            abeta = abeta * c.beta_scale
        if write_weight is not None:
            abeta = abeta * write_weight.unsqueeze(-1).to(abeta.dtype)

        write_active = None
        if c.write_lag:
            first_valid_bool = state.count > 0  # [B]
            first_valid = first_valid_bool.to(abeta.dtype)
            prev_k = state.previous_key.to(ak.dtype).unsqueeze(1)  # [B, 1, ah, r]
            if not tracing and T == 1:
                ak_w = prev_k
                abeta = abeta * first_valid[:, None, None]
                write_active = first_valid_bool.unsqueeze(1)
            else:
                ak_w = torch.cat((prev_k, ak[:, :-1]), dim=1)  # [B, T, ah, r]
                abeta = torch.cat((abeta[:, :1] * first_valid[:, None, None], abeta[:, 1:]), dim=1)
                write_active = torch.cat(
                    (first_valid_bool.unsqueeze(1), torch.ones((B, T - 1), device=x.device, dtype=torch.bool)),
                    dim=1,
                )
            if keep_reset is not None:
                ak_w = torch.where(keep_reset[:, :, None, None], ak_w, ak_w.new_zeros(()))
                abeta = torch.where(keep_reset[:, :, None], abeta, abeta.new_zeros(()))
                write_active = write_active & keep_reset
        else:
            ak_w = ak

        with torch.autocast(device_type=x.device.type, enabled=False):
            inv_tau = 1.0 / c.route_tau
            if c.randomized_routing or c.dual_hash_routing:
                route_dir, route_bias = self.effective_route_params(state.route_salt, dtype=aq.dtype)
                qa_cat = torch.cat((aq, ak_w), dim=1).transpose(1, 2)  # [B, ah, 2*T, r]
                base_rw = torch.matmul(qa_cat, route_dir.transpose(-1, -2)).transpose(1, 2) * inv_tau
                rb_scaled = route_bias * inv_tau
                if ah == 1:
                    base_rw = base_rw[:, :, 0]
                    rb_scaled = rb_scaled[0]
            else:
                rd_t, rb_scaled = self._get_scaled_route_params(aq.dtype)
                if ah == 1:
                    qa_cat = torch.cat((aq[:, :, 0], ak_w[:, :, 0]), dim=1)  # [B, 2*T, r]
                    base_rw = torch.matmul(qa_cat, rd_t)  # [B, 2*T, J]
                else:
                    qa_cat = torch.cat((aq, ak_w), dim=1).transpose(1, 2)  # [B, ah, 2*T, r]
                    base_rw = torch.matmul(qa_cat, rd_t).transpose(1, 2)  # [B, 2*T, ah, J]

            if c.aux_loss_free_balance:
                rb_sel = rb_scaled.detach().clone()
                sel_rw = base_rw + rb_sel
                r_read_logits, r_write_logits = base_rw.chunk(2, dim=1)
                sel_read_logits, sel_write_logits = sel_rw.chunk(2, dim=1)
            else:
                rw_logits = base_rw + rb_scaled
                r_read_logits, r_write_logits = rw_logits.chunk(2, dim=1)
                sel_read_logits = sel_write_logits = None

        in_place_updated = False
        r_read_bal = r_write_bal = None
        r_read_logits_4d = r_write_logits_4d = None
        # True O(top_k) sparse execution for single-token inference when assoc_top_k < J.
        if (
            not tracing
            and T == 1
            and c.assoc_top_k is not None
            and c.assoc_top_k < J
            and not torch.is_grad_enabled()
        ):
            if ah == 1:
                r_read_logits = r_read_logits.unsqueeze(2)
                r_write_logits = r_write_logits.unsqueeze(2)
                if sel_read_logits is not None:
                    sel_read_logits = sel_read_logits.unsqueeze(2)
                    sel_write_logits = sel_write_logits.unsqueeze(2)
            k_top = c.assoc_top_k
            r_score = r_read_logits[:, 0] if sel_read_logits is None else sel_read_logits[:, 0]
            w_score = r_write_logits[:, 0] if sel_write_logits is None else sel_write_logits[:, 0]
            if c.dual_hash_routing:
                r_vals, r_idx = _dual_hash_topk(r_score, k_top)  # [B, ah, k_top]
                w_vals, w_idx = _dual_hash_topk(w_score, k_top)
            else:
                r_vals, r_idx = r_score.topk(k_top, dim=-1)  # [B, ah, k_top]
                w_vals, w_idx = w_score.topk(k_top, dim=-1)
            if sel_read_logits is not None:
                r_vals = r_read_logits[:, 0].gather(-1, r_idx)
                w_vals = r_write_logits[:, 0].gather(-1, w_idx)
            r_probs = r_vals.softmax(dim=-1)
            w_probs = w_vals.softmax(dim=-1)

            if y_sem_t is None:
                if can_inplace_cuda:
                    y_sem_t = cuda_delta_step_inplace(
                        sk[:, :, 0], sv[:, :, 0].to(work_dtype), sq[:, :, 0],
                        s_alpha[:, :, 0], s_beta[:, :, 0], state.memory, 0,
                    )
                    next_sem_mem = state.memory[:, :H_s]
                else:
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_sem_t, next_sem_mem = delta_scan(
                            sk, sv, sq, s_alpha, s_beta, state.memory[:, :H_s], chunk_size=c.chunk_size,
                        )
                y_sem = y_sem_t.transpose(1, 2).flatten(-2)

            if can_inplace_cuda:
                a_opt = a_alpha_r[:, 0].to(work_dtype).sigmoid().view(B, ah, r) if a_alpha_r is not None else None
                w_beta = abeta[:, 0].to(work_dtype).unsqueeze(-1) * w_probs.to(work_dtype)
                y_ass_h = cuda_delta_assoc_sparse_inplace(
                    ak_w[:, 0].to(work_dtype),
                    av[:, 0].to(work_dtype),
                    aq[:, 0].to(work_dtype),
                    a_opt,
                    w_idx,
                    w_beta,
                    r_idx,
                    r_probs.to(work_dtype),
                    state.memory,
                    H_s,
                    J,
                )
                y_ass = y_ass_h.unsqueeze(1).flatten(-2)
                next_mem = state.memory
                in_place_updated = True
            else:
                acc_dtype = torch.float64 if state.memory.dtype == torch.float64 else torch.float32
                ass_mem = state.memory[:, H_s:].to(acc_dtype).view(B, ah, J, r, q)
                if a_alpha_r is not None:
                    a_alpha_step = a_alpha_r.to(acc_dtype).sigmoid().view(B, ah, 1, r, 1)
                    if keep_reset is not None:
                        a_alpha_step = torch.where(
                            keep_reset[:, 0][:, None, None, None, None],
                            a_alpha_step,
                            a_alpha_step.new_zeros(()),
                        )
                    ass_mem = ass_mem * a_alpha_step
                elif keep_reset is not None:
                    ass_mem = torch.where(
                        keep_reset[:, 0][:, None, None, None, None],
                        ass_mem,
                        ass_mem.new_zeros(()),
                    )
                w_mem = ass_mem.gather(2, w_idx[..., None, None].expand(-1, -1, -1, r, q))
                ak_w_step = ak_w[:, 0].to(acc_dtype).unsqueeze(2)  # [B, ah, 1, r]
                av_step = av[:, 0].to(acc_dtype).unsqueeze(2)    # [B, ah, 1, q]
                ab_step = (abeta[:, 0].to(acc_dtype).unsqueeze(-1) * w_probs.to(acc_dtype))  # [B, ah, k_top]
                with torch.autocast(device_type=x.device.type, enabled=False):
                    pred_w = torch.matmul(ak_w_step.unsqueeze(-2), w_mem).squeeze(-2)
                    delta_w = ab_step.unsqueeze(-1) * (av_step - pred_w)
                    w_mem_new = w_mem + ak_w_step.unsqueeze(-1) * delta_w.unsqueeze(-2)
                    next_ass_mem = ass_mem.scatter(2, w_idx[..., None, None].expand(-1, -1, -1, r, q), w_mem_new)

                    r_mem = next_ass_mem.gather(2, r_idx[..., None, None].expand(-1, -1, -1, r, q))
                    aq_step = aq[:, 0].to(acc_dtype).unsqueeze(2)  # [B, ah, 1, r]
                    y_r = torch.matmul(aq_step.unsqueeze(-2), r_mem).squeeze(-2)  # [B, ah, k_top, q]
                    y_ass = (y_r * r_probs.to(acc_dtype).unsqueeze(-1)).sum(dim=2).unsqueeze(1).flatten(-2)  # [B, 1, ah*q]
                next_mem = torch.cat((next_sem_mem, next_ass_mem.view(B, ah * J, r, q)), dim=1)
            if balance:
                r_read_logits_4d = r_read_logits
                r_write_logits_4d = r_write_logits
                r_read_bal = torch.zeros_like(r_read_logits[:, 0]).scatter(-1, r_idx, r_probs).unsqueeze(1)
                r_write_bal = torch.zeros_like(r_write_logits[:, 0]).scatter(-1, w_idx, w_probs).unsqueeze(1)
        else:
            r_read_logits_4d = r_read_logits.unsqueeze(2) if ah == 1 else r_read_logits
            r_write_logits_4d = r_write_logits.unsqueeze(2) if ah == 1 else r_write_logits
            sel_read_4d = (
                None if sel_read_logits is None
                else (sel_read_logits.unsqueeze(2) if ah == 1 else sel_read_logits)
            )
            sel_write_4d = (
                None if sel_write_logits is None
                else (sel_write_logits.unsqueeze(2) if ah == 1 else sel_write_logits)
            )
            r_read = _route_probs(r_read_logits_4d, c.assoc_top_k, c.dual_hash_routing, sel_logits=sel_read_4d)
            r_write = _route_probs(r_write_logits_4d, c.assoc_top_k, c.dual_hash_routing, sel_logits=sel_write_4d)
            if balance:
                r_read_bal = r_read
                r_write_bal = r_write

            use_broadcast_assoc_wy = (
                not tracing
                and T > 1
                and J > 1
                and work_dtype == torch.float32
                and state.memory.dtype == torch.float32
                and (r >= 32 or (J >= 8 and T >= 256))
                and cuda_delta_assoc_wy_available(ak_w.transpose(1, 2), av.to(torch.float32).transpose(1, 2), state.memory)
            )
            if use_broadcast_assoc_wy:
                if y_sem_t is None:
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        y_sem_t, next_sem_mem = delta_scan(
                            sk, sv, sq, s_alpha, s_beta, state.memory[:, :H_s], chunk_size=c.chunk_size,
                        )
                    y_sem = y_sem_t.transpose(1, 2).flatten(-2)
                ak_w_a = ak_w.transpose(1, 2)
                aq_a = aq.transpose(1, 2)
                av_a = av.to(torch.float32).transpose(1, 2)
                if a_alpha_r is not None:
                    a_alpha_a = a_alpha_r.to(torch.float32).sigmoid().unflatten(-1, (ah, r)).transpose(1, 2)
                    if keep_reset is not None:
                        a_alpha_a = torch.where(keep_reset[:, None, :, None], a_alpha_a, a_alpha_a.new_zeros(()))
                elif keep_reset is not None:
                    a_alpha_a = keep_reset.to(torch.float32)[:, None, :, None].expand(B, ah, T, r)
                else:
                    a_alpha_a = None
                w_beta_a = (abeta.unsqueeze(-1) * r_write).to(torch.float32).permute(0, 2, 3, 1)  # [B, ah, J, T]
                r_prob_a = r_read.to(torch.float32).permute(0, 2, 3, 1)  # [B, ah, J, T]
                ass_s0 = state.memory[:, H_s:].view(B, ah, J, r, q)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    y_ass_t, next_ass_5d = cuda_delta_assoc_wy(
                        ak_w_a, av_a, aq_a, a_alpha_a, w_beta_a, r_prob_a, ass_s0,
                    )
                y_ass = y_ass_t.transpose(1, 2).flatten(-2)
                next_mem = torch.cat((next_sem_mem, next_ass_5d.reshape(B, ah * J, r, q)), dim=1)
            else:
                # Associative keys/values shaped [B, ah * J, T, r/q]
                ak_h = ak_w.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, r)
                aq_h = aq.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, r)
                av_h = av.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, q)
                a_beta_h = (abeta.unsqueeze(-1) * r_write).reshape(B, T, ah * J).transpose(1, 2)

                if a_alpha_r is not None:
                    a_alpha_raw = a_alpha_r.to(work_dtype).sigmoid().unflatten(-1, (ah, r))
                    if keep_reset is not None:
                        a_alpha_raw = torch.where(
                            keep_reset[:, :, None, None], a_alpha_raw, a_alpha_raw.new_zeros(()),
                        )
                    a_alpha = a_alpha_raw.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, r)
                elif keep_reset is not None:
                    a_alpha = keep_reset.to(work_dtype)[:, None, :, None].expand(B, ah * J, T, r)
                else:
                    a_alpha = ak_h.new_ones(ak_h.shape)
                if y_sem_t is None:
                    all_k = torch.cat((sk, ak_h), dim=1)
                    all_v = torch.cat((sv, av_h), dim=1)
                    all_q = torch.cat((sq, aq_h), dim=1)
                    all_alpha = torch.cat((s_alpha, a_alpha), dim=1)
                    all_beta = torch.cat((s_beta, a_beta_h), dim=1)
                    if can_inplace_cuda:
                        y_all = cuda_delta_step_inplace(
                            all_k[:, :, 0], all_v[:, :, 0].to(work_dtype), all_q[:, :, 0],
                            all_alpha[:, :, 0], all_beta[:, :, 0], state.memory, 0,
                        )
                        next_mem = state.memory
                        in_place_updated = True
                    else:
                        with torch.autocast(device_type=x.device.type, enabled=False):
                            y_all, next_mem = delta_scan(
                                all_k, all_v, all_q, all_alpha, all_beta, state.memory, chunk_size=c.chunk_size,
                            )
                    y_sem = y_all[:, :H_s].transpose(1, 2).flatten(-2)
                    y_ass_raw = y_all[:, H_s:]
                else:
                    if can_inplace_cuda:
                        y_ass_raw = cuda_delta_step_inplace(
                            ak_h[:, :, 0], av_h[:, :, 0].to(work_dtype), aq_h[:, :, 0],
                            a_alpha[:, :, 0], a_beta_h[:, :, 0], state.memory, H_s,
                        )
                        next_mem = state.memory
                        in_place_updated = True
                    else:
                        with torch.autocast(device_type=x.device.type, enabled=False):
                            y_ass_raw, next_ass_mem = delta_scan(
                                ak_h, av_h, aq_h, a_alpha, a_beta_h, state.memory[:, H_s:], chunk_size=c.chunk_size,
                            )
                        next_mem = torch.cat((next_sem_mem, next_ass_mem), dim=1)

                y_ass = (
                    y_ass_raw.view(B, ah, J, T, q).permute(0, 3, 1, 2, 4) * r_read.unsqueeze(-1)
                ).sum(3).flatten(-2)
        if y_sem.dtype != y_ass.dtype:
            y_sem = y_sem.to(y_ass.dtype)
        y_cat_f = torch.cat((y_sem, y_ass), dim=-1)
        if self.o_norm is not None:
            y_h = y_cat_f.view(B, T, H_s + ah, q)
            y_h_in = y_h.float() if y_h.dtype in (torch.float16, torch.bfloat16) else y_h
            y_h_norm = y_h_in * torch.rsqrt(y_h_in.square().mean(-1, keepdim=True) + 1e-6)
            y_cat_f = (y_h_norm * self.o_norm.to(y_h_norm.dtype)).flatten(-2)
        if o_gate_r is not None:
            gate_in = o_gate_r.to(y_cat_f.dtype)
            y_cat_f = y_cat_f * (F.silu(gate_in) if c.output_gate_act == "silu" else gate_in.sigmoid())
        if _use_fp32_amp_gemm(y_cat_f, self.W_o.weight):
            out_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else self.W_o.weight.dtype
            out = _fp32_linear(y_cat_f, self.W_o.weight, self.W_o.bias, out_dtype=out_dt)
        else:
            out = self.W_o(y_cat_f.to(self.W_o.weight.dtype))

        next_prev = ak[:, -1].to(state.previous_key.dtype).contiguous()
        next_count_full = (positions[:, -1] + 1) if (reset_mask is not None and positions is not None) else (state.count + T)
        if not in_place_updated:
            next_mem = next_mem.to(state.memory.dtype)
        if valid_batch is not None:
            out = out.masked_fill(~valid_batch[:, None, None], 0)
            next_mem = torch.where(valid_batch[:, None, None, None], next_mem, state.memory)
            next_prev = torch.where(valid_batch[:, None, None], next_prev, state.previous_key)
            next_count = torch.where(valid_batch, next_count_full, state.count)
            if next_conv is not None:
                next_conv = torch.where(valid_batch[:, None, None], next_conv, state.conv_state)
            if not in_place_updated:
                state.memory = next_mem
            state.previous_key = next_prev
            state.count = next_count
            if next_conv is not None:
                state.conv_state = next_conv
        elif can_inplace_cuda and not getattr(state, "_cow_shared", False):
            if not in_place_updated:
                state.memory.copy_(next_mem)
            state.previous_key.copy_(next_prev)
            state.count.add_(T)
            if next_conv is not None:
                state.conv_state.copy_(next_conv)
        else:
            if not in_place_updated:
                state.memory = next_mem
            state.previous_key = next_prev
            state.count = next_count_full
            if next_conv is not None:
                state.conv_state = next_conv

        balance_stats = None
        if balance and r_read_bal is not None:
            weights = torch.ones((B, T), device=x.device, dtype=r_read_bal.dtype)
            if write_weight is not None:
                weights = weights * write_weight.detach().to(r_read_bal.dtype)
            if valid_batch is not None:
                weights = weights * valid_batch[:, None].to(r_read_bal.dtype)
            w_read = weights
            w_write = weights * write_active.to(r_read_bal.dtype) if write_active is not None else weights
            wr4 = w_read[:, :, None, None]
            ww4 = w_write[:, :, None, None]
            f_sum = (r_read_bal.detach() * wr4 + r_write_bal.detach() * ww4).sum(dim=(0, 1))
            w_sum = (w_read + w_write).sum()
            if c.aux_loss_free_balance:
                p_sum = None
            else:
                use_dual_bal = c.dual_hash_routing and c.assoc_top_k is not None and c.assoc_top_k < J
                p_read_real = _balance_probs(r_read_logits_4d, use_dual_bal, top_k=c.assoc_top_k)
                p_write_real = _balance_probs(r_write_logits_4d, use_dual_bal, top_k=c.assoc_top_k)
                if c.route_tau < 1.0:
                    p_read = 0.9 * p_read_real + 0.1 * _balance_probs(
                        r_read_logits_4d * c.route_tau, use_dual_bal, top_k=c.assoc_top_k,
                    )
                    p_write = 0.9 * p_write_real + 0.1 * _balance_probs(
                        r_write_logits_4d * c.route_tau, use_dual_bal, top_k=c.assoc_top_k,
                    )
                else:
                    p_read = p_read_real
                    p_write = p_write_real
                p_sum = (p_read * wr4 + p_write * ww4).sum(dim=(0, 1))
            balance_stats = (f_sum, p_sum, w_sum)
        return out, balance_stats

    def _compute_aux_free_delta(self, load_sum: Tensor, weight_sum: Tensor) -> Tensor:
        c = self.cfg
        has_mass = (weight_sum > 0).to(load_sum.dtype)
        mean_f = load_sum / weight_sum.clamp_min(1e-8)
        J = c.assoc_slots
        if c.dual_hash_routing and c.assoc_top_k is not None and c.assoc_top_k < J:
            j0 = J // 2
            j1 = J - j0
            k0 = c.assoc_top_k // 2
            k1 = c.assoc_top_k - k0
            t0 = (float(k0) / float(c.assoc_top_k)) / float(j0)
            t1 = (float(k1) / float(c.assoc_top_k)) / float(j1)
            target = load_sum.new_empty((1, J))
            target[:, :j0] = t0
            target[:, j0:] = t1
        else:
            target = 1.0 / float(J)
        return has_mass * c.aux_free_bias_lr * torch.sign(target - mean_f)

    def _apply_aux_free_delta(self, delta: Tensor) -> None:
        c = self.cfg
        with torch.no_grad():
            self.a_rbias.add_(delta.reshape_as(self.a_rbias).to(self.a_rbias.dtype))
            if c.dual_hash_routing and c.assoc_top_k is not None and c.assoc_top_k < c.assoc_slots:
                j0 = c.assoc_slots // 2
                self.a_rbias[..., :j0].sub_(self.a_rbias[..., :j0].mean(dim=-1, keepdim=True))
                self.a_rbias[..., j0:].sub_(self.a_rbias[..., j0:].mean(dim=-1, keepdim=True))
            else:
                self.a_rbias.sub_(self.a_rbias.mean(dim=-1, keepdim=True))

    def step_aux_free_balance(self) -> bool:
        """Apply accumulated deferred aux-loss-free routing bias updates (with optional DDP sync)."""
        if self._pending_load_sum is None or self._pending_weight_sum is None:
            return False
        load_s, w_s = sync_aux_free_load(self._pending_load_sum, self._pending_weight_sum)
        delta = self._compute_aux_free_delta(load_s, w_s)
        self._apply_aux_free_delta(delta)
        self._pending_load_sum = None
        self._pending_weight_sum = None
        return True

    @staticmethod
    def _reset_state_rows(state: SHRFDeltaState, reset_rows: Tensor) -> None:
        keep = ~reset_rows
        state.memory = torch.where(keep[:, None, None, None], state.memory, state.memory.new_zeros(()))
        state.previous_key = torch.where(keep[:, None, None], state.previous_key, state.previous_key.new_zeros(()))
        state.count = torch.where(keep, state.count, state.count.new_zeros(()))
        if state.conv_state is not None:
            state.conv_state = torch.where(keep[:, None, None], state.conv_state, state.conv_state.new_zeros(()))
        if getattr(state, "_cow_shared", False):
            state._cow_shared = False

    def forward(self, x: Tensor, state: SHRFDeltaState | None = None,
                return_aux: bool = False, *, write_weight=None, valid_mask=None,
                reset_mask: Tensor | None = None):
        if x.ndim != 3 or x.shape[-1] != self.cfg.d_model:
            raise ValueError("Expected x with shape [batch, time, d_model]")
        B, T, _ = x.shape
        c = self.cfg
        strict = c.strict_checks and not is_fast_mode() and not torch.compiler.is_compiling()
        supplied = state is not None
        if state is None:
            state = self.init_state(B, device=x.device, bind=strict)
        elif strict:
            self._check_owner(state)
        if strict and (state.memory.shape != (B, c.total_heads, c.r_key, c.d_value)
                or state.previous_key.shape != (B, c.assoc_heads, c.r_key)
                or state.count.shape != (B,) or state.count.dtype != torch.long
                or state.memory.device != x.device
                or (c.use_short_conv and c.short_conv_size > 1 and (
                    state.conv_state is None
                    or state.conv_state.shape != (B, self._conv_dim(), c.short_conv_size - 1)
                    or state.conv_state.device != x.device
                ))
                or ((c.randomized_routing or c.dual_hash_routing) and (
                    state.route_salt is None
                    or state.route_salt.shape != (B,)
                    or state.route_salt.dtype != torch.int64
                    or state.route_salt.device != x.device
                ))):
            raise ValueError("Invalid recurrent storage for this delta layer")
        if write_weight is not None and write_weight.shape != (B, T):
            raise ValueError("Expected write_weight with shape [batch, time]")
        valid_mask = normalize_mask(valid_mask, (B, T), x.device)
        if reset_mask is not None:
            if reset_mask.shape != (B, T):
                raise ValueError("Expected reset_mask with shape [batch, time]")
            reset_mask = normalize_mask(reset_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if strict else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                aux = x.new_zeros(())
                if not torch.compiler.is_compiling():
                    self.last_aux = aux
            return (x, state, aux) if return_aux else (x, state)

        if strict and supplied:
            lengths = T if valid_mask is None else valid_mask.sum(1)
            if not bool(((state.count >= 0) & (state.count <= torch.iinfo(torch.long).max - lengths)).all()):
                raise ValueError("Recurrent token positions must fit the non-negative int64 range")
        if strict and not bool(torch.isfinite(x).all()):
            raise ValueError("SHRF delta inputs must be finite")
        weight = None
        if write_weight is not None:
            if strict and (write_weight.is_complex() or not bool(((write_weight >= 0) & (write_weight <= 1)).all())):
                raise ValueError("write_weight must be real, finite and in [0, 1]")
            weight = write_weight.to(device=x.device)

        if reset_mask is not None and valid_mask is not None:
            reset_mask = reset_mask & valid_mask

        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            x = gather_time(x, order)
            if weight is not None:
                weight = gather_time(weight, order)
            if reset_mask is not None:
                reset_mask = gather_time(reset_mask, order)

        need_aux_free_update = c.aux_loss_free_balance and self.training and torch.is_grad_enabled()
        balance = (
            need_aux_free_update
            if c.aux_loss_free_balance
            else (c.load_balance_weight != 0 and (return_aux or torch.is_grad_enabled()))
        )
        outputs = []
        frac_sum = None
        prob_sum = None
        weight_sum = None

        with (stream_transaction() if strict else nullcontext()) as transaction:
            if supplied and transaction is not None:
                transaction.watch(state)
                if getattr(state, "_owner", None) is None:
                    self._bind_state(state)
            for left, right, valid_batch, any_valid in mask_spans(valid_mask, T):
                if not any_valid:
                    outputs.append(x.new_zeros((B, right - left, c.d_model)))
                    continue
                span_w = None if weight is None else weight[:, left:right]
                span_reset = None if reset_mask is None else reset_mask[:, left:right]
                out, bstats = self._span(
                    x[:, left:right], state, span_w, valid_batch, balance, reset_mask=span_reset,
                )
                outputs.append(out)
                if bstats is not None:
                    f_s, p_s, w_s = bstats
                    frac_sum = f_s if frac_sum is None else (frac_sum + f_s)
                    if p_s is not None:
                        prob_sum = p_s if prob_sum is None else (prob_sum + p_s)
                    weight_sum = w_s if weight_sum is None else (weight_sum + w_s)

            y = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
            if order is not None:
                y = gather_time(y, order.argsort(dim=1))

            if c.aux_loss_free_balance:
                aux = y.new_zeros(())
                if need_aux_free_update and frac_sum is not None and not torch.compiler.is_compiling():
                    phase = checkpoint_phase()
                    if phase != "recompute":
                        f_det = frac_sum.detach().float()
                        w_det = weight_sum.detach().float()
                        if is_aux_free_deferred():
                            self._pending_load_sum = (
                                f_det if self._pending_load_sum is None else (self._pending_load_sum + f_det)
                            )
                            self._pending_weight_sum = (
                                w_det if self._pending_weight_sum is None else (self._pending_weight_sum + w_det)
                            )
                        else:
                            load_s, w_s = sync_aux_free_load(f_det, w_det)
                            delta = self._compute_aux_free_delta(load_s, w_s)
                            if phase == "forward" and y.requires_grad:
                                queue_aux_free_post_backward(y, lambda _d=delta: self._apply_aux_free_delta(_d))
                            else:
                                self._apply_aux_free_delta(delta)
            elif prob_sum is not None:
                has_mass = (weight_sum > 0).to(prob_sum.dtype)
                denom = weight_sum.clamp_min(1e-8)
                mean_f = frac_sum / denom
                mean_p = prob_sum / denom
                switch_loss = (mean_f * mean_p).sum() * (c.assoc_slots / c.assoc_heads)
                z_loss = self.a_rbias.to(prob_sum.dtype).square().mean()
                aux = has_mass * c.load_balance_weight * (switch_loss + 0.1 * z_loss)
            else:
                aux = y.new_zeros(())

            if strict and not bool(torch.isfinite(y).all() & torch.isfinite(aux)):
                raise ValueError("SHRF delta layer produced non-finite output or routing loss")
            if transaction is not None:
                transaction.watch_aux(self)
            if not torch.compiler.is_compiling():
                self.last_aux = aux

        return (y, state, aux) if return_aux else (y, state)

    @torch.no_grad()
    def step(self, x_t: Tensor, state: SHRFDeltaState, *, write_weight=None, valid_mask=None, reset_mask=None):
        weight = None if write_weight is None else write_weight.unsqueeze(1)
        valid = None if valid_mask is None else valid_mask.unsqueeze(1)
        reset = None if reset_mask is None else reset_mask.unsqueeze(1)
        y, state = self(x_t.unsqueeze(1), state, write_weight=weight, valid_mask=valid, reset_mask=reset)
        return y[:, 0], state
