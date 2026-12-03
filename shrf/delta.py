"""SHRF-Omega: Dual-mode routed Delta-Forest memory with O(1) recurrent state."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._cuda_ops import cuda_delta_scan, cuda_delta_scan_available
from ._stream import (
    compact_mask,
    gather_time,
    is_fast_mode,
    mask_spans,
    normalize_mask,
    stream_transaction,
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

    def __post_init__(self):
        for name in ("d_model", "sem_heads", "assoc_slots", "r_key", "d_value",
                     "chunk_size", "write_lag", "seed", "assoc_heads"):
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

    @property
    def total_heads(self) -> int:
        return self.sem_heads + self.assoc_heads * self.assoc_slots


@dataclass
class SHRFDeltaState:
    memory: Tensor
    previous_key: Tensor
    count: Tensor
    tape: None = None  # Compatibility marker for StreamTransaction.watch


def _delta_scan_chunk(
    kc: Tensor,
    vc: Tensor,
    qc: Tensor,
    lac: Tensor,
    bc: Tensor,
    cur: Tensor,
    eye: Tensor,
    causal: Tensor,
    strict: Tensor,
) -> tuple[Tensor, Tensor]:
    c = kc.shape[2]
    cum = lac.cumsum(dim=2)
    mid = cum[:, :, c // 2 : c // 2 + 1].detach()
    rel = (cum - mid).clamp(-40.0, 40.0)
    dec_rel = rel.exp()
    inv_rel = (-rel).exp()
    kk = torch.matmul(kc * dec_rel, (kc * inv_rel).transpose(-1, -2))
    mat_a = kk.masked_fill(~strict[:c, :c], 0.0) * bc.unsqueeze(-1)
    dec0 = cum.clamp(min=-80.0).exp()
    pred0 = torch.matmul(kc * dec0, cur)
    rhs = bc.unsqueeze(-1) * (vc - pred0)
    w = torch.linalg.solve_triangular(eye[:c, :c] + mat_a, rhs, upper=False, unitriangular=True)
    qk = torch.matmul(qc * dec_rel, (kc * inv_rel).transpose(-1, -2)).masked_fill(~causal[:c, :c], 0.0)
    y_c = torch.matmul(qc * dec0, cur) + torch.matmul(qk, w)
    end_dec = cum[:, :, -1:].clamp(min=-80.0).exp()
    w_end_dec = (cum[:, :, -1:] - cum).clamp(min=-80.0).exp()
    cur = cur * end_dec.transpose(-1, -2) + torch.matmul((kc * w_end_dec).transpose(-1, -2), w)
    return y_c, cur


def _delta_scan_vec_assoc(
    k: Tensor,
    v: Tensor,
    q: Tensor,
    log_a: Tensor,
    beta: Tensor,
    cur: Tensor,
    sub: int,
) -> tuple[Tensor, Tensor]:
    """Two-level vectorized scan over sub-chunks of length <= 8 (zero clamp distortion)."""
    batch, heads, length, r = k.shape
    q_dim = v.shape[-1]
    n_full = length // sub
    rem = length - n_full * sub
    outs: list[Tensor] = []

    if n_full > 0:
        end_full = n_full * sub
        kc = k[:, :, :end_full].view(batch, heads, n_full, sub, r)
        vc = v[:, :, :end_full].view(batch, heads, n_full, sub, q_dim)
        qc = q[:, :, :end_full].view(batch, heads, n_full, sub, r)
        lac = log_a[:, :, :end_full].view(batch, heads, n_full, sub, r)
        bc = beta[:, :, :end_full].view(batch, heads, n_full, sub)

        eye = torch.eye(sub, device=k.device, dtype=k.dtype)
        causal = torch.tril(torch.ones((sub, sub), device=k.device, dtype=torch.bool), diagonal=0)
        strict = torch.tril(torch.ones((sub, sub), device=k.device, dtype=torch.bool), diagonal=-1)

        cum = lac.cumsum(dim=-2)
        mid = cum[..., sub // 2 : sub // 2 + 1, :].detach()
        rel = (cum - mid).clamp(-40.0, 40.0)
        dec_rel = rel.exp()
        inv_rel = (-rel).exp()
        kk = torch.matmul(kc * dec_rel, (kc * inv_rel).transpose(-1, -2))
        mat_a = kk.masked_fill(~strict, 0.0) * bc.unsqueeze(-1)
        dec0 = cum.clamp(min=-80.0).exp()
        kc_dec0 = kc * dec0
        qc_dec0 = qc * dec0
        rhs_cat = torch.cat((bc.unsqueeze(-1) * vc, bc.unsqueeze(-1) * kc_dec0), dim=-1)
        sol = torch.linalg.solve_triangular(eye + mat_a, rhs_cat, upper=False, unitriangular=True)
        w_v, u_mat = sol.split((q_dim, r), dim=-1)
        qk = torch.matmul(qc * dec_rel, (kc * inv_rel).transpose(-1, -2)).masked_fill(~causal, 0.0)
        y_local = torch.matmul(qk, w_v)
        q_eff = qc_dec0 - torch.matmul(qk, u_mat)
        end_dec = cum[..., -1:, :].clamp(min=-80.0).exp()
        w_end_dec = (cum[..., -1:, :] - cum).clamp(min=-80.0).exp()
        k_w_end = (kc * w_end_dec).transpose(-1, -2)
        b_chunk = torch.matmul(k_w_end, w_v)
        m_chunk = torch.diag_embed(end_dec.squeeze(-2)) - torch.matmul(k_w_end, u_mat)

        if n_full > 8:
            ms, bs = m_chunk, b_chunk
            step = 1
            while step < n_full:
                m_prev = ms[:, :, :-step]
                b_prev = bs[:, :, :-step]
                m_curr = ms[:, :, step:]
                b_curr = bs[:, :, step:]
                ms = torch.cat((ms[:, :, :step], torch.matmul(m_curr, m_prev)), dim=2)
                bs = torch.cat((bs[:, :, :step], torch.matmul(m_curr, b_prev) + b_curr), dim=2)
                step *= 2
            all_after = torch.matmul(ms, cur.unsqueeze(2)) + bs
            states_in = torch.cat((cur.unsqueeze(2), all_after[:, :, :-1]), dim=2)
            cur = all_after[:, :, -1]
        else:
            states_list = []
            for m in range(n_full):
                states_list.append(cur)
                cur = torch.matmul(m_chunk[:, :, m], cur) + b_chunk[:, :, m]
            states_in = torch.stack(states_list, dim=2)

        y_full = (y_local + torch.matmul(q_eff, states_in)).reshape(batch, heads, end_full, q_dim)
        outs.append(y_full)

    if rem > 0:
        eye_r = torch.eye(rem, device=k.device, dtype=k.dtype)
        causal_r = torch.tril(torch.ones((rem, rem), device=k.device, dtype=torch.bool), diagonal=0)
        strict_r = torch.tril(torch.ones((rem, rem), device=k.device, dtype=torch.bool), diagonal=-1)
        y_rem, cur = _delta_scan_chunk(
            k[:, :, n_full * sub :], v[:, :, n_full * sub :], q[:, :, n_full * sub :],
            log_a[:, :, n_full * sub :], beta[:, :, n_full * sub :],
            cur, eye_r, causal_r, strict_r,
        )
        outs.append(y_rem)

    return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)), cur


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

    # Single-token fast path avoids building C x C triangular matrices.
    if length == 1:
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

    log_a = alpha.clamp_min(1e-4 if work_dtype == torch.float32 else 1e-12).log()
    # Keep sub-chunk <= 8 so |cum - mid| <= 36.84 < 40 even at alpha=1e-4 (zero clamp error).
    sub = min(chunk_size, 8)
    if length >= 16:
        super_len = sub * 64
        if length <= super_len:
            y_all, cur = _delta_scan_vec_assoc(k, v, q, log_a, beta, cur, sub)
            return y_all.to(orig_dtype), cur
        outs = []
        for start in range(0, length, super_len):
            end = min(start + super_len, length)
            y_part, cur = _delta_scan_vec_assoc(
                k[:, :, start:end], v[:, :, start:end], q[:, :, start:end],
                log_a[:, :, start:end], beta[:, :, start:end], cur, sub,
            )
            outs.append(y_part.to(orig_dtype))
        return torch.cat(outs, dim=2), cur

    block = min(chunk_size, 9)
    outputs = []
    eye = torch.eye(block, device=k.device, dtype=work_dtype)
    causal = torch.tril(torch.ones((block, block), device=k.device, dtype=torch.bool), diagonal=0)
    strict = torch.tril(torch.ones((block, block), device=k.device, dtype=torch.bool), diagonal=-1)

    for start in range(0, length, block):
        end = min(start + block, length)
        y_c, cur = _delta_scan_chunk(
            k[:, :, start:end], v[:, :, start:end], q[:, :, start:end],
            log_a[:, :, start:end], beta[:, :, start:end],
            cur, eye, causal, strict,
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
        with torch.no_grad():
            self.s_alpha.bias.copy_(torch.linspace(1.5, 5.5, cfg.r_key).repeat(cfg.sem_heads))
        self.s_beta = nn.Linear(cfg.d_model, cfg.sem_heads)
        nn.init.zeros_(self.s_beta.weight)
        nn.init.constant_(self.s_beta.bias, 0.0)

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

        self.sem_rope = RotaryEmbedding(cfg.r_key, cfg.rope_theta, 1.0, "half") if cfg.use_rope else None
        if cfg.surprise_gate:
            self.a_surprise = nn.Linear(cfg.sem_heads * cfg.d_value, ah, bias=False)
            nn.init.zeros_(self.a_surprise.weight)
        else:
            self.a_surprise = None

        if cfg.use_output_gate:
            self.o_gate = nn.Linear(cfg.d_model, (cfg.sem_heads + ah) * cfg.d_value, bias=True)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
        else:
            self.o_gate = None

        self.W_o = nn.Linear((cfg.sem_heads + ah) * cfg.d_value, cfg.d_model, bias=False)
        self._stream_owner = uuid4().hex
        self.last_aux = 0.0

    def _stream_stamp(self):
        tensors = [
            self.sq.weight, self.sk.weight, self.sv.weight,
            self.s_alpha.weight, self.s_alpha.bias, self.s_beta.weight, self.s_beta.bias,
            self.ak.weight, self.aq_delta.weight, self.av.weight,
            self.a_route, self.a_rbias, self.a_beta.weight, self.a_beta.bias,
        ]
        if self.a_surprise is not None:
            tensors.append(self.a_surprise.weight)
        if self.o_gate is not None:
            tensors.extend((self.o_gate.weight, self.o_gate.bias))
        versions = tuple(tensor_stamp(t) for t in tensors)
        config = tuple((name, value) for name, value in vars(self.cfg).items()
                       if name not in ("chunk_size", "strict_checks"))
        return config, versions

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
        return batch * (floats * elem_size + 8)

    def init_state(self, B: int, device=None, dtype=None, *, bind: bool = True) -> SHRFDeltaState:
        c = self.cfg
        device = self.ak.weight.device if device is None else device
        dtype = (torch.float64 if self.ak.weight.dtype == torch.float64 else torch.float32) if dtype is None else dtype
        memory = torch.zeros((B, c.total_heads, c.r_key, c.d_value), device=device, dtype=dtype)
        previous_key = torch.zeros((B, c.assoc_heads, c.r_key), device=device, dtype=dtype)
        count = torch.zeros(B, device=device, dtype=torch.long)
        state = SHRFDeltaState(memory=memory, previous_key=previous_key, count=count)
        if bind:
            self._bind_state(state)
        return state

    def _fused_projections(self, x: Tensor):
        c = self.cfg
        H_s, ah, r, q = c.sem_heads, c.assoc_heads, c.r_key, c.d_value
        w_cat = torch.cat((
            self.sq.weight,
            self.sk.weight,
            self.sv.weight,
            self.ak.weight,
            self.aq_delta.weight,
            self.av.weight,
            self.s_alpha.weight,
            self.s_beta.weight,
            self.a_beta.weight,
        ), dim=0)
        proj = F.linear(x, w_cat)
        splits = (H_s * r, H_s * r, H_s * q, ah * r, ah * r, ah * q, H_s * r, H_s, ah)
        sq_r, sk_r, sv_r, ak_raw, aq_d, av_r, sa_r, sb_r, ab_r = proj.split(splits, dim=-1)
        sa_r = sa_r + self.s_alpha.bias
        sb_r = sb_r + self.s_beta.bias
        ab_r = ab_r + self.a_beta.bias
        return sq_r, sk_r, sv_r, ak_raw, aq_d, av_r, sa_r, sb_r, ab_r

    def _span(self, x, state, write_weight, valid_batch, balance):
        c = self.cfg
        B, T, _ = x.shape
        H_s, ah, J, r, q = c.sem_heads, c.assoc_heads, c.assoc_slots, c.r_key, c.d_value

        sq_r, sk_r, sv_r, ak_raw, aq_d, av_r, sa_r, sb_r, ab_r = self._fused_projections(x)

        sq = F.normalize(sq_r.unflatten(-1, (H_s, r)).transpose(1, 2), dim=-1, eps=1e-6)
        sk = F.normalize(sk_r.unflatten(-1, (H_s, r)).transpose(1, 2), dim=-1, eps=1e-6)
        sv = sv_r.unflatten(-1, (H_s, q)).transpose(1, 2)
        s_alpha = sa_r.sigmoid().unflatten(-1, (H_s, r)).transpose(1, 2)
        s_beta = sb_r.sigmoid().transpose(1, 2)

        if self.sem_rope is not None:
            rel_pos = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0)
            positions = state.count.unsqueeze(1) + rel_pos
            sq, sk = self.sem_rope.apply(sq, sk, positions)

        if write_weight is not None:
            s_beta = s_beta * write_weight.unsqueeze(1).to(s_beta.dtype)

        ak_raw_h = ak_raw.unflatten(-1, (ah, r))  # [B, T, ah, r]
        ak = F.normalize(ak_raw_h, dim=-1, eps=1e-6)
        aq = F.normalize(ak_raw_h + aq_d.unflatten(-1, (ah, r)), dim=-1, eps=1e-6)
        av = av_r.unflatten(-1, (ah, q))  # [B, T, ah, q]

        if self.a_surprise is not None:
            # Causal two-stage scan so surprise uses exact semantic causal predictions
            with torch.autocast(device_type=x.device.type, enabled=False):
                y_sem_t, next_sem_mem = delta_scan(
                    sk, sv, sq, s_alpha, s_beta, state.memory[:, :H_s], chunk_size=c.chunk_size,
                )
            y_sem = y_sem_t.transpose(1, 2).flatten(-2)
            surprise_err = sv.transpose(1, 2).flatten(-2) - y_sem.to(sv.dtype)
            ab_r = ab_r + self.a_surprise(surprise_err.to(self.a_surprise.weight.dtype))
        else:
            y_sem_t = next_sem_mem = None

        abeta = ab_r.sigmoid()  # [B, T, ah]
        if c.gate_power != 1.0:
            abeta = abeta.pow(c.gate_power)
        if write_weight is not None:
            abeta = abeta * write_weight.unsqueeze(-1).to(abeta.dtype)

        if c.write_lag:
            first_valid = (state.count > 0).to(abeta.dtype)  # [B]
            prev_k = state.previous_key.to(ak.dtype).unsqueeze(1)  # [B, 1, ah, r]
            ak_w = torch.cat((prev_k, ak[:, :-1]), dim=1)  # [B, T, ah, r]
            abeta = torch.cat((abeta[:, :1] * first_valid[:, None, None], abeta[:, 1:]), dim=1)
        else:
            ak_w = ak

        route_dir = self.a_route.to(aq.dtype)
        route_bias = self.a_rbias.to(aq.dtype)
        if ah == 1:
            aq_s, akw_s = aq[:, :, 0], ak_w[:, :, 0]
            r_read_logits = (aq_s @ route_dir.T + route_bias) / c.route_tau  # [B, T, J]
            r_write_logits = (akw_s @ route_dir.T + route_bias) / c.route_tau
        else:
            # route_dir: [ah, J, r], aq: [B, T, ah, r]
            r_read_logits = (torch.einsum("btar,ajr->btaj", aq, route_dir) + route_bias) / c.route_tau
            r_write_logits = (torch.einsum("btar,ajr->btaj", ak_w, route_dir) + route_bias) / c.route_tau

        # True O(top_k) sparse execution for single-token inference when assoc_top_k < J.
        if (
            T == 1
            and c.assoc_top_k is not None
            and c.assoc_top_k < J
            and not torch.is_grad_enabled()
        ):
            if ah == 1:
                r_read_logits = r_read_logits.unsqueeze(2)
                r_write_logits = r_write_logits.unsqueeze(2)
            k_top = c.assoc_top_k
            r_vals, r_idx = r_read_logits[:, 0].topk(k_top, dim=-1)  # [B, ah, k_top]
            w_vals, w_idx = r_write_logits[:, 0].topk(k_top, dim=-1)
            r_probs = r_vals.softmax(dim=-1)
            w_probs = w_vals.softmax(dim=-1)

            if y_sem_t is None:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    y_sem_t, next_sem_mem = delta_scan(
                        sk, sv, sq, s_alpha, s_beta, state.memory[:, :H_s], chunk_size=c.chunk_size,
                    )
                y_sem = y_sem_t.transpose(1, 2).flatten(-2)

            acc_dtype = torch.float64 if state.memory.dtype == torch.float64 else torch.float32
            ass_mem = state.memory[:, H_s:].to(acc_dtype).view(B, ah, J, r, q)
            w_mem = ass_mem.gather(2, w_idx[..., None, None].expand(-1, -1, -1, r, q))
            ak_w_step = ak_w[:, 0].to(acc_dtype).unsqueeze(2)  # [B, ah, 1, r]
            av_step = av[:, 0].to(acc_dtype).unsqueeze(2)    # [B, ah, 1, q]
            ab_step = (abeta[:, 0].to(acc_dtype).unsqueeze(-1) * w_probs.to(acc_dtype))  # [B, ah, k_top]
            pred_w = torch.matmul(ak_w_step.unsqueeze(-2), w_mem).squeeze(-2)
            delta_w = ab_step.unsqueeze(-1) * (av_step - pred_w)
            w_mem_new = w_mem + ak_w_step.unsqueeze(-1) * delta_w.unsqueeze(-2)
            next_ass_mem = ass_mem.scatter(2, w_idx[..., None, None].expand(-1, -1, -1, r, q), w_mem_new)

            r_mem = next_ass_mem.gather(2, r_idx[..., None, None].expand(-1, -1, -1, r, q))
            aq_step = aq[:, 0].to(acc_dtype).unsqueeze(2)  # [B, ah, 1, r]
            y_r = torch.matmul(aq_step.unsqueeze(-2), r_mem).squeeze(-2)  # [B, ah, k_top, q]
            y_ass = (y_r * r_probs.to(acc_dtype).unsqueeze(-1)).sum(dim=2).unsqueeze(1).flatten(-2)  # [B, 1, ah*q]
            next_mem = torch.cat((next_sem_mem, next_ass_mem.view(B, ah * J, r, q)), dim=1)
            r_read = None
        else:
            if ah == 1:
                r_read = _topk_softmax(r_read_logits, c.assoc_top_k).unsqueeze(2)  # [B, T, 1, J]
                r_write = _topk_softmax(r_write_logits, c.assoc_top_k).unsqueeze(2)
            else:
                r_read = _topk_softmax(r_read_logits, c.assoc_top_k)  # [B, T, ah, J]
                r_write = _topk_softmax(r_write_logits, c.assoc_top_k)

            # Associative keys/values shaped [B, ah * J, T, r/q]
            ak_h = ak_w.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, r)
            aq_h = aq.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, r)
            av_h = av.permute(0, 2, 1, 3).unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, q)
            a_beta_h = (abeta.unsqueeze(-1) * r_write).reshape(B, T, ah * J).transpose(1, 2)

            if y_sem_t is None:
                a_alpha = ak_h.new_ones(ak_h.shape)
                all_k = torch.cat((sk, ak_h), dim=1)
                all_v = torch.cat((sv, av_h), dim=1)
                all_q = torch.cat((sq, aq_h), dim=1)
                all_alpha = torch.cat((s_alpha, a_alpha), dim=1)
                all_beta = torch.cat((s_beta, a_beta_h), dim=1)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    y_all, next_mem = delta_scan(
                        all_k, all_v, all_q, all_alpha, all_beta, state.memory, chunk_size=c.chunk_size,
                    )
                y_sem = y_all[:, :H_s].transpose(1, 2).flatten(-2)
                y_ass_raw = y_all[:, H_s:]
            else:
                a_alpha = ak_h.new_ones(ak_h.shape)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    y_ass_raw, next_ass_mem = delta_scan(
                        ak_h, av_h, aq_h, a_alpha, a_beta_h, state.memory[:, H_s:], chunk_size=c.chunk_size,
                    )
                next_mem = torch.cat((next_sem_mem, next_ass_mem), dim=1)

            y_ass = (
                y_ass_raw.view(B, ah, J, T, q).permute(0, 3, 1, 2, 4) * r_read.unsqueeze(-1)
            ).sum(3).flatten(-2)
        y_cat = torch.cat((y_sem, y_ass), dim=-1).to(self.W_o.weight.dtype)
        if self.o_gate is not None:
            y_cat = y_cat * self.o_gate(x).sigmoid().to(y_cat.dtype)
        out = self.W_o(y_cat)

        next_prev = ak[:, -1].to(state.previous_key.dtype)
        next_mem = next_mem.to(state.memory.dtype)
        if valid_batch is not None:
            out = out.masked_fill(~valid_batch[:, None, None], 0)
            next_mem = torch.where(valid_batch[:, None, None, None], next_mem, state.memory)
            next_prev = torch.where(valid_batch[:, None, None], next_prev, state.previous_key)
            next_count = state.count + T * valid_batch.to(state.count.dtype)
        else:
            next_count = state.count + T

        state.memory = next_mem
        state.previous_key = next_prev
        state.count = next_count

        balance_stats = None
        if balance and r_read is not None:
            weights = torch.ones((B, T), device=x.device, dtype=r_read.dtype)
            if write_weight is not None:
                weights = weights * write_weight.detach().to(r_read.dtype)
            if valid_batch is not None:
                weights = weights * valid_batch[:, None].to(r_read.dtype)
            weighted_probs = r_read * weights[:, :, None, None]  # [B, T, ah, J]
            balance_stats = (weighted_probs.sum(dim=(0, 1)), weights.sum())
        return out, balance_stats

    def forward(self, x: Tensor, state: SHRFDeltaState | None = None,
                return_aux: bool = False, *, write_weight=None, valid_mask=None):
        if x.ndim != 3 or x.shape[-1] != self.cfg.d_model:
            raise ValueError("Expected x with shape [batch, time, d_model]")
        B, T, _ = x.shape
        c = self.cfg
        strict = c.strict_checks and not is_fast_mode()
        supplied = state is not None
        if state is None:
            state = self.init_state(B, device=x.device, bind=strict)
        elif strict:
            self._check_owner(state)
        if strict and (state.memory.shape != (B, c.total_heads, c.r_key, c.d_value)
                or state.previous_key.shape != (B, c.assoc_heads, c.r_key)
                or state.count.shape != (B,) or state.count.dtype != torch.long
                or state.memory.device != x.device):
            raise ValueError("Invalid recurrent storage for this delta layer")
        if write_weight is not None and write_weight.shape != (B, T):
            raise ValueError("Expected write_weight with shape [batch, time]")
        valid_mask = normalize_mask(valid_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if strict else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                aux = self.last_aux = x.new_zeros(())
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

        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            x = gather_time(x, order)
            if weight is not None:
                weight = gather_time(weight, order)

        balance = c.load_balance_weight != 0 and (return_aux or torch.is_grad_enabled())
        outputs = []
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
                out, bstats = self._span(x[:, left:right], state, span_w, valid_batch, balance)
                outputs.append(out)
                if bstats is not None:
                    p_sum, w_sum = bstats
                    prob_sum = p_sum if prob_sum is None else (prob_sum + p_sum)
                    weight_sum = w_sum if weight_sum is None else (weight_sum + w_sum)

            y = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
            if order is not None:
                y = gather_time(y, order.argsort(dim=1))

            if prob_sum is not None:
                has_mass = (weight_sum > 0).to(prob_sum.dtype)
                mean_prob = prob_sum / weight_sum.clamp_min(1e-8)
                target = 1.0 / c.assoc_slots
                aux = (
                    has_mass
                    * c.load_balance_weight
                    * (mean_prob - target).square().sum()
                    * (c.assoc_slots / c.assoc_heads)
                )
            else:
                aux = y.new_zeros(())

            if strict and not bool(torch.isfinite(y).all() & torch.isfinite(aux)):
                raise ValueError("SHRF delta layer produced non-finite output or routing loss")
            if transaction is not None:
                transaction.watch_aux(self)
            self.last_aux = aux

        return (y, state, aux) if return_aux else (y, state)

    @torch.no_grad()
    def step(self, x_t: Tensor, state: SHRFDeltaState, *, write_weight=None, valid_mask=None):
        weight = None if write_weight is None else write_weight.unsqueeze(1)
        valid = None if valid_mask is None else valid_mask.unsqueeze(1)
        y, state = self(x_t.unsqueeze(1), state, write_weight=weight, valid_mask=valid)
        return y[:, 0], state
