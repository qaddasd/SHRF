"""RMSNorm/SwiGLU decoder block with SHRF in the attention slot."""
from __future__ import annotations

import math

import torch
from torch import nn

from ._stream import (
    compact_mask,
    gather_time,
    mask_spans,
    normalize_mask,
    stream_transaction,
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
        norm_input = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        floor = math.sqrt(self.eps)
        scale = norm_input.detach().abs().amax(-1, keepdim=True).clamp_min(floor)
        scaled = norm_input / scale
        inverse_rms = torch.rsqrt(scaled.square().mean(-1, keepdim=True) + (floor / scale).square())
        return self.weight * (scaled * inverse_rms).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))


class CausalLocalMixer(nn.Module):
    """Learned low-rank FIR for the most recent inputs."""
    def __init__(self, width, lags=3, rank=32):
        super().__init__()
        if lags < 1 or rank < 1:
            raise ValueError("Local lag and rank must be positive")
        self.lags = lags
        self.reduce = nn.Linear(width, rank, bias=False)
        self.expand = nn.Linear(rank, width, bias=False)
        self.taps = nn.Parameter(torch.zeros(lags, rank))

    def forward(self, x, state=None, *, valid_mask=None):
        raw = self.reduce(x)
        valid_mask, order = compact_mask(normalize_mask(valid_mask, x.shape[:2], x.device))
        if order is not None:
            raw = gather_time(raw, order)
        if state is None:
            state = raw.new_zeros((x.shape[0], self.lags, raw.shape[-1]))
        elif (not isinstance(state, torch.Tensor)
              or state.shape != (x.shape[0], self.lags, raw.shape[-1])
              or state.device != x.device or not state.is_floating_point()):
            raise ValueError("Invalid local mixer history state")
        if x.shape[1] == 0:
            return self.expand(raw), state.clone()
        columns = []
        taps = self.taps.to(raw.dtype)
        for start, end, valid, any_valid in mask_spans(valid_mask, x.shape[1]):
            current = raw[:, start:end]
            mixed = torch.zeros_like(current)
            if any_valid:
                past = torch.cat((state.to(current.dtype), current), dim=1)
                for lag, tap in enumerate(taps, start=1):
                    mixed = mixed + past[:, self.lags-lag:self.lags-lag+end-start] * tap
                tail = past[:, -self.lags:]
                if valid is None:
                    state = tail
                else:
                    state = torch.where(valid[:, None, None], tail, state)
                    mixed = mixed.masked_fill(~valid[:, None, None], 0)
            columns.append(mixed)
        output = self.expand(torch.cat(columns, dim=1))
        if not bool(torch.isfinite(output).all() & torch.isfinite(state).all()):
            raise ValueError("Local mixer produced non-finite output or history")
        if order is not None:
            output = gather_time(output, order.argsort(dim=1))
        return output, state.clone()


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
                 sandwich_norm: bool = False):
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
        self.mlp = SwiGLU(d, mlp_hidden or int(2.7 * d))
        self.post_ln2 = RMSNorm(d, eps=norm_eps) if sandwich_norm else None

    def forward(self, x, state=None, *, write_weight=None, valid_mask=None):
        valid_mask = normalize_mask(valid_mask, x.shape[:2], x.device)
        normalized = self.ln1(x)
        if self.local is None or state is None:
            mem_state, local_state = state, None
        else:
            mem_state, local_state = state
        with stream_transaction():
            h, state = self.mem(normalized, mem_state, write_weight=write_weight, valid_mask=valid_mask)
            if self.memory_gate is not None:
                h = h * self.memory_gate(normalized).sigmoid()
            if self.local is not None:
                local, local_state = self.local(normalized, local_state, valid_mask=valid_mask)
                h = h + local
                state = (state, local_state)
            if self.post_ln1 is not None:
                h = self.post_ln1(h)
            x = x + h
            ffn_out = self.mlp(self.ln2(x))
            if self.post_ln2 is not None:
                ffn_out = self.post_ln2(ffn_out)
            x = x + ffn_out
            if not bool(torch.isfinite(x).all()):
                raise ValueError("SHRF block produced non-finite hidden states")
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
