"""Hugging Face ecosystem interoperability wrapper for SHRF & SHRF-Omega CausalLMs."""
from __future__ import annotations

import json
import math
import os
import struct
import warnings
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._stream import fast_mode
from .attention import (
    AttentionConfig,
    AttentionLayer,
    AttentionState,
    LocalConfig,
    LocalLayer,
    LocalState,
    RotaryEmbedding,
)
from .cache import RecurrentCache
from .config import SHRFConfig
from .decoder import (
    SHRFDecoder,
    chunked_cross_entropy,
    omega_v2_defaults,
    omega_v3_defaults,
    omega_v4_defaults,
    resolve_layer_types,
)
from .delta import SHRFDeltaConfig, SHRFDeltaLayer, SHRFDeltaState
from .integration import SwiGLUMoE

_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
)

_CAPTURE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_capture_stream(device: torch.device) -> torch.cuda.Stream:
    """Reuse one side capture stream per CUDA device to avoid leaking 8 MiB cuBLAS workspaces per graph."""
    idx = 0 if device.index is None else int(device.index)
    stream = _CAPTURE_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _CAPTURE_STREAMS[idx] = stream
    return stream


def _prewarm_rope_module(rope: nn.Module | None, max_len: int, device: torch.device) -> None:
    if rope is None:
        return
    if hasattr(rope, "prewarm_cache"):
        rope.prewarm_cache(max_len, device)
    elif hasattr(rope, "_ensure_cache"):
        rope._ensure_cache(max_len, device)


class _StaticAttentionSlot:
    """Fixed-address KV buffer / ring buffer for CUDA-Graph-captured GQA/SWA T=1 decode."""

    def __init__(
        self,
        layer: AttentionLayer,
        ref_state: AttentionState,
        batch: int,
        kv_cap: int,
        device: torch.device,
        *,
        kv_dtype: torch.dtype | None = None,
        has_left_pad: bool = False,
    ):
        self.layer = layer
        self.batch = batch
        self.window_size = layer.cfg.window_size
        self.groups = layer.cfg.num_heads // layer.cfg.num_kv_heads
        self.cap = (self.window_size if self.window_size is not None else kv_cap)
        self.has_left_pad = bool(has_left_pad)
        buf_dtype = ref_state.k_cache.dtype if kv_dtype is None else kv_dtype
        with torch.inference_mode(False), torch.no_grad():
            self.pos = torch.zeros(batch, device=device, dtype=torch.long)
            self.write_pos = torch.zeros(1, device=device, dtype=torch.long)
            if self.window_size == 1:
                self.k_buf = None
                self.v_buf = None
                self.k_indices = None
                self.slot_pos = None
                self.valid_mask_buf = None
                self._ones_b1 = None
            else:
                self.k_buf = torch.zeros(
                    (batch, layer.cfg.num_kv_heads, self.cap, layer.cfg.head_dim),
                    device=device,
                    dtype=buf_dtype,
                )
                self.v_buf = torch.zeros_like(self.k_buf)
                self.valid_mask_buf = (
                    torch.ones((batch, self.cap), device=device, dtype=torch.bool)
                    if self.has_left_pad
                    else None
                )
                self._ones_b1 = (
                    torch.ones((batch, 1), device=device, dtype=torch.bool)
                    if self.has_left_pad
                    else None
                )
                if self.window_size is None:
                    self.k_indices = torch.arange(self.cap, device=device, dtype=torch.long)
                    self.slot_pos = None
                else:
                    self.k_indices = None
                    self.slot_pos = torch.full((self.cap,), -1, device=device, dtype=torch.long)

    def reset_for_warmup(self) -> None:
        self.pos.zero_()
        self.write_pos.zero_()
        if self.slot_pos is not None:
            self.slot_pos.fill_(-1)
        if self.valid_mask_buf is not None:
            self.valid_mask_buf.fill_(True)
        if self.k_buf is not None:
            self.k_buf.zero_()
            self.v_buf.zero_()

    def load_from_state(self, state: AttentionState) -> None:
        past_len = state.k_cache.shape[2]
        self.pos.copy_(state.count)
        if self.window_size == 1:
            self.write_pos.fill_(int(state.count.max().item()) if state.count.numel() > 0 else 0)
            return
        if self.valid_mask_buf is not None:
            self.valid_mask_buf.fill_(True)
        if self.window_size is None:
            self.write_pos.fill_(past_len)
            if past_len > 0:
                self.k_buf[:, :, :past_len].copy_(state.k_cache.to(self.k_buf.dtype))
                self.v_buf[:, :, :past_len].copy_(state.v_cache.to(self.v_buf.dtype))
                if self.valid_mask_buf is not None:
                    kept_start = (past_len - state.count.clamp(max=past_len)).unsqueeze(1)
                    past_idx = torch.arange(past_len, device=self.pos.device, dtype=torch.long).unsqueeze(0)
                    self.valid_mask_buf[:, :past_len].copy_(past_idx >= kept_start)
        else:
            total_past = max(past_len, int(state.count.max().item()) if state.count.numel() > 0 else 0)
            self.write_pos.fill_(total_past)
            self.slot_pos.fill_(-1)
            if past_len > 0:
                w = self.window_size
                p_start = total_past - past_len
                abs_pos = torch.arange(p_start, total_past, device=self.pos.device, dtype=torch.long)
                ring_idx = abs_pos.remainder(w)
                self.k_buf.index_copy_(2, ring_idx, state.k_cache.to(self.k_buf.dtype))
                self.v_buf.index_copy_(2, ring_idx, state.v_cache.to(self.v_buf.dtype))
                self.slot_pos.index_copy_(0, ring_idx, abs_pos)
                if self.valid_mask_buf is not None:
                    kept_start = (past_len - state.count.clamp(max=past_len)).unsqueeze(1)
                    past_idx = torch.arange(past_len, device=self.pos.device, dtype=torch.long).unsqueeze(0)
                    self.valid_mask_buf.index_copy_(1, ring_idx, past_idx >= kept_start)

    def export_to_state(self, state: AttentionState) -> None:
        total_now = int(self.write_pos.item())
        state.count = self.pos.clone()
        state._has_left_pad = bool(self.has_left_pad)
        state._uniform_pos = None if self.has_left_pad else int(self.pos[0].item())
        state._k_buf = None
        state._v_buf = None
        if self.window_size == 1:
            state.k_cache = state.k_cache[:, :, :0]
            state.v_cache = state.v_cache[:, :, :0]
            return
        if self.window_size is None:
            state.k_cache = self.k_buf[:, :, :total_now].clone().to(state.k_cache.dtype)
            state.v_cache = self.v_buf[:, :, :total_now].clone().to(state.v_cache.dtype)
        else:
            keep = min(total_now, self.window_size - 1)
            if keep == 0:
                state.k_cache = state.k_cache[:, :, :0]
                state.v_cache = state.v_cache[:, :, :0]
            else:
                p_start = total_now - keep
                gather_idx = torch.arange(p_start, total_now, device=self.pos.device, dtype=torch.long).remainder(
                    self.window_size
                )
                state.k_cache = self.k_buf.index_select(2, gather_idx).to(state.k_cache.dtype)
                state.v_cache = self.v_buf.index_select(2, gather_idx).to(state.v_cache.dtype)

    def step(self, normalized: Tensor) -> Tensor:
        layer = self.layer
        q, k, v = layer._qkv_proj(normalized)
        q = layer._rms_head(q, layer.q_norm)
        k = layer._rms_head(k, layer.k_norm)
        q, k = layer.rope.apply(q, k, self.pos.unsqueeze(1))
        if self.window_size == 1:
            _, attn = layer._expand_kv(k, v, self.groups)
        else:
            if self.window_size is None:
                write_idx = self.write_pos
                self.k_buf.index_copy_(2, write_idx, k.to(self.k_buf.dtype))
                self.v_buf.index_copy_(2, write_idx, v.to(self.v_buf.dtype))
            else:
                write_idx = self.write_pos.remainder(self.window_size)
                self.k_buf.index_copy_(2, write_idx, k.to(self.k_buf.dtype))
                self.v_buf.index_copy_(2, write_idx, v.to(self.v_buf.dtype))
                self.slot_pos.index_copy_(0, write_idx, self.write_pos)
                if self.valid_mask_buf is not None:
                    self.valid_mask_buf.index_copy_(1, write_idx, self._ones_b1)
            use_flash_decode = False
            try:
                from ._cuda_ops import (
                    cuda_static_kv_decode,
                    is_cuda_static_kv_decode_available,
                )

                use_flash_decode = bool(
                    q.is_cuda
                    and q.shape[-1] <= 256
                    and is_cuda_static_kv_decode_available()
                    and q.dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64)
                )
            except ImportError:
                use_flash_decode = False
            if use_flash_decode:
                attn = cuda_static_kv_decode(
                    q,
                    self.k_buf,
                    self.v_buf,
                    self.write_pos,
                    window_size=0 if self.window_size is None else int(self.window_size),
                    slot_pos=self.slot_pos,
                    valid_mask_buf=self.valid_mask_buf,
                )
            else:
                if self.window_size is None:
                    base_mask = self.k_indices <= write_idx
                else:
                    base_mask = (self.slot_pos >= 0) & ((self.write_pos - self.slot_pos) < self.window_size)
                if self.valid_mask_buf is not None:
                    mask = (base_mask.unsqueeze(0) & self.valid_mask_buf).view(self.batch, 1, 1, self.cap)
                else:
                    mask = base_mask.view(1, 1, 1, self.cap)
                k_all = self.k_buf if self.k_buf.dtype == k.dtype else self.k_buf.to(k.dtype)
                v_all = self.v_buf if self.v_buf.dtype == v.dtype else self.v_buf.to(v.dtype)
                attn = layer._sdpa(q, k_all, v_all, self.groups, attn_mask=mask, is_causal=False)
        if layer.gate_proj is not None:
            attn = attn * layer.gate_proj(normalized).sigmoid().transpose(1, 2).unsqueeze(-1)
        out = layer.o_proj(attn.transpose(1, 2).flatten(-2))
        self.pos.add_(1)
        self.write_pos.add_(1)
        return out


class _StaticStateSlot:
    """Fixed-address recurrent buffers for SHRFDeltaState / LocalState (+ optional CausalLocalMixer)."""

    def __init__(self, ref_block_state, device: torch.device):
        has_local = isinstance(ref_block_state, tuple)
        mem = ref_block_state[0] if has_local else ref_block_state
        loc = ref_block_state[1] if has_local else None
        self.has_local = has_local
        with torch.inference_mode(False), torch.no_grad():
            self.local_buf = torch.zeros_like(loc, device=device) if loc is not None else None
            if isinstance(mem, SHRFDeltaState):
                self.kind = "delta"
                self.mem_buf = torch.zeros_like(mem.memory, device=device)
                self.prev_buf = torch.zeros_like(mem.previous_key, device=device)
                self.count_buf = torch.zeros_like(mem.count, device=device)
                self.conv_buf = torch.zeros_like(mem.conv_state, device=device) if mem.conv_state is not None else None
                self.salt_buf = torch.zeros_like(mem.route_salt, device=device) if mem.route_salt is not None else None
                self.state_obj = SHRFDeltaState(
                    memory=self.mem_buf,
                    previous_key=self.prev_buf,
                    count=self.count_buf,
                    conv_state=self.conv_buf,
                    route_salt=self.salt_buf,
                )
                self.state_obj._cow_shared = False
            elif isinstance(mem, LocalState):
                self.kind = "local"
                self.hist_buf = torch.zeros_like(mem.history, device=device)
                self.count_buf = torch.zeros_like(mem.count, device=device)
                self.state_obj = LocalState(history=self.hist_buf, count=self.count_buf)
                self.state_obj._cow_shared = False
            else:
                raise TypeError(f"Unsupported static CUDA graph state {type(mem)!r}")

    def as_block_state(self):
        return (self.state_obj, self.local_buf) if self.has_local else self.state_obj

    def reset_for_warmup(self) -> None:
        if self.kind == "delta":
            self.mem_buf.zero_()
            self.prev_buf.zero_()
            self.count_buf.zero_()
            if self.conv_buf is not None:
                self.conv_buf.zero_()
            if self.salt_buf is not None:
                self.salt_buf.zero_()
            self.state_obj.memory = self.mem_buf
            self.state_obj.previous_key = self.prev_buf
            self.state_obj.count = self.count_buf
            self.state_obj.conv_state = self.conv_buf
            self.state_obj.route_salt = self.salt_buf
            self.state_obj._cow_shared = False
        else:
            self.hist_buf.zero_()
            self.count_buf.zero_()
            self.state_obj.history = self.hist_buf
            self.state_obj.count = self.count_buf
        if self.local_buf is not None:
            self.local_buf.zero_()

    def load_from_block_state(self, block_state) -> None:
        mem = block_state[0] if self.has_local else block_state
        if self.kind == "delta":
            self.mem_buf.copy_(mem.memory)
            self.prev_buf.copy_(mem.previous_key)
            self.count_buf.copy_(mem.count)
            if self.conv_buf is not None:
                self.conv_buf.copy_(mem.conv_state)
            if self.salt_buf is not None:
                self.salt_buf.copy_(mem.route_salt)
            self.state_obj.memory = self.mem_buf
            self.state_obj.previous_key = self.prev_buf
            self.state_obj.count = self.count_buf
            self.state_obj.conv_state = self.conv_buf
            self.state_obj.route_salt = self.salt_buf
            self.state_obj._cow_shared = False
        else:
            self.hist_buf.copy_(mem.history)
            self.count_buf.copy_(mem.count)
            self.state_obj.history = self.hist_buf
            self.state_obj.count = self.count_buf
        if self.has_local:
            self.local_buf.copy_(block_state[1])

    def export_to_block_state(self, block_states: list, idx: int) -> None:
        target = block_states[idx]
        mem = target[0] if self.has_local else target
        if self.kind == "delta":
            mem.memory = self.mem_buf.clone()
            mem.previous_key = self.prev_buf.clone()
            mem.count = self.count_buf.clone()
            if self.conv_buf is not None:
                mem.conv_state = self.conv_buf.clone()
            if self.salt_buf is not None:
                mem.route_salt = self.salt_buf.clone()
        else:
            mem.history = self.hist_buf.clone()
            mem.count = self.count_buf.clone()
        if self.has_local:
            block_states[idx] = (mem, self.local_buf.clone())

    def sync_inplace(self, next_block_state) -> None:
        mem = next_block_state[0] if self.has_local else next_block_state
        if self.kind == "delta":
            if mem.memory is not self.mem_buf:
                self.mem_buf.copy_(mem.memory)
                self.state_obj.memory = self.mem_buf
            if mem.previous_key is not self.prev_buf:
                self.prev_buf.copy_(mem.previous_key)
                self.state_obj.previous_key = self.prev_buf
            if mem.count is not self.count_buf:
                self.count_buf.copy_(mem.count)
                self.state_obj.count = self.count_buf
            if self.conv_buf is not None and mem.conv_state is not self.conv_buf:
                self.conv_buf.copy_(mem.conv_state)
                self.state_obj.conv_state = self.conv_buf
            if self.salt_buf is not None and mem.route_salt is not self.salt_buf:
                self.salt_buf.copy_(mem.route_salt)
                self.state_obj.route_salt = self.salt_buf
        else:
            if mem.history is not self.hist_buf:
                self.hist_buf.copy_(mem.history)
                self.state_obj.history = self.hist_buf
            if mem.count is not self.count_buf:
                self.count_buf.copy_(mem.count)
                self.state_obj.count = self.count_buf
        if self.has_local and next_block_state[1] is not self.local_buf:
            self.local_buf.copy_(next_block_state[1])


class _CUDAGraphDecodeRunner:
    """Captured single-token CUDA Graph runner with static recurrent & KV cache buffers."""

    def __init__(
        self,
        decoder: SHRFDecoder,
        ref_cache: RecurrentCache,
        batch: int,
        kv_cap: int,
        rope_cap: int,
        device: torch.device,
        *,
        has_left_pad: bool = False,
    ):
        self.decoder = decoder
        self.device = device
        self.kv_cap = kv_cap
        self.rope_cap = rope_cap
        self.has_left_pad = bool(has_left_pad)
        self.has_attention = any(isinstance(b.mem, AttentionLayer) for b in decoder.blocks)

        amp_enabled = torch.is_autocast_enabled("cuda")
        amp_dtype = torch.get_autocast_dtype("cuda") if amp_enabled else None
        use_amp_weights = bool(amp_enabled and amp_dtype in (torch.float16, torch.bfloat16))

        self._pinned_caches: list[Any] = []
        self._pinned_amp_tensors: list[Tensor] = []

        self.slots: list[_StaticStateSlot | _StaticAttentionSlot] = []
        self.attn_local_bufs: list[Tensor | None] = []
        static_states: list[Any] = []
        for idx, block in enumerate(decoder.blocks):
            st = ref_cache.states[idx]
            if isinstance(block.mem, AttentionLayer):
                mem_st = st[0] if isinstance(st, tuple) else st
                slot_kv_dtype = (
                    amp_dtype
                    if (use_amp_weights and mem_st.k_cache.dtype == torch.float32)
                    else mem_st.k_cache.dtype
                )
                self.slots.append(
                    _StaticAttentionSlot(
                        block.mem,
                        mem_st,
                        batch,
                        kv_cap,
                        device,
                        kv_dtype=slot_kv_dtype,
                        has_left_pad=self.has_left_pad,
                    )
                )
                if isinstance(st, tuple):
                    with torch.inference_mode(False), torch.no_grad():
                        self.attn_local_bufs.append(torch.zeros_like(st[1], device=device))
                else:
                    self.attn_local_bufs.append(None)
                static_states.append(None)
            else:
                slot = _StaticStateSlot(st, device)
                self.slots.append(slot)
                self.attn_local_bufs.append(None)
                static_states.append(slot.as_block_state())

        self.static_cache = None if self.has_attention else RecurrentCache(static_states)
        self.static_states = static_states

        with torch.inference_mode(False), torch.no_grad():
            self.static_input = torch.zeros((batch, 1), device=device, dtype=torch.long)

        # Pre-cast & pin FP32 Linear / output weights into amp_dtype once for the captured graph
        # so replaying under autocast(cache_enabled=False) NEVER recasts FP32 weights per token,
        # while restoring all original FP32 parameters untouched in `finally:`.
        saved_params: list[tuple[nn.Module, str, Tensor]] = []
        saved_delta_caches: list[tuple[SHRFDeltaLayer, Any, Any, Any]] = []
        saved_attn_caches: list[tuple[AttentionLayer, Any]] = []
        saved_moe_caches: list[tuple[SwiGLUMoE, Any]] = []
        saved_output_override = getattr(decoder, "_amp_output_weight_override", None)

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True, cache_enabled=False)
            if amp_enabled
            else nullcontext()
        )

        try:
            if use_amp_weights:
                with torch.inference_mode(False), torch.no_grad():
                    for mod in decoder.modules():
                        if isinstance(mod, nn.Linear):
                            w = mod._parameters.get("weight")
                            if w is not None and w.dtype == torch.float32:
                                w_cast = w.to(amp_dtype)
                                self._pinned_amp_tensors.append(w_cast)
                                saved_params.append((mod, "weight", w))
                                mod._parameters["weight"] = w_cast
                            b = mod._parameters.get("bias")
                            if b is not None and b.dtype == torch.float32:
                                b_cast = b.to(amp_dtype)
                                self._pinned_amp_tensors.append(b_cast)
                                saved_params.append((mod, "bias", b))
                                mod._parameters["bias"] = b_cast
                    if decoder.tie_word_embeddings and decoder.embed.weight.dtype == torch.float32:
                        out_w_cast = decoder.embed.weight.to(amp_dtype)
                        self._pinned_amp_tensors.append(out_w_cast)
                        decoder._amp_output_weight_override = out_w_cast
                for block in decoder.blocks:
                    if isinstance(block.mem, SHRFDeltaLayer):
                        saved_delta_caches.append(
                            (block.mem, block.mem._w_cat_cache, block.mem._route_cache, block.mem._base_route_cache)
                        )
                        block.mem._w_cat_cache = None
                    elif isinstance(block.mem, AttentionLayer):
                        saved_attn_caches.append((block.mem, block.mem._qkv_cache))
                        block.mem._qkv_cache = None
                    if isinstance(block.mlp, SwiGLUMoE):
                        saved_moe_caches.append((block.mlp, block.mlp._expert_cache))
                        block.mlp._expert_cache = None

            # Prewarm fused weights and RoPE caches before stream capture and pin their GPU
            # storage so subsequent longer eager calls cannot free/recycle captured pointers.
            for block in decoder.blocks:
                if isinstance(block.mlp, SwiGLUMoE):
                    block.mlp._get_stacked_experts()
                    if block.mlp._expert_cache is not None:
                        self._pinned_caches.append(block.mlp._expert_cache)
                if isinstance(block.mem, SHRFDeltaLayer):
                    block.mem._prewarm_fused_projections()
                    self._pinned_caches.append(
                        (block.mem._w_cat_cache, block.mem._route_cache, block.mem._base_route_cache)
                    )
                    _prewarm_rope_module(block.mem.sem_rope, rope_cap, device)
                    if block.mem.sem_rope is not None:
                        self._pinned_caches.append(
                            (block.mem.sem_rope._cos_cache, block.mem.sem_rope._sin_cache)
                        )
                elif isinstance(block.mem, AttentionLayer):
                    _prewarm_rope_module(block.mem.rope, rope_cap, device)
                    if block.mem.rope is not None:
                        self._pinned_caches.append(
                            (block.mem.rope._cos_cache, block.mem.rope._sin_cache)
                        )

            # Run 2 warmup steps on a reusable side stream to avoid leaking per-stream cuBLAS workspaces.
            self._reset_for_warmup()
            capture_stream = _get_capture_stream(device)
            capture_stream.wait_stream(torch.cuda.current_stream(device=device))
            with amp_ctx:
                with torch.cuda.stream(capture_stream):
                    out_logits = self._run_step()
                    with torch.inference_mode(False), torch.no_grad():
                        self.static_logits = torch.empty_like(out_logits)
                    self.static_logits.copy_(out_logits)
                    out_logits = self._run_step()
                    self.static_logits.copy_(out_logits)
                torch.cuda.current_stream(device=device).wait_stream(capture_stream)

                for block in decoder.blocks:
                    if isinstance(block.mem, AttentionLayer) and block.mem._qkv_cache is not None:
                        self._pinned_caches.append(block.mem._qkv_cache)

                # Reset static buffers to safe initial positions and capture graph.
                self._reset_for_warmup()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=capture_stream):
                    out_logits = self._run_step()
                    self.static_logits.copy_(out_logits)
                torch.cuda.current_stream(device=device).wait_stream(capture_stream)
        finally:
            for mod, attr, orig in saved_params:
                mod._parameters[attr] = orig
            decoder._amp_output_weight_override = saved_output_override
            for mem, wc, rc, bc in saved_delta_caches:
                mem._w_cat_cache = wc
                mem._route_cache = rc
                mem._base_route_cache = bc
            for mem, qc in saved_attn_caches:
                mem._qkv_cache = qc
            for mlp, ec in saved_moe_caches:
                mlp._expert_cache = ec

    def _reset_for_warmup(self) -> None:
        self.static_input.zero_()
        for idx, slot in enumerate(self.slots):
            slot.reset_for_warmup()
            if isinstance(slot, _StaticStateSlot):
                self.static_states[idx] = slot.as_block_state()
            elif self.attn_local_bufs[idx] is not None:
                self.attn_local_bufs[idx].zero_()
        if self.static_cache is not None:
            self.static_cache.states[:] = self.static_states

    def _run_step(self) -> Tensor:
        if not self.has_attention:
            out_logits, _, _ = self.decoder(self.static_input, self.static_cache, return_last_logits=True)
            for idx, slot in enumerate(self.slots):
                slot.sync_inplace(self.static_cache.states[idx])
                self.static_cache.states[idx] = slot.as_block_state()
            return out_logits

        decoder = self.decoder
        hidden = decoder.embed(self.static_input)
        if decoder.modality is not None:
            hidden = decoder.modality._tag_modality(hidden, 0)
        for idx, block in enumerate(decoder.blocks):
            slot = self.slots[idx]
            if isinstance(slot, _StaticAttentionSlot):
                normalized = block.ln1(hidden)
                h = slot.step(normalized)
                if block.memory_gate is not None:
                    h = h * block.memory_gate(normalized).sigmoid()
                if block.local is not None:
                    loc_buf = self.attn_local_bufs[idx]
                    local, next_loc = block.local(normalized, loc_buf, valid_mask=None)
                    loc_buf.copy_(next_loc)
                    h = h + local
                if block.post_ln1 is not None:
                    h = block.post_ln1(h)
                hidden = hidden + h
                ffn_out = block.mlp(block.ln2(hidden))
                if block.post_ln2 is not None:
                    ffn_out = block.post_ln2(ffn_out)
                hidden = hidden + ffn_out
            else:
                hidden, next_st = block(hidden, self.static_states[idx], write_weight=None, valid_mask=None)
                slot.sync_inplace(next_st)
                self.static_states[idx] = slot.as_block_state()
        if decoder.ponder_halt is not None:
            hidden, _ = decoder._apply_ponder(hidden, valid_mask=None)
        return F.linear(decoder.final(hidden), decoder._output_weight())

    def load_from_cache(self, cache: RecurrentCache) -> None:
        for idx, slot in enumerate(self.slots):
            st = cache.states[idx]
            if isinstance(slot, _StaticAttentionSlot):
                mem_st = st[0] if isinstance(st, tuple) else st
                slot.load_from_state(mem_st)
                if self.attn_local_bufs[idx] is not None:
                    self.attn_local_bufs[idx].copy_(st[1])
            else:
                slot.load_from_block_state(st)
                self.static_states[idx] = slot.as_block_state()
        if self.static_cache is not None:
            self.static_cache.states[:] = self.static_states

    def export_to_cache(self, cache: RecurrentCache) -> None:
        for idx, slot in enumerate(self.slots):
            if isinstance(slot, _StaticAttentionSlot):
                st = cache.states[idx]
                mem_st = st[0] if isinstance(st, tuple) else st
                slot.export_to_state(mem_st)
                if self.attn_local_bufs[idx] is not None:
                    cache.states[idx] = (mem_st, self.attn_local_bufs[idx].clone())
            else:
                slot.export_to_block_state(cache.states, idx)

    def replay(self, next_tok: Tensor) -> Tensor:
        self.static_input.copy_(next_tok)
        self.graph.replay()
        return self.static_logits


@dataclass
class CausalLMOutput:
    """Hugging Face-compatible CausalLM return structure."""

    loss: Tensor | None = None
    logits: Tensor | None = None
    past_key_values: RecurrentCache | None = None
    aux_loss: Tensor | None = None

    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)


@dataclass
class SHRFUniversalConfig:
    """Serializable universal configuration compatible with Hugging Face config.json."""

    vocab_size: int = 4096
    hidden_size: int = 512
    num_hidden_layers: int = 8
    intermediate_size: int = 1408
    max_position_embeddings: int = 4096
    layer_types: list[str] | str = "omega"
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    sliding_window: int | None = 256
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0
    rope_layout: str = "interleaved"
    sliding_rope_theta: float | None = None
    sliding_partial_rotary_factor: float | None = None
    qk_norm: bool = False
    head_gate: bool = False
    attention_bias: bool = False
    sandwich_norm: bool = False
    local_lags: int = 3
    local_rank: int = 32
    conv_include_current: bool = False
    episodic_capacity: int | None = None
    episodic_revisions: int | None = None
    episodic_retrieval: bool = False
    episodic_top_k: int = 2
    episodic_dim: int | None = None
    episodic_write_threshold: float = 0.5
    num_experts: int = 1
    num_experts_per_tok: int = 2
    moe_aux_weight: float = 0.01
    ponder_steps: int = 1
    ponder_threshold: float = 0.99
    ponder_aux_weight: float = 0.0
    modality_cfg: dict[str, Any] | None = None
    chunk_size: int | None = None
    delta_config: dict[str, Any] = field(default_factory=dict)
    shrf_config: dict[str, Any] = field(default_factory=dict)
    bos_token_id: int | None = 256
    eos_token_id: int | None = 257
    pad_token_id: int | None = 258
    model_type: str = "shrf"
    architectures: list[str] = field(default_factory=lambda: ["SHRFForCausalLM"])

    def resolved_layer_types(self) -> tuple[str, ...]:
        return resolve_layer_types(self.layer_types, self.num_hidden_layers, memory_mode="omega")

    def build_decoder(self, *, dtype: torch.dtype | None = None) -> SHRFDecoder:
        layers_resolved = self.resolved_layer_types()
        effective_chunk = self.chunk_size or min(self.max_position_embeddings, 512)
        attn_cfg = AttentionConfig(
            d_model=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            window_size=None,
            rope_theta=self.rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
            rope_layout=self.rope_layout,
            qk_norm=self.qk_norm,
            head_gate=self.head_gate,
            bias=self.attention_bias,
            norm_eps=self.rms_norm_eps,
        )
        swa_cfg = AttentionConfig(
            d_model=self.hidden_size,
            num_heads=self.num_attention_heads,
            num_kv_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            window_size=self.sliding_window,
            rope_theta=self.rope_theta if self.sliding_rope_theta is None else self.sliding_rope_theta,
            partial_rotary_factor=(
                self.partial_rotary_factor
                if self.sliding_partial_rotary_factor is None
                else self.sliding_partial_rotary_factor
            ),
            rope_layout=self.rope_layout,
            qk_norm=self.qk_norm,
            head_gate=self.head_gate,
            bias=self.attention_bias,
            norm_eps=self.rms_norm_eps,
        )
        local_cfg = (
            LocalConfig(
                d_model=self.hidden_size,
                lags=self.local_lags,
                rank=self.local_rank,
                include_current=self.conv_include_current,
            )
            if self.local_lags > 0
            else None
        )
        lt_lower = self.layer_types.lower() if isinstance(self.layer_types, str) else ""
        is_v2_preset = lt_lower in ("omega_v2", "foundation", "universal")
        is_v3_preset = lt_lower in ("omega_v3", "hybrid_v3")
        is_v4_preset = lt_lower in ("omega_v4", "hybrid_v4")
        preset_defaults = (
            omega_v4_defaults(self.hidden_size)
            if is_v4_preset
            else (
                omega_v3_defaults(self.hidden_size)
                if is_v3_preset
                else (omega_v2_defaults(self.hidden_size) if is_v2_preset else {})
            )
        )
        merged_delta_dict = {
            **preset_defaults,
            **{k: v for k, v in self.delta_config.items() if k not in ("d_model", "chunk_size")},
        }
        delta_cfg = (
            SHRFDeltaConfig(d_model=self.hidden_size, chunk_size=effective_chunk, **merged_delta_dict)
            if merged_delta_dict and "omega" in layers_resolved
            else None
        )
        shrf_cfg = (
            SHRFConfig(d_model=self.hidden_size,
                       **{k: v for k, v in self.shrf_config.items() if k != "d_model"})
            if self.shrf_config and "shrf" in layers_resolved
            else None
        )
        base_cfg = delta_cfg if delta_cfg is not None else shrf_cfg

        class _DefaultDtype:
            def __init__(self, target_dtype: torch.dtype):
                self.target = target_dtype
                self.prev = torch.get_default_dtype()

            def __enter__(self):
                torch.set_default_dtype(self.target)

            def __exit__(self, *_):
                torch.set_default_dtype(self.prev)

        with (_DefaultDtype(dtype) if dtype is not None else nullcontext()):
            return SHRFDecoder(
                vocab_size=self.vocab_size,
                width=self.hidden_size,
                layers=self.num_hidden_layers,
                mlp_hidden=self.intermediate_size,
                context=effective_chunk,
                cfg=base_cfg,
                delta_cfg=delta_cfg,
                shrf_cfg=shrf_cfg,
                memory_mode="omega" if "omega" in layers_resolved else "shrf",
                local_lags=self.local_lags,
                local_rank=self.local_rank,
                episodic_capacity=self.episodic_capacity,
                episodic_revisions=self.episodic_revisions,
                layer_types=(
                    self.layer_types
                    if (is_v2_preset or is_v3_preset or is_v4_preset)
                    else layers_resolved
                ),
                tie_word_embeddings=self.tie_word_embeddings,
                attention_cfg=attn_cfg,
                sliding_attention_cfg=swa_cfg,
                local_cfg=local_cfg,
                rms_norm_eps=self.rms_norm_eps,
                sandwich_norm=self.sandwich_norm,
                num_experts=self.num_experts,
                num_experts_per_tok=self.num_experts_per_tok,
                moe_aux_weight=self.moe_aux_weight,
                episodic_retrieval=self.episodic_retrieval,
                episodic_top_k=self.episodic_top_k,
                episodic_dim=self.episodic_dim,
                episodic_write_threshold=self.episodic_write_threshold,
                ponder_steps=self.ponder_steps,
                ponder_threshold=self.ponder_threshold,
                ponder_aux_weight=self.ponder_aux_weight,
                modality_cfg=self.modality_cfg,
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        lt_lower = self.layer_types.lower() if isinstance(self.layer_types, str) else ""
        if lt_lower in ("omega_v2", "foundation", "universal", "omega_v3", "hybrid_v3"):
            defs = (
                omega_v3_defaults(self.hidden_size)
                if lt_lower in ("omega_v3", "hybrid_v3")
                else omega_v2_defaults(self.hidden_size)
            )
            defs["decay_bias_range"] = list(defs["decay_bias_range"])
            data["delta_config"] = {
                **defs,
                **{k: v for k, v in self.delta_config.items() if k not in ("d_model", "chunk_size")},
            }
        data["layer_types"] = list(self.resolved_layer_types())
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SHRFUniversalConfig:
        valid_fields = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "config.json"
        tmp_path = out / f".config.json.{os.getpid()}.{uuid4().hex}.tmp"
        try:
            tmp_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, cfg_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> SHRFUniversalConfig:
        path = Path(model_path)
        cfg_file = path / "config.json" if path.is_dir() else path
        return cls.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))


class SHRFForCausalLM(nn.Module):
    """Universal CausalLM compatible with Hugging Face style APIs, giant vocabs, and hybrid states."""

    def __init__(self, config: SHRFUniversalConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.config = config
        self.model = config.build_decoder(dtype=dtype)
        self._cuda_graph_cache: dict[tuple[Any, ...], _CUDAGraphDecodeRunner] = {}
        self._cuda_graph_param_stamp: tuple[Any, ...] | None = None
        self._last_generate_used_cuda_graph: bool = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed = value

    def resize_token_embeddings(self, new_vocab_size: int) -> nn.Embedding:
        self.model.resize_token_embeddings(new_vocab_size)
        self.config.vocab_size = new_vocab_size
        return self.model.embed

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        past_key_values: RecurrentCache | None = None,
        labels: Tensor | None = None,
        use_cache: bool = True,
        logits_to_keep: int | None = None,
        chunk_loss_tokens: int | None = 512,
        write_weight: Tensor | None = None,
        checkpoint_blocks: bool = False,
        reset_mask: Tensor | None = None,
        shift_labels: bool = True,
    ) -> CausalLMOutput:
        valid_mask = None if attention_mask is None else attention_mask.bool()
        reset_kwargs = {"reset_mask": reset_mask} if reset_mask is not None else {}
        if (
            past_key_values is None
            and use_cache
            and not checkpoint_blocks
            and (self.model.episodic_bridge is not None or self.model.episodic_capacity is not None)
        ):
            past_key_values = self.model.new_cache(input_ids.shape[0])
        if labels is not None and logits_to_keep is None:
            # Memory-efficient path for huge vocabularies: skip full [B, T, V] materialization unless requested.
            hidden, next_states, aux = self.model(
                input_ids,
                past_key_values,
                write_weight=write_weight,
                valid_mask=valid_mask,
                checkpoint_blocks=checkpoint_blocks,
                return_hidden=True,
                **reset_kwargs,
            )
            if shift_labels:
                target_h = hidden[:, :-1]
                target_labels = labels[:, 1:]
                if valid_mask is not None:
                    target_labels = target_labels.masked_fill(~(valid_mask[:, :-1] & valid_mask[:, 1:]), -100)
                if reset_mask is not None:
                    target_labels = target_labels.masked_fill(
                        reset_mask.to(device=target_labels.device, dtype=torch.bool)[:, 1:],
                        -100,
                    )
            else:
                if labels.shape != hidden.shape[:2]:
                    raise ValueError(
                        f"Expected labels with shape {tuple(hidden.shape[:2])} when shift_labels=False, "
                        f"got {tuple(labels.shape)}"
                    )
                target_h = hidden
                target_labels = labels
                if valid_mask is not None:
                    target_labels = target_labels.masked_fill(~valid_mask, -100)
            loss = chunked_cross_entropy(
                self.model.final(target_h),
                self.model._output_weight(),
                target_labels,
                chunk_tokens=512 if chunk_loss_tokens is None else chunk_loss_tokens,
            )
            cache = past_key_values if isinstance(past_key_values, RecurrentCache) else (
                RecurrentCache(next_states) if (use_cache and next_states is not None) else None
            )
            return CausalLMOutput(loss=loss, logits=None, past_key_values=cache, aux_loss=aux)

        logits, next_states, aux = self.model(
            input_ids,
            past_key_values,
            write_weight=write_weight,
            valid_mask=valid_mask,
            checkpoint_blocks=checkpoint_blocks,
            logits_to_keep=logits_to_keep,
            **reset_kwargs,
        )
        loss = None
        if labels is not None:
            if valid_mask is not None and not bool(valid_mask.all()):
                raise ValueError("Use logits_to_keep=None when computing loss with padded attention_mask")
            if shift_labels:
                if logits.shape[1] < 2:
                    raise ValueError("Computing loss requires logits_to_keep >= 2 or logits_to_keep=None")
                shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
                target_labels = labels[:, -(logits.shape[1] - 1) :]
                if reset_mask is not None:
                    target_labels = target_labels.masked_fill(
                        reset_mask.to(device=target_labels.device, dtype=torch.bool)[:, -(logits.shape[1] - 1) :],
                        -100,
                    )
            else:
                if logits.shape[1] < 1:
                    raise ValueError("Computing loss requires logits_to_keep >= 1 or logits_to_keep=None")
                if labels.shape[0] != logits.shape[0] or labels.shape[1] < logits.shape[1]:
                    raise ValueError(
                        f"Expected labels matching kept logit positions ({logits.shape[0]}, >= {logits.shape[1]}) "
                        f"when shift_labels=False, got {tuple(labels.shape)}"
                    )
                shift_logits = logits.reshape(-1, logits.shape[-1])
                target_labels = labels[:, -logits.shape[1] :]
            flat_l = shift_logits.float()
            flat_t = target_labels.reshape(-1)
            valid_t = flat_t != -100
            safe_t = flat_t.masked_fill(~valid_t, 0)
            per_tok = nn.functional.cross_entropy(flat_l, safe_t, reduction="none") * valid_t.float()
            loss = per_tok.sum() / valid_t.float().sum().clamp_min(1.0)
        cache = past_key_values if isinstance(past_key_values, RecurrentCache) else (
            RecurrentCache(next_states) if (use_cache and next_states is not None) else None
        )
        return CausalLMOutput(loss=loss, logits=logits, past_key_values=cache, aux_loss=aux)

    def _cuda_graph_eligible(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        valid_mask: Tensor | None,
        fast: bool,
        use_cuda_graph: bool | None,
        *,
        has_right_pad: bool = False,
    ) -> bool:
        if use_cuda_graph is False:
            return False
        if not fast:
            return False
        if valid_mask is not None:
            if has_right_pad or not bool(valid_mask.any(dim=1).all().item()):
                return False
        if not input_ids.is_cuda or not torch.cuda.is_available():
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        min_tokens = 2 if use_cuda_graph is True else 8
        if max_new_tokens < min_tokens:
            return False
        if self.model.episodic_bridge is not None:
            return False
        for block in self.model.blocks:
            mem = block.mem
            if isinstance(mem, SHRFDeltaLayer):
                if mem.cfg.r_key > 64 or mem.cfg.d_value > 128:
                    return False
                if mem.ak.weight.dtype == torch.float64:
                    return False
            elif not isinstance(mem, (LocalLayer, AttentionLayer)):
                return False
        return True

    def _model_param_stamp(self) -> tuple[Any, ...] | None:
        items: list[Any] = []
        for t in (*self.model.parameters(), *self.model.buffers()):
            if t.is_inference():
                return None
            items.append((t.data_ptr(), t._version, t.dtype, t.device))
        return tuple(items)

    def _get_or_capture_cuda_graph_runner(
        self,
        cache: RecurrentCache,
        batch: int,
        prompt_len: int,
        max_new_tokens: int,
        device: torch.device,
        *,
        has_left_pad: bool = False,
    ) -> _CUDAGraphDecodeRunner:
        device = self.model.embed.weight.device
        total_seq = prompt_len + max_new_tokens
        has_full_gqa = any(
            isinstance(b.mem, AttentionLayer) and b.mem.cfg.window_size is None
            for b in self.model.blocks
        )
        # Tight 256-token bucketing (vs power-of-2 doubling) saves up to 50% KV VRAM at long context.
        kv_cap = (((max(128, total_seq) + 255) // 256) * 256) if has_full_gqa else 0
        rope_cap = max(self.config.max_position_embeddings, total_seq + 16)
        amp_key = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        stamp = None if self.training else self._model_param_stamp()

        if stamp is None:
            self._cuda_graph_cache.clear()
            self._cuda_graph_param_stamp = None
            return _CUDAGraphDecodeRunner(
                self.model, cache, batch, kv_cap, rope_cap, device, has_left_pad=has_left_pad,
            )

        if stamp != self._cuda_graph_param_stamp:
            self._cuda_graph_cache.clear()
            self._cuda_graph_param_stamp = stamp

        cache_key = (batch, device, self.model.embed.weight.dtype, kv_cap, amp_key, bool(has_left_pad))
        runner = self._cuda_graph_cache.get(cache_key)
        if runner is not None and runner.rope_cap >= total_seq:
            return runner

        if len(self._cuda_graph_cache) >= 4:
            self._cuda_graph_cache.clear()
        runner = _CUDAGraphDecodeRunner(
            self.model, cache, batch, kv_cap, rope_cap, device, has_left_pad=has_left_pad,
        )
        self._cuda_graph_cache[cache_key] = runner
        return runner

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 32,
        *,
        attention_mask: Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        fast: bool = True,
        use_cuda_graph: bool | None = None,
        return_cache: bool = False,
    ) -> Tensor | tuple[Tensor, RecurrentCache]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        if top_p is not None and (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(float(top_p))
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("top_p must be a finite float in (0, 1]")
        if (
            isinstance(repetition_penalty, bool)
            or not isinstance(repetition_penalty, (int, float))
            or not math.isfinite(float(repetition_penalty))
            or float(repetition_penalty) <= 0.0
        ):
            raise ValueError("repetition_penalty must be finite and positive")
        rep_pen = float(repetition_penalty)
        eff_top_p = None if top_p is None else float(top_p)
        if eos_token_id is None:
            eos_set = {self.config.eos_token_id} if self.config.eos_token_id is not None else set()
        elif isinstance(eos_token_id, int):
            eos_set = {eos_token_id}
        else:
            eos_set = {int(t) for t in eos_token_id}

        valid_mask = None if attention_mask is None else attention_mask.bool()
        if valid_mask is not None and bool(valid_mask.all()):
            valid_mask = None
        has_right_pad = False
        if valid_mask is not None and valid_mask.shape[1] > 1:
            has_right_pad = bool((valid_mask[:, :-1] & ~valid_mask[:, 1:]).any().item())
            if has_right_pad:
                warnings.warn(
                    "Right-padded attention_mask passed to generate(); left-padding is recommended "
                    "for autoregressive generation to avoid interior padding tokens.",
                    UserWarning,
                    stacklevel=2,
                )
        has_left_pad = valid_mask is not None and not has_right_pad
        self._last_generate_used_cuda_graph = False
        can_graph = self._cuda_graph_eligible(
            input_ids, max_new_tokens, valid_mask, fast, use_cuda_graph, has_right_pad=has_right_pad,
        )

        with fast_mode(fast):
            logits, cache = self.model.prefill(input_ids, valid_mask=valid_mask)
            batch, prompt_len = input_ids.shape
            out = input_ids.new_empty((batch, prompt_len + max_new_tokens))
            out[:, :prompt_len] = input_ids
            written = 0
            finished = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
            any_finished = False
            pad_id = (
                0
                if (self.config.pad_token_id is None or int(self.config.pad_token_id) >= self.config.vocab_size)
                else int(self.config.pad_token_id)
            )
            eff_temp = max(float(temperature), 1e-5) if temperature > 0.0 else 0.0
            # Batched EOS polling for both B==1 and B>1 under CUDA Graphs (zero per-step D2H syncs
            # and zero eager fallback cliff on partial-batch EOS; disabled when return_cache=True
            # so returned cache stops strictly at the exact EOS token).
            batch_b1_eos = bool(batch == 1 and eos_set and can_graph and eff_temp == 0.0 and not return_cache)
            batch_bn_eos = bool(batch > 1 and eos_set and can_graph and not return_cache)
            eos_t = (
                torch.tensor(sorted(eos_set), dtype=input_ids.dtype, device=input_ids.device)
                if (batch_b1_eos or batch_bn_eos)
                else None
            )
            eos_interval = 16
            eos_checked = 0

            runner: _CUDAGraphDecodeRunner | None = None
            graph_active = False

            for step_idx in range(max_new_tokens):
                step_logits = logits[:, -1]
                if rep_pen != 1.0:
                    seen = out[:, : prompt_len + step_idx]
                    scores = step_logits.float().clone()
                    if valid_mask is None:
                        gathered = scores.gather(1, seen)
                        penalized = torch.where(gathered < 0, gathered * rep_pen, gathered / rep_pen)
                        scores.scatter_(1, seen, penalized)
                    else:
                        if step_idx > 0:
                            gen_valid = torch.ones((batch, step_idx), dtype=torch.bool, device=seen.device)
                            seen_valid = torch.cat((valid_mask, gen_valid), dim=1)
                        else:
                            seen_valid = valid_mask
                        vocab_n = scores.shape[1]
                        seen_mask = torch.zeros((batch, vocab_n + 1), dtype=torch.bool, device=seen.device)
                        safe_seen = torch.where(seen_valid, seen, vocab_n)
                        seen_mask.scatter_(1, safe_seen, True)
                        seen_mask = seen_mask[:, :vocab_n]
                        scores = torch.where(
                            seen_mask,
                            torch.where(scores < 0, scores * rep_pen, scores / rep_pen),
                            scores,
                        )
                    step_logits = scores
                if eff_temp <= 0.0:
                    next_tok = step_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = step_logits.float() / eff_temp
                    if top_k is not None and top_k < scaled.shape[-1]:
                        vals, _ = torch.topk(scaled, top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < vals[:, -1:], -torch.inf)
                    if eff_top_p is not None and eff_top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
                        sorted_probs = sorted_logits.softmax(dim=-1)
                        cum_probs = sorted_probs.cumsum(dim=-1)
                        sorted_remove = (cum_probs - sorted_probs) > eff_top_p
                        sorted_remove[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(sorted_remove, -torch.inf)
                        sampled_sorted = torch.multinomial(sorted_logits.softmax(dim=-1), num_samples=1)
                        next_tok = sorted_indices.gather(-1, sampled_sorted)
                    else:
                        next_tok = torch.multinomial(scaled.softmax(dim=-1), num_samples=1)
                if batch == 1:
                    out[:, prompt_len + step_idx] = next_tok[:, 0]
                    written += 1
                    if batch_b1_eos:
                        if (written - eos_checked) >= eos_interval or step_idx + 1 == max_new_tokens:
                            assert eos_t is not None
                            seg = out[0, prompt_len + eos_checked : prompt_len + written]
                            hit = (seg.unsqueeze(-1) == eos_t).any()
                            if bool(hit.item()):
                                gen_slice = seg.tolist()
                                for pos_i, tid in enumerate(gen_slice):
                                    if tid in eos_set:
                                        written = eos_checked + pos_i + 1
                                        break
                                break
                            eos_checked = written
                    elif eos_set and int(next_tok.item()) in eos_set:
                        break
                    if step_idx + 1 < max_new_tokens:
                        if can_graph and runner is None:
                            runner = self._get_or_capture_cuda_graph_runner(
                                cache, batch, prompt_len, max_new_tokens, input_ids.device,
                                has_left_pad=has_left_pad,
                            )
                            runner.load_from_cache(cache)
                            graph_active = True
                            self._last_generate_used_cuda_graph = True
                        if graph_active:
                            logits = runner.replay(next_tok)
                        else:
                            logits, _, _ = self.model(next_tok, cache, return_last_logits=True)
                elif batch_bn_eos:
                    # Keep CUDA Graph active across partial-batch EOS with periodic GPU EOS polling;
                    # per-row states are strictly independent, so post-EOS tokens are trimmed/padded cleanly.
                    out[:, prompt_len + step_idx] = next_tok[:, 0]
                    written += 1
                    if (written - eos_checked) >= eos_interval or step_idx + 1 == max_new_tokens:
                        assert eos_t is not None
                        seg = out[:, prompt_len + eos_checked : prompt_len + written]
                        hit_seg = (seg.unsqueeze(-1) == eos_t).any(dim=-1)
                        finished = finished | hit_seg.any(dim=-1)
                        all_done = bool(finished.all().item())
                        eos_checked = written
                        if all_done or step_idx + 1 == max_new_tokens:
                            gen_all = out[:, prompt_len : prompt_len + written]
                            hit_all = (gen_all.unsqueeze(-1) == eos_t).any(dim=-1)
                            row_has_eos = hit_all.any(dim=-1)
                            if bool(row_has_eos.any().item()):
                                first_eos = hit_all.to(torch.int64).argmax(dim=-1)
                                if all_done:
                                    written = int(first_eos.max().item()) + 1
                                    gen_all = out[:, prompt_len : prompt_len + written]
                                pos_grid = torch.arange(written, device=input_ids.device, dtype=torch.int64).unsqueeze(0)
                                after_eos = row_has_eos.unsqueeze(1) & (pos_grid > first_eos.unsqueeze(1))
                                gen_all.masked_fill_(after_eos, pad_id)
                            if all_done:
                                break
                    if step_idx + 1 < max_new_tokens:
                        if can_graph and runner is None:
                            runner = self._get_or_capture_cuda_graph_runner(
                                cache, batch, prompt_len, max_new_tokens, input_ids.device,
                                has_left_pad=has_left_pad,
                            )
                            runner.load_from_cache(cache)
                            graph_active = True
                            self._last_generate_used_cuda_graph = True
                        if graph_active:
                            logits = runner.replay(next_tok)
                        else:
                            logits, _, _ = self.model(next_tok, cache, return_last_logits=True)
                else:
                    if any_finished:
                        next_tok = torch.where(finished[:, None], torch.full_like(next_tok, pad_id), next_tok)
                    out[:, prompt_len + step_idx] = next_tok[:, 0]
                    written += 1
                    if eos_set:
                        hit = torch.zeros_like(finished)
                        for eid in eos_set:
                            hit = hit | (next_tok[:, 0] == eid)
                        hit = hit & (~finished)
                        if bool(hit.any()):
                            finished = finished | hit
                            any_finished = True
                            if bool(finished.all()):
                                break
                    if step_idx + 1 < max_new_tokens:
                        if any_finished:
                            if graph_active:
                                runner.export_to_cache(cache)
                                graph_active = False
                            step_mask = (~finished)[:, None]
                            logits, _, _ = self.model(next_tok, cache, valid_mask=step_mask, return_last_logits=True)
                        else:
                            if can_graph and runner is None:
                                runner = self._get_or_capture_cuda_graph_runner(
                                    cache, batch, prompt_len, max_new_tokens, input_ids.device,
                                    has_left_pad=has_left_pad,
                                )
                                runner.load_from_cache(cache)
                                graph_active = True
                                self._last_generate_used_cuda_graph = True
                            if graph_active:
                                logits = runner.replay(next_tok)
                            else:
                                logits, _, _ = self.model(next_tok, cache, return_last_logits=True)
            if return_cache:
                if graph_active and runner is not None:
                    runner.export_to_cache(cache)
                return out[:, : prompt_len + written], cache
        return out[:, : prompt_len + written]

    def save_pretrained(self, save_directory: str | Path, *, use_safetensors: bool = True) -> Path:
        out = self.config.save_pretrained(save_directory)
        state = _detach_unaliased_cpu_state(self.model.state_dict())
        if use_safetensors:
            save_safetensors_file(state, out / "model.safetensors")
            return out
        bin_path = out / "pytorch_model.bin"
        tmp_path = out / f".pytorch_model.bin.{os.getpid()}.{uuid4().hex}.tmp"
        try:
            torch.save(state, tmp_path)
            os.replace(tmp_path, bin_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out

    def export_gguf(self, path: str | Path, *, quantize: str = "f32") -> Path:
        """Export model config and weights to GGUF v3 binary format (f32, f16, or q8_0)."""
        from .export import export_gguf

        return export_gguf(self, path, quantize=quantize)

    def export_torchscript(self, path: str | Path, *, seq_len: int = 16) -> Path:
        """Export a traced stateless TorchScript prefill graph (.pt)."""
        from .export import export_torchscript

        return export_torchscript(self, path, seq_len=seq_len)

    def export_onnx(self, path: str | Path, *, seq_len: int = 16, opset_version: int = 17) -> Path:
        """Export an ONNX prefill graph with dynamic batch/sequence axes."""
        from .export import export_onnx

        return export_onnx(self, path, seq_len=seq_len, opset_version=opset_version)

    @classmethod
    def from_pretrained(
        cls,
        model_directory: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> SHRFForCausalLM:
        directory = Path(model_directory)
        config = SHRFUniversalConfig.from_pretrained(directory)
        state = _normalize_decoder_state_dict(_load_state_dict(directory, map_location=map_location))
        embed_w = state.get("embed.weight")
        inferred_dtype = dtype
        if inferred_dtype is None and isinstance(embed_w, Tensor) and embed_w.is_floating_point():
            inferred_dtype = embed_w.dtype
        if isinstance(embed_w, Tensor):
            target_device = embed_w.device
        elif isinstance(map_location, (str, torch.device)):
            target_device = torch.device(map_location)
        else:
            first_t = next((v for v in state.values() if isinstance(v, Tensor)), None)
            target_device = first_t.device if first_t is not None else torch.device("cpu")
        if dtype is not None:
            for key in list(state.keys()):
                val = state[key]
                if isinstance(val, Tensor) and val.is_floating_point() and val.dtype != dtype:
                    state[key] = val.to(dtype=dtype)
        with torch.device("meta"):
            instance = cls(config, dtype=inferred_dtype)
        instance.model.load_state_dict(state, strict=True, assign=True)
        for mod in instance.model.modules():
            if isinstance(mod, RotaryEmbedding):
                mod.reset_inv_freq(device=target_device)
        return instance


def _normalize_decoder_state_dict(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Accept both flat decoder keys (``embed.weight``) and HF-prefixed keys (``model.embed.weight``)."""
    if "embed.weight" in state:
        return state
    if "model.embed.weight" in state or any(k.startswith("model.blocks.") for k in state):
        return {(k[6:] if k.startswith("model.") else k): v for k, v in state.items()}
    return state


def _detach_unaliased_cpu_state(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Detach and move state tensors to contiguous CPU storage, cloning any aliased storages."""
    seen_storages: set[tuple[int, int]] = set()
    clean: dict[str, Tensor] = {}
    for k, v in state.items():
        t = v.detach().cpu().contiguous()
        if t.numel() > 0:
            storage_key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
            if storage_key in seen_storages:
                t = t.clone()
            else:
                seen_storages.add(storage_key)
        clean[k] = t
    return clean


_SAFETENSORS_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


_TORCH_TO_SAFETENSORS = {v: k for k, v in _SAFETENSORS_DTYPES.items()}


def save_safetensors_file(tensors: dict[str, Tensor], path: str | Path, metadata: dict[str, str] | None = None) -> Path:
    """Write tensors atomically to .safetensors using `safetensors` if available or pure-Python streaming."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _detach_unaliased_cpu_state(tensors)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        try:
            from safetensors.torch import save_file

            save_file(clean, str(tmp_path), metadata=metadata)
            os.replace(tmp_path, out_path)
            return out_path
        except ImportError:
            pass

        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        ordered_tensors: list[Tensor] = []
        offset = 0
        for name, cpu_t in clean.items():
            if cpu_t.dtype not in _TORCH_TO_SAFETENSORS:
                raise ValueError(f"Unsupported safetensors dtype {cpu_t.dtype} for {name!r}")
            nbytes = int(cpu_t.numel()) * int(cpu_t.element_size())
            end = offset + nbytes
            header[name] = {
                "dtype": _TORCH_TO_SAFETENSORS[cpu_t.dtype],
                "shape": list(cpu_t.shape),
                "data_offsets": [offset, end],
            }
            ordered_tensors.append(cpu_t)
            offset = end

        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad
        chunk_bytes = 16 * 1024 * 1024
        with open(tmp_path, "wb") as handle:
            handle.write(struct.pack("<Q", len(hdr_bytes)))
            handle.write(hdr_bytes)
            for cpu_t in ordered_tensors:
                if cpu_t.numel() == 0:
                    continue
                flat_u8 = cpu_t.reshape(-1).view(torch.uint8).numpy()
                mv = memoryview(flat_u8)
                try:
                    for pos in range(0, len(mv), chunk_bytes):
                        handle.write(mv[pos : pos + chunk_bytes])
                finally:
                    mv.release()
        os.replace(tmp_path, out_path)
        return out_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load_safetensors_file(path: str | Path, *, device: str | torch.device = "cpu") -> dict[str, Tensor]:
    """Load tensors from a .safetensors file using `safetensors` if available or pure-Python streaming."""
    try:
        from safetensors.torch import load_file

        return load_file(str(path), device=str(device))
    except ImportError:
        pass
    target_device = torch.device(device)
    tensors: dict[str, Tensor] = {}
    with open(path, "rb") as handle:
        file_size = os.fstat(handle.fileno()).st_size
        if file_size < 8:
            raise ValueError(f"Invalid safetensors file {path!r}: truncated header length")
        header_size = struct.unpack("<Q", handle.read(8))[0]
        if header_size == 0 or 8 + header_size > file_size:
            raise ValueError(
                f"Invalid safetensors header size {header_size} for file of {file_size} bytes ({path!r})"
            )
        header = json.loads(handle.read(header_size).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors header in {path!r}: expected JSON object")
        data_offset = 8 + header_size
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid safetensors entry for tensor {name!r} in {path!r}")
            dtype_key = meta.get("dtype")
            if dtype_key not in _SAFETENSORS_DTYPES:
                raise ValueError(f"Unsupported safetensors dtype {dtype_key!r} for tensor {name!r}")
            dtype = _SAFETENSORS_DTYPES[dtype_key]
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, (list, tuple))
                or len(offsets) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets)
            ):
                raise ValueError(f"Invalid safetensors data_offsets {offsets!r} for tensor {name!r}")
            start, end = offsets
            raw_shape = meta.get("shape")
            if (
                not isinstance(raw_shape, (list, tuple))
                or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape)
            ):
                raise ValueError(f"Invalid safetensors shape {raw_shape!r} for tensor {name!r}")
            shape = tuple(raw_shape)
            if not (0 <= start <= end):
                raise ValueError(
                    f"Invalid safetensors data_offsets [{start}, {end}] for tensor {name!r} in {path!r}"
                )
            if data_offset + end > file_size:
                raise ValueError(
                    f"Safetensors data_offsets [{start}, {end}] exceed file size {file_size} for tensor {name!r}"
                )
            expected_nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            nbytes = end - start
            if nbytes != expected_nbytes:
                raise ValueError(
                    f"Safetensors byte length mismatch for tensor {name!r}: "
                    f"offsets span {nbytes} bytes, expected {expected_nbytes} for shape {shape} and dtype {dtype}"
                )
            if nbytes == 0:
                t = torch.empty(shape, dtype=dtype)
            else:
                handle.seek(data_offset + start)
                raw = torch.empty(nbytes, dtype=torch.uint8)
                mv = memoryview(raw.numpy())
                read = 0
                while read < nbytes:
                    chunk = handle.readinto(mv[read:])
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading tensor {name!r} from {path!r}")
                    read += chunk
                mv.release()
                t = raw.view(dtype).reshape(shape)
            tensors[name] = t.to(target_device) if target_device.type != "cpu" else t
    return tensors


def _load_torch_weights(path: Path, *, map_location="cpu") -> dict[str, Tensor]:
    if os.name != "nt":
        try:
            loaded = torch.load(path, map_location=map_location, weights_only=True, mmap=True)
        except (TypeError, RuntimeError):
            loaded = torch.load(path, map_location=map_location, weights_only=True)
    else:
        loaded = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], dict):
        return loaded["model"]
    return loaded


def _load_state_dict(directory: Path, *, map_location="cpu") -> dict[str, Tensor]:
    sf_path = directory / "model.safetensors"
    if sf_path.is_file():
        return load_safetensors_file(sf_path, device=map_location)
    sf_index = directory / "model.safetensors.index.json"
    if sf_index.is_file():
        weight_map = json.loads(sf_index.read_text(encoding="utf-8")).get("weight_map", {})
        merged: dict[str, Tensor] = {}
        for shard_name in dict.fromkeys(weight_map.values()):
            shard_path = directory / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard {shard_path!r} referenced by {sf_index!r}")
            merged.update(load_safetensors_file(shard_path, device=map_location))
        return merged
    pt_index = directory / "pytorch_model.bin.index.json"
    if pt_index.is_file():
        weight_map = json.loads(pt_index.read_text(encoding="utf-8")).get("weight_map", {})
        merged = {}
        for shard_name in dict.fromkeys(weight_map.values()):
            shard_path = directory / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint shard {shard_path!r} referenced by {pt_index!r}")
            merged.update(_load_torch_weights(shard_path, map_location=map_location))
        return merged
    for name in _WEIGHT_FILES[1:]:
        candidate = directory / name
        if candidate.is_file():
            return _load_torch_weights(candidate, map_location=map_location)
    raise FileNotFoundError(f"No weights file ({', '.join(_WEIGHT_FILES)}) found in {directory!r}")
