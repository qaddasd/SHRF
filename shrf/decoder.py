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
from ._stream import (
    fast_mode,
    is_fast_mode,
    normalize_mask,
    stream_transaction,
    tensor_stamp,
)
from .attention import AttentionConfig, LocalConfig
from .cache import RecurrentCache, _memory_state
from .config import SHRFConfig
from .delta import SHRFDeltaConfig
from .episodic import EpisodicTier
from .integration import LlamaSHRFBlock, RMSNorm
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
        if key == "omega_v2":
            return ("omega",) * layers
        if key in ("hybrid", "hybrid_4_1"):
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


def chunked_cross_entropy(hidden: Tensor, weight: Tensor, targets: Tensor, *,
                          ignore_index: int = -100, chunk_tokens: int = 512,
                          token_weights: Tensor | None = None,
                          reduction: str = "mean") -> Tensor:
    """Memory-bounded exact cross-entropy over large vocabularies without [N, V] full materialization."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    if flat_h.shape[0] != flat_t.shape[0]:
        raise ValueError("Hidden states and targets must have matching batch*time length")
    valid = flat_t != ignore_index
    flat_w = None if token_weights is None else token_weights.reshape(-1).float()
    total_loss = (flat_h * 0.0).sum() + (weight * 0.0).sum()
    n_tok = flat_h.shape[0]
    if is_fast_mode() and reduction == "mean" and n_tok > 0:
        for start in range(0, n_tok, chunk_tokens):
            h_chunk = flat_h[start:start + chunk_tokens]
            t_chunk = flat_t[start:start + chunk_tokens]
            logits = F.linear(h_chunk, weight).float()
            if flat_w is None:
                total_loss = total_loss + F.cross_entropy(logits, t_chunk, ignore_index=ignore_index, reduction="sum")
            else:
                v_chunk = valid[start:start + chunk_tokens].float()
                safe_t = t_chunk.masked_fill(~valid[start:start + chunk_tokens], 0)
                ce = F.cross_entropy(logits, safe_t, reduction="none") * v_chunk
                total_loss = total_loss + (ce * flat_w[start:start + chunk_tokens]).sum()
        if flat_w is not None:
            w_masked = flat_w * valid.float()
            return total_loss / w_masked.sum().clamp_min(1e-8)
        v_sum = valid.float().sum()
        return (total_loss / v_sum.clamp_min(1.0)) * (v_sum > 0).float()

    if not bool(valid.any()):
        return total_loss
    active_h = flat_h[valid]
    active_t = flat_t[valid]
    active_w = None if flat_w is None else flat_w[valid]
    for start in range(0, active_h.shape[0], chunk_tokens):
        h_chunk = active_h[start:start + chunk_tokens]
        t_chunk = active_t[start:start + chunk_tokens]
        logits = F.linear(h_chunk, weight).float()
        if active_w is None:
            total_loss = total_loss + F.cross_entropy(logits, t_chunk, reduction="sum")
        else:
            ce = F.cross_entropy(logits, t_chunk, reduction="none")
            total_loss = total_loss + (ce * active_w[start:start + chunk_tokens]).sum()
    if reduction == "sum":
        return total_loss
    if active_w is not None:
        return total_loss / active_w.sum().clamp_min(1e-8)
    return total_loss / active_t.numel()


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
    """Memory-bounded exact forward KL(teacher || student) over 128k+ vocabularies."""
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
        return (flat_s * 0.0).sum() + (student_weight * 0.0).sum()
    if flat_m is not None and not is_fast_mode():
        if not bool(flat_m.any()):
            return (flat_s * 0.0).sum() + (student_weight * 0.0).sum()
        flat_s = flat_s[flat_m]
        flat_t = flat_t[flat_m]
        flat_m = None
    total_kl = (flat_s * 0.0).sum() + (student_weight * 0.0).sum()
    inv_temp = 1.0 / temperature
    for start in range(0, flat_s.shape[0], chunk_tokens):
        s_chunk = flat_s[start:start + chunk_tokens]
        t_chunk = flat_t[start:start + chunk_tokens]
        s_logp = F.log_softmax(F.linear(s_chunk, student_weight).float() * inv_temp, dim=-1)
        with torch.no_grad():
            t_logp = F.log_softmax(F.linear(t_chunk, teacher_weight).float() * inv_temp, dim=-1)
        if flat_m is None:
            total_kl = total_kl + F.kl_div(s_logp, t_logp, reduction="sum", log_target=True)
        else:
            m_chunk = flat_m[start:start + chunk_tokens].float().unsqueeze(-1)
            kl_tok = F.kl_div(s_logp, t_logp, reduction="none", log_target=True) * m_chunk
            total_kl = total_kl + kl_tok.sum()
    if flat_m is None:
        return (total_kl / flat_s.shape[0]) * (temperature * temperature)
    m_sum = flat_m.float().sum()
    return (total_kl / m_sum.clamp_min(1.0)) * (m_sum > 0).float() * (temperature * temperature)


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
        nn.init.zeros_(self.ep_out.weight)

    def _export_batched_banks(
        self,
        batch: int,
        episodic: EpisodicTier | None,
        row_episodic: Sequence[EpisodicTier] | None,
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        global_k = global_v = None
        if episodic is not None and len(episodic) > 0:
            gk, gv = episodic.export_bank(self.ep_dim, self.ep_dim, device=device, dtype=torch.float32)
            if gk.shape[0] > 0:
                global_k = F.normalize(gk, dim=-1, eps=1e-6)
                global_v = gv

        row_k = row_v = row_valid = None
        if row_episodic is not None and len(row_episodic) == batch:
            exported = [
                tier.export_bank(self.ep_dim, self.ep_dim, device=device, dtype=torch.float32)
                for tier in row_episodic
            ]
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
            return None, None, None
        if global_k is not None and row_k is None:
            n_g = global_k.shape[0]
            return (
                global_k.unsqueeze(0).expand(batch, -1, -1),
                global_v.unsqueeze(0).expand(batch, -1, -1),
                torch.ones((batch, n_g), device=device, dtype=torch.bool),
            )
        if global_k is None:
            return row_k, row_v, row_valid
        n_g = global_k.shape[0]
        return (
            torch.cat((global_k.unsqueeze(0).expand(batch, -1, -1), row_k), dim=1),
            torch.cat((global_v.unsqueeze(0).expand(batch, -1, -1), row_v), dim=1),
            torch.cat((torch.ones((batch, n_g), device=device, dtype=torch.bool), row_valid), dim=1),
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
    ) -> Tensor:
        B, C, _ = q_c.shape
        with torch.amp.autocast(device_type=q_c.device.type, enabled=False):
            q_f = q_c.float()
            k_f = k_c.float()
            v_f = v_c.float()
            w_f = w_c.float()
            causal_mask = torch.tril(torch.ones((C, C), device=q_f.device, dtype=torch.bool), diagonal=-1)
            if mask_c is not None:
                key_ok = causal_mask.unsqueeze(0) & mask_c.unsqueeze(1)
            else:
                key_ok = causal_mask.unsqueeze(0).expand(B, -1, -1)
            if not torch.is_grad_enabled():
                key_ok = key_ok & (w_f[..., 0] >= self.write_threshold).unsqueeze(1)

            scores_parts = []
            vals_parts = []
            if bank_k is not None:
                sb = torch.bmm(q_f, bank_k.float().transpose(1, 2)) / self.tau
                if bank_valid is not None:
                    sb = sb.masked_fill(~bank_valid.unsqueeze(1), -1e9)
                scores_parts.append(sb)
                vals_parts.append(bank_v.float())
            if carry_k is not None:
                sc = torch.bmm(q_f, carry_k.float().transpose(1, 2)) / self.tau
                if carry_valid is not None:
                    sc = sc.masked_fill(~carry_valid.unsqueeze(1), -1e9)
                scores_parts.append(sc)
                vals_parts.append(carry_v.float())

            scores_seq = torch.matmul(q_f, k_f.transpose(-1, -2)) / self.tau
            if torch.is_grad_enabled():
                gate_val = w_f[..., 0]
                ste_keep = ((gate_val >= self.write_threshold).float() + (gate_val - gate_val.detach())).clamp(0.0, 1.0)
                scores_seq = scores_seq - 30.0 * (1.0 - ste_keep).unsqueeze(1)
            scores_seq = scores_seq.masked_fill(~key_ok, -1e9)
            vals_seq = v_f * w_f
            scores_parts.append(scores_seq)
            vals_parts.append(vals_seq)

            all_scores = torch.cat(scores_parts, dim=-1) if len(scores_parts) > 1 else scores_parts[0]
            all_vals = torch.cat(vals_parts, dim=1) if len(vals_parts) > 1 else vals_parts[0]

            k_sel = min(self.top_k, all_scores.shape[-1])
            top_scores, top_idx = all_scores.topk(k_sel, dim=-1)
            has_any = (top_scores > -1e8).any(dim=-1, keepdim=True)
            weights = top_scores.softmax(dim=-1).masked_fill(~has_any, 0.0)
            gathered = torch.gather(
                all_vals.unsqueeze(1).expand(-1, C, -1, -1),
                2,
                top_idx.unsqueeze(-1).expand(-1, -1, -1, self.ep_dim),
            )
            return (weights.unsqueeze(-1) * gathered).sum(dim=2)

    def forward(
        self,
        hidden: Tensor,
        episodic: EpisodicTier | None = None,
        *,
        valid_mask: Tensor | None = None,
        write_back: bool = False,
        cache: RecurrentCache | None = None,
        episodic_capacity: int = 1024,
        episodic_revisions: int | None = None,
    ) -> Tensor:
        B, T, _ = hidden.shape
        if T == 0 or B == 0:
            return hidden
        q = F.normalize(self.ep_q(hidden).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.ep_k(hidden).float(), dim=-1, eps=1e-6)
        v = self.ep_v(hidden).float()
        w_gate = self.ep_wgate(hidden).float().sigmoid()  # [B, T, 1]
        r_gate = self.ep_rgate(hidden).sigmoid()           # [B, T, 1]
        if valid_mask is not None:
            w_gate = w_gate * valid_mask.unsqueeze(-1).to(w_gate.dtype)

        row_tiers = cache.row_episodic if cache is not None else None
        bank_k, bank_v, bank_valid = self._export_batched_banks(B, episodic, row_tiers, hidden.device)

        if T <= self.block_size:
            recalled = self._attend_chunk(
                q, k, v, w_gate, valid_mask, bank_k, bank_v, bank_valid, None, None, None,
            ).to(hidden.dtype)
        else:
            recalled_chunks: list[Tensor] = []
            carry_k = carry_v = carry_valid = None
            for start in range(0, T, self.block_size):
                end = min(start + self.block_size, T)
                mask_c = None if valid_mask is None else valid_mask[:, start:end]
                rec_c = self._attend_chunk(
                    q[:, start:end], k[:, start:end], v[:, start:end], w_gate[:, start:end],
                    mask_c, bank_k, bank_v, bank_valid, carry_k, carry_v, carry_valid,
                )
                recalled_chunks.append(rec_c.to(hidden.dtype))
                if end < T:
                    if not torch.is_grad_enabled():
                        cap = episodic.capacity if episodic is not None else episodic_capacity
                        gate_scores = w_gate[:, start:end, 0]
                        eligible = gate_scores >= self.write_threshold
                        if mask_c is not None:
                            eligible = eligible & mask_c
                        max_elig = int(eligible.sum(dim=1).max().item())
                        if max_elig > 0:
                            order_e = (~eligible).to(torch.long).argsort(dim=1, stable=True)[:, :max_elig]
                            pos_exp = order_e.unsqueeze(-1).expand(-1, -1, self.ep_dim)
                            new_k = k[:, start:end].gather(1, pos_exp)
                            new_v = (v[:, start:end] * w_gate[:, start:end]).gather(1, pos_exp)
                            new_ok = eligible.gather(1, order_e)
                            if carry_k is None:
                                carry_k, carry_v, carry_valid = new_k[:, -cap:], new_v[:, -cap:], new_ok[:, -cap:]
                            else:
                                carry_k = torch.cat((carry_k, new_k), dim=1)[:, -cap:]
                                carry_v = torch.cat((carry_v, new_v), dim=1)[:, -cap:]
                                carry_valid = torch.cat((carry_valid, new_ok), dim=1)[:, -cap:]
                    else:
                        c_len = end - start
                        k_keep = min(self.carry_top_k, c_len)
                        gate_scores = w_gate[:, start:end, 0]
                        if mask_c is not None:
                            gate_scores = gate_scores.masked_fill(~mask_c, -1.0)
                        top_vals, top_pos = gate_scores.topk(k_keep, dim=-1)
                        pos_exp = top_pos.unsqueeze(-1).expand(-1, -1, self.ep_dim)
                        new_k = k[:, start:end].gather(1, pos_exp)
                        new_v = (v[:, start:end] * w_gate[:, start:end]).gather(1, pos_exp)
                        new_ok = top_vals >= self.write_threshold
                        if carry_k is None:
                            carry_k, carry_v, carry_valid = new_k, new_v, new_ok
                        else:
                            carry_k = torch.cat((carry_k, new_k), dim=1)[:, -self.max_carry:]
                            carry_v = torch.cat((carry_v, new_v), dim=1)[:, -self.max_carry:]
                            carry_valid = torch.cat((carry_valid, new_ok), dim=1)[:, -self.max_carry:]
            recalled = torch.cat(recalled_chunks, dim=1)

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
                        mask_w = w_gate[b, :, 0] >= self.write_threshold
                        if valid_mask is not None:
                            mask_w = mask_w & valid_mask[b]
                        if bool(mask_w.any()):
                            cache.row_episodic[b].write(
                                k[b, mask_w].detach(),
                                (v[b, mask_w] * w_gate[b, mask_w]).detach(),
                            )
                elif episodic is not None and B == 1:
                    mask_w = w_gate[0, :, 0] >= self.write_threshold
                    if valid_mask is not None:
                        mask_w = mask_w & valid_mask[0]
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
        self.embed = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embed.weight, std=width**-0.5)
        self.lm_head = None if self.tie_word_embeddings else nn.Linear(width, vocab_size, bias=False)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, std=width**-0.5)

        if isinstance(attention_cfg, dict):
            base_attn = AttentionConfig(d_model=width, norm_eps=rms_norm_eps, strict_checks=strict_checks, **attention_cfg)
        elif isinstance(attention_cfg, AttentionConfig):
            base_attn = replace(attention_cfg, d_model=width, strict_checks=strict_checks)
        else:
            n_heads = max(1, width // 64) if width >= 64 else max(1, min(4, width // max(1, width // 4)))
            while n_heads > 1 and width % n_heads != 0:
                n_heads -= 1
            base_attn = AttentionConfig(d_model=width, num_heads=n_heads, norm_eps=rms_norm_eps, strict_checks=strict_checks)

        if isinstance(sliding_attention_cfg, dict):
            swa_attn = AttentionConfig(d_model=width, norm_eps=rms_norm_eps, strict_checks=strict_checks, **sliding_attention_cfg)
        elif isinstance(sliding_attention_cfg, AttentionConfig):
            swa_attn = replace(sliding_attention_cfg, d_model=width, strict_checks=strict_checks)
        else:
            swa_attn = base_attn

        if isinstance(local_cfg, dict):
            base_local = LocalConfig(d_model=width, strict_checks=strict_checks, **local_cfg)
        elif isinstance(local_cfg, LocalConfig):
            base_local = replace(local_cfg, d_model=width, strict_checks=strict_checks)
        else:
            base_local = LocalConfig(d_model=width, lags=max(1, local_lags), rank=local_rank, gated=False, strict_checks=strict_checks)

        self.blocks = nn.ModuleList()
        delta_base = omega_v2_defaults(width) if is_v2_preset else {}
        delta_user = (
            {k: v for k, v in delta_cfg.items() if k not in ("d_model", "chunk_size")}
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
                    merged = {**delta_base, "seed": index, **delta_user}
                    memory = SHRFDeltaConfig(d_model=width, chunk_size=context, **merged, strict_checks=strict_checks)
                elif resolved_delta_cfg is not None:
                    memory = replace(resolved_delta_cfg, strict_checks=strict_checks)
                elif isinstance(cfg, SHRFDeltaConfig):
                    memory = replace(cfg, strict_checks=strict_checks)
                elif is_v2_preset:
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
                    memory = replace(resolved_shrf_cfg)
                elif isinstance(cfg, SHRFConfig):
                    memory = replace(cfg)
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
            )
            if num_experts == 1:
                nn.init.normal_(block.mlp.w2.weight, std=0.02 / math.sqrt(2 * layers))
            else:
                for expert in block.mlp.experts:
                    nn.init.normal_(expert.w2.weight, std=0.02 / math.sqrt(2 * layers))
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
            self.ponder_halt = nn.Linear(width, 1)
            nn.init.zeros_(self.ponder_halt.weight)
            nn.init.constant_(self.ponder_halt.bias, 1.0)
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

    @staticmethod
    def _train_block(block, hidden, write_weight, valid_mask, fast):
        with fast_mode(fast):
            hidden, _ = block(hidden, write_weight=write_weight, valid_mask=valid_mask)
            return hidden, getattr(block, "last_aux", block.mem.last_aux)

    @staticmethod
    def _expanded_mlp_keys(layers):
        for index in range(layers):
            stem = f"blocks.{index}.mlp"
            yield f"{stem}.w1.weight", f"{stem}.w3.weight", f"{stem}.w2.weight"

    def _cache_binding(self):
        tensors = (*self.parameters(), *self.buffers())
        norms = (self.final.eps, *((block.ln1.eps, block.ln2.eps) for block in self.blocks))
        versions = tuple(tensor_stamp(t) for t in tensors)
        return self._cache_owner, norms, versions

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
                weight = None if write_weight is None else write_weight[:, start:end]
                chunk_ids = None if ids is None else ids[:, start:end]
                chunk_emb = None if inputs_embeds is None else inputs_embeds[:, start:end]
                current, states, _ = self(
                    chunk_ids, caller_cache if caller_cache is not None else states,
                    valid_mask=valid, write_weight=weight,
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

    def _apply_ponder(self, hidden: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Adaptive test-time latent reasoning loop before LM readout with masked ponder cost."""
        acc = torch.zeros_like(hidden)
        remaining = torch.ones((*hidden.shape[:2], 1), device=hidden.device, dtype=hidden.dtype)
        ponder_cost = hidden.new_zeros((), dtype=torch.float32)
        if valid_mask is not None:
            v_mask = valid_mask.unsqueeze(-1).to(torch.float32)
            v_denom = v_mask.sum().clamp_min(1.0)
            has_valid = (v_mask.sum() > 0).to(torch.float32)
        else:
            v_mask = None
        cur = hidden
        for step in range(self.ponder_steps):
            halt_p = self.ponder_halt(cur).sigmoid()
            if v_mask is not None:
                ponder_cost = ponder_cost + has_valid * (remaining.float() * v_mask).sum() / v_denom
            else:
                ponder_cost = ponder_cost + remaining.float().mean()
            if step == self.ponder_steps - 1:
                weight = remaining
            else:
                weight = remaining * halt_p
            cur = cur + F.silu(self.ponder_proj(self.ponder_norm(cur)))
            acc = acc + weight * cur
            remaining = remaining * (1.0 - halt_p)
            if not torch.is_grad_enabled() and not is_fast_mode() and self.ponder_threshold < 1.0:
                rem_check = remaining.squeeze(-1)
                if valid_mask is not None:
                    done = bool(((rem_check < (1.0 - self.ponder_threshold)) | (~valid_mask)).all())
                else:
                    done = bool((rem_check < (1.0 - self.ponder_threshold)).all())
                if done:
                    if step < self.ponder_steps - 1:
                        acc = acc + remaining * cur
                    break
        if valid_mask is not None:
            acc = acc.masked_fill(~valid_mask.unsqueeze(-1), 0)
        return acc, ponder_cost

    def forward(self, ids=None, states=None, *, write_weight=None, valid_mask=None,
                checkpoint_blocks=False, pixels=None, audio=None, actions=None,
                rewards=None, dones=None, obs_embeds=None, logits_to_keep=None,
                return_last_logits=False, return_hidden=False, inputs_embeds=None):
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
        aux = hidden.new_zeros(())
        next_states = None if checkpoint_blocks else []
        cache_obj = states if isinstance(states, RecurrentCache) else None
        ep_tier = cache_obj.episodic if cache_obj is not None else None
        with (stream_transaction() if strict else nullcontext()) as transaction:
            if cache_obj is not None and transaction is not None:
                transaction.watch_cache(cache_obj)
            for index, block in enumerate(self.blocks):
                if checkpoint_blocks:
                    hidden, balance = checkpoint(self._train_block, block, hidden, write_weight,
                                                 valid_mask, is_fast_mode(), use_reentrant=False)
                else:
                    hidden, state = block(hidden, None if states is None else states[index],
                                          write_weight=write_weight, valid_mask=valid_mask)
                    balance = getattr(block, "last_aux", block.mem.last_aux)
                    next_states.append(state)
                aux = aux + balance
            if self.episodic_bridge is not None:
                hidden = self.episodic_bridge(
                    hidden, ep_tier, valid_mask=valid_mask,
                    write_back=(cache_obj is not None and not torch.is_grad_enabled()),
                    cache=cache_obj,
                    episodic_capacity=self.episodic_capacity or 1024,
                    episodic_revisions=self.episodic_revisions,
                )
            if self.ponder_halt is not None:
                hidden, ponder_cost = self._apply_ponder(hidden, valid_mask=valid_mask)
                if self.ponder_aux_weight > 0.0:
                    aux = aux + self.ponder_aux_weight * ponder_cost * len(self.blocks)
            text_hidden = hidden[:, prefix_length:]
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
        return logits, next_states, aux / len(self.blocks)
