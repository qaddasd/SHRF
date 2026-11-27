"""A causal language model with modular SHRF, SHRF-Omega, Attention, and Local blocks."""

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import _snapshot
from ._stream import normalize_mask, stream_transaction, tensor_stamp
from .attention import AttentionConfig, LocalConfig
from .cache import RecurrentCache, _memory_state
from .config import SHRFConfig
from .delta import SHRFDeltaConfig
from .episodic import EpisodicTier
from .integration import LlamaSHRFBlock, RMSNorm
from .layer import SHRFLayer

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
        if key == "hybrid_swa":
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
                          ignore_index: int = -100, chunk_tokens: int = 512) -> Tensor:
    """Memory-bounded exact cross-entropy over large vocabularies without [N, V] full materialization."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    if flat_h.shape[0] != flat_t.shape[0]:
        raise ValueError("Hidden states and targets must have matching batch*time length")
    valid = flat_t != ignore_index
    if not bool(valid.any()):
        return (flat_h * 0.0).sum() + (weight * 0.0).sum()
    active_h = flat_h[valid]
    active_t = flat_t[valid]
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, active_h.shape[0], chunk_tokens):
        h_chunk = active_h[start:start + chunk_tokens]
        t_chunk = active_t[start:start + chunk_tokens]
        logits = F.linear(h_chunk, weight).float()
        total_loss = total_loss + F.cross_entropy(logits, t_chunk, reduction="sum")
    return total_loss / active_t.numel()


class SHRFDecoder(nn.Module):
    def __init__(self, vocab_size=4096, width=1024, layers=14, mlp_hidden=2176, context=256,
                 vision=False, *, cfg: SHRFConfig | SHRFDeltaConfig | None = None,
                 memory_mode: str = "shrf", local_lags: int = 3,
                 local_rank: int = 32, memory_gate_bias: float | None = _UNSET,
                 episodic_capacity: int | None = None, episodic_revisions: int | None = None,
                 layer_types: Sequence[str] | str | None = None,
                 tie_word_embeddings: bool = True,
                 attention_cfg: AttentionConfig | dict | None = None,
                 sliding_attention_cfg: AttentionConfig | dict | None = None,
                 local_cfg: LocalConfig | dict | None = None,
                 rms_norm_eps: float = 1e-6,
                 sandwich_norm: bool = False):
        super().__init__()
        if min(vocab_size, width, layers, mlp_hidden, context) < 1:
            raise ValueError("Decoder dimensions must be positive")
        if memory_mode not in ("shrf", "omega"):
            raise ValueError("memory_mode must be 'shrf' or 'omega'")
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
        self._cache_owner = uuid4().hex
        self.embed = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embed.weight, std=width**-0.5)
        self.lm_head = None if self.tie_word_embeddings else nn.Linear(width, vocab_size, bias=False)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, std=width**-0.5)

        if isinstance(attention_cfg, dict):
            base_attn = AttentionConfig(d_model=width, norm_eps=rms_norm_eps, **attention_cfg)
        elif isinstance(attention_cfg, AttentionConfig):
            base_attn = replace(attention_cfg, d_model=width)
        else:
            n_heads = max(1, width // 64) if width >= 64 else max(1, min(4, width // max(1, width // 4)))
            while n_heads > 1 and width % n_heads != 0:
                n_heads -= 1
            base_attn = AttentionConfig(d_model=width, num_heads=n_heads, norm_eps=rms_norm_eps)

        if isinstance(sliding_attention_cfg, dict):
            swa_attn = AttentionConfig(d_model=width, norm_eps=rms_norm_eps, **sliding_attention_cfg)
        elif isinstance(sliding_attention_cfg, AttentionConfig):
            swa_attn = replace(sliding_attention_cfg, d_model=width)
        else:
            swa_attn = base_attn

        if isinstance(local_cfg, dict):
            base_local = LocalConfig(d_model=width, **local_cfg)
        elif isinstance(local_cfg, LocalConfig):
            base_local = replace(local_cfg, d_model=width)
        else:
            base_local = LocalConfig(d_model=width, lags=max(1, local_lags), rank=local_rank, gated=False)

        self.blocks = nn.ModuleList()
        for index, block_kind in enumerate(self.layer_types):
            block_local_lags = local_lags
            block_gate = memory_gate_bias
            if block_kind == "omega":
                if isinstance(cfg, SHRFDeltaConfig):
                    memory = replace(cfg)
                else:
                    r_k = 12 if width >= 32 else max(4, width)
                    d_v = 16 if width >= 32 else max(4, width)
                    memory = SHRFDeltaConfig(d_model=width, r_key=r_k, d_value=d_v, chunk_size=context, seed=index)
            elif block_kind == "shrf":
                if isinstance(cfg, SHRFConfig):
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
            block = LlamaSHRFBlock(width, memory, mlp_hidden, local_lags=block_local_lags,
                                   local_rank=local_rank, memory_gate_bias=block_gate,
                                   norm_eps=rms_norm_eps, sandwich_norm=sandwich_norm)
            nn.init.normal_(block.mlp.w2.weight, std=0.02 / math.sqrt(2 * layers))
            self.blocks.append(block)
        self.final = RMSNorm(width, eps=rms_norm_eps)
        self.vision = None
        if vision:
            self.vision = nn.Sequential(nn.Conv2d(3, 64, 8, stride=8), nn.GELU(),
                                        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
                                        nn.Conv2d(128, width, 1))
            self.image_positions = nn.Parameter(torch.empty(64, width))
            nn.init.normal_(self.image_positions, std=width**-0.5)

    @staticmethod
    def _train_block(block, hidden, write_weight, valid_mask):
        hidden, _ = block(hidden, write_weight=write_weight, valid_mask=valid_mask)
        return hidden, block.mem.last_aux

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
        self._bind_cache(states)
        episodic = (EpisodicTier(self.episodic_capacity, revisions_per_key=self.episodic_revisions)
                    if self.episodic_capacity is not None else None)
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
    def prefill(self, ids, states=None, *, valid_mask=None, write_weight=None, pixels=None, chunk_size=None):
        """Stream a prompt in bounded chunks and return each row's last valid logits."""
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Expected a nonempty prompt with shape [batch, time]")
        if chunk_size is None:
            chunk_size = self.context
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        mask = normalize_mask(valid_mask, ids.shape, ids.device)
        if write_weight is not None and write_weight.shape != ids.shape:
            raise ValueError("Expected write_weight with the same shape as ids")
        caller_cache = states if isinstance(states, RecurrentCache) else None
        if caller_cache is not None:
            states = list(states)
        with stream_transaction() if states is not None else nullcontext():
            logits = None
            for start in range(0, ids.shape[1], chunk_size):
                end = start + chunk_size
                valid = None if mask is None else mask[:, start:end]
                weight = None if write_weight is None else write_weight[:, start:end]
                current, states, _ = self(ids[:, start:end], states, valid_mask=valid,
                                          write_weight=weight, pixels=pixels if start == 0 else None,
                                          return_last_logits=True)
                if logits is None or valid is None:
                    logits = current
                else:
                    logits = torch.where(valid.any(1)[:, None, None], current, logits)
        if caller_cache is not None:
            caller_cache.states[:] = states
            return logits, caller_cache
        episodic = (EpisodicTier(self.episodic_capacity, revisions_per_key=self.episodic_revisions)
                    if self.episodic_capacity is not None else None)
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

    def forward(self, ids, states=None, *, write_weight=None, valid_mask=None,
                checkpoint_blocks=False, pixels=None, logits_to_keep=None,
                return_last_logits=False, return_hidden=False):
        if ids.ndim != 2:
            raise ValueError("Expected ids with shape [batch, time]")
        if checkpoint_blocks and states is not None:
            raise ValueError("Checkpointed training requires fresh state for each sequence")
        if states is not None and len(states) != len(self.blocks):
            raise ValueError("Expected one recurrent state per decoder block")
        if states is not None:
            self._check_cache_binding(states)
        if return_last_logits:
            if logits_to_keep is not None:
                raise ValueError("return_last_logits and logits_to_keep are mutually exclusive")
            logits_to_keep = 1
        if logits_to_keep is not None and (not isinstance(logits_to_keep, int) or logits_to_keep < 0):
            raise ValueError("logits_to_keep must be a non-negative integer")
        if write_weight is not None and write_weight.shape != ids.shape:
            raise ValueError("Expected write_weight with the same [batch, time] shape as ids")
        text_mask = valid_mask = normalize_mask(valid_mask, ids.shape, ids.device)
        hidden = self.embed(ids)
        prefix_length = 0
        if pixels is not None:
            if self.vision is None or states is not None or pixels.shape != (ids.shape[0], 3, 128, 128):
                raise ValueError("Expected a fresh vision prefill with pixels [batch, 3, 128, 128]")
            prefix = self.vision(pixels).flatten(2).transpose(1, 2)
            prefix = prefix + self.image_positions.to(prefix.dtype)
            prefix_length = prefix.shape[1]
            hidden = torch.cat((prefix.to(hidden.dtype), hidden), dim=1)
            if write_weight is not None:
                write_weight = F.pad(write_weight, (prefix_length, 0), value=1.)
            if valid_mask is not None:
                valid_mask = F.pad(valid_mask, (prefix_length, 0), value=True)
        aux = hidden.new_zeros(())
        next_states = None if checkpoint_blocks else []
        with stream_transaction():
            for index, block in enumerate(self.blocks):
                if checkpoint_blocks:
                    hidden, balance = checkpoint(self._train_block, block, hidden, write_weight,
                                                 valid_mask, use_reentrant=False)
                else:
                    hidden, state = block(hidden, None if states is None else states[index],
                                          write_weight=write_weight, valid_mask=valid_mask)
                    balance = block.mem.last_aux
                    next_states.append(state)
                aux = aux + balance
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
                if not bool(torch.isfinite(text_hidden).all()):
                    raise ValueError("SHRF decoder produced non-finite hidden states")
                logits = text_hidden
            else:
                logits = F.linear(self.final(text_hidden), self._output_weight())
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("SHRF decoder produced non-finite logits")
        if isinstance(states, RecurrentCache):
            states.states[:] = next_states
        if next_states is not None:
            self._bind_cache(next_states)
        return logits, next_states, aux / len(self.blocks)
