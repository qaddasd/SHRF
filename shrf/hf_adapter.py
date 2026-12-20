"""Optional Hugging Face ``transformers`` PreTrainedModel / GenerationMixin adapter for SHRF.

When ``transformers`` is installed, this module exposes:
- :class:`SHRFHFConfig` (subclass of ``transformers.PreTrainedConfig``)
- :class:`SHRFHFForCausalLM` (subclass of ``transformers.PreTrainedModel`` and ``GenerationMixin``)
- :func:`register_hf_auto_classes` (registers ``"shrf"`` with ``AutoConfig`` and ``AutoModelForCausalLM``)

This enables seamless interoperability with HF ``Trainer``, ``PEFT``/LoRA,
``lm-eval-harness``, and ``AutoModelForCausalLM.from_pretrained``.

When ``transformers`` is not installed, importing this module succeeds with zero
external dependencies, ``HAS_TRANSFORMERS`` is ``False``, and instantiating the
adapter classes raises an informative :class:`ImportError` pointing users either
to ``pip install transformers`` or to the zero-dependency ``shrf.SHRFForCausalLM``.
"""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cache import RecurrentCache
from .decoder import chunked_cross_entropy
from .hf import (
    SHRFForCausalLM,
    SHRFUniversalConfig,
    _load_state_dict,
    _normalize_decoder_state_dict,
)

_MISSING_TRANSFORMERS_MSG = (
    "SHRFHFConfig and SHRFHFForCausalLM require Hugging Face 'transformers' "
    "(install with `pip install transformers`). For zero-dependency usage, use "
    "`shrf.SHRFUniversalConfig` and `shrf.SHRFForCausalLM`."
)

try:
    import transformers as _transformers
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        PreTrainedConfig,
        PreTrainedModel,
    )
    from transformers.modeling_outputs import CausalLMOutputWithPast

    try:
        from transformers.generation import GenerationMixin
    except ImportError:
        from transformers import GenerationMixin  # type: ignore[attr-defined]

    HAS_TRANSFORMERS = True
except ImportError:
    _transformers = None
    AutoConfig = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    PreTrainedConfig = None  # type: ignore[assignment]
    PreTrainedModel = None  # type: ignore[assignment]
    GenerationMixin = None  # type: ignore[assignment]
    CausalLMOutputWithPast = None  # type: ignore[assignment]
    HAS_TRANSFORMERS = False


_UNIVERSAL_FIELD_NAMES = tuple(f.name for f in fields(SHRFUniversalConfig))


def require_transformers() -> None:
    """Raise an informative ImportError when Hugging Face ``transformers`` is absent."""
    if not HAS_TRANSFORMERS:
        raise ImportError(_MISSING_TRANSFORMERS_MSG)


def _normalize_past_key_values(past_key_values: Any) -> Any:
    """Treat empty non-RecurrentCache objects (e.g. transformers >= 4.43 DynamicCache on step 0) as None."""
    if past_key_values is None or isinstance(past_key_values, RecurrentCache):
        return past_key_values
    get_seq_length = getattr(past_key_values, "get_seq_length", None)
    if callable(get_seq_length):
        if get_seq_length() == 0:
            return None
        raise TypeError(
            "SHRFHFForCausalLM expects a shrf.RecurrentCache or None for non-empty past_key_values, "
            f"got {type(past_key_values).__name__}"
        )
    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) == 0:
        return None
    return past_key_values


if HAS_TRANSFORMERS:

    class SHRFHFConfig(PreTrainedConfig):
        """Hugging Face ``PreTrainedConfig`` wrapping :class:`shrf.SHRFUniversalConfig`."""

        model_type = "shrf"
        keys_to_ignore_at_inference = ["past_key_values"]

        def __init__(
            self,
            vocab_size: int = 4096,
            hidden_size: int = 512,
            num_hidden_layers: int = 8,
            intermediate_size: int = 1408,
            max_position_embeddings: int = 4096,
            layer_types: list[str] | str = "omega",
            tie_word_embeddings: bool = True,
            rms_norm_eps: float = 1e-6,
            num_attention_heads: int = 8,
            num_key_value_heads: int | None = None,
            head_dim: int | None = None,
            sliding_window: int | None = 256,
            rope_theta: float = 10000.0,
            partial_rotary_factor: float = 1.0,
            rope_layout: str = "interleaved",
            sliding_rope_theta: float | None = None,
            sliding_partial_rotary_factor: float | None = None,
            qk_norm: bool = False,
            head_gate: bool = False,
            attention_bias: bool = False,
            sandwich_norm: bool = False,
            local_lags: int = 3,
            local_rank: int = 32,
            conv_include_current: bool = False,
            episodic_capacity: int | None = None,
            episodic_revisions: int | None = None,
            episodic_retrieval: bool = False,
            episodic_top_k: int = 2,
            episodic_dim: int | None = None,
            episodic_write_threshold: float = 0.5,
            num_experts: int = 1,
            num_experts_per_tok: int = 2,
            moe_aux_weight: float = 0.01,
            ponder_steps: int = 1,
            ponder_threshold: float = 0.99,
            ponder_aux_weight: float = 0.0,
            modality_cfg: dict[str, Any] | None = None,
            chunk_size: int | None = None,
            delta_config: dict[str, Any] | None = None,
            shrf_config: dict[str, Any] | None = None,
            bos_token_id: int | None = 256,
            eos_token_id: int | None = 257,
            pad_token_id: int | None = 258,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> None:
            self.vocab_size = int(vocab_size)
            self.hidden_size = int(hidden_size)
            self.num_hidden_layers = int(num_hidden_layers)
            self.intermediate_size = int(intermediate_size)
            self.max_position_embeddings = int(max_position_embeddings)
            self.layer_types = list(layer_types) if isinstance(layer_types, (list, tuple)) else layer_types
            self.rms_norm_eps = float(rms_norm_eps)
            self.num_attention_heads = int(num_attention_heads)
            self.num_key_value_heads = num_key_value_heads
            self.head_dim = head_dim
            self.sliding_window = sliding_window
            self.rope_theta = float(rope_theta)
            self.partial_rotary_factor = float(partial_rotary_factor)
            self.rope_layout = rope_layout
            self.sliding_rope_theta = sliding_rope_theta
            self.sliding_partial_rotary_factor = sliding_partial_rotary_factor
            self.qk_norm = bool(qk_norm)
            self.head_gate = bool(head_gate)
            self.attention_bias = bool(attention_bias)
            self.sandwich_norm = bool(sandwich_norm)
            self.local_lags = int(local_lags)
            self.local_rank = int(local_rank)
            self.conv_include_current = bool(conv_include_current)
            self.episodic_capacity = episodic_capacity
            self.episodic_revisions = episodic_revisions
            self.episodic_retrieval = bool(episodic_retrieval)
            self.episodic_top_k = int(episodic_top_k)
            self.episodic_dim = episodic_dim
            self.episodic_write_threshold = float(episodic_write_threshold)
            self.num_experts = int(num_experts)
            self.num_experts_per_tok = int(num_experts_per_tok)
            self.moe_aux_weight = float(moe_aux_weight)
            self.ponder_steps = int(ponder_steps)
            self.ponder_threshold = float(ponder_threshold)
            self.ponder_aux_weight = float(ponder_aux_weight)
            self.modality_cfg = None if modality_cfg is None else dict(modality_cfg)
            self.chunk_size = chunk_size
            self.delta_config = {} if delta_config is None else dict(delta_config)
            self.shrf_config = {} if shrf_config is None else dict(shrf_config)
            self.use_cache = bool(use_cache)
            kwargs.setdefault("architectures", ["SHRFHFForCausalLM"])
            super().__init__(
                tie_word_embeddings=tie_word_embeddings,
                bos_token_id=bos_token_id,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                **kwargs,
            )

        def to_universal_config(self) -> SHRFUniversalConfig:
            """Convert this HF config into a native :class:`shrf.SHRFUniversalConfig`."""
            data: dict[str, Any] = {}
            for name in _UNIVERSAL_FIELD_NAMES:
                if hasattr(self, name):
                    val = getattr(self, name)
                    if name in ("delta_config", "shrf_config") and val is None:
                        val = {}
                    data[name] = val
            return SHRFUniversalConfig.from_dict(data)

        @classmethod
        def from_universal_config(cls, cfg: SHRFUniversalConfig) -> SHRFHFConfig:
            """Construct an HF config from a native :class:`shrf.SHRFUniversalConfig`."""
            raw = cfg.to_dict()
            raw.pop("model_type", None)
            raw["architectures"] = ["SHRFHFForCausalLM"]
            return cls(**raw)


    _MODEL_BASES: tuple[type, ...] = (
        (PreTrainedModel,)
        if issubclass(PreTrainedModel, GenerationMixin)
        else (PreTrainedModel, GenerationMixin)
    )


    class SHRFHFForCausalLM(*_MODEL_BASES):  # type: ignore[misc]
        """Hugging Face ``PreTrainedModel`` + ``GenerationMixin`` CausalLM adapter for SHRF."""

        config_class = SHRFHFConfig
        base_model_prefix = "model"
        supports_gradient_checkpointing = True
        _no_split_modules = ["LlamaSHRFBlock"]

        def __init__(self, config: SHRFHFConfig) -> None:
            super().__init__(config)
            self.model = config.to_universal_config().build_decoder()
            self._gradient_checkpointing = False
            self.last_aux: Tensor | float = 0.0
            if hasattr(self, "post_init"):
                self.post_init()

        def _init_weights(self, module: nn.Module) -> None:
            # SHRFDecoder performs calibrated per-layer seeded/residual initialization.
            del module

        def _set_gradient_checkpointing(
            self,
            enable: bool = True,
            gradient_checkpointing_func: Any = None,
        ) -> None:
            del gradient_checkpointing_func
            self._gradient_checkpointing = bool(enable)
            self.gradient_checkpointing = bool(enable)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.model.embed

        def set_input_embeddings(self, value: nn.Embedding) -> None:
            self.model.embed = value

        def get_output_embeddings(self) -> nn.Module | None:
            return self.model.embed if self.model.lm_head is None else self.model.lm_head

        def set_output_embeddings(self, new_embeddings: nn.Module | None) -> None:
            if new_embeddings is self.model.embed:
                self.model.lm_head = None
                self.model.tie_word_embeddings = True
            else:
                self.model.lm_head = new_embeddings
                self.model.tie_word_embeddings = new_embeddings is None

        def resize_token_embeddings(
            self,
            new_num_tokens: int | None = None,
            pad_to_multiple_of: int | None = None,
            **kwargs: Any,
        ) -> nn.Embedding:
            del kwargs
            if new_num_tokens is None:
                return self.get_input_embeddings()
            target = int(new_num_tokens)
            if pad_to_multiple_of is not None and pad_to_multiple_of > 0:
                target = ((target + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
            self.model.resize_token_embeddings(target)
            self.config.vocab_size = target
            return self.model.embed

        def prepare_inputs_for_generation(
            self,
            input_ids: Tensor,
            past_key_values: RecurrentCache | None = None,
            attention_mask: Tensor | None = None,
            inputs_embeds: Tensor | None = None,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> dict[str, Any]:
            del kwargs
            past_key_values = _normalize_past_key_values(past_key_values)
            if past_key_values is not None:
                input_ids = input_ids[:, -1:]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, -1:]
                inputs_embeds = None
            model_inputs: dict[str, Any] = {
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
            if inputs_embeds is not None and past_key_values is None:
                model_inputs["inputs_embeds"] = inputs_embeds
            else:
                model_inputs["input_ids"] = input_ids
            return model_inputs

        @staticmethod
        def _reorder_cache(past_key_values: RecurrentCache, beam_idx: Tensor) -> RecurrentCache:
            return past_key_values.clone().reorder(beam_idx)

        def forward(
            self,
            input_ids: Tensor | None = None,
            attention_mask: Tensor | None = None,
            position_ids: Tensor | None = None,
            past_key_values: RecurrentCache | None = None,
            inputs_embeds: Tensor | None = None,
            labels: Tensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            cache_position: Tensor | None = None,
            logits_to_keep: int | Tensor = 0,
            reset_mask: Tensor | None = None,
            write_weight: Tensor | None = None,
            checkpoint_blocks: bool = False,
            **kwargs: Any,
        ) -> Any:
            del position_ids, output_attentions, cache_position, kwargs
            use_cache = bool(getattr(self.config, "use_cache", True)) if use_cache is None else bool(use_cache)
            return_dict = (
                bool(getattr(self.config, "use_return_dict", True))
                if return_dict is None
                else bool(return_dict)
            )
            past_key_values = _normalize_past_key_values(past_key_values)
            if not use_cache and isinstance(past_key_values, RecurrentCache):
                model_past = past_key_values.clone()
            else:
                model_past = past_key_values
            valid_mask = None if attention_mask is None else attention_mask.bool()
            keep = int(logits_to_keep) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else None
            if labels is not None and keep is not None and valid_mask is not None and not bool(valid_mask.all()):
                raise ValueError("Use logits_to_keep=None/0 when computing loss with padded attention_mask")
            use_ckpt = bool(
                checkpoint_blocks
                or (self._gradient_checkpointing and self.training and model_past is None)
            )
            if (
                model_past is None
                and use_cache
                and not use_ckpt
                and (self.model.episodic_bridge is not None or self.model.episodic_capacity is not None)
            ):
                batch_sz = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
                model_past = self.model.new_cache(batch_sz)

            collected_hidden: list[Tensor] | None = [] if output_hidden_states else None
            if labels is not None and keep is None:
                hidden, next_states, aux = self.model(
                    input_ids,
                    model_past,
                    write_weight=write_weight,
                    valid_mask=valid_mask,
                    reset_mask=reset_mask,
                    checkpoint_blocks=use_ckpt,
                    return_hidden=True,
                    inputs_embeds=inputs_embeds,
                    _hidden_states=collected_hidden,
                )
                hidden_states = tuple(collected_hidden) if collected_hidden is not None else None
                self.last_aux = aux.detach()
                if hidden.shape[1] < 2:
                    raise ValueError("Computing loss requires at least 2 sequence positions")
                normed = self.model.final(hidden)
                out_w = self.model._output_weight()
                shift_labels = labels[:, 1:]
                if valid_mask is not None and valid_mask.shape[1] >= hidden.shape[1]:
                    vm = valid_mask[:, -hidden.shape[1] :]
                    shift_labels = shift_labels.masked_fill(~(vm[:, :-1] & vm[:, 1:]), -100)
                if reset_mask is not None and reset_mask.shape[1] >= hidden.shape[1]:
                    rm = reset_mask.to(device=shift_labels.device, dtype=torch.bool)[:, -hidden.shape[1] :]
                    shift_labels = shift_labels.masked_fill(rm[:, 1:], -100)
                loss = chunked_cross_entropy(normed[:, :-1], out_w, shift_labels, chunk_tokens=512)
                if self.training:
                    loss = loss + aux.float()
                    logits = None
                else:
                    logits = F.linear(normed, out_w)
            else:
                logits, next_states, aux = self.model(
                    input_ids,
                    model_past,
                    write_weight=write_weight,
                    valid_mask=valid_mask,
                    reset_mask=reset_mask,
                    checkpoint_blocks=use_ckpt,
                    logits_to_keep=keep,
                    inputs_embeds=inputs_embeds,
                    _hidden_states=collected_hidden,
                )
                hidden_states = tuple(collected_hidden) if collected_hidden is not None else None
                self.last_aux = aux.detach()
                loss = None
                if labels is not None:
                    if logits.shape[1] < 2:
                        raise ValueError("Computing loss requires at least 2 logit positions")
                    shift_logits = logits[:, :-1]
                    k_shift = logits.shape[1] - 1
                    shift_labels = labels[:, -k_shift:]
                    if valid_mask is not None and valid_mask.shape[1] >= logits.shape[1]:
                        vm = valid_mask[:, -logits.shape[1] :]
                        shift_labels = shift_labels.masked_fill(~(vm[:, :-1] & vm[:, 1:]), -100)
                    if reset_mask is not None and reset_mask.shape[1] >= logits.shape[1]:
                        rm = reset_mask.to(device=shift_labels.device, dtype=torch.bool)[:, -logits.shape[1] :]
                        shift_labels = shift_labels.masked_fill(rm[:, 1:], -100)
                    flat_l = shift_logits.reshape(-1, shift_logits.shape[-1]).float()
                    flat_t = shift_labels.reshape(-1)
                    valid_t = flat_t != -100
                    safe_t = flat_t.masked_fill(~valid_t, 0)
                    per_tok = F.cross_entropy(flat_l, safe_t, reduction="none") * valid_t.float()
                    loss = per_tok.sum() / valid_t.float().sum().clamp_min(1.0)
                    if self.training:
                        loss = loss + aux.float()

            if not use_cache:
                cache = None
            elif isinstance(model_past, RecurrentCache):
                cache = model_past
            elif next_states is not None:
                cache = RecurrentCache(next_states)
            else:
                cache = None
            if not return_dict:
                outputs = (logits, cache) if hidden_states is None else (logits, cache, hidden_states)
                return ((loss,) + outputs) if loss is not None else outputs
            return CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=cache,
                hidden_states=hidden_states,
            )

        @classmethod
        def from_pretrained(
            cls,
            pretrained_model_name_or_path: str | Path,
            *model_args: Any,
            **kwargs: Any,
        ) -> SHRFHFForCausalLM:
            """Load either flat ``SHRFForCausalLM`` or prefixed ``SHRFHFForCausalLM`` checkpoints."""
            cand = Path(pretrained_model_name_or_path)
            if cand.is_dir() and (cand / "config.json").is_file() and not model_args and "device_map" not in kwargs:
                try:
                    raw_state = _load_state_dict(cand, map_location="cpu")
                except FileNotFoundError:
                    raw_state = None
                if raw_state is not None:
                    norm_state = _normalize_decoder_state_dict(raw_state)
                    ucfg = SHRFUniversalConfig.from_pretrained(cand)
                    hf_cfg = SHRFHFConfig.from_universal_config(ucfg)
                    torch_dtype = kwargs.get("torch_dtype", kwargs.get("dtype"))
                    inst = cls(hf_cfg)
                    if torch_dtype is not None and isinstance(torch_dtype, torch.dtype):
                        inst = inst.to(dtype=torch_dtype)
                        norm_state = {
                            k: (v.to(dtype=torch_dtype) if isinstance(v, Tensor) and v.is_floating_point() else v)
                            for k, v in norm_state.items()
                        }
                    inst.model.load_state_dict(norm_state, strict=True)
                    return inst
            return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

        @classmethod
        def from_shrf(cls, model: SHRFForCausalLM) -> SHRFHFForCausalLM:
            """Wrap an existing zero-dependency :class:`shrf.SHRFForCausalLM` as a HF PreTrainedModel."""
            hf_cfg = SHRFHFConfig.from_universal_config(model.config)
            ref_param = next(model.model.parameters())
            wrapped = cls(hf_cfg).to(device=ref_param.device, dtype=ref_param.dtype)
            wrapped.model.load_state_dict(model.model.state_dict(), strict=True)
            return wrapped

        def to_shrf(self) -> SHRFForCausalLM:
            """Convert back into a zero-dependency :class:`shrf.SHRFForCausalLM`."""
            ref_param = next(self.model.parameters())
            native = SHRFForCausalLM(self.config.to_universal_config()).to(
                device=ref_param.device, dtype=ref_param.dtype
            )
            native.model.load_state_dict(self.model.state_dict(), strict=True)
            return native


    def register_hf_auto_classes() -> None:
        """Register ``SHRFHFConfig`` and ``SHRFHFForCausalLM`` with ``AutoConfig`` / ``AutoModelForCausalLM``."""
        try:
            AutoConfig.register(SHRFHFConfig.model_type, SHRFHFConfig, exist_ok=True)
        except TypeError:
            try:
                AutoConfig.register(SHRFHFConfig.model_type, SHRFHFConfig)
            except ValueError:
                pass
        try:
            AutoModelForCausalLM.register(SHRFHFConfig, SHRFHFForCausalLM, exist_ok=True)
        except TypeError:
            try:
                AutoModelForCausalLM.register(SHRFHFConfig, SHRFHFForCausalLM)
            except ValueError:
                pass

else:

    class SHRFHFConfig:  # type: ignore[no-redef]
        """Fallback stub when Hugging Face ``transformers`` is not installed."""

        model_type = "shrf"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            require_transformers()

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            require_transformers()

        @classmethod
        def from_universal_config(cls, cfg: SHRFUniversalConfig) -> Any:
            del cfg
            require_transformers()


    class SHRFHFForCausalLM:  # type: ignore[no-redef]
        """Fallback stub when Hugging Face ``transformers`` is not installed."""

        config_class = SHRFHFConfig
        base_model_prefix = "model"

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            require_transformers()

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            require_transformers()

        @classmethod
        def from_shrf(cls, model: SHRFForCausalLM) -> Any:
            del model
            require_transformers()


    def register_hf_auto_classes() -> None:
        """Raise an informative ImportError when Hugging Face ``transformers`` is not installed."""
        require_transformers()


__all__ = [
    "HAS_TRANSFORMERS",
    "SHRFHFConfig",
    "SHRFHFForCausalLM",
    "register_hf_auto_classes",
    "require_transformers",
]
