"""Cross-architecture config translation & weight transplant from Hugging Face models."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .attention import AttentionLayer, LocalLayer
from .decoder import SHRFDecoder, resolve_layer_types
from .hf import SHRFForCausalLM, SHRFUniversalConfig


def shrf_from_hf_config(
    raw_config: Mapping[str, Any] | str | Path,
    *,
    layer_types: Sequence[str] | str = "hybrid_4_1",
    delta_config: dict[str, Any] | None = None,
    tie_word_embeddings: bool | None = None,
) -> SHRFUniversalConfig:
    """Translate a standard Llama/Qwen/Mistral/Gemma/LFM config.json into SHRFUniversalConfig."""
    if isinstance(raw_config, (str, Path)):
        import json

        cfg = json.loads(Path(raw_config).read_text(encoding="utf-8"))
    else:
        cfg = dict(raw_config)

    hidden_size = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    vocab_size = int(cfg["vocab_size"])
    intermediate = int(cfg.get("intermediate_size", cfg.get("ffn_hidden_size", int(2.7 * hidden_size))))
    num_heads = int(cfg.get("num_attention_heads", max(1, hidden_size // 64)))
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = cfg.get("head_dim")
    if head_dim is not None:
        head_dim = int(head_dim)
    max_pos = int(cfg.get("max_position_embeddings", 4096))

    rope_params = cfg.get("rope_parameters") or {}
    full_rope = rope_params.get("full_attention", {})
    swa_rope = rope_params.get("sliding_attention", {})
    rope_theta = float(full_rope.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    partial_rope = float(full_rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
    swa_rope_theta = float(swa_rope["rope_theta"]) if "rope_theta" in swa_rope else None
    swa_partial_rope = (
        float(swa_rope.get("partial_rotary_factor", 1.0)) if swa_rope else None
    )

    sliding_window = cfg.get("sliding_window")
    if sliding_window is not None:
        sliding_window = int(sliding_window)
    rms_eps = float(cfg.get("rms_norm_eps", cfg.get("norm_eps", 1e-6)))
    tied = bool(cfg.get("tie_word_embeddings", True)) if tie_word_embeddings is None else bool(tie_word_embeddings)
    model_type = str(cfg.get("model_type", "")).lower()
    is_lfm3 = model_type == "lfm3" or "Lfm3ForCausalLM" in cfg.get("architectures", [])
    conv_lags = int(cfg.get("conv_L_cache", 7 if is_lfm3 else 3))

    if layer_types == "auto" and isinstance(cfg.get("layer_types"), list):
        mapped = []
        for entry in cfg["layer_types"]:
            name = str(entry).lower()
            if "full" in name or "global" in name:
                mapped.append("gqa")
            elif "sliding" in name or "window" in name:
                mapped.append("swa")
            elif "conv" in name:
                mapped.append("gated_local" if is_lfm3 else "omega")
            else:
                mapped.append("omega")
        resolved = resolve_layer_types(mapped, layers, memory_mode="omega")
    elif layer_types == "omega_hybrid" and isinstance(cfg.get("layer_types"), list):
        mapped = []
        for entry in cfg["layer_types"]:
            name = str(entry).lower()
            if "full" in name or "global" in name:
                mapped.append("gqa")
            elif "sliding" in name or "window" in name:
                mapped.append("swa")
            else:
                mapped.append("omega")
        resolved = resolve_layer_types(mapped, layers, memory_mode="omega")
    else:
        resolved = resolve_layer_types(layer_types, layers, memory_mode="omega")

    bos = cfg.get("bos_token_id")
    eos = cfg.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0]
    pad = cfg.get("pad_token_id")

    return SHRFUniversalConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=layers,
        intermediate_size=intermediate,
        max_position_embeddings=max_pos,
        layer_types=list(resolved),
        tie_word_embeddings=tied,
        rms_norm_eps=rms_eps,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rope,
        rope_layout="half",
        sliding_rope_theta=swa_rope_theta,
        sliding_partial_rotary_factor=swa_partial_rope,
        qk_norm=bool(cfg.get("qk_norm", False) or cfg.get("use_qk_norm", False) or is_lfm3),
        head_gate=bool(cfg.get("head_gate", False) or is_lfm3),
        sandwich_norm=bool(cfg.get("use_sandwich_norm", False)),
        local_lags=conv_lags,
        conv_include_current=bool(is_lfm3 or "conv_L_cache" in cfg),
        delta_config=dict(delta_config or {}),
        bos_token_id=bos,
        eos_token_id=eos,
        pad_token_id=pad,
    )


def _strip_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    cleaned: dict[str, Tensor] = {}
    for key, val in state_dict.items():
        name = key
        for prefix in ("module.", "language_model."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        cleaned[name] = val
    return cleaned


def _copy_if_compatible(
    target_param: Tensor,
    source_tensor: Tensor | None,
    target_name: str,
    copied: list[str],
    skipped: list[str],
) -> None:
    if source_tensor is None:
        return
    if target_param.shape != source_tensor.shape:
        skipped.append(f"{target_name} (shape {tuple(source_tensor.shape)} != {tuple(target_param.shape)})")
        return
    with torch.no_grad():
        target_param.copy_(source_tensor.to(device=target_param.device, dtype=target_param.dtype))
    copied.append(target_name)


def transplant_hf_weights(
    target: SHRFDecoder | SHRFForCausalLM,
    hf_state_dict: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Transplant compatible embeddings, RMSNorms, SwiGLU FFNs, and GQA/SWA attention weights.

    Memory layers replaced with ``SHRFDeltaLayer`` / ``SHRFLayer`` retain their initialized projections
    ready for hidden-state / KL distillation or fine-tuning.
    """
    decoder = target.model if isinstance(target, SHRFForCausalLM) else target
    src = _strip_prefix(hf_state_dict)
    copied: list[str] = []
    skipped: list[str] = []

    embed_src = src.get("model.embed_tokens.weight", src.get("embed_tokens.weight", src.get("embed.weight")))
    _copy_if_compatible(decoder.embed.weight, embed_src, "embed.weight", copied, skipped)

    if decoder.lm_head is not None:
        lm_src = src.get("lm_head.weight")
        if lm_src is None and embed_src is not None:
            lm_src = embed_src
        _copy_if_compatible(decoder.lm_head.weight, lm_src, "lm_head.weight", copied, skipped)

    norm_src = src.get(
        "model.norm.weight",
        src.get("model.embedding_norm.weight", src.get("norm.weight", src.get("final.weight"))),
    )
    _copy_if_compatible(decoder.final.weight, norm_src, "final.weight", copied, skipped)

    for idx, block in enumerate(decoder.blocks):
        prefixes = (f"model.layers.{idx}", f"layers.{idx}", f"blocks.{idx}")
        prefix = next((p for p in prefixes if any(k.startswith(p + ".") for k in src)), prefixes[0])

        _copy_if_compatible(
            block.ln1.weight,
            src.get(
                f"{prefix}.input_layernorm.weight",
                src.get(f"{prefix}.operator_norm.weight", src.get(f"{prefix}.ln1.weight")),
            ),
            f"blocks.{idx}.ln1.weight", copied, skipped,
        )
        _copy_if_compatible(
            block.ln2.weight,
            src.get(
                f"{prefix}.post_attention_layernorm.weight",
                src.get(f"{prefix}.ffn_norm.weight", src.get(f"{prefix}.ln2.weight")),
            ),
            f"blocks.{idx}.ln2.weight", copied, skipped,
        )
        if getattr(block, "post_ln1", None) is not None:
            _copy_if_compatible(
                block.post_ln1.weight,
                src.get(f"{prefix}.post_operator_norm.weight", src.get(f"{prefix}.post_ln1.weight")),
                f"blocks.{idx}.post_ln1.weight", copied, skipped,
            )
        if getattr(block, "post_ln2", None) is not None:
            _copy_if_compatible(
                block.post_ln2.weight,
                src.get(f"{prefix}.post_ffn_norm.weight", src.get(f"{prefix}.post_ln2.weight")),
                f"blocks.{idx}.post_ln2.weight", copied, skipped,
            )

        # Standard HF SwiGLU names: gate_proj -> w1, up_proj -> w3, down_proj -> w2
        _copy_if_compatible(
            block.mlp.w1.weight,
            src.get(
                f"{prefix}.mlp.gate_proj.weight",
                src.get(f"{prefix}.feed_forward.w1.weight", src.get(f"{prefix}.mlp.w1.weight")),
            ),
            f"blocks.{idx}.mlp.w1.weight", copied, skipped,
        )
        _copy_if_compatible(
            block.mlp.w3.weight,
            src.get(
                f"{prefix}.mlp.up_proj.weight",
                src.get(f"{prefix}.feed_forward.w3.weight", src.get(f"{prefix}.mlp.w3.weight")),
            ),
            f"blocks.{idx}.mlp.w3.weight", copied, skipped,
        )
        _copy_if_compatible(
            block.mlp.w2.weight,
            src.get(
                f"{prefix}.mlp.down_proj.weight",
                src.get(f"{prefix}.feed_forward.w2.weight", src.get(f"{prefix}.mlp.w2.weight")),
            ),
            f"blocks.{idx}.mlp.w2.weight", copied, skipped,
        )

        if isinstance(block.mem, AttentionLayer):
            attn_p = f"{prefix}.self_attn"
            for hf_name, dst_attr in (
                ("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"), ("o_proj", "o_proj"),
            ):
                dst_mod = getattr(block.mem, dst_attr)
                _copy_if_compatible(
                    dst_mod.weight,
                    src.get(f"{attn_p}.{hf_name}.weight"),
                    f"blocks.{idx}.mem.{dst_attr}.weight", copied, skipped,
                )
            if block.mem.gate_proj is not None:
                _copy_if_compatible(
                    block.mem.gate_proj.weight,
                    src.get(f"{attn_p}.gate_proj.weight"),
                    f"blocks.{idx}.mem.gate_proj.weight", copied, skipped,
                )
            for norm_name in ("q_norm", "k_norm"):
                dst_param = getattr(block.mem, norm_name)
                if dst_param is not None:
                    _copy_if_compatible(
                        dst_param,
                        src.get(f"{attn_p}.{norm_name}.weight", src.get(f"{attn_p}.{norm_name}")),
                        f"blocks.{idx}.mem.{norm_name}", copied, skipped,
                    )
        elif isinstance(block.mem, LocalLayer) and block.mem.cfg.gated:
            conv_p = f"{prefix}.conv"
            _copy_if_compatible(
                block.mem.in_proj.weight,
                src.get(f"{conv_p}.in_proj.weight"),
                f"blocks.{idx}.mem.in_proj.weight", copied, skipped,
            )
            _copy_if_compatible(
                block.mem.out_proj.weight,
                src.get(f"{conv_p}.out_proj.weight"),
                f"blocks.{idx}.mem.out_proj.weight", copied, skipped,
            )
            conv_w = src.get(f"{conv_p}.conv.weight")
            if conv_w is not None:
                if conv_w.ndim == 3 and conv_w.shape[1] == 1:
                    conv_w = conv_w.squeeze(1).T.contiguous()
                _copy_if_compatible(
                    block.mem.taps,
                    conv_w,
                    f"blocks.{idx}.mem.taps", copied, skipped,
                )

    total_params = sum(p.numel() for p in decoder.parameters())
    state_map = dict(decoder.named_parameters())
    copied_params = sum(state_map[name].numel() for name in copied if name in state_map)
    return {
        "copied_tensors": copied,
        "skipped": skipped,
        "copied_parameters": copied_params,
        "total_parameters": total_params,
        "coverage_ratio": copied_params / total_params if total_params else 0.0,
    }
