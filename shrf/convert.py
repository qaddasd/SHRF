"""Cross-architecture config translation & weight transplant from Hugging Face models."""
from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .attention import AttentionConfig, AttentionLayer, LocalLayer
from .decoder import SHRFDecoder, resolve_layer_types
from .delta import SHRFDeltaLayer
from .hf import SHRFForCausalLM, SHRFUniversalConfig


@functools.lru_cache(maxsize=1)
def _supports_half_zerotail() -> bool:
    try:
        AttentionConfig(d_model=8, num_heads=2, rope_layout="half_zerotail")
        return True
    except ValueError:
        return False


def _get_first(src: Mapping[str, Tensor], *keys: str) -> Tensor | None:
    for key in keys:
        if key in src:
            return src[key]
    return None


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
    use_attention_bias = bool(
        cfg.get("attention_bias", False)
        or cfg.get("qkv_bias", False)
        or model_type in ("qwen2", "qwen2_moe", "qwen2_5")
    )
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
    elif layer_types == "o1_hybrid" and isinstance(cfg.get("layer_types"), list):
        mapped = []
        for entry in cfg["layer_types"]:
            name = str(entry).lower()
            if "full" in name or "global" in name:
                mapped.append("omega")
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

    layer_types_field: list[str] | str = (
        layer_types
        if isinstance(layer_types, str) and layer_types.lower() in ("omega_v2", "foundation", "universal")
        else list(resolved)
    )
    is_v2 = isinstance(layer_types_field, str)
    eff_delta = dict(delta_config or {})
    if is_v2 and not eff_delta:
        r_k = 64 if hidden_size >= 512 else (12 if hidden_size >= 32 else max(4, hidden_size - (hidden_size % 2)))
        d_v = 64 if hidden_size >= 512 else (16 if hidden_size >= 32 else max(4, hidden_size))
        eff_delta = {
            "sem_heads": max(4, hidden_size // 256) if hidden_size >= 512 else 2,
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
            "decay_bias_range": [-2.0, 5.5],
        }

    bos = cfg.get("bos_token_id")
    eos = cfg.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0]
    pad = cfg.get("pad_token_id")

    rope_layout = ("half_zerotail" if _supports_half_zerotail() else "half") if is_lfm3 else "half"
    extra_cfg_kwargs: dict[str, Any] = {}
    if "attention_bias" in SHRFUniversalConfig.__dataclass_fields__:
        extra_cfg_kwargs["attention_bias"] = use_attention_bias

    return SHRFUniversalConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=layers,
        intermediate_size=intermediate,
        max_position_embeddings=max_pos,
        layer_types=layer_types_field,
        tie_word_embeddings=tied,
        rms_norm_eps=rms_eps,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rope,
        rope_layout=rope_layout,
        sliding_rope_theta=swa_rope_theta,
        sliding_partial_rotary_factor=swa_partial_rope,
        qk_norm=bool(cfg.get("qk_norm", False) or cfg.get("use_qk_norm", False) or is_lfm3),
        head_gate=bool(cfg.get("head_gate", False) or is_lfm3),
        sandwich_norm=bool(cfg.get("use_sandwich_norm", False)),
        local_lags=conv_lags,
        conv_include_current=bool(is_lfm3 or "conv_L_cache" in cfg),
        episodic_retrieval=is_v2,
        delta_config=eff_delta,
        bos_token_id=bos,
        eos_token_id=eos,
        pad_token_id=pad,
        **extra_cfg_kwargs,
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
    *,
    required: bool = True,
) -> bool:
    if source_tensor is None:
        if required:
            skipped.append(f"{target_name} (missing)")
        return False
    if target_param.shape != source_tensor.shape:
        skipped.append(f"{target_name} (shape {tuple(source_tensor.shape)} != {tuple(target_param.shape)})")
        return False
    with torch.no_grad():
        target_param.copy_(source_tensor.to(device=target_param.device, dtype=target_param.dtype))
    copied.append(target_name)
    return True


def _copy_bias_or_zero(
    target_bias: Tensor | None,
    source_bias: Tensor | None,
    target_name: str,
    copied: list[str],
    skipped: list[str],
) -> None:
    if target_bias is None:
        return
    if source_bias is None:
        with torch.no_grad():
            target_bias.zero_()
        skipped.append(f"{target_name} (missing; zeroed)")
        return
    _copy_if_compatible(target_bias, source_bias, target_name, copied, skipped, required=True)


def _project_rows_top_k(mat: Tensor, k: int) -> Tensor:
    """Return [k, D] rows preserving the top-k singular subspace of [m, D]."""
    m, d = mat.shape
    if m == k:
        return mat
    if m < k:
        pad = mat.new_zeros((k - m, d))
        return torch.cat((mat, pad), dim=0)
    u, s, vh = torch.linalg.svd(mat.float(), full_matrices=False)
    return (s[:k].unsqueeze(-1) * vh[:k]).to(mat.dtype)


def _svd_factor_product(og: Tensor, vg: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Exact Eckart-Young rank-`rank` factorization of `og @ vg` -> `(wo_g [D_out, rank], sv_g [rank, D_in])`."""
    d_out, m = og.shape
    _, d_in = vg.shape
    if m < min(d_out, d_in):
        # Thin QR acceleration: O = Q_o R_o, V^T = Q_v R_v => O @ V = Q_o (R_o @ R_v^T) Q_v^T.
        q_o, r_o = torch.linalg.qr(og, mode="reduced")
        q_v, r_v = torch.linalg.qr(vg.T, mode="reduced")
        u_c, s, vh_c = torch.linalg.svd(r_o @ r_v.T, full_matrices=False)
        u = q_o @ u_c
        vh = vh_c @ q_v.T
    else:
        u, s, vh = torch.linalg.svd(og @ vg, full_matrices=False)
    keep = min(rank, s.shape[0])
    root_s = s[:keep].clamp_min(0.0).sqrt()
    wo_g = u[:, :keep] * root_s.unsqueeze(0)
    sv_g = root_s.unsqueeze(1) * vh[:keep]
    if keep < rank:
        wo_g = torch.cat((wo_g, wo_g.new_zeros((d_out, rank - keep))), dim=1)
        sv_g = torch.cat((sv_g, sv_g.new_zeros((rank - keep, d_in))), dim=0)
    return wo_g, sv_g


def _init_short_conv_identity(delta: SHRFDeltaLayer) -> None:
    """Initialize causal depthwise short_conv to identity [0, ..., 0, 1] with zero bias."""
    if delta.short_conv is None:
        return
    delta.short_conv.weight.zero_()
    delta.short_conv.weight[:, :, -1].fill_(1.0)
    if delta.short_conv.bias is not None:
        delta.short_conv.bias.zero_()


def _warmstart_delta_from_attention(
    delta: SHRFDeltaLayer,
    src: Mapping[str, Tensor],
    attn_p: str,
    *,
    num_kv_heads: int | None = None,
) -> bool:
    """Subspace-aligned SVD initialization of SHRFDeltaLayer from HF GQA/MHA weights."""
    q_w = src.get(f"{attn_p}.q_proj.weight")
    k_w = src.get(f"{attn_p}.k_proj.weight")
    v_w = src.get(f"{attn_p}.v_proj.weight")
    o_w = src.get(f"{attn_p}.o_proj.weight")
    if q_w is None or k_w is None or v_w is None or o_w is None:
        return False

    c = delta.cfg
    d_model = c.d_model
    if q_w.shape[1] != d_model or k_w.shape[1] != d_model or v_w.shape[1] != d_model or o_w.shape[0] != d_model:
        return False

    q_norm = src.get(f"{attn_p}.q_norm.weight", src.get(f"{attn_p}.q_norm"))
    k_norm = src.get(f"{attn_p}.k_norm.weight", src.get(f"{attn_p}.k_norm"))
    if q_norm is not None and q_norm.ndim == 1 and q_w.shape[0] % q_norm.shape[0] == 0:
        q_w = q_w.float() * q_norm.float().repeat(q_w.shape[0] // q_norm.shape[0]).unsqueeze(-1)
    if k_norm is not None and k_norm.ndim == 1 and k_w.shape[0] % k_norm.shape[0] == 0:
        k_w = k_w.float() * k_norm.float().repeat(k_w.shape[0] // k_norm.shape[0]).unsqueeze(-1)

    # Expand GQA K/V rows to match Q query dimension.
    if q_w.shape[0] != k_w.shape[0] and q_w.shape[0] % k_w.shape[0] == 0:
        groups = q_w.shape[0] // k_w.shape[0]
        if num_kv_heads is not None and num_kv_heads > 0 and k_w.shape[0] % num_kv_heads == 0:
            kv_heads = num_kv_heads
            hd = k_w.shape[0] // kv_heads
        elif q_norm is not None and q_norm.ndim == 1 and k_w.shape[0] % q_norm.shape[0] == 0:
            hd = q_norm.shape[0]
            kv_heads = k_w.shape[0] // hd
        else:
            hd = next((cand for cand in (128, 96, 80, 64, 32, 16, 8, 4) if k_w.shape[0] % cand == 0), k_w.shape[0])
            kv_heads = k_w.shape[0] // hd
        k_w = k_w.view(kv_heads, hd, d_model).repeat_interleave(groups, dim=0).reshape(-1, d_model)
        v_w = v_w.view(kv_heads, hd, d_model).repeat_interleave(groups, dim=0).reshape(-1, d_model)

    total_q = q_w.shape[0]
    total_v = v_w.shape[0]
    if o_w.shape[1] != total_q:
        return False

    h_s = c.sem_heads
    r_k = c.r_key
    d_v = c.d_value
    q_groups = list(q_w.float().chunk(min(h_s, total_q), dim=0))
    k_groups = list(k_w.float().chunk(min(h_s, k_w.shape[0]), dim=0))
    v_groups = list(v_w.float().chunk(min(h_s, total_v), dim=0))
    o_groups = list(o_w.float().chunk(min(h_s, total_q), dim=1))

    sq_list, sk_list, sv_list, wo_list = [], [], [], []
    for i in range(h_s):
        qg = q_groups[i % len(q_groups)]
        kg = k_groups[i % len(k_groups)]
        vg = v_groups[i % len(v_groups)]
        og = o_groups[i % len(o_groups)]

        # Optimal rank-r key/query bilinear projection: K_g = U S V^T -> project onto U[:, :r_k]^T.
        if kg.shape[0] >= r_k and qg.shape[0] == kg.shape[0]:
            u_k, _, _ = torch.linalg.svd(kg, full_matrices=False)
            basis_k = u_k[:, :r_k]  # [m, r_k]
            sq_list.append(basis_k.T @ qg)
            sk_list.append(basis_k.T @ kg)
        else:
            sq_list.append(_project_rows_top_k(qg, r_k))
            sk_list.append(_project_rows_top_k(kg, r_k))

        # True Eckart-Young optimal rank-d_v factorization of O_g @ V_g.
        if vg.shape[0] == og.shape[1]:
            wo_g, sv_g = _svd_factor_product(og, vg, d_v)
            wo_list.append(wo_g)
            sv_list.append(sv_g)
        else:
            sv_list.append(_project_rows_top_k(vg, d_v))
            wo_g = og if og.shape[1] == d_v else (
                og[:, :d_v] if og.shape[1] > d_v else torch.cat((og, og.new_zeros((d_model, d_v - og.shape[1]))), dim=1)
            )
            wo_list.append(wo_g)

    with torch.no_grad():
        delta.sq.weight.copy_(torch.cat(sq_list, dim=0).to(dtype=delta.sq.weight.dtype, device=delta.sq.weight.device))
        delta.sk.weight.copy_(torch.cat(sk_list, dim=0).to(dtype=delta.sk.weight.dtype, device=delta.sk.weight.device))
        delta.sv.weight.copy_(torch.cat(sv_list, dim=0).to(dtype=delta.sv.weight.dtype, device=delta.sv.weight.device))
        # Seed associative branch from dominant K/V subspaces with small residual W_o scale.
        ak_seed = torch.cat([sk_list[i % h_s] for i in range(c.assoc_heads)], dim=0)
        av_seed = torch.cat([sv_list[i % h_s] for i in range(c.assoc_heads)], dim=0)
        delta.ak.weight.copy_(ak_seed.to(dtype=delta.ak.weight.dtype, device=delta.ak.weight.device))
        delta.av.weight.copy_(av_seed.to(dtype=delta.av.weight.dtype, device=delta.av.weight.device))
        wo_sem = torch.cat(wo_list, dim=1)
        wo_ass = torch.cat([wo_list[i % h_s] for i in range(c.assoc_heads)], dim=1) * 0.01
        delta.W_o.weight.copy_(torch.cat((wo_sem, wo_ass), dim=1).to(dtype=delta.W_o.weight.dtype, device=delta.W_o.weight.device))
        _init_short_conv_identity(delta)
    return True


def _warmstart_delta_from_conv(
    delta: SHRFDeltaLayer,
    src: Mapping[str, Tensor],
    conv_p: str,
) -> bool:
    """Subspace-aligned initialization of SHRFDeltaLayer from LFM-style gated short conv."""
    in_w = src.get(f"{conv_p}.in_proj.weight")
    out_w = src.get(f"{conv_p}.out_proj.weight")
    if in_w is None or out_w is None:
        return False
    c = delta.cfg
    d_model = c.d_model
    if in_w.shape != (3 * d_model, d_model) or out_w.shape != (d_model, d_model):
        return False
    b_gate, _, x_proj = in_w.float().chunk(3, dim=0)
    o_mat = out_w.float()
    h_s, r_k, d_v = c.sem_heads, c.r_key, c.d_value

    k_chunks = b_gate.chunk(h_s, dim=0)
    v_chunks = x_proj.chunk(h_s, dim=0)
    o_chunks = o_mat.chunk(h_s, dim=1)
    sq_list, sk_list, sv_list, wo_list = [], [], [], []
    for i in range(h_s):
        kg = k_chunks[i]
        vg = v_chunks[i]
        og = o_chunks[i]
        k_sub = _project_rows_top_k(kg, r_k)
        sq_list.append(k_sub)
        sk_list.append(k_sub)
        wo_g, sv_g = _svd_factor_product(og, vg, d_v)
        sv_list.append(sv_g)
        wo_list.append(wo_g)

    with torch.no_grad():
        delta.sq.weight.copy_(torch.cat(sq_list, dim=0).to(dtype=delta.sq.weight.dtype, device=delta.sq.weight.device))
        delta.sk.weight.copy_(torch.cat(sk_list, dim=0).to(dtype=delta.sk.weight.dtype, device=delta.sk.weight.device))
        delta.sv.weight.copy_(torch.cat(sv_list, dim=0).to(dtype=delta.sv.weight.dtype, device=delta.sv.weight.device))
        ak_seed = torch.cat([sk_list[i % h_s] for i in range(c.assoc_heads)], dim=0)
        av_seed = torch.cat([sv_list[i % h_s] for i in range(c.assoc_heads)], dim=0)
        delta.ak.weight.copy_(ak_seed.to(dtype=delta.ak.weight.dtype, device=delta.ak.weight.device))
        delta.av.weight.copy_(av_seed.to(dtype=delta.av.weight.dtype, device=delta.av.weight.device))
        wo_sem = torch.cat(wo_list, dim=1)
        wo_ass = torch.cat([wo_list[i % h_s] for i in range(c.assoc_heads)], dim=1) * 0.01
        delta.W_o.weight.copy_(torch.cat((wo_sem, wo_ass), dim=1).to(dtype=delta.W_o.weight.dtype, device=delta.W_o.weight.device))
        _init_short_conv_identity(delta)
    return True


def transplant_hf_weights(
    target: SHRFDecoder | SHRFForCausalLM,
    hf_state_dict: Mapping[str, Tensor],
    *,
    warmstart_delta: bool = True,
) -> dict[str, Any]:
    """Transplant compatible embeddings, RMSNorms, SwiGLU FFNs, and GQA/SWA/Conv weights.

    When ``warmstart_delta=True`` (default), any ``SHRFDeltaLayer`` replacing an attention or
    convolution block is subspace-initialized via SVD from the source projections so residual
    streams stay aligned before Stage 1/2/3 distillation.
    """
    decoder = target.model if isinstance(target, SHRFForCausalLM) else target
    src = _strip_prefix(hf_state_dict)
    copied: list[str] = []
    skipped: list[str] = []
    warmstarted_delta: list[int] = []

    embed_src = _get_first(
        src, "model.embed_tokens.weight", "embed_tokens.weight", "model.embed.weight", "embed.weight",
    )
    _copy_if_compatible(decoder.embed.weight, embed_src, "embed.weight", copied, skipped)

    if decoder.lm_head is not None:
        lm_src = _get_first(src, "lm_head.weight", "model.lm_head.weight")
        if lm_src is None and embed_src is not None:
            lm_src = embed_src
        _copy_if_compatible(decoder.lm_head.weight, lm_src, "lm_head.weight", copied, skipped)

    norm_src = _get_first(
        src,
        "model.norm.weight",
        "model.embedding_norm.weight",
        "norm.weight",
        "model.final.weight",
        "final.weight",
    )
    _copy_if_compatible(decoder.final.weight, norm_src, "final.weight", copied, skipped)

    for idx, block in enumerate(decoder.blocks):
        prefixes = (f"model.layers.{idx}", f"layers.{idx}", f"model.blocks.{idx}", f"blocks.{idx}")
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
        if hasattr(block.mlp, "experts"):
            _copy_if_compatible(
                block.mlp.router.weight,
                src.get(
                    f"{prefix}.mlp.gate.weight",
                    src.get(f"{prefix}.block_sparse_moe.gate.weight", src.get(f"{prefix}.mlp.router.weight")),
                ),
                f"blocks.{idx}.mlp.router.weight", copied, skipped,
            )
            for e_idx, expert in enumerate(block.mlp.experts):
                _copy_if_compatible(
                    expert.w1.weight,
                    src.get(
                        f"{prefix}.mlp.experts.{e_idx}.gate_proj.weight",
                        src.get(
                            f"{prefix}.block_sparse_moe.experts.{e_idx}.w1.weight",
                            src.get(f"{prefix}.mlp.experts.{e_idx}.w1.weight"),
                        ),
                    ),
                    f"blocks.{idx}.mlp.experts.{e_idx}.w1.weight", copied, skipped,
                )
                _copy_if_compatible(
                    expert.w3.weight,
                    src.get(
                        f"{prefix}.mlp.experts.{e_idx}.up_proj.weight",
                        src.get(
                            f"{prefix}.block_sparse_moe.experts.{e_idx}.w3.weight",
                            src.get(f"{prefix}.mlp.experts.{e_idx}.w3.weight"),
                        ),
                    ),
                    f"blocks.{idx}.mlp.experts.{e_idx}.w3.weight", copied, skipped,
                )
                _copy_if_compatible(
                    expert.w2.weight,
                    src.get(
                        f"{prefix}.mlp.experts.{e_idx}.down_proj.weight",
                        src.get(
                            f"{prefix}.block_sparse_moe.experts.{e_idx}.w2.weight",
                            src.get(f"{prefix}.mlp.experts.{e_idx}.w2.weight"),
                        ),
                    ),
                    f"blocks.{idx}.mlp.experts.{e_idx}.w2.weight", copied, skipped,
                )
        else:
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
            attn_prefixes = (f"{prefix}.self_attn", f"{prefix}.mem")
            for hf_name, dst_attr in (
                ("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"), ("o_proj", "o_proj"),
            ):
                dst_mod = getattr(block.mem, dst_attr)
                _copy_if_compatible(
                    dst_mod.weight,
                    _get_first(src, *(f"{ap}.{hf_name}.weight" for ap in attn_prefixes)),
                    f"blocks.{idx}.mem.{dst_attr}.weight", copied, skipped,
                )
                _copy_bias_or_zero(
                    dst_mod.bias,
                    _get_first(src, *(f"{ap}.{hf_name}.bias" for ap in attn_prefixes)),
                    f"blocks.{idx}.mem.{dst_attr}.bias", copied, skipped,
                )
            if block.mem.gate_proj is not None:
                _copy_if_compatible(
                    block.mem.gate_proj.weight,
                    _get_first(src, *(f"{ap}.gate_proj.weight" for ap in attn_prefixes)),
                    f"blocks.{idx}.mem.gate_proj.weight", copied, skipped,
                )
                _copy_bias_or_zero(
                    block.mem.gate_proj.bias,
                    _get_first(src, *(f"{ap}.gate_proj.bias" for ap in attn_prefixes)),
                    f"blocks.{idx}.mem.gate_proj.bias", copied, skipped,
                )
            for norm_name in ("q_norm", "k_norm"):
                dst_param = getattr(block.mem, norm_name)
                if dst_param is not None:
                    _copy_if_compatible(
                        dst_param,
                        _get_first(
                            src,
                            f"{prefix}.self_attn.{norm_name}.weight",
                            f"{prefix}.self_attn.{norm_name}",
                            f"{prefix}.mem.{norm_name}.weight",
                            f"{prefix}.mem.{norm_name}",
                        ),
                        f"blocks.{idx}.mem.{norm_name}", copied, skipped,
                    )
        elif isinstance(block.mem, LocalLayer):
            conv_prefixes = (f"{prefix}.conv", f"{prefix}.mem")
            if block.mem.cfg.gated:
                _copy_if_compatible(
                    block.mem.in_proj.weight,
                    _get_first(src, *(f"{cp}.in_proj.weight" for cp in conv_prefixes)),
                    f"blocks.{idx}.mem.in_proj.weight", copied, skipped,
                )
                _copy_bias_or_zero(
                    block.mem.in_proj.bias,
                    _get_first(src, *(f"{cp}.in_proj.bias" for cp in conv_prefixes)),
                    f"blocks.{idx}.mem.in_proj.bias", copied, skipped,
                )
                _copy_if_compatible(
                    block.mem.out_proj.weight,
                    _get_first(src, *(f"{cp}.out_proj.weight" for cp in conv_prefixes)),
                    f"blocks.{idx}.mem.out_proj.weight", copied, skipped,
                )
                _copy_bias_or_zero(
                    block.mem.out_proj.bias,
                    _get_first(src, *(f"{cp}.out_proj.bias" for cp in conv_prefixes)),
                    f"blocks.{idx}.mem.out_proj.bias", copied, skipped,
                )
                conv_w = _get_first(
                    src,
                    f"{prefix}.conv.conv.weight",
                    f"{prefix}.mem.taps",
                    f"{prefix}.conv.taps",
                    f"{prefix}.mem.conv.weight",
                )
            else:
                _copy_if_compatible(
                    block.mem.reduce.weight,
                    _get_first(src, f"{prefix}.mem.reduce.weight", f"{prefix}.conv.reduce.weight"),
                    f"blocks.{idx}.mem.reduce.weight", copied, skipped,
                )
                _copy_bias_or_zero(
                    block.mem.reduce.bias,
                    _get_first(src, f"{prefix}.mem.reduce.bias", f"{prefix}.conv.reduce.bias"),
                    f"blocks.{idx}.mem.reduce.bias", copied, skipped,
                )
                _copy_if_compatible(
                    block.mem.expand.weight,
                    _get_first(src, f"{prefix}.mem.expand.weight", f"{prefix}.conv.expand.weight"),
                    f"blocks.{idx}.mem.expand.weight", copied, skipped,
                )
                _copy_bias_or_zero(
                    block.mem.expand.bias,
                    _get_first(src, f"{prefix}.mem.expand.bias", f"{prefix}.conv.expand.bias"),
                    f"blocks.{idx}.mem.expand.bias", copied, skipped,
                )
                conv_w = _get_first(
                    src,
                    f"{prefix}.mem.taps",
                    f"{prefix}.conv.taps",
                    f"{prefix}.conv.conv.weight",
                    f"{prefix}.mem.conv.weight",
                )
            if conv_w is not None and conv_w.ndim == 3 and conv_w.shape[1] == 1:
                conv_w = conv_w.squeeze(1).T.contiguous()
            _copy_if_compatible(
                block.mem.taps,
                conv_w,
                f"blocks.{idx}.mem.taps", copied, skipped,
            )
        elif isinstance(block.mem, SHRFDeltaLayer):
            if f"{prefix}.mem.sq.weight" in src:
                for p_name, dst_param in block.mem.named_parameters():
                    _copy_if_compatible(
                        dst_param,
                        src.get(f"{prefix}.mem.{p_name}"),
                        f"blocks.{idx}.mem.{p_name}", copied, skipped,
                    )
            elif warmstart_delta:
                kv_h = getattr(getattr(target, "config", None), "num_key_value_heads", None)
                if (
                    _warmstart_delta_from_attention(block.mem, src, f"{prefix}.self_attn", num_kv_heads=kv_h)
                    or _warmstart_delta_from_attention(block.mem, src, f"{prefix}.mem", num_kv_heads=kv_h)
                    or _warmstart_delta_from_conv(block.mem, src, f"{prefix}.conv")
                    or _warmstart_delta_from_conv(block.mem, src, f"{prefix}.mem")
                ):
                    warmstarted_delta.append(idx)

        if block.local is not None and f"{prefix}.local.reduce.weight" in src:
            _copy_if_compatible(
                block.local.reduce.weight,
                src.get(f"{prefix}.local.reduce.weight"),
                f"blocks.{idx}.local.reduce.weight", copied, skipped, required=False,
            )
            _copy_if_compatible(
                block.local.expand.weight,
                src.get(f"{prefix}.local.expand.weight"),
                f"blocks.{idx}.local.expand.weight", copied, skipped, required=False,
            )
            _copy_if_compatible(
                block.local.taps,
                src.get(f"{prefix}.local.taps"),
                f"blocks.{idx}.local.taps", copied, skipped, required=False,
            )
        if block.memory_gate is not None and f"{prefix}.memory_gate.weight" in src:
            _copy_if_compatible(
                block.memory_gate.weight,
                src.get(f"{prefix}.memory_gate.weight"),
                f"blocks.{idx}.memory_gate.weight", copied, skipped, required=False,
            )
            if block.memory_gate.bias is not None:
                _copy_if_compatible(
                    block.memory_gate.bias,
                    src.get(f"{prefix}.memory_gate.bias"),
                    f"blocks.{idx}.memory_gate.bias", copied, skipped, required=False,
                )

    total_params = sum(p.numel() for p in decoder.parameters())
    state_map = dict(decoder.named_parameters())
    copied_params = sum(state_map[name].numel() for name in copied if name in state_map)
    return {
        "copied_tensors": copied,
        "skipped": skipped,
        "warmstarted_delta_layers": warmstarted_delta,
        "copied_parameters": copied_params,
        "total_parameters": total_params,
        "coverage_ratio": copied_params / total_params if total_params else 0.0,
    }
