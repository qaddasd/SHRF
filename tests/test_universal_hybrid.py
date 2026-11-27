"""Tests for arbitrary hybrid SHRF/Omega/GQA/SWA/Local blocks, huge vocabs, HF interop & conversion."""
from __future__ import annotations

import json
import struct

import pytest
import torch
from torch.nn import functional as F

from shrf import (
    AttentionConfig,
    AttentionLayer,
    LocalConfig,
    LocalLayer,
    SHRFDecoder,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    UniversalTokenizer,
    chunked_cross_entropy,
    shrf_from_hf_config,
    transplant_hf_weights,
)
from shrf._snapshot import inspect_snapshot
from shrf.decoder import resolve_layer_types
from shrf.hf import load_safetensors_file


def test_resolve_layer_types_presets_and_custom():
    assert resolve_layer_types("hybrid_4_1", 8) == (
        "omega", "omega", "omega", "gqa", "omega", "omega", "omega", "gqa",
    )
    assert resolve_layer_types("hybrid_swa", 4) == ("omega", "swa", "omega", "gqa")
    assert resolve_layer_types("lfm_hybrid", 4) == ("gated_local", "omega", "swa", "gqa")
    assert resolve_layer_types(["attention", "sliding", "omega", "shrf", "local"], 5) == (
        "gqa", "swa", "omega", "shrf", "local",
    )
    with pytest.raises(ValueError):
        resolve_layer_types(["omega", "gqa"], 3)


def test_attention_layer_gqa_swa_rope_streaming_and_mask_invariance():
    torch.manual_seed(101)
    for window_size in (None, 5):
        cfg = AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, window_size=window_size,
            partial_rotary_factor=0.5, qk_norm=True, head_gate=True,
        )
        layer = AttentionLayer(cfg).eval()
        seq = torch.randn(1, 12, 24)
        y_full, s_full = layer(seq)

        # Verify SWA bounds KV cache strictly to window_size - 1.
        if window_size is not None:
            assert s_full.k_cache.shape[2] == window_size - 1
        else:
            assert s_full.k_cache.shape[2] == 12

        # Verify chunked streaming equals full forward.
        s_chunk = layer.init_state(1)
        outs = []
        for start in range(0, 12, 3):
            out, s_chunk = layer(seq[:, start:start + 3], s_chunk)
            outs.append(out)
        y_chunk = torch.cat(outs, dim=1)
        torch.testing.assert_close(y_full, y_chunk, atol=1e-5, rtol=1e-5)

        # Verify heterogeneous valid_mask invariance (padded positions inside batch match clean single row).
        seq2 = torch.randn(1, 5, 24)
        y2_clean, _ = layer(seq2)
        pad = torch.randn(1, 7, 24) * 9.0
        batch_x = torch.cat((seq, torch.cat((seq2[:, :2], pad[:, :3], seq2[:, 2:], pad[:, 3:]), dim=1)), dim=0)
        mask = torch.tensor([
            [True] * 12,
            [True, True, False, False, False, True, True, True, False, False, False, False],
        ])
        y_masked, _ = layer(batch_x, valid_mask=mask)
        torch.testing.assert_close(y_masked[0], y_full[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_masked[1, mask[1]], y2_clean[0], atol=1e-5, rtol=1e-5)
        assert torch.equal(y_masked[1, ~mask[1]], torch.zeros_like(y_masked[1, ~mask[1]]))


def test_local_layer_gated_and_fir_streaming_and_mask():
    torch.manual_seed(202)
    for gated in (False, True):
        layer = LocalLayer(LocalConfig(d_model=24, lags=4, rank=8, gated=gated)).eval()
        x = torch.randn(2, 10, 24)
        y_full, s_full = layer(x)
        s_step = layer.init_state(2)
        outs = []
        for t in range(10):
            o, s_step = layer(x[:, t:t + 1], s_step)
            outs.append(o)
        torch.testing.assert_close(y_full, torch.cat(outs, dim=1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_full.history, s_step.history, atol=1e-5, rtol=1e-5)


def test_all_block_types_hybrid_decoder_cache_and_snapshot_roundtrip(tmp_path):
    torch.manual_seed(303)
    decoder = SHRFDecoder(
        vocab_size=64,
        width=32,
        layers=5,
        mlp_hidden=64,
        context=16,
        layer_types=["shrf", "omega", "swa", "gqa", "gated_local"],
        tie_word_embeddings=False,
        episodic_capacity=16,
        attention_cfg={"num_heads": 4, "num_kv_heads": 2, "window_size": 6, "qk_norm": True},
    ).eval()
    assert decoder.memory_mode == "hybrid"
    assert decoder.lm_head is not None

    ids = torch.randint(0, 64, (2, 11))
    logits_full, _, _ = decoder(ids)
    logits_pre, cache = decoder.prefill(ids, chunk_size=4)
    torch.testing.assert_close(logits_full[:, -1:], logits_pre, atol=1e-4, rtol=1e-4)

    # Fork + reorder + remove_finished + SHA-256 snapshot/restore across all 5 heterogeneous state types.
    forked = cache.fork().reorder([1, 0])
    ckpt = decoder.snapshot_stream(forked)
    info = inspect_snapshot(ckpt)
    assert info["blocks"] == 5 and info["checksum_verified"] is True
    restored = decoder.restore_stream(ckpt)

    next_tok = torch.randint(0, 64, (2, 1))
    l1, _, _ = decoder(next_tok, forked)
    l2, _, _ = decoder(next_tok, restored)
    torch.testing.assert_close(l1, l2, atol=1e-5, rtol=1e-5)

    # Corruption detection across hybrid snapshots.
    ckpt_bad = decoder.snapshot_stream(restored)
    ckpt_bad["blocks"][2]["k_cache"][0, 0, 0, 0] += 0.5
    with pytest.raises(ValueError, match="checksum"):
        decoder.restore_stream(ckpt_bad)


def test_huge_vocabulary_chunked_loss_and_resize_embeddings():
    torch.manual_seed(404)
    vocab = 131_072
    decoder = SHRFDecoder(
        vocab_size=vocab,
        width=16,
        layers=2,
        mlp_hidden=32,
        context=8,
        layer_types="hybrid_4_1",
        tie_word_embeddings=False,
    )
    hidden = torch.randn(2, 7, 16, requires_grad=True)
    targets = torch.randint(0, vocab, (2, 7))
    targets[0, -2:] = -100

    # Exact parity against dense F.cross_entropy including gradients.
    h1 = hidden.detach().clone().requires_grad_(True)
    h2 = hidden.detach().clone().requires_grad_(True)
    weight = decoder._output_weight()
    normed1 = decoder.final(h1)
    normed2 = decoder.final(h2)

    loss_chunked = chunked_cross_entropy(normed1, weight, targets, ignore_index=-100, chunk_tokens=3)
    dense_logits = F.linear(normed2, weight).reshape(-1, vocab).float()
    loss_dense = F.cross_entropy(dense_logits, targets.reshape(-1), ignore_index=-100)

    torch.testing.assert_close(loss_chunked, loss_dense, atol=1e-5, rtol=1e-5)
    g1 = torch.autograd.grad(loss_chunked, (h1, weight))
    g2 = torch.autograd.grad(loss_dense, (h2, weight))
    torch.testing.assert_close(g1[0], g2[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g1[1], g2[1], atol=1e-5, rtol=1e-5)

    # Resize token embeddings up and verify preserved rows.
    old_row0 = decoder.embed.weight[0].detach().clone()
    old_head0 = decoder.lm_head.weight[0].detach().clone()
    decoder.resize_token_embeddings(140_000)
    assert decoder.embed.weight.shape == (140_000, 16)
    assert decoder.lm_head.weight.shape == (140_000, 16)
    torch.testing.assert_close(decoder.embed.weight[0], old_row0)
    torch.testing.assert_close(decoder.lm_head.weight[0], old_head0)


def test_hf_config_causallm_save_load_and_generate(tmp_path):
    torch.manual_seed(505)
    cfg = SHRFUniversalConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        max_position_embeddings=128,
        layer_types="hybrid_swa",
        tie_word_embeddings=False,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        qk_norm=True,
        eos_token_id=255,
        pad_token_id=0,
    )
    model = SHRFForCausalLM(cfg).eval()
    ids = torch.randint(1, 200, (2, 10))
    mask = torch.ones_like(ids)
    mask[1, -3:] = 0

    out = model(ids, attention_mask=mask, labels=ids, chunk_loss_tokens=4)
    assert out.loss is not None and torch.isfinite(out.loss)
    gen = model.generate(ids, max_new_tokens=5, attention_mask=mask)
    assert gen.shape[0] == 2 and gen.shape[1] <= 15

    save_dir = tmp_path / "hf_shrf_model"
    model.save_pretrained(save_dir, use_safetensors=False)
    reloaded = SHRFForCausalLM.from_pretrained(save_dir).eval()
    assert reloaded.config.layer_types == ["omega", "swa", "omega", "gqa"]
    gen_reloaded = reloaded.generate(ids, max_new_tokens=5, attention_mask=mask)
    assert torch.equal(gen, gen_reloaded)


def test_cross_architecture_weight_transplant_from_hf():
    torch.manual_seed(606)
    hf_cfg = {
        "architectures": ["Lfm3ForCausalLM"],
        "vocab_size": 128_000,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "sliding_window": 16,
        "rope_theta": 1_000_000.0,
        "partial_rotary_factor": 0.5,
        "tie_word_embeddings": False,
        "qk_norm": True,
        "rms_norm_eps": 1e-5,
        "layer_types": ["conv", "sliding_attention", "conv", "full_attention"],
    }
    universal_cfg = shrf_from_hf_config(hf_cfg, layer_types="auto")
    assert universal_cfg.layer_types == ["gated_local", "swa", "gated_local", "gqa"]
    assert shrf_from_hf_config(hf_cfg, layer_types="omega_hybrid").layer_types == [
        "omega", "swa", "omega", "gqa",
    ]
    assert universal_cfg.vocab_size == 128_000
    assert universal_cfg.tie_word_embeddings is False

    student = SHRFForCausalLM(universal_cfg)
    hf_state = {
        "model.embed_tokens.weight": torch.randn(128_000, 32),
        "lm_head.weight": torch.randn(128_000, 32),
        "model.embedding_norm.weight": torch.randn(32),
    }
    for i in range(4):
        hf_state[f"model.layers.{i}.operator_norm.weight"] = torch.randn(32)
        hf_state[f"model.layers.{i}.post_operator_norm.weight"] = torch.randn(32)
        hf_state[f"model.layers.{i}.ffn_norm.weight"] = torch.randn(32)
        hf_state[f"model.layers.{i}.post_ffn_norm.weight"] = torch.randn(32)
        hf_state[f"model.layers.{i}.feed_forward.w1.weight"] = torch.randn(64, 32)
        hf_state[f"model.layers.{i}.feed_forward.w3.weight"] = torch.randn(64, 32)
        hf_state[f"model.layers.{i}.feed_forward.w2.weight"] = torch.randn(32, 64)
        if i in (1, 3):
            hf_state[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(32, 32)
            hf_state[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(16, 32)
            hf_state[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(16, 32)
            hf_state[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(32, 32)
            hf_state[f"model.layers.{i}.self_attn.gate_proj.weight"] = torch.randn(4, 32)
            hf_state[f"model.layers.{i}.self_attn.q_norm.weight"] = torch.randn(8)
            hf_state[f"model.layers.{i}.self_attn.k_norm.weight"] = torch.randn(8)
        else:
            hf_state[f"model.layers.{i}.conv.in_proj.weight"] = torch.randn(96, 32)
            hf_state[f"model.layers.{i}.conv.conv.weight"] = torch.randn(32, 1, 7)
            hf_state[f"model.layers.{i}.conv.out_proj.weight"] = torch.randn(32, 32)

    report = transplant_hf_weights(student, hf_state)
    assert report["coverage_ratio"] == pytest.approx(1.0)
    torch.testing.assert_close(student.model.embed.weight, hf_state["model.embed_tokens.weight"])
    torch.testing.assert_close(student.model.lm_head.weight, hf_state["lm_head.weight"])
    torch.testing.assert_close(student.model.blocks[3].mem.q_proj.weight, hf_state["model.layers.3.self_attn.q_proj.weight"])
    torch.testing.assert_close(student.model.blocks[3].mem.gate_proj.weight, hf_state["model.layers.3.self_attn.gate_proj.weight"])
    torch.testing.assert_close(student.model.blocks[0].mem.taps, hf_state["model.layers.0.conv.conv.weight"].squeeze(1).T)
    torch.testing.assert_close(student.model.blocks[1].mem.k_norm, hf_state["model.layers.1.self_attn.k_norm.weight"])


def test_lfm3_include_current_conv_and_sandwich_norm_parity(tmp_path):
    torch.manual_seed(707)
    cfg = shrf_from_hf_config({
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "intermediate_size": 24,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "conv_L_cache": 7,
        "sliding_window": 4,
        "use_sandwich_norm": True,
        "tie_word_embeddings": True,
        "layer_types": ["conv", "full_attention"],
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1_000_000.0}},
    }, layer_types="auto")
    model = SHRFForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (2, 10))
    out_full = model(ids)
    logits_pre, _ = model.model.prefill(ids, chunk_size=3)
    torch.testing.assert_close(out_full.logits[:, -1:], logits_pre, atol=1e-5, rtol=1e-5)
    raw_t = torch.randn(4, 3, dtype=torch.bfloat16)
    hdr = json.dumps({"w": {"dtype": "BF16", "shape": [4, 3], "data_offsets": [0, 24]}}).encode("utf-8")
    blob = struct.pack("<Q", len(hdr)) + hdr + raw_t.view(torch.uint8).contiguous().numpy().tobytes()
    p = tmp_path / "test.safetensors"
    p.write_bytes(blob)
    loaded = load_safetensors_file(p)
    assert torch.equal(loaded["w"], raw_t)


def test_lfm3_reference_layer_mathematical_equivalence():
    """Verify transplanted SHRFForCausalLM matches reference LFM3 equations layer-by-layer."""
    torch.manual_seed(808)
    B, T, D, MLP, H, KV, HD, V, K, W = 2, 11, 16, 24, 4, 2, 4, 32, 7, 5
    hf_cfg = {
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "vocab_size": V,
        "hidden_size": D,
        "num_hidden_layers": 3,
        "intermediate_size": MLP,
        "num_attention_heads": H,
        "num_key_value_heads": KV,
        "head_dim": HD,
        "conv_L_cache": K,
        "sliding_window": W,
        "use_sandwich_norm": True,
        "tie_word_embeddings": True,
        "norm_eps": 1e-5,
        "layer_types": ["conv", "sliding_attention", "full_attention"],
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1_000_000.0},
            "sliding_attention": {"rope_theta": 10_000.0},
        },
    }
    state = {
        "model.embed_tokens.weight": torch.randn(V, D) * 0.2,
        "model.embedding_norm.weight": torch.randn(D).abs() + 0.5,
    }
    for i, kind in enumerate(hf_cfg["layer_types"]):
        state[f"model.layers.{i}.operator_norm.weight"] = torch.randn(D).abs() + 0.5
        state[f"model.layers.{i}.post_operator_norm.weight"] = torch.randn(D).abs() + 0.5
        state[f"model.layers.{i}.ffn_norm.weight"] = torch.randn(D).abs() + 0.5
        state[f"model.layers.{i}.post_ffn_norm.weight"] = torch.randn(D).abs() + 0.5
        state[f"model.layers.{i}.feed_forward.w1.weight"] = torch.randn(MLP, D) * 0.2
        state[f"model.layers.{i}.feed_forward.w3.weight"] = torch.randn(MLP, D) * 0.2
        state[f"model.layers.{i}.feed_forward.w2.weight"] = torch.randn(D, MLP) * 0.2
        if kind == "conv":
            state[f"model.layers.{i}.conv.in_proj.weight"] = torch.randn(3 * D, D) * 0.2
            state[f"model.layers.{i}.conv.conv.weight"] = torch.randn(D, 1, K) * 0.2
            state[f"model.layers.{i}.conv.out_proj.weight"] = torch.randn(D, D) * 0.2
        else:
            state[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(H * HD, D) * 0.2
            state[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(KV * HD, D) * 0.2
            state[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(KV * HD, D) * 0.2
            state[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(D, H * HD) * 0.2
            state[f"model.layers.{i}.self_attn.gate_proj.weight"] = torch.randn(H, D) * 0.2
            state[f"model.layers.{i}.self_attn.q_norm.weight"] = torch.randn(HD).abs() + 0.5
            state[f"model.layers.{i}.self_attn.k_norm.weight"] = torch.randn(HD).abs() + 0.5

    shrf_model = SHRFForCausalLM(shrf_from_hf_config(hf_cfg, layer_types="auto")).eval()
    report = transplant_hf_weights(shrf_model, state)
    assert report["coverage_ratio"] == pytest.approx(1.0)

    def ref_rms(x, w, eps=1e-5):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * w

    def ref_rope(q, k, pos, theta, factor):
        angles = int(factor * HD) // 2
        inv = 1.0 / (theta ** (torch.arange(0, 2 * angles, 2, dtype=torch.float32) / HD))
        inv = torch.cat((inv, torch.zeros(HD // 2 - angles)))
        emb = torch.cat((pos[..., None].float() * inv, pos[..., None].float() * inv), dim=-1)
        cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)
        def rot(t):
            return torch.cat((-t[..., HD // 2 :], t[..., : HD // 2]), dim=-1)
        return ((q * cos) + (rot(q) * sin)), ((k * cos) + (rot(k) * sin))

    ids = torch.randint(0, V, (B, T))
    with torch.no_grad():
        h = F.embedding(ids, state["model.embed_tokens.weight"])
        pos = torch.arange(T).unsqueeze(0).expand(B, T)
        q_idx = torch.arange(T).unsqueeze(1)
        k_idx = torch.arange(T).unsqueeze(0)
        for i, kind in enumerate(hf_cfg["layer_types"]):
            res = h
            n = ref_rms(h, state[f"model.layers.{i}.operator_norm.weight"])
            if kind == "conv":
                b_g, c_g, x_g = F.linear(n, state[f"model.layers.{i}.conv.in_proj.weight"]).chunk(3, dim=-1)
                conv_out = F.conv1d(
                    (b_g * x_g).transpose(1, 2), state[f"model.layers.{i}.conv.conv.weight"],
                    padding=K - 1, groups=D,
                )[:, :, :T]
                op_out = F.linear(c_g * conv_out.transpose(1, 2), state[f"model.layers.{i}.conv.out_proj.weight"])
            else:
                q = ref_rms(F.linear(n, state[f"model.layers.{i}.self_attn.q_proj.weight"]).view(B, T, H, HD),
                            state[f"model.layers.{i}.self_attn.q_norm.weight"]).transpose(1, 2)
                k = ref_rms(F.linear(n, state[f"model.layers.{i}.self_attn.k_proj.weight"]).view(B, T, KV, HD),
                            state[f"model.layers.{i}.self_attn.k_norm.weight"]).transpose(1, 2)
                v = F.linear(n, state[f"model.layers.{i}.self_attn.v_proj.weight"]).view(B, T, KV, HD).transpose(1, 2)
                theta = 1_000_000.0 if kind == "full_attention" else 10_000.0
                factor = 0.5 if kind == "full_attention" else 1.0
                q, k = ref_rope(q, k, pos, theta, factor)
                mask = k_idx <= q_idx if kind == "full_attention" else ((k_idx <= q_idx) & ((q_idx - k_idx) < W))
                att = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(H // KV, dim=1), v.repeat_interleave(H // KV, dim=1), attn_mask=mask,
                )
                gate = F.linear(n, state[f"model.layers.{i}.self_attn.gate_proj.weight"]).sigmoid().transpose(1, 2).unsqueeze(-1)
                op_out = F.linear((att * gate).transpose(1, 2).flatten(-2), state[f"model.layers.{i}.self_attn.o_proj.weight"])
            h = res + ref_rms(op_out, state[f"model.layers.{i}.post_operator_norm.weight"])
            fn = ref_rms(h, state[f"model.layers.{i}.ffn_norm.weight"])
            w1 = F.linear(fn, state[f"model.layers.{i}.feed_forward.w1.weight"])
            w3 = F.linear(fn, state[f"model.layers.{i}.feed_forward.w3.weight"])
            ff = F.linear(F.silu(w1) * w3, state[f"model.layers.{i}.feed_forward.w2.weight"])
            h = h + ref_rms(ff, state[f"model.layers.{i}.post_ffn_norm.weight"])
        ref_logits = F.linear(ref_rms(h, state["model.embedding_norm.weight"]), state["model.embed_tokens.weight"])
        shrf_logits = shrf_model(ids).logits

    torch.testing.assert_close(shrf_logits, ref_logits, atol=1e-5, rtol=1e-5)


def test_shrf_native_state_transplant_to_pure_omega():
    torch.manual_seed(909)
    base_cfg = shrf_from_hf_config({
        "model_type": "lfm3",
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "intermediate_size": 24,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "use_sandwich_norm": True,
        "layer_types": ["conv", "full_attention"],
    }, layer_types="auto")
    src = SHRFForCausalLM(base_cfg)
    omega_cfg = shrf_from_hf_config({
        "model_type": "lfm3",
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "intermediate_size": 24,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "use_sandwich_norm": True,
    }, layer_types="omega")
    dst = SHRFForCausalLM(omega_cfg).eval()
    report = transplant_hf_weights(dst, src.model.state_dict())
    assert dst.model.layer_types == ("omega", "omega")
    assert report["skipped"] == []
    torch.testing.assert_close(dst.model.embed.weight, src.model.embed.weight)
    torch.testing.assert_close(dst.model.blocks[0].mlp.w1.weight, src.model.blocks[0].mlp.w1.weight)
    torch.testing.assert_close(dst.model.blocks[1].post_ln2.weight, src.model.blocks[1].post_ln2.weight)
    out = dst(torch.randint(0, 32, (2, 6)))
    assert torch.isfinite(out.logits).all()


def test_pure_python_bytelevel_bpe_and_chat_generate(tmp_path):
    from experiments.chat import generate_reply

    tok_payload = {
        "added_tokens": [
            {"id": 10, "content": "<|startoftext|>", "special": True},
            {"id": 11, "content": "<|im_start|>", "special": True},
            {"id": 12, "content": "<|im_end|>", "special": True},
        ],
        "model": {
            "type": "BPE",
            "vocab": {"h": 0, "i": 1, "hi": 2, "!": 3, "Ġ": 4, "Ċ": 5},
            "merges": [["h", "i"]],
        },
    }
    tok_dir = tmp_path / "chat_model"
    tok_dir.mkdir()
    import json as _json
    (tok_dir / "tokenizer.json").write_text(_json.dumps(tok_payload), encoding="utf-8")
    tok = UniversalTokenizer.from_pretrained(tok_dir)
    ids = tok.encode("<|im_start|>hi!<|im_end|>")
    assert ids == [11, 2, 3, 12]
    assert tok.decode(ids, skip_special_tokens=True) == "hi!"
    assert tok.decode(ids, skip_special_tokens=False) == "<|im_start|>hi!<|im_end|>"

    cfg = SHRFUniversalConfig(vocab_size=16, hidden_size=16, num_hidden_layers=2, intermediate_size=24, layer_types="omega")
    model = SHRFForCausalLM(cfg).eval()
    reply = generate_reply(model, tok, [10, 11, 2], max_new_tokens=3, temperature=0.0, stream_to_stdout=False)
    assert isinstance(reply, str)


def test_universal_tokenizer_byte_vocab_chat_and_roundtrip(tmp_path):
    tok = UniversalTokenizer(["hello", " world", "Привет"])
    tok.add_tokens(["SHRF-Omega"])
    text = "hello world SHRF-Omega Привет 🚀"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_token_id and ids[-1] == tok.eos_token_id
    assert tok.decode(ids, skip_special_tokens=True) == text

    prompt = tok.apply_chat_template([{"role": "user", "content": "Hi"}], style="chatml")
    assert "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" == prompt

    save_dir = tmp_path / "tok"
    tok.save_pretrained(save_dir)
    loaded = UniversalTokenizer.from_pretrained(save_dir)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.decode(loaded.encode(text)) == text
