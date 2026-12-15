"""Wave 2 P2 tests: end-to-end reset_mask isolation, Omega-v3/hybrid_v3 wiring,
stateful TorchScript/ONNX decode export, optional HF PreTrainedModel adapter,
and CUDA-Graph-safe RoPE cache prewarming.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch import nn

import shrf
from shrf import (
    AttentionConfig,
    AttentionLayer,
    BinaryMmapCorpus,
    BinaryMmapShardWriter,
    EpisodicBridge,
    LocalConfig,
    LocalLayer,
    SHRFDecoder,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    export_stateful_onnx,
    export_stateful_torchscript,
    fast_mode,
    make_binary_dataloader,
    omega_v3_defaults,
)
from shrf.attention import RotaryEmbedding
from shrf.decoder import resolve_layer_types
from shrf.export import (
    _StatefulDecodeWrapper,
    flatten_decoder_state,
    init_stateful_export_inputs,
)
from shrf.integration import CausalLocalMixer


def _randomize_zero_inits(module: nn.Module, seed: int = 123) -> None:
    """Populate zero-initialized taps/gates/projections so any cross-doc leak is amplified."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith(("taps", "ep_out.weight", "aq_delta.weight", "a_surprise.weight")):
                param.normal_(std=0.25, generator=gen)
            elif name.endswith("ep_rgate.bias"):
                param.fill_(1.5)
            elif name.endswith("ep_wgate.bias"):
                param.fill_(1.5)


def _build_decoder_for_kind(kind: str, *, vocab_size: int = 48, width: int = 32) -> SHRFDecoder:
    torch.manual_seed(2026)
    if kind == "omega":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=2, mlp_hidden=64, context=32,
            layer_types="omega_v2", local_lags=3, local_rank=16,
            delta_cfg={"load_balance_weight": 0.0},
        )
    elif kind == "gqa":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=2, mlp_hidden=64, context=32,
            layer_types="gqa",
            attention_cfg=AttentionConfig(d_model=width, num_heads=4, num_kv_heads=2, qk_norm=True, head_gate=True),
        )
    elif kind == "swa":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=2, mlp_hidden=64, context=32,
            layer_types="swa",
            sliding_attention_cfg=AttentionConfig(d_model=width, num_heads=4, num_kv_heads=2, window_size=5),
        )
    elif kind == "gated_local":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=2, mlp_hidden=64, context=32,
            layer_types="gated_local",
            local_cfg=LocalConfig(d_model=width, lags=4, rank=16, gated=True, include_current=False),
        )
    elif kind == "local":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=2, mlp_hidden=64, context=32,
            layer_types="local",
            local_cfg=LocalConfig(d_model=width, lags=4, rank=16, gated=False, include_current=True),
        )
    elif kind == "foundation":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=4, mlp_hidden=64, context=32,
            layer_types="foundation", local_lags=3, local_rank=16,
            attention_cfg=AttentionConfig(d_model=width, num_heads=4, num_kv_heads=2),
            sliding_attention_cfg=AttentionConfig(d_model=width, num_heads=4, num_kv_heads=2, window_size=5),
            delta_cfg={"load_balance_weight": 0.0},
        )
    elif kind == "hybrid_v3":
        dec = SHRFDecoder(
            vocab_size=vocab_size, width=width, layers=4, mlp_hidden=64, context=32,
            layer_types="hybrid_v3", local_lags=3, local_rank=16,
            attention_cfg=AttentionConfig(d_model=width, num_heads=4, num_kv_heads=2),
            delta_cfg={"load_balance_weight": 0.0},
        )
    else:
        raise ValueError(kind)
    _randomize_zero_inits(dec)
    return dec


@pytest.mark.parametrize("kind", ["omega", "gqa", "swa", "gated_local", "local", "foundation", "hybrid_v3"])
def test_p2_packed_document_exact_logits_and_grads_all_block_types(kind: str):
    dec = _build_decoder_for_kind(kind)
    dec.train()
    L_A, L_B = 7, 6
    gen = torch.Generator().manual_seed(77)
    emb_a = torch.randn(1, L_A, 32, generator=gen)
    emb_b = torch.randn(1, L_B, 32, generator=gen)
    grad_w = torch.randn(1, L_B, 48, generator=gen)

    # 1. Standalone docB forward + backward
    dec.zero_grad(set_to_none=True)
    in_b = emb_b.clone().requires_grad_(True)
    logits_b, _, _ = dec(inputs_embeds=in_b)
    (logits_b * grad_w).sum().backward()
    ref_logits = logits_b.detach().clone()
    ref_in_grad = in_b.grad.detach().clone()
    ref_param_grads = {
        name: (None if p.grad is None else p.grad.detach().clone())
        for name, p in dec.named_parameters()
    }

    # 2. Packed [docA, docB] with reset_mask marking start of docB
    dec.zero_grad(set_to_none=True)
    in_ab = torch.cat((emb_a, emb_b), dim=1).requires_grad_(True)
    reset_mask = torch.zeros((1, L_A + L_B), dtype=torch.bool)
    reset_mask[0, L_A] = True
    logits_ab, _, _ = dec(inputs_embeds=in_ab, reset_mask=reset_mask)
    (logits_ab[:, L_A:] * grad_w).sum().backward()

    torch.testing.assert_close(logits_ab[:, L_A:].detach(), ref_logits, atol=1e-5, rtol=1e-5)
    # Zero gradient leakage from docB back into docA
    torch.testing.assert_close(in_ab.grad[:, :L_A], torch.zeros_like(emb_a), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(in_ab.grad[:, L_A:], ref_in_grad, atol=1e-5, rtol=1e-5)
    for name, p in dec.named_parameters():
        ref_g = ref_param_grads[name]
        if ref_g is None:
            assert p.grad is None or float(p.grad.abs().max()) < 1e-6, f"Unexpected grad on {name}"
        else:
            assert p.grad is not None, f"Missing grad on {name}"
            torch.testing.assert_close(p.grad, ref_g, atol=1e-5, rtol=1e-5)

    # 3. Verify checkpoint_blocks=True matches as well
    dec.zero_grad(set_to_none=True)
    in_ab_ck = torch.cat((emb_a, emb_b), dim=1).requires_grad_(True)
    logits_ck, _, _ = dec(inputs_embeds=in_ab_ck, reset_mask=reset_mask, checkpoint_blocks=True)
    (logits_ck[:, L_A:] * grad_w).sum().backward()
    torch.testing.assert_close(logits_ck[:, L_A:].detach(), ref_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(in_ab_ck.grad[:, :L_A], torch.zeros_like(emb_a), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(in_ab_ck.grad[:, L_A:], ref_in_grad, atol=1e-5, rtol=1e-5)

    # 4. Heterogeneous batch (B=2 with different reset indices per row)
    dec.eval()
    ids_b2 = torch.randint(0, 48, (2, 13))
    rm_b2 = torch.zeros((2, 13), dtype=torch.bool)
    rm_b2[0, 5] = True  # Row 0 docB starts at 5
    rm_b2[1, 8] = True  # Row 1 docB starts at 8
    with torch.no_grad():
        out_b2, _, _ = dec(ids_b2, reset_mask=rm_b2)
        out_r0_b, _, _ = dec(ids_b2[0:1, 5:])
        out_r1_b, _, _ = dec(ids_b2[1:2, 8:])
    torch.testing.assert_close(out_b2[0:1, 5:], out_r0_b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_b2[1:2, 8:], out_r1_b, atol=1e-5, rtol=1e-5)


def test_p2_reset_mask_streaming_chunks_single_step_and_valid_mask():
    torch.manual_seed(2027)
    dec = _build_decoder_for_kind("foundation").eval()
    ids_a = torch.randint(0, 48, (2, 7))
    ids_b = torch.randint(0, 48, (2, 6))
    ids_c = torch.randint(0, 48, (2, 4))

    with torch.no_grad():
        # Reference: standalone [ids_b, ids_c]
        ref_bc, _, _ = dec(torch.cat((ids_b, ids_c), dim=1))

        # Streaming chunk 1 (docA) -> chunk 2 (docB with reset at t=0) -> chunk 3 (continuation, no reset)
        cache = dec.new_cache(2)
        dec(ids_a, cache)
        rm_b = torch.zeros((2, 6), dtype=torch.bool)
        rm_b[:, 0] = True
        out_b, _, _ = dec(ids_b, cache, reset_mask=rm_b)
        out_c, _, _ = dec(ids_c, cache)
        torch.testing.assert_close(torch.cat((out_b, out_c), dim=1), ref_bc, atol=1e-5, rtol=1e-5)

        # Single-token (T=1) streaming with reset_mask=True on token 0 of docB
        cache_t1 = dec.new_cache(2)
        dec(ids_a, cache_t1)
        seq_bc = torch.cat((ids_b, ids_c), dim=1)
        step_outs = []
        for t in range(seq_bc.shape[1]):
            rm_t = torch.full((2, 1), t == 0, dtype=torch.bool) if t == 0 else None
            o_t, _, _ = dec(seq_bc[:, t : t + 1], cache_t1, reset_mask=rm_t)
            step_outs.append(o_t)
        torch.testing.assert_close(torch.cat(step_outs, dim=1), ref_bc, atol=1e-5, rtol=1e-5)

        # Prefill with chunk_size < seq_len and reset_mask crossing chunk boundaries
        packed = torch.cat((ids_a, ids_b), dim=1)
        rm_packed = torch.zeros_like(packed, dtype=torch.bool)
        rm_packed[:, 7] = True
        last_prefill, cache_pf = dec.prefill(packed, reset_mask=rm_packed, chunk_size=4)
        out_cont, _, _ = dec(ids_c, cache_pf)
        torch.testing.assert_close(last_prefill, ref_bc[:, 5:6], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_cont, ref_bc[:, 6:], atol=1e-5, rtol=1e-5)

        # Combined valid_mask + reset_mask across AttentionLayer (GQA & SWA), LocalLayer, CausalLocalMixer
        gqa = AttentionLayer(AttentionConfig(d_model=16, num_heads=4, num_kv_heads=2)).eval()
        swa = AttentionLayer(AttentionConfig(d_model=16, num_heads=4, num_kv_heads=2, window_size=4)).eval()
        loc = LocalLayer(LocalConfig(d_model=16, lags=3, rank=8, gated=True)).eval()
        cmix = CausalLocalMixer(16, lags=3, rank=8).eval()
        _randomize_zero_inits(loc)
        _randomize_zero_inits(cmix)

        x = torch.randn(2, 9, 16)
        vm = torch.tensor([
            [True, True, True, True, True, True, True, False, False],
            [False, True, True, True, True, True, True, True, False],
        ], dtype=torch.bool)
        rm = torch.zeros((2, 9), dtype=torch.bool)
        rm[0, 3] = True  # row 0 docB = indices 3,4,5,6
        rm[1, 4] = True  # row 1 docB = indices 4,5,6,7

        for layer in (gqa, swa, loc, cmix):
            y_all, st_all = layer(x, valid_mask=vm, reset_mask=rm)
            y_r0_ref, _ = layer(x[0:1, 3:7])
            y_r1_ref, _ = layer(x[1:2, 4:8])
            torch.testing.assert_close(y_all[0:1, 3:7], y_r0_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(y_all[1:2, 4:8], y_r1_ref, atol=1e-5, rtol=1e-5)
            # Continuation step after masked reset must also match standalone continuation!
            x_next = torch.randn(2, 2, 16)
            y_cont, _ = layer(x_next, st_all)
            y_r0_full, _ = layer(torch.cat((x[0:1, 3:7], x_next[0:1]), dim=1))
            y_r1_full, _ = layer(torch.cat((x[1:2, 4:8], x_next[1:2]), dim=1))
            torch.testing.assert_close(y_cont[0:1], y_r0_full[:, 4:], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(y_cont[1:2], y_r1_full[:, 4:], atol=1e-5, rtol=1e-5)


def test_p2_reset_mask_episodic_bridge_isolation_and_carry():
    torch.manual_seed(2028)
    bridge = EpisodicBridge(width=16, ep_dim=8, top_k=2, write_threshold=0.5, block_size=4)
    _randomize_zero_inits(bridge)

    # Pack docA (len 6) + docB (len 8) across multiple block_size=4 chunks!
    h_a = torch.randn(1, 6, 16)
    h_b = torch.randn(1, 8, 16)
    gw = torch.randn(1, 8, 16)

    bridge.train()
    bridge.zero_grad(set_to_none=True)
    in_b = h_b.clone().requires_grad_(True)
    out_b = bridge(in_b, episodic_capacity=8)
    (out_b * gw).sum().backward()
    ref_out = out_b.detach().clone()
    ref_in_grad = in_b.grad.detach().clone()

    bridge.zero_grad(set_to_none=True)
    in_ab = torch.cat((h_a, h_b), dim=1).requires_grad_(True)
    rm = torch.zeros((1, 14), dtype=torch.bool)
    rm[0, 6] = True
    out_ab = bridge(in_ab, reset_mask=rm, episodic_capacity=8)
    (out_ab[:, 6:] * gw).sum().backward()

    torch.testing.assert_close(out_ab[:, 6:].detach(), ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(in_ab.grad[:, :6], torch.zeros_like(h_a), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(in_ab.grad[:, 6:], ref_in_grad, atol=1e-5, rtol=1e-5)

    # Full decoder with episodic_retrieval=True streaming write_back + reset_mask
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=32, context=16,
        layer_types=["omega", "gqa"],
        attention_cfg=AttentionConfig(d_model=16, num_heads=2, num_kv_heads=2),
        episodic_retrieval=True, episodic_capacity=16,
        delta_cfg={"load_balance_weight": 0.0},
    ).eval()
    _randomize_zero_inits(dec)
    ids_a = torch.randint(0, 32, (1, 5))
    ids_b = torch.randint(0, 32, (1, 5))
    with torch.no_grad():
        cache = dec.new_cache(1)
        dec(ids_a, cache)
        assert cache.row_episodic is not None and len(cache.row_episodic[0]) > 0
        rm_b = torch.zeros((1, 5), dtype=torch.bool)
        rm_b[0, 0] = True
        out_stream_b, _, _ = dec(ids_b, cache, reset_mask=rm_b)
        out_fresh_b, _, _ = dec(ids_b, dec.new_cache(1))
    torch.testing.assert_close(out_stream_b, out_fresh_b, atol=1e-5, rtol=1e-5)


def test_p2_reset_mask_validation_and_binary_mmap_corpus_integration(tmp_path):
    dec = _build_decoder_for_kind("gqa").eval()
    ids = torch.randint(0, 48, (2, 6))
    with pytest.raises(ValueError, match="reset_mask"):
        dec(ids, reset_mask=torch.zeros((2, 5), dtype=torch.bool))

    classic = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=32, context=16, memory_mode="shrf").eval()
    with pytest.raises(ValueError, match="reset_mask"):
        classic(torch.randint(0, 32, (1, 4)), reset_mask=torch.zeros((1, 4), dtype=torch.bool))

    # End-to-end BinaryMmapShardWriter -> BinaryMmapCorpus -> SHRFDecoder(..., reset_mask=...)
    shard_dir = tmp_path / "packed_shards"
    doc1 = [1, 2, 3, 4, 5, 6]
    doc2 = [10, 11, 12, 13, 14, 15]
    with BinaryMmapShardWriter(shard_dir, vocab_size=48, append_eos=False) as writer:
        writer.add_document(doc1)
        writer.add_document(doc2)
    with BinaryMmapCorpus(shard_dir, seq_len=12, shuffle=False) as corpus:
        inp, _lbl, rst = corpus.next_batch(1)
    assert rst[0, 0].item() is True and rst[0, 6].item() is True
    assert not bool(rst[0, 1:6].any()) and not bool(rst[0, 7:].any())
    with torch.no_grad():
        logits_packed, _, _ = dec(inp, reset_mask=rst)
        logits_doc2, _, _ = dec(inp[:, 6:])
    torch.testing.assert_close(logits_packed[:, 6:], logits_doc2, atol=1e-5, rtol=1e-5)


def test_p2_omega_v3_defaults_hybrid_v3_and_public_exports():
    # Verify all required public exports in shrf.__init__
    for name in (
        "BinaryMmapCorpus",
        "BinaryMmapShardWriter",
        "make_binary_dataloader",
        "omega_v3_defaults",
        "export_stateful_torchscript",
        "export_stateful_onnx",
        "SHRFHFConfig",
        "SHRFHFForCausalLM",
    ):
        assert name in shrf.__all__, f"{name} missing from shrf.__all__"
        assert hasattr(shrf, name), f"{name} missing from shrf namespace"
    assert shrf.BinaryMmapCorpus is BinaryMmapCorpus
    assert shrf.BinaryMmapShardWriter is BinaryMmapShardWriter
    assert shrf.make_binary_dataloader is make_binary_dataloader
    assert shrf.omega_v3_defaults is omega_v3_defaults
    assert shrf.export_stateful_torchscript is export_stateful_torchscript
    assert shrf.export_stateful_onnx is export_stateful_onnx

    # Verify upgraded omega_v3_defaults across widths
    for width, exp_rk, exp_dv, exp_sh, exp_ah in [
        (512, 64, 64, 4, 2),
        (256, 64, 64, 2, 1),
        (128, 32, 32, 2, 1),
        (64, 16, 16, 2, 1),
        (32, 12, 16, 2, 1),
    ]:
        d = omega_v3_defaults(width)
        assert d["beta_scale"] == 2.0
        assert d["prior_surprise"] is True
        assert d["write_lag"] == 0
        assert d["r_key"] == exp_rk and d["d_value"] == exp_dv
        assert d["sem_heads"] == exp_sh and d["assoc_heads"] == exp_ah
        assert d["assoc_slots"] == 4 and d["assoc_top_k"] == 2
        assert d["use_rope"] is True and d["use_short_conv"] is True
        assert d["use_output_norm"] is True and d["use_output_gate"] is True

    # Verify hybrid_v3 3:1 preset in resolve_layer_types and SHRFDecoder
    assert resolve_layer_types("hybrid_v3", 4) == ("omega", "omega", "omega", "gqa")
    assert resolve_layer_types("hybrid_v3", 8) == (
        "omega", "omega", "omega", "gqa", "omega", "omega", "omega", "gqa",
    )
    assert resolve_layer_types("hybrid_v3", 1) == ("omega",)

    dec = SHRFDecoder(
        vocab_size=64, width=128, layers=4, mlp_hidden=256, context=32,
        layer_types="hybrid_v3",
    )
    assert dec.layer_types == ("omega", "omega", "omega", "gqa")
    for idx in (0, 1, 2):
        cfg = dec.blocks[idx].mem.cfg
        assert cfg.beta_scale == 2.0
        assert cfg.prior_surprise is True
        assert cfg.write_lag == 0
        assert cfg.r_key == 32 and cfg.d_value == 32
        assert cfg.sem_heads == 2 and cfg.assoc_heads == 1
        assert cfg.assoc_slots == 4 and cfg.assoc_top_k == 2
        assert cfg.use_rope and cfg.use_short_conv and cfg.use_output_norm and cfg.use_output_gate
    assert isinstance(dec.blocks[3].mem, AttentionLayer)
    assert dec.blocks[3].mem.cfg.window_size is None


@pytest.mark.parametrize(
    "preset,extra_cfg",
    [
        ("omega_v2", {}),
        ("omega_v3", {}),
        ("gqa", {}),
        ("swa", {"sliding_window": 5}),
        ("local", {}),
        ("gated_local", {}),
        ("hybrid_v3", {}),
        ("lfm_hybrid", {"sliding_window": 5}),
    ],
)
def test_p2_stateful_torchscript_10_step_parity_all_architectures(tmp_path, preset: str, extra_cfg: dict[str, Any]):
    torch.manual_seed(2030)
    cfg = SHRFUniversalConfig(
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=4 if preset in ("hybrid_v3", "lfm_hybrid") else 2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=preset,
        eos_token_id=None,
        **extra_cfg,
    )
    model = SHRFForCausalLM(cfg).eval()
    _randomize_zero_inits(model)

    ts_path = export_stateful_torchscript(model, tmp_path / f"stateful_{preset}.pt", seq_len=1)
    loaded = torch.jit.load(str(ts_path))

    prompt = torch.tensor([[3, 17, 9, 25]], dtype=torch.long)
    steps = 10

    # Reference via SHRFForCausalLM.generate (exact greedy decode)
    gen_ref = model.generate(prompt, max_new_tokens=steps, temperature=0.0, eos_token_id=[], fast=True)

    # Eager step-by-step reference logits
    with torch.no_grad():
        ref_cache = model.model.new_cache(1)
        ref_step_logits = []
        for t in range(prompt.shape[1]):
            l_p, _, _ = model.model(prompt[:, t : t + 1], ref_cache)
        tok_ref = l_p[:, -1].argmax(dim=-1, keepdim=True)
        ref_step_logits.append(l_p[:, -1:])
        for _ in range(steps - 1):
            l_s, _, _ = model.model(tok_ref, ref_cache)
            ref_step_logits.append(l_s)
            tok_ref = l_s[:, -1].argmax(dim=-1, keepdim=True)

        # Exported TorchScript module starting from flat zero state
        flat_state = init_stateful_export_inputs(model, batch_size=1)
        for t in range(prompt.shape[1]):
            res = loaded(prompt[:, t : t + 1], *flat_state)
            l_ts, flat_state = res[0], res[1:]
        generated = [int(l_ts[:, -1].argmax(dim=-1).item())]
        torch.testing.assert_close(l_ts, ref_step_logits[0], atol=1e-5, rtol=1e-5)
        for step_idx in range(1, steps):
            next_in = torch.tensor([[generated[-1]]], dtype=torch.long)
            res = loaded(next_in, *flat_state)
            l_ts, flat_state = res[0], res[1:]
            torch.testing.assert_close(l_ts, ref_step_logits[step_idx], atol=1e-5, rtol=1e-5)
            generated.append(int(l_ts[:, -1].argmax(dim=-1).item()))

    assert generated == gen_ref[0, prompt.shape[1] :].tolist()

    # Also verify prefill -> flatten_decoder_state -> TorchScript decode handoff & B=2 dynamic batch
    with torch.no_grad():
        prompt_b2 = torch.randint(0, 48, (2, 4))
        logits_pf, cache_pf = model.model.prefill(prompt_b2)
        flat_b2 = flatten_decoder_state(model, cache_pf)
        tok_b2 = logits_pf[:, -1].argmax(dim=-1, keepdim=True)
        ref_next, _, _ = model.model(tok_b2, cache_pf)
        ts_out = loaded(tok_b2, *flat_b2)
        torch.testing.assert_close(ts_out[0], ref_next, atol=1e-5, rtol=1e-5)


def test_p2_stateful_onnx_export_and_validation(tmp_path):
    torch.manual_seed(2031)
    cfg = SHRFUniversalConfig(
        vocab_size=48, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["omega", "gqa"],
    )
    model = SHRFForCausalLM(cfg).eval()
    wrapper = _StatefulDecodeWrapper(model.model).eval()
    flat = init_stateful_export_inputs(model, batch_size=2)
    ids = torch.randint(0, 48, (2, 1))
    with torch.no_grad():
        out_w = wrapper(ids, *flat)
        ref_l, _, _ = model.model(ids)
    torch.testing.assert_close(out_w[0], ref_l, atol=1e-5, rtol=1e-5)

    onnx_path = tmp_path / "stateful.onnx"
    if importlib.util.find_spec("onnx") is not None:
        export_stateful_onnx(model, onnx_path, seq_len=1)
        assert onnx_path.is_file() and onnx_path.stat().st_size > 0
    else:
        with pytest.raises(RuntimeError, match="pip install onnx"):
            export_stateful_onnx(model, onnx_path, seq_len=1)

    classic = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=32, context=16, memory_mode="shrf").eval()
    with pytest.raises(ValueError, match="Stateful decode export"):
        export_stateful_torchscript(classic, tmp_path / "classic.pt")


def test_p2_hf_adapter_zero_dep_fallback_and_mock_transformers():
    import shrf.hf_adapter as hf_adapter

    # 1. Zero-dependency fallback when transformers is not installed
    if importlib.util.find_spec("transformers") is None:
        assert hf_adapter.HAS_TRANSFORMERS is False
        with pytest.raises(ImportError, match="pip install transformers"):
            hf_adapter.SHRFHFConfig()
        with pytest.raises(ImportError, match="pip install transformers"):
            hf_adapter.SHRFHFForCausalLM(None)
        with pytest.raises(ImportError, match="pip install transformers"):
            hf_adapter.register_hf_auto_classes()

    # 2. Full structural & functional verification with a mock `transformers` module
    saved_modules = {
        k: sys.modules.get(k)
        for k in ("transformers", "transformers.modeling_outputs", "transformers.generation")
    }
    try:
        reg_configs: dict[str, type] = {}
        reg_models: dict[type, type] = {}

        class MockPreTrainedConfig:
            model_type = ""

            def __init__(self, **kwargs: Any):
                self.use_return_dict = kwargs.pop("use_return_dict", True)
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class MockGenerationMixin:
            def can_generate(self) -> bool:
                return True

        class MockPreTrainedModel(nn.Module):
            def __init__(self, config: Any):
                super().__init__()
                self.config = config

            def post_init(self) -> None:
                self.apply(self._init_weights)

            def _init_weights(self, module: nn.Module) -> None:
                raise AssertionError("SHRFHFForCausalLM._init_weights must override default init")

        class MockAutoConfig:
            @staticmethod
            def register(model_type: str, config_cls: type, exist_ok: bool = False) -> None:
                del exist_ok
                reg_configs[model_type] = config_cls

        class MockAutoModelForCausalLM:
            @staticmethod
            def register(config_cls: type, model_cls: type, exist_ok: bool = False) -> None:
                del exist_ok
                reg_models[config_cls] = model_cls

        @dataclass
        class MockCausalLMOutputWithPast:
            loss: torch.Tensor | None = None
            logits: torch.Tensor | None = None
            past_key_values: Any = None
            hidden_states: tuple[torch.Tensor, ...] | None = None

        mock_tf = types.ModuleType("transformers")
        mock_tf.PreTrainedConfig = MockPreTrainedConfig
        mock_tf.PreTrainedModel = MockPreTrainedModel
        mock_tf.GenerationMixin = MockGenerationMixin
        mock_tf.AutoConfig = MockAutoConfig
        mock_tf.AutoModelForCausalLM = MockAutoModelForCausalLM

        mock_outputs = types.ModuleType("transformers.modeling_outputs")
        mock_outputs.CausalLMOutputWithPast = MockCausalLMOutputWithPast

        mock_gen = types.ModuleType("transformers.generation")
        mock_gen.GenerationMixin = MockGenerationMixin

        sys.modules["transformers"] = mock_tf
        sys.modules["transformers.modeling_outputs"] = mock_outputs
        sys.modules["transformers.generation"] = mock_gen

        reloaded = importlib.reload(hf_adapter)
        assert reloaded.HAS_TRANSFORMERS is True
        assert issubclass(reloaded.SHRFHFConfig, MockPreTrainedConfig)
        assert issubclass(reloaded.SHRFHFForCausalLM, MockPreTrainedModel)
        assert issubclass(reloaded.SHRFHFForCausalLM, MockGenerationMixin)

        reloaded.register_hf_auto_classes()
        assert reg_configs["shrf"] is reloaded.SHRFHFConfig
        assert reg_models[reloaded.SHRFHFConfig] is reloaded.SHRFHFForCausalLM

        # Config roundtrip & SHRFForCausalLM weight/logit parity
        torch.manual_seed(2040)
        ucfg = SHRFUniversalConfig(
            vocab_size=48, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            num_attention_heads=4, num_key_value_heads=2, layer_types=["omega", "gqa"],
        )
        native = SHRFForCausalLM(ucfg).eval()
        hf_model = reloaded.SHRFHFForCausalLM.from_shrf(native).eval()

        ids = torch.randint(0, 48, (2, 7))
        rm = torch.zeros((2, 7), dtype=torch.bool)
        rm[:, 4] = True
        with torch.no_grad():
            ref_logits = native(ids).logits
            hf_out = hf_model(ids, labels=ids, use_cache=True, output_hidden_states=True)
            hf_out_rst = hf_model(ids, labels=ids, reset_mask=rm, use_cache=False)
        torch.testing.assert_close(hf_out.logits, ref_logits, atol=1e-5, rtol=1e-5)
        assert hf_out.loss is not None and torch.isfinite(hf_out.loss)
        assert hf_out_rst.loss is not None and torch.isfinite(hf_out_rst.loss)
        assert hf_out.past_key_values is not None and len(hf_out.past_key_values) == 2
        assert hf_out.hidden_states is not None and hf_out.hidden_states[0].shape == (2, 7, 32)

        # prepare_inputs_for_generation & _reorder_cache (beam search)
        attn_m = torch.ones((2, 8), dtype=torch.long)
        prep = hf_model.prepare_inputs_for_generation(
            torch.cat((ids, ids[:, :1]), dim=1),
            past_key_values=hf_out.past_key_values,
            attention_mask=attn_m,
        )
        assert prep["input_ids"].shape == (2, 1)
        assert prep["attention_mask"].shape == (2, 1)
        reordered = hf_model._reorder_cache(hf_out.past_key_values, torch.tensor([1, 0, 1]))
        assert reordered._batch_size() == 3

        # resize_token_embeddings, gradient checkpointing, and to_shrf roundtrip
        hf_model.resize_token_embeddings(50, pad_to_multiple_of=8)
        assert hf_model.config.vocab_size == 56 and hf_model.get_input_embeddings().num_embeddings == 56
        hf_model.train()
        hf_model._set_gradient_checkpointing(True)
        out_ckpt = hf_model(ids, labels=ids, use_cache=False)
        out_ckpt.loss.backward()
        assert hf_model.get_input_embeddings().weight.grad is not None

        back = hf_model.eval().to_shrf().eval()
        with torch.no_grad():
            torch.testing.assert_close(back(ids).logits, hf_model(ids).logits, atol=1e-5, rtol=1e-5)
    finally:
        for k, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        importlib.reload(hf_adapter)


def test_p2_rope_prewarm_cache_and_cuda_graph_capture():
    # CPU API & validation checks
    for layout in ("interleaved", "half", "half_zerotail"):
        rope = RotaryEmbedding(head_dim=16, partial_factor=0.5, layout=layout)
        cos_tbl, sin_tbl = rope.prewarm_cache(128, device="cpu")
        assert cos_tbl.shape[0] >= 128 and sin_tbl.shape == cos_tbl.shape
        assert not cos_tbl.is_inference()
    with pytest.raises(ValueError, match="max_len"):
        RotaryEmbedding(16).prewarm_cache(0)

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CUDA Graph capture verification")

    # Real CUDA Graph capture for RotaryEmbedding.apply under BOTH fast_mode(False) and fast_mode(True)
    device = torch.device("cuda")
    torch.manual_seed(2050)
    for layout in ("interleaved", "half"):
        for fast in (False, True):
            rope = RotaryEmbedding(head_dim=32, partial_factor=1.0, layout=layout).to(device)
            rope.prewarm_cache(64, device=device)

            static_q = torch.randn(1, 4, 1, 32, device=device)
            static_k = torch.randn(1, 2, 1, 32, device=device)
            static_pos = torch.zeros((1, 1), device=device, dtype=torch.long)

            # Warmup on side stream before CUDA Graph capture
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), fast_mode(fast):
                for _ in range(3):
                    rope.apply(static_q, static_k, static_pos)
            torch.cuda.current_stream(device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), fast_mode(fast):
                out_q, out_k = rope.apply(static_q, static_k, static_pos)

            # Replay across 16 positions updating static_pos in-place, verify exact parity with eager
            for step in range(16):
                static_pos.fill_(step)
                graph.replay()
                with fast_mode(False):
                    ref_q, ref_k = rope.apply(static_q, static_k, static_pos)
                torch.testing.assert_close(out_q, ref_q, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(out_k, ref_k, atol=1e-6, rtol=1e-6)
