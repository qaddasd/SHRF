"""Comprehensive P0/P1/perf regression suite covering all 5 audit directions at realistic scales."""
from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
import time
import types
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from shrf import (
    AttentionConfig,
    EpisodicTier,
    RecurrentCache,
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    fast_mode,
    shrf_from_hf_config,
)
from shrf.convert import _warmstart_delta_from_conv
from shrf.decoder import (
    EpisodicBridge,
    chunked_cross_entropy,
    chunked_kl_divergence,
    omega_v2_defaults,
)
from shrf.export import export_gguf, read_gguf
from shrf.integration import RMSNorm, SwiGLUMoE, optimizer_param_groups
from shrf.multimodal import UniversalInputAdapter, UniversalModalityConfig
from shrf.rust_backend import (
    RustBpeTokenizer,
    RustDecoderEngine,
    RustEpisodicTier,
    _default_library_path,
    native_episodic_distances,
)
from shrf.tokenizer import UniversalTokenizer, _ByteLevelBPEBackend, _bytes_to_unicode
from shrf.tools import generate_with_tools, safe_eval_math


def _workspace_release_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "rust" / "shrf-core" / "target" / "release"


def _workspace_dll() -> Path:
    name = {"win32": "shrf_core.dll", "darwin": "libshrf_core.dylib"}.get(sys.platform, "libshrf_core.so")
    cand = _workspace_release_dir() / name
    if not cand.is_file():
        cand = _default_library_path()
    if not cand.is_file():
        pytest.skip("Rust shrf_core cdylib not built")
    return cand


def _workspace_cli() -> Path:
    name = "shrf-cli.exe" if sys.platform == "win32" else "shrf-cli"
    cand = _workspace_release_dir() / name
    if not cand.is_file():
        pytest.skip("Rust shrf-cli binary not built")
    return cand


# =============================================================================
# P0-1: FP16 Gradient Underflow & GradScaler Overflow in Chunked CE & KL
# =============================================================================


def test_p0_1_chunked_ce_and_kl_fp16_no_underflow_and_gradscaler_safe():
    """Large vocab + long sequence FP16 CE & KL must match FP32 grads and survive GradScaler=65536."""
    torch.manual_seed(1101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = 32000 if device.type == "cuda" else 16384
    n_tok = 2048 if device.type == "cuda" else 1024
    dim = 64

    # 1. Native FP16 CE (directly exercises FP16 backward GEMM even on non-TC GPUs and CPU!)
    h_ref = (torch.randn(1, n_tok, dim, device=device) * 0.2).requires_grad_(True)
    w_ref = (torch.randn(vocab, dim, device=device) * 0.05).requires_grad_(True)
    targets = torch.randint(0, vocab, (1, n_tok), device=device)

    logits_ref = F.linear(h_ref, w_ref).float()
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, vocab), targets.reshape(-1))
    loss_ref.backward()

    h_f16 = h_ref.detach().half().requires_grad_(True)
    w_f16 = w_ref.detach().half().requires_grad_(True)
    loss_f16 = chunked_cross_entropy(h_f16, w_f16, targets, chunk_tokens=256)
    loss_f16.backward()

    assert torch.isfinite(loss_f16)
    assert torch.isfinite(h_f16.grad).all() and torch.isfinite(w_f16.grad).all()
    cos_h = float(F.cosine_similarity(h_f16.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0))
    rel_h = float((h_f16.grad.float() - h_ref.grad.float()).norm() / h_ref.grad.float().norm().clamp_min(1e-8))
    cos_w = float(F.cosine_similarity(w_f16.grad.float().flatten(), w_ref.grad.float().flatten(), dim=0))
    rel_w = float((w_f16.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm().clamp_min(1e-8))
    assert cos_h >= 0.9995, f"FP16 chunked CE grad_h underflow: cos={cos_h:.6f}, rel={rel_h:.4e}"
    assert rel_h <= 2e-2, f"FP16 chunked CE grad_h rel_err too high: {rel_h:.4e}"
    assert cos_w >= 0.9995, f"FP16 chunked CE grad_w underflow: cos={cos_w:.6f}, rel={rel_w:.4e}"
    assert rel_w <= 2e-2, f"FP16 chunked CE grad_w rel_err too high: {rel_w:.4e}"

    # 2. GradScaler = 65536 at N = 1 (previously overflowed FP16 dlogits to Inf/NaN on ALL GPUs!)
    h1 = (torch.randn(1, 1, dim, device=device, dtype=torch.float16) * 0.2).requires_grad_(True)
    w1 = (torch.randn(vocab, dim, device=device, dtype=torch.float16) * 0.05).requires_grad_(True)
    t1 = torch.randint(0, vocab, (1, 1), device=device)
    loss_scaled = chunked_cross_entropy(h1, w1, t1, chunk_tokens=64) * 65536.0
    loss_scaled.backward()
    assert torch.isfinite(h1.grad).all(), "GradScaler=65536 N=1 overflowed grad_h to Inf/NaN!"
    assert torch.isfinite(w1.grad).all(), "GradScaler=65536 N=1 overflowed grad_w to Inf/NaN!"
    assert float(h1.grad.abs().max()) > 0.0

    # 3. Native FP16 chunked_kl_divergence (T=2.0, large vocab)
    kl_n = 1024 if device.type == "cuda" else 512
    sh_ref = (torch.randn(1, kl_n, dim, device=device) * 0.2).requires_grad_(True)
    sw_ref = (torch.randn(vocab, dim, device=device) * 0.05).requires_grad_(True)
    th = torch.randn(1, kl_n, dim, device=device) * 0.2
    tw = torch.randn(vocab, dim, device=device) * 0.05

    s_logp = F.log_softmax(F.linear(sh_ref, sw_ref).float() / 2.0, dim=-1).reshape(-1, vocab)
    t_prob = F.softmax(F.linear(th, tw).float() / 2.0, dim=-1).reshape(-1, vocab)
    kl_ref = F.kl_div(s_logp, t_prob, reduction="batchmean") * 4.0
    kl_ref.backward()

    sh_16 = sh_ref.detach().half().requires_grad_(True)
    sw_16 = sw_ref.detach().half().requires_grad_(True)
    kl_16 = chunked_kl_divergence(
        sh_16, sw_16, th.half(), tw.half(), temperature=2.0, chunk_tokens=128,
    )
    # Use GradScaler-like scale so FP16 grad storage avoids IEEE-754 subnormal rounding floor
    # (at V=32k, N=1024, T=2.0, unscaled |grad| ~ 4e-7 is FP16 subnormal -> ~3.5% quantization floor).
    kl_scale = 1024.0
    (kl_16 * kl_scale).backward()

    assert torch.isfinite(kl_16) and torch.isfinite(sh_16.grad).all() and torch.isfinite(sw_16.grad).all()
    sh_16_unscaled = sh_16.grad.float() / kl_scale
    cos_kl = float(F.cosine_similarity(sh_16_unscaled.flatten(), sh_ref.grad.float().flatten(), dim=0))
    rel_kl = float((sh_16_unscaled - sh_ref.grad.float()).norm() / sh_ref.grad.float().norm().clamp_min(1e-8))
    assert cos_kl >= 0.9998, f"FP16 chunked KL grad_h underflow: cos={cos_kl:.6f}, rel={rel_kl:.4e}"
    assert rel_kl <= 1.5e-2, f"FP16 chunked KL grad_h rel_err too high: {rel_kl:.4e}"

    # Also verify unscaled FP16 KL matches the exact FP16-quantized oracle (no collapse to rel_err ~ 1.0)!
    sh_16u = sh_ref.detach().half().requires_grad_(True)
    sw_16u = sw_ref.detach().half().requires_grad_(True)
    kl_16u = chunked_kl_divergence(
        sh_16u, sw_16u, th.half(), tw.half(), temperature=2.0, chunk_tokens=128,
    )
    kl_16u.backward()
    ref_f16_floor = sh_ref.grad.detach().half().float()
    rel_vs_floor = float((sh_16u.grad.float() - ref_f16_floor).norm() / ref_f16_floor.norm().clamp_min(1e-8))
    assert rel_vs_floor <= 5e-3, f"Unscaled FP16 KL drifted from FP16 oracle floor: rel={rel_vs_floor:.4e}"


# =============================================================================
# P0-2: Checkpoint-Safe Aux-Loss-Free Routing (Delta + SwiGLUMoE + Zero-Center)
# =============================================================================


def test_p0_2_delta_aux_loss_free_checkpoint_parity_two_call_and_no_grad():
    from shrf._stream import defer_aux_free_updates

    torch.manual_seed(1102)
    dcfg = {
        "sem_heads": 4,
        "assoc_heads": 2,
        "assoc_slots": 6,
        "assoc_top_k": 2,
        "r_key": 16,
        "d_value": 16,
        "aux_loss_free_balance": True,
        "aux_free_bias_lr": 0.1,
        "load_balance_weight": 0.01,
    }
    dec_ref = SHRFDecoder(
        vocab_size=64, width=64, layers=2, mlp_hidden=128, context=64,
        layer_types="omega", delta_cfg=dcfg,
    ).train()
    dec_ck = SHRFDecoder(
        vocab_size=64, width=64, layers=2, mlp_hidden=128, context=64,
        layer_types="omega", delta_cfg=dcfg,
    ).train()
    dec_ck.load_state_dict(dec_ref.state_dict())
    ids = torch.randint(0, 64, (2, 64))

    # 1. train() + torch.no_grad() MUST NOT mutate a_rbias
    before_ng = dec_ref.blocks[0].mem.a_rbias.detach().clone()
    with torch.no_grad():
        dec_ref(ids)
    assert torch.equal(dec_ref.blocks[0].mem.a_rbias, before_ng), "a_rbias mutated under torch.no_grad()!"

    # 2. checkpoint_blocks=False vs True exact forward, gradient, and post-backward a_rbias parity
    l_ref, _, aux_ref = dec_ref(ids, checkpoint_blocks=False)
    assert float(aux_ref) == 0.0
    (l_ref.square().mean() + aux_ref).backward()
    rb_ref = dec_ref.blocks[0].mem.a_rbias.detach().clone()
    g_ref = {n: p.grad.detach().clone() for n, p in dec_ref.named_parameters() if p.grad is not None}

    l_ck, _, aux_ck = dec_ck(ids, checkpoint_blocks=True)
    assert float(aux_ck) == 0.0
    (l_ck.square().mean() + aux_ck).backward()
    rb_ck = dec_ck.blocks[0].mem.a_rbias.detach().clone()
    g_ck = {n: p.grad.detach().clone() for n, p in dec_ck.named_parameters() if p.grad is not None}

    torch.testing.assert_close(l_ref, l_ck, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rb_ref, rb_ck, atol=1e-6, rtol=1e-6)
    assert float(rb_ck.mean(dim=-1).abs().max()) < 1e-5, "a_rbias is not zero-centered!"
    for n, gr in g_ref.items():
        assert n in g_ck, f"Missing grad {n} under checkpoint_blocks=True"
        torch.testing.assert_close(gr, g_ck[n], atol=1e-5, rtol=1e-5)

    # 3. 2-call same autograd graph must NOT raise version-counter RuntimeError
    layer = dec_ref.blocks[0].mem
    x1 = torch.randn(2, 16, 64, requires_grad=True)
    x2 = torch.randn(2, 16, 64, requires_grad=True)
    y1, _ = layer(x1)
    y2, _ = layer(x2)
    (y1.square().mean() + y2.square().mean()).backward()
    assert x1.grad is not None and x2.grad is not None
    assert torch.isfinite(x1.grad).all() and torch.isfinite(x2.grad).all()

    # 4. Deferred updates via defer_aux_free_updates(True) + step_aux_free_balance()
    rb_before_def = dec_ref.blocks[0].mem.a_rbias.detach().clone()
    with defer_aux_free_updates(True):
        ld, _, _ = dec_ref(ids, checkpoint_blocks=True)
        ld.square().mean().backward()
    assert torch.equal(dec_ref.blocks[0].mem.a_rbias, rb_before_def), "Deferred a_rbias updated early!"
    dec_ref.step_aux_free_balance()
    assert not torch.equal(dec_ref.blocks[0].mem.a_rbias, rb_before_def), "step_aux_free_balance() did not apply update!"
    assert float(dec_ref.blocks[0].mem.a_rbias.mean(dim=-1).abs().max()) < 1e-5


def test_p0_2_moe_aux_loss_free_checkpoint_parity_and_no_grad():
    torch.manual_seed(1103)
    dec_ref = SHRFDecoder(
        vocab_size=64, width=64, layers=2, mlp_hidden=128, context=64, layer_types="omega",
    ).train()
    dec_ck = SHRFDecoder(
        vocab_size=64, width=64, layers=2, mlp_hidden=128, context=64, layer_types="omega",
    ).train()
    for dec in (dec_ref, dec_ck):
        for blk in dec.blocks:
            blk.mlp = SwiGLUMoE(
                64, 128, num_experts=4, top_k=2,
                aux_loss_free=True, aux_free_bias_lr=0.1, shared_expert=True,
            )
    dec_ck.load_state_dict(dec_ref.state_dict())
    ids = torch.randint(0, 64, (2, 48))

    # train() + no_grad() MUST NOT mutate router_bias
    rb0 = dec_ref.blocks[0].mlp.router_bias.detach().clone()
    with torch.no_grad():
        dec_ref(ids)
    assert torch.equal(dec_ref.blocks[0].mlp.router_bias, rb0), "MoE router_bias mutated under torch.no_grad()!"

    # checkpoint_blocks=True must NOT raise CheckpointError and must match False bit-closely!
    l_ref, _, aux_ref = dec_ref(ids, checkpoint_blocks=False)
    (l_ref.square().mean() + aux_ref).backward()
    rb_ref = dec_ref.blocks[0].mlp.router_bias.detach().clone()
    g_ref = {n: p.grad.detach().clone() for n, p in dec_ref.named_parameters() if p.grad is not None}

    l_ck, _, aux_ck = dec_ck(ids, checkpoint_blocks=True)
    (l_ck.square().mean() + aux_ck).backward()
    rb_ck = dec_ck.blocks[0].mlp.router_bias.detach().clone()
    g_ck = {n: p.grad.detach().clone() for n, p in dec_ck.named_parameters() if p.grad is not None}

    torch.testing.assert_close(l_ref, l_ck, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rb_ref, rb_ck, atol=1e-6, rtol=1e-6)
    assert float(rb_ck.mean().abs()) < 1e-5, "MoE router_bias is not zero-centered!"
    for n, gr in g_ref.items():
        assert n in g_ck
        torch.testing.assert_close(gr, g_ck[n], atol=1e-5, rtol=1e-5)


# =============================================================================
# P0-3: RoPE × Decay Commutation (Pair-Tied Decay) + SHRF-v4 Opt-In Knobs
# =============================================================================


def test_p0_3_rope_decay_shift_invariance_and_shrf_v4_knobs():
    torch.manual_seed(1104)
    r_key = 32
    cfg = SHRFDeltaConfig(
        d_model=64, sem_heads=4, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=r_key, d_value=32, use_rope=True, use_short_conv=True, short_conv_size=4,
    )
    layer = SHRFDeltaLayer(cfg).eval()

    # 1. Init s_alpha.bias is pair-tied across half-RoPE pairs (i, i + r//2)
    b = layer.s_alpha.bias.detach().view(cfg.sem_heads, r_key)
    half = r_key // 2
    torch.testing.assert_close(b[:, :half], b[:, half:], atol=1e-6, rtol=1e-6)

    # 2. Even with asymmetric weights/biases, forward decay is shift-invariant under RoPE!
    cfg_clean = SHRFDeltaConfig(
        d_model=64, sem_heads=2, assoc_heads=1, assoc_slots=2, assoc_top_k=1,
        r_key=16, d_value=16, use_rope=True, use_short_conv=False,
        use_output_norm=False, use_output_gate=False,
    )
    l_clean = SHRFDeltaLayer(cfg_clean).eval()
    with torch.no_grad():
        # Deliberately break bias & weight symmetry — forward MUST symmetrize pairs!
        l_clean.s_alpha.weight.normal_(std=0.5)
        l_clean.s_alpha.bias.copy_(torch.linspace(-2.0, 4.0, 32))
        l_clean.a_beta.weight.zero_()
        l_clean.a_beta.bias.fill_(-50.0)  # silence assoc branch so only semantic RoPE*decay acts
        l_clean.s_beta.weight.zero_()
        l_clean.s_beta.bias.fill_(5.0)

        x_write = torch.randn(1, 1, 64)
        x_idle = torch.zeros(1, 1, 64)
        x_read = torch.randn(1, 1, 64)
        # Make idle token have beta=0 via write_weight=0 while keeping constant decay x_const!
        lag = 10
        outs = []
        for t0 in (0, 7, 19, 35, 50):
            st = l_clean.init_state(1)
            st.count.fill_(t0)
            ww = torch.zeros((1, lag + 2))
            ww[0, 0] = 1.0  # write only at t0
            seq = torch.cat([x_write] + [x_idle] * lag + [x_read], dim=1)
            y, _ = l_clean(seq, st, write_weight=ww)
            outs.append(y[0, -1])
        stacked = torch.stack(outs, dim=0)
        spread = float((stacked.max(dim=0).values - stacked.min(dim=0).values).abs().max())
        assert spread <= 1e-5, f"RoPE x decay shift-invariance broken (spread={spread:.3e})"

    # 3. SHRF-v4 opt-in knobs: log_space decay, silu output gate, norm surprise, conv_all_proj, n_householder=2
    cfg_v4 = SHRFDeltaConfig(
        d_model=64, sem_heads=2, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=16, d_value=16, use_rope=True, use_short_conv=True, short_conv_size=4,
        use_output_norm=True, use_output_gate=True,
        decay_mode="log_space", output_gate_act="silu", surprise_mode="norm",
        conv_all_proj=True, n_householder=2,
    )
    lv4 = SHRFDeltaLayer(cfg_v4).train()
    xv4 = torch.randn(2, 32, 64, requires_grad=True)
    yv4, _, aux_v4 = lv4(xv4, return_aux=True)
    assert yv4.shape == (2, 32, 64) and torch.isfinite(yv4).all()
    (yv4.square().mean() + aux_v4).backward()
    assert xv4.grad is not None and torch.isfinite(xv4.grad).all() and float(xv4.grad.abs().max()) > 0.0

    lv4.eval()
    with torch.no_grad():
        salt = torch.tensor([11, 22], dtype=torch.long)
        yf, _ = lv4(xv4.detach(), lv4.init_state(2, route_salt=salt))
        st_c = lv4.init_state(2, route_salt=salt)
        yc = torch.cat([lv4(xv4.detach()[:, s : s + 11], st_c)[0] for s in range(0, 32, 11)], dim=1)
        st_s = lv4.init_state(2, route_salt=salt)
        ys = torch.cat([lv4(xv4.detach()[:, t : t + 1], st_s)[0] for t in range(32)], dim=1)
    torch.testing.assert_close(yf, yc, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(yf, ys, atol=2e-4, rtol=2e-4)


# =============================================================================
# P0-4, P1-2, P1-3: EpisodicBridge FIFO Eviction, Dup Keys, Dead-Gate STE, HF Cache
# =============================================================================


def test_p0_4_and_p1_2_p1_3_episodic_eviction_dup_keys_ste_and_hf_cache():
    torch.manual_seed(1105)

    # 1. P0-4: T > block_size with pre-existing row_episodic entries must evict old bank entries!
    bridge = EpisodicBridge(width=64, ep_dim=32, top_k=2, tau=0.1, write_threshold=0.0, block_size=64).eval()
    with torch.no_grad():
        bridge.ep_out.weight.normal_(std=0.4)
        bridge.ep_rgate.bias.fill_(2.5)
    h1 = torch.randn(1, 16, 64)
    h2 = torch.randn(1, 140, 64)  # 140 > block_size=64 -> 3 chunks, evicting all 16 h1 writes!
    h_all = torch.cat((h1, h2), dim=1)
    with torch.no_grad():
        bridge.block_size = 256
        y_oracle = bridge(h_all, episodic_capacity=24)
        bridge.block_size = 64
        cache = RecurrentCache()
        bridge(h1, write_back=True, cache=cache, episodic_capacity=24)
        y_stream = bridge(h2, write_back=True, cache=cache, episodic_capacity=24)
    torch.testing.assert_close(y_oracle[:, 16:], y_stream, atol=1e-4, rtol=1e-4)

    # 2. P1-3a: Duplicate identical keys must match between full forward, chunked, and T=1 decode!
    dec_dup = SHRFDecoder(
        vocab_size=32, width=32, layers=1, mlp_hidden=64, context=16,
        layer_types=["local"], episodic_retrieval=True, episodic_capacity=64,
        episodic_top_k=2, episodic_write_threshold=0.0,
    ).eval()
    with torch.no_grad():
        dec_dup.episodic_bridge.ep_out.weight.normal_(std=0.4)
        dec_dup.episodic_bridge.ep_rgate.bias.fill_(2.5)
        dec_dup.blocks[0].mem.taps.zero_()
    ids_dup = torch.tensor([[5, 5, 9, 5, 7, 5, 5, 3, 5, 9, 5, 5]], dtype=torch.long)
    with torch.no_grad():
        l_full, _, _ = dec_dup(ids_dup, dec_dup.new_cache(1))
        c_chk = dec_dup.new_cache(1)
        l_chk = torch.cat([dec_dup(ids_dup[:, s : s + 4], c_chk)[0] for s in range(0, 12, 4)], dim=1)
        c_step = dec_dup.new_cache(1)
        l_step = torch.cat([dec_dup(ids_dup[:, t : t + 1], c_step)[0] for t in range(12)], dim=1)
    torch.testing.assert_close(l_full, l_chk, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(l_full, l_step, atol=1e-4, rtol=1e-4)

    # 3. P1-3b: Step-0 dead-gate STE — fresh decoder must yield non-zero grad on ep_wgate & ep_out!
    dec_ste = SHRFDecoder(
        vocab_size=32, width=32, layers=1, mlp_hidden=64, context=16,
        layer_types="omega", episodic_retrieval=True, episodic_capacity=64,
    ).train()
    ids_ste = torch.randint(0, 32, (2, 16))
    l_ste, _, aux_ste = dec_ste(ids_ste)
    (l_ste.square().mean() + aux_ste).backward()
    assert dec_ste.episodic_bridge.ep_out.weight.grad is not None
    assert float(dec_ste.episodic_bridge.ep_out.weight.grad.abs().max()) > 0.0
    assert dec_ste.episodic_bridge.ep_wgate.weight.grad is not None
    assert float(dec_ste.episodic_bridge.ep_wgate.weight.grad.abs().max()) > 0.0

    # 4. P1-2: SHRFForCausalLM.forward(..., use_cache=True) must preserve row_episodic!
    cfg_ep = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        layer_types="omega", episodic_retrieval=True, episodic_capacity=64,
        episodic_write_threshold=0.0,
    )
    m_ep = SHRFForCausalLM(cfg_ep).eval()
    with torch.no_grad():
        m_ep.model.episodic_bridge.ep_out.weight.normal_(std=0.4)
        m_ep.model.episodic_bridge.ep_rgate.bias.fill_(2.5)
        prompt = torch.randint(0, 32, (1, 10))
        nxt = torch.randint(0, 32, (1, 1))
        out_fwd = m_ep(prompt, use_cache=True)
        assert out_fwd.past_key_values is not None and out_fwd.past_key_values.row_episodic is not None
        l_after_fwd = m_ep(nxt, past_key_values=out_fwd.past_key_values).logits
        _, c_pre = m_ep.model.prefill(prompt)
        l_after_pre, _, _ = m_ep.model(nxt, c_pre)
    torch.testing.assert_close(l_after_fwd, l_after_pre, atol=1e-5, rtol=1e-5)


# =============================================================================
# P0-5: prefill() (@inference_mode) -> torch.no_grad() Decode Under fast_mode(True)
# =============================================================================


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_p0_5_prefill_to_no_grad_decode_fast_mode_all_layers(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device(device_name)
    torch.manual_seed(1106)
    ids = torch.randint(0, 32, (2, 12), device=device)
    tok = torch.randint(0, 32, (2, 1), device=device)

    for label, kw in [
        ("gqa", {"layer_types": ["gqa"]}),
        ("swa", {"layer_types": ["swa"], "sliding_attention_cfg": AttentionConfig(d_model=32, num_heads=4, num_kv_heads=2, window_size=6)}),
        ("omega_default", {"layer_types": "omega"}),
        ("omega_v3", {"layer_types": "omega_v3"}),
        ("lfm_hybrid", {"layer_types": "lfm_hybrid", "layers": 4}),
    ]:
        layers = kw.pop("layers", 1)
        dec = SHRFDecoder(vocab_size=32, width=32, layers=layers, mlp_hidden=64, context=16, **kw).to(device).eval()
        with fast_mode(True):
            _, c_ng = dec.prefill(ids)
            _, c_im = dec.prefill(ids)
        with torch.no_grad(), fast_mode(True):
            l_ng, _, _ = dec(tok, c_ng)
            if label == "omega_v3":
                l_ww, _, _ = dec(tok, c_ng, write_weight=torch.ones((2, 1), device=device))
                assert torch.isfinite(l_ww).all()
        with torch.inference_mode(), fast_mode(True):
            l_im, _, _ = dec(tok, c_im)
        torch.testing.assert_close(l_ng, l_im, atol=1e-5, rtol=1e-5, msg=f"Mismatch on {label}/{device_name}")


# =============================================================================
# P0-6: SHRFHFForCausalLM Right-Pad logits_to_keep + Prefix Cross-Loading
# =============================================================================


def test_p0_6_hf_adapter_right_pad_guard_output_embed_and_prefix_cross_load(tmp_path):
    from shrf import hf_adapter

    saved = {k: sys.modules.get(k) for k in ("transformers", "transformers.modeling_outputs", "transformers.generation")}
    mocked = False
    try:
        if not hf_adapter.HAS_TRANSFORMERS:
            mocked = True

            class _Cfg:
                model_type = ""

                def __init__(self, **kw):
                    self.use_return_dict = kw.pop("use_return_dict", True)
                    for k, v in kw.items():
                        setattr(self, k, v)

            class _Gen:
                pass

            class _Mod(torch.nn.Module):
                def __init__(self, cfg):
                    super().__init__()
                    self.config = cfg

                def post_init(self):
                    pass

            @dataclass
            class _Out:
                loss: torch.Tensor | None = None
                logits: torch.Tensor | None = None
                past_key_values: object = None
                hidden_states: object = None

            mtf = types.ModuleType("transformers")
            mtf.PreTrainedConfig, mtf.PreTrainedModel, mtf.GenerationMixin = _Cfg, _Mod, _Gen
            mtf.AutoConfig, mtf.AutoModelForCausalLM = object, object
            mo = types.ModuleType("transformers.modeling_outputs")
            mo.CausalLMOutputWithPast = _Out
            mg = types.ModuleType("transformers.generation")
            mg.GenerationMixin = _Gen
            sys.modules["transformers"] = mtf
            sys.modules["transformers.modeling_outputs"] = mo
            sys.modules["transformers.generation"] = mg
            mod = importlib.reload(hf_adapter)
        else:
            mod = hf_adapter

        torch.manual_seed(1107)
        hf_cfg = mod.SHRFHFConfig(
            vocab_size=48, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            layer_types="hybrid_v3", num_attention_heads=4, num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        m_hf = mod.SHRFHFForCausalLM(hf_cfg).eval()
        assert m_hf.get_output_embeddings() is not None

        ids = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long)
        with pytest.raises(ValueError, match="logits_to_keep"):
            m_hf(input_ids=ids, attention_mask=mask, labels=ids, logits_to_keep=4)

        # Prefix cross-loading: save with SHRFForCausalLM (flat keys) & prefixed keys -> load both!
        u_cfg = SHRFUniversalConfig(
            vocab_size=48, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            layer_types="hybrid_v3", num_attention_heads=4, num_key_value_heads=2,
        )
        m_native = SHRFForCausalLM(u_cfg).eval()
        flat_dir = tmp_path / "flat_ckpt"
        m_native.save_pretrained(flat_dir, use_safetensors=True)

        # Also save a prefixed checkpoint ("model.embed.weight", ...) and verify SHRFForCausalLM.from_pretrained loads it!
        pref_dir = tmp_path / "prefixed_ckpt"
        u_cfg.save_pretrained(pref_dir)
        from shrf.hf import save_safetensors_file

        prefixed_sd = {f"model.{k}": v.detach().cpu().contiguous().clone() for k, v in m_native.model.state_dict().items()}
        save_safetensors_file(prefixed_sd, pref_dir / "model.safetensors")

        reloaded_from_pref = SHRFForCausalLM.from_pretrained(pref_dir).eval()
        probe = torch.randint(0, 48, (1, 8))
        with torch.no_grad():
            torch.testing.assert_close(m_native(probe).logits, reloaded_from_pref(probe).logits, atol=1e-5, rtol=1e-5)

        if not mocked:
            reloaded_hf = mod.SHRFHFForCausalLM.from_pretrained(flat_dir).eval()
            with torch.no_grad():
                torch.testing.assert_close(m_native(probe).logits, reloaded_hf(probe).logits, atol=1e-5, rtol=1e-5)
    finally:
        if mocked:
            for k, prev in saved.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev
            importlib.reload(hf_adapter)


# =============================================================================
# P0-7: Tokenizer Fixes (Literal "<eos>", Metaspace + Added Token, "you're", OOV)
# =============================================================================


def test_p0_7_tokenizer_literal_special_metaspace_contraction_and_oov(tmp_path):
    # 1. UniversalTokenizer must NOT hijack literal "<eos>" in user text by default!
    tok_u = UniversalTokenizer()
    user_text = "Write <eos> and <bos> literally!"
    ids = tok_u.encode(user_text)
    assert tok_u.eos_token_id not in ids, "Literal '<eos>' hijacked eos_token_id!"
    assert tok_u.bos_token_id not in ids, "Literal '<bos>' hijacked bos_token_id!"
    assert tok_u.decode(ids, skip_special_tokens=True) == user_text

    # 2. _ByteLevelBPEBackend contraction "you're" -> ["you", "'re"] (not "'r", "e")
    pieces = _ByteLevelBPEBackend._SPLIT_RE.findall("you're we've they'll")
    assert "'re" in pieces, f"Broken contraction split: {pieces}"
    assert "'r" not in pieces

    # 3. Metaspace + added token: NO spurious space after added token!
    ms_dir = tmp_path / "metaspace_tok"
    ms_dir.mkdir()
    ms_vocab = {"<unk>": 0, "\u2581": 1, "H": 2, "e": 3, "l": 4, "o": 5, "w": 6, "r": 7, "d": 8, "<|sep|>": 9}
    ms_payload = {
        "model": {"type": "BPE", "vocab": ms_vocab, "merges": [], "unk_token": "<unk>"},
        "added_tokens": [{"id": 9, "content": "<|sep|>", "special": False}],
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first"},
        "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first"},
    }
    (ms_dir / "tokenizer.json").write_text(json.dumps(ms_payload), encoding="utf-8")
    tok_ms = UniversalTokenizer.from_pretrained(ms_dir)
    ids_ms = tok_ms.encode("Hello<|sep|>world")
    assert tok_ms.decode(ids_ms) == "Hello<|sep|>world"

    # 4. OOV character emits unk_token_id instead of silently vanishing!
    ids_oov = tok_ms.encode("H\U0001f680o")
    assert 0 in ids_oov, f"OOV char silently dropped instead of unk_token_id: {ids_oov}"


# =============================================================================
# P0-8 & P1-9: Rust FFI Safety, MoE Parity, Presets, Q8_0 NaN/Subnormal, BPE Speed
# =============================================================================


def test_p0_8_and_p1_9_rust_ffi_moe_parity_q8_safety_and_bpe_speed(tmp_path):
    dll = _workspace_dll()
    torch.manual_seed(1108)

    # 1. Empty 0-element write on RustEpisodicTier must NOT raise ctypes.ArgumentError!
    ep_r = RustEpisodicTier(16, library_path=dll)
    ep_r.write(torch.empty(0), torch.empty(0))
    assert len(ep_r) == 1

    # 2. native_episodic_distances(n=4, dim=0) returns finite exact zeros (not uninitialized memory!)
    dists = native_episodic_distances(torch.empty((4, 0), dtype=torch.float32), torch.empty((0,), dtype=torch.float32))
    assert dists is not None
    assert dists.shape == (4,)
    torch.testing.assert_close(dists, torch.zeros(4, dtype=torch.float32), atol=0.0, rtol=0.0)

    # 3. SwiGLUMoE with aux_loss_free (non-zero router_bias) + shared_expert Rust <-> PyTorch parity!
    dec = SHRFDecoder(
        vocab_size=48, width=32, layers=1, mlp_hidden=64, context=16,
        layer_types=["omega"],
    ).eval()
    moe = SwiGLUMoE(32, 64, num_experts=4, top_k=2, aux_loss_free=True, shared_expert=True).eval()
    with torch.no_grad():
        moe.router_bias.copy_(torch.tensor([0.8, -0.5, 0.3, -0.6]))
    dec.blocks[0].mlp = moe
    eng = RustDecoderEngine.from_decoder(dec, quant="f32", library_path=dll)
    prompt = [3, 7, 11, 15, 19]
    with torch.no_grad():
        py_logits, _, _ = dec(torch.tensor([prompt], dtype=torch.long))
    ru_logits = eng.prefill(prompt)
    torch.testing.assert_close(ru_logits, py_logits[0, -1], atol=1e-4, rtol=1e-4)

    # 4. Rust weight NaN rejection, Q8_0 subnormal safety, and top_k sampling overflow safety!
    dec_nan = SHRFDecoder(vocab_size=32, width=32, layers=1, mlp_hidden=64, context=16, layer_types=["local"]).eval()
    with torch.no_grad():
        dec_nan.blocks[0].mlp.w1.weight[0, 0] = float("nan")
    with pytest.raises((ValueError, RuntimeError)):
        RustDecoderEngine.from_decoder(dec_nan, quant="f32", library_path=dll)

    # Subnormal 1e-38 row under Q8_0 must stay ~0.0 (not quantize all 31 zero lanes to +127!)
    dec_sub = SHRFDecoder(vocab_size=32, width=64, layers=1, mlp_hidden=64, context=16, layer_types=["local"]).eval()
    with torch.no_grad():
        dec_sub.embed.weight.zero_()
        dec_sub.embed.weight[1, 0] = 1e-38
        dec_sub.blocks[0].mem.taps.zero_()
    eng_sub = RustDecoderEngine.from_decoder(dec_sub, quant="q8_0", library_path=dll)
    sub_logits = eng_sub.step(1)
    assert torch.isfinite(sub_logits).all() and float(sub_logits.abs().max()) < 1e-3

    # top_k < vocab sampling overflow: logit[0] ~ 7.9e35 vs logit[1] ~ 1.0 at temp=1e-5, top_k=2 must pick token 0!
    dec_ovf = SHRFDecoder(
        vocab_size=8, width=32, layers=1, mlp_hidden=32, context=8,
        layer_types=["local"], tie_word_embeddings=False,
    ).eval()
    with torch.no_grad():
        dec_ovf.embed.weight.fill_(1.0)
        dec_ovf.final.weight.fill_(1.0)
        dec_ovf.blocks[0].mem.taps.zero_()
        dec_ovf.blocks[0].mlp.w2.weight.zero_()
        dec_ovf.lm_head.weight.zero_()
        dec_ovf.lm_head.weight[0, 0] = 7.9e35
        dec_ovf.lm_head.weight[1, 0] = 1.0
    eng_ovf = RustDecoderEngine.from_decoder(dec_ovf, quant="f32", library_path=dll)
    sampled = eng_ovf.generate([0], max_new_tokens=4, temperature=1e-5, top_k=2)
    assert sampled == [0, 0, 0, 0], f"top_k sampling overflow dropped top token: {sampled}"

    # 5. Rust BPE "you're" parity & O(L log L) speed on 512-char merge chain!
    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    merges = ["' r", "'r e"]
    vocab["'r"] = len(vocab)
    vocab["'re"] = len(vocab)
    cur = "a"
    for _ in range(9):  # merges a -> aa -> aaaa -> ... -> 512 'a's
        nxt = cur + cur
        vocab[nxt] = len(vocab)
        merges.append(f"{cur} {cur}")
        cur = nxt
    bpe_dir = tmp_path / "bpe_speed"
    bpe_dir.mkdir()
    tok_path = bpe_dir / "tokenizer.json"
    tok_path.write_text(
        json.dumps({
            "version": "1.0",
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            "added_tokens": [],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            "decoder": {"type": "ByteLevel"},
        }),
        encoding="utf-8",
    )
    rtok = RustBpeTokenizer.from_file(tok_path, library_path=dll)
    py_tok = UniversalTokenizer.from_pretrained(bpe_dir)
    ids_contr = rtok.encode("you're here")
    assert ids_contr == py_tok.encode("you're here")
    assert vocab["'re"] in ids_contr
    t0 = time.perf_counter()
    ids_512 = rtok.encode("a" * 512)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(ids_512) == 1
    assert elapsed_ms < 25.0, f"Rust BPE 512-char merge chain too slow ({elapsed_ms:.2f} ms)!"


@pytest.mark.parametrize(("preset", "n_layers"), [("foundation", 8), ("hybrid_v3", 6), ("hybrid_4_1", 8)])
def test_p0_8_rust_cli_loader_preset_parity(tmp_path, preset, n_layers):
    cli = _workspace_cli()
    torch.manual_seed(1109 + n_layers)
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=n_layers, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=6, layer_types=preset,
    )
    m = SHRFForCausalLM(cfg).eval()
    ckpt = tmp_path / f"ckpt_{preset}_{n_layers}"
    m.save_pretrained(ckpt, use_safetensors=True)
    # Overwrite config.json layer_types with the preset string to exercise loader.rs preset expansion!
    cfg_json = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    cfg_json["layer_types"] = preset
    (ckpt / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")

    proc = subprocess.run(
        [str(cli), "--model-dir", str(ckpt), "--tokens", "1,2,3,4", "--max-new", "3"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"shrf-cli failed to load preset {preset} ({n_layers}L):\n{proc.stderr}"


# =============================================================================
# P1-4..P1-8 & P2 Regressions
# =============================================================================


def test_p1_4_episodic_nearest_near_parallel_cosine_precision():
    torch.manual_seed(1110)
    # 1. FP64 keys with tight near-parallel perturbation (eps=1e-6 vs >= 2e-5)
    ep64 = EpisodicTier(capacity=32)
    base64 = F.normalize(torch.randn(64, dtype=torch.float64), dim=0)
    ortho64 = F.normalize(torch.randn(64, dtype=torch.float64), dim=0)
    ortho64 = F.normalize(ortho64 - (ortho64 @ base64) * base64, dim=0)
    for i in range(12):
        eps = 1e-6 if i == 7 else (2e-5 * (i + 2))
        k = F.normalize(base64 + eps * ortho64, dim=0)
        ep64.write(k, torch.tensor([float(i)], dtype=torch.float64))
    res64 = ep64.nearest(base64, top_k=1, cosine=True)
    assert len(res64) == 1
    assert int(res64[0].episode.value.item()) == 7, (
        f"FP64 near-parallel cosine collapsed: picked {res64[0].episode.value.item()} instead of 7"
    )

    # 2. FP32 keys (len=12 > 8 -> directly exercises _nearest_fast_f32 + cancellation-free rescore!)
    ep32 = EpisodicTier(capacity=32)
    base32 = base64.float()
    ortho32 = ortho64.float()
    for i in range(12):
        eps = 1e-4 if i == 5 else (5e-4 * (i + 2))
        k = F.normalize(base32 + eps * ortho32, dim=0)
        ep32.write(k, torch.tensor([float(i)], dtype=torch.float32))
    res32 = ep32.nearest(base32, top_k=1, cosine=True)
    assert len(res32) == 1
    assert int(res32[0].episode.value.item()) == 5, (
        f"FP32 near-parallel cosine collapsed: picked {res32[0].episode.value.item()} instead of 5"
    )


def test_p1_5_ponder_log_space_kl_grad_accuracy_and_threshold():
    torch.manual_seed(1111)
    dec = SHRFDecoder(
        vocab_size=32, width=32, layers=1, mlp_hidden=64, context=16,
        memory_mode="omega", delta_cfg={"load_balance_weight": 0.0},
        ponder_steps=4, ponder_aux_weight=1.0, ponder_threshold=0.9,
    ).double()
    ids = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        dec.ponder_halt.weight.zero_()
        dec.ponder_halt.bias.fill_(15.0)
    _, _, kl = dec(ids)
    kl.backward()
    got_grad = float(dec.ponder_halt.bias.grad)

    # Exact analytical derivative of KL(p || Geometric(0.5)) at halt logit z=15.0 in FP64:
    z = torch.tensor(15.0, dtype=torch.float64, requires_grad=True)
    log_h = F.logsigmoid(z)
    log_1mh = F.logsigmoid(-z)
    log_p = [log_h, log_1mh + log_h, 2 * log_1mh + log_h, 3 * log_1mh]
    log_q = [math.log(0.5), math.log(0.25), math.log(0.125), math.log(0.125)]
    kl_exact = sum(lp.exp() * (lp - lq) for lp, lq in zip(log_p, log_q, strict=True))
    kl_exact.backward()
    ref_grad = float(z.grad)
    rel_err = abs(got_grad - ref_grad) / max(abs(ref_grad), 1e-12)
    assert rel_err < 1e-3, f"Ponder KL grad inaccurate at bias=15: got={got_grad:.6e}, ref={ref_grad:.6e}, rel={rel_err:.3e}"


def test_p1_6_p1_7_p1_8_convert_snapshot_gguf_rmsnorm_cache_and_utils(tmp_path):
    torch.manual_seed(1112)

    # 1. P1-6: shrf_from_hf_config omega_v2 consistency at hidden_size=512 + conv warmstart sem_heads > d_model
    c_direct = SHRFUniversalConfig(
        vocab_size=256, hidden_size=512, num_hidden_layers=1, intermediate_size=1024, layer_types="omega_v2",
    )
    c_hf = shrf_from_hf_config(
        {"vocab_size": 256, "hidden_size": 512, "num_hidden_layers": 1, "intermediate_size": 1024},
        layer_types="omega_v2",
    )
    expected = omega_v2_defaults(512)
    d1 = c_direct.build_decoder().blocks[0].mem.cfg
    d2 = c_hf.build_decoder().blocks[0].mem.cfg
    assert (d1.sem_heads, d1.r_key, d1.d_value) == (d2.sem_heads, d2.r_key, d2.d_value)
    assert (d2.sem_heads, d2.r_key, d2.d_value) == (expected["sem_heads"], expected["r_key"], expected["d_value"])

    delta_tiny = SHRFDeltaLayer(SHRFDeltaConfig(d_model=4, sem_heads=8, assoc_heads=1, assoc_slots=2, r_key=4, d_value=4))
    _warmstart_delta_from_conv(
        delta_tiny,
        {"conv.in_proj.weight": torch.randn(12, 4), "conv.out_proj.weight": torch.randn(4, 4)},
        "conv",
    )

    # 2. P1-7: set_fast_mode() MUST NOT break restore_stream() or invalidate live GQA/SWA/Local caches!
    dec = SHRFDecoder(
        vocab_size=32, width=32, layers=3, mlp_hidden=64, context=16,
        layer_types=["omega", "gqa", "local"], strict_checks=True,
    ).eval()
    ids = torch.randint(0, 32, (1, 6))
    with torch.no_grad():
        _, cache = dec.prefill(ids)
        ckpt = dec.snapshot_stream(cache)
    dec.set_fast_mode(True)
    restored = dec.restore_stream(ckpt)
    dec.set_fast_mode(False)
    with torch.no_grad():
        l_live, _, _ = dec(ids[:, :1], restored)
    assert torch.isfinite(l_live).all()

    # 3. RecurrentCache.reset() + inspect_snapshot CLI
    assert hasattr(RecurrentCache, "reset")
    restored.reset()
    snap_path = tmp_path / "snap.pt"
    torch.save(ckpt, snap_path)
    proc = subprocess.run(
        [sys.executable, "-m", "shrf.inspect_snapshot", str(snap_path)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"inspect_snapshot CLI failed: {proc.stderr}"
    parsed_snap = json.loads(proc.stdout)
    assert parsed_snap["blocks"] == 3 and parsed_snap["checksum_verified"] is True

    # 4. P1-8: export_gguf(q8_0) overflow -> F32 (0 NaNs), o_norm/a_route kept F32, & tokenizer.ggml.merges
    cfg_g = SHRFUniversalConfig(
        vocab_size=32, hidden_size=64, num_hidden_layers=1, intermediate_size=128, layer_types="omega_v3",
    )
    mg = SHRFForCausalLM(cfg_g).eval()
    with torch.no_grad():
        mg.model.embed.weight[0, 0] = 1e7
    b2u_g = _bytes_to_unicode()
    g_tok_dir = tmp_path / "gguf_tok"
    g_tok_dir.mkdir()
    g_vocab = {b2u_g[b]: b for b in range(256)}
    g_vocab["he"] = 256
    (g_tok_dir / "tokenizer.json").write_text(
        json.dumps({
            "model": {"type": "BPE", "vocab": g_vocab, "merges": ["h e"]},
            "added_tokens": [],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            "decoder": {"type": "ByteLevel"},
        }),
        encoding="utf-8",
    )
    g_tok = UniversalTokenizer.from_pretrained(g_tok_dir)
    gp = export_gguf(mg, tmp_path / "ovf.gguf", quantize="q8_0", tokenizer=g_tok)
    g_parsed = read_gguf(gp, load_tensors=True)
    assert int(np.isnan(g_parsed["tensors"]["embed.weight"]["data"]).sum()) == 0
    assert g_parsed["metadata"].get("tokenizer.ggml.merges") == ["h e"]
    for tname, tinfo in g_parsed["tensors"].items():
        if tname.endswith((".o_norm", ".a_route")):
            assert tinfo["ggml_type"] == 0, f"{tname} should remain GGML_TYPE_F32 (0), got {tinfo['ggml_type']}"

    # 5. RMSNorm fast_mode(True) overflow protection on extreme FP32 values
    rn = RMSNorm(32, eps=1e-6)
    x_huge = torch.randn(2, 4, 32, dtype=torch.float32) * 1e22
    with fast_mode(True):
        y_huge = rn(x_huge)
    assert torch.isfinite(y_huge).all() and float(y_huge.abs().max()) > 0.1

    # 6. SHRFUniversalConfig(local_lags=0) + generate(return_cache=True) + right-pad warning
    cfg_nl = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        layer_types="hybrid_v3", local_lags=0, pad_token_id=0, eos_token_id=None,
    )
    m_nl = SHRFForCausalLM(cfg_nl).eval()
    out_ids, out_cache = m_nl.generate(torch.randint(1, 32, (1, 5)), max_new_tokens=3, return_cache=True)
    assert out_ids.shape == (1, 8) and isinstance(out_cache, RecurrentCache)
    rp_ids = torch.tensor([[3, 7, 11, 0, 0, 0], [2, 4, 6, 8, 10, 12]], dtype=torch.long)
    rp_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        m_nl.generate(rp_ids, attention_mask=rp_mask, max_new_tokens=2, temperature=0.0)
    assert any("right" in str(w.message).lower() for w in wrec), "Expected UserWarning on right-padded generate()"

    # 7. optimizer_param_groups excludes embeddings & decay/gate weights from weight decay
    groups = optimizer_param_groups(m_nl.model, weight_decay=0.1)
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    assert id(m_nl.model.embed.weight) not in decay_ids
    delta_mem = m_nl.model.blocks[0].mem
    assert id(delta_mem.s_alpha.weight) not in decay_ids
    assert id(delta_mem.s_beta.weight) not in decay_ids
    assert id(delta_mem.a_beta.weight) not in decay_ids

    # 8. tools.py (safe_eval_math + generate_with_tools) & multimodal.py edge cases
    for expr in ("(10.0 ** 50) ** 100", "1 / 0", "0 ** -1"):
        with pytest.raises(ValueError):
            safe_eval_math(expr)

    dec_t = SHRFDecoder(vocab_size=256, width=16, layers=1, mlp_hidden=32, context=16, memory_mode="omega").eval()
    script = list(b'<tool_call>{"name":"calculator","arguments":{"expression":"6*7"}}</tool_call>') + [255]
    idx = [0]

    class _ByteTok:
        eos_token_id = 255

        def encode(self, s: str) -> list[int]:
            return list(s.encode("utf-8"))

        def decode(self, ids_in: list[int], skip_special_tokens: bool = False) -> str:
            return bytes(i for i in ids_in if i < 255).decode("utf-8", errors="replace")

    class _Scripted:
        def __init__(self, inner):
            self.inner = inner
            self.embed = inner.embed

        def prefill(self, ids_in, cache=None):
            lo, ca = self.inner.prefill(ids_in, cache)
            lo = lo.clone().fill_(-100.0)
            if idx[0] < len(script):
                lo[0, -1, script[idx[0]]] = 100.0
                idx[0] += 1
            return lo, ca

        def __call__(self, ids_in, cache=None, **kw):
            lo, st, au = self.inner(ids_in, cache, **kw)
            lo = lo.clone().fill_(-100.0)
            if idx[0] < len(script):
                lo[0, -1, script[idx[0]]] = 100.0
                idx[0] += 1
            return lo, st, au

    text_out, history, _ = generate_with_tools(_Scripted(dec_t), _ByteTok(), [65, 66], max_new_tokens=128)
    assert len(history) == 1 and history[0].ok and history[0].result == "42"
    assert "<tool_result>42</tool_result>" in text_out

    adapter = UniversalInputAdapter(
        UniversalModalityConfig(d_model=16, vision_patch_size=8, audio_kernel=16, audio_stride=8, continuous_action_dim=3)
    )
    assert adapter.encode_vision(torch.empty(2, 3, 0, 0)).shape == (2, 0, 16)
    with pytest.raises(ValueError):
        adapter.encode_transition(torch.randn(2, 3, 16), torch.randint(0, 10, (2, 4)))

    # 9. BinaryMmapIterableDataset deterministic state_dict / load_state_dict resume!
    from shrf.data import BinaryMmapIterableDataset, BinaryMmapShardWriter

    corpus_dir = tmp_path / "mmap_resume"
    with BinaryMmapShardWriter(corpus_dir, vocab_size=500, shard_max_tokens=64) as w:
        for i in range(12):
            w.add_document([i * 20 + j + 2 for j in range(10)])
    ds_full = BinaryMmapIterableDataset(corpus_dir, seq_len=8, seed=17, shuffle=True)
    all_rows = [row[0].tolist() for row in ds_full]
    assert len(all_rows) >= 6

    ds_part = BinaryMmapIterableDataset(corpus_dir, seq_len=8, seed=17, shuffle=True)
    it_part = iter(ds_part)
    head_rows = [next(it_part)[0].tolist() for _ in range(3)]
    ds_state = ds_part.state_dict()
    ds_resumed = BinaryMmapIterableDataset(corpus_dir, seq_len=8, seed=17, shuffle=True)
    ds_resumed.load_state_dict(ds_state)
    tail_rows = [row[0].tolist() for row in ds_resumed]
    assert head_rows + tail_rows == all_rows


def _ddp_aux_free_worker(rank: int, world_size: int, store_path: str, out_dir: str) -> None:
    import torch.distributed as dist

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        torch.manual_seed(777)
        dcfg = {
            "sem_heads": 2,
            "assoc_heads": 2,
            "assoc_slots": 4,
            "assoc_top_k": 2,
            "r_key": 8,
            "d_value": 8,
            "aux_loss_free_balance": True,
            "aux_free_bias_lr": 0.1,
        }
        dec = SHRFDecoder(
            vocab_size=32, width=32, layers=1, mlp_hidden=64, context=16,
            layer_types="omega", delta_cfg=dcfg,
        ).train()
        dec.blocks[0].mlp = SwiGLUMoE(
            32, 64, num_experts=4, top_k=2, aux_loss_free=True, aux_free_bias_lr=0.1,
        )
        # Distinct inputs on rank 0 vs rank 1 -> without DDP all_reduce, biases diverge immediately!
        torch.manual_seed(1000 + rank * 97)
        ids = torch.randint(0, 32, (2, 16))
        logits, _, aux = dec(ids, checkpoint_blocks=True)
        (logits.square().mean() + aux).backward()
        torch.save(
            {
                "a_rbias": dec.blocks[0].mem.a_rbias.detach().cpu(),
                "router_bias": dec.blocks[0].mlp.router_bias.detach().cpu(),
            },
            Path(out_dir) / f"rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_p0_2_aux_free_ddp_2rank_bias_sync(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available() or sys.platform == "win32":
        pytest.skip("CPU gloo multi-process DDP test runs on POSIX CI")
    store_path = str(tmp_path / "ddp_filestore")
    mp.spawn(_ddp_aux_free_worker, args=(2, store_path, str(tmp_path)), nprocs=2, join=True)
    r0 = torch.load(tmp_path / "rank_0.pt", map_location="cpu", weights_only=True)
    r1 = torch.load(tmp_path / "rank_1.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(r0["a_rbias"], r1["a_rbias"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(r0["router_bias"], r1["router_bias"], atol=1e-6, rtol=1e-6)


# =============================================================================
# Performance Regressions (Inference Weight Cache, Compile, FlashDecode, CUDA Graphs)
# =============================================================================


def test_perf_weight_cache_under_inference_mode_and_strict_zero_graph_breaks():
    torch.manual_seed(1113)
    cfg = SHRFDeltaConfig(
        d_model=64, sem_heads=2, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=16, d_value=16, use_rope=True, use_short_conv=True, short_conv_size=4,
    )
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(1, 1, 64)
    st = layer.init_state(1)

    with torch.inference_mode():
        layer(x, st)
        assert layer._w_cat_cache is not None, "_w_cat_cache was disabled/purged under torch.inference_mode()!"
        assert layer._route_cache is not None, "_route_cache was disabled/purged under torch.inference_mode()!"
        ptr_before = layer._w_cat_cache[1].data_ptr()
        layer(x, st)
        assert layer._w_cat_cache is not None and layer._w_cat_cache[1].data_ptr() == ptr_before

    # Strict-mode torch._dynamo.explain must produce 0 graph breaks on SHRFDeltaLayer!
    layer_s = SHRFDeltaLayer(SHRFDeltaConfig(d_model=32, sem_heads=2, assoc_heads=1, assoc_slots=4, assoc_top_k=2, r_key=8, d_value=8, strict_checks=True)).eval()
    xs = torch.randn(1, 8, 32)
    exp = torch._dynamo.explain(lambda t: layer_s(t)[0])(xs)
    assert exp.graph_break_count == 0, f"Strict SHRFDeltaLayer had {exp.graph_break_count} dynamo graph breaks!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_perf_cuda_static_kv_decode_and_padded_and_eos_cuda_graphs():
    from shrf._cuda_ops import cuda_static_kv_decode, is_cuda_static_kv_decode_available

    device = torch.device("cuda")
    torch.manual_seed(1114)

    # 1. cuda_static_kv_decode exact parity vs masked SDPA across GQA (normal & left-pad) and SWA wrap!
    assert is_cuda_static_kv_decode_available(), "Expected cuda_static_kv_decode custom_op to be available!"
    B, H, H_kv, cap, D = 2, 8, 2, 512, 64
    q = torch.randn(B, H, 1, D, device=device, dtype=torch.float32)
    k_buf = torch.randn(B, H_kv, cap, D, device=device, dtype=torch.float32)
    v_buf = torch.randn(B, H_kv, cap, D, device=device, dtype=torch.float32)
    write_pos = torch.tensor([317], device=device, dtype=torch.long)
    vm = torch.ones((B, cap), device=device, dtype=torch.bool)
    vm[0, :45] = False  # left-padding on row 0

    out_cu = cuda_static_kv_decode(q, k_buf, v_buf, write_pos, window_size=0, slot_pos=None, valid_mask_buf=vm)
    pos_idx = torch.arange(cap, device=device)
    mask_ref = ((pos_idx <= write_pos) & vm).view(B, 1, 1, cap)
    k_exp = k_buf.repeat_interleave(H // H_kv, dim=1)
    v_exp = v_buf.repeat_interleave(H // H_kv, dim=1)
    out_ref = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask_ref, is_causal=False)
    torch.testing.assert_close(out_cu, out_ref, atol=1e-4, rtol=1e-4)

    # SWA ring buffer wrap-around (window=32, write_pos=75 -> wrapped ring)
    w = 32
    k_swa = torch.randn(B, H_kv, w, D, device=device, dtype=torch.float32)
    v_swa = torch.randn(B, H_kv, w, D, device=device, dtype=torch.float32)
    wp_swa = torch.tensor([75], device=device, dtype=torch.long)
    abs_p = torch.arange(75 - w + 1, 76, device=device, dtype=torch.long)
    slot_pos = torch.full((w,), -1, device=device, dtype=torch.long)
    slot_pos[abs_p.remainder(w)] = abs_p
    out_swa = cuda_static_kv_decode(q, k_swa, v_swa, wp_swa, window_size=w, slot_pos=slot_pos, valid_mask_buf=None)
    mask_swa = ((slot_pos >= 0) & ((wp_swa - slot_pos) < w)).view(1, 1, 1, w)
    out_swa_ref = F.scaled_dot_product_attention(
        q, k_swa.repeat_interleave(H // H_kv, dim=1), v_swa.repeat_interleave(H // H_kv, dim=1),
        attn_mask=mask_swa, is_causal=False,
    )
    torch.testing.assert_close(out_swa, out_swa_ref, atol=1e-4, rtol=1e-4)

    # 2. Left-padded prompt generate() engages CUDA Graph and matches eager bit-exact!
    cfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=64, num_hidden_layers=4, intermediate_size=128,
        layer_types="hybrid_v3", num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=False, pad_token_id=0, eos_token_id=None,
    )
    m = SHRFForCausalLM(cfg).to(device).eval()
    lp_ids = torch.tensor(
        [[0, 0, 0, 3, 7, 11, 15, 19], [2, 4, 6, 8, 10, 12, 14, 16]],
        dtype=torch.long, device=device,
    )
    lp_mask = torch.tensor(
        [[0, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]],
        dtype=torch.long, device=device,
    )
    ge_pad = m.generate(lp_ids, attention_mask=lp_mask, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=False)
    gg_pad = m.generate(lp_ids, attention_mask=lp_mask, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=True)
    assert m._last_generate_used_cuda_graph, "Left-padded generate() did not engage CUDA Graph!"
    assert torch.equal(ge_pad, gg_pad), f"Left-padded CUDA Graph != eager: {ge_pad.tolist()} vs {gg_pad.tolist()}"

    # 3. B=4 early-EOS CUDA Graph matches eager token-for-token!
    p4 = torch.randint(1, 64, (4, 12), device=device)
    g4_base = m.generate(p4, max_new_tokens=20, temperature=0.0, repetition_penalty=1.4, fast=True, use_cuda_graph=False)
    eos_tok = int(g4_base[0, 12 + 5].item())
    ge4 = m.generate(p4, max_new_tokens=20, temperature=0.0, repetition_penalty=1.4, fast=True, use_cuda_graph=False, eos_token_id=eos_tok)
    gg4 = m.generate(p4, max_new_tokens=20, temperature=0.0, repetition_penalty=1.4, fast=True, use_cuda_graph=True, eos_token_id=eos_tok)
    assert m._last_generate_used_cuda_graph
    assert torch.equal(ge4, gg4)
