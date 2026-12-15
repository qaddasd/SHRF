"""Comprehensive P0/P1/P2 tests for Attention, Decoder, EpisodicBridge, Ponder, MoE, HF, and Export."""
from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from shrf import (
    AttentionConfig,
    AttentionLayer,
    EpisodicBridge,
    SHRFConfig,
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    chunked_cross_entropy,
    chunked_kl_divergence,
    fast_mode,
)
from shrf.attention import RotaryEmbedding
from shrf.decoder import omega_v2_defaults, omega_v3_defaults
from shrf.integration import SwiGLUMoE, optimizer_param_groups


def test_p0_4_left_padding_ce_loss():
    torch.manual_seed(1001)
    cfg = SHRFUniversalConfig(
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        layer_types=["omega", "gqa"],
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    model = SHRFForCausalLM(cfg).eval()
    seq = torch.tensor([[5, 11, 23, 7, 19, 31]], dtype=torch.long)
    pad_seq = torch.tensor([[0, 0, 0, 5, 11, 23, 7, 19, 31]], dtype=torch.long)
    pad_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        loss_clean = model(seq, labels=seq).loss
        loss_left_pad = model(pad_seq, attention_mask=pad_mask, labels=pad_seq).loss
    torch.testing.assert_close(loss_left_pad, loss_clean, atol=1e-5, rtol=1e-5)

    # Also verify right-padding and all-PAD batches.
    rpad_seq = torch.tensor([[5, 11, 23, 7, 19, 31, 0, 0]], dtype=torch.long)
    rpad_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        loss_right_pad = model(rpad_seq, attention_mask=rpad_mask, labels=rpad_seq).loss
    torch.testing.assert_close(loss_right_pad, loss_clean, atol=1e-5, rtol=1e-5)

    all_pad = torch.zeros((2, 6), dtype=torch.long)
    all_zero_mask = torch.zeros((2, 6), dtype=torch.long)
    model.train()
    out_zero = model(all_pad, attention_mask=all_zero_mask, labels=all_pad)
    assert float(out_zero.loss) == 0.0
    out_zero.loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, torch.zeros_like(p.grad))


def test_p0_5_distinct_layer_seeds_omega_and_shrf():
    # 1. SHRFDeltaConfig passed via delta_cfg / cfg / dict / SHRFUniversalConfig
    dcfg = SHRFDeltaConfig(d_model=32, sem_heads=2, assoc_heads=2, assoc_slots=4, r_key=8, d_value=8, seed=5)
    dec1 = SHRFDecoder(vocab_size=32, width=32, layers=3, mlp_hidden=48, context=16, delta_cfg=dcfg, memory_mode="omega")
    assert [b.mem.cfg.seed for b in dec1.blocks] == [5, 6, 7]
    assert not torch.allclose(dec1.blocks[0].mem.a_route, dec1.blocks[1].mem.a_route)
    assert not torch.allclose(dec1.blocks[1].mem.a_route, dec1.blocks[2].mem.a_route)

    dec2 = SHRFDecoder(vocab_size=32, width=32, layers=3, mlp_hidden=48, context=16, cfg=dcfg)
    assert [b.mem.cfg.seed for b in dec2.blocks] == [5, 6, 7]
    assert not torch.allclose(dec2.blocks[0].mem.a_route, dec2.blocks[1].mem.a_route)

    dec3 = SHRFDecoder(
        vocab_size=32, width=32, layers=3, mlp_hidden=48, context=16,
        delta_cfg={"sem_heads": 2, "assoc_heads": 2, "assoc_slots": 4, "r_key": 8, "d_value": 8, "seed": 10},
        memory_mode="omega",
    )
    assert [b.mem.cfg.seed for b in dec3.blocks] == [10, 11, 12]
    assert not torch.allclose(dec3.blocks[0].mem.a_route, dec3.blocks[1].mem.a_route)

    ucfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=3, intermediate_size=48,
        layer_types="omega_v2",
    )
    udec = ucfg.build_decoder()
    assert [b.mem.cfg.seed for b in udec.blocks] == [0, 1, 2]
    assert not torch.allclose(udec.blocks[0].mem.a_route, udec.blocks[1].mem.a_route)

    # 2. SHRFConfig passed via shrf_cfg / cfg
    scfg = SHRFConfig(d_model=32, n_trees=2, depth=2, r_key=4, d_value=8, sketch_rank=4, seed=3)
    sdec = SHRFDecoder(vocab_size=32, width=32, layers=3, mlp_hidden=48, context=16, shrf_cfg=scfg, memory_mode="shrf")
    assert [b.mem.cfg.seed for b in sdec.blocks] == [3, 4, 5]
    assert not torch.allclose(sdec.blocks[0].mem.routing.dirs, sdec.blocks[1].mem.routing.dirs)


def test_p0_7_rope_layouts_caching_odd_head_dim_and_bias_stamp():
    # Reject odd head_dim whenever partial_rotary_factor > 0
    for layout in ("interleaved", "half", "half_zerotail"):
        with pytest.raises(ValueError, match="even"):
            AttentionConfig(d_model=20, num_heads=4, head_dim=5, partial_rotary_factor=0.5, rope_layout=layout)
        with pytest.raises(ValueError, match="even"):
            RotaryEmbedding(head_dim=5, partial_factor=0.5, layout=layout)

    # Odd head_dim allowed when partial_rotary_factor == 0.0
    cfg_nopos = AttentionConfig(d_model=20, num_heads=4, head_dim=5, partial_rotary_factor=0.0, rope_layout="half")
    layer_nopos = AttentionLayer(cfg_nopos).eval()
    y_nopos, _ = layer_nopos(torch.randn(1, 4, 20))
    assert y_nopos.shape == (1, 4, 20) and torch.isfinite(y_nopos).all()

    with pytest.raises(ValueError, match="rope_layout"):
        AttentionConfig(d_model=16, num_heads=2, rope_layout="unknown")

    # Verify standard HF split-half partial RoPE ("half") vs LFM3 zero-tail ("half_zerotail")
    torch.manual_seed(1007)
    B, H, T, D = 2, 3, 9, 16
    theta = 10000.0
    factor = 0.5
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    pos = torch.arange(T).unsqueeze(0).expand(B, T)

    rope_hf = RotaryEmbedding(D, theta=theta, partial_factor=factor, layout="half")
    q_hf, k_hf = rope_hf.apply(q, k, pos)

    # Standard HF partial RoPE reference: rotate ONLY [:rotary_dim], leave [rotary_dim:] untouched!
    rdim = int(D * factor) & ~1
    inv_hf = 1.0 / (theta ** (torch.arange(0, rdim, 2, dtype=torch.float32) / rdim))
    emb_hf = torch.cat((pos[..., None].float() * inv_hf, pos[..., None].float() * inv_hf), dim=-1)
    cos_hf, sin_hf = emb_hf.cos().unsqueeze(1), emb_hf.sin().unsqueeze(1)

    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    q_ref_hf = torch.cat(((q[..., :rdim] * cos_hf) + (_rot_half(q[..., :rdim]) * sin_hf), q[..., rdim:]), dim=-1)
    k_ref_hf = torch.cat(((k[..., :rdim] * cos_hf) + (_rot_half(k[..., :rdim]) * sin_hf), k[..., rdim:]), dim=-1)
    torch.testing.assert_close(q_hf, q_ref_hf, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_hf, k_ref_hf, atol=1e-6, rtol=1e-6)
    assert torch.equal(q_hf[..., rdim:], q[..., rdim:])
    assert torch.equal(k_hf[..., rdim:], k[..., rdim:])

    # LFM3 zero-tail convention ("half_zerotail")
    rope_zt = RotaryEmbedding(D, theta=theta, partial_factor=factor, layout="half_zerotail")
    q_zt, k_zt = rope_zt.apply(q, k, pos)
    angles = int(D * factor) // 2
    inv_zt = torch.cat((
        1.0 / (theta ** (torch.arange(0, 2 * angles, 2, dtype=torch.float32) / D)),
        torch.zeros(D // 2 - angles, dtype=torch.float32),
    ))
    emb_zt = torch.cat((pos[..., None].float() * inv_zt, pos[..., None].float() * inv_zt), dim=-1)
    cos_zt, sin_zt = emb_zt.cos().unsqueeze(1), emb_zt.sin().unsqueeze(1)
    q_ref_zt = (q * cos_zt) + (_rot_half(q) * sin_zt)
    torch.testing.assert_close(q_zt, q_ref_zt, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(q_hf, q_zt)

    # Full RoPE (partial_factor=1.0): "half" == "half_zerotail"
    q_h1, _ = RotaryEmbedding(D, theta=theta, partial_factor=1.0, layout="half").apply(q, k, pos)
    q_z1, _ = RotaryEmbedding(D, theta=theta, partial_factor=1.0, layout="half_zerotail").apply(q, k, pos)
    torch.testing.assert_close(q_h1, q_z1, atol=1e-6, rtol=1e-6)

    # Dynamic cos/sin cache growth + non-inference safety + no decoder cache-binding break
    with torch.inference_mode():
        rope_hf.apply(q, k, offset=0)
        assert rope_hf._cos_cache is not None and not rope_hf._cos_cache.is_inference()
        c0 = rope_hf._cache_len
        rope_hf.apply(q, k, offset=c0 + 50)
        assert rope_hf._cache_len >= c0 + 50 + T
        assert not rope_hf._cos_cache.is_inference()

    # Subsequent autograd forward using the populated cache must succeed
    q_grad = q.clone().requires_grad_(True)
    k_grad = k.clone().requires_grad_(True)
    qo, ko = rope_hf.apply(q_grad, k_grad, offset=0)
    (qo.sum() + ko.sum()).backward()
    assert q_grad.grad is not None and torch.isfinite(q_grad.grad).all()

    # Stream stamp includes biases (q/k/v/o/gate_proj.bias)
    layer_b = AttentionLayer(AttentionConfig(d_model=16, num_heads=4, num_kv_heads=2, bias=True, head_gate=True)).eval()
    for mod in (layer_b.q_proj, layer_b.k_proj, layer_b.v_proj, layer_b.o_proj, layer_b.gate_proj):
        st = layer_b.init_state(1)
        layer_b(torch.randn(1, 2, 16), st)
        with torch.no_grad():
            mod.bias.add_(0.5)
        with pytest.raises(ValueError, match="Attention parameters changed"):
            layer_b(torch.randn(1, 1, 16), st)

    # SHRFUniversalConfig.attention_bias forwards bias=True to GQA and SWA blocks
    ucfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, intermediate_size=32,
        layer_types=["gqa", "swa"], num_attention_heads=2, num_key_value_heads=2,
        attention_bias=True,
    )
    dec_b = ucfg.build_decoder()
    assert dec_b.blocks[0].mem.q_proj.bias is not None
    assert dec_b.blocks[1].mem.o_proj.bias is not None
    assert SHRFUniversalConfig.from_dict(ucfg.to_dict()).attention_bias is True


def test_p0_8_episodic_bridge_train_eval_parity_and_per_row_eviction():
    torch.manual_seed(1008)
    bridge = EpisodicBridge(width=16, ep_dim=8, top_k=2, write_threshold=0.5, block_size=6)
    with torch.no_grad():
        bridge.ep_out.weight.normal_(std=0.3)
        bridge.ep_rgate.bias.fill_(1.5)

    # 1. All tokens rejected (w_gate < write_threshold): train and eval MUST both give zero episodic delta.
    with torch.no_grad():
        bridge.ep_wgate.weight.zero_()
        bridge.ep_wgate.bias.fill_(-5.0)
    h = torch.randn(2, 10, 16)
    bridge.train()
    out_train_rej = bridge(h.clone().requires_grad_(True))
    bridge.eval()
    with torch.no_grad():
        out_eval_rej = bridge(h)
    torch.testing.assert_close(out_train_rej.detach(), h, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_eval_rej, h, atol=1e-6, rtol=1e-6)

    # 2. Mixed accepted/rejected tokens with T > block_size: exact train/eval parity AND non-zero w_gate grad.
    with torch.no_grad():
        bridge.ep_wgate.weight.normal_(std=1.2)
        bridge.ep_wgate.bias.fill_(0.0)
    h_long = torch.randn(2, 20, 16)  # 20 > block_size=6
    bridge.train()
    bridge.zero_grad(set_to_none=True)
    out_train = bridge(h_long, episodic_capacity=16)
    out_train.square().mean().backward()
    assert bridge.ep_wgate.weight.grad is not None
    assert float(bridge.ep_wgate.weight.grad.abs().max()) > 0.0

    bridge.eval()
    with torch.no_grad():
        out_eval = bridge(h_long, episodic_capacity=16)
    torch.testing.assert_close(out_train.detach(), out_eval, atol=1e-5, rtol=1e-5)

    # 3. Per-row FIFO carry eviction when B > 1 and cap is tight (cap=4, block_size=4, T=12):
    # Chunk 0 (0..4): row 0 active (4 writes), row 1 inactive (0 writes)
    # Chunk 1 (4..8): row 0 inactive (0 writes), row 1 active (4 writes)
    # Chunk 2 (8..12): row 0 must still see its 4 entries from Chunk 0 (identical to B=1 single-row run)!
    bridge_ev = EpisodicBridge(width=16, ep_dim=8, top_k=2, write_threshold=0.5, block_size=4).eval()
    with torch.no_grad():
        bridge_ev.ep_out.weight.normal_(std=0.4)
        bridge_ev.ep_rgate.bias.fill_(2.0)
        bridge_ev.ep_wgate.weight.zero_()
        bridge_ev.ep_wgate.bias.fill_(3.0)  # all valid tokens pass threshold
    h_b2 = torch.randn(2, 12, 16)
    mask_b2 = torch.tensor([
        [True, True, True, True, False, False, False, False, True, True, True, True],
        [False, False, False, False, True, True, True, True, True, True, True, True],
    ], dtype=torch.bool)
    with torch.no_grad():
        out_batched = bridge_ev(h_b2, valid_mask=mask_b2, episodic_capacity=4)
        out_row0 = bridge_ev(h_b2[0:1], valid_mask=mask_b2[0:1], episodic_capacity=4)
        out_row1 = bridge_ev(h_b2[1:2], valid_mask=mask_b2[1:2], episodic_capacity=4)
    torch.testing.assert_close(out_batched[0:1], out_row0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_batched[1:2], out_row1, atol=1e-5, rtol=1e-5)


def test_p0_9_ponder_parity_all_modes_and_init_scale():
    torch.manual_seed(1009)
    layers = 4
    dec = SHRFDecoder(
        vocab_size=32, width=32, layers=layers, mlp_hidden=48, context=16,
        memory_mode="omega", delta_cfg={"load_balance_weight": 0.0},
        ponder_steps=4, ponder_threshold=0.5, ponder_aux_weight=0.1,
    )
    # Check scaled residual init of ponder_proj.weight
    expected_std = 0.02 / math.sqrt(2 * layers)
    actual_std = float(dec.ponder_proj.weight.detach().std())
    assert actual_std < expected_std * 2.5

    # Strongly trigger halt_p > 0.5 on step 0 to expose any early-exit divergence
    with torch.no_grad():
        dec.ponder_halt.weight.normal_(std=1.0)
        dec.ponder_halt.bias.fill_(2.5)
        dec.ponder_proj.weight.normal_(std=0.25)

    ids = torch.randint(0, 32, (2, 8))

    dec.train()
    with fast_mode(False):
        l_tr_safe, _, a_tr_safe = dec(ids)
    with fast_mode(True):
        l_tr_fast, _, a_tr_fast = dec(ids)
    (l_tr_safe.square().mean() + a_tr_safe).backward()
    assert dec.ponder_halt.bias.grad is not None and abs(float(dec.ponder_halt.bias.grad)) > 0.0

    dec.eval()
    with torch.no_grad():
        with fast_mode(False):
            l_ev_safe, _, a_ev_safe = dec(ids)
        with fast_mode(True):
            l_ev_fast, _, a_ev_fast = dec(ids)
        # Prefill vs token-by-token step decode parity
        cache = dec.new_cache(2)
        step_logits = [dec(ids[:, t : t + 1], cache)[0] for t in range(ids.shape[1])]
        l_step = torch.cat(step_logits, dim=1)

    for cand in (l_tr_fast.detach(), l_ev_safe, l_ev_fast, l_step):
        torch.testing.assert_close(cand, l_tr_safe.detach(), atol=1e-5, rtol=1e-5)
    for acand in (a_tr_fast.detach(), a_ev_safe, a_ev_fast):
        torch.testing.assert_close(acand, a_tr_safe.detach(), atol=1e-5, rtol=1e-5)


def test_p0_10_optimizer_param_groups_excludes_routing_and_conv():
    dec = SHRFDecoder(
        vocab_size=32, width=32, layers=4, mlp_hidden=48, context=16,
        layer_types=["omega", "local", "gated_local", "gqa"],
        delta_cfg={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 8, "d_value": 8, "use_short_conv": True},
        local_lags=3,
    )
    groups = optimizer_param_groups(dec, weight_decay=0.1)
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay_ids = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}

    checked = {"a_route": 0, "short_conv.weight": 0, "taps": 0, "linear_w": 0}
    for name, p in dec.named_parameters():
        if name.endswith(".a_route"):
            assert id(p) in no_decay_ids and id(p) not in decay_ids
            checked["a_route"] += 1
        elif name.endswith(".short_conv.weight"):
            assert id(p) in no_decay_ids and id(p) not in decay_ids
            checked["short_conv.weight"] += 1
        elif name.endswith(".taps"):
            assert id(p) in no_decay_ids and id(p) not in decay_ids
            checked["taps"] += 1
        elif name.endswith(".W_o.weight") or name.endswith(".q_proj.weight"):
            assert id(p) in decay_ids
            checked["linear_w"] += 1
    assert all(v > 0 for v in checked.values()), checked


def test_p0_14_trace_safe_moe_export_and_eval_aux(tmp_path):
    torch.manual_seed(1014)
    # 1. Eval last_aux is non-zero and ignores padding tokens
    moe = SwiGLUMoE(16, 24, num_experts=4, top_k=2, aux_weight=0.05).eval()
    x_clean = torch.randn(1, 5, 16)
    x_pad = torch.cat((x_clean, torch.randn(1, 4, 16)), dim=1)
    mask = torch.tensor([[True] * 5 + [False] * 4])
    with torch.no_grad():
        y_clean = moe(x_clean)
        aux_clean = moe.last_aux.clone()
        y_pad = moe(x_pad, valid_mask=mask)
        aux_pad = moe.last_aux.clone()
    assert float(aux_clean) > 0.0
    torch.testing.assert_close(aux_pad, aux_clean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_pad[:, :5], y_clean, atol=1e-5, rtol=1e-5)

    # 2. ONNX trace branch matches eager dispatch for any shape/mask
    with torch.no_grad(), patch("torch.onnx.is_in_onnx_export", return_value=True):
        y_onnx_clean = moe(x_clean)
        y_onnx_pad = moe(x_pad, valid_mask=mask)
    torch.testing.assert_close(y_onnx_clean, y_clean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_onnx_pad, y_pad, atol=1e-5, rtol=1e-5)

    # 3. Full TorchScript export with MoE + Ponder + Hybrid (omega, gqa, swa) across dynamic (B, T)
    cfg = SHRFUniversalConfig(
        vocab_size=48, hidden_size=32, num_hidden_layers=3, intermediate_size=48,
        layer_types=["omega", "gqa", "swa"], sliding_window=6,
        num_attention_heads=4, num_key_value_heads=2,
        num_experts=4, num_experts_per_tok=2, ponder_steps=2,
    )
    model = SHRFForCausalLM(cfg).eval()
    ts_path = model.export_torchscript(tmp_path / "moe_hybrid.pt", seq_len=6)
    loaded = torch.jit.load(str(ts_path))
    for shape in [(1, 6), (2, 11), (3, 4), (4, 15)]:
        ids = torch.randint(0, 48, shape)
        with torch.no_grad():
            ref = model(ids).logits
            got = loaded(ids)
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_p1_chunked_losses_grads_and_fast_mode():
    torch.manual_seed(1101)
    N, D, V = 37, 24, 64
    h = torch.randn(N, D, requires_grad=True)
    w = torch.randn(V, D, requires_grad=True)
    t = torch.randint(0, V, (N,))
    t[::5] = -100
    tw = (torch.rand(N) + 0.2).requires_grad_(True)

    for reduction in ("mean", "sum"):
        for use_tw in (False, True):
            for fast in (False, True):
                h1 = h.detach().clone().requires_grad_(True)
                w1 = w.detach().clone().requires_grad_(True)
                tw1 = tw.detach().clone().requires_grad_(True) if use_tw else None
                with fast_mode(fast):
                    loss_c = chunked_cross_entropy(
                        h1, w1, t, ignore_index=-100, chunk_tokens=7,
                        token_weights=tw1, reduction=reduction,
                    )
                grads_c = torch.autograd.grad(loss_c, (h1, w1, tw1) if use_tw else (h1, w1))

                h2 = h.detach().clone().requires_grad_(True)
                w2 = w.detach().clone().requires_grad_(True)
                tw2 = tw.detach().clone().requires_grad_(True) if use_tw else None
                logits_d = F.linear(h2, w2).float()
                valid = t != -100
                if not use_tw:
                    loss_d = F.cross_entropy(logits_d, t, ignore_index=-100, reduction=reduction)
                else:
                    ce = F.cross_entropy(logits_d, t.masked_fill(~valid, 0), reduction="none") * valid.float()
                    loss_d = (ce * tw2).sum()
                    if reduction == "mean":
                        loss_d = loss_d / (tw2 * valid.float()).sum().clamp_min(1e-8)
                grads_d = torch.autograd.grad(loss_d, (h2, w2, tw2) if use_tw else (h2, w2))

                torch.testing.assert_close(loss_c, loss_d, atol=1e-5, rtol=1e-5)
                for gc, gd in zip(grads_c, grads_d, strict=True):
                    torch.testing.assert_close(gc, gd, atol=1e-4, rtol=1e-4)

    # All-ignored CE loss returns 0 with zero finite gradients
    t_ign = torch.full((N,), -100, dtype=torch.long)
    h3 = h.detach().clone().requires_grad_(True)
    w3 = w.detach().clone().requires_grad_(True)
    with fast_mode(True):
        l_ign = chunked_cross_entropy(h3, w3, t_ign, reduction="sum")
    assert float(l_ign) == 0.0
    gh, gw = torch.autograd.grad(l_ign, (h3, w3))
    assert torch.equal(gh, torch.zeros_like(gh)) and torch.equal(gw, torch.zeros_like(gw))

    # chunked_kl_divergence parity (fast_mode True & False, masked & all-False mask)
    sh = torch.randn(2, 9, D, requires_grad=True)
    th = torch.randn(2, 9, D)
    ws = torch.randn(V, D, requires_grad=True)
    wt = torch.randn(V, D)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    for fast in (False, True):
        sh1 = sh.detach().clone().requires_grad_(True)
        ws1 = ws.detach().clone().requires_grad_(True)
        with fast_mode(fast):
            kl_c = chunked_kl_divergence(sh1, ws1, th, wt, mask=mask, temperature=1.7, chunk_tokens=5)
        g_c = torch.autograd.grad(kl_c, (sh1, ws1))

        sh2 = sh.detach().clone().requires_grad_(True)
        ws2 = ws.detach().clone().requires_grad_(True)
        slp = F.log_softmax((sh2[mask] @ ws2.T).float() / 1.7, dim=-1)
        tlp = F.log_softmax((th[mask] @ wt.T).float() / 1.7, dim=-1)
        kl_d = F.kl_div(slp, tlp, reduction="batchmean", log_target=True) * (1.7 ** 2)
        g_d = torch.autograd.grad(kl_d, (sh2, ws2))
        torch.testing.assert_close(kl_c, kl_d, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_c[0], g_d[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(g_c[1], g_d[1], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p1_chunked_ce_cuda_peak_vram_under_220_mib():
    for dt in (torch.float32, torch.float16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        h = torch.randn(4096, 512, device="cuda", dtype=dt, requires_grad=True)
        w = torch.randn(32768, 512, device="cuda", dtype=dt, requires_grad=True)
        t = torch.randint(0, 32768, (4096,), device="cuda")
        loss = chunked_cross_entropy(h, w, t, chunk_tokens=512)
        loss.backward()
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        assert peak_mib < 220.0, f"Expected < 220 MiB for {dt}, got {peak_mib:.1f} MiB"
        assert torch.isfinite(loss) and torch.isfinite(h.grad).all() and torch.isfinite(w.grad).all()
        del h, w, t, loss


def test_p1_generate_b4_unmasked_and_partial_eos_parity():
    torch.manual_seed(1102)
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=24, num_hidden_layers=2, intermediate_size=48,
        layer_types=["gqa", "omega"], num_attention_heads=4, num_key_value_heads=2,
        eos_token_id=None, pad_token_id=0,
    )
    model = SHRFForCausalLM(cfg).eval()
    prompts = torch.randint(1, 32, (4, 6))

    # 1. No EOS triggered: B=4 unmasked fast path matches B=1 per-row generation exactly.
    gen_b4 = model.generate(prompts, max_new_tokens=8, temperature=0.0, fast=True)
    for b in range(4):
        gen_b1 = model.generate(prompts[b : b + 1], max_new_tokens=8, temperature=0.0, fast=True)
        assert torch.equal(gen_b4[b], gen_b1[0])

    # 2. Mid-generation EOS triggered on one row: finished row gets padded while other rows match B=1!
    eos_tok = int(gen_b4[1, 6].item())
    first_hit = int((gen_b4[1, 6:] == eos_tok).nonzero()[0].item())
    gen_eos = model.generate(prompts, max_new_tokens=8, temperature=0.0, eos_token_id=eos_tok, fast=True)
    gen_eos_safe = model.generate(prompts, max_new_tokens=8, temperature=0.0, eos_token_id=eos_tok, fast=False)
    assert torch.equal(gen_eos, gen_eos_safe)
    assert int(gen_eos[1, 6 + first_hit].item()) == eos_tok
    if gen_eos.shape[1] > 6 + first_hit + 1:
        assert torch.equal(gen_eos[1, 6 + first_hit + 1 :], torch.zeros_like(gen_eos[1, 6 + first_hit + 1 :]))
    for b in range(4):
        if not bool((gen_b4[b, 6:] == eos_tok).any()):
            assert torch.equal(gen_eos[b, : gen_b4.shape[1]], gen_b4[b, : gen_eos.shape[1]])


def test_p1_attention_qkv_cache_invalidation_and_batched_swa_parity():
    torch.manual_seed(1103)
    # 1. Fused QKV cache invalidates on in-place weight/bias mutation AND parameter replacement
    layer = AttentionLayer(AttentionConfig(d_model=24, num_heads=6, num_kv_heads=2, bias=True)).eval()
    x = torch.randn(2, 5, 24)
    with torch.no_grad():
        y0, _ = layer(x)
        layer.q_proj.weight.add_(0.3)
        y1, _ = layer(x)
        layer.k_proj.bias.add_(0.5)
        y2, _ = layer(x)
        layer.v_proj.weight = torch.nn.Parameter(torch.randn_like(layer.v_proj.weight))
        y3, _ = layer(x)
    assert float((y1 - y0).abs().max()) > 1e-3
    assert float((y2 - y1).abs().max()) > 1e-3
    assert float((y3 - y2).abs().max()) > 1e-3

    # 2. Batched SWA train forward + backward parity against dense reference (T > max(w, 128))
    swa = AttentionLayer(AttentionConfig(d_model=32, num_heads=4, num_kv_heads=2, window_size=16)).train()
    xs = torch.randn(2, 180, 32, requires_grad=True)
    y_swa, _ = swa(xs)
    g_swa = torch.autograd.grad(y_swa.square().sum(), (xs, swa.q_proj.weight, swa.k_proj.weight, swa.v_proj.weight))

    # Reference via chunk-by-chunk sequential streaming (exercises non-batched path)
    xs2 = xs.detach().clone().requires_grad_(True)
    st = swa.init_state(2)
    outs = []
    for start in range(0, 180, 36):
        o, st = swa(xs2[:, start : start + 36], st)
        outs.append(o)
    y_ref = torch.cat(outs, dim=1)
    g_ref = torch.autograd.grad(y_ref.square().sum(), (xs2, swa.q_proj.weight, swa.k_proj.weight, swa.v_proj.weight))
    torch.testing.assert_close(y_swa, y_ref, atol=1e-4, rtol=1e-4)
    for ga, gb in zip(g_swa, g_ref, strict=True):
        torch.testing.assert_close(ga, gb, atol=1e-4, rtol=1e-4)


def test_p1_omega_v3_defaults_and_backwards_compat(tmp_path):
    # omega_v2_defaults remains unchanged
    v2 = omega_v2_defaults(512)
    assert v2["sem_heads"] == 2 and v2["assoc_slots"] == 16 and v2["r_key"] == 12 and v2["d_value"] == 16

    # omega_v3_defaults scales cleanly
    v3_512 = omega_v3_defaults(512)
    assert v3_512["sem_heads"] == 4
    assert v3_512["r_key"] == 64 and v3_512["d_value"] == 64
    assert v3_512["assoc_slots"] == 4 and v3_512["assoc_top_k"] == 2
    assert v3_512["use_rope"] and v3_512["use_short_conv"] and v3_512["use_output_norm"] and v3_512["use_output_gate"]

    v3_256 = omega_v3_defaults(256)
    assert v3_256["sem_heads"] == 2 and v3_256["r_key"] == 64 and v3_256["d_value"] == 64

    # Build & roundtrip SHRFForCausalLM with layer_types="omega_v3"
    cfg = SHRFUniversalConfig(
        vocab_size=48, hidden_size=64, num_hidden_layers=2, intermediate_size=96,
        layer_types="omega_v3",
    )
    model = SHRFForCausalLM(cfg).eval()
    assert model.model.blocks[0].mem.cfg.use_output_gate is True
    assert model.model.blocks[0].mem.cfg.assoc_slots == 4
    save_dir = tmp_path / "omega_v3"
    model.save_pretrained(save_dir, use_safetensors=False)
    reloaded = SHRFForCausalLM.from_pretrained(save_dir).eval()
    ids = torch.randint(0, 48, (2, 8))
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, reloaded(ids).logits, atol=1e-5, rtol=1e-5)
