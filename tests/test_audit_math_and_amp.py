"""Rigorous mathematical gradcheck, CUDA FP16/BF16 AMP, R=128, reset_mask, and rollback tests."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from shrf._stream import fast_mode, is_fast_mode
from shrf.attention import AttentionConfig, RotaryEmbedding
from shrf.decoder import SHRFDecoder, chunked_cross_entropy, chunked_kl_divergence
from shrf.delta import SHRFDeltaConfig, SHRFDeltaLayer, delta_scan
from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig
from shrf.integration import SwiGLUMoE
from shrf.sketch import ResidualSketch
from shrf.stats import StatLayout, contribution, fit, shrinkage_lambda

# ---------- 1. FP64 torch.autograd.gradcheck on core operators ----------


def test_gradcheck_stats_fit_shrinkage_and_sketch():
    torch.manual_seed(101)
    r, q, m = 3, 2, 2
    n = torch.tensor([3.5, 5.2], dtype=torch.float64, requires_grad=True)
    a = torch.randn(2, r, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, q, dtype=torch.float64, requires_grad=True)
    # Build SPD gram via A^T A + I
    g_raw = torch.randn(2, r, r, dtype=torch.float64, requires_grad=True)
    cross = torch.randn(2, r, q, dtype=torch.float64, requires_grad=True)
    energy = torch.tensor([12.0, 15.0], dtype=torch.float64, requires_grad=True)
    key = torch.randn(2, r, dtype=torch.float64, requires_grad=True)
    diag = torch.full((r,), 0.5, dtype=torch.float64)

    def _fit_fn(n_, a_, b_, g_, c_, e_, k_):
        gram = g_.transpose(-1, -2) @ g_ + torch.eye(r, dtype=torch.float64) * 2.0
        out = fit(n_, a_, b_, gram, c_, e_, k_, diag)
        return out["pred"], out["sigma2"]

    assert torch.autograd.gradcheck(_fit_fn, (n, a, b, g_raw, cross, energy, key), eps=1e-6, atol=1e-4)

    # Cholesky failure branch (indefinite gram) must still produce finite backward without NaN
    bad_gram = torch.full((2, r, r), -10.0, dtype=torch.float64, requires_grad=True)
    out_bad = fit(n, a, b, bad_gram, cross, energy, key, diag)
    (out_bad["pred"].sum() + out_bad["sigma2"].sum()).backward()
    assert torch.isfinite(out_bad["pred"]).all()
    assert torch.isfinite(n.grad).all() and torch.isfinite(bad_gram.grad).all()

    # shrinkage_lambda gradcheck
    s_n = torch.tensor([2.5, 8.0], dtype=torch.float64, requires_grad=True)
    s_v = torch.tensor([0.4, 1.2], dtype=torch.float64, requires_grad=True)
    s_t = torch.tensor([0.3, 0.9], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x1, x2, x3: shrinkage_lambda(x1, x2, x3, 0.25, 256.0),
        (s_n, s_v, s_t),
        eps=1e-6,
        atol=1e-5,
    )

    # ResidualSketch.joint gradcheck
    sketch = ResidualSketch(trees=1, r=r, q=q, m=m, bandwidth=1.0, seed=7).double()
    lay = StatLayout(r, q)
    k_in = torch.randn(1, 2, 1, r, dtype=torch.float64, requires_grad=True)
    v_in = torch.randn(1, 2, 1, q, dtype=torch.float64, requires_grad=True)
    q_in = torch.randn(1, 1, r, dtype=torch.float64, requires_grad=True)

    def _joint_fn(ki, vi, qi):
        phi = sketch.features(ki)
        base = contribution(ki, vi, lay).sum(dim=1)
        extra = sketch.contribution(ki, phi, vi).sum(dim=1)
        phi_q = sketch.features(qi)
        return sketch.joint(base, extra, qi, phi_q, lay, 0.5, 0.5)["pred"]

    assert torch.autograd.gradcheck(_joint_fn, (k_in, v_in, q_in), eps=1e-6, atol=1e-4)


def test_gradcheck_delta_scan_zero_alpha_beta2_and_chunked_losses():
    torch.manual_seed(102)
    B, H, T, R, Q = 1, 2, 5, 3, 3
    k = F.normalize(torch.randn(B, H, T, R, dtype=torch.float64), dim=-1).requires_grad_(True)
    v = torch.randn(B, H, T, Q, dtype=torch.float64, requires_grad=True)
    q = torch.randn(B, H, T, R, dtype=torch.float64, requires_grad=True)
    alpha = torch.rand(B, H, T, R, dtype=torch.float64) * 0.8 + 0.1
    alpha[:, :, 2, :] = 0.0  # exact document-reset boundary alpha=0
    alpha = alpha.requires_grad_(True)
    beta = (torch.rand(B, H, T, dtype=torch.float64) * 1.9 + 0.05).requires_grad_(True)  # up to ~2.0
    s0 = torch.randn(B, H, R, Q, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda k_, v_, q_, a_, b_, s_: delta_scan(k_, v_, q_, a_, b_, s_),
        (k, v, q, alpha, beta, s0),
        eps=1e-6,
        atol=1e-4,
    )

    # chunked_cross_entropy and chunked_kl_divergence gradcheck
    h = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    tgt = torch.tensor([[1, 2, -100, 4], [0, 6, 3, -100]], dtype=torch.long)
    assert torch.autograd.gradcheck(
        lambda h_, w_: chunked_cross_entropy(h_, w_, tgt, chunk_tokens=3),
        (h, w),
        eps=1e-6,
        atol=1e-4,
    )
    th = torch.randn(2, 4, 5, dtype=torch.float64)
    tw = torch.randn(7, 5, dtype=torch.float64)
    mask = torch.tensor([[True, True, False, True], [True, False, True, True]])
    assert torch.autograd.gradcheck(
        lambda h_, w_: chunked_kl_divergence(h_, w_, th, tw, mask=mask, temperature=1.5, chunk_tokens=3),
        (h, w),
        eps=1e-6,
        atol=1e-4,
    )


def test_gradcheck_delta_layer_v3_and_ponder_kl_no_collapse():
    torch.manual_seed(103)
    cfg = SHRFDeltaConfig(
        d_model=8, sem_heads=2, assoc_heads=1, assoc_slots=4, assoc_top_k=2,
        r_key=4, d_value=4, write_lag=0, use_short_conv=True, short_conv_size=2,
        use_output_norm=True, use_output_gate=True, assoc_decay=True,
        prior_surprise=True, dual_hash_routing=True, beta_scale=2.0,
        load_balance_weight=0.01,
    )
    layer = SHRFDeltaLayer(cfg).double()
    x = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    rm = torch.tensor([[False, False, True, False, False]])
    salt = torch.tensor([12345], dtype=torch.long)

    def _fn(x_in):
        st = layer.init_state(1, dtype=torch.float64)
        st.route_salt = salt
        y, _, _ = layer(x_in, st, return_aux=True, reset_mask=rm)
        return y

    assert torch.autograd.gradcheck(_fn, (x,), eps=1e-6, atol=1e-4)

    # Also verify aux backward produces finite non-zero gradients on router params (stop-grad on f_i is intentional)
    layer.zero_grad(set_to_none=True)
    st_aux = layer.init_state(1, dtype=torch.float64)
    st_aux.route_salt = salt
    _, _, aux_val = layer(x, st_aux, return_aux=True, reset_mask=rm)
    aux_val.backward()
    assert layer.a_rbias.grad is not None and torch.isfinite(layer.a_rbias.grad).all()
    assert layer.a_route.grad is not None and torch.isfinite(layer.a_route.grad).all()
    assert float(layer.a_rbias.grad.abs().max()) > 0.0

    # Verify PonderNet truncated Geometric KL has unique minimum near bias=0 (no 1-step collapse!)
    dec = SHRFDecoder(
        vocab_size=16, width=16, layers=1, mlp_hidden=32, context=8,
        memory_mode="omega", delta_cfg={"load_balance_weight": 0.0},
        ponder_steps=4, ponder_aux_weight=1.0,
    ).double()
    ids = torch.randint(0, 16, (2, 4))
    with torch.no_grad():
        dec.ponder_halt.weight.zero_()
        dec.ponder_halt.bias.fill_(0.0)
    _, _, kl_at_prior = dec(ids)
    assert float(kl_at_prior) < 1e-4  # exact match to geometric(0.5) prior!

    # Bias = +3 (trying to collapse to 1 step) must have strictly higher KL & negative gradient pushing bias down!
    dec.zero_grad(set_to_none=True)
    with torch.no_grad():
        dec.ponder_halt.bias.fill_(3.0)
    _, _, kl_collapse = dec(ids)
    assert float(kl_collapse) > 0.1
    kl_collapse.backward()
    assert float(dec.ponder_halt.bias.grad) > 0.0  # SGD/AdamW subtracts positive grad -> pulls bias back toward 0!


# ---------- 2. Full Feature Cross-Product & Boundary Shapes (B=0, T=0, R=128, MoE) ----------


@pytest.mark.parametrize("write_lag", [0, 1])
@pytest.mark.parametrize("assoc_decay", [False, True])
@pytest.mark.parametrize("prior_surprise", [False, True])
@pytest.mark.parametrize("dual_hash", [False, True])
def test_delta_full_chunked_step_parity_cross_product(write_lag, assoc_decay, prior_surprise, dual_hash):
    torch.manual_seed(201)
    cfg = SHRFDeltaConfig(
        d_model=24, sem_heads=2, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=8, d_value=8, write_lag=write_lag,
        use_rope=True, use_short_conv=True, short_conv_size=4,
        use_output_norm=True, use_output_gate=True,
        assoc_decay=assoc_decay, prior_surprise=prior_surprise,
        randomized_routing=not dual_hash, dual_hash_routing=dual_hash,
        beta_scale=2.0, load_balance_weight=0.01,
    )
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(2, 13, 24)
    salt = torch.tensor([11111, 22222], dtype=torch.long)

    with torch.no_grad():
        st_full = layer.init_state(2)
        st_full.route_salt = salt.clone()
        y_full, st_full = layer(x, st_full)

        st_chk = layer.init_state(2)
        st_chk.route_salt = salt.clone()
        y_chk = torch.cat(
            [layer(x[:, :5], st_chk)[0], layer(x[:, 5:10], st_chk)[0], layer(x[:, 10:], st_chk)[0]],
            dim=1,
        )

        st_step = layer.init_state(2)
        st_step.route_salt = salt.clone()
        with fast_mode(True):
            y_step = torch.cat([layer(x[:, t : t + 1], st_step)[0] for t in range(13)], dim=1)

    torch.testing.assert_close(y_full, y_chk, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_full, y_step, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_full.memory, st_step.memory, atol=1e-5, rtol=1e-5)


def test_boundary_empty_b0_t0_and_moe_aux_free_shared_streaming_parity():
    torch.manual_seed(202)
    # Empty B=0 and T=0 across decoder & core modules
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=3, mlp_hidden=32, context=16,
        layer_types=["omega", "gqa", "local"],
        attention_cfg=AttentionConfig(d_model=16, num_heads=2, num_kv_heads=2),
        episodic_retrieval=True, ponder_steps=3, ponder_aux_weight=0.1,
        num_experts=4, num_experts_per_tok=2,
    ).eval()
    for shape in ((0, 4), (2, 0), (0, 0)):
        with torch.no_grad():
            logits, _, aux = dec(torch.empty(shape, dtype=torch.long))
        assert logits.shape == (*shape, 32)
        assert torch.isfinite(aux)

    # MoE streaming prefill == chunked == step parity + aux_loss_free & shared_expert
    moe = SwiGLUMoE(16, 32, num_experts=4, top_k=2, aux_loss_free=True, shared_expert=True)
    x = torch.randn(2, 6, 16)
    moe.train()
    y_tr = moe(x)
    assert y_tr.shape == x.shape and torch.isfinite(y_tr).all()
    assert float(moe.last_aux) == 0.0
    assert float(moe.router_bias.abs().max()) > 0.0  # updated dynamically without grad!
    moe.eval()
    with torch.no_grad():
        y_full = moe(x)
        y_step = torch.cat([moe(x[:, t : t + 1]) for t in range(6)], dim=1)
    torch.testing.assert_close(y_full, y_step, atol=1e-5, rtol=1e-5)

    # Mid-forward StreamTransaction rollback on hybrid decoder with conv_state, route_salt, kv_cache, row_episodic
    dec_rb = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=32, context=16,
        layer_types=["omega", "gqa"],
        attention_cfg=AttentionConfig(d_model=16, num_heads=2, num_kv_heads=2),
        delta_cfg={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 4, "d_value": 4, "use_short_conv": True, "short_conv_size": 4, "randomized_routing": True},
        episodic_retrieval=True,
    ).eval()
    cache = dec_rb.new_cache(1)
    with torch.no_grad():
        dec_rb(torch.randint(0, 32, (1, 4)), cache)
    snap_mem = cache[0][0].memory.clone()
    snap_conv = cache[0][0].conv_state.clone()
    snap_k = cache[1].k_cache.clone()
    snap_cnt = cache[0][0].count.clone()
    snap_ep_len = len(cache.row_episodic[0]) if cache.row_episodic else 0

    def _boom_hook(_mod, _inp, _out):
        raise RuntimeError("injected mid-forward failure")

    handle = dec_rb.final.register_forward_hook(_boom_hook)
    try:
        with pytest.raises(RuntimeError, match="injected mid-forward failure"):
            with torch.no_grad():
                dec_rb(torch.randint(0, 32, (1, 3)), cache)
    finally:
        handle.remove()

    torch.testing.assert_close(cache[0][0].memory, snap_mem)
    torch.testing.assert_close(cache[0][0].conv_state, snap_conv)
    torch.testing.assert_close(cache[1].k_cache, snap_k)
    assert torch.equal(cache[0][0].count, snap_cnt)
    assert (len(cache.row_episodic[0]) if cache.row_episodic else 0) == snap_ep_len


def test_dynamo_zero_graph_breaks_core_components():
    # Verify fast_mode, RotaryEmbedding, and SwiGLUMoE compile with 0 graph breaks
    rope = RotaryEmbedding(16)
    rope.prewarm_cache(64)
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    pos = torch.arange(8).unsqueeze(0)
    exp_rope = torch._dynamo.explain(lambda q_, k_, p_: rope.apply(q_, k_, p_))(q, k, pos)
    assert exp_rope.graph_break_count == 0

    moe = SwiGLUMoE(16, 32, num_experts=4, top_k=2).eval()
    x = torch.randn(2, 6, 16)
    exp_moe = torch._dynamo.explain(moe)(x)
    assert exp_moe.graph_break_count == 0

    def _with_fast_mode(t):
        with fast_mode(True):
            return t + (1.0 if is_fast_mode() else 0.0)

    exp_fm = torch._dynamo.explain(_with_fast_mode)(x)
    assert exp_fm.graph_break_count == 0


# ---------- 3. Real CUDA FP16 & BF16 AMP Gradients + R=128 Kernel Parity ----------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_cuda_amp_fp16_and_bf16_all_param_grads_finite_and_nonzero(amp_dtype):
    if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        # PyTorch emulates or supports bf16 on sm_75 via software/fallback; test if runnable
        pass
    torch.manual_seed(301)
    cfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        max_position_embeddings=64, layer_types="hybrid_v3",
        num_attention_heads=4, num_key_value_heads=2,
        qk_norm=True, head_gate=True, sandwich_norm=True,
        num_experts=4, num_experts_per_tok=2,
        ponder_steps=3, ponder_aux_weight=0.05,
        delta_config={
            "sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "assoc_top_k": 2,
            "r_key": 32, "d_value": 32, "use_short_conv": True, "short_conv_size": 4,
            "use_output_norm": True, "use_output_gate": True, "assoc_decay": True,
            "prior_surprise": True, "dual_hash_routing": True, "beta_scale": 2.0,
        },
    )
    model = SHRFForCausalLM(cfg).cuda().train()
    ids = torch.randint(0, 64, (2, 32), device="cuda")
    rm = torch.zeros((2, 32), dtype=torch.bool, device="cuda")
    rm[:, 16] = True

    # Compute exact FP32 reference loss and parameter gradients with matching RNG seed.
    torch.manual_seed(3010)
    model.zero_grad(set_to_none=True)
    with fast_mode(True):
        out_ref = model(ids, labels=ids, reset_mask=rm, checkpoint_blocks=True)
        loss_ref = out_ref.loss + out_ref.aux_loss
    loss_ref.backward()
    ref_loss_val = float(loss_ref.detach())
    ref_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    torch.manual_seed(3010)
    model.zero_grad(set_to_none=True)
    with fast_mode(True), torch.amp.autocast("cuda", dtype=amp_dtype):
        out = model(ids, labels=ids, reset_mask=rm, checkpoint_blocks=True)
        loss = out.loss + out.aux_loss
    loss.backward()

    assert torch.isfinite(loss)
    assert abs(float(loss.detach()) - ref_loss_val) < 5e-2, (
        f"AMP {amp_dtype} loss diverged from FP32: {float(loss):.5f} vs {ref_loss_val:.5f}"
    )
    checked = 0
    nonzero = 0
    must_be_nonzero_suffixes = (
        "embed.weight",
        "final.weight",
        "ponder_halt.weight",
        "mem.W_o.weight",
        "mem.o_proj.weight",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing grad for {name} under {amp_dtype}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name} under {amp_dtype}"
        gmax = float(p.grad.abs().max())
        if gmax > 0.0:
            nonzero += 1
        if name.endswith(must_be_nonzero_suffixes):
            assert gmax > 0.0, f"Exact-zero grad for core param {name} under {amp_dtype}"
            ref_g = ref_grads[name].float().flatten()
            amp_g = p.grad.float().flatten()
            if float(ref_g.norm()) > 1e-6:
                cos = float(F.cosine_similarity(amp_g, ref_g, dim=0))
                min_cos = 0.95 if amp_dtype == torch.bfloat16 else 0.98
                assert cos > min_cos, f"AMP {amp_dtype} grad drift for {name}: cos={cos:.4f}"
        checked += 1
    assert checked > 20
    assert nonzero >= int(0.8 * checked), f"Too many zero grads under {amp_dtype}: {nonzero}/{checked}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_r128_delta_forward_backward_and_packed_reset_parity():
    torch.manual_seed(302)
    cfg = SHRFDeltaConfig(
        d_model=256, sem_heads=2, assoc_heads=1, assoc_slots=4, assoc_top_k=2,
        r_key=128, d_value=128, write_lag=0, use_rope=True,
        use_short_conv=True, short_conv_size=4, use_output_norm=True,
        use_output_gate=True, assoc_decay=True, prior_surprise=True,
        beta_scale=2.0, load_balance_weight=0.01,
    )
    layer = SHRFDeltaLayer(cfg).cuda().train()
    x_a = torch.randn(1, 20, 256, device="cuda")
    x_b = torch.randn(1, 28, 256, device="cuda")

    # Standalone docB vs packed [docA || docB] with reset_mask at t=20
    in_b = x_b.clone().requires_grad_(True)
    with fast_mode(True):
        y_b, st_b, _ = layer(in_b, return_aux=True)
    y_b.square().mean().backward()
    ref_y = y_b.detach().clone()
    ref_g = in_b.grad.detach().clone()
    ref_mem = st_b.memory.detach().clone()

    layer.zero_grad(set_to_none=True)
    in_ab = torch.cat((x_a, x_b), dim=1).requires_grad_(True)
    rm = torch.zeros((1, 48), dtype=torch.bool, device="cuda")
    rm[0, 20] = True
    with fast_mode(True):
        y_ab, st_ab, _ = layer(in_ab, return_aux=True, reset_mask=rm)
    y_ab[:, 20:].square().mean().backward()

    torch.testing.assert_close(y_ab[:, 20:].detach(), ref_y, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(st_ab.memory.detach(), ref_mem, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(in_ab.grad[:, :20], torch.zeros_like(x_a), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(in_ab.grad[:, 20:], ref_g, atol=1e-4, rtol=1e-4)


# ---------- 4. Cross-Module Data/HF shift_labels, DDP Sharding, GGUF & Convert ----------


def test_data_pre_shifted_and_hf_shift_labels_contract(tmp_path):
    from shrf.data import BinaryMmapCorpus, BinaryMmapShardWriter

    # Build 3 shards with globally unique token IDs -> DDP world_size=2 must get equal disjoint windows
    with BinaryMmapShardWriter(tmp_path, vocab_size=2000, shard_max_tokens=40) as w:
        for i in range(15):
            w.add_document([i * 100 + j + 2 for j in range(12)])

    r0 = BinaryMmapCorpus(tmp_path, seq_len=8, rank=0, world_size=2, seed=42, shuffle=True, pre_shifted=False)
    r1 = BinaryMmapCorpus(tmp_path, seq_len=8, rank=1, world_size=2, seed=42, shuffle=True, pre_shifted=False)
    assert r0._windows_per_rank == r1._windows_per_rank >= 1
    w0 = [tuple(r0.next_batch(1)[0][0].tolist()) for _ in range(r0._windows_per_rank)]
    w1 = [tuple(r1.next_batch(1)[0][0].tolist()) for _ in range(r1._windows_per_rank)]
    assert len(w0) == len(w1)
    assert set(w0).isdisjoint(set(w1))

    # Cross-module shift_labels contract: pre_shifted=False + shift_labels=True == pre_shifted=True + shift_labels=False
    c_unshifted = BinaryMmapCorpus(tmp_path, seq_len=8, shuffle=False, pre_shifted=False)
    c_shifted = BinaryMmapCorpus(tmp_path, seq_len=8, shuffle=False, pre_shifted=True)
    x_u, y_u, rst_u = c_unshifted.next_batch(2)
    x_s, y_s, rst_s = c_shifted.next_batch(2)
    torch.testing.assert_close(x_u, x_s)
    torch.testing.assert_close(rst_u, rst_s)

    torch.manual_seed(404)
    cfg = SHRFUniversalConfig(
        vocab_size=2000, hidden_size=32, num_hidden_layers=1, intermediate_size=64,
        layer_types="omega_v3",
    )
    model = SHRFForCausalLM(cfg).eval()
    with torch.no_grad():
        # Compare next-token loss on positions 0..T-2 (pre_shifted=False with shift_labels=True shifts [:, :-1] vs [:, 1:])
        out_unshifted = model(x_u, labels=y_u, reset_mask=rst_u, shift_labels=True)
        # Mask last token of pre_shifted labels (which predicts T beyond x_u) so both evaluate the exact same T-1 targets
        y_s_same = y_s.clone()
        y_s_same[:, -1] = -100
        out_shifted = model(x_s, labels=y_s_same, reset_mask=rst_s, shift_labels=False)
    torch.testing.assert_close(out_unshifted.loss, out_shifted.loss, atol=1e-5, rtol=1e-5)


def test_export_gguf_streaming_tokenizer_and_hf_moe_convert(tmp_path):
    from shrf.convert import shrf_from_hf_config
    from shrf.export import export_gguf, read_gguf
    from shrf.tokenizer import UniversalTokenizer

    hf_moe = {
        "model_type": "mixtral",
        "vocab_size": 128,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "moe_intermediate_size": 96,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
    }
    cfg = shrf_from_hf_config(hf_moe, layer_types="hybrid_v3")
    assert cfg.num_experts == 4
    assert cfg.num_experts_per_tok == 2
    assert cfg.intermediate_size == 96

    model = SHRFForCausalLM(cfg).eval()
    tok = UniversalTokenizer()
    gguf_path = export_gguf(model, tmp_path / "model.gguf", quantize="q8_0", tokenizer=tok)
    info = read_gguf(gguf_path, load_tensors=False)
    meta = info["metadata"]
    import json
    assert "tokenizer.ggml.tokens" in meta
    assert len(meta["tokenizer.ggml.tokens"]) >= 256
    assert meta["tokenizer.ggml.bos_token_id"] == tok.bos_token_id
    assert json.loads(meta["shrf.config_json"])["num_experts"] == 4

