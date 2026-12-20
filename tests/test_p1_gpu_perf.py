"""Tests for Wave 2 P1 GPU performance: CUDA Graph B=1 decode, Chunkwise/Assoc WY, custom_op, and reset_mask."""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from shrf import (
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    fast_mode,
)
from shrf._cuda_ops import (
    _HAS_TORCH_LIBRARY_CUSTOM_OP,
    cuda_delta_assoc_wy,
    cuda_delta_scan,
    cuda_delta_scan_wy,
    get_delta_cuda_module,
)
from shrf.delta import delta_scan


def _fp64_delta_oracle_with_pred(k, v, q, alpha, beta, state):
    cur = state
    ys = []
    ps = []
    for t in range(k.shape[2]):
        dec = cur * alpha[:, :, t].unsqueeze(-1)
        pred = torch.matmul(k[:, :, t].unsqueeze(-2), dec).squeeze(-2)
        ps.append(pred)
        w = beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred)
        cur = dec + k[:, :, t].unsqueeze(-1) * w.unsqueeze(-2)
        ys.append(torch.matmul(q[:, :, t].unsqueeze(-2), cur).squeeze(-2))
    return torch.stack(ys, dim=2), cur, torch.stack(ps, dim=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("layer_types", "dtype", "extra_cfg"),
    [
        ("omega_v2", torch.float16, {}),
        ("omega_v2", torch.float32, {}),
        ("omega_v3", torch.float16, {}),
        ("hybrid_4_1", torch.float16, {}),
        ("gqa", torch.float16, {}),
        ("swa", torch.float32, {"sliding_window": 8}),
        ("swa", torch.float16, {"sliding_window": 8}),
        ("foundation", torch.float16, {"sliding_window": 8}),
        ("lfm_hybrid", torch.float16, {"sliding_window": 8}),
        ("local", torch.float32, {}),
    ],
)
def test_cuda_graph_decode_parity_all_architectures(layer_types: str, dtype: torch.dtype, extra_cfg: dict):
    torch.manual_seed(111)
    device = torch.device("cuda")
    cfg = SHRFUniversalConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=None,
        **extra_cfg,
    )
    model = SHRFForCausalLM(cfg, dtype=dtype).to(device).eval()
    prompt = torch.randint(0, 256, (1, 12), device=device)

    out_eager = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=False)
    assert not model._last_generate_used_cuda_graph

    out_graph = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=True)
    assert model._last_generate_used_cuda_graph
    assert torch.equal(out_graph, out_eager)

    # Auto-enable path (use_cuda_graph=None, max_new_tokens >= 8) reuses cached graph and matches exactly.
    out_auto = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True)
    assert model._last_generate_used_cuda_graph
    assert torch.equal(out_auto, out_eager)

    # Verify step-by-step logit parity < 1e-4 across 12 decode steps.
    with torch.inference_mode(), fast_mode(True):
        l_pre, cache_e = model.model.prefill(prompt)
        runner = model._get_or_capture_cuda_graph_runner(cache_e, 1, prompt.shape[1], 16, device)
        runner.load_from_cache(cache_e)
        tok = l_pre[:, -1:].argmax(dim=-1)
        max_diff = 0.0
        for _ in range(12):
            le, _, _ = model.model(tok, cache_e, return_last_logits=True)
            lg = runner.replay(tok)
            max_diff = max(max_diff, float((le.float() - lg.float()).abs().max().item()))
            tok = le[:, -1:].argmax(dim=-1)
    tol = 5e-3 if (layer_types == "swa" and dtype == torch.float16) else 1e-4
    assert max_diff < tol, f"{layer_types} ({dtype}) logit max_diff={max_diff:.2e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_decode_cache_invalidation_batch_eos_and_sampling():
    torch.manual_seed(112)
    device = torch.device("cuda")
    cfg = SHRFUniversalConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        layer_types="hybrid_4_1",
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        eos_token_id=None,
        pad_token_id=0,
    )
    model = SHRFForCausalLM(cfg, dtype=torch.float32).to(device).eval()
    prompt = torch.randint(0, 128, (1, 6), device=device)

    out_before = model.generate(prompt, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=True)
    assert model._last_generate_used_cuda_graph

    # In-place weight mutation (including fused delta projections) must invalidate the cached CUDA graph.
    with torch.no_grad():
        model.model.blocks[0].mem.sq.weight.add_(torch.randn_like(model.model.blocks[0].mem.sq.weight) * 0.5)
        model.model.lm_head.weight.mul_(-1.0)
    out_after_eager = model.generate(prompt, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=False)
    out_after_graph = model.generate(prompt, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=True)
    assert model._last_generate_used_cuda_graph
    assert torch.equal(out_after_graph, out_after_eager)
    assert not torch.equal(out_after_graph, out_before)

    # Batch=2 with mid-sequence EOS fallback must enter CUDA Graph first, then fall back cleanly and match eager.
    prompt_b2 = torch.randint(0, 128, (2, 5), device=device)
    eager_no_eos = model.generate(prompt_b2, max_new_tokens=12, temperature=0.0, fast=True, use_cuda_graph=False)
    early_tokens = set(eager_no_eos[:, 5:7].flatten().tolist())
    mid_candidates = [int(t) for t in eager_no_eos[0, 7:].tolist() if int(t) not in early_tokens]
    assert mid_candidates, "Expected at least one mid-generation token distinct from steps 0-1"
    eos_tok = mid_candidates[0]
    out_b2_eager = model.generate(
        prompt_b2, max_new_tokens=12, temperature=0.0, eos_token_id=eos_tok, fast=True, use_cuda_graph=False,
    )
    out_b2_graph = model.generate(
        prompt_b2, max_new_tokens=12, temperature=0.0, eos_token_id=eos_tok, fast=True, use_cuda_graph=True,
    )
    assert model._last_generate_used_cuda_graph
    assert torch.equal(out_b2_graph, out_b2_eager)

    # Sampling (temperature > 0, top_k) works cleanly under CUDA Graph.
    sampled = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=16, fast=True, use_cuda_graph=True)
    assert model._last_generate_used_cuda_graph
    assert sampled.shape == (1, 16)


def test_cuda_graph_decode_clean_fallback():
    torch.manual_seed(113)
    # CPU always falls back cleanly.
    cfg_cpu = SHRFUniversalConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        layer_types="omega_v2", eos_token_id=None,
    )
    m_cpu = SHRFForCausalLM(cfg_cpu).eval()
    p_cpu = torch.randint(0, 64, (1, 4))
    out_cpu = m_cpu.generate(p_cpu, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=True)
    assert not m_cpu._last_generate_used_cuda_graph
    assert out_cpu.shape == (1, 14)

    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    p_cu = p_cpu.to(device)

    # fast=False, right-padded attention_mask, short auto-enable (<8), episodic_retrieval, and shrf fall back cleanly;
    # all-ones, left-padded attention_mask, and SwiGLUMoE now accelerate via CUDA Graphs with bit-exact parity.
    m_cu = SHRFForCausalLM(cfg_cpu).to(device).eval()
    _ = m_cu.generate(p_cu, max_new_tokens=10, fast=False, use_cuda_graph=True)
    assert not m_cu._last_generate_used_cuda_graph
    left_mask = torch.ones_like(p_cu, dtype=torch.bool)
    left_mask[:, 0] = False
    out_lp_g = m_cu.generate(p_cu, max_new_tokens=10, attention_mask=left_mask, use_cuda_graph=True)
    assert m_cu._last_generate_used_cuda_graph
    out_lp_e = m_cu.generate(p_cu, max_new_tokens=10, attention_mask=left_mask, use_cuda_graph=False)
    assert torch.equal(out_lp_g, out_lp_e)
    right_mask = torch.ones_like(p_cu, dtype=torch.bool)
    right_mask[:, -1] = False
    with pytest.warns(UserWarning, match="(?i)right-padded"):
        _ = m_cu.generate(p_cu, max_new_tokens=10, attention_mask=right_mask, use_cuda_graph=True)
    assert not m_cu._last_generate_used_cuda_graph
    _ = m_cu.generate(p_cu, max_new_tokens=4, fast=True, use_cuda_graph=None)
    assert not m_cu._last_generate_used_cuda_graph

    for extra in (
        {"episodic_retrieval": True, "episodic_capacity": 32},
        {"layer_types": "shrf"},
    ):
        cfg_fb = SHRFUniversalConfig(
            vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            eos_token_id=None, **extra,
        )
        m_fb = SHRFForCausalLM(cfg_fb).to(device).eval()
        out_fb = m_fb.generate(p_cu, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=True)
        out_ref = m_fb.generate(p_cu, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=False)
        assert not m_fb._last_generate_used_cuda_graph
        assert torch.equal(out_fb, out_ref)

    cfg_moe = SHRFUniversalConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        eos_token_id=None, num_experts=2, num_experts_per_tok=1,
    )
    m_moe = SHRFForCausalLM(cfg_moe).to(device).eval()
    out_moe_g = m_moe.generate(p_cu, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=True)
    assert m_moe._last_generate_used_cuda_graph
    out_moe_e = m_moe.generate(p_cu, max_new_tokens=10, temperature=0.0, fast=True, use_cuda_graph=False)
    assert torch.equal(out_moe_g, out_moe_e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("layer_types", "extra_cfg"),
    [
        ("omega_v2", {}),
        ("omega_v3", {}),
        ("omega_v2", {"delta_config": {"assoc_heads": 1, "prior_surprise": True}}),
        ("hybrid_4_1", {}),
        ("gqa", {"qk_norm": True, "head_gate": True}),
        ("swa", {"sliding_window": 8, "qk_norm": True, "head_gate": True}),
        ("foundation", {"sliding_window": 8}),
    ],
)
def test_cuda_graph_decode_fp32_under_fp16_autocast(layer_types: str, extra_cfg: dict):
    """Regression test: FP32 weights under torch.amp.autocast('cuda', dtype=float16) for eager and CUDA Graph."""
    torch.manual_seed(114)
    device = torch.device("cuda")
    cfg = SHRFUniversalConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        eos_token_id=None,
        pad_token_id=0,
        **extra_cfg,
    )
    model = SHRFForCausalLM(cfg, dtype=torch.float32).to(device).eval()
    prompt = torch.randint(0, 256, (1, 12), device=device)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        out_eager = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=False)
        assert not model._last_generate_used_cuda_graph

        out_graph = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=True)
        assert model._last_generate_used_cuda_graph
        assert torch.equal(out_graph, out_eager)

        out_auto = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True)
        assert model._last_generate_used_cuda_graph
        assert torch.equal(out_auto, out_eager)

        with torch.inference_mode(), fast_mode(True):
            l_pre, cache_e = model.model.prefill(prompt)
            runner = model._get_or_capture_cuda_graph_runner(cache_e, 1, prompt.shape[1], 16, device)
            runner.load_from_cache(cache_e)
            tok = l_pre[:, -1:].argmax(dim=-1)
            max_diff = 0.0
            for _ in range(12):
                le, _, _ = model.model(tok, cache_e, return_last_logits=True)
                lg = runner.replay(tok)
                max_diff = max(max_diff, float((le.float() - lg.float()).abs().max().item()))
                tok = le[:, -1:].argmax(dim=-1)

    tol = 5e-3 if layer_types == "swa" else 1e-4
    assert max_diff < tol, f"{layer_types} FP32+AMP logit max_diff={max_diff:.2e}"

    # Toggling autocast OFF -> ON on the same model must separate graph caches cleanly and match eager.
    out_fp32_eager = model.generate(prompt, max_new_tokens=12, temperature=0.0, fast=True, use_cuda_graph=False)
    out_fp32_graph = model.generate(prompt, max_new_tokens=12, temperature=0.0, fast=True, use_cuda_graph=True)
    assert model._last_generate_used_cuda_graph
    assert torch.equal(out_fp32_graph, out_fp32_eager)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        out_amp_again = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=True)
        assert model._last_generate_used_cuda_graph
        assert torch.equal(out_amp_again, out_eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("prior_surprise", "write_lag", "assoc_decay", "short_conv_size"),
    [
        (False, 1, False, 4),
        (True, 0, False, 4),
        (True, 1, True, 1),
    ],
)
def test_delta_t1_fused_inplace_and_cow_fork_isolation(
    prior_surprise: bool, write_lag: int, assoc_decay: bool, short_conv_size: int,
):
    if get_delta_cuda_module() is None:
        pytest.skip("CUDA extension compiler unavailable")
    torch.manual_seed(201)
    device = torch.device("cuda")
    cfg = SHRFDeltaConfig(
        d_model=64, sem_heads=2, assoc_heads=2, assoc_slots=8, assoc_top_k=2,
        r_key=16, d_value=16, write_lag=write_lag, use_rope=True,
        surprise_gate=True, prior_surprise=prior_surprise, beta_scale=2.0,
        use_short_conv=True, short_conv_size=short_conv_size,
        use_output_norm=True, use_output_gate=True, assoc_decay=assoc_decay,
    )
    layer = SHRFDeltaLayer(cfg).to(device).eval()
    with torch.no_grad():
        layer.a_surprise.weight.normal_(std=0.25)

    x = torch.randn(2, 10, 64, device=device)
    with torch.no_grad():
        y_full, st_full = layer(x)

    with torch.inference_mode(), fast_mode(True):
        y_pre, st = layer(x[:, :4])
        ptrs = (
            st.memory.data_ptr(),
            st.previous_key.data_ptr(),
            st.count.data_ptr(),
            None if st.conv_state is None else st.conv_state.data_ptr(),
        )
        outs = [y_pre]
        for t in range(4, 10):
            yt, st = layer(x[:, t : t + 1], st)
            outs.append(yt)
            # Strictly in-place tensor addresses across T=1 steps (CUDA-Graph-safe!)
            assert st.memory.data_ptr() == ptrs[0]
            assert st.previous_key.data_ptr() == ptrs[1]
            assert st.count.data_ptr() == ptrs[2]
            if ptrs[3] is not None:
                assert st.conv_state.data_ptr() == ptrs[3]
        y_step = torch.cat(outs, dim=1)

    torch.testing.assert_close(y_step, y_full, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(st.memory, st_full.memory, atol=1e-4, rtol=1e-4)
    assert torch.equal(st.count, st_full.count)

    # Verify cow_fork isolation: mutating forked state must NOT mutate original state tensors!
    from shrf.cache import RecurrentCache

    with torch.no_grad(), fast_mode(True):
        _, st_orig = layer(x[:, :4])
        cache_a = RecurrentCache([st_orig])
        cache_b = cache_a.cow_fork()
        snap_mem = st_orig.memory.clone()
        snap_prev = st_orig.previous_key.clone()
        snap_cnt = st_orig.count.clone()
        snap_conv = None if st_orig.conv_state is None else st_orig.conv_state.clone()
        layer(x[:, 4:5], cache_b.states[0])
        torch.testing.assert_close(st_orig.memory, snap_mem)
        torch.testing.assert_close(st_orig.previous_key, snap_prev)
        assert torch.equal(st_orig.count, snap_cnt)
        if snap_conv is not None:
            torch.testing.assert_close(st_orig.conv_state, snap_conv)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("r_dim", "q_dim", "length"),
    [
        (16, 16, 37),
        (32, 64, 70),
        (64, 64, 70),
        (64, 64, 530),
        (64, 160, 65),
    ],
)
def test_cuda_wy_delta_scan_and_return_pred_fp64_parity(r_dim: int, q_dim: int, length: int):
    if get_delta_cuda_module() is None:
        pytest.skip("CUDA extension compiler unavailable")
    torch.manual_seed(301 + r_dim + q_dim + length)
    device = torch.device("cuda")
    k = F.normalize(torch.randn(2, 2, length, r_dim, device=device), dim=-1).requires_grad_(True)
    v = (torch.randn(2, 2, length, q_dim, device=device) * 0.25).requires_grad_(True)
    q = F.normalize(torch.randn(2, 2, length, r_dim, device=device), dim=-1).requires_grad_(True)
    a0 = torch.sigmoid(torch.randn(2, 2, length, r_dim, device=device))
    a0[:, :, 0] = 0.0
    a0[:, :, min(32, length - 1)] = 0.0
    a = a0.clone().requires_grad_(True)
    b = (torch.sigmoid(torch.randn(2, 2, length, device=device)) * 2.0).requires_grad_(True)
    s0 = torch.randn(2, 2, r_dim, q_dim, device=device, requires_grad=True)

    # Also test calling backward INSIDE torch.amp.autocast("cuda", dtype=torch.float16).
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y_wy, s_wy, p_wy = cuda_delta_scan_wy(k, v, q, a, b, s0, return_pred=True)
        gy, gs, gp = torch.randn_like(y_wy), torch.randn_like(s_wy), torch.randn_like(p_wy)
        g_wy = torch.autograd.grad((y_wy, s_wy, p_wy), (k, v, q, a, b, s0), (gy, gs, gp))

    refs = [t.detach().double().requires_grad_(True) for t in (k, v, q, a, b, s0)]
    yr, sr, pr = _fp64_delta_oracle_with_pred(*refs)
    g_ref = torch.autograd.grad((yr, sr, pr), refs, (gy.double(), gs.double(), gp.double()))

    torch.testing.assert_close(y_wy.double(), yr, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(s_wy.double(), sr, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(p_wy.double(), pr, atol=2e-5, rtol=2e-5)
    for g1, g2 in zip(g_wy, g_ref, strict=True):
        torch.testing.assert_close(g1.double(), g2, atol=1e-4, rtol=1e-4)

    # Verify default cuda_delta_scan dispatch matches too.
    y_d, s_d = cuda_delta_scan(k.detach(), v.detach(), q.detach(), a.detach(), b.detach(), s0.detach())
    torch.testing.assert_close(y_d.double(), yr, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(s_d.double(), sr, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("assoc_decay", [False, True])
def test_cuda_assoc_wy_broadcast_fp64_parity_and_vram(assoc_decay: bool):
    if get_delta_cuda_module() is None:
        pytest.skip("CUDA extension compiler unavailable")
    torch.manual_seed(401 + int(assoc_decay))
    device = torch.device("cuda")
    B, ah, J, T, R, Q = 1, 2, 8, 135, 64, 64
    k = F.normalize(torch.randn(B, ah, T, R, device=device), dim=-1).requires_grad_(True)
    v = (torch.randn(B, ah, T, Q, device=device) * 0.25).requires_grad_(True)
    q = F.normalize(torch.randn(B, ah, T, R, device=device), dim=-1).requires_grad_(True)
    a = torch.sigmoid(torch.randn(B, ah, T, R, device=device)).requires_grad_(True) if assoc_decay else None
    r_logits = torch.randn(B, ah, T, J, device=device)
    vals, idx = r_logits.topk(2, dim=-1)
    r_prob = torch.zeros_like(r_logits).scatter(-1, idx, vals.softmax(-1)).transpose(2, 3).contiguous().requires_grad_(True)
    w_logits = torch.randn(B, ah, T, J, device=device)
    wvals, widx = w_logits.topk(2, dim=-1)
    w_beta = (
        torch.zeros_like(w_logits).scatter(-1, widx, wvals.softmax(-1)) * 1.8
    ).transpose(2, 3).contiguous().requires_grad_(True)
    s0 = torch.randn(B, ah, J, R, Q, device=device, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        ya, sa = cuda_delta_assoc_wy(k, v, q, a, w_beta, r_prob, s0)
        gy, gs = torch.randn_like(ya), torch.randn_like(sa)
        ins = (k, v, q, a, w_beta, r_prob, s0) if assoc_decay else (k, v, q, w_beta, r_prob, s0)
        ga = torch.autograd.grad((ya, sa), ins, (gy, gs))

    kr = k.detach().double().requires_grad_(True)
    vr = v.detach().double().requires_grad_(True)
    qr = q.detach().double().requires_grad_(True)
    ar = a.detach().double().requires_grad_(True) if assoc_decay else None
    wbr = w_beta.detach().double().requires_grad_(True)
    rpr = r_prob.detach().double().requires_grad_(True)
    sr0 = s0.detach().double().requires_grad_(True)

    ke = kr.unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, R)
    ve = vr.unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, Q)
    qe = qr.unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, R)
    ae = ar.unsqueeze(2).expand(-1, -1, J, -1, -1).reshape(B, ah * J, T, R) if assoc_decay else torch.ones_like(ke)
    y_raw, s_raw = delta_scan(ke, ve, qe, ae, wbr.reshape(B, ah * J, T), sr0.reshape(B, ah * J, R, Q))
    yr = (y_raw.view(B, ah, J, T, Q) * rpr.unsqueeze(-1)).sum(2)
    sr = s_raw.view(B, ah, J, R, Q)
    ins_r = (kr, vr, qr, ar, wbr, rpr, sr0) if assoc_decay else (kr, vr, qr, wbr, rpr, sr0)
    gr = torch.autograd.grad((yr, sr), ins_r, (gy.double(), gs.double()))

    torch.testing.assert_close(ya.double(), yr, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(sa.double(), sr, atol=3e-5, rtol=3e-5)
    for g1, g2 in zip(ga, gr, strict=True):
        torch.testing.assert_close(g1.double(), g2, atol=1e-4, rtol=1e-4)

    # Full omega_r64_q64 (J=16) layer end-to-end FP64 parity + bounded VRAM at T=8192.
    if not assoc_decay:
        dcfg = SHRFDeltaConfig(
            d_model=128, sem_heads=2, assoc_heads=2, assoc_slots=8, assoc_top_k=2,
            r_key=64, d_value=64, use_rope=True, surprise_gate=True, prior_surprise=True,
            beta_scale=2.0, write_lag=0, use_short_conv=True, use_output_norm=True,
            use_output_gate=True, assoc_decay=False,
        )
        layer_cu = SHRFDeltaLayer(dcfg).to(device).train()
        with torch.no_grad():
            layer_cu.a_surprise.weight.normal_(std=0.2)
        layer_ref = SHRFDeltaLayer(dcfg).double().train()
        layer_ref.load_state_dict({k_: v_.detach().cpu().double() for k_, v_ in layer_cu.state_dict().items()})

        x_cu = torch.randn(1, 70, 128, device=device, requires_grad=True)
        x_ref = x_cu.detach().cpu().double().requires_grad_(True)
        y_cu, _, aux_cu = layer_cu(x_cu, return_aux=True)
        (y_cu.square().mean() + aux_cu).backward()
        y_ref, _, aux_ref = layer_ref(x_ref, return_aux=True)
        (y_ref.square().mean() + aux_ref).backward()
        torch.testing.assert_close(y_cu.detach().cpu().double(), y_ref.detach(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x_cu.grad.cpu().double(), x_ref.grad, atol=1e-4, rtol=1e-4)

        # VRAM check on full omega_r64_q64 (d=512, J=16, R=64, Q=64) at T=8192 (< 600 MiB vs old 1136 MiB!).
        big_cfg = SHRFDeltaConfig(
            d_model=512, sem_heads=4, assoc_heads=2, assoc_slots=16, assoc_top_k=2,
            r_key=64, d_value=64, use_rope=True, surprise_gate=True, prior_surprise=True,
            beta_scale=2.0, write_lag=0, use_short_conv=True, use_output_norm=True,
            use_output_gate=True, assoc_decay=False,
        )
        big_layer = SHRFDeltaLayer(big_cfg).to(device).train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        xb = torch.randn(1, 8192, 512, device=device, dtype=torch.float16, requires_grad=True)
        with fast_mode(True), torch.amp.autocast("cuda", dtype=torch.float16):
            yb, _, ab = big_layer(xb, return_aux=True)
            loss_b = yb.square().mean() + ab
        loss_b.backward()
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        assert peak_mib < 600.0, f"omega_r64_q64 T=8192 peak VRAM too high: {peak_mib:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_delta_scan_torch_compile_no_graph_breaks():
    if get_delta_cuda_module() is None or not _HAS_TORCH_LIBRARY_CUSTOM_OP:
        pytest.skip("CUDA module or torch.library.custom_op unavailable")
    torch.manual_seed(501)
    device = torch.device("cuda")

    # 1. WY path (R=64, T=64)
    k = F.normalize(torch.randn(1, 2, 64, 64, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(1, 2, 64, 64, device=device, requires_grad=True)
    q = F.normalize(torch.randn(1, 2, 64, 64, device=device), dim=-1).requires_grad_(True)
    a = torch.sigmoid(torch.randn(1, 2, 64, 64, device=device)).requires_grad_(True)
    b = torch.sigmoid(torch.randn(1, 2, 64, device=device)).requires_grad_(True)
    s0 = torch.zeros(1, 2, 64, 64, device=device, requires_grad=True)

    exp_wy = torch._dynamo.explain(delta_scan)(k, v, q, a, b, s0)
    assert exp_wy.graph_break_count == 0
    compiled_wy = torch.compile(delta_scan, backend="aot_eager", fullgraph=True)
    yc, sc = compiled_wy(k, v, q, a, b, s0)
    gc = torch.autograd.grad((yc, sc), (k, v, q, a, b, s0), (torch.ones_like(yc), torch.ones_like(sc)))
    ye, se = delta_scan(k, v, q, a, b, s0)
    ge = torch.autograd.grad((ye, se), (k, v, q, a, b, s0), (torch.ones_like(ye), torch.ones_like(se)))
    torch.testing.assert_close(yc, ye, atol=1e-5, rtol=1e-5)
    for g1, g2 in zip(gc, ge, strict=True):
        torch.testing.assert_close(g1, g2, atol=1e-5, rtol=1e-5)

    # 2. Register scan path (R=16, T=32)
    k16 = F.normalize(torch.randn(1, 2, 32, 16, device=device), dim=-1).requires_grad_(True)
    v16 = torch.randn(1, 2, 32, 16, device=device, requires_grad=True)
    q16 = F.normalize(torch.randn(1, 2, 32, 16, device=device), dim=-1).requires_grad_(True)
    a16 = torch.sigmoid(torch.randn(1, 2, 32, 16, device=device)).requires_grad_(True)
    b16 = torch.sigmoid(torch.randn(1, 2, 32, device=device)).requires_grad_(True)
    s16 = torch.zeros(1, 2, 16, 16, device=device, requires_grad=True)
    exp_reg = torch._dynamo.explain(delta_scan)(k16, v16, q16, a16, b16, s16)
    assert exp_reg.graph_break_count == 0
    compiled_reg = torch.compile(delta_scan, backend="aot_eager", fullgraph=True)
    yc16, sc16 = compiled_reg(k16, v16, q16, a16, b16, s16)
    (yc16.sum() + sc16.sum()).backward()

    # 3. Broadcast Assoc WY path
    wb = torch.rand(1, 2, 4, 64, device=device, requires_grad=True)
    rp = torch.rand(1, 2, 4, 64, device=device, requires_grad=True)
    sa = torch.zeros(1, 2, 4, 64, 64, device=device, requires_grad=True)
    exp_assoc = torch._dynamo.explain(cuda_delta_assoc_wy)(k, v, q, None, wb, rp, sa)
    assert exp_assoc.graph_break_count == 0


def test_hf_causallm_forward_reset_mask_forwarding_and_label_masking():
    torch.manual_seed(601)
    cfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64, layer_types="omega",
    )
    model = SHRFForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 10))
    reset_mask = torch.zeros(2, 10, dtype=torch.bool)
    reset_mask[0, 4] = True
    reset_mask[1, 6] = True

    # 1. When reset_mask is None, SHRFForCausalLM.forward works cleanly without passing reset_mask kwarg.
    out_none_chunk = model(ids, labels=ids)
    out_none_full = model(ids, labels=ids, logits_to_keep=10)
    torch.testing.assert_close(out_none_chunk.loss, out_none_full.loss, atol=1e-5, rtol=1e-5)

    # 2. Verify reset_mask kwarg forwarding and cross-document label boundary masking on both paths.
    captured_kwargs: list[dict] = []
    orig_model = model.model

    class _ResetCaptureProxy(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __getattr__(self, name):
            if name in ("inner",):
                return super().__getattr__(name)
            return getattr(self.inner, name)

        def forward(self, *args, **kwargs):
            captured_kwargs.append(dict(kwargs))
            kwargs.pop("reset_mask", None)
            return self.inner(*args, **kwargs)

    model.model = _ResetCaptureProxy(orig_model)
    try:
        out_chunk = model(ids, labels=ids, reset_mask=reset_mask)
        out_full = model(ids, labels=ids, logits_to_keep=10, reset_mask=reset_mask)
        _ = model(ids, labels=ids)
    finally:
        model.model = orig_model

    assert len(captured_kwargs) == 3
    assert "reset_mask" in captured_kwargs[0] and torch.equal(captured_kwargs[0]["reset_mask"], reset_mask)
    assert "reset_mask" in captured_kwargs[1] and torch.equal(captured_kwargs[1]["reset_mask"], reset_mask)
    assert "reset_mask" not in captured_kwargs[2]

    # Chunked CE and dense CE must match identically with reset_mask boundary masking.
    torch.testing.assert_close(out_chunk.loss, out_full.loss, atol=1e-5, rtol=1e-5)

    # Verify boundary targets at reset_mask[:, 1:] were masked to -100 (different from unmasked loss).
    expected_labels = ids[:, 1:].masked_fill(reset_mask[:, 1:], -100)
    expected_loss = F.cross_entropy(out_full.logits[:, :-1].reshape(-1, 64).float(), expected_labels.reshape(-1))
    torch.testing.assert_close(out_chunk.loss, expected_loss, atol=1e-5, rtol=1e-5)
    assert abs(float(out_chunk.loss) - float(out_none_chunk.loss)) > 1e-4
