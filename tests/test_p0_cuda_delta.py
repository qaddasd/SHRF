"""Tests for P0/P1/P2 fixes in CUDA delta kernels and SHRFDeltaLayer."""
from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from shrf import SHRFDeltaConfig, SHRFDeltaLayer, fast_mode
from shrf._cuda_ops import (
    cuda_delta_assoc_sparse_inplace,
    cuda_delta_scan,
    cuda_delta_scan_available,
    cuda_delta_step,
    cuda_delta_step_inplace,
    get_delta_cuda_module,
)
from shrf.delta import _delta_scan_vec_assoc, delta_scan


def _manual_fp64_step_oracle(k, v, q, alpha, beta, state):
    cur = state
    outs = []
    for t in range(k.shape[2]):
        dec = cur * alpha[:, :, t].unsqueeze(-1)
        pred = torch.matmul(k[:, :, t].unsqueeze(-2), dec).squeeze(-2)
        w = beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred)
        cur = dec + k[:, :, t].unsqueeze(-1) * w.unsqueeze(-2)
        outs.append(torch.matmul(q[:, :, t].unsqueeze(-2), cur).squeeze(-2))
    return torch.stack(outs, dim=2), cur


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p0_1_cuda_non_default_stream_no_race():
    mod = get_delta_cuda_module()
    if mod is None:
        pytest.skip("CUDA extension compiler unavailable")
    assert "v5" in mod.__name__ or "v6" in mod.__name__
    assert hasattr(mod, "static_kv_decode_fwd")

    device = torch.device("cuda")
    torch.manual_seed(101)
    B, H, T, R, Q = 1, 8, 256, 16, 16
    s1 = torch.cuda.Stream()
    max_err = 0.0
    max_grad_err = 0.0

    for _ in range(10):
        with torch.cuda.stream(s1):
            busy = torch.randn(1024, 1024, device=device)
            for _ in range(4):
                busy = busy @ busy * 0.001
            k = F.normalize(torch.randn(B, H, T, R, device=device) + busy[0, 0] * 0.0, dim=-1).requires_grad_(True)
            v = torch.randn(B, H, T, Q, device=device, requires_grad=True)
            q = F.normalize(torch.randn(B, H, T, R, device=device), dim=-1).requires_grad_(True)
            a = torch.sigmoid(torch.randn(B, H, T, R, device=device)).requires_grad_(True)
            b = torch.sigmoid(torch.randn(B, H, T, device=device)).requires_grad_(True)
            s0 = torch.zeros(B, H, R, Q, device=device, requires_grad=True)
            y_s1, ns_s1 = cuda_delta_scan(k, v, q, a, b, s0)
            gy = torch.randn_like(y_s1)
            gs = torch.randn_like(ns_s1)
            g_s1 = torch.autograd.grad((y_s1, ns_s1), (k, v, q, a, b, s0), (gy, gs))
            y_s1_copy = y_s1.detach().clone()
            g_s1_copy = [g.detach().clone() for g in g_s1]
        torch.cuda.synchronize()

        refs = [t.detach().clone().requires_grad_(True) for t in (k, v, q, a, b, s0)]
        y_ref, ns_ref = cuda_delta_scan(*refs)
        g_ref = torch.autograd.grad((y_ref, ns_ref), refs, (gy, gs))
        torch.cuda.synchronize()

        max_err = max(max_err, float((y_s1_copy - y_ref.detach()).abs().max().item()))
        for g1, g2 in zip(g_s1_copy, g_ref, strict=True):
            max_grad_err = max(max_grad_err, float((g1 - g2).abs().max().item()))

    assert max_err < 1e-5
    assert max_grad_err < 1e-5

    # Also verify single-step, inplace step, and sparse associative inplace on non-default stream
    with torch.cuda.stream(s1):
        busy = torch.randn(1024, 1024, device=device)
        for _ in range(4):
            busy = busy @ busy * 0.001
        ks = F.normalize(torch.randn(2, 4, 16, device=device) + busy[0, 0] * 0.0, dim=-1)
        vs = torch.randn(2, 4, 16, device=device)
        qs = F.normalize(torch.randn(2, 4, 16, device=device), dim=-1)
        as_ = torch.sigmoid(torch.randn(2, 4, 16, device=device))
        bs = torch.sigmoid(torch.randn(2, 4, device=device))
        smem0 = torch.randn(2, 8, 16, 16, device=device)
        smem_in = smem0.clone()
        ys, ns = cuda_delta_step(ks, vs, qs, as_, bs, smem0[:, :4])
        ys_ip = cuda_delta_step_inplace(ks, vs, qs, as_, bs, smem_in, 0)
        w_idx = torch.tensor([[[0, 1]], [[1, 0]]], device=device, dtype=torch.long)
        r_idx = torch.tensor([[[1, 0]], [[0, 1]]], device=device, dtype=torch.long)
        w_beta = torch.full((2, 1, 2), 0.3, device=device)
        r_probs = torch.full((2, 1, 2), 0.5, device=device)
        ya_ip = cuda_delta_assoc_sparse_inplace(
            ks[:, :1], vs[:, :1], qs[:, :1], as_[:, :1], w_idx, w_beta, r_idx, r_probs, smem_in, 4, 4,
        )
        ys_c, ys_ip_c, smem_in_c, ya_ip_c = ys.clone(), ys_ip.clone(), smem_in.clone(), ya_ip.clone()
    torch.cuda.synchronize()
    torch.testing.assert_close(ys_c, ys_ip_c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ns, smem_in_c[:, :4], atol=1e-5, rtol=1e-5)
    assert torch.isfinite(ya_ip_c).all()

    # Zero-batch / zero-length guard must not raise CUDA launch errors
    empty_k = torch.empty(0, 2, 4, 16, device=device)
    empty_v = torch.empty(0, 2, 4, 16, device=device)
    empty_b = torch.empty(0, 2, 4, device=device)
    empty_s = torch.empty(0, 2, 16, 16, device=device)
    y0, s0_out = cuda_delta_scan(empty_k, empty_v, empty_k, empty_k, empty_b, empty_s)
    assert y0.shape == (0, 2, 4, 16) and s0_out.shape == (0, 2, 16, 16)


def test_p0_6_w_cat_cache_assign_inference_mode_and_state_bytes():
    torch.manual_seed(202)
    cfg = SHRFDeltaConfig(
        d_model=32, sem_heads=2, assoc_heads=1, assoc_slots=4, r_key=8, d_value=8,
        use_short_conv=True, short_conv_size=4, use_output_gate=True, assoc_decay=True,
    )
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(2, 5, 32)

    # 1. inference_mode populates a non-inference _w_cat_cache (never caching inference tensors!)
    with torch.inference_mode():
        y_inf, _ = layer(x)
    assert layer._w_cat_cache is not None
    assert not layer._w_cat_cache[1].is_inference()

    # 2. no_grad populates a non-inference cache; replacing nn.Parameter (assign=True / LoRA swap) must invalidate it
    with torch.no_grad():
        y_before, _ = layer(x)
    assert layer._w_cat_cache is not None
    assert not layer._w_cat_cache[1].is_inference()
    torch.testing.assert_close(y_inf, y_before, atol=1e-5, rtol=1e-5)

    # Simulate load_state_dict(..., assign=True) where new parameter has _version == 0
    sd = {k: v.clone() for k, v in layer.state_dict().items()}
    sd["sq.weight"] = sd["sq.weight"] + 1.5
    layer.load_state_dict(sd, assign=True)
    assert layer.sq.weight._version == 0

    with torch.no_grad():
        y_after, _ = layer(x)
    assert float((y_after - y_before).abs().max().item()) > 1e-2

    # Compare against freshly constructed uncached layer with identical weights
    fresh = SHRFDeltaLayer(cfg).eval()
    fresh.load_state_dict(layer.state_dict())
    with torch.no_grad():
        y_fresh, _ = fresh(x)
    torch.testing.assert_close(y_after, y_fresh, atol=1e-5, rtol=1e-5)

    # Direct Parameter replacement under inference_mode invalidates stale cache and rebuilds non-inference weights
    old_ptr = layer._w_cat_cache[1].data_ptr()
    old_param = layer.sk.weight
    layer.sk.weight = nn.Parameter(old_param.detach().clone() + 1.25)
    with torch.inference_mode():
        y_swap, _ = layer(x)
    assert layer._w_cat_cache is not None
    assert not layer._w_cat_cache[1].is_inference()
    assert layer._w_cat_cache[1].data_ptr() != old_ptr
    assert float((y_swap - y_after).abs().max().item()) > 1e-2

    # 3. state_bytes must use ak.weight.element_size() for conv_state across dtypes
    for weight_dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        m = SHRFDeltaLayer(cfg).to(dtype=weight_dtype)
        st = m.init_state(3)
        actual_bytes = (
            st.memory.numel() * st.memory.element_size()
            + st.previous_key.numel() * st.previous_key.element_size()
            + st.count.numel() * st.count.element_size()
            + st.conv_state.numel() * st.conv_state.element_size()
        )
        assert m.state_bytes(3) == actual_bytes


def test_p0_10_normalized_a_route_and_switch_load_balance_collapse():
    torch.manual_seed(303)
    cfg = SHRFDeltaConfig(
        d_model=32, sem_heads=2, assoc_heads=2, assoc_slots=6, assoc_top_k=2,
        r_key=8, d_value=8, route_tau=0.1, load_balance_weight=0.01,
    )
    layer = SHRFDeltaLayer(cfg).train()
    x = torch.randn(2, 16, 32)

    # 1. Scaling a_route must not change outputs or aux (forward normalizes a_route)
    with torch.no_grad():
        y_ref, _, aux_ref = layer(x, return_aux=True)
        saved_route = layer.a_route.clone()
        layer.a_route.mul_(0.01)
        y_small, _, aux_small = layer(x, return_aux=True)
        layer.a_route.copy_(saved_route * 100.0)
        y_big, _, aux_big = layer(x, return_aux=True)
        layer.a_route.copy_(saved_route)
    torch.testing.assert_close(y_small, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_big, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(aux_small, aux_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(aux_big, aux_ref, atol=1e-5, rtol=1e-5)

    # 2. 95%+ collapse to slot 0 must produce a strong Switch load-balance penalty (not 0.0008!)
    with torch.no_grad():
        layer.a_rbias.zero_()
        _, _, aux_balanced = layer(x, return_aux=True)
        layer.a_rbias[:, 0] = 2.0
        _, _, aux_collapsed = layer(x, return_aux=True)
    assert float(aux_collapsed) > 0.03
    assert float(aux_collapsed) > 2.5 * float(aux_balanced)

    # 3. Dead slot receives strong gradient pushing a_rbias up (reviving dead slot)
    layer.zero_grad(set_to_none=True)
    with torch.no_grad():
        layer.a_rbias.zero_()
        layer.a_rbias[:, -1] = -2.0
    y, _, aux = layer(x, return_aux=True)
    aux.backward()
    assert float(layer.a_route.grad[:, -1].abs().max()) > 1e-6
    assert float(layer.a_rbias.grad[:, -1].abs().min()) > 1e-5
    assert bool((layer.a_rbias.grad[:, -1] < 0).all())  # negative grad -> SGD increases dead slot bias

    # 4. Router z-loss penalizes uniform large logit bias drift
    with torch.no_grad():
        layer.a_rbias.zero_()
        _, _, aux_z0 = layer(x, return_aux=True)
        layer.a_rbias.fill_(5.0)
        _, _, aux_z5 = layer(x, return_aux=True)
    assert float(aux_z5) > float(aux_z0) + 0.01

    # 5. Sparse T=1 eval aux matches general path and respects zero mask
    layer.eval()
    with torch.no_grad():
        layer.a_rbias.zero_()
        _, _, aux_eval_1 = layer(x[:, :1], return_aux=True)
        _, _, aux_zero = layer(x[:, :1], return_aux=True, valid_mask=torch.zeros(2, 1, dtype=torch.bool))
    assert float(aux_eval_1) > 0.0
    assert float(aux_zero) == 0.0


@pytest.mark.parametrize("length", [16, 17, 31, 32, 33, 64, 65, 95, 130])
def test_p1_wy_fallback_exact_parity_zero_decay_and_householder(length: int):
    torch.manual_seed(404 + length)
    B, H, R, Q = 2, 2, 16, 12
    k = F.normalize(torch.randn(B, H, length, R, dtype=torch.float64), dim=-1).requires_grad_(True)
    v = torch.randn(B, H, length, Q, dtype=torch.float64, requires_grad=True)
    q = F.normalize(torch.randn(B, H, length, R, dtype=torch.float64), dim=-1).requires_grad_(True)
    a0 = torch.sigmoid(torch.randn(B, H, length, R, dtype=torch.float64))
    a0[:, :, 0, 0] = 0.0
    a0[:, :, length // 2] = 0.0
    if length > 32:
        a0[:, :, 32] = 0.0
    a = a0.clone().requires_grad_(True)
    b = (torch.sigmoid(torch.randn(B, H, length, dtype=torch.float64)) * 2.0).requires_grad_(True)
    s0 = torch.randn(B, H, R, Q, dtype=torch.float64, requires_grad=True)

    y_wy, s_wy = _delta_scan_vec_assoc(k, v, q, a, b, s0, sub=32)
    gy, gs = torch.randn_like(y_wy), torch.randn_like(s_wy)
    g_wy = torch.autograd.grad((y_wy, s_wy), (k, v, q, a, b, s0), (gy, gs))

    refs = [t.detach().clone().requires_grad_(True) for t in (k, v, q, a, b, s0)]
    y_ref, s_ref = _manual_fp64_step_oracle(*refs)
    g_ref = torch.autograd.grad((y_ref, s_ref), refs, (gy, gs))

    torch.testing.assert_close(y_wy, y_ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(s_wy, s_ref, atol=1e-9, rtol=1e-9)
    for g1, g2 in zip(g_wy, g_ref, strict=True):
        assert torch.isfinite(g1).all()
        torch.testing.assert_close(g1, g2, atol=1e-8, rtol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p1_wy_fallback_vram_and_cuda_v5_tile_shapes():
    device = torch.device("cuda")
    torch.manual_seed(505)

    # 1. Verify WY fallback at R=64, Q=64, H=36, T=2048 stays well under 600 MiB with autograd (old: 5996 MiB)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    k = F.normalize(torch.randn(1, 36, 2048, 64, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(1, 36, 2048, 64, device=device, requires_grad=True)
    q = F.normalize(torch.randn(1, 36, 2048, 64, device=device), dim=-1).requires_grad_(True)
    a = torch.sigmoid(torch.randn(1, 36, 2048, 64, device=device)).requires_grad_(True)
    b = torch.sigmoid(torch.randn(1, 36, 2048, device=device)).requires_grad_(True)
    st = torch.zeros(1, 36, 64, 64, device=device, requires_grad=True)
    y, ns = _delta_scan_vec_assoc(k, v, q, a, b, st, sub=8)
    (y.sum() + ns.sum()).backward()
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    assert peak_mib < 600.0, f"WY fallback peak VRAM too high: {peak_mib:.1f} MiB"
    del k, v, q, a, b, st, y, ns

    # 2. Verify CUDA v5 scan parity across all (R, Q, T) tile regimes including sub=8 & BQ=16/32
    if get_delta_cuda_module() is None:
        pytest.skip("CUDA extension compiler unavailable")
    for R, Q, T in [(8, 8, 17), (16, 16, 37), (16, 24, 35), (24, 16, 40), (32, 64, 70), (64, 16, 35), (64, 64, 70), (64, 96, 37)]:
        k = F.normalize(torch.randn(2, 2, T, R, device=device), dim=-1).requires_grad_(True)
        v = (torch.randn(2, 2, T, Q, device=device) * 0.25).requires_grad_(True)
        q = F.normalize(torch.randn(2, 2, T, R, device=device), dim=-1).requires_grad_(True)
        a0 = torch.sigmoid(torch.randn(2, 2, T, R, device=device))
        a0[:, :, min(16, T - 1)] = 0.0
        if T > 32:
            a0[:, :, 32] = 0.0
        a = a0.clone().requires_grad_(True)
        b = (torch.sigmoid(torch.randn(2, 2, T, device=device)) * 2.0).requires_grad_(True)
        s0 = torch.randn(2, 2, R, Q, device=device, requires_grad=True)
        assert cuda_delta_scan_available(k, v, s0)
        yc, sc = cuda_delta_scan(k, v, q, a, b, s0)
        gy, gs = torch.randn_like(yc), torch.randn_like(sc)
        gc = torch.autograd.grad((yc, sc), (k, v, q, a, b, s0), (gy, gs))
        refs = [t.detach().double().requires_grad_(True) for t in (k, v, q, a, b, s0)]
        yr, sr = delta_scan(*refs)
        gr = torch.autograd.grad((yr, sr), refs, (gy.double(), gs.double()))
        torch.testing.assert_close(yc.double(), yr, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(sc.double(), sr, atol=2e-5, rtol=2e-5)
        for g1, g2 in zip(gc, gr, strict=True):
            torch.testing.assert_close(g1.double(), g2, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_p2_omega_v3_beta_scale_and_prior_surprise(device_str: str):
    device = torch.device(device_str)
    # Config validation for beta_scale
    for bad in (0.0, -1.0, 2.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="beta_scale"):
            SHRFDeltaConfig(beta_scale=bad)

    # Exact Householder reflection property when beta_scale=2.0 (beta -> 2.0, alpha -> 1.0, v=0 => k^T S_1 = -k^T S_0)
    torch.manual_seed(606)
    k = F.normalize(torch.randn(1, 1, 1, 8, device=device), dim=-1)
    v = torch.zeros(1, 1, 1, 6, device=device)
    a = torch.ones(1, 1, 1, 8, device=device)
    b = torch.full((1, 1, 1), 2.0, device=device)
    s0 = torch.randn(1, 1, 8, 6, device=device)
    y_refl, s1 = delta_scan(k, v, k, a, b, s0)
    orig_proj = torch.matmul(k[:, :, 0].unsqueeze(-2), s0).squeeze(-2)
    torch.testing.assert_close(y_refl[:, :, 0], -orig_proj, atol=1e-5, rtol=1e-5)
    # Applying the same reflection twice recovers S_0 exactly!
    _, s2 = delta_scan(k, v, k, a, b, s1)
    torch.testing.assert_close(s2, s0, atol=1e-5, rtol=1e-5)

    # Verify prior_surprise=True produces non-zero surprise error even when s_beta -> 1 and sq == sk
    cfg_prior = SHRFDeltaConfig(
        d_model=32, sem_heads=2, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=8, d_value=8, use_rope=True, use_short_conv=True, short_conv_size=4,
        surprise_gate=True, prior_surprise=True, beta_scale=2.0,
        use_output_norm=True, use_output_gate=True, assoc_decay=True,
    )
    cfg_post = SHRFDeltaConfig(
        d_model=32, sem_heads=2, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=8, d_value=8, use_rope=True, use_short_conv=True, short_conv_size=4,
        surprise_gate=True, prior_surprise=False, beta_scale=2.0,
        use_output_norm=True, use_output_gate=True, assoc_decay=True,
    )
    layer_prior = SHRFDeltaLayer(cfg_prior).to(device).eval()
    layer_post = SHRFDeltaLayer(cfg_post).to(device).eval()
    layer_post.load_state_dict(layer_prior.state_dict())
    with torch.no_grad():
        layer_prior.a_surprise.weight.normal_(std=0.5)
        layer_post.a_surprise.weight.copy_(layer_prior.a_surprise.weight)

    x = torch.randn(2, 13, 32, device=device)
    with torch.no_grad():
        y_prior_full, st_prior_full = layer_prior(x)
        y_post_full, _ = layer_post(x)
    # Prior surprise differs meaningfully from post-update surprise when a_surprise is non-zero
    assert float((y_prior_full - y_post_full).abs().max().item()) > 1e-3

    # Exact streaming parity (full == chunked == single-step == fast_mode step)
    with torch.no_grad():
        st_chunk = layer_prior.init_state(2, device=device)
        chunks = []
        for s in range(0, 13, 4):
            yc, st_chunk = layer_prior(x[:, s : s + 4], st_chunk)
            chunks.append(yc)
        y_chunk = torch.cat(chunks, dim=1)

        st_step = layer_prior.init_state(2, device=device)
        steps = []
        for t in range(13):
            yt, st_step = layer_prior.step(x[:, t], st_step)
            steps.append(yt)
        y_step = torch.stack(steps, dim=1)

    with torch.no_grad(), fast_mode(True):
        st_fast = layer_prior.init_state(2, device=device)
        fsteps = []
        for t in range(13):
            yt, st_fast = layer_prior.step(x[:, t], st_fast)
            fsteps.append(yt)
        y_fast = torch.stack(fsteps, dim=1)

    torch.testing.assert_close(y_chunk, y_prior_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_step, y_prior_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_fast, y_prior_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_step.memory, st_prior_full.memory, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_fast.memory, st_prior_full.memory, atol=1e-5, rtol=1e-5)

    # Train backward grads with beta_scale=2.0 and prior_surprise=True
    layer_prior.train()
    x_tr = x.detach().clone().requires_grad_(True)
    y_tr, _, aux_tr = layer_prior(x_tr, return_aux=True)
    (y_tr.square().mean() + aux_tr).backward()
    assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()
    assert layer_prior.a_surprise.weight.grad is not None
    assert float(layer_prior.a_surprise.weight.grad.abs().max()) > 0.0


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_p2_omega_v3_reset_mask_document_boundaries(device_str: str):
    device = torch.device(device_str)
    torch.manual_seed(707)
    cfg = SHRFDeltaConfig(
        d_model=32, sem_heads=2, assoc_heads=2, assoc_slots=4, assoc_top_k=2,
        r_key=8, d_value=8, write_lag=1, use_rope=True, use_short_conv=True,
        short_conv_size=4, surprise_gate=True, prior_surprise=True,
        beta_scale=2.0, use_output_norm=True, use_output_gate=True, assoc_decay=True,
    )
    layer = SHRFDeltaLayer(cfg).to(device).eval()
    with torch.no_grad():
        layer.a_surprise.weight.normal_(std=0.3)

    # Staggered document boundaries across B=2:
    # Row 0: Doc0A (len 4) | Doc0B (len 7) -> reset at t=4
    # Row 1: Doc1A (len 7) | Doc1B (len 4) -> reset at t=7
    doc0a = torch.randn(1, 4, 32, device=device)
    doc0b = torch.randn(1, 7, 32, device=device)
    doc1a = torch.randn(1, 7, 32, device=device)
    doc1b = torch.randn(1, 4, 32, device=device)
    packed = torch.cat((torch.cat((doc0a, doc0b), dim=1), torch.cat((doc1a, doc1b), dim=1)), dim=0)
    reset_mask = torch.zeros(2, 11, dtype=torch.bool, device=device)
    reset_mask[0, 4] = True
    reset_mask[1, 7] = True

    with torch.no_grad():
        y_packed, st_packed = layer(packed, reset_mask=reset_mask)
        y_0a, _ = layer(doc0a)
        y_0b, st_0b = layer(doc0b)
        y_1a, _ = layer(doc1a)
        y_1b, st_1b = layer(doc1b)

    torch.testing.assert_close(y_packed[0, :4], y_0a[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_packed[0, 4:], y_0b[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_packed[1, :7], y_1a[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_packed[1, 7:], y_1b[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_packed.memory[0], st_0b.memory[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_packed.memory[1], st_1b.memory[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_packed.previous_key[0], st_0b.previous_key[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_packed.previous_key[1], st_1b.previous_key[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_packed.conv_state[0], st_0b.conv_state[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_packed.conv_state[1], st_1b.conv_state[0], atol=1e-5, rtol=1e-5)
    assert torch.equal(st_packed.count, torch.tensor([7, 4], device=device))

    # Streaming step() parity with reset_mask
    with torch.no_grad():
        st_step = layer.init_state(2, device=device)
        step_outs = []
        for t in range(11):
            yt, st_step = layer.step(packed[:, t], st_step, reset_mask=reset_mask[:, t])
            step_outs.append(yt)
        y_step = torch.stack(step_outs, dim=1)
    torch.testing.assert_close(y_step, y_packed, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_step.memory, st_packed.memory, atol=1e-5, rtol=1e-5)

    # Reset at t=0 on a pre-populated state must match fresh document
    with torch.no_grad():
        _, st_warm = layer(doc0a)
        rm0 = torch.tensor([[True, False, False, False, False, False, False]], device=device)
        y_r0, st_r0 = layer(doc0b, st_warm, reset_mask=rm0)
    torch.testing.assert_close(y_r0, y_0b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_r0.memory, st_0b.memory, atol=1e-5, rtol=1e-5)

    # Combined valid_mask (with interleaved padding) + reset_mask ignores padded tokens and resets at boundary
    pad = torch.randn(1, 2, 32, device=device) * 3.0
    x_mix = torch.cat((doc0a[:, :2], pad[:, :1], doc0a[:, 2:], pad[:, 1:2], doc0b), dim=1)
    vm_mix = torch.tensor([[True, True, False, True, True, False] + [True] * 7], device=device)
    rm_mix = torch.zeros_like(vm_mix)
    rm_mix[0, 2] = True  # On padded token -> must be ignored!
    rm_mix[0, 6] = True  # Start of doc0b -> must reset!
    with torch.no_grad():
        y_mix, st_mix = layer(x_mix, valid_mask=vm_mix, reset_mask=rm_mix)
    torch.testing.assert_close(y_mix[0, [0, 1, 3, 4]], y_0a[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_mix[0, 6:], y_0b[0], atol=1e-5, rtol=1e-5)
    assert torch.equal(y_mix[~vm_mix], torch.zeros_like(y_mix[~vm_mix]))
    torch.testing.assert_close(st_mix.memory, st_0b.memory, atol=1e-5, rtol=1e-5)

    # Zero gradient leakage across document boundaries
    layer.train()
    x_grad = packed.detach().clone().requires_grad_(True)
    y_grad, _ = layer(x_grad, reset_mask=reset_mask)
    loss_doc_b = y_grad[0, 4:].square().sum() + y_grad[1, 7:].square().sum()
    (gx,) = torch.autograd.grad(loss_doc_b, (x_grad,))
    assert float(gx[0, :4].abs().max().item()) == 0.0
    assert float(gx[1, :7].abs().max().item()) == 0.0
    assert float(gx[0, 4:].abs().max().item()) > 0.0
    assert float(gx[1, 7:].abs().max().item()) > 0.0

    # Invalid reset_mask shape raises ValueError
    with pytest.raises(ValueError, match="reset_mask"):
        layer(packed, reset_mask=torch.zeros(2, 5, dtype=torch.bool, device=device))
