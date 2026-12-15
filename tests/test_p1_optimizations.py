import pytest
import torch
import torch.nn.functional as F

from shrf import SHRFConfig, SHRFLayer, fast_mode
from shrf._cuda_ops import (
    cuda_delta_scan,
    cuda_delta_scan_available,
    cuda_delta_step,
    get_delta_cuda_module,
)
from shrf._stream import tensor_stamp
from shrf.delta import SHRFDeltaConfig, SHRFDeltaLayer, delta_scan
from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig
from shrf.integration import CausalLocalMixer, RMSNorm, SwiGLUMoE


def test_p1_moe_sorted_dispatch_matches_exact_loop():
    torch.manual_seed(7)
    moe = SwiGLUMoE(32, 48, num_experts=6, top_k=2, aux_weight=0.05)
    x = torch.randn(3, 11, 32, requires_grad=True)
    mask = torch.tensor(
        [
            [True] * 11,
            [True] * 7 + [False] * 4,
            [False] * 11,
        ],
        dtype=torch.bool,
    )

    out = moe(x, valid_mask=mask)
    loss = (out * torch.sin(out.detach() + 0.3)).sum() + moe.last_aux
    loss.backward()
    grad_x_fast = x.grad.clone()
    grad_w_fast = [p.grad.clone() for p in moe.parameters()]

    # Exact naive per-token reference
    moe.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    flat = x_ref.reshape(-1, 32)
    logits = moe.router(flat).float()
    probs = logits.softmax(dim=-1)
    top_w, top_idx = probs.topk(2, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    m_flat = mask.reshape(-1)
    ref_rows = []
    for t_i in range(flat.shape[0]):
        if not bool(m_flat[t_i]):
            ref_rows.append(torch.zeros(32))
            continue
        acc = torch.zeros(32)
        for k_i in range(2):
            eid = int(top_idx[t_i, k_i].item())
            acc = acc + top_w[t_i, k_i] * moe.experts[eid](flat[t_i : t_i + 1])[0]
        ref_rows.append(acc)
    out_ref = torch.stack(ref_rows, dim=0).reshape_as(x_ref)
    one_hot = F.one_hot(top_idx, 6).float().mean(dim=1)
    w_tok = m_flat.float().unsqueeze(-1)
    denom = w_tok.sum().clamp_min(1.0)
    aux_ref = 0.05 * 6 * ((one_hot * w_tok).sum(0) / denom * ((probs * w_tok).sum(0) / denom)).sum()
    loss_ref = (out_ref * torch.sin(out_ref.detach() + 0.3)).sum() + aux_ref
    loss_ref.backward()

    torch.testing.assert_close(out, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grad_x_fast, x_ref.grad, atol=1e-5, rtol=1e-5)
    for g1, p2 in zip(grad_w_fast, moe.parameters(), strict=True):
        torch.testing.assert_close(g1, p2.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("lags", [1, 3, 5])
def test_p1_causal_local_mixer_step_matches_prefill(lags: int):
    torch.manual_seed(11 + lags)
    mixer = CausalLocalMixer(24, lags=lags, rank=12).eval()
    x = torch.randn(2, 9, 24)
    y_full, st_full = mixer(x)
    st = None
    steps = []
    with torch.inference_mode():
        for t in range(x.shape[1]):
            yt, st = mixer(x[:, t : t + 1], st)
            steps.append(yt)
    y_step = torch.cat(steps, dim=1)
    torch.testing.assert_close(y_step, y_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st, st_full, atol=1e-5, rtol=1e-5)


def test_p1_rmsnorm_fast_mode_and_fp16_parity():
    torch.manual_seed(3)
    norm = RMSNorm(64, eps=1e-6)
    x = torch.randn(4, 16, 64)
    with fast_mode(False):
        y_safe = norm(x)
    with fast_mode(True):
        y_fast = norm(x)
    torch.testing.assert_close(y_fast, y_safe, atol=1e-5, rtol=1e-5)

    huge = torch.full((2, 64), 1e20, dtype=torch.float32)
    with fast_mode(False):
        y_huge = norm(huge)
    torch.testing.assert_close(y_huge, torch.ones_like(huge), atol=1e-5, rtol=1e-5)


def test_p1_delta_layer_w_cat_cache_invalidation_and_write_lag():
    torch.manual_seed(17)
    cfg = SHRFDeltaConfig(
        d_model=64, sem_heads=2, assoc_heads=2, assoc_slots=4, r_key=8, d_value=16, write_lag=1
    )
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(2, 5, 64)

    with torch.inference_mode():
        y_full, st_full = layer(x)
        st = None
        ys = []
        for t in range(x.shape[1]):
            yt, st = layer(x[:, t : t + 1], st)
            ys.append(yt)
        y_step = torch.cat(ys, dim=1)
    torch.testing.assert_close(y_step, y_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st.memory, st_full.memory, atol=1e-5, rtol=1e-5)

    # Verify fused projection weight cache invalidates when parameter is mutated in-place under no_grad
    with torch.no_grad():
        x1 = x[:, :1]
        y_before, _ = layer(x1)
        layer.sq.weight.add_(0.25)
        y_after, _ = layer(x1)
    assert float((y_before - y_after).abs().max().item()) > 1e-3


def test_p1_shrf_layer_fast_mode_parity():
    torch.manual_seed(23)
    layer = SHRFLayer(SHRFConfig(d_model=48, r_key=8, d_value=16, n_trees=2, depth=3)).eval()
    x = torch.randn(2, 7, 48)
    with fast_mode(False):
        y_safe, st_safe = layer(x)
    with fast_mode(True):
        y_fast, st_fast = layer(x)
    torch.testing.assert_close(y_fast, y_safe, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_fast.heap, st_safe.heap, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_fast.extra, st_safe.extra, atol=1e-5, rtol=1e-5)


def test_p1_hf_generate_batch1_and_padded_batch_parity():
    torch.manual_seed(29)
    cfg = SHRFUniversalConfig(
        vocab_size=128,
        hidden_size=48,
        num_hidden_layers=3,
        layer_types="hybrid_swa",
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=16,
        intermediate_size=96,
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 2, "r_key": 8, "d_value": 12},
        eos_token_id=127,
        pad_token_id=0,
    )
    model = SHRFForCausalLM(cfg).eval()
    p1 = torch.tensor([[5, 12, 19, 3, 8]])
    p2 = torch.tensor([[0, 0, 5, 12, 19], [5, 12, 19, 3, 8]])
    m2 = torch.tensor([[False, False, True, True, True], [True, True, True, True, True]])

    out1_fast = model.generate(p1, max_new_tokens=6, temperature=0.0, fast=True)
    out1_safe = model.generate(p1, max_new_tokens=6, temperature=0.0, fast=False)
    torch.testing.assert_close(out1_fast, out1_safe)

    out_batch = model.generate(p2, attention_mask=m2, max_new_tokens=6, temperature=0.0, fast=True)
    torch.testing.assert_close(out_batch[1], out1_fast[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p1_cuda_delta_kernels_and_inference_stamp():
    # Verify on-GPU tensor_stamp detects in-place mutation in inference_mode
    with torch.inference_mode():
        w = torch.randn(32, 32, device="cuda")
        s1 = tensor_stamp(w)
        w[7, 13] += 0.125
        s2 = tensor_stamp(w)
        assert s1 != s2

    if get_delta_cuda_module() is None:
        pytest.skip("CUDA extension compiler unavailable")

    torch.manual_seed(41)
    for R, Q in [(12, 16), (24, 48), (32, 64), (64, 96)]:
        k = F.normalize(torch.randn(2, 2, 19, R, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
        v = torch.randn(2, 2, 19, Q, device="cuda", dtype=torch.float32, requires_grad=True)
        q = F.normalize(torch.randn(2, 2, 19, R, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
        a = torch.sigmoid(torch.randn(2, 2, 19, R, device="cuda", dtype=torch.float32)).requires_grad_(True)
        b = torch.sigmoid(torch.randn(2, 2, 19, device="cuda", dtype=torch.float32)).requires_grad_(True)
        s0 = torch.randn(2, 2, R, Q, device="cuda", dtype=torch.float32, requires_grad=True)

        assert cuda_delta_scan_available(k, v, s0)
        y_cu, s_cu = cuda_delta_scan(k, v, q, a, b, s0)
        gy, gs = torch.randn_like(y_cu), torch.randn_like(s_cu)
        grads_cu = torch.autograd.grad((y_cu, s_cu), (k, v, q, a, b, s0), (gy, gs))

        with torch.no_grad():
            ys_cu, ss_cu = cuda_delta_step(k[:, :, 0], v[:, :, 0], q[:, :, 0], a[:, :, 0], b[:, :, 0], s0)

        refs = [t.detach().double().requires_grad_(True) for t in (k, v, q, a, b, s0)]
        y_ref, s_ref = delta_scan(*refs)
        grads_ref = torch.autograd.grad((y_ref, s_ref), refs, (gy.double(), gs.double()))
        ys_ref, ss_ref = delta_scan(*(t[:, :, :1].detach() for t in refs[:5]), refs[5].detach())

        torch.testing.assert_close(y_cu, y_ref.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_cu, s_ref.float(), atol=1e-5, rtol=1e-5)
        for gc, gr in zip(grads_cu, grads_ref, strict=True):
            torch.testing.assert_close(gc, gr.float(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(ys_cu, ys_ref.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ss_cu, ss_ref.float(), atol=1e-5, rtol=1e-5)
