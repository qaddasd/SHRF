"""Wave 3 tests: Randomized & Dual-Hash Dynamic-Dictionary Routing (arXiv:2612.15100),
FP16-AMP training parity & speed, and pinned FP16-AMP CUDA Graph B=1 / B>1 decode.
"""
from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional as F

from shrf import (
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    chunked_cross_entropy,
    fast_mode,
    omega_v3_defaults,
)
from shrf._cuda_ops import cuda_delta_salted_route, get_delta_cuda_module
from shrf.delta import apply_salted_orthogonal


def test_salted_orthogonal_transform_orthogonality_gradients_and_cuda_parity():
    torch.manual_seed(301)
    extreme_salts = torch.tensor(
        [0, 1, -1, -(1 << 63), (1 << 63) - 1, 0x123456789ABCDEF],
        dtype=torch.int64,
    )
    for r in (1, 4, 12, 16, 24, 32, 64):
        eye = torch.eye(r, dtype=torch.float32).unsqueeze(0).expand(2, r, r)  # [ah=2, J=r, r]
        q0 = apply_salted_orthogonal(eye, extreme_salts, table_idx=0)  # [B, 2, r, r]
        q1 = apply_salted_orthogonal(eye, extreme_salts, table_idx=1)
        assert q0.shape == (len(extreme_salts), 2, r, r)

        # Exact orthogonality: Q Q^T = I
        gram0 = torch.matmul(q0, q0.transpose(-1, -2))
        gram1 = torch.matmul(q1, q1.transpose(-1, -2))
        ident = torch.eye(r, dtype=torch.float32)
        torch.testing.assert_close(gram0, ident.expand_as(gram0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gram1, ident.expand_as(gram1), atol=1e-5, rtol=1e-5)

        if r >= 4:
            # Distinct salts, heads, and tables produce distinct orthogonal transforms.
            assert float((q0[0, 0] - q0[1, 0]).abs().max()) > 1e-2
            assert float((q0[0, 0] - q0[0, 1]).abs().max()) > 1e-2
            assert float((q0[0, 0] - q1[0, 0]).abs().max()) > 1e-2

        # Exact CUDA fused kernel parity with pure PyTorch across all r <= 64 and both modes.
        if torch.cuda.is_available() and get_delta_cuda_module() is not None:
            base = F.normalize(torch.randn(2, 6, r, device="cuda", dtype=torch.float32), dim=-1)
            salts_cu = extreme_salts.to("cuda")
            for dual_hash in (False, True):
                out_cu = cuda_delta_salted_route(base, salts_cu, dual_hash, 10.0)
                if dual_hash:
                    j0 = 3
                    ref = torch.cat(
                        (
                            apply_salted_orthogonal(base[:, :j0], salts_cu, table_idx=0),
                            apply_salted_orthogonal(base[:, j0:], salts_cu, table_idx=1),
                        ),
                        dim=-2,
                    ) * 10.0
                else:
                    ref = apply_salted_orthogonal(base, salts_cu, table_idx=0) * 10.0
                torch.testing.assert_close(out_cu, ref, atol=1e-5, rtol=1e-5)
                # CPU vs CUDA exact match on identical inputs
                ref_cpu = apply_salted_orthogonal(base.cpu(), extreme_salts, table_idx=0)
                if not dual_hash:
                    torch.testing.assert_close(out_cu.cpu() / 10.0, ref_cpu, atol=1e-5, rtol=1e-5)

    # Differentiability w.r.t. routing anchors (exact gradcheck in float64 for power-of-2 and non-power-of-2 r)
    grad_salt = torch.tensor([1337, -987654321012345], dtype=torch.int64)
    for r in (6, 8):
        x64 = torch.randn(1, 4, r, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda inp, s=grad_salt: apply_salted_orthogonal(inp, s, table_idx=0),
            (x64,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


def test_randomized_routing_config_validation_and_defaults():
    # Invalid dual_hash configurations raise ValueError cleanly.
    with pytest.raises(ValueError, match="assoc_slots >= 2"):
        SHRFDeltaConfig(d_model=32, assoc_slots=1, dual_hash_routing=True)
    with pytest.raises(ValueError, match="assoc_top_k"):
        SHRFDeltaConfig(d_model=32, assoc_slots=4, assoc_top_k=1, dual_hash_routing=True)

    # Valid configurations & omega_v3_defaults kwargs
    d_default = omega_v3_defaults(128)
    assert d_default["r_key"] == 32 and d_default["d_value"] == 32
    assert d_default["randomized_routing"] is False
    assert d_default["dual_hash_routing"] is False

    d_rand = omega_v3_defaults(128, randomized_routing=True, dual_hash_routing=True)
    assert d_rand["randomized_routing"] is True
    assert d_rand["dual_hash_routing"] is True

    # state_bytes includes 8 bytes/row for route_salt only when salted routing is enabled.
    l_det = SHRFDeltaLayer(SHRFDeltaConfig(d_model=32, assoc_slots=4, assoc_top_k=2))
    l_rnd = SHRFDeltaLayer(SHRFDeltaConfig(d_model=32, assoc_slots=4, assoc_top_k=2, randomized_routing=True))
    assert l_rnd.state_bytes(batch=3) - l_det.state_bytes(batch=3) == 3 * 8

    # SHRFUniversalConfig serialization round-trip preserves flags
    ucfg = SHRFUniversalConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        layer_types="omega_v3",
        delta_config={"randomized_routing": True, "dual_hash_routing": True},
    )
    reloaded = SHRFUniversalConfig.from_dict(ucfg.to_dict())
    dec = reloaded.build_decoder()
    for block in dec.blocks:
        assert block.mem.cfg.randomized_routing is True
        assert block.mem.cfg.dual_hash_routing is True


@pytest.mark.parametrize("device_str", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("r_key", "ah", "top_k", "rand_route", "dual_hash"),
    [
        (12, 1, 2, True, False),
        (12, 2, 2, True, True),
        (32, 1, 2, True, True),
        (32, 2, None, False, True),
    ],
)
def test_randomized_and_dual_hash_prefill_chunked_t1_and_state_lifecycle(
    device_str: str,
    r_key: int,
    ah: int,
    top_k: int | None,
    rand_route: bool,
    dual_hash: bool,
):
    if device_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device(device_str)
    torch.manual_seed(310 + r_key + ah)

    cfg = SHRFDeltaConfig(
        d_model=64,
        sem_heads=2,
        assoc_heads=ah,
        assoc_slots=6,
        assoc_top_k=top_k,
        r_key=r_key,
        d_value=16,
        write_lag=0,
        beta_scale=2.0,
        prior_surprise=True,
        use_rope=True,
        surprise_gate=True,
        use_short_conv=True,
        use_output_norm=True,
        use_output_gate=True,
        randomized_routing=rand_route,
        dual_hash_routing=dual_hash,
    )
    layer = SHRFDeltaLayer(cfg).to(device).eval()
    with torch.no_grad():
        layer.a_surprise.weight.normal_(std=0.2)
        layer.aq_delta.weight.normal_(std=0.2)

    B, T = 2, 14
    x = torch.randn(B, T, 64, device=device)
    salt = torch.tensor([111111111111, -222222222222], device=device, dtype=torch.int64)

    with torch.no_grad():
        st_full = layer.init_state(B, device=device, route_salt=salt)
        y_full, st_full = layer(x, st_full)

        # Chunked prefill matches full prefill
        st_chk = layer.init_state(B, device=device, route_salt=salt)
        y_c1, st_chk = layer(x[:, :5], st_chk)
        y_c2, st_chk = layer(x[:, 5:10], st_chk)
        y_c3, st_chk = layer(x[:, 10:], st_chk)
        y_chk = torch.cat((y_c1, y_c2, y_c3), dim=1)

        # T=1 decode (both strict and fast_mode CUDA fused path) matches full prefill
        st_t1 = layer.init_state(B, device=device, route_salt=salt)
        y_pre, st_t1 = layer(x[:, :4], st_t1)
        outs_t1 = [y_pre]
        with fast_mode(True):
            for t in range(4, T):
                yt, st_t1 = layer(x[:, t : t + 1], st_t1)
                outs_t1.append(yt)
        y_t1 = torch.cat(outs_t1, dim=1)

    tol = 1e-4 if device_str == "cuda" else 1e-5
    torch.testing.assert_close(y_chk, y_full, atol=tol, rtol=tol)
    torch.testing.assert_close(y_t1, y_full, atol=tol, rtol=tol)
    torch.testing.assert_close(st_t1.memory, st_full.memory, atol=tol, rtol=tol)
    assert torch.equal(st_t1.route_salt, salt)

    # Full decoder lifecycle: snapshot_stream/restore_stream, fork, cow_fork, reorder, rollback, reset_mask!
    dec = SHRFDecoder(
        vocab_size=48,
        width=64,
        layers=2,
        mlp_hidden=128,
        context=32,
        layer_types="omega_v3",
        delta_cfg={
            "assoc_heads": ah,
            "assoc_slots": 6,
            "assoc_top_k": top_k,
            "r_key": r_key,
            "d_value": 16,
            "randomized_routing": rand_route,
            "dual_hash_routing": dual_hash,
            "load_balance_weight": 0.0,
        },
    ).to(device).eval()
    ids = torch.randint(0, 48, (B, 10), device=device)

    with torch.no_grad():
        cache = dec.new_cache(B)
        saved_salts = [s[0].route_salt.clone() if isinstance(s, tuple) else s.route_salt.clone() for s in cache]
        l_pref, _ = dec.prefill(ids[:, :6], cache)

        # 1. snapshot_stream & restore_stream preserve route_salt and continuation parity
        snap = dec.snapshot_stream(cache)
        restored = dec.restore_stream(snap)
        for s_orig, s_res in zip(cache, restored, strict=True):
            m_o = s_orig[0] if isinstance(s_orig, tuple) else s_orig
            m_r = s_res[0] if isinstance(s_res, tuple) else s_res
            assert torch.equal(m_o.route_salt, m_r.route_salt)

        # 2. fork, cow_fork, reorder, rollback
        forked = cache.fork()
        cow = cache.cow_fork()
        prefix_snap = cache.snapshot()
        l_cont_orig, _, _ = dec(ids[:, 6:], cache)
        l_cont_res, _, _ = dec(ids[:, 6:], restored)
        l_cont_fork, _, _ = dec(ids[:, 6:], forked)
        with fast_mode(True):
            l_cont_cow, _, _ = dec(ids[:, 6:], cow)
        torch.testing.assert_close(l_cont_res, l_cont_orig, atol=tol, rtol=tol)
        torch.testing.assert_close(l_cont_fork, l_cont_orig, atol=tol, rtol=tol)
        torch.testing.assert_close(l_cont_cow, l_cont_orig, atol=tol, rtol=tol)

        # Reorder [1, 0] must reorder route_salt along with memory!
        reord = prefix_snap.clone().reorder([1, 0])
        l_reord, _, _ = dec(ids[[1, 0], 6:], reord)
        torch.testing.assert_close(l_reord, l_cont_orig[[1, 0]], atol=tol, rtol=tol)

        # Rollback restores exact route_salt and matches continuation
        cache.rollback(prefix_snap)
        l_rb, _, _ = dec(ids[:, 6:], cache)
        torch.testing.assert_close(l_rb, l_cont_orig, atol=tol, rtol=tol)

        # 3. reset_mask preserves route_salt and isolates docB from docA
        cache_packed = dec.new_cache(B)
        cache_docb = dec.new_cache(B)
        for s_p, s_b, s_val in zip(cache_packed, cache_docb, saved_salts, strict=True):
            (s_p[0] if isinstance(s_p, tuple) else s_p).route_salt = s_val.clone()
            (s_b[0] if isinstance(s_b, tuple) else s_b).route_salt = s_val.clone()
        rm = torch.zeros((B, 10), device=device, dtype=torch.bool)
        rm[:, 5] = True
        l_pack, _, _ = dec(ids, cache_packed, reset_mask=rm)
        l_docb, _, _ = dec(ids[:, 5:], cache_docb)
        torch.testing.assert_close(l_pack[:, 5:], l_docb, atol=tol, rtol=tol)
        for s_p, s_val in zip(cache_packed, saved_salts, strict=True):
            assert torch.equal((s_p[0] if isinstance(s_p, tuple) else s_p).route_salt, s_val)

    # 4. Gradients through a_route and checkpoint_blocks=True parity
    dec.train()
    dec.zero_grad(set_to_none=True)
    torch.manual_seed(999)
    l_nc, _, aux_nc = dec(ids, checkpoint_blocks=False)
    (l_nc.square().mean() + aux_nc).backward()
    a_route_grad_nc = dec.blocks[0].mem.a_route.grad.detach().clone()
    assert float(a_route_grad_nc.abs().max()) > 0.0

    dec.zero_grad(set_to_none=True)
    torch.manual_seed(999)
    l_ck, _, aux_ck = dec(ids, checkpoint_blocks=True)
    (l_ck.square().mean() + aux_ck).backward()
    torch.testing.assert_close(l_ck.detach(), l_nc.detach(), atol=tol, rtol=tol)
    torch.testing.assert_close(dec.blocks[0].mem.a_route.grad, a_route_grad_nc, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("layer_types", "rand_route", "dual_hash", "use_amp"),
    [
        ("omega_v3", True, False, False),
        ("omega_v3", True, True, False),
        ("omega_v3", True, True, True),
        ("hybrid_v3", True, True, True),
    ],
)
def test_randomized_and_dual_hash_cuda_graph_decode_and_dynamic_salt_switching(
    layer_types: str,
    rand_route: bool,
    dual_hash: bool,
    use_amp: bool,
):
    torch.manual_seed(320)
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
        delta_config={
            "randomized_routing": rand_route,
            "dual_hash_routing": dual_hash,
            "assoc_slots": 8,
            "assoc_top_k": 2,
        },
    )
    model = SHRFForCausalLM(cfg, dtype=torch.float32).to(device).eval()
    prompt = torch.randint(0, 256, (1, 10), device=device)
    ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else torch.amp.autocast("cuda", enabled=False)

    # Stream 1 and Stream 2 with DIFFERENT explicit salts sharing ONE captured CUDA Graph!
    with ctx, torch.inference_mode(), fast_mode(True):
        cache1_e = model.model.new_cache(1)
        cache2_e = model.model.new_cache(1)
        for st1, st2 in zip(cache1_e, cache2_e, strict=True):
            m1 = st1[0] if isinstance(st1, tuple) else st1
            m2 = st2[0] if isinstance(st2, tuple) else st2
            if hasattr(m1, "route_salt") and m1.route_salt is not None:
                m1.route_salt.fill_(123456789)
                m2.route_salt.fill_(-987654321)

        l1_pre, _ = model.model.prefill(prompt, cache1_e)
        l2_pre, _ = model.model.prefill(prompt, cache2_e)

        runner = model._get_or_capture_cuda_graph_runner(cache1_e, 1, prompt.shape[1], 16, device)

        # Verify Stream 1 parity
        runner.load_from_cache(cache1_e)
        tok1 = l1_pre[:, -1:].argmax(dim=-1)
        diff1 = 0.0
        s1_logits = []
        for _ in range(10):
            le, _, _ = model.model(tok1, cache1_e, return_last_logits=True)
            lg = runner.replay(tok1)
            diff1 = max(diff1, float((le.float() - lg.float()).abs().max().item()))
            s1_logits.append(lg.float().clone())
            tok1 = le[:, -1:].argmax(dim=-1)
        assert diff1 < 1e-3, f"Stream 1 CUDA Graph max_diff={diff1:.2e}"

        # Reuse the EXACT SAME captured graph for Stream 2 with a different route_salt!
        runner.load_from_cache(cache2_e)
        tok2 = l2_pre[:, -1:].argmax(dim=-1)
        diff2 = 0.0
        s2_logits = []
        for _ in range(10):
            le, _, _ = model.model(tok2, cache2_e, return_last_logits=True)
            lg = runner.replay(tok2)
            diff2 = max(diff2, float((le.float() - lg.float()).abs().max().item()))
            s2_logits.append(lg.float().clone())
            tok2 = le[:, -1:].argmax(dim=-1)
        assert diff2 < 1e-3, f"Stream 2 CUDA Graph max_diff={diff2:.2e}"

        # Confirm the graph actually read the updated salt_buf dynamically on GPU!
        cross_diff = max(float((a - b).abs().max().item()) for a, b in zip(s1_logits, s2_logits, strict=True))
        assert cross_diff > 1e-5, "CUDA Graph must respond dynamically to updated route_salt"


def test_adversarial_clustered_keys_load_balance_and_dual_hash_collision_reduction():
    """Verify arXiv:2612.15100 load-balance and collision reduction under adversarial clustered keys."""
    torch.manual_seed(330)
    J, r, n_keys = 8, 32, 160
    base_cfg = {
        "d_model": 64, "sem_heads": 2, "assoc_heads": 1, "assoc_slots": J, "assoc_top_k": 2,
        "r_key": r, "d_value": 16, "write_lag": 0, "beta_scale": 2.0, "route_tau": 0.1,
    }
    det_layer = SHRFDeltaLayer(SHRFDeltaConfig(**base_cfg, randomized_routing=False, dual_hash_routing=False)).eval()
    rnd_layer = SHRFDeltaLayer(SHRFDeltaConfig(**base_cfg, randomized_routing=True, dual_hash_routing=False)).eval()
    dual_layer = SHRFDeltaLayer(SHRFDeltaConfig(**base_cfg, randomized_routing=True, dual_hash_routing=True)).eval()
    rnd_layer.load_state_dict(det_layer.state_dict())
    dual_layer.load_state_dict(det_layer.state_dict())

    # Adaptive adversary probes deterministic a_route to find n_keys distinct unit keys all hitting slot 0.
    a_det = F.normalize(det_layer.a_route.detach(), dim=-1)  # [J, r]
    adv_chunks = []
    collected = 0
    while collected < n_keys:
        cand = F.normalize(torch.randn(512, r), dim=-1)
        hit0 = (cand @ a_det.T).argmax(dim=-1) == 0
        chosen = cand[hit0]
        adv_chunks.append(chosen)
        collected += chosen.shape[0]
    adv_keys = torch.cat(adv_chunks, dim=0)[:n_keys].unsqueeze(0)  # [1, n_keys, r]

    def _metrics(probs: torch.Tensor) -> tuple[float, float, float, float]:
        # probs: [1, n_keys, 1, J]
        p = probs[0, :, 0]  # [n_keys, J]
        primary = p.argmax(dim=-1)
        counts = torch.bincount(primary, minlength=J).float()
        imbalance = float(counts.max().item() / (n_keys / J))
        freq = counts / n_keys
        nz = freq[freq > 0]
        entropy = float(-(nz * nz.log()).sum().item() / math.log(J))
        # Pairwise primary collision rate & exact unordered top-2 pair collision rate
        prim_coll = float(((counts * (counts - 1)).sum() / (n_keys * (n_keys - 1))).item())
        top2 = p.topk(2, dim=-1).indices.sort(dim=-1).values
        pair_ids = top2[:, 0] * J + top2[:, 1]
        pair_counts = torch.bincount(pair_ids, minlength=J * J).float()
        pair_coll = float(((pair_counts * (pair_counts - 1)).sum() / (n_keys * (n_keys - 1))).item())
        return imbalance, entropy, prim_coll, pair_coll

    _, p_det = det_layer.compute_route_probs(adv_keys, route_salt=None)
    det_imb, det_ent, det_pcoll, _ = _metrics(p_det)
    assert det_imb == pytest.approx(float(J), abs=1e-6)
    assert det_ent == pytest.approx(0.0, abs=1e-6)
    assert det_pcoll == pytest.approx(1.0, abs=1e-6)

    # Average across 8 independent per-stream random salts
    rnd_imbs, rnd_ents, rnd_pcolls = [], [], []
    dual_imbs, dual_ents, dual_pair_colls = [], [], []
    for s_idx in range(8):
        salt = torch.tensor([10007 * (s_idx + 1) ^ 0x5A5A5A5A5A5A], dtype=torch.int64)
        _, p_rnd = rnd_layer.compute_route_probs(adv_keys, route_salt=salt)
        imb, ent, pcoll, _ = _metrics(p_rnd)
        rnd_imbs.append(imb)
        rnd_ents.append(ent)
        rnd_pcolls.append(pcoll)

        _, p_dual = dual_layer.compute_route_probs(adv_keys, route_salt=salt)
        # Verify structural 2-table guarantee: every key selects exactly 1 slot in [0, J//2) and 1 in [J//2, J).
        active_t0 = (p_dual[0, :, 0, : J // 2] > 0).sum(dim=-1)
        active_t1 = (p_dual[0, :, 0, J // 2 :] > 0).sum(dim=-1)
        assert bool((active_t0 == 1).all()) and bool((active_t1 == 1).all())
        dimb, dent, _, dpair = _metrics(p_dual)
        dual_imbs.append(dimb)
        dual_ents.append(dent)
        dual_pair_colls.append(dpair)

    assert sum(rnd_imbs) / len(rnd_imbs) < 3.0
    assert sum(rnd_ents) / len(rnd_ents) > 0.75
    assert sum(rnd_pcolls) / len(rnd_pcolls) < 0.30
    assert sum(dual_imbs) / len(dual_imbs) < 3.0
    assert sum(dual_ents) / len(dual_ents) > 0.75
    assert sum(dual_pair_colls) / len(dual_pair_colls) < 0.15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp16_amp_training_fp64_parity_and_inside_outside_autocast_backward():
    torch.manual_seed(340)
    device = torch.device("cuda")
    dcfg = SHRFDeltaConfig(d_model=128, chunk_size=128, **omega_v3_defaults(128))
    layer_cu = SHRFDeltaLayer(dcfg).to(device).train()
    with torch.no_grad():
        layer_cu.a_surprise.weight.normal_(std=0.2)
    layer_ref = SHRFDeltaLayer(dcfg).double().train()
    layer_ref.load_state_dict({k: v.detach().cpu().double() for k, v in layer_cu.state_dict().items()})

    x_cu = torch.randn(1, 96, 128, device=device, requires_grad=True)
    x_ref = x_cu.detach().cpu().double().requires_grad_(True)

    y_ref, _, aux_ref = layer_ref(x_ref, return_aux=True)
    (y_ref.square().mean() + aux_ref).backward()

    # Verify both standard AMP (backward outside autocast) and inside-autocast backward match FP64 (< 1e-3).
    for bwd_inside in (False, True):
        layer_cu.zero_grad(set_to_none=True)
        x_in = x_cu.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.float16), fast_mode(True):
            y_amp, _, aux_amp = layer_cu(x_in, return_aux=True)
            assert y_amp.dtype == torch.float16
            loss = y_amp.float().square().mean() + aux_amp
            if bwd_inside:
                loss.backward()
        if not bwd_inside:
            loss.backward()
        assert float((y_amp.detach().cpu().double() - y_ref.detach()).abs().mean()) < 5e-4
        torch.testing.assert_close(y_amp.detach().cpu().double(), y_ref.detach(), atol=3e-3, rtol=3e-3)
        torch.testing.assert_close(x_in.grad.cpu().double(), x_ref.grad, atol=3e-3, rtol=3e-3)

    # Verify chunked_cross_entropy under FP16-AMP matches exact FP32 reference.
    h = torch.randn(2, 64, 128, device=device, requires_grad=True)
    w = torch.randn(512, 128, device=device, requires_grad=True)
    targets = torch.randint(0, 512, (2, 64), device=device)
    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    loss_ref = F.cross_entropy(F.linear(h_ref, w_ref).reshape(-1, 512), targets.reshape(-1))
    loss_ref.backward()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss_ce = chunked_cross_entropy(h, w, targets, chunk_tokens=32)
    loss_ce.backward()
    torch.testing.assert_close(loss_ce.detach(), loss_ref.detach(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(h.grad, h_ref.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layer_types", ["omega_v2", "omega_v3", "hybrid_v3", "gqa"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_pinned_fp16_amp_cuda_graph_b1_b4_exact_parity_and_param_safety(
    layer_types: str,
    batch_size: int,
):
    """Verify pinned pre-cast FP16-AMP CUDA Graph leaves FP32 weights untouched and matches eager."""
    torch.manual_seed(350 + batch_size)
    device = torch.device("cuda")
    cfg = SHRFUniversalConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        eos_token_id=None,
    )
    model = SHRFForCausalLM(cfg, dtype=torch.float32).to(device).eval()
    param_snapshot = [(p.data_ptr(), p._version, p.dtype) for p in model.parameters()]
    prompt = torch.randint(0, 256, (batch_size, 12), device=device)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        out_eager = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=False)
        assert not model._last_generate_used_cuda_graph
        out_graph = model.generate(prompt, max_new_tokens=16, temperature=0.0, fast=True, use_cuda_graph=True)
        assert model._last_generate_used_cuda_graph
        assert torch.equal(out_graph, out_eager)

        # Step-by-step logit parity check
        with torch.inference_mode(), fast_mode(True):
            l_pre, cache_e = model.model.prefill(prompt)
            runner = model._get_or_capture_cuda_graph_runner(cache_e, batch_size, 12, 16, device)
            runner.load_from_cache(cache_e)
            tok = l_pre[:, -1:].argmax(dim=-1)
            max_diff = 0.0
            for _ in range(10):
                le, _, _ = model.model(tok, cache_e, return_last_logits=True)
                lg = runner.replay(tok)
                max_diff = max(max_diff, float((le.float() - lg.float()).abs().max().item()))
                tok = le[:, -1:].argmax(dim=-1)
            assert max_diff < 1e-3, f"{layer_types} B={batch_size} FP16-AMP max_diff={max_diff:.2e}"

    # Verify original FP32 parameters were NEVER mutated or left cast to FP16!
    after_snapshot = [(p.data_ptr(), p._version, p.dtype) for p in model.parameters()]
    assert after_snapshot == param_snapshot
    assert getattr(model.model, "_amp_output_weight_override", None) is None

    # Verify in-place parameter update invalidates pinned FP16 CUDA Graph runner!
    prev_runners = list(model._cuda_graph_cache.values())
    with torch.no_grad():
        # Flipping final RMSNorm weight negates all tied self-dot-products so argmax is guaranteed to change.
        model.model.final.weight.mul_(-1.0)
        model.model.embed.weight.add_(torch.randn_like(model.model.embed.weight) * 0.25)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out_e2 = model.generate(prompt, max_new_tokens=12, temperature=0.0, fast=True, use_cuda_graph=False)
        out_g2 = model.generate(prompt, max_new_tokens=12, temperature=0.0, fast=True, use_cuda_graph=True)
    assert model._last_generate_used_cuda_graph
    assert all(r not in prev_runners for r in model._cuda_graph_cache.values())
    assert torch.equal(out_g2, out_e2)
    assert not torch.equal(out_g2[:, 12:], out_graph[:, 12:24])
