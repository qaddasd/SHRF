"""Regression tests covering Rust FFI, FP64/r>24 delta_scan, EpisodicBridge, modality, cow_fork, tools, and BPE."""
from __future__ import annotations

import json

import pytest
import torch

from shrf import (
    EpisodicTier,
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    ToolRegistry,
    UniversalTokenizer,
    chunked_kl_divergence,
    distill_cross_architecture,
    shrf_from_hf_config,
    transplant_hf_weights,
)
from shrf.cache import _memory_state
from shrf.delta import delta_scan
from shrf.distill import DistillationConfig
from shrf.integration import SwiGLUMoE


def test_episodic_nearest_large_bank_matches_fp64():
    torch.manual_seed(101)
    tier = EpisodicTier(64)
    keys = torch.randn(16, 8, dtype=torch.float32)
    keys[0].zero_()
    vals = torch.randn(16, 4, dtype=torch.float32)
    tier.write(keys, vals)

    for cosine in (False, True):
        for q in (torch.randn(8, dtype=torch.float32), torch.zeros(8, dtype=torch.float32), torch.full((8,), 1e-20)):
            fast = tier.nearest(q, top_k=5, cosine=cosine)
            tier_f64 = EpisodicTier(64)
            tier_f64.write(keys.double(), vals.double())
            ref = tier_f64.nearest(q.double(), top_k=5, cosine=cosine)
            assert [m.episode.sequence for m in fast] == [m.episode.sequence for m in ref]
            for mf, mr in zip(fast, ref, strict=True):
                assert mf.distance == pytest.approx(mr.distance, abs=1e-5, rel=1e-5)


def test_delta_scan_fp64_precision_and_large_r_key():
    torch.manual_seed(202)
    B, H, T, R, Q = 2, 2, 40, 64, 16
    k = torch.nn.functional.normalize(torch.randn(B, H, T, R, dtype=torch.float64), dim=-1).requires_grad_(True)
    q = torch.nn.functional.normalize(torch.randn(B, H, T, R, dtype=torch.float64), dim=-1).requires_grad_(True)
    v = torch.randn(B, H, T, Q, dtype=torch.float64, requires_grad=True)
    alpha = torch.rand(B, H, T, R, dtype=torch.float64).clamp(0.5, 0.99).requires_grad_(True)
    beta = torch.rand(B, H, T, dtype=torch.float64).clamp(0.1, 1.0).requires_grad_(True)
    init = torch.randn(B, H, R, Q, dtype=torch.float64)

    y_scan, s_scan = delta_scan(k, v, q, alpha, beta, state=init, chunk_size=16)
    assert y_scan.dtype == torch.float64 and s_scan.dtype == torch.float64

    cur = init.clone()
    outs = []
    for t in range(T):
        cur = cur * alpha[:, :, t].unsqueeze(-1)
        pred = torch.matmul(k[:, :, t].unsqueeze(-2), cur).squeeze(-2)
        w = beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred)
        cur = cur + k[:, :, t].unsqueeze(-1) * w.unsqueeze(-2)
        outs.append(torch.matmul(q[:, :, t].unsqueeze(-2), cur).squeeze(-2))
    y_ref = torch.stack(outs, dim=2)

    torch.testing.assert_close(y_scan, y_ref, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(s_scan, cur, atol=1e-10, rtol=1e-10)
    (y_scan.square().sum() + s_scan.square().sum()).backward()
    for t in (k, v, q, alpha, beta):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    layer = SHRFDeltaLayer(SHRFDeltaConfig(
        d_model=64, sem_heads=2, assoc_heads=1, assoc_slots=4, assoc_top_k=2, r_key=32, d_value=16,
    )).double().eval()
    x = torch.randn(1, 20, 64, dtype=torch.float64)
    y_full, s_full = layer(x)
    s_step = layer.init_state(1)
    assert s_step.memory.dtype == torch.float64
    step_outs = [layer.step(x[:, t], s_step)[0] for t in range(20)]
    torch.testing.assert_close(y_full, torch.stack(step_outs, dim=1), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(s_full.memory, s_step.memory, atol=1e-10, rtol=1e-10)


def test_episodic_bridge_batch_isolation_and_long_sequence():
    torch.manual_seed(303)
    decoder = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=32, context=16,
        memory_mode="omega", episodic_retrieval=True, episodic_capacity=64,
        episodic_write_threshold=0.0,
    ).eval()
    # Force active bridge readout so row isolation is observable in logits.
    with torch.no_grad():
        decoder.episodic_bridge.ep_out.weight.normal_(std=0.2)
        decoder.episodic_bridge.ep_rgate.bias.fill_(2.0)

    ids_pair = torch.randint(0, 32, (2, 12))
    _, cache_pair = decoder.prefill(ids_pair, chunk_size=4)
    _, cache_row1_only = decoder.prefill(ids_pair[1:2], chunk_size=4)

    probe = torch.randint(0, 32, (1, 1))
    l_pair_row1, _, _ = decoder(torch.cat((probe, probe), dim=0), cache_pair.fork())
    l_single_row1, _, _ = decoder(probe, cache_row1_only)
    torch.testing.assert_close(l_pair_row1[1:], l_single_row1, atol=1e-5, rtol=1e-5)

    # Reorder & snapshot/restore preserve row_episodic cleanly.
    swapped = cache_pair.fork().reorder([1, 0])
    ckpt = decoder.snapshot_stream(swapped)
    restored = decoder.restore_stream(ckpt)
    l_swapped, _, _ = decoder(torch.cat((probe, probe), dim=0), restored)
    torch.testing.assert_close(l_swapped[0:1], l_single_row1, atol=1e-5, rtol=1e-5)

    # Long-sequence (> block_size=128) exact parity (full vs chunked vs 2-stage carry+eviction) + backward.
    long_ids = torch.randint(0, 32, (1, 180))
    decoder.eval()
    with torch.no_grad():
        logits_full, _, _ = decoder(long_ids)
        c_chk = decoder.new_cache(1)
        chunks = [decoder(long_ids[:, s : s + 37], c_chk)[0] for s in range(0, 180, 37)]
        logits_chk = torch.cat(chunks, dim=1)
        torch.testing.assert_close(logits_full, logits_chk, atol=1e-4, rtol=1e-4)

        # 2-stage prefill (16 tokens into row_episodic) + 164-token (> block_size=128) continuation
        # forces eviction of all 16 carried bank entries across chunk boundary.
        c_two = decoder.new_cache(1)
        l_head, _, _ = decoder(long_ids[:, :16], c_two)
        l_tail, _, _ = decoder(long_ids[:, 16:], c_two)
        torch.testing.assert_close(logits_full, torch.cat((l_head, l_tail), dim=1), atol=1e-4, rtol=1e-4)

    decoder.train()
    logits, _, aux = decoder(long_ids)
    assert logits.shape == (1, 180, 32)
    (logits.square().mean() + aux).backward()
    assert decoder.episodic_bridge.ep_out.weight.grad is not None
    assert torch.isfinite(decoder.episodic_bridge.ep_out.weight.grad).all()


def test_multimodal_adapter_and_hf_config_roundtrip(tmp_path):
    torch.manual_seed(404)
    cfg = SHRFUniversalConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        intermediate_size=32,
        layer_types=["omega", "shrf"],
        delta_config={"sem_heads": 2, "assoc_slots": 2, "r_key": 4, "d_value": 4},
        shrf_config={"n_trees": 1, "depth": 2, "r_key": 2, "d_value": 4, "sketch_rank": 2},
        ponder_steps=2,
        ponder_threshold=0.95,
        modality_cfg={"vision_patch_size": 8, "audio_kernel": 16, "audio_stride": 8, "num_actions": 8},
    )
    model = SHRFForCausalLM(cfg).eval()
    assert isinstance(model.model.blocks[0].mem, SHRFDeltaLayer)
    assert model.model.blocks[1].mem.cfg.depth == 2

    ids = torch.randint(0, 64, (2, 5))
    pixels = torch.randn(2, 3, 16, 16)
    audio = torch.randn(2, 1, 32)
    obs = torch.randn(2, 3, 16)
    actions = torch.randint(0, 8, (2, 3))
    logits, cache, _ = model.model(ids, pixels=pixels, audio=audio, actions=actions, obs_embeds=obs)
    assert logits.shape == (2, 5, 64)
    # 4 vision patches + 3 audio frames + 6 transition tokens + 5 text tokens = 18
    assert _memory_state(cache[0]).count.tolist() == [18, 18]

    # Labels with logits_to_keep >= 2 aligns cleanly; < 2 raises ValueError.
    out_kept = model(ids, labels=ids, logits_to_keep=3)
    assert out_kept.loss is not None and torch.isfinite(out_kept.loss)
    with pytest.raises(ValueError, match="logits_to_keep >= 2"):
        model(ids, labels=ids, logits_to_keep=1)


def test_cow_fork_isolation_and_mixed_stream_rejection():
    torch.manual_seed(505)
    decoder = SHRFDecoder(
        vocab_size=32, width=16, layers=4, mlp_hidden=32, context=8,
        layer_types=["shrf", "omega", "swa", "local"],
    ).eval()
    _, cache = decoder.prefill(torch.randint(0, 32, (1, 4)))
    forked = cache.cow_fork()
    with pytest.raises(ValueError, match="different decoder streams"):
        decoder(torch.randint(0, 32, (1, 1)), [cache[0], forked[1], cache[2], cache[3]])

    before_snap = cache.snapshot()
    decoder(torch.randint(0, 32, (1, 3)), forked)
    assert cache[0][0].count.tolist() == [4]
    assert forked[0][0].count.tolist() == [7]
    torch.testing.assert_close(_memory_state(cache[0]).heap, _memory_state(before_snap[0]).heap)
    torch.testing.assert_close(_memory_state(cache[1]).memory, _memory_state(before_snap[1]).memory)


def test_tool_registry_lossless_long_utf8_roundtrip():
    decoder = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=32, context=8, memory_mode="omega")
    cache = decoder.new_cache(1)
    cache.episodic = EpisodicTier(16)
    reg = ToolRegistry()

    long_key = "ключ_" + ("очень_длинный_идентификатор_" * 5) + "🔑"
    long_val = "Ответ на русском языке с эмодзи 🚀 и числом 42: " + ("детали_" * 12)
    w = reg.execute("memory_write", {"key": long_key, "value": long_val}, cache)
    assert w.ok
    r = reg.execute("memory_read", {"key": long_key}, cache)
    assert r.ok and r.result == long_val


def test_bytelevel_bpe_normalizer_and_pretokenizer(tmp_path):
    tok_payload = {
        "normalizer": {"type": "Lowercase"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "vocab": {"Ġ": 0, "h": 1, "i": 2, "Ġhi": 3, "!": 4},
            "merges": [["Ġ", "h"], ["Ġh", "i"]],
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_payload), encoding="utf-8")
    tok = UniversalTokenizer.from_pretrained(tmp_path)
    ids = tok.encode("HI!")
    assert ids == [3, 4]
    assert tok.decode(ids) == " hi!"


def test_delta_output_gate_ponder_aux_and_moe_parity():
    torch.manual_seed(606)
    cfg = SHRFDeltaConfig(d_model=24, sem_heads=2, assoc_slots=2, r_key=6, d_value=8, use_output_gate=True)
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(2, 10, 24)
    y_full, s_full = layer(x)
    s_step = layer.init_state(2)
    step_outs = [layer.step(x[:, t], s_step)[0] for t in range(10)]
    torch.testing.assert_close(y_full, torch.stack(step_outs, dim=1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_full.memory, s_step.memory, atol=1e-5, rtol=1e-5)

    # Ponder cost aux loss drives gradients into ponder_halt.
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=1, mlp_hidden=32, context=8,
        memory_mode="omega", ponder_steps=3, ponder_aux_weight=0.1,
    )
    ids = torch.randint(0, 32, (2, 4))
    logits, _, aux = dec(ids)
    assert float(aux) > 0.0
    (logits.square().mean() + aux).backward()
    assert dec.ponder_halt.bias.grad is not None and dec.ponder_halt.bias.grad.abs().item() > 0.0

    # SwiGLUMoE fast single-expert-loop dispatch matches explicit top-k reference.
    moe = SwiGLUMoE(16, 24, num_experts=4, top_k=2).eval()
    xm = torch.randn(2, 5, 16, requires_grad=True)
    out = moe(xm)
    flat = xm.reshape(-1, 16)
    probs = moe.router(flat).float().softmax(-1)
    top_w, top_idx = probs.topk(2, dim=-1)
    top_w = (top_w / top_w.sum(-1, keepdim=True).clamp_min(1e-8)).to(xm.dtype)
    ref = torch.zeros_like(flat)
    for k_slot in range(2):
        for e_id, expert in enumerate(moe.experts):
            sel = top_idx[:, k_slot] == e_id
            if sel.any():
                ref[sel] = ref[sel] + top_w[sel, k_slot].unsqueeze(-1) * expert(flat[sel])
    torch.testing.assert_close(out, ref.reshape(2, 5, 16), atol=1e-5, rtol=1e-5)
    out.square().sum().backward()
    assert xm.grad is not None and torch.isfinite(xm.grad).all()


def test_chunked_kl_svd_warmstart_and_three_stage_distillation():
    torch.manual_seed(707)
    # 1. Exact chunked_kl_divergence parity with dense F.kl_div (values + grads).
    s_h = torch.randn(2, 6, 16, requires_grad=True)
    t_h = torch.randn(2, 6, 16)
    w_s = torch.randn(32, 16, requires_grad=True)
    w_t = torch.randn(32, 16)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    kl_c = chunked_kl_divergence(s_h, w_s, t_h, w_t, mask=mask, temperature=1.5, chunk_tokens=3)
    s_h2 = s_h.detach().clone().requires_grad_(True)
    w_s2 = w_s.detach().clone().requires_grad_(True)
    s_lp = torch.nn.functional.log_softmax((s_h2[mask] @ w_s2.T).float() / 1.5, dim=-1)
    t_lp = torch.nn.functional.log_softmax((t_h[mask] @ w_t.T).float() / 1.5, dim=-1)
    kl_d = torch.nn.functional.kl_div(s_lp, t_lp, reduction="batchmean", log_target=True) * (1.5 ** 2)
    torch.testing.assert_close(kl_c, kl_d, atol=1e-5, rtol=1e-5)
    g1 = torch.autograd.grad(kl_c, (s_h, w_s))
    g2 = torch.autograd.grad(kl_d, (s_h2, w_s2))
    torch.testing.assert_close(g1[0], g2[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g1[1], g2[1], atol=1e-5, rtol=1e-5)

    # 2. LFM3-style teacher -> omega_hybrid student SVD warmstart + 3-stage MOHAWK distillation.
    hf_cfg = {
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 3,
        "intermediate_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "conv_L_cache": 3,
        "sliding_window": 8,
        "use_sandwich_norm": True,
        "layer_types": ["conv", "sliding_attention", "full_attention"],
    }
    t_cfg = shrf_from_hf_config(hf_cfg, layer_types="auto")
    teacher = SHRFForCausalLM(t_cfg).eval()
    s_cfg = shrf_from_hf_config(
        hf_cfg,
        layer_types="o1_hybrid",
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 2, "r_key": 4, "d_value": 4, "use_output_gate": True},
    )
    student = SHRFForCausalLM(s_cfg)
    report = transplant_hf_weights(student, teacher.model.state_dict(), warmstart_delta=True)
    assert report["warmstarted_delta_layers"] == [2]
    assert student.model.layer_types == ("gated_local", "swa", "omega")

    batches = [torch.randint(0, 32, (2, 12)) for _ in range(4)]
    with torch.no_grad():
        th0 = teacher.model.final(teacher.model(batches[0], return_hidden=True)[0])
        sh0 = student.model.final(student.model(batches[0], return_hidden=True)[0])
        kl_before = float(chunked_kl_divergence(sh0, student.model._output_weight(), th0, teacher.model._output_weight()))

    metrics = distill_cross_architecture(
        teacher,
        student,
        batches,
        DistillationConfig(stage1_steps=20, stage2_steps=20, stage3_steps=25, lr_stage1=1e-2, lr_stage2=5e-3, lr_stage3=5e-3),
    )
    student.eval()
    with torch.no_grad():
        th1 = teacher.model.final(teacher.model(batches[0], return_hidden=True)[0])
        sh1 = student.model.final(student.model(batches[0], return_hidden=True)[0])
        kl_after = float(chunked_kl_divergence(sh1, student.model._output_weight(), th1, teacher.model._output_weight()))
    assert metrics["layers"] == 1.0
    assert kl_after < kl_before * 0.5

