"""Tests for SHRF-Omega (SHRFDeltaLayer), EpisodicTier integration, blocked scans, and packaging contracts."""
from __future__ import annotations

import pytest
import torch

from experiments.language import TinyDecoder
from experiments.reasoning import decode_batch
from experiments.reasoning_tokenizer import ReasoningTokenizer
from experiments.train_100m import export_weights
from shrf import (
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFDeltaLayer,
)
from shrf._snapshot import inspect_snapshot
from shrf.delta import delta_scan
from shrf.integration import CausalLocalMixer, LlamaSHRFBlock
from shrf.scans import exclusive_segmented_cumsum


def _manual_delta_step_reference(k, v, q, alpha, beta, state=None):
    batch, heads, length, r = k.shape
    q_dim = v.shape[-1]
    cur = k.new_zeros((batch, heads, r, q_dim), dtype=torch.float32) if state is None else state.float().clone()
    outs = []
    for t in range(length):
        cur = cur * alpha[:, :, t].float().unsqueeze(-1)
        pred = torch.matmul(k[:, :, t].float().unsqueeze(-2), cur).squeeze(-2)
        w = beta[:, :, t].float().unsqueeze(-1) * (v[:, :, t].float() - pred)
        cur = cur + k[:, :, t].float().unsqueeze(-1) * w.unsqueeze(-2)
        out = torch.matmul(q[:, :, t].float().unsqueeze(-2), cur).squeeze(-2)
        outs.append(out.to(v.dtype))
    out_all = torch.stack(outs, dim=2) if outs else v.new_empty((batch, heads, 0, q_dim))
    return out_all, cur


def test_delta_config_validation():
    with pytest.raises(ValueError):
        SHRFDeltaConfig(d_model=0)
    with pytest.raises(ValueError):
        SHRFDeltaConfig(sem_heads=0)
    with pytest.raises(ValueError):
        SHRFDeltaConfig(write_lag=2)
    with pytest.raises(ValueError):
        SHRFDeltaConfig(route_tau=0.0)
    with pytest.raises(ValueError):
        SHRFDeltaConfig(gate_power=0.5)
    with pytest.raises(ValueError):
        SHRFDeltaConfig(load_balance_weight=-0.1)


@pytest.mark.parametrize("length", [0, 1, 5, 17, 65])
def test_delta_scan_chunked_matches_step_oracle_and_grads(length):
    torch.manual_seed(7)
    batch, heads, r, q_dim = 2, 4, 8, 6
    k = torch.nn.functional.normalize(torch.randn(batch, heads, length, r), dim=-1).requires_grad_(True)
    q = torch.nn.functional.normalize(torch.randn(batch, heads, length, r), dim=-1).requires_grad_(True)
    v = torch.randn(batch, heads, length, q_dim, requires_grad=True)
    alpha = torch.rand(batch, heads, length, r).clamp(0.4, 1.0).requires_grad_(True)
    beta = torch.rand(batch, heads, length).clamp(0.05, 1.0).requires_grad_(True)
    init = torch.randn(batch, heads, r, q_dim)

    y_scan, s_scan = delta_scan(k, v, q, alpha, beta, state=init, chunk_size=12)
    y_ref, s_ref = _manual_delta_step_reference(k.detach(), v.detach(), q.detach(), alpha.detach(), beta.detach(), init)

    torch.testing.assert_close(y_scan.detach(), y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_scan.detach(), s_ref, atol=1e-5, rtol=1e-5)

    if length > 0:
        loss = y_scan.square().sum() + s_scan.square().sum()
        loss.backward()
        for tensor in (k, v, q, alpha, beta):
            assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_delta_scan_exact_key_value_overwrite_and_isolation():
    torch.manual_seed(11)
    # Orthogonal keys for slot isolation, plus direct overwrite on k0 -> v1 -> v2.
    eye = torch.eye(4)
    k = torch.stack([eye[0], eye[1], eye[0]], dim=0)[None, None]  # [1, 1, 3, 4]
    v0 = torch.tensor([1.0, -2.0, 0.5, 3.0])
    v1 = torch.tensor([-0.5, 4.0, 1.5, -1.0])
    v2 = torch.tensor([9.0, 0.25, -3.5, 2.0])
    v = torch.stack([v0, v1, v2], dim=0)[None, None]
    q = k.clone()
    alpha = torch.ones_like(k)
    beta = torch.ones(1, 1, 3)

    y, state = delta_scan(k, v, q, alpha, beta, chunk_size=2)
    torch.testing.assert_close(y[0, 0, 2], v2, atol=1e-5, rtol=1e-5)
    recalled_k1 = torch.matmul(eye[1].unsqueeze(0), state[0, 0]).squeeze(0)
    torch.testing.assert_close(recalled_k1, v1, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("write_lag", [0, 1])
def test_shrf_delta_layer_streaming_parity(write_lag):
    torch.manual_seed(13 + write_lag)
    cfg = SHRFDeltaConfig(d_model=24, sem_heads=2, assoc_slots=3, r_key=6, d_value=8, chunk_size=7, write_lag=write_lag)
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(2, 19, 24)
    write_weight = torch.rand(2, 19)

    y_full, s_full = layer(x, write_weight=write_weight)

    s_chunk = layer.init_state(2)
    chunk_outs = []
    for start in range(0, 19, 6):
        out, s_chunk = layer(x[:, start:start + 6], s_chunk, write_weight=write_weight[:, start:start + 6])
        chunk_outs.append(out)
    y_chunk = torch.cat(chunk_outs, dim=1)

    s_step = layer.init_state(2)
    step_outs = []
    for t in range(19):
        out_t, s_step = layer.step(x[:, t], s_step, write_weight=write_weight[:, t])
        step_outs.append(out_t)
    y_step = torch.stack(step_outs, dim=1)

    torch.testing.assert_close(y_full, y_chunk, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_full, y_step, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_full.memory, s_chunk.memory, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_full.memory, s_step.memory, atol=1e-5, rtol=1e-5)
    assert torch.equal(s_full.count, s_step.count)


def test_shrf_delta_layer_valid_mask_padding_and_non_contiguous():
    torch.manual_seed(21)
    cfg = SHRFDeltaConfig(d_model=24, sem_heads=2, assoc_slots=2, r_key=6, d_value=8, chunk_size=5, write_lag=1)
    layer = SHRFDeltaLayer(cfg).eval()
    seq = torch.randn(1, 7, 24)
    y_clean, s_clean = layer(seq)

    # Interleave padding tokens between valid tokens.
    pad = torch.randn(1, 3, 24) * 5.0
    x_mixed = torch.cat([seq[:, :2], pad[:, :1], seq[:, 2:5], pad[:, 1:3], seq[:, 5:]], dim=1)
    mask = torch.tensor([[True, True, False, True, True, True, False, False, True, True]])
    y_masked, s_masked = layer(x_mixed, valid_mask=mask)

    torch.testing.assert_close(y_masked[mask], y_clean[0], atol=1e-5, rtol=1e-5)
    assert torch.equal(y_masked[~mask], torch.zeros_like(y_masked[~mask]))
    torch.testing.assert_close(s_masked.memory, s_clean.memory, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_masked.previous_key, s_clean.previous_key, atol=1e-5, rtol=1e-5)
    assert torch.equal(s_masked.count, s_clean.count)


def test_shrf_delta_layer_transaction_rollback_and_owner_validation():
    torch.manual_seed(31)
    cfg = SHRFDeltaConfig(d_model=16, sem_heads=1, assoc_slots=2, r_key=4, d_value=4, chunk_size=4)
    layer = SHRFDeltaLayer(cfg).eval()
    other = SHRFDeltaLayer(cfg).eval()
    state = layer.init_state(1)
    _, state = layer(torch.randn(1, 3, 16), state)
    mem_before = state.memory.clone()
    key_before = state.previous_key.clone()
    count_before = state.count.clone()
    aux_before = layer.last_aux.clone()

    with pytest.raises(ValueError):
        other(torch.randn(1, 2, 16), state)

    with torch.no_grad():
        saved_w = layer.W_o.weight.clone()
        layer.W_o.weight.fill_(float("nan"))
    try:
        with pytest.raises(ValueError, match="non-finite"):
            layer(torch.randn(1, 2, 16), state)
    finally:
        with torch.no_grad():
            layer.W_o.weight.copy_(saved_w)

    torch.testing.assert_close(state.memory, mem_before)
    torch.testing.assert_close(state.previous_key, key_before)
    assert torch.equal(state.count, count_before)
    assert torch.equal(layer.last_aux, aux_before)


def test_shrf_decoder_omega_episodic_cache_and_snapshot_roundtrip(tmp_path):
    torch.manual_seed(42)
    decoder = SHRFDecoder(
        vocab_size=64,
        width=32,
        layers=2,
        mlp_hidden=64,
        context=8,
        memory_mode="omega",
        episodic_capacity=8,
        episodic_revisions=3,
    ).eval()
    ids = torch.randint(0, 64, (2, 11))
    logits_full, _, _ = decoder(ids)
    logits_prefill, cache = decoder.prefill(ids)
    torch.testing.assert_close(logits_full[:, -1:], logits_prefill, atol=1e-4, rtol=1e-4)

    # Test EpisodicTier memorize & recall (revisions + top_k).
    k = torch.tensor([1.0, 0.0, 0.0, 0.0])
    v1 = torch.tensor([10.0, 20.0])
    v2 = torch.tensor([30.0, 40.0])
    decoder.memorize(k, v1, cache)
    decoder.memorize(k, v2, cache)
    recalled_latest = decoder.recall(k, cache)
    recalled_first = decoder.recall(k, cache, occurrence=1)
    assert recalled_latest is not None and recalled_first is not None
    torch.testing.assert_close(recalled_latest.value, v2)
    torch.testing.assert_close(recalled_first.value, v1)

    # Test cache fork / reorder preservation of episodic tier.
    forked = cache.fork().reorder([1, 0])
    assert forked.episodic is not None and forked.episodic is not cache.episodic
    torch.testing.assert_close(decoder.recall(k, forked).value, v2)

    # Test snapshot & restore roundtrip + corruption check.
    snap = tmp_path / "omega.pt"
    torch.save(decoder.snapshot_stream(cache), snap)
    loaded = torch.load(snap, map_location="cpu", weights_only=True)
    info = inspect_snapshot(loaded)
    assert info["format"] == "shrf-stream-1"
    assert info["checksum_verified"] is True

    restored_cache = decoder.restore_stream(loaded)
    assert restored_cache.episodic is not None
    torch.testing.assert_close(decoder.recall(k, restored_cache).value, v2)

    next_tok = torch.randint(0, 64, (2, 1))
    logits_orig, _, _ = decoder(next_tok, cache.fork())
    logits_rest, _, _ = decoder(next_tok, restored_cache)
    torch.testing.assert_close(logits_orig, logits_rest, atol=1e-5, rtol=1e-5)

    # Tamper payload -> SHA256 verification must reject.
    loaded["blocks"][0]["memory"][0, 0, 0, 0] += 1.0
    bad_snap = tmp_path / "bad.pt"
    torch.save(loaded, bad_snap)
    with pytest.raises(ValueError, match="checksum"):
        decoder.restore_stream(torch.load(bad_snap, map_location="cpu", weights_only=True))


def test_llama_shrf_block_and_causal_local_mixer_contracts():
    cfg = SHRFDeltaConfig(d_model=24, sem_heads=2, assoc_slots=2, r_key=4, d_value=6, chunk_size=8)
    block = LlamaSHRFBlock(24, cfg, mlp_hidden=48).eval()
    x = torch.randn(2, 5, 24)
    y, state = block(x)
    assert y.shape == x.shape
    assert block.mem.last_aux.ndim == 0

    mixer = CausalLocalMixer(24, lags=3, rank=8)
    with pytest.raises(ValueError, match="Invalid local mixer history state"):
        mixer(x, torch.zeros(2, 2, 8))
    with pytest.raises(ValueError, match="Invalid local mixer history state"):
        mixer(x, torch.zeros(2, 3, 8, dtype=torch.long))


def test_tiny_decoder_omega_prefill_and_batched_reasoning():
    torch.manual_seed(55)
    tokenizer = ReasoningTokenizer([])
    model = TinyDecoder("shrf_omega", width=16, layers=1, context=16, vocab_size=len(tokenizer.bytes)).eval()
    prompts = ["Compute 3+4.", "What is 5+2? Give a number."]
    batched = decode_batch(model, tokenizer, prompts, "cpu", 16, 4, show_work=True)
    serial = [decode_batch(model, tokenizer, [p], "cpu", 16, 4, show_work=True)[0] for p in prompts]
    assert batched == serial


def test_blocked_segmented_cumsum_large_n_and_gradients():
    torch.manual_seed(66)
    for length in (65, 130, 257):
        x = torch.randn(length, 3, requires_grad=True)
        group_sorted = torch.zeros(length, dtype=torch.long)
        group_sorted[length // 3:] = 1
        group_sorted[(2 * length) // 3:] = 2

        y = exclusive_segmented_cumsum(x, group_sorted)

        # Reference loop oracle
        ref = torch.zeros_like(x.detach())
        acc = torch.zeros(3)
        prev_grp = -1
        for i in range(length):
            grp = int(group_sorted[i])
            if grp != prev_grp:
                acc = torch.zeros(3)
                prev_grp = grp
            ref[i] = acc
            acc = acc + x.detach()[i]

        torch.testing.assert_close(y.detach(), ref, atol=1e-4, rtol=1e-4)
        weights = torch.linspace(0.5, 1.5, length)[:, None]
        (grad_x,) = torch.autograd.grad((y * weights).sum(), x)
        assert torch.isfinite(grad_x).all()
        # Check exact reverse exclusive segmented cumsum gradient.
        ref_grad = torch.zeros_like(ref)
        g_acc = torch.zeros(3)
        next_grp = -1
        for i in range(length - 1, -1, -1):
            grp = int(group_sorted[i])
            if grp != next_grp:
                g_acc = torch.zeros(3)
                next_grp = grp
            ref_grad[i] = g_acc
            g_acc = g_acc + weights[i]
        torch.testing.assert_close(grad_x, ref_grad, atol=1e-4, rtol=1e-4)


def test_export_weights_fp32_option(tmp_path):
    weights = {"big": torch.randn(128, 64), "small": torch.randn(4)}
    fp16_path = tmp_path / "fp16.pt"
    fp32_path = tmp_path / "fp32.pt"
    export_weights(fp16_path, weights, {}, [], 1)
    export_weights(fp32_path, weights, {}, [], 1, fp16=False)
    assert torch.load(fp16_path, weights_only=True)["model"]["big"].dtype == torch.float16
    assert torch.load(fp32_path, weights_only=True)["model"]["big"].dtype == torch.float32
