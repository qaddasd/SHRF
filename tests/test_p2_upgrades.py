import torch
import pytest

from shrf import fast_mode
from shrf.cache import RecurrentCache
from shrf.decoder import SHRFDecoder, chunked_cross_entropy
from shrf.delta import SHRFDeltaConfig, SHRFDeltaLayer


@pytest.mark.parametrize("short_conv_size", [1, 4])
def test_p2_delta_short_conv_norm_assoc_decay_parity_and_rollback(short_conv_size: int):
    torch.manual_seed(101 + short_conv_size)
    cfg = SHRFDeltaConfig(
        d_model=48,
        sem_heads=2,
        assoc_heads=2,
        assoc_slots=4,
        r_key=8,
        d_value=12,
        assoc_top_k=2,
        use_rope=True,
        surprise_gate=True,
        use_output_gate=True,
        use_short_conv=True,
        short_conv_size=short_conv_size,
        use_output_norm=True,
        assoc_decay=True,
        decay_bias_range=(-2.0, 4.0),
    )
    layer = SHRFDeltaLayer(cfg).eval()
    x = torch.randn(3, 11, 48)
    mask = torch.tensor(
        [
            [True] * 11,
            [False, False] + [True] * 9,
            [False] * 5 + [True] * 6,
        ],
        dtype=torch.bool,
    )

    with torch.no_grad():
        y_prefill, st_prefill = layer(x, valid_mask=mask)
        # Step-by-step chunked + single-token decode parity
        st = None
        ys = []
        for t in range(x.shape[1]):
            yt, st = layer(x[:, t : t + 1], st, valid_mask=mask[:, t : t + 1])
            ys.append(yt)
        y_step = torch.cat(ys, dim=1)

    torch.testing.assert_close(y_step, y_prefill, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st.memory, st_prefill.memory, atol=1e-5, rtol=1e-5)
    if st.conv_state is not None:
        torch.testing.assert_close(st.conv_state, st_prefill.conv_state, atol=1e-5, rtol=1e-5)

    # Check fast_mode parity
    with fast_mode(True), torch.inference_mode():
        yf, stf = layer(x, valid_mask=mask)
    torch.testing.assert_close(yf, y_prefill, atol=1e-5, rtol=1e-5)

    # Check StreamTransaction rollback leaves conv_state/memory untouched on validation error
    cache_st = layer.init_state(2)
    layer(x[:2, :4], cache_st)
    mem_snap = cache_st.memory.clone()
    conv_snap = None if cache_st.conv_state is None else cache_st.conv_state.clone()
    bad_w = torch.tensor([[0.5, 2.0], [0.5, 0.5]])
    with pytest.raises(ValueError):
        layer(x[:2, 4:6], cache_st, write_weight=bad_w)
    torch.testing.assert_close(cache_st.memory, mem_snap)
    if conv_snap is not None:
        torch.testing.assert_close(cache_st.conv_state, conv_snap)


def test_p2_omega_v2_decoder_cache_and_chunked_ce_weights():
    torch.manual_seed(77)
    dec = SHRFDecoder(width=48, layers=2, context=64, vocab_size=96, layer_types="omega_v2").eval()
    assert isinstance(dec.blocks[0].mem, SHRFDeltaLayer)
    assert dec.blocks[0].mem.cfg.use_short_conv is True
    assert dec.blocks[0].mem.cfg.use_output_norm is True
    assert dec.blocks[0].mem.cfg.assoc_decay is False
    assert dec.blocks[0].mem.cfg.decay_bias_range == (-2.0, 5.5)

    ids = torch.randint(0, 96, (2, 10))
    with torch.inference_mode():
        logits_full, cache = dec.prefill(ids[:, :7])
        fork = cache.fork()
        logits_step, cache2, _ = dec(ids[:, 7:], cache, return_last_logits=False)
        logits_ref, _, _ = dec(ids)
    torch.testing.assert_close(logits_step, logits_ref[:, 7:], atol=1e-4, rtol=1e-4)
    assert len(fork.states) == 2

    # Check weighted chunked_cross_entropy matches dense F.cross_entropy
    h = torch.randn(3, 12, 48, requires_grad=True)
    w = torch.randn(96, 48, requires_grad=True)
    t = torch.randint(0, 96, (3, 12))
    t[0, :3] = -100
    tw = torch.rand(3, 12) + 0.1
    loss_chunk = chunked_cross_entropy(h, w, t, ignore_index=-100, chunk_tokens=5, token_weights=tw, reduction="sum")
    ce_dense = torch.nn.functional.cross_entropy(torch.nn.functional.linear(h, w).float().flatten(0, 1), t.flatten(), ignore_index=-100, reduction="none")
    loss_dense = (ce_dense * tw.flatten()).sum()
    torch.testing.assert_close(loss_chunk, loss_dense, atol=1e-4, rtol=1e-4)


def test_p2_omega_v2_hf_save_and_reload_roundtrip(tmp_path):
    from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig

    torch.manual_seed(55)
    cfg = SHRFUniversalConfig(
        vocab_size=64,
        hidden_size=48,
        num_hidden_layers=2,
        intermediate_size=96,
        layer_types="omega_v2",
    )
    model = SHRFForCausalLM(cfg).eval()
    save_dir = tmp_path / "omega_v2_ckpt"
    model.save_pretrained(save_dir, use_safetensors=False)
    reloaded = SHRFForCausalLM.from_pretrained(save_dir).eval()

    ids = torch.randint(0, 64, (2, 8))
    with torch.inference_mode():
        y1 = model(ids).logits
        y2 = reloaded(ids).logits
    torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-5)
