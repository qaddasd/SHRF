"""Wave 3 Native Rust Ecosystem tests: Omega-v3/Hybrid-v3, Q4_0, SipHash EpisodicStore, BPE tokenizer, CLI/serve/bench."""
import ctypes
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from shrf import SHRFDeltaConfig, SHRFDeltaLayer, SHRFForCausalLM, SHRFUniversalConfig
from shrf.decoder import omega_v3_defaults
from shrf.episodic import EpisodicTier
from shrf.rust_backend import (
    RustBpeTokenizer,
    RustDecoderEngine,
    RustEpisodicTier,
    RustOmegaEngine,
    _default_library_path,
    _omega_c_cfg_v2,
)
from shrf.tokenizer import UniversalTokenizer, _bytes_to_unicode


def _release_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "rust" / "shrf-core" / "target" / "release"


def _workspace_dll() -> Path:
    name = {"win32": "shrf_core.dll", "darwin": "libshrf_core.dylib"}.get(sys.platform, "libshrf_core.so")
    cand = _release_dir() / name
    if not cand.is_file():
        cand = _default_library_path()
    if not cand.is_file():
        pytest.skip("Rust shrf_core cdylib not built")
    return cand


def _workspace_bin(base: str) -> Path:
    name = f"{base}.exe" if sys.platform == "win32" else base
    cand = _release_dir() / name
    if not cand.is_file():
        pytest.skip(f"Rust binary {base} not built")
    return cand


def _write_sample_bpe_tokenizer(path: Path) -> Path:
    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    g = b2u[ord(" ")]
    extra = [
        "he", "hel", "hell", "hello",
        f"{g}w", f"{g}wo", f"{g}wor", f"{g}worl", f"{g}world",
        f"{g}SH", f"{g}SHR", f"{g}SHRF",
    ]
    for tok in extra:
        vocab[tok] = len(vocab)
    merges = [
        "h e", "he l", "hel l", "hell o",
        f"{g} w", f"{g}w o", f"{g}wo r", f"{g}wor l", f"{g}worl d",
        f"{g} S", f"{g}S H", f"{g}SH R", f"{g}SHR F",
    ]
    data = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": [
            {"id": len(vocab), "content": "<|bos|>", "special": True},
            {"id": len(vocab) + 1, "content": "<|eos|>", "special": True},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel"},
    }
    tok_file = path / "tokenizer.json"
    tok_file.write_text(json.dumps(data), encoding="utf-8")
    return tok_file


def _mix32(x: int) -> int:
    x &= 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x045D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x045D9F3B) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def _fwht_norm_ref(v: np.ndarray) -> np.ndarray:
    out = v.astype(np.float32, copy=True)
    p = out.shape[0]
    stride = 1
    while stride < p:
        step = stride * 2
        for base in range(0, p, step):
            a = out[base : base + stride].copy()
            b = out[base + stride : base + step].copy()
            out[base : base + stride] = a + b
            out[base + stride : base + step] = a - b
        stride = step
    out *= np.float32(1.0 / np.sqrt(np.float32(p)))
    return out


def _sorf_routes_ref(base_routes: torch.Tensor, salt: int, dual_hash: bool) -> torch.Tensor:
    """Reference 3-round overlapping-WHT SORF matching #54 spec."""
    routes = F.normalize(base_routes.detach().cpu().float(), dim=-1, eps=1e-6).numpy().copy()
    if routes.ndim == 2:
        routes = routes[None, :, :]
    ah, j, r = routes.shape
    p = 1 << (r.bit_length() - 1)
    j0 = j // 2
    salt_u64 = salt & 0xFFFFFFFFFFFFFFFF
    lo = salt_u64 & 0xFFFFFFFF
    hi = (salt_u64 >> 32) & 0xFFFFFFFF
    for a in range(ah):
        for slot in range(j):
            t = 1 if (dual_hash and slot >= j0) else 0
            v = routes[a, slot]
            for m in range(3):
                for i in range(r):
                    idx = (((a * 2 + t) * 3 + m) * r + i) & 0xFFFFFFFF
                    tag = (idx * 0x09E3779B + 0x7F4A7C15) & 0xFFFFFFFF
                    h = _mix32(_mix32(lo ^ tag) ^ hi)
                    v[i] *= 1.0 if (h & 1) == 0 else -1.0
                if p > 1:
                    if p == r:
                        v[:] = _fwht_norm_ref(v)
                    else:
                        v[:p] = _fwht_norm_ref(v[:p])
                        v[r - p :] = _fwht_norm_ref(v[r - p :])
    return torch.from_numpy(routes)


# ---------- 1. Omega-v3 & Hybrid-v3 Parity ----------


@pytest.mark.parametrize("d_model", [64, 128])
def test_p3_omega_v3_layer_parity_rust_vs_pytorch(d_model):
    dll = _workspace_dll()
    torch.manual_seed(701 + d_model)
    cfg = SHRFDeltaConfig(d_model=d_model, **omega_v3_defaults(d_model))
    layer = SHRFDeltaLayer(cfg).eval()
    # Non-zero surprise & output gate weights so prior_surprise & beta_scale=2.0 actively contribute!
    with torch.no_grad():
        if layer.a_surprise is not None:
            layer.a_surprise.weight.normal_(std=0.2)
        if layer.o_gate is not None:
            layer.o_gate.weight.normal_(std=0.1)
        layer.s_beta.weight.normal_(std=0.2)
        layer.a_beta.weight.normal_(std=0.2)

    x = torch.randn(2, 11, d_model, dtype=torch.float32)
    with torch.inference_mode():
        py_out, py_state = layer(x)

    with RustOmegaEngine(layer, batch=2, library_path=dll) as ro:
        ru_prefill = ro.prefill(x)
        torch.testing.assert_close(ru_prefill, py_out, atol=1e-4, rtol=1e-4)

        ru_state = ro.export_state()
        torch.testing.assert_close(ru_state["memory"], py_state.memory, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(ru_state["previous_key"], py_state.previous_key, atol=1e-4, rtol=1e-4)
        if py_state.conv_state is not None:
            torch.testing.assert_close(ru_state["conv_state"], py_state.conv_state, atol=1e-4, rtol=1e-4)

        ro.reset()
        steps = [ro.step(x[:, t]) for t in range(x.shape[1])]
        ru_stepped = torch.stack(steps, dim=1)
        torch.testing.assert_close(ru_stepped, ru_prefill, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("preset", ["omega_v3", "hybrid_v3"])
def test_p3_full_decoder_v3_parity_rust_vs_pytorch(preset):
    dll = _workspace_dll()
    torch.manual_seed(808 if preset == "omega_v3" else 809)
    cfg = SHRFUniversalConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=preset,
        delta_config=omega_v3_defaults(64),
    )
    model = SHRFForCausalLM(cfg).eval()
    with torch.no_grad():
        for blk in model.model.blocks:
            if isinstance(blk.mem, SHRFDeltaLayer) and blk.mem.a_surprise is not None:
                blk.mem.a_surprise.weight.normal_(std=0.15)

    prompt = [3, 17, 41, 9, 28, 52, 7, 14, 60]
    with torch.inference_mode():
        py_logits = model(torch.tensor([prompt], dtype=torch.long)).logits[0, -1]
        py_gen = model.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=6,
            temperature=0.0,
            fast=True,
        )[0, len(prompt) :].tolist()

    with RustDecoderEngine(model, quant="f32", library_path=dll) as eng:
        ru_logits = eng.prefill(prompt)
        torch.testing.assert_close(ru_logits, py_logits, atol=1e-4, rtol=1e-4)

        eng.reset()
        ru_gen = eng.generate(prompt, max_new_tokens=6, temperature=0.0)
        assert ru_gen == py_gen


def test_p3_omega_v3_sorf_randomized_and_dual_hash_parity():
    """Verify Rust SORF 3-round WHT matches exact #54 spec (and PyTorch directly when merged)."""
    dll = _workspace_dll()
    torch.manual_seed(909)
    # Test both non-power-of-2 r_key=12 and power-of-2 r_key=16
    for r_key in (12, 16):
        has_rand_flag = hasattr(SHRFDeltaConfig, "randomized_routing")
        extra_kwargs = (
            {"randomized_routing": True, "dual_hash_routing": True}
            if has_rand_flag
            else {}
        )
        cfg = SHRFDeltaConfig(
            d_model=32,
            sem_heads=2,
            assoc_heads=2,
            assoc_slots=6,
            assoc_top_k=2,
            r_key=r_key,
            d_value=8,
            write_lag=0,
            beta_scale=2.0,
            prior_surprise=True,
            use_rope=True,
            surprise_gate=True,
            use_short_conv=True,
            use_output_norm=True,
            use_output_gate=True,
            **extra_kwargs,
        )
        layer = SHRFDeltaLayer(cfg).eval()
        x = torch.randn(2, 6, 32, dtype=torch.float32)
        salts = torch.tensor([0x123456789ABCDEF, -0x0102030405060708], dtype=torch.int64)

        if has_rand_flag:
            st = layer.init_state(2, route_salt=salts)
            with torch.inference_mode():
                py_out, _ = layer(x, st)
            with RustOmegaEngine(layer, batch=2, route_salts=salts, library_path=dll) as ro:
                ru_out = ro.prefill(x)
                torch.testing.assert_close(ru_out, py_out, atol=1e-4, rtol=1e-4)
                got_salts = ro.get_route_salts()
                assert torch.equal(got_salts, salts)
        else:
            # Before rand-dict-arch merges, directly verify Rust SORF against the #54 reference formula!
            ref_routes_b0 = _sorf_routes_ref(layer.a_route, int(salts[0].item()), dual_hash=False)
            layer_ref = SHRFDeltaLayer(cfg).eval()
            layer_ref.load_state_dict(layer.state_dict())
            with torch.no_grad():
                layer_ref.a_route.copy_(ref_routes_b0)
            with torch.inference_mode():
                py_ref_out, _ = layer_ref(x[:1])

            # Invoke Rust shrf_omega_new_v2 with randomized_routing=1, dual_hash_routing=0, route_salt=salts[0]
            lib = ctypes.CDLL(str(dll.resolve()))
            from shrf.rust_backend import _F32_PTR, _OmegaConfigV2, _pack_omega_weights

            lib.shrf_omega_new_v2.argtypes = [_OmegaConfigV2, ctypes.c_size_t]
            lib.shrf_omega_new_v2.restype = ctypes.c_void_p
            lib.shrf_omega_set_weights.argtypes = [ctypes.c_void_p, _F32_PTR, ctypes.c_size_t]
            lib.shrf_omega_set_weights.restype = ctypes.c_bool
            lib.shrf_omega_prefill.argtypes = [
                ctypes.c_void_p, _F32_PTR, _F32_PTR, ctypes.c_size_t, _F32_PTR, ctypes.c_void_p,
            ]
            lib.shrf_omega_prefill.restype = ctypes.c_size_t
            lib.shrf_omega_free.argtypes = [ctypes.c_void_p]
            lib.shrf_omega_free.restype = None

            c_cfg = _omega_c_cfg_v2(layer, route_salt=int(salts[0].item()))
            c_cfg.randomized_routing = 1
            c_cfg.dual_hash_routing = 0
            h = lib.shrf_omega_new_v2(c_cfg, 1)
            assert h
            try:
                w = _pack_omega_weights(layer)
                assert lib.shrf_omega_set_weights(h, w.ctypes.data_as(_F32_PTR), w.size)
                src = np.ascontiguousarray(x[:1].numpy(), dtype=np.float32)
                dst_t = torch.empty_like(x[:1])
                dst = dst_t.numpy()
                assert lib.shrf_omega_prefill(
                    h, src.ctypes.data_as(_F32_PTR), dst.ctypes.data_as(_F32_PTR), 6, None, None,
                ) == 6
                torch.testing.assert_close(dst_t, py_ref_out, atol=1e-4, rtol=1e-4)
            finally:
                lib.shrf_omega_free(h)


def test_p3_omega_v3_semantic_only_assoc_heads_zero_c_abi():
    """Verify Rust OmegaConfigV2 supports semantic-only layers (assoc_heads == 0) with prefill==step parity."""
    dll = _workspace_dll()
    lib = ctypes.CDLL(str(dll.resolve()))
    from shrf.rust_backend import _F32_PTR, _OmegaConfig, _OmegaConfigV2

    lib.shrf_omega_new_v2.argtypes = [_OmegaConfigV2, ctypes.c_size_t]
    lib.shrf_omega_new_v2.restype = ctypes.c_void_p
    lib.shrf_omega_set_weights.argtypes = [ctypes.c_void_p, _F32_PTR, ctypes.c_size_t]
    lib.shrf_omega_set_weights.restype = ctypes.c_bool
    lib.shrf_omega_prefill.argtypes = [
        ctypes.c_void_p, _F32_PTR, _F32_PTR, ctypes.c_size_t, _F32_PTR, ctypes.c_void_p,
    ]
    lib.shrf_omega_prefill.restype = ctypes.c_size_t
    lib.shrf_omega_step.argtypes = [ctypes.c_void_p, _F32_PTR, _F32_PTR, _F32_PTR, ctypes.c_void_p]
    lib.shrf_omega_step.restype = ctypes.c_bool
    lib.shrf_omega_reset.argtypes = [ctypes.c_void_p]
    lib.shrf_omega_reset.restype = None
    lib.shrf_omega_free.argtypes = [ctypes.c_void_p]
    lib.shrf_omega_free.restype = None

    d, hs, r, q, conv_k = 32, 4, 8, 8, 4
    c_cfg = _OmegaConfigV2(
        base=_OmegaConfig(
            d_model=d,
            sem_heads=hs,
            assoc_heads=0,
            assoc_slots=0,
            assoc_top_k=0,
            r_key=r,
            d_value=q,
            write_lag=0,
            use_rope=1,
            surprise_gate=0,
            use_output_gate=1,
            route_tau=0.1,
            gate_power=1.0,
            rope_theta=10000.0,
            use_short_conv=1,
            short_conv_size=conv_k,
            use_output_norm=1,
            assoc_decay=0,
        ),
        beta_scale=2.0,
        prior_surprise=0,
        randomized_routing=0,
        dual_hash_routing=0,
        route_salt=0,
    )
    h = lib.shrf_omega_new_v2(c_cfg, 2)
    assert h
    try:
        y_cat = hs * q
        conv_dim = 2 * hs * r
        wlen = (
            3 * hs * r * d  # sq, sk, sa_w
            + hs * q * d  # sv
            + hs * r  # sa_b
            + hs * d + hs  # sb_w, sb_b
            + y_cat * d + y_cat  # ogate_w, ogate_b
            + conv_dim * conv_k + conv_dim  # conv_w, conv_b
            + y_cat  # onorm
            + d * y_cat  # wo
        )
        rng = np.random.default_rng(31415)
        weights = (rng.standard_normal(wlen) * 0.1).astype(np.float32)
        assert lib.shrf_omega_set_weights(h, weights.ctypes.data_as(_F32_PTR), wlen)
        x = rng.standard_normal((2, 7, d)).astype(np.float32)
        out_prefill = np.empty_like(x)
        assert lib.shrf_omega_prefill(
            h, x.ctypes.data_as(_F32_PTR), out_prefill.ctypes.data_as(_F32_PTR), 7, None, None,
        ) == 7
        assert np.isfinite(out_prefill).all() and float(np.abs(out_prefill).max()) > 1e-4

        lib.shrf_omega_reset(h)
        out_step = np.empty_like(x)
        for t in range(7):
            xt = np.ascontiguousarray(x[:, t, :], dtype=np.float32)
            yt = np.empty((2, 32), dtype=np.float32)
            assert lib.shrf_omega_step(h, xt.ctypes.data_as(_F32_PTR), yt.ctypes.data_as(_F32_PTR), None, None)
            out_step[:, t, :] = yt
        np.testing.assert_allclose(out_step, out_prefill, atol=1e-5, rtol=1e-5)
    finally:
        lib.shrf_omega_free(h)


# ---------- 2. Q4_0 Quantization & Tiled GEMM ----------


def test_p3_q4_quantization_accuracy_memory_and_tiled_prefill():
    dll = _workspace_dll()
    torch.manual_seed(1010)
    # Include non-multiple-of-32 intermediate size (205) + hybrid_v3 blocks
    cfg = SHRFUniversalConfig(
        vocab_size=128,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=205,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="hybrid_v3",
        delta_config=omega_v3_defaults(128),
    )
    model = SHRFForCausalLM(cfg).eval()
    prompt = [(i * 11 + 3) % 128 for i in range(40)]  # > CHUNK (32)

    with (
        RustDecoderEngine(model, quant="f32", library_path=dll) as e_f32,
        RustDecoderEngine(model, quant="q8", library_path=dll) as e_q8,
        RustDecoderEngine(model, quant="q4", library_path=dll) as e_q4,
    ):
        assert e_q4.weight_bytes < e_q8.weight_bytes < e_f32.weight_bytes

        l_f32 = e_f32.prefill(prompt)
        l_q8 = e_q8.prefill(prompt)
        l_q4 = e_q4.prefill(prompt)

        cos_q8 = F.cosine_similarity(l_f32.unsqueeze(0), l_q8.unsqueeze(0)).item()
        cos_q4 = F.cosine_similarity(l_f32.unsqueeze(0), l_q4.unsqueeze(0)).item()
        assert cos_q8 > 0.998, f"Q8 cosine too low: {cos_q8:.6f}"
        assert cos_q4 > 0.985, f"Q4 cosine too low: {cos_q4:.6f}"

        # Tiled batched prefill must match step-by-step decode in Q4_0!
        e_q4.reset()
        for tok in prompt:
            l_q4_step = e_q4.step(tok)
        torch.testing.assert_close(l_q4, l_q4_step, atol=5e-5, rtol=5e-5)

    with pytest.raises(ValueError, match="Unsupported quant"):
        RustDecoderEngine(model, quant="int2", library_path=dll)


# ---------- 3. Keyed SipHash-1-3 EpisodicStore & EpisodicTier(backend="rust") ----------


def test_p3_rust_episodic_tier_exact_revisions_snapshot_and_simd_parity():
    _workspace_dll()
    py_tier = EpisodicTier(capacity=5, revisions_per_key=2, backend="python")
    ru_tier = EpisodicTier(capacity=5, revisions_per_key=2, backend="rust", seed=(123, 456))
    assert py_tier.backend == "python"
    assert ru_tier.backend == "rust"

    # Exact identity across signed zero, NaN, bfloat16, int64, complex64
    special_keys = [
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([-0.0], dtype=torch.float32),
        torch.tensor([float("nan")], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.bfloat16),
        torch.tensor([1 + 2j], dtype=torch.complex64),
    ]
    for i, k in enumerate(special_keys):
        v = torch.tensor([i, i + 10], dtype=torch.int64)
        py_res = py_tier.write(k, v, timestamps=100 + i)
        ru_res = ru_tier.write(k, v, timestamps=100 + i)
        assert py_res.written[0].sequence == ru_res.written[0].sequence
        assert py_res.written[0].occurrence == ru_res.written[0].occurrence
    assert len(ru_tier) == len(py_tier) == 5

    for k in special_keys:
        py_ep = py_tier.query(k)
        ru_ep = ru_tier.query(k)
        assert py_ep is not None and ru_ep is not None
        torch.testing.assert_close(ru_ep.value, py_ep.value, atol=0, rtol=0)
        assert (ru_ep.timestamp, ru_ep.version, ru_ep.occurrence, ru_ep.sequence) == (
            py_ep.timestamp, py_ep.version, py_ep.occurrence, py_ep.sequence,
        )

    # Prune + FIFO eviction parity
    for step in range(3):
        v = torch.tensor([99 + step, 0], dtype=torch.int64)
        r_py = py_tier.write(special_keys[0], v, timestamps=200 + step)
        r_ru = ru_tier.write(special_keys[0], v, timestamps=200 + step)
        assert len(r_py.pruned) == len(r_ru.pruned)

    # Trigger FIFO eviction of special_keys[0]
    ev_key = torch.tensor([7.0], dtype=torch.float32)
    r_py = py_tier.write(ev_key, torch.tensor([777, 888], dtype=torch.int64))
    r_ru = ru_tier.write(ev_key, torch.tensor([777, 888], dtype=torch.int64))
    assert len(r_py.evicted) == len(r_ru.evicted) == 1
    assert len(r_py.evicted[0].revisions) == len(r_ru.evicted[0].revisions) == 2
    assert ru_tier.query(special_keys[0]) is None

    # Cross-backend weights-only snapshot/restore roundtrip (Python <-> Rust)
    snap_ru = ru_tier.snapshot()
    buf = BytesIO()
    torch.save(snap_ru, buf)
    buf.seek(0)
    loaded_snap = torch.load(buf, weights_only=True)
    py_from_ru = EpisodicTier.restore(loaded_snap, backend="python")
    ru_from_py = EpisodicTier.restore(py_from_ru.snapshot(), backend="rust")
    assert len(ru_from_py) == len(py_from_ru) == len(ru_tier)
    assert ru_from_py.revision_count == py_from_ru.revision_count == ru_tier.revision_count
    assert [e.sequence for e in ru_from_py.time_range()] == [e.sequence for e in py_from_ru.time_range()]

    # Selective erase + clear parity
    assert len(ru_tier.erase(special_keys[1])) == len(py_tier.erase(special_keys[1])) == 1
    assert ru_tier.clear() == py_tier.clear()
    assert len(ru_tier) == 0


def test_p3_rust_episodic_simd_approx_and_adversarial_collision_stress():
    _workspace_dll()
    torch.manual_seed(1111)
    n, dim = 256, 64
    keys = torch.randn(n, dim, dtype=torch.float32)
    vals = torch.randn(n, 16, dtype=torch.float32)

    py_tier = EpisodicTier(capacity=n, backend="python")
    ru_tier = EpisodicTier(capacity=n, backend="auto")
    assert ru_tier.backend == "rust"

    py_tier.write(keys, vals)
    ru_tier.write(keys, vals)

    query = torch.randn(dim, dtype=torch.float32)
    for cosine in (True, False):
        py_hits = py_tier.nearest(query, top_k=5, cosine=cosine)
        ru_hits = ru_tier.nearest(query, top_k=5, cosine=cosine)
        assert len(py_hits) == len(ru_hits) == 5
        for ph, rh in zip(py_hits, ru_hits, strict=True):
            assert rh.episode.sequence == ph.episode.sequence
            assert abs(rh.distance - ph.distance) < 1e-4

    # Adversarial collision stress (arXiv:2612.15100):
    # Craft 512 keys colliding into bucket 0 of a 1024-slot FNV-1a table; verify keyed SipHash stays O(1)!
    cap = 512
    mask = 1023

    def fnv1a_int64_key(val_u64: int) -> int:
        h = 0xCBF29CE484222325
        prime = 0x0100000001B3
        # Encoding matches Rust HashMode::DeterministicFnv1a: dtype=4, ndim=1, dim0=1, nbytes=8, raw_le_bytes
        payload = bytes([4]) + (1).to_bytes(8, "little") + (1).to_bytes(8, "little") + (8).to_bytes(8, "little") + val_u64.to_bytes(8, "little")
        for b in payload:
            h ^= b
            h = (h * prime) & 0xFFFFFFFFFFFFFFFF
        return h

    adv_vals = []
    nonce = 0
    while len(adv_vals) < cap:
        if (fnv1a_int64_key(nonce) & mask) == 0:
            adv_vals.append(nonce)
        nonce += 1

    with RustEpisodicTier(capacity=cap) as store:
        for idx, v in enumerate(adv_vals):
            k = torch.tensor([v], dtype=torch.int64)
            store.write(k, torch.tensor([idx], dtype=torch.int64))
        for idx, v in enumerate(adv_vals):
            ep = store.query(torch.tensor([v], dtype=torch.int64))
            assert ep is not None and ep.value.item() == idx
        stats = store.probe_stats()
        assert stats["mean_probe_len"] < 3.0, f"Keyed SipHash mean probe too high: {stats}"
        assert stats["max_probe_len"] < 24, f"Keyed SipHash max probe too high: {stats}"

    # Extreme-scale float64 nearest parity (1e-300 / 1e300 underflow/overflow safety)
    for scale in (1e-300, 1e300):
        py_ex = EpisodicTier(capacity=4, backend="python")
        ru_ex = EpisodicTier(capacity=4, backend="rust")
        k1 = torch.tensor([1.0, 0.0], dtype=torch.float64) * scale
        k2 = torch.tensor([0.0, 1.0], dtype=torch.float64) * scale
        py_ex.write(k1, torch.tensor([1.0]))
        py_ex.write(k2, torch.tensor([2.0]))
        ru_ex.write(k1, torch.tensor([1.0]))
        ru_ex.write(k2, torch.tensor([2.0]))
        q = torch.tensor([0.9, 0.1], dtype=torch.float64) * scale
        for cosine in (True, False):
            ph = py_ex.nearest(q, top_k=2, cosine=cosine)
            rh = ru_ex.nearest(q, top_k=2, cosine=cosine)
            assert len(ph) == len(rh) == 2
            assert rh[0].episode.value.item() == ph[0].episode.value.item() == 1.0
            assert np.isclose(rh[0].distance, ph[0].distance, rtol=1e-6, atol=1e-12)


# ---------- 4. Native BpeTokenizer Parity ----------


def test_p3_rust_bpe_tokenizer_parity_vs_universal_tokenizer(tmp_path):
    dll = _workspace_dll()

    # 1. Byte-fallback parity
    py_byte = UniversalTokenizer()
    with RustBpeTokenizer(None, library_path=dll) as ru_byte:
        assert ru_byte.vocab_size == py_byte.vocab_size
        for text in ("Hello SHRF!", "Привет мир 🚀", "12345 + 67890 = ?"):
            assert ru_byte.encode(text, add_bos=True, add_eos=True) == py_byte.encode(text, add_bos=True, add_eos=True)
            ids = ru_byte.encode(text, add_bos=True, add_eos=True)
            assert ru_byte.decode(ids, skip_special_tokens=True) == py_byte.decode(ids, skip_special_tokens=True)
            assert ru_byte.decode(ids, skip_special_tokens=False) == py_byte.decode(ids, skip_special_tokens=False)

    # 2. ByteLevel BPE tokenizer.json parity
    tok_path = _write_sample_bpe_tokenizer(tmp_path)
    py_bpe = UniversalTokenizer.from_pretrained(tmp_path)
    with RustBpeTokenizer(tok_path, library_path=dll) as ru_bpe:
        assert ru_bpe.vocab_size == py_bpe.vocab_size
        samples = [
            "hello world",
            "<|bos|>hello world SHRF!<|eos|>",
            "hello world, don't stop 12345!",
            "UTF-8 Привет 😀 hello SHRF",
        ]
        for s in samples:
            py_ids = py_bpe.encode(s)
            ru_ids = ru_bpe.encode(s)
            assert ru_ids == py_ids, f"encode mismatch for {s!r}: rust={ru_ids} vs py={py_ids}"
            assert ru_bpe.decode(ru_ids, skip_special_tokens=True) == py_bpe.decode(py_ids, skip_special_tokens=True)
            assert ru_bpe.decode(ru_ids, skip_special_tokens=False) == py_bpe.decode(py_ids, skip_special_tokens=False)


# ---------- 5. Native Binaries: shrf-cli, shrf-serve, shrf-bench ----------


def test_p3_native_cli_serve_and_bench_end_to_end(tmp_path):
    cli = _workspace_bin("shrf-cli")
    serve = _workspace_bin("shrf-serve")
    bench = _workspace_bin("shrf-bench")

    # 1. shrf-cli --self-test
    p_cli = subprocess.run([str(cli), "--self-test"], capture_output=True, text=True, check=False)
    assert p_cli.returncode == 0, f"shrf-cli --self-test failed:\n{p_cli.stderr}\n{p_cli.stdout}"
    assert "SELF-TEST PASSED" in p_cli.stdout

    # 2. shrf-cli with --model-dir, --tokenizer, --prompt, --quant q4 (zero Python inference!)
    torch.manual_seed(1212)
    tok_path = _write_sample_bpe_tokenizer(tmp_path)
    with RustBpeTokenizer(tok_path, library_path=_workspace_dll()) as rt:
        v_sz = rt.vocab_size
    cfg = SHRFUniversalConfig(
        vocab_size=v_sz,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types="hybrid_v3",
        delta_config=omega_v3_defaults(64),
    )
    model = SHRFForCausalLM(cfg).eval()
    ckpt_dir = tmp_path / "hybrid_v3_ckpt"
    model.save_pretrained(ckpt_dir, use_safetensors=True)
    p_gen = subprocess.run(
        [
            str(cli),
            "--model-dir", str(ckpt_dir),
            "--tokenizer", str(tok_path),
            "--prompt", "hello world",
            "--max-new", "6",
            "--quant", "q4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_gen.returncode == 0, f"shrf-cli prompt gen failed:\n{p_gen.stderr}\n{p_gen.stdout}"
    assert "quant=q4_0" in p_gen.stderr

    # 3. shrf-serve --self-test (real HTTP/1.1 + SSE streaming over TCP!)
    p_srv = subprocess.run([str(serve), "--self-test"], capture_output=True, text=True, check=False)
    assert p_srv.returncode == 0, f"shrf-serve --self-test failed:\n{p_srv.stderr}\n{p_srv.stdout}"
    assert "SHRF-SERVE SELF-TEST PASSED" in p_srv.stdout

    # 4. shrf-bench --json
    p_bench = subprocess.run(
        [str(bench), "--layers", "2", "--d-model", "64", "--vocab", "256", "--steps", "8", "--prefill", "16", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bench.returncode == 0, f"shrf-bench failed:\n{p_bench.stderr}\n{p_bench.stdout}"
    payload = json.loads(p_bench.stdout)
    assert len(payload["models"]) == 9
    assert payload["episodic_collision"]["speedup"] > 2.0
    assert len(payload["episodic_simd_recall"]) == 3
