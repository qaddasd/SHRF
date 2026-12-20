"""Regression tests for P0 correctness, masking, GQA/SWA memory, AMP parity, and Rust FFI."""
from __future__ import annotations

import ctypes
import json
import subprocess
import warnings

import pytest
import torch

from shrf import (
    AttentionConfig,
    AttentionLayer,
    LocalConfig,
    LocalLayer,
    RecurrentCache,
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    UniversalTokenizer,
    fast_mode,
    transplant_hf_weights,
)
from shrf.delta import delta_scan
from shrf.distill import distill_stage1_operator_alignment
from shrf.export import GGML_TYPE_F32, _tensor_payload_gguf
from shrf.hf import save_safetensors_file
from shrf.integration import RMSNorm
from shrf.rust_backend import RustDecoderEngine, RustOmega, _default_library_path
from shrf.tokenizer import _ByteLevelBPEBackend


def test_p0_local_layer_ungated_bias_respects_valid_mask():
    torch.manual_seed(11)
    layer = LocalLayer(LocalConfig(d_model=16, lags=3, rank=6, gated=False, bias=True)).eval()
    with torch.no_grad():
        layer.expand.bias.fill_(3.25)
    x = torch.randn(2, 6, 16)
    mask = torch.tensor([
        [True, True, False, False, False, False],
        [True, False, True, True, False, False],
    ])
    y, _ = layer(x, valid_mask=mask)
    assert torch.equal(y[~mask], torch.zeros_like(y[~mask]))


def test_p0_gqa_and_swa_chunked_streaming_and_long_window_parity():
    torch.manual_seed(22)
    for win in (None, 1, 7):
        cfg = AttentionConfig(
            d_model=24, num_heads=6, num_kv_heads=2, window_size=win,
            partial_rotary_factor=0.5, qk_norm=True, head_gate=True,
        )
        layer = AttentionLayer(cfg).eval()
        # T > max(win, 256) exercises chunked SWA path when win is not None.
        seq_len = 300 if win is not None else 36
        x = torch.randn(1, seq_len, 24)
        y_full, s_full = layer(x)

        s_step = layer.init_state(1)
        outs = []
        for start in range(0, seq_len, 60):
            o, s_step = layer(x[:, start : start + 60], s_step)
            outs.append(o)
        y_chunk = torch.cat(outs, dim=1)
        torch.testing.assert_close(y_full, y_chunk, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_full.k_cache, s_step.k_cache, atol=1e-5, rtol=1e-5)


def test_p0_episodic_bridge_forward_prefill_parity():
    torch.manual_seed(33)
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=32, context=16,
        memory_mode="omega", episodic_retrieval=True, episodic_capacity=256,
        episodic_write_threshold=0.25,
    ).eval()
    with torch.no_grad():
        dec.episodic_bridge.ep_out.weight.normal_(std=0.3)
        dec.episodic_bridge.ep_rgate.bias.fill_(1.5)
    ids = torch.randint(0, 32, (2, 160))
    with torch.no_grad():
        l_full, _, _ = dec(ids)
        l_pre, _ = dec.prefill(ids, chunk_size=32)
    torch.testing.assert_close(l_full[:, -1:], l_pre, atol=1e-5, rtol=1e-5)


def test_p0_moe_and_ponder_ignore_padding_tokens():
    torch.manual_seed(44)
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=24, context=16,
        memory_mode="omega", num_experts=4, num_experts_per_tok=2,
        moe_aux_weight=0.1, ponder_steps=3, ponder_aux_weight=0.1,
    ).eval()
    with torch.no_grad():
        dec.ponder_halt.weight.normal_(std=1.5)
    ic = torch.randint(1, 32, (1, 4))
    ip = torch.cat([ic, torch.zeros(1, 8, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 8, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        l_clean, _, aux_clean = dec(ic)
        l_pad, _, aux_pad = dec(ip, valid_mask=mask)
    torch.testing.assert_close(l_pad[:, :4], l_clean, atol=1e-5, rtol=1e-5)
    assert torch.equal(l_pad[:, 4:], torch.zeros_like(l_pad[:, 4:]))
    torch.testing.assert_close(aux_pad, aux_clean, atol=1e-5, rtol=1e-5)


def test_p0_delta_scan_length_9_to_15_matches_step_oracle():
    torch.manual_seed(55)
    for length in (9, 13, 15):
        k = torch.nn.functional.normalize(torch.randn(1, 2, length, 8), dim=-1)
        q = torch.nn.functional.normalize(torch.randn(1, 2, length, 8), dim=-1)
        v = torch.randn(1, 2, length, 6)
        alpha = torch.full((1, 2, length, 8), 1e-4)
        beta = torch.rand(1, 2, length).clamp(0.1, 1.0)
        y_scan, s_scan = delta_scan(k, v, q, alpha, beta, chunk_size=12)

        cur = torch.zeros(1, 2, 8, 6)
        outs = []
        for t in range(length):
            cur = cur * alpha[:, :, t].unsqueeze(-1)
            pred = torch.matmul(k[:, :, t].unsqueeze(-2), cur).squeeze(-2)
            w = beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred)
            cur = cur + k[:, :, t].unsqueeze(-1) * w.unsqueeze(-2)
            outs.append(torch.matmul(q[:, :, t].unsqueeze(-2), cur).squeeze(-2))
        y_ref = torch.stack(outs, dim=2)
        torch.testing.assert_close(y_scan, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_scan, cur, atol=1e-5, rtol=1e-5)


def test_p0_transplant_hf_weights_supports_moe():
    torch.manual_seed(66)
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1, intermediate_size=24,
        layer_types=["gqa"], num_attention_heads=2, num_key_value_heads=2,
        num_experts=3, num_experts_per_tok=2, tie_word_embeddings=True,
    )
    model = SHRFForCausalLM(cfg)
    hf_sd = {
        "model.embed_tokens.weight": torch.randn(32, 16),
        "model.norm.weight": torch.randn(16),
        "model.layers.0.input_layernorm.weight": torch.randn(16),
        "model.layers.0.post_attention_layernorm.weight": torch.randn(16),
        "model.layers.0.mlp.gate.weight": torch.randn(3, 16),
    }
    for e in range(3):
        hf_sd[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.randn(24, 16)
        hf_sd[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = torch.randn(24, 16)
        hf_sd[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = torch.randn(16, 24)
    report = transplant_hf_weights(model, hf_sd)
    assert "blocks.0.mlp.router.weight" in report["copied_tensors"]
    assert "blocks.0.mlp.experts.2.w2.weight" in report["copied_tensors"]


def test_p0_bpe_split_merged_with_next(tmp_path):
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(json.dumps({
        "model": {
            "vocab": {"a": 0, "-b": 1, "-c": 2, "-": 3, "b": 4, "c": 5},
            "merges": [["-", "b"], ["-", "c"]],
        },
        "pre_tokenizer": {"type": "Split", "pattern": {"String": "-"}, "behavior": "MergedWithNext"},
    }), encoding="utf-8")
    tok = UniversalTokenizer.from_pretrained(tmp_path)
    assert tok._hf._apply_pretokenizer("a-b-c", tok._hf._pretok_cfg) == ["a", "-b", "-c"]
    assert tok.encode("a-b-c") == [0, 1, 2]
    assert tok.decode([0, 1, 2]) == "a-b-c"


def test_p0_rust_engine_null_pointers_return_false():
    lib_path = _default_library_path()
    if not lib_path.is_file():
        pytest.skip("Native library not built")
    lib = ctypes.CDLL(str(lib_path.resolve()))
    if not hasattr(lib, "shrf_engine_new"):
        pytest.skip("DecoderEngine ABI unavailable")

    class EngineMeta(ctypes.Structure):
        _fields_ = [
            ("vocab_size", ctypes.c_size_t),
            ("d_model", ctypes.c_size_t),
            ("tie_word_embeddings", ctypes.c_size_t),
            ("quantize_q8", ctypes.c_size_t),
            ("ponder_steps", ctypes.c_size_t),
            ("rms_norm_eps", ctypes.c_double),
            ("ponder_threshold", ctypes.c_double),
        ]

    lib.shrf_engine_new.argtypes = [EngineMeta]
    lib.shrf_engine_new.restype = ctypes.c_void_p
    lib.shrf_engine_free.argtypes = [ctypes.c_void_p]
    lib.shrf_engine_free.restype = None

    eng = lib.shrf_engine_new(EngineMeta(32, 16, 1, 0, 1, 1e-6, 0.99))
    assert eng
    try:
        lib.shrf_engine_set_embeddings.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.shrf_engine_set_embeddings.restype = ctypes.c_bool
        assert not lib.shrf_engine_set_embeddings(eng, None, None, None)
    finally:
        lib.shrf_engine_free(eng)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p0_cuda_fp16_amp_delta_and_gqa_finite():
    torch.manual_seed(77)
    cfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=128, num_hidden_layers=2, intermediate_size=256,
        layer_types=["omega", "gqa"], num_attention_heads=4, num_key_value_heads=2,
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 16, "d_value": 16, "use_output_gate": True},
    )
    model = SHRFForCausalLM(cfg).cuda()
    ids = torch.randint(0, 64, (2, 32), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(ids, labels=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    checked = 0
    nonzero = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing gradient for {name} under FP16 AMP"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name} under FP16 AMP"
        if float(p.grad.abs().max()) > 0.0:
            nonzero += 1
        checked += 1
    assert checked > 10
    assert nonzero >= checked - 2, f"Expected active grads under FP16 AMP, got {nonzero}/{checked}"
    assert float(model.model.embed.weight.grad.abs().max()) > 0.0


def test_p0_gqa_masked_prefill_fork_restore_and_decode_parity():
    torch.manual_seed(81)
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, intermediate_size=32,
        layer_types=["gqa", "gqa"], num_attention_heads=4, num_key_value_heads=2,
    )
    model = SHRFForCausalLM(cfg).eval()
    p0 = torch.randint(1, 32, (1, 3))
    p1 = torch.randint(1, 32, (1, 6))
    p2 = torch.randint(1, 32, (1, 4))
    next_toks = torch.randint(1, 32, (3, 1))

    ids_pad = torch.zeros((3, 6), dtype=torch.long)
    mask_pad = torch.zeros((3, 6), dtype=torch.bool)
    for row_idx, p in enumerate((p0, p1, p2)):
        ids_pad[row_idx, : p.shape[1]] = p[0]
        mask_pad[row_idx, : p.shape[1]] = True

    with torch.no_grad():
        _, cache = model.model.prefill(ids_pad, valid_mask=mask_pad)
        snap = cache.snapshot()
        fork = cache.cow_fork()
        step_dir, _, _ = model.model(next_toks, cache)
        step_fork, _, _ = model.model(next_toks, fork)
        cache.restore(snap)
        step_rest, _, _ = model.model(next_toks, cache)

        refs = []
        for row_idx, p in enumerate((p0, p1, p2)):
            seq = torch.cat((p, next_toks[row_idx : row_idx + 1]), dim=1)
            refs.append(model.model(seq)[0][:, -1:])
        expected = torch.cat(refs, dim=0)

    torch.testing.assert_close(step_dir, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step_fork, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step_rest, expected, atol=1e-5, rtol=1e-5)


def test_p0_swa_trace_causality_and_rolling_kv_buffer():
    torch.manual_seed(82)

    class _TraceWrap(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod

        def forward(self, z):
            return self.mod(z)[0]

    layer = AttentionLayer(
        AttentionConfig(d_model=16, num_heads=4, num_kv_heads=2, window_size=4, qk_norm=True)
    ).eval()
    x_long = torch.randn(1, 20, 16)
    with torch.no_grad():
        traced = torch.jit.trace(_TraceWrap(layer), torch.randn(1, 1, 16))
        y_ref, _ = layer(x_long)
        y_trace = traced(x_long)
    torch.testing.assert_close(y_trace, y_ref, atol=1e-5, rtol=1e-5)

    with torch.no_grad(), fast_mode(True):
        st = layer.init_state(1)
        outs = []
        for t in range(20):
            if t == 11:
                br = RecurrentCache([st]).cow_fork()
                yb, _ = layer(x_long[:, t : t + 1], br.states[0])
            yt, st = layer(x_long[:, t : t + 1], st)
            outs.append(yt)
            if t == 11:
                torch.testing.assert_close(yb, yt, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(torch.cat(outs, dim=1), y_ref, atol=1e-5, rtol=1e-5)


def test_p0_episodic_bridge_threshold_parity_and_wgate_grad():
    torch.manual_seed(83)
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=32, context=4,
        memory_mode="omega", episodic_retrieval=True, episodic_capacity=64,
        episodic_write_threshold=0.5,
    )
    with torch.no_grad():
        dec.episodic_bridge.ep_wgate.bias.fill_(-0.3)
        dec.episodic_bridge.ep_rgate.bias.fill_(1.0)
        dec.episodic_bridge.ep_out.weight.normal_(std=0.2)

    ids = torch.randint(0, 32, (2, 16))
    dec.eval()
    with torch.no_grad():
        l_full, _, _ = dec(ids)
        l_chunk, _ = dec.prefill(ids, chunk_size=4)
        cache = dec.new_cache(2)
        step_logits = []
        for t in range(16):
            lt, _, _ = dec(ids[:, t : t + 1], cache)
            step_logits.append(lt)
        l_step = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(l_full, l_step, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l_full[:, -1:], l_chunk, atol=1e-5, rtol=1e-5)

    dec.train()
    dec.zero_grad(set_to_none=True)
    out, _, _ = dec(ids)
    out.square().mean().backward()
    assert dec.episodic_bridge.ep_wgate.weight.grad is not None
    assert float(dec.episodic_bridge.ep_wgate.weight.grad.abs().max()) > 0.0


def test_p0_rmsnorm_bf16_and_zero_decay_delta_scan():
    norm = RMSNorm(16).float()
    x_bf = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    with fast_mode(False):
        y_safe = norm(x_bf)
    with fast_mode(True):
        y_fast = norm(x_bf)
    assert y_safe.dtype == torch.bfloat16
    assert y_fast.dtype == torch.bfloat16

    torch.manual_seed(84)
    k = torch.nn.functional.normalize(torch.randn(1, 2, 14, 8), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(1, 2, 14, 8), dim=-1)
    v = torch.randn(1, 2, 14, 6)
    beta = torch.rand(1, 2, 14)
    for aval in (0.0, 1e-6):
        a = torch.full((1, 2, 14, 8), aval, requires_grad=True)
        y, ns = delta_scan(k, v, q, a, beta, chunk_size=8)
        y_ref, ns_ref = delta_scan(k.double(), v.double(), q.double(), a.detach().double(), beta.double(), chunk_size=8)
        torch.testing.assert_close(y.double(), y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ns.double(), ns_ref, atol=1e-5, rtol=1e-5)
        (g_a,) = torch.autograd.grad(y.square().sum(), (a,))
        assert torch.isfinite(g_a).all()


def test_p0_assoc_slot_routing_grad_and_omega_v2_partial_merge():
    torch.manual_seed(85)
    dcfg = SHRFDeltaConfig(
        d_model=32, sem_heads=2, assoc_heads=1, assoc_slots=6, assoc_top_k=2,
        r_key=8, d_value=8, route_tau=0.1, use_rope=True, load_balance_weight=0.1,
    )
    layer = SHRFDeltaLayer(dcfg).train()
    with torch.no_grad():
        layer.a_rbias[-1] = -2.0
    x = torch.randn(2, 12, 32)
    y, _, aux = layer(x, return_aux=True)
    (y.square().mean() + aux).backward()
    assert float(layer.a_route.grad[-1].abs().max()) > 1e-6
    assert abs(float(layer.a_rbias.grad[-1])) > 1e-6

    layer.eval()
    with torch.no_grad():
        _, _, eval_aux = layer(x[:, :1], return_aux=True)
    assert float(eval_aux) > 0.0

    cfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=64, num_hidden_layers=2,
        layer_types="omega_v2", delta_config={"r_key": 32},
    )
    dec = cfg.build_decoder()
    mc = dec.blocks[0].mem.cfg
    assert mc.r_key == 32
    assert mc.assoc_slots == 16 and mc.assoc_top_k == 2
    assert mc.use_rope and mc.use_short_conv and mc.surprise_gate and mc.use_output_norm


def test_p1_distill_gguf_tokenizer_and_cli_episodic_guard(tmp_path):
    torch.manual_seed(86)
    teacher = SHRFDecoder(
        vocab_size=48, width=24, layers=2, layer_types=["gqa", "gqa"],
        sandwich_norm=True, memory_gate_bias=0.0,
    )
    student = SHRFDecoder(
        vocab_size=48, width=24, layers=2, layer_types=["omega", "gqa"],
        sandwich_norm=True, memory_gate_bias=0.0,
    )
    w_mg = student.blocks[0].memory_gate.weight.detach().clone()
    distill_stage1_operator_alignment(
        teacher, student, [(torch.randint(0, 48, (2, 10)), torch.ones(2, 10, dtype=torch.bool))],
        steps=2, lr=1e-2,
    )
    assert float((student.blocks[0].memory_gate.weight - w_mg).abs().max()) > 0.0

    ggml_t, raw = _tensor_payload_gguf(torch.full((2, 32), 1e-6), "q8_0")
    assert ggml_t == GGML_TYPE_F32 and len(raw) == 2 * 32 * 4

    bad_tok = tmp_path / "tokenizer.json"
    bad_tok.write_text(json.dumps({"model": {"type": "Unigram", "vocab": [["a", 0.0]]}, "added_tokens": []}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unigram"):
        _ByteLevelBPEBackend(bad_tok)
    with warnings.catch_warnings(record=True) as rec_c:
        warnings.simplefilter("always")
        assert _ByteLevelBPEBackend._compile_hf_regex(r"\p{C}+") is not None
        assert len(rec_c) == 0
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _ByteLevelBPEBackend._compile_hf_regex(r"\p{UnknownProp}+")
        assert len(rec) >= 1

    cli = _default_library_path().with_name("shrf-cli" + (".exe" if _default_library_path().suffix == ".exe" else ""))
    if cli.is_file():
        mdir = tmp_path / "ep_model"
        SHRFForCausalLM(
            SHRFUniversalConfig(vocab_size=48, hidden_size=24, num_hidden_layers=2, layer_types=["omega", "gqa"], episodic_retrieval=True)
        ).save_pretrained(mdir)
        proc = subprocess.run(
            [str(cli), "--model-dir", str(mdir), "--tokens", "1,2", "--max-new", "1"],
            capture_output=True, text=True,
        )
        assert proc.returncode != 0 and "episodic_bridge" in proc.stderr


def test_p1_rust_bindings_checkpoint_blocks_sharded_hf_and_streaming_resume(tmp_path):
    from experiments.train_100m import StreamingCorpus

    torch.manual_seed(87)
    cfg = SHRFUniversalConfig(
        vocab_size=48, hidden_size=32, num_hidden_layers=4, intermediate_size=48,
        layer_types=["omega", "gqa", "swa", "gated_local"], sliding_window=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        qk_norm=True, head_gate=True, sandwich_norm=True,
        local_lags=2, local_rank=8, num_experts=3, num_experts_per_tok=2, ponder_steps=2,
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "assoc_top_k": 2,
                      "r_key": 8, "d_value": 8, "use_rope": True, "use_short_conv": True,
                      "surprise_gate": True, "use_output_norm": True, "use_output_gate": True},
    )
    model = SHRFForCausalLM(cfg).eval()
    prompt = torch.randint(0, 48, (1, 38))
    ids = torch.randint(0, 48, (2, 8))

    out0 = model(ids, labels=ids, checkpoint_blocks=False)
    g0 = torch.autograd.grad(out0.loss, [p for p in model.parameters() if p.requires_grad])
    out1 = model(ids, labels=ids, checkpoint_blocks=True)
    g1 = torch.autograd.grad(out1.loss, [p for p in model.parameters() if p.requires_grad])
    for a, b in zip(g0, g1, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    # Sharded safetensors loading
    sdir = tmp_path / "sharded"
    cfg.save_pretrained(sdir)
    sd = {k: v.contiguous() for k, v in model.model.state_dict().items()}
    keys = list(sd.keys())
    half = len(keys) // 2
    save_safetensors_file({k: sd[k] for k in keys[:half]}, sdir / "model-00001-of-00002.safetensors")
    save_safetensors_file({k: sd[k] for k in keys[half:]}, sdir / "model-00002-of-00002.safetensors")
    wmap = {k: ("model-00001-of-00002.safetensors" if i < half else "model-00002-of-00002.safetensors") for i, k in enumerate(keys)}
    (sdir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    reloaded = SHRFForCausalLM.from_pretrained(sdir).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(prompt).logits, model(prompt).logits, atol=0.0, rtol=0.0)

    if _default_library_path().is_file():
        with torch.no_grad():
            py_logits = model(prompt).logits[0, -1]
        with RustDecoderEngine(model, quantize_q8=False) as eng:
            ru_logits = eng.prefill(prompt[0].tolist())
            torch.testing.assert_close(ru_logits, py_logits, atol=2e-4, rtol=1e-4)
        with RustOmega(model.model.blocks[0].mem, batch=2) as ro:
            xin = torch.randn(2, 6, 32)
            with torch.no_grad():
                py_y, _ = model.model.blocks[0].mem(xin)
            ru_y = ro.prefill(xin)
            torch.testing.assert_close(ru_y, py_y, atol=2e-5, rtol=1e-5)

    cdir = tmp_path / "stream_corpus"
    cdir.mkdir()
    (cdir / "metadata.json").write_text(json.dumps({"metadata": {"context": 8, "vocab_size": 16}, "words": [], "validation": {}}), encoding="utf-8")
    for s_idx in range(4):
        lines = [json.dumps({"source": f"s{s_idx}", "row": [[s_idx, i], [-100, i], [0.0, 1.0]]}) for i in range(6)]
        (cdir / f"shard_{s_idx}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sc0 = StreamingCorpus(cdir, rank=0, world_size=2, buffer_size=4, seed=5)
    sc1 = StreamingCorpus(cdir, rank=1, world_size=2, buffer_size=4, seed=5)
    s0, _ = sc0.next_rows(6)
    s1, _ = sc1.next_rows(6)
    assert set(s0).isdisjoint(set(s1))
    ckpt = sc0.state_dict()
    cont_s, cont_r = sc0.next_rows(5)
    sc_r = StreamingCorpus(cdir, rank=0, world_size=2, buffer_size=4, seed=5)
    sc_r.load_state_dict(ckpt)
    res_s, res_r = sc_r.next_rows(5)
    assert (cont_s, cont_r) == (res_s, res_r)
    sc0.close()
    sc1.close()
    sc_r.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_p1_cuda_episodic_amp_and_delta_v4_zero_decay_parity():
    torch.manual_seed(88)
    ecfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        layer_types="omega_v2", num_attention_heads=2, num_key_value_heads=2,
        episodic_retrieval=True, episodic_capacity=64, episodic_write_threshold=0.5,
    )
    emodel = SHRFForCausalLM(ecfg).cuda()
    with torch.no_grad():
        emodel.model.episodic_bridge.ep_wgate.bias.fill_(-0.2)
        emodel.model.episodic_bridge.ep_rgate.bias.fill_(1.0)
    ids = torch.randint(0, 64, (2, 70), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = emodel(ids, labels=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    for name, p in emodel.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name} under episodic FP16 AMP"
    assert emodel.model.embed.weight.grad is not None and float(emodel.model.embed.weight.grad.abs().max()) > 0.0

    # CUDA delta_scan v4 zero-decay + gradient parity across chunk boundary (T=70 > 32)
    k = torch.nn.functional.normalize(torch.randn(1, 2, 70, 64, device="cuda"), dim=-1).requires_grad_(True)
    v = (torch.randn(1, 2, 70, 64, device="cuda") * 0.25).requires_grad_(True)
    q = torch.nn.functional.normalize(torch.randn(1, 2, 70, 64, device="cuda"), dim=-1).requires_grad_(True)
    a0 = torch.sigmoid(torch.randn(1, 2, 70, 64, device="cuda"))
    a0[:, :, 32] = 0.0
    a = a0.clone().requires_grad_(True)
    b = torch.sigmoid(torch.randn(1, 2, 70, device="cuda")).requires_grad_(True)
    s = torch.zeros(1, 2, 64, 64, device="cuda", requires_grad=True)
    yc, nsc = delta_scan(k, v, q, a, b, s)
    gc = torch.autograd.grad(yc.square().sum() + nsc.square().sum(), (k, v, q, a, b, s))

    ref_in = [t.detach().cpu().double().requires_grad_(True) for t in (k, v, q, a, b, s)]
    yr, nsr = delta_scan(*ref_in)
    gr = torch.autograd.grad(yr.square().sum() + nsr.square().sum(), ref_in)
    torch.testing.assert_close(yc.cpu().double(), yr, atol=1e-4, rtol=1e-4)
    for g_cu, g_re in zip(gc, gr, strict=True):
        torch.testing.assert_close(g_cu.cpu().double(), g_re, atol=1e-4, rtol=1e-4)


def test_p1_generate_preserves_recurrent_cache_and_episodic_state():
    torch.manual_seed(89)
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, intermediate_size=32,
        layer_types="omega", num_attention_heads=2, num_key_value_heads=2,
        episodic_retrieval=True, episodic_capacity=64, episodic_write_threshold=0.0,
        eos_token_id=None,
    )
    model = SHRFForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.episodic_bridge.ep_wgate.bias.fill_(2.0)
        model.model.episodic_bridge.ep_rgate.bias.fill_(2.0)
        model.model.episodic_bridge.ep_out.weight.normal_(std=0.2)

    prompt = torch.randint(0, 32, (1, 5))
    with torch.no_grad():
        gen = model.generate(prompt, max_new_tokens=6, temperature=0.0, fast=False)
        cache = model.model.new_cache(1)
        logits, cache = model.model.prefill(prompt, cache)
        expected = [prompt]
        for _ in range(6):
            nxt = logits[:, -1:].argmax(dim=-1)
            expected.append(nxt)
            logits, _, _ = model.model(nxt, cache, return_last_logits=True)
        expected_ids = torch.cat(expected, dim=1)
    assert torch.equal(gen, expected_ids)

    prompts_b2 = torch.randint(0, 32, (2, 4))
    with torch.no_grad():
        gen_b2 = model.generate(prompts_b2, max_new_tokens=5, temperature=0.0, fast=False)
        cache_b2 = model.model.new_cache(2)
        logits_b2, cache_b2 = model.model.prefill(prompts_b2, cache_b2)
        exp_b2 = [prompts_b2]
        for _ in range(5):
            nxt = logits_b2[:, -1:].argmax(dim=-1)
            exp_b2.append(nxt)
            logits_b2, _, _ = model.model(nxt, cache_b2, return_last_logits=True)
        exp_b2_ids = torch.cat(exp_b2, dim=1)
    assert torch.equal(gen_b2, exp_b2_ids)

