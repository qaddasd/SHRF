"""Regression tests for P0 correctness, safety, numerical stability, and parity fixes."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from shrf._snapshot import inspect_snapshot
from shrf._snapshot import restore as restore_stream
from shrf._snapshot import snapshot as save_stream
from shrf._stream import fast_mode
from shrf.attention import AttentionConfig
from shrf.cache import RecurrentCache
from shrf.complexity import Config as ComplexityConfig, build_report
from shrf.consolidate import consolidate
from shrf.convert import shrf_from_hf_config
from shrf.decoder import EpisodicBridge, SHRFDecoder
from shrf.delta import SHRFDeltaConfig, SHRFDeltaLayer
from shrf.distill import distill_stage1_operator_alignment, distill_stage2_hidden_alignment
from shrf.episodic import EpisodicTier
from shrf.export import (
    _pack_gguf_kv,
    export_stateful_torchscript,
    init_stateful_export_inputs,
    read_gguf,
    export_gguf,
)
from shrf.hf import SHRFForCausalLM, SHRFUniversalConfig
from shrf.integration import SwiGLUMoE, optimizer_param_groups
from shrf.layer import SHRFConfig, SHRFLayer
from shrf.multimodal import UniversalInputAdapter, UniversalModalityConfig, _sincos_2d_pos
from shrf.rust_backend import RustOmega, RustSHRF
from shrf.stats import shrinkage_lambda
from shrf.tape import IDTape
from shrf.tokenizer import UniversalTokenizer, _ByteLevelBPEBackend, _bytes_to_unicode
from shrf.tools import ToolRegistry, safe_eval_math


def test_bpe_split_regex_preserves_underscores_and_spaces_and_saves(tmp_path):
    text = "def my_func(a_b):   return _x + 123"
    pieces = _ByteLevelBPEBackend._SPLIT_RE.findall(text)
    assert "".join(pieces) == text
    assert "   " not in pieces  # trailing space attaches to next word via \s+(?!\S)

    b2u = _bytes_to_unicode()
    vocab = {ch: i for i, ch in enumerate(b2u.values())}
    payload = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": len(vocab), "content": "", "special": True},
            {"id": len(vocab) + 1, "content": "<eos>", "special": True},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel"},
    }
    src = tmp_path / "src"
    src.mkdir()
    (src / "tokenizer.json").write_text(json.dumps(payload), encoding="utf-8")
    tok = UniversalTokenizer.from_pretrained(src)
    ids = tok.encode(text)
    assert tok.decode(ids) == text

    dst = tmp_path / "dst"
    tok.save_pretrained(dst)
    assert (dst / "tokenizer.json").is_file()
    tok2 = UniversalTokenizer.from_pretrained(dst)
    assert tok2.encode(text) == ids
    assert tok2.decode(ids) == text


def test_distill_stage2_checkpoint_blocks_and_stage1_all_masked_and_requires_grad_restore():
    torch.manual_seed(0)
    t_cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["gqa", "gqa"],
    )
    s_cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, layer_types=["omega", "gqa"],
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 8, "d_value": 8, "load_balance_weight": 0.0},
    )
    teacher = SHRFForCausalLM(t_cfg).eval()
    student = SHRFForCausalLM(s_cfg).eval()
    orig_flags = [p.requires_grad for p in student.parameters()]

    ids = torch.randint(0, 32, (2, 8))
    all_masked = torch.zeros((2, 8), dtype=torch.bool)
    # List batch (like DataLoader default_collate) + all-masked must not crash
    r1 = distill_stage1_operator_alignment(teacher, student, [[ids, all_masked]], steps=1)
    assert torch.isfinite(torch.tensor(r1["stage1_loss"]))
    assert [p.requires_grad for p in student.parameters()] == orig_flags
    assert not student.model.training

    r2 = distill_stage2_hidden_alignment(teacher, student, [[ids, torch.ones_like(all_masked)]], steps=1, checkpoint_blocks=True)
    assert torch.isfinite(torch.tensor(r2["stage2_loss"]))
    assert [p.requires_grad for p in student.parameters()] == orig_flags


def test_optimizer_param_groups_excludes_2d_onorm_and_arbias():
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        layer_types="omega_v2",
        delta_config={"sem_heads": 2, "assoc_heads": 2, "assoc_slots": 4, "r_key": 8, "d_value": 8, "use_output_norm": True},
    )
    m = SHRFForCausalLM(cfg)
    groups = optimizer_param_groups(m, weight_decay=0.1)
    decay_ids = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    for name, p in m.named_parameters():
        if name.endswith((".o_norm", ".a_rbias", ".q_norm", ".k_norm")):
            assert id(p) not in decay_ids, f"{name} must not receive weight decay"


def test_episodic_bridge_capacity_parity_and_global_reset_isolation():
    torch.manual_seed(123)
    eb = EpisodicBridge(width=24, ep_dim=12, top_k=2, write_threshold=0.5, block_size=8).eval()
    with torch.no_grad():
        eb.ep_out.weight.normal_(0, 0.2)
        eb.ep_rgate.bias.fill_(1.5)
        eb.ep_wgate.bias.fill_(1.0)
    x = torch.randn(1, 20, 24)
    with torch.no_grad():
        y_full = eb(x, write_back=False, episodic_capacity=4)
        cache = RecurrentCache([], episodic=EpisodicTier(4))
        ys = [eb(x[:, t : t + 1], cache.episodic, write_back=True, cache=cache, episodic_capacity=4) for t in range(20)]
        y_step = torch.cat(ys, dim=1)
    torch.testing.assert_close(y_full, y_step, atol=1e-5, rtol=1e-5)

    # Global episodic facts must survive per-sequence reset_mask while doc0 intra-seq writes are isolated
    ep = EpisodicTier(16)
    ep.write(F.normalize(torch.randn(12), dim=-1), torch.ones(12) * 3.0)
    x4 = torch.randn(1, 4, 24)
    rst = torch.tensor([[False, False, True, False]])
    with torch.no_grad():
        y_rst = eb(x4, ep, reset_mask=rst)
        y_doc2_only = eb(x4[:, 2:], ep)
    torch.testing.assert_close(y_rst[:, 2:], y_doc2_only, atol=1e-5, rtol=1e-5)


def test_shrinkage_lambda_fp16_no_nan():
    n = torch.tensor([1.0, 0.0, 5.0], dtype=torch.float16)
    s2 = torch.tensor([0.0, 0.0, 0.25], dtype=torch.float16)
    t2 = torch.tensor([0.0, 1e-7, 0.5], dtype=torch.float16)
    lam = shrinkage_lambda(n, s2, t2, 0.25, 256.0)
    assert lam.dtype == torch.float16
    assert torch.isfinite(lam).all()


def test_episodic_tier_small_norm_cosine_close_and_backend_preservation():
    ep = EpisodicTier(32, backend="python")
    v = torch.full((8,), 1e-8, dtype=torch.float32)
    for i in range(10):
        k = v.clone()
        k[0] = (1.0 + i * 0.1) * 1e-8
        ep.write(k, torch.ones(4) * float(i))
    q = v.clone()
    q[0] = 1e-8
    matches = ep.nearest(q, top_k=1, cosine=True)
    assert len(matches) == 1 and matches[0].distance < 1e-5

    with pytest.raises(ValueError):
        ep.nearest(q, top_k=1, tolerance=True)

    # Malformed snapshot with sequence < insertion must raise ValueError
    snap = ep.snapshot()
    snap["facts"][0]["insertion"] = snap["facts"][0]["revisions"][0]["sequence"] + 1
    with pytest.raises(ValueError):
        EpisodicTier.restore(snap)

    # close() must prevent silent fallback operations
    ep.close()
    with pytest.raises(RuntimeError, match="closed"):
        len(ep)

    # Cache clone/cow_fork/rollback preserves backend
    ep_auto = EpisodicTier(16, backend="auto")
    orig_backend = ep_auto.backend
    cache = RecurrentCache([], episodic=ep_auto)
    assert cache.clone().episodic.backend == orig_backend
    assert cache.cow_fork().episodic.backend == orig_backend


def test_shrf_layer_prefill_to_fast_mode_and_tape_rollback(tmp_path):
    torch.manual_seed(0)
    cfg = SHRFConfig(d_model=16, r_key=4, d_value=4, depth=2, n_trees=2, chunk_size=2)
    dec = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=32, context=8, memory_mode="shrf", shrf_cfg=cfg).eval()
    _, cache = dec.prefill(torch.randint(0, 32, (1, 3)))
    with torch.no_grad(), fast_mode(True):
        logits, _, _ = dec(torch.randint(0, 32, (1, 1)), cache)
    assert torch.isfinite(logits).all()

    # FP16 weights in IDTape must not underflow to 0.0
    tape = IDTape(tmp_path / "tape.sqlite")
    try:
        tape.record(
            torch.tensor([0]),
            torch.randn(1, 1, 1, 4, dtype=torch.float16),
            torch.randn(1, 1, 4, dtype=torch.float16),
            torch.tensor([[1e-4]], dtype=torch.float32),
            torch.tensor([[[[0]]]]),
            torch.tensor([[[[1e-4]]]], dtype=torch.float32),
        )
        rec = tape.recover(0, 0, 0, 1)
        assert rec is not None and float(rec.weight[0]) > 0.0
        with pytest.raises(ValueError, match="Duplicate leaf"):
            tape.record(
                torch.tensor([1]),
                torch.randn(1, 1, 1, 4),
                torch.randn(1, 1, 4),
                torch.tensor([[1.0]]),
                torch.tensor([[[[0, 0]]]]),
                torch.tensor([[[[0.5, 0.5]]]]),
            )
    finally:
        tape.close()


def test_snapshot_checks_delta_and_swa_and_ponder_empty():
    torch.manual_seed(0)
    dec = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=32, context=16,
        layer_types=["omega", "swa"],
        attention_cfg=AttentionConfig(d_model=16, num_heads=2, num_kv_heads=2, window_size=4),
        delta_cfg={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 4, "d_value": 4, "use_short_conv": True, "short_conv_size": 4, "randomized_routing": True},
        ponder_steps=2, ponder_aux_weight=0.1,
    ).eval()
    # Empty T=0 ponder must not return NaN aux
    with torch.no_grad():
        _, _, aux_empty = dec(torch.empty((2, 0), dtype=torch.long))
    assert torch.isfinite(aux_empty)

    cache = dec.new_cache(1)
    dec(torch.randint(0, 32, (1, 6)), cache)
    snap = save_stream(dec, cache)

    bad_conv = dict(snap)
    bad_conv.pop("state_sha256", None)
    bad_conv["blocks"] = [dict(b) for b in snap["blocks"]]
    bad_conv["blocks"][0] = dict(bad_conv["blocks"][0], conv_state=None)
    bad_conv["state_sha256"] = inspect_snapshot(bad_conv)["state_sha256"]
    with pytest.raises(ValueError, match="conv_state"):
        restore_stream(dec, bad_conv)

    bad_swa = dict(snap)
    bad_swa.pop("state_sha256", None)
    bad_swa["blocks"] = [dict(b) for b in snap["blocks"]]
    bad_swa["blocks"][1] = dict(
        bad_swa["blocks"][1],
        k_cache=torch.zeros((1, 2, 10, 8)),
        v_cache=torch.zeros((1, 2, 10, 8)),
    )
    bad_swa["state_sha256"] = inspect_snapshot(bad_swa)["state_sha256"]
    with pytest.raises(ValueError, match="window_size"):
        restore_stream(dec, bad_swa)


def test_stateful_export_dynamic_seq_causality_and_gguf_int64(tmp_path):
    torch.manual_seed(0)
    cfg = SHRFUniversalConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        max_position_embeddings=32, layer_types=["omega", "gqa"],
        num_attention_heads=4, num_key_value_heads=2,
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 8, "d_value": 8, "prior_surprise": True, "randomized_routing": True},
    )
    m = SHRFForCausalLM(cfg).eval()
    ts_path = tmp_path / "stateful.pt"
    export_stateful_torchscript(m, ts_path, seq_len=1)
    ts_mod = torch.jit.load(str(ts_path))
    flat_st = init_stateful_export_inputs(m, batch_size=1)
    ids = torch.randint(0, 32, (1, 4))
    with torch.no_grad(), fast_mode(True):
        # Match route_salt between flat_st and eager cache
        cache = m.model.new_cache(1)
        cache[0][0].route_salt.copy_(flat_st[3])
        ref, _, _ = m.model(ids, cache)
        got = ts_mod(ids, *flat_st)[0]
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)

    # GGUF 64-bit int packing must not crash
    packed = _pack_gguf_kv("big_u64", 1 << 40)
    assert len(packed) > 8
    gguf_path = tmp_path / "m.gguf"
    export_gguf(m, gguf_path)
    parsed = read_gguf(gguf_path)
    assert parsed["version"] == 3


def test_tools_multimodal_convert_complexity_and_rust_ub_cleanup():
    with pytest.raises(ValueError):
        safe_eval_math("((9**128)**128)")
    with pytest.raises(ValueError):
        safe_eval_math("True + True")
    with pytest.raises(ValueError):
        safe_eval_math("(-2)**0.5")
    assert safe_eval_math("2 + 3 * 4") == "14"

    reg = ToolRegistry()
    assert not reg.execute("memory_write", {"key": "k", "value": "v"}, None).ok
    cache = RecurrentCache([], episodic=EpisodicTier(8))
    assert reg.execute("memory_write", {"key": "birthday", "value": "1990-01-01"}, cache).ok
    assert reg.execute("memory_read", {"key": "completely_unrelated_nuclear_code"}, cache).result == "not_found"

    # Multimodal fixes
    pos2 = _sincos_2d_pos(2, 3, 2, torch.device("cpu"), torch.float32)
    assert not torch.allclose(pos2[0, 0], pos2[0, 1])
    adapter = UniversalInputAdapter(UniversalModalityConfig(d_model=8, audio_kernel=16, audio_stride=8))
    assert adapter.encode_audio(torch.empty(1, 1, 0)).shape == (1, 0, 8)
    with pytest.raises(TypeError):
        adapter.encode_transition(torch.randn(1, 2, 8), torch.tensor([[True, False]]))

    # Convert omega_v3 / hybrid_v3 / qwen3 qk_norm
    ucfg = shrf_from_hf_config(
        {"model_type": "qwen3", "vocab_size": 64, "hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2},
        layer_types="hybrid_v3",
    )
    assert ucfg.qk_norm is True
    assert ucfg.delta_config.get("r_key") == 64

    # Complexity gqa8 uses d // 8 (not d // 4)
    rep = build_report(ComplexityConfig(d=2048, layers=24))
    t0 = rep["contexts"][0]
    assert t0["gqa8"]["kv_bytes"] == t0["mha"]["kv_bytes"] // 8

    # RustSHRF and RustOmega no longer expose type-confused set_route_salt/weight_bytes
    assert not hasattr(RustSHRF, "set_route_salt")
    assert not hasattr(RustSHRF, "weight_bytes")
    assert not hasattr(RustOmega, "set_route_salt")
    assert not hasattr(RustOmega, "weight_bytes")

    # SHRFForCausalLM forward logits_to_keep with all -100 labels returns 0.0 (not NaN)
    m = SHRFForCausalLM(SHRFUniversalConfig(vocab_size=32, hidden_size=32, num_hidden_layers=1, intermediate_size=64, layer_types=["omega"]))
    ids = torch.randint(0, 32, (2, 6))
    out = m(ids, labels=torch.full_like(ids, -100), logits_to_keep=4)
    assert out.loss is not None and torch.isfinite(out.loss) and float(out.loss) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_rope_pinning_and_moe_and_eos_parity():
    torch.manual_seed(0)
    cfg = SHRFUniversalConfig(
        vocab_size=64, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        max_position_embeddings=32, layer_types="hybrid_v3",
        num_attention_heads=4, num_key_value_heads=2,
        num_experts=4, num_experts_per_tok=2,
        delta_config={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 4, "r_key": 16, "d_value": 16},
    )
    m = SHRFForCausalLM(cfg).cuda().eval()
    prompt = torch.randint(0, 64, (1, 8), device="cuda")

    # 1. MoE CUDA Graph parity with eager + EOS
    out_eager = m.generate(prompt, max_new_tokens=20, eos_token_id=63, use_cuda_graph=False)
    out_graph = m.generate(prompt, max_new_tokens=20, eos_token_id=63, use_cuda_graph=True)
    assert m._last_generate_used_cuda_graph is True
    assert torch.equal(out_eager, out_graph)

    # 2. All-ones attention_mask keeps CUDA Graph enabled
    out_mask = m.generate(prompt, max_new_tokens=20, attention_mask=torch.ones_like(prompt), eos_token_id=63, use_cuda_graph=True)
    assert m._last_generate_used_cuda_graph is True
    assert torch.equal(out_eager, out_mask)

    # 3. RoPE reallocation via long eager forward must NOT corrupt cached CUDA Graph (no UAF)
    _ = m(torch.randint(0, 64, (1, 128), device="cuda"), logits_to_keep=1)
    # Clobber freed CUDA allocator blocks with NaNs
    junk = [torch.full((64, 64), float("nan"), device="cuda") for _ in range(16)]
    del junk
    out_after = m.generate(prompt, max_new_tokens=20, eos_token_id=63, use_cuda_graph=True)
    assert m._last_generate_used_cuda_graph is True
    assert torch.equal(out_eager, out_after)
