"""P0/P1 regression tests for tokenizer, HF converter, SVD warmstart, distillation, and import script."""
from __future__ import annotations

import itertools
import json
import warnings
from collections.abc import Sequence

import pytest
import torch
from torch.nn import functional as F

from experiments.import_hf_model import convert_hf_model
from experiments.math_sft import build_math_tokenizer
from shrf import (
    AttentionConfig,
    LocalConfig,
    SHRFDecoder,
    SHRFDeltaConfig,
    SHRFDeltaLayer,
    SHRFForCausalLM,
    SHRFUniversalConfig,
    UniversalTokenizer,
    shrf_from_hf_config,
    transplant_hf_weights,
)
from shrf.convert import (
    _supports_half_zerotail,
    _warmstart_delta_from_attention,
    _warmstart_delta_from_conv,
)
from shrf.distill import (
    DistillationConfig,
    distill_cross_architecture,
    distill_stage1_operator_alignment,
    distill_stage2_hidden_alignment,
    distill_stage3_kl_logits,
)
from shrf.hf import save_safetensors_file
from shrf.tokenizer import _ByteLevelBPEBackend, _bytes_to_unicode

LLAMA3_PRETOK_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN2_PRETOK_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _bytelevel_vocab_256(extra_tokens: Sequence[str] = ()) -> dict[str, int]:
    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    nxt = 256
    for tok in extra_tokens:
        if tok not in vocab:
            vocab[tok] = nxt
            nxt += 1
    return vocab


def test_llama3_and_qwen2_pretokenizer_regex_lossless_roundtrip(tmp_path):
    sample = "Hello, world! It's 2026.\nПривет, мир! I'VE got 123456.\r\ndef foo(x_1): return x_1 + 42  🚀"

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        rx_l3 = _ByteLevelBPEBackend._compile_hf_regex(LLAMA3_PRETOK_REGEX)
        rx_l3_cached = _ByteLevelBPEBackend._compile_hf_regex(LLAMA3_PRETOK_REGEX)
        rx_q2 = _ByteLevelBPEBackend._compile_hf_regex(QWEN2_PRETOK_REGEX)
        rx_o200k = _ByteLevelBPEBackend._compile_hf_regex(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}+|\P{L}+"
        )
    assert rec == [], f"Unexpected warnings for valid HF regexes: {[str(w.message) for w in rec]}"
    assert rx_l3 is rx_l3_cached

    l3_pieces = [m.group(0) for m in rx_l3.finditer(sample)]
    q2_pieces = [m.group(0) for m in rx_q2.finditer(sample)]
    o200k_pieces = [m.group(0) for m in rx_o200k.finditer("Hello Привет 123!")]

    assert "".join(l3_pieces) == sample
    assert "".join(q2_pieces) == sample
    assert "".join(o200k_pieces) == "Hello Привет 123!"
    # Letters must NOT be deleted and digits must split per Llama-3 ({1,3}) vs Qwen2 (single digit)
    assert "Hello" in l3_pieces and " Привет" not in l3_pieces and "Привет" in l3_pieces
    assert "'s" in l3_pieces and "'VE" in l3_pieces
    assert "123" in l3_pieces and "456" in l3_pieces
    assert [p for p in q2_pieces if p.isdigit()] == list("20261234561142")

    # Full end-to-end ByteLevel BPE roundtrip on both Llama-3 and Qwen2 pretokenizers
    for name, regex_pat in (("llama3", LLAMA3_PRETOK_REGEX), ("qwen2", QWEN2_PRETOK_REGEX)):
        tdir = tmp_path / name
        tdir.mkdir()
        vocab = _bytelevel_vocab_256(["Hello", "Ġworld"])
        payload = {
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": regex_pat}, "behavior": "Isolated", "invert": False},
                    {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
                ],
            },
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [["H", "e"], ["He", "l"], ["Hel", "l"], ["Hell", "o"]],
            },
        }
        (tdir / "tokenizer.json").write_text(json.dumps(payload), encoding="utf-8")
        tok = UniversalTokenizer.from_pretrained(tdir)
        ids = tok.encode(sample)
        assert len(ids) > 0
        assert tok.decode(ids) == sample

    # Supported Unicode major class \p{C} compiles cleanly without warning;
    # truly unknown Unicode property must still warn on every call despite caching.
    with warnings.catch_warnings(record=True) as wrec_c:
        warnings.simplefilter("always")
        assert _ByteLevelBPEBackend._compile_hf_regex(r"\p{C}+") is not None
        assert len(wrec_c) == 0

    for _ in range(2):
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            _ByteLevelBPEBackend._compile_hf_regex(r"\p{UnknownProp}+")
            assert len(wrec) == 1


def test_split_pretokenizer_invert_and_behaviors(tmp_path):
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps({
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "abc": 6, "def": 7},
                "merges": [["a", "b"], ["ab", "c"], ["d", "e"], ["de", "f"]],
            },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": r"[a-z]+"},
                "behavior": "Removed",
                "invert": True,
            },
        }),
        encoding="utf-8",
    )
    tok = UniversalTokenizer.from_pretrained(tmp_path)
    backend = tok._hf
    assert backend._apply_pretokenizer("abc 123 def", backend._pretok_cfg) == ["abc", "def"]
    assert tok.encode("abc 123 def") == [6, 7]
    assert tok.decode([6, 7]) == "abcdef"

    # Non-inverted Removed keeps gaps
    cfg_no_inv = {"type": "Split", "pattern": {"Regex": r"[a-z]+"}, "behavior": "Removed", "invert": False}
    assert backend._apply_pretokenizer("abc 123 def", cfg_no_inv) == [" 123 "]

    # MergedWithPrevious & MergedWithNext with invert=False and invert=True
    cfg_prev = {"type": "Split", "pattern": {"String": "-"}, "behavior": "MergedWithPrevious", "invert": False}
    assert backend._apply_pretokenizer("a-b-c", cfg_prev) == ["a-", "b-", "c"]
    cfg_prev_inv = {"type": "Split", "pattern": {"String": "-"}, "behavior": "MergedWithPrevious", "invert": True}
    assert backend._apply_pretokenizer("a-b-c", cfg_prev_inv) == ["a", "-b", "-c"]
    cfg_next = {"type": "Split", "pattern": {"String": "-"}, "behavior": "MergedWithNext", "invert": False}
    assert backend._apply_pretokenizer("a-b-c", cfg_next) == ["a", "-b", "-c"]
    cfg_cont = {"type": "Split", "pattern": {"String": "-"}, "behavior": "Contiguous", "invert": False}
    assert backend._apply_pretokenizer("a--b-c", cfg_cont) == ["a", "--", "b", "-", "c"]


def test_metaspace_sentencepiece_bpe_no_bytelevel_corruption(tmp_path):
    # Includes accented chars (ā, ł, ń) that overlap GPT-2 b2u range + Cyrillic + <0xXX> byte fallback for emoji.
    vocab = {
        "▁": 0,
        "▁Hello": 1,
        "▁Привет": 2,
        "▁āłń": 3,
        "H": 4, "e": 5, "l": 6, "o": 7,
        "П": 8, "р": 9, "и": 10, "в": 11, "е": 12, "т": 13,
        "ā": 14, "ł": 15, "ń": 16, "!": 17,
    }
    nxt = len(vocab)
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = nxt
        nxt += 1

    payload = {
        "added_tokens": [{"id": nxt, "content": "<s>", "special": True}],
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True},
        "decoder": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True},
        "model": {
            "type": "BPE",
            "byte_fallback": True,
            "vocab": vocab,
            "merges": [
                ["▁", "H"], ["▁H", "e"], ["▁He", "l"], ["▁Hel", "l"], ["▁Hell", "o"],
                ["▁", "П"], ["▁П", "р"], ["▁Пр", "и"], ["▁При", "в"], ["▁Прив", "е"], ["▁Приве", "т"],
                ["▁", "ā"], ["▁ā", "ł"], ["▁āł", "ń"],
            ],
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tok = UniversalTokenizer.from_pretrained(tmp_path)
    assert tok._hf._use_byte_level is False

    text = "Hello Привет āłń 🚀!"
    ids = tok.encode(text)
    assert ids[:3] == [1, 2, 3]
    assert tok.decode(ids) == text

    # SentencePiece normalizer-based BPE (pre_tokenizer=None, decoder=Sequence([Replace, ByteFallback, Fuse, Strip]))
    sp_dir = tmp_path / "sp_norm"
    sp_dir.mkdir()
    sp_payload = {
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            ],
        },
        "pre_tokenizer": None,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": payload["model"],
    }
    (sp_dir / "tokenizer.json").write_text(json.dumps(sp_payload, ensure_ascii=False), encoding="utf-8")
    sp_tok = UniversalTokenizer.from_pretrained(sp_dir)
    assert sp_tok._hf._use_byte_level is False
    assert sp_tok.decode(sp_tok.encode("Hello Привет āłń!")) == "Hello Привет āłń!"


def test_universal_tokenizer_custom_specials_save_load_roundtrip(tmp_path):
    tok = build_math_tokenizer()
    orig_vocab_size = tok.vocab_size
    text = "Реши уравнение: x**2 - 4 = 0 => Ответ: 2"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_token_id and ids[-1] == tok.eos_token_id

    save_dir = tmp_path / "math_tok"
    tok.save_pretrained(save_dir)
    saved_json = json.loads((save_dir / "shrf_tokenizer.json").read_text(encoding="utf-8"))
    assert saved_json["special_tokens"]["bos_token"] == "<|startoftext|>"
    assert saved_json["special_tokens"]["eos_token"] == "<|im_end|>"
    assert saved_json["special_tokens"]["pad_token"] == "<|pad|>"

    # Double roundtrip must preserve exact vocab_size and special token skipping
    loaded1 = UniversalTokenizer.from_pretrained(save_dir)
    assert loaded1.vocab_size == orig_vocab_size
    assert loaded1.bos_token_id == tok.bos_token_id
    assert loaded1.eos_token_id == tok.eos_token_id
    assert loaded1.pad_token_id == tok.pad_token_id
    assert loaded1.encode(text, add_bos=True, add_eos=True) == ids
    assert loaded1.decode(ids, skip_special_tokens=True) == text

    save_dir2 = tmp_path / "math_tok_2"
    loaded1.save_pretrained(save_dir2)
    loaded2 = UniversalTokenizer.from_pretrained(save_dir2)
    assert loaded2.vocab_size == orig_vocab_size
    assert loaded2.decode(ids, skip_special_tokens=True) == text

    # Legacy shrf_tokenizer.json without "special_tokens" field also must not inflate vocab_size
    legacy_dir = tmp_path / "legacy_tok"
    legacy_dir.mkdir()
    del saved_json["special_tokens"]
    (legacy_dir / "shrf_tokenizer.json").write_text(json.dumps(saved_json), encoding="utf-8")
    legacy_loaded = UniversalTokenizer.from_pretrained(legacy_dir)
    assert legacy_loaded.vocab_size == orig_vocab_size
    assert legacy_loaded.decode(ids, skip_special_tokens=True) == text


def test_shrf_hybrid_to_omega_hybrid_transplant_and_local_ungated():
    torch.manual_seed(111)
    teacher = SHRFDecoder(
        vocab_size=48,
        width=24,
        layers=4,
        mlp_hidden=48,
        context=16,
        layer_types=["gated_local", "local", "swa", "gqa"],
        tie_word_embeddings=True,
        attention_cfg=AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, head_dim=6, qk_norm=True, head_gate=True, bias=True,
        ),
        sliding_attention_cfg=AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, head_dim=6, window_size=8, qk_norm=True, head_gate=True, bias=True,
        ),
        local_cfg=LocalConfig(d_model=24, lags=4, rank=8, gated=False, include_current=True, bias=True),
        sandwich_norm=True,
    ).eval()

    # Exact hybrid -> exact hybrid must have coverage_ratio == 1.0 and identical logits
    clone_student = SHRFDecoder(
        vocab_size=48,
        width=24,
        layers=4,
        mlp_hidden=48,
        context=16,
        layer_types=["gated_local", "local", "swa", "gqa"],
        tie_word_embeddings=True,
        attention_cfg=AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, head_dim=6, qk_norm=True, head_gate=True, bias=True,
        ),
        sliding_attention_cfg=AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, head_dim=6, window_size=8, qk_norm=True, head_gate=True, bias=True,
        ),
        local_cfg=LocalConfig(d_model=24, lags=4, rank=8, gated=False, include_current=True, bias=True),
        sandwich_norm=True,
    ).eval()
    rep_full = transplant_hf_weights(clone_student, teacher.state_dict())
    assert rep_full["skipped"] == []
    assert rep_full["coverage_ratio"] == pytest.approx(1.0)
    ids = torch.randint(0, 48, (2, 10))
    with torch.no_grad():
        torch.testing.assert_close(clone_student(ids)[0], teacher(ids)[0], atol=1e-5, rtol=1e-5)

    # Hybrid -> omega_hybrid (replace only GQA block 3; preserve gated_local, local, swa)
    omega_hybrid = SHRFDecoder(
        vocab_size=48,
        width=24,
        layers=4,
        mlp_hidden=48,
        context=16,
        layer_types=["gated_local", "local", "swa", "omega"],
        tie_word_embeddings=True,
        attention_cfg=AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, head_dim=6, qk_norm=True, head_gate=True, bias=True,
        ),
        sliding_attention_cfg=AttentionConfig(
            d_model=24, num_heads=4, num_kv_heads=2, head_dim=6, window_size=8, qk_norm=True, head_gate=True, bias=True,
        ),
        local_cfg=LocalConfig(d_model=24, lags=4, rank=8, gated=False, include_current=True, bias=True),
        local_lags=0,
        sandwich_norm=True,
        delta_cfg={"sem_heads": 2, "assoc_heads": 1, "assoc_slots": 2, "r_key": 6, "d_value": 6},
    ).eval()
    rep_hyb = transplant_hf_weights(omega_hybrid, teacher.state_dict(), warmstart_delta=True)
    assert rep_hyb["skipped"] == []
    assert rep_hyb["warmstarted_delta_layers"] == [3]

    # Verify 100% coverage ratio across all preserved gated_local / local / swa parameters
    copied_set = set(rep_hyb["copied_tensors"])
    preserved_params = [
        name for name, _ in omega_hybrid.named_parameters()
        if not name.startswith("blocks.3.mem.")
    ]
    preserved_covered = sum(1 for n in preserved_params if n in copied_set) / len(preserved_params)
    assert preserved_covered == pytest.approx(1.0)

    # Bit-exact checks on preserved gated_local, ungated local, and swa (including biases & qk norms)
    torch.testing.assert_close(omega_hybrid.blocks[0].mem.in_proj.weight, teacher.blocks[0].mem.in_proj.weight)
    torch.testing.assert_close(omega_hybrid.blocks[0].mem.in_proj.bias, teacher.blocks[0].mem.in_proj.bias)
    torch.testing.assert_close(omega_hybrid.blocks[0].mem.taps, teacher.blocks[0].mem.taps)
    torch.testing.assert_close(omega_hybrid.blocks[1].mem.reduce.weight, teacher.blocks[1].mem.reduce.weight)
    torch.testing.assert_close(omega_hybrid.blocks[1].mem.expand.bias, teacher.blocks[1].mem.expand.bias)
    torch.testing.assert_close(omega_hybrid.blocks[1].mem.taps, teacher.blocks[1].mem.taps)
    torch.testing.assert_close(omega_hybrid.blocks[2].mem.q_proj.bias, teacher.blocks[2].mem.q_proj.bias)
    torch.testing.assert_close(omega_hybrid.blocks[2].mem.gate_proj.bias, teacher.blocks[2].mem.gate_proj.bias)
    torch.testing.assert_close(omega_hybrid.blocks[2].mem.q_norm, teacher.blocks[2].mem.q_norm)

    # Missing required parameters must be reported in report["skipped"] (not silently ignored)
    incomplete_sd = dict(teacher.state_dict())
    del incomplete_sd["blocks.2.mem.v_proj.weight"]
    del incomplete_sd["blocks.0.mem.taps"]
    rep_missing = transplant_hf_weights(clone_student, incomplete_sd)
    assert any("blocks.2.mem.v_proj.weight" in s for s in rep_missing["skipped"])
    assert any("blocks.0.mem.taps" in s for s in rep_missing["skipped"])


def test_qwen2_attention_bias_config_and_transplant():
    torch.manual_seed(222)
    qwen_cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "intermediate_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "tie_word_embeddings": True,
    }
    llama_cfg = {**qwen_cfg, "model_type": "llama", "architectures": ["LlamaForCausalLM"]}
    lfm3_cfg = {**qwen_cfg, "model_type": "lfm3", "architectures": ["Lfm3ForCausalLM"]}

    u_qwen = shrf_from_hf_config(qwen_cfg, layer_types=["gqa"])
    u_llama = shrf_from_hf_config(llama_cfg, layer_types=["gqa"])
    u_lfm3 = shrf_from_hf_config(lfm3_cfg, layer_types=["gqa"])

    assert u_qwen.rope_layout == "half"
    assert u_llama.rope_layout == "half"
    if _supports_half_zerotail():
        assert u_lfm3.rope_layout == "half_zerotail"

    if "attention_bias" in SHRFUniversalConfig.__dataclass_fields__:
        assert u_qwen.attention_bias is True
        assert u_llama.attention_bias is False
        assert shrf_from_hf_config({**llama_cfg, "attention_bias": True}, layer_types=["gqa"]).attention_bias is True
        assert shrf_from_hf_config({**llama_cfg, "qkv_bias": True}, layer_types=["gqa"]).attention_bias is True
        assert shrf_from_hf_config({**llama_cfg, "model_type": "qwen2_5"}, layer_types=["gqa"]).attention_bias is True
        model = SHRFForCausalLM(u_qwen).eval()
        decoder = model.model
    else:
        decoder = SHRFDecoder(
            vocab_size=32, width=16, layers=1, mlp_hidden=24, context=16, layer_types=["gqa"],
            attention_cfg=AttentionConfig(d_model=16, num_heads=4, num_kv_heads=2, head_dim=4, rope_layout="half", bias=True),
        ).eval()

    # Standard Qwen2 state dict: biases on q_proj, k_proj, v_proj, and NO bias on o_proj
    hf_sd = {
        "model.embed_tokens.weight": torch.randn(32, 16) * 0.2,
        "model.norm.weight": torch.ones(16),
        "model.layers.0.input_layernorm.weight": torch.ones(16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(24, 16) * 0.2,
        "model.layers.0.mlp.up_proj.weight": torch.randn(24, 16) * 0.2,
        "model.layers.0.mlp.down_proj.weight": torch.randn(16, 24) * 0.2,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16) * 0.2,
        "model.layers.0.self_attn.q_proj.bias": torch.randn(16) * 0.5,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(8, 16) * 0.2,
        "model.layers.0.self_attn.k_proj.bias": torch.randn(8) * 0.5,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(8, 16) * 0.2,
        "model.layers.0.self_attn.v_proj.bias": torch.randn(8) * 0.5,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(16, 16) * 0.2,
    }
    report = transplant_hf_weights(decoder, hf_sd)
    attn = decoder.blocks[0].mem
    assert attn.q_proj.bias is not None
    torch.testing.assert_close(attn.q_proj.bias, hf_sd["model.layers.0.self_attn.q_proj.bias"])
    torch.testing.assert_close(attn.k_proj.bias, hf_sd["model.layers.0.self_attn.k_proj.bias"])
    torch.testing.assert_close(attn.v_proj.bias, hf_sd["model.layers.0.self_attn.v_proj.bias"])
    assert "blocks.0.mem.q_proj.bias" in report["copied_tensors"]
    # Absent o_proj.bias must be zeroed so Qwen2 math has zero random bias noise
    assert torch.equal(attn.o_proj.bias, torch.zeros_like(attn.o_proj.bias))

    # Verify transplanted Qwen2 attention block matches explicit biased Qwen2 reference math
    x_test = torch.randn(1, 5, 16)
    with torch.no_grad():
        y_shrf, _ = attn(x_test)
        q_ref = F.linear(x_test, hf_sd["model.layers.0.self_attn.q_proj.weight"], hf_sd["model.layers.0.self_attn.q_proj.bias"])
        k_ref = F.linear(x_test, hf_sd["model.layers.0.self_attn.k_proj.weight"], hf_sd["model.layers.0.self_attn.k_proj.bias"])
        v_ref = F.linear(x_test, hf_sd["model.layers.0.self_attn.v_proj.weight"], hf_sd["model.layers.0.self_attn.v_proj.bias"])
        q_ref = q_ref.view(1, 5, 4, 4).transpose(1, 2)
        k_ref = k_ref.view(1, 5, 2, 4).transpose(1, 2)
        v_ref = v_ref.view(1, 5, 2, 4).transpose(1, 2)
        pos = torch.arange(5).unsqueeze(0)
        q_ref, k_ref = attn.rope.apply(q_ref, k_ref, pos)
        att_ref = F.scaled_dot_product_attention(
            q_ref, k_ref.repeat_interleave(2, dim=1), v_ref.repeat_interleave(2, dim=1), is_causal=True,
        )
        y_ref = F.linear(att_ref.transpose(1, 2).flatten(-2), hf_sd["model.layers.0.self_attn.o_proj.weight"])
    torch.testing.assert_close(y_shrf, y_ref, atol=1e-5, rtol=1e-5)


def test_svd_warmstart_recovers_og_vg_product_when_og_top_in_null_vg():
    torch.manual_seed(333)
    d_model = 16
    m = 8
    d_v = 2

    # Construct O_g whose top-2 right singular vectors (scale 100.0) lie strictly in null(V_g),
    # while columns 2..3 (scale 1.0) map into active rows 2..3 of V_g.
    # Naive svd(O_g) picks columns 0..1 and produces O_hat @ V_hat == 0 (100% error)!
    u_orth, _ = torch.linalg.qr(torch.randn(d_model, m))
    v_orth, _ = torch.linalg.qr(torch.randn(d_model, m))
    og = u_orth[:, :2] * 100.0 @ torch.eye(2, m) + u_orth[:, 2:4] * 1.0 @ torch.eye(m)[2:4]
    vg = torch.zeros(m, d_model)
    vg[2:4] = v_orth[:, 2:4].T * 3.0  # rows 0..1 are zero -> null space covers O_g's top vectors!
    target_ov = og @ vg
    assert float(target_ov.norm()) > 1.0

    delta = SHRFDeltaLayer(
        SHRFDeltaConfig(
            d_model=d_model,
            sem_heads=1,
            assoc_heads=1,
            assoc_slots=2,
            r_key=4,
            d_value=d_v,
            use_short_conv=True,
            short_conv_size=4,
        )
    )
    src = {
        "attn.q_proj.weight": torch.randn(m, d_model),
        "attn.k_proj.weight": torch.randn(m, d_model),
        "attn.v_proj.weight": vg,
        "attn.o_proj.weight": og,
    }
    ok = _warmstart_delta_from_attention(delta, src, "attn")
    assert ok is True

    recovered_ov = delta.W_o.weight[:, :d_v] @ delta.sv.weight
    torch.testing.assert_close(recovered_ov, target_ov, atol=1e-4, rtol=1e-4)

    # Verify short_conv was initialized to causal identity [0, 0, 0, 1] with zero bias
    assert delta.short_conv is not None
    assert torch.equal(delta.short_conv.weight[:, :, :-1], torch.zeros_like(delta.short_conv.weight[:, :, :-1]))
    assert torch.equal(delta.short_conv.weight[:, :, -1], torch.ones_like(delta.short_conv.weight[:, :, -1]))
    assert torch.equal(delta.short_conv.bias, torch.zeros_like(delta.short_conv.bias))

    # Also verify _warmstart_delta_from_conv uses true O_g @ V_g SVD and causal identity short_conv
    delta_conv = SHRFDeltaLayer(
        SHRFDeltaConfig(
            d_model=d_model,
            sem_heads=1,
            assoc_heads=1,
            assoc_slots=2,
            r_key=4,
            d_value=d_v,
            use_short_conv=True,
            short_conv_size=3,
        )
    )
    # Build conv weights where out_proj top singular vectors are in null(x_proj)
    o_conv = u_orth[:, :2] * 50.0 @ torch.eye(2, d_model) + u_orth[:, 2:4] * 1.0 @ torch.eye(d_model)[2:4]
    x_proj = torch.zeros(d_model, d_model)
    x_proj[2:4] = v_orth[:, 2:4].T * 2.0
    in_w = torch.cat((torch.randn(d_model, d_model), torch.randn(d_model, d_model), x_proj), dim=0)
    assert _warmstart_delta_from_conv(delta_conv, {"c.in_proj.weight": in_w, "c.out_proj.weight": o_conv}, "c")
    torch.testing.assert_close(delta_conv.W_o.weight[:, :d_v] @ delta_conv.sv.weight, o_conv @ x_proj, atol=1e-4, rtol=1e-4)
    assert torch.equal(delta_conv.short_conv.weight[:, :, -1], torch.ones_like(delta_conv.short_conv.weight[:, :, -1]))
    assert torch.equal(delta_conv.short_conv.weight[:, :, :-1], torch.zeros_like(delta_conv.short_conv.weight[:, :, :-1]))


def test_distill_stage1_stage2_stage3_trains_local_episodic_ponder_and_left_pad_ce():
    torch.manual_seed(444)
    teacher = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=24, context=16,
        layer_types=["gqa", "gqa"], local_lags=0,
    ).eval()
    student = SHRFDecoder(
        vocab_size=32, width=16, layers=2, mlp_hidden=24, context=16,
        layer_types=["omega", "gqa"], local_lags=3, local_rank=8,
        episodic_retrieval=True, episodic_write_threshold=0.2,
        ponder_steps=2, ponder_aux_weight=0.05,
    )
    transplant_hf_weights(student, teacher.state_dict(), warmstart_delta=True)

    # 1. Stage 1 must unfreeze & train blk.local on replaced block 0, keep preserved block 1 frozen,
    #    and support an infinite lazy batch generator without hanging!
    w_loc_before = student.blocks[0].local.taps.detach().clone()
    w_red_before = student.blocks[0].local.reduce.weight.detach().clone()
    w_gqa_before = student.blocks[1].mem.q_proj.weight.detach().clone()

    def _infinite_gen():
        for _ in itertools.count():
            yield torch.randint(0, 32, (2, 10))

    r1 = distill_stage1_operator_alignment(teacher, student, _infinite_gen(), steps=3, lr=1e-2)
    assert r1["layers"] == 1.0 and r1["stage1_loss"] >= 0.0
    assert float((student.blocks[0].local.taps - w_loc_before).abs().max()) > 0.0
    assert float((student.blocks[0].local.reduce.weight - w_red_before).abs().max()) > 0.0
    assert torch.equal(student.blocks[1].mem.q_proj.weight, w_gqa_before)

    # 2. Stage 2 & Stage 3 must unfreeze & train episodic_bridge and ponder_* when train_all=False
    ep_out_before = student.episodic_bridge.ep_out.weight.detach().clone()
    ponder_proj_before = student.ponder_proj.weight.detach().clone()
    ponder_halt_before = student.ponder_halt.bias.detach().clone()

    batches = [torch.randint(0, 32, (2, 10)) for _ in range(2)]
    distill_stage2_hidden_alignment(teacher, student, batches, steps=3, lr=1e-2)
    assert float((student.episodic_bridge.ep_out.weight - ep_out_before).abs().max()) > 0.0
    assert float((student.ponder_proj.weight - ponder_proj_before).abs().max()) > 0.0
    assert float((student.ponder_halt.bias - ponder_halt_before).abs().max()) > 0.0

    ep_q_before = student.episodic_bridge.ep_q.weight.detach().clone()
    ponder_proj_s3 = student.ponder_proj.weight.detach().clone()
    distill_stage3_kl_logits(teacher, student, batches, steps=3, lr=1e-2, train_all=False)
    assert float((student.episodic_bridge.ep_q.weight - ep_q_before).abs().max()) > 0.0
    assert float((student.ponder_proj.weight - ponder_proj_s3).abs().max()) > 0.0

    # 3. Stage 3 left-padding CE mask: PAD position t-1 must NEVER supervise predicting real token t!
    torch.manual_seed(555)
    t_clean = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=24, context=16, layer_types=["gqa"]).eval()
    s_a = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=24, context=16, layer_types=["omega"])
    s_b = SHRFDecoder(vocab_size=32, width=16, layers=1, mlp_hidden=24, context=16, layer_types=["omega"])
    s_b.load_state_dict(s_a.state_dict())

    real_ids = torch.tensor([[3, 7, 11, 15, 19]], dtype=torch.long)
    pad_ids = torch.cat((torch.tensor([[1, 2, 4]], dtype=torch.long), real_ids), dim=1)
    pad_mask = torch.tensor([[False, False, False, True, True, True, True, True]], dtype=torch.bool)

    res_clean = distill_stage3_kl_logits(
        t_clean, s_a, [(real_ids, torch.ones_like(real_ids, dtype=torch.bool))],
        steps=1, lr=1e-2, ce_weight=1.0, temperature=1.0,
    )
    res_leftpad = distill_stage3_kl_logits(
        t_clean, s_b, [(pad_ids, pad_mask)],
        steps=1, lr=1e-2, ce_weight=1.0, temperature=1.0,
    )
    assert res_leftpad["stage3_loss"] == pytest.approx(res_clean["stage3_loss"], abs=1e-4, rel=1e-4)
    for pa, pb in zip(s_a.parameters(), s_b.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, atol=1e-4, rtol=1e-4)

    # 4. End-to-end distill_cross_architecture works with a finite single-use generator
    short_gen = (torch.randint(0, 32, (2, 8)) for _ in range(2))
    metrics = distill_cross_architecture(
        teacher, student, short_gen,
        DistillationConfig(stage1_steps=3, stage2_steps=3, stage3_steps=3, lr_stage1=1e-3, lr_stage2=1e-3, lr_stage3=1e-3),
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())


def test_import_hf_model_omega_v2_counts_untrained_memory_layers(tmp_path):
    torch.manual_seed(666)
    src_dir = tmp_path / "hf_src"
    src_dir.mkdir()
    hf_cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 3,
        "intermediate_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "tie_word_embeddings": True,
    }
    (src_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    sd = {
        "model.embed_tokens.weight": torch.randn(32, 16) * 0.1,
        "model.norm.weight": torch.ones(16),
    }
    for i in range(3):
        sd[f"model.layers.{i}.input_layernorm.weight"] = torch.ones(16)
        sd[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.ones(16)
        sd[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(24, 16) * 0.1
        sd[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(24, 16) * 0.1
        sd[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(16, 24) * 0.1
        sd[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(16, 16) * 0.1
        sd[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(8, 16) * 0.1
        sd[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(8, 16) * 0.1
        sd[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(16, 16) * 0.1
    save_safetensors_file(sd, src_dir / "model.safetensors")

    out_dir = tmp_path / "shrf_v2_out"
    meta = convert_hf_model(
        str(src_dir),
        out_dir,
        layer_types="omega_v2",
        dtype_str="float32",
        verify_prompt="Hello SHRF!",
        use_safetensors=True,
    )
    assert meta["untrained_memory_layers"] == 3
    assert meta["smoke_logits_finite"] is True
    assert meta["skipped"] == []


def test_distill_hf_to_shrf_omega_hybrid_end_to_end(tmp_path, monkeypatch):
    import sys

    import experiments.distill_hf_to_shrf as distill_cli

    torch.manual_seed(777)
    t_cfg = shrf_from_hf_config({
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": "lfm3",
        "vocab_size": 260,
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
    }, layer_types="auto")
    teacher = SHRFForCausalLM(t_cfg).eval()
    teacher_dir = tmp_path / "teacher"
    teacher.save_pretrained(teacher_dir, use_safetensors=True)
    UniversalTokenizer().save_pretrained(teacher_dir)

    out_dir = tmp_path / "student_distilled"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "distill_hf_to_shrf.py",
            "--teacher", str(teacher_dir),
            "--output", str(out_dir),
            "--target-layers", "omega_hybrid",
            "--seq-len", "16",
            "--batch-size", "2",
            "--stage1-steps", "2",
            "--stage2-steps", "2",
            "--stage3-steps", "2",
            "--device", "cpu",
            "--dtype", "float32",
        ],
    )
    distill_cli.main()
    rep = json.loads((out_dir / "distill_report.json").read_text(encoding="utf-8"))
    assert rep["transplant"]["skipped"] == []
    assert rep["transplant"]["warmstarted_delta_layers"] == [2]
    reloaded = SHRFForCausalLM.from_pretrained(out_dir).eval()
    # Preserved gated_local (block 0) and swa (block 1) weights must match teacher exactly (not random!)
    torch.testing.assert_close(reloaded.model.blocks[0].mem.in_proj.weight, teacher.model.blocks[0].mem.in_proj.weight)
    torch.testing.assert_close(reloaded.model.blocks[0].mem.taps, teacher.model.blocks[0].mem.taps)
    torch.testing.assert_close(reloaded.model.blocks[1].mem.q_proj.weight, teacher.model.blocks[1].mem.q_proj.weight)
    torch.testing.assert_close(reloaded.model.blocks[1].mem.k_norm, teacher.model.blocks[1].mem.k_norm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_distill_cuda_streaming_and_cpu_batch_transfer():
    torch.manual_seed(888)
    teacher = SHRFDecoder(
        vocab_size=32, width=32, layers=4, mlp_hidden=48, context=32,
        layer_types=["gqa", "gqa", "gqa", "gqa"], local_lags=0,
    ).cuda().eval()
    student = SHRFDecoder(
        vocab_size=32, width=32, layers=4, mlp_hidden=48, context=32,
        layer_types=["omega", "omega", "omega", "gqa"], local_lags=2, local_rank=8,
        episodic_retrieval=True, ponder_steps=2,
    ).cuda()
    transplant_hf_weights(student, teacher.state_dict(), warmstart_delta=True)
    # Pass CPU batches via a lazy generator to verify automatic device transfer & CUDA streaming
    cpu_gen = ((torch.randint(0, 32, (2, 16)), torch.ones(2, 16, dtype=torch.bool)) for _ in range(3))
    metrics = distill_cross_architecture(
        teacher,
        student,
        cpu_gen,
        DistillationConfig(stage1_steps=2, stage2_steps=2, stage3_steps=2, lr_stage1=1e-3, lr_stage2=1e-3, lr_stage3=1e-3),
    )
    assert metrics["layers"] == 3.0
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())


