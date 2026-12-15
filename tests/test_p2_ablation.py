"""Unit, anti-leakage, diagnostic, and CPU smoke tests for experiments/ablation_v3.py."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from experiments.ablation_v3 import (
    ARCHITECTURES,
    BENCHMARKS,
    CODE_EOS,
    CODE_VOCAB_SIZE,
    COPY_COLON,
    COPY_CUE_OFFSET,
    COPY_CUE_VOCAB,
    COPY_ENTRY_SEP,
    COPY_QUERY,
    COPY_VAL_OFFSET,
    COPY_VAL_VOCAB,
    NIAH_KEY_OFFSET,
    NIAH_KEY_VOCAB,
    NIAH_NOISE_OFFSET,
    NIAH_NOISE_VOCAB,
    NIAH_QUERY,
    NIAH_SEP0,
    NIAH_SEP1,
    NIAH_VAL_OFFSET,
    NIAH_VAL_VOCAB,
    ST_OP_OFFSET,
    ST_STATE_OFFSET,
    ST_TASK_MOD2,
    ST_TASK_MOD4,
    StdlibCodeCorpus,
    build_model_config,
    format_comparison_table,
    generate_multi_niah_batch,
    generate_phonebook_copy_batch,
    generate_state_tracking_batch,
    hybrid_layer_types,
    main,
    match_intermediate_sizes,
    measure_router_entropy,
    run_ablation_suite,
)
from shrf.delta import SHRFDeltaLayer
from shrf.hf import SHRFForCausalLM


def test_architecture_configs_and_parameter_matching():
    ffns, counts = match_intermediate_sizes(
        ARCHITECTURES, vocab_size=CODE_VOCAB_SIZE, width=128, layers=4,
    )
    assert set(ffns.keys()) == set(ARCHITECTURES)
    assert set(counts.keys()) == set(ARCHITECTURES)
    # Parameter counts matched within one SwiGLU unit increment (3 * d * L)
    max_spread = 3 * 128 * 4
    assert max(counts.values()) - min(counts.values()) <= max_spread

    # Verify explicit omega_v2 vs omega_v3 vs hybrid_v3 configs
    cfg_v2 = build_model_config("omega_v2", vocab_size=64, width=128, layers=4, intermediate_size=ffns["omega_v2"])
    m_v2 = SHRFForCausalLM(cfg_v2)
    d_v2 = m_v2.model.blocks[0].mem.cfg
    assert d_v2.r_key == 12 and d_v2.d_value == 16
    assert d_v2.assoc_slots == 16 and d_v2.assoc_top_k == 2
    assert d_v2.write_lag == 1 and d_v2.beta_scale == 1.0 and d_v2.prior_surprise is False

    cfg_v3 = build_model_config("omega_v3", vocab_size=64, width=128, layers=4, intermediate_size=ffns["omega_v3"])
    m_v3 = SHRFForCausalLM(cfg_v3)
    d_v3 = m_v3.model.blocks[0].mem.cfg
    assert d_v3.r_key == 32 and d_v3.d_value == 32
    assert d_v3.assoc_slots == 4 and d_v3.assoc_top_k == 2
    assert d_v3.write_lag == 0 and d_v3.beta_scale == 2.0 and d_v3.prior_surprise is True
    assert d_v3.use_rope is True and d_v3.use_short_conv is True
    assert d_v3.use_output_norm is True and d_v3.use_output_gate is True

    cfg_hyb = build_model_config("hybrid_v3", vocab_size=64, width=128, layers=4, intermediate_size=ffns["hybrid_v3"])
    assert cfg_hyb.resolved_layer_types() == ("omega", "omega", "omega", "gqa")
    assert hybrid_layer_types(4) == ["omega", "omega", "omega", "gqa"]
    m_hyb = SHRFForCausalLM(cfg_hyb)
    assert isinstance(m_hyb.model.blocks[0].mem, SHRFDeltaLayer)
    assert m_hyb.model.blocks[0].mem.cfg.beta_scale == 2.0
    assert not isinstance(m_hyb.model.blocks[3].mem, SHRFDeltaLayer)


def test_state_tracking_generator_exactness_extrapolation_and_no_leakage():
    rng_tr = torch.Generator().manual_seed(11)
    rng_ev = torch.Generator().manual_seed(22)

    for mode, modulus, expected_prefix in (("mod2", 2, ST_TASK_MOD2), ("mod4", 4, ST_TASK_MOD4)):
        for seq_len in (64, 128):
            inp, tgt, mask, meta = generate_state_tracking_batch(
                16, seq_len, mode=mode, split="eval", rng=rng_ev,
            )
            assert inp.shape == (16, seq_len + 1)
            assert tgt.shape == (16, seq_len + 1)
            assert mask.shape == (16, seq_len + 1)
            assert (inp[:, 0] == expected_prefix).all()
            assert (tgt[:, 0] == -100).all()
            assert not mask[:, 0].any() and mask[:, 1:].all()
            # No state tokens leaked into input_ids
            assert (inp[:, 1:] >= ST_OP_OFFSET).all()
            assert (inp[:, 1:] < ST_OP_OFFSET + modulus).all()
            assert (inp < ST_STATE_OFFSET).all()
            # Exact causal cumulative sum mod M at every step 1..seq_len
            ops = inp[:, 1:] - ST_OP_OFFSET
            expected_states = (ops.cumsum(dim=1) % modulus) + ST_STATE_OFFSET
            assert torch.equal(tgt[:, 1:], expected_states)
            assert bool(meta["is_mod4"].all()) == (mode == "mod4")

    # Zero data leakage: train and eval sequences must be strictly disjoint even at short length
    tr_inp, _, _, _ = generate_state_tracking_batch(128, 12, mode="mod2", split="train", rng=rng_tr)
    ev_inp, _, _, _ = generate_state_tracking_batch(128, 12, mode="mod2", split="eval", rng=rng_ev)
    tr_set = {tuple(row.tolist()) for row in tr_inp}
    ev_set = {tuple(row.tolist()) for row in ev_inp}
    assert tr_set.isdisjoint(ev_set)


@pytest.mark.parametrize("ctx_len", [256, 512])
def test_multi_niah_generator_structure_and_no_leakage(ctx_len: int):
    rng_tr = torch.Generator().manual_seed(33)
    rng_ev = torch.Generator().manual_seed(44)
    inp_tr, tgt_tr, mask_tr, meta_tr = generate_multi_niah_batch(
        16, ctx_len=ctx_len, n_queries=3, split="train", rng=rng_tr,
    )
    inp_ev, tgt_ev, mask_ev, meta_ev = generate_multi_niah_batch(
        16, ctx_len=ctx_len, n_queries=1, split="eval", rng=rng_ev,
    )

    # Check 3-query training batch alignment (9 supervised value tokens per row)
    assert inp_tr.shape == (16, ctx_len)
    assert int(mask_tr.sum().item()) == 16 * 9
    assert (tgt_tr[~mask_tr] == -100).all()

    # Check 1-query eval batch structure in detail
    assert inp_ev.shape == (16, ctx_len)
    assert tgt_ev.shape == (16, ctx_len)
    assert int(mask_ev.sum().item()) == 16 * 3
    assert mask_ev[:, -3:].all() and not mask_ev[:, :-3].any()
    assert (tgt_ev[:, :-3] == -100).all()

    # Query suffix: [QUERY, qK0, qK1, qK2, SEP0, SEP1, qV0, qV1]
    assert (inp_ev[:, -8] == NIAH_QUERY).all()
    assert torch.equal(inp_ev[:, -7:-4], meta_ev["query_keys"])
    assert (inp_ev[:, -4] == NIAH_SEP0).all() and (inp_ev[:, -3] == NIAH_SEP1).all()
    assert torch.equal(inp_ev[:, -2:], meta_ev["query_values"][:, :2])
    assert torch.equal(tgt_ev[:, -3:], meta_ev["query_values"])

    # All 3 needles exist verbatim at non-overlapping positions with 3-tok K + 2-tok SEP + 3-tok V
    starts = meta_ev["needle_starts"]
    keys = meta_ev["needle_keys"]
    for b in range(16):
        st_sorted = sorted(starts[b].tolist())
        assert st_sorted[1] - st_sorted[0] >= 8
        assert st_sorted[2] - st_sorted[1] >= 8
        assert st_sorted[2] + 8 <= ctx_len - 8

        distinct_keys = {tuple(keys[b, j].tolist()) for j in range(3)}
        assert len(distinct_keys) == 3

        kv_map = {}
        for j in range(3):
            pos = int(starts[b, j].item())
            seg = inp_ev[b, pos : pos + 8]
            assert torch.equal(seg[:3], keys[b, j])
            assert int(seg[3].item()) == NIAH_SEP0 and int(seg[4].item()) == NIAH_SEP1
            assert (seg[5:] >= NIAH_VAL_OFFSET).all() and (seg[5:] < NIAH_VAL_OFFSET + NIAH_VAL_VOCAB).all()
            kv_map[tuple(seg[:3].tolist())] = tuple(seg[5:].tolist())
        qk = tuple(meta_ev["query_keys"][b].tolist())
        qv = tuple(meta_ev["query_values"][b].tolist())
        assert kv_map[qk] == qv

    assert (keys >= NIAH_KEY_OFFSET).all() and (keys < NIAH_KEY_OFFSET + NIAH_KEY_VOCAB).all()
    assert (inp_ev < NIAH_NOISE_OFFSET + NIAH_NOISE_VOCAB).all()

    # Zero leakage: train and eval 3-token key sets are strictly disjoint
    tr_keys = {tuple(k.tolist()) for k in meta_tr["needle_keys"].reshape(-1, 3)}
    ev_keys = {tuple(k.tolist()) for k in meta_ev["needle_keys"].reshape(-1, 3)}
    assert tr_keys.isdisjoint(ev_keys)


def test_stdlib_code_corpus_disjoint_split_and_alignment():
    corpus = StdlibCodeCorpus.load(max_files=30)
    assert len(corpus.train_files) >= 10
    assert len(corpus.val_files) >= 2
    assert corpus.train_hashes.isdisjoint(corpus.val_hashes)
    assert set(corpus.train_files).isdisjoint(set(corpus.val_files))
    assert int((corpus.train_tokens == CODE_EOS).sum().item()) == len(corpus.train_files)
    assert int((corpus.val_tokens == CODE_EOS).sum().item()) == len(corpus.val_files)
    assert int(corpus.train_tokens.min().item()) >= 0
    assert int(corpus.train_tokens.max().item()) < CODE_VOCAB_SIZE

    rng = torch.Generator().manual_seed(7)
    tr_in, tr_tgt = corpus.sample_train_batch(4, 64, rng, "cpu")
    assert tr_in.shape == (4, 64) and tr_tgt.shape == (4, 64)
    assert torch.equal(tr_in[:, 1:], tr_tgt[:, :-1])

    val_batches = corpus.val_batches(batch_size=4, seq_len=64, max_chunks=8, device="cpu")
    assert len(val_batches) == 2
    for vin, vtgt in val_batches:
        assert torch.equal(vin[:, 1:], vtgt[:, :-1])


def test_phonebook_copy_generator_structure_and_no_leakage():
    rng_tr = torch.Generator().manual_seed(55)
    rng_ev = torch.Generator().manual_seed(66)
    inp_tr, tgt_tr, mask_tr, meta_tr = generate_phonebook_copy_batch(
        16, n_entries=4, payload_len=6, n_queries=3, split="train", rng=rng_tr,
    )
    inp_ev, tgt_ev, mask_ev, meta_ev = generate_phonebook_copy_batch(
        16, n_entries=4, payload_len=6, n_queries=1, split="eval", rng=rng_ev,
    )

    # Multi-query train batch check (3 queries * 6 tokens = 18 supervised tokens)
    assert inp_tr.shape == (16, 4 * 10 + 3 * 10 - 1)
    assert int(mask_tr.sum().item()) == 16 * 18
    assert (tgt_tr[~mask_tr] == -100).all()

    # Single-query eval batch check
    assert inp_ev.shape == (16, 4 * 10 + 9)
    assert int(mask_ev.sum().item()) == 16 * 6
    assert mask_ev[:, -6:].all() and not mask_ev[:, :-6].any()
    assert (tgt_ev[:, :-6] == -100).all()
    assert torch.equal(tgt_ev[:, -6:], meta_ev["query_payloads"])
    assert meta_ev["prompt_len"] == 4 * 10 + 4

    q_start = 4 * 10
    assert (inp_ev[:, q_start] == COPY_QUERY).all()
    assert torch.equal(inp_ev[:, q_start + 1 : q_start + 3], meta_ev["query_cues"])
    assert (inp_ev[:, q_start + 3] == COPY_COLON).all()
    assert torch.equal(inp_ev[:, q_start + 4 :], meta_ev["query_payloads"][:, :5])

    for b in range(16):
        q_cue = tuple(meta_ev["query_cues"][b].tolist())
        q_pay = tuple(meta_ev["query_payloads"][b].tolist())
        found = {}
        for e in range(4):
            seg = inp_ev[b, e * 10 : (e + 1) * 10]
            assert int(seg[0].item()) == COPY_ENTRY_SEP
            assert int(seg[3].item()) == COPY_COLON
            cue = (int(seg[1].item()), int(seg[2].item()))
            pay = tuple(seg[4:].tolist())
            assert COPY_CUE_OFFSET <= cue[0] < COPY_CUE_OFFSET + COPY_CUE_VOCAB
            assert COPY_CUE_OFFSET <= cue[1] < COPY_CUE_OFFSET + COPY_CUE_VOCAB
            assert all(COPY_VAL_OFFSET <= v < COPY_VAL_OFFSET + COPY_VAL_VOCAB for v in pay)
            found[cue] = pay
        assert len(found) == 4
        assert found[q_cue] == q_pay

    # Zero leakage: train and eval 2-token cue pools are strictly disjoint
    tr_cues = {tuple(c.tolist()) for c in meta_tr["entry_cues"].reshape(-1, 2)}
    ev_cues = {tuple(c.tolist()) for c in meta_ev["entry_cues"].reshape(-1, 2)}
    assert tr_cues.isdisjoint(ev_cues)


def test_router_entropy_diagnostic_uniform_collapsed_and_gqa():
    torch.manual_seed(99)
    batches = [torch.randint(0, 64, (4, 24)), torch.randint(0, 64, (4, 24))]

    # Pure GQA -> None
    gqa_cfg = build_model_config("gqa", vocab_size=64, width=32, layers=2, intermediate_size=64)
    gqa_model = SHRFForCausalLM(gqa_cfg)
    assert measure_router_entropy(gqa_model, batches, "cpu") is None

    # Omega-v3 fresh init -> balanced high entropy, 0 dead slots, clean hook removal
    v3_cfg = build_model_config("omega_v3", vocab_size=64, width=64, layers=2, intermediate_size=96)
    v3_model = SHRFForCausalLM(v3_cfg)
    stats_init = measure_router_entropy(v3_model, batches, "cpu")
    assert stats_init is not None
    assert len(stats_init["per_layer"]) == 2
    assert 0.5 < stats_init["mean_norm_entropy"] <= 1.0001
    assert stats_init["dead_slots"] == 0
    for mod in v3_model.modules():
        assert len(mod._forward_pre_hooks) == 0

    # Artificially collapse routing onto slot 0 -> near-zero entropy, dead slots detected
    with torch.no_grad():
        for mod in v3_model.modules():
            if isinstance(mod, SHRFDeltaLayer):
                mod.a_rbias.zero_()
                mod.a_rbias[..., 0] = 50.0
    stats_col = measure_router_entropy(v3_model, batches, "cpu")
    assert stats_col is not None
    assert stats_col["mean_norm_entropy"] < 0.05
    assert stats_col["max_slot_share"] > 0.99
    assert stats_col["dead_slot_frac"] >= 0.75 - 1e-6

    # Omega-v2 (write_lag=1) and hybrid_v3 (1 omega layer on 2L) work cleanly
    v2_cfg = build_model_config("omega_v2", vocab_size=64, width=32, layers=2, intermediate_size=64)
    stats_v2 = measure_router_entropy(SHRFForCausalLM(v2_cfg), batches, "cpu")
    assert stats_v2 is not None and len(stats_v2["per_layer"]) == 2

    hyb_cfg = build_model_config("hybrid_v3", vocab_size=64, width=32, layers=2, intermediate_size=64)
    stats_hyb = measure_router_entropy(SHRFForCausalLM(hyb_cfg), batches, "cpu")
    assert stats_hyb is not None and len(stats_hyb["per_layer"]) == 1


def test_ablation_v3_two_step_cpu_smoke(tmp_path: Path):
    out_file = tmp_path / "smoke_ablation.json"
    report = run_ablation_suite(
        device="cpu",
        models=ARCHITECTURES,
        benchmarks=BENCHMARKS,
        width=32,
        layers=2,
        seed=123,
        lr=3e-3,
        state_steps=2,
        niah_steps=2,
        code_steps=2,
        copy_steps=2,
        state_batch=4,
        niah_batch=4,
        code_batch=2,
        copy_batch=4,
        code_seq_len=32,
        niah_eval_lengths=(64, 96),
        state_train_len=16,
        state_extrap_len=32,
        eval_batches=2,
        val_chunks=4,
        output=out_file,
    )
    assert report["status"] == "complete"
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["status"] == "complete"
    for bname in BENCHMARKS:
        assert bname in loaded["benchmarks"]
        for arch in ARCHITECTURES:
            assert arch in loaded["benchmarks"][bname]["models"]

    code_models = loaded["benchmarks"]["code_lm"]["models"]
    assert code_models["gqa"]["router_entropy"] is None
    for arch in ("omega_v2", "omega_v3", "hybrid_v3"):
        re = code_models[arch]["router_entropy"]
        assert re is not None
        assert 0.0 <= re["mean_norm_entropy"] <= 1.0001
        assert math.isfinite(code_models[arch]["val_ppl"])
        assert math.isfinite(code_models[arch]["val_bpb"])

    table = format_comparison_table(loaded)
    for arch in ARCHITECTURES:
        assert f"`{arch}`" in table

    # CLI entrypoint smoke test (1 benchmark, 2 models, 2 steps)
    cli_out = tmp_path / "cli_smoke.json"
    cli_report = main([
        "--device", "cpu",
        "--quick",
        "--models", "gqa", "omega_v3",
        "--benchmarks", "state_tracking",
        "--width", "32",
        "--layers", "2",
        "--steps", "2",
        "--output", str(cli_out),
    ])
    assert cli_report["status"] == "complete"
    assert cli_out.exists()
