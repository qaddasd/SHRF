from io import BytesIO
from unittest.mock import patch

import pytest
import torch

from shrf import EpisodicTier, IDTape, SHRFConfig, SHRFDecoder, SHRFLayer
from shrf._snapshot import inspect_snapshot
from shrf.integration import RMSNorm


def decoder(**kwargs):
    cfg = SHRFConfig(d_model=8, n_trees=1, depth=2, r_key=2, d_value=3, sketch_rank=2,
                     context_lags=1, decay=.91, chunk_size=3, **kwargs)
    return SHRFDecoder(vocab_size=19, width=8, layers=2, mlp_hidden=12, context=3, cfg=cfg).eval()


def assert_same_cache(actual, expected):
    for (left, left_local), (right, right_local) in zip(actual, expected, strict=True):
        for name in ("heap", "extra", "heap_time", "extra_time", "previous_key", "count", "key_history"):
            torch.testing.assert_close(getattr(left, name), getattr(right, name), atol=0, rtol=0)
        torch.testing.assert_close(left_local, right_local, atol=0, rtol=0)


def test_rmsnorm_stays_finite_for_large_finite_inputs_and_gradients():
    x = torch.full((2, 8), 1e20, requires_grad=True)
    normalized = RMSNorm(8)(x)
    torch.testing.assert_close(normalized, torch.ones_like(x))
    normalized[:, 0].sum().backward()
    assert x.grad.isfinite().all()
    assert x.grad.count_nonzero() == x.numel()


@torch.no_grad()
@pytest.mark.parametrize("branch", ["local history", "hidden states"])
def test_nonfinite_decoder_branch_rolls_back_even_without_logits(branch):
    model = decoder()
    model.embed.weight.fill_(1.)
    block = model.blocks[-1]
    large = torch.finfo(torch.float32).max
    ids = torch.tensor([[1, 2]])
    if branch == "local history":
        block.local.reduce.weight.fill_(large)
        ids = ids[:, :1]
    else:
        block.mlp.w1.weight.fill_(large)
    with IDTape() as tape:
        cache = model.new_cache(1, tape=tape)
        before = cache.snapshot()
        with pytest.raises(ValueError, match="non-finite.*" + branch.split()[-1]):
            model(ids, cache, logits_to_keep=0)
        assert_same_cache(cache, before)
        assert tape.recover_time(0, 2) is None


def test_inference_parameters_invalidate_cache_after_mutation():
    with torch.inference_mode():
        model = decoder()
        assert model.embed.weight.is_inference()
        _, cache = model.prefill(torch.tensor([[1, 2]]))
        model.embed.weight.add_(1.)
        with pytest.raises(ValueError, match="different decoder weights"):
            model.prefill(torch.tensor([[3]]), cache)
        assert cache[0][0].count.tolist() == [2]


@torch.no_grad()
def test_snapshot_verifies_checksum_and_legacy_moment_invariants():
    model = decoder()
    _, cache = model.prefill(torch.tensor([[1, 2]]))
    checkpoint = model.snapshot_stream(cache)
    assert inspect_snapshot(checkpoint)["checksum_verified"]
    assert inspect_snapshot(checkpoint)["positions"] == [2]
    checkpoint["blocks"][0]["heap"][..., 0] = -1.
    with pytest.raises(ValueError, match="checksum"):
        model.restore_stream(checkpoint)
    checkpoint.pop("state_sha256")
    assert not inspect_snapshot(checkpoint)["checksum_verified"]
    with pytest.raises(ValueError, match="negative mass"):
        model.restore_stream(checkpoint)


@torch.no_grad()
@pytest.mark.parametrize("length", [1, 7])
def test_late_projection_failure_rolls_back_every_block_and_archive(length):
    model = decoder()
    ids = torch.arange(2 + length)[None]
    with IDTape() as tape:
        cache = model.new_cache(1, tape=tape)
        model(ids[:, :2], cache)
        before = cache.snapshot()
        original = model.final.forward
        calls = 0

        def fail_after_first_chunk(*args):
            nonlocal calls
            calls += 1
            if calls == (1 if length == 1 else 2):
                raise RuntimeError("final failed")
            return original(*args)

        with patch.object(model.final, "forward", side_effect=fail_after_first_chunk):
            with pytest.raises(RuntimeError, match="final failed"):
                model.prefill(ids[:, 2:], cache)
        assert_same_cache(cache, before)
        assert tape.recover_time(0, 100).time.tolist() == [1]
        logits, returned = model.prefill(ids[:, 2:], cache)
        expected, _ = model.prefill(ids[:, 2:], before)
        assert returned is cache
        torch.testing.assert_close(logits, expected)
        assert cache[0][0].count.tolist() == [2 + length]


@torch.no_grad()
def test_layer_does_not_update_from_outer_sqlite_transaction_or_stale_weights():
    model = decoder()
    layer = model.blocks[0].mem
    x = torch.rand(1, 3, 8)
    with IDTape() as tape:
        state = layer.init_state(1, tape=tape)
        tape.db.execute("BEGIN")
        with pytest.raises(RuntimeError, match="ownership"):
            layer(x, state)
        tape.db.rollback()
        assert state.count.tolist() == [0]
        assert tape.recover_time(0, 3) is None
        layer(x, state)
        foreign = decoder().blocks[0].mem
        with pytest.raises(ValueError, match="different SHRF layer"):
            foreign(x, state)
        layer.W_k.add_(1.)
        with pytest.raises(ValueError, match="parameters changed"):
            layer(x, state)
        assert state.count.tolist() == [3]


@torch.no_grad()
def test_padded_logits_and_portable_cross_instance_resume():
    torch.manual_seed(20)
    model = decoder(sketch_budget=2)
    ids = torch.randint(0, 19, (3, 8))
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0],
                         [0, 1, 0, 1, 1, 1, 0, 1],
                         [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    logits, cache = model.prefill(ids, valid_mask=mask, chunk_size=3)
    suffix_logits, _, _ = model(ids, valid_mask=mask, logits_to_keep=2)
    for row in range(2):
        expected, _, _ = model(ids[row, mask[row]][None], logits_to_keep=2)
        torch.testing.assert_close(logits[row], expected[0, -1:], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(suffix_logits[row], expected[0], atol=3e-6, rtol=3e-6)
    assert not logits[2].count_nonzero()
    assert not suffix_logits[2].count_nonzero()
    buffer = BytesIO()
    torch.save(model.snapshot_stream(cache), buffer)
    buffer.seek(0)
    payload = torch.load(buffer, weights_only=True)
    restored_model = decoder(sketch_budget=2)
    with pytest.raises(ValueError, match="different model"):
        restored_model.restore_stream(payload)
    restored_model.load_state_dict(model.state_dict())
    restored = restored_model.restore_stream(payload)
    assert_same_cache(restored, cache)
    suffix = torch.randint(0, 19, (3, 4))
    expected, _ = model.prefill(suffix, cache)
    actual, _, _ = restored_model(suffix, restored, return_last_logits=True)
    torch.testing.assert_close(actual, expected)
    restored_model.final.weight.add_(.01)
    with pytest.raises(ValueError, match="different decoder weights"):
        restored_model.prefill(suffix, restored)


@torch.no_grad()
def test_default_forward_continues_cache_produced_in_inference_mode():
    model = decoder()
    _, cache = model.prefill(torch.tensor([[1, 2, 3]]))
    assert cache[0][0].heap.is_inference()
    model(torch.tensor([[4]]), cache)
    assert cache[0][0].count.tolist() == [4]


@torch.no_grad()
def test_decoder_rejects_states_mixed_between_distinct_streams():
    model = decoder()
    _, first = model.prefill(torch.tensor([[1, 2]]))
    _, second = model.prefill(torch.tensor([[3, 4]]))
    with pytest.raises(ValueError, match="different decoder streams"):
        model(torch.tensor([[5]]), [first[0], second[1]])


def test_sketch_and_memory_limits_apply_before_allocating():
    layer = decoder(sketch_budget=0).blocks[0].mem
    state = layer.init_state(2)
    assert state.extra.shape[2] == 1
    assert not state.leaf_slots.count_nonzero()
    actual_bytes = sum(tensor.numel() * tensor.element_size() for tensor in vars(state).values()
                       if isinstance(tensor, torch.Tensor))
    assert actual_bytes < layer.state_bytes(2)
    limited = SHRFLayer(SHRFConfig(d_model=8, depth=10, max_state_bytes=2048))
    with patch("shrf.layer.torch.zeros", side_effect=AssertionError("allocated too soon")):
        with pytest.raises(ValueError, match="above max_state_bytes"):
            limited.init_state(2)


def test_revision_limit_reports_pruned_values_and_restores_counter():
    tier = EpisodicTier(2, revisions_per_key=2)
    key = torch.tensor([1])
    for version in range(5):
        result = tier.write(key, torch.tensor([version]))
    assert tier.revision_count == 2
    assert [episode.occurrence for episode in result.pruned] == [3]
    assert tier.query(key, occurrence=3) is None
    restored = EpisodicTier.restore(tier.snapshot())
    assert restored.write(key, torch.tensor([5])).written[0].occurrence == 6
    assert restored.revision_count == 2
