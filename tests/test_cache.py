from dataclasses import fields

import pytest
import torch

from shrf.cache import RecurrentCache
from shrf.config import SHRFConfig
from shrf.decoder import SHRFDecoder
from shrf.layer import SHRFLayer, SHRFState
from shrf.tape import IDTape


def _assert_states_close(actual: SHRFState, expected: SHRFState):
    for field in fields(SHRFState):
        if field.name == "tape":
            continue
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-9)
        else:
            assert left == right


def _assert_selected_rows(actual: SHRFState, expected: SHRFState, order):
    for field in fields(SHRFState):
        if field.name == "tape":
            continue
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, torch.Tensor):
            if right.ndim and right.shape[0] == expected.heap.shape[0]:
                right = right.index_select(0, torch.tensor(order, device=right.device))
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        else:
            assert left == right


@torch.inference_mode()
def test_rejected_speculative_suffix_restores_full_decoder_recompute():
    torch.manual_seed(101)
    layers = [SHRFLayer(SHRFConfig(
        d_model=4, n_trees=1, depth=2, r_key=2, d_value=3,
        sketch_rank=2, beam=1, chunk_size=3, context_lags=2, decay=.95, seed=index,
    )).double().eval() for index in range(2)]

    def decode(x, states=None):
        next_states = []
        for index, layer in enumerate(layers):
            x, state = layer(x, None if states is None else states[index])
            next_states.append(state)
        return x, next_states

    prefix = torch.randn(1, 3, 4, dtype=torch.float64)
    rejected = torch.randn(1, 2, 4, dtype=torch.float64)
    accepted = torch.randn(1, 3, 4, dtype=torch.float64)
    expected_output, expected_states = decode(torch.cat((prefix, accepted), dim=1))
    _, initial_states = decode(prefix)
    cache = RecurrentCache()
    for state in initial_states:
        cache.append(state)
    saved = cache.save_prefix()

    decode(rejected, cache.states)
    assert cache.states[0].count.item() == prefix.shape[1] + rejected.shape[1]
    cache.rollback(saved)
    assert cache.states[0].count.item() == prefix.shape[1]
    actual_output, _ = decode(accepted, cache.states)

    torch.testing.assert_close(actual_output, expected_output[:, prefix.shape[1]:], atol=1e-10, rtol=1e-9)
    for actual, expected in zip(cache.states, expected_states, strict=True):
        _assert_states_close(actual, expected)

    # A checkpoint is reusable and does not alias the cache restored from it.
    cache.restore_prefix(saved)
    assert cache.states[0].count.item() == prefix.shape[1]
    assert cache.states[0].heap.data_ptr() != saved.states[0].heap.data_ptr()


@torch.inference_mode()
def test_beam_reorder_duplicate_rows_remove_finished_and_mutations_are_independent():
    torch.manual_seed(102)
    layer = SHRFLayer(SHRFConfig(
        d_model=4, n_trees=1, depth=2, r_key=2, d_value=3,
        sketch_rank=2, beam=1, chunk_size=3, context_lags=2, decay=.95,
    )).double().eval()
    _, state = layer(torch.randn(2, 4, 4, dtype=torch.float64))
    source = RecurrentCache([state]).fork()
    beams = source.fork()

    order = [1, 1, 0, 1]
    beams.reorder(order)
    _assert_selected_rows(beams[0], source[0], order)
    assert beams[0].count.tolist() == [4, 4, 4, 4]

    # Repeated beam entries must not alias each other inside the new heap.
    beams[0].heap[0].add_(3)
    torch.testing.assert_close(beams[0].heap[1], source[0].heap[1])
    torch.testing.assert_close(beams[0].heap[3], source[0].heap[1])
    torch.testing.assert_close(source[0].heap[1], state.heap[1])

    kept = beams.fork().remove_finished(torch.tensor([False, True, False, True]))
    torch.testing.assert_close(kept[0].heap[0], beams[0].heap[0])
    torch.testing.assert_close(kept[0].heap[1], beams[0].heap[2])
    assert kept[0].count.tolist() == [4, 4]
    kept.remove_finished([0])
    assert kept[0].count.tolist() == [4]
    assert beams[0].heap.shape[0] == 4


@torch.inference_mode()
def test_fork_and_snapshot_do_not_share_mutable_tensors():
    torch.manual_seed(103)
    layer = SHRFLayer(SHRFConfig(
        d_model=4, n_trees=1, depth=2, r_key=2, d_value=3,
        context_lags=2, decay=.9, chunk_size=2,
    )).double().eval()
    prefix = torch.randn(1, 3, 4, dtype=torch.float64)
    suffix = torch.randn(1, 2, 4, dtype=torch.float64)
    _, initial = layer(prefix)
    cache = RecurrentCache(initial)
    branch = cache.fork()
    checkpoint = cache.snapshot()
    expected = checkpoint.fork()

    for field in fields(SHRFState):
        value = getattr(cache[0], field.name)
        if isinstance(value, torch.Tensor) and value.numel():
            assert value.data_ptr() != getattr(branch[0], field.name).data_ptr()
            assert value.data_ptr() != getattr(checkpoint[0], field.name).data_ptr()

    layer(suffix, cache[0])
    _assert_states_close(branch[0], expected[0])
    _assert_states_close(checkpoint[0], expected[0])
    original_heap = branch[0].heap.clone()
    cache_heap = cache[0].heap.clone()
    branch[0].heap.add_(5)
    torch.testing.assert_close(cache[0].heap, cache_heap)
    torch.testing.assert_close(branch[0].heap, original_heap + 5)
    _assert_states_close(checkpoint[0], expected[0])


@torch.inference_mode()
def test_tape_forks_restore_and_reordered_beams_have_independent_archives(tmp_path):
    torch.manual_seed(104)
    layer = SHRFLayer(SHRFConfig(
        d_model=4, n_trees=1, depth=1, r_key=2, d_value=3,
        beam=1, write_lag=0, chunk_size=4,
    )).double().eval()
    prefix = torch.randn(2, 3, 4, dtype=torch.float64)
    suffix = torch.randn(2, 2, 4, dtype=torch.float64)
    alternate = torch.randn(2, 2, 4, dtype=torch.float64)

    with IDTape(tmp_path / "reference.sqlite", checkpoint_mode="reference") as tape:
        state = layer.init_state(2, dtype=torch.float64, tape=tape)
        layer(prefix, state)
        cache = RecurrentCache(state)
        saved = cache.save_prefix()
        branch = cache.fork().reorder([1, 1, 0])
        try:
            # Reference checkpoint mode must not make a fork write to the source DB.
            assert branch[0].tape.path == ":memory:"
            assert branch[0].tape is not tape
            recovered = branch[0].tape.recover_time(0, 3, batch=0)
            torch.testing.assert_close(recovered.value, layer.W_v(prefix[1]))
            recovered = branch[0].tape.recover_time(0, 3, batch=2)
            torch.testing.assert_close(recovered.value, layer.W_v(prefix[0]))

            layer(alternate, cache[0])
            # Restoring the pristine prefix must discard the alternate writes;
            # neither saved nor restored branches may use the source file DB.
            cache.restore(saved).rollback(saved)
            assert saved[0].tape.path == ":memory:"
            assert cache[0].tape.path == ":memory:"
            layer(suffix, cache[0])
            assert saved[0].tape.recover_time(0, 6).time.tolist() == [0, 1, 2]
            assert cache[0].tape.recover_time(0, 6).time.tolist() == [0, 1, 2, 3, 4]

            # Duplicated tape batches can also diverge without conflicts.
            expanded = branch.fork()
            try:
                expanded_suffix = torch.randn(3, 1, 4, dtype=torch.float64)
                layer(expanded_suffix, expanded[0])
                for batch in range(3):
                    assert expanded[0].tape.recover_time(3, 4, batch=batch) is not None
                assert branch[0].tape.recover_time(3, 4, batch=0) is None
            finally:
                expanded[0].tape.close()
        finally:
            saved[0].tape.close()
            branch[0].tape.close()


def test_cache_validates_batch_indices_before_mutating():
    state = SHRFState(
        heap=torch.zeros(2, 1, 1, 1), extra=torch.zeros(2, 1, 0, 0),
        leaf_slots=torch.empty(0, dtype=torch.long), previous_key=torch.zeros(2, 1, 1),
        count=torch.arange(2), route_version=0,
    )
    cache = RecurrentCache(state)
    with pytest.raises(IndexError):
        cache.reorder([0, 2])
    assert cache[0].count.tolist() == [0, 1]
    with pytest.raises(ValueError):
        cache.remove_finished([True])
    assert cache[0].count.tolist() == [0, 1]
    with pytest.raises(IndexError):
        cache.remove_finished([-1])
    assert cache[0].count.tolist() == [0, 1]


@torch.inference_mode()
def test_decoder_cache_keeps_local_history_through_reorder_and_rollback():
    torch.manual_seed(105)
    config = SHRFConfig(d_model=8, n_trees=1, depth=1, r_key=2, d_value=3,
                        chunk_size=2, context_lags=1)
    model = SHRFDecoder(vocab_size=12, width=8, layers=2, mlp_hidden=12,
                        cfg=config, local_lags=2, local_rank=3).double().eval()
    for block in model.blocks:
        block.local.taps.normal_()
    prefix = torch.tensor([[1, 2, 3], [4, 5, 6]])
    suffix = torch.tensor([[7, 8], [9, 10], [1, 2]])
    order = [1, 1, 0]
    _, states, _ = model(prefix)
    cache = RecurrentCache(states).reorder(order)
    saved = cache.snapshot()
    model(torch.zeros((3, 2), dtype=torch.long), cache)
    cache.rollback(saved)
    first, _, _ = model(suffix[:, :1], cache)
    second, _, _ = model(suffix[:, 1:], cache)
    expected, expected_states, _ = model(torch.cat((prefix[order], suffix), dim=1))
    torch.testing.assert_close(torch.cat((first, second), dim=1), expected[:, -2:])
    for (memory, history), (expected_memory, expected_history) in zip(cache, expected_states, strict=True):
        _assert_states_close(memory, expected_memory)
        torch.testing.assert_close(history, expected_history)
    for (memory, _), (_, original_history) in zip(saved, states, strict=True):
        assert memory.count.tolist() == [3, 3, 3]
        assert original_history.shape[0] == 2
