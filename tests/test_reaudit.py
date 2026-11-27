from io import BytesIO
from unittest.mock import patch

import pytest
import torch

from experiments.language import TinyDecoder, TopicCorpus
from experiments.long_context import LongContextProbe
from experiments.train_100m import export_weights, publish_best_checkpoint
from shrf import IDTape, RecurrentCache, SHRFConfig, SHRFDecoder, SHRFLayer
from shrf._stream import stream_transaction


def config(**changes):
    defaults = {"d_model": 8, "n_trees": 1, "depth": 1, "r_key": 2, "d_value": 2, "sketch_rank": 2, "write_lag": 0}
    return SHRFConfig(**(defaults | changes))


@torch.no_grad()
def test_branch_binding_follows_cache_forks_and_reorder():
    model = SHRFDecoder(vocab_size=12, width=8, layers=2, mlp_hidden=12, cfg=config())
    _, prefix = model.prefill(torch.tensor([[1, 2], [3, 4]]))
    first = prefix.fork()
    reverse = prefix.fork().reorder([1, 0])
    ids = torch.tensor([[5], [6]])
    for mixed in ([first[0], reverse[1]], [prefix[0], first[1]]):
        with pytest.raises(ValueError, match="different decoder streams"):
            model(ids, RecurrentCache(mixed))
    with pytest.raises(ValueError, match="boolean mask"):
        prefix.remove_finished(torch.empty(0, dtype=torch.bool))
    with pytest.raises(ValueError, match="one-dimensional"):
        prefix.remove_finished(torch.zeros((2, 1), dtype=torch.bool))
    model.prefill(ids, reverse)
    assert reverse[0][0].count.tolist() == [3, 3]


@torch.no_grad()
def test_reference_archive_fork_excludes_future_rows(tmp_path):
    layer = SHRFLayer(config())
    tokens = torch.randn(1, 4, 8)
    with IDTape(tmp_path / "tape.db", checkpoint_mode="reference") as tape:
        state = layer.init_state(1, tape=tape)
        layer(tokens[:, :2], state)
        stream = BytesIO()
        torch.save(state, stream)
        layer(tokens[:, 2:], state)
        stream.seek(0)
        restored = torch.load(stream, weights_only=False)
        with restored.tape:
            branch = RecurrentCache(restored).reorder([0, 0])
            with branch[0].tape as copied:
                for row in range(2):
                    assert copied.recover_time(0, 6, batch=row).time.tolist() == [0, 1]
                alternate = (-tokens[:, 2:]).expand(2, -1, -1)
                layer(alternate, branch[0])
                assert copied.recover_time(0, 6, batch=0).time.tolist() == [0, 1, 2, 3]
                torch.testing.assert_close(copied.recover_time(2, 4).value, layer.W_v(-tokens[0, 2:]))
            assert tape.recover_time(0, 6).time.tolist() == [0, 1, 2, 3]


@torch.no_grad()
def test_input_validation_precedes_rounding_and_counter_checks_respect_mask():
    layer = SHRFLayer(config(decay=.9))
    x = torch.randn(2, 2, 8)
    state = layer.init_state(2)
    invalid_weights = (torch.full((2, 2), 1. + 1e-9, dtype=torch.float64),
                       torch.full((2, 2), .5 + .2j))
    for weights in invalid_weights:
        with pytest.raises(ValueError, match="write_weight"):
            layer(x, state, write_weight=weights)
    assert state.count.tolist() == [0, 0]
    maximum = torch.iinfo(torch.long).max
    state.count[0] = maximum
    with pytest.raises(ValueError, match="int64 range"):
        layer(x, state)
    assert state.count.tolist() == [maximum, 0]
    layer(x, state, valid_mask=torch.tensor([[False, False], [True, True]]))
    assert state.count.tolist() == [maximum, 2]


@torch.no_grad()
def test_nonfinite_outputs_roll_back_state_and_archive():
    layer = SHRFLayer(config())
    layer.W_v.weight.fill_(1.)
    layer.W_o.weight.fill_(torch.finfo(torch.float32).max)
    with IDTape() as tape:
        state = layer.init_state(1, tape=tape)
        with pytest.raises(ValueError, match="non-finite output"):
            layer(torch.full((1, 2, 8), 3.), state)
        assert state.count.tolist() == [0]
        assert state.heap.count_nonzero() == 0
        assert tape.recover_time(0, 2) is None


def test_rollback_journal_keeps_entry_row_once_across_repeated_writes():
    tensor = torch.arange(12.).reshape(4, 3)
    before = tensor.clone()
    with pytest.raises(RuntimeError, match="abort"):
        with stream_transaction() as tx:
            for indices in (torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([0, 1, 2, 3])):
                tx.remember_rows(tensor.view(4, 3), indices)
                tensor[indices] += 99
            assert sum(rows.numel() for _, rows, _ in tx.rows) == 4
            raise RuntimeError("abort")
    torch.testing.assert_close(tensor, before)


@torch.no_grad()
def test_failed_second_depth_calibration_does_not_change_live_layer():
    torch.manual_seed(415)
    layer = SHRFLayer(config(depth=2))
    keys = torch.randn(80, 1, 2)
    values = keys[:, 0].square()
    dirs, theta = layer.routing.dirs.clone(), layer.routing.theta.clone()
    state = layer.init_state(1)
    eigen = torch.linalg.eigh
    calls = 0

    def fail_after_root(matrix):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("solver interrupted")
        return eigen(matrix)

    with patch("torch.linalg.eigh", side_effect=fail_after_root):
        with pytest.raises(RuntimeError, match="solver interrupted"):
            layer.refine_directions(keys, values, min_support=4)
    torch.testing.assert_close(layer.routing.dirs, dirs, rtol=0, atol=0)
    torch.testing.assert_close(layer.routing.theta, theta, rtol=0, atol=0)
    layer(torch.zeros(1, 1, 8), state)


@torch.no_grad()
def test_snapshot_rejects_same_weights_with_different_normalization():
    model = SHRFDecoder(vocab_size=12, width=8, layers=1, mlp_hidden=12, cfg=config())
    _, cache = model.prefill(torch.tensor([[1, 2]]))
    checkpoint = model.snapshot_stream(cache)
    model.final.eps = .01
    with pytest.raises(ValueError, match="different model weights or configuration"):
        model.restore_stream(checkpoint)
    with pytest.raises(ValueError, match="different decoder weights"):
        model.prefill(torch.tensor([[3]]), cache)


def test_invalid_ffn_warmstart_leaves_all_target_weights_intact():
    current = SHRFDecoder(vocab_size=12, width=8, layers=1, mlp_hidden=16, cfg=config())
    donor = SHRFDecoder(vocab_size=12, width=8, layers=1, mlp_hidden=12, cfg=config())
    original = {key: value.clone() for key, value in current.state_dict().items()}
    weights = donor.state_dict()
    weights["final.weight"] = torch.zeros(9)
    with pytest.raises(ValueError, match="incompatible non-FFN"):
        current.load_wider_ffn(weights)
    for name, expected in original.items():
        torch.testing.assert_close(current.state_dict()[name], expected, rtol=0, atol=0)


def test_best_checkpoint_reconciliation_preserves_valid_backup(tmp_path):
    destination = tmp_path / "best.pt"
    backup = tmp_path / "best.previous.pt"
    pending = tmp_path / "best.pending.pt"
    model = {"weight": torch.ones(64, 64) * 70000.}
    metadata = {"run_id": "this-run"}
    export_weights(backup, model, metadata, [], 2)
    destination.write_bytes(b"incomplete file")
    export_weights(pending, model, metadata, [], 3)
    publish_best_checkpoint(tmp_path, {"best_validation": {"step": 3}, "metadata": metadata})
    assert torch.load(backup, weights_only=True)["step"] == 2
    assert torch.load(destination, weights_only=True)["model"]["weight"].dtype == torch.float32
    with pytest.raises(RuntimeError, match="unavailable"):
        publish_best_checkpoint(tmp_path, {"best_validation": {"step": 3}, "metadata": {"run_id": "other"}})


def test_context_probe_scores_same_targets_and_measures_cache_growth():
    probe = LongContextProbe(TopicCorpus(8, "validation"), [0, 11], 4, 4, 2, 3, "cpu")
    model = TinyDecoder("gqa", 8, 1, 3)
    rows = probe(model)
    assert rows["0"]["scored_bytes"] == rows["11"]["scored_bytes"] == 16
    assert rows["11"]["max_state_bytes"] > rows["0"]["max_state_bytes"]
    ids = probe.windows.long()
    scores, _, _ = model(ids[:, :-1])
    direct = torch.nn.functional.cross_entropy(scores[:, -4:].flatten(0, 1), ids[:, -4:].flatten())
    assert rows["11"]["bits_per_byte"] == pytest.approx(direct.item() / torch.log(torch.tensor(2.)).item())
