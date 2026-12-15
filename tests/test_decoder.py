from dataclasses import fields, replace

import pytest
import torch

from shrf.config import SHRFConfig
from shrf.decoder import SHRFDecoder


def assert_decoder_states_close(actual_states, expected_states):
    for actual, expected in zip(actual_states, expected_states, strict=True):
        actual_memory, actual_local = actual
        expected_memory, expected_local = expected
        for field in fields(actual_memory):
            actual_value = getattr(actual_memory, field.name)
            expected_value = getattr(expected_memory, field.name)
            if isinstance(actual_value, torch.Tensor):
                torch.testing.assert_close(actual_value, expected_value)
            else:
                assert actual_value == expected_value
        torch.testing.assert_close(actual_local, expected_local)


def test_ffn_expansion_preserves_logits_and_trains_new_output_columns():
    torch.manual_seed(37)
    source = SHRFDecoder(vocab_size=48, width=16, layers=2, mlp_hidden=32, context=6).double()
    student = SHRFDecoder(vocab_size=48, width=16, layers=2, mlp_hidden=48, context=6).double()
    student.load_wider_ffn(source.state_dict())
    ids = torch.randint(48, (1, 6))
    expected, _, _ = source(ids)
    actual, _, _ = student(ids)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert student.blocks[-1].mlp.w2.weight.grad[:, 32:].abs().sum() > 0


def test_vision_prefix_is_optional_and_keeps_causal_state():
    torch.manual_seed(11)
    text = SHRFDecoder(vocab_size=40, width=16, layers=1, mlp_hidden=32, context=128)
    vision = SHRFDecoder(vocab_size=40, width=16, layers=1, mlp_hidden=48, context=128, vision=True)
    vision.load_wider_ffn(text.state_dict())
    ids = torch.randint(40, (1, 5))
    pixels = torch.randn(1, 3, 128, 128)
    with torch.inference_mode():
        text.eval()
        vision.eval()
        torch.testing.assert_close(vision(ids)[0], text(ids)[0])
        full, _, _ = vision(ids, pixels=pixels)
        assert full.shape == (1, 5, 40)
        assert not torch.allclose(full, vision(ids, pixels=torch.zeros_like(pixels))[0])
        first, state, _ = vision(ids[:, :4], pixels=pixels)
        last, _, _ = vision(ids[:, 4:], state)
        torch.testing.assert_close(torch.cat((first, last), dim=1), full, atol=2e-5, rtol=2e-5)


def test_checkpointed_decoder_preserves_outputs_and_parameter_gradients():
    torch.manual_seed(31)
    model = SHRFDecoder(vocab_size=40, width=16, layers=2, mlp_hidden=32, context=6).double()
    ids = torch.randint(40, (2, 6))
    mask = torch.tensor([[1., 1., 1., 1., 0., 0.], [1., 1., 1., 1., 1., 1.]])
    expected, _, expected_aux = model(ids, write_weight=mask)
    (expected.square().mean() + expected_aux).backward()
    gradients = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)

    actual, states, actual_aux = model(ids, write_weight=mask, checkpoint_blocks=True)
    assert states is None
    (actual.square().mean() + actual_aux).backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_aux, expected_aux)
    for parameter, reference in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(parameter.grad, reference)


@torch.inference_mode()
def test_decoder_recurrent_stream_matches_parallel_forward():
    torch.manual_seed(23)
    model = SHRFDecoder(vocab_size=40, width=16, layers=2, mlp_hidden=32, context=6).double().eval()
    ids = torch.randint(40, (1, 7))
    expected, _, _ = model(ids)
    sequence = []
    states = None
    for column in ids.split(1, dim=1):
        logits, states, _ = model(column, states)
        sequence.append(logits)
    torch.testing.assert_close(torch.cat(sequence, dim=1), expected)


@torch.inference_mode()
def test_decoder_valid_mask_matches_unpadded_logits_state_and_continuation():
    torch.manual_seed(47)
    model = SHRFDecoder(vocab_size=40, width=16, layers=2, mlp_hidden=32,
                        context=3).double().eval()
    ids = torch.randint(40, (1, 8))
    valid = torch.tensor([[True] * 5 + [False] * 3])
    actual, padded_states, _ = model(ids, valid_mask=valid)
    expected, expected_states, _ = model(ids[:, :5])
    torch.testing.assert_close(actual[:, :5], expected)
    assert_decoder_states_close(padded_states, expected_states)

    suffix = torch.randint(40, (1, 2))
    continued, continued_states, _ = model(suffix, padded_states)
    reference, reference_states, _ = model(suffix, expected_states)
    torch.testing.assert_close(continued, reference)
    assert_decoder_states_close(continued_states, reference_states)


@torch.inference_mode()
def test_decoder_can_materialize_only_requested_suffix_logits():
    torch.manual_seed(53)
    model = SHRFDecoder(vocab_size=40, width=16, layers=1, mlp_hidden=32,
                        context=3).double().eval()
    ids = torch.randint(40, (2, 7))
    full, _, _ = model(ids)
    tail, states, _ = model(ids, logits_to_keep=3)
    assert tail.shape == (2, 3, 40)
    torch.testing.assert_close(tail, full[:, -3:])
    empty, empty_states, _ = model(ids, logits_to_keep=0)
    assert empty.shape == (2, 0, 40)
    assert_decoder_states_close(states, empty_states)

    last, prefix_states, _ = model(ids[:, :-1], return_last_logits=True)
    assert last.shape == (2, 1, 40)
    torch.testing.assert_close(last, full[:, -2:-1])
    cached_last, _, _ = model(ids[:, -1:], prefix_states, return_last_logits=True)
    torch.testing.assert_close(cached_last, full[:, -1:])
    with pytest.raises(ValueError, match="mutually exclusive"):
        model(ids, logits_to_keep=1, return_last_logits=True)


def test_decoder_custom_memory_config_and_legacy_checkpoint_loading():
    torch.manual_seed(59)
    cfg = SHRFConfig(d_model=16, n_trees=1, depth=2, r_key=4, d_value=12,
                     sketch_rank=0, beam=1, chunk_size=2, context_lags=0,
                     write_lag=0, decay=.9)
    model = SHRFDecoder(vocab_size=40, width=16, layers=2, mlp_hidden=32,
                        context=7, cfg=cfg, local_lags=2, local_rank=5,
                        memory_gate_bias=None)
    for index, block in enumerate(model.blocks):
        assert block.mem.cfg == replace(cfg, seed=cfg.seed + index)
        assert block.mem.cfg is not cfg
        assert block.local.lags == 2
        assert block.local.reduce.out_features == 5
        assert block.memory_gate is None

    legacy = SHRFDecoder(vocab_size=40, width=16, layers=2, mlp_hidden=32, context=7)
    restored = SHRFDecoder(vocab_size=40, width=16, layers=2, mlp_hidden=32, context=7)
    restored.load_state_dict(legacy.state_dict(), strict=True)
    ids = torch.randint(40, (2, 5))
    with torch.inference_mode():
        expected, _, _ = legacy(ids)
        actual, _, _ = restored(ids)
    torch.testing.assert_close(actual, expected)
