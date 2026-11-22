import unittest
from dataclasses import fields

import torch

from experiments.language import GQAMixer
from shrf import SHRFConfig
from shrf.integration import LlamaSHRFBlock


def select_block_state(state, row):
    memory, local = state
    values = {}
    for field in fields(memory):
        value = getattr(memory, field.name)
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] > row:
            value = value[row:row+1]
        values[field.name] = value
    return type(memory)(**values), local[row:row+1]


def assert_block_state_close(actual, expected):
    actual_memory, actual_local = actual
    expected_memory, expected_local = expected
    for field in fields(actual_memory):
        name = field.name
        actual = getattr(actual_memory, name)
        expected = getattr(expected_memory, name)
        if name in ("heap_time", "extra_time"):
            # Lazy decay permits different, logically equivalent checkpoints.
            assert actual.shape == expected.shape
            assert bool((actual >= 0).all()) and bool((expected >= 0).all())
            assert bool((actual <= actual_memory.count[:, None, None]).all())
            assert bool((expected <= expected_memory.count[:, None, None]).all())
        elif isinstance(actual, torch.Tensor):
            if name in ("heap", "extra") and actual_memory.decay < 1:
                actual_clock = getattr(actual_memory, name + "_time")
                expected_clock = getattr(expected_memory, name + "_time")
                actual_age = (actual_memory.count.reshape(-1, *([1] * (actual_clock.ndim - 1)))
                              - actual_clock)
                expected_age = (expected_memory.count.reshape(-1, *([1] * (expected_clock.ndim - 1)))
                                - expected_clock)
                actual = actual * actual_memory.decay ** actual_age.to(actual.dtype).unsqueeze(-1)
                expected = expected * expected_memory.decay ** expected_age.to(expected.dtype).unsqueeze(-1)
            torch.testing.assert_close(actual, expected)
        else:
            assert actual == expected
    torch.testing.assert_close(actual_local, expected_local)


class IntegrationTest(unittest.TestCase):
    @torch.no_grad()
    def test_full_and_cached_gqa(self):
        mixer = GQAMixer(32).eval()
        x = torch.randn(2, 11, 32)
        expected, _ = mixer(x)
        _, state = mixer(x[:, :3])
        suffix, state = mixer(x[:, 3:10], state)
        final, _ = mixer(x[:, 10:], state)
        torch.testing.assert_close(torch.cat((suffix, final), 1), expected[:, 3:])

    @torch.no_grad()
    def test_contextual_local_block_causality_and_stream(self):
        cfg = SHRFConfig(d_model=16, depth=2, chunk_size=4, context_lags=2)
        block = LlamaSHRFBlock(16, cfg, local_lags=3, local_rank=8, memory_gate_bias=-3.).eval()
        block.local.taps.normal_(std=.2)
        block.mem.context_mix.normal_(std=.2)
        x = torch.randn(2, 11, 16)
        full, _ = block(x)
        _, state = block(x[:, :3])
        suffix, _ = block(x[:, 3:], state)
        torch.testing.assert_close(suffix, full[:, 3:], atol=4e-6, rtol=1e-5)
        x[:, 6:] += 1.5
        changed, _ = block(x)
        torch.testing.assert_close(changed[:, :6], full[:, :6], atol=4e-6, rtol=1e-5)

    @torch.no_grad()
    def test_valid_mask_matches_unpadded_outputs_states_and_continuation(self):
        torch.manual_seed(101)
        cfg = SHRFConfig(d_model=16, depth=2, chunk_size=3, context_lags=2, decay=.9)
        block = LlamaSHRFBlock(16, cfg, local_lags=3, local_rank=8,
                               memory_gate_bias=-3.).double().eval()
        block.local.taps.normal_(std=.2)
        block.mem.context_mix.normal_(std=.2)
        lengths = (4, 7)
        x = torch.randn(2, max(lengths), 16, dtype=torch.float64)
        mask = torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]
        actual, padded_states = block(x, valid_mask=mask)
        expected_states = []
        for row, length in enumerate(lengths):
            row_valid = torch.ones(1, length, dtype=torch.bool)
            expected, expected_state = block(x[row:row+1, :length], valid_mask=row_valid)
            torch.testing.assert_close(actual[row:row+1, :length], expected)
            assert_block_state_close(select_block_state(padded_states, row), expected_state)
            expected_states.append(expected_state)

        suffix = torch.randn(2, 2, 16, dtype=torch.float64)
        suffix_mask = torch.ones(2, suffix.shape[1], dtype=torch.bool)
        continued, continued_states = block(suffix, padded_states, valid_mask=suffix_mask)
        for row, expected_state in enumerate(expected_states):
            expected, reference = block(suffix[row:row+1], expected_state,
                                        valid_mask=suffix_mask[row:row+1])
            torch.testing.assert_close(continued[row:row+1], expected)
            assert_block_state_close(select_block_state(continued_states, row), reference)
