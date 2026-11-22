"""Boundary contracts not covered by numerical oracle tests."""
from dataclasses import fields, replace

import pytest
import torch

from shrf import SHRFConfig, SHRFLayer


def _invalid_configs():
    cases = []
    for name in ("d_model", "n_trees", "r_key", "d_value", "beam", "chunk_size"):
        cases.extend([{name: 0}, {name: -1}])
    for name in ("ridge", "sketch_ridge", "sketch_bandwidth", "tau", "kappa_min", "kappa_max"):
        cases.extend([{name: value} for value in (0.0, -1.0, float("nan"), float("inf"))])
    cases.extend([
        {"depth": -1}, {"depth": 21}, {"write_lag": -1}, {"write_lag": 2},
        {"kappa_min": 2.0, "kappa_max": 1.0},
        {"sketch_rank": -1},
        {"context_lags": -1}, {"context_lags": 17}, {"context_lags": 1.5},
        {"sketch_budget": -1}, {"depth": 2, "sketch_budget": 5},
    ])
    for value in (-0.01, 1.01, float("nan"), float("inf")):
        cases.append({"dir_mix": value})
    for value in (0.0, 0.99, 16.01, float("nan"), float("inf")):
        cases.append({"gate_power": value})
    for value in (-1e-9, float("nan"), float("inf"), float("-inf")):
        cases.append({"load_balance_weight": value})
    for value in (0.0, -0.1, 1.01, float("nan"), float("inf")):
        cases.append({"decay": value})
    return cases


@pytest.mark.parametrize("override", _invalid_configs())
def test_config_rejects_out_of_domain_values(override):
    with pytest.raises(ValueError):
        SHRFConfig(**override)


def test_config_accepts_documented_boundaries_and_derives_sizes():
    base = SHRFConfig(depth=2)
    for override in (
        {"depth": 0}, {"depth": 20}, {"write_lag": 0}, {"write_lag": 1},
        {"dir_mix": 0.0}, {"dir_mix": 1.0}, {"sketch_rank": 0},
        {"context_lags": 0}, {"context_lags": 16},
        {"gate_power": 1.0}, {"gate_power": 16.0},
        {"load_balance_weight": 0.0}, {"decay": 1.0}, {"decay": 1e-8},
        {"sketch_budget": 0}, {"sketch_budget": base.n_leaves},
    ):
        replace(base, **override)
    cfg = SHRFConfig(depth=3, sketch_rank=7)
    assert (cfg.n_nodes, cfg.n_leaves, cfg.sketch_width) == (16, 8, 7)
    assert replace(cfg, use_sketch=False).sketch_width == 0


def _assert_stream_state_prefix_equal(actual, expected, batch):
    """Compare one batch element without serializing or invoking the model."""
    for field in fields(actual):
        name = field.name
        if name in ("tape", "route_version", "decay", "heap_time", "extra_time"):
            continue
        left, right = getattr(actual, name), getattr(expected, name)
        if left is None or right is None:
            if (name in ("key_origin", "value_origin", "feature_origin")
                    and int(actual.count[batch]) == int(expected.count[0]) == 0):
                unset = right if left is None else left[batch:batch + 1]
                assert unset is None or bool((unset == 0).all()), name
            else:
                assert left is None and right is None, name
            continue
        left, right = left[batch:batch + 1], right
        if name in ("heap", "extra"):
            # Decay ages untouched nodes lazily, so compare logical values at
            # the current stream time rather than a particular cached timestamp.
            left_time = getattr(actual, name + "_time")
            right_time = getattr(expected, name + "_time")
            if left_time is not None:
                left_age = actual.count[batch:batch + 1] - left_time[batch:batch + 1]
                right_age = expected.count - right_time
                left = left * actual.decay ** left_age.to(left.dtype).unsqueeze(-1)
                right = right * expected.decay ** right_age.to(right.dtype).unsqueeze(-1)
        torch.testing.assert_close(left, right,
                                   rtol=2e-11, atol=2e-11,
                                   msg=lambda msg, name=name: f"{name}: {msg}")


@pytest.mark.parametrize("write_lag", [0, 1])
@torch.no_grad()
def test_valid_mask_is_equivalent_to_compacted_streams_and_does_not_age_state(write_lag):
    # Includes leading, interior, right and all-token padding.  Large but finite
    # padded values and arbitrary valid write strengths must not leak into state.
    cfg = SHRFConfig(d_model=3, n_trees=1, depth=2, r_key=2, d_value=2,
                     sketch_rank=2, beam=2, write_lag=write_lag, decay=0.8,
                     context_lags=2, gate_power=2.0, chunk_size=3)
    layer = SHRFLayer(cfg).double()
    if layer.context_mix is not None:
        layer.context_mix.copy_(torch.tensor([[0.17, -0.11]], dtype=torch.float64))
    generator = torch.Generator().manual_seed(9182 + write_lag)
    mask = torch.tensor([
        [True, True, True, True, True, False, False, False],
        [False, False, True, False, True, True, False, False],
        [False, False, False, False, False, False, False, False],
    ])
    x = torch.randn(3, 8, 3, generator=generator, dtype=torch.float64)
    x.masked_fill_(~mask[..., None], 37.0)
    strength = torch.rand(3, 8, generator=generator, dtype=torch.float64) * 0.8 + 0.1
    suffix = torch.randn(3, 3, 3, generator=generator, dtype=torch.float64)
    suffix_strength = torch.rand(3, 3, generator=generator, dtype=torch.float64)

    padded_state = layer.init_state(3, dtype=torch.float64)
    padded_output, padded_state = layer(x, padded_state, write_weight=strength, valid_mask=mask)
    reference_states = []
    for b in range(3):
        compact_x = x[b:b + 1, mask[b]]
        compact_strength = strength[b:b + 1, mask[b]]
        reference = layer.init_state(1, dtype=torch.float64)
        expected, reference = layer(compact_x, reference, write_weight=compact_strength)
        torch.testing.assert_close(padded_output[b:b + 1, mask[b]], expected, rtol=2e-11, atol=2e-11)
        _assert_stream_state_prefix_equal(padded_state, reference, b)
        reference_states.append(reference)

    # A later real token exposes leaked clocks, contextual history, origins and
    # previous-key updates that an initial-output-only padding test would miss.
    continued, padded_state = layer(suffix, padded_state, write_weight=suffix_strength,
                                    valid_mask=torch.ones(3, 3, dtype=torch.bool))
    for b, reference in enumerate(reference_states):
        expected, reference = layer(suffix[b:b + 1], reference,
                                    write_weight=suffix_strength[b:b + 1])
        torch.testing.assert_close(continued[b:b + 1], expected, rtol=2e-11, atol=2e-11)
        _assert_stream_state_prefix_equal(padded_state, reference, b)


@torch.no_grad()
def test_invalid_mask_is_rejected_before_mutating_an_existing_state():
    layer = SHRFLayer(SHRFConfig(d_model=1, n_trees=1, depth=0, r_key=1,
                                 d_value=1, sketch_rank=0, decay=0.9,
                                 chunk_size=2)).double()
    state = layer.init_state(1, dtype=torch.float64)
    _, state = layer(torch.tensor([[[0.2], [0.4]]], dtype=torch.float64), state)
    before_heap = state.heap.clone()
    before_count = state.count.clone()
    suffix = torch.tensor([[[0.7], [-0.3]]], dtype=torch.float64)
    for bad_mask in (torch.ones(1, 1, dtype=torch.bool),
                     torch.tensor([[1.0, 2.0]]),
                     torch.tensor([[True, float("nan")]], dtype=torch.float64)):
        with pytest.raises(ValueError):
            layer(suffix, state, valid_mask=bad_mask)
        assert state.count.tolist() == before_count.tolist()
        torch.testing.assert_close(state.heap, before_heap, rtol=0, atol=0)
