from dataclasses import replace

import pytest

from shrf.complexity import Config, attention, memory_and_flops


@pytest.mark.parametrize(
    ("depth", "beam", "m", "active_nodes", "active_leaves"),
    [
        (1, 1, 0, 2, 0),
        (4, 3, 2, 12, 3),
        (3, 64, 2, 15, 8),
    ],
)
def test_active_nodes_are_beam_limited_at_each_depth(
    depth, beam, m, active_nodes, active_leaves
):
    config = Config(trees=1, depth=depth, r=2, q=3, m=m, beam=beam)
    shape = memory_and_flops(config)["shape"]

    assert shape["S"] == 2 + 2 + 3 + 2**2 + 2 * 3
    assert shape["X"] == (2 + 2 * 2 + 2**2 + 2 * 3 if m else 0)
    assert shape["active_nodes"] == active_nodes
    assert shape["active_leaves"] == active_leaves


def test_hot_state_matches_independent_byte_accounting():
    config = Config(
        d=12,
        layers=2,
        trees=2,
        depth=2,
        r=1,
        q=2,
        m=1,
        beam=2,
        chunk=4,
        context_lags=3,
        local_lags=4,
        local_rank=5,
        memory_gated=True,
    )
    result = memory_and_flops(config)

    # N=8, J=4, S=8, X=5. The non-node carry is
    # 2*1*3 + 4*5 + 2*(1+1) + 2 = 32 scalars.
    # Thus FP32 has 2 * (4 * (2 * (8*8 + 5*5 + 1) + 32) + 8*2*4 + 8).
    assert result["hot_fp32_bytes"] == 1840
    assert result["hot_fp16_storage_bytes"] == 992
    # Half slots means K=2, hence K+1=3 sketch rows per tree.
    assert result["hot_fp32_half_slots_bytes"] == 1680

    without_sketch = memory_and_flops(replace(config, m=0))
    # Removing sketches also removes their sentinel and int64 leaf map. The carry
    # is now 2*1*3 + 4*5 + 2*1 + 2 = 30 scalars.
    assert without_sketch["hot_fp32_bytes"] == 2 * (4 * (2 * (8 * 8 + 1) + 30) + 8)


def test_decode_and_prefill_flops_use_cholesky_convention():
    config = Config(
        d=8, layers=1, trees=1, depth=1, r=2, q=1, m=0, beam=1, chunk=2
    )
    result = memory_and_flops(config)

    # H=2, S=11. For p=2, Cholesky costs p^3/3 and two triangular solves
    # cost 2*p^2*q. The remaining ridge centering/read terms are explicit.
    ridge_2 = 2**3 / 3 + 2 * 2**2 + 4 * 2**2 + 5 * 2 + 3 * (2 + 1) + 2
    assert result["decode_breakdown"] == {
        "projections": 80,
        "read_and_write_routing": 20,
        "base_moments": 8,
        "origin_translation": 6,
        "base_weight_and_write": 44,
        "base_read": pytest.approx(2 * ridge_2),
        "shrinkage_and_prefix_mixture": 9,
        "sketch_features_and_moments": 0,
        "sketch_weight_and_write": 0,
        "sketch_joint_read": 0,
        "contextual_keys": 0,
        "local_value_mixer": 0,
        "memory_output_gate": 0,
    }
    assert result["decode_flops_per_layer"] == pytest.approx(787 / 3)
    # Shared work is (1 - 1/C)*(routing/2) = 5 FLOPs. The four event passes
    # and detached update bound respectively add 88 and 22 FLOPs.
    assert result["prefill_shared_flops"] == 5
    assert result["prefill_flops_per_layer"] == pytest.approx(1102 / 3)


def test_joint_sketch_solve_uses_widened_cholesky_system():
    config = Config(d=8, trees=1, depth=1, r=2, q=1, m=1, beam=1, chunk=2)
    result = memory_and_flops(config)

    # The joint system has p=r+m=3: factorization 27/3, triangular solves 18,
    # and 36+15+12+2 FLOPs for the other ridge operations.
    ridge_3 = 3**3 / 3 + 2 * 3**2 + 4 * 3**2 + 5 * 3 + 3 * (3 + 1) + 2
    assert ridge_3 == 92
    assert result["decode_breakdown"]["sketch_joint_read"] == 92
    assert result["decode_breakdown"]["sketch_features_and_moments"] == 12
    assert result["decode_breakdown"]["sketch_weight_and_write"] == 10


@pytest.mark.parametrize("dkv", [8, 2])
def test_attention_kv_and_leading_flops(dkv):
    result = attention(d=8, dkv=dkv, t=5, layers=3)

    assert result["kv_bytes"] == 4 * 3 * 5 * dkv
    projection = 4 * 8**2 + 4 * 8 * dkv
    assert result["decode_flops_per_layer"] == projection + 4 * 5 * 8
    assert result["prefill_flops_per_layer"] == projection + 2 * (5 + 1) * 8
