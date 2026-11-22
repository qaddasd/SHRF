"""Small independent oracles for the public SHRF equations.

Expected values below are computed from observations with Python FP64 loops.  No
expected value is obtained by replaying a scan, moment reducer, or SQLite query.
"""
import math

import pytest
import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.scans import causal_prefix, coalesce_rows, exclusive_segmented_cumsum
from shrf.stats import StatLayout, ridge
from shrf.tape import IDTape


def _scalar_ridge(records, query, rho):
    """Direct weighted affine ridge; records are (weight, key, value)."""
    n = math.fsum(w for w, _, _ in records)
    if n == 0:
        return 0.0
    mu_k = math.fsum(w * k for w, k, _ in records) / n
    mu_v = math.fsum(w * v for w, _, v in records) / n
    gram = math.fsum(w * (k - mu_k) ** 2 for w, k, _ in records)
    cross = math.fsum(w * (k - mu_k) * (v - mu_v) for w, k, v in records)
    coef = cross / (gram + rho)
    return mu_v + (query - mu_k) * coef


def _root_sequence_oracle(x, *, write_lag, decay, gate, rho):
    """Evaluate FORMALIZATION sections 1/3 and HARDENING decay directly."""
    rows = x[0].tolist()
    keys = [math.tanh(row[0]) for row in rows]
    values = [row[1] for row in rows]
    answer = []
    for t, query in enumerate(keys):
        records = []
        for s in range(t):
            if write_lag and s == 0:
                continue
            write_key = keys[s - 1] if write_lag else keys[s]
            effective_weight = gate * decay ** (t - 1 - s)
            records.append((effective_weight, write_key, values[s]))
        answer.append([0.0, _scalar_ridge(records, query, rho)])
    return torch.tensor(answer, dtype=torch.float64).unsqueeze(0)


def test_segmented_scan_resets_without_global_prefix_cancellation():
    # A large previous segment must not absorb the next segment's small sums,
    # even when both the input and accumulator are FP64.
    values = torch.tensor([[1e16], [1.0], [1.0], [1.0]], dtype=torch.float64)
    groups = torch.tensor([0, 0, 1, 1])
    actual = exclusive_segmented_cumsum(values, groups)
    expected = torch.tensor([[0.0], [1e16], [0.0], [1.0]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_causal_prefix_against_event_dictionary_with_adversarial_group_offsets():
    # Different read/write beam widths, repeated nodes, disjoint batch/tree
    # offsets, and same-time reads all exercise ordering rather than cumsum parity.
    B, C, E, KR, KW, S = 2, 4, 2, 2, 3, 3
    read_base = torch.tensor([[3, 1], [3, 3], [0, 2], [1, 0]])
    write_base = torch.tensor([[3, 1, 3], [0, 3, 2], [1, 1, 0], [2, 0, 1]])
    reads = torch.empty(B, C, E, KR, dtype=torch.long)
    writes = torch.empty(B, C, E, KW, dtype=torch.long)
    for b in range(B):
        for e in range(E):
            r = torch.roll(read_base, b + e, dims=0)
            w = (write_base + b + 2 * e) % 4
            offset = (b * E + e) * 17
            reads[b, :, e] = r + offset
            writes[b, :, e] = w + offset
    rows = ((torch.arange(B * C * E * KW * S, dtype=torch.float64) - 37) * 0.125)
    rows = rows.reshape(B, C, E, KW, S)

    actual = causal_prefix(reads, writes, rows)
    expected = torch.empty_like(actual)
    row_list = rows.tolist()
    for b in range(B):
        for t in range(C):
            for e in range(E):
                for kr in range(KR):
                    node = int(reads[b, t, e, kr])
                    for j in range(S):
                        observations = [
                            row_list[b][s][e][kw][j]
                            for s in range(t)
                            for kw in range(KW)
                            if int(writes[b, s, e, kw]) == node
                        ]
                        expected[b, t, e, kr, j] = math.fsum(observations)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_coalescing_is_local_to_node_and_uses_exact_dyadic_oracle():
    groups = torch.tensor([9, 2, 9, -1, 2, 9, 2, -1])
    values = torch.tensor([
        [1e16, 0.5], [0.25, -2.0], [1.0, 0.25], [3.0, 4.0],
        [0.5, 8.0], [1e16, -0.5], [0.75, 0.0], [-2.0, 1.0],
    ], dtype=torch.float64)
    nodes, actual = coalesce_rows(groups, values)
    expected_nodes = sorted(set(groups.tolist()))
    assert nodes.tolist() == expected_nodes
    expected = torch.tensor([
        [math.fsum(values[i, j].item() for i in range(len(groups)) if groups[i] == node)
         for j in range(2)]
        for node in expected_nodes
    ], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_weighted_affine_ridge_fp64_against_explicit_centered_two_by_two_solve():
    # The large raw value offsets are added only at the observation boundary.
    # The oracle computes centered moments directly, without StatLayout/contribution.
    value_origin = (5000.0, -7000.0)
    keys = [(0.3, -1.2), (1.1, 0.5), (-0.7, 0.9), (2.0, -0.25), (-1.4, -0.8), (0.4, 1.7)]
    values = [(1.0, -2.0), (0.25, 1.5), (3.0, 0.75), (-1.25, 2.5), (0.5, -0.5), (2.0, 1.0)]
    weights = [1e-6, 4.0, 0.2, 25.0, 0.03, 3.0]
    rho = 0.08
    n = math.fsum(weights)
    mu_k = tuple(math.fsum(w * k[d] for w, k in zip(weights, keys, strict=True)) / n for d in range(2))
    mu_v = tuple(math.fsum(w * v[d] for w, v in zip(weights, values, strict=True)) / n for d in range(2))
    centered_k = [tuple(k[d] - mu_k[d] for d in range(2)) for k in keys]
    centered_v = [tuple(v[d] - mu_v[d] for d in range(2)) for v in values]
    S = [[math.fsum(w * k[i] * k[j] for w, k in zip(weights, centered_k, strict=True))
          for j in range(2)] for i in range(2)]
    U = [[math.fsum(w * k[i] * v[j] for w, k, v in zip(weights, centered_k, centered_v, strict=True))
          for j in range(2)] for i in range(2)]
    a, b, c = S[0][0] + rho, S[0][1], S[1][1] + rho
    det = a * c - b * b
    M = [[(c * U[0][j] - b * U[1][j]) / det for j in range(2)],
         [(a * U[1][j] - b * U[0][j]) / det for j in range(2)]]
    query = (0.65, -0.35)
    q_centered = tuple(query[d] - mu_k[d] for d in range(2))
    predicted_centered = [sum(q_centered[i] * M[i][j] for i in range(2)) for j in range(2)]
    expected_prediction = [value_origin[j] + mu_v[j] + predicted_centered[j] for j in range(2)]
    expected_rss = math.fsum(
        w * sum((centered_v[nv][j] - sum(centered_k[nv][i] * M[i][j] for i in range(2))) ** 2
                for j in range(2))
        for nv, w in enumerate(weights)
    )

    layout = StatLayout(2, 2)
    stats = torch.zeros(layout.dim, dtype=torch.float64)
    stats[0] = n
    stats[layout.a] = torch.tensor([math.fsum(w * k[d] for w, k in zip(weights, keys, strict=True)) for d in range(2)],
                                   dtype=torch.float64)
    stats[layout.b] = torch.tensor([math.fsum(w * v[d] for w, v in zip(weights, values, strict=True)) for d in range(2)],
                                   dtype=torch.float64)
    stats[layout.G] = torch.tensor([math.fsum(w * k[i] * k[j] for w, k in zip(weights, keys, strict=True))
                                    for i in range(2) for j in range(2)], dtype=torch.float64)
    stats[layout.C] = torch.tensor([math.fsum(w * k[i] * v[j] for w, k, v in zip(weights, keys, values, strict=True))
                                    for i in range(2) for j in range(2)], dtype=torch.float64)
    stats[layout.e] = math.fsum(w * sum(v[d] ** 2 for d in range(2))
                                for w, v in zip(weights, values, strict=True))
    result = ridge(stats, torch.tensor(query, dtype=torch.float64), layout, rho)
    torch.testing.assert_close(result["M"], torch.tensor(M, dtype=torch.float64), rtol=2e-12, atol=2e-13)
    torch.testing.assert_close(result["pred"] + torch.tensor(value_origin, dtype=torch.float64),
                               torch.tensor(expected_prediction, dtype=torch.float64), rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(result["rss"], torch.tensor(expected_rss, dtype=torch.float64),
                               rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("write_lag", [0, 1])
@pytest.mark.parametrize("decay", [1.0, 0.73])
@torch.no_grad()
def test_chunk_and_step_match_direct_decayed_root_equation(write_lag, decay):
    rho = 0.17
    gate = 1 / (1 + math.exp(-1.7))
    cfg = SHRFConfig(d_model=2, n_trees=1, depth=0, r_key=1, d_value=1,
                     beam=1, sketch_rank=0, write_lag=write_lag, decay=decay,
                     ridge=rho, chunk_size=3, load_balance_weight=0)
    layer = SHRFLayer(cfg).double()
    layer.W_k[0, 0].copy_(torch.tensor([1.0, 0.0], dtype=torch.float64))
    layer.W_v.weight.copy_(torch.tensor([[0.0, 1.0]], dtype=torch.float64))
    layer.W_o.weight.copy_(torch.tensor([[0.0], [1.0]], dtype=torch.float64))
    layer.write_gate.weight.zero_()
    layer.write_gate.bias.fill_(math.log(gate / (1 - gate)))
    small = [0.7, -1.1, 0.2, 1.4, -0.4, 0.9, -0.8]
    large = [10003.0, 9998.5, 10007.25, 10001.0, 10010.0, 9996.0, 10004.5]
    x = torch.tensor(list(zip(small, large, strict=True)), dtype=torch.float64).unsqueeze(0)
    expected = _root_sequence_oracle(x, write_lag=write_lag, decay=decay, gate=gate, rho=rho)

    actual, state = layer(x)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-10)
    expected_mass = sum(gate * decay ** (len(small) - 1 - s)
                        for s in range(len(small)) if not (write_lag and s == 0))
    torch.testing.assert_close(state.heap[0, 0, 1, 0], torch.tensor(expected_mass, dtype=torch.float64),
                               rtol=2e-13, atol=2e-13)

    recurrent = layer.init_state(1, dtype=torch.float64)
    steps = torch.stack([layer.step(row, recurrent)[0][0] for row in x.unbind(1)])
    torch.testing.assert_close(steps, expected[0], rtol=2e-12, atol=2e-10)
    torch.testing.assert_close(recurrent.heap, state.heap, rtol=2e-12, atol=2e-9)


@torch.no_grad()
def test_tape_recovery_against_recorded_observation_dictionary_with_offsets():
    generator = torch.Generator().manual_seed(731)
    B, C, E, KW = 2, 5, 2, 2
    starts = torch.tensor([7, 20])
    keys = torch.randn(B, C, E, 2, generator=generator, dtype=torch.float64) * 0.25
    values = torch.randn(B, C, 2, generator=generator, dtype=torch.float64)
    gate = torch.tensor([[1.0, 0.5, 0.0, 0.25, 1.0],
                         [0.75, 0.0, 1.0, 0.5, 0.2]], dtype=torch.float64)
    leaves = torch.empty(B, C, E, KW, dtype=torch.long)
    mass = torch.full((B, C, E, KW), 0.125, dtype=torch.float64)
    for b in range(B):
        for t in range(C):
            for e in range(E):
                leaves[b, t, e, 0] = (b + t + e) % 3
                leaves[b, t, e, 1] = leaves[b, t, e, 0] + 4
    leaves[0, :, 1, 0] = 2
    leaves[0, :, 1, 1] = 7
    mass[0, :, 1, 0] = torch.tensor([0.5, 0.0, 0.25, 0.75, 1.0], dtype=torch.float64)
    with IDTape() as tape:
        tape.record(starts, keys, values, gate, leaves, mass)
        actual = tape.recover(1, 2, 8, 12, batch=0)
        indices = [t for t in range(1, 5) if gate[0, t] > 0 and mass[0, t, 1, 0] > 0]
        assert actual.time.tolist() == [7 + t for t in indices]
        torch.testing.assert_close(actual.key, keys[0, indices, 1], rtol=0, atol=0)
        torch.testing.assert_close(actual.value, values[0, indices], rtol=0, atol=0)
        expected_weight = torch.tensor([float(gate[0, t]) * float(mass[0, t, 1, 0]) for t in indices],
                                       dtype=torch.float64)
        torch.testing.assert_close(actual.weight, expected_weight, rtol=0, atol=0)

        full = tape.recover_time(19, 25, batch=1)
        indices = [t for t in range(C) if gate[1, t] > 0]
        assert full.time.tolist() == [20 + t for t in indices]
        torch.testing.assert_close(full.key, keys[1, indices], rtol=0, atol=0)
        torch.testing.assert_close(full.value, values[1, indices], rtol=0, atol=0)
        torch.testing.assert_close(full.weight, gate[1, indices], rtol=0, atol=0)


@torch.no_grad()
def test_cold_prediction_applies_decay_at_half_open_end_to_direct_ridge():
    decay, rho = 0.5, 0.2
    layer = SHRFLayer(SHRFConfig(d_model=1, n_trees=1, depth=0, r_key=1, d_value=1,
                                 sketch_rank=0, decay=decay, ridge=rho)).double()
    keys = torch.tensor([-1.0, -0.25, 0.75, 2.0], dtype=torch.float64).reshape(1, 4, 1, 1)
    values = torch.tensor([3.0, 1.0, -2.0, 4.0], dtype=torch.float64).reshape(1, 4, 1)
    gate = torch.tensor([[0.5, 1.0, 0.25, 0.75]], dtype=torch.float64)
    leaves = torch.zeros(1, 4, 1, 1, dtype=torch.long)
    mass = torch.tensor([[[[0.5]], [[1.0]], [[0.75]], [[0.25]]]], dtype=torch.float64)
    query_value = -0.4
    records = []
    for t in range(4):
        original_weight = float(gate[0, t]) * float(mass[0, t, 0, 0])
        effective_weight = original_weight * decay ** (3 - t)
        records.append((effective_weight, float(keys[0, t, 0, 0]), float(values[0, t])))
    expected = _scalar_ridge(records, query_value, rho)
    with IDTape() as tape:
        tape.record(torch.tensor([0]), keys, values, gate, leaves, mass)
        actual = layer.recover_prediction(tape, torch.tensor([query_value], dtype=torch.float64),
                                          0, 0, 0, 4)
    torch.testing.assert_close(actual, torch.tensor([expected], dtype=torch.float64),
                               rtol=2e-12, atol=2e-12)
