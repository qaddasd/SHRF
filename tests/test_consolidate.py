import unittest

import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.tape import IDTape


class ConsolidationTest(unittest.TestCase):
    @torch.no_grad()
    def test_empty_leaves_stay_unassigned_and_evicted_leaf_can_return(self):
        cfg = SHRFConfig(d_model=1, r_key=1, d_value=1, n_trees=1,
                         depth=2, beam=1, write_lag=0, decay=.95)
        layer = SHRFLayer(cfg)
        layer.W_k.fill_(1.)
        layer.routing.dirs.fill_(1.)
        self.assertIsNotNone(layer.sketch)
        with IDTape() as tape:
            state = layer.init_state(1, tape=tape)
            layer(torch.ones(1, 4, 1), state)
            leaf_map = layer.consolidate(state, budget=4)
            self.assertEqual(int((leaf_map > 0).sum()), 1)
            expected_extra = state.extra.clone()
            layer.consolidate(state, budget=0)
            self.assertEqual(int((state.leaf_slots > 0).sum()), 0)
            layer.consolidate(state, budget=4)
            torch.testing.assert_close(state.extra, expected_extra)
            self.assertEqual(int((state.leaf_slots > 0).sum()), 1)
            y, _ = layer.step(torch.ones(1, 1), state)
            self.assertTrue(torch.isfinite(y).all())

    @torch.no_grad()
    def test_budget_preserves_base_and_archive(self):
        torch.manual_seed(17)
        layer = SHRFLayer(SHRFConfig(d_model=8, depth=3, r_key=4, d_value=6))
        x = torch.randn(2, 19, 8)
        with IDTape() as tape:
            state = layer.init_state(2, tape=tape)
            _, state = layer(x, state)
            old = state.heap.clone()
            old_extra = state.extra.numel()
            routes = layer.routing(torch.einsum("btd,erd->bter", x, layer.W_k).tanh())[-1]
            leaf = int(routes.node[1, 0, 0, 0]) - layer.cfg.n_leaves
            slot_map = layer.consolidate(state, budget=2)
            self.assertTrue(torch.all((slot_map > 0).sum(-1) == 2))
            self.assertLess(state.extra.numel(), old_extra)
            torch.testing.assert_close(old, state.heap, atol=0, rtol=0)
            layer.consolidate(state, budget=0)
            recovered = tape.recover(0, leaf, 1, 2, batch=1)
            torch.testing.assert_close(recovered.value[0], layer.W_v(x)[1, 1], atol=0, rtol=0)
            refit = layer.recover_prediction(tape, recovered.key[0], 0, leaf, 1, 2, batch=1)
            torch.testing.assert_close(refit, recovered.value[0])
            next_out, _ = layer.step(x[:, 0], state)
            self.assertTrue(torch.isfinite(next_out).all())

    def test_archive_required_for_eviction(self):
        layer = SHRFLayer(SHRFConfig())
        with self.assertRaisesRegex(ValueError, "IDTape"):
            layer.consolidate(layer.init_state(1), 0)

    def test_decay_must_match_layer_configuration(self):
        layer = SHRFLayer(SHRFConfig(d_model=1, r_key=1, d_value=1, depth=0))
        state = layer.init_state(1)
        state.decay = .9
        with self.assertRaisesRegex(ValueError, "State decay differs"):
            layer.consolidate(state, budget=1)

    def test_state_slots_and_timestamps_are_validated(self):
        cfg = SHRFConfig(d_model=2, n_trees=1, depth=2, r_key=1, d_value=1,
                         sketch_rank=2, decay=.9)
        layer = SHRFLayer(cfg)
        mutations = (
            ("count shape", lambda s: setattr(s, "count", s.count[:-1])),
            ("negative count", lambda s: s.count.fill_(-1)),
            ("slot shape", lambda s: setattr(s, "leaf_slots", s.leaf_slots[..., :-1])),
            ("negative slot", lambda s: s.leaf_slots[..., 0].fill_(-1)),
            ("large slot", lambda s: s.leaf_slots[..., 0].fill_(cfg.n_leaves + 1)),
            ("duplicate slot", lambda s: s.leaf_slots[..., 1].copy_(s.leaf_slots[..., 0])),
            ("missing heap clock", lambda s: setattr(s, "heap_time", None)),
            ("missing extra clock", lambda s: setattr(s, "extra_time", None)),
            ("heap clock shape", lambda s: setattr(s, "heap_time", s.heap_time[..., :-1])),
            ("extra clock shape", lambda s: setattr(s, "extra_time", s.extra_time[..., :-1])),
            ("negative clock", lambda s: s.heap_time[..., 0].fill_(-1)),
            ("future heap clock", lambda s: s.heap_time[..., 0].fill_(1)),
            ("future extra clock", lambda s: s.extra_time[..., 0].fill_(1)),
        )
        for name, mutate in mutations:
            with self.subTest(name):
                state = layer.init_state(1)
                mutate(state)
                with self.assertRaises(ValueError):
                    layer.consolidate(state, budget=cfg.n_leaves)

        without_decay = SHRFLayer(cfg)
        without_decay.cfg.decay = 1.
        state = without_decay.init_state(1)
        state.heap_time = torch.zeros_like(state.count).reshape(1, 1, 1).expand(1, 1, cfg.n_nodes).clone()
        with self.assertRaisesRegex(ValueError, "timestamps"):
            without_decay.consolidate(state, budget=cfg.n_leaves)

    @staticmethod
    def _extra_at_count(layer, state, batch, tree, leaf):
        slot = int(state.leaf_slots[batch, tree, leaf])
        if not slot:
            return None
        moments = state.extra[batch, tree, slot].double()
        if state.extra_time is not None:
            age = int(state.count[batch] - state.extra_time[batch, tree, slot])
            moments = moments * layer.cfg.decay ** age
        return moments

    @torch.no_grad()
    def test_repeated_eviction_append_readmission_matches_fp64_oracle(self):
        for decay in (1., .8):
            for write_lag in (0, 1):
                with self.subTest(decay=decay, write_lag=write_lag), IDTape() as tape:
                    torch.manual_seed(123)
                    cfg = SHRFConfig(d_model=4, n_trees=2, depth=2, r_key=2,
                                     d_value=2, sketch_rank=3, beam=2, chunk_size=3,
                                     write_lag=write_lag, decay=decay)
                    layer = SHRFLayer(cfg).double()
                    inputs = [torch.randn(2, 5, 4, dtype=torch.float64) for _ in range(4)]
                    actual = layer.init_state(2, tape=tape)
                    oracle = layer.init_state(2)
                    layer(inputs[0], actual)
                    layer(inputs[0], oracle)

                    for x in inputs[1:]:
                        layer.consolidate(actual, budget=0)
                        layer(x, actual)
                        layer(x, oracle)
                        layer.consolidate(actual, budget=cfg.n_leaves)

                        torch.testing.assert_close(actual.heap, oracle.heap, atol=0, rtol=0)
                        checked = set()
                        for batch in range(2):
                            for tree in range(cfg.n_trees):
                                for leaf in range(cfg.n_leaves):
                                    # This is the same eligibility criterion used by consolidation.
                                    base = oracle.heap[batch, tree, cfg.n_leaves + leaf]
                                    if oracle.heap_time is not None:
                                        age = int(oracle.count[batch] - oracle.heap_time[
                                            batch, tree, cfg.n_leaves + leaf])
                                        base = base * decay ** age
                                    if base[0] <= 1e-8:
                                        continue
                                    expected = self._extra_at_count(layer, oracle, batch, tree, leaf)
                                    restored = self._extra_at_count(layer, actual, batch, tree, leaf)
                                    self.assertIsNotNone(restored)
                                    torch.testing.assert_close(restored, expected,
                                                               atol=2e-12, rtol=2e-12)
                                    checked.add((batch, tree, leaf))
                        # Exercise distinct batches, trees and leaves, rather than one lucky route.
                        self.assertEqual({item[0] for item in checked}, {0, 1})
                        self.assertEqual({item[1] for item in checked}, set(range(cfg.n_trees)))
                        self.assertGreaterEqual(len({item[2] for item in checked}), 2)

                        query = torch.randn(2, 3, 4, dtype=torch.float64)
                        actual_output, _ = layer(query, actual)
                        oracle_output, _ = layer(query, oracle)
                        torch.testing.assert_close(actual_output, oracle_output,
                                                   atol=2e-12, rtol=2e-12)

    @torch.no_grad()
    def test_recovery_reads_tape_in_bounded_chunks(self):
        cfg = SHRFConfig(d_model=1, n_trees=1, depth=0, r_key=1, d_value=1,
                         sketch_rank=2, beam=1, write_lag=0)
        layer = SHRFLayer(cfg).double()
        with IDTape() as tape:
            state = layer.init_state(1, tape=tape)
            layer(torch.randn(1, 600, 1, dtype=torch.float64), state)
            expected = state.extra.clone()
            calls = []
            recover = tape.recover

            def bounded_recover(*args, **kwargs):
                calls.append(kwargs.get("limit"))
                return recover(*args, **kwargs)

            tape.recover = bounded_recover
            layer.consolidate(state, budget=0)
            layer.consolidate(state, budget=1)
            self.assertGreaterEqual(len(calls), 3)
            self.assertTrue(all(limit == 256 for limit in calls))
            torch.testing.assert_close(state.extra[0, 0, 1], expected[0, 0, 1],
                                       atol=2e-12, rtol=2e-12)
