import unittest

import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.routing import RouteLevel
from shrf.stats import contribution, ridge
from shrf.tape import IDTape


class LayerTest(unittest.TestCase):
    def test_default_gradient_reaches_more_than_64_tokens(self):
        layer = SHRFLayer(SHRFConfig(d_model=1, r_key=1, d_value=1, depth=0,
                                      n_trees=1, write_lag=0, use_sketch=False)).double()
        with torch.no_grad():
            layer.W_k.zero_()
            layer.W_v.weight.fill_(1)
            layer.W_o.weight.fill_(1)
        x = torch.zeros(1, 131, 1, dtype=torch.float64, requires_grad=True)
        y, _ = layer(x)
        y[0, -1, 0].backward()
        self.assertAlmostEqual(float(x.grad[0, 0, 0]), 1/130, places=10)

    def setUp(self):
        torch.manual_seed(12)
        self.x = torch.randn(2, 17, 16)
        self.cfg = {"d_model": 16, "depth": 3, "r_key": 4, "d_value": 8, "sketch_rank": 5, "beam": 3}

    @torch.no_grad()
    def test_masked_prefill_validates_full_input_before_mutating(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=2, context_lags=1, decay=.9))
        valid = torch.tensor([[True, False, True], [True, True, True]])
        with IDTape() as tape:
            state = layer.init_state(2, tape=tape)
            weights = torch.ones(2, 3)
            weights[-1, -1] = torch.nan
            with self.assertRaisesRegex(ValueError, "write_weight"):
                layer(self.x[:, :3], state, valid_mask=valid, write_weight=weights)
            tokens = self.x[:, :3].clone()
            tokens[-1, -1, 0] = torch.inf
            with self.assertRaisesRegex(ValueError, "inputs must be finite"):
                layer(tokens, state, valid_mask=valid)
            self.assertEqual(state.count.tolist(), [0, 0])
            self.assertIsNone(state.key_origin)
            self.assertIsNone(tape.recover_time(0, 3, batch=1))

    def test_parallel_recurrent_and_causality(self):
        for lag in (0, 1):
            with torch.no_grad():
                model = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=5, write_lag=lag))
                y, end = model(self.x)
                state = model.init_state(2)
                recurrent = torch.stack([model.step(z, state)[0] for z in self.x.unbind(1)], dim=1)
                torch.testing.assert_close(y, recurrent, atol=1e-5, rtol=3e-5)
                torch.testing.assert_close(end.heap, state.heap, atol=3e-6, rtol=3e-5)
                torch.testing.assert_close(end.extra, state.extra, atol=3e-6, rtol=3e-5)
                changed = self.x.clone()
                changed[:, 8:] += 5
                torch.testing.assert_close(model(changed)[0][:, :8], y[:, :8], rtol=0, atol=0)

    def test_full_gradient_across_chunks(self):
        small = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=4, detach_chunks=False)).double()
        large = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=32, detach_chunks=False)).double()
        large.load_state_dict(small.state_dict())
        gradients = []
        for layer in (small, large):
            x = self.x.double().requires_grad_()
            y, _ = layer(x)
            y[:, -1].square().mean().backward()
            self.assertGreater(x.grad[:, 1].abs().sum().item(), 0)
            self.assertGreater(layer.routing.dirs.grad.abs().sum().item(), 0)
            gradients.append(x.grad)
        torch.testing.assert_close(*gradients, rtol=1e-9, atol=1e-10)

    def test_precision_empty_and_write_mask(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg)).half()
        x = self.x.half()
        with torch.no_grad():
            y, state = layer(x, write_weight=torch.zeros(x.shape[:2]))
            self.assertEqual(state.heap.dtype, torch.float32)
            self.assertEqual(y.dtype, torch.float16)
            self.assertEqual(y.abs().max().item(), 0)
            self.assertEqual(layer(x[:, :0])[0].shape[1], 0)

    def test_context_and_power_gate_match_stream(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg, context_lags=3, gate_power=4, chunk_size=2)).double()
        layer.context_mix.data.normal_(mean=.1, std=.2)
        x = self.x.double()
        with torch.no_grad():
            full, expected = layer(x)
            _, state = layer(x[:, :3])
            suffix, state = layer(x[:, 3:], state)
            torch.testing.assert_close(full[:, 3:], suffix, atol=2e-11, rtol=1e-9)
            state = layer.init_state(2)
            recurrent = torch.stack([layer.step(v, state)[0] for v in x.unbind(1)], dim=1)
            torch.testing.assert_close(full, recurrent, atol=2e-11, rtol=1e-9)
            torch.testing.assert_close(expected.key_history, state.key_history)

    def test_coalescing_retains_small_writes_after_large_prefix(self):
        heap = torch.tensor([[[[1e6, 1e6]]]])
        group = torch.zeros(64, dtype=torch.long)
        rows = torch.full((64, 2), .01)
        original = heap.clone()
        for _ in range(80):
            SHRFLayer._commit(heap, [group], [rows], False, True)
            SHRFLayer._commit(original, [group], [rows], False, False)
        self.assertEqual(original[0,0,0,0].item(), 1e6)
        self.assertLess(abs(float(heap[0,0,0,0])-1_000_051.2), 1.3)

    @torch.no_grad()
    def test_bad_input_and_weight_leave_stream_unchanged(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=3, context_lags=2, decay=.99))
        _, state = layer(self.x[:, :4])
        _, reference = layer(self.x[:, :4])
        for bad in (torch.nan, torch.inf, 1e30):
            damaged = self.x[:, 4:].clone()
            damaged[:, -1, -1] = bad
            with self.assertRaises(ValueError):
                layer(damaged, state)
            self.assertEqual(state.count.tolist(), [4, 4])
        with self.assertRaisesRegex(ValueError, "write_weight"):
            layer(self.x[:, 4:], state, write_weight=torch.full((2, 13), float("nan")))
        expected, _ = layer(self.x[:, 4:], reference)
        actual, _ = layer(self.x[:, 4:], state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_opposite_collapsed_nodes_do_not_cancel(self):
        layer = SHRFLayer(SHRFConfig(d_model=4, n_trees=1))
        nodes = torch.tensor([2, 3]).reshape(1, 2, 1, 1)
        p = torch.tensor([.01, .99]).reshape_as(nodes).requires_grad_()
        loss = layer._node_balance(RouteLevel(nodes, torch.ones_like(p), None), p)
        self.assertGreater(loss.item(), .24)
        loss.backward()
        self.assertLess(float(p.grad[0, 0, 0, 0]), 0)
        self.assertGreater(float(p.grad[0, 1, 0, 0]), 0)

    def test_padding_does_not_change_route_balance(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=4)).double()
        x = self.x.double()
        prefix = x[:, :7]
        _, _, expected = layer(prefix, return_aux=True)
        mask = (torch.arange(x.shape[1]) < prefix.shape[1]).to(x).expand(x.shape[0], -1)
        output, _, actual = layer(x.requires_grad_(), return_aux=True, write_weight=mask)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertEqual(x.grad[:, 7:].count_nonzero().item(), 0)
        _, _, empty = layer(output.detach(), return_aux=True, write_weight=torch.zeros_like(mask))
        self.assertEqual(empty.item(), 0.)

    def test_sparse_mask_and_chunk_boundaries_preserve_balance_gradients(self):
        settings = dict(**self.cfg, context_lags=2, decay=.9, detach_chunks=False)
        whole = SHRFLayer(SHRFConfig(**settings, chunk_size=32)).double()
        segmented = SHRFLayer(SHRFConfig(**settings, chunk_size=3)).double()
        segmented.load_state_dict(whole.state_dict())
        mask = torch.arange(self.x.shape[1])[None].remainder(torch.tensor([[2], [3]])) == 0
        weights = torch.linspace(.1, 1., self.x.shape[1], dtype=torch.float64).expand_as(mask)

        def run(layer):
            x = self.x.double().requires_grad_()
            y, state, aux = layer(x, valid_mask=mask, write_weight=weights, return_aux=True)
            gradient, = torch.autograd.grad(aux, x)
            self.assertEqual(state.count.tolist(), mask.sum(dim=1).tolist())
            self.assertFalse(y[~mask].count_nonzero())
            self.assertFalse(gradient[~mask].count_nonzero())
            return y, aux, gradient

        for left, right in zip(run(whole), run(segmented), strict=True):
            torch.testing.assert_close(left, right, atol=1e-9, rtol=1e-8)

    def test_decay_matches_steps_and_keeps_gradients_across_chunks(self):
        settings = dict(**self.cfg, decay=.86, detach_chunks=False)
        multi = SHRFLayer(SHRFConfig(**settings, chunk_size=5)).double()
        single = SHRFLayer(SHRFConfig(**settings, chunk_size=1)).double()
        single.load_state_dict(multi.state_dict())
        expected_grad = None
        for layer in (multi, single):
            x = self.x.double().requires_grad_()
            y, state = layer(x)
            root = state.heap[:, :, 1, 0]
            expected = sum(.86**i for i in range(16))*torch.sigmoid(torch.tensor(1., dtype=x.dtype))
            torch.testing.assert_close(root, expected.expand_as(root))
            y.square().mean().backward()
            if expected_grad is None:
                expected_y, expected_grad = y.detach(), x.grad
            else:
                torch.testing.assert_close(y, expected_y, atol=1e-9, rtol=1e-8)
                torch.testing.assert_close(x.grad, expected_grad, atol=1e-9, rtol=1e-8)


    @torch.no_grad()
    def test_valid_mask_right_padded_prefill_matches_compact_cached_continuation(self):
        x = self.x[:, :9].double()
        suffix = torch.randn(2, 3, self.cfg["d_model"], dtype=x.dtype)
        for lag, decay, length_values in ((0, 1., [5, 8]), (1, .86, [5, 8]), (1, .86, [0, 8])):
            lengths = torch.tensor(length_values)
            mask = torch.arange(x.shape[1])[None] < lengths[:, None]
            with self.subTest(write_lag=lag, decay=decay, lengths=length_values):
                layer = SHRFLayer(SHRFConfig(**self.cfg, chunk_size=5, write_lag=lag,
                                               context_lags=2, decay=decay)).double()
                padded, state = layer(x, valid_mask=mask)
                continued, state = layer(suffix, state)
                for batch, length in enumerate(lengths.tolist()):
                    reference, expected = layer(x[batch:batch+1, :length])
                    torch.testing.assert_close(padded[batch:batch+1, :length], reference,
                                               atol=2e-10, rtol=2e-9)
                    expected_continued, expected = layer(suffix[batch:batch+1], expected)
                    torch.testing.assert_close(continued[batch:batch+1], expected_continued,
                                               atol=2e-10, rtol=2e-9)
                    self.assertEqual(state.count[batch].item(), length + suffix.shape[1])
                    for name in ("heap", "extra", "leaf_slots", "previous_key", "key_history",
                                 "heap_time", "extra_time", "key_origin", "value_origin",
                                 "feature_origin"):
                        actual = getattr(state, name)
                        wanted = getattr(expected, name)
                        if wanted is None:
                            self.assertIsNone(actual)
                        elif name in ("heap_time", "extra_time"):
                            # Decay clocks are lazy: chunk and recurrent writes may
                            # checkpoint equivalent moments at different times.
                            self.assertLessEqual(int(actual[batch].max()), int(state.count[batch]))
                        else:
                            actual = actual[batch:batch+1]
                            if name in ("heap", "extra") and state.decay < 1:
                                clock_name = "heap_time" if name == "heap" else "extra_time"
                                actual_clock = getattr(state, clock_name)[batch:batch+1]
                                wanted_clock = getattr(expected, clock_name)
                                actual = actual * layer._discount(
                                    state.count[batch] - actual_clock, actual).unsqueeze(-1)
                                wanted = wanted * layer._discount(
                                    expected.count[0] - wanted_clock, wanted).unsqueeze(-1)
                            torch.testing.assert_close(actual, wanted, atol=2e-10, rtol=2e-9)

    @torch.no_grad()
    def test_fully_invalid_tokens_preserve_state_clocks_origins_and_tape(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg, context_lags=2, write_lag=1,
                                     decay=.86, chunk_size=3)).double()
        x = self.x.double()
        with IDTape() as tape:
            state = layer.init_state(2, tape=tape)
            layer(x[:, :5], state)
            fields = ("heap", "extra", "leaf_slots", "previous_key", "count", "key_history",
                      "heap_time", "extra_time", "key_origin", "value_origin", "feature_origin")
            before = {name: None if getattr(state, name) is None else getattr(state, name).clone()
                      for name in fields}
            archived = [tape.recover_time(0, 100, batch=b).time.clone() for b in range(2)]
            padding = torch.randn_like(x[:, :4])
            invalid = torch.zeros(2, 4, dtype=torch.bool)
            output, state, aux = layer(padding, state, return_aux=True, valid_mask=invalid)
            self.assertEqual(output.shape, padding.shape)
            self.assertEqual(aux.item(), 0.)
            stepped, state = layer.step(padding[:, 0], state,
                                        valid_mask=torch.zeros(2, dtype=torch.bool))
            self.assertEqual(stepped.shape, padding[:, 0].shape)
            for name, wanted in before.items():
                actual = getattr(state, name)
                if wanted is None:
                    self.assertIsNone(actual)
                else:
                    torch.testing.assert_close(actual, wanted, atol=0, rtol=0)
            for batch, wanted in enumerate(archived):
                self.assertEqual(tape.recover_time(0, 100, batch=batch).time.tolist(), wanted.tolist())

            fresh = layer.init_state(2, tape=tape)
            layer(padding, fresh, valid_mask=invalid)
            self.assertIsNone(fresh.key_origin)
            self.assertIsNone(fresh.value_origin)
            self.assertIsNone(fresh.feature_origin)
            self.assertEqual(fresh.count.tolist(), [0, 0])

    @torch.no_grad()
    def test_valid_mask_origins_use_each_rows_first_valid_token(self):
        layer = SHRFLayer(SHRFConfig(**self.cfg, context_lags=2, write_lag=1,
                                     decay=.9)).double()
        x = self.x[:, :3].double()
        first_valid = torch.tensor([1, 0])
        mask = torch.tensor([[False, True, True], [True, False, True]])
        _, state = layer(x, valid_mask=mask)
        self.assertEqual(state.count.tolist(), [2, 2])
        for batch, index in enumerate(first_valid.tolist()):
            expected_key = torch.einsum("d,erd->er", x[batch, index], layer.W_k).tanh()
            expected_value = layer.W_v(x[batch, index])
            torch.testing.assert_close(state.key_origin[batch], expected_key, atol=0, rtol=0)
            torch.testing.assert_close(state.value_origin[batch], expected_value, atol=0, rtol=0)
            torch.testing.assert_close(state.feature_origin[batch], layer.sketch.features(expected_key),
                                       atol=0, rtol=0)

    @torch.no_grad()
    def test_decay_recovery_matches_hot_refit_and_reports_limited_truncation(self):
        cfg = SHRFConfig(d_model=4, r_key=2, d_value=3, depth=0, n_trees=1,
                         use_sketch=False, write_lag=0, decay=.72)
        layer = SHRFLayer(cfg).double()
        x = torch.randn(1, 7, 4, dtype=torch.float64)
        with IDTape() as tape:
            state = layer.init_state(1, tape=tape)
            layer(x, state)
            query = torch.einsum("d,erd->er", x[0, 3], layer.W_k)[0].tanh()
            base = state.heap[0, 0, 1]
            ages = state.count[0] - state.heap_time[0, 0, 1]
            base = base * layer._discount(ages, base)
            expected = ridge(base, query - state.key_origin[0, 0], layer.lay, cfg.ridge)["pred"]
            if base[0] > 1e-8:
                expected = expected + state.value_origin[0]
            actual = layer.recover_prediction(tape, query, 0, 0, 0, x.shape[1])
            torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-10)

            def limited_reference(rows):
                key, value = rows.key.double(), rows.value.double()
                weight = rows.weight.double().unsqueeze(-1)
                weight = weight * layer._discount(x.shape[1] - 1 - rows.time, weight).unsqueeze(-1)
                key_origin, value_origin = key[0], value[0]
                moments = (contribution(key - key_origin, value - value_origin, layer.lay) * weight).sum(0)
                prediction = ridge(moments, query.double() - key_origin, layer.lay, cfg.ridge)["pred"]
                return prediction + value_origin if moments[0] > 1e-8 else prediction

            rows = tape.recover(0, 0, 0, x.shape[1], limit=3)
            with self.assertWarnsRegex(UserWarning, "truncated to the earliest 3"):
                limited = layer.recover_prediction(tape, query, 0, 0, 0, x.shape[1], limit=3)
            torch.testing.assert_close(limited, limited_reference(rows), atol=2e-11, rtol=2e-10)


if __name__ == "__main__":
    unittest.main()
