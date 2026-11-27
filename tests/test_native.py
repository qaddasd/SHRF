import os
import unittest

import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.rust_backend import NativePrefillError, RustSHRF

_NATIVE_CI = os.environ.get("SHRF_NATIVE_CI", "").lower() in {"1", "true", "yes", "on"}


class NativeTest(unittest.TestCase):
    def decoder(self, layer):
        try:
            return RustSHRF(layer)
        except FileNotFoundError as error:
            if _NATIVE_CI:
                raise
            self.skipTest(str(error))

    @torch.no_grad()
    def test_weighted_native_decode_and_reset(self):
        torch.manual_seed(41)
        x = torch.randn(12, 8, dtype=torch.float64)
        w = torch.rand(12, dtype=torch.float64)
        w[2] = 0
        for extras in ({}, {"use_sketch": False, "use_shrinkage": False, "write_lag": 0},
                       {"context_lags": 3, "gate_power": 4, "decay": .91}):
            layer = SHRFLayer(SHRFConfig(d_model=8, depth=3, r_key=4, d_value=6, **extras)).double()
            if layer.context_mix is not None:
                layer.context_mix.normal_(mean=.1, std=.2)
            with self.decoder(layer) as decoder:
                st = layer.init_state(1)
                expected = torch.stack([layer.step(row[None], st, write_weight=weight[None])[0][0]
                                        for row, weight in zip(x, w, strict=True)])
                for _ in range(2):
                    result = torch.stack([decoder.step(row, write_weight=float(weight))
                                          for row, weight in zip(x, w, strict=True)])
                    torch.testing.assert_close(expected, result, atol=1e-10, rtol=1e-9)
                    decoder.reset()
                self.assertEqual(decoder.prefill(x[:0]).shape, (0, x.shape[1]))
                self.assertEqual(decoder.prefill(x[:2], write_weight=w[:2]).shape, (2, x.shape[1]))
                torch.testing.assert_close(expected[2:], decoder.prefill(x[2:], write_weight=w[2:]),
                                           atol=1e-10, rtol=1e-9)
                decoder.reset()
                damaged = x.clone()
                damaged[-1, -1] = torch.inf
                with self.assertRaisesRegex(NativePrefillError, "0 accepted tokens") as caught:
                    decoder.prefill(damaged)
                self.assertEqual(caught.exception.accepted_position, 0)
                self.assertEqual(caught.exception.partial_output.shape, (0, x.shape[1]))
                with self.assertRaises(ValueError):
                    decoder.step(damaged[-1])
                torch.testing.assert_close(expected, decoder.prefill(x, write_weight=w),
                                           atol=1e-10, rtol=1e-9)

    @torch.no_grad()
    def test_half_precision_output_promotes_before_overflow(self):
        cfg = SHRFConfig(d_model=1, n_trees=1, depth=0, r_key=1, d_value=1,
                         use_sketch=False, write_lag=0)
        layer = SHRFLayer(cfg).double()
        layer.W_k.zero_()
        layer.W_v.weight.fill_(1.)
        layer.W_o.weight.fill_(40000.)
        inputs = torch.tensor([[0.], [4.], [4.]], dtype=torch.float16)
        with self.decoder(layer) as decoder:
            expected = decoder.prefill(inputs.double())
            decoder.reset()
            output = decoder.prefill(inputs)
            self.assertEqual(output.dtype, torch.float64)
            torch.testing.assert_close(output, expected)
            decoder.reset()
            self.assertEqual(decoder.step(inputs[0]).dtype, torch.float16)
            for i in (1, 2):
                torch.testing.assert_close(decoder.step(inputs[i]), expected[i], check_dtype=False,
                                           atol=0., rtol=5e-4)

    @torch.no_grad()
    def test_adversarial_tiny_mass_shrinkage_matches_pytorch(self):
        # At tiny positive child mass, fit means and variances still affect the
        # shrinkage hierarchy even though that node's prediction is suppressed.
        torch.manual_seed(1)
        cfg = SHRFConfig(d_model=1, n_trees=1, depth=1, r_key=1, d_value=1,
                         use_sketch=False, tau=1e-3, kappa_min=1e-12,
                         kappa_max=1e6, ridge=1e-4, beam=2)
        layer = SHRFLayer(cfg).double()
        x = torch.randn(8, 1, dtype=torch.float64)
        w = torch.full((8,), 1e-8, dtype=torch.float64)
        w[0] = 0
        state = layer.init_state(1)
        expected = torch.stack([layer.step(row[None], state, write_weight=weight[None])[0][0]
                                for row, weight in zip(x, w, strict=True)])
        with self.decoder(layer) as decoder:
            stepped = torch.stack([decoder.step(row, write_weight=float(weight))
                                   for row, weight in zip(x, w, strict=True)])
            torch.testing.assert_close(stepped, expected, atol=1e-10, rtol=1e-9)
            decoder.reset()
            prefilled = decoder.prefill(x, write_weight=w)
            torch.testing.assert_close(prefilled, expected, atol=1e-10, rtol=1e-9)

    @torch.no_grad()
    def test_partial_prefill_exposes_prefix_and_retries_only_suffix(self):
        cfg = SHRFConfig(d_model=1, n_trees=1, depth=0, r_key=1, d_value=1,
                         use_sketch=False)
        layer = SHRFLayer(cfg).double()
        layer.W_k.fill_(1e90)
        damaged = torch.tensor([[0.], [1e60], [1.]], dtype=torch.float64)
        repaired = damaged.clone()
        repaired[1] = 1.
        with self.decoder(layer) as decoder, self.decoder(layer) as reference:
            expected = reference.prefill(repaired)
            storage = torch.empty_like(repaired)
            with self.assertRaises(NativePrefillError) as caught:
                decoder.prefill_into(damaged, storage)
            error = caught.exception
            self.assertIsInstance(error, ValueError)
            self.assertEqual(error.accepted, 1)
            self.assertEqual(error.accepted_count, 1)
            self.assertEqual(error.accepted_position, 1)
            self.assertEqual(error.partial_output.shape, (1, 1))
            torch.testing.assert_close(error.partial_output, expected[:1],
                                       atol=1e-10, rtol=1e-9)

            # The first token is already in native state. Replaying it would
            # corrupt successor binding, so continue strictly at position one.
            suffix = storage[error.accepted_position:]
            self.assertIsNone(decoder.prefill_into(repaired[error.accepted_position:], suffix))
            actual = torch.cat((error.partial_output, suffix))
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
            torch.testing.assert_close(error.partial_output, expected[:1],
                                       atol=1e-10, rtol=1e-9)

            decoder.reset()
            self.assertIsNone(decoder.prefill_into(repaired, storage))
            torch.testing.assert_close(storage, expected, atol=1e-10, rtol=1e-9)
            # Reusing every caller-owned output slot must not mutate the error's
            # previously exposed prefix.
            torch.testing.assert_close(error.partial_output, expected[:1],
                                       atol=1e-10, rtol=1e-9)

    @torch.no_grad()
    def test_caller_owned_fp64_outputs_and_storage_safety(self):
        torch.manual_seed(19)
        cfg = SHRFConfig(d_model=4, n_trees=1, depth=0, r_key=2, d_value=3,
                         use_sketch=False)
        layer = SHRFLayer(cfg).double()
        x = torch.randn(4, 4, dtype=torch.float64)
        w = torch.rand(4, dtype=torch.float64)
        state = layer.init_state(1)
        expected = torch.stack([layer.step(row[None], state, write_weight=weight[None])[0][0]
                                for row, weight in zip(x, w, strict=True)])
        with self.decoder(layer) as decoder:
            reused = torch.empty(4, dtype=torch.float64)
            for row, weight, wanted in zip(x, w, expected, strict=True):
                self.assertIsNone(decoder.step_into(row, reused, write_weight=float(weight)))
                torch.testing.assert_close(reused, wanted, atol=1e-10, rtol=1e-9)

            decoder.reset()
            prefilled = torch.empty_like(x)
            self.assertIsNone(decoder.prefill_into(x, prefilled, write_weight=w))
            torch.testing.assert_close(prefilled, expected, atol=1e-10, rtol=1e-9)
            empty = prefilled[:0]
            self.assertIsNone(decoder.prefill_into(x[:0], empty))

            with self.assertRaisesRegex(ValueError, "disjoint"):
                decoder.step_into(x[0], x[0])
            with self.assertRaisesRegex(ValueError, "disjoint"):
                decoder.prefill_into(x, x)
            with self.assertRaisesRegex(ValueError, "float64"):
                decoder.step_into(x[0], torch.empty(4, dtype=torch.float32))
            with self.assertRaisesRegex(ValueError, "without gradients"):
                decoder.step_into(x[0], torch.empty(4, dtype=torch.float64, requires_grad=True))
            with self.assertRaisesRegex(ValueError, "Native prefill weights"):
                decoder.prefill(x, write_weight=torch.ones(4, dtype=torch.complex128))
            version = reused._version
            decoder.step_into(x[0], reused)
            self.assertEqual(reused._version, version + 1)

            first = decoder.step(x[0])
            snapshot = first.clone()
            decoder.step(x[1])
            torch.testing.assert_close(first, snapshot)


if __name__ == "__main__":
    unittest.main()
