import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.tape import IDTape, TapeConflictError


class TapeTest(unittest.TestCase):
    @torch.no_grad()
    def test_checkpoint_restores_archive_and_idempotent_replay(self):
        torch.manual_seed(14)
        layer = SHRFLayer(SHRFConfig(d_model=4, r_key=2, d_value=2, depth=2, decay=.95))
        x = torch.randn(1, 12, 4)
        with tempfile.TemporaryDirectory() as tmp:
            for path in (":memory:", Path(tmp) / "out.sqlite"):
                with IDTape(path, wal=True, checkpoint_mode="reference") as tape:
                    st = layer.init_state(1, tape=tape)
                    layer(x[:, :6], st)
                    buf = BytesIO()
                    torch.save(st, buf)
                    expected, _ = layer(x[:, 6:], st)
                    buf.seek(0)
                    restored = torch.load(buf, weights_only=False)
                    with restored.tape:
                        out, _ = layer(x[:, 6:], restored)
                        torch.testing.assert_close(expected, out)
                        self.assertEqual(restored.tape.recover_time(0, 12).time.tolist(), list(range(1, 12)))
                        if path != ":memory:":
                            self.assertEqual(restored.tape.db.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    def test_file_checkpoint_loads_without_original_path(self):
        k, v = torch.ones(1, 2, 1, 2), torch.ones(1, 2, 3)
        gate = torch.ones(1, 2)
        leaves = torch.ones(1, 2, 1, 1, dtype=torch.long)
        buf = BytesIO()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.sqlite"
            with IDTape(path, wal=True) as tape:
                tape.record(torch.tensor([0]), k, v, gate, leaves, torch.ones_like(leaves))
                torch.save(tape, buf)
        buf.seek(0)
        with torch.load(buf, weights_only=False) as restored:
            self.assertEqual(restored.path, ":memory:")
            torch.testing.assert_close(restored.recover_time(0, 2).value, v[0])

    def test_retry_conflict_rolls_back_without_overwriting_history(self):
        k, v = torch.ones(1, 2, 1, 2), torch.zeros(1, 2, 3)
        gate = torch.ones(1, 2)
        leaves = torch.ones(1, 2, 1, 1, dtype=torch.long)
        mass = torch.ones_like(leaves, dtype=torch.float32)
        with IDTape() as tape:
            tape.record(torch.tensor([1]), k, v, gate, leaves, mass)
            tape.record(torch.tensor([1]), k, v, gate, leaves, mass)
            for changed_v, changed_leaf in ((v + 1, leaves), (v, leaves + 1)):
                with self.assertRaisesRegex(TapeConflictError, "t=1"):
                    tape.record(torch.tensor([0]), k, changed_v, gate, changed_leaf, mass)
                self.assertEqual(tape.recover_time(0, 3).time.tolist(), [1, 2])
            torch.testing.assert_close(tape.recover_time(0, 3).value, v[0])
            with self.assertRaisesRegex(TapeConflictError, "omitted"):
                tape.record(torch.tensor([1]), k, v, torch.zeros_like(gate), leaves, mass)

    def test_duplicate_retry_preserves_outer_transaction(self):
        with IDTape() as tape:
            ids = torch.ones(1, 2, 1, 1)
            gate = torch.ones(1, 2)
            args = (torch.tensor([0]), ids, ids.squeeze(-2), gate, ids.long(), ids)
            tape.db.execute("BEGIN")
            tape.record(*args)
            tape.record(*args)
            self.assertTrue(tape.db.in_transaction)
            tape.db.rollback()
            self.assertIsNone(tape.recover_time(0, 2))

    def test_archive_rejects_shape_and_dtype_drift_even_after_legacy_restore(self):
        keys = torch.ones(1, 2, 1, 2)
        values = torch.ones(1, 2, 3)
        leaves = torch.zeros(1, 2, 1, 1, dtype=torch.long)
        mass = torch.ones_like(leaves, dtype=torch.float32)
        gate = torch.ones(1, 2)
        with IDTape() as tape:
            tape.record(torch.tensor([0]), keys, values, gate, leaves, mass)
            tape.db.execute("DROP TABLE observation_schema")
            data = BytesIO()
            torch.save(tape, data)
        data.seek(0)
        with torch.load(data, weights_only=False) as restored:
            for key, value in ((keys[..., :1], values), (keys, values.double())):
                with self.assertRaisesRegex(TapeConflictError, "observation schema"):
                    restored.record(torch.tensor([2]), key, value, gate, leaves, mass)
            restored.record(torch.tensor([2]), keys, values, gate, leaves, mass)
            with self.assertRaisesRegex(TapeConflictError, "observation schema"):
                restored.record(torch.tensor([4]), keys.double(), values, gate, leaves, mass)
            record = restored.recover_time(0, 6)
            self.assertEqual(record.time.tolist(), [0, 1, 2, 3])
            torch.testing.assert_close(record.value, values[0].repeat(2, 1))

    @torch.no_grad()
    def test_conflict_in_later_chunk_keeps_archive_and_recurrent_state_at_entry(self):
        layer = SHRFLayer(SHRFConfig(d_model=2, n_trees=1, depth=1, r_key=2, d_value=2,
                                    chunk_size=2, context_lags=1, decay=.9, write_lag=0))
        with IDTape() as tape:
            future = layer.init_state(1, tape=tape)
            future.count.fill_(4)
            layer(torch.ones(1, 1, 2), future)
            state = layer.init_state(1, tape=tape)
            layer(torch.zeros(1, 2, 2), state)
            initial = {name: value.clone() for name, value in vars(state).items()
                       if isinstance(value, torch.Tensor)}
            with self.assertRaisesRegex(TapeConflictError, "t=4"):
                layer(torch.zeros(1, 4, 2), state)
            for name, value in initial.items():
                torch.testing.assert_close(getattr(state, name), value, atol=0, rtol=0)
            self.assertEqual(tape.recover_time(0, 6).time.tolist(), [0, 1, 4])
            self.assertFalse(tape.db.in_transaction)
            layer(torch.zeros(1, 2, 2), state)
            self.assertEqual(state.count.tolist(), [4])
            self.assertEqual(tape.recover_time(0, 6).time.tolist(), [0, 1, 2, 3, 4])

    @torch.no_grad()
    def test_masked_batch_does_not_check_future_archive_positions_as_omitted(self):
        layer = SHRFLayer(SHRFConfig(d_model=2, n_trees=1, depth=0, r_key=2, d_value=2, write_lag=0))
        with IDTape() as tape:
            tokens = torch.ones(2, 1, 2)
            layer(tokens, layer.init_state(2, tape=tape))
            replay = layer.init_state(2, tape=tape)
            layer(tokens, replay, valid_mask=torch.tensor([[False], [True]]))
            self.assertEqual(replay.count.tolist(), [0, 1])
            layer(tokens, replay, valid_mask=torch.tensor([[True], [False]]))
            self.assertEqual(replay.count.tolist(), [1, 1])
            for batch in range(2):
                self.assertEqual(tape.recover_time(0, 2, batch=batch).time.tolist(), [0])

    def test_persist_exact_rows_by_batch_tree_and_time(self):
        k, v = torch.randn(2, 7, 2, 4), torch.randn(2, 7, 5)
        route = torch.ones(2, 7, 2, 1, dtype=torch.long)
        gate = torch.linspace(0,1,7).expand(2,-1)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"archive.sqlite"
            with IDTape(path) as tape:
                tape.record(torch.tensor([0,2]), k, v, gate, route, torch.ones_like(route)*.25)
            with IDTape(path) as tape:
                out = tape.recover(1, 1, 4, 8, batch=1, limit=3)
                self.assertEqual(out.time.tolist(), [4,5,6])
                torch.testing.assert_close(out.key, k[1,2:5,1], atol=0, rtol=0)
                torch.testing.assert_close(out.value, v[1,2:5], atol=0, rtol=0)
                torch.testing.assert_close(out.weight, gate[1,2:5]*.25, atol=0, rtol=0)
                self.assertIsNone(tape.recover(0,0,0,8))


class TapeBlobValidationTest(unittest.TestCase):
    def test_round_trip_supported_float_shapes(self):
        arrays = (
            np.array(3.5, dtype=np.float32),
            np.array([], dtype=np.float16),
            np.arange(24, dtype=np.float32).reshape(2, 3, 4),
            np.array([[-1.5, 0, 2.25]], dtype=np.float64),
        )
        for array in arrays:
            with self.subTest(dtype=array.dtype, shape=array.shape):
                decoded = IDTape._decode(IDTape._encode(array))
                self.assertEqual(decoded.dtype, array.dtype)
                self.assertEqual(decoded.shape, array.shape)
                np.testing.assert_array_equal(decoded, array)

    def test_rejects_every_truncation_and_trailing_bytes(self):
        encoded = IDTape._encode(np.arange(6, dtype=np.float32).reshape(2, 3))
        for size in range(len(encoded)):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    IDTape._decode(encoded[:size])
        for suffix in (b"\x00", b"junk"):
            with self.assertRaisesRegex(ValueError, "Trailing"):
                IDTape._decode(encoded + suffix)

    def test_rejects_unsupported_dtype_and_excess_ndim(self):
        for width in (0, 1, 3, 16, 255):
            with self.subTest(width=width):
                with self.assertRaisesRegex(ValueError, "float width"):
                    IDTape._decode(bytes((width, 0)))
        with self.assertRaisesRegex(ValueError, "ndim"):
            IDTape._decode(bytes((4, IDTape._MAX_NDIM + 1)))

    def test_rejects_shape_overflow_and_enforces_resource_limit_without_allocating(self):
        for dimensions in ([2**32 - 1, 2**32 - 1], [0, 2**32 - 1, 2**32 - 1]):
            huge_shape = bytes((8, len(dimensions))) + np.array(dimensions, dtype="<u4").tobytes()
            with self.assertRaisesRegex(ValueError, "exceeds"):
                IDTape._decode(huge_shape)
        encoded = IDTape._encode(np.arange(4, dtype=np.float32))
        with patch.object(IDTape, "_MAX_ARRAY_BYTES", 8):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                IDTape._decode(encoded)

    def test_corrupted_database_blob_is_not_silently_recovered(self):
        ids = torch.ones(1, 1, 1, 1)
        args = (torch.tensor([0]), ids, ids.squeeze(-2), torch.ones(1, 1), ids.long(), ids)
        with IDTape() as tape:
            tape.record(*args)
            tape.db.execute("UPDATE obs SET key=? WHERE batch=0 AND t=0", (b"\x04\x01\x01",))
            with self.assertRaisesRegex(ValueError, "Truncated"):
                tape.recover_time(0, 1)


class TapeRecoveryContractTest(unittest.TestCase):
    @staticmethod
    def _populated_tape():
        tape = IDTape()
        times = np.arange(10, 15)
        key = torch.tensor(times[:, None] * np.array([1, 10]), dtype=torch.float32)
        value = torch.tensor(times[:, None] * np.array([1, -1, 100]), dtype=torch.float32)
        tape.record(torch.tensor([10]), key[None, :, None], value[None],
                    torch.ones(1, 5), torch.zeros(1, 5, 1, 1, dtype=torch.long),
                    torch.full((1, 5, 1, 1), .5))
        return tape

    def test_exact_earliest_latest_and_coverage_metadata(self):
        with self._populated_tape() as tape:
            full = tape.recover(0, 0, 10, 15)
            self.assertEqual((full.found, full.total, full.truncated, full.coverage),
                             (5, 5, False, (10, 15)))
            for method in (lambda **kw: tape.recover(0, 0, 10, 15, **kw),
                           lambda **kw: tape.recover_time(10, 15, **kw)):
                earliest = method(limit=2)
                latest = method(limit=2, mode="latest")
                self.assertEqual(earliest.time.tolist(), [10, 11])
                self.assertEqual((earliest.found, earliest.total, earliest.truncated, earliest.coverage),
                                 (2, 5, True, (10, 12)))
                self.assertEqual(latest.time.tolist(), [13, 14])
                self.assertEqual((latest.found, latest.total, latest.truncated, latest.coverage),
                                 (2, 5, True, (13, 15)))
                exact = method(limit=5, mode="exact")
                self.assertEqual(exact.time.tolist(), [10, 11, 12, 13, 14])
                self.assertFalse(exact.truncated)
                with self.assertRaisesRegex(ValueError, "5 records.*limit=4"):
                    method(limit=4, mode="exact")
                self.assertIsNone(tape.recover(0, 0, 50, 60, limit=2, mode="latest"))

    def test_recovery_rejects_invalid_mode_and_does_not_return_empty_recovery(self):
        with self._populated_tape() as tape:
            with self.assertRaisesRegex(ValueError, "mode"):
                tape.recover_time(10, 15, mode="newest")
            with self.assertRaisesRegex(ValueError, "limit"):
                tape.recover(0, 0, 10, 15, limit=0, mode="latest")
            with self.assertRaisesRegex(ValueError, "interval"):
                tape.recover_time(15, 10)
            self.assertIsNone(tape.recover_time(10, 10))

    def test_model_based_random_replay_and_bounded_reads(self):
        rng = np.random.default_rng(193)
        model = {}

        def observation(times):
            key = np.stack((times, times + .5), axis=-1).astype(np.float32)
            value = np.stack((times, -times, times * times), axis=-1).astype(np.float32)
            return key[:, None], value

        with IDTape() as tape:
            initial_key, initial_value = observation(np.array([0], dtype=np.float32))
            tape.record(torch.tensor([0]), torch.from_numpy(initial_key[None]),
                        torch.from_numpy(initial_value[None]), torch.ones(1, 1),
                        torch.zeros(1, 1, 1, 1, dtype=torch.long), torch.ones(1, 1, 1, 1))
            model[0] = (initial_key[0], initial_value[0])
            for _ in range(40):
                start = int(rng.integers(0, 25))
                times = np.arange(start, start + int(rng.integers(1, 6)), dtype=np.float32)
                key, value = observation(times)
                integer_times = times.astype(np.int64)
                tape.record(torch.tensor([start]), torch.from_numpy(key[None]),
                            torch.from_numpy(value[None]), torch.ones(1, len(times)),
                            torch.zeros(1, len(times), 1, 1, dtype=torch.long),
                            torch.ones(1, len(times), 1, 1))
                model.update((int(t), (k, v)) for t, k, v in zip(integer_times, key, value, strict=True))

            previous = tape.recover_time(0, 40).value.clone()
            changed = torch.zeros(1, 1, 1, 2)
            with self.assertRaises(TapeConflictError):
                tape.record(torch.tensor([0]), changed, torch.ones(1, 1, 3), torch.ones(1, 1),
                            torch.zeros(1, 1, 1, 1, dtype=torch.long), torch.ones(1, 1, 1, 1))
            torch.testing.assert_close(tape.recover_time(0, 40).value, previous)

            for _ in range(25):
                start, end = sorted(rng.integers(0, 35, size=2).tolist())
                expected = [t for t in sorted(model) if start <= t < end]
                limit = int(rng.integers(1, 6))
                mode = ("earliest", "latest")[int(rng.integers(0, 2))]
                selected = expected[:limit] if mode == "earliest" else expected[-limit:]
                for actual in (tape.recover_time(start, end, limit=limit, mode=mode),
                               tape.recover(0, 0, start, end, limit=limit, mode=mode)):
                    if not expected:
                        self.assertIsNone(actual)
                        continue
                    self.assertEqual(actual.time.tolist(), selected)
                    self.assertEqual(actual.total, len(expected))
                    self.assertEqual(actual.found, len(selected))
                    self.assertEqual(actual.truncated, len(expected) > limit)
                    self.assertEqual(actual.coverage, (selected[0], selected[-1] + 1))
                exact = tape.recover_time(start, end, limit=max(limit, len(expected)), mode="exact")
                if expected:
                    self.assertEqual(exact.time.tolist(), expected)
                    torch.testing.assert_close(exact.value,
                                               torch.from_numpy(np.stack([model[t][1] for t in expected])))


class TapeCheckpointFaultTest(unittest.TestCase):
    def test_checkpoint_rejects_outer_transaction_and_preserves_rollback(self):
        ids = torch.ones(1, 1, 1, 1)
        args = (torch.tensor([0]), ids, ids.squeeze(-2), torch.ones(1, 1), ids.long(), ids)
        with tempfile.TemporaryDirectory() as tmp:
            for checkpoint_mode in ("snapshot", "reference"):
                with self.subTest(mode=checkpoint_mode), IDTape(
                        Path(tmp) / f"{checkpoint_mode}.sqlite", checkpoint_mode=checkpoint_mode) as tape:
                    tape.db.execute("BEGIN")
                    tape.record(*args)
                    self.assertTrue(tape.db.in_transaction)
                    with self.assertRaisesRegex(RuntimeError, "active outer transaction"):
                        torch.save(tape, BytesIO())
                    self.assertTrue(tape.db.in_transaction)
                    tape.db.rollback()
                    self.assertIsNone(tape.recover_time(0, 1))
