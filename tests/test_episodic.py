import random
import unittest
from collections import OrderedDict
from io import BytesIO
from unittest import mock

import torch

from shrf.episodic import EpisodicTier


def key(number, dtype=torch.float32):
    return torch.tensor([number, number + 1], dtype=dtype)


class EpisodicTierTest(unittest.TestCase):
    def assert_episode(self, episode, value, timestamp, version, occurrence, sequence):
        torch.testing.assert_close(episode.value, torch.tensor(value), atol=0, rtol=0)
        self.assertEqual((episode.timestamp, episode.version, episode.occurrence, episode.sequence),
                         (timestamp, version, occurrence, sequence))

    def assert_snapshot_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertEqual((left.dtype, left.shape), (right.dtype, right.shape))
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for name in left:
                self.assert_snapshot_equal(left[name], right[name])
        elif isinstance(left, list):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right, strict=True):
                self.assert_snapshot_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_nearest_handles_large_and_small_finite_vectors(self):
        for scale in (1e-300, 1e300):
            with self.subTest(scale=scale):
                tier = EpisodicTier(3)
                query = torch.tensor([scale, 0.], dtype=torch.float64)
                tier.write(-query, torch.tensor([0]))
                tier.write(query / 2, torch.tensor([1]))
                nearest, = tier.nearest(query, tolerance=scale)
                self.assertEqual(nearest.episode.value.item(), 1)
                self.assertEqual(nearest.distance, scale / 2)
                matches = tier.nearest(query, cosine=True, top_k=2)
                self.assertEqual([match.distance for match in matches], [0., 2.])

    def test_batched_stream_latest_revisions_and_tensor_isolation(self):
        tier = EpisodicTier(capacity=4)
        original_key = key(1)
        original_value = torch.tensor([10., 11.])
        key_before = original_key.clone()
        first = tier.write(original_key, original_value, timestamps=5, versions=7)
        original_key.fill_(99)
        original_value.fill_(99)
        self.assert_episode(first.written[0], [10., 11.], 5, 7, 1, 0)
        self.assertEqual(first.evicted, ())

        other = key(4)
        second_value = torch.tensor([20., 21.])
        latest_value = torch.tensor([30., 31.])
        result = tier.write(
            torch.stack((key_before, other, key_before)),
            torch.stack((second_value, torch.tensor([40., 41.]), latest_value)),
            timestamps=torch.tensor([8, 9, 6]), versions=[8, 1, 12],
        )
        self.assertEqual([x.occurrence for x in result.written], [2, 1, 3])
        latest = tier.query(key_before)
        self.assert_episode(latest, [30., 31.], 6, 12, 3, 3)
        self.assert_episode(tier.query(key_before, occurrence=2), [20., 21.], 8, 8, 2, 1)
        self.assert_episode(tier.query(other), [40., 41.], 9, 1, 1, 2)
        self.assertIsNone(tier.query(key_before, occurrence=4))
        self.assertEqual((len(tier), tier.revision_count), (2, 4))

        # Neither returned results nor subsequent input mutations alias storage.
        latest.key.fill_(100)
        latest.value.fill_(100)
        latest_value.fill_(100)
        torch.testing.assert_close(tier.query(key_before).value,
                                   torch.tensor([30., 31.]), atol=0, rtol=0)

        defaults = EpisodicTier(2).write(torch.stack((key_before, key_before)),
                                         torch.stack((second_value, latest_value)))
        self.assertEqual([x.timestamp for x in defaults.written], [0, 1])
        self.assertEqual([x.version for x in defaults.written], [1, 2])

    def test_exact_identity_and_adversarial_hash_collisions(self):
        plus_zero = torch.tensor([0.], dtype=torch.float32)
        minus_zero = torch.tensor([-0.], dtype=torch.float32)
        double_zero = torch.tensor([0.], dtype=torch.float64)
        integer_zero = torch.tensor([0], dtype=torch.int64)
        nan = torch.tensor([float("nan")], dtype=torch.float32)
        # Signed zero, dtype, and equal-looking NaNs must not be conflated.
        tier = EpisodicTier(8)
        for index, exact_key in enumerate((plus_zero, minus_zero, double_zero, integer_zero, nan)):
            tier.write(exact_key, torch.tensor([index]))
        for index, exact_key in enumerate((plus_zero, minus_zero, double_zero, integer_zero, nan)):
            torch.testing.assert_close(tier.query(exact_key).value,
                                       torch.tensor([index]), atol=0, rtol=0)
        self.assertEqual(len(tier), 5)

        # Force every full key into the same bucket: identity still uses bytes.
        with mock.patch("shrf.episodic._key_hash", return_value=-17):
            colliding = EpisodicTier(3)
            colliding_keys = [key(i) for i in range(4)]
            for i, exact_key in enumerate(colliding_keys[:3]):
                colliding.write(exact_key, torch.tensor([i]))
            colliding.write(colliding_keys[0], torch.tensor([10]))
            overflow = colliding.write(colliding_keys[3], torch.tensor([3]))
            # Revising zero does not refresh FIFO order, so key zero is evicted.
            self.assertEqual(len(overflow.evicted), 1)
            torch.testing.assert_close(overflow.evicted[0].key, colliding_keys[0])
            self.assertIsNone(colliding.query(colliding_keys[0]))
            self.assertEqual(colliding.query(colliding_keys[1]).value.item(), 1)
            self.assertEqual(colliding.query(colliding_keys[2]).value.item(), 2)
            self.assertEqual(colliding.query(colliding_keys[3]).value.item(), 3)
            removed = colliding.erase(colliding_keys[2])
            self.assertEqual(removed[0].value.item(), 2)
            self.assertEqual(colliding.query(colliding_keys[1]).value.item(), 1)

    def test_fifo_overflow_loses_all_revisions_and_retains_unrelated_facts(self):
        tier = EpisodicTier(2)
        tier.write(key(0), torch.tensor([0]), timestamps=30)
        tier.write(key(0), torch.tensor([1]), timestamps=10, versions=20)
        tier.write(key(1), torch.tensor([2]), timestamps=20)
        self.assertEqual(tier.time_range(10, 30)[0].value.item(), 1)
        self.assertEqual(tier.time_range(10, 30)[1].value.item(), 2)

        result = tier.write(key(2), torch.tensor([3]), timestamps=0)
        self.assertEqual(len(result.evicted), 1)
        eviction = result.evicted[0]
        self.assertEqual(eviction.reason, "capacity")
        torch.testing.assert_close(eviction.key, key(0))
        self.assertEqual([x.value.item() for x in eviction.revisions], [0, 1])
        self.assertIsNone(tier.query(key(0)))
        self.assertEqual([x.value.item() for x in tier.time_range()], [3, 2])
        self.assertEqual(tier.query(key(1)).value.item(), 2)
        self.assertEqual(tier.query(key(2)).value.item(), 3)

        # An update is not an insertion and cannot cause eviction.
        revision = tier.write(key(1), torch.tensor([4]))
        self.assertEqual(revision.evicted, ())
        self.assertEqual((len(tier), tier.revision_count), (2, 3))
        # Exact recall of key zero is gone, including its time-range history.
        self.assertEqual(tier.time_range(key=key(0)), ())

    def test_occurrence_time_ordering_selective_erase_and_clear(self):
        tier = EpisodicTier(3)
        tier.write(key(0), torch.tensor([0]), timestamps=3)
        tier.write(key(1), torch.tensor([1]), timestamps=2)
        tier.write(key(0), torch.tensor([2]), timestamps=1)
        tier.write(key(0), torch.tensor([3]), timestamps=2)
        ordered = tier.time_range()
        self.assertEqual([(x.value.item(), x.sequence) for x in ordered],
                         [(2, 2), (1, 1), (3, 3), (0, 0)])
        self.assertEqual([x.value.item() for x in tier.time_range(2, 3)], [1, 3])
        self.assertEqual([x.value.item() for x in tier.time_range(key=key(0))], [2, 3, 0])

        removed = tier.erase(key(0), occurrence=2)
        self.assertEqual(removed[0].value.item(), 2)
        self.assertIsNone(tier.query(key(0), occurrence=2))
        self.assertEqual(tier.query(key(0)).value.item(), 3)
        fourth = tier.write(key(0), torch.tensor([4])).written[0]
        self.assertEqual(fourth.occurrence, 4)  # Erasing does not reuse occurrence IDs.
        self.assertEqual(tier.erase(key(0), occurrence=-1)[0].value.item(), 4)
        self.assertEqual(tier.query(key(0)).value.item(), 3)
        self.assertEqual(tier.query(key(0), occurrence=1).value.item(), 0)
        self.assertEqual(tier.erase(key(9)), ())

        unrelated = tier.query(key(1))
        self.assertEqual([x.value.item() for x in tier.erase(key(0))], [0, 3])
        self.assertEqual(tier.query(key(1)).value, unrelated.value)
        self.assertEqual(len(tier), 1)
        self.assertEqual(tier.clear(), 1)
        self.assertEqual((len(tier), tier.revision_count, tier.time_range()), (0, 0, ()))
        self.assertEqual(tier.clear(), 0)

    def test_nearest_tolerance_cosine_top_k_and_deterministic_ties(self):
        tier = EpisodicTier(4)
        tier.write(torch.tensor([1., 0.]), torch.tensor([0]))
        tier.write(torch.tensor([2., 0.]), torch.tensor([1]))
        tier.write(torch.tensor([0., 1.]), torch.tensor([2]))
        tier.write(torch.tensor([2., 0.]), torch.tensor([3]))  # Only latest is ranked.
        matches = tier.nearest(torch.tensor([1.5, 0.]), top_k=2, tolerance=.5)
        self.assertEqual([x.episode.value.item() for x in matches], [0, 3])
        self.assertEqual([x.distance for x in matches], [.5, .5])
        self.assertEqual(tier.nearest(torch.tensor([1.5, 0.]), tolerance=.49, top_k=3), ())

        cosine = tier.nearest(torch.tensor([10., 0.]), cosine=True, top_k=3)
        self.assertEqual([x.episode.value.item() for x in cosine], [0, 3, 2])
        self.assertTrue(torch.allclose(torch.tensor([x.distance for x in cosine]),
                                       torch.tensor([0., 0., 1.])))
        zero = tier.nearest(torch.zeros(2), cosine=True, top_k=3)
        self.assertEqual([x.episode.value.item() for x in zero], [0, 3, 2])
        self.assertEqual([x.distance for x in zero], [1., 1., 1.])
        with self.assertRaises(ValueError):
            tier.nearest(torch.tensor([float("nan"), 0.]))
        with self.assertRaises(ValueError):
            tier.nearest(torch.zeros(2), tolerance=-1)

    def test_weights_only_snapshot_restore_preserves_gaps_and_independence(self):
        tier = EpisodicTier(3)
        tier.write(key(0), torch.tensor([0]), timestamps=4)
        tier.write(key(1), torch.tensor([1]), timestamps=5)
        tier.write(key(0), torch.tensor([2]), timestamps=6, versions=50)
        tier.erase(key(0), occurrence=1)
        snapshot = tier.snapshot()
        buffer = BytesIO()
        torch.save(snapshot, buffer)
        buffer.seek(0)
        restored = EpisodicTier.restore(torch.load(buffer, weights_only=True))
        self.assert_snapshot_equal(restored.snapshot(), snapshot)
        self.assertIsNone(restored.query(key(0), occurrence=1))
        self.assert_episode(restored.query(key(0)), [2], 6, 50, 2, 2)

        # Restored and original tensors/snapshots own disjoint storage.
        restored.query(key(1)).value.fill_(99)
        snapshot["facts"][0]["key"].fill_(99)
        self.assertEqual(tier.query(key(1)).value.item(), 1)
        self.assertFalse(torch.equal(tier.query(key(0)).key, snapshot["facts"][0]["key"]))
        continuation = restored.write(key(0), torch.tensor([3])).written[0]
        self.assertEqual(continuation.occurrence, 3)
        self.assertEqual(continuation.sequence, 3)
        self.assertIsNone(tier.query(key(0), occurrence=3))

        malformed = restored.snapshot()
        malformed["facts"][0]["revisions"][0]["occurrence"] = 100
        with self.assertRaisesRegex(ValueError, "revision metadata"):
            EpisodicTier.restore(malformed)

    def test_input_validation_is_transactional(self):
        tier = EpisodicTier(1)
        tier.write(key(0), torch.tensor([0]))
        with self.assertRaises(TypeError):
            tier.write(torch.stack((key(1), key(2))), torch.zeros(2, 1), timestamps=[1, 1.5])
        self.assertEqual(len(tier), 1)
        self.assertIsNone(tier.query(key(1)))
        with self.assertRaises(ValueError):
            tier.write(torch.zeros(2, 2), torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            tier.write(key(1), torch.tensor([1]), versions=-1)
        with self.assertRaises(ValueError):
            tier.query(key(0), occurrence=0)
        with self.assertRaises(ValueError):
            tier.time_range(4, 3)
        with self.assertRaises(ValueError):
            EpisodicTier(0)

    def test_randomized_against_reference_ordered_dict(self):
        rng = random.Random(8128)
        capacity = 7
        tier = EpisodicTier(capacity)
        reference = OrderedDict()
        sequence = 0

        def exact_key(number):
            return torch.tensor([number, number % 3], dtype=torch.int64)

        def check_episode(episode, expected):
            value, timestamp, version, occurrence, seq = expected
            self.assertEqual(episode.value.item(), value)
            self.assertEqual((episode.timestamp, episode.version,
                              episode.occurrence, episode.sequence),
                             (timestamp, version, occurrence, seq))

        for value in range(400):
            operation = rng.random()
            number = rng.randrange(20)
            if operation < .65:
                timestamp = rng.randrange(50) if rng.random() < .8 else sequence
                version = rng.randrange(1000) if rng.random() < .5 else None
                expected_evicted = None
                if number not in reference and len(reference) == capacity:
                    old_number, old_fact = next(iter(reference.items()))
                    expected_evicted = (old_number, list(old_fact["revisions"]))
                    del reference[old_number]
                if number not in reference:
                    reference[number] = {"insertion": sequence, "revisions": [],
                                         "occurrence_count": 0}
                fact = reference[number]
                fact["occurrence_count"] += 1
                occurrence = fact["occurrence_count"]
                expected = (value, timestamp, occurrence if version is None else version,
                            occurrence, sequence)
                fact["revisions"].append(expected)
                versions = None if version is None else version
                result = tier.write(exact_key(number), torch.tensor([value]),
                                    timestamps=timestamp, versions=versions)
                check_episode(result.written[0], expected)
                if expected_evicted is None:
                    self.assertEqual(result.evicted, ())
                else:
                    old_number, old_revisions = expected_evicted
                    self.assertEqual(len(result.evicted), 1)
                    self.assertTrue(torch.equal(result.evicted[0].key, exact_key(old_number)))
                    self.assertEqual(len(result.evicted[0].revisions), len(old_revisions))
                    for episode, expected_old in zip(result.evicted[0].revisions,
                                                     old_revisions, strict=True):
                        check_episode(episode, expected_old)
                sequence += 1
            elif operation < .77:
                expected = reference.get(number, {"revisions": []})["revisions"]
                removed = tier.erase(exact_key(number))
                self.assertEqual(len(removed), len(expected))
                for episode, old in zip(removed, expected, strict=True):
                    check_episode(episode, old)
                reference.pop(number, None)
            elif operation < .86:
                fact = reference.get(number)
                occurrence = rng.randrange(1, 5)
                expected = None if fact is None else next(
                    (old for old in fact["revisions"] if old[3] == occurrence), None)
                removed = tier.erase(exact_key(number), occurrence=occurrence)
                if expected is None:
                    self.assertEqual(removed, ())
                else:
                    check_episode(removed[0], expected)
                if fact is not None and expected is not None:
                    fact["revisions"].remove(expected)
                    if not fact["revisions"]:
                        del reference[number]
            elif operation < .88:
                self.assertEqual(tier.clear(), len(reference))
                reference.clear()
                sequence = 0
            else:
                # Missing and present exact lookups are both part of every run.
                fact = reference.get(number)
                episode = tier.query(exact_key(number))
                if fact is None:
                    self.assertIsNone(episode)
                else:
                    check_episode(episode, fact["revisions"][-1])

            self.assertEqual(len(tier), len(reference))
            self.assertEqual(tier.revision_count,
                             sum(len(fact["revisions"]) for fact in reference.values()))
            for candidate in range(20):
                fact = reference.get(candidate)
                latest = tier.query(exact_key(candidate))
                if fact is None:
                    self.assertIsNone(latest)
                    continue
                check_episode(latest, fact["revisions"][-1])
                for occurrence in range(1, fact["occurrence_count"] + 1):
                    episode = tier.query(exact_key(candidate), occurrence=occurrence)
                    expected = next((old for old in fact["revisions"]
                                     if old[3] == occurrence), None)
                    if expected is None:
                        self.assertIsNone(episode)
                    else:
                        check_episode(episode, expected)

            if value % 17 == 0:
                start, end = sorted((rng.randrange(55), rng.randrange(55)))
                episodes = tier.time_range(start, end)
                expected = sorted((old for fact in reference.values() for old in fact["revisions"]
                                   if start <= old[1] < end),
                                  key=lambda old: (old[1], old[4]))
                self.assertEqual(len(episodes), len(expected))
                for episode, old in zip(episodes, expected, strict=True):
                    check_episode(episode, old)
            if value % 101 == 0:
                restored = EpisodicTier.restore(tier.snapshot())
                self.assert_snapshot_equal(restored.snapshot(), tier.snapshot())


if __name__ == "__main__":
    unittest.main()
