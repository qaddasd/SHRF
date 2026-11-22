"""Synthetic contract tests for the benchmark harness (no trained checkpoint)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from experiments import run_all
from experiments.harness import evaluate, masked_loss_acc


class FixedModel(nn.Module):
    """A decoder with known predictions and an embedding hook for perturbations."""

    def __init__(self, prediction=1):
        super().__init__()
        self.embed = nn.Embedding(4, 4)
        self.prediction = prediction
        self.cfg = SimpleNamespace(d_model=4)
        self.seen = []

    def forward(self, ids, states=None, *, write_weight=None):
        self.seen.append(ids.detach().cpu().clone())
        self.embed(ids)  # Activate noise/rank hooks without changing known logits.
        logits = torch.full((*ids.shape, 4), -4.0, device=ids.device)
        logits[..., self.prediction] = 4.0
        return logits, states, logits.sum() * 0.0


def fixed_task(batch, device="cpu", empty=False, random_ids=False):
    shape = (batch, 3)
    ids = (torch.randint(4, shape, device=device) if random_ids
           else torch.ones(shape, dtype=torch.long, device=device))
    targets = torch.ones(shape, dtype=torch.long, device=device)
    mask = torch.zeros(shape, dtype=torch.bool, device=device) if empty else torch.ones_like(targets, dtype=torch.bool)
    return ids, targets, mask, 4, {"write_weight": torch.zeros(shape, device=device), "prefix": 1}


class HarnessContractTest(unittest.TestCase):
    def test_empty_training_mask_is_differentiable_but_has_no_accuracy(self):
        logits = torch.randn(2, 3, 4, requires_grad=True)
        targets = torch.ones(2, 3, dtype=torch.long)
        loss, accuracy = masked_loss_acc(logits, targets, torch.zeros(2, 3, dtype=torch.bool))
        self.assertIsNone(accuracy)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertEqual(logits.grad.abs().sum().item(), 0.0)

    def test_empty_evaluation_mask_has_null_metrics_and_episode_outcomes(self):
        result = evaluate(FixedModel(), fixed_task, {"empty": True}, batch=2, batches=2,
                          return_episodes=True)
        self.assertEqual(result["targets"], 0)
        self.assertIsNone(result["accuracy"])
        self.assertIsNone(result["loss"])
        self.assertEqual(len(result["episodes"]), 4)
        for episode in result["episodes"]:
            self.assertEqual(episode["targets"], 0)
            self.assertIsNone(episode["accuracy"])
            self.assertIsNone(episode["loss"])

    def test_exact_and_negative_controls(self):
        exact = evaluate(FixedModel(prediction=1), fixed_task, {}, batch=2, batches=2,
                         return_episodes=True)
        negative = evaluate(FixedModel(prediction=0), fixed_task, {}, batch=2, batches=2,
                            return_episodes=True)
        self.assertEqual(exact["accuracy"], 1.0)
        self.assertEqual(negative["accuracy"], 0.0)
        self.assertTrue(all(item["correct"] == 3 for item in exact["episodes"]))
        self.assertTrue(all(item["correct"] == 0 for item in negative["episodes"]))

        exact_rollout = evaluate(FixedModel(prediction=1), fixed_task, {}, batch=2, batches=1,
                                 rollout=True, return_episodes=True)
        negative_rollout = evaluate(FixedModel(prediction=0), fixed_task, {}, batch=2, batches=1,
                                    rollout=True, return_episodes=True)
        self.assertEqual(exact_rollout["exact_span"], 1.0)
        self.assertEqual(negative_rollout["exact_span"], 0.0)
        self.assertTrue(all(item["exact_span"] == 1.0 for item in exact_rollout["episodes"]))

    def test_separate_streams_pair_episodes_across_corruption_controls(self):
        baseline = FixedModel()
        noisy = FixedModel()
        projected = FixedModel()
        evaluate(baseline, fixed_task, {"random_ids": True}, batch=2, batches=3, seed=91)
        evaluate(noisy, fixed_task, {"random_ids": True}, batch=2, batches=3, seed=91, noise=0.5)
        evaluate(projected, fixed_task, {"random_ids": True}, batch=2, batches=3, seed=91,
                 collapse_rank=2)
        for actual in noisy.seen + projected.seen:
            self.assertTrue(any(torch.equal(actual, expected) for expected in baseline.seen))
        self.assertEqual(len(baseline.seen), len(noisy.seen))
        self.assertEqual(len(baseline.seen), len(projected.seen))
        for base, other in zip(baseline.seen, noisy.seen, strict=True):
            self.assertTrue(torch.equal(base, other))
        for base, other in zip(baseline.seen, projected.seen, strict=True):
            self.assertTrue(torch.equal(base, other))

        # Independent streams also leave a caller's paired experimental design intact.
        model = FixedModel()
        torch.manual_seed(812)
        state = torch.get_rng_state().clone()
        evaluate(model, fixed_task, {}, batches=0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_legacy_mode_remains_explicitly_reproducible(self):
        first, second = FixedModel(), FixedModel()
        evaluate(first, fixed_task, {"random_ids": True}, batch=2, batches=2, seed=17,
                 rng_mode="legacy", noise=0.1)
        evaluate(second, fixed_task, {"random_ids": True}, batch=2, batches=2, seed=17,
                 rng_mode="legacy", noise=0.1)
        for left, right in zip(first.seen, second.seen, strict=True):
            self.assertTrue(torch.equal(left, right))
        with self.assertRaises(ValueError):
            evaluate(FixedModel(), fixed_task, {}, batches=0, rng_mode="unknown")


class RunAllContractTest(unittest.TestCase):
    def test_atomic_write_preserves_previous_json_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            run_all._atomic_write_json(output, {"status": "complete", "runs": {}})
            previous = output.read_bytes()
            with self.assertRaises(TypeError):
                run_all._atomic_write_json(output, {"not_json": object()})
            self.assertEqual(output.read_bytes(), previous)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    @mock.patch("experiments.run_all._source_metadata", return_value={"commit": "synthetic"})
    @mock.patch("experiments.run_all.evaluate", return_value={"accuracy": 1.0, "targets": 1})
    @mock.patch("experiments.run_all.train_eval")
    def test_run_report_controls_status_and_decoy_oracle(self, train_mock, eval_mock, source_mock):
        def synthetic_train(*args, **kwargs):
            return {"eval": {"accuracy": 1.0}, "query_only": {"accuracy": 0.0}}, FixedModel()

        train_mock.side_effect = synthetic_train
        statuses = []
        atomic_write = run_all._atomic_write_json

        def recording_write(path, report):
            statuses.append((report["status"], len(report["runs"])))
            atomic_write(path, report)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            argv = ["run_all", "--steps", "0", "--batch", "1", "--long", "8",
                    "--oracle-writes", "--per-episode", "--output", str(output)]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("experiments.run_all._atomic_write_json", side_effect=recording_write):
                run_all.main()

            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["rng_mode"], "separate")
            self.assertEqual(report["source"], {"commit": "synthetic"})
            self.assertIn("python", report["environment"])
            self.assertEqual(len(report["runs"]), 5)
            self.assertEqual(statuses[0], ("partial", 0))
            self.assertEqual(statuses[-1], ("complete", 5))
            self.assertTrue(all(status == "partial" for status, _ in statuses[1:-1]))
            decoy_calls = [call for call in eval_mock.call_args_list
                           if "decoy_fraction" in call.args[2]]
            self.assertEqual(len(decoy_calls), 4)
            self.assertTrue(all(call.kwargs["oracle"] for call in decoy_calls))
            self.assertTrue(all(call.kwargs["oracle"] for call in eval_mock.call_args_list))
            self.assertTrue(all(call.kwargs["rng_mode"] == "separate"
                                for call in eval_mock.call_args_list))
            self.assertTrue(all(call.kwargs["return_episodes"]
                                for call in eval_mock.call_args_list))
            self.assertTrue(all(call.kwargs["return_episodes"]
                                for call in train_mock.call_args_list))


if __name__ == "__main__":
    unittest.main()
