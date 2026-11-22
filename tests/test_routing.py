import itertools
import unittest

import torch

from shrf import SHRFConfig, SHRFLayer
from shrf.routing import Routing, soft_split_diagnostics


class RoutingTest(unittest.TestCase):
    def test_beam_mass_and_stable_ties(self):
        route = Routing(2, 3, 4, 0.2, 0.3, 2, 15)
        levels = route(torch.zeros(5, 2, 4))
        self.assertEqual(levels[-1].node[0, 0].tolist(), [8, 9])
        self.assertEqual([float(level.mass[0, 0].sum()) for level in levels], [1., 1., .5, .25])
        for previous, curr in itertools.pairwise(levels):
            torch.testing.assert_close(curr.node//2, previous.node.gather(-1, curr.parent))

    def test_calibration_invalidates_stale_state(self):
        torch.manual_seed(5)
        layer = SHRFLayer(SHRFConfig(d_model=4, n_trees=1, depth=1, r_key=4, d_value=1, dir_mix=1.0))
        old = layer.init_state(1)
        k = torch.randn(600, 1, 4)
        v = k[:, 0, :1].square()
        layer.refine_directions(k, v)
        self.assertGreater(layer.routing.dirs[0, 1, 0].abs().item(), .85)
        with self.assertRaisesRegex(ValueError, "Routing changed"):
            layer(torch.randn(1, 3, 4), old)

    def test_load_balance_weight_rejects_nonfinite_and_negative_values(self):
        for weight in (float("nan"), float("inf"), float("-inf"), -0.01):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "load_balance_weight"):
                SHRFConfig(load_balance_weight=weight)
        self.assertEqual(SHRFConfig(load_balance_weight=0).load_balance_weight, 0)

    def test_calibration_and_refine_validate_min_support(self):
        route = Routing(1, 2, 4, 0.2, 0.3, 2, 15)
        keys = torch.empty(0, 1, 4)
        values = torch.empty(0, 1)
        for min_support in (0, -1, 1.0, 2.5, True):
            with self.subTest(min_support=min_support), self.assertRaisesRegex(ValueError, "min_support"):
                route.calibrate(keys, values, 0.05, min_support)

        layer = SHRFLayer(SHRFConfig(d_model=4, n_trees=1, depth=1, r_key=4, d_value=1))
        with self.assertRaisesRegex(ValueError, "min_support"):
            layer.refine_directions(keys, values, min_support=0)

    def test_calibration_safely_skips_empty_nodes(self):
        route = Routing(1, 2, 4, 0.2, 0.3, 2, 15)
        old_dirs, old_theta = route.dirs.clone(), route.theta.clone()
        route.calibrate(torch.empty(0, 1, 4), torch.empty(0, 1), 0.05, min_support=1)
        torch.testing.assert_close(route.dirs, old_dirs)
        torch.testing.assert_close(route.theta, old_theta)

    def test_soft_split_diagnostics_match_weighted_rss_and_ess(self):
        keys = torch.zeros(3, 1, dtype=torch.float64)
        values = torch.tensor([[1.], [2.], [4.]], dtype=torch.float64)
        mass = torch.tensor([1., 2., 3.], dtype=torch.float64)
        right = torch.tensor([.2, .5, .8], dtype=torch.float64)
        left_mass, right_mass = mass * (1-right), mass * right

        def weighted_rss(weights):
            mean = (weights * values[:, 0]).sum() / weights.sum()
            return (weights * (values[:, 0] - mean).square()).sum()

        diagnostic = soft_split_diagnostics(keys, values, mass, right, 0.05)
        expected_gain = weighted_rss(mass) - weighted_rss(left_mass) - weighted_rss(right_mass)
        torch.testing.assert_close(diagnostic["gain"], expected_gain)
        for name, weights in (("parent", mass), ("left", left_mass), ("right", right_mass)):
            expected_ess = weights.sum().square() / weights.square().sum()
            torch.testing.assert_close(diagnostic[f"ess_{name}"], expected_ess)

    def test_soft_split_diagnostics_handle_perfect_and_empty_splits(self):
        keys = torch.zeros(4, 1, dtype=torch.float64)
        values = torch.tensor([[0.], [0.], [2.], [2.]], dtype=torch.float64)
        mass = torch.ones(4, dtype=torch.float64)
        diagnostic = soft_split_diagnostics(
            keys, values, mass, torch.tensor([0., 0., 1., 1.], dtype=torch.float64), 0.05)
        self.assertAlmostEqual(diagnostic["gain"].item(), 4)
        self.assertEqual(diagnostic["ess_parent"].item(), 4)
        self.assertEqual(diagnostic["ess_left"].item(), 2)
        self.assertEqual(diagnostic["ess_right"].item(), 2)

        empty = soft_split_diagnostics(keys, values, torch.zeros_like(mass), torch.zeros_like(mass), 0.05)
        self.assertEqual(empty["gain"].item(), 0)
        for name in ("ess_parent", "ess_left", "ess_right"):
            self.assertEqual(empty[name].item(), 0)
