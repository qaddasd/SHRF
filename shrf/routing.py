"""Bounded soft routing over a fixed-shape 1-indexed heap."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .stats import StatLayout, contribution, ridge


@dataclass
class RouteLevel:
    node: Tensor
    mass: Tensor
    parent: Tensor | None
    right_probability: Tensor | None = None


def _effective_sample_size(weights):
    squared_sum = weights.square().sum()
    safe_denominator = torch.where(squared_sum > 0, squared_sum, torch.ones_like(squared_sum))
    return weights.sum().square() / safe_denominator


@torch.no_grad()
def soft_split_diagnostics(keys, values, mass, right_probability, rho):
    """Measure weighted ridge RSS gain and Kish effective sample sizes for one soft split."""
    if keys.ndim != 2 or values.ndim != 2 or mass.ndim != 1:
        raise ValueError("Expected [observations, features] inputs and one-dimensional weights")
    if len(keys) != len(values) or mass.shape != right_probability.shape or len(mass) != len(keys):
        raise ValueError("Split observations and weights must have matching shapes")
    if not keys.shape[-1] or not values.shape[-1]:
        raise ValueError("Split observations must have positive feature dimensions")
    if any(t.device != keys.device or not t.is_floating_point()
           for t in (keys, values, mass, right_probability)):
        raise ValueError("Split data must use real floating-point tensors on one device")
    if (not math.isfinite(rho) or rho <= 0 or not bool(
            torch.isfinite(keys).all() & torch.isfinite(values).all() & torch.isfinite(mass).all()
            & (mass >= 0).all() & ((right_probability >= 0) & (right_probability <= 1)).all())):
        raise ValueError("Split data must be finite with non-negative masses and probabilities in [0, 1]")
    left_mass = mass * (1 - right_probability)
    right_mass = mass * right_probability
    layout = StatLayout(keys.shape[-1], values.shape[-1])
    rows = contribution(keys, values, layout)

    def rss(weights):
        stats = (rows * weights.unsqueeze(-1)).sum(0)
        return ridge(stats, keys.new_zeros(keys.shape[-1]), layout, rho)["rss"]

    parent_rss = rss(mass)
    return {
        "gain": parent_rss - rss(left_mass) - rss(right_mass),
        "ess_parent": _effective_sample_size(mass),
        "ess_left": _effective_sample_size(left_mass),
        "ess_right": _effective_sample_size(right_mass),
    }


class Routing(nn.Module):
    def __init__(self, trees, depth, r, tau, mix, beam, seed):
        super().__init__()
        self.E, self.D, self.B = trees, depth, beam
        self.tau, self.mix = tau, mix
        gen = torch.Generator().manual_seed(seed)
        base = torch.nn.functional.normalize(torch.randn(trees, 2**depth, r, generator=gen), dim=-1)
        self.register_buffer("base_dir", base)
        self.dirs = nn.Parameter(base.clone())
        self.theta = nn.Parameter(torch.zeros(trees, 2**depth))

    def root(self, keys):
        shape = (*keys.shape[:-1], 1)
        return RouteLevel(torch.ones(shape, dtype=torch.long, device=keys.device),
                          keys.new_ones(shape), None)

    def descend(self, keys, level, *, parameters=None):
        trees = torch.arange(self.E, device=keys.device).unsqueeze(-1)
        dirs, theta = (self.dirs, self.theta) if parameters is None else parameters
        direction = dirs[trees, level.node].to(keys.dtype)
        threshold = theta[trees, level.node].to(keys.dtype)
        right = (((direction * keys.unsqueeze(-2)).sum(-1) - threshold) / self.tau).sigmoid()
        child_mass = (level.mass.unsqueeze(-1) * torch.stack((1-right, right), -1)).flatten(-2)
        child_node = torch.stack((2*level.node, 2*level.node + 1), -1).flatten(-2)
        width = min(self.B, child_node.shape[-1])
        # Stable tie break by candidate order (parent order, then left before right).
        order = child_mass.argsort(dim=-1, descending=True, stable=True)[..., :width]
        return RouteLevel(child_node.gather(-1, order), child_mass.gather(-1, order),
                          order // 2, right)

    def forward(self, keys):
        levels = [self.root(keys)]
        for _ in range(self.D):
            levels.append(self.descend(keys, levels[-1]))
        return levels

    @torch.no_grad()
    def calibrate(self, keys, values, rho, min_support=8):
        """Use projected [observations, trees, r] keys and [observations, q] values."""
        if isinstance(min_support, bool) or not isinstance(min_support, int) or min_support < 1:
            raise ValueError("min_support must be an integer >= 1")
        if (keys.ndim != 3 or keys.shape[1:] != (self.E, self.dirs.shape[-1])
                or values.ndim != 2 or values.shape[0] != keys.shape[0] or not values.shape[-1]):
            raise ValueError("Expected projected keys [observations, trees, r] and values [observations, q]")
        if (keys.device != self.dirs.device or values.device != keys.device
                or not keys.is_floating_point() or not values.is_floating_point()
                or not math.isfinite(rho) or rho <= 0
                or not bool(torch.isfinite(keys).all() & torch.isfinite(values).all())):
            raise ValueError("Calibration requires finite real data on the routing device and positive ridge")
        if len(keys) < min_support or self.D == 0:
            return False
        keys, values = keys.double(), values.double()
        layout = StatLayout(keys.shape[-1], values.shape[-1])
        level = self.root(keys)
        new_dirs, new_theta = self.dirs.clone(), self.theta.clone()
        values_e = values[:, None, :].expand(-1, self.E, -1)
        rows = contribution(keys, values_e, layout)
        for depth in range(self.D):
            for e in range(self.E):
                for u in range(2**depth, 2**(depth + 1)):
                    mask = (level.node[:, e] == u) & (level.mass[:, e] > 0)
                    if int(mask.sum()) < min_support:
                        continue
                    ids, slots = torch.where(mask)
                    k, v, w = keys[ids, e], values[ids], level.mass[ids, e, slots]
                    stats = (rows[ids, e] * w.unsqueeze(-1)).sum(0)
                    fit = ridge(stats.expand(len(k), -1), k, layout, rho)
                    err = (v - fit["pred"]).square().sum(-1)
                    centered = k - fit["mu_k"]
                    covariance = centered.T @ (centered * (w * err).unsqueeze(-1))
                    if not bool(torch.isfinite(covariance).all()):
                        raise ValueError("Calibration covariance exceeded the numerical range")
                    if covariance.trace() > 1e-10:
                        top = torch.linalg.eigh(covariance).eigenvectors[:, -1]
                        base = self.base_dir[e, u].to(top.dtype)
                        top = torch.where(top @ base < 0, -top, top)
                        direction = torch.nn.functional.normalize((1-self.mix)*base + self.mix*top, dim=0)
                    else:
                        direction = self.base_dir[e, u].to(k.dtype)
                    scores, order = (k @ direction).sort()
                    mid = torch.searchsorted(w[order].cumsum(0), 0.5*w.sum()).clamp_max(len(k)-1)
                    new_dirs[e, u], new_theta[e, u] = direction, scores[mid]
            if depth + 1 < self.D:
                level = self.descend(keys, level, parameters=(new_dirs, new_theta))
        if not bool(torch.isfinite(new_dirs).all() & torch.isfinite(new_theta).all()):
            raise ValueError("Calibration produced non-finite routing parameters")
        self.dirs.copy_(new_dirs)
        self.theta.copy_(new_theta)
        return True
