"""Decoder memory with the same soft causal update in scan and decode modes."""
from __future__ import annotations

import math
import warnings
from contextlib import closing, nullcontext
from dataclasses import dataclass
from uuid import uuid4

import torch
from torch import Tensor, nn

from ._stream import (
    compact_mask,
    gather_time,
    is_fast_mode,
    mask_spans,
    normalize_mask,
    stream_transaction,
    tensor_stamp,
)
from .config import SHRFConfig
from .routing import RouteLevel, Routing
from .scans import causal_prefix, coalesce_rows
from .sketch import ResidualSketch
from .stats import StatLayout, contribution, ridge, shrinkage_lambda
from .tape import IDTape


@dataclass
class SHRFState:
    heap: Tensor
    extra: Tensor
    leaf_slots: Tensor
    previous_key: Tensor
    count: Tensor
    route_version: int
    tape: IDTape | None = None
    key_history: Tensor | None = None
    heap_time: Tensor | None = None
    extra_time: Tensor | None = None
    decay: float = 1.0
    key_origin: Tensor | None = None
    value_origin: Tensor | None = None
    feature_origin: Tensor | None = None


class SHRFLayer(nn.Module):
    def __init__(self, cfg: SHRFConfig):
        super().__init__()
        self.cfg = cfg
        self.lay = StatLayout(cfg.r_key, cfg.d_value)
        self.W_k = nn.Parameter(torch.randn(cfg.n_trees, cfg.r_key, cfg.d_model) / cfg.d_model**0.5)
        self.context_mix = (nn.Parameter(torch.zeros(cfg.n_trees, cfg.context_lags))
                            if cfg.context_lags else None)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_value, bias=False)
        self.W_o = nn.Linear(cfg.d_value, cfg.d_model, bias=False)
        self.write_gate = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.write_gate.weight)
        initial_gate = (1 / (1 + math.exp(-1))) ** (1 / cfg.gate_power)
        nn.init.constant_(self.write_gate.bias, math.log(initial_gate / (1-initial_gate)))
        self.routing = Routing(cfg.n_trees, cfg.depth, cfg.r_key, cfg.tau,
                               cfg.dir_mix, cfg.beam, cfg.seed)
        self.sketch = (ResidualSketch(cfg.n_trees, cfg.r_key, cfg.d_value, cfg.sketch_width,
                                     cfg.sketch_bandwidth, cfg.seed + 1)
                       if cfg.sketch_width else None)
        self._route_version = 0
        self._stream_owner = uuid4().hex
        self.last_aux = 0.0

    def _stream_stamp(self):
        tensors = (self.W_k, self.W_v.weight, self.write_gate.weight, self.write_gate.bias,
                   self.context_mix, self.routing.dirs, self.routing.theta)
        if self.sketch is not None:
            tensors += (self.sketch.omega, self.sketch.phase)
        versions = tuple(tensor_stamp(t) for t in tensors if t is not None)
        config = tuple((name, value) for name, value in vars(self.cfg).items()
                       if name not in ("max_state_bytes", "chunk_size"))
        return config, (self.routing.E, self.routing.D, self.routing.B, self.routing.tau), versions

    def _bind_state(self, state):
        state._owner = self._stream_owner
        state._stamp = self._stream_stamp()

    def _check_owner(self, state):
        if state.route_version != self._route_version:
            raise ValueError("Routing changed. Initialize an empty state or replay the archive.")
        if state.decay != self.cfg.decay:
            raise ValueError("State decay differs from the layer configuration")
        owner = getattr(state, "_owner", None)
        if owner is not None and owner != self._stream_owner:
            raise ValueError("Recurrent state belongs to a different SHRF layer")
        if owner is not None and state._stamp != self._stream_stamp():
            raise ValueError("Memory parameters changed. Initialize an empty state or replay the archive.")

    def state_bytes(self, batch=1, dtype=None, *, slots=None):
        """Estimate the recurrent tensor bytes, including origins once populated."""
        c = self.cfg
        if type(batch) is not int or batch < 0:
            raise ValueError("Batch size must be a non-negative integer")
        if dtype is None:
            dtype = torch.float64 if self.W_k.dtype == torch.float64 else torch.float32
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("SHRF accumulators require float32 or float64")
        nodes, sketch_rows, sketch_width, leaves = c.n_nodes, 0, 0, 0
        if self.sketch is not None:
            slots = c.sketch_slots if slots is None else slots
            if type(slots) is not int or not 0 <= slots <= c.n_leaves:
                raise ValueError("Invalid sketch slot count")
            sketch_rows, sketch_width, leaves = slots + 1, self.sketch.dim, c.n_leaves
        feature_width = 0 if self.sketch is None else self.sketch.m
        floats = c.n_trees * (nodes * self.lay.dim + sketch_rows * sketch_width
                              + (2 + c.context_lags) * c.r_key + feature_width) + c.d_value
        clocks = (nodes + sketch_rows) if c.decay < 1 else 0
        integers = c.n_trees * (leaves + clocks) + 1
        return batch * ((8 if dtype == torch.float64 else 4) * floats + 8 * integers)

    def _check_allocation(self, batch, dtype, *, slots=None):
        size = self.state_bytes(batch, dtype, slots=slots)
        limit = self.cfg.max_state_bytes
        if limit is not None and size > limit:
            raise ValueError(f"Recurrent state needs {size:,} bytes, above max_state_bytes={limit:,}")

    def init_state(self, B, device=None, dtype=None, tape=None):
        c = self.cfg
        device = self.W_k.device if device is None else device
        dtype = (torch.float64 if self.W_k.dtype == torch.float64 else torch.float32) if dtype is None else dtype
        self._check_allocation(B, dtype)
        heap = torch.zeros(B, c.n_trees, c.n_nodes, self.lay.dim, device=device, dtype=dtype)
        extra = heap.new_empty((B, c.n_trees, 0, 0))
        slots = torch.empty(0, device=device, dtype=torch.long)
        if self.sketch is not None:
            extra = heap.new_zeros((B, c.n_trees, c.sketch_slots + 1, self.sketch.dim))
            slots = torch.zeros((B, c.n_trees, c.n_leaves), device=device, dtype=torch.long)
            slots[..., :c.sketch_slots] = torch.arange(1, c.sketch_slots + 1, device=device)
        history = (heap.new_zeros((B, c.context_lags, c.n_trees, c.r_key))
                   if c.context_lags else None)
        count = torch.zeros(B, device=device, dtype=torch.long)
        clocks = tuple(count.new_zeros(tensor.shape[:-1]) for tensor in (heap, extra)) if c.decay < 1 else (None, None)
        state = SHRFState(heap, extra, slots, heap.new_zeros((B, c.n_trees, c.r_key)),
                          count, self._route_version, tape, history, *clocks, c.decay)
        self._bind_state(state)
        return state

    @staticmethod
    def _group(nodes, size):
        b, _, e, _ = nodes.shape
        offset = torch.arange(b*e, device=nodes.device).reshape(b, 1, e, 1)
        return offset * size + nodes

    def _discount(self, ages, ref):
        return (ages.to(torch.float64) * math.log(self.cfg.decay)).exp().to(ref.dtype)

    def _read_pass(self, heap, read_group, write_group, rows, clock, time, scale, *, root=False):
        flat = heap.flatten(0, 2)
        prefix = flat[read_group]
        if clock is not None:
            ages = time - clock.reshape(-1)[read_group]
            prefix = prefix * self._discount(ages, prefix).unsqueeze(-1)
        if read_group.shape[1] == 1:
            return prefix
        if root:
            delta = torch.cat((torch.zeros_like(rows[:, :1]), rows[:, :-1]), 1)
            delta64 = delta.cumsum(1, dtype=torch.float64)
            delta = (delta64 if scale is None else delta64 * scale.to(torch.float64)).to(rows.dtype)
            return prefix + delta
        delta = causal_prefix(read_group, write_group, rows)
        return prefix + (delta if scale is None else (delta.to(torch.float64) * scale.to(torch.float64)).to(rows.dtype))

    @staticmethod
    def _commit(heap, groups, rows, backpropagate, coalesce=False, *, tx=None):
        flat = heap.flatten(0, 2)
        if backpropagate:
            index = torch.cat([group.reshape(-1) for group in groups])
            values = torch.cat([row.flatten(0, -2) for row in rows])
            return flat.index_add(0, index, values).reshape_as(heap)
        with torch.no_grad():
            if coalesce:
                index = torch.cat([group.reshape(-1) for group in groups])
                values = torch.cat([row.flatten(0, -2) for row in rows])
                index, values = coalesce_rows(index, values)
                if tx is not None:
                    tx.remember_rows(flat, index)
                flat.index_add_(0, index, values)
            else:
                if tx is not None:
                    touched = torch.cat([group.reshape(-1) for group in groups]).unique()
                    tx.remember_rows(flat, touched)
                for group, row in zip(groups, rows, strict=False):
                    flat.index_add_(0, group.reshape(-1), row.flatten(0, -2))
        return heap

    def _commit_decayed(self, heap, clock, groups, rows, end, scale, keep_graph, tx):
        index = torch.cat([group.reshape(-1) for group in groups])
        values = torch.cat([row.flatten(0, -2) for row in rows])
        flat, times = heap.flatten(0, 2), clock.flatten()
        with torch.set_grad_enabled(keep_graph):
            index, values = coalesce_rows(index, values)
            end_time = end[index // (heap.shape[1] * heap.shape[2])]
            ages = end_time - times[index]
            values = flat[index] * self._discount(ages, flat).unsqueeze(-1) + values * scale
            if keep_graph:
                flat = flat.index_copy(0, index, values)
            else:
                if tx is not None:
                    tx.remember_rows(flat, index)
                flat.index_copy_(0, index, values)
        if tx is not None:
            tx.remember_rows(times, index)
        times.index_copy_(0, index, end_time)
        return flat.reshape_as(heap)

    def _contextual_keys(self, raw, history, keep_graph):
        if self.context_mix is None:
            return raw.tanh(), history
        lags = self.cfg.context_lags
        padded = torch.cat((history, raw), dim=1)
        contextual = raw
        for lag in range(1, lags+1):
            weight = self.context_mix[:, lag-1].to(raw.dtype)[None, None, :, None]
            contextual = contextual + padded[:, lags-lag:lags-lag+raw.shape[1]] * weight
        history = padded[:, -lags:]
        return contextual.tanh(), history if keep_graph else history.detach().clone()

    def _balance_totals(self, route, probability, token_weight=None):
        group = self._group(route.node, self.cfg.n_nodes).reshape(-1)
        mass = route.mass.detach()
        if token_weight is not None:
            mass = mass * token_weight[..., None, None]
        return coalesce_rows(group, torch.stack((mass, mass * probability), -1).reshape(-1, 2))

    @staticmethod
    def _balance_loss(totals):
        visits, right = totals.unbind(-1)
        midpoint_error = right / visits.clamp_min(1e-8) - 0.5
        return (visits * midpoint_error.square()).sum() / visits.sum().clamp_min(1e-8)

    def _node_balance(self, route, probability, token_weight=None):
        return self._balance_loss(self._balance_totals(route, probability, token_weight)[1])

    def _chunk(self, k, v, gate, state, balance, balance_weight, valid_batch=None, tx=None):
        c = self.cfg
        raw_gate = gate
        kw = k
        trajectory = k
        if c.write_lag:
            trajectory = torch.cat((state.previous_key.unsqueeze(1), k), dim=1)
            kw = trajectory[:, :-1]
            first_valid = (state.count > 0).to(gate.dtype)
            gate = torch.cat((gate[:, :1] * first_valid.unsqueeze(-1), gate[:, 1:]), dim=1)

        route = self.routing(trajectory)
        if c.write_lag:
            read, write = [], []
            for level in route:
                parent = None if level.parent is None else level.parent[:, 1:]
                probability = None if level.right_probability is None else level.right_probability[:, 1:]
                read.append(RouteLevel(level.node[:, 1:], level.mass[:, 1:], parent, probability))
                write.append(RouteLevel(level.node[:, :-1], level.mass[:, :-1], None))
        else:
            read = write = route
        key_origin, value_origin, feature_origin = state.key_origin, state.value_origin, state.feature_origin
        origin_unset = key_origin is None
        if origin_unset:
            needs_origin = torch.ones(k.shape[0], device=k.device, dtype=torch.bool)
        else:
            empty_heap = state.heap[:, 0, 1, 0] == 0
            if c.write_lag:
                zero_origin = (
                    (key_origin.abs().amax(dim=(-2, -1)) == 0)
                    & (value_origin.abs().amax(dim=-1) == 0)
                )
                needs_origin = (state.count == 0) | (empty_heap & zero_origin)
            else:
                needs_origin = (state.count == 0) | empty_heap
        pos_mask = raw_gate > 0
        has_pos = pos_mask.any(dim=1)
        fresh = needs_origin & has_pos
        if valid_batch is not None:
            fresh = fresh & valid_batch
        first_idx = pos_mask.to(torch.long).argmax(dim=1)
        batch_idx = torch.arange(k.shape[0], device=k.device)
        k_first = k[batch_idx, first_idx].detach()
        v_first = v[batch_idx, first_idx].detach()
        if origin_unset:
            if bool(fresh.any()):
                key_origin = torch.where(fresh[:, None, None], k_first, torch.zeros_like(k_first))
                value_origin = torch.where(fresh[:, None], v_first, torch.zeros_like(v_first))
                if self.sketch is not None:
                    f_first = self.sketch.features(k_first)
                    feature_origin = torch.where(fresh[:, None, None], f_first, torch.zeros_like(f_first))
        else:
            key_origin = torch.where(fresh[:, None, None], k_first, key_origin)
            value_origin = torch.where(fresh[:, None], v_first, value_origin)
            if self.sketch is not None:
                feature_origin = torch.where(fresh[:, None, None],
                                             self.sketch.features(k_first), feature_origin)
        if key_origin is not None:
            query = k - key_origin[:, None]
            write_key = kw - key_origin[:, None]
            values = (v - value_origin[:, None]).unsqueeze(-2).expand(-1, -1, c.n_trees, -1)
        else:
            query = k
            write_key = kw
            values = v.unsqueeze(-2).expand(-1, -1, c.n_trees, -1)
        raw = contribution(write_key, values, self.lay)
        use_sketch = self.sketch is not None and state.extra.shape[2] > 1
        if use_sketch:
            phi = self.sketch.features(trajectory)
            if feature_origin is not None:
                phi = phi - feature_origin[:, None]
            phi_r, phi_w = (phi[:, 1:], phi[:, :-1]) if c.write_lag else (phi, phi)
            raw_extra = self.sketch.contribution(write_key, phi_w, values)
        elapsed = k.shape[1]
        clock = state.heap_time
        time = prefix_scale = end_scale = None
        scaled_gate = gate
        if clock is not None:
            offsets = torch.arange(elapsed, device=k.device)
            row_offsets = offsets if valid_batch is None else offsets * valid_batch[:, None]
            time = (state.count[:, None] + row_offsets)[:, :, None, None]
            scaled_gate = gate * self._discount(-offsets, gate)
            prefix_scale = self._discount((offsets-1).clamp_min(0), k)[None, :, None, None, None]
            end_scale = self._discount(offsets[-1], k)
        groups, rows, prefixes = [], [], []
        for depth, (rd, wr) in enumerate(zip(read, write, strict=False)):
            rg, wg = self._group(rd.node, c.n_nodes), self._group(wr.node, c.n_nodes)
            weighted = raw.unsqueeze(-2) * (scaled_gate[..., None, None] * wr.mass).unsqueeze(-1)
            groups.append(wg)
            rows.append(weighted)
            stats = self._read_pass(state.heap, rg, wg, weighted, clock, time, prefix_scale, root=depth == 0)
            prefixes.append(stats)

        # Every affine fit is independent of the hierarchical read. Factorize
        # all the path nodes in one batched operation, then apply the recursion.
        widths = [rd.node.shape[-1] for rd in read]
        stats = torch.cat(prefixes, dim=3)
        keys = query.unsqueeze(-2).expand(*stats.shape[:-1], c.r_key)
        fits = ridge(stats, keys, self.lay, c.ridge)
        predictions = list(fits["pred"].split(widths, dim=3))
        means = fits["mu_v"].split(widths, dim=3)
        variances = fits["sigma2"].split(widths, dim=3)
        counts = fits["n"].split(widths, dim=3)
        write_slots = extra_rows = None
        if use_sketch:
            rd, wr = read[-1], write[-1]
            leaves_r, leaves_w = rd.node - c.n_leaves, wr.node - c.n_leaves
            offset = self._group(torch.zeros_like(leaves_r), c.n_leaves)
            flat_slots = state.leaf_slots.reshape(-1)
            rs, ws = flat_slots[offset + leaves_r], flat_slots[offset + leaves_w]
            read_slots = self._group(rs, state.extra.shape[2])
            write_slots = self._group(ws, state.extra.shape[2])
            mass = (scaled_gate[..., None, None] * wr.mass) * (ws != 0)
            extra_rows = raw_extra.unsqueeze(-2) * mass.unsqueeze(-1)
            extra = self._read_pass(state.extra, read_slots, write_slots, extra_rows,
                                    state.extra_time, time, prefix_scale)
            phi = phi_r.unsqueeze(-2).expand(*rd.node.shape, self.sketch.m)
            leaf_key = query.unsqueeze(-2).expand(*rd.node.shape, c.r_key)
            nonlinear = self.sketch.joint(prefixes[-1], extra, leaf_key, phi, self.lay,
                                          c.ridge, c.sketch_ridge)["pred"]
            predictions[-1] = torch.where((rs != 0).unsqueeze(-1), nonlinear, predictions[-1])

        previous_pred = predictions[0]
        result = previous_pred.squeeze(-2)
        aux = []
        for depth, rd in enumerate(read[1:], start=1):
            pred = predictions[depth]
            parent_idx = rd.parent.unsqueeze(-1).expand_as(pred)
            parent_pred = previous_pred.gather(-2, parent_idx)
            parent_mean = means[depth-1].gather(-2, parent_idx)
            parent_var = variances[depth-1].gather(-1, rd.parent)
            between = (means[depth] - parent_mean).square().mean(-1) + 0.001*parent_var + 1e-5
            n, sigma2 = counts[depth], variances[depth]
            lam = (shrinkage_lambda(n, sigma2, between, c.kappa_min, c.kappa_max).masked_fill(n <= 1e-8, 0)
                   if c.use_shrinkage else (n > 1e-8).to(k.dtype))
            correction = lam.unsqueeze(-1) * (pred - parent_pred)
            previous_pred = parent_pred + correction
            result = result + (rd.mass.unsqueeze(-1) * correction).sum(-2)
            if balance:
                aux.append(self._balance_totals(read[depth-1], rd.right_probability, balance_weight))

        if state.tape is not None:
            state.tape.record(state.count, kw, v, gate, write[-1].node - c.n_leaves, write[-1].mass,
                              valid_batch=valid_batch)

        keep_graph = torch.is_grad_enabled() and not c.detach_chunks
        coalesce = c.coalesce_writes and k.shape[1] > 1
        if valid_batch is not None:
            groups = [group[valid_batch] for group in groups]
            rows = [row[valid_batch] for row in rows]
            if use_sketch:
                write_slots, extra_rows = write_slots[valid_batch], extra_rows[valid_batch]
        end = state.count + (elapsed if valid_batch is None else elapsed * valid_batch.to(state.count.dtype))
        if clock is None:
            state.heap = self._commit(state.heap, groups, rows, keep_graph, coalesce, tx=tx)
            if use_sketch:
                state.extra = self._commit(state.extra, [write_slots], [extra_rows], keep_graph, coalesce, tx=tx)
        else:
            state.heap = self._commit_decayed(state.heap, clock, groups, rows, end, end_scale, keep_graph, tx)
            if use_sketch:
                state.extra = self._commit_decayed(state.extra, state.extra_time, [write_slots],
                                                   [extra_rows], end, end_scale, keep_graph, tx)
        last_key = k[:, -1] if keep_graph else k[:, -1].detach().clone()
        state.previous_key = (last_key if valid_batch is None else
                              torch.where(valid_batch[:, None, None], last_key, state.previous_key))
        state.count = end
        state.key_origin, state.value_origin, state.feature_origin = key_origin, value_origin, feature_origin
        if value_origin is not None:
            result = result + (counts[0] > 1e-8) * value_origin[:, None, None]
        if valid_batch is not None:
            result = result.masked_fill(~valid_batch[:, None, None, None], 0)
        return result.mean(-2), aux

    def forward(self, x, state=None, return_aux=False, *, write_weight=None, valid_mask=None):
        if x.ndim != 3 or x.shape[-1] != self.cfg.d_model:
            raise ValueError("Expected x with shape [batch, time, d_model]")
        B, T, _ = x.shape
        strict = not is_fast_mode()
        supplied = state is not None
        if state is None:
            state = self.init_state(B, device=x.device)
        else:
            if strict:
                self._check_owner(state)
            need_clone = getattr(state, "_cow_shared", False) or (
                not torch.is_inference_mode_enabled() and state.heap.is_inference()
            )
            if need_clone:
                state.heap = state.heap.clone()
                if state.extra.numel():
                    state.extra = state.extra.clone()
                if state.heap_time is not None:
                    state.heap_time = state.heap_time.clone()
                if state.extra_time is not None:
                    state.extra_time = state.extra_time.clone()
                state._cow_shared = False
        if strict and (state.heap.shape[0] != B or state.heap.device != x.device
                or state.heap.shape[1:] != (self.cfg.n_trees, self.cfg.n_nodes, self.lay.dim)
                or not state.heap.is_contiguous() or not state.extra.is_contiguous()
                or state.count.shape != (B,) or state.count.dtype != torch.long or state.count.device != x.device):
            raise ValueError("Invalid recurrent storage for this layer")
        if write_weight is not None and write_weight.shape != (B, T):
            raise ValueError("Expected write_weight with shape [batch, time]")
        valid_mask = normalize_mask(valid_mask, (B, T), x.device)
        if not T or not B:
            with (stream_transaction() if (strict or state.tape is not None) else nullcontext()) as transaction:
                if transaction is not None:
                    transaction.watch_aux(self)
                out = x.to(self.W_o.weight.dtype)
                aux = self.last_aux = out.new_zeros(())
            return (out, state, aux) if return_aux else (out, state)

        c = self.cfg
        if strict and supplied:
            lengths = T if valid_mask is None else valid_mask.sum(1)
            if not bool(((state.count >= 0) & (state.count <= torch.iinfo(torch.long).max - lengths)).all()):
                raise ValueError("Recurrent token positions must fit the non-negative int64 range")
        if strict and not bool(torch.isfinite(x).all()):
            raise ValueError("SHRF inputs must be finite")
        # Project in model precision. Keep float32/64 for moments and solves.
        raw_keys = torch.einsum("btd,erd->bter", x, self.W_k).to(state.heap.dtype)
        values = self.W_v(x).to(state.heap.dtype)
        logits = self.write_gate(x).squeeze(-1).to(state.heap.dtype)
        if strict:
            # Reserve headroom for value-energy sums over any int64 token count.
            value_cap = math.sqrt(torch.finfo(values.dtype).max / (c.d_value * 2**66))
            safe_projections = ((raw_keys.abs() <= value_cap).all() & torch.isfinite(logits).all()
                                & (values.abs() <= value_cap).all())
            if self.context_mix is not None:
                safe_projections = safe_projections & (self.context_mix.abs() <= value_cap).all()
            if not bool(safe_projections):
                raise ValueError("SHRF projections are non-finite or exceed the moment accumulation range")
        gate = logits.sigmoid()
        if c.gate_power != 1:
            gate = gate.pow(c.gate_power)
        weight = None
        if write_weight is not None:
            if strict and (write_weight.is_complex() or not bool(((write_weight >= 0) & (write_weight <= 1)).all())):
                raise ValueError("write_weight must be real, finite and in [0, 1]")
            weight = write_weight.to(device=x.device, dtype=gate.dtype)
            gate = gate * weight
        valid_mask, order = compact_mask(valid_mask)
        if order is not None:
            raw_keys, values, gate = (gather_time(field, order) for field in (raw_keys, values, gate))
            if weight is not None:
                weight = gather_time(weight, order)
        if valid_mask is not None:
            gate = gate * valid_mask.to(gate.dtype)
        output, balance_chunks = [], []
        keep_graph = torch.is_grad_enabled() and not c.detach_chunks
        balance = c.load_balance_weight != 0 and (return_aux or torch.is_grad_enabled())
        balance_weight = weight.detach() if balance and weight is not None else None
        if balance and valid_mask is not None:
            valid_weight = valid_mask.to(gate.dtype).detach()
            balance_weight = valid_weight if balance_weight is None else balance_weight * valid_weight
        chunk = c.chunk_size
        if c.decay < 1 and chunk > 1:
            # Keep chunk-local inverse powers bounded even for very short half-lives.
            chunk = min(chunk, max(1, int(16 / -math.log(c.decay))))
        with (stream_transaction() if (strict or state.tape is not None) else nullcontext()) as transaction:
            tx = transaction if (supplied and transaction is not None) else None
            if tx is not None:
                tx.watch(state)
                if getattr(state, "_owner", None) is None:
                    self._bind_state(state)
            with torch.autocast(device_type=x.device.type, enabled=False):
                for left, right, valid_batch, any_valid in mask_spans(valid_mask, T):
                    if not any_valid:
                        output.append(values.new_zeros((B, right-left, c.d_value)))
                        continue
                    for start in range(left, right, chunk):
                        end = min(start + chunk, right)
                        previous_history = state.key_history
                        keys, history = self._contextual_keys(
                            raw_keys[:, start:end], previous_history, keep_graph)
                        chunk_weight = None if balance_weight is None else balance_weight[:, start:end]
                        y, stats = self._chunk(keys, values[:, start:end], gate[:, start:end], state,
                                              balance, chunk_weight, valid_batch, tx)
                        state.key_history = (history if valid_batch is None or history is None else
                                             torch.where(valid_batch[:, None, None, None],
                                                         history, previous_history))
                        output.append(y)
                        if stats:
                            balance_chunks.append(stats)
            y = self.W_o(torch.cat(output, 1).to(self.W_o.weight.dtype))
            if order is not None:
                y = gather_time(y, order.argsort(dim=1))
            balance_losses = []
            for chunks in zip(*balance_chunks, strict=True):
                if len(chunks) == 1:
                    totals = chunks[0][1]
                else:
                    nodes, parts = zip(*chunks, strict=True)
                    _, totals = coalesce_rows(torch.cat(nodes), torch.cat(parts))
                balance_losses.append(self._balance_loss(totals))
            aux = c.load_balance_weight * torch.stack(balance_losses).mean() if balance_losses else y.new_zeros(())
            if strict and not bool(torch.isfinite(y).all() & torch.isfinite(aux)):
                raise ValueError("SHRF produced non-finite output or routing loss")
            if transaction is not None:
                transaction.watch_aux(self)
            self.last_aux = aux
        return (y, state, aux) if return_aux else (y, state)

    @torch.no_grad()
    def step(self, x_t, state, *, write_weight=None, valid_mask=None):
        weight = None if write_weight is None else write_weight.unsqueeze(1)
        valid = None if valid_mask is None else valid_mask.unsqueeze(1)
        y, state = self(x_t.unsqueeze(1), state, write_weight=weight, valid_mask=valid)
        return y[:, 0], state

    @torch.no_grad()
    def refine_directions(self, keys, values, min_support=8):
        if values.ndim != 2 or values.shape[-1] != self.cfg.d_value:
            raise ValueError("Calibration values must match d_value")
        if self.routing.calibrate(keys, values, self.cfg.ridge, min_support):
            self._route_version += 1

    @torch.no_grad()
    def consolidate(self, state, budget=None):
        from .consolidate import consolidate
        return consolidate(self, state, budget)

    @torch.no_grad()
    def recover_prediction(self, tape, query, tree, leaf, t_start, t_end, *, batch=0, limit=None):
        """Explicit cold-path ridge refit, decayed to the end of the archive interval.

        A limited refit still returns the historical tensor/None result. If the
        limit drops observations, a warning makes the earliest-row truncation
        explicit instead of silently presenting it as an exact recovery.
        """
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Invalid recovery limit")
        c = self.cfg
        if query.shape != (c.r_key,):
            raise ValueError("Recovery query must be a single projected key")
        base = extra = None
        used = 0
        truncated = False
        peek_limit = None if (limit is None or limit >= (1 << 63) - 1) else limit + 1
        with closing(tape.iter_recover(tree, leaf, t_start, t_end, batch=batch,
                                       limit=peek_limit)) as pages:
            for rows in pages:
                stop = rows.found if limit is None else min(rows.found, limit - used)
                truncated = stop < rows.found
                if stop == 0:
                    break
                key, value = rows.key[:stop].double(), rows.value[:stop].double()
                weight = rows.weight[:stop].double() * self._discount(t_end - 1 - rows.time[:stop], key)
                if base is None:
                    key_origin, value_origin = key[0], value[0]
                    base = key.new_zeros(self.lay.dim)
                    if self.sketch is not None:
                        feature_origin = self.sketch.tree_features(tree, key_origin)
                        extra = key.new_zeros(self.sketch.dim)
                    out_dtype = rows.value.dtype
                keys, values = key - key_origin, value - value_origin
                base += (contribution(keys, values, self.lay) * weight[:, None]).sum(0)
                if self.sketch is not None:
                    phi = self.sketch.tree_features(tree, key) - feature_origin
                    extra += (self.sketch.contribution(keys, phi, values) * weight[:, None]).sum(0)
                used += stop
                if truncated:
                    break
        if base is None:
            return None
        if truncated:
            warnings.warn(
                f"Recovery truncated to the earliest {limit} observations in "
                f"[{t_start}, {t_end}); use limit=None for an exact refit.",
                UserWarning, stacklevel=2)
        query = query.to(base)
        if self.sketch is None:
            pred = ridge(base, query - key_origin, self.lay, c.ridge)["pred"]
        else:
            phi_query = self.sketch.tree_features(tree, query)
            pred = self.sketch.joint(base, extra, query - key_origin, phi_query - feature_origin,
                                    self.lay, c.ridge, c.sketch_ridge)["pred"]
        return (pred + value_origin if base[0] > 1e-8 else pred).to(out_dtype)
