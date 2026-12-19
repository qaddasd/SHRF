"""Budgeted sketch maintenance with explicit cold-path admission."""
from contextlib import closing

import torch

from .stats import ridge


def _restore_sketch(layer, state, batch, tree, leaf, end):
    sketch = layer.sketch
    # IDTape's ordered limit is sufficient to bound both decoded rows and the
    # much larger per-row sketch contributions without changing its API.
    total = state.heap.new_zeros(sketch.dim, dtype=torch.float64)
    found = False
    with closing(state.tape.iter_recover(tree, leaf, 0, end, batch=batch)) as pages:
        for rows in pages:
            found = True
            key = rows.key.to(device=state.heap.device, dtype=torch.float64)
            value = rows.value.to(device=state.heap.device, dtype=torch.float64)
            weight = rows.weight.to(device=state.heap.device, dtype=torch.float64)
            phi = sketch.tree_features(tree, key)
            if state.key_origin is not None:
                key = key - state.key_origin[batch, tree].to(torch.float64)
                value = value - state.value_origin[batch].to(torch.float64)
                phi = phi - state.feature_origin[batch, tree].to(torch.float64)
            if state.extra_time is not None:
                age = end - 1 - rows.time.to(state.count.device)
                weight = weight * layer._discount(age, weight)
            contribution = sketch.contribution(key, phi, value) * weight[:, None]
            total += contribution.sum(0, dtype=torch.float64)
    if not found:
        raise ValueError("The tape is missing observations for a leaf selected for admission")
    return total.to(state.heap)


def _validate_state(layer, state):
    cfg = layer.cfg
    heap, extra, slots = state.heap, state.extra, state.leaf_slots
    batch, trees = heap.shape[:2] if heap.ndim >= 2 else (None, None)
    if (heap.ndim != 4 or batch is None
            or heap.shape[1:] != (cfg.n_trees, cfg.n_nodes, layer.lay.dim)
            or state.count.shape != (batch,)
            or state.count.dtype != torch.long
            or state.count.device != heap.device
            or bool((state.count < 0).any())):
        raise ValueError("State heap and token counts are inconsistent with the layer")
    if layer.sketch is None:
        if extra.shape != (batch, trees, 0, 0) or slots.numel() != 0:
            raise ValueError("State has sketch storage without a sketch")
    elif (extra.ndim != 4 or extra.shape[:2] != (batch, trees)
          or extra.shape[2] < 1 or extra.shape[3] != layer.sketch.dim
          or slots.shape != (batch, trees, cfg.n_leaves)
          or slots.dtype != torch.long or slots.device != heap.device):
        raise ValueError("State sketch storage and leaf slots are inconsistent")
    if extra.device != heap.device or extra.dtype != heap.dtype:
        raise ValueError("State heap and sketch storage must share device and dtype")
    if not bool(torch.isfinite(heap).all()) or bool((heap[..., 0] < 0).any()):
        raise ValueError("State heap must be finite with non-negative mass")

    decaying = cfg.decay < 1
    clocks = state.heap_time, state.extra_time
    if (not decaying and any(clock is not None for clock in clocks)) or (
            decaying and any(clock is None for clock in clocks)):
        raise ValueError("State timestamps are inconsistent with decay")
    if decaying:
        expected = heap.shape[:-1], extra.shape[:-1]
        for clock, shape in zip(clocks, expected, strict=True):
            if clock.shape != shape or clock.dtype != torch.long or clock.device != heap.device:
                raise ValueError("State timestamps have inconsistent shape, dtype, or device")
            ages = state.count.reshape(batch, *([1] * (clock.ndim - 1))) - clock
            if bool(((clock < 0) | (ages < 0)).any()):
                raise ValueError("State timestamps lie outside the recorded token interval")

    if layer.sketch is not None:
        if bool(((slots < 0) | (slots >= extra.shape[2])).any()):
            raise ValueError("Leaf slot index lies outside sketch storage")
        ordered = slots.sort(dim=-1).values
        if bool(((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] != 0)).any()):
            raise ValueError("Leaf slots must be unique within each batch and tree")


def consolidate(layer, state, budget):
    cfg = layer.cfg
    layer._check_owner(state)
    _validate_state(layer, state)
    budget = cfg.sketch_budget if budget is None else budget
    if budget is None:
        raise ValueError("Provide a per-tree sketch slot budget")
    if type(budget) is not int or not 0 <= budget <= cfg.n_leaves:
        raise ValueError("Invalid per-tree sketch slot budget")
    if layer.sketch is None or state.heap.shape[0] == 0:
        return state.leaf_slots
    slots = state.leaf_slots
    if state.tape is None:
        if budget == state.extra.shape[2] - 1:
            return slots
        raise ValueError("Attach an IDTape at state initialization to preserve evicted observations")
    if budget == 0:
        layer._check_allocation(state.heap.shape[0], state.heap.dtype, slots=0)
        state.extra = state.extra.new_zeros((*slots.shape[:2], 1, layer.sketch.dim))
        if state.extra_time is not None:
            state.extra_time = state.extra_time.new_zeros(state.extra.shape[:-1])
        state.leaf_slots = torch.zeros_like(slots)
        return state.leaf_slots

    base = state.heap[:, :, cfg.n_leaves:, :]
    query = base.new_zeros((*base.shape[:-1], cfg.r_key))
    if state.heap_time is not None:
        age = state.count[:, None, None] - state.heap_time[:, :, cfg.n_leaves:]
        base = base * layer._discount(age, base).unsqueeze(-1)
    # Affine residual mass is available with or without a resident sketch.
    score = ridge(base, query, layer.lay, cfg.ridge)["rss"]
    eligible = base[..., 0] > 1e-8
    rank = score.masked_fill(~eligible, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    rank = rank[..., :budget]
    active = eligible.gather(2, rank)
    capacity = int(active.sum(-1).max().item())
    layer._check_allocation(state.heap.shape[0], state.heap.dtype, slots=capacity)
    packed = state.extra.new_zeros((*slots.shape[:2], capacity + 1, layer.sketch.dim))
    new_slots = torch.zeros_like(slots)
    times = None if state.extra_time is None else state.extra_time.new_zeros(packed.shape[:-1])
    batches = rank.cpu().tolist()
    n_active = active.sum(-1).cpu().tolist()
    old_slots = slots.cpu().tolist()
    for batch, trees in enumerate(batches):
        end = int(state.count[batch].item())
        for tree, leaves in enumerate(trees):
            for new, leaf in enumerate(leaves[:n_active[batch][tree]], 1):
                old = old_slots[batch][tree][leaf]
                if old:
                    packed[batch, tree, new] = state.extra[batch, tree, old]
                    if times is not None:
                        times[batch, tree, new] = state.extra_time[batch, tree, old]
                else:
                    packed[batch, tree, new] = _restore_sketch(layer, state, batch, tree, leaf, end)
                    if times is not None:
                        times[batch, tree, new] = end
                new_slots[batch, tree, leaf] = new
    state.extra = packed
    state.extra_time = times
    state.leaf_slots = new_slots
    return new_slots
