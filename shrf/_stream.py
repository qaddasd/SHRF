"""Transactions for recurrent state and helpers for batches with padding."""
import hashlib
import sys
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

_active = ContextVar("shrf_stream_transaction", default=None)
_fast_mode = ContextVar("shrf_fast_mode", default=False)
_fast_flag = False
_defer_aux_free = ContextVar("shrf_defer_aux_free", default=False)
_defer_aux_free_flag = False
_mask_plan = ContextVar("shrf_mask_plan", default=None)
_is_compiling = (
    torch.compiler.is_compiling
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling")
    else (lambda: False)
)


def is_fast_mode() -> bool:
    """Return True when per-layer host sync checks and transaction journaling are bypassed."""
    if _is_compiling():
        return _fast_flag
    return _fast_mode.get()


class fast_mode:
    """Context manager to bypass per-layer CPU-GPU finite/stamp syncs in hot loops."""

    __slots__ = ("_val", "_token", "_prev_flag", "_compiled")

    def __init__(self, enabled: bool = True):
        self._val = bool(enabled)
        self._token = None
        self._prev_flag = False
        self._compiled = False

    def __enter__(self):
        global _fast_flag
        self._compiled = _is_compiling()
        self._prev_flag = _fast_flag
        if not self._compiled:
            self._token = _fast_mode.set(self._val)
        _fast_flag = self._val
        return self

    def __exit__(self, exc_type, exc, tb):
        global _fast_flag
        if not self._compiled and self._token is not None:
            _fast_mode.reset(self._token)
            _fast_flag = _fast_mode.get()
        else:
            _fast_flag = self._prev_flag
        return False


def checkpoint_phase() -> str:
    """Return 'forward', 'recompute', or 'normal' for activation checkpointing.

    Detects Selective Activation Checkpointing (``_CachingTorchDispatchMode`` /
    ``_CachedTorchDispatchMode``) as well as vanilla ``torch.utils.checkpoint``
    (both ``use_reentrant=False`` and ``use_reentrant=True``).
    """
    if _is_compiling():
        return "normal"
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        for mode in reversed(_get_current_dispatch_mode_stack()):
            name = type(mode).__name__
            if name == "_CachedTorchDispatchMode":
                return "recompute"
            if name == "_CachingTorchDispatchMode":
                return "forward"
    except Exception:
        pass
    frame = sys._getframe(1)
    depth = 0
    while frame is not None and depth < 64:
        code = frame.f_code
        filename = code.co_filename
        if filename.endswith("checkpoint.py") and "torch" in filename:
            cname = code.co_name
            if cname in ("recompute_fn", "unpack_hook", "backward"):
                return "recompute"
            if cname in (
                "_checkpoint_without_reentrant_generator",
                "checkpoint_without_reentrant",
                "checkpoint",
                "forward",
            ):
                return "forward"
        frame = frame.f_back
        depth += 1
    return "normal"


def is_aux_free_deferred() -> bool:
    """Return True when aux-loss-free router bias updates are deferred to step_aux_free_balance()."""
    if _is_compiling():
        return _defer_aux_free_flag
    return _defer_aux_free.get()


class defer_aux_free_updates:
    """Context manager to accumulate aux-loss-free load stats and defer bias mutation."""

    __slots__ = ("_val", "_token", "_prev_flag", "_compiled")

    def __init__(self, enabled: bool = True):
        self._val = bool(enabled)
        self._token = None
        self._prev_flag = False
        self._compiled = False

    def __enter__(self):
        global _defer_aux_free_flag
        self._compiled = _is_compiling()
        self._prev_flag = _defer_aux_free_flag
        if not self._compiled:
            self._token = _defer_aux_free.set(self._val)
        _defer_aux_free_flag = self._val
        return self

    def __exit__(self, exc_type, exc, tb):
        global _defer_aux_free_flag
        if not self._compiled and self._token is not None:
            _defer_aux_free.reset(self._token)
            _defer_aux_free_flag = _defer_aux_free.get()
        else:
            _defer_aux_free_flag = self._prev_flag
        return False


def sync_aux_free_load(
    load_sum: torch.Tensor, count_sum: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-reduce aux-loss-free router load statistics across DDP ranks when initialized."""
    with torch.no_grad():
        load_out = load_sum.detach().clone()
        count_out = count_sum.detach().clone()
        if (
            not _is_compiling()
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            try:
                if torch.distributed.get_world_size() > 1:
                    torch.distributed.all_reduce(load_out, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(count_out, op=torch.distributed.ReduceOp.SUM)
            except Exception:
                pass
        return load_out, count_out


def apply_aux_free_step(
    bias: torch.Tensor, delta: torch.Tensor, *, zero_center: bool = True
) -> None:
    """Apply an in-place aux-loss-free bias update under no_grad, with optional zero-centering."""
    with torch.no_grad():
        bias.add_(delta.to(device=bias.device, dtype=bias.dtype))
        if zero_center and bias.numel() > 0:
            bias.sub_(bias.mean(dim=-1, keepdim=True))


def queue_aux_free_post_backward(anchor: torch.Tensor, callback) -> None:
    """Schedule ``callback()`` strictly after backward + checkpoint recomputation complete.

    In PyTorch ``checkpoint(use_reentrant=False)``, tensor hooks on the output
    fire *before* ``recompute_fn`` runs. Using ``queue_callback`` from inside a
    one-shot output hook guarantees ``callback`` runs only after all recomputes
    and gradient accumulations in the current backward/``autograd.grad`` finish.
    """
    if not anchor.requires_grad:
        callback()
        return
    fired = False

    def _on_grad(_grad):
        nonlocal fired
        if not fired:
            fired = True
            torch.autograd.Variable._execution_engine.queue_callback(callback)

    anchor.register_hook(_on_grad)


class StreamTransaction:
    def __init__(self):
        self.states = {}
        self.caches = {}
        self.rows = []
        self.touched = {}
        self.tapes = set()
        self.aux = {}
        self.archives = ExitStack()

    def watch_cache(self, cache):
        if id(cache) in self.caches:
            return
        ep_snap = None if cache.episodic is None else (cache.episodic.snapshot(), cache.episodic.backend)
        row_snaps = (None if getattr(cache, "row_episodic", None) is None
                     else [(t.snapshot(), t.backend) for t in cache.row_episodic])
        self.caches[id(cache)] = (cache, list(cache.states), ep_snap, row_snaps)

    def watch(self, state):
        if id(state) in self.states:
            return
        if state.tape is not None:
            if self.tapes:
                raise ValueError("A recurrent update supports one SQLite archive connection")
            if state.tape.db.in_transaction:
                raise RuntimeError("A recurrent update requires ownership of the IDTape transaction")
            self.archives.enter_context(state.tape._transaction())
            self.tapes.add(state.tape)
        self.states[id(state)] = state, vars(state).copy()
        if not torch.is_inference_mode_enabled():
            for name in (
                "heap", "extra", "heap_time", "extra_time",
                "memory", "previous_key", "conv_state", "route_salt", "count",
                "leaf_slots", "key_history", "key_origin", "value_origin", "feature_origin",
                "k_cache", "v_cache", "history",
            ):
                tensor = getattr(state, name, None)
                if tensor is not None and tensor.is_inference():
                    setattr(state, name, tensor.clone())

    def remember_rows(self, tensor, indices):
        # A long append can revisit the same root and hot leaves many times.
        # Only the entry value is useful for rollback. Allocate tracking flags
        # on the second write to keep the common single-step path lightweight.
        key = tensor.device, tensor.data_ptr(), tensor.shape, tensor.stride()
        prior = self.touched.get(key)
        if prior is None:
            self.touched[key] = indices
        else:
            if prior.dtype != torch.bool:
                seen = torch.zeros(tensor.shape[0], dtype=torch.bool, device=tensor.device)
                seen[prior] = True
                self.touched[key] = seen
            else:
                seen = prior
            indices = indices[~seen[indices]]
            seen[indices] = True
        if indices.numel() == 0:
            return
        self.rows.append((tensor, indices, tensor.index_select(0, indices)))

    def watch_aux(self, layer):
        self.aux.setdefault(layer, layer.last_aux)

    def rollback(self):
        with torch.no_grad():
            for tensor, indices, old in reversed(self.rows):
                tensor.index_copy_(0, indices, old)
        for state, old in self.states.values():
            vars(state).clear()
            vars(state).update(old)
        for cache, saved_states, ep_snap, row_snaps in self.caches.values():
            cache.states[:] = saved_states
            if ep_snap is not None:
                from .episodic import EpisodicTier

                snap, backend = ep_snap
                cache.episodic = EpisodicTier.restore(snap, backend=backend)
            else:
                cache.episodic = None
            if row_snaps is not None:
                from .episodic import EpisodicTier

                cache.row_episodic = [EpisodicTier.restore(s, backend=b) for s, b in row_snaps]
            else:
                cache.row_episodic = None
        for layer, aux in self.aux.items():
            layer.last_aux = aux


@contextmanager
def stream_transaction():
    current = _active.get()
    if current is not None:
        yield current
        return
    tx = StreamTransaction()
    token = _active.set(tx)
    try:
        with tx.archives:
            yield tx
    except BaseException:
        tx.rollback()
        raise
    finally:
        _active.reset(token)


def normalize_mask(mask, shape, device):
    if mask is None:
        return None
    if mask.shape != shape:
        raise ValueError("Expected valid_mask with shape [batch, time]")
    if is_fast_mode():
        return mask if (mask.device == device and mask.dtype == torch.bool) else mask.to(device=device, dtype=torch.bool)
    if mask.is_complex() or (mask.dtype != torch.bool and not bool(((mask == 0) | (mask == 1)).all())):
        raise ValueError("valid_mask must contain only booleans or 0/1 values")
    return mask.to(device=device, dtype=torch.bool)


def tensor_stamp(tensor):
    if tensor.is_inference():
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        if raw.is_cuda:
            n = raw.numel()
            if n == 0:
                revision = ("cuda_inf", 0)
            else:
                m = (n // 4) * 4
                if m > 0:
                    words = raw[:m].view(torch.int32).to(torch.int64)
                    pos = torch.arange(1, words.numel() + 1, device=raw.device, dtype=torch.int64)
                    weights = pos * 2654435761 + 1
                    w_weighted = (words * weights).sum(dtype=torch.int64)
                    w_quad = (words * (pos * pos + 1)).sum(dtype=torch.int64)
                    w_even = words[0::2].sum(dtype=torch.int64)
                    w_odd = words[1::2].sum(dtype=torch.int64) if words.numel() > 1 else words.new_zeros(())
                else:
                    z = raw.new_zeros((), dtype=torch.int64)
                    w_weighted = w_quad = w_even = w_odd = z
                if n > m:
                    tail = raw[m:].to(torch.int64)
                    t_pos = torch.arange(1, tail.numel() + 1, device=raw.device, dtype=torch.int64)
                    tail_hash = (tail * (t_pos * 257)).sum(dtype=torch.int64)
                else:
                    tail_hash = raw.new_zeros((), dtype=torch.int64)
                revision = ("cuda_inf", n, *torch.stack((w_weighted, w_quad, w_even, w_odd, tail_hash)).tolist())
        else:
            revision = hashlib.sha256(memoryview(raw.numpy())).digest()
    else:
        revision = tensor._version
    return id(tensor), tensor.dtype, tensor.device, revision


@dataclass
class MaskPlan:
    """Precomputed/lazily-cached mask compaction and span runs for a forward pass."""

    orig_mask: torch.Tensor
    orig_version: int | None
    compacted_mask: torch.Tensor | None = None
    compacted_version: int | None = None
    order: torch.Tensor | None = None
    has_compact: bool = False
    spans: tuple[tuple[int, int, torch.Tensor | None, bool], ...] | None = None
    spans_length: int = -1


def _mask_version(mask: torch.Tensor) -> int | None:
    return None if mask.is_inference() else mask._version


def _same_mask(a: torch.Tensor, b: torch.Tensor | None, ver_b: int | None) -> bool:
    if b is None:
        return False
    if a is b:
        return _mask_version(a) == ver_b
    if a.is_inference() or b.is_inference():
        return False
    return (
        a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
        and a._version == ver_b
    )


def _compute_compact_mask(mask):
    if mask is None or not bool((mask[:, 1:] & ~mask[:, :-1]).any()):
        return mask, None
    positions = torch.arange(mask.shape[1], device=mask.device)
    order = (positions + ~mask * mask.shape[1]).argsort(dim=1)
    return positions < mask.sum(1, keepdim=True), order


def _compute_mask_spans(mask, length):
    if mask is None:
        return ((0, length, None, True),)
    if length == 0:
        return ()
    changed = torch.cat((mask.new_ones(1), (mask[:, 1:] != mask[:, :-1]).any(0)))
    starts = changed.nonzero().flatten()
    flags = mask[:, starts]
    raw_spans = torch.stack((starts, flags.all(0), flags.any(0))).T.tolist()
    result = []
    for i, (start, full, any_valid) in enumerate(raw_spans):
        end = raw_spans[i + 1][0] if i + 1 < len(raw_spans) else length
        result.append((start, end, None if full else mask[:, start], bool(any_valid)))
    return tuple(result)


def prepare_mask_plan(mask: torch.Tensor | None) -> MaskPlan | None:
    """Create a lazily-populated MaskPlan for ``mask`` (or None if ``mask`` is None)."""
    if mask is None or _is_compiling():
        return None
    return MaskPlan(orig_mask=mask, orig_version=_mask_version(mask))


@contextmanager
def hoisted_mask_plan(mask: torch.Tensor | None):
    """Cache compact_mask and mask_spans across all layers sharing ``mask`` in one forward."""
    plan = prepare_mask_plan(mask)
    if plan is None:
        yield None
        return
    token = _mask_plan.set(plan)
    try:
        yield plan
    finally:
        _mask_plan.reset(token)


def compact_mask(mask, *, plan: MaskPlan | None = None):
    """Move valid positions to each row's prefix, preserving logical order."""
    if mask is None:
        return None, None
    active = plan if plan is not None else (None if _is_compiling() else _mask_plan.get())
    if active is not None and _same_mask(mask, active.orig_mask, active.orig_version):
        if not active.has_compact:
            comp, order = _compute_compact_mask(mask)
            active.compacted_mask = comp
            active.compacted_version = None if comp is None else _mask_version(comp)
            active.order = order
            active.has_compact = True
        return active.compacted_mask, active.order
    return _compute_compact_mask(mask)


def gather_time(tensor, order):
    shape = (*order.shape, *([1] * (tensor.ndim - 2)))
    return tensor.gather(1, order.reshape(shape).expand_as(tensor))


def mask_spans(mask, length, *, plan: MaskPlan | None = None):
    """Yield maximal runs of constant row validity with one device-to-host copy."""
    if mask is None:
        yield 0, length, None, True
        return
    if length == 0:
        return
    active = plan if plan is not None else (None if _is_compiling() else _mask_plan.get())
    if active is not None:
        if active.has_compact and _same_mask(mask, active.compacted_mask, active.compacted_version):
            if active.spans is None or active.spans_length != length:
                active.spans = _compute_mask_spans(mask, length)
                active.spans_length = length
            yield from active.spans
            return
        if not active.has_compact and _same_mask(mask, active.orig_mask, active.orig_version):
            if active.spans is None or active.spans_length != length:
                active.spans = _compute_mask_spans(mask, length)
                active.spans_length = length
            yield from active.spans
            return
    yield from _compute_mask_spans(mask, length)
