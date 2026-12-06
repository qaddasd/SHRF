"""Transactions for recurrent state and helpers for batches with padding."""
import hashlib
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar

import torch

_active = ContextVar("shrf_stream_transaction", default=None)
_fast_mode = ContextVar("shrf_fast_mode", default=False)


def is_fast_mode() -> bool:
    """Return True when per-layer host sync checks and transaction journaling are bypassed."""
    return _fast_mode.get()


@contextmanager
def fast_mode(enabled: bool = True):
    """Context manager to bypass per-layer CPU-GPU finite/stamp syncs in hot loops."""
    token = _fast_mode.set(bool(enabled))
    try:
        yield
    finally:
        _fast_mode.reset(token)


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
        ep_snap = None if cache.episodic is None else cache.episodic.snapshot()
        row_snaps = (None if getattr(cache, "row_episodic", None) is None
                     else [t.snapshot() for t in cache.row_episodic])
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
                "memory", "previous_key", "k_cache", "v_cache", "history",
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

                cache.episodic = EpisodicTier.restore(ep_snap)
            else:
                cache.episodic = None
            if row_snaps is not None:
                from .episodic import EpisodicTier

                cache.row_episodic = [EpisodicTier.restore(s) for s in row_snaps]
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
                even_sum = raw[0::2].sum(dtype=torch.int64).item()
                odd_sum = raw[1::2].sum(dtype=torch.int64).item()
                head_u32 = raw[: (n // 4) * 4].view(torch.int32)
                w_even = head_u32[0::2].sum(dtype=torch.int64).item() if head_u32.numel() > 0 else 0
                revision = ("cuda_inf", n, even_sum, odd_sum, w_even)
        else:
            revision = hashlib.sha256(memoryview(raw.numpy())).digest()
    else:
        revision = tensor._version
    return id(tensor), tensor.dtype, tensor.device, revision


def compact_mask(mask):
    """Move valid positions to each row's prefix, preserving logical order."""
    if mask is None or not bool((mask[:, 1:] & ~mask[:, :-1]).any()):
        return mask, None
    positions = torch.arange(mask.shape[1], device=mask.device)
    order = (positions + ~mask * mask.shape[1]).argsort(dim=1)
    return positions < mask.sum(1, keepdim=True), order


def gather_time(tensor, order):
    shape = (*order.shape, *([1] * (tensor.ndim - 2)))
    return tensor.gather(1, order.reshape(shape).expand_as(tensor))


def mask_spans(mask, length):
    """Yield maximal runs of constant row validity with one device-to-host copy."""
    if mask is None:
        yield 0, length, None, True
        return
    if length == 0:
        return
    changed = torch.cat((mask.new_ones(1), (mask[:, 1:] != mask[:, :-1]).any(0)))
    starts = changed.nonzero().flatten()
    flags = mask[:, starts]
    spans = torch.stack((starts, flags.all(0), flags.any(0))).T.tolist()
    for i, (start, full, any_valid) in enumerate(spans):
        end = spans[i + 1][0] if i + 1 < len(spans) else length
        yield start, end, None if full else mask[:, start], bool(any_valid)
