"""Correctness-first branching utilities for SHRF recurrent decoder states.

This baseline deliberately uses **full snapshots**: cloning, saving, restoring and
reordering allocate independent copies of all recurrent tensors.  An attached
:class:`~shrf.tape.IDTape` is also materialized as an independent in-memory
SQLite snapshot, including when the source uses file-backed ``reference``
checkpoint semantics.  Consequently these operations cost time and memory
proportional to the complete recurrent state plus archive size; they are not
O(1), copy-on-write, or suitable as a claim of cheap branching.

A future optimized implementation can share an immutable prefix and maintain a
touched-node delta/undo log for heaps, sketch rows, local history and matching
archive epochs.  That optimization must preserve the semantics of this module.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import fields
from typing import TypeAlias
from uuid import uuid4

import torch
from torch import Tensor

from .attention import AttentionState, LocalState
from .delta import SHRFDeltaState
from .episodic import EpisodicTier
from .layer import SHRFState
from .tape import IDTape

MemoryState: TypeAlias = SHRFState | SHRFDeltaState | AttentionState | LocalState
BlockState: TypeAlias = MemoryState | tuple[MemoryState, Tensor]


def _is_memory_state(state) -> bool:
    return isinstance(state, (SHRFState, SHRFDeltaState, AttentionState, LocalState))


def _state_batch(state: MemoryState) -> int:
    return state.count.shape[0]


def _is_block_state(state) -> bool:
    return _is_memory_state(state) or (
        isinstance(state, tuple) and len(state) == 2
        and _is_memory_state(state[0]) and isinstance(state[1], Tensor)
        and state[1].ndim == 3 and state[1].shape[0] == _state_batch(state[0])
    )


def _memory_state(state: BlockState) -> MemoryState:
    return state[0] if isinstance(state, tuple) else state


def _clone_memory(state: MemoryState, order: list[int] | None) -> MemoryState:
    batch = _state_batch(state)
    anchor = state.count
    index = None if order is None else torch.tensor(order, dtype=torch.long, device=anchor.device)
    values = {}
    for field in fields(state):
        value = getattr(state, field.name)
        if isinstance(value, Tensor):
            copied = (value.index_select(0, index.to(value.device))
                      if index is not None and value.ndim and value.shape[0] == batch
                      else value.clone())
        elif isinstance(value, IDTape):
            copied = value._copy_prefix(state.count.tolist(), order)
        else:
            copied = deepcopy(value)
        values[field.name] = copied
    cloned = type(state)(**values)
    if hasattr(state, "_owner"):
        cloned._owner, cloned._stamp = state._owner, state._stamp
    if hasattr(state, "_decoder_binding"):
        cloned._decoder_binding = state._decoder_binding
    return cloned


def _clone_state(state: BlockState, order: list[int] | None = None) -> BlockState:
    memory = _clone_memory(_memory_state(state), order)
    if _is_memory_state(state):
        return memory
    history = state[1]
    if order is None:
        return memory, history.clone()
    index = torch.tensor(order, dtype=torch.long, device=history.device)
    return memory, history.index_select(0, index)


def _copy_states(states, order=None):
    copied = [_clone_state(state, order) for state in states]
    # Each copy is independently addressable, including before its next update.
    # Preserve the mismatch if the caller supplied an already mixed cache.
    branches = {}
    for state in copied:
        memory = _memory_state(state)
        binding = getattr(memory, "_decoder_binding", None)
        if binding is not None:
            weights, branch = binding
            if branch not in branches:
                branches[branch] = uuid4().hex
            memory._decoder_binding = weights, branches[branch]
    return copied


def _as_indices(indices, *, name: str) -> list[int]:
    if isinstance(indices, Tensor):
        indices = indices.detach().cpu().tolist()
    try:
        raw = list(indices)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of integer indices") from error
    result = []
    for index in raw:
        if isinstance(index, bool):
            raise TypeError(f"{name} contains a boolean where an integer index is required")
        try:
            result.append(operator.index(index))
        except TypeError as error:
            raise TypeError(f"{name} must contain only integer indices") from error
    return result


class RecurrentCache:
    """Mutable current states with independent fork and prefix checkpoints.

    ``states`` contains one state per decoder block, including its local
    history when configured. Pass the cache to ``SHRFDecoder`` to update it
    in place. ``append`` adds the live state for one block. Batch operations
    are in-place and return ``self`` for serving
    loops; use ``fork`` first when the original branch must remain unchanged.

    Snapshots are reusable: restoring one never aliases its tensors or tape
    with the restored cache.  Reordering permits duplicate indices for beams
    and also removes omitted rows.  Every operation performs full copies, with
    memory cost linear in all heaps, auxiliary tensors and archived SQLite rows.
    """

    def __init__(self, states: Iterable[BlockState] | BlockState | None = None, *,
                 episodic: EpisodicTier | None = None):
        if states is None:
            self.states = []
        elif _is_block_state(states):
            self.states = [states]
        else:
            self.states = list(states)
            if not all(_is_block_state(state) for state in self.states):
                raise TypeError("Expected a SHRFState, SHRFDeltaState, AttentionState, LocalState, or block tuple")
        if episodic is not None and not isinstance(episodic, EpisodicTier):
            raise TypeError("episodic must be an EpisodicTier or None")
        self.episodic = episodic

    @property
    def current(self) -> list[BlockState]:
        """Current decoder-block states (the same live list as ``states``)."""
        return self.states

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self):
        return iter(self.states)

    def __getitem__(self, index):
        return self.states[index]

    def append(self, state: BlockState) -> RecurrentCache:
        """Append the live current recurrent state for the next decoder block."""
        if not _is_block_state(state):
            raise TypeError("Expected a SHRFState, SHRFDeltaState, AttentionState, LocalState, or block tuple")
        self.states.append(state)
        return self

    def clone(self) -> RecurrentCache:
        """Return an independent full copy of the current recurrent state."""
        episodic = None if self.episodic is None else EpisodicTier.restore(self.episodic.snapshot())
        return RecurrentCache(_copy_states(self.states), episodic=episodic)

    fork = clone

    def snapshot(self) -> RecurrentCache:
        """Return a reusable independent prefix checkpoint."""
        return self.clone()

    save_prefix = snapshot

    def restore(self, prefix: RecurrentCache) -> RecurrentCache:
        """Replace current states with a fresh copy of a saved prefix."""
        if not isinstance(prefix, RecurrentCache):
            raise TypeError("prefix must be a RecurrentCache snapshot")
        restored = _copy_states(prefix.states)
        self.states[:] = restored
        self.episodic = None if prefix.episodic is None else EpisodicTier.restore(prefix.episodic.snapshot())
        return self

    rollback = restore
    restore_prefix = restore

    def _batch_size(self) -> int:
        if not self.states:
            return 0
        batch = _state_batch(_memory_state(self.states[0]))
        if any(_state_batch(_memory_state(state)) != batch for state in self.states):
            raise ValueError("All recurrent states must have the same batch size")
        return batch

    def reorder(self, order) -> RecurrentCache:
        """Select batch rows in-place; duplicate indices create independent beams."""
        indices = _as_indices(order, name="order")
        batch = self._batch_size()
        if any(index < 0 or index >= batch for index in indices):
            raise IndexError(f"order index outside recurrent batch of size {batch}")
        reordered = _copy_states(self.states, indices)
        self.states[:] = reordered
        return self

    def remove_finished(self, finished) -> RecurrentCache:
        """Remove finished batch rows, preserving the order of surviving rows.

        ``finished`` is either a boolean mask with one entry per batch row or
        an iterable of integer row indices to remove.
        """
        boolean_tensor = isinstance(finished, Tensor) and finished.dtype == torch.bool
        if isinstance(finished, Tensor):
            if finished.ndim != 1:
                raise ValueError("finished must be one-dimensional")
            finished = finished.detach().cpu().tolist()
        raw = list(finished)
        if boolean_tensor or (raw and all(isinstance(value, bool) for value in raw)):
            batch = self._batch_size()
            if len(raw) != batch:
                raise ValueError("finished boolean mask must match the recurrent batch size")
            keep = [index for index, is_finished in enumerate(raw) if not is_finished]
        else:
            remove = set(_as_indices(raw, name="finished"))
            batch = self._batch_size()
            if any(index < 0 or index >= batch for index in remove):
                raise IndexError(f"finished index outside recurrent batch of size {batch}")
            keep = [index for index in range(batch) if index not in remove]
        return self.reorder(keep)
