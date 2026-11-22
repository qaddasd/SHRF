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

import torch
from torch import Tensor

from .layer import SHRFState
from .tape import IDTape

BlockState: TypeAlias = SHRFState | tuple[SHRFState, Tensor]


def _is_block_state(state) -> bool:
    return isinstance(state, SHRFState) or (
        isinstance(state, tuple) and len(state) == 2
        and isinstance(state[0], SHRFState) and isinstance(state[1], Tensor)
        and state[1].ndim == 3 and state[1].shape[0] == state[0].heap.shape[0]
    )


def _memory_state(state: BlockState) -> SHRFState:
    return state[0] if isinstance(state, tuple) else state


def _snapshot_tape(tape: IDTape) -> IDTape:
    """Force IDTape's snapshot form, never its shared file-reference form."""
    path, wal, identity, snapshot = tape.__getstate__()
    if snapshot is None:
        # ``reference`` checkpoints intentionally point at the same file.  A
        # cache branch instead needs a private archive, even for divergent row
        # writes at identical batch/time coordinates.
        with tape._transaction():
            snapshot = "\n".join(tape.db.iterdump())
    restored = IDTape.__new__(IDTape)
    restored.__setstate__((":memory:", False, identity, snapshot))
    return restored


def _reorder_tape(tape: IDTape, order: list[int]) -> IDTape:
    """Snapshot an archive and select/copy its batch rows in ``order``."""
    restored = _snapshot_tape(tape)
    observations = {}
    routes = {}
    for row in restored.db.execute("SELECT batch,t,key,value,gate FROM obs"):
        observations.setdefault(row[0], []).append(row[1:])
    for row in restored.db.execute("SELECT batch,tree,leaf,t,mass FROM route"):
        routes.setdefault(row[0], []).append(row[1:])

    new_observations = []
    new_routes = []
    for new_batch, old_batch in enumerate(order):
        new_observations.extend((new_batch, *row) for row in observations.get(old_batch, ()))
        new_routes.extend((new_batch, *row) for row in routes.get(old_batch, ()))

    # Duplicate beam indices must duplicate archive rows, rather than remap a
    # single row or leave stale batches that would conflict on the next write.
    with restored._transaction():
        restored.db.execute("DELETE FROM route")
        restored.db.execute("DELETE FROM obs")
        restored.db.executemany("INSERT INTO obs VALUES(?,?,?,?,?)", new_observations)
        restored.db.executemany("INSERT INTO route VALUES(?,?,?,?,?)", new_routes)
    return restored


def _clone_memory(state: SHRFState, order: list[int] | None) -> SHRFState:
    batch = state.heap.shape[0]
    index = None if order is None else torch.tensor(order, dtype=torch.long, device=state.heap.device)
    values = {}
    for field in fields(state):
        value = getattr(state, field.name)
        if isinstance(value, Tensor):
            copied = (value.index_select(0, index.to(value.device))
                      if index is not None and value.ndim and value.shape[0] == batch
                      else value.clone())
        elif isinstance(value, IDTape):
            copied = _snapshot_tape(value) if order is None else _reorder_tape(value, order)
        else:
            copied = deepcopy(value)
        values[field.name] = copied
    return SHRFState(**values)


def _clone_state(state: BlockState, order: list[int] | None = None) -> BlockState:
    memory = _clone_memory(_memory_state(state), order)
    if isinstance(state, SHRFState):
        return memory
    history = state[1]
    if order is None:
        return memory, history.clone()
    index = torch.tensor(order, dtype=torch.long, device=history.device)
    return memory, history.index_select(0, index)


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

    def __init__(self, states: Iterable[BlockState] | BlockState | None = None):
        if states is None:
            self.states = []
        elif _is_block_state(states):
            self.states = [states]
        else:
            self.states = list(states)
            if not all(_is_block_state(state) for state in self.states):
                raise TypeError("Expected a SHRFState or a block state with local history")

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
            raise TypeError("Expected a SHRFState or a block state with local history")
        self.states.append(state)
        return self

    def clone(self) -> RecurrentCache:
        """Return an independent full copy of the current recurrent state."""
        return RecurrentCache([_clone_state(state) for state in self.states])

    fork = clone

    def snapshot(self) -> RecurrentCache:
        """Return a reusable independent prefix checkpoint."""
        return self.clone()

    save_prefix = snapshot

    def restore(self, prefix: RecurrentCache) -> RecurrentCache:
        """Replace current states with a fresh copy of a saved prefix."""
        if not isinstance(prefix, RecurrentCache):
            raise TypeError("prefix must be a RecurrentCache snapshot")
        restored = [_clone_state(state) for state in prefix.states]
        self.states[:] = restored
        return self

    rollback = restore
    restore_prefix = restore

    def _batch_size(self) -> int:
        if not self.states:
            return 0
        batch = _memory_state(self.states[0]).heap.shape[0]
        if any(_memory_state(state).heap.shape[0] != batch for state in self.states):
            raise ValueError("All recurrent states must have the same batch size")
        return batch

    def reorder(self, order) -> RecurrentCache:
        """Select batch rows in-place; duplicate indices create independent beams."""
        indices = _as_indices(order, name="order")
        batch = self._batch_size()
        if any(index < 0 or index >= batch for index in indices):
            raise IndexError(f"order index outside recurrent batch of size {batch}")
        reordered = [_clone_state(state, indices) for state in self.states]
        self.states[:] = reordered
        return self

    def remove_finished(self, finished) -> RecurrentCache:
        """Remove finished batch rows, preserving the order of surviving rows.

        ``finished`` is either a boolean mask with one entry per batch row or
        an iterable of integer row indices to remove.
        """
        if isinstance(finished, Tensor):
            finished = finished.detach().cpu().tolist()
        raw = list(finished)
        if raw and all(isinstance(value, bool) for value in raw):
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
