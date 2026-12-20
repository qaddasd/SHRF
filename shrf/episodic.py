"""A bounded, exact associative episodic tier with explicit revisions.

The tier stores detached CPU tensors and has no dependency on the rest of SHRF.
Exact keys use their complete dtype, shape, and bit pattern, never a digest as
identity.  Capacity counts distinct keys, not revisions: FIFO eviction removes
a key and all of its revisions, so exact recall of that fact is lost.  This is
not an unbounded-memory mechanism.

``snapshot`` contains only primitive containers/values and CPU tensors.  It is
therefore suitable for ``torch.save`` and ``torch.load(..., weights_only=True)``
without serializing tier objects or requiring pickle object reconstruction.
"""
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TypeAlias

import torch

# dtype and complete bytes are part of identity; Python hash collisions are not.
KeyId: TypeAlias = tuple[str, tuple[int, ...], bytes]
_CACHE_UNSET = object()


def _key_hash(key_id: KeyId) -> int:
    """Return only a bucket hash; full KeyId equality resolves collisions."""
    return hash(key_id)


def _cpu_vector(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    cloned = tensor.detach().cpu().contiguous().clone()
    return cloned


def _key_id(key: torch.Tensor) -> KeyId:
    # uint8 view also supports dtypes such as bfloat16 without NumPy conversion.
    payload = key.contiguous().view(torch.uint8).numpy().tobytes()
    return str(key.dtype), tuple(key.shape), payload


def _integer(value, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.ndim != 0 or value.dtype.is_floating_point or value.dtype.is_complex:
            raise TypeError(f"{name} must contain integers")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must contain integers")
    return int(value)


def _scaled_vector(vector: torch.Tensor) -> tuple[torch.Tensor, float]:
    scale = float(vector.abs().amax()) if vector.numel() else 0.
    return (vector / scale if scale and math.isfinite(scale) else vector), scale


def _unit_vector(vector: torch.Tensor) -> torch.Tensor | None:
    scaled, scale = _scaled_vector(vector)
    return scaled / torch.linalg.vector_norm(scaled) if scale else None


@dataclass(frozen=True)
class Episode:
    """One immutable-at-the-boundary write revision.

    ``occurrence`` is one-based per exact key.  ``sequence`` is global write
    order; timestamps may arrive out of order.  Returned tensors are clones.
    """

    key: torch.Tensor
    value: torch.Tensor
    timestamp: int
    version: int
    occurrence: int
    sequence: int

    def _clone(self) -> "Episode":
        return Episode(self.key.clone(), self.value.clone(), self.timestamp,
                       self.version, self.occurrence, self.sequence)


@dataclass(frozen=True)
class Eviction:
    """A fact removed to make room, including every revision that was lost."""

    key: torch.Tensor
    revisions: tuple[Episode, ...]
    insertion: int
    reason: str = "capacity"


@dataclass(frozen=True)
class WriteResult:
    written: tuple[Episode, ...]
    evicted: tuple[Eviction, ...]
    pruned: tuple[Episode, ...] = ()


@dataclass(frozen=True)
class Match:
    episode: Episode
    distance: float


@dataclass
class _Fact:
    key: torch.Tensor
    insertion: int
    revisions: list[Episode]
    occurrence_count: int = 0


class EpisodicTier:
    """Versioned exact associative memory bounded by ``capacity`` facts.

    The latest accepted write is the default query result, irrespective of its
    timestamp or caller-supplied version label.  ``version`` defaults to the
    occurrence number.  Revising a key does not refresh its FIFO eviction age.
    Erase and eviction never silently replace a fact with an approximation.
    """

    def __init__(
        self,
        capacity: int = 1024,
        *,
        revisions_per_key: int | None = None,
        backend: str = "python",
        seed: tuple[int, int] | int | None = None,
    ):
        if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if revisions_per_key is not None:
            revisions_per_key = _integer(revisions_per_key, "revisions_per_key")
            if revisions_per_key < 1:
                raise ValueError("revisions_per_key must be positive")
        if backend not in ("python", "rust", "auto"):
            raise ValueError("backend must be 'python', 'rust', or 'auto'")
        self.capacity = int(capacity)
        self.revisions_per_key = revisions_per_key
        self._rust = None
        if backend in ("rust", "auto"):
            try:
                from .rust_backend import RustEpisodicTier

                self._rust = RustEpisodicTier(
                    self.capacity, revisions_per_key=revisions_per_key, seed=seed,
                )
            except (FileNotFoundError, OSError, RuntimeError):
                if backend == "rust":
                    raise
        self.backend = "rust" if self._rust is not None else "python"
        self._closed = False
        self._facts: dict[KeyId, _Fact] = {}
        self._buckets: dict[int, list[KeyId]] = {}
        self._order: OrderedDict[KeyId, None] = OrderedDict()
        self._next_sequence = 0
        self._nearest_f32_cache: object = _CACHE_UNSET
        self._bank_cache: dict[tuple[int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _invalidate_cache(self) -> None:
        self._nearest_f32_cache = _CACHE_UNSET
        self._bank_cache.clear()

    def _ensure_open(self) -> None:
        if getattr(self, "_closed", False):
            raise RuntimeError("EpisodicTier is closed")

    def __len__(self) -> int:
        self._ensure_open()
        if self._rust is not None:
            return len(self._rust)
        return len(self._facts)

    @property
    def revision_count(self) -> int:
        self._ensure_open()
        if self._rust is not None:
            return self._rust.revision_count
        return sum(len(fact.revisions) for fact in self._facts.values())

    def probe_stats(self) -> dict[str, int | float] | None:
        """Return Robin-Hood SipHash probe telemetry when backed by Rust, else None."""
        self._ensure_open()
        if self._rust is not None:
            return self._rust.probe_stats()
        return None

    def close(self) -> None:
        if self._rust is not None:
            self._rust.close()
            self._rust = None
        self._invalidate_cache()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _bucket(self, key_id: KeyId) -> list[KeyId]:
        return self._buckets.setdefault(_key_hash(key_id), [])

    def _find(self, key_id: KeyId) -> _Fact | None:
        # Never use a hash/digest match as evidence that two tensors are equal.
        for candidate in self._buckets.get(_key_hash(key_id), ()):
            if candidate == key_id:
                return self._facts[key_id]
        return None

    def _insert(self, key_id: KeyId, fact: _Fact) -> None:
        self._bucket(key_id).append(key_id)
        self._facts[key_id] = fact
        self._order[key_id] = None
        self._invalidate_cache()

    def _drop(self, key_id: KeyId) -> _Fact:
        fact = self._facts.pop(key_id)
        del self._order[key_id]
        bucket = self._buckets[_key_hash(key_id)]
        bucket.remove(key_id)
        if not bucket:
            del self._buckets[_key_hash(key_id)]
        self._invalidate_cache()
        return fact

    @staticmethod
    def _eviction(fact: _Fact) -> Eviction:
        return Eviction(fact.key.clone(), tuple(x._clone() for x in fact.revisions),
                        fact.insertion)

    def _evict_oldest(self) -> Eviction:
        key_id = next(iter(self._order))
        return self._eviction(self._drop(key_id))

    @staticmethod
    def _metadata(values, batch: int, name: str) -> list[int | None]:
        if values is None:
            return [None] * batch
        if isinstance(values, torch.Tensor):
            if values.ndim == 0:
                return [_integer(values, name)] * batch
            if values.ndim != 1 or len(values) != batch:
                raise ValueError(f"{name} must be scalar or have batch length {batch}")
            return [_integer(x, name) for x in values]
        if isinstance(values, Integral) and not isinstance(values, bool):
            return [_integer(values, name)] * batch
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            if len(values) != batch:
                raise ValueError(f"{name} must be scalar or have batch length {batch}")
            return [_integer(x, name) for x in values]
        raise TypeError(f"{name} must contain integers")

    def write(self, keys: torch.Tensor, values: torch.Tensor, *,
              timestamps=None, versions=None) -> WriteResult:
        """Write one ``[D]`` pair or equally batched ``[B,D]``/``[B,V]`` pairs.

        Scalar metadata broadcast over a batch.  Duplicate keys within a batch
        are processed in order, so the last one is latest.  Input validation is
        completed before the tier is mutated; all input tensors are cloned.
        """
        self._ensure_open()
        if self._rust is not None:
            return self._rust.write(keys, values, timestamps=timestamps, versions=versions)
        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise TypeError("keys and values must be torch.Tensor instances")
        if keys.ndim == 1:
            if values.ndim != 1:
                raise ValueError("stream keys require a stream value vector")
            keys, values = keys.unsqueeze(0), values.unsqueeze(0)
        elif keys.ndim == 2:
            if values.ndim != 2 or values.shape[0] != keys.shape[0]:
                raise ValueError("batched keys and values must have equal batch dimensions")
        else:
            raise ValueError("keys must have shape [D] or [B,D]")
        batch = keys.shape[0]
        times = self._metadata(timestamps, batch, "timestamps")
        nums = self._metadata(versions, batch, "versions")
        if any(x is not None and x < 0 for x in nums):
            raise ValueError("versions must be non-negative")
        # Clone and validate every row before any eviction or write can occur.
        key_rows = [_cpu_vector(k, "keys") for k in keys]
        value_rows = [_cpu_vector(v, "values") for v in values]

        written, evicted, pruned = [], [], []
        for key, value, timestamp, version in zip(key_rows, value_rows, times, nums, strict=True):
            key_id = _key_id(key)
            fact = self._find(key_id)
            if fact is None and len(self) == self.capacity:
                evicted.append(self._evict_oldest())
            sequence = self._next_sequence
            self._next_sequence += 1
            if fact is None:
                fact = _Fact(key.clone(), sequence, [])
                self._insert(key_id, fact)
            occurrence = fact.occurrence_count + 1
            fact.occurrence_count = occurrence
            episode = Episode(key, value, sequence if timestamp is None else timestamp,
                              occurrence if version is None else version, occurrence, sequence)
            fact.revisions.append(episode)
            if self.revisions_per_key is not None and len(fact.revisions) > self.revisions_per_key:
                pruned.append(fact.revisions.pop(0)._clone())
            written.append(episode._clone())
        if written:
            self._invalidate_cache()
        return WriteResult(tuple(written), tuple(evicted), tuple(pruned))

    @staticmethod
    def _occurrence(occurrence: int) -> int:
        occurrence = _integer(occurrence, "occurrence")
        if occurrence == 0 or occurrence < -1:
            raise ValueError("occurrence must be -1 (latest) or a positive one-based index")
        return occurrence

    def query(self, key: torch.Tensor, *, occurrence: int = -1) -> Episode | None:
        """Return an exact key's latest or one-based nth retained revision."""
        self._ensure_open()
        if self._rust is not None:
            return self._rust.query(key, occurrence=occurrence)
        occurrence = self._occurrence(occurrence)
        vector = _cpu_vector(key, "key")
        fact = self._find(_key_id(vector))
        if fact is None:
            return None
        if occurrence == -1:
            return fact.revisions[-1]._clone()
        for episode in fact.revisions:
            if episode.occurrence == occurrence:
                return episode._clone()
        return None

    def nearest(self, key: torch.Tensor, *, top_k: int = 1,
                tolerance: float | None = None, cosine: bool = False) -> tuple[Match, ...]:
        """Rank latest revisions by Euclidean or cosine distance.

        Results at distance <= ``tolerance`` are retained; ties use FIFO key
        insertion order. Cosine distance involving a zero vector is defined as
        1. Approximate matching uses finite real vectors. This helper never creates or
        approximates a value: every result is a retained exact Episode.
        """
        self._ensure_open()
        if self._rust is not None:
            return self._rust.nearest(key, top_k=top_k, tolerance=tolerance, cosine=cosine)
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if tolerance is not None and (isinstance(tolerance, bool) or tolerance < 0 or not math.isfinite(tolerance)):
            raise ValueError("tolerance must be finite and non-negative")
        query = _cpu_vector(key, "key")
        if query.is_complex() or not torch.isfinite(query).all():
            raise ValueError("nearest query must be finite and real")

        # Fast SIMD Rust / vectorized float32 path for normal-scale float32 vectors.
        q_amax = float(query.abs().amax()) if query.numel() > 0 else 0.0
        if (
            query.dtype == torch.float32
            and query.numel() > 0
            and len(self._order) >= 8
            and q_amax < 1e12
            and (q_amax == 0.0 or q_amax >= 1e-12)
        ):
            fast = self._nearest_fast_f32(query, top_k=top_k, tolerance=tolerance, cosine=cosine)
            if fast is not None:
                return fast

        query = query.to(torch.float64)
        unit_query = _unit_vector(query) if cosine else None
        ranked = []
        for key_id in self._order:
            fact = self._facts[key_id]
            if fact.key.shape != query.shape or fact.key.is_complex() or not torch.isfinite(fact.key).all():
                continue
            candidate = fact.key.to(torch.float64)
            if cosine:
                unit_candidate = _unit_vector(candidate)
                distance = (
                    1.0
                    if unit_query is None or unit_candidate is None
                    else float((0.5 * (unit_candidate - unit_query).square().sum()).clamp(0.0, 2.0))
                )
            else:
                diff, scale = _scaled_vector(query - candidate)
                distance = float(torch.linalg.vector_norm(diff)) * scale if math.isfinite(scale) else scale
            if tolerance is None or distance <= tolerance:
                ranked.append((distance, fact.insertion, fact.revisions[-1]))
        ranked.sort(key=lambda row: (row[0], row[1]))
        return tuple(Match(episode._clone(), distance) for distance, _, episode in ranked[:top_k])

    def _get_nearest_f32_cache(self) -> tuple[int, tuple[_Fact, ...], torch.Tensor] | None:
        cached = self._nearest_f32_cache
        if cached is not _CACHE_UNSET:
            return cached  # type: ignore[return-value]
        if not self._order:
            empty = (0, (), torch.empty((0, 0), dtype=torch.float32))
            self._nearest_f32_cache = empty
            return empty
        facts: list[_Fact] = []
        vecs: list[torch.Tensor] = []
        dim0: int | None = None
        for key_id in self._order:
            fact = self._facts[key_id]
            k = fact.key
            if k.dtype != torch.float32 or k.ndim != 1 or k.shape[0] == 0:
                self._nearest_f32_cache = None
                return None
            if dim0 is None:
                dim0 = k.shape[0]
            elif k.shape[0] != dim0:
                self._nearest_f32_cache = None
                return None
            facts.append(fact)
            vecs.append(k)
        bank = torch.stack(vecs, dim=0).contiguous()  # [N, D]
        if not bool(torch.isfinite(bank).all()):
            self._nearest_f32_cache = None
            return None
        row_amax = bank.abs().amax(dim=-1)
        if bool(((row_amax >= 1e12) | ((row_amax > 0.0) & (row_amax < 1e-12))).any()):
            self._nearest_f32_cache = None
            return None
        assert dim0 is not None
        built = (dim0, tuple(facts), bank)
        self._nearest_f32_cache = built
        return built

    def _nearest_fast_f32(
        self,
        query: torch.Tensor,
        *,
        top_k: int,
        tolerance: float | None,
        cosine: bool,
    ) -> tuple[Match, ...] | None:
        cached = self._get_nearest_f32_cache()
        if cached is None:
            return None
        cached_dim, facts, bank = cached
        if not facts:
            return ()
        if cached_dim != query.shape[0]:
            return None
        from .rust_backend import native_episodic_distances

        native_dists = native_episodic_distances(bank, query, cosine=cosine)
        if native_dists is not None:
            d_tensor = native_dists
        elif cosine:
            qn = torch.linalg.vector_norm(query)
            bn = torch.linalg.vector_norm(bank, dim=-1)
            q_u = query / qn.clamp_min(1e-30)
            b_u = bank / bn.clamp_min(1e-30).unsqueeze(-1)
            zero_mask = (qn == 0) | (bn == 0)
            d_tensor = torch.where(
                zero_mask,
                torch.ones_like(bn),
                (0.5 * (b_u - q_u.unsqueeze(0)).square().sum(dim=-1)).clamp(0.0, 2.0),
            )
        else:
            d_tensor = torch.linalg.vector_norm(bank - query.unsqueeze(0), dim=-1)

        # Re-score candidates near the top_k / tolerance boundary in exact FP64 so
        # near-parallel cosine distances and tight tolerances never suffer FP32 cancellation.
        k_lim = min(top_k, len(facts))
        kth = float(d_tensor.kthvalue(k_lim).values.item())
        margin_k = 1e-4 * max(1.0, kth)
        bound = kth + margin_k
        if tolerance is not None:
            tol_bound = tolerance + 1e-4 * max(1.0, tolerance)
            bound = min(bound, tol_bound)
        cand_indices = (d_tensor <= bound).nonzero(as_tuple=False).flatten()
        if cand_indices.numel() == 0:
            return ()

        q64 = query.to(torch.float64)
        cand_bank64 = bank.index_select(0, cand_indices).to(torch.float64)
        if cosine:
            u_q = _unit_vector(q64)
            if u_q is None:
                dists64 = [1.0] * cand_indices.numel()
            else:
                row_scale = cand_bank64.abs().amax(dim=-1, keepdim=True)
                safe_scale = torch.where(row_scale > 0, row_scale, torch.ones_like(row_scale))
                scaled_b = cand_bank64 / safe_scale
                b_norm = torch.linalg.vector_norm(scaled_b, dim=-1, keepdim=True)
                u_b = scaled_b / torch.where(b_norm > 0, b_norm, torch.ones_like(b_norm))
                d64 = (0.5 * (u_b - u_q.unsqueeze(0)).square().sum(dim=-1)).clamp(0.0, 2.0)
                d64 = torch.where(row_scale.squeeze(-1) == 0, torch.ones_like(d64), d64)
                dists64 = d64.tolist()
        else:
            diff64 = q64.unsqueeze(0) - cand_bank64
            d_scale = diff64.abs().amax(dim=-1, keepdim=True)
            safe_d = torch.where(d_scale > 0, d_scale, torch.ones_like(d_scale))
            d64 = torch.linalg.vector_norm(diff64 / safe_d, dim=-1) * d_scale.squeeze(-1)
            dists64 = d64.tolist()

        ranked = []
        for idx, dist in zip(cand_indices.tolist(), dists64, strict=True):
            if tolerance is None or dist <= tolerance:
                fact = facts[idx]
                ranked.append((dist, fact.insertion, fact.revisions[-1]))
        ranked.sort(key=lambda row: (row[0], row[1]))
        return tuple(Match(ep._clone(), dist) for dist, _, ep in ranked[:top_k])

    def export_bank(self, dim: int, val_dim: int, device=None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        """Return matching-shape [N, dim] keys and [N, val_dim] latest values for neural retrieval."""
        self._ensure_open()
        if self._rust is not None:
            return self._rust.export_bank(dim, val_dim, device=device, dtype=dtype)
        cache_key = (dim, val_dim, dtype)
        cached = self._bank_cache.get(cache_key)
        if cached is None:
            ks, vs = [], []
            for key_id in self._order:
                fact = self._facts[key_id]
                ep = fact.revisions[-1]
                if fact.key.shape == (dim,) and ep.value.shape == (val_dim,):
                    ks.append(fact.key)
                    vs.append(ep.value)
            if not ks:
                cached = (
                    torch.empty((0, dim), dtype=dtype),
                    torch.empty((0, val_dim), dtype=dtype),
                )
            else:
                cached = (
                    torch.stack(ks, dim=0).to(dtype=dtype).contiguous(),
                    torch.stack(vs, dim=0).to(dtype=dtype).contiguous(),
                )
            if len(self._bank_cache) >= 4:
                self._bank_cache.clear()
            self._bank_cache[cache_key] = cached
        k_cpu, v_cpu = cached
        target_device = torch.device("cpu") if device is None else torch.device(device)
        if k_cpu.shape[0] == 0:
            return (
                torch.empty((0, dim), device=target_device, dtype=dtype),
                torch.empty((0, val_dim), device=target_device, dtype=dtype),
            )
        if target_device.type == "cpu":
            return k_cpu.clone(), v_cpu.clone()
        return k_cpu.to(device=target_device), v_cpu.to(device=target_device)

    def time_range(self, start: int | None = None, end: int | None = None, *,
                   key: torch.Tensor | None = None) -> tuple[Episode, ...]:
        """Return retained revisions in half-open time ``[start, end)``.

        Ordering is ``(timestamp, global write sequence)``.  An optional exact
        key restricts the result to that fact; unrelated facts are unaffected.
        """
        self._ensure_open()
        if self._rust is not None:
            return self._rust.time_range(start, end, key=key)
        if start is not None:
            start = _integer(start, "start")
        if end is not None:
            end = _integer(end, "end")
        if start is not None and end is not None and end < start:
            raise ValueError("end must not precede start")
        episodes = []
        if key is not None:
            fact = self._find(_key_id(_cpu_vector(key, "key")))
            if fact is None:
                return ()
            facts_iter = (fact,)
        else:
            facts_iter = (self._facts[candidate_id] for candidate_id in self._order)
        for fact in facts_iter:
            for episode in fact.revisions:
                if ((start is None or episode.timestamp >= start)
                        and (end is None or episode.timestamp < end)):
                    episodes.append(episode._clone())
        episodes.sort(key=lambda x: (x.timestamp, x.sequence))
        return tuple(episodes)

    def erase(self, key: torch.Tensor, *, occurrence: int | None = None) -> tuple[Episode, ...]:
        """Erase one exact fact, or only its nth revision, returning what was removed."""
        self._ensure_open()
        if self._rust is not None:
            return self._rust.erase(key, occurrence=occurrence)
        vector = _cpu_vector(key, "key")
        key_id = _key_id(vector)
        fact = self._find(key_id)
        if fact is None:
            return ()
        if occurrence is None:
            return tuple(x._clone() for x in self._drop(key_id).revisions)
        occurrence = self._occurrence(occurrence)
        if occurrence == -1:
            index = len(fact.revisions) - 1
        else:
            index = next((i for i, episode in enumerate(fact.revisions)
                          if episode.occurrence == occurrence), None)
            if index is None:
                return ()
        removed = fact.revisions.pop(index)
        # Occurrences denote original write order and are not renumbered.
        if not fact.revisions:
            self._drop(key_id)
        else:
            self._invalidate_cache()
        return (removed._clone(),)

    def clear(self) -> int:
        """Erase every fact and revision; return the number of distinct keys removed."""
        self._ensure_open()
        if self._rust is not None:
            return self._rust.clear()
        count = len(self)
        self._facts.clear()
        self._buckets.clear()
        self._order.clear()
        self._next_sequence = 0
        self._invalidate_cache()
        return count

    def snapshot(self) -> dict:
        """Return an independent weights-only-safe snapshot (no tier objects)."""
        self._ensure_open()
        if self._rust is not None:
            return self._rust.snapshot()
        facts = []
        for key_id in self._order:
            fact = self._facts[key_id]
            revisions = [{"value": episode.value.clone(), "timestamp": episode.timestamp,
                          "version": episode.version, "occurrence": episode.occurrence,
                          "sequence": episode.sequence} for episode in fact.revisions]
            facts.append({"key": fact.key.clone(), "insertion": fact.insertion,
                          "occurrence_count": fact.occurrence_count,
                          "revisions": revisions})
        return {"format": 1, "capacity": self.capacity, "revisions_per_key": self.revisions_per_key,
                "next_sequence": self._next_sequence, "facts": facts}

    @classmethod
    def restore(cls, snapshot: Mapping, *, backend: str = "python", seed=None) -> "EpisodicTier":
        """Reconstruct and validate a snapshot without importing pickled objects."""
        if not isinstance(snapshot, Mapping) or snapshot.get("format") != 1:
            raise ValueError("unsupported episodic snapshot")
        if backend not in ("python", "rust", "auto"):
            raise ValueError("backend must be 'python', 'rust', or 'auto'")
        if backend in ("rust", "auto"):
            try:
                from .rust_backend import RustEpisodicTier

                rust_tier = RustEpisodicTier.restore(snapshot, seed=seed)
            except (FileNotFoundError, OSError, RuntimeError):
                if backend == "rust":
                    raise
            else:
                tier = cls.__new__(cls)
                tier.capacity = rust_tier.capacity
                tier.revisions_per_key = rust_tier.revisions_per_key
                tier._rust = rust_tier
                tier.backend = "rust"
                tier._closed = False
                tier._facts = {}
                tier._buckets = {}
                tier._order = OrderedDict()
                tier._next_sequence = 0
                tier._nearest_f32_cache = _CACHE_UNSET
                tier._bank_cache = {}
                return tier
        try:
            tier = cls(snapshot["capacity"], revisions_per_key=snapshot.get("revisions_per_key"), backend="python")
            next_sequence = _integer(snapshot["next_sequence"], "next_sequence")
            raw_facts = snapshot["facts"]
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed episodic snapshot") from exc
        if next_sequence < 0 or not isinstance(raw_facts, list):
            raise ValueError("invalid episodic snapshot")
        if len(raw_facts) > tier.capacity:
            raise ValueError("snapshot exceeds capacity")
        sequences = set()
        prev_insertion = -1
        for raw_fact in raw_facts:
            if not isinstance(raw_fact, Mapping):
                raise ValueError("malformed fact in snapshot")
            try:
                key = _cpu_vector(raw_fact["key"], "snapshot key")
                raw_revs = raw_fact["revisions"]
                insertion = _integer(raw_fact["insertion"], "insertion")
                occurrence_count = _integer(raw_fact["occurrence_count"], "occurrence_count")
            except (KeyError, TypeError) as exc:
                raise ValueError("malformed fact in snapshot") from exc
            key_id = _key_id(key)
            if tier._find(key_id) is not None or not isinstance(raw_revs, list):
                raise ValueError("duplicate or malformed fact in snapshot")
            if insertion <= prev_insertion or insertion >= next_sequence:
                raise ValueError("non-monotonic or invalid fact insertion order in snapshot")
            prev_insertion = insertion
            fact = _Fact(key, insertion, [], occurrence_count)
            if not raw_revs:
                raise ValueError("snapshot facts must have revisions")
            if tier.revisions_per_key is not None and len(raw_revs) > tier.revisions_per_key:
                raise ValueError("snapshot exceeds revisions_per_key")
            previous_occurrence = 0
            for raw in raw_revs:
                if not isinstance(raw, Mapping):
                    raise ValueError("malformed revision in snapshot")
                try:
                    value = _cpu_vector(raw["value"], "snapshot value")
                    timestamp = _integer(raw["timestamp"], "timestamp")
                    version = _integer(raw["version"], "version")
                    occurrence = _integer(raw["occurrence"], "occurrence")
                    sequence = _integer(raw["sequence"], "sequence")
                except (KeyError, TypeError) as exc:
                    raise ValueError("malformed revision in snapshot") from exc
                if (occurrence <= previous_occurrence or occurrence > occurrence_count
                        or version < 0 or sequence < 0
                        or sequence < insertion
                        or sequence >= next_sequence or sequence in sequences):
                    raise ValueError("invalid revision metadata in snapshot")
                if fact.revisions and sequence <= fact.revisions[-1].sequence:
                    raise ValueError("non-monotonic revision order in snapshot")
                previous_occurrence = occurrence
                sequences.add(sequence)
                fact.revisions.append(Episode(key.clone(), value, timestamp, version,
                                              occurrence, sequence))
            tier._insert(key_id, fact)
        tier._next_sequence = next_sequence
        return tier
