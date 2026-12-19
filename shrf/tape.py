"""Optional exact cold archive, indexed by batch, tree, leaf and token position."""
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


@dataclass
class Recovery:
    time: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    weight: torch.Tensor
    truncated: bool = False
    total: int = 0
    coverage: tuple[int, int] | None = None

    @property
    def found(self):
        """Number of returned records; ``total`` is the count before limiting."""
        return len(self.time)


class TapeConflictError(sqlite3.IntegrityError):
    """An archived position was reused for a different observation."""


class IDTape:
    """SQLite-backed observation archive.

    Archive operations and conflict retries use SQLite savepoints. Recurrent
    updates own their transaction and roll back tensor changes on exceptions.
    Snapshot checkpoints materialize a full SQL dump in memory.
    Reference checkpoints still name a live database and are not immutable
    snapshots or a cross-process concurrency protocol.
    """

    _MAX_NDIM = 32
    _MAX_ARRAY_BYTES = 256 * 1024 * 1024
    _FLOAT_WIDTHS = (2, 4, 8)

    def __init__(self, path: str | Path = ":memory:", *, wal=False, checkpoint_mode="snapshot"):
        if checkpoint_mode not in ("snapshot", "reference"):
            raise ValueError("checkpoint_mode must be 'snapshot' or 'reference'")
        self.path = str(path) if str(path) == ":memory:" else str(Path(path).resolve())
        self.wal = bool(wal)
        self.checkpoint_mode = checkpoint_mode
        self.db = sqlite3.connect(self.path)
        self._configure()
        self._create_tables()
        with self._transaction():
            self.db.execute("INSERT OR IGNORE INTO tape_identity VALUES(1,?)", (uuid4().hex,))
            self.identity = self._identity()

    def _configure(self):
        self.db.execute("PRAGMA foreign_keys = ON")
        if self.wal and self.path != ":memory:":
            mode = self.db.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if mode != "wal":
                self.db.close()
                raise RuntimeError("SQLite could not enable WAL for this archive")
            self.db.execute("PRAGMA synchronous = NORMAL")

    def _create_tables(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS obs(
              batch INTEGER, t INTEGER, key BLOB, value BLOB, gate REAL,
              PRIMARY KEY(batch,t)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS route(
              batch INTEGER, tree INTEGER, leaf INTEGER, t INTEGER, mass REAL,
              PRIMARY KEY(batch,tree,leaf,t),
              FOREIGN KEY(batch,t) REFERENCES obs(batch,t)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS route_position ON route(batch,t,tree,leaf);
            CREATE TABLE IF NOT EXISTS tape_identity(
              singleton INTEGER PRIMARY KEY CHECK(singleton = 1), token TEXT NOT NULL);
        """)
        self._create_observation_schema()

    def _create_observation_schema(self):
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS observation_schema(
              singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
              version INTEGER NOT NULL, key_header BLOB NOT NULL, value_header BLOB NOT NULL
            )
        """)

    def _check_observation_schema(self, payload):
        if not payload:
            return
        _, _, key, value, _ = payload[0]
        # Each encoded header includes element width, rank and dimensions.
        headers = key[:10], value[:6]
        saved = self.db.execute("SELECT version,key_header,value_header FROM observation_schema").fetchone()
        if saved is None:
            # One-time migration of tapes written before the schema was stored.
            existing = self.db.execute(
                "SELECT 1 FROM obs WHERE substr(key,1,10) != ? OR substr(value,1,6) != ? LIMIT 1",
                headers,
            ).fetchone()
            if existing is not None:
                raise TapeConflictError("Archive already contains a different observation schema")
            self.db.execute("INSERT INTO observation_schema VALUES(1,1,?,?)", headers)
        elif saved != (1, *headers):
            raise TapeConflictError("Archive already contains a different observation schema")

    def _identity(self):
        return self.db.execute("SELECT token FROM tape_identity WHERE singleton=1").fetchone()[0]

    def _copy_prefix(self, counts, order=None):
        """Copy only rows visible at each logical position, without a full SQL dump."""
        if self.db.in_transaction:
            raise RuntimeError("Cannot branch an IDTape with an active transaction")
        target = IDTape()
        try:
            with self._transaction(), target._transaction():
                schema = self.db.execute(
                    "SELECT singleton,version,key_header,value_header FROM observation_schema"
                ).fetchall()
                target.db.executemany("INSERT INTO observation_schema VALUES(?,?,?,?)", schema)
                for new, old in enumerate(range(len(counts)) if order is None else order):
                    args = new, old, counts[old]
                    target.db.executemany(
                        "INSERT INTO obs VALUES(?,?,?,?,?)",
                        self.db.execute("SELECT ?,t,key,value,gate FROM obs WHERE batch=? AND t<?", args),
                    )
                    target.db.executemany(
                        "INSERT INTO route VALUES(?,?,?,?,?)",
                        self.db.execute("SELECT ?,tree,leaf,t,mass FROM route WHERE batch=? AND t<?", args),
                    )
        except BaseException:
            target.close()
            raise
        return target

    def __getstate__(self):
        if self.db.in_transaction:
            raise RuntimeError("Cannot checkpoint an IDTape with an active outer transaction")
        if self.checkpoint_mode == "reference" and self.path != ":memory:":
            return self.path, self.wal, self.identity, None
        # The savepoint makes iterdump a point-in-time read. Uncommitted caller
        # state is rejected above rather than silently embedded in a checkpoint.
        with self._transaction():
            snapshot = "\n".join(self.db.iterdump())
        return ":memory:", False, self.identity, snapshot

    def __setstate__(self, state):
        self.path, self.wal, self.identity, snapshot = state
        self.checkpoint_mode = "snapshot" if snapshot is not None else "reference"
        self.db = None
        try:
            if snapshot is not None:
                self.db = sqlite3.connect(":memory:")
                self.db.executescript(snapshot)
                self._configure()
            else:
                uri = Path(self.path).as_uri() + "?mode=rw"
                self.db = sqlite3.connect(uri, uri=True)
                self._configure()
                self.db.execute("SELECT batch,t FROM obs LIMIT 0")
                self.db.execute("SELECT batch,tree,leaf,t FROM route LIMIT 0")
                if self._identity() != self.identity:
                    raise TapeConflictError("Checkpoint points to a different SQLite archive")
            self._create_observation_schema()
        except BaseException:
            if self.db is not None:
                self.db.close()
            raise

    @contextmanager
    def _transaction(self):
        # An outer transaction, if any, stays owned by the caller.
        sp_id = getattr(self, "_sp_counter", 0) + 1
        self._sp_counter = sp_id
        sp_name = f"shrf_tape_{sp_id}"
        self.db.execute(f"SAVEPOINT {sp_name}")
        try:
            yield
            self.db.execute(f"RELEASE {sp_name}")
        except BaseException:
            if self.db.in_transaction:
                self.db.execute(f"ROLLBACK TO {sp_name}")
                self.db.execute(f"RELEASE {sp_name}")
            raise

    def record(self, starts, keys, values, gate, leaves, mass, *, valid_batch=None):
        """Archive a chunk, leaving rows without logical time untouched."""
        starts, keys, values, gate, leaves, mass = (
            x.detach().cpu().numpy() for x in (starts, keys, values, gate, leaves, mass))
        if keys.ndim != 4 or values.ndim != 3 or leaves.ndim != 4:
            raise ValueError("Invalid archive observation ranks")
        B, C, E, _ = keys.shape
        if (starts.shape != (B,) or values.shape[:2] != (B, C) or gate.shape != (B, C)
                or leaves.shape[:3] != (B, C, E) or leaves.shape != mass.shape):
            raise ValueError("Archive observation shapes must share batch, time and tree dimensions")
        if valid_batch is not None:
            if valid_batch.shape != (B,) or valid_batch.dtype != torch.bool:
                raise ValueError("Expected a boolean valid_batch mask for archive batch rows")
            valid_batch = valid_batch.detach().cpu().numpy()
        active_starts = starts if valid_batch is None else starts[valid_batch]
        if starts.dtype.kind not in "iu" or (active_starts < 0).any() or (
                active_starts > np.iinfo(np.int64).max - max(0, C-1)).any():
            raise ValueError("Archive positions must fit the non-negative int64 range")
        if leaves.dtype.kind not in "iu" or (leaves < 0).any() or (leaves > np.iinfo(np.int64).max).any():
            raise ValueError("Archive leaves must fit the non-negative int64 range")
        if keys.dtype.kind != "f" or values.dtype.kind != "f" or any(
                array.dtype.kind not in "biuf" for array in (gate, mass)):
            raise ValueError("Archive keys and values must be floating point and weights must be real")
        if not all(np.isfinite(array).all() for array in (keys, values, gate, mass)):
            raise ValueError("Archive observations must be finite")
        if not ((gate >= 0) & (gate <= 1)).all() or not ((mass >= 0) & (mass <= 1)).all():
            raise ValueError("Archive gate and route mass must be in [0, 1]")
        payload, routes = [], []
        skipped = {}
        # np.save headers are unnecessary: encode dimensionality and dtype with each blob.
        for b in range(B):
            if valid_batch is not None and not valid_batch[b]:
                continue
            for s in range(C):
                t = int(starts[b]) + s
                g = float(gate[b, s])
                if g <= 0:
                    skipped.setdefault(b, set()).add(t)
                    continue
                payload.append((b, t, self._encode(keys[b, s]), self._encode(values[b, s]), g))
                for e in range(E):
                    seen_leaves: set[int] = set()
                    for leaf, w in zip(leaves[b, s, e], mass[b, s, e], strict=False):
                        if w > 0:
                            leaf_i = int(leaf)
                            if leaf_i in seen_leaves:
                                raise ValueError(
                                    f"Duplicate leaf {leaf_i} for batch={b}, t={t}, tree={e}"
                                )
                            seen_leaves.add(leaf_i)
                            routes.append((b, e, leaf_i, t, float(w)))
        with self._transaction():
            self._check_observation_schema(payload)
            try:
                with self._transaction():
                    self.db.executemany("INSERT INTO obs VALUES(?,?,?,?,?)", payload)
                    self.db.executemany("INSERT INTO route VALUES(?,?,?,?,?)", routes)
                    self._check_skipped(skipped)
            except sqlite3.IntegrityError:
                self._record_retry(payload, routes, skipped)

    def _check_skipped(self, skipped):
        for batch, times in skipped.items():
            for (t,) in self.db.execute("SELECT t FROM obs WHERE batch=? AND t>=? AND t<=?",
                                        (batch, min(times), max(times))):
                if t in times:
                    raise TapeConflictError(f"Replay omitted archived data at batch={batch}, t={t}")

    def _record_retry(self, payload, routes, skipped):
        by_position = {}
        for batch, tree, leaf, t, mass in routes:
            by_position.setdefault((batch, t), []).append((tree, leaf, mass))
        with self._transaction():
            for batch, t, key, value, gate in payload:
                inserted = self.db.execute(
                    "INSERT INTO obs VALUES(?,?,?,?,?) ON CONFLICT(batch,t) DO NOTHING",
                    (batch, t, key, value, gate),
                ).rowcount
                expected_routes = sorted(by_position.get((batch, t), ()))
                if inserted:
                    self.db.executemany("INSERT INTO route VALUES(?,?,?,?,?)",
                                        ((batch, e, leaf, t, w) for e, leaf, w in expected_routes))
                    continue
                existing = self.db.execute("SELECT key,value,gate FROM obs WHERE batch=? AND t=?",
                                           (batch, t)).fetchone()
                existing_routes = self.db.execute(
                    "SELECT tree,leaf,mass FROM route WHERE batch=? AND t=? ORDER BY tree,leaf",
                    (batch, t),
                ).fetchall()
                if existing != (key, value, gate) or existing_routes != expected_routes:
                    raise TapeConflictError(f"Archive already contains different data at batch={batch}, t={t}")
            self._check_skipped(skipped)

    @classmethod
    def _encode(cls, array):
        array = np.asarray(array)
        width = array.dtype.itemsize
        if width not in cls._FLOAT_WIDTHS:
            raise ValueError("Archive arrays must have a 16-, 32-, or 64-bit element width")
        if array.ndim > cls._MAX_NDIM:
            raise ValueError(f"Archive array ndim exceeds {cls._MAX_NDIM}")
        if any(dimension > np.iinfo("<u4").max for dimension in array.shape):
            raise ValueError("Archive array dimension exceeds the uint32 format")
        if any(dimension > cls._MAX_ARRAY_BYTES // width for dimension in array.shape):
            raise ValueError("Archive array dimension exceeds the resource limit")
        if array.nbytes > cls._MAX_ARRAY_BYTES:
            raise ValueError(f"Archive array exceeds {cls._MAX_ARRAY_BYTES} bytes")
        shape = np.asarray(array.shape, dtype="<u4")
        encoded = array.astype(f"<f{width}", copy=False).tobytes()
        return bytes((width, len(shape))) + shape.tobytes() + encoded

    @classmethod
    def _decode(cls, blob):
        """Decode one array, rejecting malformed lengths, dtypes and huge shapes.

        The limits bound metadata-driven allocation per array, not the total SQL
        result size. This checks container integrity, not authenticity: SQLite
        blobs and pickle checkpoints still require a trusted storage boundary.
        """
        view = memoryview(blob).cast("B")
        size = len(view)
        if size < 2:
            raise ValueError("Truncated archive blob header")
        width, ndim = view[0], view[1]
        if width not in cls._FLOAT_WIDTHS:
            raise ValueError(f"Unsupported archive float width: {width}")
        if ndim > cls._MAX_NDIM:
            raise ValueError(f"Archive blob ndim exceeds {cls._MAX_NDIM}")
        payload_offset = 2 + 4 * ndim
        if size < payload_offset:
            raise ValueError("Truncated archive blob shape")
        shape = np.frombuffer(view, dtype="<u4", count=ndim, offset=payload_offset - 4 * ndim)
        dimensions = tuple(int(dimension) for dimension in shape)
        if any(dimension > cls._MAX_ARRAY_BYTES // width for dimension in dimensions):
            raise ValueError("Archive blob dimension exceeds the resource limit")
        elements = 1
        for dimension in dimensions:
            elements *= dimension
        payload_bytes = elements * width
        if payload_bytes > cls._MAX_ARRAY_BYTES:
            raise ValueError(f"Archive blob exceeds {cls._MAX_ARRAY_BYTES} bytes")
        expected_size = payload_offset + payload_bytes
        if size < expected_size:
            raise ValueError("Truncated archive blob payload")
        if size > expected_size:
            raise ValueError("Trailing bytes in archive blob")
        array = np.frombuffer(view, dtype=f"<f{width}", count=elements, offset=payload_offset)
        return array.reshape(dimensions)

    @staticmethod
    def _validate_recovery(limit, mode):
        if limit is not None and (type(limit) is not int or not 1 <= limit <= np.iinfo(np.int64).max):
            raise ValueError("Invalid recovery limit")
        if mode not in ("exact", "earliest", "latest"):
            raise ValueError("Recovery mode must be 'exact', 'earliest', or 'latest'")

    def _rows(self, sql, parameters, total, limit, mode):
        if mode == "exact" and limit is not None and total > limit:
            raise ValueError(
                f"Exact recovery found {total} records, exceeding limit={limit}; "
                "increase the limit or request earliest/latest explicitly"
            )
        if limit is None:
            return self.db.execute(sql, parameters).fetchall()
        if mode == "latest":
            return self.db.execute(sql + " DESC LIMIT ?", (*parameters, limit)).fetchall()[::-1]
        return self.db.execute(sql + " LIMIT ?", (*parameters, limit)).fetchall()

    def recover(self, tree, leaf, t_start, t_end, *, batch=0, limit=None, mode="earliest"):
        """Recover projected key/value/weight ordered by time.

        The interval is half-open. ``earliest`` preserves the historical LIMIT
        behavior, ``latest`` returns the newest records in ascending time order,
        and ``exact`` raises instead of truncating when ``limit`` is too small.
        ``Recovery.total``, ``found``, ``truncated`` and half-open ``coverage``
        describe the query. No limit still materializes all matching rows.
        """
        if t_end < t_start:
            raise ValueError("Invalid half-open interval")
        self._validate_recovery(limit, mode)
        parameters = (batch, tree, leaf, t_start, t_end)
        where = "r.batch=? AND r.tree=? AND r.leaf=? AND r.t>=? AND r.t<?"
        with self._transaction():
            total = self.db.execute(
                "SELECT COUNT(*) FROM route AS r JOIN obs AS o ON r.batch=o.batch AND r.t=o.t WHERE " + where,
                parameters,
            ).fetchone()[0]
            rows = self._rows("""
                SELECT r.t, o.key, o.value, o.gate*r.mass FROM route AS r
                JOIN obs AS o ON r.batch=o.batch AND r.t=o.t
                WHERE """ + where + " ORDER BY r.t", parameters, total, limit, mode)
        return self._recovery(rows, tree, total)

    def recover_time(self, t_start, t_end, *, batch=0, limit=None, mode="earliest"):
        """Fetch full projected keys and original gates with recovery modes."""
        if t_end < t_start:
            raise ValueError("Invalid half-open interval")
        self._validate_recovery(limit, mode)
        parameters = (batch, t_start, t_end)
        where = "batch=? AND t>=? AND t<?"
        with self._transaction():
            total = self.db.execute("SELECT COUNT(*) FROM obs WHERE " + where, parameters).fetchone()[0]
            rows = self._rows("SELECT t,key,value,gate FROM obs WHERE " + where + " ORDER BY t",
                              parameters, total, limit, mode)
        return self._recovery(rows, total=total)

    def iter_recover(self, tree, leaf, t_start, t_end, *, batch=0, chunk_size=256, limit=None):
        """Yield ascending pages from a single read snapshot; close if stopped early."""
        if t_end < t_start:
            raise ValueError("Invalid half-open interval")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self._validate_recovery(limit, "earliest")
        query = """
            SELECT r.t,o.key,o.value,o.gate*r.mass FROM route AS r
            JOIN obs AS o ON r.batch=o.batch AND r.t=o.t
            WHERE r.batch=? AND r.tree=? AND r.leaf=? AND r.t>=? AND r.t<?
            ORDER BY r.t LIMIT ?
        """
        with self._transaction():
            cursor = self.db.execute(query, (batch, tree, leaf, t_start, t_end, -1 if limit is None else limit))
            try:
                while rows := cursor.fetchmany(chunk_size):
                    yield self._recovery(rows, tree)
            finally:
                cursor.close()

    def _recovery(self, rows, tree=None, total=None):
        if not rows:
            return None
        time, keys, values, weights = zip(*rows, strict=False)
        key = np.stack([self._decode(k) for k in keys])
        value = np.stack([self._decode(v) for v in values])
        total = len(rows) if total is None else total
        coverage = (int(time[0]), int(time[-1]) + 1)
        key_t = torch.from_numpy(key if tree is None else key[:, tree])
        w_dtype = torch.float64 if key_t.dtype == torch.float64 else torch.float32
        return Recovery(torch.tensor(time), key_t,
                        torch.from_numpy(value), torch.tensor(weights, dtype=w_dtype),
                        truncated=len(rows) < total, total=total, coverage=coverage)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
