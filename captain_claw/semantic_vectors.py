"""Semantic memory's vectors, held in memory as one matrix per provider.

Vector search used to read every chunk's vector out of SQLite as JSON and
score it in Python, on every query. That is fine for a few thousand chunks;
an agent given 500 long documents has ~170k, and each search then took
seconds and over a gigabyte. Here the vectors are parsed once into a
float32 matrix and scored with one matrix product.

The matrix follows the database row by row: every write of a vector stamps
a new ``updated_at`` (microseconds), so a row whose ``(chunk_id,
updated_at)`` is unchanged keeps its parsed vector, and only new or
rewritten rows are parsed again — whichever code path, or connection, wrote
them. Reading those pairs is cheap: an index covers them
(``ensure_index``), so the vectors' long JSON isn't touched.

A copy beside the database (``<db>.vectors.npz``) spares a restarted agent
the parse. It is only ever a cache, checked row by row like the matrix.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

# Rows parsed by fetching them by id, in batches of this many; past
# FULL_SCAN_SHARE of the matrix (a first build), one pass over the table.
_ID_BATCH = 500
_FULL_SCAN_SHARE = 0.25
_FETCH_ROWS = 2000
# A copy on disk is rewritten once at least this many rows were parsed since
# the last one (and this share of the matrix): small changes are cheap to
# parse again at the next start.
SAVE_MIN_ROWS = 2000
_SAVE_MIN_SHARE = 0.1


def ensure_index(conn: sqlite3.Connection) -> None:
    """The indexes a search reads instead of the tables: each vector's
    stamp (``fingerprint``), without its long JSON; and each chunk's
    source, path and reference (the filters a search picks its chunks by),
    without its text."""
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_embeddings_stamp "
        "ON memory_embeddings(provider_key, dims, chunk_id, updated_at)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_chunks_filter "
        "ON memory_chunks(source, path, reference, chunk_id)"
    )


def db_state(conn: sqlite3.Connection) -> tuple[int, int]:
    """What changes whenever the database does: this connection's writes
    (``total_changes``) and other connections' commits (``data_version``)."""
    return conn.total_changes, int(conn.execute("PRAGMA data_version").fetchone()[0])


@dataclass
class Vectors:
    """The vectors of one provider and size: row *i* of ``mat`` is chunk
    ``ids[i]``, as written at ``stamps[i]``. ``state``: the ``db_state`` it
    was last checked against on the index's own connection (None: check it
    before trusting it)."""

    key: tuple[str, int]
    ids: list[str] = field(default_factory=list)
    stamps: list[str] = field(default_factory=list)
    mat: Any = None
    state: tuple[int, int] | None = None
    parsed: int = 0          # rows parsed since the copy on disk was written
    _pos: dict[str, int] | None = None

    @property
    def size(self) -> int:
        return len(self.ids)

    @property
    def pos(self) -> dict[str, int]:
        if self._pos is None:
            self._pos = {cid: i for i, cid in enumerate(self.ids)}
        return self._pos

    def nbytes(self) -> int:
        return int(getattr(self.mat, "nbytes", 0))


def _empty(key: tuple[str, int]) -> Vectors:
    import numpy as np
    return Vectors(key=key, mat=np.empty((0, key[1]), dtype=np.float32))


def _parse(raw: Any, dims: int) -> Any:
    """A stored vector as float32, or None when it isn't one of *dims*
    finite numbers (such a row was never scored)."""
    import numpy as np
    try:
        vec = np.asarray(json.loads(str(raw)), dtype=np.float32)
    except Exception:
        return None
    if vec.shape != (dims,) or not np.isfinite(vec).all():
        return None
    return vec


def fingerprint(conn: sqlite3.Connection, key: tuple[str, int]) -> list[tuple[str, str]]:
    return [(str(r[0]), str(r[1])) for r in conn.execute(
        "SELECT chunk_id, updated_at FROM memory_embeddings WHERE provider_key = ? AND dims = ?", key)]


def _fetch(conn: sqlite3.Connection, key: tuple[str, int], need: set[str], total: int) -> dict[str, tuple[str, Any]]:
    """The rows in *need*, parsed: chunk id → (its stamp, its vector)."""
    out: dict[str, tuple[str, Any]] = {}
    dims = key[1]

    def take(rows: Any) -> None:
        for cid, stamp, raw in rows:
            cid = str(cid)
            if cid in need:
                vec = _parse(raw, dims)
                if vec is not None:
                    out[cid] = (str(stamp), vec)

    if len(need) > max(_ID_BATCH, total * _FULL_SCAN_SHARE):
        cur = conn.execute(
            "SELECT chunk_id, updated_at, embedding FROM memory_embeddings WHERE provider_key = ? AND dims = ?", key)
        while rows := cur.fetchmany(_FETCH_ROWS):
            take(rows)
        return out
    ids = list(need)
    for at in range(0, len(ids), _ID_BATCH):
        batch = ids[at:at + _ID_BATCH]
        take(conn.execute(
            f"SELECT chunk_id, updated_at, embedding FROM memory_embeddings "
            f"WHERE provider_key = ? AND dims = ? AND chunk_id IN ({','.join('?' * len(batch))})",
            (*key, *batch)))
    return out


def refresh(conn: sqlite3.Connection, key: tuple[str, int], base: Vectors | None) -> Vectors:
    """The vectors of *key* as the database holds them now: *base*'s rows
    where their stamps still match, the rest parsed. Reads only."""
    import numpy as np
    rows = fingerprint(conn, key)
    if base is None or base.key != key:
        base = _empty(key)
    if base.size == len(rows) and base.ids == [r[0] for r in rows] and base.stamps == [r[1] for r in rows]:
        return base
    known = base.pos
    need = {cid for cid, stamp in rows if (at := known.get(cid)) is None or base.stamps[at] != stamp}
    fetched = _fetch(conn, key, need, len(rows)) if need else {}
    ids: list[str] = []
    stamps: list[str] = []
    src: list[int] = []                              # base row, or -1: parsed
    for cid, stamp in rows:
        at = known.get(cid)
        if at is not None and base.stamps[at] == stamp:
            ids.append(cid)
            stamps.append(stamp)
            src.append(at)
        elif cid in fetched:
            ids.append(cid)
            stamps.append(fetched[cid][0])
            src.append(-1)
    mat: Any = np.empty((len(ids), key[1]), dtype=np.float32)
    if ids:
        from_base = np.fromiter(src, dtype=np.int64, count=len(src))
        old = from_base >= 0
        if old.any():
            mat[old] = base.mat[from_base[old]]
        for i in np.flatnonzero(~old):
            mat[i] = fetched[ids[i]][1]
    return Vectors(key=key, ids=ids, stamps=stamps, mat=mat, parsed=base.parsed + len(fetched))


def scores(vectors: Vectors, query: list[float], rows: Any) -> Any:
    """Cosine of *query* with the given rows (unit vectors: a dot product),
    clipped to [-1, 1] as the scalar version did."""
    import numpy as np
    q = np.asarray(query, dtype=np.float32)
    out = vectors.mat[rows] @ q if len(rows) < vectors.size // 2 else (vectors.mat @ q)[rows]
    return np.clip(out, -1.0, 1.0)


# ── The copy on disk ──────────────────────────────────────────────────


def copy_path(db_path: Path) -> Path:
    return db_path.with_name(db_path.name + ".vectors.npz")


def load(path: Path, key: tuple[str, int]) -> Vectors | None:
    """The copy of *key*'s vectors on disk, or None (missing, another
    provider, unreadable): never trusted beyond what ``refresh`` checks."""
    import numpy as np
    try:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            if str(data["provider"]) != key[0] or int(data["dims"]) != key[1]:
                return None
            mat = np.ascontiguousarray(data["mat"], dtype=np.float32)
            ids = [b.decode("ascii") for b in data["ids"].tolist()]
            stamps = [b.decode("ascii") for b in data["stamps"].tolist()]
        if mat.shape != (len(ids), key[1]) or len(stamps) != len(ids):
            return None
        return Vectors(key=key, ids=ids, stamps=stamps, mat=mat)
    except Exception:
        log.debug("Semantic memory: the vectors' copy couldn't be read", path=str(path), exc_info=True)
        return None


def worth_saving(vectors: Vectors) -> bool:
    return vectors.parsed >= max(SAVE_MIN_ROWS, int(vectors.size * _SAVE_MIN_SHARE))


def save(path: Path, vectors: Vectors) -> bool:
    """Write the copy (whole, then moved into place). Never raises."""
    import numpy as np
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, provider=np.array(vectors.key[0]), dims=np.array(vectors.key[1]), mat=vectors.mat,
                     ids=np.array([i.encode("ascii") for i in vectors.ids], dtype=bytes),
                     stamps=np.array([s.encode("ascii") for s in vectors.stamps], dtype=bytes))
        os.replace(tmp, path)
        vectors.parsed = 0
        return True
    except Exception:
        log.debug("Semantic memory: the vectors' copy couldn't be written", path=str(path), exc_info=True)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False
