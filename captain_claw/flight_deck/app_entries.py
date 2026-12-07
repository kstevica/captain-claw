"""Entries: an app's records for its owner, searched, sorted and filtered.

Entries read the app's table straight from the agent's datastore file,
read-only, the way the Data library reads a table (``data_library``): the
same search (every word somewhere in the record), the same column filters
and the same value pickers, so the owner finds records the way they find
rows there. The agent isn't woken for it.

"Saved by" works like a column (``WHO``): the search, its sort and its
filter match the name Entries shows for each person (a visitor by their
code's name, a member by theirs, "You"), which the caller turns into who
saved each row (``_created_by``, '' for the owner) and passes in as *who*.

An agent whose datastore isn't on this machine, or that doesn't have the
table yet, isn't read here (None): Entries then ask the agent itself, newest
first, without search or filters.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import data_library as dl

WHO = "_who"
SEARCH_TERMS = 6
_TEXTY = ("text", "date", "datetime", "json")
_WHO_OPS = {"contains", "not_contains", "eq", "ne", "starts", "ends", "in", "not_in", "empty", "not_empty"}


def store_path(rec: sharing.AgentRecord) -> Path | None:
    """The agent's datastore file, when it is on this machine (a process agent's)."""
    return dl.datastore_path(rec.slug) if rec.runtime == "process" else None


def _open(path: Path, table: str) -> tuple[sqlite3.Connection, str, list[dict], str] | None:
    """``(conn, internal name, columns, who-saved expression)``; None without the table."""
    c = dl._connect(path)
    internal = dl.TABLE_PREFIX + table
    try:
        physical = [r[1] for r in c.execute(f"PRAGMA table_info({dl._q(internal)})")]
    except sqlite3.Error:
        c.close()
        raise
    if not physical:
        c.close()
        return None
    c.create_function("fnum", 1, dl._to_number, deterministic=True)
    # A table from before rows were stamped: every row is the owner's.
    by = "COALESCE(\"_created_by\", '')" if "_created_by" in physical else "''"
    return c, internal, dl._columns(c, table), by


def creators(path: Path, table: str) -> list[dict] | None:
    """Who saved rows in *table*: ``{user_id, name, rows}`` each ('' the owner)."""
    opened = _open(path, table)
    if opened is None:
        return None
    c, internal, _cols, by = opened
    with closing(c):
        name = "MAX(COALESCE(\"_created_by_name\", ''))" if by != "''" else "''"
        return [{"user_id": str(r[0]), "name": str(r[1] or ""), "rows": int(r[2])}
                for r in c.execute(f"SELECT {by}, {name}, COUNT(*) FROM {dl._q(internal)} GROUP BY 1")]


def _name_matches(name: str, f: dict) -> bool:
    op = f.get("op")
    if op not in _WHO_OPS:
        raise ValueError("Saved by can't be filtered that way")
    n = " ".join(name.split()).casefold()
    a = " ".join(str(f.get("value") or "").split()).casefold()
    if op == "contains":
        return a in n
    if op == "not_contains":
        return a not in n
    if op == "eq":
        return n == a
    if op == "ne":
        return n != a
    if op == "starts":
        return n.startswith(a)
    if op == "ends":
        return n.endswith(a)
    if op in ("in", "not_in"):
        picked = f.get("values")
        if not isinstance(picked, list) or not picked or len(picked) > dl._MAX_PICKED:
            raise ValueError(f"pick between 1 and {dl._MAX_PICKED} values")
        chosen = {" ".join(str(v).split()).casefold() for v in picked if v is not None}
        return (n in chosen) == (op == "in")
    return op == "not_empty"   # everyone has a name


def _saved_by(by: str, ids: list[str]) -> tuple[str, list[str]]:
    return (f"{by} IN ({', '.join('?' * len(ids))})", list(ids)) if ids else ("0", [])


def _where(q: str, filters: list[dict], names: list[str], internal: str, who: dict[str, str],
           by: str, skip: str | None = None) -> tuple[list[str], list[Any]]:
    """The search and the filters (all but *skip*'s, for its own picker) as SQL."""
    if len(filters) > dl._MAX_FILTERS:
        raise ValueError(f"at most {dl._MAX_FILTERS} filters")
    if any(not isinstance(f, dict) for f in filters):
        raise ValueError("a filter is an object")
    where: list[str] = []
    args: list[Any] = []
    for term in q.casefold().split()[:SEARCH_TERMS]:
        ors = [f"cf({dl._q(n)}) LIKE ? ESCAPE '\\'" for n in names]
        more: list[Any] = ["%" + dl._like(term) + "%"] * len(names)
        ids = [u for u, nm in who.items() if term in nm.casefold()]
        if ids:
            clause, ids_args = _saved_by(by, ids)
            ors.append(clause)
            more += ids_args
        where.append("(" + (" OR ".join(ors) or "0") + ")")
        args += more
    mine = [f for f in filters if f.get("col") != skip]
    fw, fa = dl._filter_where([f for f in mine if f.get("col") != WHO], names, internal)
    where += fw
    args += fa
    for f in mine:
        if f.get("col") == WHO:
            clause, ids_args = _saved_by(by, [u for u, nm in who.items() if _name_matches(nm, f)])
            where.append(clause)
            args += ids_args
    return where, args


def _order(sort: str, desc: bool, cols: list[dict], who: dict[str, str], by: str) -> tuple[str, list[Any]]:
    d = "DESC" if desc else "ASC"
    if sort == WHO:
        pairs = sorted(who.items())
        if not pairs:
            return '"_id" DESC', []
        case = f"CASE {by} " + " ".join("WHEN ? THEN ?" for _ in pairs) + " ELSE '' END"
        return f"{case} COLLATE NOCASE {d}, \"_id\" DESC", [x for u, nm in pairs for x in (u, nm.casefold())]
    col = next((c for c in cols if c["name"] == sort), None)
    if col is not None:
        coll = " COLLATE NOCASE" if col["type"] in _TEXTY else ""
        return f'({dl._q(sort)} IS NULL), {dl._q(sort)}{coll} {d}, "_id" DESC', []
    if sort == "_id":
        return f'"_id" {d}', []
    return '"_id" DESC', []   # newest first


def read(path: Path, table: str, who: dict[str, str], *, limit: int, offset: int, q: str = "",
         sort: str = "", desc: bool = False, filters: list[dict] | None = None) -> dict | None:
    """A page of the records the search and *filters* leave, in *sort*'s order
    (newest first without one): ``{columns, types, rows, total, all_total}``.
    Each row carries ``__by``, who saved it. *who*: each saver's name."""
    opened = _open(path, table)
    if opened is None:
        return None
    c, internal, cols, by = opened
    with closing(c):
        names = [x["name"] for x in cols]
        where, args = _where(q, list(filters or []), names, internal, who, by)
        w = f"WHERE {' AND '.join(where)}" if where else ""
        order, order_args = _order(sort, desc, cols, who, by)
        tq = dl._q(internal)
        total = c.execute(f"SELECT COUNT(*) FROM {tq} {w}", args).fetchone()[0]
        all_total = c.execute(f"SELECT COUNT(*) FROM {tq}").fetchone()[0] if where else total
        select = ", ".join(['"_id"', *(dl._q(n) for n in names), f"{by} AS __by"])
        rows = c.execute(f"SELECT {select} FROM {tq} {w} ORDER BY {order} LIMIT ? OFFSET ?",
                         (*args, *order_args, limit, offset)).fetchall()
        return {
            "columns": ["_id", *names],
            "types": {x["name"]: x["type"] for x in cols},
            "rows": [{k: dl._plain(v) for k, v in dict(r).items()} for r in rows],
            "total": int(total),
            "all_total": int(all_total),
        }


def values(path: Path, table: str, who: dict[str, str], *, col: str, kind: str, q: str = "",
           filters: list[dict] | None = None, search: str = "", limit: int = 200) -> dict | None:
    """What *col* holds among the records the search and the other columns'
    filters leave, for its filter to pick from (``data_library``'s shape);
    for "Saved by", the names, each with how many records."""
    opened = _open(path, table)
    if opened is None:
        return None
    c, internal, cols, by = opened
    with closing(c):
        names = [x["name"] for x in cols]
        if col != WHO and col not in names:
            raise ValueError(f"no column {col!r}")
        where, args = _where(q, list(filters or []), names, internal, who, by, skip=col)
        if col != WHO:
            return dl._column_values(c, internal, col, kind, where, args, search, limit)
        w = f"WHERE {' AND '.join(where)}" if where else ""
        counts: dict[str, list] = {}
        for uid, n in c.execute(f"SELECT {by}, COUNT(*) FROM {dl._q(internal)} {w} GROUP BY 1", args):
            name = who.get(str(uid)) or "Someone"
            slot = counts.setdefault(name.casefold(), [name, 0])
            slot[1] += int(n)
        total = sum(n for _, n in counts.values())
        look = search.strip().casefold()
        shown = sorted((v for k, v in counts.items() if look in k), key=lambda v: (-v[1], v[0].casefold()))
        return {"values": [{"value": nm, "count": n} for nm, n in shown[:limit]],
                "distinct": len(shown), "empty": 0, "total": total, "min": None, "max": None}
