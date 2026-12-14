"""A knowledge base's spreadsheet tables, read by the agents it is attached to.

Each base keeps its spreadsheets' tables in ``<base>/tables.db``, in the
datastore's format (knowledge_bases.write_tables). An agent's datastore tool
names them ``kb:<table>`` and asks the deck (``POST /fd/kb/agent/tables``):
the deck answers from the base's file and never writes to it.

- ``list_tables``, ``describe`` and ``query`` go through the datastore's own
  reader (DatastoreManager), so a ``where`` means what it means for the
  agent's own tables.
- ``sql`` runs on a read-only connection to one base's file: SELECT only,
  over that base's tables only (an authorizer refuses anything else),
  stopped after ``SQL_DEADLINE_S``, at most the datastore's row cap.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import sqlite3
import time
import urllib.parse
from pathlib import Path
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

PREFIX = "kb:"
SQL_DEADLINE_S = 5.0          # an agent's SQL on a base's tables, then stopped
_VALUE_MAX = 1_000_000        # one value a SELECT may make, at most (bytes)
_ROWS_FALLBACK = 500          # the row cap when the deck's config can't say

# kb:<table>, bare or quoted ("kb:x", `kb:x`, [kb:x]) — the name agents use.
_KB_NAME = re.compile(r"""(["`\[]?)\bkb:([A-Za-z_][\w]*)(["`\]]?)""", re.IGNORECASE)
_SQL_STRING = re.compile(r"('(?:[^']|'')*')")
_DENIED_FUNCTIONS = frozenset({"load_extension", "fts3_tokenizer", "readfile", "writefile", "edit"})


class TableError(Exception):
    """What the agent is told when a table can't be read: a status and a text."""

    def __init__(self, status: int, text: str) -> None:
        super().__init__(text)
        self.status = status
        self.text = text


def bare(name: str) -> str:
    """*name* without its ``kb:`` and quotes."""
    name = str(name or "").strip().strip('"`[]').strip()
    return name[len(PREFIX):] if name.lower().startswith(PREFIX) else name


def ref(name: str) -> str:
    return f"{PREFIX}{name}"


def _db(kb_dir: Path) -> Path:
    return kb_dir / "tables.db"


def _connect_ro(path: Path) -> sqlite3.Connection:
    uri = "file:" + urllib.parse.quote(str(path)) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only=ON")
    return conn


def names(kb_dir: Path) -> list[str]:
    """The tables a base holds, by the names agents use (without ``kb:``)."""
    path = _db(kb_dir)
    if not path.is_file():
        return []
    try:
        conn = _connect_ro(path)
        try:
            return [str(r[0]) for r in conn.execute("SELECT name FROM _ds_tables ORDER BY name")]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        log.debug("knowledge base: tables unreadable", kb=kb_dir.name, error=str(exc))
        return []


def _summaries(record: dict) -> dict[str, dict]:
    """Where each table came from (its spreadsheet and sheet), from the base's record."""
    return {str(t.get("name")): t for t in record.get("tables") or [] if isinstance(t, dict) and t.get("name")}


def resolve(bases: list[dict], table: str, kb: str, folder_of) -> tuple[dict, str]:
    """The base and table an agent means by *table* (``kb:x`` or ``x``) and,
    when it names one, *kb* (a base's name or id)."""
    name = bare(table)
    if not name:
        raise TableError(400, "Name a table ('table'), as kb:<table>.")
    pool = bases
    if kb.strip():
        want = kb.strip().casefold()
        pool = [b for b in bases if b["id"] == kb.strip() or str(b["name"]).casefold() == want]
        if not pool:
            raise TableError(404, f"No knowledge base named {kb.strip()!r} is attached to you.")
    holding = [b for b in pool if name.lower() in {n.lower() for n in names(folder_of(b["id"]))}]
    if not holding:
        held = sorted({ref(n) for b in pool for n in names(folder_of(b["id"]))})
        where = f"“{pool[0]['name']}”" if kb.strip() else "your knowledge bases"
        raise TableError(404, f"No table {ref(name)} in {where}."
                         + (f" Its tables: {', '.join(held[:30])}." if held else " They hold no tables."))
    if len(holding) > 1:
        raise TableError(409, f"{ref(name)} is in more than one knowledge base ("
                         + ", ".join(f"“{b['name']}”" for b in holding)
                         + "): name the one you mean as 'kb'.")
    base = holding[0]
    exact = next(n for n in names(folder_of(base["id"])) if n.lower() == name.lower())
    return base, exact


def _shape(base: dict, info: Any, summary: dict | None) -> dict:
    s = summary or {}
    return {"ref": ref(info.name), "name": info.name, "kb": base["name"], "rows": int(info.row_count or 0),
            "columns": [{"name": c.name, "type": c.col_type} for c in info.columns],
            "doc": str(s.get("doc") or ""), "sheet": str(s.get("sheet") or ""), "cut": bool(s.get("cut"))}


async def listing(bases: list[dict], folder_of, read_record) -> list[dict]:
    """Every table of the agent's bases: its name, base, rows, columns, and where it came from."""
    from captain_claw.datastore import DatastoreManager

    out: list[dict] = []
    for b in bases:
        kb_dir = folder_of(b["id"])
        if not names(kb_dir):
            continue
        sums = _summaries(await asyncio.to_thread(read_record, kb_dir))
        dm = DatastoreManager(_db(kb_dir))
        try:
            for info in await dm.list_tables():
                out.append(_shape(b, info, sums.get(info.name)))
        finally:
            await dm.close()
    return out


async def describe(base: dict, name: str, folder_of, read_record) -> dict:
    from captain_claw.datastore import DatastoreManager

    kb_dir = folder_of(base["id"])
    dm = DatastoreManager(_db(kb_dir))
    try:
        info = await dm.describe_table(name)
    finally:
        await dm.close()
    return _shape(base, info, _summaries(await asyncio.to_thread(read_record, kb_dir)).get(name))


async def query(base: dict, name: str, folder_of, *, columns: list[str] | None, where: dict | None,
                order_by: list[str] | None, limit: int | None, offset: int) -> dict:
    """Rows of one table, as the datastore's query gives them for the agent's own."""
    from captain_claw.datastore import DatastoreManager

    dm = DatastoreManager(_db(folder_of(base["id"])))
    try:
        got = await dm.query(name, columns, where, order_by, limit, offset)
    except ValueError as exc:
        raise TableError(400, str(exc)) from exc
    finally:
        await dm.close()
    return {"columns": got["columns"], "rows": [list(r) for r in got["rows"]], "total": got.get("total")}


# ── SQL ──────────────────────────────────────────────────────────────

def sql_names(sql: str) -> list[str]:
    """The ``kb:`` tables an SQL names (outside its '...' strings)."""
    code = "".join(_SQL_STRING.split(sql)[::2])
    return list(dict.fromkeys(m.group(2) for m in _KB_NAME.finditer(code)))


def pick_base(bases: list[dict], sql: str, kb: str, folder_of) -> dict:
    """The one base an SQL reads: the one it names as *kb*, else the one
    holding every table it names (``kb:x``, or bare)."""
    if kb.strip():
        want = kb.strip().casefold()
        base = next((b for b in bases if b["id"] == kb.strip() or str(b["name"]).casefold() == want), None)
        if base is None:
            raise TableError(404, f"No knowledge base named {kb.strip()!r} is attached to you.")
        return base
    held = {b["id"]: {n.lower() for n in names(folder_of(b["id"]))} for b in bases}
    named = {n.lower() for n in sql_names(sql)}
    if not named:
        words = {w.lower() for w in re.findall(r"[A-Za-z_]\w*", "".join(_SQL_STRING.split(sql)[::2]))}
        named = {n for tables in held.values() for n in tables if n in words}
    if not named:
        raise TableError(404, "That SQL names no table of your knowledge bases — name one as kb:<table>.")
    fits = [b for b in bases if named <= held[b["id"]]]
    if len(fits) == 1:
        return fits[0]
    if len(fits) > 1:
        raise TableError(409, "Those tables are in more than one knowledge base ("
                         + ", ".join(f"“{b['name']}”" for b in fits) + "): name the one you mean as 'kb'.")
    where = {n: [b["name"] for b in bases if n in held[b["id"]]] for n in sorted(named)}
    missing = [ref(n) for n, kbs in where.items() if not kbs]
    if missing:
        raise TableError(404, f"No table {', '.join(missing)} in your knowledge bases.")
    raise TableError(400, "One SQL reads one knowledge base's tables, and these are in different ones ("
                     + "; ".join(f"{ref(n)}: “{kbs[0]}”" for n, kbs in where.items())
                     + "): query them apart.")


def _strip_prefix(sql: str) -> str:
    """*sql* with ``kb:x`` (bare or quoted) as ``x``, outside its '...' strings."""
    parts = _SQL_STRING.split(sql)
    parts[::2] = [_KB_NAME.sub(lambda m: m.group(2), code) for code in parts[::2]]
    return "".join(parts)


def _views(conn: sqlite3.Connection, tables: list[str]) -> set[str]:
    """A temp view per table, under the name agents use, over its row id and
    its columns: the SQL reads them as written (a column named like its
    table stays a column). Their names, for the authorizer."""
    from captain_claw.datastore import DatastoreManager

    cols: dict[str, list[str]] = {}
    for t, c in conn.execute("SELECT table_name, col_name FROM _ds_columns ORDER BY table_name, position"):
        cols.setdefault(str(t), []).append(str(c))
    made: set[str] = set()
    for t in tables:
        quoted = ", ".join('"' + c.replace('"', '""') + '"' for c in ["_id", *cols.get(t, [])])
        internal = DatastoreManager._internal_name(t)
        try:
            conn.execute(f'CREATE TEMP VIEW "{t}" AS SELECT {quoted} FROM main."{internal}"')
        except sqlite3.Error as exc:  # a table the base lists but can't read: the SQL goes on without it
            log.debug("knowledge base: a table has no view", table=t, error=str(exc))
            continue
        made.add(t.lower())
    return made


def _authorizer(views: set[str]):
    """Only SELECTs over the views and the tables under them, and plain functions."""

    def check(action: int, a1: str | None, a2: str | None, db: str | None, _trigger: str | None) -> int:
        if action in (sqlite3.SQLITE_SELECT, getattr(sqlite3, "SQLITE_RECURSIVE", 33)):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            # No database: a CTE's own rows (every real table is in one).
            if not a1 or not db or (db == "temp" and a1.lower() in views) or (db == "main" and a1.startswith("ds_")):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if (a2 or "").lower() in _DENIED_FUNCTIONS else sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return check


def _max_rows() -> int:
    try:
        from captain_claw.config import get_config

        return int(get_config().datastore.max_query_rows) or _ROWS_FALLBACK
    except Exception:  # noqa: BLE001 — the deck's config not loaded: a sane cap
        return _ROWS_FALLBACK


def _select(path: Path, sql: str, tables: list[str], max_rows: int) -> dict:
    conn = sqlite3.connect("file:" + urllib.parse.quote(str(path)) + "?mode=ro", uri=True)
    try:
        views = _views(conn, tables)
        conn.execute("PRAGMA query_only=ON")
        with contextlib.suppress(Exception):
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _VALUE_MAX)
        deadline = time.monotonic() + SQL_DEADLINE_S
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        conn.set_authorizer(_authorizer(views))
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description or []]
        rows = [list(r) for r in cur.fetchmany(max_rows)]
    finally:
        conn.close()
    return {"columns": cols, "rows": rows, "total": len(rows)}


async def select(base: dict, sql: str, folder_of) -> dict:
    """An agent's SELECT over one base's tables, read-only and bounded."""
    text = str(sql or "").strip().rstrip(";").strip()
    if not re.match(r"^(SELECT|WITH)\b", text, re.IGNORECASE):
        raise TableError(400, "A knowledge base's tables are read-only: only SELECT.")
    kb_dir = folder_of(base["id"])
    tables = names(kb_dir)
    if not tables:
        raise TableError(404, f"“{base['name']}” holds no tables.")
    processed = _strip_prefix(text)
    max_rows = _max_rows()
    if not re.search(r"\bLIMIT\b", "".join(_SQL_STRING.split(processed)[::2]), re.IGNORECASE):
        processed += f" LIMIT {max_rows}"
    try:
        return await asyncio.to_thread(_select, _db(kb_dir), processed, tables, max_rows)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        msg = str(exc)
        if "interrupted" in msg:
            raise TableError(400, f"That SQL ran over {SQL_DEADLINE_S:.0f} s and was stopped: narrow it "
                             "(a WHERE, fewer joins).") from exc
        if "not authorized" in msg or "prohibited" in msg:
            raise TableError(400, "That SQL reads something other than the knowledge base's tables: "
                             "a SELECT over them only.") from exc
        msg = re.sub(r'"?ds_(\w+)"?', lambda m: ref(m.group(1)), msg)
        if "no such table" in msg:
            msg += f". “{base['name']}” has: {', '.join(ref(t) for t in tables[:30])}."
        raise TableError(400, msg) from exc
