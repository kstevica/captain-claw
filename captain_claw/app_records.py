"""An app's records on the agent (Flight Deck's agent apps, plan §5.16).

An app is a small web page the agent's owner made for the people who use the
agent: its public page's visitors, or the members it is shared with. What
the app saves goes to the app's table here: one of the owner's tables,
opened for members' rows (``DatastoreManager.set_open_rows``). A person
reaches only their OWN rows there — the datastore's member view hides
everyone else's, and its row writer keeps their changes to their own rows.

Two ways in, one set of rules (this module):

* **the app itself** — Flight Deck answers the app's ``captain.save`` /
  ``list`` / ``update`` / ``remove`` by calling the agent's
  ``/api/speaker/datastore/app/...`` routes as the person (speaker_http);
* **the chat** — the ``apps`` tool, on the person's own turn: "I ran 5 km
  today" lands in their workout log as if they'd typed it into the app.

Which apps are live, and for whom, is Flight Deck's to say: it sends the
list (``fd_speaker_apps``) when a conversation connects and again whenever
the owner changes an app. Kept here per audience — a public page's visitors,
or the members of a shared agent (an agent is shared one way or the other,
never both) — for the tool, its gate in the registry and the prompt.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

ROWS_MAX = 50              # rows one save may add
LIST_MAX = 500
VALUE_MAX = 20_000         # characters in one text value (a JSON value: once encoded)
STAMP_COLUMN = "saved_at"  # when each record was saved: set here, never by the app or the chat

NO_TABLE_MESSAGE = "This app has no place to keep records on the agent yet"
BAD_RECORD_MESSAGE = "A record is an object of field names and plain values"
UNKNOWN_FIELD_MESSAGE = "Unknown field: {field}"
NO_RECORD_MESSAGE = "No such record"

APPS_MAX = 20
FIELDS_MAX = 40
NAME_MAX = 60
DESCRIPTION_MAX = 300
FIELD_TYPES = frozenset({"text", "integer", "real", "boolean", "date", "datetime", "json"})
PUBLIC = "public"
MEMBER = "member"

_TABLE_RE = re.compile(r"^[a-z0-9_]{1,128}$")
_FIELD_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


class RecordError(Exception):
    """A refusal, with the HTTP status the app's routes answer it with."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


# ── the records ───────────────────────────────────────────────────────


async def app_table(name: str) -> tuple[Any, Any]:
    """``(manager, table info)`` for an app's table — an owner's table opened
    for members' rows — or RecordError."""
    from captain_claw.datastore import get_datastore_manager

    if not _TABLE_RE.fullmatch(name or ""):
        raise RecordError("Invalid table name")
    dm = get_datastore_manager()
    try:
        info = await dm.describe_table(name)
    except ValueError:
        raise RecordError(NO_TABLE_MESSAGE, 404) from None
    if info.created_by or not info.open_rows:
        raise RecordError(NO_TABLE_MESSAGE, 404)
    return dm, info


def clean_values(raw: Any, columns: set[str]) -> dict:
    """One record's values as the table stores them (``saved_at`` left out:
    it is set here), or RecordError."""
    if not isinstance(raw, dict):
        raise RecordError(BAD_RECORD_MESSAGE)
    out: dict = {}
    for key, val in raw.items():
        if key == STAMP_COLUMN:
            continue
        if not isinstance(key, str) or key not in columns:
            raise RecordError(UNKNOWN_FIELD_MESSAGE.format(field=str(key)[:60]))
        if isinstance(val, (dict, list)):
            val = json.dumps(val, ensure_ascii=False)
        elif val is not None and not isinstance(val, (str, int, float, bool)):
            raise RecordError(BAD_RECORD_MESSAGE)
        if isinstance(val, str) and len(val) > VALUE_MAX:
            raise RecordError(f"“{key}” is too long ({VALUE_MAX:,} characters at most)")
        out[key] = val
    if not out:
        raise RecordError(BAD_RECORD_MESSAGE)
    return out


def record_id(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, str) and raw.strip().isdigit():
        raw = int(raw.strip())
    return raw if isinstance(raw, int) and raw >= 1 else None


def _refusal(exc: Exception) -> RecordError:
    from captain_claw.datastore import ProtectedError

    if isinstance(exc, RecordError):
        return exc
    return RecordError(str(exc)[:300], 403 if isinstance(exc, ProtectedError) else 400)


def _as_dicts(result: dict) -> list[dict]:
    cols = result["columns"]
    return [{cols[j]: v for j, v in enumerate(row) if j < len(cols)} for row in result["rows"]]


async def _by_id(dm: Any, name: str, ids: list[int]) -> list[dict]:
    if not ids:
        return []
    return _as_dicts(await dm.query(name, None, {"_id": ids, "_mine": True}, ["_id"], len(ids), 0))


async def list_records(name: str, *, limit: int = 100, offset: int = 0, newest: bool = True) -> dict:
    """The person's own records in an app's table, newest first (or oldest)."""
    dm, info = await app_table(name)
    limit = max(1, min(int(limit), LIST_MAX))
    try:
        result = await dm.query(name, None, {"_mine": True},
                                [("-" if newest else "") + "_id"], limit, max(0, int(offset)))
    except Exception as exc:  # noqa: BLE001
        raise _refusal(exc) from None
    return {"columns": [{"name": c.name, "type": c.col_type} for c in info.columns],
            "rows": _as_dicts(result), "total": result["total"],
            "offset": result["offset"], "limit": result["limit"]}


async def add_records(name: str, raw_rows: Any) -> list[dict]:
    """Add the person's records (1 to ROWS_MAX), each stamped ``saved_at``;
    returns them as stored."""
    dm, info = await app_table(name)
    if not isinstance(raw_rows, list) or not 1 <= len(raw_rows) <= ROWS_MAX:
        raise RecordError(f"Send 1 to {ROWS_MAX} records")
    columns = {c.name for c in info.columns}
    stamp = datetime.now(UTC).isoformat(timespec="seconds") if STAMP_COLUMN in columns else None
    rows = []
    for item in raw_rows:
        values = clean_values(item, columns)
        if stamp:
            values[STAMP_COLUMN] = stamp
        rows.append(values)
    ids: list[int] = []
    try:
        await dm.insert_rows(name, rows, ids=ids)
        return await _by_id(dm, name, ids)
    except Exception as exc:  # noqa: BLE001
        raise _refusal(exc) from None


async def update_record(name: str, rid: Any, raw_values: Any) -> dict:
    """Change one of the person's own records; returns it as stored."""
    dm, info = await app_table(name)
    rid = record_id(rid)
    if rid is None:
        raise RecordError(NO_RECORD_MESSAGE, 404)
    values = clean_values(raw_values, {c.name for c in info.columns})
    try:
        changed = await dm.update_rows(name, values, {"_id": rid, "_mine": True})
        rows = await _by_id(dm, name, [rid]) if changed else []
    except Exception as exc:  # noqa: BLE001
        raise _refusal(exc) from None
    if not rows:
        raise RecordError(NO_RECORD_MESSAGE, 404)
    return rows[0]


async def delete_record(name: str, rid: Any) -> None:
    """Delete one of the person's own records."""
    dm, _info = await app_table(name)
    rid = record_id(rid)
    if rid is None:
        raise RecordError(NO_RECORD_MESSAGE, 404)
    try:
        gone = await dm.delete_rows(name, {"_id": rid, "_mine": True})
    except Exception as exc:  # noqa: BLE001
        raise _refusal(exc) from None
    if not gone:
        raise RecordError(NO_RECORD_MESSAGE, 404)


# ── which apps are live (Flight Deck's fd_speaker_apps) ───────────────

_LIVE: dict[str, tuple[dict, ...]] = {PUBLIC: (), MEMBER: ()}


def _line(value: Any, cap: int) -> str:
    return " ".join(str(value or "").split())[:cap]


def _clean_app(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    name = _line(raw.get("name"), NAME_MAX)
    table = str(raw.get("table") or "")
    if not name or not _TABLE_RE.fullmatch(table):
        return None
    fields = []
    for f in (raw.get("fields") if isinstance(raw.get("fields"), list) else [])[:FIELDS_MAX]:
        if (isinstance(f, dict) and isinstance(f.get("name"), str) and _FIELD_RE.fullmatch(f["name"])
                and f["name"] != STAMP_COLUMN and f.get("type") in FIELD_TYPES):
            fields.append({"name": f["name"], "type": f["type"]})
    if not fields:
        return None   # nothing to keep: no records to add from the chat
    return {"name": name, "description": _line(raw.get("description"), DESCRIPTION_MAX),
            "table": table, "fields": fields}


def set_live(audience: str, raw: Any) -> list[dict]:
    """Flight Deck's list of the apps live for *audience* (``public`` or
    ``member``), cleaned; replaces the one kept before."""
    if audience not in _LIVE:
        return []
    apps = []
    for item in (raw if isinstance(raw, list) else [])[:APPS_MAX]:
        app = _clean_app(item)
        # One entry per name (apps may share a table: each keeps its own fields).
        if app and all(a["name"].casefold() != app["name"].casefold() for a in apps):
            apps.append(app)
    _LIVE[audience] = tuple(apps)
    return list(apps)


def audience_of(p: Any) -> str:
    """``public`` for a public page's visitor, ``member`` for a verified
    member of a process agent, else "" (the owner, a Telegram group, a
    docker agent's member: no apps)."""
    from captain_claw import speaker

    if p is None or "apps" not in speaker.allowed_tools(p):
        return ""
    return PUBLIC if speaker.is_public_principal(p) else MEMBER


def live_for(p: Any) -> list[dict]:
    """The apps live for *p*'s turn (none for the owner)."""
    audience = audience_of(p)
    return list(_LIVE.get(audience, ())) if audience else []


def find(p: Any, name: Any) -> dict | None:
    """The live app *p* means by *name* (its name, any case, or its table)."""
    want = _line(name, 200).casefold()
    if not want:
        return None
    apps = live_for(p)
    for app in apps:
        if app["name"].casefold() == want or app["table"] == want:
            return app
    return None


def fields_text(app: dict) -> str:
    return ", ".join(f"{f['name']} ({f['type']})" for f in app["fields"])


def prompt_block(p: Any) -> str:
    """The apps live for *p*, for their turn's prompt (\"\" when none)."""
    apps = live_for(p)
    if not apps:
        return ""
    lines = ["Apps your owner made for the people you talk to (the apps tool keeps their records):"]
    for app in apps:
        about = f" — {app['description']}" if app["description"] else ""
        lines.append(f"- {app['name']}{about}. Fields: {fields_text(app)}.")
    return "\n".join(lines)
