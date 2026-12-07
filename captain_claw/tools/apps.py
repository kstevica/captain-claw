"""`apps` tool — the apps an agent's owner made for the people it talks to,
kept from the chat.

An app (Flight Deck's agent apps) is a small web page a public page's visitor
or a shared agent's member opens beside the chat; what it saves goes to its
table on this agent, one row per record, each person reaching only their own.
This tool is the same door from the chat: "I ran 5 km today" becomes a record
in their workout log, as if they'd typed it into the app — and the app shows
it the next time they open it. The person's own records only, under the same
rules as the app (``app_records``), and only in the apps Flight Deck says are
live for them.

Shown on a visitor's or member's turn while an app is live for them (the
registry's ``requires_apps``); never on the owner's own turns — the owner
reads everyone's records in Flight Deck (and the datastore has the tables).
"""

from __future__ import annotations

import json
from typing import Any

from captain_claw import app_records
from captain_claw.tools.registry import Tool, ToolResult

NOT_A_SPEAKER = ("The apps tool keeps the records of the people you talk to, on their own turns. "
                 "Their records are in Flight Deck (and your datastore's app_ tables).")
NO_APPS = "No app is live for this person right now."
UNKNOWN_APP = "There's no live app called “{name}”. The live apps: {names}."
LIST_DEFAULT = 20
LIST_MAX = 100


def _value(v: Any) -> str:
    if v is None:
        return "—"
    text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= 200 else text[:199] + "…"


def _record(row: dict, app: dict) -> str:
    parts = [f"{f['name']}: {_value(row.get(f['name']))}" for f in app["fields"]]
    stamp = row.get(app_records.STAMP_COLUMN)
    tail = f" (saved {stamp})" if stamp else ""
    return f"- [{row.get('_id', '')}] " + "; ".join(parts) + tail


def _apps_text(apps: list[dict]) -> str:
    lines = []
    for app in apps:
        about = f" — {app['description']}" if app["description"] else ""
        lines.append(f"- {app['name']}{about}\n  fields: {app_records.fields_text(app)}")
    return "\n".join(lines)


class AppsTool(Tool):
    name = "apps"
    description = (
        "The apps your owner made for the people you talk to (listed in your instructions): small "
        "pages they open beside the chat, each keeping this person's records — a log, a tracker, a "
        "form. Keep them from the chat too: when they tell you something an app keeps (\"I ran 5 km "
        "today\", \"add milk to my list\"), add it as a record in the turn they say it — the app shows "
        "it the next time they open it — and say briefly what you saved. action=add with app (its "
        "name) and record (an object of its fields; leave out what they didn't say, and saved_at: "
        "it's set for you), or records for several at once; list to read their records (newest "
        "first); update with id and record (only the fields to change); delete with id when they ask; "
        "apps to see the apps and their fields. Only this person's own records: never anyone else's, "
        "and never a record they didn't ask for or plainly mean."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["add", "list", "update", "delete", "apps"],
                       "description": "What to do."},
            "app": {"type": "string", "description": "The app's name, as listed."},
            "record": {"type": "object",
                       "description": "add / update: the record's fields and their values."},
            "records": {"type": "array", "items": {"type": "object"},
                        "description": "add: several records at once (instead of record)."},
            "id": {"type": "integer", "description": "update / delete: the record's id, as list shows it."},
            "limit": {"type": "integer", "description": f"list: how many (default {LIST_DEFAULT})."},
        },
        "required": ["action"],
    }
    timeout_seconds = 30.0

    async def execute(self, **kwargs: Any) -> ToolResult:
        from captain_claw import speaker

        p = speaker.current()
        if not app_records.audience_of(p):
            return ToolResult(success=False, error=NOT_A_SPEAKER)
        apps = app_records.live_for(p)
        if not apps:
            return ToolResult(success=False, error=NO_APPS)
        action = str(kwargs.get("action") or "apps").strip().lower()
        if action == "apps":
            return ToolResult(success=True, content=_apps_text(apps))
        app = app_records.find(p, kwargs.get("app"))
        if app is None:
            if len(apps) == 1 and not str(kwargs.get("app") or "").strip():
                app = apps[0]
            else:
                names = ", ".join(a["name"] for a in apps)
                return ToolResult(success=False, error=UNKNOWN_APP.format(
                    name=str(kwargs.get("app") or "")[:60], names=names))
        try:
            return await self._run(action, app, kwargs)
        except app_records.RecordError as exc:
            return ToolResult(success=False, error=exc.message)

    async def _run(self, action: str, app: dict, kwargs: dict) -> ToolResult:
        table = app["table"]
        if action == "add":
            many = kwargs.get("records")
            rows = many if isinstance(many, list) and many else [kwargs.get("record")]
            saved = await app_records.add_records(table, rows)
            lines = "\n".join(_record(r, app) for r in saved)
            what = "record" if len(saved) == 1 else f"{len(saved)} records"
            return ToolResult(success=True, content=f"Saved the {what} in {app['name']}:\n{lines}")
        if action == "list":
            try:
                limit = int(kwargs.get("limit") or LIST_DEFAULT)
            except (TypeError, ValueError):
                limit = LIST_DEFAULT
            out = await app_records.list_records(table, limit=max(1, min(limit, LIST_MAX)))
            rows = out["rows"]
            if not rows:
                return ToolResult(success=True, content=f"No records in {app['name']} yet.")
            head = f"{app['name']}: {out['total']} record{'s' if out['total'] != 1 else ''}"
            if out["total"] > len(rows):
                head += f", the newest {len(rows)}"
            return ToolResult(success=True, content=head + "\n" + "\n".join(_record(r, app) for r in rows))
        if action == "update":
            row = await app_records.update_record(table, kwargs.get("id"), kwargs.get("record"))
            return ToolResult(success=True, content=f"Changed in {app['name']}:\n{_record(row, app)}")
        if action == "delete":
            await app_records.delete_record(table, kwargs.get("id"))
            return ToolResult(success=True, content=f"Deleted record {kwargs.get('id')} from {app['name']}.")
        return ToolResult(success=False, error="Unknown action: use add, list, update, delete or apps.")
