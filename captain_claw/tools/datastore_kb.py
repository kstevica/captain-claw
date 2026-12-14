"""The datastore tool's read of the knowledge bases attached to the agent.

A knowledge base keeps its spreadsheets' tables on Flight Deck
(flight_deck/kb_tables). The agent names one ``kb:<table>`` and the deck
answers, read-only: list_tables, describe, query and sql. A bare name the
agent has no table of falls through to a base that has it, so a document
that says "query `price_list_plans`" still works once the spreadsheet lives
in a base (P4 moves an agent's tables into one).

The bases come from the knowledge tool (tools/knowledge.py), which asks
the deck once a turn and holds the answer: no call is made for an agent
with no tables in its bases.
"""

from __future__ import annotations

import re
from typing import Any

from captain_claw.tools.registry import ToolResult

PREFIX = "kb:"
READ_ACTIONS = ("list_tables", "describe", "query", "sql")
_ROUTE = "/fd/kb/agent/tables"
_KB_IN_SQL = re.compile(r"""(?:^|[^\w])["`\[]?kb:[A-Za-z_]""", re.IGNORECASE)
_SQL_STRING = re.compile(r"('(?:[^']|'')*')")
_MISSING = re.compile(r"""(?:Table not found|no such table): (?:\w+\.)?["`]?(\w+)""", re.IGNORECASE)

READ_ONLY = ("{table} is a knowledge base's table, read-only: list_tables, describe, query and sql. "
             "To change its rows, make a table of your own (create_table) and insert what you need.")


def knowledge_tool(kwargs: dict[str, Any]) -> Any | None:
    """The agent's knowledge tool, when this call may read knowledge bases."""
    tools = getattr(kwargs.get("_agent"), "tools", None)
    try:
        tool = tools.get("knowledge") if tools is not None and tools.has_tool("knowledge") else None
    except Exception:  # noqa: BLE001 — no registry to ask: no knowledge bases
        return None
    allowed = getattr(tool, "_bases_allowed", None)
    return tool if tool is not None and callable(allowed) and allowed() else None


def is_kb(name: Any) -> bool:
    return str(name or "").strip().strip('"`[').lower().startswith(PREFIX)


def asks(action: str, kwargs: dict[str, Any]) -> bool:
    """Whether the call names a knowledge base's table: ``kb``, ``kb:<table>``, or kb: in its SQL."""
    if str(kwargs.get("kb") or "").strip() or is_kb(kwargs.get("table")):
        return True
    code = "".join(_SQL_STRING.split(str(kwargs.get("sql_query") or ""))[::2])    # not in a '...' string
    return action in ("sql", "export") and bool(_KB_IN_SQL.search(code))


async def _tables(tool: Any) -> dict[str, str]:
    """Each table in the attached bases (lower-cased) → its base's name; none asked of the deck."""
    out: dict[str, str] = {}
    for b in await tool.bases():
        for t in b.get("tables") or []:
            out.setdefault(str(t).lower(), str(b.get("name") or ""))
    return out


def _bare(name: Any) -> str:
    name = str(name or "").strip().strip('"`[]').strip()
    return name[len(PREFIX):] if name.lower().startswith(PREFIX) else name


def _failed(status: int, body: dict) -> ToolResult:
    detail = body.get("detail")
    if status and isinstance(detail, str) and detail:
        return ToolResult(success=False, error=detail)
    if status:
        return ToolResult(success=False, error=f"The knowledge base's table couldn't be read ({status}): "
                                               "check the call's arguments.")
    return ToolResult(success=False, error="Flight Deck couldn't be reached for the knowledge base's table — "
                                           "try again in a moment.")


def _source(t: dict) -> str:
    sheet = f", sheet “{t['sheet']}”" if t.get("sheet") else ""
    return f"“{t.get('kb')}”" + (f", from {t['doc']}{sheet}" if t.get("doc") else "")


def _line(t: dict) -> str:
    cols = ", ".join(f"{c['name']} ({c['type']})" for c in t.get("columns") or [])
    return f"- **{t['ref']}** ({int(t.get('rows') or 0)} rows): {cols} — {_source(t)}"


async def run(action: str, kwargs: dict[str, Any], tool: Any | None = None) -> ToolResult:
    """The call, on the knowledge bases' tables."""
    from captain_claw.tools.datastore import _format_table

    tool = tool or knowledge_tool(kwargs)
    if tool is None:
        return ToolResult(success=False, error="No knowledge base can be read here: kb: tables are a "
                                               "Flight Deck agent's, and not a public page's.")
    if action not in READ_ACTIONS:
        return ToolResult(success=False, error=READ_ONLY.format(table=kwargs.get("table") or "That"))
    payload: dict[str, Any] = {"action": action, "kb": str(kwargs.get("kb") or "").strip()[:200]}
    if action == "sql":
        payload["sql"] = str(kwargs.get("sql_query") or "")
        if not payload["sql"].strip():
            return ToolResult(success=False, error="'sql_query' is required.")
    elif action != "list_tables":
        payload["table"] = str(kwargs.get("table") or "")
    if action == "query":
        from captain_claw.tools.datastore import _parse_columns, _parse_json_str

        where = kwargs.get("where")
        payload["where"] = _parse_json_str(where, "where") if isinstance(where, str) and where else where or None
        payload["columns"] = _parse_columns(kwargs.get("columns"))
        order = kwargs.get("order_by")
        payload["order_by"] = ([str(o).strip() for o in order if str(o).strip()] if isinstance(order, list)
                               else [o.strip() for o in str(order).split(",") if o.strip()] if order else None)
        for key in ("limit", "offset"):
            try:
                n = max(0, int(kwargs[key])) if kwargs.get(key) not in (None, "") else 0
                if n:                                   # 0: no limit, no offset
                    payload[key] = n
            except (TypeError, ValueError):
                return ToolResult(success=False, error=f"'{key}' must be a whole number.")
    status, body = await tool._deck("POST", _ROUTE, payload)
    if status != 200:
        return _failed(status, body)
    if action == "list_tables":
        tables = [t for t in body.get("tables") or [] if isinstance(t, dict)]
        if not tables:
            return ToolResult(success=True, content="The knowledge bases attached to you hold no tables.")
        return ToolResult(success=True, content="Knowledge bases' tables (read-only):\n"
                                                + "\n".join(_line(t) for t in tables))
    if action == "describe":
        t = body.get("table") or {}
        lines = [f"Table: **{t.get('ref')}** ({int(t.get('rows') or 0)} rows) — in the knowledge base "
                 f"{_source(t)}. Read-only: query it, or SELECT it as {t.get('ref')} with action=sql.",
                 "\nColumns:", "  - _id (integer, the row id)"]
        lines += [f"  - {c['name']} ({c['type']})" for c in t.get("columns") or []]
        if t.get("cut"):
            lines.append("\n(Only the spreadsheet's first rows were kept as this table.)")
        return ToolResult(success=True, content="\n".join(lines))
    head = f"(From the knowledge base “{body.get('kb')}” — read-only.)"
    return ToolResult(success=True, content=head + "\n" + _format_table(body.get("columns") or [],
                                                                         body.get("rows") or [], body.get("total")))


async def listing(kwargs: dict[str, Any]) -> str:
    """The knowledge bases' tables, for the agent's own list_tables: "" when none."""
    tool = knowledge_tool(kwargs)
    if tool is None or not await _tables(tool):
        return ""
    got = await run("list_tables", {}, tool)
    return got.content if got.success and "hold no tables" not in got.content else ""


async def fall_through(action: str, kwargs: dict[str, Any], error: str | None) -> ToolResult | None:
    """A read of a table the agent hasn't, that a knowledge base has: the
    base's answer, saying where it came from. None when no base has it (or
    it fails there too): the agent's own error stands."""
    m = _MISSING.search(error or "")
    if action not in ("describe", "query", "sql") or not m:
        return None
    tool = knowledge_tool(kwargs)
    held = await _tables(tool) if tool is not None else {}
    name = m.group(1).lower()
    if name not in held:
        return None
    call = dict(kwargs) if action == "sql" else {**kwargs, "table": PREFIX + _bare(kwargs.get("table") or name)}
    got = await run(action, call, tool)
    if not got.success:
        return None
    got.content = (f"(You have no table {name} — it is in the knowledge base “{held[name]}”, read-only: "
                   f"name it {PREFIX}{name}.)\n{got.content}")
    return got
