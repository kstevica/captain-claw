"""`visitor_schedule` tool — a public page's visitor's scheduled tasks.

A visitor of a public agent (Flight Deck's public pages) asks for something
later or again: "every morning at 8, give me today's tide times". The agent
sets it up here; Flight Deck keeps it and, when it's due, says its message in
this chat as the visitor (starting with "⏰ Scheduled task:"), through
everything a typed message goes through — their code, their allowance for the
day. The reply lands in this chat: on their page if it's open, else the next
time they come. The visitor sees their tasks on the page and can pause, run or
delete them there too (``flight_deck/public_schedules.py``).

Only on a visitor's turn: Flight Deck reads the turn's grant to know whose
tasks they are; the registry hides the tool on any other turn and the speaker
rules refuse it.
"""

from __future__ import annotations

from typing import Any

import httpx

from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult

log = get_logger(__name__)

NO_FLIGHT_DECK = "Scheduled tasks for visitors need Flight Deck."
NOT_A_VISITOR = "Only on a visitor's turn on your public page: there are no visitor tasks here."
NO_GRANT = "This visitor's turn has no grant, so their tasks can't be reached."
_PATH = "/fd/visitor-schedules/agent"
_TIMEOUT = 20.0


def _fd_base() -> str:
    from captain_claw.fd_client import flight_deck_base

    return flight_deck_base()


async def _call(body: dict[str, Any]) -> tuple[int, Any]:
    """``(status, json)`` from Flight Deck, as the visitor whose turn it is."""
    from captain_claw import speaker
    from captain_claw.fd_client import flight_deck_headers

    headers = flight_deck_headers()
    try:
        headers.update(speaker.grant_headers())
        params = speaker.grant_params()
    except speaker.SpeakerGrantMissing:
        return 403, {"detail": NO_GRANT}
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(f"{_fd_base()}{_PATH}", headers=headers, params=params, json=body)
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, {"detail": resp.text[:500]}


def _detail(data: Any) -> str:
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, dict):
        detail = detail.get("message")
    return str(detail or "Flight Deck refused it.")


class VisitorScheduleTool(Tool):
    name = "visitor_schedule"
    description = (
        "Scheduled tasks for this visitor: something to do later or again, e.g. 'every weekday at 8, "
        "give me the day's tide times' or 'remind me tomorrow at 9 to call the marina'. When it's due, "
        "the task's message is said in THIS chat as the visitor's own (starting '⏰ Scheduled task:') and "
        "you answer it here; they read it on the page. It counts toward their messages for the day. "
        "action=create with name (a short title), message (what to do, written as the visitor's request, "
        "complete on its own — the visitor may not be there to explain) and schedule: 'daily HH:MM', "
        "'weekdays HH:MM', 'weekly mon,thu HH:MM', 'every <N>h' or 'every <N>d' (at most hourly), "
        "'in <N>m|h|d' or 'once YYYY-MM-DDTHH:MM' for one time. Times are the visitor's own (their page's "
        "time zone; pass timezone only if they name another, as an IANA name like Europe/Zagreb). "
        "list shows their tasks with their ids; pause, resume and delete take the id. Confirm what you set "
        "up — what, and when — in plain words. They can see, pause, run and delete their tasks on the page "
        "too. At most 5 tasks per visitor."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["create", "list", "pause", "resume", "delete"],
                       "description": "What to do."},
            "name": {"type": "string", "description": "create: a short title for the task."},
            "message": {"type": "string",
                        "description": "create: what the task asks you to do, complete on its own."},
            "schedule": {"type": "string",
                         "description": "create: when — 'daily 08:00', 'weekdays 07:30', "
                                        "'weekly mon,fri 18:00', 'every 6h', 'in 2h', "
                                        "'once 2026-12-24T09:00'."},
            "timezone": {"type": "string",
                         "description": "create: an IANA time zone, only when the visitor names one "
                                        "other than their own."},
            "id": {"type": "string", "description": "pause / resume / delete: the task's id from list."},
        },
        "required": ["action"],
    }
    timeout_seconds = 30.0

    async def execute(self, **kwargs: Any) -> ToolResult:
        from captain_claw import speaker

        if not _fd_base():
            return ToolResult(success=False, error=NO_FLIGHT_DECK)
        if not speaker.is_public_principal(speaker.current()):
            return ToolResult(success=False, error=NOT_A_VISITOR)
        action = str(kwargs.get("action") or "list").strip().lower()
        body = {"action": action, **{k: str(kwargs.get(k) or "") for k in
                                     ("name", "message", "schedule", "timezone", "id")}}
        try:
            status, data = await _call(body)
        except httpx.HTTPError as exc:
            return ToolResult(success=False, error=f"Flight Deck didn't answer ({type(exc).__name__}).")
        if status != 200 or not isinstance(data, dict):
            return ToolResult(success=False, error=_detail(data))
        if action == "list":
            tasks = data.get("tasks") or []
            if not data.get("allowed", True):
                head = "Scheduled tasks are turned off on this page (its owner's choice)."
            else:
                head = (f"This visitor's tasks ({len(tasks)} of {data.get('max', 5)}); their time zone: "
                        f"{data.get('tz') or 'not known — the deck’s own'}.")
            return ToolResult(success=True, content=head + ("\n" + "\n".join(tasks) if tasks else
                                                            "\nNone yet."))
        if action == "delete":
            return ToolResult(success=True, content=f"Deleted [{data.get('deleted', '')}].")
        task = str(data.get("task") or "")
        said = {"create": "Set up", "pause": "Paused", "resume": "Resumed"}.get(action, "Done")
        return ToolResult(success=True, content=f"{said}:\n{task}\nThe visitor sees it on the page.")
