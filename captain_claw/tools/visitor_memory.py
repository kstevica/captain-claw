"""`visitor_memory` tool — what a public page's visitor wants kept, across agents.

A visitor of a public agent (Flight Deck's public pages) is one guest on
every agent their code opens: the one they came in on and any more of the same
owner's that they added. Their notes are short facts every one of those agents
reads at the start of a conversation (Flight Deck puts them in the prompt and
keeps them fresh while the visitor's page is open) and that the visitor sees
and edits on the page. The agent adds one when the visitor tells it something
worth keeping, changes one that's out of date, or forgets one that's wrong.

Only on a visitor's turn: Flight Deck reads the turn's grant to know whose
notes they are (``flight_deck/visitor_memory.py``); the registry hides the tool
on any other turn and the speaker rules refuse it.
"""

from __future__ import annotations

from typing import Any

import httpx

from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult

log = get_logger(__name__)

NO_FLIGHT_DECK = "Visitor memory needs Flight Deck."
NOT_A_VISITOR = "Only on a visitor's turn on your public page: there is no visitor memory here."
NO_GRANT = "This visitor's turn has no grant, so their memory can't be reached."
_PATH = "/fd/visitor-memory/agent"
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


def _lines(notes: list[dict]) -> str:
    if not notes:
        return "This visitor keeps no notes yet."
    return "\n".join(f"- [{n.get('id', '')}] {n.get('text', '')} (from {n.get('from', '')})" for n in notes)


class VisitorMemoryTool(Tool):
    name = "visitor_memory"
    description = (
        "Keep what this visitor wants remembered across their conversations with you and with your "
        "owner's other public agents they talk to: a preference, their situation, what they're working "
        "on — so they don't have to say it again. Don't wait to be asked: save it in the turn they tell "
        "you something worth keeping for next time. Their notes are already in your instructions; they see "
        "every note on the page and can change or delete it. action=remember with text (one short fact, "
        "in plain words, at most 280 characters); update with the note's id and the new text; forget with "
        "its id when they say it's wrong or ask you to; list to read them again. Keep only what the visitor "
        "told you or plainly wants kept — never guesses about them, and never passwords, codes or card "
        "numbers. Say briefly in your reply what you remembered."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["remember", "update", "forget", "list"],
                       "description": "What to do."},
            "text": {"type": "string", "description": "remember / update: the note, one short sentence."},
            "id": {"type": "string", "description": "update / forget: the note's id, as the notes show it."},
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
        body = {"action": action, "text": str(kwargs.get("text") or ""), "id": str(kwargs.get("id") or "")}
        try:
            status, data = await _call(body)
        except httpx.HTTPError as exc:
            return ToolResult(success=False, error=f"Flight Deck didn't answer ({type(exc).__name__}).")
        if status != 200 or not isinstance(data, dict):
            return ToolResult(success=False, error=_detail(data))
        if action == "list":
            return ToolResult(success=True, content=_lines(data.get("notes") or []))
        note = data.get("note") if isinstance(data.get("note"), dict) else {}
        if action == "remember":
            said = "Already kept" if data.get("added") is False else "Remembered"
            return ToolResult(success=True, content=f"{said}: [{note.get('id', '')}] {note.get('text', '')}. "
                                                    "The visitor sees it on the page.")
        if action == "update":
            return ToolResult(success=True, content=f"Updated: [{note.get('id', '')}] {note.get('text', '')}.")
        return ToolResult(success=True, content="Forgotten.")
