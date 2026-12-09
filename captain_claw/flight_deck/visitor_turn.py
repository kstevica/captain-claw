"""A visitor's turn on a public agent, run by Flight Deck itself.

Doors that aren't the visitor's page (a Telegram bot, public_telegram.py)
send the visitor's message through the same member relay the page's socket
uses (agent_sharing_routes.serve_member_socket): the code's limits, the
owner's visitor pot and the deck breaker (usage_quota), the visitor line
(public_line), the page's state and the code's re-checks, the visitor's own
private conversation on the agent, and the agent woken first when it sleeps.
Only the "browser" is Flight Deck's (visitor_browsers._DeckSocket).

Modelled on public_agent_mcp._drive. That one speaks as another AI agent
(``via_agent``); a person's door leaves ``via_agent`` empty, so the agent and
the visitor's notifications treat the message as the visitor's own.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_activity as activity
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_line, usage_quota
from captain_claw.flight_deck import shared_workspace as sw
from captain_claw.logging import get_logger

log = get_logger(__name__)

TURN_MAX_S = 1800.0           # a turn with no end by then is given up
QUIET_AFTER_ANSWER_S = 90.0   # an answer and then silence: the turn is over
WELCOME_TIMEOUT_S = 90.0      # the agent may be waking up first
NEW_CHAT_TIMEOUT_S = 60.0
BUSY_RETRIES = 12             # the chat busy with the visitor's own other message
ERROR_MAX = 300


@dataclass
class TurnResult:
    """What came back: the answer's text, the files it made (paths below
    ``saved/``), why it failed (``error`` shown to the visitor, ``error_code``
    the relay's: ``quota_exceeded``, ``busy``, ``line_full``…) and the
    visitor's allowance as the relay last told it."""

    reply: str = ""
    files: list[str] = field(default_factory=list)
    error: str = ""
    error_code: str = ""
    quota: dict | None = None


def _busy_pause(tries: int) -> float:
    return float(min(3 + tries * 2, 15))


def _place_text(place: object) -> str:
    try:
        n = max(1, int(place))  # type: ignore[call-overload]
    except (TypeError, ValueError):
        n = 1
    return "Next in line" if n == 1 else f"Waiting in line ({n} ahead)"


async def _tell(on_progress: Callable[[str], Any] | None, text: str) -> None:
    if on_progress is None:
        return
    try:
        out = on_progress(text)
        if inspect.isawaitable(out):
            await out
    except Exception:  # noqa: BLE001 — progress is a courtesy
        pass


async def run_visitor_turn(db, guest: dict, row: dict, rec: sharing.AgentRecord, code: dict,
                           lane: str, content: str, *, via_agent: str = "", new: bool = False,
                           on_progress: Callable[[str], Any] | None = None) -> TurnResult:
    """``content`` on the visitor's conversation ``lane`` of public agent
    ``row``/``rec``, as the visitor of ``code`` (``guest`` its users row):
    its reply and files once the turn ends. ``new``: a fresh conversation
    first (``content`` "" starts one and sends nothing more). Never raises."""
    from captain_claw.flight_deck import agent_sharing_routes as member_routes
    from captain_claw.flight_deck import visitor_memory
    from captain_claw.flight_deck.glasses_bridge import _ANSWER_LABELS
    from captain_claw.flight_deck.public_agent_routes import guest_profile
    from captain_claw.flight_deck.visitor_browsers import _DeckSocket, _Turns

    result = TurnResult()
    if lane not in sharing.MEMBER_LANES:
        result.error, result.error_code = "Unknown conversation.", "invalid"
        return result
    content = str(content or "")
    title = pa.page_view(row, rec)["title"]
    sock = _DeckSocket()
    conn = member_routes._MemberConn(sock)
    turns = conn.outstanding = _Turns()
    conn.public = True
    conn.line_pinned = True           # the visitor's chat, never a page's place in line
    conn.via_agent = via_agent
    conn.jwt_exp = int(time.time() + TURN_MAX_S + 120)
    conn.speaker_name = pa.guest_display_name(guest)
    conn.profile = guest_profile(conn.speaker_name)
    sub, cid, ref, slug = str(guest["id"]), str(code["id"]), str(row["agent_ref"]), str(row["slug"])

    async def recheck() -> tuple[int, str] | None:
        try:
            await pa.recheck_guest(db, slug, ref, cid, sub)
        except pa.GuestRefused as exc:
            return 4403, exc.reason
        return None

    conn.reauth = lambda _value: None
    conn.recheck = recheck
    serve: asyncio.Task | None = None
    loop = asyncio.get_running_loop()
    parts: list[str] = []
    live = ""
    made: list[str] = []
    problem = ""
    problem_code = ""
    last_answer = 0.0
    sent = content.strip()

    async def next_frame(until: float) -> dict:
        wait = until - loop.time()
        if wait <= 0:
            raise TimeoutError
        frame = await asyncio.wait_for(sock.frames.get(), timeout=wait)
        if frame is None or frame.get("type") == "fd_close":
            raise RuntimeError((frame or {}).get("reason") or "The agent's connection closed.")
        return frame

    def keep_file(path: object) -> None:
        rel = activity.saved_rel(str(path or ""))
        if rel and sw.valid_file_id(rel) and rel not in made:
            made.append(rel)

    try:
        conn.notes = await visitor_memory.prompt_block(db, sub)
        serve = asyncio.create_task(member_routes.serve_member_socket(conn, db, guest, ref, lane))
        try:
            until = loop.time() + WELCOME_TIMEOUT_S
            while (await next_frame(until)).get("type") != "welcome":
                pass
        except TimeoutError:
            raise RuntimeError(f"{title} didn't answer. Try again in a moment.") from None
        if new:
            await _tell(on_progress, "Starting a new conversation")
            sock.push({"type": "chat", "content": "/new"})
            until = loop.time() + NEW_CHAT_TIMEOUT_S
            while True:
                msg = await next_frame(until)
                if msg.get("type") == "status" and msg.get("turn_end") in turns.started:
                    break
            if not sent:
                return result
        sock.push({"type": "chat", "content": content})
        await _tell(on_progress, f"Sent to {title}")
        mine = False   # our message reached the agent: what follows is its answer
        busy = 0
        deadline = loop.time() + TURN_MAX_S
        while True:
            if (parts or live) and last_answer and loop.time() - last_answer > QUIET_AFTER_ANSWER_S:
                break  # answered, then nothing: the end went missing
            try:
                msg = await next_frame(min(deadline, loop.time() + 10))
            except TimeoutError:
                if loop.time() >= deadline:
                    raise RuntimeError("No answer in 30 minutes.") from None
                continue
            mt = str(msg.get("type") or "")
            if msg.get("replay") or mt in ("replay_batch", "replay_done", "session_info", "welcome"):
                continue
            if mt == "fd_quota":
                if isinstance(msg.get("quota"), dict):
                    result.quota = msg["quota"]
                continue
            if mt == "error":
                if msg.get("code") == "busy" and busy < BUSY_RETRIES:
                    problem, problem_code = "busy", "busy"
                else:
                    problem = pa.one_line(msg.get("message") or "The agent couldn't take it.", ERROR_MAX)
                    problem_code = str(msg.get("code") or "error")
                    if isinstance(msg.get("quota"), dict):
                        result.quota = usage_quota.guest_view(msg["quota"])
                continue
            if mt == public_line.FRAME:
                state = msg.get("state")
                if state == "waiting":
                    await _tell(on_progress, _place_text(msg.get("place")))
                elif state == "started":
                    await _tell(on_progress, f"Sent to {title}")
                elif state == "left":
                    problem = "It left the line before its turn came. Ask again."
                    problem_code = "left"
                continue
            if mt == "status":
                end = msg.get("turn_end")
                if end:
                    if end not in turns.started and not problem:
                        continue  # a turn of the visitor's own page
                    if problem == "busy":
                        busy += 1
                        problem, problem_code, mine, parts, live, made = "", "", False, [], "", []
                        await _tell(on_progress, "Waiting for the chat to finish another message")
                        await asyncio.sleep(_busy_pause(busy))
                        sock.push({"type": "chat", "content": content})
                        continue
                    break
                continue
            if mt == "chat_message":
                role = msg.get("role")
                if role == "user":
                    said = msg.get("content")
                    if (said == content or str(said or "").strip() == sent
                            or (via_agent and msg.get("via_agent"))):
                        mine = True
                        await _tell(on_progress, f"{title} is working on it")
                    continue
                if not mine:
                    continue
                if role == "assistant":
                    text = str(msg.get("content") or "").strip()
                    if text:
                        parts.append(text)
                        live = ""
                        last_answer = loop.time()
                elif role in ("file", "image", "html_file"):
                    keep_file(msg.get("content"))
                continue
            if not mine:
                continue
            if mt == "response_stream" and str(msg.get("label") or "conversation") in _ANSWER_LABELS:
                live += str(msg.get("text") or "")
                last_answer = loop.time()
            elif mt == "monitor":
                for path in activity.made_paths(str(msg.get("tool_name") or ""), str(msg.get("output") or "")):
                    keep_file(path)
            elif mt == "narration" and msg.get("text"):
                await _tell(on_progress, pa.one_line(msg.get("text"), 200))
        result.reply = "\n\n".join(parts) if parts else live.strip()
        result.files = made
        if problem and not result.reply:
            result.error, result.error_code = problem, problem_code
    except Exception as exc:  # noqa: BLE001 — told to the caller, never raised
        result.error = pa.one_line(str(exc) or type(exc).__name__, ERROR_MAX)
        result.error_code = result.error_code or "failed"
        result.reply = "\n\n".join(parts) if parts else live.strip()
        result.files = made
    finally:
        sock.hang_up()
        if serve is not None:
            try:
                await asyncio.wait_for(asyncio.shield(serve), timeout=10)
            except Exception:  # noqa: BLE001
                serve.cancel()
    return result
