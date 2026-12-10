"""Public agents over MCP: other AI agents as visitors (plan §5.13, P10).

``POST /a/<slug>/mcp`` is a Streamable HTTP MCP server with plain JSON
answers (no SSE stream: GET and DELETE answer 405). Whoever calls it is a
visitor of that page: a person's own assistant with their code, or software
with a code of its own. Two ways in:

* **OAuth 2.1** through the deck's authorization server
  (``mcp_oauth_routes``): the resource is this address, the scope
  ``public:<slug>``, and the sign-in asks for the visitor's code (or makes
  one, when the page makes codes for new visitors). The token's subject is the
  code's guest, which every other deck route refuses.
* **The code itself as a bearer key**, for scripts and command-line agents.
  A wrong one counts toward redeem's rate limit; past it, codes aren't even
  checked until the window passes.

Every call checks again that public agents are on, the page is public and
not paused, its owner turned **Other agents can connect** on
(``public_agents.agents``), and the code is active, unexpired and opens it.

Tools: ``about``, ``ask``, ``check``, ``read``, ``files``, ``inbox``. An
``ask`` runs one turn as the visitor on the member socket a page opens
(``agent_sharing_routes.serve_member_socket``), held by Flight Deck the way
``visitor_browsers`` holds one: the line, the code's, owner's and agent's
daily limits, grants and the visitor's memory all apply. The socket's speaker
assertion says an AI agent is sending (``via``), so the agent records the
message as its and tells the model so; the page and the console show it.
On top of the daily limits: one agent turn at a time per code, at least
``MIN_GAP_S`` between two, and the page's agent messages an hour per code.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_activity as activity
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_line, usage_quota
from captain_claw.flight_deck import shared_workspace as sw
from captain_claw.flight_deck.auth import create_public_token, decode_mcp_access_token, get_db
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["public-agents-mcp"])

PATH = "/a/{slug}/mcp"
SCOPE_PREFIX = "public:"
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "captain-claw-public-agent"
SERVER_VERSION = "1.0.0"

WAIT_S = 50.0                 # an ask or a check waits this long for the reply
MIN_GAP_S = 5.0               # between two agent turns of one code
HOUR_S = 3600.0
TURN_MAX_S = 1800.0           # a turn with no end by then is given up
QUIET_AFTER_ANSWER_S = 90.0   # an answer and then silence: the turn is over
WELCOME_TIMEOUT_S = 90.0      # the agent may be waking up first
NEW_CHAT_TIMEOUT_S = 60.0
BUSY_RETRIES = 12             # the chat busy with the person's own message
TURN_KEEP_S = 3600.0          # a finished turn's answer, kept for check
MAX_TURNS = 2000
MAX_FILES_IN = 5
FILE_IN_MAX_BYTES = 10 * 1024 * 1024
FILES_IN_TOTAL_BYTES = 25 * 1024 * 1024
BODY_MAX = FILES_IN_TOTAL_BYTES * 4 // 3 + 1024 * 1024   # base64 of them, and the rest
MESSAGE_MAX = sharing.MAX_CHAT_CONTENT - 4000              # room for the attachment lines
READ_DEFAULT = 20
READ_MAX = 100
INBOX_DAYS = 7
INBOX_MAX = 30
LINK_TTL_S = 15 * 60          # the guest token in a file link (auth.PUBLIC_TOKEN_TTL)
SESSION_KEEP_S = 24 * 3600.0
MAX_SESSIONS = 5000
DEFAULT_AGENT_NAME = activity.AGENT_NAME

OFF_MESSAGE = "Public agents are off on this Flight Deck"
SIGN_IN_MESSAGE = "Sign in with this page's access code"
AGENTS_OFF_MESSAGE = "This page doesn't take AI agents. Its owner can turn that on."
WRONG_CODES_MESSAGE = "Too many wrong codes from your network. Try again later."

# A page's doors for other agents: this MCP one, and A2A's (public_agent_a2a).
_SLUG_IN_RESOURCE = re.compile(r"/a/([a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?)/(?:mcp|a2a)$")


# ── Scope and resource (mcp_oauth_routes uses these) ──────────────────────


def scope_of(slug: str) -> str:
    """The OAuth scope of a sign-in for page *slug*'s MCP door."""
    return SCOPE_PREFIX + slug


def slug_of_scope(scope: object) -> str:
    text = str(scope or "")
    return text[len(SCOPE_PREFIX):] if text.startswith(SCOPE_PREFIX) else ""


def slug_of_resource(resource: object) -> str:
    """The page whose MCP or A2A door *resource* names ("" for any other resource)."""
    path = str(resource or "").split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if "://" in path:
        path = "/" + path.split("://", 1)[1].partition("/")[2]
    m = _SLUG_IN_RESOURCE.search(path)
    return m.group(1) if m else ""


def resource_path(slug: str) -> str:
    return PATH.format(slug=slug)


def _base(request: Request) -> str:
    from captain_claw.flight_deck.mcp_oauth_routes import _public_base

    return _public_base(request)


# ── Who is calling ────────────────────────────────────────────────────────


class Refused(Exception):  # noqa: N818 — reads as the condition
    """The call can't go on: an HTTP answer, not a JSON-RPC one."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class ToolError(Exception):
    """A tool that can't do what was asked: told to the caller in-band."""


@dataclass
class Caller:
    guest: dict
    row: dict                  # the public_agents row
    rec: sharing.AgentRecord
    code: dict
    agents: dict               # public_agents.load_agents
    client: str = ""           # the calling agent's name ("" when unknown)
    oauth_client: str = ""
    # Another of the visitor's agents asking for them (visitor_agents): the
    # turn may not ask on.
    peer: bool = False

    @property
    def slug(self) -> str:
        return str(self.row["slug"])

    @property
    def ref(self) -> str:
        return str(self.row["agent_ref"])

    @property
    def guest_id(self) -> str:
        return str(self.guest["id"])

    @property
    def code_id(self) -> str:
        return str(self.code["id"])

    @property
    def title(self) -> str:
        return pa.page_view(self.row, self.rec)["title"]

    def speaking(self) -> dict:
        """The guest as the agent sees them: the name they typed."""
        return {**self.guest, "display_name": pa.guest_display_name(self.guest)}


def _bearer(request: Request) -> str:
    auth = request.headers.get("Authorization") or ""
    return auth[7:].strip() if auth.lower().startswith("bearer ") else ""


def _wrong_code_limits(request: Request, slug: str) -> list[tuple[Any, str, tuple[int, float]]]:
    """Redeem's own limiters (a wrong code here counts as one typed on the page)."""
    from captain_claw.flight_deck import public_agent_routes as routes

    ar = routes._limiters()
    net = ar._client_network(ar._client_ip(request))
    by_net, hourly, by_page = routes._redeem_limiters()
    return [(by_net, net, routes.REDEEM_LIMIT), (hourly, net, routes.REDEEM_HOURLY_LIMIT),
            (by_page, slug, routes.REDEEM_PAGE_LIMIT)]


def _check_wrong_codes(request: Request, slug: str) -> None:
    """Past the limit, a code isn't even looked at: no guessing on."""
    for limiter, key, (count, window) in _wrong_code_limits(request, slug):
        limiter.maybe_sweep(window)
        if limiter.count(key, window) >= count:
            raise Refused(429, "rate_limited", WRONG_CODES_MESSAGE)


def _count_wrong_code(request: Request, slug: str) -> None:
    for limiter, key, (count, window) in _wrong_code_limits(request, slug):
        limiter.check(key, count, window)


async def _oauth_client_name(db, client_id: object) -> str:
    if not client_id:
        return ""
    try:
        client = await db.get_oauth_client(str(client_id))
    except Exception:  # noqa: BLE001 — the name is only a label
        return ""
    return one_line((client or {}).get("client_name"), sharing.SPEAKER_VIA_NAME_MAX)


async def caller_of(request: Request, slug: str) -> Caller:
    """The visitor behind this request's bearer, every part still valid;
    else Refused."""
    if not pa.public_active():
        raise Refused(404, "off", OFF_MESSAGE)
    token = _bearer(request)
    if not token:
        raise Refused(401, "signed_out", SIGN_IN_MESSAGE)
    db = get_db()
    oauth_client = ""
    try:
        claims = decode_mcp_access_token(token)
        if claims is not None:
            if slug_of_scope(claims.get("scope")) != slug:
                raise Refused(401, "signed_out", SIGN_IN_MESSAGE)
            row, rec = await pa.resolve_public(db, slug)
            sub = str(claims.get("sub") or "")
            guest = await db.get_user_by_id(sub) if sub else None
            code = await db.get_public_code(str(pa.guest_info(guest).get("code") or ""))
            guest, row, rec, code = await pa._check_code(db, code, row, rec, sub)
            oauth_client = await _oauth_client_name(db, claims.get("client_id"))
        elif pa.normalize_code(token):
            _check_wrong_codes(request, slug)
            try:
                guest, row, rec, code = await pa.redeem(db, slug, token)
            except pa.GuestRefused as exc:
                if exc.code == "bad_code":
                    _count_wrong_code(request, slug)
                raise
        else:
            raise Refused(401, "signed_out", SIGN_IN_MESSAGE)
    except pa.GuestRefused as exc:
        raise Refused(exc.status, exc.code, exc.reason) from None
    agents = pa.load_agents(row.get("agents"))
    if not agents["on"]:
        raise Refused(403, "agents_off", AGENTS_OFF_MESSAGE)
    return Caller(guest=guest, row=row, rec=rec, code=code, agents=agents, oauth_client=oauth_client)


def one_line(value: object, cap: int) -> str:
    return " ".join(str(value or "").split())[:cap]


# ── MCP sessions: only to remember the client's name ──────────────────────


@dataclass
class _Session:
    code_id: str
    client: str
    seen: float


_SESSIONS: dict[str, _Session] = {}


def _new_session(caller: Caller, client: str) -> str:
    now = time.monotonic()
    if len(_SESSIONS) >= MAX_SESSIONS:
        for sid in [k for k, s in _SESSIONS.items() if now - s.seen > SESSION_KEEP_S]:
            _SESSIONS.pop(sid, None)
        while len(_SESSIONS) >= MAX_SESSIONS:
            _SESSIONS.pop(next(iter(_SESSIONS)))
    sid = secrets.token_urlsafe(18)
    _SESSIONS[sid] = _Session(code_id=caller.code_id, client=client, seen=now)
    return sid


def _session_client(request: Request, caller: Caller) -> str:
    """The name the client gave at initialize (on this code's session)."""
    s = _SESSIONS.get(request.headers.get("Mcp-Session-Id") or "")
    if s is None or s.code_id != caller.code_id:
        return ""
    s.seen = time.monotonic()
    return s.client


# ── Admission: one turn at a time, a gap, a budget an hour ───────────────


_HOURLY: dict[str, deque[float]] = {}
_LAST: dict[str, float] = {}
_RUNNING: dict[str, str] = {}   # code id → its agent turn under way
_STARTING: set[str] = set()     # codes whose ask is sending its files first
_ADMIT_KEYS_MAX = 20_000


def _admit(caller: Caller) -> None:
    """May this code's agent start a turn now? Counts it when it may;
    ToolError otherwise. No await inside: one event loop, so it can't race."""
    cid = caller.code_id
    if cid in _STARTING:
        raise ToolError("Your previous ask is still sending its files. Wait for its reply.")
    running = _TURNS.get(_RUNNING.get(cid, ""))
    if running is not None and running.status == "working":
        raise ToolError(f"Your previous ask is still being answered (turn {running.id}). "
                        "Call check with that turn first.")
    now = time.monotonic()
    last = _LAST.get(cid)
    if last is not None and now - last < MIN_GAP_S:
        wait = math.ceil(MIN_GAP_S - (now - last))
        raise ToolError(f"Wait {wait} s before the next ask.")
    per_hour = int(caller.agents.get("per_hour") or 0)
    sent = _HOURLY.setdefault(cid, deque())
    while sent and now - sent[0] >= HOUR_S:
        sent.popleft()
    if per_hour and len(sent) >= per_hour:
        minutes = max(1, math.ceil((HOUR_S - (now - sent[0])) / 60))
        raise ToolError(f"This code's agents have sent the {per_hour} messages an hour this page "
                        f"allows. Try again in {minutes} min.")
    if len(_LAST) > _ADMIT_KEYS_MAX:
        for key in [k for k, t in _LAST.items() if now - t >= HOUR_S]:
            _LAST.pop(key, None)
            _HOURLY.pop(key, None)
    sent.append(now)
    _LAST[cid] = now


def _unadmit(cid: str) -> None:
    """An admitted ask that never went: it doesn't count."""
    sent = _HOURLY.get(cid)
    if sent:
        sent.pop()
    _LAST.pop(cid, None)


def _left_this_hour(caller: Caller) -> int | None:
    per_hour = int(caller.agents.get("per_hour") or 0)
    if not per_hour:
        return None
    now = time.monotonic()
    sent = [t for t in _HOURLY.get(caller.code_id, ()) if now - t < HOUR_S]
    return max(0, per_hour - len(sent))


# ── One turn, on a socket Flight Deck holds ───────────────────────────────


@dataclass
class _Turn:
    id: str
    code_id: str
    chat: str
    status: str = "working"           # working | done | error
    reply: str = ""
    files: list[str] = field(default_factory=list)   # below saved/
    error: str = ""
    doing: str = "Sent"
    quota: dict | None = None
    started: float = field(default_factory=time.monotonic)
    ended: float = 0.0
    done: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    def finish(self, status: str) -> None:
        self.status = status
        self.ended = time.monotonic()
        self.done.set()


_TURNS: dict[str, _Turn] = {}


def _prune_turns() -> None:
    now = time.monotonic()
    for tid in [t.id for t in _TURNS.values()
                if t.status != "working" and now - t.ended > TURN_KEEP_S]:
        _TURNS.pop(tid, None)
    while len(_TURNS) >= MAX_TURNS:
        oldest = min((t for t in _TURNS.values() if t.status != "working"),
                     key=lambda t: t.ended, default=None)
        if oldest is None:
            break
        _TURNS.pop(oldest.id, None)


def _busy_pause(tries: int) -> float:
    """Seconds to wait before sending again into a chat that was busy."""
    return float(min(3 + tries * 2, 15))


def _place_text(place: object) -> str:
    try:
        n = max(1, int(place))  # type: ignore[call-overload]
    except (TypeError, ValueError):
        n = 1
    return "Next in line" if n == 1 else f"Waiting in line ({n} ahead)"


async def _drive(turn: _Turn, caller: Caller, content: str, new: bool) -> None:
    """The message on the visitor's chat, its reply and files collected into
    *turn* until its turn ends. Never raises."""
    from captain_claw.flight_deck import agent_sharing_routes as member_routes
    from captain_claw.flight_deck import visitor_memory
    from captain_claw.flight_deck.glasses_bridge import _ANSWER_LABELS
    from captain_claw.flight_deck.public_agent_routes import guest_profile
    from captain_claw.flight_deck.visitor_browsers import _DeckSocket, _Turns

    db = get_db()
    sock = _DeckSocket()
    conn = member_routes._MemberConn(sock)
    turns = conn.outstanding = _Turns()
    conn.public = True
    conn.line_pinned = True           # the visitor's chat, never their page's place in line
    conn.via_agent = caller.client or DEFAULT_AGENT_NAME
    conn.via_peer = caller.peer
    conn.jwt_exp = int(time.time() + TURN_MAX_S + 120)
    conn.speaker_name = pa.guest_display_name(caller.guest)
    conn.profile = guest_profile(conn.speaker_name)
    sub, cid, ref, slug = caller.guest_id, caller.code_id, caller.ref, caller.slug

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
    last_answer = 0.0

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
        serve = asyncio.create_task(member_routes.serve_member_socket(conn, db, caller.guest, ref, turn.chat))
        try:
            until = loop.time() + WELCOME_TIMEOUT_S
            while (await next_frame(until)).get("type") != "welcome":
                pass
        except TimeoutError:
            raise RuntimeError(f"{caller.title} didn't answer. Try again in a moment.") from None
        if new:
            turn.doing = f"Starting chat {turn.chat} afresh"
            sock.push({"type": "chat", "content": "/new"})
            until = loop.time() + NEW_CHAT_TIMEOUT_S
            while True:
                msg = await next_frame(until)
                if msg.get("type") == "status" and msg.get("turn_end") in turns.started:
                    break
        sock.push({"type": "chat", "content": content})
        turn.doing = f"Sent to {caller.title}"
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
                turn.quota = msg.get("quota") if isinstance(msg.get("quota"), dict) else turn.quota
                continue
            if mt == "error":
                if msg.get("code") == "busy" and busy < BUSY_RETRIES:
                    problem = "busy"
                else:
                    problem = one_line(msg.get("message") or "The agent couldn't take it.", 300)
                    if isinstance(msg.get("quota"), dict):
                        turn.quota = usage_quota.guest_view(msg["quota"])
                continue
            if mt == public_line.FRAME:
                state = msg.get("state")
                if state == "waiting":
                    turn.doing = _place_text(msg.get("place"))
                elif state == "started":
                    turn.doing = f"Sent to {caller.title}"
                elif state == "left":
                    problem = "It left the line before its turn came. Ask again."
                continue
            if mt == "status":
                end = msg.get("turn_end")
                if end:
                    if end not in turns.started and not problem:
                        continue  # a turn of the person's own page
                    if problem == "busy":
                        busy += 1
                        problem, mine, parts, live, made = "", False, [], "", []
                        turn.doing = "The chat is answering another message. Waiting…"
                        await asyncio.sleep(_busy_pause(busy))
                        sock.push({"type": "chat", "content": content})
                        continue
                    break
                continue
            if mt == "chat_message":
                role = msg.get("role")
                if role == "user":
                    if msg.get("via_agent") or msg.get("content") == content:
                        mine = True
                        turn.doing = f"{caller.title} is working on it"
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
                turn.doing = one_line(msg.get("text"), 200)
        if problem and not parts:
            raise RuntimeError(problem)
        turn.reply = "\n\n".join(parts) if parts else live.strip()
        turn.files = made
        turn.finish("done")
    except Exception as exc:  # noqa: BLE001 — told to the caller, never raised
        turn.error = one_line(str(exc) or type(exc).__name__, 300)
        turn.reply = "\n\n".join(parts) if parts else live.strip()
        turn.files = made
        turn.finish("error")
    finally:
        if _RUNNING.get(cid) == turn.id:
            _RUNNING.pop(cid, None)
        sock.hang_up()
        if serve is not None:
            try:
                await asyncio.wait_for(asyncio.shield(serve), timeout=10)
            except Exception:  # noqa: BLE001
                serve.cancel()


def _start(caller: Caller, chat: str, content: str, new: bool, *, track: bool = True) -> _Turn:
    """The message on its way; ``track``: the code's one agent turn at a time
    (this door's and the A2A door's — not another of the visitor's agents
    asking for them, visitor_agents, which keeps its own)."""
    _prune_turns()
    turn = _Turn(id="t" + secrets.token_hex(10), code_id=caller.code_id, chat=chat)
    _TURNS[turn.id] = turn
    if track:
        _RUNNING[caller.code_id] = turn.id
    turn.task = asyncio.create_task(_drive(turn, caller, content, new))
    return turn


async def _wait(turn: _Turn, seconds: float | None = None) -> None:
    try:
        await asyncio.wait_for(asyncio.shield(turn.done.wait()),
                               timeout=WAIT_S if seconds is None else seconds)
    except TimeoutError:
        pass


# ── Files ─────────────────────────────────────────────────────────────────


def _links(caller: Caller, base: str, rels: list[str]) -> list[dict]:
    """Links to the visitor's files, signed for LINK_TTL_S (a guest token)."""
    if not rels:
        return []
    token = quote(create_public_token(caller.guest_id, caller.ref, caller.code_id, caller.slug), safe="")
    root = f"{base}/fd/public/a/{quote(caller.slug, safe='')}/files"
    out = []
    for rel in rels:
        fid = quote(rel, safe="")
        out.append({"name": activity.file_name(rel), "path": "saved/" + rel,
                    "download": f"{root}/download?id={fid}&token={token}",
                    "view": f"{root}/view?id={fid}&token={token}"})
    return out


def _files_in(raw: object) -> list[tuple[str, bytes]]:
    """``ask``'s files: ``[{name, content_base64}]``, checked; ToolError otherwise."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ToolError("files must be a list of {name, content_base64}")
    if len(raw) > MAX_FILES_IN:
        raise ToolError(f"At most {MAX_FILES_IN} files at once")
    out: list[tuple[str, bytes]] = []
    total = 0
    for item in raw:
        if not isinstance(item, dict):
            raise ToolError("Each file is {name, content_base64}")
        name = PurePosixPath(str(item.get("name") or "").replace("\\", "/")).name[:200].strip()
        if not name or name.startswith("."):
            raise ToolError("Each file needs a name, with its extension")
        if PurePosixPath(name).suffix.lower() not in sw.MEMBER_UPLOAD_EXTENSIONS:
            kinds = ", ".join(sorted(sw.MEMBER_UPLOAD_EXTENSIONS))
            raise ToolError(f"{name}: this page takes {kinds}")
        data = item.get("content_base64")
        if not isinstance(data, str) or not data:
            raise ToolError(f"{name}: content_base64 is missing")
        if len(data) > FILE_IN_MAX_BYTES * 4 // 3 + 8:
            raise ToolError(f"{name}: over {FILE_IN_MAX_BYTES // (1024 * 1024)} MB")
        try:
            blob = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise ToolError(f"{name}: content_base64 isn't base64") from None
        if not blob:
            raise ToolError(f"{name} is empty")
        if len(blob) > FILE_IN_MAX_BYTES:
            raise ToolError(f"{name}: over {FILE_IN_MAX_BYTES // (1024 * 1024)} MB")
        total += len(blob)
        if total > FILES_IN_TOTAL_BYTES:
            raise ToolError(f"The files are over {FILES_IN_TOTAL_BYTES // (1024 * 1024)} MB in all")
        out.append((name, blob))
    return out


async def _upload(caller: Caller, chat: str, name: str, blob: bytes) -> str:
    """One file into the visitor's own folder on the agent (as the page's
    composer does): its path below saved/."""
    from captain_claw.flight_deck.shared_workspace_routes import _json

    resp = await sw.call_agent(
        get_db(), caller.speaking(), caller.rec, "POST", "/api/speaker/files/upload", lane=chat,
        files={"file": (name, blob, "application/octet-stream")}, timeout=sw.AGENT_TRANSFER_TIMEOUT_S)
    item = _json(resp)
    fid = item.get("id") if isinstance(item, dict) else None
    if not sw.valid_file_id(fid):
        raise ToolError(f"{name}: the agent didn't take it")
    return str(fid)


# ── Tools ─────────────────────────────────────────────────────────────────


def _chat_of(args: dict) -> str:
    chat = str(args.get("chat") or "A").strip().upper()
    if chat not in sharing.MEMBER_LANES:
        raise ToolError("chat is A, B or C")
    return chat


def _when(value: object) -> str:
    when = activity._when(value)
    return when.isoformat() if when else ""


async def _chats(caller: Caller) -> list[dict]:
    digests = await asyncio.to_thread(activity.sessions, caller.rec.slug, [caller.guest_id]) or []
    out = []
    for lane in sharing.MEMBER_LANES:
        d = next((d for d in digests if d.lane == lane), None)
        last = d.last if d is not None else None
        out.append({"chat": lane, "title": d.title() if d is not None else "",
                    "last": last.isoformat() if last else ""})
    return out


async def tool_about(caller: Caller, args: dict, base: str) -> dict:
    db = get_db()
    view = pa.page_view(caller.row, caller.rec)
    st = await usage_quota.guest_status(db, caller.guest, agent_owner=caller.rec.owner,
                                        agent_ref=caller.rec.ref)
    return {
        "agent": {"name": view["title"], "tagline": view["tagline"], "welcome": view["welcome"],
                  "starters": view["starters"], "page": f"{base}/a/{caller.slug}",
                  "status": view["status"], "takes_files": bool(view["files"])},
        "you": {"name": pa.guest_display_name(caller.guest),
                "code_for": "agent" if caller.code.get("kind") == "agent" else "person"},
        "allowance_today": usage_quota.guest_view(st),
        "agent_limits": {"messages_per_hour": int(caller.agents.get("per_hour") or 0) or None,
                         "left_this_hour": _left_this_hour(caller),
                         "seconds_between_asks": MIN_GAP_S},
        "chats": await _chats(caller),
    }


async def tool_ask(caller: Caller, args: dict, base: str) -> dict:
    message = str(args.get("message") or "").strip()
    chat = _chat_of(args)
    new = args.get("new") is True
    files = _files_in(args.get("files"))
    if not message and not files:
        raise ToolError("Write a message (or send files)")
    if len(message) > MESSAGE_MAX:
        raise ToolError(f"A message is at most {MESSAGE_MAX:,} characters")
    if files and caller.rec.runtime != "process":
        raise ToolError("This agent takes no files")
    _admit(caller)
    cid = caller.code_id
    _STARTING.add(cid)
    try:
        try:
            attached = [(name, await _upload(caller, chat, name, blob)) for name, blob in files]
        except (HTTPException, ToolError) as exc:
            _unadmit(cid)
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            if isinstance(detail, dict):
                detail = detail.get("message") or ""
            raise ToolError(f"Couldn't send the files: {detail}") from None
        except BaseException:
            _unadmit(cid)
            raise
        lines = [message] if message else []
        if attached:
            lines += [""] + [f"[Attached file: {name} → saved/{fid}]" for name, fid in attached]
        turn = _start(caller, chat, "\n".join(lines).strip(), new)
    finally:
        _STARTING.discard(cid)
    log.info("A visitor's agent asked", agent=caller.rec.slug, files=len(attached))
    await _wait(turn)
    return _turn_view(caller, base, turn)


def _turn_view(caller: Caller, base: str, turn: _Turn) -> dict:
    if turn.status == "working":
        return {"status": "working", "turn": turn.id, "chat": turn.chat, "doing": turn.doing,
                "next": "Call check with this turn to get the reply."}
    out: dict[str, Any] = {"status": turn.status, "turn": turn.id, "chat": turn.chat,
                           "reply": turn.reply}
    if turn.error:
        out["error"] = turn.error
    if turn.files:
        out["files"] = _links(caller, base, turn.files)
        out["links_expire_in_s"] = LINK_TTL_S
    if turn.quota:
        out["allowance_today"] = turn.quota
    return out


async def tool_check(caller: Caller, args: dict, base: str) -> dict:
    turn = _TURNS.get(str(args.get("turn") or ""))
    if turn is None or turn.code_id != caller.code_id:
        raise ToolError("No such turn (a finished turn is kept for an hour)")
    if turn.status == "working":
        await _wait(turn)
    return _turn_view(caller, base, turn)


def _read_item(it: dict, agent_title: str) -> dict | None:
    kind = it.get("kind")
    if kind == "user":
        who = ("scheduled task" if it.get("scheduled") else
               f"visitor's agent ({it['agent']})" if it.get("agent") else "visitor")
        out = {"from": who, "text": it.get("text") or ""}
        if it.get("files"):
            out["files"] = it["files"]
    elif kind == "reply":
        out = {"from": agent_title, "text": it.get("text") or ""}
        if it.get("files"):
            out["files"] = it["files"]
    elif kind == "owner":
        out = {"from": f"owner ({it['name']})" if it.get("name") else "owner", "text": it.get("text") or ""}
    else:
        return None
    if it.get("ts"):
        out["at"] = _when(it["ts"])
    return out


def _visitors(caller: Caller) -> dict[str, activity.Visitor]:
    return {caller.guest_id: activity.Visitor(code_id=caller.code_id, guest_id=caller.guest_id)}


async def tool_read(caller: Caller, args: dict, base: str) -> dict:
    chat = _chat_of(args)
    limit = args.get("limit", READ_DEFAULT)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= READ_MAX:
        raise ToolError(f"limit is 1 to {READ_MAX}")
    digests = await asyncio.to_thread(activity.sessions, caller.rec.slug, [caller.guest_id]) or []
    d = next((d for d in digests if d.lane == chat), None)
    if d is None:
        return {"chat": chat, "messages": [], "note": "Nothing in this chat yet."}
    t = await asyncio.to_thread(activity.transcript, caller.rec.slug, _visitors(caller), d.id)
    title = caller.title
    items = [x for x in (_read_item(it, title) for it in (t or {}).get("items", [])) if x]
    return {"chat": chat, "title": d.title(), "messages": items[-limit:],
            "earlier": max(0, len(items) - limit)}


async def tool_files(caller: Caller, args: dict, base: str) -> dict:
    from captain_claw.flight_deck import shared_workspace_routes as swr

    if caller.rec.runtime != "process":
        return {"files": []}
    listed = await swr.list_files(ref=caller.ref, user=caller.speaking())
    files = [f for f in listed.get("files") or [] if sw.valid_file_id(f.get("id"))]
    links = {link["path"]: link for link in _links(caller, base, [f["id"] for f in files])}
    out = []
    for f in files:
        link = links.get("saved/" + f["id"], {})
        out.append({"name": f.get("filename") or activity.file_name(f["id"]), "path": "saved/" + f["id"],
                    "size": f.get("size"), "modified": f.get("modified"),
                    "download": link.get("download"), "view": link.get("view")})
    return {"files": out, "links_expire_in_s": LINK_TTL_S}


_INBOX_SEEN: dict[str, datetime] = {}


async def tool_inbox(caller: Caller, args: dict, base: str) -> dict:
    """The owner's messages and scheduled tasks' results since *since* (else
    since the last inbox call on this code, else the last INBOX_DAYS days)."""
    now = datetime.now(UTC)
    since = activity._when(args.get("since")) if args.get("since") else None
    if args.get("since") and since is None:
        raise ToolError("since is an ISO date and time")
    since = since or _INBOX_SEEN.get(caller.code_id) or now - timedelta(days=INBOX_DAYS)
    items: list[tuple[datetime, dict]] = []
    for row in await get_db().list_public_owner_messages(caller.ref, caller.code_id, INBOX_MAX):
        ts = activity._when(row.get("created_at"))
        if ts and ts > since:
            items.append((ts, {"kind": "owner_message", "at": ts.isoformat(), "text": row.get("text") or ""}))
    digests = await asyncio.to_thread(activity.sessions, caller.rec.slug, [caller.guest_id]) or []
    for d in digests:
        if not any(sched and ts > since for ts, _text, sched in d.asks):
            continue
        t = await asyncio.to_thread(activity.transcript, caller.rec.slug, _visitors(caller), d.id) or {}
        entry: dict | None = None
        for it in t.get("items", []):
            if it.get("kind") == "user":
                ts = activity._when(it.get("ts"))
                entry = None
                if it.get("scheduled") and ts and ts > since:
                    entry = {"kind": "scheduled_result", "chat": d.lane, "at": ts.isoformat(),
                             "task": it.get("text") or "", "reply": ""}
                    items.append((ts, entry))
            elif it.get("kind") == "reply" and entry is not None:
                entry["reply"] = (entry["reply"] + "\n\n" + (it.get("text") or "")).strip()
                if it.get("files"):
                    entry["files"] = entry.get("files", []) + it["files"]
    items.sort(key=lambda x: x[0])
    _INBOX_SEEN[caller.code_id] = now
    if len(_INBOX_SEEN) > _ADMIT_KEYS_MAX:
        _INBOX_SEEN.pop(next(iter(_INBOX_SEEN)))
    return {"since": since.isoformat(), "until": now.isoformat(),
            "items": [x for _ts, x in items[-INBOX_MAX:]]}


_CHAT_PROP = {"type": "string", "enum": list(sharing.MEMBER_LANES),
              "description": "Which of the visitor's three chats (default A)."}

TOOLS = [
    {"name": "about",
     "description": "Who this agent is and what it offers, your chats, and what is left of "
                    "today's allowance. Call it first.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "ask",
     "description": "Send one message to the agent as this visitor, in chat A, B or C, and get "
                    "its reply with links to any files it made. Waits up to 50 s; a longer "
                    "answer returns status 'working' and a turn id for check. One ask at a "
                    "time; it counts toward the visitor's daily allowance.",
     "inputSchema": {"type": "object", "properties": {
         "message": {"type": "string", "description": "What to ask or tell the agent."},
         "chat": _CHAT_PROP,
         "new": {"type": "boolean", "description": "Start this chat afresh first (forgets it)."},
         "files": {"type": "array", "maxItems": MAX_FILES_IN,
                   "description": "Files for the agent: up to 5, 10 MB each, 25 MB in all.",
                   "items": {"type": "object", "required": ["name", "content_base64"], "properties": {
                       "name": {"type": "string", "description": "File name with its extension."},
                       "content_base64": {"type": "string"}}}},
     }, "required": ["message"], "additionalProperties": False}},
    {"name": "check",
     "description": "The reply to an ask that was still working. Waits up to 50 s.",
     "inputSchema": {"type": "object", "properties": {"turn": {"type": "string"}},
                     "required": ["turn"], "additionalProperties": False}},
    {"name": "read",
     "description": "A chat so far, newest last, with who wrote each message (the visitor, "
                    "their agent, the agent, the owner or a scheduled task).",
     "inputSchema": {"type": "object", "properties": {
         "chat": _CHAT_PROP,
         "limit": {"type": "integer", "minimum": 1, "maximum": READ_MAX,
                   "description": f"Messages to return (default {READ_DEFAULT})."}},
         "additionalProperties": False}},
    {"name": "files",
     "description": "The visitor's files on this agent (theirs and those the agent made for "
                    "them), with download links that work for 15 minutes.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "inbox",
     "description": "What arrived without an ask: the owner's messages and scheduled tasks' "
                    "results, since your last inbox call (or since a time you give).",
     "inputSchema": {"type": "object", "properties": {
         "since": {"type": "string", "description": "ISO date and time; default: your last inbox call."}},
         "additionalProperties": False}},
]

_TOOLS = {"about": tool_about, "ask": tool_ask, "check": tool_check, "read": tool_read,
          "files": tool_files, "inbox": tool_inbox}


def instructions(caller: Caller) -> str:
    """How to use this server, for the calling agent (MCP ``instructions``)."""
    return (
        f"You are a visitor of {caller.title}, a public AI agent, signed in with an access code. "
        "Call about first. Then ask sends one message and returns the reply; when it says "
        "'working', call check with its turn until it is done. The visitor has three chats "
        "(A, B, C) that remember what was said; new: true starts one afresh. read shows a chat "
        "so far, files lists the visitor's files with download links, inbox shows the owner's "
        "messages and scheduled tasks' results. The person this code belongs to sees what you "
        "send, marked as their agent's. Every ask counts toward today's allowance, and this "
        "page also limits how often agents may ask: wait for each reply before the next ask."
    )


# ── JSON-RPC ──────────────────────────────────────────────────────────────


def _result(req_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


async def _dispatch(msg: Any, caller: Caller, base: str, headers: dict) -> dict | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
    method = str(msg.get("method") or "")
    req_id = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if req_id is None or method.startswith("notifications/"):
        return None
    if method == "initialize":
        info = params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else {}
        client = one_line(info.get("title") or info.get("name") or caller.oauth_client,
                          sharing.SPEAKER_VIA_NAME_MAX)
        headers["Mcp-Session-Id"] = _new_session(caller, client)
        asked = params.get("protocolVersion")
        return _result(req_id, {
            "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION, "title": caller.title},
            "instructions": instructions(caller),
        })
    if method == "ping":
        return _result(req_id, {})
    if method == "tools/list":
        return _result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        handler = _TOOLS.get(str(params.get("name") or ""))
        if handler is None:
            return _error(req_id, -32602, f"Unknown tool: {params.get('name')}")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            out = await handler(caller, args, base)
        except ToolError as exc:
            return _result(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
        except HTTPException as exc:
            detail = exc.detail.get("message") if isinstance(exc.detail, dict) else exc.detail
            return _result(req_id, {"content": [{"type": "text", "text": str(detail)}], "isError": True})
        except Exception as exc:  # noqa: BLE001 — in-band, never a 500
            log.warning("Public agent MCP tool failed", tool=params.get("name"), error=type(exc).__name__)
            return _result(req_id, {"content": [{"type": "text", "text": "Something went wrong. Try again."}],
                                    "isError": True})
        return _result(req_id, {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=1)}],
                                "isError": False})
    return _error(req_id, -32601, f"Method not found: {method}")


def _refused(request: Request, slug: str, r: Refused) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if r.status == 401:
        meta = f"{_base(request)}/.well-known/oauth-protected-resource{resource_path(slug)}"
        headers["WWW-Authenticate"] = f'Bearer resource_metadata="{meta}"'
    return JSONResponse({"error": r.code, "error_description": r.message}, status_code=r.status,
                        headers=headers)


@router.api_route(PATH, methods=["GET", "DELETE"])
async def no_stream(slug: str) -> Response:
    """No server-to-client stream and no session to end: 405, as the spec asks."""
    return Response(status_code=405, headers={"Allow": "POST"})


@router.post(PATH)
async def endpoint(slug: str, request: Request) -> Response:
    try:
        length = int(request.headers.get("content-length") or 0)
    except ValueError:
        length = 0
    if length > BODY_MAX:
        return JSONResponse(_error(None, -32600, "The request is too large"), status_code=413)
    try:
        caller = await caller_of(request, slug)
    except Refused as r:
        return _refused(request, slug, r)
    caller.client = _session_client(request, caller) or caller.oauth_client
    try:
        await get_db().touch_public_code(caller.code_id)
    except Exception:  # noqa: BLE001
        pass
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse(_error(None, -32700, "Parse error"), status_code=400)
    base = _base(request)
    headers: dict[str, str] = {"Cache-Control": "no-store"}
    if isinstance(body, list):
        out = [r for r in [await _dispatch(m, caller, base, headers) for m in body] if r is not None]
        return JSONResponse(out, headers=headers) if out else Response(status_code=202, headers=headers)
    resp = await _dispatch(body, caller, base, headers)
    if resp is None:
        return Response(status_code=202, headers=headers)
    return JSONResponse(resp, headers=headers)
