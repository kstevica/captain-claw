"""A visitor's agents, connected: the public agents one visitor's code opens
ask each other for that visitor.

A visitor of an owner's public agents is one guest with one code on every
agent the code opens — the one they came in on and any more of that owner's
they added (``/join``). Each of those agents, on that visitor's turn, sees
the others (Flight Deck signs ``peers`` into the visitor's speaker assertion
and names them in the visitor's profile) and may ask them with its ``a2a``
tool, which reaches this module with the turn's grant:

* **As the visitor.** The ask is a message of theirs on the other agent, in
  the same chat (A, B or C) they're in here — the MCP door's turn driver
  (``public_agent_mcp._drive``), so the other agent's limits, the visitor's
  allowance and their memory all apply as if they had typed it, and the
  visitor sees it on that agent's page, marked as sent by this agent. Files
  go along (the visitor's own files here, copied into their folder there)
  and come back (what the other agent made, copied into their folder here).
* **Automatic.** Nothing for the owner to set up. A page's owner can turn it
  off (the page's AI agents settings, ``peers``): then that agent neither
  asks nor is asked.
* **One hop.** A turn another of the visitor's agents asked for gets no
  ``a2a`` tool, and its grant (marked ``peer``) is refused here: no asking on,
  so no loops.
* **Bounded.** One ask at a time per code, ``PER_HOUR`` an hour.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import shared_workspace as sw
from captain_claw.logging import get_logger

log = get_logger(__name__)

PATH = "/fd/visitor-agents/agent"
# The agent route a visitor's turn reaches with its grant
# (speaker_grants.GRANT_AWARE_PATHS and GUEST_GRANT_PATHS).
GRANT_AWARE = frozenset({PATH})

MAX_PEERS = 8                 # named to the agent; more are left out
MAX_EXAMPLES = 3
WAIT_DEFAULT_S = 60.0
WAIT_MAX_S = 240.0
PER_HOUR = 30                 # asks one code's agents may make of each other an hour
HOUR_S = 3600.0
ASK_KEEP_S = 3600.0           # a finished ask, kept for check
MAX_ASKS = 2000
MAX_FILES = 5
FILE_MAX_BYTES = 10 * 1024 * 1024
FILES_MAX_BYTES = 25 * 1024 * 1024
TEXT_MAX = 20_000
# A page whose status is one of these can't be asked now.
_UNREACHABLE = frozenset({"gone", "paused", "stopped"})

NOT_A_VISITOR = "Only on a visitor's turn on your public page."
NO_ASKING_ON = ("This turn is another agent's ask for the visitor: it can't ask further agents. "
                "Answer it yourself.")
NO_CODE = "This visitor's code no longer works."
NO_PEERS = ("This visitor talks to no other agent of your owner that you may ask now "
            "(or your owner turned that off for this page).")
NO_SUCH_AGENT = "No agent of this visitor's by that name: action=list shows the ones you may ask."
NO_SUCH_ASK = "No such ask of yours: its task_id is the one send gave."
STILL_ASKING = ("Your ask of {agent} (task_id {task}) is still being answered: check it first, "
                "one ask at a time.")
HOURLY_FULL = "This visitor's agents have asked each other {n} times this hour. Try again later."
EMPTY = "Write the message (text), or send files."


def peers_on(row: dict | None) -> bool:
    """The page lets its agent and the visitor's other agents ask each other."""
    return row is not None and pa.load_agents(row.get("agents"))["peers"]


async def peers_of(db, code: dict, here_ref: str) -> list[dict]:
    """The agents besides ``here_ref`` that ``code`` opens and that its agent
    may ask now: each public, open, the code's owner's, with asking on — and
    none while ``here_ref``'s own page has it off."""
    here = await db.get_public_agent(here_ref)
    if (here is None or not here.get("enabled") or here.get("owner_id") != code["owner_id"]
            or not peers_on(here) or here_ref not in pa.code_refs(code)):
        return []
    out: list[dict] = []
    for ref in pa.code_refs(code):
        if ref == here_ref:
            continue
        row = await db.get_public_agent(ref)
        if row is None or row.get("owner_id") != code["owner_id"] or not peers_on(row):
            continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
        view = pa.page_view(row, rec)
        if view["status"] in _UNREACHABLE:
            continue
        out.append({"ref": ref, "slug": view["slug"], "title": view["title"], "about": view["tagline"],
                    "examples": [str(s) for s in view["starters"][:MAX_EXAMPLES] if str(s).strip()]})
        if len(out) >= MAX_PEERS:
            break
    return out


async def code_of(db, guest: dict | None) -> dict | None:
    """The guest's code, while it still works; else None."""
    if guest is None:
        return None
    code = await db.get_public_code(str(pa.guest_info(guest).get("code") or ""))
    if (code is None or code.get("user_id") != guest.get("id") or code.get("status") != "active"
            or pa.expired(code.get("expires_at") or "")):
        return None
    return code


async def peers_of_guest(db, guest: dict, here_ref: str) -> list[dict]:
    """:func:`peers_of` for a visitor's socket on ``here_ref``; [] when they
    have none or anything can't be read (the conversation goes on without)."""
    try:
        code = await code_of(db, guest)
        return await peers_of(db, code, here_ref) if code is not None else []
    except Exception as exc:  # noqa: BLE001
        log.info("Could not read a visitor's other agents", error=type(exc).__name__)
        return []


def peers_block(peers: list[dict]) -> str:
    """The visitor's other agents, for the agent's profile of them ('' with none)."""
    if not peers:
        return ""
    lines = ["## This visitor's other agents",
             "This visitor also talks to these agents of your owner. You can ask them for this "
             "visitor with the a2a tool (action=send, agent=<name>); each ask is a message of the "
             "visitor's on that agent's page, which they see:"]
    for p in peers:
        line = f"- {p['title']}"
        if p.get("about"):
            line += f" — {p['about']}"
        lines.append(line)
    return "\n".join(lines)


def _find(peers: list[dict], wanted: str) -> dict | None:
    key = " ".join(str(wanted or "").split()).casefold()
    if not key:
        return None
    for p in peers:
        if key in (p["slug"].casefold(), p["title"].casefold()):
            return p
    hits = [p for p in peers if p["title"].casefold().startswith(key)]
    return hits[0] if len(hits) == 1 else None


# ── Asks ──────────────────────────────────────────────────────────────────


@dataclass
class _Ask:
    turn: object                  # public_agent_mcp._Turn
    code_id: str
    here_ref: str
    peer_ref: str
    peer_title: str
    lane: str
    guest_id: str
    brought: list[str] | None = None   # its files, once copied here: paths below saved/
    left: list[str] = field(default_factory=list)


_ASKS: dict[str, _Ask] = {}
_RUNNING: dict[str, str] = {}      # code id → its ask under way
_STARTING: set[str] = set()        # codes whose ask is sending its files first
_HOURLY: dict[str, deque[float]] = {}


def _prune() -> None:
    now = time.monotonic()
    for tid in [t for t, a in _ASKS.items()
                if a.turn.status != "working" and now - a.turn.ended > ASK_KEEP_S]:
        _ASKS.pop(tid, None)
    while len(_ASKS) >= MAX_ASKS:
        done = [(a.turn.ended, t) for t, a in _ASKS.items() if a.turn.status != "working"]
        if not done:
            break
        _ASKS.pop(min(done)[1], None)
    for key in [k for k, q in _HOURLY.items() if not q or now - q[-1] >= HOUR_S]:
        _HOURLY.pop(key, None)


def _admit(code_id: str) -> None:
    """May this code's agents ask one another now? Counts it when they may;
    HTTPException otherwise. No await inside: it can't race."""
    if code_id in _STARTING:
        raise HTTPException(409, "Your previous ask is still sending its files. Wait for its answer.")
    running = _ASKS.get(_RUNNING.get(code_id, ""))
    if running is not None and running.turn.status == "working":
        raise HTTPException(409, STILL_ASKING.format(agent=running.peer_title, task=running.turn.id))
    now = time.monotonic()
    sent = _HOURLY.setdefault(code_id, deque())
    while sent and now - sent[0] >= HOUR_S:
        sent.popleft()
    if len(sent) >= PER_HOUR:
        raise HTTPException(429, HOURLY_FULL.format(n=PER_HOUR))
    sent.append(now)


def _unadmit(code_id: str) -> None:
    sent = _HOURLY.get(code_id)
    if sent:
        sent.pop()


# ── Files ─────────────────────────────────────────────────────────────────


def _file_id(value: object) -> str:
    """A path as the agent knows it ("saved/…", or a full path through saved/)
    as the file id below saved/; '' when it isn't one."""
    text = str(value or "").strip().replace("\\", "/")
    if "/saved/" in text:
        text = text.rsplit("/saved/", 1)[1]
    elif text.startswith("saved/"):
        text = text[len("saved/"):]
    return text if sw.valid_file_id(text) else ""


def _takes(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in sw.MEMBER_UPLOAD_EXTENSIONS


async def _fetch(db, guest: dict, rec, lane: str, fid: str) -> bytes:
    """One of the visitor's own files on ``rec``'s agent (its rules: theirs only)."""
    resp = await sw.call_agent(db, guest, rec, "GET", "/api/speaker/files/raw", lane=lane,
                               params={"id": fid}, timeout=sw.AGENT_TRANSFER_TIMEOUT_S)
    return resp.content


async def _put(db, guest: dict, rec, lane: str, name: str, blob: bytes) -> str:
    """Into the visitor's own folder on ``rec``'s agent: its id below saved/, or ''."""
    from captain_claw.flight_deck.shared_workspace_routes import _json

    resp = await sw.call_agent(db, guest, rec, "POST", "/api/speaker/files/upload", lane=lane,
                               files={"file": (name, blob, "application/octet-stream")},
                               timeout=sw.AGENT_TRANSFER_TIMEOUT_S)
    item = _json(resp)
    fid = item.get("id") if isinstance(item, dict) else None
    return str(fid) if sw.valid_file_id(fid) else ""


def _name(fid: str) -> str:
    return fid.rsplit("/", 1)[-1]


async def _carry(db, guest: dict, src, dst, lane: str, fids: list[str]) -> tuple[list[str], list[str]]:
    """The visitor's files ``fids`` on ``src``'s agent, copied into their folder
    on ``dst``'s: ``(new ids there, names left behind)``."""
    moved: list[str] = []
    left: list[str] = []
    total = 0
    for fid in fids:
        name = _name(fid)
        if not _takes(name) or dst.runtime != "process":
            left.append(name)
            continue
        try:
            blob = await _fetch(db, guest, src, lane, fid)
        except HTTPException:
            left.append(name)
            continue
        total += len(blob)
        if not blob or len(blob) > FILE_MAX_BYTES or total > FILES_MAX_BYTES:
            left.append(name)
            continue
        try:
            new = await _put(db, guest, dst, lane, name, blob)
        except HTTPException:
            new = ""
        (moved if new else left).append(new or name)
    return moved, left


# ── The agent's route (its a2a tool, on a visitor's turn) ────────────────

router = APIRouter(prefix="/fd/visitor-agents", tags=["visitor-agents"])


class AskBody(BaseModel):
    action: str = Field("list", max_length=10)
    agent: str = Field("", max_length=200)
    text: str = Field("", max_length=TEXT_MAX)
    files: list[str] = Field(default_factory=list, max_length=MAX_FILES)
    task_id: str = Field("", max_length=40)
    wait_seconds: float = Field(WAIT_DEFAULT_S, ge=0, le=WAIT_MAX_S)


def _peer_view(p: dict) -> dict:
    return {"name": p["title"], "slug": p["slug"], "about": p["about"], "examples": p["examples"]}


async def _record(ref: str):
    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None:
        raise HTTPException(404, NO_SUCH_AGENT)
    return rec


async def _outcome(db, ask: _Ask, guest: dict, seconds: float) -> dict:
    from captain_claw.flight_deck import public_agent_mcp as pam

    turn = ask.turn
    if turn.status == "working" and seconds > 0:
        await pam._wait(turn, seconds)
    out = {"agent": ask.peer_title, "task_id": turn.id, "chat": ask.lane}
    if turn.status == "working":
        return {**out, "state": "working", "doing": turn.doing}
    if ask.brought is None:
        ask.brought = []
        if turn.files:
            try:
                peer_rec = await _record(ask.peer_ref)
                here_rec = await _record(ask.here_ref)
                ask.brought, ask.left = await _carry(db, guest, peer_rec, here_rec, ask.lane, list(turn.files))
            except HTTPException:
                ask.left = [_name(f) for f in turn.files]
    out.update({"state": "completed" if turn.status == "done" else "failed", "reply": turn.reply,
                "files": ["saved/" + f for f in ask.brought], "left": ask.left})
    if turn.status != "done":
        out["error"] = turn.error or "The ask failed."
    return out


@router.post("/agent")
async def agent_ask(body: AskBody, request: Request) -> dict:
    """The visitor whose turn it is (its grant says who): list their other
    agents this one may ask, ask one as them, or check an ask still working."""
    from captain_claw.flight_deck import public_agent_mcp as pam
    from captain_claw.flight_deck import speaker_grants
    from captain_claw.flight_deck.auth import get_db

    member = await speaker_grants.acting_member(request)
    if member is None or not member.public:
        raise HTTPException(403, NOT_A_VISITOR)
    if member.peer:
        raise HTTPException(403, NO_ASKING_ON)
    db = get_db()
    guest = await db.get_user_by_id(member.user_id)
    code = await code_of(db, guest)
    if guest is None or code is None:
        raise HTTPException(403, NO_CODE)
    speaking = {**guest, "display_name": pa.guest_display_name(guest)}
    action = body.action.strip().lower()

    if action == "check":
        ask = _ASKS.get(body.task_id.strip())
        if ask is None or ask.code_id != str(code["id"]) or ask.here_ref != member.agent_ref:
            raise HTTPException(404, NO_SUCH_ASK)
        return await _outcome(db, ask, speaking, body.wait_seconds)

    peers = await peers_of(db, code, member.agent_ref)
    if action == "list":
        return {"agents": [_peer_view(p) for p in peers]}
    if action != "send":
        raise HTTPException(400, "action is one of list, send, check")
    if not peers:
        raise HTTPException(404, NO_PEERS)
    peer = _find(peers, body.agent)
    if peer is None:
        raise HTTPException(404, NO_SUCH_AGENT)
    text = body.text.strip()
    fids = [f for f in (_file_id(v) for v in body.files) if f]
    if len(fids) != len([v for v in body.files if str(v).strip()]):
        raise HTTPException(400, "files are this visitor's own files here, as saved/… paths")
    if not text and not fids:
        raise HTTPException(400, EMPTY)
    if len(text) > pam.MESSAGE_MAX:
        raise HTTPException(400, f"A message is at most {pam.MESSAGE_MAX:,} characters")

    try:
        row, rec = await pa.resolve_public(db, peer["slug"])
        guest, row, rec, code = await pa._check_code(db, code, row, rec, str(guest["id"]))
    except pa.GuestRefused as exc:
        raise HTTPException(404 if exc.code in ("gone", "signed_out") else exc.status, exc.reason) from None
    here_row = await db.get_public_agent(member.agent_ref)
    here_rec = await _record(member.agent_ref)
    here_title = pa.page_view(here_row, here_rec)["title"] if here_row else member.name
    cid = str(code["id"])
    _prune()
    _admit(cid)
    _STARTING.add(cid)   # held while its files go over
    lane = member.lane if member.lane in sharing.MEMBER_LANES else sharing.MEMBER_LANES[0]
    try:
        lines = [text] if text else []
        if fids:
            moved, left = await _carry(db, speaking, here_rec, rec, lane, fids)
            if left:
                raise HTTPException(400, "Couldn't send " + ", ".join(left) + f" to {peer['title']} "
                                    "(its kind of file, its size, or not this visitor's).")
            lines += [""] + [f"[Attached file: {_name(f)} → saved/{f}]" for f in moved]
        caller = pam.Caller(guest=guest, row=row, rec=rec, code=code, agents=pa.load_agents(row.get("agents")),
                            client=here_title, peer=True)
        turn = pam._start(caller, lane, "\n".join(lines).strip(), False, track=False)
    except BaseException:
        _unadmit(cid)
        raise
    finally:
        _STARTING.discard(cid)
    ask = _Ask(turn=turn, code_id=cid, here_ref=member.agent_ref, peer_ref=row["agent_ref"],
               peer_title=peer["title"], lane=lane, guest_id=str(guest["id"]))
    _ASKS[turn.id] = ask
    _RUNNING[cid] = turn.id
    log.info("A visitor's agent asked another of theirs", agent=member.slug, peer=rec.slug, files=len(fids))
    return await _outcome(db, ask, speaking, body.wait_seconds)
