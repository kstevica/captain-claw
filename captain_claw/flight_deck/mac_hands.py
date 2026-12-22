"""Mac hands — the person's own agents working the person's Mac.

Captain for Mac (``captain-for-mac/``) can lend the Mac it runs on to the
person's agents. With **Agents can use this Mac** on in its settings, the app
keeps a socket open here (``/fd/clip/desk/ws``) and does what an agent asks —
look at a window, find a control, press it, type, pick a menu command — in the
apps the person allowed, while they watch:

  agent
      POST /fd/mac-hands/agent/act  {action, args}
  → Flight Deck picks that agent's owner's Mac (the one heard from last)
      {"type": "act", id, agent: {slug, name}, action, args, wait}   over the socket
  ← {"type": "result", id, ok, content, code?, says?, data?, image?}
  → the agent gets the answer (a picture of a window as a base64 JPEG)

**The Mac decides.** Whether it is switched on, which apps an agent may use,
what is never an agent's (password managers, the system's own prompts and
settings, the deck's pages), which steps need the person's yes first, pausing
when the person uses the window, Stop, nothing at all while its screen is
locked: all of it is code in the app
(``Consent.swift``), asked of the person at the Mac. Flight Deck carries
requests and answers; it has no message that allows anything. The one thing it
can ask of the Mac on the person's behalf is to stop an agent
(``/fd/mac-hands/stop``): stopping never needs the Mac's window, letting an
agent again always does.

**Who may ask.** Only the person's own agents, in their own turns:

* the caller is resolved from Flight Deck's own records
  (``require_agent_caller``) and the Mac used is its owner's — never one named
  in the request;
* these routes are not grant-aware: a request marked as a shared agent's
  member's or a public page's visitor's is refused before it gets here
  (``speaker_grants.GrantGuardMiddleware``), and one that carries a grant
  anyway is refused here;
* while that agent is answering anyone but its owner — a turn's grant is open
  for it — it doesn't reach the Mac at all, marked or not (:func:`_others_turn`).

Only a Mac's own token (``Desktop · …``, still unrevoked) may offer a Mac.

**What an agent reads there is content.** Keys and tokens in an answer are
masked here, before the answer leaves Flight Deck (``safety_guard``).

**A web page goes to Captain for Chrome.** A browser window that shows a web
page is better worked through the extension (the page's own structure, tabs
of the agent's own). When the calling agent has the ``browser`` tool and one
of the person's own browsers is connected for it, the request carries
``web: {hand: true}`` beside the agent's arguments, and the Mac answers such a
window with ``code: "use_browser"`` and the page's address instead of reading
or working it. Flight Deck then asks the extension whether that address is
open in its browser (:func:`browser_hands.take_page`): if so the agent gets
the same address there in a tab of its own, and the answer says to go on with
the browser tool (a ``look`` comes with the page as that tool reads it); if
not — another browser, another profile — the request goes to the Mac again
with that address under ``web.keep`` and is done there as before. The word
only ever asks the Mac for less: with ``keep`` it does what it does with no
word at all. A stop in Captain for Chrome's panel holds for a page reached
from the Mac.

**Files.** ``put_file`` carries a file of the agent's to the Mac (``file``:
name and base64, beside the arguments) and ``get_file`` brings one back
(``file`` and ``file_name`` beside the answer's words). Where a file is saved,
which file may leave and when the person is asked first are the Mac's rules
(``Files.swift``); here only the size is bounded, a file is never part of a
batch, and a Mac whose app never said it can pass files isn't sent one.

**Activity.** What the Mac does for the person's agents now and did last, in
plain words (``/fd/mac-hands/activity``). The words for something done come
from the Mac's own record, which never holds typed text or a field's value;
the words for what is running are made here from the action and the app's
name alone.

The socket's table, an act's way there and back and the bounded answer are the
ones Captain for Chrome's channel uses (``hands_link``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from captain_claw.flight_deck import hands_link as link
from captain_claw.flight_deck import mac_away, mac_stream
from captain_claw.flight_deck.auth import get_current_user, get_db, hash_token
from captain_claw.flight_deck.browser_clip import one_line, token_kind

log = logging.getLogger(__name__)

# The app's side (/fd/clip/ is the devices' own part of the deck).
router = APIRouter(prefix="/fd/clip/desk", tags=["mac-hands"])
# The agent's side (require_agent_caller: never a browser).
agent_router = APIRouter(prefix="/fd/mac-hands/agent", tags=["mac-hands"])
# The person's own pages.
owner_router = APIRouter(prefix="/fd/mac-hands", tags=["mac-hands"])

PROTOCOL = 1
HELLO_WAIT_S = 10.0
STALE_S = 75.0               # a Mac silent this long is gone (it pings every 20 s)
ACT_WAIT_DEFAULT = 50.0      # the Mac may be asking the person something
ACT_WAIT_MAX = 55.0
MAX_CONNS_PER_USER = 4
MAX_ACTS_PER_CONN = 8
MAX_ARGS_BYTES = 256 * 1024
MAX_CONTENT_CHARS = 200_000
MAX_IMAGE_CHARS = 12_000_000        # base64 JPEG
RECENT_KEEP = 60
WEB_KEEP_S = 30.0            # a page found in no browser of the extension's is worked on the Mac this long unasked
MAX_URL_CHARS = 4000

# What an agent can ask of a Mac. Anything else never reaches it.
READS = frozenset({"apps", "look", "find", "see", "wait", "shot"})
# A file between the Mac and the agent: it rides inside one message, beside the arguments
# (to the Mac) or beside the answer's words (from it), and never inside a batch.
FILE_ACTS = frozenset({"get_file", "put_file"})
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_FILE_CHARS = 4 * ((MAX_FILE_BYTES + 2) // 3)        # that many bytes as base64
ACTS = frozenset({"press", "tick", "set_text", "type", "keys", "menu", "select", "scroll", "zoom", "show", "open",
                  "clipboard", "drag", "drop", "batch"}) | FILE_ACTS
ACTIONS = READS | ACTS
MAX_BATCH_STEPS = 10

NO_MAC = (
    "The person's Mac isn't connected for agents. Captain for Mac has to be running there, connected to this "
    "Flight Deck, with “Agents can use this Mac” switched on in its Settings › Hands — only the person can do "
    "that, at the Mac. Tell them, and go on without the Mac until they say it's on."
)
NOT_SET_UP = (
    "The person hasn't connected a Mac to this Flight Deck (Captain for Mac, from Connections › Browser). "
    "Tell them; nothing on a Mac can be done until they do."
)
STOPPED = (
    "The person stopped you on their Mac. Only they can let you work there again (“Let it again”, in Captain for "
    "Mac's window, its menu or Settings › Hands): ask them to, and don't try again until they say so."
)
OLD_MAC_FILES = (
    "The Captain for Mac running on the person's Mac is older and can't pass files: it has to be updated first "
    "(Flight Deck › Connections › Browser has the current one). Tell them, and go on without the file."
)
AWAY_OFF = (
    "This turn came from {}, not from a chat the person is having at their computer, and away mode is off on "
    "their Mac: nothing there is read or worked for it. Only the person turns it on, at the Mac (Captain for "
    "Mac › Settings › Away mode). Tell them, and go on with what doesn't need the Mac."
)
AWAY_UNKNOWN = (
    "This turn came from {}, not from a chat the person is having at their computer. Their Mac is used for such "
    "a turn only in away mode, and the Captain for Mac running there is older and has none: it has to be "
    "updated first. Tell them, and go on with what doesn't need the Mac."
)
OTHERS_TURN = (
    "The person's Mac is only for their own agent's own work, and you are answering someone else right now. "
    "It can't be used in this turn."
)
# The same for a PC (Captain for Windows): never a word about a Mac to an agent working a PC.
NO_PC = (
    "The person's PC isn't connected for agents. Captain for Windows has to be running there, connected to this "
    "Flight Deck, with “Agents can use this PC” switched on in its Settings › Hands — only the person can do "
    "that, at the PC. Tell them, and go on without the PC until they say it's on."
)
NO_MACHINE = (
    "None of the person's computers is connected for agents. Captain for Mac or Captain for Windows has to be "
    "running there, connected to this Flight Deck, with agents let use it in its Settings › Hands — only the "
    "person can do that, at that computer. Tell them, and go on without it until they say it's on."
)
STOPPED_PC = (
    "The person stopped you on their PC. Only they can let you work there again (“Let stopped agents work "
    "again”, in Captain for Windows' menu or Settings › Hands): ask them to, and don't try again until they say so."
)
PC_FILES = (
    "The Captain for Windows running on the person's PC is older and can't pass files: it has to be updated first. "
    "Tell them, and go on without the file."
)
AWAY_OFF_PC = (
    "This turn came from {}, not from a chat the person is having at their computer, and away mode is off on "
    "their PC: nothing there is read or worked for it. Only the person turns it on, at the PC (Captain for "
    "Windows › Settings › Away mode). Tell them, and go on with what doesn't need the PC."
)
AWAY_PC = (
    "This turn came from {}, not from a chat the person is having at their computer. Their PC is used for such "
    "a turn only in away mode, and the Captain for Windows running there is older and has none: it has to be "
    "updated first. Tell them, and go on with what doesn't need the PC."
)
OTHERS_TURN_PC = (
    "The person's PC is only for their own agent's own work, and you are answering someone else right now. "
    "It can't be used in this turn."
)
NO_SUCH_MACHINE = "None of the person's computers connected now is called “{}”. They are: {}. Name one of them."
MEMBER_REFUSED = "Not available during a shared-agent member's or a visitor's turn"

_now = link.now


@dataclass(eq=False)
class _Conn:
    ws: WebSocket
    user_id: str
    token_id: str
    token_hash: str
    mac: str                            # the machine's name (a Mac's, or a PC's)
    version: str
    os: str = "mac"                     # mac | windows: what the app there said in its hello
    connected_at: float = field(default_factory=_now)
    last_seen: float = field(default_factory=_now)
    stopped: tuple[str, ...] = ()       # agents the person stopped at the Mac
    working: dict | None = None         # {"agent", "app", "paused"}: what the Mac says it is doing
    locked: bool = False                # its screen is locked: nothing there is read or worked till the person unlocks it
    away: bool = False                  # away mode is on there (mac_away.py): the Mac's own word, turned on only at the Mac
    knows_away: bool = False            # the app there has away mode at all (it said a word about it)
    knows_files: bool = False           # the app there can pass files (it said so); whether it does is the person's switch there
    closed: bool = False
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send(self, msg: dict) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    @property
    def pc(self) -> bool:
        return self.os == "windows"

    @property
    def word(self) -> str:
        """The machine in a sentence: "Mac" or "PC"."""
        return "PC" if self.pc else "Mac"

    def view(self) -> dict:
        return {"mac": self.mac, "os": self.os, "version": self.version, "connected_s": int(_now() - self.connected_at),
                "token_id": self.token_id, "locked": self.locked, "away": self.away}


@dataclass(eq=False)
class _Act:
    id: str
    user_id: str
    slug: str
    agent_name: str
    action: str
    conn: _Conn
    future: asyncio.Future
    started: float = field(default_factory=_now)
    app: str = ""
    doing: str = ""
    did: str = ""
    # "use_browser": the page's address and the browser's bundle id as the Mac sent them. The
    # agent's copy of the address has keys and tokens masked; the browser is asked about this one.
    page: str = ""
    bundle: str = ""


_CONNS: dict[str, list[_Conn]] = {}
_ACTS: dict[str, _Act] = {}
_RECENT: dict[str, Any] = {}
# (person, agent) → {address: when}: pages the extension's browsers didn't show (see WEB_KEEP_S).
_WEB_KEPT: dict[tuple[str, str], dict[str, float]] = {}


# ── In plain words ────────────────────────────────────────────────────
#
# Made from the action and the app's name only — never from text to type, a
# field's value, keys, or what is on the clipboard.


def app_said(args: dict | None) -> str:
    args = args if isinstance(args, dict) else {}
    return one_line(args.get("app"), 40) if isinstance(args.get("app"), str) else ""


def _in(app: str) -> str:
    return f" in {app}" if app else ""


def act_words(action: str, args: dict | None = None, pc: bool = False) -> tuple[str, str]:
    """``(doing, did)`` for one request (*pc*: it goes to a PC, not a Mac)."""
    args = args if isinstance(args, dict) else {}
    machine = "PC" if pc else "Mac"
    app = app_said(args)
    if action == "apps":
        if args.get("all"):
            return "Seeing which apps are installed", "Saw which apps are installed"
        return "Seeing which apps are open", "Saw which apps are open"
    if action == "look":
        return f"Looking at {app or 'a window'}", f"Looked at {app or 'a window'}"
    if action == "find":
        return f"Looking for something{_in(app)}", f"Looked for something{_in(app)}"
    if action == "see":
        return f"Reading {app or 'a window'} from a picture", f"Read {app or 'a window'} from a picture"
    if action == "wait":
        return f"Waiting for {app or 'a window'}", f"Waited for {app or 'a window'}"
    if action == "shot":
        return f"Taking a picture of {app or 'a window'}", f"Took a picture of {app or 'a window'}"
    if action == "press":
        return f"Pressing something{_in(app)}", f"Pressed something{_in(app)}"
    if action == "tick":
        return f"Ticking a box{_in(app)}", f"Ticked a box{_in(app)}"
    if action in ("type", "set_text"):
        return f"Typing{_in(app)}", f"Typed{_in(app)}"
    if action == "keys":
        return f"Pressing keys{_in(app)}", f"Pressed keys{_in(app)}"
    if action == "menu":
        return f"Choosing a menu command{_in(app)}", f"Chose a menu command{_in(app)}"
    if action == "select":
        return f"Choosing an option{_in(app)}", f"Chose an option{_in(app)}"
    if action == "scroll":
        return f"Scrolling{_in(app)}", f"Scrolled{_in(app)}"
    if action == "zoom":
        return f"Zooming{_in(app)}", f"Zoomed{_in(app)}"
    if action == "show":
        return f"Bringing {app or 'a window'} into view", f"Brought {app or 'a window'} into view"
    if action == "open":
        return (f"Opening {app}", f"Opened {app}") if app else ("Opening something", "Opened something")
    if action == "clipboard":
        return "Using the clipboard", "Used the clipboard"
    if action == "drag":
        return f"Dragging something{_in(app)}", f"Dragged something{_in(app)}"
    if action == "drop":
        return f"Dropping a file{_in(app)}", f"Dropped a file{_in(app)}"
    if action == "get_file":
        return f"Taking a copy of a file from the {machine}", f"Took a copy of a file from the {machine}"
    if action == "put_file":
        return f"Saving a file on the {machine}", f"Saved a file on the {machine}"
    if action == "batch":
        steps = args.get("steps")
        n = len(steps) if isinstance(steps, list) else 0
        return f"Doing {n} steps{_in(app)}", f"Did {n} steps{_in(app)}"
    return "Working", "Worked"


# Why an act didn't happen, for the person's pages, by its code. Never the Mac's own
# sentence: that can name what is in a window, or what a step of a batch typed.
_FAILED_WORDS = {
    "not_found": "It didn't find that.", "ambiguous": "More than one thing fitted.",
    "then_failed": "What should have followed didn't.", "no_effect": "Nothing changed.",
    "off": "That control is off.", "between": "The point was on the edge between two buttons.",
    "not_that": "What was at the point wasn't what it was meant for.", "cant": "That can't be done to it.", "needs_window": "The window isn't on screen.",
    "bad_request": "The request made no sense.", "dropped": "Dropped: nobody was waiting for it any more.",
    "look_again": "The window had changed since it was read.", "covered": "Something else was in the way.",
    "needs_pointer": "Only a click reaches it, and the pointer isn't allowed.", "no_permission": "The Mac isn't allowed to picture the screen.",
    "not_ready": "The Mac's reader of pictures was still starting.",
    "stopped": "Refused: the person stopped it.", "locked": "Refused: the screen is locked.",
    "use_browser": "Stopped at a web page, which goes to Captain for Chrome.",
    "unknown_page": "Refused: the page couldn't be told.",
    "others_turn": "Refused: the agent was answering someone else.",
    # Said by Captain for Windows.
    "needs_front": "It needs the window in front, and bringing windows to the front isn't allowed.",
    "focus_moved": "The keyboard went to another window before it was done.",
    "interrupted": "The person used the computer, so it stopped.", "gone": "The window had closed.",
    "no_window": "There was no window to work.", "secret": "Refused: that is a password field.",
    "admin": "Refused: that app runs as administrator.",
}


def _error_said(result: dict | None, conn: _Conn | None = None) -> str:
    if result is None:
        return f"No answer from the {conn.word if conn else 'Mac'}."
    if result.get("timeout"):
        return "It didn't finish in time."
    return _FAILED_WORDS.get(str(result.get("code") or ""), "It didn't work.")


def finish(act: _Act, result: dict | None) -> None:
    """Note an act that ended (``result`` None: it never got an answer)."""
    answered = result if isinstance(result, dict) else {}
    ok = bool(answered.get("ok"))
    # The Mac's own record of it (never typed text): said only for what it did or refused by the person's rules.
    says = one_line(answered.get("says"), 160) if isinstance(answered.get("says"), str) else ""
    row = {"agent": act.agent_name, "slug": act.slug, "did": act.did, "says": says or act.did, "app": act.app,
           "at": datetime.now(UTC).isoformat(), "took_s": round(_now() - act.started, 1), "ok": ok,
           "mac": act.conn.mac}
    if not ok:
        row["error"] = says or _error_said(result, act.conn)
        if isinstance(answered.get("code"), str):
            row["code"] = answered["code"][:40]
    link.keep_recent(_RECENT, act.user_id, row, RECENT_KEEP)


def activity(user_id: str, recent: int = RECENT_KEEP) -> dict:
    """What the person's Mac does for their agents now, and did last (newest first)."""
    now = _now()
    acts = sorted((a for a in _ACTS.values() if a.user_id == str(user_id)), key=lambda a: a.started)
    done = list(reversed(_RECENT.get(str(user_id)) or ()))
    return {
        "now": [{"agent": a.agent_name, "slug": a.slug, "doing": a.doing, "app": a.app,
                 "for_s": int(now - a.started), "mac": a.conn.mac,
                 "paused": bool((a.conn.working or {}).get("paused") and (a.conn.working or {}).get("agent") == a.slug)}
                for a in acts],
        "recent": done[:max(0, recent)],
    }


# ── The Macs that are connected ───────────────────────────────────────


def connections(user_id: str) -> list[_Conn]:
    """The person's Macs that lend their hands now, the one connected longest first
    (an order that doesn't change from one request to the next)."""
    return sorted(link.live(_CONNS, user_id, STALE_S), key=lambda c: c.connected_at)


# (owner, agent) → the Mac (its token's id) that agent's run works on. A run stays on one
# Mac: a ref from a look means nothing on another. Forgotten when the run is over.
_PINNED: dict[tuple[str, str], str] = {}


# The person → the computer (its token's id) they last asked an agent from (browser_clip's screen ask). An agent
# that names no computer works the one its run is on, else this one when its screen isn't locked.
_HEARD: dict[str, str] = {}


def heard_from(user_id: str, token_id: str) -> None:
    """The person asked an agent something from this computer of theirs."""
    if user_id and token_id:
        _HEARD[str(user_id)] = str(token_id)


def _for_agent(owner: str, slug: str) -> list[_Conn]:
    """The person's Macs and PCs in the order this agent tries them: the one its run is on,
    then one whose screen isn't locked, the one the person asked from last first."""
    pinned = _PINNED.get((str(owner), str(slug)))
    heard = _HEARD.get(str(owner))
    return sorted(connections(owner), key=lambda c: (c.token_id != pinned, bool(c.locked), c.token_id != heard))


def named(owner: str, name: str) -> tuple[_Conn | None, str]:
    """The person's connected computer called *name* (its whole name, else a part of it that fits one
    only), or why there is none."""
    conns = connections(owner)
    want = " ".join(str(name or "").split()).casefold()
    whole = [c for c in conns if c.mac.casefold() == want]
    part = whole or [c for c in conns if want and want in c.mac.casefold()]
    if len(part) == 1:
        return part[0], ""
    if not conns:
        return None, ""
    return None, NO_SUCH_MACHINE.format(one_line(name, 80), machines_said(conns))


def machines_said(conns: list[_Conn]) -> str:
    return ", ".join(f"“{c.mac}” ({'Windows PC' if c.pc else 'Mac'})" for c in conns)


def machines(owner: str, slug: str) -> list[dict]:
    """The person's connected computers as an agent is told them, the one it works first."""
    order = _for_agent(owner, slug)
    return [{"name": c.mac, "os": c.os, **({"locked": True} if c.locked else {}),
             **({"this": True} if i == 0 else {})} for i, c in enumerate(order)]


def _pcs_only(owner: str) -> bool:
    """Every computer the person has connected is a PC (none: not known, so a Mac's words)."""
    conns = connections(owner)
    return bool(conns) and all(c.pc for c in conns)


# With a request from a Mac that lends its hands. The capture is of the app that was in front when the person
# asked, and they don't always mean that one: they looked at a game and the keyboard was in a browser, or they
# asked for something to be done in an app that wasn't open at all. An agent that took the capture for the
# subject answered about the wrong window, or asked the person to go to the right one first.
OTHER_APP_NOTE = (
    "The capture shows the app that was in front when this was asked, which is not always the app it is about. "
    "When the request names or needs another app — one that isn't open, or a game, too — go there yourself with "
    "the mac tool: apps lists what is open (all=true: also what is installed), open starts an app by its name, "
    "show with front=true brings an open one forward. Don't ask the person to switch to it or to start it for you. "
    "When it is about the captured window, stay in that window.")


def connected_token_ids(user_id: str) -> set[str]:
    return {c.token_id for c in connections(user_id)}


def _register(conn: _Conn) -> None:
    link.register(_CONNS, _ACTS, conn, limit=MAX_CONNS_PER_USER, what="Mac")


def _unregister(conn: _Conn) -> None:
    link.unregister(_CONNS, _ACTS, conn, what="Mac")


async def drop_token(user_id: str, token_id: str) -> None:
    """A Mac's token was revoked: its socket closes now."""
    for conn in [c for c in _CONNS.get(str(user_id), []) if c.token_id == str(token_id)]:
        _unregister(conn)
        await link.close(conn.ws, 4401, "Disconnected.")


async def _mac_token(raw: str) -> tuple[dict, dict] | None:
    """``(user, token row)`` for a Mac's own unrevoked token, else None."""
    from captain_claw.flight_deck import auth as fd_auth

    raw = str(raw or "").strip()
    if not raw.startswith(fd_auth.PAT_PREFIX):
        return None
    db = get_db()
    row = await db.get_pat_by_hash(hash_token(raw))
    if not row or token_kind(row.get("name")) != "desktop":
        return None
    uid = str(row.get("user_id") or "")
    user = await db.get_user_by_id(uid) if uid else None
    if not user:
        if fd_auth._fd_auth_enabled() or not uid:
            return None
        user = {**fd_auth._LOCAL_USER, "id": uid}
    return user, row


async def _still_valid(conn: _Conn) -> bool:
    """The Mac's token wasn't revoked since it connected."""
    try:
        row = await get_db().get_pat_by_hash(conn.token_hash)
    except Exception:
        return True   # a database hiccup doesn't cut the person off
    return bool(row) and str(row.get("id")) == conn.token_id


def _working(raw: Any) -> dict | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("agent"), str) or not raw.get("agent"):
        return None
    return {"agent": raw["agent"][:80], "app": one_line(raw.get("app"), 40), "paused": bool(raw.get("paused"))}


def _masked(result: dict) -> dict:
    """*result* with keys and tokens masked in what was read on the Mac."""
    from captain_claw import safety_guard

    found: list = []

    def walk(value: Any, depth: int = 0) -> Any:
        if isinstance(value, str):
            text, hits = safety_guard.mask_secrets(value)
            found.extend(hits)
            return text
        if depth < 6 and isinstance(value, dict):
            return {k: walk(v, depth + 1) for k, v in value.items()}
        if depth < 6 and isinstance(value, list):
            return [walk(v, depth + 1) for v in value]
        return value

    for key in ("content", "data", "error", "page", "url"):
        if key in result:
            result[key] = walk(result[key])
    if found:
        result["masked"] = len(found)
    return result


def _clean_result(msg: dict) -> dict:
    """What the agent gets from the Mac's answer — bounded, known keys only,
    keys and tokens masked."""
    out = link.clean_result(msg, content_limit=MAX_CONTENT_CHARS, data_limit=MAX_CONTENT_CHARS,
                            image_limit=MAX_IMAGE_CHARS, failed="The Mac couldn't do that.")
    if isinstance(msg.get("code"), str) and msg["code"]:
        out["code"] = msg["code"][:40]
    if isinstance(msg.get("says"), str) and msg["says"]:
        out["says"] = one_line(msg["says"], 200)
    # A file the Mac gives the agent: as it is (its bytes are the person's file, not words to mask).
    file = msg.get("file")
    if isinstance(file, str) and file and len(file) <= MAX_FILE_CHARS:
        out["file"] = file
        out["file_name"] = one_line(msg.get("file_name") or "file", 255)
    if not out["ok"] and "error" not in msg and isinstance(out.get("content"), str) and out["content"]:
        out["error"] = link.clip_text(out["content"], 4000)   # the Mac says why in its content
    return _masked(out)


# ── The app's socket ──────────────────────────────────────────────────


@router.websocket("/ws")
async def desk_ws(ws: WebSocket) -> None:
    """One Mac (or PC) lending itself to the person's agents. The first message says
    who it is: ``{"type": "hello", "token", "machine", "os", "version", "stopped"}``. An older Mac app
    says ``mac`` for its name and no ``os``."""
    first = await link.read_hello(ws, HELLO_WAIT_S)
    if first is None:
        return
    found = await _mac_token(str(first.get("token") or ""))
    if found is None:
        await link.deny(ws, "This computer isn't connected to Flight Deck.")
        return
    user, row = found
    prefix = "Desktop · "
    named = str(row.get("name") or "")
    conn = _Conn(ws=ws, user_id=str(user["id"]), token_id=str(row["id"]),
                 token_hash=str(row.get("token_hash") or ""),
                 mac=one_line(first.get("machine") or first.get("mac")
                              or (named[len(prefix):] if named.startswith(prefix) else "") or "Mac", 80),
                 version=one_line(first.get("version"), 20))
    conn.stopped = link.stopped_list(first.get("stopped"))
    conn.working = _working(first.get("working"))
    conn.locked = bool(first.get("locked"))
    conn.away = bool(first.get("away"))
    conn.knows_away = "away" in first
    conn.knows_files = first.get("files") is True
    _register(conn)
    log.info("Mac hands connected: user=%s mac=%s", conn.user_id, conn.mac)
    app_note: dict = {}
    with contextlib.suppress(Exception):   # the app's version: kept for Connections, answered with the deck's
        from captain_claw.flight_deck import browser_clip

        browser_clip.note_os(conn.token_id, first.get("os"))
        conn.os = browser_clip.token_os(conn.token_id)
        browser_clip.note_version(conn.token_id, conn.version)
        app_note = (browser_clip.mac_app_note(conn.version) if conn.os == "mac"
                    else browser_clip.win_app_note(conn.version) if conn.os == "windows" else {})
    try:
        # "live": this deck takes a live view's pictures (mac_stream.py); a Mac sends none to a deck that doesn't say so.
        await conn.send({"type": "welcome", "protocol": PROTOCOL, "away": True, "live": True, "app": app_note,
                         "user": str(user.get("display_name") or user.get("email") or "")})
        while True:
            raw = await ws.receive_text()
            conn.last_seen = _now()
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            kind = msg.get("type")
            if kind == "ping":
                await conn.send({"type": "pong"})
            elif kind == "stopped":
                conn.stopped = link.stopped_list(msg.get("agents"))
            elif kind == "state":
                conn.working = _working(msg.get("working"))
                if "locked" in msg:
                    conn.locked = bool(msg.get("locked"))
                if "away" in msg:
                    conn.away = bool(msg.get("away"))
                    conn.knows_away = True
                    if not conn.away:
                        with contextlib.suppress(Exception):
                            await mac_away.dropped(conn, away_only=True)
            elif kind == "frame":
                # Live view: a picture of the window an agent is working (mac_stream.py).
                await mac_stream.on_frame(conn, msg)
            elif kind in ("ask", "ask_over"):
                # Away mode (or a PC used through a remote connection): the question also goes to
                # its person, wherever they are.
                # Nothing in it may end the Mac's connection.
                try:
                    await (mac_away.asked if kind == "ask" else mac_away.over)(conn, msg)
                except Exception:
                    log.warning("A Mac's question couldn't be handled", exc_info=True)
            elif kind == "result":
                act = _ACTS.get(str(msg.get("id") or ""))
                if act is not None and act.conn is conn and not act.future.done():
                    raw = msg.get("data") if isinstance(msg.get("data"), dict) else {}
                    if msg.get("code") == "use_browser":
                        act.page = raw["url"] if isinstance(raw.get("url"), str) else ""
                        act.bundle = raw["bundle"][:80] if isinstance(raw.get("bundle"), str) else ""
                    act.future.set_result(_clean_result(msg))
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception:
        log.warning("Mac hands socket failed", exc_info=True)
    finally:
        _unregister(conn)
        await mac_away.dropped(conn)
        log.info("Mac hands disconnected: user=%s mac=%s", conn.user_id, conn.mac)


# ── The agent's calls ─────────────────────────────────────────────────


def _others_turn(owner: str, slug: str) -> bool:
    """Is *slug* answering anyone but its owner right now — a shared agent's
    member or a public page's visitor? A turn's grant is open for it then."""
    from captain_claw.flight_deck import speaker_grants
    from captain_claw.flight_deck.agent_sharing import parse_ref

    for grant in speaker_grants.open_grants():
        if grant.owner != owner:
            continue
        try:
            _runtime, its_slug, _instance = parse_ref(grant.agent_ref)
        except ValueError:
            continue
        if its_slug == slug:
            return True
    return False


def _owner_of(request: Request) -> tuple[str, str]:
    """``(person, agent slug)``: the calling agent's owner, from Flight Deck's
    records. Never a member's or a visitor's turn."""
    from captain_claw.flight_deck import speaker_grants
    from captain_claw.flight_deck.agent_identity import require_agent_caller
    from captain_claw.flight_deck.auth import _fd_auth_enabled

    if speaker_grants.member_request(request):
        raise HTTPException(403, MEMBER_REFUSED)
    caller = require_agent_caller(request, what="the person's Mac")
    owner = caller.owner or ("" if _fd_auth_enabled() else "local")
    if not owner:
        raise HTTPException(403, "This agent has no owner on record, so it has no Mac to use.")
    return owner, caller.slug


class FileBody(BaseModel):
    """A file of the agent's for the Mac (put_file), as base64."""
    name: str = Field("", max_length=255)
    data: str = Field(..., min_length=1, max_length=MAX_FILE_CHARS)


class ActBody(BaseModel):
    action: str = Field(..., pattern=r"^[a-z_]{1,40}$")
    args: dict[str, Any] = Field(default_factory=dict)
    wait: float = Field(ACT_WAIT_DEFAULT, ge=1, le=ACT_WAIT_MAX)
    file: FileBody | None = None
    # Said by the agent's ``mac`` tool, not by the model: this agent has the ``browser``
    # tool, so a web page can be handed to it. Without it the Mac works browser windows itself.
    browser_tool: bool = False
    # Said by the tool as well: where the agent's turn came from (a turn source). A turn that
    # didn't start at a computer uses the Mac only while away mode is on there.
    origin: str = Field("", max_length=60)
    # Said by the tool for a plain shot of the whole window: what a live view of it last saw may stand in
    # for the picture, when that is fresh (mac_stream.instead_of_shot).
    or_live: bool = False
    # The agent's own word: which of the person's computers, by its name (``apps`` says them). The run stays
    # on it after. None named: the one the run is on, else the one the person asked from last.
    on: str = Field("", max_length=80)


async def _set_up(owner: str) -> bool:
    try:
        rows = await get_db().list_pats(owner)
    except Exception:
        return True
    return any(token_kind(r.get("name")) == "desktop" for r in rows)


async def _none_connected(owner: str) -> str:
    """Why no computer of the person's answers, in the words of the ones they set up."""
    try:
        rows = [r for r in await get_db().list_pats(owner) if token_kind(r.get("name")) == "desktop"]
    except Exception:
        return NO_MAC
    if not rows:
        return NOT_SET_UP
    from captain_claw.flight_deck import browser_clip

    kinds = {browser_clip.token_os(str(r.get("id") or "")) for r in rows}
    return NO_PC if kinds == {"windows"} else NO_MACHINE if "windows" in kinds else NO_MAC


@agent_router.get("/status")
async def agent_status(request: Request) -> dict:
    owner, slug = _owner_of(request)
    conns = _for_agent(owner, slug)
    return {"connected": bool(conns), "macs": [c.view() for c in conns], "set_up": await _set_up(owner),
            "stopped": any(slug in c.stopped for c in conns[:1]),
            "others_turn": _others_turn(owner, slug)}


def _refusal(action: str, args: dict) -> str:
    """Why this request never goes to a Mac ("" when it may)."""
    if action not in ACTIONS:
        return (f"“{action}” isn't something to ask of a Mac or a PC. What can be asked: "
                + ", ".join(sorted(ACTIONS)) + ".")
    if action == "batch":
        steps = args.get("steps")
        if not isinstance(steps, list) or not steps:
            return "A batch needs its steps."
        if len(steps) > MAX_BATCH_STEPS:
            return f"A batch holds at most {MAX_BATCH_STEPS} steps."
        steps_can_be = ACTIONS - {"batch"} - FILE_ACTS
        for step in steps:
            if not isinstance(step, dict) or step.get("action") not in steps_can_be:
                return "Each step of a batch is one of: " + ", ".join(sorted(steps_can_be)) + "."
    return ""


class QuickBody(BaseModel):
    """A part of the agent's turn that is a plain run of steps, for the quick way (mac_turbo.py)."""
    goal: str = Field(..., min_length=1, max_length=4000)
    app: str = Field("", max_length=200)
    window: str = Field("", max_length=300)
    origin: str = Field("", max_length=60)


@agent_router.post("/quick")
async def agent_quick(body: QuickBody, request: Request) -> dict:
    """Work *goal* on the person's Mac in the quick loop and answer with what was done. Every step in it
    is this agent's own request to the Mac (:func:`act_for`), so nothing is allowed that an act isn't.
    Only while the person has Turbo on."""
    from captain_claw.flight_deck import mac_turbo

    owner, slug = _owner_of(request)
    return await mac_turbo.part_for(owner, slug, body.goal, app=body.app, window=body.window, origin=body.origin)


class LiveBody(BaseModel):
    """The live view of the window the agent is working (mac_stream.py): what its last pictures showed."""
    watch: float = Field(0, ge=0, le=mac_stream.MAX_WATCH_S)


@agent_router.post("/live")
async def agent_live(body: LiveBody, request: Request) -> dict:
    """What the last pictures of the agent's window showed, oldest first; after *watch* seconds, when asked."""
    owner, slug = _owner_of(request)
    return await mac_stream.told_for(owner, slug, body.watch)


@agent_router.post("/act")
async def agent_act(body: ActBody, request: Request) -> dict:
    """Do one thing on the person's Mac and answer with what happened."""
    owner, slug = _owner_of(request)
    if body.action == "shot" and body.or_live and not _others_turn(owner, slug):
        instead = await mac_stream.instead_of_shot(owner, slug, body.args)
        if instead is not None:
            return instead
    result = await act_for(owner, slug, body)
    mac_stream.noted(owner, slug, body.action, body.args, result)
    if isinstance(result, dict) and body.action != "apps" and mac_stream.live(owner, slug):
        result["live"] = True             # the tool says once that the window can be followed without a shot
    return result


async def act_for(owner: str, slug: str, body: ActBody) -> dict:
    """One request of *slug*'s to its owner's Mac, under every rule here and there. *owner* and
    *slug* are Flight Deck's own word (the caller's record, or the person's own signed-in request)."""
    if _others_turn(owner, slug):
        return {"ok": False, "refused": True, "code": "others_turn",
                "error": OTHERS_TURN_PC if _pcs_only(owner) else OTHERS_TURN}
    why = _refusal(body.action, body.args)
    if not why and body.action == "put_file" and body.file is None:
        why = "put_file needs the file it is to save."
    if why:
        return {"ok": False, "refused": True, "code": "bad_request", "error": why}
    try:
        size = len(json.dumps(body.args, ensure_ascii=False))
    except (TypeError, ValueError):
        raise HTTPException(422, "The arguments aren't plain data.") from None
    if size > MAX_ARGS_BYTES:
        raise HTTPException(413, "The arguments are too large.")
    conn = None
    cands = _for_agent(owner, slug)
    if body.on.strip():
        chosen, why = named(owner, body.on)
        if why:
            return {"ok": False, "refused": True, "code": "no_such_machine", "error": why}
        cands = [chosen] if chosen is not None else []
    for cand in cands:
        if await _still_valid(cand):
            conn = cand
            _PINNED[(owner, slug)] = cand.token_id
            break
        cand.closed = True
        await link.close(cand.ws, 4401, "Disconnected.")
    if conn is None:
        return {"ok": False, "no_mac": True, "code": "no_mac", "error": await _none_connected(owner)}
    pc = {"os": conn.os} if conn.pc else {}        # a PC's answers say so, its refusals here too
    if slug in conn.stopped:
        return {"ok": False, "stopped": True, "code": "stopped", "error": STOPPED_PC if conn.pc else STOPPED, **pc}
    came_from = mac_away.remote_word(body.origin)
    if came_from and not conn.away:
        if conn.pc:
            words = AWAY_OFF_PC if conn.knows_away else AWAY_PC
        else:
            words = AWAY_OFF if conn.knows_away else AWAY_UNKNOWN
        return {"ok": False, "refused": True, "code": "away_off", "error": words.format(came_from), **pc}
    if body.action in FILE_ACTS and not conn.knows_files:
        # Not sent at all: an app that never heard of files would be handed one it can't take.
        return {"ok": False, "refused": True, "code": "old_mac", "error": PC_FILES if conn.pc else OLD_MAC_FILES, **pc}
    if sum(1 for a in _ACTS.values() if a.conn is conn) >= MAX_ACTS_PER_CONN:
        return {"ok": False, "code": "busy",
                "error": f"The {conn.word} is busy with other requests; try again in a moment.", **pc}
    from captain_claw.flight_deck.agent_names import display_name

    name = await display_name(slug, owner) or slug or "Agent"
    started = _now()
    hand = body.browser_tool and _browser_lent(owner, slug)
    answered, page = await _ask_mac(conn, owner, slug, name, body, _web_word(owner, slug) if hand else None, body.wait)
    for _ in range(2):          # the window may show another page by the time it is asked again
        if not hand or not isinstance(answered, dict) or answered.get("code") != "use_browser":
            break
        url = _page_url(page[0])
        left = body.wait - (_now() - started)
        took = (await _take_page(owner, slug, url, page[1], read=body.action == "look", budget_s=left - 8)
                if url and left > 12 else None)
        if took is not None and took["state"] in ("taken", "stopped"):
            return _handed(body, answered, took, url, conn)
        if _steps_done(body, answered):
            # Earlier steps ran: sending the batch again, in whatever way, would do them twice.
            return _stopped_midway(answered, conn)
        if took is not None and took["state"] == "unsure":
            return {"ok": False, "code": "look_again", "mac": conn.mac,
                    "error": "That window shows a web page, and Captain for Chrome didn't say in time whether its "
                             "browser shows it too. Nothing was done. Look at the window again."}
        left = body.wait - (_now() - started)
        if took is None:
            # No address to ask about, or no time left to ask: the Mac does it, as it would with no word of ours.
            answered, page = await _ask_mac(conn, owner, slug, name, body, None, max(left, 5.0))
            break
        _keep_web(owner, slug, url)
        answered, page = await _ask_mac(conn, owner, slug, name, body, _web_word(owner, slug), max(left, 5.0))
    if answered is None:
        return {"ok": False, "code": "unreachable", "error": f"Couldn't reach the {conn.word}; the app may have just closed."}
    if answered.get("code") == "use_browser":
        # Twice a page that isn't the one just asked about: the window is changing under the agent.
        return {"ok": False, "code": "look_again", "mac": conn.mac,
                "error": "That window went to another page while it was being asked about. Look at it again."}
    out = {k: v for k, v in answered.items() if k != "says"}
    out["mac"] = conn.mac
    if conn.pc:
        out["os"] = conn.os                 # none said: a Mac's, as it always was
    if body.action == "apps" and len(connections(owner)) > 1:
        out["machines"] = machines(owner, slug)
    return out


async def _ask_mac(conn: _Conn, owner: str, slug: str, name: str, body: ActBody, web: dict | None,
                   wait: float) -> tuple[dict | None, tuple[str, str]]:
    """One request to the Mac and its answer (None: it couldn't be sent), noted
    for the person's Activity — unless the Mac answers that the window is a
    web page for the browser and did nothing before that: that is no act of
    the Mac's, done or failed. With the answer: the page's address and the
    browser's bundle id as the Mac sent them (the answer's own copy is masked)."""
    act = _Act(id="ma_" + secrets.token_hex(10), user_id=owner, slug=slug, agent_name=name,
               action=body.action, conn=conn, future=asyncio.get_running_loop().create_future(),
               app=app_said(body.args))
    act.doing, act.did = act_words(body.action, body.args, conn.pc)
    _ACTS[act.id] = act
    message = {"type": "act", "id": act.id, "agent": {"slug": slug, "name": name},
               "action": body.action, "args": body.args, "wait": wait}
    if web:
        message["web"] = web
    if body.action == "put_file" and body.file is not None:
        # Beside the agent's arguments, never in them: the Mac saves it in the one folder the person chose.
        message["file"] = {"name": one_line(body.file.name, 255), "data": body.file.data}
    came_from = mac_away.remote_word(body.origin)
    if came_from:
        message["from"] = came_from      # the Mac refuses it unless away mode is on there
    result: dict | None = None
    try:
        result = await link.round_trip(
            conn, act, message, wait,
            timed_out=f"The Mac didn't finish in {int(wait)} s (it may be waiting for the person to answer "
                      "a question there). Look at the window to see where it is before trying again.")
        return result, (act.page, act.bundle)
    finally:
        _ACTS.pop(act.id, None)
        if not (isinstance(result, dict) and result.get("code") == "use_browser" and not _steps_done(body, result)):
            finish(act, result)


# ── A web page goes to Captain for Chrome ─────────────────────────────


def _browser_lent(owner: str, slug: str) -> bool:
    from captain_claw.flight_deck import browser_hands

    return browser_hands.lent_to(owner, slug)


async def _take_page(owner: str, slug: str, url: str, bundle: str, *, read: bool, budget_s: float) -> dict:
    from captain_claw.flight_deck import browser_hands

    return await browser_hands.take_page(owner, slug, url, bundle=bundle, read=read, budget_s=budget_s)


def _web_word(owner: str, slug: str) -> dict:
    """What rides beside an agent's request: hand a web page over, except the
    pages the extension's browsers were just found not to show."""
    kept = _WEB_KEPT.get((owner, slug)) or {}
    fresh = {url: at for url, at in kept.items() if _now() - at < WEB_KEEP_S}
    if fresh:
        _WEB_KEPT[(owner, slug)] = fresh
    else:
        _WEB_KEPT.pop((owner, slug), None)
    return {"hand": True, "keep": sorted(fresh, key=fresh.get)[-8:]}


def _keep_web(owner: str, slug: str, url: str) -> None:
    kept = _WEB_KEPT.setdefault((owner, slug), {})
    kept[url] = _now()
    for old in sorted(kept, key=kept.get)[:-8]:
        del kept[old]


def _page_url(url: str) -> str:
    """The address the Mac says the window shows — a web address, or nothing."""
    if not isinstance(url, str) or len(url) > MAX_URL_CHARS:
        return ""
    return url if url.lower().startswith(("http://", "https://")) else ""


def _steps_done(body: ActBody, answered: dict) -> int:
    """How many steps of a batch ran before the one that met the web page."""
    if body.action != "batch":
        return 0
    data = answered.get("data") if isinstance(answered.get("data"), dict) else {}
    try:
        return max(int(data.get("done") or 0), 0)
    except (TypeError, ValueError):
        return 0


def _where(body: ActBody, answered: dict) -> str:
    data = answered.get("data") if isinstance(answered.get("data"), dict) else {}
    app = one_line(data.get("in_app"), 40) if isinstance(data.get("in_app"), str) else ""
    return app or app_said(body.args) or "browser"


# "Chrome" alone reads as the app on the Mac, which a model then asks this tool for.
_NOT_HERE = ("This tool doesn't work web pages, in any browser's window: your browser tool does (another tool of "
             "yours, not an app on the Mac).")


def _handed(body: ActBody, answered: dict, took: dict, url: str, conn: _Conn) -> dict:
    """The agent's answer when the page went to Captain for Chrome (or the
    person stopped the agent there)."""
    done = _steps_done(body, answered)
    if took["state"] == "stopped":
        # Not the Mac's "stopped": the person stopped the agent in their browser, so only web pages are closed to it.
        ran = f" The batch stopped at step {done + 1}: steps 1 to {done} were done, the rest were not." if done else ""
        out = {"ok": False, "code": "stopped_in_browser", "mac": conn.mac,
               "error": f"That {_where(body, answered)} window shows a web page, and nothing {'more ' if done else ''}was "
                        f"done there.{ran} " + str(took.get("error") or "")
                        + " Windows that show no web page are still yours to work on the Mac."}
        if body.action == "batch" and isinstance(answered.get("data"), dict):
            out["data"] = {"steps": answered["data"].get("steps"), "done": done}
        return _masked(out)
    tab = took.get("tab")
    tab_said = f"tab {tab}" if isinstance(tab, int) else "your current tab"
    through = f"through Captain for Chrome, in the person's {took.get('browser') or 'browser'}"
    where = (f"The page is open for it in a tab of your own ({tab_said}, {through}), at the same address and signed in "
             "as them" if took.get("opened") else
             f"A tab of your own already shows the page ({tab_said}, {through})")
    lost = (" Their own tab is left as it is: what they had typed or opened on their page is not in yours."
            if took.get("opened") else "")
    out: dict[str, Any] = {"ok": False, "code": "use_browser", "handed": True, "url": url, "mac": conn.mac,
                           "browser": str(took.get("browser") or "")}
    if isinstance(tab, int):
        out["tab"] = tab
    first = f"That {_where(body, answered)} window shows a web page: {url}\n"
    if body.action == "look":
        out["ok"] = True
        out["content"] = (first + f"{_NOT_HERE} {where}.{lost} Go on with the browser tool "
                          "(target=\"chrome\": read_page, find, click, type, …), not with this one.")
        if took.get("page"):
            out["page"] = link.clip_text(took["page"], MAX_CONTENT_CHARS)
        return _masked(out)
    what = ("Nothing was read" if body.action in READS else
            f"The batch stopped at step {done + 1}: steps 1 to {done} were done, the rest were not" if done else
            "Nothing was done")
    out["error"] = (first + f"{what} on the Mac. {_NOT_HERE} {where}.{lost} Do it with the browser tool "
                    "(target=\"chrome\"): read_page first, its refs are not this tool's. Asking this tool again, "
                    "for this window or the browser's, gets the same answer.")
    if body.action == "batch" and isinstance(answered.get("data"), dict):
        out["data"] = {"steps": answered["data"].get("steps"), "done": done}
        if isinstance(answered.get("content"), str):
            out["content"] = answered["content"]
    return _masked(out)


def _stopped_midway(answered: dict, conn: _Conn) -> dict:
    """A batch whose earlier steps ran, then met a web page the Mac is to work
    itself: sending the whole batch again would do those steps twice."""
    data = answered.get("data") if isinstance(answered.get("data"), dict) else {}
    done = int(data.get("done") or 0)
    out = {k: v for k, v in answered.items() if k not in ("says", "error", "code")}
    out.update({"ok": False, "code": "look_again", "mac": conn.mac,
                "error": f"The batch stopped at step {done + 1}: steps 1 to {done} were done, and the next one is in a "
                         "window that shows a web page, which starts a batch of its own. Send the steps that are left "
                         "again, without the ones already done."})
    return out


@agent_router.post("/turn-over")
async def agent_turn_over(request: Request) -> dict:
    """The agent's run is over: the Mac hears it, takes the frame off the
    window it worked and forgets the apps it was let use "only now"."""
    return {"ok": True, "macs": await turn_over_for(*_owner_of(request))}


async def turn_over_for(owner: str, slug: str) -> int:
    """Tell the person's Macs that *slug*'s run is over; how many heard it."""
    _PINNED.pop((owner, slug), None)
    mac_stream.forget(owner, slug)        # what its window showed is forgotten with the run
    told = 0
    for conn in connections(owner):
        try:
            await conn.send({"type": "turn_over", "agent": {"slug": slug}})
            told += 1
        except Exception:
            pass
    return told


# ── The person's own pages ────────────────────────────────────────────


@owner_router.get("/activity")
async def mac_activity(user: dict = Depends(get_current_user), recent: int | None = None):
    """Captain for Mac for the person's pages: whether a Mac of theirs is
    connected for agents, what it does for them now, and what it did last.

    ``state``: ``connected`` (a Mac of theirs lends its hands now), ``offline``
    (one is paired, but none lends its hands — the app is closed, or the
    switch is off there) or ``not_set_up``."""
    uid = str(user["id"])
    live = connections(uid)
    macs = [{"id": c.token_id, "name": c.mac, "os": c.os, "version": c.version, "connected_s": int(_now() - c.connected_at),
             "stopped": list(c.stopped), "working": c.working, "locked": c.locked, "away": c.away} for c in live]
    state = "connected" if live else "offline" if await _set_up(uid) else "not_set_up"
    keep = RECENT_KEEP if recent is None else max(0, min(int(recent), RECENT_KEEP))
    return {"state": state, "macs": macs, **activity(uid, keep)}


class AwayOffBody(BaseModel):
    mac: str = Field("", max_length=80)       # a Mac's id; "": every Mac of theirs


@owner_router.post("/away-off")
async def mac_away_off(body: AwayOffBody, user: dict = Depends(get_current_user)) -> dict:
    """Turn away mode off on the person's Mac, from Flight Deck. Off only: it is
    turned on at the Mac, by the person there."""
    told = 0
    for conn in connections(str(user["id"])):
        if body.mac and conn.token_id != body.mac:
            continue
        try:
            await conn.send({"type": "away_off"})
            told += 1
        except Exception:
            continue
        conn.away = False            # until the Mac says its own
        await mac_away.dropped(conn, away_only=True)
    return {"ok": True, "macs": told}


class StopBody(BaseModel):
    agent: str = Field("", max_length=80)     # an agent's slug; "": every agent working there
    mac: str = Field("", max_length=80)       # a Mac's id; "": every Mac of theirs


@owner_router.post("/stop")
async def mac_stop(body: StopBody, user: dict = Depends(get_current_user)) -> dict:
    """Stop an agent on the person's Mac, from Flight Deck. The Mac holds it
    stopped until the person lets it again there."""
    uid = str(user["id"])
    told = 0
    for conn in connections(uid):
        if body.mac and conn.token_id != body.mac:
            continue
        try:
            await conn.send({"type": "stop", "agent": body.agent})
            told += 1
        except Exception:
            continue
        if body.agent and body.agent not in conn.stopped:
            conn.stopped = (*conn.stopped, body.agent)   # until the Mac says its own list
        # Its requests in flight get their answer now, not when they time out.
        for act in list(_ACTS.values()):
            if act.conn is conn and (not body.agent or act.slug == body.agent) and not act.future.done():
                act.future.set_result({"ok": False, "stopped": True, "code": "stopped",
                                       "error": STOPPED_PC if conn.pc else STOPPED})
    return {"ok": True, "macs": told}
