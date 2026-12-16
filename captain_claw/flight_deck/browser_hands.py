"""Browser hands — an agent's ``browser`` tool working in the person's own Chrome.

Captain for Chrome (``browser-extension/chrome``) can lend the browser it runs
in to the person's agents. With **Agents can use this browser** on in its
settings, its service worker keeps a socket open here (``/fd/clip/hands/ws``)
and runs what an agent asks — open a tab, read the page, click, type, take a
screenshot — in the tabs of that agent's own tab group, signed in as the
person, while they watch:

  agent (``browser`` tool, ``target="chrome"``)
      POST /fd/browser-hands/agent/act  {action, args}
  → Flight Deck picks that agent's owner's browser (one where this deck is
    the deck in use, then the one they used last)
      {"type": "act", id, agent: {slug, name}, action, args}   over the socket
  ← {"type": "result", id, ok, content, image?, data?, error?}
  → the agent gets the result (a screenshot as a base64 JPEG)

Files the browser fetches for an agent (``download``, ``save_page``) don't ride
the socket: the extension posts them to ``/fd/clip/hands/files/<act id>`` and
Flight Deck keeps them in the person's **Web clips** folder
(``vfs:web-clips/<day>-<site>-<agent>-browser/``), which every agent of
theirs reads through ``vfs:``; the act's answer lists the paths.

**An agent's own Chrome.** An agent can pair Captain for Chrome in its OWN
headless browser (the browser tool's ``extension_connect``): it asks here
(``/connect``), the person approves in Flight Deck, and the agent gets a token
of a kind of its own (``cc_ab_…``, kept in ``agent-browsers.json``, never a
personal access token) that only this socket and the act's file uploads take
— for that agent's acts alone. An agent's ``target="chrome"`` acts go to the
person's own Chrome first, and to its own browser only when theirs isn't
connected; other agents never land there. Connections → Browser lists it and
can disconnect it.

Who may use it: only the person's own agents. The caller is resolved from
Flight Deck's own records (``require_agent_caller``) and its owner is the
person whose browser is used. A shared agent's member turns never reach the
browser tool (the speaker allowlist leaves it out) and these routes aren't
grant-aware (the grant guard refuses member markers here), so a member can't
drive the owner's browser either. Only a browser's own token
(``Browser · …``, still unrevoked) may offer a browser. The extension keeps an
agent to its own tab group and refuses Flight Deck's own address and pages
that aren't on the web; the person can stop any agent from the panel.

**A public page's visitor's Chrome** (plan §5.6d). A visitor who connected
Captain for Chrome to an agent's public page (``visitor_browsers``) can let
that agent use it: the extension opens this socket with the page's visitor
token (``cc_vb_…``). Its sockets are kept apart from every account's
(``guest:<id>``, with the page's agent) and lend hands only — never searches
or page reads. The agent reaches them only during that visitor's own turns:
``/act``, ``/status`` and ``/turn-over`` are grant-aware (``GRANT_AWARE``), and
with the turn's grant Flight Deck uses that guest's browsers on that page's
agent alone, re-checking the token, page and code at every act (and on the
socket's pings, once a minute: ``VISITOR_RECHECK_S``), and refusing
what a visitor's browser never does (``VISITOR_ACTIONS``). Without a grant —
the owner's own turns — they're never reached; a shared agent's member gets
nothing.

**Searches.** The same socket can carry the agents' web searches
(``browser_search.py``) — opened for that alone when the person allowed it in
the panel but didn't lend the browser's hands. The hello says which: ``hands``
(absent = yes; extensions before 0.6 connect only for that) and ``search``
(the engines it serves). A browser that doesn't lend its hands never gets an
act.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from captain_claw.flight_deck import browser_waits as waits
from captain_claw.flight_deck import hands_link as link
from captain_claw.flight_deck import mac_away
from captain_claw.flight_deck import person_asks as asks
from captain_claw.flight_deck.auth import get_db, get_mcp_user, hash_token
from captain_claw.flight_deck.browser_clip import (
    CLIP_PROJECT,
    MAX_FILE_BYTES,
    _clip_root,
    _new_folder,
    _read_part,
    _write,
    clip_folder_name,
    get_clip_user,
    human_size,
    one_line,
    safe_file_name,
    token_kind,
    unique_name,
)
from captain_claw.flight_deck.browser_fetch import FetchBody, fetch_in_browser, fetch_mode
from captain_claw.flight_deck.browser_search import SearchBody, search_in_browser, search_pick

log = logging.getLogger(__name__)

# The extension's side (its origin may reach /fd/clip/: origin_guard.extension_route).
router = APIRouter(prefix="/fd/clip/hands", tags=["browser-hands"])
# The agent's side (require_agent_caller: never a browser).
agent_router = APIRouter(prefix="/fd/browser-hands/agent", tags=["browser-hands"])

PROTOCOL = 1
HELLO_WAIT_S = 10.0          # the extension says who it is this soon, or goes
STALE_S = 75.0               # a browser silent this long is gone (it pings every 20 s)
VISITOR_RECHECK_S = 60.0     # a visitor's browser: its code and page re-checked this often, on its pings
ACT_WAIT_DEFAULT = 40.0
ACT_WAIT_MAX = 55.0          # under the browser tool's own 60 s
MAX_CONNS_PER_USER = 8
MAX_ACTS_PER_CONN = 24
MAX_ARGS_BYTES = 24 * 1024 * 1024   # an upload_file's bytes ride the args
MAX_CONTENT_CHARS = 400_000
MAX_IMAGE_CHARS = 12_000_000        # base64 JPEG
MAX_ACT_FILES = 40
MAX_ACT_BYTES = 150 * 1024 * 1024

NO_BROWSER = (
    "The person's Chrome isn't connected for agents. Ask them to open Captain for Chrome → "
    "Settings and turn on “Agents can use this browser” (the extension must be connected to "
    "this Flight Deck). Until then use the headless browser (target=\"headless\") or web_fetch — or "
    "connect your own: browser(action=\"extension_connect\") pairs Captain for Chrome in your headless "
    "browser (the person approves it), and target=\"chrome\" then runs there while theirs is away."
)
VISITOR_NO_BROWSER = (
    "This visitor's Chrome isn't open to you. They can let you use it: in Captain for Chrome (0.13 or "
    "later), connected to this page, turn on “Let {agent} use this browser” — then try again. Or they open the "
    "page in their Chrome and send it to you from Captain's side panel. Ask them once (ask_user); if they'd "
    "rather not, say you couldn't get the page and why."
)
# What a public page's agent may do in its visitor's Chrome (plan §5.6d): no
# scripts, no console or network logs (they read the visitor's session), no
# files fetched (they'd land in the owner's Web clips) or sent from the agent's
# computer, no resizing. The agent's speaker rules and the extension refuse the
# rest too; this is the guard that counts (an older extension has no list).
VISITOR_ACTIONS = frozenset({
    "status", "release", "navigate", "back", "forward", "tabs", "tab_new", "tab_select", "tab_close",
    "screenshot", "zoom", "read_page", "find", "page_text", "read",
    "click", "double_click", "right_click", "triple_click", "hover", "drag",
    "scroll", "scroll_to", "type", "press_key", "form_input",
})
VISITOR_REFUSED = ("“{action}” isn't something you can do in a visitor's Chrome: there you open, read and "
                   "work on pages in your own tabs — no scripts, logs, downloads or uploads.")
MEMBER_REFUSED = "Not available during a shared-agent member's turn"
# Asked by Flight Deck itself (a web page handed over from the person's Mac —
# :func:`take_page`), never by an agent: it would tell an agent whether the
# person has a given address open.
DECK_ONLY = frozenset({"take_page"})
TAKES_PAGES_FROM = "0.14.0"  # Captain for Chrome answers ``take_page`` from this version on
TAKE_WAIT_S = 40.0           # the page opens in the agent's tab (a slow one is still loading after 30 s)
READ_WAIT_S = 12.0           # … and is read there for a ``look``
GUEST_PREFIX = "guest:"        # a visitor's sockets: _CONNS key "guest:<guest id>"
# The agent's calls that act for the visitor whose turn it is (speaker_grants
# GRANT_AWARE_PATHS and GUEST_GRANT_PATHS hold them too; a test keeps them so).
GRANT_AWARE = frozenset({"/fd/browser-hands/agent/act", "/fd/browser-hands/agent/status",
                         "/fd/browser-hands/agent/turn-over"})
AGENT_TOKEN_PREFIX = "cc_ab_"
AGENT_BROWSERS_FILE = "agent-browsers.json"
CONNECT_WAIT_S = 600.0
MINTED_KEEP_S = 600.0


_now = link.now


@dataclass(eq=False)
class _Conn:
    ws: WebSocket
    user_id: str
    token_id: str
    token_hash: str
    browser: str
    version: str
    connected_at: float = field(default_factory=_now)
    last_seen: float = field(default_factory=_now)
    focused_at: float = 0.0     # the person was last at this browser (window focus)
    primary: bool = False       # this deck is the one in use in that browser's panel
    stopped: tuple[str, ...] = ()   # agents the person stopped in the panel
    agent_slug: str = ""        # an agent's own (headless) browser: only that agent uses it
    guest_id: str = ""          # a public page's visitor's browser (plan §5.6d) …
    agent_ref: str = ""         # … lent to that page's agent alone
    checked_at: float = field(default_factory=_now)   # a visitor's: last re-checked (VISITOR_RECHECK_S)
    hands: bool = True          # lent to the agents' browser tool (older extensions connect only then)
    search_engines: tuple[str, ...] = ()   # engines it runs web searches on (browser_search.py)
    reads_pages: bool = False   # it reads pages for web_fetch (browser_fetch.py)
    closed: bool = False
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send(self, msg: dict) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    @property
    def visitor(self) -> bool:
        return bool(self.guest_id)

    def view(self) -> dict:
        return {"browser": self.browser, "version": self.version, "own_of": self.agent_slug,
                "connected_s": int(_now() - self.connected_at), "token_id": self.token_id,
                "searches": list(self.search_engines)}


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
    folder: str = ""            # the Web clips folder its files went to
    files: list[dict] = field(default_factory=list)
    file_bytes: int = 0
    content_limit: int = MAX_CONTENT_CHARS   # a page read for web_fetch is allowed more
    # A search or page read that may wait for the person (browser_waits.py):
    job: Any = None             # the agent's job it runs in — None: no robot check is handed over
    wait_until: float = 0.0     # loop time it may run till while the person answers a check
    page_wait_s: float = 0.0    # a page's own wait (after the person answered)
    robot: dict | None = None   # the check handed over, and how it ended
    # In plain words for Flight Deck's sidebar (``activity``): what it's doing
    # now, what it did once it's over, and the site — never what is typed.
    doing: str = ""
    did: str = ""
    site: str = ""
    # The same said in full for the dialog's log ("Looked for “Post”"), and
    # the page its tab was on (host and path, its title).
    says_doing: str = ""
    says_did: str = ""
    page: str = ""
    title: str = ""


_CONNS: dict[str, list[_Conn]] = {}
_ACTS: dict[str, _Act] = {}


# ── What the person's Chrome is doing, for Flight Deck's sidebar ──────
#
# The acts running now are ``_ACTS``; the ones that ended are kept here, a
# few dozen per person, in memory only (a restart forgets them). An agent's
# own headless browser isn't the person's Chrome: its acts stay out.
#
# Each is said twice: short for the sidebar's row ("Clicked"), and in full for
# the dialog's log ("Clicked button “Post”", "Looked for “Post” · 3 matches"),
# with the page its tab was on, how long it took and, when it failed, why.
# Typed text, a field's value, scripts and plain keys are never repeated.

RECENT_KEEP = 60   # the dialog's log scrolls through these; the sidebar's row needs the newest only
QUIET_ACTS = {"status", "release"}   # bookkeeping, not something done on a page
_RECENT: dict[str, deque] = {}
_LAST_PAGE: dict[tuple[str, str], dict] = {}   # (person, agent) → {site, page, title} its tab is on


def host_of(url: Any) -> str:
    """``booking.com`` for ``https://www.booking.com/…`` ('' when it isn't an address)."""
    from urllib.parse import urlsplit

    raw = str(url or "").strip()
    if not raw or raw in ("back", "forward"):
        return ""
    try:
        host = urlsplit(raw if "://" in raw else "https://" + raw).hostname or ""
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def page_of(url: Any) -> str:
    """``booking.com/hotel/x`` for ``https://www.booking.com/hotel/x/?q=1#top``:
    the host and the path, never the query or the fragment."""
    from urllib.parse import unquote, urlsplit

    host = host_of(url)
    if not host:
        return ""
    raw = str(url).strip()
    try:
        path = unquote(urlsplit(raw if "://" in raw else "https://" + raw).path).rstrip("/")
    except ValueError:
        path = ""
    return one_line(host + path, 80)


# action → (doing, did). Typed text, keys and scripts are never repeated.
_ACT_WORDS: dict[str, tuple[str, str]] = {
    "tab_new": ("Opening a new tab", "Opened a new tab"),
    "tab_close": ("Closing a tab", "Closed a tab"),
    "tab_select": ("Switching tabs", "Switched tabs"),
    "click": ("Clicking", "Clicked"),
    "double_click": ("Double-clicking", "Double-clicked"),
    "right_click": ("Right-clicking", "Right-clicked"),
    "triple_click": ("Triple-clicking", "Triple-clicked"),
    "hover": ("Pointing at something", "Pointed at something"),
    "drag": ("Dragging", "Dragged"),
    "type": ("Typing", "Typed"),
    "press_key": ("Pressing a key", "Pressed a key"),
    "form_input": ("Filling in a form", "Filled in a form"),
    "scroll": ("Scrolling", "Scrolled"),
    "scroll_to": ("Scrolling", "Scrolled"),
    "screenshot": ("Taking a screenshot", "Took a screenshot"),
    "zoom": ("Looking closer", "Looked closer"),
    "read_page": ("Reading the page", "Read the page"),
    "page_text": ("Reading the page", "Read the page"),
    "read": ("Reading pages", "Read pages"),
    "find": ("Looking for something on the page", "Looked for something on the page"),
    "page_files": ("Listing the page's files", "Listed the page's files"),
    "download": ("Downloading files", "Downloaded files"),
    "save_page": ("Saving the page", "Saved the page"),
    "javascript": ("Running a script", "Ran a script"),
    "console": ("Reading the page's console", "Read the page's console"),
    "network_requests": ("Reading the page's network log", "Read the page's network log"),
    "upload_file": ("Attaching a file", "Attached a file"),
    "resize": ("Resizing the window", "Resized the window"),
}


def act_words(action: str, args: dict | None = None) -> tuple[str, str, str]:
    """``(doing, did, site)`` for one act of an agent's ``browser`` tool."""
    args = args if isinstance(args, dict) else {}
    if action in ("navigate", "tab_new"):
        url = str(args.get("url") or "")
        if url == "back":
            return "Going back", "Went back", ""
        if url == "forward":
            return "Going forward", "Went forward", ""
        site = host_of(url)
        if site:
            return f"Opening {site}", f"Opened {site}", site
    if action in ("back", "forward"):
        return f"Going {action}", f"Went {action}", ""
    if action == "take_page":
        # No site yet: the browser may not have the page at all (``finish`` reads where the tab landed).
        return "Taking a page over from the Mac", "Took a page over from the Mac", ""
    if action in _ACT_WORDS:
        doing, did = _ACT_WORDS[action]
        return doing, did, ""
    plain = action.replace("_", " ").strip() or "something"
    return f"Doing {plain}", f"Did {plain}", ""


# A key said by name: Enter, Tab, an arrow … or a shortcut (cmd+a). A letter
# alone may be part of a word being typed: never repeated.
_KEY_NAMES = {"enter", "return", "tab", "escape", "esc", "backspace", "delete", "del", "space", "up", "down",
              "left", "right", "arrowup", "arrowdown", "arrowleft", "arrowright", "home", "end", "pageup",
              "pagedown", "page_up", "page_down", "insert"} | {f"f{i}" for i in range(1, 13)}
_KEY_MODS = {"cmd", "command", "meta", "ctrl", "control", "alt", "option", "opt", "shift"}


def keys_said(raw: Any) -> str:
    """``Enter``, ``cmd+a``, ``Tab Tab Enter`` for press_key — '' when any of it may be text."""
    combos = str(raw or "").split()
    if not 0 < len(combos) <= 6:
        return ""
    for combo in combos:
        *mods, key = combo.lower().split("+")
        if any(m not in _KEY_MODS for m in mods):
            return ""
        if key in _KEY_NAMES or (len(key) == 1 and any(m != "shift" for m in mods)):
            continue
        return ""
    return " ".join(combos)


def _quoted(text: Any, limit: int = 60) -> str:
    return f"“{one_line(text, limit)}”"


def act_says(action: str, args: dict | None = None) -> dict:
    """The act said in full before it's answered — ``{says_doing, says_did, page}``
    from what the agent asked for (an address, what to look for, a key's name)."""
    args = args if isinstance(args, dict) else {}
    doing, did, _ = act_words(action, args)
    page = ""
    if action in ("navigate", "tab_new"):
        page = page_of(args.get("url"))
        if page:
            doing, did = f"Opening {page}", f"Opened {page}"
    elif action == "find":
        wanted = one_line(args.get("query") or args.get("text"), 60)
        if wanted:
            doing, did = f"Looking for {_quoted(wanted)}", f"Looked for {_quoted(wanted)}"
    elif action == "press_key":
        keys = keys_said(args.get("key") or args.get("text"))
        if keys:
            doing, did = f"Pressing {keys}", f"Pressed {keys}"
    elif action == "scroll":
        way = str(args.get("scroll_direction") or "down").lower()
        if way in ("up", "down", "left", "right"):
            doing, did = f"Scrolling {way}", f"Scrolled {way}"
    elif action == "read":
        raw = args.get("urls") if isinstance(args.get("urls"), list) else [args.get("url")] if args.get("url") else []
        urls = list(dict.fromkeys(str(u or "").strip() for u in raw if str(u or "").strip()))
        if len(urls) == 1 and page_of(urls[0]):
            doing, did = f"Reading {page_of(urls[0])}", f"Read {page_of(urls[0])}"
        elif urls:
            doing, did = f"Reading {len(urls)} pages", f"Read {len(urls)} pages"
    elif action == "upload_file":
        f = args.get("file") if isinstance(args.get("file"), dict) else {}
        name = one_line(f.get("name"), 60)
        if name:
            doing, did = f"Attaching {name}", f"Attached {name}"
    return {"says_doing": doing, "says_did": did, "page": page}


# What the extension answers starts with a sentence like
# ``Clicked button "Post" [ref_4].`` — an element is its role, then its name as
# JSON. A field's name past a label's length may be what's in it (an
# unlabelled editor is named by its text): left out.
_ELEMENT = re.compile(r'([a-z][a-z0-9-]*)(?: ("(?:[^"\\]|\\.)*"))?')
_EDITABLE = {"textbox", "searchbox", "combobox", "spinbutton", "input", "textarea"}
_CLICKED = re.compile(r"^(?:Clicked|Double-clicked|Triple-clicked|Right-clicked) (.+)$")
_POINTED = re.compile(r"^The pointer is on (.+)$")
_SCROLLED_TO = re.compile(r"^Scrolled to (.+)$")
_TYPED = re.compile(r"^Typed (\d+) characters?(?: into (.+))?")
_PICKED = re.compile(r'^Picked .* in ([a-z][a-z0-9-]*(?: "(?:[^"\\]|\\.)*")?)\.$')
_TICKED = re.compile(r"^ (?:is now|is) (checked|unchecked|on|off)\.$")
_FOUND = re.compile(r"^(\d+) match(?:es)? for ")
_NOT_FOUND = re.compile(r"^Nothing (?:on the page|in the page itself) matches")
# A line that says which page the tab is on now: "<how>: <title> — <address>".
_ON_PAGE = re.compile(r"^(?:Opened in tab \d+|Opened tab \d+ \(now current\)|Went (?:back|forward)|"
                      r"Tab \d+ is now your current tab|Now at|It opened a new tab \d+ — now your current tab|"
                      r"Screenshot of tab \d+): (.*) — (\S+)$")


def element_said(text: str) -> tuple[str, str]:
    """``('button “Post”', rest)`` for ``button "Post" [ref_4] …`` ('' when it isn't one)."""
    m = _ELEMENT.match(text or "")
    if not m:
        return "", text
    role, name = m.group(1), ""
    if m.group(2):
        try:
            name = one_line(json.loads(m.group(2)), 200)
        except ValueError:
            return "", text
    rest = text[m.end():]
    if rest and not rest.startswith((" [", ".", " (", ",", " is ", " now ", ";")):
        return "", text   # a word, not an element ("the point …")
    if role in _EDITABLE and len(name) > 40:
        name = ""
    return (f"{role} {_quoted(name, 48)}" if name else role), rest


def _answer_says(act: _Act, first: str) -> str:
    """The act said in full from the first line of the browser's answer ('' when it doesn't say more)."""
    action = act.action
    if action in ("click", "double_click", "triple_click", "right_click", "hover", "scroll_to"):
        m = (_POINTED if action == "hover" else _SCROLLED_TO if action == "scroll_to" else _CLICKED).match(first)
        what = element_said(m.group(1))[0] if m else ""
        if what:
            verb = {"hover": "Pointed at", "scroll_to": "Scrolled to"}.get(action, _ACT_WORDS[action][1])
            return f"{verb} {what}"
    elif action == "type":
        m = _TYPED.match(first)
        if m:
            n = int(m.group(1))
            into = element_said(m.group(2) or "")[0]
            return f"Typed {n} character{'' if n == 1 else 's'}" + (f" into {into}" if into else "")
    elif action == "form_input":
        m = _PICKED.match(first)
        if m:
            what = element_said(m.group(1))[0]
            return f"Picked an option in {what}" if what else ""
        what, rest = element_said(first[7:] if first.startswith("Filled ") else first)
        if not what:
            return ""
        m = _TICKED.match(rest)
        if m:
            return {"checked": "Ticked", "unchecked": "Unticked", "on": "Turned on", "off": "Turned off"}[m.group(1)] + f" {what}"
        return f"Filled in {what}"
    elif action == "find":
        m = _FOUND.match(first)
        if m:
            n = int(m.group(1))
            return f"{act.says_did} · {n} match{'' if n == 1 else 'es'}"
        if _NOT_FOUND.match(first):
            return f"{act.says_did} · nothing found"
    return ""


def _answer_page(action: str, content: str, data: dict) -> tuple[str, str]:
    """``(address, title)`` of the page the tab is on after an act, as the answer says it."""
    lines = content.split("\n")
    if action == "page_text" and len(lines) > 1 and lines[0].startswith("# ") and "://" in lines[1]:
        return lines[1].strip(), lines[0][2:]
    url, title = "", ""
    for line in lines[:12]:
        m = _ON_PAGE.match(line.strip())
        if m:
            title, url = m.group(1), m.group(2)
    if not url and data.get("url"):
        url = str(data.get("url"))
    return url, title


def describe(act: _Act, doing: str, did: str, site: str = "", *, says_doing: str = "", says_did: str = "",
             page: str = "") -> None:
    """Put the words on *act*; an act without a site of its own is on the
    page that agent's tab was on last."""
    key = (act.user_id, act.slug)
    if act.action in BACKGROUND_ACTS or act.conn.visitor:
        here = {"site": site, "page": page or site, "title": ""}
    else:
        if site:
            _LAST_PAGE[key] = {"site": site, "page": page or site, "title": ""}
        here = _LAST_PAGE.get(key) or {}
    act.doing, act.did = doing, did
    act.says_doing, act.says_did = says_doing or doing, says_did or did
    act.site, act.page, act.title = here.get("site", ""), here.get("page", ""), here.get("title", "")


BACKGROUND_ACTS = {"search", "fetch"}   # in a tab of their own: the agent's tab stays where it was


def _error_said(result: dict | None) -> str:
    if result is None:
        return "No answer from the browser."
    return one_line(str(result.get("error") or "").split("\n", 1)[0], 160) or "It didn't work."


def finish(act: _Act, result: dict | None) -> None:
    """Note an act that ended (``result`` None: it never got an answer)."""
    # Neither an agent's own browser nor a visitor's is the person's Chrome.
    if act.conn.agent_slug or act.conn.visitor or act.action in QUIET_ACTS or not act.did:
        return
    answered = result if isinstance(result, dict) else {}
    ok = bool(answered.get("ok"))
    data = answered.get("data") if isinstance(answered.get("data"), dict) else {}
    if act.action == "take_page" and data.get("here") is not True:
        return                  # the page isn't in that browser: nothing happened there
    content = answered.get("content") if isinstance(answered.get("content"), str) else ""
    site, page, title = act.site, act.page, act.title
    if act.action not in BACKGROUND_ACTS:
        url, said_title = _answer_page(act.action, content, data)
        if host_of(url):
            site, page, title = host_of(url), page_of(url), one_line(said_title, 100)
            _LAST_PAGE[(act.user_id, act.slug)] = {"site": site, "page": page, "title": title}
    says = (_answer_says(act, content.split("\n", 1)[0].strip()) if ok else "") or act.says_did or act.did
    if act.files:
        n, size = len(act.files), human_size(act.file_bytes)
        if act.action == "download":
            says = f"Downloaded {one_line(act.files[0].get('name'), 60) if n == 1 else f'{n} files'} ({size})"
        else:
            says = f"{says} · {n} file{'' if n == 1 else 's'}, {size}"
    robot = act.robot or {}
    row = {"agent": act.agent_name, "slug": act.slug, "did": act.did, "says": one_line(says, 160), "site": site,
           "page": page, "title": title, "at": datetime.now(UTC).isoformat(), "took_s": round(_now() - act.started, 1),
           "ok": ok, "browser": act.conn.browser}
    if not ok:
        row["error"] = _error_said(result)
    if robot.get("outcome"):
        row["robot"] = {"site": str(robot.get("site") or ""), "outcome": str(robot.get("outcome") or "")}
    link.keep_recent(_RECENT, act.user_id, row, RECENT_KEEP)


def activity(user_id: str, recent: int = RECENT_KEEP) -> dict:
    """What the person's Chrome does for their agents now, and did last
    (newest first, at most *recent* of them): ``{"now": [...], "recent": [...]}``."""
    now = _now()
    acts = sorted((a for a in _ACTS.values() if a.user_id == str(user_id) and not a.conn.agent_slug
                   and a.action not in QUIET_ACTS and a.doing), key=lambda a: a.started)
    done = list(reversed(_RECENT.get(str(user_id)) or ()))
    return {
        "now": [{"agent": a.agent_name, "slug": a.slug, "doing": a.doing, "says": one_line(a.says_doing or a.doing, 160),
                 "site": a.site, "page": a.page, "title": a.title,
                 "for_s": int(now - a.started), "browser": a.conn.browser,
                 # A robot check handed to the person: it waits for them.
                 "needs_you": bool(a.robot and a.robot.get("outcome") == "waiting")}
                for a in acts],
        "recent": done[:max(0, recent)],
    }


def live_connections(user_id: str) -> list[_Conn]:
    """Every socket of the person's browsers that's open now — lent to the
    agents' browser tool, running their web searches, or both. First the
    browsers where this deck is the one in use (Captain for Chrome can be on
    several decks; extensions before 0.11.1 don't say), then freshest first."""
    live = link.live(_CONNS, user_id, STALE_S)
    return sorted(live, key=lambda c: (c.primary, max(c.focused_at, c.connected_at)), reverse=True)


def connections(user_id: str) -> list[_Conn]:
    """The person's browsers that are connected for agents, freshest first."""
    return [c for c in live_connections(user_id) if c.hands]


def connected_token_ids(user_id: str) -> set[str]:
    return {c.token_id for c in connections(user_id)}


def usable_by(user_id: str, slug: str) -> list[_Conn]:
    """The browsers *slug* may use, in order: the person's own first, then
    that agent's own headless one. Never another agent's."""
    conns = connections(user_id)
    return [c for c in conns if not c.agent_slug] + [c for c in conns if slug and c.agent_slug == slug]


def guest_key(guest_id: str) -> str:
    return GUEST_PREFIX + str(guest_id)


def visitor_connections(guest_id: str, agent_ref: str) -> list[_Conn]:
    """A public page's visitor's browsers lent to that page's agent, freshest first."""
    return [c for c in connections(guest_key(guest_id)) if c.visitor and c.agent_ref == str(agent_ref)]


# ── Agents' own browsers (tokens of their own, not personal access tokens) ──


def _agent_store_path() -> Path:
    from captain_claw.flight_deck import server as srv

    return Path(srv.DATA_DIR) / AGENT_BROWSERS_FILE


def agent_browser_rows(user_id: str | None = None) -> list[dict]:
    try:
        rows = json.loads(_agent_store_path().read_text("utf-8"))
    except (OSError, ValueError):
        return []
    rows = [r for r in rows if isinstance(r, dict) and r.get("id") and r.get("token_hash")] if isinstance(rows, list) else []
    return [r for r in rows if user_id is None or str(r.get("user_id")) == str(user_id)]


def _save_agent_rows(rows: list[dict]) -> None:
    path = _agent_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1), "utf-8")
    tmp.replace(path)


def _agent_row_for(raw: str) -> dict | None:
    if not str(raw or "").startswith(AGENT_TOKEN_PREFIX):
        return None
    digest = hash_token(raw)
    return next((r for r in agent_browser_rows() if r.get("token_hash") == digest), None)


def mint_agent_browser(user_id: str, slug: str, name: str) -> tuple[str, dict]:
    """A new token for *slug*'s own browser (an older one of that agent's goes)."""
    raw = AGENT_TOKEN_PREFIX + secrets.token_urlsafe(32)
    row = {"id": "ab_" + secrets.token_hex(8), "user_id": str(user_id), "slug": slug, "name": name,
           "token_hash": hash_token(raw), "created_at": datetime.now(UTC).isoformat()}
    keep = [r for r in agent_browser_rows() if not (str(r.get("user_id")) == str(user_id) and r.get("slug") == slug)]
    _save_agent_rows(keep + [row])
    for conn in [c for c in _CONNS.get(str(user_id), []) if c.agent_slug == slug]:
        _unregister(conn)
    return raw, row


async def drop_agent_browser(user_id: str, row_id: str = "", slug: str = "") -> bool:
    """Forget an agent's own browser (by its id, or the agent's): its socket closes."""
    rows = agent_browser_rows()
    gone = [r for r in rows if str(r.get("user_id")) == str(user_id)
            and ((row_id and r.get("id") == row_id) or (slug and r.get("slug") == slug))]
    if not gone:
        return False
    _save_agent_rows([r for r in rows if r not in gone])
    for r in gone:
        await drop_token(user_id, str(r["id"]))
    return True


# The table of sockets and an act's way there and back are shared with the
# person's Mac (``hands_link``, ``mac_hands``); the tables here are this module's own.


def _register(conn: _Conn) -> None:
    # The same browser reconnecting replaces its old socket.
    link.register(_CONNS, _ACTS, conn, limit=MAX_CONNS_PER_USER)


def _unregister(conn: _Conn) -> None:
    link.unregister(_CONNS, _ACTS, conn)


def _fail_acts(conn: _Conn, why: str) -> None:
    link.fail_acts(_ACTS, conn, why)


async def drop_token(user_id: str, token_id: str) -> None:
    """A browser's token was revoked: its socket closes now."""
    for conn in [c for c in _CONNS.get(str(user_id), []) if c.token_id == str(token_id)]:
        _unregister(conn)
        await _close(conn.ws, 4401, "Disconnected.")


async def _browser_token(raw: str) -> tuple[dict, dict] | None:
    """``(user, token row)`` for a browser's own unrevoked token — the person's
    Browser token, or an agent's own-browser token — else None."""
    from captain_claw.flight_deck import auth as fd_auth

    from captain_claw.flight_deck import visitor_browsers as vb

    raw = str(raw or "").strip()
    db = get_db()
    if raw.startswith(vb.TOKEN_PREFIX):
        # A public page's visitor's browser: it lends itself to that page's agent.
        try:
            visitor = await vb.visitor_for(raw)
        except HTTPException:
            return None
        if not await vb.hands_allowed(visitor):
            return None  # a creator an admin hasn't trusted (creators.py)
        user = {"id": guest_key(visitor.guest["id"]), "display_name": visitor.speaking()["display_name"]}
        return user, {"id": visitor.browser_id, "token_hash": hash_token(raw), "guest_id": str(visitor.guest["id"]),
                      "agent_ref": visitor.ref}
    if raw.startswith(AGENT_TOKEN_PREFIX):
        row = _agent_row_for(raw)
        if row is None:
            return None
        row = {**row, "agent_slug": str(row.get("slug") or ""),
               "name": f"{row.get('name') or row.get('slug')}'s own browser"}
    elif raw.startswith(fd_auth.PAT_PREFIX):
        row = await db.get_pat_by_hash(hash_token(raw))
        if not row or token_kind(row.get("name")) != "browser":
            return None
    else:
        return None
    uid = str(row.get("user_id") or "")
    user = await db.get_user_by_id(uid) if uid else None
    if not user:
        if fd_auth._fd_auth_enabled() or not uid:
            return None
        user = {**fd_auth._LOCAL_USER, "id": uid}
    return user, row


async def _visitor_now(conn: _Conn) -> Any:
    """The visitor behind a visitor's browser, every part still valid
    (``visitor_browsers.Visitor``), else None."""
    from captain_claw.flight_deck import visitor_browsers as vb

    try:
        visitor = await vb.visitor_by_hash(conn.token_hash)
    except HTTPException:
        return None
    if visitor.browser_id != conn.token_id or str(visitor.guest["id"]) != conn.guest_id or visitor.ref != conn.agent_ref:
        return None
    if not await vb.hands_allowed(visitor):
        return None  # its owner's trust was taken back (creators.py)
    return visitor


async def _still_valid(conn: _Conn) -> bool:
    """The browser's token wasn't revoked since it connected (a visitor's:
    nor its code, nor its page turned off)."""
    if conn.visitor:
        return await _visitor_now(conn) is not None
    if conn.agent_slug:
        return any(r.get("id") == conn.token_id and r.get("token_hash") == conn.token_hash
                   for r in agent_browser_rows(conn.user_id))
    try:
        row = await get_db().get_pat_by_hash(conn.token_hash)
    except Exception:
        return True   # a database hiccup doesn't cut the person off
    return bool(row) and str(row.get("id")) == conn.token_id


_clip_text = link.clip_text


def _clean_result(msg: dict, content_limit: int = MAX_CONTENT_CHARS) -> dict:
    """What the agent gets from the browser's answer — bounded, known keys only."""
    return link.clean_result(msg, content_limit=content_limit, data_limit=MAX_CONTENT_CHARS,
                             image_limit=MAX_IMAGE_CHARS)


# ── The extension's socket ────────────────────────────────────────────


@router.websocket("/ws")
async def hands_ws(ws: WebSocket) -> None:
    """One browser lending itself to the person's agents. The first message
    says who it is: ``{"type": "hello", "token", "browser", "version"}``."""
    first = await link.read_hello(ws, HELLO_WAIT_S)
    if first is None:
        return
    found = await _browser_token(str(first.get("token") or ""))
    if found is None:
        await link.deny(ws, "This browser isn't connected to Flight Deck.")
        return
    user, row = found
    conn = _Conn(ws=ws, user_id=str(user["id"]), token_id=str(row["id"]),
                 token_hash=str(row.get("token_hash") or ""),
                 browser=one_line((row.get("name") if row.get("agent_slug") else first.get("browser"))
                                  or row.get("name") or "Browser", 80),
                 version=one_line(first.get("version"), 20), agent_slug=str(row.get("agent_slug") or ""),
                 guest_id=str(row.get("guest_id") or ""), agent_ref=str(row.get("agent_ref") or ""))
    conn.stopped = _stopped_list(first.get("stopped"))
    _apply_prefs(conn, first)
    _register(conn)
    if not conn.agent_slug and not conn.visitor:
        from captain_claw.flight_deck.browser_clip import note_version

        note_version(conn.token_id, conn.version)
    log.info("Browser hands connected: user=%s browser=%s", conn.user_id, conn.browser)
    try:
        # The engine the person picked for searches here (browser_search.py): with
        # Chrome already letting Captain read that site, the browser serves it.
        # A visitor's browser serves neither.
        pick = "" if conn.agent_slug or conn.visitor else await search_pick(conn.user_id)
        # … and whether it reads pages for their agents' web_fetch (browser_fetch.py).
        reading = "" if conn.agent_slug or conn.visitor else await fetch_mode(conn.user_id)
        await conn.send({"type": "welcome", "protocol": PROTOCOL, "search_pick": pick, "fetch_mode": reading,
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
                if conn.visitor and _now() - conn.checked_at >= VISITOR_RECHECK_S:
                    # Its code revoked, its page turned off or paused, or the visitor
                    # removed it on the page: closed (it connects again once it may).
                    conn.checked_at = _now()
                    if await _visitor_now(conn) is None:
                        await _close(ws, 4401, "Disconnected.")
                        break
                await conn.send({"type": "pong"})
            elif kind == "focus":
                conn.focused_at = _now()
            elif kind == "stopped":
                conn.stopped = _stopped_list(msg.get("agents"))
            elif kind == "prefs":
                _apply_prefs(conn, msg)
            elif kind == "result":
                act = _ACTS.get(str(msg.get("id") or ""))
                if act is not None and act.conn is conn and not act.future.done():
                    act.future.set_result(_clean_result(msg, act.content_limit))
            elif kind == "waiting":
                # A robot check handed to the person for a search or a page read.
                act = _ACTS.get(str(msg.get("id") or ""))
                if act is not None and act.conn is conn and not act.future.done():
                    waits.note(act, msg, act.page_wait_s)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception:
        log.warning("Browser hands socket failed", exc_info=True)
    finally:
        _unregister(conn)
        log.info("Browser hands disconnected: user=%s browser=%s", conn.user_id, conn.browser)


def _apply_prefs(conn: _Conn, msg: dict) -> None:
    """What the browser lends: its hands (``hands``, absent = yes — older
    extensions only connect then) and the search engines it serves
    (``search``). An agent's own headless browser never runs searches.
    ``primary``: this deck is the one in use in its panel."""
    from captain_claw.flight_deck.browser_search import ENGINES

    if "hands" in msg:
        conn.hands = bool(msg.get("hands"))
    if "fetch" in msg:
        conn.reads_pages = bool(msg.get("fetch")) and not conn.agent_slug and not conn.visitor
    if "primary" in msg:
        conn.primary = bool(msg.get("primary"))
    raw = msg.get("search")
    if isinstance(raw, list) and not conn.agent_slug and not conn.visitor:
        conn.search_engines = tuple(e for e in dict.fromkeys(str(x) for x in raw[:20]) if e in ENGINES)


_stopped_list = link.stopped_list
_close = link.close


class _FilesMeta(BaseModel):
    page_url: str = Field("", max_length=4000)
    page_title: str = Field("", max_length=400)


async def _files_caller(request: Request) -> tuple[str, str]:
    """``(person, agent)`` posting an act's files: the person's browser (its
    token, as the extension's other calls), or an agent's own browser — which
    may post for that agent's acts only."""
    raw = (request.headers.get("authorization") or "").partition(" ")[2].strip()
    if raw.startswith(AGENT_TOKEN_PREFIX):
        row = _agent_row_for(raw)
        if row is None:
            raise HTTPException(401, "This browser isn't connected to Flight Deck.")
        return str(row["user_id"]), str(row.get("slug") or "")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=raw) if raw else None
    user = await get_clip_user(request, await get_mcp_user(request, creds))
    return str(user["id"]), ""


@router.post("/files/{act_id}")
async def hands_files(act_id: str, request: Request, caller: tuple[str, str] = Depends(_files_caller)) -> dict:
    """Files the browser fetched for an agent's act (``download``, ``save_page``):
    kept in the person's Web clips folder, listed in the act's answer."""
    user_id, own_of = caller
    act = _ACTS.get(act_id)
    if act is None or act.user_id != user_id or act.future.done() or (own_of and act.slug != own_of):
        raise HTTPException(404, "That request is over.")
    form = await request.form(max_files=MAX_ACT_FILES + 1, max_fields=10)
    try:
        meta = _FilesMeta(**json.loads(str(form.get("meta") or "{}")))
    except Exception:
        meta = _FilesMeta()
    parts = [p for p in form.getlist("file") if hasattr(p, "read")]
    if len(act.files) + len(parts) > MAX_ACT_FILES:
        raise HTTPException(413, f"At most {MAX_ACT_FILES} files at a time.")
    root = _clip_root(act.user_id)
    if not act.folder:
        title = f"{act.agent_name or act.slug} browser"
        act.folder = _new_folder(root, clip_folder_name(title, meta.page_url, datetime.now()))
    taken = {f["name"] for f in act.files}
    saved = []
    for part in parts:
        blob = await _read_part(part, MAX_FILE_BYTES)
        if act.file_bytes + len(blob) > MAX_ACT_BYTES:
            raise HTTPException(413, f"Over {human_size(MAX_ACT_BYTES)} in all.")
        name = unique_name(safe_file_name(getattr(part, "filename", ""), "file"), taken)
        taken.add(name)
        _write(root, act.folder, name, blob, act.user_id)
        act.file_bytes += len(blob)
        entry = {"name": name, "size": len(blob), "path": f"vfs:{CLIP_PROJECT}/{act.folder}/{name}"}
        act.files.append(entry)
        saved.append(entry)
    return {"ok": True, "saved": saved, "folder": f"vfs:{CLIP_PROJECT}/{act.folder}/"}


# ── The agent's calls ─────────────────────────────────────────────────


def _owner_of(request: Request, what: str) -> tuple[str, str]:
    """``(person, agent slug)``: the calling agent's owner, from Flight Deck's records."""
    from captain_claw.flight_deck.agent_identity import require_agent_caller
    from captain_claw.flight_deck.auth import _fd_auth_enabled

    caller = require_agent_caller(request, what=what)
    owner = caller.owner or ("" if _fd_auth_enabled() else "local")
    if not owner:
        raise HTTPException(403, "This agent has no owner on record, so it has no browser to use.")
    return owner, caller.slug


@dataclass
class _Caller:
    """Whose browsers an agent's call may use: its owner's (``key`` = the
    owner's id), or — in a public page's visitor's turn — that visitor's on
    that page's agent (``key`` = ``guest:<id>``, ``visitor`` = the turn's
    ``speaker_grants.ActingMember``)."""
    key: str
    slug: str
    visitor: Any = None

    def browsers(self) -> list[_Conn]:
        if self.visitor is not None:
            return visitor_connections(self.visitor.user_id, self.visitor.agent_ref)
        return usable_by(self.key, self.slug)


async def _caller(request: Request, what: str) -> _Caller:
    """The agent calling, and whose browsers it may use: the turn's grant says
    when it answers a public page's visitor (plan §5.6d); without one, its
    owner's (:func:`_owner_of`). A shared agent's member has none to lend."""
    from captain_claw.flight_deck import speaker_grants

    member = await speaker_grants.acting_member(request)
    if member is None:
        owner, slug = _owner_of(request, what)
        return _Caller(owner, slug)
    if not member.public:
        raise HTTPException(403, MEMBER_REFUSED)
    return _Caller(guest_key(member.user_id), member.slug, member)


async def _visitor_page_title(caller: _Caller) -> str:
    from captain_claw.flight_deck.visitor_memory import _page_title

    return await _page_title(get_db(), caller.visitor.agent_ref, caller.visitor.name or caller.slug)


async def _visitor_status(caller: _Caller) -> dict:
    """``/status`` in a visitor's turn: their browsers on this page's agent."""
    conns = caller.browsers()
    try:
        rows = await get_db().list_public_browsers(str(caller.visitor.user_id))
    except Exception:
        rows = []
    return {"connected": bool(conns), "browsers": [c.view() for c in conns], "visitor": True,
            "person_connected": bool(conns),
            "extension_set_up": any(r.get("agent_ref") == caller.visitor.agent_ref for r in rows),
            "own_connected": False, "own_paired": False,
            "stopped": any(caller.slug in c.stopped for c in conns[:1]),
            "agent": await _visitor_page_title(caller)}


class ActBody(BaseModel):
    action: str = Field(..., pattern=r"^[a-z_]{1,40}$")
    args: dict[str, Any] = Field(default_factory=dict)
    wait: float = Field(ACT_WAIT_DEFAULT, ge=1, le=ACT_WAIT_MAX)


@agent_router.get("/status")
async def agent_status(request: Request) -> dict:
    caller = await _caller(request, "the person's browser")
    if caller.visitor is not None:
        return await _visitor_status(caller)
    owner, slug = caller.key, caller.slug
    conns = usable_by(owner, slug)
    # Whether Captain for Chrome is set up in one of the person's browsers at
    # all (a pairing's token, still unrevoked) — an agent a site blocks asks
    # them to turn it on then, or recommends installing it when it isn't.
    try:
        rows = await get_db().list_pats(owner)
    except Exception:
        rows = []
    return {"connected": bool(conns), "browsers": [c.view() for c in conns],
            "person_connected": any(not c.agent_slug for c in conns),
            "extension_set_up": any(token_kind(r.get("name")) == "browser" for r in rows),
            "own_connected": any(c.agent_slug == slug for c in conns),
            "own_paired": any(r.get("slug") == slug for r in agent_browser_rows(owner)),
            "stopped": any(slug in c.stopped for c in conns[:1])}


@agent_router.post("/act")
async def agent_act(body: ActBody, request: Request) -> dict:
    """Do one thing in the person's browser and answer with what happened —
    in a public page's visitor's turn, in that visitor's (plan §5.6d)."""
    caller = await _caller(request, "the person's browser")
    if caller.visitor is None and body.action not in mac_away.BROWSER_READS:
        # Away mode: the agent goes on to change something in the browser, so a question its Mac
        # request left with the person is taken back first, and none is put while the step runs —
        # what it does here is never the answer.
        async with mac_away.acting(caller.key, caller.slug):
            return await _agent_act(body, caller)
    return await _agent_act(body, caller)


async def _agent_act(body: ActBody, caller: Any) -> dict:
    owner, slug = caller.key, caller.slug
    if caller.visitor is not None and body.action not in VISITOR_ACTIONS:
        return {"ok": False, "refused": True, "error": VISITOR_REFUSED.format(action=body.action)}
    if body.action in DECK_ONLY:
        return {"ok": False, "refused": True, "error": f"“{body.action}” isn't something the browser tool does."}
    try:
        size = len(json.dumps(body.args, ensure_ascii=False))
    except (TypeError, ValueError):
        raise HTTPException(422, "The arguments aren't plain data.") from None
    if size > MAX_ARGS_BYTES:
        raise HTTPException(413, "The arguments are too large.")
    conn = None
    name = ""
    for cand in caller.browsers():
        if cand.visitor:
            visitor = await _visitor_now(cand)
            if visitor is not None:
                conn, name = cand, visitor.title
                break
        elif await _still_valid(cand):
            conn = cand
            break
        cand.closed = True
        await _close(cand.ws, 4401, "Disconnected.")
    if conn is None:
        if caller.visitor is not None:
            return {"ok": False, "no_browser": True, "visitor": True,
                    "error": VISITOR_NO_BROWSER.format(agent=await _visitor_page_title(caller))}
        return {"ok": False, "no_browser": True, "error": NO_BROWSER}
    if slug in conn.stopped:
        who = "This visitor" if conn.visitor else "The person"
        return {"ok": False, "stopped": True,
                "error": f"{who} stopped you using their browser (Stop in the Captain for Chrome panel). They "
                         "let you go on with “Let it again” there: ask them to, and don't try again until they say so."}
    if sum(1 for a in _ACTS.values() if a.conn is conn) >= MAX_ACTS_PER_CONN:
        return {"ok": False, "error": "The browser is busy with other requests; try again in a moment."}
    if not conn.visitor:
        from captain_claw.flight_deck.agent_names import display_name

        name = await display_name(slug, owner) or slug or "Agent"
    return await _run(conn, owner, slug, name, body.action, body.args, body.wait)


async def _run(conn: _Conn, owner: str, slug: str, name: str, action: str, args: dict, wait: float) -> dict:
    """One act in *conn*'s browser and its answer, noted for the person's Activity."""
    act = _Act(id="ha_" + secrets.token_hex(10), user_id=owner, slug=slug, agent_name=name,
               action=action, conn=conn, future=asyncio.get_running_loop().create_future())
    describe(act, *act_words(action, args), **act_says(action, args))
    _ACTS[act.id] = act
    result: dict | None = None
    try:
        answered = await link.round_trip(
            conn, act, {"type": "act", "id": act.id, "agent": {"slug": slug, "name": name},
                        "action": action, "args": args, "wait": wait}, wait,
            timed_out=f"The browser didn't finish in {int(wait)} s (the page may still be loading). "
                      "Take a screenshot or read the page to see where it is.")
        if answered is None:
            return {"ok": False, "error": "Couldn't reach the browser; it may have just closed."}
        result = answered
        if act.files:
            result["files"] = list(act.files)
            result["folder"] = f"vfs:{CLIP_PROJECT}/{act.folder}/"
        result["browser"] = conn.browser
        if conn.agent_slug:
            result["own"] = True
        return result
    finally:
        _ACTS.pop(act.id, None)
        finish(act, result)


# ── A web page handed over from the person's Mac (mac_hands.py) ───────


# A browser on the Mac, by bundle id → how Captain for Chrome in it names itself (what its label
# starts with; one that passes for Chrome says "Chrome"). A window is asked about only in the
# browser it belongs to: what another browser has open is none of that window's business.
_LABELS_OF = {
    "com.google.Chrome": ("chrome",), "com.google.Chrome.beta": ("chrome",), "com.google.Chrome.dev": ("chrome",),
    "com.google.Chrome.canary": ("chrome",), "org.chromium.Chromium": ("chromium", "chrome"),
    "com.microsoft.edgemac": ("microsoft edge", "edge"), "com.brave.Browser": ("brave",),
    "com.operasoftware.Opera": ("opera",), "com.vivaldi.Vivaldi": ("vivaldi", "chrome"),
    "company.thebrowser.Browser": ("arc", "chrome"), "company.thebrowser.dia": ("dia", "chrome"),
}


def _is_browser(conn: _Conn, bundle: str) -> bool:
    """Is *conn* Captain for Chrome in the Mac browser *bundle* names?"""
    label = str(conn.browser or "").strip().lower()
    return " on macos" in label and label.startswith(_LABELS_OF.get(bundle, ()) or ("\0",))


def _takes_pages(owner: str, slug: str, bundle: str | None = None) -> list[_Conn]:
    """The person's own browsers that can be asked about a page from the Mac:
    connected for *slug*'s browser tool, and a Captain for Chrome new enough
    to answer — with *bundle*, only the browser that window belongs to. (The
    agent's own headless browser doesn't count: the person's pages aren't there.)"""
    from captain_claw.flight_deck.browser_clip import _version_key

    need = _version_key(TAKES_PAGES_FROM)
    return [c for c in usable_by(owner, slug) if not c.agent_slug and _version_key(c.version) >= need
            and (bundle is None or _is_browser(c, bundle))]


def lent_to(owner: str, slug: str) -> bool:
    """Can a web page on the person's Mac be handed to a browser of theirs for *slug*?"""
    return bool(_takes_pages(owner, slug))


async def take_page(owner: str, slug: str, url: str, *, bundle: str = "", read: bool = False,
                    budget_s: float = TAKE_WAIT_S) -> dict:
    """A window of the browser *bundle* on the person's Mac shows *url*. If
    Captain for Chrome is in that browser and one of its windows shows that
    address, the agent gets the same address there in a tab of its own (the
    person's tab is left as it is) and the answer is ``{"state": "taken", "content", "tab",
    "browser", "opened", "page"}`` — ``page`` is the page as the browser tool
    reads it, when *read* is asked and there was time. ``{"state": "stopped",
    "error"}``: the person stopped this agent in their browser, which holds
    for pages reached from the Mac too. ``{"state": "absent"}``: no browser of
    theirs shows it (or none could be asked) — the Mac works the window.
    ``{"state": "unsure"}``: a browser didn't answer in time, so it can't be
    said either way (a tab may have been opened).

    The agent learns nothing about the person's tabs from this beyond what it
    was told by the Mac already: the address of a window the person let it use.
    """
    from captain_claw.flight_deck.agent_names import display_name

    deadline = _now() + max(float(budget_s), 1.0)
    stopped = unsure = False
    name = ""
    for conn in _takes_pages(owner, slug, bundle)[:4]:
        if slug in conn.stopped:
            stopped = True
            continue
        left = deadline - _now()
        if left < 2 or sum(1 for a in _ACTS.values() if a.conn is conn) >= MAX_ACTS_PER_CONN:
            continue
        if not await _still_valid(conn):
            conn.closed = True
            await _close(conn.ws, 4401, "Disconnected.")
            continue
        name = name or await display_name(slug, owner) or slug or "Agent"
        wait = min(TAKE_WAIT_S, left)
        got = await _run(conn, owner, slug, name, "take_page", {"url": url, "within": int(wait)}, wait)
        data = got.get("data") if isinstance(got.get("data"), dict) else {}
        if got.get("timeout"):
            unsure = True
            continue
        if not got.get("ok") or data.get("here") is not True:
            continue            # not there (or it couldn't say)
        out = {"state": "taken", "content": str(got.get("content") or ""), "tab": data.get("tab"),
               "browser": conn.browser, "opened": bool(data.get("opened")), "page": ""}
        left = deadline - _now()
        if read and left >= 3:
            args = {"tab_id": data["tab"]} if isinstance(data.get("tab"), int) else {}
            page = await _run(conn, owner, slug, name, "read_page", args, min(READ_WAIT_S, left))
            if page.get("ok") and isinstance(page.get("content"), str):
                out["page"] = page["content"]
        return out
    if stopped:
        return {"state": "stopped",
                "error": "The person stopped you using their browser (Stop in the Captain for Chrome panel), and that "
                         "holds for a web page reached from their Mac too. They let you go on with “Let it again” "
                         "there: ask them to, and don't try again until they say so."}
    return {"state": "unsure" if unsure else "absent"}


# ── An agent pairs its own browser (the person approves) ─────────────

_MINTED: dict[str, tuple[float, str, dict]] = {}   # ask id → (when, agent, the answer with its token)


class ConnectBody(BaseModel):
    origin: str = Field("", max_length=60)
    wait: float = Field(20, ge=0, le=30)
    ask_id: str = Field("", pattern=r"^(xa_[0-9a-f]{16})?$")


class ConnectFollow(BaseModel):
    id: str = Field(..., max_length=40)
    wait: float = Field(25, ge=0, le=30)


def _connect_question(name: str) -> list[dict]:
    return asks.check_questions([{
        "id": "connect", "confirm": True,
        "question": f"Let {name} connect Captain for Chrome in its own browser?",
        "help": (f"It's {name}'s headless browser on the server, not your Chrome — your sign-ins aren't in it. "
                 f"{name}'s browser actions for your Chrome go there only while your own Chrome isn't connected; "
                 "no other agent uses it. Disconnect it any time in Connections → Browser."),
    }])


async def _connect_outcome(ask_id: str, done: dict, owner: str, slug: str, name: str) -> dict:
    now = time.time()
    for k in [k for k, (at, _s, _r) in _MINTED.items() if now - at > MINTED_KEEP_S]:
        _MINTED.pop(k, None)
    if done.get("ok") and (done.get("answers") or {}).get("connect") is True:
        kept = _MINTED.get(ask_id)
        if kept and kept[1] == slug:
            return kept[2]   # asked again for the same yes: the same token, never a second one
        raw, row = mint_agent_browser(owner, slug, name)
        result = {"ok": True, "token": raw, "id": row["id"], "name": name}
        _MINTED[ask_id] = (now, slug, result)
        try:
            await get_db().log_usage(owner, "agent_browser_connected", json.dumps({"agent": slug}))
        except Exception:
            pass
        return result
    if done.get("ok"):
        return {"ok": False, "declined": True, "error": "The person said no. Don't connect it unless they ask you to."}
    if done.get("declined"):
        return {"ok": False, "declined": True, "error": "The person chose not to answer. Don't connect it unless they ask."}
    return {"ok": False, "error": str(done.get("error") or "No answer from the person.")}


@agent_router.post("/search")
async def agent_search(body: SearchBody, request: Request) -> dict:
    """A web search run in the person's own Chrome, on the engine they picked
    (browser_search.py). ``ok: false`` with ``why`` sends the agent to its
    search API instead. With ``job``, a robot check on the way is handed to
    the person and ``{"pending"}`` answers while they're at it
    (browser_waits.py)."""
    owner, slug = _owner_of(request, "web searches through the person's browser")
    if body.job:
        return await waits.run(owner, slug, body.job, asks.attended(body.origin),
                               lambda: search_in_browser(owner, slug, body), body.wait)
    return await search_in_browser(owner, slug, body)


@agent_router.post("/fetch")
async def agent_fetch(body: FetchBody, request: Request) -> dict:
    """A web page read in the person's own Chrome, signed in as them, for the
    agent's web_fetch (browser_fetch.py). ``ok: false`` with ``why`` sends the
    agent to its own fetch. ``job`` as for searches."""
    owner, slug = _owner_of(request, "reading pages in the person's browser")
    if body.job:
        return await waits.run(owner, slug, body.job, asks.attended(body.origin),
                               lambda: fetch_in_browser(owner, slug, body), body.wait)
    return await fetch_in_browser(owner, slug, body)


class WaitFollow(BaseModel):
    id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{4,48}$")
    wait: float = Field(25.0, ge=1, le=30)


@agent_router.post("/wait/follow")
async def agent_wait_follow(body: WaitFollow, request: Request) -> dict:
    """A search or page read waiting for the person (a robot check in their
    Chrome): its answer, or ``{"pending", "waiting"}`` again."""
    owner, slug = _owner_of(request, "the person's browser")
    got = await waits.follow(body.id, owner, slug, body.wait)
    if got is None:
        raise HTTPException(404, "There's no such request (it ended a while ago).")
    return got


@agent_router.post("/wait/cancel")
async def agent_wait_cancel(body: WaitFollow, request: Request) -> dict:
    """The agent stops waiting (its turn was stopped): the browser stops too,
    and leaves the check's tab open for the person."""
    owner, slug = _owner_of(request, "the person's browser")
    return {"cancelled": await waits.cancel(body.id, owner, slug)}


@agent_router.post("/turn-over")
async def agent_turn_over(request: Request) -> dict:
    """The agent's run is over: the browsers it may use hear it, and go back to
    the tab the person was on if one of its tabs took the front."""
    caller = await _caller(request, "the person's browser")
    slug = caller.slug
    told = 0
    for conn in caller.browsers():
        try:
            await conn.send({"type": "turn_over", "agent": {"slug": slug}})
            told += 1
        except Exception:
            pass
    return {"ok": True, "browsers": told}


@agent_router.post("/connect")
async def agent_connect(body: ConnectBody, request: Request) -> dict:
    """Ask the person to let this agent pair Captain for Chrome in its own
    headless browser: the token for it once they say yes, or ``{"pending": id}``."""
    owner, slug = _owner_of(request, "connecting a browser")
    if not slug:
        raise HTTPException(403, "Flight Deck can't tell which agent this is.")
    if not asks.attended(body.origin):
        return {"ok": False, "nobody": True,
                "error": "Nobody is here to approve it: this turn started on its own. Ask the person in a chat."}
    from captain_claw.flight_deck.agent_names import display_name

    name = await display_name(slug, owner) or slug
    try:
        a = await asks.open_ask(owner, source="agent", title=name, agent_name=name,
                                questions=_connect_question(name), wait_s=CONNECT_WAIT_S, ask_id=body.ask_id)
    except asks.AskError as exc:
        raise HTTPException(422, str(exc)) from None
    done = await asks.wait_answer(a, body.wait)
    if done is None:
        return {"pending": a.id, "seconds_left": max(0, int(a.deadline - time.time()))}
    return await _connect_outcome(a.id, done, owner, slug, name)


@agent_router.post("/connect/follow")
async def agent_connect_follow(body: ConnectFollow, request: Request) -> dict:
    owner, slug = _owner_of(request, "connecting a browser")
    try:
        done = await asks.follow(body.id, owner, body.wait)
    except KeyError:
        raise HTTPException(404, "There's no such request (it ended a while ago).") from None
    if done.get("pending"):
        return done
    from captain_claw.flight_deck.agent_names import display_name

    return await _connect_outcome(body.id, done, owner, slug, await display_name(slug, owner) or slug)


@agent_router.post("/connect/cancel")
async def agent_connect_cancel(body: ConnectFollow, request: Request) -> dict:
    owner, _slug = _owner_of(request, "connecting a browser")
    return {"cancelled": await asks.cancel(body.id, owner)}


@agent_router.post("/disconnect")
async def agent_disconnect(request: Request) -> dict:
    """The agent lets go of its own browser's connection (Captain removed)."""
    owner, slug = _owner_of(request, "connecting a browser")
    return {"ok": True, "dropped": await drop_agent_browser(owner, slug=slug)}


# ── The person's recordings, for the agent's web_playbook tool ───────


class RecordingWords(BaseModel):
    inputs: dict[str, Any] = Field(default_factory=dict)


def _owners_recording(owner: str, rec_id: str) -> dict:
    from captain_claw.flight_deck import browser_recordings as rec

    found = next((r for r in rec.load_all(owner) if r["id"] == rec_id), None)
    if found is None:
        raise HTTPException(404, "That recording is gone.")
    return found


@agent_router.get("/recordings")
async def agent_recordings(request: Request) -> dict:
    """What the person recorded in Captain for Chrome, as playbooks the agent's
    web_playbook tool finds next to the shipped ones (their own, never another's)."""
    from captain_claw.flight_deck import browser_recordings as rec

    owner, _slug = _owner_of(request, "the person's recordings")
    items = sorted(rec.load_all(owner), key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    return {"recordings": [rec.as_playbook(r) for r in items]}


@agent_router.get("/recordings/{rec_id}")
async def agent_recording(rec_id: str, request: Request) -> dict:
    from captain_claw.flight_deck import browser_recordings as rec

    owner, _slug = _owner_of(request, "the person's recordings")
    return rec.as_playbook(_owners_recording(owner, rec_id))


@agent_router.post("/recordings/{rec_id}/words")
async def agent_recording_words(rec_id: str, body: RecordingWords, request: Request) -> dict:
    """The recording's steps in words, with this run's values in them."""
    from captain_claw.flight_deck import browser_recordings as rec

    owner, _slug = _owner_of(request, "the person's recordings")
    return rec.playbook_words(_owners_recording(owner, rec_id), body.inputs)
