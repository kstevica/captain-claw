"""The line for public agents' visitors (public-agents-plan §5.7a).

A public page lets strangers start model turns on its owner's agent, and
without a limit every visitor's reply runs at once. This module holds them in
ONE line for the visitors of every public agent on this deck:

* **A cap.** At most ``max_running`` visitors' replies run at once, across all
  public agents together. ``per_agent`` (0 = none) keeps one busy page from
  taking every place; an agent's own limit (``public_agents.line_limit``, set
  on its page's settings) replaces it for that agent, and holds even when the
  deck-wide cap is off. Members and owners are never in the line, and neither
  are slash commands (bookkeeping), except ``/compact`` (a model call), nor a
  turn another of the visitor's agents asked for (visitor_agents): the asking
  reply holds the visitor's place while it waits for that turn.
* **Per creator.** Every public agent of one owner shares that owner's number:
  their plan's ``replies_at_once`` (creators.py; it holds even with the
  deck-wide cap off), or for admins the deck's ``per_owner`` (off with the
  cap). A reply starts only when the deck, its owner, its agent and its
  visitor all have room, so a creator at their number never holds up anyone
  else's visitors. Only visitors' replies count: the owner's own chats, their
  members' turns and their scheduled runs never wait here.
* **Fair share.** First come, first served, and a visitor holds at most one
  running reply at a time, whatever their lanes or agents (one code is one
  guest). Their next message waits behind everyone already waiting.
* **Place in line.** A waiting visitor gets ``fd_line`` frames:
  ``{"state": "waiting", "place": 3}`` when they join and each time their
  place changes (people joining behind don't change it), then ``{"state": "started"}`` (only after a wait),
  or ``{"state": "left", "reason": "cancelled"}`` when they leave it with Stop.
* **Nobody holds a place for ever.** A reply's place frees when its
  ``turn_end`` comes back, on any of the visitor's sockets. The agent goes on
  with a turn whose socket dropped, so such a reply keeps its place until a new
  socket's welcome says the visitor's lane is free, or ``ORPHAN_HOLD_S``. A
  waiting visitor whose socket dropped (a phone locking, a reload) keeps their
  place for ``REJOIN_S``: a new socket on the same agent and lane takes it
  back, along with the message (``back``, ``text``). Until then the people
  behind may pass them.
* **Sockets Flight Deck holds** (``conn.line_pinned``: a page sent from
  Captain for Chrome, visitor_browsers) share the visitor's lane with their
  open page but are nobody coming back: they take back no one's place, no
  other socket takes theirs, and their waiting messages leave the line when
  they close.

One Flight Deck process, one event loop: every change here is synchronous, so
nothing can race between a check and its write. Frames go out in order per
socket (:func:`post`).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from dataclasses import dataclass
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

FRAME = "fd_line"
SETTING_KEY = "fd:public-line"
DEFAULTS: dict[str, int] = {"max_running": 6, "per_agent": 0, "per_owner": 0, "max_waiting": 200}
# Bounds of each setting. max_running 0 turns the line off (no cap).
LIMITS: dict[str, tuple[int, int]] = {
    "max_running": (0, 500), "per_agent": (0, 500), "per_owner": (0, 500), "max_waiting": (1, 10_000),
}
AGENT_LIMIT_MAX = LIMITS["per_agent"][1]  # an agent's own limit: 0 (the deck's) to this
REJOIN_S = 60.0          # a waiting visitor who dropped off keeps their place this long
ORPHAN_HOLD_S = 120.0    # a running reply whose socket dropped holds its place at most this long
MAX_HOLD_S = 30 * 60.0   # a running reply nobody heard the end of
SWEEP_S = 5.0
TEXT_BACK_MAX = 4000     # the message a returning visitor is shown again
FULL_CODE = "line_full"
FULL_MESSAGE = ("Lots of visitors are talking to our agents right now and the line is full. "
                "Try again in a few minutes.")
# Slash commands that are model work and so wait their turn like a message.
_MODEL_COMMANDS = frozenset({"/compact"})


def needs_place(content: object) -> bool:
    """Whether a visitor's chat frame with this content waits in the line."""
    text = content.strip() if isinstance(content, str) else ""
    if not text:
        return False
    if text.startswith("/"):
        return text.split(None, 1)[0].lower() in _MODEL_COMMANDS
    return True


def clean_settings(raw: object) -> dict[str, int]:
    """The line's settings from what was stored or sent: known keys only,
    whole numbers inside :data:`LIMITS`, defaults for the rest."""
    out = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return out
    for key, (low, high) in LIMITS.items():
        value = raw.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        out[key] = max(low, min(high, number))
    return out


def clean_agent_limit(value: object) -> int:
    """An agent's own limit as sent: a whole number from 0 (the deck's
    ``per_agent`` applies) to :data:`AGENT_LIMIT_MAX`. ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Replies at once must be a whole number")
    if value < 0 or value > AGENT_LIMIT_MAX:
        raise ValueError(f"Replies at once must be between 0 and {AGENT_LIMIT_MAX}")
    return value


def _pinned(conn: Any) -> bool:
    """A socket Flight Deck holds itself (see the module doc)."""
    return getattr(conn, "line_pinned", False) is True


def post(conn: Any, frame: dict) -> None:
    """Send ``frame`` to ``conn`` after the line frames already on their way
    to it (one chain per socket keeps them in order). Never raises."""
    prev = getattr(conn, "_line_tail", None)

    async def run() -> None:
        if prev is not None:
            await prev  # never raises: each link swallows its own failure
        if getattr(conn, "closed", False):
            return
        try:
            await conn.send(frame)
        except Exception:
            pass  # the socket's own relay notices a dead browser

    try:
        conn._line_tail = asyncio.get_running_loop().create_task(run())
    except RuntimeError:
        pass  # no loop (a synchronous test): nothing to send on


@dataclass(eq=False)
class Entry:
    """One visitor message in the line, or running after it."""

    seq: int
    tid: str            # the turn id (``_fd_turn``)
    ref: str            # the agent
    sub: str            # the guest
    lane: str
    conn: Any           # the socket to tell and to send it on; None while away
    text: str
    joined: float
    outcome: asyncio.Future
    state: str = "waiting"          # waiting | running | done
    since: float = 0.0              # when it started running
    away_since: float | None = None
    place: int = 0                  # the place it was last told
    told: bool = False              # it was told a place, so it hears "started"
    back: bool = False              # its socket just came back: re-show the message

    @property
    def key(self) -> tuple[str, str, str]:
        return self.ref, self.sub, self.lane


class Line:
    def __init__(self) -> None:
        self.settings: dict[str, int] = dict(DEFAULTS)
        # Agents with a limit of their own (``public_agents.line_limit`` > 0).
        self.agent_limits: dict[str, int] = {}
        # Each public agent's owner, and each owner's number of their own: their
        # plan's replies at once (0: none), None for the deck's ``per_owner``
        # (admins). See :meth:`cap_for_owner`.
        self.owner_of: dict[str, str] = {}
        self.owner_caps: dict[str, int | None] = {}
        self.loaded = False
        self._seq = itertools.count(1)
        # Both insertion-ordered: ``waiting`` is the line itself.
        self.waiting: dict[str, Entry] = {}
        self.running: dict[str, Entry] = {}
        self._sweeper: asyncio.Task | None = None

    # ── Settings ──

    async def load(self, db: Any) -> None:
        """Read the deck's settings and the agents' own limits once (``save``
        and ``set_agent_limit`` keep them current)."""
        if self.loaded:
            return
        try:
            raw = await db.get_system_setting(SETTING_KEY)
            data = json.loads(raw) if raw else {}
            rows = await db.list_public_agents()
            limits = {str(r["agent_ref"]): int(r.get("line_limit") or 0) for r in rows}
            owners = {str(r["agent_ref"]): str(r.get("owner_id") or "") for r in rows}
            caps = {o: await _owner_cap(db, o) for o in set(owners.values()) if o}
        except Exception as exc:  # unreadable: run on the defaults, try again next time
            log.warning("Could not read the visitor line settings", error=type(exc).__name__)
            return
        self.settings = clean_settings(data)
        self.agent_limits = {ref: n for ref, n in limits.items() if n > 0}
        self.owner_of = {ref: o for ref, o in owners.items() if o}
        self.owner_caps = caps
        self.loaded = True

    async def save(self, db: Any, changes: dict) -> dict[str, int]:
        """Change some settings (``None`` keeps a value); a wider line starts
        whoever it now has room for."""
        await self.load(db)
        given = {k: v for k, v in changes.items() if v is not None}
        merged = clean_settings({**self.settings, **given})
        await db.set_system_setting(SETTING_KEY, json.dumps(merged))
        self.settings = merged
        self.loaded = True
        self.dispatch()
        return merged

    def set_agent_limit(self, ref: str, limit: int) -> None:
        """Agent ``ref``'s own limit changed (0: the deck's ``per_agent``
        again); a higher one starts whoever it now has room for."""
        if limit > 0:
            self.agent_limits[ref] = limit
        else:
            self.agent_limits.pop(ref, None)
        self.dispatch()

    def set_owner(self, ref: str, owner: str, cap: int | None) -> None:
        """Agent ``ref`` is ``owner``'s, whose own number is ``cap`` (see
        :meth:`cap_for_owner`); a higher one starts whoever it now has room for."""
        self.owner_of[ref] = owner
        self.owner_caps[owner] = cap
        self.dispatch()

    async def refresh_owners(self, db: Any, owner_id: str | None = None) -> None:
        """Read the owners' numbers again (every owner's, or ``owner_id``'s):
        their plan, its numbers or their role changed. Nothing to do before
        the line was first read: :meth:`load` reads them then."""
        if not self.loaded:
            return
        owners = {owner_id} if owner_id else set(self.owner_of.values())
        for owner in owners:
            if owner:
                self.owner_caps[owner] = await _owner_cap(db, owner)
        self.dispatch()

    def cap_for_owner(self, owner: str) -> int:
        """How many of ``owner``'s visitors' replies may run at once, across
        all their agents (0: no limit). A creator's plan number holds even with
        the deck-wide cap off; the deck's ``per_owner`` (admins) is off with it."""
        own = self.owner_caps.get(owner)
        if own is None:
            return self.settings["per_owner"] if self.on else 0
        return own

    def _plan_cap(self, ref: str) -> int:
        owner = self.owner_of.get(ref)
        return (self.owner_caps.get(owner) or 0) if owner else 0

    def limit_for(self, ref: str) -> int:
        """How many of agent ``ref``'s visitors' replies may run at once (0: no
        limit of its own). The deck's ``per_agent`` is off with its cap."""
        return self.agent_limits.get(ref) or (self.settings["per_agent"] if self.on else 0)

    @property
    def on(self) -> bool:
        """The deck-wide cap is on."""
        return self.settings["max_running"] > 0

    def on_for(self, ref: str) -> bool:
        """Agent ``ref``'s visitors wait in the line: the deck-wide cap is on,
        the agent has a limit of its own, or its owner's plan has one."""
        return self.on or ref in self.agent_limits or self._plan_cap(ref) > 0

    def full(self) -> bool:
        """A new message is refused: as many visitors are waiting as the line holds."""
        return len(self.waiting) >= self.settings["max_waiting"]

    # ── The line ──

    def enter(self, conn: Any, *, ref: str, sub: str, lane: str, tid: str,
              text: str = "") -> Entry:
        """A visitor's message joins the line. Its ``outcome`` resolves to
        ``"started"`` (send it now, on ``entry.conn``), ``"cancelled"`` (Stop)
        or ``"gone"`` (its visitor left). With a place free and nobody ahead,
        it has started by the time this returns, and nothing was sent."""
        entry = Entry(seq=next(self._seq), tid=tid, ref=ref, sub=sub, lane=lane, conn=conn,
                      text=text[:TEXT_BACK_MAX], joined=time.monotonic(),
                      outcome=asyncio.get_running_loop().create_future())
        self.waiting[tid] = entry
        self.dispatch()
        self._ensure_sweeper()
        return entry

    def dispatch(self) -> None:
        """Start whoever the line has room for, oldest first, and tell everyone
        still waiting their place when it changed."""
        cap = self.settings["max_running"] or float("inf")
        by_agent: dict[str, int] = {}
        by_owner: dict[str, int] = {}
        visitors_running: set[str] = set()
        for e in self.running.values():
            by_agent[e.ref] = by_agent.get(e.ref, 0) + 1
            owner = self.owner_of.get(e.ref, "")
            by_owner[owner] = by_owner.get(owner, 0) + 1
            visitors_running.add(e.sub)
        total = len(self.running)
        owner_caps: dict[str, float] = {}
        for e in list(self.waiting.values()):
            if total >= cap:
                break
            owner = self.owner_of.get(e.ref, "")
            if owner not in owner_caps:
                owner_caps[owner] = (self.cap_for_owner(owner) if owner else 0) or float("inf")
            if (e.conn is None or e.sub in visitors_running
                    or by_agent.get(e.ref, 0) >= (self.limit_for(e.ref) or float("inf"))
                    or by_owner.get(owner, 0) >= owner_caps[owner]):
                continue
            del self.waiting[e.tid]
            e.state, e.since = "running", time.monotonic()
            self.running[e.tid] = e
            total += 1
            by_agent[e.ref] = by_agent.get(e.ref, 0) + 1
            by_owner[owner] = by_owner.get(owner, 0) + 1
            visitors_running.add(e.sub)
            if e.told:
                post(e.conn, {"type": FRAME, "state": "started"})
            if not e.outcome.done():
                e.outcome.set_result("started")
        self._announce()

    def _announce(self) -> None:
        for place, e in enumerate(self.waiting.values(), start=1):
            if e.conn is None or (e.place == place and not e.back):
                continue
            frame: dict = {"type": FRAME, "state": "waiting", "place": place}
            if e.back:
                frame.update(back=True, text=e.text)
                e.back = False
            e.place, e.told = place, True
            post(e.conn, frame)

    def _drop(self, e: Entry, outcome: str) -> None:
        self.waiting.pop(e.tid, None)
        self.running.pop(e.tid, None)
        e.state = "done"
        if not e.outcome.done():
            e.outcome.set_result(outcome)

    def finished(self, tid: str) -> None:
        """A turn ended (its ``turn_end``, or it never reached the agent): its
        place goes to the next in line. Unknown ids do nothing."""
        e = self.running.get(tid) or self.waiting.get(tid)
        if e is None:
            return
        self._drop(e, "gone")
        self.dispatch()

    def leave(self, conn: Any) -> list[Entry]:
        """The visitor on ``conn`` pressed Stop: their waiting messages leave
        the line (a running reply is the agent's to stop)."""
        gone = [e for e in self.waiting.values() if e.conn is conn]
        for e in gone:
            self._drop(e, "cancelled")
        if gone:
            self.dispatch()
        return gone

    def conn_gone(self, conn: Any, *, rejoin: bool) -> None:
        """``conn`` closed. Its waiting messages keep their places for
        ``REJOIN_S`` when the visitor may come back (``rejoin``: the browser
        went, or the agent's socket dropped), else leave the line. Its running
        replies go on at the agent and keep their places (see the module doc).
        Nobody comes back on a socket Flight Deck held (``line_pinned``)."""
        if _pinned(conn):
            rejoin = False
        now = time.monotonic()
        dropped = False
        for e in list(self.waiting.values()):
            if e.conn is not conn:
                continue
            if rejoin:
                e.conn, e.away_since, e.place = None, now, 0
            else:
                self._drop(e, "gone")
                dropped = True
        for e in self.running.values():
            if e.conn is conn:
                e.conn, e.away_since = None, now
        if dropped:
            self.dispatch()

    def conn_back(self, conn: Any, *, busy: bool) -> list[str]:
        """A visitor's socket opened on (``conn.ref``, ``conn.sub``,
        ``conn.lane``) and the agent welcomed it, saying whether that lane is
        mid-turn (``busy``). Its waiting messages move to this socket; a reply
        left behind by a dropped socket keeps its place while ``busy``, else
        frees it. Returns the turn ids that moved here (now outstanding on it).
        A socket Flight Deck holds (``line_pinned``) takes nothing back, and
        the messages waiting on one stay on it."""
        if _pinned(conn):
            return []
        key = (conn.ref, conn.sub, conn.lane)
        moved: list[str] = []
        released = False
        for e in list(self.running.values()):
            if e.key != key or e.conn is not None:
                continue
            if busy:
                e.conn, e.away_since = conn, None
            else:
                self._drop(e, "gone")
                released = True
        for e in self.waiting.values():
            if e.key != key or e.conn is conn or _pinned(e.conn):
                continue
            e.conn, e.away_since, e.place, e.back = conn, None, 0, True
            moved.append(e.tid)
        if moved or released:
            self.dispatch()
        return moved

    def sweep(self, now: float | None = None) -> None:
        """Let go of visitors who didn't come back and replies nobody heard the end of."""
        now = time.monotonic() if now is None else now
        changed = False
        for e in list(self.waiting.values()):
            if e.conn is None and e.away_since is not None and now - e.away_since >= REJOIN_S:
                self._drop(e, "gone")
                changed = True
        for e in list(self.running.values()):
            orphaned = (e.conn is None and e.away_since is not None
                        and now - e.away_since >= ORPHAN_HOLD_S)
            if orphaned or now - e.since >= MAX_HOLD_S:
                self._drop(e, "gone")
                changed = True
        if changed:
            self.dispatch()

    def _ensure_sweeper(self) -> None:
        if self._sweeper is not None and not self._sweeper.done():
            return
        try:
            self._sweeper = asyncio.get_running_loop().create_task(self._sweep_loop())
        except RuntimeError:
            self._sweeper = None

    async def _sweep_loop(self) -> None:
        while self.waiting or self.running:
            await asyncio.sleep(SWEEP_S)
            try:
                self.sweep()
            except Exception as exc:  # never let the line stop sweeping
                log.warning("Visitor line sweep failed", error=type(exc).__name__)

    # ── Views ──

    def snapshot(self) -> dict:
        """The line now, for the admin console: no visitor's name or message.
        ``owners``: each owner with replies running or waiting, and their number."""
        now = time.monotonic()
        agents: dict[str, dict[str, int]] = {}
        owners: dict[str, dict[str, int]] = {}
        for state, entries in (("running", self.running), ("waiting", self.waiting)):
            for e in entries.values():
                agents.setdefault(e.ref, {"running": 0, "waiting": 0})[state] += 1
                owner = self.owner_of.get(e.ref, "")
                if owner:
                    owners.setdefault(owner, {"running": 0, "waiting": 0,
                                              "cap": self.cap_for_owner(owner)})[state] += 1
        longest = max((now - e.joined for e in self.waiting.values()), default=0.0)
        return {
            "settings": dict(self.settings),
            "running": len(self.running),
            "waiting": len(self.waiting),
            "longest_wait_s": int(longest),
            "agents": agents,
            "owners": owners,
        }

    def owner_now(self, owner: str) -> dict[str, int]:
        """``owner``'s visitors' replies running and waiting now, and their number."""
        running = sum(1 for e in self.running.values() if self.owner_of.get(e.ref) == owner)
        waiting = sum(1 for e in self.waiting.values() if self.owner_of.get(e.ref) == owner)
        return {"running": running, "waiting": waiting, "cap": self.cap_for_owner(owner)}


async def _owner_cap(db: Any, owner: str) -> int | None:
    """An owner's own number from their account (creators.reply_cap); None
    (the deck's per_owner) when it can't be read."""
    from captain_claw.flight_deck import creators

    try:
        return creators.reply_cap(await db.get_user_by_id(owner))
    except Exception:  # noqa: BLE001 — the deck's number until it can be read
        return None


LINE = Line()


def reset() -> None:
    """A fresh line (tests)."""
    global LINE
    LINE = Line()
