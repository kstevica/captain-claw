"""The line for public agents' visitors (docs/public-agents-plan.md §5.7a).

Pinned here:

* the line itself (``public_line.Line``): first come, first served under a
  deck-wide cap; one running reply per visitor; the per-agent ceiling, and an
  agent's own limit replacing it (also with the deck's cap off); places
  told only when they change; Stop; a full line; a visitor who drops off and
  comes back (their place, their message) or doesn't (the people behind move
  up); a socket Flight Deck holds (Captain for Chrome) taking nobody's place;
  replies whose socket dropped; the sweeper's limits; the settings;
* the socket: a visitor's message waits for a place and goes to the agent when
  the reply ahead ends; Stop leaves the line and gives the message back to the
  day's allowance; a full line refuses before counting; slash commands and an
  off line skip it; a visitor who reconnects keeps their place;
* the admin routes: reading and changing the settings, admins only; an
  agent's own limit set on its page's settings, kept across a restart.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from captain_claw.flight_deck import public_line as pl
from captain_claw.flight_deck import speaker_grants as sg
from captain_claw.flight_deck import usage_quota
from test_flight_deck import test_public_agents as tpa
from test_flight_deck.test_agent_sharing import (
    ADMIN,
    HTTP_FD,
    MEMBER,
    _client,
    _hdr,
    _recv_json,
)
from test_flight_deck.test_public_agents import (
    REF,
    _guest_id,
    _make_code,
    _open_visitor,
    _publish,
    _visitor_token,
)

# test_public_agents' decks: ``pdeck`` (HTTP) and ``pws`` (the sockets, a fake agent).
pdeck = tpa.pdeck
pws = tpa.pws


@pytest.fixture(autouse=True)
def _fresh_line():
    pl.reset()
    yield
    pl.reset()


# ── The line itself ───────────────────────────────────────────────────────


class Conn:
    """A visitor's socket as the line sees it."""

    def __init__(self, sub: str, ref: str = "agent-x", lane: str = "A"):
        self.sub, self.ref, self.lane = sub, ref, lane
        self.closed = False
        self.sent: list[dict] = []

    async def send(self, frame: dict) -> None:
        self.sent.append(frame)

    def line_frames(self) -> list[dict]:
        return [f for f in self.sent if f.get("type") == pl.FRAME]


def _line(**settings) -> pl.Line:
    line = pl.Line()
    line.settings = pl.clean_settings({**pl.DEFAULTS, **settings})
    line.loaded = True
    return line


_tids = iter(range(1, 1_000_000))


def _enter(line: pl.Line, conn: Conn, text: str = "hi") -> pl.Entry:
    return line.enter(conn, ref=conn.ref, sub=conn.sub, lane=conn.lane,
                      tid=f"t{next(_tids)}", text=text)


async def _settle() -> None:
    """Let the posted frames go out."""
    for _ in range(5):
        await asyncio.sleep(0)


class TestOrder:
    async def test_first_come_first_served_under_the_cap(self):
        line = _line(max_running=2)
        conns = [Conn(f"v{i}") for i in range(4)]
        entries = [_enter(line, c) for c in conns]
        await _settle()
        assert [e.state for e in entries] == ["running", "running", "waiting", "waiting"]
        assert entries[0].outcome.result() == "started"
        # Started at once: nothing to tell them.
        assert conns[0].sent == [] and conns[1].sent == []
        assert conns[2].line_frames() == [
            {"type": pl.FRAME, "state": "waiting", "place": 1}]
        assert conns[3].line_frames() == [
            {"type": pl.FRAME, "state": "waiting", "place": 2}]
        line.finished(entries[0].tid)
        await _settle()
        assert entries[2].state == "running" and entries[2].outcome.result() == "started"
        assert conns[2].line_frames()[-1] == {"type": pl.FRAME, "state": "started"}
        assert conns[3].line_frames()[-1] == {
            "type": pl.FRAME, "state": "waiting", "place": 1}
        assert entries[0].outcome.result() == "started"  # set once, never changed

    async def test_a_place_is_told_only_when_it_changes(self):
        line = _line(max_running=1)
        ahead, me = Conn("a"), Conn("b")
        _enter(line, ahead)
        _enter(line, me)
        _enter(line, Conn("c"))  # joins behind: my place doesn't move
        await _settle()
        assert [f["place"] for f in me.line_frames()] == [1]

    async def test_one_running_reply_per_visitor(self):
        line = _line(max_running=5)
        me, other = Conn("me"), Conn("other")
        first = _enter(line, me)
        second = _enter(line, me)  # a second message while the first runs
        theirs = _enter(line, other)
        await _settle()
        assert first.state == "running" and second.state == "waiting"
        assert theirs.state == "running"  # passes my second: one place each
        line.finished(first.tid)
        assert second.state == "running"

    async def test_one_visitor_across_lanes_and_agents(self):
        line = _line(max_running=5)
        _enter(line, Conn("me", ref="agent-x", lane="A"))
        e = _enter(line, Conn("me", ref="agent-y", lane="B"))
        assert e.state == "waiting"

    async def test_per_agent_ceiling(self):
        line = _line(max_running=5, per_agent=1)
        x1 = _enter(line, Conn("a", ref="x"))
        x2 = _enter(line, Conn("b", ref="x"))
        y1 = _enter(line, Conn("c", ref="y"))
        assert (x1.state, x2.state, y1.state) == ("running", "waiting", "running")
        line.finished(x1.tid)
        assert x2.state == "running"

    async def test_no_cap_when_off(self):
        line = _line(max_running=0)
        assert not line.on and not line.full()
        entries = [_enter(line, Conn(f"v{i}")) for i in range(20)]
        assert all(e.state == "running" for e in entries)

    async def test_an_agents_own_limit_replaces_the_decks(self):
        line = _line(max_running=10, per_agent=1)
        line.agent_limits = {"x": 2}
        xs = [_enter(line, Conn(f"x{i}", ref="x")) for i in range(3)]
        ys = [_enter(line, Conn(f"y{i}", ref="y")) for i in range(2)]
        assert [e.state for e in xs] == ["running", "running", "waiting"]
        assert [e.state for e in ys] == ["running", "waiting"]  # the deck's 1
        line.agent_limits = {"x": 1, "y": 3}  # lower for x, higher for y
        line.finished(xs[0].tid)
        assert xs[2].state == "waiting"  # x still has one running, its limit
        assert ys[1].state == "running"

    async def test_an_agents_own_limit_holds_with_the_deck_cap_off(self):
        line = _line(max_running=0, per_agent=3)
        line.agent_limits = {"x": 1}
        assert line.on_for("x") and not line.on_for("y")
        assert line.limit_for("y") == 0  # the deck's per_agent is off with its cap
        x1 = _enter(line, Conn("a", ref="x"))
        x2 = _enter(line, Conn("b", ref="x"))
        assert (x1.state, x2.state) == ("running", "waiting")

    async def test_changing_an_agents_limit(self):
        line = _line(max_running=10, per_agent=1)
        line.set_agent_limit("x", 1)
        a = _enter(line, Conn("a", ref="x"))
        b = _enter(line, Conn("b", ref="x"))
        assert b.state == "waiting"
        line.set_agent_limit("x", 2)  # room now: b starts
        assert (a.state, b.state) == ("running", "running")
        line.set_agent_limit("x", 0)
        assert line.agent_limits == {} and line.limit_for("x") == 1

    def test_clean_agent_limit(self):
        assert pl.clean_agent_limit(0) == 0
        assert pl.clean_agent_limit(pl.AGENT_LIMIT_MAX) == pl.AGENT_LIMIT_MAX
        for bad in (-1, pl.AGENT_LIMIT_MAX + 1, "3", True, 2.5, None):
            with pytest.raises(ValueError):
                pl.clean_agent_limit(bad)

    async def test_full(self):
        line = _line(max_running=1, max_waiting=2)
        _enter(line, Conn("a"))
        _enter(line, Conn("b"))
        assert not line.full()
        _enter(line, Conn("c"))
        assert line.full()

    async def test_unknown_turn_ends_change_nothing(self):
        line = _line(max_running=1)
        e = _enter(line, Conn("a"))
        line.finished("no-such-turn")
        assert e.state == "running" and line.snapshot()["running"] == 1


class TestLeaving:
    async def test_stop_leaves_and_the_next_move_up(self):
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        me, behind = Conn("b"), Conn("c")
        mine = _enter(line, me)
        theirs = _enter(line, behind)
        await _settle()
        assert [e.tid for e in line.leave(me)] == [mine.tid]
        await _settle()
        assert mine.outcome.result() == "cancelled" and mine.state == "done"
        assert behind.line_frames()[-1]["place"] == 1
        assert theirs.state == "waiting"

    async def test_stop_doesnt_touch_a_running_reply(self):
        line = _line(max_running=1)
        me = Conn("a")
        mine = _enter(line, me)
        assert line.leave(me) == [] and mine.state == "running"

    async def test_a_closed_visit_leaves(self):
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        me, behind = Conn("b"), Conn("c")
        mine = _enter(line, me)
        _enter(line, behind)
        line.conn_gone(me, rejoin=False)
        assert mine.outcome.result() == "gone"
        assert line.snapshot()["waiting"] == 1

    async def test_coming_back_keeps_the_place_and_the_message(self):
        line = _line(max_running=1)
        ahead = _enter(line, Conn("a"))
        me = Conn("b")
        mine = _enter(line, me, text="my question")
        await _settle()
        line.conn_gone(me, rejoin=True)
        assert mine.conn is None and mine.state == "waiting"
        new = Conn("b")
        assert line.conn_back(new, busy=False) == [mine.tid]
        await _settle()
        assert mine.conn is new
        assert new.line_frames() == [{"type": pl.FRAME, "state": "waiting", "place": 1,
                                      "back": True, "text": "my question"}]
        line.finished(ahead.tid)
        await _settle()
        assert mine.outcome.result() == "started"
        assert new.line_frames()[-1] == {"type": pl.FRAME, "state": "started"}

    async def test_the_people_behind_pass_someone_away(self):
        line = _line(max_running=1)
        ahead = _enter(line, Conn("a"))
        away = Conn("b")
        theirs = _enter(line, away)
        behind = _enter(line, Conn("c"))
        line.conn_gone(away, rejoin=True)
        line.finished(ahead.tid)
        assert behind.state == "running" and theirs.state == "waiting"

    async def test_back_on_another_lane_isnt_them(self):
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        me = Conn("b", lane="A")
        mine = _enter(line, me)
        line.conn_gone(me, rejoin=True)
        assert line.conn_back(Conn("b", lane="B"), busy=False) == []
        assert mine.conn is None

    async def test_a_held_socket_takes_no_ones_place(self):
        # A page sent from Captain for Chrome: the visitor's lane, its own socket.
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        page = Conn("b")
        mine = _enter(line, page)
        browser = Conn("b")
        browser.line_pinned = True
        assert line.conn_back(browser, busy=False) == []
        assert mine.conn is page

    async def test_a_held_sockets_message_stays_on_it(self):
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        browser = Conn("b")
        browser.line_pinned = True
        sent = _enter(line, browser)
        assert line.conn_back(Conn("b"), busy=False) == []
        assert sent.conn is browser

    async def test_a_held_socket_that_closes_leaves(self):
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        browser = Conn("b")
        browser.line_pinned = True
        sent = _enter(line, browser)
        line.conn_gone(browser, rejoin=True)
        assert sent.outcome.result() == "gone" and line.snapshot()["waiting"] == 0

    async def test_away_too_long_loses_the_place(self):
        line = _line(max_running=1)
        _enter(line, Conn("a"))
        me = Conn("b")
        mine = _enter(line, me)
        line.conn_gone(me, rejoin=True)
        line.sweep(time.monotonic() + pl.REJOIN_S - 1)
        assert mine.state == "waiting"
        line.sweep(time.monotonic() + pl.REJOIN_S + 1)
        assert mine.outcome.result() == "gone" and line.snapshot()["waiting"] == 0


class TestOrphans:
    """A running reply whose socket dropped: the agent goes on with it."""

    async def test_held_while_the_agent_is_busy(self):
        line = _line(max_running=1)
        me = Conn("a")
        mine = _enter(line, me)
        behind = _enter(line, Conn("b"))
        line.conn_gone(me, rejoin=True)
        assert mine.state == "running" and behind.state == "waiting"
        new = Conn("a")
        line.conn_back(new, busy=True)
        assert mine.conn is new and mine.state == "running"
        line.finished(mine.tid)  # its turn_end, on the new socket
        assert behind.state == "running"

    async def test_freed_when_the_agent_says_the_lane_is_free(self):
        line = _line(max_running=1)
        me = Conn("a")
        mine = _enter(line, me)
        behind = _enter(line, Conn("b"))
        line.conn_gone(me, rejoin=True)
        line.conn_back(Conn("a"), busy=False)
        assert mine.state == "done" and behind.state == "running"

    async def test_freed_after_the_hold(self):
        line = _line(max_running=1)
        me = Conn("a")
        mine = _enter(line, me)
        behind = _enter(line, Conn("b"))
        line.conn_gone(me, rejoin=True)
        line.sweep(time.monotonic() + pl.ORPHAN_HOLD_S + 1)
        assert mine.state == "done" and behind.state == "running"

    async def test_nothing_runs_for_ever(self):
        line = _line(max_running=1)
        mine = _enter(line, Conn("a"))
        behind = _enter(line, Conn("b"))
        line.sweep(time.monotonic() + pl.MAX_HOLD_S - 5)
        assert mine.state == "running"
        line.sweep(time.monotonic() + pl.MAX_HOLD_S + 1)
        assert mine.state == "done" and behind.state == "running"


class TestSettings:
    def test_clean(self):
        assert pl.clean_settings(None) == pl.DEFAULTS
        assert pl.clean_settings({"max_running": "3", "per_agent": True, "junk": 1}) == {
            **pl.DEFAULTS, "max_running": 3}
        assert pl.clean_settings({"max_running": -4, "max_waiting": 0, "per_agent": 10**9,
                                  "per_owner": -1}) == {
            "max_running": 0, "max_waiting": 1, "per_agent": pl.LIMITS["per_agent"][1], "per_owner": 0}
        assert pl.clean_settings({"max_running": "lots"})["max_running"] == pl.DEFAULTS["max_running"]

    def test_what_waits(self):
        assert pl.needs_place("hello")
        assert pl.needs_place("  /compact now")
        assert not pl.needs_place("/help")
        assert not pl.needs_place("/new")
        assert not pl.needs_place("   ")
        assert not pl.needs_place(None)

    async def test_save_load_and_a_wider_line_starts_people(self):
        stored: dict[str, str] = {}

        class DB:
            async def get_system_setting(self, key):
                return stored.get(key)

            async def set_system_setting(self, key, value):
                stored[key] = value

            async def list_public_agents(self):
                return [{"agent_ref": "x", "line_limit": 2}, {"agent_ref": "y", "line_limit": 0}]

        line = pl.Line()
        await line.load(DB())
        assert line.settings == pl.DEFAULTS
        await line.save(DB(), {"max_running": 1})
        a = _enter(line, Conn("a"))
        b = _enter(line, Conn("b"))
        assert b.state == "waiting"
        merged = await line.save(DB(), {"max_running": 2, "per_agent": None})
        assert merged == {**pl.DEFAULTS, "max_running": 2}
        assert a.state == b.state == "running"
        again = pl.Line()
        await again.load(DB())
        assert again.settings == merged
        # The agents' own limits come with it (0: the deck's).
        assert again.agent_limits == {"x": 2}

    async def test_snapshot_names_nobody(self):
        line = _line(max_running=1)
        _enter(line, Conn("visitor-1", ref="x"), text="a private question")
        _enter(line, Conn("visitor-2", ref="x"), text="another one")
        snap = line.snapshot()
        assert snap["running"] == 1 and snap["waiting"] == 1
        assert snap["agents"] == {"x": {"running": 1, "waiting": 1}}
        text = json.dumps(snap)
        assert "visitor-" not in text and "question" not in text


class TestOwners:
    """Per creator (creators plan C2): every public agent of one owner shares
    that owner's number."""

    def _owned(self, **settings) -> pl.Line:
        line = _line(**settings)
        line.owner_of = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
        line.owner_caps = {"A": 2, "B": 3, "C": None}   # C: an admin
        return line

    async def test_one_creator_at_their_number_never_holds_up_another(self):
        line = self._owned(max_running=10)
        mine = [_enter(line, Conn(f"x{i}", ref=("a1", "a2")[i % 2])) for i in range(5)]
        theirs = _enter(line, Conn("late", ref="b1"))  # joins behind A's queue
        assert [e.state for e in mine] == ["running", "running", "waiting", "waiting", "waiting"]
        assert theirs.state == "running"
        line.finished(mine[0].tid)
        assert mine[2].state == "running" and mine[3].state == "waiting"

    async def test_the_deck_is_still_the_outer_bound(self):
        line = self._owned(max_running=3)
        es = [_enter(line, Conn(f"b{i}", ref="b1")) for i in range(3)]
        es.append(_enter(line, Conn("a", ref="a1")))
        assert [e.state for e in es] == ["running", "running", "running", "waiting"]

    async def test_with_the_agents_own_limit_the_lower_holds(self):
        line = self._owned(max_running=10)
        line.agent_limits = {"b1": 1}
        a, b = _enter(line, Conn("p", ref="b1")), _enter(line, Conn("q", ref="b1"))
        assert (a.state, b.state) == ("running", "waiting")  # B's 3, the agent's 1

    async def test_a_plan_number_holds_with_the_deck_cap_off(self):
        line = self._owned(max_running=0, per_owner=1)
        assert line.on_for("a1") and not line.on_for("c1") and not line.on_for("zz")
        es = [_enter(line, Conn(f"v{i}", ref="a1")) for i in range(3)]
        assert [e.state for e in es] == ["running", "running", "waiting"]
        cs = [_enter(line, Conn(f"c{i}", ref="c1")) for i in range(3)]
        assert all(e.state == "running" for e in cs)  # per_owner is off with the cap

    async def test_admins_get_the_decks_per_owner(self):
        line = self._owned(max_running=10, per_owner=2)
        cs = [_enter(line, Conn(f"c{i}", ref="c1")) for i in range(3)]
        assert [e.state for e in cs] == ["running", "running", "waiting"]
        line.settings["per_owner"] = 0  # none: as before creators
        line.dispatch()
        assert cs[2].state == "running"

    async def test_an_unknown_owner_runs_as_before(self):
        line = _line(max_running=10)
        es = [_enter(line, Conn(f"v{i}", ref="loose")) for i in range(4)]
        assert all(e.state == "running" for e in es)

    async def test_a_higher_number_starts_who_it_has_room_for(self):
        line = self._owned(max_running=10)
        es = [_enter(line, Conn(f"v{i}", ref="a1")) for i in range(3)]
        assert es[2].state == "waiting"
        line.set_owner("a1", "A", 3)
        assert es[2].state == "running"
        line.set_owner("a1", "A", 0)  # 0: no number of their own
        assert line.cap_for_owner("A") == 0

    async def test_load_and_refresh_read_the_owners(self):
        users = {"A": {"id": "A", "role": "user", "metadata": json.dumps({"replies_at_once": 4})},
                 "C": {"id": "C", "role": "admin", "metadata": "{}"}}

        class DB:
            async def get_system_setting(self, key):
                return None

            async def list_public_agents(self):
                return [{"agent_ref": "a1", "owner_id": "A", "line_limit": 0},
                        {"agent_ref": "c1", "owner_id": "C", "line_limit": 0}]

            async def get_user_by_id(self, uid):
                return users.get(uid)

        line = pl.Line()
        await line.refresh_owners(DB())  # before the first read: nothing
        assert line.owner_caps == {}
        await line.load(DB())
        assert line.owner_of == {"a1": "A", "c1": "C"}
        assert line.owner_caps == {"A": 4, "C": None}
        users["A"]["metadata"] = json.dumps({"replies_at_once": 1})
        await line.refresh_owners(DB(), "A")
        assert line.owner_caps["A"] == 1

    async def test_the_snapshot_counts_owners_and_names_nobody(self):
        line = self._owned(max_running=10)
        for i in range(3):
            _enter(line, Conn(f"visitor-{i}", ref="a1"), text="a private question")
        snap = line.snapshot()
        assert snap["owners"] == {"A": {"running": 2, "waiting": 1, "cap": 2}}
        assert line.owner_now("A") == {"running": 2, "waiting": 1, "cap": 2}
        assert line.owner_now("B") == {"running": 0, "waiting": 0, "cap": 3}
        assert "visitor-" not in json.dumps(snap)

    async def test_load(self):
        """Many visitors, three owners, random arrivals, ends and Stops: no cap
        is ever passed, and nobody waits while every number they're under
        has room (so one owner at their number never delays another's)."""
        import random

        rng = random.Random(20261208)
        line = _line(max_running=8, per_agent=0, per_owner=2)
        line.owner_of = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "b3": "B", "c1": "C"}
        line.owner_caps = {"A": 2, "B": 4, "C": None}
        line.agent_limits = {"b1": 1, "c1": 3}
        conns = {}
        refs = list(line.owner_of)

        def check() -> None:
            running = list(line.running.values())
            assert len(running) <= line.settings["max_running"]
            subs = [e.sub for e in running]
            assert len(subs) == len(set(subs))
            for owner in line.owner_caps:
                n = sum(1 for e in running if line.owner_of[e.ref] == owner)
                cap = line.cap_for_owner(owner)
                assert not cap or n <= cap, (owner, n, cap)
            for ref in refs:
                n = sum(1 for e in running if e.ref == ref)
                lim = line.limit_for(ref)
                assert not lim or n <= lim, (ref, n, lim)
            full = len(running) >= line.settings["max_running"]
            for e in line.waiting.values():
                owner = line.owner_of[e.ref]
                blocked = (full or e.conn is None or e.sub in subs
                           or (line.limit_for(e.ref) and sum(1 for r in running if r.ref == e.ref)
                               >= line.limit_for(e.ref))
                           or (line.cap_for_owner(owner) and sum(
                               1 for r in running if line.owner_of[r.ref] == owner)
                               >= line.cap_for_owner(owner)))
                assert blocked, f"{e.ref} waits with room"

        peak = 0
        started_at_once = {"A": 0, "B": 0, "C": 0}
        joined = {"A": 0, "B": 0, "C": 0}
        for _ in range(4000):
            op = rng.random()
            if op < 0.5 or not line.running:
                ref = rng.choice(refs)
                sub = f"v{rng.randrange(60)}"
                conn = conns.setdefault((sub, ref), Conn(sub, ref=ref))
                e = _enter(line, conn)
                joined[line.owner_of[ref]] += 1
                started_at_once[line.owner_of[ref]] += e.state == "running"
            elif op < 0.9:
                line.finished(rng.choice(list(line.running)))
            elif line.waiting:
                line.leave(rng.choice(list(line.waiting.values())).conn)
            check()
            peak = max(peak, len(line.waiting))
        await _settle()
        assert peak >= 10  # the line was busy: people waited
        # Everyone got turns: no owner was starved by another's queue.
        assert all(n > 0 for n in started_at_once.values()), started_at_once


# ── The socket ────────────────────────────────────────────────────────────


def _set_line(env, **settings) -> dict:
    r = env.client.put(f"{HTTP_FD}/fd/public-agents/line", json=settings, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()


def _agent_chats(agent, n: int, timeout: float = 5.0) -> list[tuple[int, dict]]:
    """The chats the agent got, with the index of the socket each came on."""
    with agent._cv:
        assert agent._cv.wait_for(
            lambda: len([f for _, f in agent.frames if f["type"] == "chat"]) >= n, timeout
        ), agent.frames
        return [(i, f) for i, f in agent.frames if f["type"] == "chat"]


def _agent_frames_now(agent) -> list[dict]:
    with agent._cv:
        return [f for _, f in agent.frames]


def _turn_end(env, conn_idx: int, tid: str) -> None:
    env.agent.push(conn_idx, {"type": "status", "status": "ready", "turn_end": tid})


class TestLineSocket:
    def test_waits_for_a_place(self, pws):
        _set_line(pws, max_running=1)
        a = _open_visitor(pws, _visitor_token(pws))
        b = _open_visitor(pws, _visitor_token(pws, _make_code(pws)))
        try:
            a[1].send_json({"type": "chat", "content": "one"})
            (idx, first), = _agent_chats(pws.agent, 1)
            b[1].send_json({"type": "chat", "content": "two"})
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "waiting", "place": 1}
            assert [f["content"] for f in _agent_frames_now(pws.agent)
                    if f["type"] == "chat"] == ["one"]
            _turn_end(pws, idx, first["_fd_turn"])
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "started"}
            chats = _agent_chats(pws.agent, 2)
            second = chats[1][1]
            assert second["content"] == "two" and chats[1][0] != idx
            # Its grant is minted when it goes, not while it waits.
            g = sg.lookup(second[sg.CHAT_GRANT_FIELD])
            assert g is not None and g.public and g.turn == second["_fd_turn"]
        finally:
            b[0].__exit__(None, None, None)
            a[0].__exit__(None, None, None)

    def test_stop_leaves_the_line_and_gives_the_message_back(self, pws):
        _set_line(pws, max_running=1)
        a = _open_visitor(pws, _visitor_token(pws))
        code = _make_code(pws)
        b = _open_visitor(pws, _visitor_token(pws, code))
        guest = pws.portal.call(_guest_id, pws.db, code["id"])
        day = usage_quota.today()
        try:
            a[1].send_json({"type": "chat", "content": "one"})
            (idx, first), = _agent_chats(pws.agent, 1)
            b[1].send_json({"type": "chat", "content": "two"})
            assert _recv_json(b[1])["state"] == "waiting"
            assert pws.portal.call(pws.db.get_daily_usage, guest, day)["messages"] == 1
            b[1].send_json({"type": "cancel"})
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "left", "reason": "cancelled"}
            end = _recv_json(b[1])
            assert end["type"] == "status" and end["turn_end"]
            assert pws.portal.call(pws.db.get_daily_usage, guest, day)["messages"] == 0
            # The Stop still reaches the agent (two contexts, one chat, the cancel).
            assert pws.agent.wait_frames(4)[-1]["type"] == "cancel"
            _turn_end(pws, idx, first["_fd_turn"])
            time.sleep(0.3)
            # Nothing of B's reaches the agent: the place went to nobody.
            assert [f["content"] for f in _agent_frames_now(pws.agent)
                    if f["type"] == "chat"] == ["one"]
            assert pl.LINE.snapshot()["running"] == 0
        finally:
            b[0].__exit__(None, None, None)
            a[0].__exit__(None, None, None)

    def test_a_full_line_refuses_before_counting(self, pws):
        _set_line(pws, max_running=1, max_waiting=1)
        a = _open_visitor(pws, _visitor_token(pws))
        b = _open_visitor(pws, _visitor_token(pws, _make_code(pws)))
        code = _make_code(pws)
        c = _open_visitor(pws, _visitor_token(pws, code))
        guest = pws.portal.call(_guest_id, pws.db, code["id"])
        try:
            a[1].send_json({"type": "chat", "content": "one"})
            _agent_chats(pws.agent, 1)
            b[1].send_json({"type": "chat", "content": "two"})
            assert _recv_json(b[1])["state"] == "waiting"
            c[1].send_json({"type": "chat", "content": "three"})
            refused = _recv_json(c[1])
            assert refused == {"type": "error", "code": pl.FULL_CODE, "message": pl.FULL_MESSAGE}
            assert _recv_json(c[1])["turn_end"]
            day = usage_quota.today()
            assert pws.portal.call(pws.db.get_daily_usage, guest, day)["messages"] == 0
        finally:
            c[0].__exit__(None, None, None)
            b[0].__exit__(None, None, None)
            a[0].__exit__(None, None, None)

    def test_slash_commands_and_an_off_line_skip_it(self, pws):
        _set_line(pws, max_running=1)
        a = _open_visitor(pws, _visitor_token(pws))
        b = _open_visitor(pws, _visitor_token(pws, _make_code(pws)))
        try:
            a[1].send_json({"type": "chat", "content": "one"})
            _agent_chats(pws.agent, 1)
            b[1].send_json({"type": "chat", "content": "/help"})
            assert [f["content"] for _, f in _agent_chats(pws.agent, 2)] == ["one", "/help"]
            _set_line(pws, max_running=0)
            b[1].send_json({"type": "chat", "content": "two"})
            assert [f["content"] for _, f in _agent_chats(pws.agent, 3)][-1] == "two"
        finally:
            b[0].__exit__(None, None, None)
            a[0].__exit__(None, None, None)

    def test_an_agents_own_limit_with_the_deck_cap_off(self, pws):
        _set_line(pws, max_running=0)
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "line_limit": 1},
                           headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        a = _open_visitor(pws, _visitor_token(pws))
        b = _open_visitor(pws, _visitor_token(pws, _make_code(pws)))
        try:
            a[1].send_json({"type": "chat", "content": "one"})
            (idx, first), = _agent_chats(pws.agent, 1)
            b[1].send_json({"type": "chat", "content": "two"})
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "waiting", "place": 1}
            _turn_end(pws, idx, first["_fd_turn"])
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "started"}
            assert _agent_chats(pws.agent, 2)[1][1]["content"] == "two"
        finally:
            b[0].__exit__(None, None, None)
            a[0].__exit__(None, None, None)

    def test_reconnecting_keeps_the_place(self, pws):
        _set_line(pws, max_running=1)
        a = _open_visitor(pws, _visitor_token(pws))
        b_token = _visitor_token(pws, _make_code(pws))
        b = _open_visitor(pws, b_token)
        try:
            a[1].send_json({"type": "chat", "content": "one"})
            (idx, first), = _agent_chats(pws.agent, 1)
            b[1].send_json({"type": "chat", "content": "two"})
            assert _recv_json(b[1])["state"] == "waiting"
            b[0].__exit__(None, None, None)  # the phone locks
            deadline = time.monotonic() + 5
            while pl.LINE.waiting and next(iter(pl.LINE.waiting.values())).conn is not None:
                assert time.monotonic() < deadline
                time.sleep(0.02)
            b = _open_visitor(pws, b_token)
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "waiting", "place": 1,
                                        "back": True, "text": "two"}
            _turn_end(pws, idx, first["_fd_turn"])
            assert _recv_json(b[1]) == {"type": "fd_line", "state": "started"}
            chats = _agent_chats(pws.agent, 2)
            assert chats[1][1]["content"] == "two"
            assert chats[1][0] == len(pws.agent.conns) - 1  # on the new socket
        finally:
            b[0].__exit__(None, None, None)
            a[0].__exit__(None, None, None)


class TestLineRoutes:
    async def test_admins_read_and_change_it(self, pdeck):
        async with _client() as c:
            r = await c.get("/fd/public-agents/line", headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json()["settings"] == pl.DEFAULTS
            assert {"running", "waiting", "longest_wait_s", "agents"} <= set(r.json())
            r = await c.put("/fd/public-agents/line", json={"max_running": 2, "max_waiting": 0},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json()["settings"] == {**pl.DEFAULTS, "max_running": 2, "max_waiting": 1}
            assert json.loads(await pdeck.db.get_system_setting(pl.SETTING_KEY)) == r.json()["settings"]
            r = await c.get("/fd/public-agents/line", headers=_hdr(MEMBER))
            assert r.status_code == 403
            r = await c.put("/fd/public-agents/line", json={"max_running": 9},
                            headers=_hdr(MEMBER))
            assert r.status_code == 403
            assert pl.LINE.settings["max_running"] == 2

    async def test_the_console_shows_the_line(self, pdeck):
        async with _client() as c:
            await _publish(c)
            r = await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["line"]["settings"] == pl.DEFAULTS
            assert body["agents"][0]["line"] == {"running": 0, "waiting": 0}

    async def test_an_agents_own_limit(self, pdeck):
        async with _client() as c:
            state = await _publish(c)
            assert state["public"]["line_limit"] == 0
            assert state["line"] == {"max_running": pl.DEFAULTS["max_running"],
                                     "per_agent": pl.DEFAULTS["per_agent"],
                                     "max_limit": pl.AGENT_LIMIT_MAX, "running": 0, "waiting": 0,
                                     # An admin's agents: the deck's per_owner (0, none).
                                     "owner": {"running": 0, "waiting": 0, "cap": 0, "plan": False}}
            for bad in ("3", -1, pl.AGENT_LIMIT_MAX + 1, True, 1.5):
                r = await c.put("/fd/public-agents", json={"ref": REF, "line_limit": bad},
                                headers=_hdr(ADMIN))
                assert r.status_code == 400, (bad, r.text)
            assert pl.LINE.agent_limits == {}
            r = await c.put("/fd/public-agents", json={"ref": REF, "line_limit": 3},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json()["public"]["line_limit"] == 3
            assert pl.LINE.agent_limits == {REF: 3}
            assert (await pdeck.db.get_public_agent(REF))["line_limit"] == 3
            r = await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))
            assert r.json()["agents"][0]["line_limit"] == 3
            # A restart: the line reads it back.
            pl.reset()
            r = await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert pl.LINE.agent_limits == {REF: 3}
            r = await c.put("/fd/public-agents", json={"ref": REF, "line_limit": 0},
                            headers=_hdr(ADMIN))
            assert r.json()["public"]["line_limit"] == 0
            assert pl.LINE.agent_limits == {}
            # Only the deck's admins set up public agents at all.
            r = await c.put("/fd/public-agents", json={"ref": REF, "line_limit": 5},
                            headers=_hdr(MEMBER))
            assert r.status_code == 403
            assert pl.LINE.agent_limits == {}
