"""The memory guard: an agent whose memory climbs past the limit is restarted,
with everything it started, and its owner told; one that keeps climbing back
is left off."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from captain_claw.flight_deck import agent_memory_guard as guard
from captain_claw.flight_deck import line, proc_compat, system_routes

REAL_END_LEFTOVERS = guard._end_leftovers


@pytest.fixture(autouse=True)
def _clean():
    guard._watch.clear()
    guard._busy.clear()
    yield
    guard._watch.clear()
    guard._busy.clear()


# ── The limit ─────────────────────────────────────────────────────────


def test_the_limit_is_a_quarter_of_memory_unless_set():
    assert guard.resolve_limit(0, host_mb=16384) == 4096
    assert guard.resolve_limit(0, host_mb=2048) == guard.AUTO_MIN_MB  # never under 1 GB
    assert guard.resolve_limit(-1, host_mb=16384) == 0                # off
    assert guard.resolve_limit(0, host_mb=0) == 0                     # memory unknown: no guess
    assert guard.resolve_limit(3000, host_mb=16384) == 3000
    assert guard.resolve_limit(100, host_mb=16384) == guard.MIN_LIMIT_MB
    assert guard.resolve_limit("nonsense", host_mb=16384) == 4096


async def test_the_deck_setting_overrides(monkeypatch):
    monkeypatch.setenv("FD_AGENT_MEMORY_LIMIT_MB", "-1")
    assert await guard.limit_mb() == 0
    monkeypatch.setenv("FD_AGENT_MEMORY_LIMIT_MB", "2048")
    assert await guard.limit_mb() == 2048


def test_the_admin_setting_is_bounded(monkeypatch):
    from captain_claw.flight_deck import admin_routes

    assert admin_routes.SYSTEM_CONFIG_DEFAULTS["agent_memory_limit_mb"] == guard.AUTO

    class _DB:
        stored = None

        async def get_system_setting(self, key):
            return self.stored

        async def set_system_setting(self, key, value):
            self.stored = value

    monkeypatch.setattr(admin_routes, "get_db", lambda: _DB())
    req = admin_routes.UpdateConfigRequest
    for bad in (100, -2, guard.MAX_LIMIT_MB + 1):
        with pytest.raises(HTTPException):
            asyncio.run(admin_routes.update_config(req(agent_memory_limit_mb=bad), admin={}))
    for good in (guard.AUTO, guard.OFF, 2048):
        out = asyncio.run(admin_routes.update_config(req(agent_memory_limit_mb=good), admin={}))
        assert out["agent_memory_limit_mb"] == good
        assert out["agent_memory_auto_mb"] >= guard.AUTO_MIN_MB


# ── Measuring and deciding ────────────────────────────────────────────


def _ps(*rows: tuple[int, int, float, str]):
    by_pid = {pid: {"pid": pid, "ppid": ppid, "rss_mb": mb, "command": cmd} for pid, ppid, mb, cmd in rows}
    children: dict[int, list[int]] = {}
    for pid, ppid, _, _ in rows:
        children.setdefault(ppid, []).append(pid)
    return by_pid, children


def test_an_agent_counts_with_what_it_started_but_not_other_agents():
    by_pid, children = _ps((100, 1, 300, "agent"), (101, 100, 400, "chromium"), (102, 101, 250, "renderer"),
                           (200, 100, 900, "another agent"), (201, 200, 50, "its script"))
    tree = guard.measure("a", 100, by_pid, children, skip={100, 200})
    assert (tree.own_mb, tree.total_mb) == (300, 950)
    assert sorted(tree.others) == [(101, "chromium"), (102, "renderer")]
    assert guard.measure("gone", 999, by_pid, children) is None


def test_two_looks_over_or_one_far_over_restart():
    w, limit = guard.Watch(), 1000
    assert guard.verdict(900, limit, w, 0) == "ok"
    assert guard.verdict(1100, limit, w, 5) == "ok"        # one look over: a moment's peak
    assert guard.verdict(900, limit, w, 10) == "ok"        # back under: forgotten
    assert guard.verdict(1100, limit, w, 15) == "ok"
    assert guard.verdict(1100, limit, w, 20) == "restart"  # two in a row
    assert guard.verdict(1600, limit, w, 25) == "restart"  # 1.5× over: at once


def test_one_that_keeps_climbing_back_is_left_off():
    w, limit = guard.Watch(), 1000
    for n in range(guard.MAX_RESTARTS):
        assert guard.verdict(2000, limit, w, n * 60) == "restart"
    assert guard.verdict(2000, limit, w, 300) == "stop"
    # An hour after the first restarts it's a fresh start again.
    assert guard.verdict(2000, limit, w, 300 + guard.RESTART_WINDOW_S) == "restart"


async def test_a_look_acts_once_per_agent(monkeypatch):
    registry = {"big": {"pid": 100, "name": "Big", "owner": "u1"}, "small": {"pid": 200, "name": "Small"},
                "asleep": {"pid": None, "name": "Asleep"}}
    monkeypatch.setattr(guard, "_srv", lambda: SimpleNamespace(_load_process_registry=lambda: registry))
    monkeypatch.setenv("FD_AGENT_MEMORY_LIMIT_MB", "1024")
    acted = []

    async def fake_act(slug, entry, tree, limit, action):
        acted.append((slug, action, round(tree.total_mb), limit))

    monkeypatch.setattr(guard, "_act", fake_act)
    snap = _ps((100, 1, 1800, "agent"), (200, 1, 200, "agent"))
    assert await guard.tick(now=0, snapshot=snap) == {"big": "restart"}  # 1.75× over: at once
    await asyncio.sleep(0)
    assert acted == [("big", "restart", 1800, 1024)]
    # While it's being restarted it isn't looked at again.
    assert await guard.tick(now=5, snapshot=snap) == {}
    guard._busy.clear()
    # The deck's own pid in the registry is never touched.
    registry["self"] = {"pid": os.getpid(), "name": "Self"}
    assert "self" not in await guard.tick(now=10, snapshot=_ps((os.getpid(), 1, 9000, "deck"), *[
        (pid, 1, mb, "agent") for pid, mb in ((100, 100), (200, 200))]))
    monkeypatch.setenv("FD_AGENT_MEMORY_LIMIT_MB", "-1")
    assert await guard.tick(now=10, snapshot=snap) == {} and guard._watch == {}


# ── Acting and telling ────────────────────────────────────────────────


class _Deck:
    def __init__(self, starts: bool = True):
        self.calls: list[tuple] = []
        self.starts = starts

    def _do_stop_process(self, slug):
        self.calls.append(("stop", slug))

    def _do_start_process(self, slug, for_task=False):
        self.calls.append(("start", slug, for_task))
        return SimpleNamespace(ok=self.starts)

    async def _prime_deck_routes(self):
        pass


@pytest.fixture
def told(monkeypatch):
    out = {"owner": [], "agent": []}

    async def post(user, kind, title, body="", **kw):
        out["owner"].append((user, kind, title, body, kw))
        return "item"

    async def tell_agent(slug, tree, limit):
        out["agent"].append(slug)

    monkeypatch.setattr(line, "post", post)
    monkeypatch.setattr(guard, "_tell_agent", tell_agent)
    monkeypatch.setattr(guard, "_end_leftovers", lambda tree: 0)
    return out


async def test_a_restart_tells_the_owner_and_the_agent(monkeypatch, told):
    deck = _Deck()
    monkeypatch.setattr(guard, "_srv", lambda: deck)
    tree = guard.Tree("big", 100, own_mb=2200, total_mb=2600, others=[(101, "chromium")])
    guard._busy.add("big")
    await guard._act("big", {"name": "Analyst", "owner": "u1", "on_for_task": True}, tree, 2048, "restart")
    assert deck.calls == [("stop", "big"), ("start", "big", True)]  # on for a task stays so
    (user, kind, title, body, kw), = told["owner"]
    assert (user, kind, kw["bell_type"], kw["needs_you"]) == ("u1", "agent", "agent_memory", True)
    assert title == "Analyst was restarted: it was using too much memory"
    assert "2.5 GB" in body and "2.0 GB" in body and "programs it started 400 MB" in body
    assert told["agent"] == ["big"] and "big" not in guard._busy


async def test_one_left_off_is_not_started(monkeypatch, told):
    deck = _Deck()
    monkeypatch.setattr(guard, "_srv", lambda: deck)
    await guard._act("big", {"name": "Analyst"}, guard.Tree("big", 100, 3000, 3000), 2048, "stop")
    assert deck.calls == [("stop", "big")]
    assert told["owner"][0][2] == "Analyst was stopped: it kept using too much memory"
    assert "Start it again" in told["owner"][0][3] and told["agent"] == []


async def test_a_restart_that_does_not_come_back_says_so(monkeypatch, told):
    monkeypatch.setattr(guard, "_srv", lambda: _Deck(starts=False))
    await guard._act("big", {"name": "Analyst"}, guard.Tree("big", 100, 3000, 3000), 2048, "restart")
    assert "didn't start again" in told["owner"][0][3] and told["agent"] == []


async def test_whoever_waited_on_an_agent_it_ended_can_say_why(monkeypatch, told):
    """A request from the person's Mac was running when the guard restarted its agent: all the person saw was
    what the closed socket said of itself."""
    monkeypatch.setattr(guard, "_srv", lambda: _Deck())
    guard._ended.clear()
    assert guard.ended_lately("big") == ""
    await guard._act("big", {"name": "Analyst"}, guard.Tree("big", 100, 3000, 3700), 2048, "restart")
    why = guard.ended_lately("big")
    assert "3.6 GB" in why and "2.0 GB" in why and "restarted it" in why and "Ask again" in why
    assert guard.ended_lately("other") == ""
    # Only for a while: a connection that closes an hour later closed for another reason.
    assert guard.ended_lately("big", now=time.monotonic() + 600) == ""
    await guard._act("big", {"name": "Analyst"}, guard.Tree("big", 100, 3000, 3000), 2048, "stop")
    assert "stopped it" in guard.ended_lately("big") and "Start it again" in guard.ended_lately("big")


def test_the_line_type_waits_for_the_owner():
    assert line.classify("agent_memory") == ("agent", True, "deck")


# ── A real runaway: an agent whose script eats memory ─────────────────


EATER = """
import sys, time
block = bytearray(int(sys.argv[1]) * 1024 * 1024)
for i in range(0, len(block), 4096):
    block[i] = 1
print("full", flush=True)
time.sleep(120)
"""
PARENT = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
print(child.pid, flush=True)
time.sleep(120)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="ps")
async def test_a_real_runaway_is_restarted_with_what_it_started(monkeypatch, told):
    """An 'agent' process starts a script that fills 300 MB. The guard sees the
    tree over a 200 MB limit, stops the agent — the script outlives it, as a
    stuck agent's would — and ends the script too."""
    monkeypatch.setattr(guard, "_end_leftovers", REAL_END_LEFTOVERS)
    script_pid = 0
    agent = subprocess.Popen([sys.executable, "-c", PARENT, EATER, "300"], stdout=subprocess.PIPE, text=True)
    try:
        script_pid = int(agent.stdout.readline())
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            by_pid, children = system_routes._snapshot_processes()
            tree = guard.measure("eater", agent.pid, by_pid, children)
            if tree and tree.total_mb > 300:
                break
            await asyncio.sleep(0.2)
        assert tree and tree.total_mb > 300 and tree.own_mb < 100

        class _Deck2(_Deck):
            def _do_stop_process(self, slug):  # what the deck does: the agent's pid only
                super()._do_stop_process(slug)
                agent.terminate()
                agent.wait(10)

        deck = _Deck2()
        registry = {"eater": {"pid": agent.pid, "name": "Eater", "owner": "u1"}}
        deck._load_process_registry = lambda: registry
        monkeypatch.setattr(guard, "_srv", lambda: deck)
        monkeypatch.setattr(guard, "MIN_LIMIT_MB", 0)
        monkeypatch.setenv("FD_AGENT_MEMORY_LIMIT_MB", "200")
        assert await guard.tick(now=0) == {"eater": "restart"}  # 300+ MB is 1.5× over 200
        while guard._tasks:
            await asyncio.sleep(0.1)
        assert deck.calls[:2] == [("stop", "eater"), ("start", "eater", False)]
        assert not proc_compat.pid_alive(script_pid) or proc_compat.reaped(script_pid)
        assert told["owner"][0][2] == "Eater was restarted: it was using too much memory"
    finally:
        for pid in (agent.pid, script_pid):
            if pid and proc_compat.pid_alive(pid):
                os.kill(pid, 9)
        agent.wait(5)
