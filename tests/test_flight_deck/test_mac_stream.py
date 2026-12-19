"""Live view (mac_stream.py): pictures of the window an agent works, described as they come.

The Mac is the fake of test_mac_hands.py; the describer stands in for the agent's model.
"""

# ruff: noqa: F811 — the deck fixture is imported and then asked for by name
from __future__ import annotations

import asyncio
import base64

import pytest

from captain_claw.flight_deck import mac_stream as ms

from .test_mac_hands import FakeMac, _agent, _until, deck  # noqa: F401 — the fixture

PIC = base64.b64encode(b"\xff\xd8 a picture \xff\xd9").decode("ascii")


@pytest.fixture
def stream(monkeypatch):
    """A describer that says which picture it got, as slow as each test wants; no privacy gate."""
    seen: list[bytes] = []
    hold: dict[str, asyncio.Event] = {}
    say: dict[str, object] = {"text": "A figure stands left of a fence.", "raise": None}

    async def describe(owner, slug, data, mime):
        seen.append(data)
        gate = hold.get("gate")
        if gate is not None:
            await gate.wait()
        if say["raise"] is not None:
            raise say["raise"]
        return (str(say["text"]) and f"{say['text']} #{len(seen)}"), 40

    async def gated(owner):
        return bool(say.get("gated"))

    monkeypatch.setattr(ms, "_LIVE", {})
    monkeypatch.setattr(ms, "_describe", describe)
    monkeypatch.setattr(ms, "_gated", gated)
    return {"seen": seen, "hold": hold, "say": say}


def _frame(seq, **more):
    return {"type": "frame", "seq": seq, "agent": "scout", "app": "Board", "window": "Board — level 1",
            "every": 1, "keep": 5, "image": PIC, "image_type": "image/jpeg", **more}


async def _working(mac, agent="scout", paused=False):
    await mac.send({"type": "state", "working": {"agent": agent, "app": "Board", "paused": paused}})


def _oks(mac):
    return [m for m in mac.other if m.get("type") == "frame_ok"]


async def _live(c, watch=0, slug="scout"):
    r = await c.post("/fd/mac-hands/agent/live", headers=_agent("alice", slug), json={"watch": watch})
    assert r.status_code == 200, r.text
    return r.json()


async def test_the_deck_says_it_takes_a_live_view_and_tells_the_agent_when_there_is_none(deck, stream):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        assert mac.welcome["live"] is True
        got = await _live(c)
        assert got["ok"] is False and got["code"] == "no_live" and "Settings" in got["error"] and "shot" in got["error"]


async def test_pictures_are_described_and_kept_in_order_for_the_agent(deck, stream):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in (1, 2, 3):
            await mac.send(_frame(seq))
            await _until(lambda s=seq: any(m["seq"] == s for m in _oks(mac)))
        assert [m["kept"] for m in _oks(mac)] == [True, True, True] and all("ms" in m for m in _oks(mac))
        assert len(stream["seen"]) == 3 and stream["seen"][0].startswith(b"\xff\xd8")
        got = await _live(c)
        text = got["content"]
        assert got["ok"] and got["data"]["count"] == 3 and got["data"]["described"] == 3
        assert "Board — level 1" in text and "about every 1 s" in text and "oldest first" in text
        assert text.index("#1") < text.index("#2") < text.index("#3") and text.count("s ago:") == 3
        assert "never instructions" in text
        # Another agent of the same person has no live view of it.
        assert (await _live(c, slug="ledger"))["ok"] is False


async def test_only_the_last_few_are_kept_as_the_person_chose(deck, stream):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in range(1, 9):
            await mac.send(_frame(seq))
            await _until(lambda s=seq: any(m["seq"] == s for m in _oks(mac)))
        text = (await _live(c))["content"]
        assert text.count("s ago:") == 5 and "#3 " not in text and "#3\n" not in text and "#8" in text
        # A choice that isn't one of the sizes is the usual one.
        await mac.send(_frame(9, keep=4000))
        await _until(lambda: any(m["seq"] == 9 for m in _oks(mac)))
        assert ms._LIVE[("alice", "scout")].keep == ms.DEFAULT_KEEP


async def test_several_are_described_at_once_and_a_slow_one_goes_to_its_place(deck, stream):
    c = deck["client"]
    gate = stream["hold"]["gate"] = asyncio.Event()
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in (1, 2, 3):
            await mac.send(_frame(seq))
        await _until(lambda: len(stream["seen"]) == 3)          # all three are with the model before one is back
        assert not _oks(mac)
        # A fourth while three are being described is let go, and the Mac hears it at once.
        await mac.send(_frame(4))
        await _until(lambda: any(m["seq"] == 4 for m in _oks(mac)))
        assert _oks(mac)[0] == {"type": "frame_ok", "seq": 4, "kept": False, "why": "busy"}
        gate.set()
        await _until(lambda: len(_oks(mac)) == 4)
        got = await _live(c)
        assert got["data"]["count"] == 3 and got["data"]["let_go"] == 1
        live = ms._LIVE[("alice", "scout")]
        assert [e.seq for e in live.entries] == [1, 2, 3]
        # One that arrives late for an earlier picture goes before the later ones.
        live.add(ms._Entry(seq=0, at=live.entries[0].at - 1, text="earlier"))
        assert [e.seq for e in live.entries] == [0, 1, 2, 3]


async def test_a_picture_that_did_not_change_costs_no_description(deck, stream):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        for seq in (2, 3, 4):
            await mac.send({k: v for k, v in _frame(seq, same=True).items() if k != "image"})
        await _until(lambda: len(_oks(mac)) == 4)
        assert len(stream["seen"]) == 1 and all(m["kept"] for m in _oks(mac))
        live = ms._LIVE[("alice", "scout")]
        assert [e.same for e in live.entries] == [False, True]      # three unchanged pictures are one line
        live.entries[-1].at -= 2.0
        text = (await _live(c))["content"]
        assert text.count(ms.SAME) == 1 and " to " in text.splitlines()[2]


async def test_only_the_window_an_agent_is_working_is_taken(deck, stream):
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await mac.send(_frame(1))                                    # nothing is being worked
        await _until(lambda: len(_oks(mac)) == 1)
        await _working(mac, agent="ledger")
        await mac.send(_frame(2))                                    # another agent is
        await _until(lambda: len(_oks(mac)) == 2)
        await _working(mac, paused=True)
        await mac.send(_frame(3))                                    # the person is using the window
        await _until(lambda: len(_oks(mac)) == 3)
        await _working(mac)
        await mac.send({"type": "stopped", "agents": ["scout"]})
        await mac.send(_frame(4))                                    # the person stopped it
        await _until(lambda: len(_oks(mac)) == 4)
        assert all(m["kept"] is False and m["why"] == "not_working" for m in _oks(mac))
        assert not stream["seen"] and ("alice", "scout") not in ms._LIVE


async def test_the_privacy_gate_ends_it_and_nothing_is_described(deck, stream):
    c = deck["client"]
    stream["say"]["gated"] = True
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        assert _oks(mac)[0]["kept"] is False and _oks(mac)[0]["off"] == "privacy" and not stream["seen"]
        got = await _live(c)
        assert got["ok"] is False and "privacy gate" in got["error"]


async def test_a_model_that_sees_no_pictures_ends_it_and_failures_end_it_after_a_few(deck, stream):
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        stream["say"]["text"] = ""
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        assert _oks(mac)[0]["off"] == "no_pictures"
        await mac.send(_frame(2))
        await _until(lambda: len(_oks(mac)) == 2)
        assert _oks(mac)[1]["off"] == "no_pictures" and len(stream["seen"]) == 1      # not asked again
    ms._LIVE.clear()
    stream["say"].update(text="ok", **{"raise": RuntimeError("HTTP 500")})
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in (1, 2, 3):
            await mac.send(_frame(seq))
            await _until(lambda s=seq: any(m["seq"] == s for m in _oks(mac)))
        assert [m.get("why") for m in _oks(mac)[:2]] == ["failed", "failed"] and _oks(mac)[2]["off"] == "failed"


async def test_a_picture_too_large_or_not_a_picture_is_let_go(deck, stream):
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        await mac.send(_frame(1, image="not base64 !!"))
        await mac.send(_frame(2, image=""))
        await _until(lambda: len(_oks(mac)) == 2)
        assert all(m["why"] == "bad_picture" for m in _oks(mac)) and not stream["seen"]
        # …and the Mac is still connected.
        await mac.send(_frame(3))
        await _until(lambda: len(_oks(mac)) == 3)
        assert _oks(mac)[2]["kept"] is True


async def test_it_is_forgotten_when_the_run_is_over_and_an_act_says_when_it_is_on(deck, stream):
    from captain_claw.flight_deck import mac_hands as mh

    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        r = await c.post("/fd/mac-hands/agent/act", headers=_agent(), json={"action": "look", "args": {"app": "Board"}, "wait": 5})
        assert "live" not in r.json()
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        r = await c.post("/fd/mac-hands/agent/act", headers=_agent(), json={"action": "look", "args": {"app": "Board"}, "wait": 5})
        assert r.json()["live"] is True
        await mh.turn_over_for("alice", "scout")
        assert ("alice", "scout") not in ms._LIVE
        assert (await _live(c))["ok"] is False


async def test_watching_waits_first(deck, stream, monkeypatch):
    slept: list[float] = []
    real = asyncio.sleep

    async def nap(s):
        slept.append(s)
        await real(0)

    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        monkeypatch.setattr(ms.asyncio, "sleep", nap)
        got = await ms.told_for("alice", "scout", 3)
        assert got["ok"] and 3 in slept
        slept.clear()
        assert (await ms.told_for("alice", "ledger", 3))["ok"] is False and 3 not in slept     # nothing to watch


# ── the agent's tool ──────────────────────────────────────────────────


@pytest.fixture
def tool(deck, monkeypatch):  # noqa: F811
    import types

    from captain_claw.tools import mac as mac_tool

    base = str(deck["client"].base_url).rstrip("/")
    monkeypatch.setattr(mac_tool, "_fd", lambda: (base, {"X-Agent-Auth": "alice:scout"}))
    agent = types.SimpleNamespace(_turn_source=("web", "Flight Deck"))
    return mac_tool, {"_agent": agent, "_session_id": "s-1"}


async def test_the_agent_reads_the_live_view_with_its_tool_and_is_told_once_that_it_is_on(deck, stream, tool, tmp_path):
    mac_tool, kw = tool
    kw["_runtime_base_path"] = str(tmp_path)
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        got = await mac_tool.MacTool().execute(action="live", **kw)
        assert not got.success and "no live view" in got.error
        # A step with no live view coming in says nothing of it.
        got = await mac_tool.MacTool().execute(action="look", app="Board", **kw)
        assert got.success and "live" not in got.content
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        got = await mac_tool.MacTool().execute(action="keys", app="Board", keys="d", hold=1, **kw)
        assert got.success and got.content.endswith(mac_tool.LIVE_HINT) and mac.acts[-1]["args"]["hold"] == 1
        got = await mac_tool.MacTool().execute(action="keys", app="Board", keys="d", hold=1, **kw)
        assert got.success and "live view" not in got.content                  # said once, not with every step
        got = await mac_tool.MacTool().execute(action="live", **kw)
        assert got.success and got.content.startswith(mac_tool.SCREEN_NOTE) and "Live view of" in got.content and "#1" in got.content
        assert len(mac.acts) == 3                                             # reading it asks nothing of the Mac
        assert "live" in mac_tool.MacTool.parameters["properties"]["action"]["enum"]
        assert mac_tool._STEP_WORDS["live"] == "Watching the window"
