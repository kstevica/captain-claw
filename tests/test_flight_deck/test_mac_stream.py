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
    monkeypatch.setattr(ms, "_BY_KEYS", {})
    monkeypatch.setattr(ms, "IDLE_AFTER", 10 ** 6)          # the tests of idling say when it idles
    monkeypatch.setattr(ms, "IDLE_ANSWER_S", 0.01)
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


async def test_a_pc_gets_the_words_of_a_pc(deck, stream):
    """Captain for Windows sends the same frames (W4): the agent is told where it is switched on there, and the
    model is asked about a window on a Windows PC."""
    c = deck["client"]
    assert "Captain for Mac" in (await _live(c))["error"]              # nothing connected: a Mac's words
    raw = await deck["pat"](name="Desktop · Captain for Windows on Desk PC")
    async with FakeMac(deck["ws"], raw, hello={"machine": "Desk PC", "os": "windows", "version": "0.1.0"}) as pc:
        assert pc.welcome["live"] is True
        said = (await _live(c))["error"]
        assert "Captain for Windows › Settings › Live view" in said and "Mac" not in said
        await _working(pc)
        await pc.send(_frame(1))
        await _until(lambda: any(m["seq"] == 1 for m in _oks(pc)))
        assert ms._LIVE[("alice", "scout")].os == "windows" and (await _live(c))["ok"]
    assert "a Windows PC" in ms.describe_for("windows") and "Mac" not in ms.describe_for("windows")
    assert "a Mac" in ms.describe_for("mac") and "{where}" not in ms.describe_for("mac")


async def test_a_mac_is_told_of_captain_for_mac(deck, stream):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        said = (await _live(c))["error"]
        assert "Captain for Mac › Settings › Hands › Live view" in said and "at the Mac" in said
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: any(m["seq"] == 1 for m in _oks(mac)))
        assert ms._LIVE[("alice", "scout")].os == "mac"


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


# ── nobody reads: the view rests ─────────────────────────────────────


async def test_a_view_nobody_reads_rests_and_a_read_wakes_it(deck, stream, monkeypatch):
    """A board that waits for the agent is played from the picture each step answers with: the view's
    descriptions went unread, one model call each. Past a few unread, the newest picture is only held."""
    monkeypatch.setattr(ms, "IDLE_AFTER", 2)
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in (1, 2, 3, 4):
            await mac.send(_frame(seq))
            await _until(lambda s=seq: any(m["seq"] == s for m in _oks(mac)))
        oks = {m["seq"]: m for m in _oks(mac)}
        assert [oks[s]["kept"] for s in (1, 2, 3, 4)] == [True, True, False, False]
        assert oks[3]["why"] == oks[4]["why"] == "idle" and len(stream["seen"]) == 2
        view = ms._LIVE[("alice", "scout")]
        assert view.idle and view.held.seq == 4 and view.idled == 2
        # A picture the same as the held one: the held one stands for the window as it is now.
        await mac.send(_frame(5, same=True, image=None))
        await _until(lambda: any(m["seq"] == 5 for m in _oks(mac)))
        assert view.held.until_seq == 5 and not any(e.same for e in view.entries)
        # The agent reads: the held picture is described first, so what it reads is the window as it last was.
        got = await _live(c)
        assert got["ok"] and len(stream["seen"]) == 3 and "#3" in got["content"] and got["data"]["idled"] == 2
        assert view.held is None and not view.idle and view.unread == 0
        # …and the next pictures are described again, until they go unread.
        await mac.send(_frame(6))
        await _until(lambda: any(m["seq"] == 6 for m in _oks(mac)))
        assert [m for m in _oks(mac) if m["seq"] == 6][0]["kept"] is True and len(stream["seen"]) == 4


async def test_a_view_that_is_read_never_rests(deck, stream, monkeypatch):
    monkeypatch.setattr(ms, "IDLE_AFTER", 2)
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in range(1, 7):
            await mac.send(_frame(seq))
            await _until(lambda s=seq: any(m["seq"] == s for m in _oks(mac)))
            assert (await _live(c))["ok"]
        assert all(m["kept"] for m in _oks(mac)) and len(stream["seen"]) == 6


def test_the_describer_names_only_what_is_written():
    assert "only where the picture itself has the name written" in ms.DESCRIBE and "never guess" in ms.DESCRIBE


# ── a fresh description stands in for a shot ─────────────────────────


async def _act(c, action, args=None, **more):
    r = await c.post("/fd/mac-hands/agent/act", headers=_agent(),
                     json={"action": action, "args": {"app": "Board", **(args or {})}, "wait": 5, **more})
    assert r.status_code == 200, r.text
    return r.json()


async def test_what_the_view_last_saw_stands_in_for_a_shot_while_the_window_is_worked_by_keys(deck, stream, monkeypatch):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        # Nothing done there yet: the first picture is the agent's own to take.
        await _act(c, "shot", or_live=True)
        assert [a["action"] for a in mac.acts] == ["shot"]
        await _act(c, "keys", {"keys": "d"})
        got = await _act(c, "shot", or_live=True)
        assert [a["action"] for a in mac.acts] == ["shot", "keys"]            # no picture was asked of the Mac
        assert got["ok"] and got["data"]["instead_of_shot"] is True and got["data"]["in_app"] == "Board"
        assert got["content"].startswith("No new picture was taken") and "Live view of" in got["content"] and "#1" in got["content"]
        assert "ask for the shot once more" in got["content"]
        # Asked once more: it wants the picture, and gets it, and the next ones for a while.
        await _act(c, "shot", or_live=True)
        await _act(c, "shot", or_live=True)
        assert [a["action"] for a in mac.acts] == ["shot", "keys", "shot", "shot"]
        view = ms._LIVE[("alice", "scout")]
        view.shots_until = 0.0
        assert (await _act(c, "shot", or_live=True))["data"].get("instead_of_shot") is True
        view.stood_in_at = 0.0
        # A part of the window, one thing in it, another app, or a caller that didn't say a view may stand in.
        for args, more in (({"region": [0, 0, 500, 500]}, {"or_live": True}), ({"ref": "t3"}, {"or_live": True}),
                           ({"app": "Mail"}, {"or_live": True}), ({}, {})):
            before = len(mac.acts)
            await _act(c, "shot", args, **more)
            assert len(mac.acts) == before + 1, (args, more)
        # Too old to go by: the picture is taken.
        monkeypatch.setattr(ms, "NOT_OLD_S", 0.0)
        before = len(mac.acts)
        await _act(c, "shot", or_live=True)
        assert len(mac.acts) == before + 1


async def test_a_place_to_press_takes_the_picture_itself(deck, stream):
    """Worked with the pointer, the window is worked from pictures: words have no places in them."""
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        await mac.send(_frame(1))
        await _until(lambda: len(_oks(mac)) == 1)
        await _act(c, "keys", {"keys": "d"})
        await _act(c, "press", {"at": [100, 100]})
        await _act(c, "shot", or_live=True)
        assert [a["action"] for a in mac.acts] == ["keys", "press", "shot"]
        # A batch of keys alone is by keys; one with a press in it is not; a step that failed says nothing.
        ms.noted("alice", "scout", "batch", {"steps": [{"action": "keys"}, {"action": "wait"}, {"action": "type"}]}, {"ok": True})
        assert ms._BY_KEYS[("alice", "scout")] is True
        ms.noted("alice", "scout", "batch", {"steps": [{"action": "keys"}, {"action": "press"}]}, {"ok": True})
        assert ms._BY_KEYS[("alice", "scout")] is False
        ms.noted("alice", "scout", "keys", {}, {"ok": False})
        ms.noted("alice", "scout", "look", {}, {"ok": True})
        assert ms._BY_KEYS[("alice", "scout")] is False


async def test_a_resting_view_is_caught_up_before_it_stands_in(deck, stream, monkeypatch):
    monkeypatch.setattr(ms, "IDLE_AFTER", 1)
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        await _working(mac)
        for seq in (1, 2):
            await mac.send(_frame(seq))
            await _until(lambda s=seq: any(m["seq"] == s for m in _oks(mac)))
        assert len(stream["seen"]) == 1 and ms._LIVE[("alice", "scout")].held is not None
        await _act(c, "keys", {"keys": "d"})
        got = await _act(c, "shot", or_live=True)
        assert got["data"]["instead_of_shot"] is True and len(stream["seen"]) == 2 and "#2" in got["content"]
        assert [a["action"] for a in mac.acts] == ["keys"]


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
        # A plain shot while it works the window by keys: what the view last saw, as words, and no picture.
        got = await mac_tool.MacTool().execute(action="shot", app="Board", **kw)
        assert got.success and got.content.startswith("No new picture was taken") and not got.images and len(mac.acts) == 3
        # A part of it, or a question to answer from the picture, is the picture's own: the Mac is asked.
        await mac_tool.MacTool().execute(action="shot", app="Board", region=[0, 0, 500, 500], **kw)
        ms._LIVE[("alice", "scout")].stood_in_at = 0.0
        await mac_tool.MacTool().execute(action="shot", app="Board", ask="Is the door open?", **kw)
        assert [a["action"] for a in mac.acts[3:]] == ["shot", "shot"]
