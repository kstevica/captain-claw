"""Work one agent gives another, while it goes on (handed_work): the agent list
says whose work it is and how far along, and its answer is waited for as long
as it works. A 20-minute build used to be given up on at the limit while the
agent went on: its asker was told it never answered, and the answer was lost.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import websockets

from captain_claw.flight_deck import handed_work, server
from captain_claw.flight_deck.auth import create_access_token

from .test_agent_family import bob_agent  # noqa: F401 — fixture
from .test_agent_family_ask import _send, family  # noqa: F401 — fixture
from .test_spawn_owner_integrity import (  # noqa: F401 — fixtures
    ALICE,
    BOB,
    REMOTE,
    _FakePopen,
    deck,
    fd_db,
    spawn_env,
    users,
)


@pytest.fixture(autouse=True)
def _clean():
    handed_work.reset()
    yield
    handed_work.reset()


def _going(**kw):
    return handed_work.going(kw.pop("kind", "task"), **{
        "from_slug": "arch", "from_name": "Architect", "to_slug": "build",
        "message": "**PHASE 1** is yours.\nRead these", **kw})


class TestWork:
    def test_nothing_counts_until_the_agent_names_this_message(self):
        # Until its automation lane is free the connection hears the main chat.
        with _going() as w:
            w.note("status", {"status": "thinking", "client_msg_id": "someone-elses"})
            w.note("monitor", {"tool_name": "shell"})
            w.note("narration", {"text": "About the main chat"})
            [v] = handed_work.for_agent("build")
            assert v["waiting"] and v["steps"] == 0 and v["said"] == ""
            w.note("status", {"status": "thinking", "client_msg_id": w.frame_id}, now=1000.0)
            w.note("monitor", {"tool_name": "write"})
            w.note("thinking", {"text": "Running: npm test", "tool": "shell"})
            w.note("thinking", {"text": "Thinking…", "phase": "reasoning"})
            w.note("narration", {"text": "\n**Now** the camera rig:\nmore"})
            [v] = handed_work.for_agent("build", now=1090.0)
        assert (v["waiting"], v["steps"], v["doing"], v["said"], v["seconds"]) == (
            False, 1, "Running: npm test", "Now the camera rig", 90)
        assert v["what"] == "PHASE 1 is yours." and v["from_name"] == "Architect"
        assert handed_work.for_agent("build") == []

    def test_gone_however_it_ends(self):
        with pytest.raises(RuntimeError), _going():
            raise RuntimeError("the connection dropped")
        assert handed_work.for_agent("build") == []
        with _going() as w:
            handed_work.done(w)
            assert handed_work.for_agent("build") == []

    def test_an_agent_only_sees_its_own_and_nobody_is_not_an_agent(self):
        with _going(), _going(to_slug=""):
            assert handed_work.for_agent("other") == [] and handed_work.for_agent("") == []


class TestPatience:
    def test_silence_ends_it_not_the_clock(self):
        p = handed_work.Patience(100, longest_s=1000, now=0)
        for t in range(50, 951, 50):
            assert p.left(t) > 0
            p.heard(t)
        assert p.left(999) == 1 and p.left(1000) <= 0  # never past the longest
        p = handed_work.Patience(100, longest_s=1000, now=0)
        p.heard(10)
        assert p.left(109) == 1 and p.left(110) <= 0

    def test_a_plain_limit_stays_one(self):
        p = handed_work.Patience(100, longest_s=100, now=0)
        p.heard(99)
        assert p.left(99) == 1


class _Agent:
    """An agent's /ws: takes the message, then plays *script* (seconds, frame)."""

    def __init__(self, script):
        self.script, self.got = script, []

    async def __aenter__(self):
        async def _serve(ws):
            await ws.send(json.dumps({"type": "welcome"}))
            await ws.send(json.dumps({"type": "replay_done"}))
            msg = json.loads(await ws.recv())
            self.got.append(msg)
            await ws.send(json.dumps({"type": "status", "status": "thinking",
                                      "client_msg_id": msg.get("client_msg_id", "")}))
            for wait, frame in self.script:
                await asyncio.sleep(wait)
                await ws.send(json.dumps(frame))
            await ws.wait_closed()

        self.server = await websockets.serve(_serve, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self.server.close()


STEP = {"type": "monitor", "tool_name": "write"}
ANSWER = {"type": "chat_message", "role": "assistant", "content": "Built."}


async def _final(port, **kw):
    out = {}
    async for evt in server._consult_peer_events("127.0.0.1", port, "", "build it", **kw):
        out = evt
    return out


class TestTheWait:
    async def test_work_longer_than_the_limit_still_answers(self):
        async with _Agent([(0.2, STEP)] * 5 + [(0.2, ANSWER)]) as a:
            with _going() as w:
                got = await _final(a.port, timeout=0.6, longest=30, work=w)
                assert got["ok"] and got["response"] == "Built." and w.steps == 5
        assert a.got[0]["client_msg_id"] == w.frame_id

    async def test_an_agent_gone_silent_is_given_up_on(self):
        async with _Agent([(0.1, STEP), (30, ANSWER)]) as a:
            got = await _final(a.port, timeout=0.4, longest=30)
        assert got["ok"] is False and "nothing heard from it" in got["error"]

    async def test_a_question_keeps_its_limit(self):
        async with _Agent([(0.2, STEP)] * 10 + [(0.2, ANSWER)]) as a:
            got = await _final(a.port, timeout=0.6)
        assert got == {"ok": False, "error": "Timed out waiting for response"}


class TestOnTheList:
    async def _list(self, user: str) -> dict:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=REMOTE),
                                     base_url="http://fd.test") as c:
            r = await c.get("/fd/processes", headers={"Authorization": f"Bearer {create_access_token(user)}"})
        assert r.status_code == 200, r.text
        return {p["slug"]: p for p in r.json()}

    async def test_a_task_shows_on_the_agent_that_has_it_until_it_answers(self, family, monkeypatch):
        go = asyncio.Event()
        limits = []

        async def _consult(host, port, auth, message, *, work=None, timeout=0, longest=0, **kw):
            limits.append((timeout, longest))
            work.note("status", {"status": "thinking", "client_msg_id": work.frame_id})
            work.note("monitor", {"tool_name": "write"})
            await go.wait()
            yield {"ok": True, "done": True, "response": "done"}

        monkeypatch.setattr(server, "_consult_peer_events", _consult)
        r = await _send("bob-agent-token", to="Bob Sib", message="Build phase 1.", mode="task")
        assert r.status_code == 200 and "minutes" not in r.json()["message"]
        await asyncio.sleep(0.05)
        assert limits == [(server._FANOUT_TASK_DEFAULT_S, handed_work.LONGEST_S)]
        listed = await self._list(BOB)
        [h] = listed["bob-sib"]["handed"]
        assert (h["kind"], h["from_slug"], h["from_name"], h["what"], h["steps"], h["waiting"]) == (
            "task", "bob-agent", "bob-agent", "Build phase 1.", 1, False)
        assert listed["bob-agent"]["handed"] == [] and listed["bob-sib2"]["handed"] == []
        assert "bob-sib" not in await self._list(ALICE)
        go.set()
        await asyncio.sleep(0.05)
        assert (await self._list(BOB))["bob-sib"]["handed"] == []
        assert family["told"]
