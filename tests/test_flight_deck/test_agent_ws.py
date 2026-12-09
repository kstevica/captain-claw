"""Flight Deck's own connections to its agents: no replay, room for an old
agent's big one, a delivery retried only while nothing went out.

A result for an agent with a long session was lost: the agent sent its
whole history as one frame on connect, over the client's 1 MiB limit
("1009 message too big"), and the message Flight Deck came to deliver died
with the connection."""

from __future__ import annotations

import json

import pytest
from websockets.asyncio.server import serve

from captain_claw.flight_deck import agent_ws

pytestmark = pytest.mark.asyncio

_BIG = "x" * (3 * 1024 * 1024)  # a long session's replay: 3 MiB in one frame


def _agent(seen: dict, *, honours_replay: bool = True):
    """An agent /ws: welcome, the replay (skipped on ?replay=0 when it
    honours it), replay_done, then it records one frame and answers."""
    async def handler(ws):
        path = ws.request.path
        seen.setdefault("paths", []).append(path)
        await ws.send(json.dumps({"type": "welcome"}))
        if not (honours_replay and "replay=0" in path):
            await ws.send(json.dumps({"type": "replay_batch", "messages": [{"content": _BIG}]}))
        await ws.send(json.dumps({"type": "replay_done"}))
        seen.setdefault("frames", []).append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "status", "status": "ok"}))
    return handler


def test_no_replay_url():
    assert agent_ws.no_replay("ws://h:1/ws") == "ws://h:1/ws?replay=0"
    assert agent_ws.no_replay("ws://h:1/ws?token=t") == "ws://h:1/ws?token=t&replay=0"


@pytest.mark.parametrize("honours", [True, False])
async def test_delivery_reaches_an_agent_with_a_long_session(honours):
    seen: dict = {}
    payload = {"type": "notification", "content": "the result", "trigger_response": True}
    async with serve(_agent(seen, honours_replay=honours), "127.0.0.1", 0, max_size=None) as srv:
        port = srv.sockets[0].getsockname()[1]
        ok = await agent_ws.deliver(f"ws://127.0.0.1:{port}/ws?token=t", payload, what="test")
    assert ok is True
    assert seen["frames"] == [payload]
    assert seen["paths"] == ["/ws?token=t&replay=0"]


async def test_failed_connect_is_retried(monkeypatch):
    import websockets

    monkeypatch.setattr(agent_ws, "RETRY_DELAYS", (0.0, 0.0))
    tries: list[str] = []

    def refuse(url, **kw):
        tries.append(url)
        raise OSError("connection refused")

    monkeypatch.setattr(websockets, "connect", refuse)
    assert await agent_ws.deliver("ws://127.0.0.1:1/ws", {"type": "x"}, what="test") is False
    assert len(tries) == 3


async def test_a_sent_frame_is_never_sent_again(monkeypatch):
    """The socket drops while Flight Deck waits for the answer: the frame
    went out, so it isn't retried (the agent would run the turn twice)."""
    monkeypatch.setattr(agent_ws, "RETRY_DELAYS", (0.0, 0.0))
    seen: dict = {}

    async def drop_after_frame(ws):
        await ws.send(json.dumps({"type": "welcome"}))
        await ws.send(json.dumps({"type": "replay_done"}))
        seen.setdefault("frames", []).append(json.loads(await ws.recv()))
        await ws.close(code=1011)

    async with serve(drop_after_frame, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        ok = await agent_ws.deliver(f"ws://127.0.0.1:{port}/ws", {"type": "x"}, what="test")
    assert ok is True and len(seen["frames"]) == 1
