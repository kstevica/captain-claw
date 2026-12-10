"""An owner's agents over A2A (agent_a2a.py): every agent's card and door,
behind the owner's token.

Pinned here: the list and the card want the owner and name only their own
agents; the card's door, skill and bearer scheme; a task runs on the agent
as an automated ``a2a_task`` turn (the MCP fleet's runner) and comes back
with its reply and the files its tools made as links to the files route;
files in go on the agent as the chat's attachments; a task can be cancelled;
v0.3 callers get v0.3; a stopped agent's message is a rejected task.
"""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest
import websockets
from fastapi import FastAPI

from captain_claw.flight_deck import a2a_door as door
from captain_claw.flight_deck import agent_a2a
from captain_claw.flight_deck import mcp_server_routes as msr
from captain_claw.flight_deck.auth import get_mcp_user

OWNER = {"id": "owner-1", "email": "o@example.test", "role": "user"}
BASE = "http://fd.test"


class FakeAgent:
    """An agent's /ws: welcome, then per chat frame whatever ``script`` says."""

    def __init__(self):
        self.frames: list[dict] = []
        self.port = 0
        self.hold = False          # don't answer until cancelled
        self.server = None

    async def start(self):
        self.server = await websockets.serve(self._serve, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self):
        self.server.close()
        await self.server.wait_closed()

    async def _serve(self, ws):
        await ws.send(json.dumps({"type": "welcome"}))
        await ws.send(json.dumps({"type": "replay_done"}))
        async for raw in ws:
            frame = json.loads(raw)
            self.frames.append(frame)
            if frame.get("type") == "cancel":
                await ws.send(json.dumps({"type": "chat_message", "role": "assistant", "content": "Stopped."}))
                continue
            if frame.get("type") != "chat" or self.hold:
                continue
            await ws.send(json.dumps({"type": "status", "status": "thinking"}))
            await ws.send(json.dumps({"type": "monitor", "tool_name": "write",
                                      "output": "Written 9 chars (1 lines) to /x/workspace/saved/a2a/report.md"}))
            await ws.send(json.dumps({"type": "chat_message", "role": "assistant",
                                      "content": f"Done: {frame['content']}"}))
            await ws.send(json.dumps({"type": "usage", "total_tokens": 10}))


@pytest.fixture
async def env(monkeypatch):
    from captain_claw.flight_deck import agent_idle
    from captain_claw.flight_deck import server as S

    agent = FakeAgent()
    await agent.start()
    agents = [{"name": "Researcher", "slug": "researcher", "kind": "process", "host": "127.0.0.1",
               "port": agent.port, "status": "running", "description": "Finds and checks sources."},
              {"name": "Sleeper", "slug": "sleeper", "kind": "process", "host": "127.0.0.1",
               "port": 1, "status": "stopped", "description": ""}]
    monkeypatch.setattr(msr, "_user_agents", lambda uid: agents if uid == OWNER["id"] else [])
    monkeypatch.setattr(S, "_resolve_agent_auth", lambda port, host=None: "")

    async def no_wake(port, host="localhost"):
        return False

    monkeypatch.setattr(agent_idle, "wake_port", no_wake)
    monkeypatch.setenv("FD_PUBLIC_URL", BASE)
    door._TASKS.clear()
    door._CONTEXTS.clear()
    app = FastAPI()
    app.include_router(agent_a2a.router)
    who = {"user": OWNER}

    async def user():
        if who["user"] is None:
            from fastapi import HTTPException
            raise HTTPException(401, "Not authenticated")
        return who["user"]

    app.dependency_overrides[get_mcp_user] = user
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE, timeout=20)
    try:
        yield type("Env", (), {"client": client, "agent": agent, "who": who})
    finally:
        await client.aclose()
        await agent.stop()
        door._TASKS.clear()
        door._CONTEXTS.clear()


DOOR = "/fd/a2a/agents/researcher"


async def _rpc(env, method: str, params: dict | None = None, rid: int = 1) -> dict:
    r = await env.client.post(DOOR, json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
    assert r.status_code == 200, r.text
    return r.json()


def _msg(*parts: dict, **kw) -> dict:
    return {"message": {"messageId": "m", "role": "ROLE_USER", "parts": list(parts), **kw}}


async def test_the_list_and_the_card(env):
    listed = (await env.client.get("/fd/a2a/agents")).json()["agents"]
    assert [a["slug"] for a in listed] == ["researcher", "sleeper"]
    assert listed[0]["card"] == f"{BASE}/fd/a2a/agents/researcher/.well-known/agent-card.json"
    assert listed[0]["endpoint"] == f"{BASE}{DOOR}"
    r = await env.client.get(f"{DOOR}/.well-known/agent-card.json")
    assert r.status_code == 200 and r.headers["cache-control"] == "private, max-age=300"
    card = r.json()
    assert card["name"] == "Researcher" and card["description"] == "Finds and checks sources."
    assert card["url"] == f"{BASE}{DOOR}" and card["supportedInterfaces"][0]["protocolVersion"] == "1.0"
    assert card["securitySchemes"] == {"token": {
        "type": "http", "scheme": "bearer", "bearerFormat": "cc_pat",
        "description": "A personal access token from Flight Deck → Connections → MCP agent access."}}
    assert card["skills"][0]["id"] == "task"
    for other in ("/.well-known/agent.json", "/agent-card.json"):
        assert (await env.client.get(DOOR + other)).json()["name"] == "Researcher"
    # Someone else's agent, or no sign-in: nothing.
    assert (await env.client.get("/fd/a2a/agents/not-mine/.well-known/agent-card.json")).status_code == 404
    env.who["user"] = None
    assert (await env.client.get(f"{DOOR}/.well-known/agent-card.json")).status_code == 401
    assert (await env.client.post(DOOR, json={"jsonrpc": "2.0", "id": 1, "method": "GetTask"})).status_code == 401


async def test_a_task(env):
    out = await _rpc(env, "SendMessage", _msg({"text": "Check the claim"}, metadata={"x": 1}))
    task = out["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED", task
    assert task["artifacts"][0]["parts"][0]["text"] == "Done: Check the claim"
    link = task["artifacts"][1]["parts"][0]
    assert link == {"url": f"{BASE}{DOOR}/files?path=saved%2Fa2a%2Freport.md", "filename": "report.md",
                    "mediaType": "text/markdown"}
    chat = next(f for f in env.agent.frames if f["type"] == "chat")
    assert chat["automation"]["kind"] == "a2a_task" and chat["no_broadcast"] is True
    assert chat["automation"]["mail_write"] == "intent"
    # GetTask; another agent's door doesn't know it.
    got = (await _rpc(env, "GetTask", {"id": task["id"]}))["result"]
    assert got["status"]["state"] == "TASK_STATE_COMPLETED"
    r = await env.client.post("/fd/a2a/agents/sleeper", json={"jsonrpc": "2.0", "id": 1, "method": "GetTask",
                                                              "params": {"id": task["id"]}})
    assert r.json()["error"]["code"] == -32001
    listed = (await _rpc(env, "ListTasks", {"includeArtifacts": True}))["result"]
    assert listed["totalSize"] == 1 and listed["tasks"][0]["artifacts"]


async def test_v03_and_a_stream(env):
    params = {"message": {"kind": "message", "messageId": "m", "role": "user",
                          "parts": [{"kind": "text", "text": "Old style"}]}}
    task = (await _rpc(env, "message/send", params))["result"]
    assert task["kind"] == "task" and task["status"]["state"] == "completed"
    r = await env.client.post(DOOR, json={"jsonrpc": "2.0", "id": 9, "method": "SendStreamingMessage",
                                          "params": _msg({"text": "Stream"})})
    events = [json.loads(line[6:])["result"] for line in r.text.splitlines() if line.startswith("data: ")]
    assert "task" in events[0] and events[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert any("artifactUpdate" in e for e in events)


async def test_files_in_go_on_the_agent(env, monkeypatch):
    seen = {}

    async def put(host, port, auth, parts):
        seen["names"] = [agent_a2a.w.extension_for(p, i) for i, p in enumerate(parts)]
        return {"attachment_notes": ["From an A2A caller: \"notes.txt\" (5 B)"], "file_paths": ["/x/notes.txt"]}

    monkeypatch.setattr(agent_a2a, "_put_files", put)
    data = base64.b64encode(b"hello").decode()
    task = (await _rpc(env, "SendMessage", _msg({"raw": data, "filename": "notes.txt"})))["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert seen["names"] == ["notes.txt"]
    chat = next(f for f in env.agent.frames if f["type"] == "chat")
    assert chat["file_paths"] == ["/x/notes.txt"] and chat["content"] == "See the attached files."


async def test_cancel(env):
    env.agent.hold = True
    out = await _rpc(env, "SendMessage", {**_msg({"text": "Long one"}), "configuration": {"returnImmediately": True}})
    task = out["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_WORKING"
    for _ in range(100):
        if any(f["type"] == "chat" for f in env.agent.frames):
            break
        await asyncio.sleep(0.02)
    cancelled = (await _rpc(env, "CancelTask", {"id": task["id"]}))["result"]
    assert cancelled["status"]["state"] == "TASK_STATE_CANCELED"
    for _ in range(100):
        if any(f["type"] == "cancel" for f in env.agent.frames):
            break
        await asyncio.sleep(0.02)
    assert any(f["type"] == "cancel" for f in env.agent.frames)
    again = await _rpc(env, "CancelTask", {"id": task["id"]})
    assert again["error"]["code"] == -32002


async def test_a_stopped_agent(env):
    r = await env.client.post("/fd/a2a/agents/sleeper", json={
        "jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": _msg({"text": "Hi"})})
    task = r.json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_REJECTED"
    assert "isn't running" in task["status"]["message"]["parts"][0]["text"]
