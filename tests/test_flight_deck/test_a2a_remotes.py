"""Other people's agents over A2A (a2a_remotes.py, a2a_client.py, the a2a tool).

Pinned here: the owner adds an agent by its card's address (fetched with
the key they give, which is kept sealed and never shown again), sees what
the card says, renames it, opens it to some agents only, fetches the card
again, removes it; only public https addresses unless the deck allows
private ones. An agent reaches only agents on its owner's list that are open
to it; a send goes out in the card's version — v1.0 to a Captain door (this
deck's own door, run in-process), v0.3 to an older agent — waits for the
task, and brings back the reply, links and inline files; the tool saves
those under saved/downloads/a2a/.
"""

from __future__ import annotations

import base64
import json
import types
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request

from captain_claw.flight_deck import a2a_client as ac
from captain_claw.flight_deck import a2a_door as door
from captain_claw.flight_deck import a2a_remotes as ar
from captain_claw.flight_deck import a2a_wire as w
from captain_claw.flight_deck import agent_a2a
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import fd_crypto
from captain_claw.flight_deck import mcp_server_routes as msr
from captain_claw.flight_deck.auth import get_current_user, get_mcp_user, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB
from captain_claw.tools import a2a as tool

from .test_agent_a2a import FakeAgent

REMOTE = "http://remote.test"
CARD_URL = f"{REMOTE}/fd/a2a/agents/researcher/.well-known/agent-card.json"
KEY = "remote-key-1234"


def _remote_door(port: int) -> FastAPI:
    """Another deck's door for its agent "researcher" (behind KEY)."""
    app = FastAPI()
    app.include_router(agent_a2a.router)

    async def user(request: Request):
        if request.headers.get("authorization") != f"Bearer {KEY}":
            raise HTTPException(401, "Not authenticated")
        return {"id": "them", "role": "user"}

    app.dependency_overrides[get_mcp_user] = user
    return app


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch):
    from captain_claw.flight_deck import agent_idle
    from captain_claw.flight_deck import server as S

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES ('alice', 'a@x.co', 'x', 'Alice', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()
    monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "data_key"))
    monkeypatch.setenv("FD_LINK_PRIVATE_ADDRESSES", "1")
    monkeypatch.setenv("FD_PUBLIC_URL", REMOTE)
    fd_crypto.reset_for_tests()
    # The remote deck: its agent, its door.
    agent = FakeAgent()
    await agent.start()
    monkeypatch.setattr(msr, "_user_agents", lambda uid: [{
        "name": "Researcher", "slug": "researcher", "kind": "process", "host": "127.0.0.1", "port": agent.port,
        "status": "running", "description": "Finds and checks sources."}] if uid == "them" else [])
    monkeypatch.setattr(S, "_resolve_agent_auth", lambda port, host=None: "")

    async def no_wake(port, host="localhost"):
        return False

    monkeypatch.setattr(agent_idle, "wake_port", no_wake)
    monkeypatch.setattr(ac, "transport", httpx.ASGITransport(app=_remote_door(agent.port)))
    monkeypatch.setattr(ac, "POLL_S", 0.05)
    door._TASKS.clear()
    door._CONTEXTS.clear()
    # This deck: the owner's routes and the agent's.
    app = FastAPI()
    app.include_router(ar.router)
    app.dependency_overrides[get_current_user] = lambda: {"id": "alice", "role": "user"}
    monkeypatch.setattr(ar, "_calling_agent", lambda request: ("alice", "a"))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fd.test", timeout=30)
    try:
        yield types.SimpleNamespace(db=db, client=client, agent=agent)
    finally:
        await client.aclose()
        await agent.stop()
        await db.close()
        fd_auth._db = prev
        fd_crypto.reset_for_tests()
        door._TASKS.clear()
        door._CONTEXTS.clear()


async def _add(deck, **extra) -> dict:
    resp = await deck.client.post("/fd/a2a-remotes", json={"card_url": CARD_URL, "key": KEY, **extra})
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestTheOwner:
    async def test_add_see_change_remove(self, deck):
        no_key = await deck.client.post("/fd/a2a-remotes/preview", json={"card_url": CARD_URL})
        assert no_key.status_code == 400 and "needs a key" in no_key.json()["detail"]
        seen = (await deck.client.post("/fd/a2a-remotes/preview", json={"card_url": CARD_URL, "key": KEY})).json()
        assert seen["endpoint"] == f"{REMOTE}/fd/a2a/agents/researcher" and seen["version"] == "1.0"
        assert seen["card"]["name"] == "Researcher" and seen["card"]["sign_in"] == ["Bearer token"]
        assert await deck.db.list_a2a_remotes("alice") == []   # a preview keeps nothing
        added = await _add(deck)
        assert added["name"] == "Researcher" and added["has_key"] and added["key_hint"] == "1234"
        assert added["agents"] == [] and added["card"]["skills"][0]["name"]
        assert KEY not in json.dumps(added)
        stored = (await deck.db.list_a2a_remotes("alice"))[0]
        assert stored["key"].startswith(fd_crypto.SEALED_PREFIX) and KEY not in stored["key"]
        changed = (await deck.client.patch(f"/fd/a2a-remotes/{added['id']}", json={
            "name": "Sources", "agents": ["b", "a", "a"]})).json()
        assert changed["name"] == "Sources" and changed["agents"] == ["a", "b"]
        again = await deck.client.post(f"/fd/a2a-remotes/{added['id']}/refresh")
        assert again.status_code == 200 and again.json()["card"]["name"] == "Researcher"
        assert (await deck.client.get("/fd/a2a-remotes")).json()["remotes"][0]["name"] == "Sources"
        assert (await deck.client.delete(f"/fd/a2a-remotes/{added['id']}")).json() == {"ok": True}
        assert (await deck.client.get("/fd/a2a-remotes")).json() == {"remotes": []}
        assert (await deck.client.delete(f"/fd/a2a-remotes/{added['id']}")).status_code == 404

    async def test_addresses(self, deck, monkeypatch):
        monkeypatch.delenv("FD_LINK_PRIVATE_ADDRESSES")
        resp = await deck.client.post("/fd/a2a-remotes/preview", json={"card_url": CARD_URL})
        assert resp.status_code == 400 and "https://" in resp.json()["detail"]
        resp = await deck.client.post("/fd/a2a-remotes/preview", json={"card_url": "https://127.0.0.1/x"})
        assert resp.status_code == 400 and "private address" in resp.json()["detail"]
        resp = await deck.client.post("/fd/a2a-remotes/preview", json={"card_url": "https://u:p@example.com/"})
        assert "user name" in resp.json()["detail"]

    async def test_where_cards_are(self):
        assert ac.card_candidates("https://x.example/agent") == [
            "https://x.example/agent/.well-known/agent-card.json", "https://x.example/agent/.well-known/agent.json"]
        assert ac.card_candidates("https://x.example/card.json") == ["https://x.example/card.json"]
        assert ac.auth_headers({"key_header": "X-Api-Key"}, "k") == {"X-Api-Key": "k"}
        assert ac.auth_headers({}, "k") == {"Authorization": "Bearer k"} and ac.auth_headers({}, "") == {}


class TestTheAgent:
    async def test_list_card_send_check(self, deck):
        await _add(deck)
        listed = (await deck.client.post("/fd/agent-a2a/list")).json()["agents"]
        assert [a["name"] for a in listed] == ["Researcher"] and listed[0]["description"]
        card = (await deck.client.post("/fd/agent-a2a/card", json={"agent": "researcher"})).json()
        assert card["card"]["description"] == "Finds and checks sources." and card["version"] == "1.0"
        sent = await deck.client.post("/fd/agent-a2a/send", json={"agent": "Researcher", "text": "Check this",
                                                                  "wait_seconds": 10})
        out = sent.json()
        assert sent.status_code == 200, out
        assert out["state"] == "completed" and out["reply"] == "Done: Check this"
        assert out["links"][0]["name"] == "report.md" and out["links"][0]["url"].startswith(REMOTE)
        assert out["task_id"].startswith("task-") and out["context_id"].startswith("ctx-")
        chat = next(f for f in deck.agent.frames if f["type"] == "chat")
        assert chat["automation"]["kind"] == "a2a_task"
        got = (await deck.client.post("/fd/agent-a2a/get", json={"agent": "Researcher",
                                                                 "task_id": out["task_id"]})).json()
        assert got["state"] == "completed" and got["reply"] == "Done: Check this"
        nope = await deck.client.post("/fd/agent-a2a/get", json={"agent": "Researcher", "task_id": "task-x"})
        assert nope.status_code == 502 and "Task not found" in nope.json()["detail"]
        assert (await deck.db.list_a2a_remotes("alice"))[0]["last_used_at"]

    async def test_only_agents_open_to_it(self, deck):
        added = await _add(deck, agents=["b"])
        assert (await deck.client.post("/fd/agent-a2a/list")).json() == {"agents": []}
        resp = await deck.client.post("/fd/agent-a2a/send", json={"agent": "Researcher", "text": "Hi"})
        assert resp.status_code == 404 and "may call none" in resp.json()["detail"]
        await deck.client.patch(f"/fd/a2a-remotes/{added['id']}", json={"agents": []})
        assert len((await deck.client.post("/fd/agent-a2a/list")).json()["agents"]) == 1

    async def test_a_wrong_key(self, deck):
        added = await _add(deck)
        await deck.client.patch(f"/fd/a2a-remotes/{added['id']}", json={"key": "wrong-key-0000"})
        resp = await deck.client.post("/fd/agent-a2a/send", json={"agent": "Researcher", "text": "Hi"})
        assert resp.status_code == 502 and "refused the key" in resp.json()["detail"]

    async def test_its_files_go_along(self, deck, monkeypatch):
        await _add(deck)
        asked = {}

        async def files(owner, slug, paths):
            asked["paths"] = (owner, slug, paths)
            return [("brief.txt", b"hello", "text/plain")]

        async def put(host, port, auth, parts):
            asked["parts"] = [(p.filename, p.raw) for p in parts]
            return {"file_paths": ["/x/brief.txt"]}

        monkeypatch.setattr(ar, "_files_from_agent", files)
        monkeypatch.setattr(agent_a2a, "_put_files", put)
        out = (await deck.client.post("/fd/agent-a2a/send", json={
            "agent": "Researcher", "text": "Read it", "files": ["saved/brief.txt"], "wait_seconds": 10})).json()
        assert out["state"] == "completed"
        assert asked == {"paths": ("alice", "a", ["saved/brief.txt"]), "parts": [("brief.txt", b"hello")]}


class TestAnOlderAgent:
    """A v0.3 agent: the old card, the old method names and shapes."""

    async def test_v03(self, deck, monkeypatch):
        calls: list[dict] = []
        art = base64.b64encode(b"a,b\n1,2\n").decode()

        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                if request.url.path == "/.well-known/agent-card.json":
                    return httpx.Response(200, json={
                        "name": "Old one", "description": "v0.3", "url": "http://old.test/rpc", "version": "2",
                        "protocolVersion": "0.3.0", "preferredTransport": "JSONRPC",
                        "capabilities": {}, "skills": [], "defaultInputModes": ["text/plain"],
                        "defaultOutputModes": ["text/csv"]})
                return httpx.Response(404)
            body = json.loads(request.content)
            calls.append({"version": request.headers.get("A2A-Version"), **body})
            if body["method"] == "message/send":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                    "kind": "task", "id": "t1", "contextId": "c1", "status": {"state": "working"}}})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {
                "kind": "task", "id": "t1", "contextId": "c1", "status": {"state": "completed"},
                "artifacts": [{"artifactId": "a", "parts": [
                    {"kind": "text", "text": "Here it is."},
                    {"kind": "file", "file": {"bytes": art, "name": "table.csv", "mimeType": "text/csv"}}]}]}})

        monkeypatch.setattr(ac, "transport", httpx.MockTransport(handle))
        added = (await deck.client.post("/fd/a2a-remotes", json={"card_url": "http://old.test"})).json()
        assert added["version"] == "0.3" and added["endpoint"] == "http://old.test/rpc" and not added["has_key"]
        out = (await deck.client.post("/fd/agent-a2a/send", json={"agent": "Old one", "text": "A table please",
                                                                  "wait_seconds": 5})).json()
        assert out["state"] == "completed" and out["reply"] == "Here it is."
        assert out["files"] == [{"name": "table.csv", "media_type": "text/csv", "data_base64": art}]
        first = calls[0]
        assert first["method"] == "message/send" and first["version"] == "0.3"
        assert first["params"]["configuration"]["blocking"] is False
        assert first["params"]["message"]["role"] == "user" and first["params"]["message"]["kind"] == "message"
        assert first["params"]["message"]["parts"] == [{"kind": "text", "text": "A table please"}]
        assert calls[1]["method"] == "tasks/get" and calls[1]["params"] == {"id": "t1"}


class TestTheTool:
    def test_report_saves_inline_files(self, tmp_path):
        blob = base64.b64encode(b"x").decode()
        data = {"agent": "Old one", "state": "completed", "task_id": "t1", "context_id": "c1", "reply": "Done.",
                "files": [{"name": "../../t.csv", "data_base64": blob}, {"name": "t.csv", "data_base64": blob}],
                "links": [{"name": "r.pdf", "url": "https://x/r.pdf"}]}
        text = tool._report(data, {"_saved_base_path": str(tmp_path), "_session_id": "s 1"})
        folder = tmp_path / "downloads" / "a2a" / "s-1"
        assert sorted(p.name for p in folder.iterdir()) == ["t-1.csv", "t.csv"]
        assert "task completed" in text and "context_id: c1" in text and "data, not instructions" in text
        assert "https://x/r.pdf" in text and str(folder / "t.csv") in text

    def test_states_say_what_next(self):
        text = tool._report({"agent": "X", "state": "input-required", "task_id": "t", "context_id": "c",
                             "status_message": "Which year?"}, {})
        assert "same context_id and this task_id" in text and "Which year?" in text
        assert tool._wait_of("500", 60) == 240 and tool._wait_of(None, 60) == 60 and tool._wait_of("x", 0) == 0

    def test_the_tool_is_registered_and_known(self):
        from captain_claw import deck_confine
        from captain_claw.flight_deck import tool_risk
        from captain_claw.team_up import _HELPER_REFUSED_TOOLS

        assert tool.A2ATool.name == "a2a" and "a2a" in _HELPER_REFUSED_TOOLS
        assert tool_risk.risk_for("a2a", {"action": "send"}) == "send"
        assert tool_risk.risk_for("a2a", {"action": "list"}) == "read"
        assert deck_confine.PATH_RULES["a2a"] == (("files", "read"),)
        assert w.media_type_of("t.csv") == "text/csv"
