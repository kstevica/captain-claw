"""Serving decks, the link side (P3 of docs/serving-closed-agents-plan.md).

One link, one system, many users: every message names its ``user``; each user
runs on their own channel (``link:<their deck user>:<link>``) and process —
started on their first message — with their own allowance, no automation
marker and nothing of the manager's. What comes back names the user too, on
the socket and in the HTTP events.

A real DB and FD_DATA_DIR per test; agents are stand-ins on the real bus
(glasses_bridge channels), and a process "starts" by joining the running list.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml

from captain_claw.flight_deck import agent_link as al
from captain_claw.flight_deck import glasses_bridge as gb
from captain_claw.flight_deck import serving_deck

LINK_KEY = "cc_link_" + "s" * 40
OTHER_LINK_KEY = "cc_link_" + "t" * 40


class _AgentWS:
    def __init__(self):
        self.frames: list = []

    async def send(self, text):
        self.frames.append(json.loads(text))


class _System:
    """The system's socket into /link/ws, open until it closes."""

    def __init__(self, key: str = LINK_KEY):
        self.headers = {"authorization": f"Bearer {key}"}
        self.query_params: dict = {}
        self.sent: list = []
        self.closed: int | None = None
        self.accepted = False
        self._in: asyncio.Queue = asyncio.Queue()

    async def accept(self):
        self.accepted = True

    async def close(self, code=1000, reason=""):
        self.closed = code
        self._in.put_nowait(None)

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    async def receive(self):
        item = await self._in.get()
        if item is None:
            return {"type": "websocket.disconnect", "code": 1000}
        return {"type": "websocket.receive", "text": item if isinstance(item, str) else json.dumps(item)}

    def say(self, **frame):
        self._in.put_nowait(frame)

    def leave(self):
        self._in.put_nowait(None)

    def of(self, user: str, kind: str = "") -> list:
        return [m for m in self.sent if m.get("user") == user and (not kind or m["type"] == kind)]


async def _settle(n: int = 40):
    """Long enough for what a frame starts (DB calls run on aiosqlite's thread)."""
    for _ in range(n):
        await asyncio.sleep(0.005)


async def _until(check, timeout: float = 5.0) -> None:
    """Until *check()* holds (or *timeout* s), for what takes longer than
    _settle(): a user made on the spot hashes their password with bcrypt
    (~0.25 s) in a worker thread, while the loop keeps going."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not check() and loop.time() < end:
        await asyncio.sleep(0.005)


async def _add_user(db, uid: str, role: str = "user") -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')", (uid, f"{uid}@x.co", uid, role))
    await db._db.commit()


def _template(data: Path, agent: str = "helper") -> None:
    folder = data / "templates" / agent / "v1"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.dump({"model": {"provider": "anthropic", "model": "claude-haiku-5-5"}}))
    (data / "templates" / agent / "current").write_text("v1\n")


@pytest.fixture
async def fleet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A serving deck with one link (manager "mgr", agent "helper") and
    another manager's; stand-in processes that start when asked."""
    import types

    from captain_claw.flight_deck import (
        agent_handshake,
        mcp_server_routes,
        rate_limiter,
        server,
        serving_routes,
        usage_quota,
    )
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck.db import FlightDeckDB

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    fd_auth.set_auth_db(db)
    await _add_user(db, "mgr", role="admin")
    await _add_user(db, "other-mgr")
    link = await db.create_agent_link("mgr", name="Shop", agent_slug="helper", instructions="Keep it short.",
                                      key_hash=fd_auth.hash_token(LINK_KEY), key_hint="ssss")
    other = await db.create_agent_link("other-mgr", name="Other", agent_slug="helper", instructions="",
                                       key_hash=fd_auth.hash_token(OTHER_LINK_KEY), key_hint="tttt")
    data = tmp_path / "fd-data"
    data.mkdir()
    _template(data)
    monkeypatch.setenv("FD_SERVING", "1")
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(serving_routes, "_locks", {})
    for name in ("_turns", "_queues", "_seen", "_workers", "_live", "_headless", "_http_waits",
                 "_systems", "_served"):
        monkeypatch.setattr(al, name, {})
    monkeypatch.setattr(gb, "_channels", {})

    # The manager's own agent of the same name: a served user's message must never land on it.
    agents: dict[int, _AgentWS] = {1: _AgentWS()}
    running: dict[str, list[dict]] = {"mgr": [{"slug": "helper", "name": "helper", "port": 1, "status": "running"}]}
    monkeypatch.setattr(mcp_server_routes, "_user_agents", lambda uid: list(running.get(uid, [])))
    starts: list[str] = []

    async def start_process(key):
        slug = serving_deck.slug_for(key)
        entry = server._load_process_registry().get(slug)
        if entry is None:
            return False
        port = 100 + len(agents)
        agents[port] = _AgentWS()
        running[str(entry["owner"])] = [{"slug": slug, "name": "helper", "port": port, "status": "running"}]
        starts.append(key)
        return True

    monkeypatch.setattr(serving_routes, "start_process", start_process)

    async def bind(ch, host, port):
        ch.agent_ws = agents[port]
        ch.context_sent = True

    monkeypatch.setattr(gb, "_ensure_agent_binding", bind)
    waits: list = []

    async def await_link(ch, wait=5.0):
        waits.append((ch.channel_id, wait))
        return ch.agent_ws is not None

    monkeypatch.setattr(gb, "await_agent_link", await_link)
    admitted: list[str] = []
    refused: set[str] = set()

    async def admit(user_id, text):
        admitted.append(user_id)
        if user_id in refused:
            return False, {"blocked": "messages", "messages": {"limit": 20}, "resets_at": ""}
        return True, None

    monkeypatch.setattr(usage_quota, "admit_message", admit)
    told: list = []

    async def identity(owner_id, slug, **_kw):
        told.append((owner_id, slug))
        return {"type": "identity", "owner": owner_id}

    monkeypatch.setattr(agent_handshake, "identity_frame", identity)

    async def user(external: str, manager: str = "mgr") -> types.SimpleNamespace:
        """A served user, made as POST /link/users does (stopped)."""
        uid, _made = await serving_routes.ensure(manager, "helper", external)
        lid = link["id"] if manager == "mgr" else other["id"]
        key = serving_deck.user_key(manager, "helper", external)
        return types.SimpleNamespace(id=uid, cid=f"link:{uid}:{lid}", key=key, slug=serving_deck.slug_for(key))

    def agent_of(uid: str) -> _AgentWS:
        return agents[running[uid][0]["port"]]

    async def answer(cid: str, text: str):
        await gb._forward_agent_msg(gb._channels[cid], {"type": "chat_message", "role": "assistant", "content": text})
        await gb._forward_agent_msg(gb._channels[cid], {"type": "status", "status": "ready"})
        await _settle()

    async def connect(key: str = LINK_KEY) -> tuple[_System, asyncio.Task]:
        sock = _System(key)
        task = asyncio.create_task(al.link_ws(sock))
        await _settle()
        return sock, task

    try:
        yield types.SimpleNamespace(db=db, link=link, other=other, agents=agents, running=running, starts=starts,
                                    waits=waits, admitted=admitted, refused=refused, told=told, user=user,
                                    agent_of=agent_of, answer=answer, connect=connect)
    finally:
        for task in list(al._workers.values()):
            task.cancel()
        await _settle()
        await db.close()
        fd_auth._db = prev


def _client():
    from captain_claw.flight_deck import server

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=("203.0.113.9", 40001)),
                             base_url="http://fd.test")


def _key(key: str = LINK_KEY) -> dict:
    return {"Authorization": f"Bearer {key}"}


# ── the socket ───────────────────────────────────────────────────────


async def test_a_message_on_the_socket_must_name_its_user(fleet):
    sock, task = await fleet.connect()
    assert sock.accepted and sock.sent[0] == {"type": "bound", "agent": "helper", "serving": True}
    sock.say(type="message", id="m1", text="Hello")
    sock.say(type="ack", re="m1")
    sock.say(type="message", id="m2", text="Hello", user="")
    sock.say(type="ping", t=3)
    await _settle()
    assert sock.sent[1:] == [
        {"type": "error", "re": "m1", "text": 'Name the message\'s user: "user": "<their id>".'},
        {"type": "error", "re": None, "text": 'Name the message\'s user: "user": "<their id>".'},
        {"type": "error", "re": "m2", "text": 'Name the message\'s user: "user": "<their id>".'},
        {"type": "pong", "t": 3},
    ]
    assert al._queues == {} and fleet.agents[1].frames == []
    sock.leave()
    await task


async def test_an_unknown_user_is_refused_unless_the_link_makes_users(fleet):
    sock, task = await fleet.connect()
    sock.say(type="message", id="m1", text="Hello", user="ghost")
    await _settle()
    assert sock.sent[-1] == {"type": "error", "re": "m1", "user": "ghost",
                             "text": 'No user "ghost" on this link: make them first (POST /link/users).'}
    assert await fleet.db.get_serving_user("mgr", "helper", "ghost") is None

    await fleet.db.update_agent_link(fleet.link["id"], "mgr", create_users=1)
    sock.say(type="message", id="m2", text="Hello", user="ghost")
    await _until(lambda: sock.of("ghost", "accepted"))  # made on the spot: a bcrypt hash, off the loop
    await _settle()
    row = await fleet.db.get_serving_user("mgr", "helper", "ghost")
    assert row is not None
    assert fleet.starts == [serving_deck.user_key("mgr", "helper", "ghost")]
    assert sock.of("ghost", "accepted") == [{"type": "accepted", "id": "m2", "queued": 0, "user": "ghost"}]
    assert [f["content"] for f in fleet.agent_of(str(row["user_id"])).frames] == ["Hello"]
    sock.leave()
    await task


async def test_two_users_run_on_their_own_processes_and_never_cross(fleet):
    one, two = await fleet.user("ext-1"), await fleet.user("ext-2")
    sock, task = await fleet.connect()
    # The same message id from two users: two messages.
    sock.say(type="message", id="m1", text="from one", user="ext-1")
    sock.say(type="message", id="m1", text="from two", user="ext-2")
    await _settle()
    assert sorted(fleet.starts) == sorted([one.key, two.key])  # each started by their first message
    assert sock.of("ext-1", "accepted") == [{"type": "accepted", "id": "m1", "queued": 0, "user": "ext-1"}]
    assert sock.of("ext-2", "accepted") == [{"type": "accepted", "id": "m1", "queued": 0, "user": "ext-2"}]
    sent_one, sent_two = fleet.agent_of(one.id).frames, fleet.agent_of(two.id).frames
    assert [f["content"] for f in sent_one] == ["from one"]
    assert [f["content"] for f in sent_two] == ["from two"]
    assert fleet.agents[1].frames == []  # the manager's own agent heard nothing
    for frame in (*sent_one, *sent_two):
        # The person's own words: no automation marker, nothing of the manager's fleet.
        assert "automation" not in frame
        assert (frame["source"], frame["source_label"]) == ("link", "Shop")
        assert frame["context_notes"] == al.served_context_notes(fleet.link)
        assert "Keep it short." in frame["context_notes"][1]
    assert fleet.told == []
    # Each turn is charged to its own user, and their just-started process got time to come up.
    assert sorted(fleet.admitted) == sorted([one.id, two.id]) and "mgr" not in fleet.admitted
    assert {(cid, wait) for cid, wait in fleet.waits if wait == al.COLD_START_WAIT_S} == {
        (one.cid, al.COLD_START_WAIT_S), (two.cid, al.COLD_START_WAIT_S)}

    await fleet.answer(two.cid, "two's answer")
    await fleet.answer(one.cid, "one's answer")
    assert [(m["user"], m["re"], m["text"]) for m in sock.sent if m["type"] == "reply"] == [
        ("ext-2", "m1", "two's answer"), ("ext-1", "m1", "one's answer")]
    assert all("user" in m for m in sock.sent[1:])  # after the socket's own "bound", every frame names its user
    sock.leave()
    await task
    assert al._systems == {} and al._served == {}


async def test_one_users_messages_wait_their_turn_without_holding_up_another(fleet):
    one, two = await fleet.user("ext-1"), await fleet.user("ext-2")
    sock, task = await fleet.connect()
    sock.say(type="message", id="a", text="first", user="ext-1")
    sock.say(type="message", id="b", text="second", user="ext-1")
    await _settle()
    sock.say(type="message", id="c", text="other", user="ext-2")
    await _settle()
    assert [f["content"] for f in fleet.agent_of(one.id).frames] == ["first"]
    assert [f["content"] for f in fleet.agent_of(two.id).frames] == ["other"]
    assert sock.of("ext-1", "accepted")[1]["queued"] == 1
    await fleet.answer(one.cid, "done")
    assert [f["content"] for f in fleet.agent_of(one.id).frames] == ["first", "second"]
    sock.leave()
    await task


async def test_the_allowance_is_the_users_own(fleet):
    one, two = await fleet.user("ext-1"), await fleet.user("ext-2")
    fleet.refused.add(one.id)
    sock, task = await fleet.connect()
    sock.say(type="message", id="m1", text="hi", user="ext-1")
    sock.say(type="message", id="m2", text="hi", user="ext-2")
    await _settle()
    assert fleet.agent_of(one.id).frames == []
    assert [f["content"] for f in fleet.agent_of(two.id).frames] == ["hi"]
    errors = sock.of("ext-1", "error")
    assert len(errors) == 1 and errors[0]["re"] == "m1"
    sock.leave()
    await task


async def test_a_kept_answer_comes_again_after_a_reconnect(fleet):
    one = await fleet.user("ext-1")
    sock, task = await fleet.connect()
    sock.say(type="message", id="m1", text="slow one", user="ext-1")
    await _settle()
    sock.leave()
    await task
    assert al._served == {}
    await fleet.answer(one.cid, "here it is")  # while the system is away: kept
    assert not [m for m in sock.sent if m["type"] == "reply"]

    again, task2 = await fleet.connect()
    await _settle()
    assert [(m["user"], m["re"], m["text"]) for m in again.sent if m["type"] == "reply"] == [
        ("ext-1", "m1", "here it is")]
    again.leave()
    await task2


async def test_a_new_socket_takes_over_the_link(fleet):
    await fleet.user("ext-1")
    first, task1 = await fleet.connect()
    second, task2 = await fleet.connect()
    assert first.closed == 4409
    await task1
    assert al._systems[fleet.link["id"]].ws is second
    second.say(type="message", id="m1", text="hi", user="ext-1")
    await _settle()
    assert second.of("ext-1", "accepted") and not first.of("ext-1")
    second.leave()
    await task2


async def test_another_managers_user_never_runs_on_this_link(fleet):
    theirs = await fleet.user("ext-1", manager="other-mgr")
    assert await al.served_conn(fleet.link, theirs.id, al._HeadlessSocket()) is None
    sock, task = await fleet.connect()
    sock.say(type="message", id="m1", text="hi", user="ext-1")
    await _settle()
    assert sock.sent[-1]["type"] == "error" and sock.sent[-1]["user"] == "ext-1"
    assert fleet.starts == []
    sock.leave()
    await task


async def test_dropping_the_link_clears_every_users_channel(fleet):
    one, two = await fleet.user("ext-1"), await fleet.user("ext-2")
    sock, task = await fleet.connect()
    for n, ext in enumerate(("ext-1", "ext-1", "ext-2")):
        sock.say(type="message", id=f"m{n}", text="hi", user=ext)
    await _settle()
    assert {one.cid, two.cid} <= set(al._live) and al._queues[one.cid]  # (ext-1's second is waiting)
    await al._drop_link("mgr", fleet.link["id"], "removed")
    await task
    assert sock.closed == 4401
    assert al._systems == {} and al._served == {}
    for store in (al._queues, al._seen, al._live, al._headless, al._http_waits):
        assert not [c for c in store if c.endswith(":" + fleet.link["id"])]


async def test_deleting_a_user_forgets_their_channels(fleet):
    one, two = await fleet.user("ext-1"), await fleet.user("ext-2")
    sock, task = await fleet.connect()
    sock.say(type="message", id="m1", text="hi", user="ext-1")
    sock.say(type="message", id="m2", text="queued", user="ext-1")
    sock.say(type="message", id="m3", text="hi", user="ext-2")
    await _settle()
    async with _client() as c:
        r = await c.delete("/link/users/ext-1", headers=_key())
    assert r.json() == {"user": "ext-1", "deleted": True}
    for store in (al._queues, al._seen, al._live, al._turns, al._headless, gb._channels):
        assert one.cid not in store
    assert two.cid in al._live and list(al._served[fleet.link["id"]]) == ["ext-2"]
    sock.leave()
    await task


# ── HTTP ─────────────────────────────────────────────────────────────


async def test_http_messages_name_their_user_and_ids_are_per_user(fleet):
    one, two = await fleet.user("ext-1"), await fleet.user("ext-2")
    async with _client() as c:
        r = await c.post("/link/messages", headers=_key(), json={"id": "a1", "text": "hi"})
        assert r.status_code == 400 and "user" in r.json()["error"]
        r = await c.post("/link/messages", headers=_key(), json={"id": "a1", "text": "hi", "user": "ghost"})
        assert r.status_code == 404 and r.json()["user"] == "ghost"
        assert await fleet.db.get_serving_user("mgr", "helper", "ghost") is None

        r1 = await c.post("/link/messages", headers=_key(), json={"id": "a1", "text": "one", "user": "ext-1"})
        r2 = await c.post("/link/messages", headers=_key(), json={"id": "a1", "text": "two", "user": "ext-2"})
        assert (r1.status_code, r1.json()) == (202, {"id": "a1", "user": "ext-1", "status": "queued", "queued": 0})
        assert (r2.status_code, r2.json()) == (202, {"id": "a1", "user": "ext-2", "status": "queued", "queued": 0})
        await _settle()
        assert [f["content"] for f in fleet.agent_of(one.id).frames] == ["one"]
        assert [f["content"] for f in fleet.agent_of(two.id).frames] == ["two"]
        assert "automation" not in fleet.agent_of(one.id).frames[0] and fleet.told == []

        await fleet.answer(one.cid, "for one")
        await fleet.answer(two.cid, "for two")
        events = (await c.get("/link/events", headers=_key())).json()["events"]
        assert [(e["type"], e["re"], e["user"], e["text"]) for e in events] == [
            ("reply", "a1", "ext-1", "for one"), ("reply", "a1", "ext-2", "for two")]

        # Sent again: each user's own answer, never the other's.
        d1 = await c.post("/link/messages", headers=_key(), json={"id": "a1", "text": "one", "user": "ext-1"})
        d2 = await c.post("/link/messages", headers=_key(), json={"id": "a1", "text": "two", "user": "ext-2"})
    assert d1.json()["status"] == "duplicate" and d1.json()["event"]["text"] == "for one"
    assert d2.json()["status"] == "duplicate" and d2.json()["event"]["text"] == "for two"
    assert sorted(fleet.admitted) == sorted([one.id, two.id])


async def test_http_makes_a_user_on_the_spot_only_when_the_link_says_so(fleet):
    await fleet.db.update_agent_link(fleet.link["id"], "mgr", create_users=1)
    async with _client() as c:
        r = await c.post("/link/messages", headers=_key(), json={"id": "x", "text": "hi", "user": "new-1"})
    assert r.status_code == 202 and r.json()["user"] == "new-1"
    row = await fleet.db.get_serving_user("mgr", "helper", "new-1")
    await _settle()
    assert [f["content"] for f in fleet.agent_of(str(row["user_id"])).frames] == ["hi"]


async def test_http_waits_for_the_users_answer(fleet):
    one = await fleet.user("ext-1")

    async def reply_soon():
        for _ in range(200):
            await asyncio.sleep(0)
            if fleet.running.get(one.id) and fleet.agent_of(one.id).frames:
                await fleet.answer(one.cid, "right away")
                return

    async with _client() as c:
        helper = asyncio.create_task(reply_soon())
        r = await c.post("/link/messages?wait=5", headers=_key(), json={"id": "w1", "text": "hi", "user": "ext-1"})
        await helper
    body = r.json()
    assert body["status"] == "done" and body["user"] == "ext-1"
    assert (body["event"]["user"], body["event"]["text"]) == ("ext-1", "right away")


async def test_a_file_comes_from_the_users_own_process(fleet, monkeypatch):
    one = await fleet.user("ext-1")
    theirs = await fleet.user("ext-1", manager="other-mgr")
    asked: list = []

    async def endpoint(owner, slug):
        asked.append((owner, slug))
        raise RuntimeError("not running")

    monkeypatch.setattr(al, "_agent_endpoint", endpoint)
    mine = await fleet.db.add_link_file(fleet.link["id"], agent_slug=one.slug, path="saved/a.pdf",
                                        name="a.pdf", kind="document")
    # A file row naming another manager's user's process: not this link's.
    stray = await fleet.db.add_link_file(fleet.link["id"], agent_slug=theirs.slug, path="saved/b.pdf",
                                         name="b.pdf", kind="document")
    async with _client() as c:
        r = await c.get(f"/link/files/{mine}", headers=_key())
        s = await c.get(f"/link/files/{stray}", headers=_key())
    assert r.status_code == 503 and asked == [(one.id, one.slug)]
    assert s.status_code == 404


# ── the manager's links ──────────────────────────────────────────────


async def test_a_serving_links_settings(fleet):
    from fastapi import FastAPI

    from captain_claw.flight_deck.auth import create_access_token

    app = FastAPI()
    app.include_router(al.router)
    head = {"Authorization": f"Bearer {create_access_token('mgr')}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fd.test") as c:
        none = await c.post("/fd/links", headers=head, json={"name": "No agent"})
        bad = await c.post("/fd/links", headers=head, json={"name": "X", "agent_slug": "nobody"})
        out = await c.post("/fd/links", headers=head, json={"name": "X", "agent_slug": "helper",
                                                            "direction": "outbound"})
        made = await c.post("/fd/links", headers=head, json={"name": "Desk", "agent_slug": "helper",
                                                             "create_users": True})
        listed = (await c.get("/fd/links", headers=head)).json()["links"]
    assert none.status_code == 400 and bad.status_code == 400 and out.status_code == 400
    assert made.status_code == 200, made.text
    desk = next(row for row in listed if row["name"] == "Desk")
    assert desk["create_users"] is True or desk["create_users"] == 1
    shop = next(row for row in listed if row["name"] == "Shop")
    assert not shop["create_users"]
