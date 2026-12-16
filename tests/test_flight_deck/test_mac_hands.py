"""Mac hands — the person's own agents working the person's Mac (mac_hands.py).

Pinned here:

* only a Mac's own token ("Desktop · …") may lend a Mac — not a browser's or
  an MCP token, not nothing, and not once it's revoked;
* an agent's request goes to ITS OWNER's Mac, named after the agent, and the
  Mac's answer comes back (a picture too); nobody connected, a stopped agent,
  a Mac that goes away or takes too long each get a plain answer;
* what can't be asked of a Mac never reaches one;
* a shared agent's member's or a public page's visitor's turn never reaches
  the Mac: marked requests are refused, and so is the agent while a turn's
  grant is open for it;
* keys and tokens in what was read are masked before the agent gets them;
* the person's pages read what the Mac does for their agents, in plain words —
  never what was typed — and can stop an agent there;
* the Chrome channel and this one share their socket table (hands_link) and
  keep their sockets apart.
"""

from __future__ import annotations

import asyncio
import base64
import json
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException

from captain_claw.flight_deck import agent_identity, agent_names, speaker_grants
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import browser_clip as bc
from captain_claw.flight_deck import browser_hands as bh
from captain_claw.flight_deck import mac_hands as mh
from captain_claw.flight_deck.agent_identity import AgentCaller
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch):
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    for uid, name in (("alice", "Alice"), ("bob", "Bob")):
        await db._db.execute(
            "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
            f" VALUES ('{uid}', '{uid}@x.co', 'x', '{name}', 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
    await db._db.commit()
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    for mod in (mh, bh):
        monkeypatch.setattr(mod, "_CONNS", {})
        monkeypatch.setattr(mod, "_ACTS", {})
        monkeypatch.setattr(mod, "_RECENT", {})
    monkeypatch.setattr(mh, "_PINNED", {})
    speaker_grants._reset_for_tests()

    # Which agent is calling: X-Agent-Auth "<owner>:<slug>" (the real check resolves FD's records).
    def _caller(request, *, what):
        if agent_identity.is_browser_request(request):
            raise HTTPException(403, f"{what} is for Flight Deck agents, not browsers")
        raw = request.headers.get("X-Agent-Auth", "")
        owner, _, slug = raw.partition(":")
        if not slug:
            raise HTTPException(403, "Unknown agent")
        return AgentCaller(slug=slug, owner=owner)

    monkeypatch.setattr(agent_identity, "require_agent_caller", _caller)

    async def _name(slug, viewer_id=""):
        return {"scout": "Scout", "ledger": "Ledger"}.get(slug, slug)

    monkeypatch.setattr(agent_names, "display_name", _name)
    app = FastAPI()
    app.add_middleware(speaker_grants.GrantGuardMiddleware)
    app.include_router(bc.router)
    app.include_router(bc.owner_router)
    app.include_router(bh.router)
    app.include_router(mh.router)
    app.include_router(mh.agent_router)
    app.include_router(mh.owner_router)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=20)

    async def pat(uid="alice", name="Desktop · Studio Mac") -> str:
        raw = new_pat()
        await db.create_pat(uid, hash_token(raw), name)
        return raw

    try:
        yield {"client": client, "db": db, "ws": f"ws://127.0.0.1:{port}/fd/clip/desk/ws",
               "browser_ws": f"ws://127.0.0.1:{port}/fd/clip/hands/ws", "pat": pat,
               "jwt": {"Authorization": f"Bearer {create_access_token('alice')}"},
               "bob_jwt": {"Authorization": f"Bearer {create_access_token('bob')}"}}
    finally:
        await client.aclose()
        server.should_exit = True
        await task
        await db.close()
        set_auth_db(prev)
        speaker_grants._reset_for_tests()


class FakeMac:
    """The app's side of the socket: says hello, answers requests as told."""

    def __init__(self, url: str, token: str, *, stopped=(), answer=None, hello=None):
        self.url, self.token, self.stopped = url, token, list(stopped)
        self.hello = dict(hello or {})
        self.answer = answer or (lambda act: {"ok": True, "content": f"did {act['action']}"})
        self.acts: list[dict] = []
        self.other: list[dict] = []
        self.welcome: dict | None = None
        self.ws = None
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.ws = await websockets.connect(self.url)
        await self.ws.send(json.dumps({"type": "hello", "token": self.token, "mac": "Studio Mac",
                                       "version": "0.3.0", "stopped": self.stopped, **self.hello}))
        self.welcome = json.loads(await self.ws.recv())
        self.task = asyncio.create_task(self._serve())
        return self

    async def _serve(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") != "act":
                    self.other.append(msg)
                    continue
                self.acts.append(msg)
                got = self.answer(msg)
                if asyncio.iscoroutine(got):
                    got = await got
                if got is not None:
                    await self.ws.send(json.dumps({"type": "result", "id": msg["id"], **got}))
        except websockets.ConnectionClosed:
            pass

    async def send(self, msg: dict):
        await self.ws.send(json.dumps(msg))

    async def __aexit__(self, *exc):
        await self.ws.close()
        if self.task:
            await asyncio.wait([self.task], timeout=2)
        await asyncio.sleep(0.05)


def _agent(owner="alice", slug="scout") -> dict:
    return {"X-Agent-Auth": f"{owner}:{slug}"}


async def _act(c, action="look", args=None, *, owner="alice", slug="scout", wait=5):
    r = await c.post("/fd/mac-hands/agent/act", headers=_agent(owner, slug),
                     json={"action": action, "args": {"app": "Notes"} if args is None else args, "wait": wait})
    assert r.status_code == 200, r.text
    return r.json()


async def _until(what, tries=100):
    for _ in range(tries):
        if what():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it never happened")


# ── who may lend a Mac ────────────────────────────────────────────────


async def test_only_a_macs_own_token_may_lend_the_mac(deck):
    raw_mcp = new_pat()
    await deck["db"].create_pat("alice", hash_token(raw_mcp), "Claude Code")
    raw_browser = await deck["pat"](name="Browser · Chrome on macOS")
    for token in ("", "cc_pat_nope", raw_mcp, raw_browser, create_access_token("alice")):
        async with websockets.connect(deck["ws"]) as ws:
            await ws.send(json.dumps({"type": "hello", "token": token}))
            first = json.loads(await ws.recv())
            assert first["type"] == "denied"
            with pytest.raises(websockets.ConnectionClosed) as closed:
                await ws.recv()
            assert closed.value.rcvd.code == 4401
    # Saying nothing (or something else first) gets the socket closed too.
    async with websockets.connect(deck["ws"]) as ws:
        await ws.send(json.dumps({"type": "ping"}))
        with pytest.raises(websockets.ConnectionClosed) as closed:
            await ws.recv()
        assert closed.value.rcvd.code == 4400
    assert mh._CONNS == {}


async def test_a_macs_token_doesnt_lend_a_browser_and_the_two_are_kept_apart(deck):
    raw = await deck["pat"]()
    async with websockets.connect(deck["browser_ws"]) as ws:
        await ws.send(json.dumps({"type": "hello", "token": raw}))
        assert json.loads(await ws.recv())["type"] == "denied"
    async with FakeMac(deck["ws"], raw):
        assert len(mh.connections("alice")) == 1
        assert bh.connections("alice") == [] and bh._CONNS == {}


# ── requests ──────────────────────────────────────────────────────────


async def test_an_agents_request_runs_on_its_owners_mac_and_comes_back(deck):
    c = deck["client"]
    pic = base64.b64encode(b"\xff\xd8jpeg").decode()
    answers = {"shot": {"ok": True, "content": "A picture of “Notes”: 800×600 pixels.", "image": pic,
                        "image_type": "image/jpeg", "data": {"pixels": [800, 600]}},
               "press": {"ok": False, "code": "refused", "error": "The person said no: Scout may not press button “Send” in Mail.",
                         "says": "The person said no."}}
    status = (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()
    assert status == {"connected": False, "macs": [], "set_up": False, "stopped": False, "others_turn": False}
    none = await _act(c)
    assert none["no_mac"] and "hasn't connected a Mac" in none["error"]
    raw = await deck["pat"]()
    # Paired, but not lending its hands: the agent is told what the person has to do.
    off = await _act(c)
    assert off["no_mac"] and "Agents can use this Mac" in off["error"]
    async with FakeMac(deck["ws"], raw, answer=lambda a: answers[a["action"]]) as mac:
        assert mac.welcome == {"type": "welcome", "protocol": 1, "user": "Alice"}
        status = (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()
        assert status["connected"] and status["set_up"] and status["macs"][0]["mac"] == "Studio Mac"
        got = await _act(c, "shot", {"app": "Notes"})
        assert got["ok"] and got["image"] == pic and got["data"] == {"pixels": [800, 600]} and got["mac"] == "Studio Mac"
        act = mac.acts[-1]
        assert act["agent"] == {"slug": "scout", "name": "Scout"} and act["args"] == {"app": "Notes"}
        assert act["id"].startswith("ma_") and act["action"] == "shot" and act["wait"] == 5
        refused = await _act(c, "press", {"app": "Mail", "find": "Send"})
        assert refused == {"ok": False, "code": "refused", "mac": "Studio Mac",
                           "error": "The person said no: Scout may not press button “Send” in Mail."}
        # Another person's agent never reaches Alice's Mac.
        bobs = await _act(c, owner="bob")
        assert bobs["ok"] is False and bobs["no_mac"]
        assert len(mac.acts) == 2
    assert mh._ACTS == {}


async def test_a_stopped_agent_and_a_slow_or_vanished_mac(deck):
    c = deck["client"]

    async def never(act):
        return None   # the Mac never answers

    async with FakeMac(deck["ws"], await deck["pat"](), stopped=["ledger"], answer=never) as mac:
        stopped = await _act(c, slug="ledger")
        assert stopped["stopped"] and stopped["code"] == "stopped" and "Let it again" in stopped["error"]
        slow = await _act(c, "look", wait=1)
        assert slow["ok"] is False and slow["timeout"] and "1 s" in slow["error"]
        await _until(lambda: any(m.get("type") == "cancel" for m in mac.other))
        # The person stops Scout at the Mac too, then lets it again.
        await mac.send({"type": "stopped", "agents": ["scout", "ledger"]})
        await asyncio.sleep(0.1)
        assert (await _act(c))["stopped"]
        await mac.send({"type": "stopped", "agents": []})
        await asyncio.sleep(0.1)
        pending = asyncio.create_task(_act(c, wait=10))
        await _until(lambda: len(mac.acts) >= 2)
    gone = await pending
    assert gone["ok"] is False and "disconnected" in gone["error"]
    assert mh._CONNS == {} and mh._ACTS == {}


async def test_a_revoked_mac_is_cut_off(deck):
    c = deck["client"]
    raw = await deck["pat"]()
    listed = (await c.get("/fd/browsers", headers=deck["jwt"])).json()["browsers"]
    assert listed[0]["kind"] == "desktop" and listed[0]["agents_can_use"] is False
    async with FakeMac(deck["ws"], raw) as mac:
        listed = (await c.get("/fd/browsers", headers=deck["jwt"])).json()["browsers"]
        assert listed[0]["agents_can_use"] is True
        await c.delete(f"/fd/browsers/{listed[0]['id']}", headers=deck["jwt"])
        await asyncio.sleep(0.1)
        assert (await _act(c))["no_mac"]
        assert mac.ws.close_code == 4401 or mac.ws.state.name in ("CLOSING", "CLOSED")
    assert (await c.get("/fd/browsers", headers=deck["jwt"])).json()["browsers"] == []


async def test_the_same_mac_reconnecting_replaces_its_old_socket(deck):
    raw = await deck["pat"]()
    async with FakeMac(deck["ws"], raw) as first:
        async with FakeMac(deck["ws"], raw) as second:
            assert len(mh.connections("alice")) == 1
            got = await _act(deck["client"])
            assert got["ok"] and second.acts and not first.acts


async def test_what_cant_be_asked_of_a_mac_never_reaches_it(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        for action, args in (("run", {"command": "ls"}), ("allow", {"app": "Mail"}), ("let_again", {}),
                             ("batch", {"steps": []}), ("batch", {"steps": [{"action": "look"}] * 11}),
                             ("batch", {"steps": [{"action": "batch", "steps": []}]}),
                             ("batch", {"steps": [{"action": "switch_on"}]})):
            got = await _act(c, action, args)
            assert got["ok"] is False and got["refused"] and got["code"] == "bad_request", (action, got)
        assert mac.acts == []
        assert (await _act(c, "batch", {"app": "Notes", "steps": [{"action": "look"}, {"action": "press", "find": "Done"}]}))["ok"]
        assert len(mac.acts) == 1


# ── only the person's own agents, in their own turns ──────────────────


def test_no_route_of_the_mac_takes_a_members_or_visitors_turn():
    paths = {"/fd/mac-hands/agent/act", "/fd/mac-hands/agent/status", "/fd/mac-hands/agent/turn-over"}
    assert not paths & speaker_grants.GRANT_AWARE_PATHS
    assert not paths & speaker_grants.GUEST_GRANT_PATHS
    assert not any(p.startswith("/fd/mac-hands") or p.startswith("/fd/clip/desk")
                   for p in speaker_grants.GRANT_AWARE_PATHS | speaker_grants.GUEST_GRANT_PATHS)


async def test_a_members_or_visitors_turn_never_reaches_the_mac(deck, monkeypatch):
    c = deck["client"]
    ref = "process:scout:0123456789abcdef"
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        body = {"action": "look", "args": {"app": "Notes"}}
        # Marked as a member's request: refused before it gets to the route …
        marked = await c.post("/fd/mac-hands/agent/act?fd_member=1", headers=_agent(), json=body)
        assert marked.status_code == 403
        # … and by the route itself, should the guard in front ever be missing.
        token = speaker_grants.mint(agent_ref=ref, owner="alice", speaker="bob", lane="l", turn="t1", conn_id="c1")
        with_grant = await c.post("/fd/mac-hands/agent/act", headers={**_agent(), speaker_grants.GRANT_HEADER: token},
                                  json=body)
        assert with_grant.status_code == 403
        assert (await c.get("/fd/mac-hands/agent/status?fd_member=1", headers=_agent())).status_code == 403
        assert (await c.post("/fd/mac-hands/agent/turn-over?fd_member=1", headers=_agent())).status_code == 403
        # While Scout answers Bob, Scout doesn't reach Alice's Mac at all — marked or not.
        unmarked = await _act(c)
        assert unmarked["ok"] is False and unmarked["code"] == "others_turn" and "someone else" in unmarked["error"]
        assert (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()["others_turn"] is True
        assert mac.acts == []
        # Alice's other agent is answering nobody else: it works.
        assert (await _act(c, slug="ledger"))["ok"]
        # Bob's turn over: Scout is Alice's alone again.
        assert speaker_grants.end_turn(ref, "bob", "l", "t1")
        assert (await _act(c))["ok"]
        # A public page's visitor's turn is the same.
        speaker_grants.mint(agent_ref=ref, owner="alice", speaker="guest-1", lane="l", turn="t2", conn_id="c2", public=True)
        assert (await _act(c))["code"] == "others_turn"
        assert len(mac.acts) == 2


async def test_a_browser_cant_call_the_agents_routes(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        r = await c.post("/fd/mac-hands/agent/act", headers={**_agent(), "Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
                         json={"action": "look", "args": {}})
        assert r.status_code == 403
        r = await c.post("/fd/mac-hands/agent/act", json={"action": "look", "args": {}})
        assert r.status_code == 403   # no agent at all
        assert mac.acts == []


# ── what was read is content ──────────────────────────────────────────


async def test_keys_and_tokens_in_what_was_read_are_masked(deck):
    c = deck["client"]
    key = "sk-ant-" + "a1B2c3D4e5F6g7H8i9J0" * 2
    answer = {"ok": True, "content": f"Notes — window “Keys”\n  text “{key}”",
              "data": {"text": f"api key {key}", "rows": [{"value": key}], "n": 3}}
    async with FakeMac(deck["ws"], await deck["pat"](), answer=lambda a: answer):
        got = await _act(c, "look")
        assert got["ok"] and key not in json.dumps(got)
        assert "masked" in got["content"] and got["masked"] == 3 and got["data"]["n"] == 3
        plain = {"ok": True, "content": "Notes — window “Shopping”\n  text “milk”"}
    async with FakeMac(deck["ws"], await deck["pat"](), answer=lambda a: plain):
        got = await _act(c, "look")
        assert got["content"] == plain["content"] and "masked" not in got


# ── the person's pages ────────────────────────────────────────────────


async def test_the_persons_pages_read_what_the_mac_does_in_plain_words(deck):
    c = deck["client"]
    seen = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()
    assert seen == {"state": "not_set_up", "macs": [], "now": [], "recent": []}
    raw = await deck["pat"]()
    assert (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()["state"] == "offline"
    gate = asyncio.Event()

    async def answer(act):
        if act["action"] == "type":
            await gate.wait()
            return {"ok": True, "content": "Typed “my secret plan” into text field “Subject”.",
                    "says": "Typed 14 characters into text field “Subject”."}
        if act["action"] == "press":
            return {"ok": False, "code": "refused", "error": "The person said no: Scout may not press button “Send” in Mail.",
                    "says": "The person said no."}
        return {"ok": True, "content": "Mail — window “Inbox”"}

    async with FakeMac(deck["ws"], raw, answer=answer) as mac:
        typing = asyncio.create_task(_act(c, "type", {"app": "Mail", "find": "Subject", "text": "my secret plan"}))
        await _until(lambda: mac.acts)
        await mac.send({"type": "state", "working": {"agent": "scout", "app": "Mail", "paused": True}})
        await asyncio.sleep(0.1)
        seen = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()
        assert seen["state"] == "connected" and seen["macs"][0]["name"] == "Studio Mac"
        assert seen["macs"][0]["working"] == {"agent": "scout", "app": "Mail", "paused": True}
        assert seen["macs"][0]["locked"] is False
        now = seen["now"][0]
        assert now["agent"] == "Scout" and now["doing"] == "Typing in Mail" and now["app"] == "Mail" and now["paused"]
        gate.set()
        assert (await typing)["ok"]
        await _act(c, "press", {"app": "Mail", "find": "Send"})
        await _act(c, "look", {"app": "Mail"})
        seen = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()
        assert seen["now"] == []
        looked, pressed, typed = seen["recent"]
        assert typed["says"] == "Typed 14 characters into text field “Subject”." and typed["ok"] and typed["app"] == "Mail"
        assert pressed["ok"] is False and pressed["code"] == "refused" and pressed["error"] == "The person said no."
        assert looked["says"] == "Looked at Mail" and looked["agent"] == "Scout" and looked["mac"] == "Studio Mac"
        # What was typed is nowhere in what the pages get; nor is what the window showed.
        text = json.dumps(seen, ensure_ascii=False)
        assert "my secret plan" not in text and "Inbox" not in text
        # Another person sees none of it.
        bobs = (await c.get("/fd/mac-hands/activity", headers=deck["bob_jwt"])).json()
        assert bobs == {"state": "not_set_up", "macs": [], "now": [], "recent": []}
        assert (await c.get("/fd/mac-hands/activity")).status_code in (401, 403)


async def test_the_person_stops_an_agent_on_the_mac_from_flight_deck(deck):
    c = deck["client"]

    async def never(act):
        return None

    async with FakeMac(deck["ws"], await deck["pat"](), answer=never) as mac:
        pending = asyncio.create_task(_act(c, "press", {"app": "Mail", "find": "Archive"}, wait=20))
        await _until(lambda: mac.acts)
        # Another person can't stop anything on Alice's Mac.
        assert (await c.post("/fd/mac-hands/stop", headers=deck["bob_jwt"], json={"agent": "scout"})).json() == {"ok": True, "macs": 0}
        assert not pending.done() and mac.other == []
        got = (await c.post("/fd/mac-hands/stop", headers=deck["jwt"], json={"agent": "scout"})).json()
        assert got == {"ok": True, "macs": 1}
        stopped = await pending
        assert stopped["stopped"] and stopped["code"] == "stopped"
        await _until(lambda: {"type": "stop", "agent": "scout"} in mac.other)
        # Held on the deck's side too, until the Mac says who is stopped there.
        assert (await _act(c))["stopped"] and len(mac.acts) == 1
        assert (await _act(c, slug="ledger", wait=1))["timeout"]
        # Only the Mac lets it again: nothing an agent or a page sends here does.
        assert (await _act(c, "let_again", {}))["code"] == "bad_request"
        await mac.send({"type": "stopped", "agents": []})
        await asyncio.sleep(0.1)
        assert (await _act(c, wait=1))["timeout"]
    assert mh._ACTS == {}


async def test_the_run_being_over_reaches_the_mac(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"]()) as mac:
        got = (await c.post("/fd/mac-hands/agent/turn-over", headers=_agent())).json()
        assert got == {"ok": True, "macs": 1}
        await _until(lambda: {"type": "turn_over", "agent": {"slug": "scout"}} in mac.other)
        assert (await c.post("/fd/mac-hands/agent/turn-over", headers=_agent("bob"))).json() == {"ok": True, "macs": 0}


async def test_a_locked_mac_says_so_and_its_own_refusal_comes_back(deck):
    c = deck["client"]
    locked = {"ok": False, "code": "locked", "error": "This Mac's screen is locked.", "says": "Refused: the screen is locked."}
    async with FakeMac(deck["ws"], await deck["pat"](), hello={"locked": True}, answer=lambda a: locked) as mac:
        status = (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()
        assert status["connected"] and status["macs"][0]["locked"] is True
        got = await _act(c, "press", {"app": "Mail", "find": "Archive"})
        assert got["ok"] is False and got["code"] == "locked" and "locked" in got["error"]
        seen = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()
        assert seen["macs"][0]["locked"] is True and seen["recent"][0]["code"] == "locked"
        await mac.send({"type": "state", "working": None, "locked": False})
        await asyncio.sleep(0.1)
        assert (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()["macs"][0]["locked"] is False


def test_the_words_never_carry_what_is_typed_or_asked_for():
    secret = "hunter2 and the quarterly numbers"
    for action in sorted(mh.ACTIONS):
        doing, did = mh.act_words(action, {"app": "Mail", "text": secret, "find": secret, "keys": [secret],
                                           "path": secret, "url": secret, "value": secret,
                                           "steps": [{"action": "type", "text": secret}]})
        assert secret not in doing + did and doing and did, action
    assert mh.act_words("look", {"app": "x" * 200})[0] == "Looking at " + "x" * 39 + "…"
    assert mh.act_words("look", {"app": {"not": "a name"}})[0] == "Looking at a window"
    assert mh.act_words("see", {"app": "Board", "text": secret}) == ("Reading Board from a picture", "Read Board from a picture")
    # A press that failed on a picture is said by its kind, never in the Mac's sentence (that can quote the window).
    for code in ("look_again", "covered", "needs_pointer", "not_ready", "no_permission"):
        assert mh._error_said({"ok": False, "code": code, "error": secret}) != "It didn't work." and \
            secret not in mh._error_said({"ok": False, "code": code, "error": secret})


# ── found in review ───────────────────────────────────────────────────


async def test_a_failure_says_nothing_of_the_window_to_the_persons_pages_and_no_key_to_the_agent(deck):
    c = deck["client"]
    key = "sk-ant-api03-" + "A1b2C3d4" * 6
    typed = "h u n t e r 2"
    answers = {
        "press": {"ok": False, "code": "ambiguous", "content": f"“Key” fits 2 things: text field “Key” = “{key}”.",
                  "error": f"“Key” fits 2 things: text field “Key” = “{key}”."},
        "batch": {"ok": False, "code": "then_failed", "error": f"Stopped at step 1 of 1: Sent {typed} to Notes. But what should follow didn't."},
    }
    async with FakeMac(deck["ws"], await deck["pat"](), answer=lambda a: answers[a["action"]]):
        got = await _act(c, "press", {"app": "Notes", "find": "Key"})
        assert got["ok"] is False and key not in json.dumps(got) and got["masked"] >= 1      # the reason is masked too
        got = await _act(c, "batch", {"app": "Notes", "steps": [{"action": "keys", "keys": typed}]})
        assert typed in got["error"]                                # the agent reads why (its own keys)
        seen = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()
        words = json.dumps(seen, ensure_ascii=False)
        assert typed not in words and key not in words and "fits 2 things" not in words
        assert [r["error"] for r in seen["recent"]] == ["What should have followed didn't.", "More than one thing fitted."]
        assert (await _act(c, wait=1, action="look")) is not None


async def test_an_agents_run_stays_on_one_mac(deck):
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](name="Desktop · Studio Mac")) as first, \
            FakeMac(deck["ws"], await deck["pat"](name="Desktop · Laptop")) as second:
        await _act(c, "look", {"app": "Notes"})
        on_first = bool(first.acts)
        mine, other = (first, second) if on_first else (second, first)
        for _ in range(3):
            # The other Mac speaks last each time: the run doesn't move to it.
            await other.send({"type": "ping"})
            await asyncio.sleep(0.05)
            await _act(c, "press", {"ref": "e12"})
        assert len(mine.acts) == 4 and other.acts == []
        # Another agent of the same person isn't tied to that choice, and each keeps its own.
        await _act(c, "look", {}, slug="ledger")
        await _act(c, "look", {}, slug="ledger")
        assert len(mine.acts) + len(other.acts) == 6 and len(other.acts) in (0, 2)
        # The run is over: the next one chooses afresh (a Mac with an unlocked screen first).
        await c.post("/fd/mac-hands/agent/turn-over", headers=_agent())
        assert ("alice", "scout") not in mh._PINNED
        await mine.send({"type": "state", "working": None, "locked": True})
        await asyncio.sleep(0.1)
        await _act(c, "look", {"app": "Notes"})
        assert len(other.acts) >= 1 and other.acts[-1]["agent"]["slug"] == "scout"
    # Its Mac gone mid-run: the request goes to one that is there.
    async with FakeMac(deck["ws"], await deck["pat"](name="Desktop · Third")) as third:
        assert (await _act(c, "look", {}))["ok"] and len(third.acts) == 1
