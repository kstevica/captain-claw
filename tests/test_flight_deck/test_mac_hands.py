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
    monkeypatch.setattr(mh, "_HEARD", {})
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
        assert {k: v for k, v in mac.welcome.items() if k != "app"} == {
            "type": "welcome", "protocol": 1, "away": True, "live": True, "user": "Alice"}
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


async def test_a_pc_says_its_machine_and_os_in_its_hello(deck, monkeypatch):
    c = deck["client"]
    # A deck that hands out no Captain for Windows: the PC hears that, and nothing of the Mac's app.
    monkeypatch.setattr(bc, "win_app_zip", lambda: None)
    monkeypatch.delenv("FD_WIN_APP_URL", raising=False)
    raw = await deck["pat"](name="Desktop · Captain for Windows on Desk PC")
    async with FakeMac(deck["ws"], raw, hello={"machine": "Desk PC", "os": "windows", "version": "0.1.0"}) as pc:
        assert pc.welcome["type"] == "welcome"
        assert pc.welcome["app"] == {"version": "", "yours": "0.1.0", "state": "", "signed": "", "download": False, "own": False}
        status = (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()
        assert status["macs"][0]["mac"] == "Desk PC" and status["macs"][0]["os"] == "windows"
        assert (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()["macs"][0]["os"] == "windows"
    # A Mac app's hello, as it has always been: its name under "mac", no OS.
    raw = await deck["pat"]()
    async with FakeMac(deck["ws"], raw):
        status = (await c.get("/fd/mac-hands/agent/status", headers=_agent())).json()
        assert status["macs"][0]["mac"] == "Studio Mac" and status["macs"][0]["os"] == "mac"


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


async def test_a_file_rides_beside_the_arguments_and_beside_the_answer(deck):
    c = deck["client"]
    data = base64.b64encode(b"the report").decode()

    def answer(act):
        if act["action"] == "get_file":
            return {"ok": True, "content": "A copy of “plan.txt”.", "file": base64.b64encode(b"the plan").decode(),
                    "file_name": "plan.txt\nsecond line", "data": {"way": "file"}}
        return {"ok": True, "content": "Saved.", "says": "Saved “report.pdf” (10 bytes) from it in ~/Downloads/Captain."}

    async with FakeMac(deck["ws"], await deck["pat"](), answer=answer, hello={"files": True}) as mac:
        # To the Mac: only put_file carries one, and only beside the arguments.
        r = await c.post("/fd/mac-hands/agent/act", headers=_agent(),
                         json={"action": "put_file", "args": {"_file": "from the agent", "name": "x"}, "wait": 5,
                               "file": {"name": "report.pdf", "data": data}})
        assert r.status_code == 200 and r.json()["ok"] is True, r.text
        assert mac.acts[-1]["file"] == {"name": "report.pdf", "data": data}
        r = await c.post("/fd/mac-hands/agent/act", headers=_agent(),
                         json={"action": "look", "args": {"app": "Notes"}, "wait": 5, "file": {"name": "x", "data": data}})
        assert r.json()["ok"] is True and "file" not in mac.acts[-1]
        # From the Mac: the bytes as they are, the name on one line.
        got = await _act(c, "get_file", {"path": "plan.txt"})
        assert got["ok"] is True and base64.b64decode(got["file"]) == b"the plan" and got["file_name"] == "plan.txt second line"
        assert "file" not in (got.get("data") or {})
        # Never without its file, never as a batch's step, never over the size.
        asked = len(mac.acts)
        got = await _act(c, "put_file", {})
        assert got["ok"] is False and got["code"] == "bad_request" and "needs the file" in got["error"]
        got = await _act(c, "batch", {"steps": [{"action": "get_file", "path": "plan.txt"}]})
        assert got["ok"] is False and "get_file" not in got["error"].split("one of:")[1]
        r = await c.post("/fd/mac-hands/agent/act", headers=_agent(),
                         json={"action": "put_file", "args": {}, "wait": 5,
                               "file": {"name": "big.bin", "data": "A" * (mh.MAX_FILE_CHARS + 4)}})
        assert r.status_code == 422 and len(mac.acts) == asked
        # What the person's pages show names no file.
        assert mh.act_words("get_file", {"path": "~/Documents/salaries.xlsx"}) == (
            "Taking a copy of a file from the Mac", "Took a copy of a file from the Mac")
        assert mh.act_words("put_file", {}) == ("Saving a file on the Mac", "Saved a file on the Mac")
    async with FakeMac(deck["ws"], await deck["pat"]()) as old:              # an app that says nothing about files
        got = await _act(c, "get_file", {"path": "plan.txt"})
        assert got["ok"] is False and got["code"] == "old_mac" and old.acts == []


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


async def _on(c, on, action="look", args=None, slug="scout"):
    r = await c.post("/fd/mac-hands/agent/act", headers=_agent("alice", slug),
                     json={"action": action, "args": {"app": "Notes"} if args is None else args, "wait": 5, "on": on})
    assert r.status_code == 200, r.text
    return r.json()


async def test_an_agent_names_the_computer_and_its_run_stays_there(deck):
    """D3: with a Mac and a PC connected, the agent names one; apps says which there are."""
    c = deck["client"]
    pc_hello = {"machine": "Desk PC", "os": "windows", "version": "0.1.0"}
    async with FakeMac(deck["ws"], await deck["pat"](name="Desktop · Studio Mac")) as mac, \
            FakeMac(deck["ws"], await deck["pat"](name="Desktop · Desk PC"), hello=pc_hello) as pc:
        apps = await _act(c, "apps", {})
        listed = {m["name"]: m for m in apps["machines"]}
        assert set(listed) == {"Studio Mac", "Desk PC"} and listed["Desk PC"]["os"] == "windows"
        assert sum(1 for m in apps["machines"] if m.get("this")) == 1
        # A part of its name will do; the answer says it came from a PC, and the run stays there.
        got = await _on(c, "desk")
        assert got["ok"] and got["mac"] == "Desk PC" and got["os"] == "windows" and len(pc.acts) == 1
        before = len(mac.acts)
        for _ in range(2):
            assert (await _act(c, "press", {"ref": "e1"}))["mac"] == "Desk PC"
        assert len(mac.acts) == before and len(pc.acts) == 3
        # A Mac's answer says nothing of its OS, as it never did.
        got = await _on(c, "Studio Mac")
        assert got["mac"] == "Studio Mac" and "os" not in got
        assert (await _act(c, "press", {"ref": "e1"}))["mac"] == "Studio Mac"
        # A name that fits none, or both: refused, with the names there are.
        for wrong in ("Kitchen", "s"):
            refused = await _on(c, wrong)
            assert refused["code"] == "no_such_machine" and "“Desk PC” (Windows PC)" in refused["error"]
            assert "“Studio Mac” (Mac)" in refused["error"]
    # One computer alone: apps says nothing of machines.
    async with FakeMac(deck["ws"], await deck["pat"](name="Desktop · Studio Mac")):
        assert "machines" not in await _act(c, "apps", {}, slug="ledger")


async def test_with_no_name_the_computer_the_person_asked_from_is_worked(deck):
    """D3: the one heard from last — the computer the person last asked an agent from — unless the run is on another."""
    c = deck["client"]
    pc_hello = {"machine": "Desk PC", "os": "windows"}
    async with FakeMac(deck["ws"], await deck["pat"](name="Desktop · Studio Mac")) as mac, \
            FakeMac(deck["ws"], await deck["pat"](name="Desktop · Desk PC"), hello=pc_hello) as pc:
        ids = {conn.mac: conn.token_id for conn in mh.connections("alice")}
        mh.heard_from("alice", ids["Desk PC"])
        assert (await _act(c, "look", {}))["mac"] == "Desk PC"
        # The person asks from the Mac now: the run stays on the PC till it is over.
        mh.heard_from("alice", ids["Studio Mac"])
        assert (await _act(c, "look", {}))["mac"] == "Desk PC"
        await c.post("/fd/mac-hands/agent/turn-over", headers=_agent())
        assert (await _act(c, "look", {}))["mac"] == "Studio Mac"
        # A locked screen is passed over, whoever was heard from.
        await c.post("/fd/mac-hands/agent/turn-over", headers=_agent())
        await mac.send({"type": "state", "working": None, "locked": True})
        await _until(lambda: any(cn.locked for cn in mh.connections("alice")))
        assert (await _act(c, "look", {}))["mac"] == "Desk PC"
        assert len(pc.acts) == 3 and len(mac.acts) == 1


async def test_a_pc_is_spoken_of_as_a_pc(deck):
    """D2: what is refused about a PC is said of a PC and Captain for Windows, never of a Mac."""
    c = deck["client"]
    raw = await deck["pat"](name="Desktop · Desk PC")
    async with FakeMac(deck["ws"], raw, hello={"machine": "Desk PC", "os": "windows"}) as pc:
        no_files = await _act(c, "get_file", {"path": "plan.pdf"})
        assert no_files["code"] == "old_mac" and no_files["error"] == mh.PC_FILES
        away = await c.post("/fd/mac-hands/agent/act", headers=_agent(),
                            json={"action": "look", "args": {}, "wait": 5, "origin": "telegram"})
        assert away.json()["code"] == "away_off" and away.json()["error"] == mh.AWAY_PC.format("Telegram")
        assert away.json()["os"] == "windows"
        await c.post("/fd/mac-hands/stop", headers=deck["jwt"], json={"agent": "scout"})
        stopped = await _act(c, "look", {})
        assert stopped["code"] == "stopped" and stopped["error"] == mh.STOPPED_PC
        assert pc.acts == []
    # Gone: the person is told of the PC they set up.
    gone = await _act(c, "look", {})
    assert gone["code"] == "no_mac" and gone["error"] == mh.NO_PC
    for words in (mh.PC_FILES, mh.AWAY_PC, mh.AWAY_OFF_PC, mh.STOPPED_PC, mh.NO_PC, mh.OTHERS_TURN_PC):
        assert "Mac" not in words
    # A Mac set up beside it: neither is named alone.
    await deck["pat"](name="Desktop · Studio Mac")
    assert (await _act(c, "look", {}))["error"] == mh.NO_MACHINE


async def test_a_pc_that_says_it_passes_files_is_sent_them(deck):
    """W3: Captain for Windows says files in its hello; then get_file and put_file go to it, and the person's
    pages speak of the PC."""
    c = deck["client"]
    data = base64.b64encode(b"the report").decode()

    def answer(act):
        if act["action"] == "get_file":
            return {"ok": True, "content": "A copy of “plan.txt”.", "file": base64.b64encode(b"the plan").decode(),
                    "file_name": "plan.txt", "data": {"way": "file"}}
        return {"ok": True, "content": "Saved."}

    hello = {"machine": "Desk PC", "os": "windows", "files": True}
    async with FakeMac(deck["ws"], await deck["pat"](name="Desktop · Desk PC"), answer=answer, hello=hello) as pc:
        got = await _act(c, "get_file", {"path": "plan.txt"})
        assert got["ok"] is True and got["os"] == "windows" and base64.b64decode(got["file"]) == b"the plan"
        r = await c.post("/fd/mac-hands/agent/act", headers=_agent(),
                         json={"action": "put_file", "args": {}, "wait": 5, "file": {"name": "report.pdf", "data": data}})
        assert r.json()["ok"] is True and pc.acts[-1]["file"] == {"name": "report.pdf", "data": data}
        did = [row["did"] for row in mh.activity("alice")["recent"]]
        assert did[:2] == ["Saved a file on the PC", "Took a copy of a file from the PC"], did
    assert mh.act_words("get_file", {"path": r"C:\Users\someone\Documents\pay.xlsx"}, pc=True) == (
        "Taking a copy of a file from the PC", "Took a copy of a file from the PC")
    assert mh.act_words("put_file", {}, pc=True) == ("Saving a file on the PC", "Saved a file on the PC")


# ── a web page goes to Captain for Chrome ─────────────────────────────

PAGE = "https://shop.example.com/orders?open=1"


class FakeChrome:
    """Captain for Chrome's side of its socket: says hello, answers acts as told."""

    def __init__(self, url: str, token: str, *, answer, stopped=(), version="0.14.0", browser="Chrome on macOS"):
        self.url, self.token, self.answer, self.stopped, self.version = url, token, answer, list(stopped), version
        self.browser = browser
        self.acts: list[dict] = []
        self.ws = None
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.ws = await websockets.connect(self.url)
        await self.ws.send(json.dumps({"type": "hello", "token": self.token, "browser": self.browser,
                                       "version": self.version, "stopped": self.stopped, "hands": True}))
        assert json.loads(await self.ws.recv())["type"] == "welcome"
        self.task = asyncio.create_task(self._serve())
        return self

    async def _serve(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") == "act":
                    self.acts.append(msg)
                    answer = self.answer(msg)
                    if answer is not None:          # None: it never answers
                        await self.ws.send(json.dumps({"type": "result", "id": msg["id"], **answer}))
        except websockets.ConnectionClosed:
            pass

    async def __aexit__(self, *exc):
        await self.ws.close()
        if self.task:
            await asyncio.wait([self.task], timeout=2)
        await asyncio.sleep(0.05)


def _web_mac(page=PAGE, bundle="com.google.Chrome"):
    """A Mac whose Chrome window shows *page*: handed over when the deck says so, unless the deck says keep."""
    def answer(act):
        web = act.get("web") or {}
        if web.get("hand") and page not in (web.get("keep") or []):
            if act["action"] == "batch":
                return {"ok": False, "code": "use_browser", "error": "Stopped at step 1 of 2: a web page.",
                        "data": {"url": page, "bundle": bundle, "in_app": "Google Chrome",
                                 "steps": [{"ok": False, "code": "use_browser"}], "done": 0}}
            return {"ok": False, "code": "use_browser", "error": "That Google Chrome window shows a web page.",
                    "data": {"url": page, "bundle": bundle, "in_app": "Google Chrome"}}
        return {"ok": True, "content": f"did {act['action']} on the Mac", "says": f"Did {act['action']}."}
    return answer


def _chrome_with(*open_pages, tab=412):
    def answer(act):
        if act["action"] == "take_page":
            if act["args"]["url"] not in open_pages:
                return {"ok": True, "content": "No tab of this browser shows that address.", "data": {"here": False}}
            return {"ok": True, "content": f"Opened in tab {tab}: Orders — {act['args']['url']}",
                    "data": {"here": True, "tab": tab, "opened": True}}
        if act["action"] == "read_page":
            return {"ok": True, "content": 'button "Ship" [ref_3]\nkey sk-ant-api03-' + "a" * 40}
        return {"ok": False, "error": f"“{act['action']}” isn't something this browser does."}
    return answer


async def _web_act(c, action="look", args=None, *, browser_tool=True, slug="scout"):
    r = await c.post("/fd/mac-hands/agent/act", headers=_agent("alice", slug),
                     json={"action": action, "args": {"app": "Google Chrome"} if args is None else args, "wait": 30,
                           "browser_tool": browser_tool})
    assert r.status_code == 200, r.text
    return r.json()


async def test_a_web_page_in_a_browser_window_goes_to_captain_for_chrome(deck, monkeypatch):
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac:
        # No Captain for Chrome connected, or an agent without the browser tool: the Mac hears no word
        # about web pages and works the window as it always did.
        got = await _web_act(c)
        assert got["ok"] and "web" not in mac.acts[-1] and got["content"] == "did look on the Mac"
        async with FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE)) as chrome:
            got = await _web_act(c, browser_tool=False)
            assert got["ok"] and "web" not in mac.acts[-1] and chrome.acts == []
            # Both there: the Mac is told to hand a web page over, and does.
            got = await _web_act(c)
            assert mac.acts[-1]["web"] == {"hand": True, "keep": []} and mac.acts[-1]["args"] == {"app": "Google Chrome"}
            assert got["ok"] and got["handed"] and got["code"] == "use_browser" and got["url"] == PAGE and got["tab"] == 412
            assert got["mac"] == "Studio Mac" and got["browser"] == "Chrome on macOS"
            assert got["content"].startswith(f"That Google Chrome window shows a web page: {PAGE}\n")
            assert "a tab of your own (tab 412, through Captain for Chrome, in the person's Chrome on macOS)" in got["content"]
            assert "not in yours" in got["content"] and 'target="chrome"' in got["content"]
            # A look comes with the page as the browser tool reads it — keys in it masked like anything read.
            assert 'button "Ship" [ref_3]' in got["page"] and "sk-ant-api03" not in got["page"] and got["masked"] == 1
            assert [(a["action"], a["args"]) for a in chrome.acts] == [("take_page", {"url": PAGE, "within": chrome.acts[0]["args"]["within"]}), ("read_page", {"tab_id": 412})]
            assert 5 <= chrome.acts[0]["args"]["within"] <= 30
            assert chrome.acts[0]["agent"] == {"slug": "scout", "name": "Scout"}
            n = len(mac.acts)
            # Anything else there isn't done on the Mac, and the answer says where to do it.
            got = await _web_act(c, "press", {"app": "Google Chrome", "find": "Ship"})
            assert got["ok"] is False and got["handed"] and got["code"] == "use_browser" and "page" not in got
            assert "Nothing was done on the Mac" in got["error"] and "read_page first" in got["error"]
            got = await _web_act(c, "find", {"app": "Google Chrome", "text": "Ship"})
            assert got["ok"] is False and "Nothing was read on the Mac" in got["error"]
            assert len(mac.acts) == n + 2 and [a["action"] for a in chrome.acts[2:]] == ["take_page", "take_page"]
            # The Mac did nothing for these: its Activity says nothing of them; Chrome's says what it did.
            did = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()["recent"]
            assert len(did) == 2 and all(row["ok"] for row in did)
            in_chrome = bh.activity("alice")["recent"]
            assert [row["did"] for row in in_chrome if row["did"].startswith("Took")] == ["Took a page over from the Mac"] * 3
            assert in_chrome[0]["site"] == "shop.example.com"
    assert mh._ACTS == {} and bh._ACTS == {}


async def test_a_page_in_no_browser_of_the_extensions_is_worked_on_the_mac(deck, monkeypatch):
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with()) as chrome:
        # Safari's window, say, or another Chrome profile: Captain for Chrome doesn't show that address.
        got = await _web_act(c, "press", {"app": "Safari", "find": "Ship"})
        assert got == {"ok": True, "content": "did press on the Mac", "mac": "Studio Mac"}
        assert [a.get("web") for a in mac.acts] == [{"hand": True, "keep": []}, {"hand": True, "keep": [PAGE]}]
        assert mac.acts[0]["args"] == mac.acts[1]["args"] and [a["action"] for a in chrome.acts] == ["take_page"]
        # For a while the Mac is told at once, and the extension isn't asked again.
        got = await _web_act(c)
        assert got["ok"] and mac.acts[-1]["web"]["keep"] == [PAGE] and len(mac.acts) == 3 and len(chrome.acts) == 1
        # Another agent's kept pages are its own.
        await _web_act(c, slug="ledger")
        assert mac.acts[3]["web"]["keep"] == [] and mac.acts[4]["web"]["keep"] == [PAGE]
        # Only the act that was done is in the Mac's Activity, once.
        did = (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()["recent"]
        assert len(did) == 3 and not [row for row in bh.activity("alice")["recent"]]
        # … and after that while, the extension is asked again.
        mh._WEB_KEPT[("alice", "scout")][PAGE] -= mh.WEB_KEEP_S + 1
        await _web_act(c)
        assert mac.acts[-2]["web"]["keep"] == [] and len(chrome.acts) == 3
    # A Captain for Chrome from before it could be asked isn't asked: the Mac hears no word about web pages.
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    for version in ("0.13.0", "", "new"):
        async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
                FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE),
                           version=version) as chrome:
            got = await _web_act(c)
            assert got["ok"] and got["content"] == "did look on the Mac", version
            assert len(mac.acts) == 1 and "web" not in mac.acts[0] and chrome.acts == []
    # One that answers anything but a plain yes is the same as one that doesn't show the page.
    for odd in ({"ok": False, "error": "This browser isn't lent to agents."}, {"ok": True, "content": "?"},
                {"ok": True, "data": {"here": "yes", "tab": 1}}):
        monkeypatch.setattr(mh, "_WEB_KEPT", {})
        async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
                FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=lambda act, odd=odd: dict(odd)):
            got = await _web_act(c)
            assert got["ok"] and got["content"] == "did look on the Mac" and len(mac.acts) == 2, odd


async def test_a_stop_in_the_browser_holds_for_a_page_reached_from_the_mac(deck, monkeypatch):
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE),
                       stopped=["scout"]) as chrome:
        got = await _web_act(c, "press", {"app": "Google Chrome", "find": "Ship"})
        # Not the Mac's own "stopped" (which closes the whole Mac to the agent): only web pages are closed to it.
        assert got["ok"] is False and got["code"] == "stopped_in_browser" and "stopped" not in got
        assert "stopped you using their browser" in got["error"] and "web page" in got["error"]
        assert "still yours to work on the Mac" in got["error"]
        assert len(mac.acts) == 1 and chrome.acts == []          # not asked of the Mac again, nor of the browser
        # Another agent isn't stopped there.
        got = await _web_act(c, slug="ledger")
        assert got["ok"] and got["handed"]


async def test_an_agents_own_headless_browser_takes_no_page_from_the_mac(deck, monkeypatch):
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE)) as chrome:
        bh.connections("alice")[0].agent_slug = "scout"       # the only browser there is the agent's own
        got = await _web_act(c)
        assert got["ok"] and "web" not in mac.acts[-1] and chrome.acts == []


async def test_a_batch_meets_a_web_page(deck, monkeypatch):
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    steps = {"steps": [{"action": "press", "app": "Notes", "find": "Done"}, {"action": "press", "app": "Safari", "find": "Ship"}]}

    def midway(act):
        web = act.get("web") or {}
        if act["action"] == "batch" and web.get("hand") and PAGE not in (web.get("keep") or []):
            return {"ok": False, "code": "use_browser", "error": "Stopped at step 2 of 2: a web page.",
                    "content": "Stopped at step 2 of 2.\nChanged:\n[e3] text “Saved”",
                    "data": {"url": PAGE, "bundle": "com.google.Chrome", "in_app": "Google Chrome", "done": 1,
                             "steps": [{"ok": True, "say": "Pressed button “Done”."}, {"ok": False, "code": "use_browser", "url": PAGE}]}}
        return {"ok": True, "content": "All steps done."}

    # Its first step ran, the second is a page the Mac is to work itself: never sent whole again.
    async with FakeMac(deck["ws"], await deck["pat"](), answer=midway) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with()):
        got = await _web_act(c, "batch", steps)
        assert got["ok"] is False and got["code"] == "look_again" and len(mac.acts) == 1
        assert "steps 1 to 1 were done" in got["error"] and "without the ones already done" in got["error"]
        assert got["data"]["done"] == 1 and "Changed:" in got["content"]
    # … or a page Captain for Chrome has: handed over, saying how far the batch got.
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    async with FakeMac(deck["ws"], await deck["pat"](), answer=midway) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE)) as chrome:
        got = await _web_act(c, "batch", steps)
        assert got["ok"] is False and got["handed"] and "stopped at step 2: steps 1 to 1 were done" in got["error"]
        assert got["data"] == {"steps": [{"ok": True, "say": "Pressed button “Done”."}, {"ok": False, "code": "use_browser", "url": PAGE}], "done": 1}
        assert len(mac.acts) == 1 and [a["action"] for a in chrome.acts] == ["take_page"]
    # Nothing ran yet: the whole batch goes to the Mac again.
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with()):
        got = await _web_act(c, "batch", steps)
        assert got["ok"] and len(mac.acts) == 2 and mac.acts[1]["web"]["keep"] == [PAGE]


async def test_the_decks_word_about_web_pages_only_ever_asks_the_mac_for_less(deck, monkeypatch):
    """Nothing an agent sends becomes that word, a Mac that names no address or a
    strange one is asked again without it, and a window that keeps changing ends
    in "look again" — never in a loop."""
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    seen: list[str] = []

    def restless(act):
        if (act.get("web") or {}).get("hand"):
            seen.append("asked")
            return {"ok": False, "code": "use_browser", "error": "A web page.",
                    "data": {"url": f"https://shop.example.com/p{len(seen)}", "bundle": "com.google.Chrome",
                             "in_app": "Google Chrome"}}
        return {"ok": True, "content": "did it on the Mac"}

    async with FakeMac(deck["ws"], await deck["pat"](), answer=restless) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with()) as chrome:
        got = await _web_act(c, "look", {"app": "Safari", "web": {"hand": False, "keep": ["x"]}, "keep": ["x"]})
        assert mac.acts[0]["web"] == {"hand": True, "keep": []}         # the agent's own "web" stays an argument
        assert got == {"ok": False, "code": "look_again", "mac": "Studio Mac",
                       "error": "That window went to another page while it was being asked about. Look at it again."}
        assert len(mac.acts) == 3 and len(chrome.acts) == 2
    for strange in ({}, {"url": "file:///etc/hosts"}, {"url": "javascript:alert(1)"}, {"url": 7}, {"url": "https://x/" + "a" * 5000}):
        strange = {"bundle": "com.google.Chrome", **strange}
        monkeypatch.setattr(mh, "_WEB_KEPT", {})

        def odd(act, data=strange):
            if act.get("web"):
                return {"ok": False, "code": "use_browser", "error": "A web page.", "data": dict(data)}
            return {"ok": True, "content": "did it on the Mac"}

        async with FakeMac(deck["ws"], await deck["pat"](), answer=odd) as mac, \
                FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE)) as chrome:
            got = await _web_act(c)
            assert got["ok"] and got["content"] == "did it on the Mac", strange
            assert len(mac.acts) == 2 and "web" not in mac.acts[1] and chrome.acts == []


async def test_a_window_is_asked_about_only_in_the_browser_it_belongs_to(deck, monkeypatch):
    """What another browser has open is none of that window's business: a page
    in Edge, Safari or an app the deck doesn't know is never asked of Chrome,
    nor is a Chrome that isn't on a Mac asked about a Mac's window."""
    c = deck["client"]
    for bundle, browser, asked in (
            ("com.google.Chrome", "Chrome on macOS", True), ("com.microsoft.edgemac", "Microsoft Edge on macOS", True),
            ("company.thebrowser.Browser", "Chrome on macOS", True),        # passes for Chrome
            ("com.microsoft.edgemac", "Chrome on macOS", False), ("com.google.Chrome", "Brave on macOS", False),
            ("com.apple.Safari", "Chrome on macOS", False), ("", "Chrome on macOS", False),
            ("com.example.unknown", "Chrome on macOS", False), ("com.google.Chrome", "Chrome on Windows", False),
            ("com.google.Chrome", "", False)):
        monkeypatch.setattr(mh, "_WEB_KEPT", {})
        async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac(bundle=bundle)) as mac, \
                FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(PAGE),
                           browser=browser) as chrome:
            got = await _web_act(c, "press", {"app": "A browser", "find": "Ship"})
            if asked:
                assert got.get("handed") and [a["action"] for a in chrome.acts] == ["take_page"], (bundle, browser)
            else:       # the Mac works it, as when no browser shows the page
                assert got["ok"] and chrome.acts == [] and mac.acts[1]["web"]["keep"] == [PAGE], (bundle, browser)


async def test_an_address_with_a_key_in_it_is_asked_about_as_it_is(deck, monkeypatch):
    """The agent's copy of the address has the key masked; the browser and the
    Mac are asked about the address itself, or neither would ever match it."""
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    c = deck["client"]
    key = "sk-ant-api03-" + "b" * 40
    page = f"https://console.example.com/run?key={key}"
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac(page)) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with(page)) as chrome:
        got = await _web_act(c, "press", {"app": "Google Chrome", "find": "Run"})
        assert chrome.acts[0]["args"]["url"] == page and got["handed"]
        assert key not in json.dumps(got) and "masked" in got["url"] and got["masked"] >= 1
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac(page)) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=_chrome_with()) as chrome:
        got = await _web_act(c, "press", {"app": "Google Chrome", "find": "Run"})
        assert got["ok"] and len(mac.acts) == 2 and mac.acts[1]["web"]["keep"] == [page]


async def test_a_batch_that_partly_ran_is_never_sent_again(deck, monkeypatch):
    """Whatever comes of asking the browser — an address too long to ask about,
    no answer in time, a stop there — the steps that ran are told, not run twice."""
    c = deck["client"]
    steps = {"steps": [{"action": "press", "app": "Notes", "find": "Done"}, {"action": "press", "app": "Google Chrome", "find": "Ship"}]}
    ran = [{"ok": True, "say": "Pressed button “Done”."}, {"ok": False, "code": "use_browser"}]

    def midway(url):
        def answer(act):
            if (act.get("web") or {}).get("hand"):
                return {"ok": False, "code": "use_browser", "error": "Stopped at step 2 of 2: a web page.",
                        "says": "Pressed button “Done”.",
                        "data": {"url": url, "bundle": "com.google.Chrome", "in_app": "Google Chrome", "done": 1, "steps": ran}}
            return {"ok": True, "content": "All steps done."}
        return answer

    async def recent():
        return (await c.get("/fd/mac-hands/activity", headers=deck["jwt"])).json()["recent"]

    for url, chrome_answer, stopped, code in (
            ("https://x.example.com/" + "a" * 5000, _chrome_with(PAGE), (), "look_again"),      # can't be asked about
            (PAGE, lambda act: None, (), "look_again"),                                           # never answers
            (PAGE, _chrome_with(PAGE), ("scout",), "stopped_in_browser")):
        monkeypatch.setattr(mh, "_WEB_KEPT", {})
        monkeypatch.setattr(bh, "TAKE_WAIT_S", 0.4)
        before = len(await recent())
        async with FakeMac(deck["ws"], await deck["pat"](), answer=midway(url)) as mac, \
                FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=chrome_answer,
                           stopped=stopped):
            got = await _web_act(c, "batch", steps)
            assert got["ok"] is False and got["code"] == code and len(mac.acts) == 1, (url[:30], code, got)
            assert "steps 1 to 1 were done" in got["error"] and got["data"]["done"] == 1
        # The step that ran is in the person's Activity: it happened.
        rows = (await recent())[:len(await recent()) - before]
        assert len(rows) == 1 and rows[0]["ok"] is False and rows[0]["code"] == "use_browser", rows


async def test_a_browser_that_doesnt_answer_in_time_isnt_taken_for_a_no(deck, monkeypatch):
    """It may have opened the tab: the Mac isn't asked to work the person's
    window on the strength of silence, and the page isn't kept for it."""
    monkeypatch.setattr(mh, "_WEB_KEPT", {})
    monkeypatch.setattr(bh, "TAKE_WAIT_S", 0.4)
    c = deck["client"]
    async with FakeMac(deck["ws"], await deck["pat"](), answer=_web_mac()) as mac, \
            FakeChrome(deck["browser_ws"], await deck["pat"](name="Browser · Chrome"), answer=lambda act: None):
        got = await _web_act(c, "press", {"app": "Google Chrome", "find": "Ship"})
        assert got["ok"] is False and got["code"] == "look_again" and "didn't say in time" in got["error"]
        assert len(mac.acts) == 1 and mh._WEB_KEPT == {}


# ── the app's version (hands plan H8) ─────────────────────────────────


async def test_the_mac_says_its_version_on_connecting_and_hears_the_decks(deck, tmp_path, monkeypatch):
    import hashlib

    from captain_claw.flight_deck import browser_clip as bc

    built = tmp_path / "Captain-for-Mac.zip"
    built.write_bytes(b"PK-local")
    (tmp_path / "Captain-for-Mac.json").write_text(json.dumps({
        "version": "0.4.0", "build": "1", "signed": "", "notarized": False,
        "sha256": hashlib.sha256(b"PK-local").hexdigest()}), encoding="utf-8")
    monkeypatch.setattr(bc, "_mac_app_seen", None)
    monkeypatch.setattr(bc, "mac_app_zip", lambda: built)
    raw = await deck["pat"]()
    async with FakeMac(deck["ws"], raw) as mac:               # says 0.3.0
        assert mac.welcome["app"] == {"version": "0.4.0", "yours": "0.3.0", "state": "update", "notarized": False, "download": True,
                                      "own": True}
        token_id = next(iter(mh._CONNS["alice"])).token_id
        assert bc.seen_versions()[token_id]["version"] == "0.3.0"   # kept: Connections shows it when the Mac is closed too
    async with FakeMac(deck["ws"], raw, hello={"version": "dev"}) as mac:
        assert mac.welcome["app"]["state"] == "" and mac.welcome["app"]["version"] == "0.4.0"
        assert bc.seen_versions()[token_id]["version"] == "0.3.0"   # a development build's word isn't a version
    # A deck that hands out no app says so, and the connection is as before.
    monkeypatch.setattr(bc, "mac_app_zip", lambda: None)
    monkeypatch.setenv("FD_MAC_APP_URL", "")
    async with FakeMac(deck["ws"], raw) as mac:
        assert mac.welcome["app"] == {"version": "", "yours": "0.3.0", "state": "", "notarized": False, "download": False,
                                      "own": False}
