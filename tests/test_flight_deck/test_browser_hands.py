"""Browser hands — an agent's browser tool working in the person's own Chrome
(browser_hands.py).

Pinned here:

* only a browser's own token ("Browser · …") may lend a browser — not an MCP
  or a Mac token, not nothing, and not once it's revoked;
* an agent's act goes to ITS OWNER's browser, named after the agent, and the
  browser's answer comes back (a screenshot too); nobody connected, a stopped
  agent, a browser that goes away or takes too long each get a plain answer;
* files the browser fetched for an act land in the owner's Web clips folder
  and are listed in the act's answer; nobody else can post to that act;
* Connections → Browser shows which browsers agents can use now;
* with two browsers on the deck, the one where it's the deck in use comes
  first, then the one used last;
* a page holding another extension's frame (Chrome keeps the debugger off it)
  is named as that — never "a chrome:// page" — with what still works there;
* Flight Deck's sidebar reads what the person's Chrome does for their agents
  (``/fd/browsers/activity``): set up or not, connected, the act running now
  and the ones before, in plain words — never what was typed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException

from captain_claw.flight_deck import agent_identity, agent_names
from captain_claw.flight_deck import person_asks as asks
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import browser_clip as bc
from captain_claw.flight_deck import browser_hands as bh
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
    monkeypatch.setattr(bh, "_CONNS", {})
    monkeypatch.setattr(bh, "_ACTS", {})
    monkeypatch.setattr(bh, "_RECENT", {})
    monkeypatch.setattr(bh, "_LAST_PAGE", {})
    from captain_claw.flight_deck import browser_waits
    monkeypatch.setattr(browser_waits, "_JOBS", {})
    monkeypatch.setattr(bh, "_MINTED", {})
    monkeypatch.setattr(bh, "_agent_store_path", lambda: tmp_path / "agent-browsers.json")
    from captain_claw.flight_deck import person_asks
    person_asks.reset_for_tests()

    def _root(user_id, project=bc.CLIP_PROJECT):
        root = tmp_path / "vfs" / user_id / project
        root.mkdir(parents=True, exist_ok=True)
        return root

    monkeypatch.setattr(bh, "_clip_root", _root)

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
    app.include_router(bc.router)
    app.include_router(bc.owner_router)
    app.include_router(bh.router)
    app.include_router(bh.agent_router)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    base = f"http://127.0.0.1:{port}"
    client = httpx.AsyncClient(base_url=base, timeout=20)

    async def browser_pat(uid="alice", name="Browser · Chrome on macOS") -> str:
        raw = new_pat()
        await db.create_pat(uid, hash_token(raw), name)
        return raw

    try:
        yield {"client": client, "db": db, "ws": f"ws://127.0.0.1:{port}/fd/clip/hands/ws", "pat": browser_pat,
               "clips": tmp_path / "vfs" / "alice" / "web-clips",
               "jwt": {"Authorization": f"Bearer {create_access_token('alice')}"}}
    finally:
        await client.aclose()
        server.should_exit = True
        await task
        await db.close()
        set_auth_db(prev)


class FakeBrowser:
    """The extension's side of the socket: says hello, answers acts as told."""

    def __init__(self, url: str, token: str, *, stopped=(), answer=None, hello=None):
        self.url, self.token, self.stopped = url, token, list(stopped)
        self.hello = dict(hello or {})
        self.answer = answer or (lambda act: {"ok": True, "content": f"did {act['action']}"})
        self.acts: list[dict] = []
        self.welcome: dict | None = None
        self.ws = None
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.ws = await websockets.connect(self.url)
        await self.ws.send(json.dumps({"type": "hello", "token": self.token, "browser": "Chrome on macOS",
                                       "version": "0.2.0", "stopped": self.stopped, **self.hello}))
        self.welcome = json.loads(await self.ws.recv())
        self.task = asyncio.create_task(self._serve())
        return self

    async def _serve(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") == "act":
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


async def _act(c, action="screenshot", args=None, *, owner="alice", slug="scout", wait=5):
    r = await c.post("/fd/browser-hands/agent/act", headers=_agent(owner, slug),
                     json={"action": action, "args": args or {}, "wait": wait})
    assert r.status_code == 200, r.text
    return r.json()


# ── who may lend a browser ────────────────────────────────────────────


async def test_only_a_browsers_own_token_may_lend_the_browser(deck):
    raw_mcp = new_pat()
    await deck["db"].create_pat("alice", hash_token(raw_mcp), "Claude Code")
    raw_mac = await deck["pat"](name="Desktop · Captain for Mac")
    for token in ("", "cc_pat_nope", raw_mcp, raw_mac, create_access_token("alice")):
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
    assert bh._CONNS == {}


# ── acts ──────────────────────────────────────────────────────────────


async def test_an_agents_act_runs_in_its_owners_browser_and_comes_back(deck):
    c = deck["client"]
    pic = base64.b64encode(b"\xff\xd8jpeg").decode()
    answers = {"screenshot": {"ok": True, "content": "Screenshot of tab 7", "image": pic, "image_type": "image/jpeg",
                              "data": {"width": 1280, "height": 720}},
               "click": {"ok": False, "error": "ref_9 isn't on the page any more"}}
    status = (await c.get("/fd/browser-hands/agent/status", headers=_agent())).json()
    assert status == {"connected": False, "browsers": [], "stopped": False, "own_connected": False, "own_paired": False,
                      "person_connected": False, "extension_set_up": False}
    pat = await deck["pat"]()
    # Set up (paired) but not lent to agents yet: an agent a site blocks asks them to turn it on.
    status = (await c.get("/fd/browser-hands/agent/status", headers=_agent())).json()
    assert status["extension_set_up"] and not status["connected"] and not status["person_connected"]
    async with FakeBrowser(deck["ws"], pat, answer=lambda a: answers[a["action"]]) as fake:
        assert fake.welcome["type"] == "welcome" and fake.welcome["user"] == "Alice"
        status = (await c.get("/fd/browser-hands/agent/status", headers=_agent())).json()
        assert status["connected"] and status["browsers"][0]["browser"] == "Chrome on macOS"
        assert status["person_connected"] and status["extension_set_up"]
        got = await _act(c, "screenshot", {"tab_id": 7})
        assert got["ok"] and got["content"] == "Screenshot of tab 7" and got["image"] == pic
        assert got["data"] == {"width": 1280, "height": 720} and got["browser"] == "Chrome on macOS"
        act = fake.acts[-1]
        assert act["agent"] == {"slug": "scout", "name": "Scout"} and act["args"] == {"tab_id": 7}
        assert act["id"].startswith("ha_") and act["action"] == "screenshot"
        failed = await _act(c, "click", {"ref": "ref_9"})
        assert failed == {"ok": False, "error": "ref_9 isn't on the page any more", "browser": "Chrome on macOS"}
        # Another person's agent never reaches Alice's browser.
        bobs = await _act(c, owner="bob")
        assert bobs["ok"] is False and bobs["no_browser"] and "Agents can use this browser" in bobs["error"]
        assert len(fake.acts) == 2
    assert bh._ACTS == {}


async def test_nobody_connected_a_stopped_agent_and_a_slow_or_vanished_browser(deck):
    c = deck["client"]
    none = await _act(c)
    assert none["no_browser"] and "Captain for Chrome" in none["error"]

    async def never(act):
        return None   # the browser never answers

    async with FakeBrowser(deck["ws"], await deck["pat"](), stopped=["ledger"], answer=never) as fake:
        stopped = await _act(c, slug="ledger")
        assert stopped["stopped"] and "stopped you" in stopped["error"]
        slow = await _act(c, "navigate", {"url": "https://x.com"}, wait=1)
        assert slow["ok"] is False and slow["timeout"] and "1 s" in slow["error"]
        # The person stops Scout from the panel too.
        await fake.send({"type": "stopped", "agents": ["scout", "ledger"]})
        await asyncio.sleep(0.1)
        assert (await _act(c))["stopped"]
        await fake.send({"type": "stopped", "agents": []})
        await asyncio.sleep(0.1)
        pending = asyncio.create_task(_act(c, wait=10))
        while not fake.acts or fake.acts[-1]["action"] != "screenshot":
            await asyncio.sleep(0.02)
    gone = await pending
    assert gone["ok"] is False and "disconnected" in gone["error"]
    assert bh._CONNS == {} and bh._ACTS == {}


async def test_a_revoked_browser_is_cut_off(deck):
    c = deck["client"]
    raw = await deck["pat"]()
    async with FakeBrowser(deck["ws"], raw) as fake:
        listed = (await c.get("/fd/browsers", headers=deck["jwt"])).json()["browsers"]
        assert listed[0]["agents_can_use"] is True
        await c.delete(f"/fd/browsers/{listed[0]['id']}", headers=deck["jwt"])
        await asyncio.sleep(0.1)
        assert (await _act(c))["no_browser"]
        assert fake.ws.close_code == 4401 or fake.ws.state.name in ("CLOSING", "CLOSED")
    listed = (await c.get("/fd/browsers", headers=deck["jwt"])).json()["browsers"]
    assert listed == []


async def test_the_same_browser_reconnecting_replaces_its_old_socket(deck):
    raw = await deck["pat"]()
    async with FakeBrowser(deck["ws"], raw) as first:
        async with FakeBrowser(deck["ws"], raw) as second:
            assert len(bh.connections("alice")) == 1
            got = await _act(deck["client"])
            assert got["ok"] and second.acts and not first.acts


async def test_agents_use_the_browser_where_this_deck_is_in_use(deck):
    # Two Chromes on this deck: the laptop has it in use, the desktop has
    # another deck in use. The laptop gets the act though the desktop had focus
    # last; the desktop putting this deck in use wins it back; with neither
    # saying (extensions before 0.11.1) the browser used last goes first.
    laptop_raw, desktop_raw = await deck["pat"](), await deck["pat"]()
    async with FakeBrowser(deck["ws"], laptop_raw, hello={"primary": True}) as laptop, \
               FakeBrowser(deck["ws"], desktop_raw, hello={"primary": False}) as desktop:
        await desktop.send({"type": "focus"})
        await asyncio.sleep(0.05)
        assert (await _act(deck["client"]))["ok"]
        assert len(laptop.acts) == 1 and not desktop.acts
        await laptop.send({"type": "prefs", "primary": False})
        await desktop.send({"type": "prefs", "primary": True})
        await asyncio.sleep(0.05)
        assert (await _act(deck["client"]))["ok"]
        assert len(desktop.acts) == 1 and len(laptop.acts) == 1
        await desktop.send({"type": "prefs", "primary": False})
        await laptop.send({"type": "focus"})
        await asyncio.sleep(0.05)
        assert (await _act(deck["client"]))["ok"]
        assert len(laptop.acts) == 2 and len(desktop.acts) == 1


# ── files ─────────────────────────────────────────────────────────────


async def test_files_the_browser_fetched_land_in_web_clips_and_are_listed(deck):
    c = deck["client"]
    raw = await deck["pat"]()
    bob_raw = await deck["pat"]("bob")
    seen: dict = {}

    async def fetch_then_answer(act):
        seen["id"] = act["id"]
        auth = {"Authorization": f"Bearer {bob_raw}"}
        files = [("file", ("../../invoice.pdf", b"%PDF-1.4 one", "application/pdf")),
                 ("file", ("invoice.pdf", b"%PDF-1.4 two", "application/pdf"))]
        meta = {"meta": json.dumps({"page_url": "https://portal.bank.hr/docs", "page_title": "Documents"})}
        seen["bob"] = (await c.post(f"/fd/clip/hands/files/{act['id']}", headers=auth, files=files, data=meta)).status_code
        r = await c.post(f"/fd/clip/hands/files/{act['id']}", headers={"Authorization": f"Bearer {raw}"},
                         files=files, data=meta)
        seen["saved"] = r.json()
        return {"ok": True, "content": "Downloaded 2 files"}

    async with FakeBrowser(deck["ws"], raw, answer=fetch_then_answer):
        got = await _act(c, "download", {"all": True}, wait=10)
    assert seen["bob"] == 404, "another person can't add files to Alice's act"
    assert got["ok"] and got["content"] == "Downloaded 2 files"
    folder = got["folder"]
    assert folder.startswith("vfs:web-clips/") and "portal-bank-hr-scout-browser" in folder
    assert [f["name"] for f in got["files"]] == ["invoice.pdf", "invoice (2).pdf"]
    assert got["files"][0]["path"] == f"{folder}invoice.pdf"
    on_disk = deck["clips"] / folder.removeprefix("vfs:web-clips/")
    assert (on_disk / "invoice.pdf").read_bytes() == b"%PDF-1.4 one"
    assert (on_disk / "invoice (2).pdf").read_bytes() == b"%PDF-1.4 two"
    # After the act, its id takes nothing more.
    assert len(seen["saved"]["saved"]) == 2
    late = await c.post(f"/fd/clip/hands/files/{seen['id']}",
                        headers={"Authorization": f"Bearer {raw}"}, files=[("file", ("x.txt", b"x"))])
    assert late.status_code == 404


async def test_the_agent_route_refuses_browsers(deck):
    r = await deck["client"].post("/fd/browser-hands/agent/act", headers={**_agent(), "Origin": "https://evil.example"},
                                  json={"action": "screenshot"})
    assert r.status_code == 403


def test_answers_are_bounded_and_keep_known_keys_only():
    out = bh._clean_result({"ok": True, "content": "x" * (bh.MAX_CONTENT_CHARS + 50), "image": "a" * 10,
                            "image_type": "image/svg+xml", "evil": "<script>", "data": {"w": 1}})
    assert set(out) == {"ok", "content", "image", "image_type", "data"}
    assert len(out["content"]) <= bh.MAX_CONTENT_CHARS and out["image_type"] == "image/jpeg"
    assert bh._clean_result({"ok": False}) == {"ok": False, "error": "The browser couldn't do that."}


# ── the extension's side ──────────────────────────────────────────────

EXTENSION = Path(__file__).resolve().parents[2] / "browser-extension" / "chrome"


def test_the_extension_asks_for_the_debugger_the_way_chrome_allows():
    m = json.loads((EXTENSION / "manifest.json").read_text())
    assert {"debugger", "tabGroups", "alarms"} <= set(m["permissions"])
    assert "debugger" not in m.get("optional_permissions", []), \
        "Chrome drops debugger as optional, and the worker then failed to register"
    # Nothing the worker runs when it loads may assume a permission's API is there.
    for name in ("background.js", "hands.js"):
        for n, line in enumerate((EXTENSION / name).read_text().splitlines(), 1):
            assert not re.match(r"chrome\.(debugger|tabGroups|permissions)\.", line), f"{name}:{n}: {line}"


# A page with another extension's frame in it: Chrome keeps the debugger off
# the tab. The words for it (lib/hands-errors.js) run in node.

_ERRORS_JS = EXTENSION / "lib" / "hands-errors.js"
_RUN_ERRORS = r"""
const m = await import(process.argv[1])
const cases = JSON.parse(process.argv[2])
const out = {}
for (const [key, [fn, ...args]] of Object.entries(cases)) out[key] = fn in m && typeof m[fn] === 'function' ? m[fn](...args) : m[fn]
console.log(JSON.stringify(out))
"""


def _errors(**cases):
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("needs node")
    out = subprocess.run(["node", "--input-type=module", "-e", _RUN_ERRORS, _ERRORS_JS.as_uri(), json.dumps(cases)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


_OTHER_ID = "abcdefghijklmnopabcdefghijklmnop"


def test_another_extensions_frame_is_named_not_called_a_chrome_page():
    got = _errors(
        refused=["cleanError", {"message": "Cannot access a chrome-extension:// URL of different extension"}],
        cut=["cleanError", {"message": "Detached while handling command."}],
        gone=["cleanError", {"message": "Debugger is not attached to the tab with id: 12."}],
        chrome_page=["cleanError", {"message": "Cannot access a chrome:// URL"}],
        store=["cleanError", {"message": "The extensions gallery cannot be scripted."}],
        needs=["needsDebugger", "press_key", {"ext": [_OTHER_ID], "scriptable": True}],
        no_scripting=["needsDebugger", "press_key", {"ext": [], "scriptable": False}],
        note=["plainNote", {"ext": [_OTHER_ID], "scriptable": True}],
    )
    for key in ("refused", "needs", "no_scripting", "note"):
        assert "Another Chrome extension put a frame" in got[key], key
        assert "chrome:// or extension page" not in got[key], key
        assert "chrome://extensions" in got[key] and "On click" in got[key], key
    for key in ("cut", "gone"):
        assert "took Captain's debugger off" in got[key] and "read_page" in got[key], key
    # A real chrome:// page or the Web Store keeps its own answer.
    assert "a chrome:// or extension page" in got["chrome_page"] and "a chrome:// or extension page" in got["store"]
    # The person is pointed at that very extension, and told what still works.
    assert f"chrome://extensions/?id={_OTHER_ID}" in got["needs"] and "press_key can't work" in got["needs"]
    assert "read_page" in got["needs"] and "form_input" in got["needs"]
    assert "Work on every site" in got["no_scripting"] and "navigate" in got["no_scripting"]
    assert "read_page" in got["note"] and "press_key" in got["note"]


def test_every_act_says_whether_it_works_without_the_debugger():
    """An act that runs plain where the debugger can't go is listed as working
    there; one that needs it is listed as needing it — the agent is told both."""
    lists = _errors(can=["PLAIN_CAN"], cannot=["PLAIN_CANNOT"])
    src = (EXTENSION / "hands.js").read_text()
    actions = src[src.index("const ACTIONS = {"):]
    plain, debugger_only = set(), set()
    for name, body in re.findall(r"\n  async (\w+)\(ctx[^)]*\) \{\n(.*?)\n  \},", actions, re.S):
        call = re.search(r"useTab\(ctx, args(, [^\n]*)?\)", body)
        if call:
            (plain if "plain" in (call.group(1) or "") else debugger_only).add(name)
    assert {"navigate", "read_page", "find", "page_text", "form_input", "screenshot"} <= plain
    assert {"press_key", "javascript", "hover"} <= debugger_only
    for name in plain:
        assert re.search(rf"\b{name}\b", lists["can"]), f"{name} works without the debugger but isn't said to"
    for name in debugger_only:
        assert re.search(rf"\b{name}\b", lists["cannot"]), f"{name} needs the debugger but isn't said to"


# ── an agent's own browser ────────────────────────────────────────────


async def _connect(c, *, slug="scout", origin="web", answer=True):
    """The agent asks to connect its own browser; the person answers."""
    r = (await c.post("/fd/browser-hands/agent/connect", headers=_agent(slug=slug),
                      json={"origin": origin, "wait": 0})).json()
    if "pending" not in r:
        return r, None
    [open_ask] = asks.open_for("alice")
    if answer is None:
        asks.answer(r["pending"], "alice", declined=True)
    else:
        asks.answer(r["pending"], "alice", answers={"connect": answer})
    done = (await c.post("/fd/browser-hands/agent/connect/follow", headers=_agent(slug=slug),
                         json={"id": r["pending"], "wait": 1})).json()
    return done, open_ask


async def test_an_agent_connects_its_own_browser_only_with_the_persons_ok(deck):
    c = deck["client"]
    nobody, _ = await _connect(c, origin="scheduled")
    assert nobody["nobody"] and asks.open_for("alice") == []
    said_no, ask = await _connect(c, answer=False)
    assert said_no["declined"] and "said no" in said_no["error"] and bh.agent_browser_rows() == []
    assert "Scout" in ask["questions"][0]["question"] and "not your Chrome" in ask["questions"][0]["help"]
    skipped, _ = await _connect(c, answer=None)
    assert skipped["declined"] and bh.agent_browser_rows() == []
    got, _ = await _connect(c)
    assert got["ok"] and got["token"].startswith(bh.AGENT_TOKEN_PREFIX) and got["name"] == "Scout"
    [row] = bh.agent_browser_rows("alice")
    assert row["slug"] == "scout" and got["token"] not in json.dumps(row), "only its hash is kept"
    # The same yes asked about again gives the same token, never a second one.
    again = (await c.post("/fd/browser-hands/agent/connect/follow", headers=_agent(),
                          json={"id": list(bh._MINTED)[0], "wait": 0})).json()
    assert again["token"] == got["token"] and len(bh.agent_browser_rows()) == 1
    # It's no personal access token: the extension API, MCP and the rest refuse it.
    me = await c.get("/fd/clip/me", headers={"Authorization": f"Bearer {got['token']}"})
    assert me.status_code == 401
    # Connections → Browser lists it, and Disconnect forgets it.
    listed = (await c.get("/fd/browsers", headers=deck["jwt"])).json()["browsers"]
    assert [(b["kind"], b["name"]) for b in listed] == [("agent", "Scout's own browser (on the server)")]
    assert (await c.delete(f"/fd/browsers/{row['id']}", headers=deck["jwt"])).json() == {"ok": True}
    assert bh.agent_browser_rows() == []


async def test_an_agents_own_browser_serves_that_agent_after_the_persons_chrome(deck):
    c = deck["client"]
    got, _ = await _connect(c)
    seen_own: list[str] = []

    def own_answer(act):
        seen_own.append(act["agent"]["slug"])
        return {"ok": True, "content": "own did " + act["action"]}

    async with FakeBrowser(deck["ws"], got["token"], answer=own_answer) as own:
        assert own.welcome["type"] == "welcome"
        [conn] = bh.connections("alice")
        assert conn.agent_slug == "scout" and conn.browser == "Scout's own browser"
        status = (await c.get("/fd/browser-hands/agent/status", headers=_agent())).json()
        assert status["own_connected"] and status["own_paired"]
        # Its own server browser isn't the person's Chrome (nor a Captain for Chrome they set up).
        assert status["connected"] and not status["person_connected"] and not status["extension_set_up"]
        r = await _act(c, "navigate", {"url": "https://x.com"})
        assert r["ok"] and r["own"] is True and r["content"] == "own did navigate"
        # Another agent never lands there.
        other = await _act(c, slug="ledger")
        assert other["no_browser"] and seen_own == ["scout"]
        assert not (await c.get("/fd/browser-hands/agent/status", headers=_agent(slug="ledger"))).json()["connected"]
        # The person's own Chrome comes first, for every agent.
        async with FakeBrowser(deck["ws"], await deck["pat"]()) as person:
            r = await _act(c)
            assert r["ok"] and "own" not in r and person.acts[-1]["agent"]["slug"] == "scout"
            assert (await _act(c, slug="ledger"))["ok"]
            # The agent's token posts files for that agent's own acts only.
            ledger_act: dict = {}

            async def hold(act):
                ledger_act["id"] = act["id"]
                await asyncio.sleep(0.3)
                return {"ok": True, "content": "held"}

            person.answer = hold
            pending = asyncio.create_task(_act(c, slug="ledger"))
            while "id" not in ledger_act:
                await asyncio.sleep(0.02)
            refused = await c.post(f"/fd/clip/hands/files/{ledger_act['id']}", headers={"Authorization": f"Bearer {got['token']}"},
                                   files=[("file", ("x.txt", b"x"))])
            assert refused.status_code == 404
            await pending
        # Revoked: the socket closes and the agent is told to connect again.
        await c.delete(f"/fd/browsers/{bh.agent_browser_rows()[0]['id']}", headers=deck["jwt"])
        await asyncio.sleep(0.1)
        assert (await _act(c))["no_browser"]



async def test_the_end_of_a_run_reaches_the_browsers_that_agent_uses(deck):
    c = deck["client"]
    got, _ = await _connect(c)            # Scout's own browser
    heard: dict[str, list] = {"person": [], "own": []}

    class Listening(FakeBrowser):
        def __init__(self, *a, who, **kw):
            super().__init__(*a, **kw)
            self.who = who

        async def _serve(self):
            try:
                async for raw in self.ws:
                    msg = json.loads(raw)
                    if msg.get("type") == "turn_over":
                        heard[self.who].append(msg["agent"]["slug"])
            except websockets.ConnectionClosed:
                pass

    async with Listening(deck["ws"], await deck["pat"](), who="person"), \
            Listening(deck["ws"], got["token"], who="own"):
        r = (await c.post("/fd/browser-hands/agent/turn-over", headers=_agent(), json={})).json()
        assert r == {"ok": True, "browsers": 2}
        # Another agent's run ending reaches the person's browser only, never Scout's own.
        r = (await c.post("/fd/browser-hands/agent/turn-over", headers=_agent(slug="ledger"), json={})).json()
        assert r == {"ok": True, "browsers": 1}
        await asyncio.sleep(0.1)
    assert heard == {"person": ["scout", "ledger"], "own": ["scout"]}


# ── what the person's Chrome is doing (Flight Deck's sidebar) ─────────


async def test_the_sidebar_hears_what_the_persons_chrome_is_doing(deck):
    c, jwt = deck["client"], deck["jwt"]
    seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
    assert seen["state"] == "not_set_up" and seen["now"] == [] and seen["recent"] == [] and not seen["lent"]
    pat = await deck["pat"]()
    seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
    assert seen["state"] == "offline" and seen["paired"][0]["name"] == "Chrome on macOS"

    hold = asyncio.Event()

    async def answer(act):
        if act["action"] == "click":
            await hold.wait()
        return {"ok": True, "data": {"url": "https://www.booking.com/hotel/x"}} if act["action"] == "navigate" \
            else {"ok": True, "content": "done"}

    async with FakeBrowser(deck["ws"], pat, answer=answer):
        seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
        assert seen["state"] == "connected" and seen["lent"]
        assert seen["browsers"][0]["name"] == "Chrome on macOS" and seen["browsers"][0]["agents_can_use"]
        await _act(c, "navigate", {"url": "https://www.booking.com/"})
        await _act(c, "type", {"ref": "ref_3", "text": "my secret words"})
        await _act(c, "status")   # bookkeeping: not shown
        clicking = asyncio.create_task(_act(c, "click", {"ref": "ref_4"}))
        for _ in range(100):
            seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
            if seen["now"]:
                break
            await asyncio.sleep(0.02)
        now = seen["now"][0]
        assert (now["agent"], now["doing"], now["site"], now["needs_you"]) == ("Scout", "Clicking", "booking.com", False)
        # Another person sees none of it.
        bobs = (await c.get("/fd/browsers/activity",
                            headers={"Authorization": f"Bearer {create_access_token('bob')}"})).json()
        assert bobs["state"] == "not_set_up" and bobs["now"] == [] and bobs["recent"] == []
        hold.set()
        assert (await clicking)["ok"]
        seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
    assert seen["now"] == []
    assert [(r["did"], r["site"], r["ok"]) for r in seen["recent"]] == [
        ("Clicked", "booking.com", True), ("Typed", "booking.com", True), ("Opened booking.com", "booking.com", True)]
    assert "secret" not in json.dumps(seen)
    seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
    assert seen["state"] == "offline" and seen["recent"]   # what it did stays after Chrome closed


def test_acts_are_said_in_plain_words_and_typed_text_is_never_repeated():
    assert bh.act_words("navigate", {"url": "https://www.example.org/a?b=1"}) == \
        ("Opening example.org", "Opened example.org", "example.org")
    assert bh.act_words("navigate", {"url": "back"})[:2] == ("Going back", "Went back")
    assert bh.act_words("type", {"text": "hunter2"}) == ("Typing", "Typed", "")
    assert bh.act_words("press_key", {"key": "Enter"})[0] == "Pressing a key"
    assert bh.act_words("something_new", {})[0] == "Doing something new"
    assert bh.host_of("nope") == "nope" and bh.host_of("") == "" and bh.host_of("back") == ""


# The extension's answers, as hands.js / hands-page.js word them.
_SAID = {
    "navigate": 'Opened in tab 7: Home / X — https://x.com/home?s=20#top',
    "find": '3 matches for "post button":\n- button "Post" [ref_9]\n- link "Post all" [ref_10]\n- button "Posts" [ref_11]',
    "click": 'Clicked button "Post" [ref_9].\nNow at: Compose new post / X — https://x.com/compose/post',
    "type": 'Typed 15 characters into textbox "Post text" [ref_12], replacing what was there.\n'
            'textbox "Post text" now reads "my secret words".',
    "form_input": 'textbox "Email" is now "alice@example.org".',
    "press_key": "Pressed Enter.",
    "hover": 'The pointer is on menuitem "More" [ref_3].',
}


async def test_the_log_says_each_act_in_full_and_never_what_is_typed(deck):
    c, jwt = deck["client"], deck["jwt"]
    pat = await deck["pat"]()

    async def answer(act):
        if act["action"] == "javascript":
            return {"ok": False, "error": "SyntaxError: Unexpected token '}'\n    at <anonymous>:1:9"}
        return {"ok": True, "content": _SAID.get(act["action"], f"did {act['action']}")}

    async with FakeBrowser(deck["ws"], pat, answer=answer):
        await _act(c, "navigate", {"url": "https://www.x.com/home?s=20"})
        await _act(c, "find", {"query": "post button"})
        await _act(c, "click", {"ref": "ref_9"})
        await _act(c, "type", {"ref": "ref_12", "text": "my secret words"})
        await _act(c, "form_input", {"ref": "ref_2", "value": "alice@example.org"})
        await _act(c, "press_key", {"key": "Enter"})
        await _act(c, "press_key", {"key": "h"})   # a letter may be part of a word: not said
        await _act(c, "hover", {"ref": "ref_3"})
        await _act(c, "javascript", {"code": "document.cookie"})
        seen = (await c.get("/fd/browsers/activity", headers=jwt)).json()
        newest = (await c.get("/fd/browsers/activity?recent=1", headers=jwt)).json()
    rows = list(reversed(seen["recent"]))
    assert [r["says"] for r in rows] == [
        "Opened x.com/home",
        "Looked for “post button” · 3 matches",
        "Clicked button “Post”",
        "Typed 15 characters into textbox “Post text”",
        "Filled in textbox “Email”",
        "Pressed Enter",
        "Pressed a key",
        "Pointed at menuitem “More”",
        "Ran a script",
    ]
    # The page each was on: the address without its query, and its title, as the answers said.
    assert (rows[0]["page"], rows[0]["title"]) == ("x.com/home", "Home / X")
    assert (rows[1]["page"], rows[1]["title"]) == ("x.com/home", "Home / X")
    assert (rows[2]["page"], rows[2]["title"]) == ("x.com/compose/post", "Compose new post / X")
    assert rows[3]["page"] == "x.com/compose/post" and rows[3]["site"] == "x.com"
    # Why it failed: the first line of the error.
    assert rows[-1]["ok"] is False and rows[-1]["error"] == "SyntaxError: Unexpected token '}'"
    assert all(r["ok"] for r in rows[:-1]) and all("error" not in r for r in rows[:-1])
    assert all(isinstance(r["took_s"], float) for r in rows)
    text = json.dumps(seen)
    assert "secret" not in text and "alice@example.org" not in text and "cookie" not in text and "s=20" not in text
    # The sidebar's row asks for the newest only.
    assert [r["says"] for r in newest["recent"]] == ["Ran a script"]


def test_an_act_is_said_in_full_from_what_the_agent_asked():
    assert bh.act_says("navigate", {"url": "https://www.booking.com/hotel/hr/x.html?aid=1"}) == {
        "says_doing": "Opening booking.com/hotel/hr/x.html", "says_did": "Opened booking.com/hotel/hr/x.html",
        "page": "booking.com/hotel/hr/x.html"}
    assert bh.act_says("find", {"query": "Sign in"})["says_did"] == "Looked for “Sign in”"
    assert bh.act_says("scroll", {"scroll_direction": "up"})["says_doing"] == "Scrolling up"
    assert bh.act_says("read", {"urls": ["https://a.org/x", "https://b.org/"]})["says_did"] == "Read 2 pages"
    assert bh.act_says("upload_file", {"file": {"name": "cv.pdf", "data": "…"}})["says_did"] == "Attached cv.pdf"
    assert bh.act_says("type", {"text": "hunter2"})["says_did"] == "Typed"
    assert bh.act_says("javascript", {"code": "alert(1)"})["says_did"] == "Ran a script"
    # Keys: by name, or a shortcut — never a letter that may be part of a word.
    assert bh.keys_said("Enter") == "Enter" and bh.keys_said("Tab Tab Enter") == "Tab Tab Enter"
    assert bh.keys_said("cmd+a") == "cmd+a" and bh.keys_said("ctrl+shift+ArrowLeft") == "ctrl+shift+ArrowLeft"
    assert bh.keys_said("a") == "" and bh.keys_said("shift+a") == "" and bh.keys_said("h i") == ""
    assert bh.keys_said("") == "" and bh.keys_said("cmd++") == ""
    # An element: its role and name; a field's long name may be what's in it.
    assert bh.element_said('button "Say \\"hi\\"" [ref_1].')[0] == "button “Say \"hi\"”"
    assert bh.element_said('textbox "' + "x" * 41 + '" [ref_2]')[0] == "textbox"
    assert bh.element_said("the point (3, 4)")[0] == ""
    assert bh.page_of("https://www.x.com/") == "x.com" and bh.page_of("back") == ""


async def test_an_agent_cant_ask_whether_the_person_has_an_address_open(deck):
    """``take_page`` is Flight Deck's own question to the extension (a web page
    handed over from the person's Mac): asked by an agent it never reaches a browser."""
    c = deck["client"]
    raw = await deck["pat"]()
    async with FakeBrowser(deck["ws"], raw) as browser:
        r = await c.post("/fd/browser-hands/agent/act", headers=_agent(),
                         json={"action": "take_page", "args": {"url": "https://bank.example.com/"}})
        assert r.status_code == 200 and r.json() == {
            "ok": False, "refused": True, "error": "“take_page” isn't something the browser tool does."}
        assert browser.acts == []
