"""A public page's agent working in its visitor's own Chrome (plan §5.6d;
browser_hands.py with visitor_browsers.py).

Pinned here:

* the agent's act, status and turn-over are grant-aware and open to a
  public page's visitors (speaker_grants keeps them in both lists);
* a visitor's browser connects with its ``cc_vb_`` token, kept apart from
  every account's (``guest:<id>``, that page's agent), and never serves
  searches or page reads, whatever its hello says;
* with the visitor's turn grant, the agent's act runs in THAT visitor's
  browser, named after the page; the owner's own turns never reach it, nor
  another visitor's turns; what a visitor's browser never does is refused
  before it gets there; Stop in the panel holds;
* a browser the visitor removed is cut off at the next act; a revoked code
  ends the visitor's turns, and its browser's socket closes at its next
  re-check; a page that's gone answers 401, so the extension drops it
  (paused keeps it);
* a shared agent's member gets nothing here.
"""

from __future__ import annotations

import asyncio
import socket

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI

from captain_claw.flight_deck import browser_clip as bc
from captain_claw.flight_deck import browser_hands as bh
from captain_claw.flight_deck import public_line as pl
from captain_claw.flight_deck import speaker_grants as sg
from captain_claw.flight_deck import visitor_browsers as vb
from test_flight_deck.test_agent_sharing import ADMIN, HELPER_TOK, REF, _client, _hdr
from test_flight_deck.test_browser_hands import FakeBrowser
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _agent_client,
    _bearer,
    _codes,
    _guest_id,
    _guest_token,
    _set,
    pdeck,
)
from test_flight_deck.test_visitor_browsers import _pair, _visitor

ACT = "/fd/browser-hands/agent/act"
STATUS = "/fd/browser-hands/agent/status"
TURN_OVER = "/fd/browser-hands/agent/turn-over"
TITLE = "Ask the helper"


def test_the_agents_calls_are_grant_aware_and_open_to_visitors():
    assert bh.GRANT_AWARE == {ACT, STATUS, TURN_OVER}
    assert bh.GRANT_AWARE <= sg.GRANT_AWARE_PATHS
    assert bh.GRANT_AWARE <= sg.GUEST_GRANT_PATHS


def test_a_visitors_browser_does_less():
    # No scripts, logs, files in or out, resizing or secrets in a visitor's Chrome.
    for action in ("javascript", "console", "network_requests", "download", "save_page", "page_files",
                   "upload_file", "resize", "secret_ref"):
        assert action not in bh.VISITOR_ACTIONS
    assert {"navigate", "screenshot", "read_page", "click", "type", "tabs"} <= bh.VISITOR_ACTIONS


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
async def hands(pdeck, monkeypatch):  # noqa: F811
    """pdeck (the admin's public helper) with the extension's hands socket
    served on a real port; the rest of FD answers in-process."""
    for name in ("_CONNS", "_ACTS", "_RECENT", "_LAST_PAGE", "_MINTED"):
        monkeypatch.setattr(bh, name, {})
    from captain_claw.flight_deck import browser_waits

    monkeypatch.setattr(browser_waits, "_JOBS", {})
    bc._pairs.clear()
    vb._sent.clear()
    pl.reset()
    app = FastAPI()
    app.include_router(bh.router)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    try:
        yield f"ws://127.0.0.1:{port}/fd/clip/hands/ws"
    finally:
        server.should_exit = True
        await task
        bc._pairs.clear()
        vb._sent.clear()
        pl.reset()


def _grant(guest: str, *, public: bool = True) -> tuple[dict, dict]:
    """The agent's headers and params on that visitor's turn."""
    tok = sg.mint(agent_ref=REF, owner=ADMIN, speaker=guest, lane="A", turn="t1", conn_id="c1", public=public)
    assert tok
    return {"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: tok}, {sg.MEMBER_MARKER_PARAM: "1"}


async def _act(agent: httpx.AsyncClient, grant: tuple[dict, dict] | None, action: str = "screenshot",
               args: dict | None = None) -> dict:
    h, q = grant or ({"X-Agent-Auth": HELPER_TOK}, {})
    r = await agent.post(ACT, headers=h, params=q, json={"action": action, "args": args or {}, "wait": 5})
    assert r.status_code == 200, r.text
    return r.json()


async def test_the_agent_works_in_its_visitors_chrome_in_their_turns_only(pdeck, hands):  # noqa: F811
    async with _client() as c, _agent_client() as agent:
        _guest, token, code = await _visitor(c)
        r = await _set(c, settings={"title": TITLE})
        assert r.status_code == 200, r.text
        gid = await _guest_id(pdeck.db, code["id"])
        mine = _grant(gid)

        # Set up on this page, not lent yet: the agent hears how to ask for it.
        status = (await agent.get(STATUS, headers=mine[0], params=mine[1])).json()
        assert status["visitor"] and status["extension_set_up"] and not status["connected"]
        assert status["agent"] == TITLE and not status["own_connected"]
        none = await _act(agent, mine)
        assert none["no_browser"] and none["visitor"] and f"Let {TITLE} use this browser" in none["error"]

        hello = {"search": ["google"], "fetch": True, "primary": True}
        async with FakeBrowser(hands, token, hello=hello) as fake:
            assert fake.welcome["type"] == "welcome"
            assert fake.welcome["search_pick"] == "" and fake.welcome["fetch_mode"] == ""
            # Kept apart from every account's, for this page's agent, lending hands only.
            (conn,) = bh.connections(bh.guest_key(gid))
            assert conn.visitor and conn.agent_ref == REF and conn.hands
            assert conn.search_engines == () and not conn.reads_pages
            assert bh.connections(ADMIN) == []

            status = (await agent.get(STATUS, headers=mine[0], params=mine[1])).json()
            assert status["connected"] and status["person_connected"] and not status["stopped"]

            got = await _act(agent, mine, "navigate", {"url": "https://blocked.example/"})
            assert got["ok"] and got["content"] == "did navigate"
            assert fake.acts[-1]["agent"] == {"slug": SLUG, "name": TITLE}
            assert fake.acts[-1]["args"] == {"url": "https://blocked.example/"}

            # Refused before the browser hears of it.
            for action in ("javascript", "download", "upload_file", "network_requests"):
                refused = await _act(agent, mine, action)
                assert refused["ok"] is False and refused["refused"] and "visitor's Chrome" in refused["error"]
            assert len(fake.acts) == 1

            # The owner's own turn never reaches it; nor does another visitor's.
            owners = await _act(agent, None)
            assert owners["no_browser"] and not owners.get("visitor")
            (other,) = await _codes(c)
            await _guest_token(c, other["code"])
            others = await _act(agent, _grant(await _guest_id(pdeck.db, other["id"])))
            assert others["no_browser"] and others["visitor"]
            assert len(fake.acts) == 1

            # The run's end reaches the visitor's browser, in their turn.
            r = await agent.post(TURN_OVER, headers=mine[0], params=mine[1])
            assert r.json() == {"ok": True, "browsers": 1}
            r = await agent.post(TURN_OVER, headers={"X-Agent-Auth": HELPER_TOK})
            assert r.json() == {"ok": True, "browsers": 0}

            # Stop in the panel holds.
            await fake.send({"type": "stopped", "agents": [SLUG]})
            await asyncio.sleep(0.1)
            stopped = await _act(agent, mine)
            assert stopped["stopped"] and stopped["error"].startswith("This visitor stopped you")
            assert len(fake.acts) == 1
        assert bh.connections(bh.guest_key(gid)) == []


async def test_a_revoked_code_or_a_page_turned_off_cuts_the_browser_off(pdeck, hands, monkeypatch):  # noqa: F811
    async with _client() as c, _agent_client() as agent:
        guest, token, code = await _visitor(c)
        gid = await _guest_id(pdeck.db, code["id"])
        # The browser removed on the page: the turn still stands, the browser doesn't.
        async with FakeBrowser(hands, token) as fake:
            assert (await _act(agent, _grant(gid)))["ok"]
            listed = (await c.get(f"/fd/public/a/{SLUG}/browsers", headers=_bearer(guest))).json()["browsers"]
            r = await c.delete(f"/fd/public/a/{SLUG}/browsers/{listed[0]['id']}", headers=_bearer(guest))
            assert r.json() == {"ok": True}
            gone = await _act(agent, _grant(gid))
            assert gone["no_browser"] and gone["visitor"]
            await asyncio.sleep(0.1)
            assert fake.ws.close_code == 4401 or fake.ws.state.name in ("CLOSING", "CLOSED")
            assert len(fake.acts) == 1

        # The code revoked: the visitor's turns end, and the browser with them.
        token = await _pair(c, guest)
        async with FakeBrowser(hands, token) as fake:
            assert (await _act(agent, _grant(gid)))["ok"]
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False}, headers=_hdr(ADMIN))
            assert r.status_code == 200
            h, q = _grant(gid)
            r = await agent.post(ACT, headers=h, params=q, json={"action": "screenshot", "args": {}, "wait": 5})
            assert r.status_code == 403
            # Its next ping past the re-check finds it out, and the socket closes.
            (conn,) = bh.connections(bh.guest_key(gid))
            await fake.send({"type": "ping"})
            await asyncio.sleep(0.1)
            assert bh.connections(bh.guest_key(gid)) == [conn]    # not yet: checked a minute at a time
            monkeypatch.setattr(bh, "VISITOR_RECHECK_S", 0.0)
            await fake.send({"type": "ping"})
            await asyncio.sleep(0.2)
            assert fake.ws.close_code == 4401
            assert bh.connections(bh.guest_key(gid)) == []
            assert len(fake.acts) == 1
        # Its token no longer opens the socket.
        async with websockets.connect(hands) as ws:
            await ws.send('{"type": "hello", "token": "%s"}' % token)
            assert '"denied"' in await ws.recv()

        # A new code's browser, then the page turned off: gone, so the extension drops it.
        (code,) = await _codes(c)
        guest = await _guest_token(c, code["code"])
        token = await _pair(c, guest)
        assert (await vb.visitor_for(token)).ref == REF
        await _set(c, paused=True)
        assert (await c.get("/fd/clip/me", headers=_bearer(token))).status_code == 503
        await _set(c, paused=False)
        await _set(c, on=False)
        r = await c.get("/fd/clip/me", headers=_bearer(token))
        assert r.status_code == 401 and "disconnected" in r.json()["detail"]


async def test_a_shared_agents_member_gets_nothing(pdeck, hands, monkeypatch):  # noqa: F811
    async def member(request, **_kw):
        return sg.ActingMember(user_id="member-1", owner=ADMIN, agent_ref=REF, lane="A", turn="t1",
                               slug=SLUG, name="Helper", public=False)

    monkeypatch.setattr(sg, "acting_member", member)
    async with _agent_client() as agent:
        for method, path, body in (("post", ACT, {"action": "screenshot", "args": {}}), ("get", STATUS, None),
                                   ("post", TURN_OVER, None)):
            kw = {"json": body} if body is not None else {}
            r = await getattr(agent, method)(path, headers={"X-Agent-Auth": HELPER_TOK}, **kw)
            assert r.status_code == 403 and r.json()["detail"] == bh.MEMBER_REFUSED
