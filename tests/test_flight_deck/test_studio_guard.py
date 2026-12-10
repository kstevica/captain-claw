"""Studio on the server (studio_guard.py): a creator who works only in Studio
reaches only the routes Studio uses.

* who: a creator who isn't an admin, with creators mode on and "Open full
  Captain" off — never an admin, nor anyone when the mode is off or the full
  Captain is allowed;
* every route of the real deck outside Studio's groups refuses their session
  (an access token, a personal access token), HTTP 403 and WebSocket 4403,
  while an admin's passes; a request without a session is left to the route;
* every entry in the groups names a route the deck has (no typos, no dead
  entries);
* a change of mode or of "Open full Captain" reaches them at once.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.routing import APIRoute, APIWebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import public_agents, studio_guard
from captain_claw.flight_deck.auth import (
    create_access_token,
    hash_password,
    hash_token,
    new_pat,
    set_auth_db,
)
from captain_claw.flight_deck.db import FlightDeckDB

LOOPBACK = ("127.0.0.1", 40001)


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch):
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setattr(public_agents, "public_active", lambda: True)
    admin = await db.create_user("boss@example.com", hash_password("x" * 8), "Boss", "admin")
    creator = await db.create_user("maker@example.com", hash_password("x" * 8), "Maker", "user",
                                   metadata={"creator": True})
    other = await db.create_user("plain@example.com", hash_password("x" * 8), "Plain", "user")
    await _config(db, creators_mode="all", creators_full_captain=False)
    try:
        yield {"db": db, "admin": admin, "creator": creator, "other": other}
    finally:
        await db.close()
        fd_auth._db = prev


async def _config(db, **values) -> None:
    raw = await db.get_system_setting("fd:system-config")
    stored = json.loads(raw) if raw else {}
    stored.update(values)
    await db.set_system_setting("fd:system-config", json.dumps(stored))
    studio_guard.forget()


def _bearer(user: dict) -> dict:
    return {"Authorization": f"Bearer {create_access_token(user['id'], role=user['role'])}"}


def _scope(method: str, path: str, token: str, kind: str = "http") -> dict:
    return {"type": kind, "method": method, "path": path, "root_path": "", "query_string": b"",
            "headers": [(b"authorization", f"Bearer {token}".encode())]}


# ── Which routes ──


@pytest.mark.parametrize("method, path, allowed", [
    ("GET", "/fd/quota", True), ("POST", "/fd/quota/reset", True), ("GET", "/fd/quotas", False),
    ("GET", "/fd/studio", True), ("POST", "/fd/spawn-process", True), ("POST", "/fd/spawn", False),
    ("GET", "/fd/processes", True), ("DELETE", "/fd/processes/a", True),
    ("POST", "/fd/processes/a/stop", True), ("GET", "/fd/processes/a/logs", False),
    ("POST", "/fd/processes/a/clone", False),
    ("GET", "/fd/agent-config/process/a", True), ("PUT", "/fd/agent-config/process/a", False),
    ("GET", "/fd/archetypes", True), ("POST", "/fd/archetypes", False),
    ("GET", "/fd/agent-ws/127.0.0.1/24001", True), ("GET", "/fd/agent-ws-shared/x", False),
    ("GET", "/fd/admin/users", False), ("GET", "/fd/admin/config", False),
    ("GET", "/fd/council/stuck-markers", True), ("POST", "/fd/council/run", False),
    # Every tab, Studio too, shows their agents' questions (PersonAsks).
    ("GET", "/fd/asks", True), ("POST", "/fd/asks/q1", True),
    ("PUT", "/fd/public-telegram", True), ("GET", "/fd/telegram-shared", True),
    # Exam loops and the progress over exams, as single exams.
    ("POST", "/fd/agent-exam-loop/a", True), ("GET", "/fd/agent-exam-loop/a/progress", True),
    ("POST", "/fd/agent-exam-loop/a/l1/continue", True),
    ("GET", "/fd", False), ("GET", "/", True), ("GET", "/studio", True), ("GET", "/assets/x.js", True),
])
def test_path_allowed(method, path, allowed):
    assert studio_guard.path_allowed(path, method) is allowed


# ── Who ──


async def test_who_works_only_in_studio(deck):
    db = deck["db"]
    assert await studio_guard.studio_only(db, deck["creator"]["id"]) is True
    assert await studio_guard.studio_only(db, deck["other"]["id"]) is True  # mode "all": everyone
    assert await studio_guard.studio_only(db, deck["admin"]["id"]) is False
    await _config(db, creators_mode="selected")
    assert await studio_guard.studio_only(db, deck["creator"]["id"]) is True
    assert await studio_guard.studio_only(db, deck["other"]["id"]) is False  # not a creator
    await _config(db, creators_full_captain=True)
    assert await studio_guard.studio_only(db, deck["creator"]["id"]) is False
    await _config(db, creators_full_captain=False, creators_mode="off")
    assert await studio_guard.studio_only(db, deck["creator"]["id"]) is False


async def test_public_agents_off_means_no_studio(deck, monkeypatch):
    monkeypatch.setattr(public_agents, "public_active", lambda: False)
    assert await studio_guard.studio_only(deck["db"], deck["creator"]["id"]) is False


# ── The guard in front of an app ──


def _small_app() -> FastAPI:
    app = FastAPI()

    @app.get("/fd/quota")
    async def quota():
        return {"ok": True}

    @app.get("/fd/admin/users")
    async def admin_users():
        return {"ok": True}

    @app.put("/fd/agent-config/process/{slug}")
    async def put_config(slug: str):
        return {"ok": True}

    @app.get("/fd/agent-config/process/{slug}")
    async def get_config(slug: str):
        return {"ok": True}

    @app.websocket("/fd/agent-ws/{host}/{port}")
    async def chat_ws(ws: WebSocket, host: str, port: int):
        await ws.accept()
        await ws.send_json({"ok": True})
        await ws.close()

    @app.websocket("/fd/terminal/ws")
    async def terminal_ws(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"ok": True})
        await ws.close()

    app.add_middleware(studio_guard.StudioGuardMiddleware)
    return app


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=LOOPBACK),
                             base_url="http://fd.test")


async def test_http_refused_off_studio(deck):
    app = _small_app()
    async with _client(app) as c:
        h = _bearer(deck["creator"])
        assert (await c.get("/fd/quota", headers=h)).status_code == 200
        assert (await c.get("/fd/agent-config/process/a", headers=h)).status_code == 200
        r = await c.get("/fd/admin/users", headers=h)
        assert r.status_code == 403 and r.json()["detail"] == studio_guard.REFUSED
        assert (await c.put("/fd/agent-config/process/a", headers=h)).status_code == 403
        # The token in the address (file links) counts too.
        token = create_access_token(deck["creator"]["id"])
        assert (await c.get(f"/fd/admin/users?fd_token={token}")).status_code == 403
        # An admin, and a request with no session (the route decides).
        assert (await c.get("/fd/admin/users", headers=_bearer(deck["admin"]))).status_code == 200
        assert (await c.get("/fd/admin/users")).status_code == 200
        # A garbled token isn't anyone's.
        assert (await c.get("/fd/admin/users", headers={"Authorization": "Bearer nope"})).status_code == 200


async def test_full_captain_lifts_it_at_once(deck):
    app = _small_app()
    h = _bearer(deck["creator"])
    async with _client(app) as c:
        assert (await c.get("/fd/admin/users", headers=h)).status_code == 403
        await _config(deck["db"], creators_full_captain=True)
        assert (await c.get("/fd/admin/users", headers=h)).status_code == 200


async def test_personal_access_token_refused_too(deck):
    pat = new_pat()
    await deck["db"].create_pat(deck["creator"]["id"], hash_token(pat), "cli")
    async with _client(_small_app()) as c:
        r = await c.get("/fd/admin/users", headers={"Authorization": f"Bearer {pat}"})
    assert r.status_code == 403


async def test_websocket_refused_off_studio(deck):
    app = _small_app()
    token = create_access_token(deck["creator"]["id"])
    client = TestClient(app)
    with client.websocket_connect(f"/fd/agent-ws/127.0.0.1/24001?token={token}") as ws:
        assert ws.receive_json() == {"ok": True}
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(f"/fd/terminal/ws?token={token}") as ws:
            ws.receive_json()
    assert closed.value.code == studio_guard.WS_REFUSED_CODE
    admin_token = create_access_token(deck["admin"]["id"], role="admin")
    with client.websocket_connect(f"/fd/terminal/ws?token={admin_token}") as ws:
        assert ws.receive_json() == {"ok": True}


# ── Every route of the real deck ──


def _real_routes() -> list[tuple[str, str, str]]:
    """(kind, method, path with each parameter filled) of every /fd route."""
    from captain_claw.flight_deck import server

    out: list[tuple[str, str, str]] = []
    for route in server.app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/fd"):
            continue
        filled = re.sub(r"\{[^}]+\}", "x1", path)
        if isinstance(route, APIWebSocketRoute):
            out.append(("websocket", "GET", filled))
        elif isinstance(route, APIRoute):
            out += [("http", m, filled) for m in sorted(route.methods or {"GET"})]
    return out


async def test_every_other_real_route_refuses_a_studio_only_session(deck):
    routes = _real_routes()
    assert len(routes) > 500  # the whole deck, not a stub
    creator = create_access_token(deck["creator"]["id"])
    admin = create_access_token(deck["admin"]["id"], role="admin")
    refused, allowed = [], []
    for kind, method, path in routes:
        if studio_guard.path_allowed(path, method):
            allowed.append((method, path))
            assert not await studio_guard.refused(_scope(method, path, creator, kind))
            continue
        refused.append((method, path))
        assert await studio_guard.refused(_scope(method, path, creator, kind)), (method, path)
        assert not await studio_guard.refused(_scope(method, path, admin, kind)), (method, path)
    # The console, other people's things and the deck's settings are among them.
    for must in [("GET", "/fd/admin/users"), ("PUT", "/fd/admin/config"), ("POST", "/fd/spawn"),
                 ("PUT", "/fd/agent-config/x1/x1"), ("GET", "/fd/processes/x1/logs")]:
        assert must in refused, must
    assert len(refused) > len(allowed)


def test_every_studio_entry_names_a_real_route():
    """A typo in ROUTE_GROUPS would quietly refuse what Studio needs."""
    routes = _real_routes()
    dead = []
    for group, entries in studio_guard.ROUTE_GROUPS.items():
        for entry in entries:
            pattern = studio_guard._Pattern(entry)
            hits = [p for _k, m, p in routes
                    if pattern.matches(m, tuple(p.strip("/").split("/")))]
            if not hits:
                dead.append((group, entry))
    assert dead == []


async def test_real_app_answers_403(deck, monkeypatch):
    """Through the deck's own middleware stack, before any route runs."""
    from captain_claw.flight_deck import server

    monkeypatch.delenv("FD_ALLOWED_HOSTS", raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=LOOPBACK),
                                 base_url="http://localhost:25080") as c:
        h = _bearer(deck["creator"])
        for method, path in [("GET", "/fd/admin/users"), ("POST", "/fd/spawn"),
                             ("GET", "/fd/processes/a/logs"), ("PUT", "/fd/agent-config/process/a")]:
            r = await c.request(method, path, headers=h, json={})
            assert r.status_code == 403, (method, path, r.text)
            assert r.json()["detail"] == studio_guard.REFUSED
