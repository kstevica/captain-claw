"""bcrypt runs in a worker thread, not on the event loop.

Each hash takes about a quarter of a second on purpose. Run on the loop, a burst
of sign-ups or sign-ins stalls every other request on the deck. Here bcrypt,
once it has started, waits until another coroutine (or request) on the same
loop releases it: that only works when the hashing has left the loop. If it
hasn't, the hold times out and the test fails, rather than hanging.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import bcrypt
import httpx
import pytest
from fastapi import FastAPI

from captain_claw.flight_deck import admin_routes, auth_routes
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck.auth import get_current_user, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB

HOLD_SECONDS = 3


def _cheap_hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=4)).decode()


class Gate:
    """``started`` is set once the held bcrypt call is running; it then waits
    for ``released``, which only the event loop sets."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.released = threading.Event()

    async def release_once_started(self) -> None:
        """Other work on the loop: it can only see bcrypt running, and let it
        go, if bcrypt isn't holding the loop itself."""
        for _ in range(HOLD_SECONDS * 200):
            if self.started.is_set():
                break
            await asyncio.sleep(0.005)
        self.released.set()


def _hold(monkeypatch, name: str) -> Gate:
    """Make ``bcrypt.<name>`` wait, once called, until the gate is released."""
    gate = Gate()
    real = getattr(bcrypt, name)

    def held(*args):
        gate.started.set()
        assert gate.released.wait(HOLD_SECONDS), "bcrypt ran on the event loop and blocked it"
        return real(*args)

    monkeypatch.setattr(fd_auth.bcrypt, name, held)
    return gate


async def _gather_in_order(*coros):
    """Run *coros* together; return their results and the order they finished in."""
    finished: list[int] = []

    async def track(i, coro):
        result = await coro
        finished.append(i)
        return result

    results = await asyncio.gather(*(track(i, c) for i, c in enumerate(coros)))
    return results, finished


# ── The wrappers ─────────────────────────────────────────────────────


async def test_verify_leaves_the_loop_free(monkeypatch):
    hashed = _cheap_hash("pw-123456")
    gate = _hold(monkeypatch, "checkpw")

    (ok, _), finished = await _gather_in_order(
        fd_auth.verify_password_async("pw-123456", hashed), gate.release_once_started())
    assert ok is True
    assert finished == [1, 0]


async def test_hash_leaves_the_loop_free(monkeypatch):
    real_gensalt = bcrypt.gensalt
    monkeypatch.setattr(fd_auth.bcrypt, "gensalt", lambda: real_gensalt(rounds=4))
    gate = _hold(monkeypatch, "hashpw")

    (hashed, _), finished = await _gather_in_order(
        fd_auth.hash_password_async("pw-123456"), gate.release_once_started())
    assert fd_auth.verify_password("pw-123456", hashed)
    assert finished == [1, 0]


async def test_sync_versions_still_work():
    hashed = fd_auth.hash_password("pw-123456")
    assert fd_auth.verify_password("pw-123456", hashed)
    assert not fd_auth.verify_password("wrong", hashed)


# ── Through the routes ───────────────────────────────────────────────


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch):
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    member = await db.create_user("member@example.com", _cheap_hash("member-pass"), "Member", "user")
    try:
        yield SimpleNamespace(db=db, member=member)
    finally:
        await db.close()
        fd_auth._db = prev


def _app(gate: Gate) -> FastAPI:
    """The real auth and admin routes, plus a trivial route standing in for
    any other request on the deck (a member's chat, say)."""
    app = FastAPI()
    app.include_router(auth_routes.router)
    app.include_router(admin_routes.router)
    app.dependency_overrides[get_current_user] = lambda: {"id": "admin-1", "role": "admin"}

    @app.get("/ping")
    async def ping():
        await gate.release_once_started()
        return {"ok": True}

    return app


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 40001)),
                             base_url="http://fd.test")


async def test_another_request_finishes_while_a_login_is_hashing(deck, monkeypatch):
    gate = _hold(monkeypatch, "checkpw")
    async with _client(_app(gate)) as c:
        (login, ping), finished = await _gather_in_order(
            c.post("/fd/auth/login", json={"email": "member@example.com", "password": "member-pass"}),
            c.get("/ping"),
        )
    assert ping.status_code == 200
    assert login.status_code == 200, login.text
    assert finished == [1, 0]


async def test_another_request_finishes_while_an_account_is_made(deck, monkeypatch):
    real_gensalt = bcrypt.gensalt
    monkeypatch.setattr(fd_auth.bcrypt, "gensalt", lambda: real_gensalt(rounds=4))
    gate = _hold(monkeypatch, "hashpw")
    async with _client(_app(gate)) as c:
        (made, ping), finished = await _gather_in_order(
            c.post("/fd/admin/users", json={
                "email": "new.member@example.com", "password": "new-pass-1",
                "display_name": "New Member", "role": "user",
            }),
            c.get("/ping"),
        )
    assert ping.status_code == 200
    assert made.status_code == 201, made.text
    assert finished == [1, 0]
    row = await deck.db.get_user_by_email("new.member@example.com")
    assert fd_auth.verify_password("new-pass-1", row["password_hash"])
