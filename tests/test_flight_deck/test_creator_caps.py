"""Deck-wide caps for creators (creator_caps.py): what all creators who
aren't admins may spend or hold together.

* their own tokens a day: once reached, every creator's own turns and
  scheduled runs wait (blocked "deck", a refusal worded for them); admins'
  spend doesn't count and admins aren't held; nor are people who aren't
  creators under "selected", nor anyone with creators mode off;
* their training tokens a day: training waits, and its refusals say it's the
  deck's, not their own allowance;
* their agents on the deck: a creator can't start one more; admins can;
* 0 means no cap; the Settings page shows today's counts; admins hear about
  a reached cap once a day.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from captain_claw.flight_deck import admin_routes, creator_caps, usage_quota
from captain_claw.flight_deck.auth import get_current_user, hash_password, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB


@pytest.fixture(autouse=True)
def _auth_on(monkeypatch):
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setattr(usage_quota, "STANDALONE_MODE", False)
    monkeypatch.setenv("FD_USAGE_FINISH_MINUTES", "0")
    creator_caps._TOLD.clear()


@pytest.fixture
async def deck(tmp_path: Path):
    from captain_claw.flight_deck import auth as fd_auth

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    users = {
        "admin": await db.create_user("boss@example.com", hash_password("x" * 8), "Boss", "admin"),
        "a": await db.create_user("a@example.com", hash_password("x" * 8), "A", "user",
                                  metadata={"creator": True}),
        "b": await db.create_user("b@example.com", hash_password("x" * 8), "B", "user",
                                  metadata={"creator": True}),
        "plain": await db.create_user("p@example.com", hash_password("x" * 8), "P", "user"),
    }
    rows = {k: await db.get_user_by_id(u["id"]) for k, u in users.items()}
    try:
        yield db, rows
    finally:
        await db.close()
        fd_auth._db = prev


async def _config(db, **values) -> None:
    raw = await db.get_system_setting("fd:system-config")
    stored = json.loads(raw) if raw else {}
    stored.update(values)
    await db.set_system_setting("fd:system-config", json.dumps(stored))


async def _spend(db, user: dict, tokens: int) -> None:
    await db.add_daily_usage(user["id"], usage_quota.today(), tokens=tokens)


# ── Their own tokens ──


async def test_own_tokens_cap_holds_every_creator(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_own_tokens_per_day=1000)
    await _spend(db, u["a"], 600)
    st = await usage_quota.status(db, u["b"])
    assert st["blocked"] is None
    await _spend(db, u["b"], 400)
    for who in ("a", "b", "plain"):  # "all": everyone who isn't an admin is a creator
        st = await usage_quota.status(db, u[who])
        assert st["blocked"] == "deck", who
        text = usage_quota.limit_text(st)
        assert "all of you together" in text and "midnight UTC" in text
        assert "public pages keep answering" in text
        assert (await usage_quota.automation_blocked(u[who]["id"]))["blocked"] == "deck"
    assert (await usage_quota.status(db, u["admin"]))["blocked"] is None
    # A message is refused, with that text.
    ok, st = await usage_quota.admit_message(u["a"], "hello")
    assert not ok and st["blocked"] == "deck"


async def test_admins_spend_doesnt_count(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_own_tokens_per_day=1000)
    await _spend(db, u["admin"], 5000)
    assert (await usage_quota.status(db, u["a"]))["blocked"] is None


async def test_selected_counts_and_holds_only_creators(deck):
    db, u = deck
    await _config(db, creators_mode="selected", creators_own_tokens_per_day=1000)
    await _spend(db, u["plain"], 5000)  # not a creator: neither counted nor held
    assert (await usage_quota.status(db, u["a"]))["blocked"] is None
    await _spend(db, u["a"], 1000)
    assert (await usage_quota.status(db, u["b"]))["blocked"] == "deck"
    assert (await usage_quota.status(db, u["plain"]))["blocked"] is None


async def test_no_cap_and_mode_off(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_own_tokens_per_day=0)
    await _spend(db, u["a"], 10_000_000)
    assert (await usage_quota.status(db, u["b"]))["blocked"] is None
    await _config(db, creators_mode="off", creators_own_tokens_per_day=10)
    assert (await usage_quota.status(db, u["b"]))["blocked"] is None


async def test_own_keys_spend_doesnt_count(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_own_tokens_per_day=1000)
    await db.add_daily_usage(u["a"]["id"], usage_quota.today(), byok_tokens=50_000)
    assert (await usage_quota.status(db, u["b"]))["blocked"] is None


async def test_a_free_reset_doesnt_lift_the_deck_cap(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_own_tokens_per_day=1000)
    await _spend(db, u["a"], 1000)
    await db.reset_daily_usage(u["a"]["id"], usage_quota.today())
    assert await db.creators_own_tokens(usage_quota.today(), everyone=True) == 1000
    assert (await usage_quota.status(db, u["a"]))["blocked"] == "deck"
    await _spend(db, u["a"], 5)
    await db.reset_daily_usage(u["a"]["id"], usage_quota.today())  # twice: still adds up
    assert await db.creators_own_tokens(usage_quota.today(), everyone=True) == 1005


async def test_free_reset_kept_while_the_deck_cap_holds(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_own_tokens_per_day=1000)
    await db.set_usage_resets(u["a"]["id"], 1)
    await _spend(db, u["b"], 1000)
    await _spend(db, u["a"], 10)
    with pytest.raises(HTTPException) as kept:
        await usage_quota.use_reset(u["a"])
    assert kept.value.status_code == 409 and "kept for another day" in kept.value.detail
    assert await db.get_usage_resets(u["a"]["id"]) == 1


async def test_admins_told_once(deck, monkeypatch):
    db, u = deck
    posts: list[tuple] = []

    async def post_once(user_id, *args, **kw):
        posts.append((user_id, args[1]))

    from captain_claw.flight_deck import line

    monkeypatch.setattr(line, "post_once", post_once)
    await _config(db, creators_mode="all", creators_own_tokens_per_day=10)
    await _spend(db, u["a"], 10)
    await usage_quota.status(db, u["a"])
    await usage_quota.status(db, u["b"])
    assert posts == [(u["admin"]["id"], "Creators reached the deck's daily AI for their own agents")]


# ── Training ──


async def test_training_cap(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_training_tokens_per_day=500)
    await db.add_training_usage(u["a"]["id"], usage_quota.today(), tokens=300)
    assert (await usage_quota.training_status(db, u["b"]))["blocked"] is False
    await db.add_training_usage(u["b"]["id"], usage_quota.today(), tokens=200)
    st = await usage_quota.training_status(db, u["b"])
    assert st["blocked"] is True and st["deck"] is True
    assert "all its creators" in st["message"]
    assert await usage_quota.training_blocked(u["a"]["id"]) is not None
    assert await usage_quota.training_spent_lead(u["a"]["id"]) == usage_quota.TRAINING_DECK_TEXT
    assert (await usage_quota.training_status(db, u["admin"]))["blocked"] is False
    # Their own chat isn't touched by the training cap.
    assert (await usage_quota.status(db, u["a"]))["blocked"] is None


async def test_own_training_allowance_reads_as_theirs(deck, monkeypatch):
    db, u = deck
    from captain_claw.flight_deck import rate_limiter

    real = rate_limiter.get_user_limits
    monkeypatch.setattr(usage_quota, "get_user_limits",
                        lambda user: {**real(user), "training_tokens_per_day": 100})
    await db.add_training_usage(u["a"]["id"], usage_quota.today(), tokens=100)
    st = await usage_quota.training_status(db, u["a"])
    assert st["blocked"] is True and st["deck"] is False
    assert await usage_quota.training_spent_lead(u["a"]["id"]) == usage_quota.TRAINING_SPENT_TEXT


# ── Agents ──


async def test_agents_cap(deck):
    db, u = deck
    await _config(db, creators_mode="all", creators_max_agents=3)
    # Two creators' agents and two admin agents: the admin's don't count.
    owners = [u["a"]["id"], u["a"]["id"], u["admin"]["id"], u["admin"]["id"]]
    await creator_caps.check_agents(db, u["b"], owners)
    owners.append(u["b"]["id"])  # three: the next one is refused
    with pytest.raises(HTTPException) as refused:
        await creator_caps.check_agents(db, u["b"], owners)
    assert refused.value.status_code == 403
    assert "Remove one of yours" in refused.value.detail
    await creator_caps.check_agents(db, u["admin"], owners)  # admins can
    await _config(db, creators_max_agents=0)
    await creator_caps.check_agents(db, u["b"], owners * 10)


async def test_agents_cap_counts_only_creators_under_selected(deck):
    db, u = deck
    await _config(db, creators_mode="selected", creators_max_agents=2)
    owners = [u["plain"]["id"]] * 5 + [u["a"]["id"]]
    await creator_caps.check_agents(db, u["b"], owners)
    await creator_caps.check_agents(db, u["plain"], owners + [u["b"]["id"]] * 5)  # not a creator


async def test_new_agent_counts_only_while_there_is_a_cap(deck, monkeypatch):
    db, u = deck
    counted: list[int] = []

    def owners():
        counted.append(1)
        return [u["a"]["id"]] * 3

    monkeypatch.setattr(creator_caps, "deck_agent_owners", owners)
    await _config(db, creators_mode="all", creators_max_agents=0)
    await creator_caps.check_new_agent(u["b"])
    assert counted == []  # no cap: the registry and Docker aren't read
    await _config(db, creators_max_agents=3)
    with pytest.raises(HTTPException):
        await creator_caps.check_new_agent(u["b"])
    await creator_caps.check_new_agent(u["admin"])
    assert counted == [1, 1]


# ── Settings ──


def _app(user: dict) -> FastAPI:
    app = FastAPI()
    app.include_router(admin_routes.router)
    app.dependency_overrides[get_current_user] = lambda: user
    return app


async def test_settings_round_trip(deck, monkeypatch):
    db, u = deck
    monkeypatch.setattr(creator_caps, "deck_agent_owners", lambda: [u["a"]["id"], u["admin"]["id"]])
    await _config(db, creators_mode="all")
    await _spend(db, u["a"], 1234)
    await db.add_training_usage(u["b"]["id"], usage_quota.today(), tokens=55)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app(u["admin"])),
                                 base_url="http://fd.test") as c:
        r = await c.put("/fd/admin/config", json={
            "creators_own_tokens_per_day": 2_000_000, "creators_training_tokens_per_day": 300_000,
            "creators_max_agents": 50})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["creators_own_tokens_per_day"] == 2_000_000
        assert body["creators_training_tokens_per_day"] == 300_000
        assert body["creators_max_agents"] == 50
        assert body["creators_own_tokens_today"] == 1234
        assert body["creators_training_tokens_today"] == 55
        assert body["creators_agents_now"] == 1
        r = await c.put("/fd/admin/config", json={"creators_max_agents": -1})
        assert r.status_code == 422
    stored = json.loads(await db.get_system_setting("fd:system-config"))
    assert "creators_own_tokens_today" not in stored and "creators_agents_now" not in stored
