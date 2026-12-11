"""Public agents, P1 (docs/public-agents-plan.md): the backend core.

Pinned here:

* codes: format, what a visitor may type, the stored hash, sealing; the
  cleaners for slugs, names, limits, expiry and the page's look;
* the owner's routes: admins only while creators mode is off, team XOR public both ways (and in the DB),
  addresses, the page settings, codes (made, listed again with their code,
  changed, revoked, restored, deleted, exported), pause and unpublish;
* guests are never people on the deck: hidden from the share roster, the
  admin users list, counts, "everyone" and an agent's member list; no deck
  route, sign-in or refresh accepts them;
* the visitor's routes: the page (never the owner, ref, port or token),
  redeem (rate-limited), the refresh cookie, sign-out, the name;
* who pays: a code's limits, the agent's caps, its owner's allowance; tokens
  count for the guest and the owner; a guest's grant reaches only the usage
  report;
* the socket: the member socket with the visitor's name and a visitor's
  profile, a public grant per turn, every refusal, and revoke / pause /
  unpublish / expiry closing it.

The deck is ``test_agent_sharing``'s (real FlightDeckDB and process registry in
tmp dirs, a fake agent on an ephemeral port), with its helper agent owned by
the admin: only admins may make agents public.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import io
import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import creators
from captain_claw.flight_deck import fd_crypto, server, usage_quota
from captain_claw.flight_deck import public_agent_routes as par
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import speaker_grants as sg
from captain_claw.flight_deck.auth import create_access_token, create_public_token, set_auth_db
from captain_claw.flight_deck.db import AgentIsPublic, AgentIsShared, FlightDeckDB
from test_flight_deck.test_agent_sharing import (
    ADMIN,
    HELPER_TOK,
    HTTP_FD,
    MEMBER,
    OTHER,
    OWNER,
    REF,
    WS_FD,
    FakeAgent,
    _add_users,
    _client,
    _expect_close,
    _hdr,
    _patch_deck,
    _recv,
    _recv_json,
)

CODE_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$")
SLEEPY_REF = "process:sleepy:4444444444444444"   # OWNER's (a user, not an admin)
SLUG = "helper"


def _public_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pa, "PUBLIC_ENABLED", True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "fd-data.key"))
    monkeypatch.setenv("FD_COOKIE_SECURE", "false")
    monkeypatch.setenv("FD_USAGE_FINISH_MINUTES", "0")
    monkeypatch.setattr(fd_crypto, "_fernet", None)
    for name in ("_redeem_net", "_redeem_hourly", "_redeem_page",
                 "_start_hourly", "_start_daily", "_start_page", "_listing"):
        monkeypatch.setattr(par, name, None)
    sg._reset_for_tests()
    # Only admins may make their agents public: the helper is the admin's.
    reg = server._load_process_registry()
    reg["helper"]["owner"] = ADMIN
    server._save_process_registry(reg)


@pytest.fixture
async def pdeck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    await _add_users(db)
    env = _patch_deck(tmp_path, monkeypatch, 24987)
    _public_env(tmp_path, monkeypatch)
    env.db = db
    try:
        yield env
    finally:
        sg._reset_for_tests()
        await db.close()
        fd_auth._db = prev


def _agent_client() -> httpx.AsyncClient:
    """An agent's view of FD: loopback, no Origin / Sec-Fetch-*."""
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app, client=("127.0.0.1", 50123)),
        base_url="http://fd.test")


async def _publish(c: httpx.AsyncClient, **kw) -> dict:
    r = await c.put("/fd/public-agents", json={"ref": REF, "on": True, **kw}, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()


async def _set(c: httpx.AsyncClient, **kw) -> httpx.Response:
    return await c.put("/fd/public-agents", json={"ref": REF, **kw}, headers=_hdr(ADMIN))


async def _codes(c: httpx.AsyncClient, count: int = 1, **kw) -> list[dict]:
    r = await c.post("/fd/public-agents/codes", json={"ref": REF, "count": count, **kw},
                     headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()["codes"]


async def _state(c: httpx.AsyncClient) -> dict:
    r = await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()


async def _redeem(c: httpx.AsyncClient, code: str, slug: str = SLUG, **kw) -> httpx.Response:
    return await c.post(f"/fd/public/a/{slug}/redeem", json={"code": code, **kw})


async def _guest_token(c: httpx.AsyncClient, code: str) -> str:
    r = await _redeem(c, code, remember=False)
    assert r.status_code == 200, r.text
    return r.json()["token"]


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _guest_id(db, code_id: str) -> str:
    return (await db.get_public_code(code_id))["user_id"]


# ── Unit: codes and cleaners ──────────────────────────────────────────────


class TestCodes:
    def test_format(self):
        codes = {pa.new_code() for _ in range(200)}
        assert len(codes) == 200
        assert all(CODE_RE.fullmatch(c) for c in codes)

    def test_what_a_visitor_may_type(self):
        code = pa.new_code()
        assert pa.normalize_code(code) == code
        assert pa.normalize_code(code.lower().replace("-", " ")) == code
        assert pa.normalize_code(" " + code.replace("-", "") + "\n") == code
        assert pa.normalize_code("0O1I-L234-5678") == "0011-1234-5678"
        assert pa.normalize_code("uuuu-0000-0000") == "VVVV-0000-0000"

    @pytest.mark.parametrize("value", ["", "ABCD-EFGH", "ABCD-EFGH-JKMN-P", "ABCD-EFGH-JK!N",
                                       None, 123, ["ABCD-EFGH-JKMN"], "A" * 65])
    def test_not_a_code(self, value):
        assert pa.normalize_code(value) is None

    def test_hash_is_domain_separated(self):
        import hashlib

        code = pa.new_code()
        assert pa.code_hash(code) == pa.code_hash(code)
        assert pa.code_hash(code) != hashlib.sha256(code.encode()).hexdigest()
        assert len(pa.code_hash(code)) == 64

    def test_seal_round_trip(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "k"))
        monkeypatch.setattr(fd_crypto, "_fernet", None)
        code = pa.new_code()
        sealed = pa.seal_code(code)
        assert sealed and code not in sealed
        assert pa.open_code(sealed) == code
        assert pa.open_code("") == "" and pa.open_code("garbage") == ""


class TestCleaners:
    @pytest.mark.parametrize("value,want", [("helper", "helper"), (" My-Agent2 ", "my-agent2"),
                                            ("a", "a"), ("a" * 48, "a" * 48)])
    def test_slug_ok(self, value, want):
        assert pa.clean_slug(value) == want

    @pytest.mark.parametrize("value", ["", "-a", "a-", "a--b", "a_b", "a b", "a" * 49, "fd",
                                       "api", "assets", None, 3, "ä"])
    def test_slug_refused(self, value):
        with pytest.raises(ValueError):
            pa.clean_slug(value)

    def test_suggest_slug(self):
        assert pa.suggest_slug("Helper") == "helper"
        assert pa.suggest_slug("  Ask Ana!  ") == "ask-ana"
        assert pa.suggest_slug("¿¿") == "agent"

    def test_name(self):
        assert pa.clean_name("  Ana   Horvat ") == "Ana Horvat"
        assert pa.clean_name("Ana\nHorvat‮") == "Ana Horvat"
        for bad in ("", "   ", "​", None, 5, "x" * (pa.NAME_MAX + 1)):
            with pytest.raises(ValueError):
                pa.clean_name(bad)

    def test_limits(self):
        assert pa.clean_limit(None, 7) == 7
        assert pa.clean_limit(0, 7) == 0
        for bad in (-1, True, 1.5, "10", pa.MAX_LIMIT + 1):
            with pytest.raises(ValueError):
                pa.clean_limit(bad, 7)

    def test_expiry(self):
        assert pa.clean_expiry(None) == "" and pa.clean_expiry("") == ""
        soon = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        assert not pa.expired(pa.clean_expiry(soon))
        for bad in ("2020-01-01T00:00:00Z", "tomorrow", 5,
                    (datetime.now(UTC) + timedelta(days=400)).isoformat()):
            with pytest.raises(ValueError):
                pa.clean_expiry(bad)
        assert pa.expired("not a date")  # fails closed

    def test_settings(self):
        out = pa.clean_settings({"title": " Ask\nAna ", "starters": ["a", " ", "b"],
                                 "accent": "#ABCDEF", "theme": "dark"})
        assert out == {"title": "Ask Ana", "starters": ["a", "b"], "accent": "#abcdef",
                       "theme": "dark"}
        assert pa.clean_settings({"tagline": "t"}, base=out)["title"] == "Ask Ana"
        for bad in ({"accent": "red"}, {"theme": "neon"}, {"starters": ["1"] * 5},
                    {"welcome": "x" * 2001}, "nope"):
            with pytest.raises(ValueError):
                pa.clean_settings(bad)


# ── Owner routes ──────────────────────────────────────────────────────────


class TestFlag:
    async def test_off(self, pdeck, monkeypatch):
        monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
        async with _client() as c:
            r = await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 400
            r = await c.get(f"/fd/public/a/{SLUG}")
            assert r.status_code == 404 and r.json()["detail"]["code"] == "off"
            r = await _redeem(c, pa.new_code())
            assert r.status_code == 404
            r = await c.get(f"/a/{SLUG}")
            assert r.status_code == 404

    async def test_needs_agent_sharing(self, pdeck, monkeypatch):
        monkeypatch.setattr(sharing, "SHARING_ENABLED", False)
        assert not pa.public_active()


class TestPublish:
    async def test_admins_only(self, pdeck):
        # Creators mode is off by default: only admins publish (test_creators).
        async with _client() as c:
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": True},
                            headers=_hdr(OWNER))
            assert r.status_code == 403 and r.json()["detail"] == creators.NOT_CREATOR_DETAIL
            # An admin can't publish someone else's agent either.
            r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": True},
                            headers=_hdr(ADMIN))
            assert r.status_code == 404

    async def test_publish_and_state(self, pdeck):
        async with _client() as c:
            st = await _state(c)
            assert st["public"] is None and st["suggested_slug"] == SLUG and st["codes"] == []
            st = await _publish(c)
            assert st["public"]["slug"] == SLUG and st["public"]["path"] == "/a/helper"
            assert st["public"]["paused"] is False
            assert st["team"] == {"members": 0, "everyone": False}
            assert (await _state(c))["public"] == st["public"]
            # Publishing again changes nothing.
            assert (await _publish(c))["public"]["slug"] == SLUG

    async def test_refused_while_shared_with_the_team(self, pdeck):
        await pdeck.db.create_share("agent", REF, ADMIN, MEMBER, "view")
        async with _client() as c:
            r = await _set(c, on=True)
            assert r.status_code == 409 and r.json()["detail"] == par.SHARED_DETAIL
            await pdeck.db.delete_share("agent", REF, ADMIN, MEMBER)
            await pdeck.db.share_agent_with_everyone(REF, ADMIN)
            r = await _set(c, on=True)
            assert r.status_code == 409
        with pytest.raises(AgentIsShared):
            await pdeck.db.publish_agent(REF, ADMIN, SLUG)

    async def test_team_sharing_refused_while_public(self, pdeck):
        async with _client() as c:
            await _publish(c)
            r = await c.post("/fd/shares", json={"resource_type": "agent", "resource_id": REF,
                                                 "grantee_id": MEMBER}, headers=_hdr(ADMIN))
            assert r.status_code == 409
            r = await c.put("/fd/shares/everyone", json={"resource_type": "agent",
                                                         "resource_id": REF, "on": True},
                            headers=_hdr(ADMIN))
            assert r.status_code == 409
            with pytest.raises(AgentIsPublic):
                await pdeck.db.create_share("agent", REF, ADMIN, MEMBER, "view")
            with pytest.raises(AgentIsPublic):
                await pdeck.db.share_agent_with_everyone(REF, ADMIN)
            # Private again: the team may have it.
            r = await _set(c, on=False)
            assert r.status_code == 200 and r.json()["public"] is None
            await pdeck.db.create_share("agent", REF, ADMIN, MEMBER, "view")

    async def test_address(self, pdeck):
        # Another agent already has "helper".
        await pdeck.db.publish_agent("process:other:" + "9" * 16, OTHER, SLUG)
        async with _client() as c:
            st = await _publish(c)
            assert st["public"]["slug"] == "helper-2"
            r = await _set(c, slug=SLUG)
            assert r.status_code == 409 and r.json()["detail"] == par.SLUG_TAKEN_DETAIL
            for bad in ("fd", "Bad Slug", "a--b"):
                r = await _set(c, slug=bad)
                assert r.status_code == 400
            r = await _set(c, slug="ask-ana")
            assert r.status_code == 200 and r.json()["public"]["slug"] == "ask-ana"
            assert (await c.get("/fd/public/a/helper-2")).status_code == 404
            assert (await c.get("/fd/public/a/ask-ana")).status_code == 200

    async def test_settings_and_page(self, pdeck):
        async with _client() as c:
            await _publish(c, settings={"title": "Ask Ana", "tagline": "Bridges, explained",
                                        "welcome": "Hi!", "starters": ["What is a truss?"],
                                        "accent": "#112233", "theme": "light"})
            r = await c.get(f"/fd/public/a/{SLUG}")
            assert r.status_code == 200
            page = r.json()
            assert page == {"slug": SLUG, "title": "Ask Ana", "tagline": "Bridges, explained",
                            "welcome": "Hi!", "starters": ["What is a truss?"],
                            "accent": "#112233", "picture": None, "theme": "light", "disclaimer": "",
                            "status": "open", "files": True, "auto": False, "schedules": True,
                            "mcp": "", "made_by": None, "trusted": True,  # an admin's page: the deck's own
                            "powered_by": True, "telegram": "",
                            "checkins": False,  # off until the owner turns them on
                            "share": True,  # the Share button: on until the owner turns it off
                            "paused_message": "",  # only while its owner pauses it
                            "voice": {"on": False, "language": "en"}}  # off until the owner turns it on
            for secret in (HELPER_TOK, REF, ADMIN, "24987"):
                assert secret not in r.text
            # Only the keys sent change.
            r = await _set(c, settings={"tagline": "New"})
            assert r.json()["public"]["settings"]["title"] == "Ask Ana"
            r = await _set(c, settings={"accent": "red"})
            assert r.status_code == 400
            r = await _set(c, daily_message_cap=-1)
            assert r.status_code == 400

    async def test_share_button(self, pdeck):
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["share"] is True
            r = await _set(c, settings={"share": False})
            assert r.status_code == 200 and r.json()["public"]["settings"]["share"] is False
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["share"] is False
            # Other settings keep it as it is.
            await _set(c, settings={"tagline": "New"})
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["share"] is False
            await _set(c, settings={"share": True})
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["share"] is True

    async def test_paused_message(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = await _guest_token(c, code["code"])
            r = await _set(c, settings={"paused_message": "  Back on Monday.  \n\nThanks for waiting!  "})
            said = "Back on Monday.\n\nThanks for waiting!"
            assert r.status_code == 200 and r.json()["public"]["settings"]["paused_message"] == said
            # Open: the page doesn't carry it.
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["paused_message"] == ""
            await _set(c, paused=True)
            page = (await c.get(f"/fd/public/a/{SLUG}")).json()
            assert page["status"] == "paused" and page["paused_message"] == said
            # Every refusal says it: a code typed now, and a visitor already in.
            r = await _redeem(c, code["code"])
            assert r.status_code == 503 and r.json()["detail"] == {"code": "paused", "message": said}
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 503 and r.json()["detail"]["message"] == said
            # Too long: refused, the saved one kept.
            r = await _set(c, settings={"paused_message": "x" * 301})
            assert r.status_code == 400
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["paused_message"] == said
            # Emptied: the standard words again.
            await _set(c, settings={"paused_message": ""})
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["paused_message"] == ""
            assert (await _redeem(c, code["code"])).json()["detail"]["message"] == pa.PAUSED_REASON
            await _set(c, paused=False, settings={"paused_message": said})
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["paused_message"] == ""
            assert (await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).status_code == 200

    def test_paused_message_is_the_owners_only(self):
        settings = json.dumps({"paused_message": "Back on Monday."})
        assert pa.paused_message({"paused": 1, "held": "", "settings": settings}) == "Back on Monday."
        # The deck holds the page (creators.py): its own words, not the owner's.
        assert pa.paused_message({"paused": 1, "held": "not_creator", "settings": settings}) == ""
        assert pa.paused_reason({"paused": 0, "held": "not_creator", "settings": settings}) == pa.PAUSED_REASON
        assert pa.paused_message({"paused": 0, "held": "", "settings": settings}) == ""
        assert pa.paused_reason({"paused": 1, "held": "", "settings": "{}"}) == pa.PAUSED_REASON

    def test_close_reason_fits_a_close_frame(self):
        from captain_claw.flight_deck.agent_sharing_routes import close_reason

        assert close_reason("Access removed") == "Access removed"
        assert close_reason("") == ""
        assert close_reason("a" * 123) == "a" * 123
        cut = close_reason("ž" * 100)  # 200 bytes: never cut inside a character
        assert len(cut.encode()) <= 123 and cut == "ž" * 60 + "…"

    async def test_page_status(self, pdeck):
        async with _client() as c:
            await _publish(c)
            pdeck.running.discard("helper")
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["status"] == "asleep"
            pdeck.running.add("helper")
            await _set(c, paused=True)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["status"] == "paused"
            await _set(c, paused=False)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["status"] == "open"
            # The agent changed hands: the page is gone.
            reg = server._load_process_registry()
            reg["helper"]["owner"] = OTHER
            server._save_process_registry(reg)
            assert (await c.get(f"/fd/public/a/{SLUG}")).status_code == 404
            assert (await c.get("/fd/public/a/no-such-page")).status_code == 404

    async def test_needs_public_first(self, pdeck):
        async with _client() as c:
            r = await c.post("/fd/public-agents/codes", json={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 409
            r = await _set(c, paused=True)
            assert r.status_code == 409


class TestCodeRoutes:
    async def test_make_and_list_again(self, pdeck):
        async with _client() as c:
            await _publish(c)
            made = await _codes(c, 3, label="Class")
            assert [m["label"] for m in made] == ["Class 1", "Class 2", "Class 3"]
            assert all(CODE_RE.fullmatch(m["code"]) for m in made)
            assert all(m["link"] == f"/a/{SLUG}#c={m['code']}" for m in made)
            st = await _state(c)
            assert {x["code"] for x in st["codes"]} == {m["code"] for m in made}
            one = st["codes"][0]
            assert one["status"] == "active" and one["name"] == ""
            assert one["messages_per_day"] == pa.DEFAULT_MESSAGES_PER_DAY
            assert one["tokens_per_day"] == pa.DEFAULT_TOKENS_PER_DAY
            assert one["messages_today"] == 0
            # Only the hash and the sealed code are stored.
            rows = await pdeck.db._db.execute_fetchall("SELECT code_hash, code_enc FROM public_codes")
            stored = " ".join(str(v) for r in rows for v in tuple(r))
            assert not any(m["code"] in stored for m in made)

    @pytest.mark.parametrize("count", [0, 501, True, "3", 1.5])
    async def test_count_refused(self, pdeck, count):
        async with _client() as c:
            await _publish(c)
            r = await c.post("/fd/public-agents/codes", json={"ref": REF, "count": count},
                             headers=_hdr(ADMIN))
            assert r.status_code == 400

    async def test_cap_per_agent(self, pdeck, monkeypatch):
        monkeypatch.setattr(pa, "MAX_CODES_PER_AGENT", 3)
        async with _client() as c:
            await _publish(c)
            await _codes(c, 2)
            r = await c.post("/fd/public-agents/codes", json={"ref": REF, "count": 2},
                             headers=_hdr(ADMIN))
            assert r.status_code == 400
            assert len((await _state(c))["codes"]) == 2

    async def test_change_revoke_restore_delete(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            cid = code["id"]
            r = await c.patch(f"/fd/public-agents/codes/{cid}",
                              json={"label": "Ana", "messages_per_day": 5}, headers=_hdr(ADMIN))
            assert r.status_code == 200
            assert (r.json()["label"], r.json()["messages_per_day"]) == ("Ana", 5)
            assert r.json()["code"] == code["code"]
            r = await c.patch(f"/fd/public-agents/codes/{cid}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.json()["status"] == "revoked"
            r = await _redeem(c, code["code"])
            assert r.status_code == 403 and r.json()["detail"]["code"] == "revoked"
            r = await c.patch(f"/fd/public-agents/codes/{cid}", json={"active": True},
                              headers=_hdr(ADMIN))
            assert r.json()["status"] == "active"
            assert (await _redeem(c, code["code"])).status_code == 200
            guest = await _guest_id(pdeck.db, cid)
            r = await c.delete(f"/fd/public-agents/codes/{cid}", headers=_hdr(ADMIN))
            assert r.json() == {"ok": True}
            assert await pdeck.db.get_user_by_id(guest) is None
            assert await pdeck.db.get_public_code(cid) is None
            assert (await _redeem(c, code["code"])).status_code == 401

    async def test_others_codes_are_not_found(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            await pdeck.db._db.execute("UPDATE users SET role = 'admin' WHERE id = ?", (OTHER,))
            await pdeck.db._db.commit()
            r = await c.delete(f"/fd/public-agents/codes/{code['id']}", headers=_hdr(OTHER))
            assert r.status_code == 404
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                              headers=_hdr(OTHER))
            assert r.status_code == 404

    async def test_expired(self, pdeck):
        async with _client() as c:
            await _publish(c)
            soon = (datetime.now(UTC) + timedelta(days=2)).isoformat()
            (code,) = await _codes(c, expires_at=soon)
            assert (await _redeem(c, code["code"])).status_code == 200
            past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
            await pdeck.db._db.execute("UPDATE public_codes SET expires_at = ?", (past,))
            await pdeck.db._db.commit()
            r = await _redeem(c, code["code"])
            assert r.status_code == 403 and r.json()["detail"]["code"] == "expired"
            assert (await _state(c))["codes"][0]["status"] == "expired"

    async def test_export(self, pdeck):
        async with _client() as c:
            await _publish(c)
            made = await _codes(c, 2, label="=SUM(A1)")
            r = await c.get("/fd/public-agents/codes/export", params={"ref": REF},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
            lines = r.text.strip().splitlines()
            assert lines[0] == "label,code,link,expires_at"
            assert len(lines) == 3
            assert all(line.startswith("'=SUM(A1)") for line in lines[1:])
            assert {m["code"] for m in made} <= set(re.findall(r"[0-9A-Z]{4}-[0-9A-Z]{4}-[0-9A-Z]{4}",
                                                               r.text))

    async def test_unpublish_revokes_every_code(self, pdeck):
        async with _client() as c:
            await _publish(c)
            made = await _codes(c, 2)
            token = await _guest_token(c, made[0]["code"])
            await _set(c, on=False)
            assert (await _redeem(c, made[1]["code"])).status_code == 404
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 404
            # Public again: the old codes stay revoked, the address is kept.
            st = await _publish(c)
            assert st["public"]["slug"] == SLUG
            assert {x["status"] for x in st["codes"]} == {"revoked"}
            assert (await _redeem(c, made[1]["code"])).status_code == 403


# ── One code, several agents ──────────────────────────────────────────────

SLEEPY_SLUG = "sleepy-desk"


def _second_agent() -> None:
    """The admin's second agent (asleep: a process that isn't running)."""
    reg = server._load_process_registry()
    reg["sleepy"]["owner"] = ADMIN
    server._save_process_registry(reg)


async def _publish_both(c: httpx.AsyncClient) -> None:
    _second_agent()
    await _publish(c, settings={"title": "Ask Ana"})
    r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": True, "slug": SLEEPY_SLUG,
                                               "settings": {"title": "Sleepy desk", "accent": "#0d9488"}},
                    headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text


async def _members(db, ref: str) -> set[str]:
    rows = await db._db.execute_fetchall(
        "SELECT grantee_id FROM resource_shares WHERE resource_type = 'agent' AND resource_id = ?"
        " AND via_public = 1", (ref,))
    return {str(r[0]) for r in rows}


class TestSeveralAgents:
    async def test_code_opens_both_and_the_visitor_sees_both(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c, also=[SLEEPY_REF])
            guest = await _guest_id(pdeck.db, code["id"])
            assert await _members(pdeck.db, REF) == {guest} == await _members(pdeck.db, SLEEPY_REF)
            # Listed on both agents, naming both.
            for ref in (REF, SLEEPY_REF):
                r = await c.get("/fd/public-agents", params={"ref": ref}, headers=_hdr(ADMIN))
                (view,) = r.json()["codes"]
                assert [a["slug"] for a in view["agents"]] == [SLUG, SLEEPY_SLUG]
            # The code works on either page; me lists both, this page's marked.
            for slug, current in ((SLUG, "Ask Ana"), (SLEEPY_SLUG, "Sleepy desk")):
                r = await _redeem(c, code["code"], slug=slug)
                assert r.status_code == 200, r.text
                agents = r.json()["me"]["agents"]
                assert [a["title"] for a in agents] == ["Ask Ana", "Sleepy desk"]
                assert [a["title"] for a in agents if a["current"]] == [current]
                assert {a["status"] for a in agents} <= {"open", "asleep"}
                assert set(agents[0]) == {"slug", "title", "tagline", "accent", "picture", "status",
                                          "current"}

    async def test_a_single_agent_code_lists_just_that_one(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            r = await _redeem(c, code["code"])
            assert [a["slug"] for a in r.json()["me"]["agents"]] == [SLUG]
            assert (await _redeem(c, code["code"], slug=SLEEPY_SLUG)).status_code == 401

    async def test_switch_sets_the_other_pages_cookie(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c, also=[SLEEPY_REF])
            r = await _redeem(c, code["code"], remember=False)
            token = r.json()["token"]
            r = await c.post(f"/fd/public/a/{SLUG}/switch", json={"to": SLEEPY_SLUG},
                             headers=_bearer(token))
            assert r.status_code == 200, r.text
            assert r.json() == {"slug": SLEEPY_SLUG, "path": f"/a/{SLEEPY_SLUG}"}
            cookie = r.headers["set-cookie"]
            assert f"Path=/fd/public/a/{SLEEPY_SLUG}" in cookie
            assert "max-age" not in cookie.lower()  # remembered as this page's session was
            # That page signs in from its cookie, as the same visitor.
            r = await c.post(f"/fd/public/a/{SLEEPY_SLUG}/refresh")
            assert r.status_code == 200, r.text
            claims = fd_auth.decode_public_token(r.json()["token"])
            assert claims["slug"] == SLEEPY_SLUG and claims["ref"] == SLEEPY_REF
            assert claims["sub"] == fd_auth.decode_public_token(token)["sub"]

    async def test_switch_only_to_an_agent_the_code_opens(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            token = (await _redeem(c, code["code"])).json()["token"]
            for to in (SLEEPY_SLUG, "nope", "", None):
                r = await c.post(f"/fd/public/a/{SLUG}/switch", json={"to": to}, headers=_bearer(token))
                assert r.status_code == 404 and r.json()["detail"]["code"] == "gone"
                assert "set-cookie" not in r.headers
            r = await c.post(f"/fd/public/a/{SLUG}/switch", json={"to": SLEEPY_SLUG})
            assert r.status_code == 401

    async def test_owner_sets_the_agents(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)
            guest = await _guest_id(pdeck.db, code["id"])
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}",
                              json={"agents": [REF, SLEEPY_REF]}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert [a["ref"] for a in r.json()["agents"]] == [REF, SLEEPY_REF]
            assert guest in await _members(pdeck.db, SLEEPY_REF)
            # Taking the first one away: the code works on the second only.
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}",
                              json={"agents": [SLEEPY_REF]}, headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["link"].startswith(f"/a/{SLEEPY_SLUG}#c=")
            assert guest not in await _members(pdeck.db, REF)
            assert (await _redeem(c, code["code"])).status_code == 401
            assert (await _redeem(c, code["code"], slug=SLEEPY_SLUG)).status_code == 200
            for bad, status in (([], 400), (["process:nope:0"], 400), ([SLEEPY_REF, ""], 400)):
                r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"agents": bad},
                                  headers=_hdr(ADMIN))
                assert r.status_code == status, (bad, r.text)

    async def test_only_the_owners_public_agents(self, pdeck):
        async with _client() as c:
            _second_agent()
            await _publish(c)
            # Not public yet.
            r = await c.post("/fd/public-agents/codes", json={"ref": REF, "also": [SLEEPY_REF]},
                             headers=_hdr(ADMIN))
            assert r.status_code == 409
            # Someone else's agent.
            r = await c.post("/fd/public-agents/codes",
                             json={"ref": REF, "also": ["process:others:5555555555555555"]},
                             headers=_hdr(ADMIN))
            assert r.status_code in (403, 404)
            assert await pdeck.db.count_public_codes(REF) == {"total": 0, "active": 0, "used": 0}

    async def test_revoke_and_restore_cover_every_agent(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c, also=[SLEEPY_REF])
            guest = await _guest_id(pdeck.db, code["id"])
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["status"] == "revoked"
            assert guest not in await _members(pdeck.db, REF) | await _members(pdeck.db, SLEEPY_REF)
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": True},
                              headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["status"] == "active"
            assert guest in await _members(pdeck.db, REF) & await _members(pdeck.db, SLEEPY_REF)

    async def test_unpublishing_one_keeps_the_code_for_the_other(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            both, only = await _codes(c, 2)
            await c.patch(f"/fd/public-agents/codes/{both['id']}",
                          json={"agents": [REF, SLEEPY_REF]}, headers=_hdr(ADMIN))
            assert (await _set(c, on=False)).status_code == 200  # REF private
            assert (await pdeck.db.get_public_code(both["id"]))["status"] == "active"
            assert (await pdeck.db.get_public_code(only["id"]))["status"] == "revoked"
            r = await _redeem(c, both["code"], slug=SLEEPY_SLUG)
            assert r.status_code == 200
            assert [a["slug"] for a in r.json()["me"]["agents"]] == [SLEEPY_SLUG]
            # Public again: the multi-agent code doesn't open it by itself.
            assert (await _set(c, on=True)).status_code == 200
            assert (await _redeem(c, both["code"])).status_code == 401
            assert pa.code_refs(await pdeck.db.get_public_code(both["id"])) == [SLEEPY_REF]

    async def test_agent_cap_is_the_agent_talked_to(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c, also=[SLEEPY_REF])
            assert (await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "daily_message_cap": 1},
                                headers=_hdr(ADMIN))).status_code == 200
            guest = await pdeck.db.get_user_by_id(await _guest_id(pdeck.db, code["id"]))
            ok, _ = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN, agent_ref=SLEEPY_REF)
            assert ok
            # The sleepy desk's cap is spent; the helper has none.
            ok, st = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN, agent_ref=SLEEPY_REF)
            assert not ok and st["blocked"] == "agent"
            ok, _ = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN, agent_ref=REF)
            assert ok

    async def test_backfill_for_codes_made_before(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
        await pdeck.db._db.execute("DELETE FROM public_code_agents")
        await pdeck.db._db.commit()
        assert pa.code_refs(await pdeck.db.get_public_code(code["id"])) == []
        await pdeck.db.close()
        await pdeck.db.init()  # the next start takes them in
        assert pa.code_refs(await pdeck.db.get_public_code(code["id"])) == [REF]


# ── Guests are never people on the deck ───────────────────────────────────


# ── The owner's dialog and the admin console (P3) ─────────────────────────


async def _make_admin(db, uid: str) -> None:
    await db._db.execute("UPDATE users SET role = 'admin' WHERE id = ?", (uid,))
    await db._db.commit()


async def _team(db, ref: str, owner: str) -> set[str]:
    return {str(r["grantee_id"]) for r in await db.list_agent_members(ref, owner)
            if not r.get("via_public")}


class TestOwnerDialog:
    async def test_take_from_the_team_in_one_action(self, pdeck):
        await pdeck.db.create_share("agent", REF, ADMIN, MEMBER, "view")
        await pdeck.db.share_agent_with_everyone(REF, ADMIN)
        assert {MEMBER, OWNER, OTHER} <= await _team(pdeck.db, REF, ADMIN)
        async with _client() as c:
            r = await _set(c, on=True)
            assert r.status_code == 409  # the plain switch still refuses
            st = await _publish(c, take_from_team=True)
            assert st["public"]["slug"] == SLUG
            assert st["team"] == {"members": 0, "everyone": False}
        assert await _team(pdeck.db, REF, ADMIN) == set()
        for uid in (MEMBER, OWNER, OTHER):
            titles = [n["title"] for n in await pdeck.db.list_notifications(uid)]
            assert any("stopped sharing" in t for t in titles), (uid, titles)

    async def test_take_from_team_is_only_for_going_public(self, pdeck):
        await pdeck.db.create_share("agent", REF, ADMIN, MEMBER, "view")
        async with _client() as c:
            r = await _set(c, on=False, take_from_team=True)
            assert r.status_code == 200
        assert await _team(pdeck.db, REF, ADMIN) == {MEMBER}

    async def test_state_lists_the_other_public_agents_and_the_page(self, pdeck):
        async with _client() as c:
            st = await _state(c)
            assert st["others"] == [] and st["page"]["status"] == ""
            assert st["page"]["limits"]["starters"] == pa.MAX_STARTERS
            assert st["page"]["defaults"]["accent"] == pa.DEFAULT_ACCENT
            assert st["page"]["defaults"]["title"] == st["name"]
            assert st["page"]["files"] is True
            await _publish_both(c)
            st = await _state(c)
            assert st["others"] == [{"ref": SLEEPY_REF, "slug": SLEEPY_SLUG, "title": "Sleepy desk",
                                     "name": st["others"][0]["name"], "paused": False}]
            assert st["page"]["status"] in ("open", "asleep")

    async def test_shared_agents_says_whether_public_agents_are_on(self, pdeck, monkeypatch):
        async with _client() as c:
            r = await c.get("/fd/shared-agents", headers=_hdr(ADMIN))
            assert r.json()["public_agents"] is True
            await _publish(c)
            r = await c.get("/fd/shared-agents", headers=_hdr(ADMIN))
            assert r.json()["mine"][REF]["public"] == {"slug": SLUG, "paused": False}
            monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
            r = await c.get("/fd/shared-agents", headers=_hdr(ADMIN))
            assert r.json()["public_agents"] is False


class TestConsole:
    async def _two_owners(self, c, db) -> None:
        """ADMIN's helper and OWNER's (now an admin) sleepy agent, both public."""
        await _make_admin(db, OWNER)
        await _publish(c, settings={"title": "Ask Ana"})
        r = await c.put("/fd/public-agents", json={"ref": SLEEPY_REF, "on": True, "slug": SLEEPY_SLUG},
                        headers=_hdr(OWNER))
        assert r.status_code == 200, r.text

    async def test_lists_every_public_agent(self, pdeck):
        async with _client() as c:
            await self._two_owners(c, pdeck.db)
            a, b = await _codes(c, 2)
            r = await c.patch(f"/fd/public-agents/codes/{b['id']}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.status_code == 200
            r = await c.get("/fd/public-agents/all", headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            rows = {row["ref"]: row for row in r.json()["agents"]}
            assert set(rows) == {REF, SLEEPY_REF}
            mine, theirs = rows[REF], rows[SLEEPY_REF]
            assert mine["mine"] is True and theirs["mine"] is False
            assert mine["title"] == "Ask Ana" and mine["path"] == "/a/helper"
            assert mine["codes"] == {"total": 2, "active": 1, "used": 0}
            assert mine["owner"]["name"] == "Ada Admin"
            assert theirs["owner"]["id"] == OWNER and theirs["codes"] == {"total": 0, "active": 0, "used": 0}
            assert theirs["status"] in ("open", "asleep", "stopped")
            assert set(mine["today"]) == {"messages", "tokens"}
            # Never the codes themselves.
            assert a["code"] not in r.text
            # Not for people who aren't admins.
            r = await c.get("/fd/public-agents/all", headers=_hdr(MEMBER))
            assert r.status_code == 403

    async def test_pause_resume_and_make_private_anyones(self, pdeck):
        async with _client() as c:
            await self._two_owners(c, pdeck.db)
            put = functools.partial(c.put, "/fd/public-agents/admin", headers=_hdr(ADMIN))
            r = await put(json={"ref": SLEEPY_REF, "paused": True})
            assert r.status_code == 200, r.text
            row = next(x for x in r.json()["agents"] if x["ref"] == SLEEPY_REF)
            assert row["paused"] is True and row["status"] == "paused"
            titles = [n["title"] for n in await pdeck.db.list_notifications(OWNER)]
            assert any("paused the public page" in t for t in titles), titles
            r = await put(json={"ref": SLEEPY_REF, "paused": False})
            assert next(x for x in r.json()["agents"] if x["ref"] == SLEEPY_REF)["paused"] is False
            # Making it public is the owner's call; nothing to change is refused.
            assert (await put(json={"ref": SLEEPY_REF, "on": True})).status_code == 400
            assert (await put(json={"ref": SLEEPY_REF})).status_code == 400
            r = await put(json={"ref": SLEEPY_REF, "on": False})
            assert [x["ref"] for x in r.json()["agents"]] == [REF]
            assert not (await pdeck.db.get_public_agent(SLEEPY_REF))["enabled"]
            assert (await put(json={"ref": SLEEPY_REF, "on": False})).status_code == 404
            # The admin's own: no bell for themselves.
            before = len(await pdeck.db.list_notifications(ADMIN))
            assert (await put(json={"ref": REF, "paused": True})).status_code == 200
            assert len(await pdeck.db.list_notifications(ADMIN)) == before
            r = await c.put("/fd/public-agents/admin", json={"ref": REF, "paused": False},
                            headers=_hdr(MEMBER))
            assert r.status_code == 403


class TestGuestsHidden:
    async def test_rosters_counts_and_everyone(self, pdeck):
        async with _client() as c:
            await _publish(c)
            made = await _codes(c, 3)
            guests = {await _guest_id(pdeck.db, m["id"]) for m in made}
            r = await c.get("/fd/shares/users", headers=_hdr(OWNER))
            assert not guests & {u["id"] for u in r.json()["users"]}
            r = await c.get("/fd/admin/users", headers=_hdr(ADMIN))
            assert r.status_code == 200
            body = r.json()
            assert not guests & {u["id"] for u in body["users"]} and body["total"] == 4
            assert await pdeck.db.count_users() == 4
            everyone = await pdeck.db.list_users(limit=100, include_guests=True)
            assert guests <= {u["id"] for u in everyone}
            # The owner's share list shows no guest (they are the codes).
            r = await c.get("/fd/shares", params={"resource_type": "agent", "resource_id": REF},
                            headers=_hdr(ADMIN))
            assert r.json()["shares"] == []
            # "Everyone on this deck" for another agent never adds a guest.
            added = await pdeck.db.share_agent_with_everyone(SLEEPY_REF, OWNER)
            assert not guests & set(added)
            # And no team member can share with a guest.
            r = await c.post("/fd/shares", json={"resource_type": "agent",
                                                 "resource_id": SLEEPY_REF,
                                                 "grantee_id": next(iter(guests))},
                             headers=_hdr(OWNER))
            assert r.status_code == 404

    async def test_never_on_the_agents_roster(self, pdeck):
        from captain_claw.flight_deck import shared_usage

        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = await _guest_token(c, code["code"])
            await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "Ana"}, headers=_bearer(token))
        rec = sharing.resolve_agent_record(REF)
        members, _ = await shared_usage.roster(pdeck.db, rec)
        assert members == []
        assert await shared_usage.compose_members_file(pdeck.db, rec) == ""

    async def test_the_owners_agent_is_told_about_its_page(self, pdeck):
        """public_visitors.md: the page and its codes for the owner's turns,
        no daily numbers (the block is in the prompt's cached part), gone
        once the agent is private."""
        rec = sharing.resolve_agent_record(REF)
        assert await pa.compose_visitors_file(pdeck.db, rec) == ""
        async with _client() as c:
            await _publish(c, settings={"title": "Harbor Tax Desk"})
            text = await pa.compose_visitors_file(pdeck.db, rec)
            assert text.startswith(pa.VISITORS_HEADING + "\n")
            assert "“Harbor Tax Desk”, at /a/helper" in text
            assert "no access codes are active yet" in text
            a, _b = await _codes(c, 2)
            assert "2 active access codes, not used yet" in await pa.compose_visitors_file(pdeck.db, rec)
            await _guest_token(c, a["code"])
            text = await pa.compose_visitors_file(pdeck.db, rec)
            assert "2 active access codes, 1 of them used so far" in text
            assert "today" not in text.split("(")[1].split(")")[0]
            await _set(c, paused=True)
            assert (await pa.compose_visitors_file(pdeck.db, rec)).endswith(pa.VISITORS_PAUSED)
            # The members file stays away: no members tool for a public agent.
            from captain_claw.flight_deck import shared_usage

            assert await shared_usage.compose_members_file(pdeck.db, rec) == ""
            await _set(c, on=False)
            assert await pa.compose_visitors_file(pdeck.db, rec) == ""

    def test_codes_phrase(self):
        assert pa.codes_phrase({}) == "no access codes are active yet"
        assert pa.codes_phrase({"active": 1}) == "1 active access code, not used yet"
        assert pa.codes_phrase({"active": 1, "used": 1}) == "1 active access code, already used"
        assert pa.codes_phrase({"active": 5, "used": 2}) == "5 active access codes, 2 of them used so far"

    async def test_no_deck_route_or_session(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = await _guest_token(c, code["code"])
            guest = await _guest_id(pdeck.db, code["id"])
            # The guest token opens no deck route.
            for path in ("/fd/shares/users", "/fd/auth/me", "/fd/shared-agents"):
                r = await c.get(path, headers=_bearer(token))
                assert r.status_code == 401, (path, r.status_code)
            # Nor would a deck token naming the guest.
            r = await c.get("/fd/shares/users", headers=_hdr(guest))
            assert r.status_code == 401
            # No sign-in.
            user = await pdeck.db.get_user_by_id(guest)
            r = await c.post("/fd/auth/login", json={"email": user["email"], "password": "x"})
            assert r.status_code == 401
            assert user["email"].endswith("@public.invalid")
            # A deck user's token is no guest token.
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_hdr(MEMBER))
            assert r.status_code == 401

    async def test_deleting_the_owner_deletes_the_guests(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
        guest = await _guest_id(pdeck.db, code["id"])
        await pdeck.db.delete_user(ADMIN)
        assert await pdeck.db.get_user_by_id(guest) is None


# ── Visitor routes ────────────────────────────────────────────────────────


class TestVisitorTables:
    """The visitor's own tables, read-only, with no names: never the owner's
    tables, which on a public page could hold other people's details."""

    @staticmethod
    def _fake_agent(monkeypatch, seen: list):
        from captain_claw.flight_deck import shared_workspace as sw

        def handler(request: httpx.Request) -> httpx.Response:
            header = request.headers.get(sharing.SPEAKER_HEADER, "")
            body = header.split(".")[1]
            payload = json.loads(__import__("base64").urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            seen.append((request.url.path, payload))
            me = {"kind": "member", "user_id": payload["sub"], "name": "Ana"}
            owner = {"kind": "owner", "user_id": "", "name": ""}
            path = request.url.path
            if path == "/api/speaker/datastore/tables":
                resp = httpx.Response(200, json={"tables": [
                    {"name": "clients", "columns": [], "row_count": 9, "created_by": owner},
                    {"name": "my_receipts", "columns": [{"name": "amount", "type": "real"}],
                     "row_count": 2, "created_at": "2026-12-01", "updated_at": "2026-12-02",
                     "created_by": me}]})
            elif path == "/api/speaker/datastore/tables/my_receipts/rows":
                resp = httpx.Response(200, json={
                    "columns": ["_id", "amount"], "total": 2, "offset": 0, "limit": 50,
                    "rows": [{"_id": 1, "amount": 12.5, "_creator": me},
                             {"_id": 2, "amount": 3.0, "_creator": owner}]})
            elif path == "/api/speaker/datastore/tables/my_receipts/export":
                resp = httpx.Response(200, content=b"amount\n12.5\n3.0\n")
            else:
                resp = httpx.Response(404, json={"error": "No such table"})
            resp.headers[sw.SPEAKER_ACK_HEADER] = sharing.speaker_ack_for(header)
            return resp

        monkeypatch.setattr(sw, "_agent_client", lambda timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), timeout=timeout, trust_env=False))

    async def test_only_their_own_tables_and_no_names(self, pdeck, monkeypatch):
        seen: list = []
        self._fake_agent(monkeypatch, seen)
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            guest = await _guest_id(pdeck.db, code["id"])
            base = f"/fd/public/a/{SLUG}/datastore/tables"

            r = await c.get(base, headers=_bearer(token))
            assert r.status_code == 200, r.text
            assert [t["name"] for t in r.json()["tables"]] == ["my_receipts"]
            assert "created_by" not in r.json()["tables"][0]

            r = await c.get(f"{base}/my_receipts/rows", headers=_bearer(token))
            assert r.status_code == 200, r.text
            rows = r.json()["rows"]
            assert [(x["_id"], x["_mine"]) for x in rows] == [(1, True), (2, False)]
            assert all("_creator" not in x for x in rows)

            r = await c.get(f"{base}/my_receipts/export", params={"format": "csv"},
                            headers=_bearer(token))
            assert r.status_code == 200 and r.content.startswith(b"amount")

            # The owner's table is not there for a visitor, by name either.
            for path in (f"{base}/clients/rows", f"{base}/clients/export"):
                r = await c.get(path, headers=_bearer(token))
                assert r.status_code == 404
            assert not any("/clients/" in p for p, _ in seen)

            # Every call speaks as the visitor, signed public.
            assert {(p["sub"], p.get("kind")) for _, p in seen} == {(guest, "public")}
            # No token, no tables.
            r = await c.get(base)
            assert r.status_code == 401


class TestVisitorAsks:
    """The agent's questions and approval cards reach the visitor on their
    page, from this page's agent only, with no bell and no "always"."""

    @staticmethod
    async def _turn(db, code_id: str) -> tuple[dict, dict]:
        guest = await _guest_id(db, code_id)
        tok = sg.mint(agent_ref=REF, owner=ADMIN, speaker=guest, lane="A", turn="t1",
                      conn_id="c1", public=True)
        assert tok
        return {"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: tok}, {sg.MEMBER_MARKER_PARAM: "1"}

    async def test_a_question_is_answered_on_the_page(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import person_asks

        person_asks.reset_for_tests()
        rang: list = []
        monkeypatch.setattr(person_asks, "_ring", lambda a: rang.append(a.id) or asyncio.sleep(0))
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            r = await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "Maja"}, headers=_bearer(token))
            assert r.status_code == 200, r.text
            h, q = await self._turn(pdeck.db, code["id"])
            guest = await _guest_id(pdeck.db, code["id"])
            async with _agent_client() as agent:
                r = await agent.post("/fd/asks/agent", headers=h, params=q, json={
                    "questions": {"question": "Which year is the return for?",
                                  "choices": ["2025", "2026"]},
                    "origin": "member", "wait": 0})
                assert r.status_code == 200, r.text
                ask_id = r.json()["pending"]

                # Another agent's question for the same guest isn't on this page.
                await person_asks.open_ask(guest, title="Other", questions=person_asks.check_questions(
                    {"question": "Elsewhere?"}), wait_s=60, source="agent", asker="other-agent", quiet=True)

                base = f"/fd/public/a/{SLUG}/asks"
                r = await c.get(base, headers=_bearer(token))
                assert r.status_code == 200, r.text
                (view,) = r.json()["asks"]
                assert view["id"] == ask_id and view["questions"][0]["choices"] == ["2025", "2026"]
                assert rang == []  # no bell, no Line item for a visitor

                # Known ids: a long poll returns at once when the page is behind.
                r = await c.get(base, params={"known": "xa_0000000000000000", "wait": 5},
                                headers=_bearer(token))
                assert [a["id"] for a in r.json()["asks"]] == [ask_id]

                r = await c.post(f"{base}/{ask_id}", json={"answers": {"answer": "1999"}},
                                 headers=_bearer(token))
                assert r.status_code == 422
                r = await c.post(f"{base}/{ask_id}", json={"answers": {"answer": "2026"}},
                                 headers=_bearer(token))
                assert r.status_code == 200, r.text
                r = await agent.post("/fd/asks/agent/follow", headers=h, params=q,
                                     json={"id": ask_id, "wait": 0})
                assert r.json() == {"ok": True, "answers": {"answer": "2026"}}

                r = await c.post(f"{base}/{ask_id}", json={"declined": True}, headers=_bearer(token))
                assert r.status_code == 404
                other = [a for a in person_asks._ASKS.values() if a.asker == "other-agent"][0]
                r = await c.post(f"{base}/{other.id}", json={"answers": {"answer": "x"}},
                                 headers=_bearer(token))
                assert r.status_code == 404

                # A visitor is never asked for a secret, nor reaches one.
                r = await agent.post("/fd/asks/agent", headers=h, params=q, json={
                    "questions": {"question": "Password?", "secret": True},
                    "origin": "member", "wait": 0})
                assert r.status_code == 422
                r = await agent.post("/fd/asks/agent/secret", headers=h, params=q,
                                     json={"ref": "sec_" + "0" * 16})
                assert r.status_code == 403 and r.json()["detail"] == sg.GUEST_REFUSED_DETAIL
            r = await c.get(base)
            assert r.status_code == 401
        person_asks.reset_for_tests()

    async def test_an_approval_card_has_no_always(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import approvals, person_asks

        person_asks.reset_for_tests()
        monkeypatch.setattr(person_asks, "_ring", lambda a: asyncio.sleep(0))
        await approvals.save_policy(pdeck.db, {"send": "ask"})
        async with _client() as c:
            await _publish(c, settings={"title": "Harbor Tax Desk"})
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "Maja"}, headers=_bearer(token))
            h, q = await self._turn(pdeck.db, code["id"])
            async with _agent_client() as agent:
                r = await agent.post("/fd/approvals/agent", headers=h, params=q, json={
                    "kind": "send", "summary": "Email the checklist to maja@example.com",
                    "origin": "member", "session_id": "s1", "wait": 0})
                assert r.status_code == 200, r.text
                card = r.json()["pending"]
                r = await c.get(f"/fd/public/a/{SLUG}/asks", headers=_bearer(token))
                (view,) = r.json()["asks"]
                assert view["source"] == "approval" and view["detail"]["kind"] == "send"
                # The visitor knows the agent by its page's title.
                assert view["title"] == "Harbor Tax Desk"
                assert view["questions"][0]["question"].startswith("Let Harbor Tax Desk ")
                assert view["questions"][0]["choices"] == [
                    approvals.ONCE, approvals.CONVERSATION, approvals.DENY]
                r = await c.post(f"/fd/public/a/{SLUG}/asks/{card}",
                                 json={"answers": {"decision": approvals.ONCE}}, headers=_bearer(token))
                assert r.status_code == 200, r.text
                r = await agent.post("/fd/approvals/agent/follow", headers=h, params=q,
                                     json={"id": card, "wait": 0})
                out = r.json()
                assert out["decision"] == "allow" and out["by"] == "Maja"
        person_asks.reset_for_tests()


class TestVisitorUpdateNotice:
    async def test_a_visitor_sees_the_decks_update_countdown(self, pdeck, monkeypatch):
        from captain_claw.flight_deck import deck_update

        state = {"phase": "done", "started_at": 1.0}
        monkeypatch.setattr(deck_update, "read_state", lambda: dict(state))
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            url = f"/fd/public/a/{SLUG}/update"
            assert (await c.get(url)).status_code == 401  # a visitor's session only
            r = await c.get(url, headers=_bearer(token))
            assert r.status_code == 200, r.text
            assert r.json() == {"level": "none", "last": {"id": 1.0, "phase": "done"}}
            state.update(phase="countdown", started_at=2.0, restart_at=time.time() + 90)
            got = (await c.get(url, headers=_bearer(token))).json()
            assert got["level"] == "restart" and got["id"] == 2.0 and 80 <= got["seconds_left"] <= 90
            assert set(got) == {"level", "id", "seconds_left"}  # no versions, no names


class TestVisitor:
    async def test_redeem_and_cookie(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            typed = " " + code["code"].lower().replace("-", " ") + " "
            r = await _redeem(c, typed)
            assert r.status_code == 200
            body = r.json()
            assert body["expires_in"] == 900 and body["me"]["name"] == ""
            assert body["me"]["quota"]["messages"]["limit"] == pa.DEFAULT_MESSAGES_PER_DAY
            claims = fd_auth.decode_public_token(body["token"])
            assert claims["slug"] == SLUG and claims["ref"] == REF and claims["cid"] == code["id"]
            cookie = r.headers["set-cookie"]
            assert cookie.startswith(f"{par.COOKIE}=")
            assert "Path=/fd/public/a/helper" in cookie and "HttpOnly" in cookie
            assert "SameSite=strict" in cookie or "SameSite=Strict" in cookie
            assert f"Max-Age={int(pa.SESSION_TTL.total_seconds())}" in cookie
            assert r.headers["cache-control"] == "no-store"
            assert set(body["me"]["quota"]) <= set(usage_quota.GUEST_STATUS_KEYS)

            # The cookie gets a fresh token, until sign-out.
            r = await c.post(f"/fd/public/a/{SLUG}/refresh")
            assert r.status_code == 200 and fd_auth.decode_public_token(r.json()["token"])
            r = await c.post(f"/fd/public/a/{SLUG}/signout")
            assert r.json() == {"ok": True}
            r = await c.post(f"/fd/public/a/{SLUG}/refresh")
            assert r.status_code == 401 and r.json()["detail"]["code"] == "signed_out"

    async def test_browser_session_when_not_remembered(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            r = await _redeem(c, code["code"], remember=False)
            cookie = r.headers["set-cookie"]
            assert r.status_code == 200 and cookie.startswith(f"{par.COOKIE}=")
            # Gone when the browser closes; its session ends within hours.
            assert "max-age" not in cookie.lower() and "expires" not in cookie.lower()
            sql = "SELECT remember, expires_at FROM public_guest_sessions"
            ((remember, expires_at),) = [tuple(x) for x in await pdeck.db._db.execute_fetchall(sql)]
            assert remember == 0
            left = datetime.fromisoformat(expires_at) - datetime.now(UTC)
            assert timedelta(hours=11) < left <= pa.SHORT_SESSION_TTL
            # The 15-minute token can be renewed meanwhile; the session doesn't slide.
            r = await c.post(f"/fd/public/a/{SLUG}/refresh")
            assert r.status_code == 200 and fd_auth.decode_public_token(r.json()["token"])
            ((_, after),) = [tuple(x) for x in await pdeck.db._db.execute_fetchall(sql)]
            assert after == expires_at

    async def test_remembered_session_slides(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            assert (await _redeem(c, code["code"])).status_code == 200
            await pdeck.db._db.execute("UPDATE public_guest_sessions SET expires_at = ?",
                                       ((datetime.now(UTC) + timedelta(days=1)).isoformat(),))
            await pdeck.db._db.commit()
            assert (await c.post(f"/fd/public/a/{SLUG}/refresh")).status_code == 200
            rows = await pdeck.db._db.execute_fetchall("SELECT expires_at FROM public_guest_sessions")
            left = datetime.fromisoformat(rows[0][0]) - datetime.now(UTC)
            assert left > pa.SESSION_TTL - timedelta(minutes=1)

    async def test_manifest(self, pdeck):
        async with _client() as c:
            r = await c.get(f"/fd/public/a/{SLUG}/manifest.webmanifest")
            assert r.status_code == 404  # not public yet
            await _publish(c, settings={"title": "Ask Ana", "tagline": "Bridges", "accent": "#0d9488"})
            r = await c.get(f"/fd/public/a/{SLUG}/manifest.webmanifest")
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("application/manifest+json")
            m = r.json()
            assert (m["name"], m["description"], m["theme_color"]) == ("Ask Ana", "Bridges", "#0d9488")
            assert m["start_url"] == m["scope"] == f"/a/{SLUG}" and m["display"] == "standalone"
            assert m["icons"] and all(i["src"].startswith("/") for i in m["icons"])

    async def test_refresh_after_revoke_forgets_the_device(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            assert (await _redeem(c, code["code"])).status_code == 200
            await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                          headers=_hdr(ADMIN))
            r = await c.post(f"/fd/public/a/{SLUG}/refresh")
            assert r.status_code == 401  # its session went with the revoke
            rows = await pdeck.db._db.execute_fetchall("SELECT * FROM public_guest_sessions")
            assert list(rows) == []

    @pytest.mark.parametrize("typed", ["", "nope", "ABCD-EFGH-JKMN", None, 12])
    async def test_bad_codes_get_one_answer(self, pdeck, typed):
        async with _client() as c:
            await _publish(c)
            await _codes(c)
            r = await _redeem(c, typed)
            assert r.status_code == 401
            assert r.json()["detail"] == {
                "code": "bad_code", "message": "That code doesn't work here. Check it and try again."}

    async def test_redeem_is_rate_limited(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "REDEEM_LIMIT", (3, 60.0))
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            for _ in range(3):
                assert (await _redeem(c, "ABCD-EFGH-JKMN")).status_code == 401
            r = await _redeem(c, code["code"])
            assert r.status_code == 429

    async def test_paused(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = await _guest_token(c, code["code"])
            await _set(c, paused=True)
            r = await _redeem(c, code["code"])
            assert r.status_code == 503 and r.json()["detail"]["code"] == "paused"
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 503
            await _set(c, paused=False)
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 200

    async def test_name(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            token = await _guest_token(c, code["code"])
            r = await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "  Ana\nHorvat "},
                            headers=_bearer(token))
            assert r.status_code == 200 and r.json()["name"] == "Ana Horvat"
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.json()["name"] == "Ana Horvat"
            r = await c.put(f"/fd/public/a/{SLUG}/me", json={"name": " "}, headers=_bearer(token))
            assert r.status_code == 400
            assert (await _state(c))["codes"][0]["name"] == "Ana Horvat"

    async def test_token_is_for_its_page_and_code(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            guest = await _guest_id(pdeck.db, code["id"])
            # Signed for another code, or another page.
            wrong = create_public_token(guest, REF, "not-the-code", SLUG)
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(wrong))
            assert r.status_code == 401
            wrong = create_public_token(guest, "process:x:" + "1" * 16, code["id"], SLUG)
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(wrong))
            assert r.status_code == 401
            # A moved page: the old token names the old address.
            token = await _guest_token(c, code["code"])
            await _set(c, slug="moved")
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.status_code == 404
            r = await c.get("/fd/public/a/moved/me", headers=_bearer(token))
            assert r.status_code == 401

    async def test_page_shell(self, pdeck, monkeypatch, tmp_path):
        async with _client() as c:
            monkeypatch.setattr(par, "STATIC_DIR", tmp_path / "no-static")
            r = await c.get(f"/a/{SLUG}")
            assert r.status_code == 503
            static = tmp_path / "static"
            static.mkdir()
            (static / "public.html").write_text("<!doctype html><title>x</title>")
            monkeypatch.setattr(par, "STATIC_DIR", static)
            r = await c.get("/a/anything")
            assert r.status_code == 200 and r.text.startswith("<!doctype html>")
            assert r.headers["cache-control"] == "no-store"
            assert "frame-ancestors 'self'" in r.headers["content-security-policy"]
            assert r.headers["referrer-policy"] == "no-referrer"
            # The Share dialog's live preview frames /a/_preview from the
            # dashboard: the same shell, framable by its own origin.
            r = await c.get("/a/_preview")
            assert r.status_code == 200 and r.text.startswith("<!doctype html>")
            assert "frame-ancestors 'self'" in r.headers["content-security-policy"]
            assert "x-frame-options" not in r.headers


# ── New visitors: a code of their own, made by the page ──────────────────


async def _start(c: httpx.AsyncClient, slug: str = SLUG, **kw) -> httpx.Response:
    return await c.post(f"/fd/public/a/{slug}/start", json=kw)


async def _door(c: httpx.AsyncClient, **kw) -> dict:
    r = await _set(c, auto_codes={"on": True, **kw})
    assert r.status_code == 200, r.text
    return r.json()


class TestNewVisitors:
    async def test_off_until_the_owner_turns_it_on(self, pdeck):
        async with _client() as c:
            st = await _publish(c)
            assert st["public"]["auto_codes"] == pa.AUTO_DEFAULTS
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["auto"] is False
            r = await _start(c)
            assert r.status_code == 403
            assert r.json()["detail"] == {"code": "no_auto", "message": pa.NO_AUTO_REASON}
            assert (await _state(c))["codes"] == []

    async def test_settings(self, pdeck):
        async with _client() as c:
            await _publish(c)
            st = await _door(c, messages_per_day=7, per_day=3)
            assert st["public"]["auto_codes"] == {**pa.AUTO_DEFAULTS, "on": True,
                                                  "messages_per_day": 7, "per_day": 3}
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["auto"] is True
            # Only the keys sent change.
            r = await _set(c, auto_codes={"tokens_per_day": 5000})
            assert r.json()["public"]["auto_codes"]["messages_per_day"] == 7
            assert r.json()["public"]["auto_codes"]["tokens_per_day"] == 5000
            for bad in ({"on": "yes"}, {"per_day": -1}, {"per_day": pa.AUTO_PER_DAY_MAX + 1},
                        {"expires_days": pa.EXPIRY_MAX_DAYS + 1}, {"messages_per_day": "9"},
                        {"tokens_per_day": True}, "on"):
                r = await _set(c, auto_codes=bad)
                assert r.status_code == 400, bad
            r = await _set(c, auto_codes={"on": False})
            assert r.json()["public"]["auto_codes"]["on"] is False
            assert r.json()["public"]["auto_codes"]["per_day"] == 3

    async def test_a_new_visitor_gets_their_own_code(self, pdeck):
        async with _client() as c:
            await _publish(c)
            await _door(c, messages_per_day=7, tokens_per_day=1000, expires_days=3)
            r = await _start(c, remember=False)
            assert r.status_code == 200, r.text
            body = r.json()
            assert CODE_RE.fullmatch(body["code"])
            assert body["me"]["name"] == "" and body["me"]["quota"]["messages"]["limit"] == 7
            claims = fd_auth.decode_public_token(body["token"])
            assert claims["slug"] == SLUG and claims["ref"] == REF
            cookie = r.headers["set-cookie"]
            assert cookie.startswith(f"{par.COOKIE}=") and "Path=/fd/public/a/helper" in cookie
            assert "max-age" not in cookie.lower()  # not remembered: a browser-session cookie
            assert r.headers["cache-control"] == "no-store"

            # The owner sees it in the list, as a new visitor's, with its code.
            st = await _state(c)
            (code,) = st["codes"]
            assert code["id"] == claims["cid"] and code["origin"] == "auto"
            assert code["code"] == body["code"] and code["label"] == ""
            assert code["messages_per_day"] == 7 and code["tokens_per_day"] == 1000
            left = datetime.fromisoformat(code["expires_at"]) - datetime.now(UTC)
            assert timedelta(days=2, hours=23) < left <= timedelta(days=3)
            assert st["new_visitors_today"] == 1
            # A guest like any other: a member of the agent, never a person.
            guest = await _guest(pdeck.db, code["id"])
            assert pa.guest_info(guest)["code"] == code["id"]
            assert await pdeck.db.list_agent_members(REF, ADMIN) and not [
                u for u in await pdeck.db.list_users() if u["id"] == guest["id"]]

            # Back on this device from the cookie, or on another with the code.
            assert (await c.post(f"/fd/public/a/{SLUG}/refresh")).status_code == 200
        async with _client() as other:
            r = await _redeem(other, body["code"])
            assert r.status_code == 200
            assert fd_auth.decode_public_token(r.json()["token"])["sub"] == claims["sub"]

    async def test_new_visitors_a_day(self, pdeck):
        async with _client() as c:
            await _publish(c)
            await _door(c, per_day=2)
            assert (await _start(c)).status_code == 200
            assert (await _start(c)).status_code == 200
            r = await _start(c)
            assert r.status_code == 429
            assert r.json()["detail"] == {"code": "full", "message": pa.DOOR_FULL_REASON}
            # Yesterday's don't count toward today.
            await pdeck.db._db.execute(
                "UPDATE public_codes SET created_at = ?",
                ((datetime.now(UTC) - timedelta(days=1)).isoformat(),))
            await pdeck.db._db.commit()
            assert (await _start(c)).status_code == 200
            # Owner-made codes don't count either.
            await _codes(c, 3)
            await _door(c, per_day=2)
            assert (await _start(c)).status_code == 200

    async def test_owner_codes_and_new_visitors_count_apart(self, pdeck, monkeypatch):
        monkeypatch.setattr(pa, "MAX_AUTO_CODES_PER_AGENT", 1)
        monkeypatch.setattr(pa, "MAX_CODES_PER_AGENT", 1)
        async with _client() as c:
            await _publish(c)
            await _door(c)
            assert (await _start(c)).status_code == 200
            r = await _start(c)
            assert r.status_code == 429
            assert r.json()["detail"] == {"code": "full", "message": pa.DOOR_CLOSED_REASON}
            assert len(await _codes(c)) == 1  # the owner's one still fits

    async def test_rate_limited_per_network(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "START_HOURLY_LIMIT", (2, 3600.0))
        async with _client() as c:
            await _publish(c)
            await _door(c)
            assert (await _start(c)).status_code == 200
            assert (await _start(c)).status_code == 200
            r = await _start(c)
            assert r.status_code == 429
            assert r.json()["detail"] == {"code": "rate_limited", "message": par.START_TOO_MANY}
            assert len((await _state(c))["codes"]) == 2

    async def test_paused_or_private(self, pdeck):
        async with _client() as c:
            await _publish(c)
            await _door(c)
            await _set(c, paused=True)
            r = await _start(c)
            assert r.status_code == 503 and r.json()["detail"]["code"] == "paused"
            await _set(c, on=False)
            r = await _start(c)
            assert r.status_code == 404 and r.json()["detail"]["code"] == "gone"
            r = await _start(c, slug="nobody-here")
            assert r.status_code == 404
            assert (await pdeck.db._db.execute_fetchall("SELECT * FROM public_codes")) == []

    async def test_off_on_the_deck(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish(c)
            await _door(c)
            monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
            r = await _start(c)
            assert r.status_code == 404 and r.json()["detail"]["code"] == "off"

    async def test_the_owners_agent_is_told(self, pdeck):
        rec = sharing.resolve_agent_record(REF)
        async with _client() as c:
            await _publish(c)
            await _door(c)
            await _start(c)
            text = await pa.compose_visitors_file(pdeck.db, rec)
            assert pa.VISITORS_AUTO in text and "access code" in text
            await _start(c)
            assert await pa.compose_visitors_file(pdeck.db, rec) == text  # stays put


# ── The deck's sign-in page ───────────────────────────────────────────────


class TestTheirOwnCode:
    """The page's menu shows the visitor their own code, to keep."""

    async def test_every_sign_in_and_me_carry_it(self, pdeck):
        async with _client() as c:
            await _publish(c)
            mine, other = await _codes(c, count=2)
            # Typed loosely: the canonical code comes back.
            r = await _redeem(c, " " + mine["code"].lower().replace("-", " ") + " ")
            assert r.status_code == 200, r.text
            assert r.json()["me"]["code"] == mine["code"]
            token = r.json()["token"]
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))
            assert r.json()["code"] == mine["code"]
            r = await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "Ana"}, headers=_bearer(token))
            assert r.json()["code"] == mine["code"]
            r = await c.post(f"/fd/public/a/{SLUG}/refresh")
            assert r.status_code == 200 and r.json()["me"]["code"] == mine["code"]
            # Only ever their own.
            theirs = await _guest_token(c, other["code"])
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(theirs))
            assert r.json()["code"] == other["code"]

    async def test_a_new_visitors_code(self, pdeck):
        async with _client() as c:
            await _publish(c)
            await _door(c)
            r = await _start(c)
            assert r.status_code == 200, r.text
            assert r.json()["me"]["code"] == r.json()["code"]
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(r.json()["token"]))
            assert CODE_RE.fullmatch(r.json()["code"])

    async def test_unsealed_only_the_sign_in_that_saw_it(self, pdeck):
        """A deck that couldn't seal the code: the redeem that typed it says
        it; a later /me or refresh can't."""
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            await pdeck.db._db.execute("UPDATE public_codes SET code_enc = ''")
            await pdeck.db._db.commit()
            r = await _redeem(c, code["code"].lower())
            assert r.json()["me"]["code"] == code["code"]
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(r.json()["token"]))
            assert r.status_code == 200 and r.json()["code"] == ""
            r = await c.post(f"/fd/public/a/{SLUG}/refresh")
            assert r.json()["me"]["code"] == ""

    async def test_unsealed_new_visitor(self, pdeck, monkeypatch):
        monkeypatch.setattr(fd_crypto, "available", lambda: False)
        async with _client() as c:
            await _publish(c)
            await _door(c)
            r = await _start(c)
            assert r.status_code == 200, r.text
            assert r.json()["me"]["code"] == r.json()["code"] != ""
            r = await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(r.json()["token"]))
            assert r.json()["code"] == ""


class TestSignInList:
    async def _listed(self, c: httpx.AsyncClient) -> list[dict]:
        r = await c.get("/fd/public/agents")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        return r.json()["agents"]

    async def test_listed_until_the_owner_says_no(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        async with _client() as c:
            assert await self._listed(c) == []
            st = await _publish(c, settings={
                "title": "Ask Ana", "tagline": "Bridges", "accent": "#0d9488",
                "welcome": "# Hello\n\nI'm **Ana**. Ask me about [bridges](https://x.example).\n\nMore.",
                "starters": ["One?", "Two?", "Three?", "Four?"]})
            assert st["public"]["listed"] is True
            assert await self._listed(c) == [{
                "slug": SLUG, "path": f"/a/{SLUG}", "title": "Ask Ana", "tagline": "Bridges",
                "accent": "#0d9488", "picture": None, "status": "open", "auto": False,
                "greeting": "I'm Ana. Ask me about bridges.",
                "starters": ["One?", "Two?", "Three?"]}]
            r = await c.get("/fd/public/agents")
            for secret in (HELPER_TOK, REF, ADMIN, "24987"):
                assert secret not in r.text
            await _door(c)
            assert (await self._listed(c))[0]["auto"] is True
            r = await _set(c, listed=False)
            assert r.json()["public"]["listed"] is False
            assert await self._listed(c) == []
            await _set(c, listed=True)
            assert len(await self._listed(c)) == 1
            await _set(c, paused=True)
            assert await self._listed(c) == []
            await _set(c, paused=False)
            await _set(c, on=False)
            assert await self._listed(c) == []

    @pytest.mark.parametrize(("welcome", "want"), [
        ("", ""),
        ("Hi, I'm *Ana* — ask me `anything`.", "Hi, I'm Ana — ask me anything."),
        ("# Welcome\nHi there", "Hi there"),
        ("# Just a title", "Just a title"),
        ("> Quoted\n\nNext", "Quoted"),
    ])
    def test_greeting_is_one_plain_line(self, welcome, want):
        assert pa.greeting_of(welcome) == want

    def test_a_long_greeting_is_cut_at_a_word(self):
        got = pa.greeting_of("word " * 100)
        assert len(got) <= pa.GREETING_MAX and got.endswith("word…")

    async def test_empty_when_off(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish(c)
            monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
            assert await self._listed(c) == []

    async def test_kept_a_moment_and_forgotten_on_change(self, pdeck):
        async with _client() as c:
            await _publish(c)
            assert len(await self._listed(c)) == 1
            # A change behind the API's back shows once the few seconds are up.
            await pdeck.db.update_public_agent(REF, ADMIN, listed=0)
            assert len(await self._listed(c)) == 1
            # An owner's change through the API is seen at once.
            await _set(c, listed=False)
            assert await self._listed(c) == []


# ── The agent's picture ───────────────────────────────────────────────────

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
PNG_ID = "ab" * 16


async def _picture(db, user: str, avatar: dict | None, *, key: str = "proc-helper",
                   image: bytes = PNG) -> None:
    """*user*'s picture for their agent *key* in their deck (fd:agent-avatars)."""
    await db.set_settings(user, {
        pa.AVATARS_SETTING: json.dumps({key: avatar} if avatar else {}),
        f"agent-avatar:{PNG_ID}": "image/png;" + base64.b64encode(image).decode("ascii"),
    })


class TestAgentPicture:
    """The picture the owner gave the agent in their deck is the one visitors
    see: on its page, the sign-in page and every list of agents."""

    async def test_initials_without_one(self, pdeck):
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["picture"] is None
            assert (await c.get(f"/fd/public/a/{SLUG}/picture")).status_code == 404

    async def test_the_owners_preview_knows_which_picture(self, pdeck):
        # Before the page is on too: the preview wears what the deck shows.
        async with _client() as c:
            assert (await _state(c))["page"]["avatar_key"] == "proc-helper"
            await _publish(c)
            assert (await _state(c))["page"]["avatar_key"] == "proc-helper"

    async def test_an_emoji(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        await _picture(pdeck.db, ADMIN, {"emoji": "🦊"})
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["picture"] == {"emoji": "🦊"}
            assert (await c.get("/fd/public/agents")).json()["agents"][0]["picture"] == {"emoji": "🦊"}
            # No image to serve: the page shows the emoji itself.
            assert (await c.get(f"/fd/public/a/{SLUG}/picture")).status_code == 404
            code = (await _codes(c))[0]["code"]
            r = await _redeem(c, code)
            assert r.json()["me"]["agents"][0]["picture"] == {"emoji": "🦊"}

    async def test_an_image_is_served_to_anyone(self, pdeck, monkeypatch):
        monkeypatch.setattr(par, "LISTING_TTL_S", 0.0)
        await _picture(pdeck.db, ADMIN, {"image": PNG_ID})
        url = f"/fd/public/a/{SLUG}/picture?v={PNG_ID[:12]}"
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["picture"] == {"image": url}
            assert (await c.get("/fd/public/agents")).json()["agents"][0]["picture"] == {"image": url}
            # No sign-in, no code: it's on the sign-in page.
            r = await c.get(url)
            assert r.status_code == 200 and r.content == PNG
            assert r.headers["content-type"] == "image/png"
            assert r.headers["x-content-type-options"] == "nosniff"
            assert "sandbox" in r.headers["content-security-policy"]
            assert "immutable" in r.headers["cache-control"]
            # An old address still answers, with the picture the agent wears now.
            r = await c.get(f"/fd/public/a/{SLUG}/picture?v=000000000000")
            assert r.status_code == 200 and "immutable" not in r.headers["cache-control"]

    async def test_only_the_owners_picture_and_only_for_this_agent(self, pdeck):
        # Someone else's picture for the same agent (a member who picked their own).
        await _picture(pdeck.db, MEMBER, {"emoji": "🐙"})
        await _picture(pdeck.db, ADMIN, {"emoji": "🦊"}, key="proc-another")
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["picture"] is None

    async def test_gone_with_the_page(self, pdeck):
        await _picture(pdeck.db, ADMIN, {"image": PNG_ID})
        async with _client() as c:
            await _publish(c)
            await _set(c, paused=True)  # a paused page still shows who it is
            assert (await c.get(f"/fd/public/a/{SLUG}/picture")).status_code == 200
            await _set(c, on=False)
            assert (await c.get(f"/fd/public/a/{SLUG}/picture")).status_code == 404
            assert (await c.get("/fd/public/a/no-such-page/picture")).status_code == 404

    async def test_a_broken_setting_is_its_initials(self, pdeck):
        await pdeck.db.set_settings(ADMIN, {pa.AVATARS_SETTING: "not json"})
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["picture"] is None
        for bad in ({"emoji": ""}, {"emoji": "x" * 17}, {"image": "../etc"}, {"image": "AB" * 16}):
            await _picture(pdeck.db, ADMIN, bad)
            async with _client() as c:
                assert (await c.get(f"/fd/public/a/{SLUG}")).json()["picture"] is None


def _real_png(colour=(240, 180, 40, 255)) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGBA", (192, 192), colour).save(out, format="PNG")
    return out.getvalue()


SHELL = ('<!doctype html><html><head>\n    <title>Agent</title>\n'
         '    <link rel="icon" type="image/png" sizes="96x96" href="/icon-96.png" />\n'
         '    <link rel="apple-touch-icon" href="/apple-touch-icon.png" />\n'
         '</head><body></body></html>')


class TestHomeScreenIcon:
    """A phone saving the page to its home screen takes the icon from the
    page's HTML (iPhone) or its manifest (Android): the agent's picture."""

    @pytest.fixture
    def shell(self, monkeypatch, tmp_path):
        (tmp_path / "public.html").write_text(SHELL)
        monkeypatch.setattr(par, "STATIC_DIR", tmp_path)

    async def test_the_shell_still_has_what_the_deck_rewrites(self):
        src = (Path(__file__).parents[2] / "flight-deck" / "public.html").read_text()
        assert par._ICON_LINK.search(src) and par._TOUCH_LINK.search(src) and par._TITLE.search(src)
        assert "/icon-96.png" in src and "/apple-touch-icon.png" in src

    async def test_an_image(self, pdeck, shell):
        from PIL import Image

        await _picture(pdeck.db, ADMIN, {"image": PNG_ID}, image=_real_png())
        async with _client() as c:
            await _publish(c, settings={"title": "Ask <Ana> & co", "accent": "#0d9488",
                                        "tagline": "Answers for <you>"})
            page = (await c.get(f"/a/{SLUG}")).text
            touch = re.search(r'<link rel="apple-touch-icon" href="([^"]+)"', page).group(1)
            assert touch.startswith(f"/fd/public/a/{SLUG}/icon-180.png?v=")
            assert "<title>Ask &lt;Ana&gt; &amp; co</title>" in page
            assert 'content="Ask &lt;Ana&gt; &amp; co"' in page  # apple-mobile-web-app-title
            # The tab wears the picture too, from the first paint.
            assert (f'<link rel="icon" href="/fd/public/a/{SLUG}/picture?v={PNG_ID[:12]}" '
                    'data-deck="/icon-96.png" />') in page
            # A shared link's preview: the page's name, line and the agent's picture.
            v12 = touch.split("?v=")[1]
            assert '<meta property="og:title" content="Ask &lt;Ana&gt; &amp; co" />' in page
            assert '<meta property="og:description" content="Answers for &lt;you&gt;" />' in page
            assert f'<meta property="og:url" content="http://fd.test/a/{SLUG}" />' in page
            assert (f'<meta property="og:image" content="http://fd.test/fd/public/a/{SLUG}/'
                    f'icon-512.png?v={v12}" />') in page
            assert '<meta property="og:image:width" content="512" />' in page
            assert '<meta name="twitter:card" content="summary" />' in page

            r = await c.get(touch.replace("&amp;", "&"))
            assert r.status_code == 200 and r.headers["content-type"] == "image/png"
            assert "immutable" in r.headers["cache-control"]
            assert "sandbox" in r.headers["content-security-policy"]
            icon = Image.open(io.BytesIO(r.content))
            assert icon.size == (180, 180) and icon.mode == "RGB"  # opaque
            assert icon.getpixel((90, 90)) == (240, 180, 40)

            m = (await c.get(f"/fd/public/a/{SLUG}/manifest.webmanifest")).json()
            v = touch.split("?v=")[1]
            assert m["icons"] == [
                {"src": f"/fd/public/a/{SLUG}/icon-{n}.png?v={v}", "sizes": f"{n}x{n}",
                 "type": "image/png", "purpose": "any maskable"} for n in (192, 512)]
            for n in (192, 512):
                r = await c.get(f"/fd/public/a/{SLUG}/icon-{n}.png?v={v}")
                assert Image.open(io.BytesIO(r.content)).size == (n, n)
            # Another size, or an old address.
            assert (await c.get(f"/fd/public/a/{SLUG}/icon-64.png")).status_code == 404
            r = await c.get(f"/fd/public/a/{SLUG}/icon-180.png?v=000000000000")
            assert r.status_code == 200 and "immutable" not in r.headers["cache-control"]


    async def test_an_emoji_without_a_font(self, pdeck, shell, monkeypatch):
        from captain_claw.flight_deck import public_agent_icons as icons

        monkeypatch.setattr(icons, "emoji_font", lambda: None)
        await _picture(pdeck.db, ADMIN, {"emoji": "🦊"})
        async with _client() as c:
            await _publish(c)
            page = (await c.get(f"/a/{SLUG}")).text
            # The page's script draws it for an iPhone; Android keeps the deck's.
            assert '<link rel="apple-touch-icon" href="/apple-touch-icon.png" />' in page
            assert '<link rel="icon" href="data:image/svg+xml,' in page
            assert (await c.get(f"/fd/public/a/{SLUG}/icon-180.png")).status_code == 404
            m = (await c.get(f"/fd/public/a/{SLUG}/manifest.webmanifest")).json()
            assert m["icons"][0]["src"] == "/icon-96.png"

    async def test_an_emoji_with_a_font(self, pdeck, shell):
        from PIL import Image

        from captain_claw.flight_deck import public_agent_icons as icons

        if icons.emoji_font() is None:
            pytest.skip("no colour emoji font on this machine")
        await _picture(pdeck.db, ADMIN, {"emoji": "🦊"})
        async with _client() as c:
            await _publish(c, settings={"accent": "#0d9488"})
            page = (await c.get(f"/a/{SLUG}")).text
            touch = re.search(r'<link rel="apple-touch-icon" href="([^"]+)"', page).group(1)
            r = await c.get(touch.replace("&amp;", "&"))
            icon = Image.open(io.BytesIO(r.content))
            assert icon.size == (180, 180)
            # The agent's colour in the corner, the emoji in the middle.
            r_, g, b = icon.getpixel((4, 4))
            assert g > r_ and b > r_
            assert icon.getpixel((90, 90)) != icon.getpixel((4, 4))

    async def test_without_a_picture_and_for_other_addresses(self, pdeck, shell):
        async with _client() as c:
            assert (await c.get(f"/a/{SLUG}")).text == SHELL  # not public yet
            await _publish(c, settings={"title": "Ask Ana"})
            page = (await c.get(f"/a/{SLUG}")).text
            # Its name in the preview, no picture to show (nor the deck's icon as its).
            tags = par._share_tags(base="http://fd.test", path=f"/a/{SLUG}", site="Captain",
                                   title="Ask Ana")
            assert page == SHELL.replace("<title>Agent</title>", "<title>Ask Ana</title>\n" + tags)
            assert "og:image" not in page and "og:description" not in page
            assert (await c.get(f"/fd/public/a/{SLUG}/icon-180.png")).status_code == 404
            assert (await c.get("/a/no-such-page")).text == SHELL
            assert (await c.get("/a/_preview")).text == SHELL
            await _set(c, paused=True)  # a paused page still shows who it is
            assert "<title>Ask Ana</title>" in (await c.get(f"/a/{SLUG}")).text


# ── Who pays ──────────────────────────────────────────────────────────────


async def _guest(db, code_id: str) -> dict:
    return await db.get_user_by_id(await _guest_id(db, code_id))


class TestQuota:
    def test_guest_view_keeps_the_allowance_only(self):
        st = {"day": "2026-12-05", "resets_at": "x", "plan": "pro", "byok": True, "exempt": False,
              "messages": {"used": 1, "limit": 5, "remaining": 4},
              "tokens": {"used": 0, "limit": 0, "remaining": None}, "blocked": None, "warning": None}
        view = usage_quota.guest_view(st)
        assert set(view) == set(usage_quota.GUEST_STATUS_KEYS)
        assert view["messages"] == st["messages"] and "plan" not in view and "byok" not in view
        assert usage_quota.guest_view(None) is None

    async def test_code_limit(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c, messages_per_day=2)
        guest = await _guest(pdeck.db, code["id"])
        for _ in range(2):
            ok, _st = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN)
            assert ok
        ok, st = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN)
        assert not ok and st["blocked"] == "messages"
        assert "for this code" in st["message"]
        frame = usage_quota.refusal_frame(st)
        assert frame["message"] == st["message"]

    async def test_guests_are_never_exempt(self, pdeck, monkeypatch):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c, messages_per_day=1)
        guest = await _guest(pdeck.db, code["id"])
        # Their owner is an admin (exempt): the guest is limited all the same.
        assert usage_quota.exempt(await pdeck.db.get_user_by_id(ADMIN))
        ok, _ = await usage_quota.admit_message(guest, "one", agent_owner=ADMIN)
        assert ok
        ok, st = await usage_quota.admit_message(guest, "two", agent_owner=ADMIN)
        assert not ok and st["blocked"] == "messages"

    async def test_agent_cap_for_all_guests(self, pdeck):
        async with _client() as c:
            await _publish(c, daily_message_cap=1)
            a, b = await _codes(c, 2)
        ga, gb = await _guest(pdeck.db, a["id"]), await _guest(pdeck.db, b["id"])
        ok, _ = await usage_quota.admit_message(ga, "hi", agent_owner=ADMIN)
        assert ok
        ok, st = await usage_quota.admit_message(gb, "hi", agent_owner=ADMIN)
        assert not ok and st["blocked"] == "agent"
        assert st["message"].startswith("This agent has reached its limit for today.")
        # Nothing was counted for the refused one.
        used = await pdeck.db.get_daily_usage(gb["id"], usage_quota.today())
        assert used["messages"] == 0

    async def test_visitors_spend_the_owners_pot_not_their_allowance(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
        guest = await _guest(pdeck.db, code["id"])
        day = usage_quota.today()
        # The owner is no longer an admin (exempt) and has spent their own day:
        # their visitors still come in (creators plan C3).
        await pdeck.db._db.execute("UPDATE users SET role = 'user' WHERE id = ?", (ADMIN,))
        await pdeck.db._db.commit()
        st = await usage_quota.status(pdeck.db, ADMIN)
        await pdeck.db.add_daily_usage(ADMIN, day, messages=st["messages"]["limit"])
        ok, st = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN)
        assert ok and not st["blocked"]
        assert (await pdeck.db.get_visitor_usage(ADMIN, day))["messages"] == 1
        # Their visitor pot spent, the agent has reached its limit.
        pot = await usage_quota.visitor_pot(pdeck.db, ADMIN)
        await pdeck.db.add_visitor_usage(ADMIN, day, messages=pot["messages"]["limit"])
        ok, st = await usage_quota.admit_message(guest, "hi", agent_owner=ADMIN)
        assert not ok and st["blocked"] == "agent"

    async def test_tokens_count_for_guest_and_owners_pot(self, pdeck):
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
        guest = await _guest_id(pdeck.db, code["id"])
        tok = sg.mint(agent_ref=REF, owner=ADMIN, speaker=guest, lane="A", turn="t1",
                      conn_id="c1", public=True)
        assert tok
        h = {"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: tok}
        q = {sg.MEMBER_MARKER_PARAM: "1"}
        async with _agent_client() as c:
            r = await c.post("/fd/quota/agent/usage", json={"tokens": 1234}, headers=h, params=q)
            assert r.status_code == 200, r.text
            day = usage_quota.today()
            assert (await pdeck.db.get_daily_usage(guest, day))["tokens"] == 1234
            # The owner pays from their visitor pot, not their own allowance.
            assert (await pdeck.db.get_daily_usage(ADMIN, day))["tokens"] == 0
            assert (await pdeck.db.get_visitor_usage(ADMIN, day))["tokens"] == 1234
            assert (await pdeck.db.public_agent_usage(REF, day))["tokens"] == 1234
            # Every other grant-aware route refuses a guest's turn.
            r = await c.get("/fd/google/agent_status", headers=h, params=q)
            assert r.status_code == 403 and r.json()["detail"] == sg.GUEST_REFUSED_DETAIL
            r = await c.post("/fd/deep-memory/agent/search", json={"query": "q"}, headers=h,
                             params=q)
            assert r.status_code == 403
            assert sg.lookup(tok) is not None  # refused, not revoked


# ── The socket ────────────────────────────────────────────────────────────


@pytest.fixture
def pws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """test_agent_sharing's ws_deck, with the helper the admin's and public,
    and one code: one event loop (a portal) runs FD, the fake agent its own."""
    agent = FakeAgent(HELPER_TOK)
    prev = fd_auth._db
    try:
        with anyio.from_thread.start_blocking_portal() as portal:
            db = FlightDeckDB(tmp_path / "fd.db")
            portal.call(db.init)
            set_auth_db(db)
            portal.call(_add_users, db)
            env = _patch_deck(tmp_path, monkeypatch, agent.port)
            _public_env(tmp_path, monkeypatch)
            client = TestClient(server.app)
            client.portal = portal
            env.db, env.portal, env.client, env.agent = db, portal, client, agent
            r = client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "on": True},
                           headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            env.code = _make_code(env)
            try:
                yield env
            finally:
                sg._reset_for_tests()
                portal.call(db.close)
    finally:
        fd_auth._db = prev
        agent.stop()


def _make_code(env, **kw) -> dict:
    r = env.client.post(f"{HTTP_FD}/fd/public-agents/codes", json={"ref": REF, **kw},
                        headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()["codes"][0]


def _visitor_token(env, code: dict | None = None, name: str = "") -> str:
    code = code or env.code
    r = env.client.post(f"{HTTP_FD}/fd/public/a/{SLUG}/redeem",
                        json={"code": code["code"], "remember": False})
    assert r.status_code == 200, r.text
    token = r.json()["token"]
    if name:
        r = env.client.put(f"{HTTP_FD}/fd/public/a/{SLUG}/me", json={"name": name},
                           headers=_bearer(token))
        assert r.status_code == 200, r.text
    return token


@contextlib.contextmanager
def _visitor(env, token: str, slug: str = SLUG, lane: str = "A"):
    with env.client.websocket_connect(
            f"{WS_FD}/fd/public/a/{slug}/ws?lane={lane}&token={token}") as sess:
        yield sess


def _open_visitor(env, token: str, **kw):
    cm = _visitor(env, token, **kw)
    sess = cm.__enter__()
    try:
        welcome = _recv_json(sess)
        assert welcome["type"] == "welcome", welcome
    except BaseException:
        cm.__exit__(None, None, None)
        raise
    return cm, sess, welcome


class TestVisitorSocket:
    def test_chat_end_to_end(self, pws):
        token = _visitor_token(pws, name="Ana")
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        cm, s, welcome = _open_visitor(pws, token)
        try:
            p = pws.agent.wait_requests(1)[0]["payload"]
            assert p is not None
            assert (p["sub"], p["name"], p["owner"], p["ref"], p["lane"]) == (
                guest, "Ana", ADMIN, REF, "A")
            # Signed with the rest: the agent drops everything account-bound.
            assert p["kind"] == "public"
            assert welcome["speaker"]["name"] == "Ana"
            s.send_json({"type": "chat", "content": "hello"})
            frames = pws.agent.wait_frames(2)
            ctx, chat = frames[0], frames[1]
            assert ctx["type"] == "fd_speaker_context"
            assert "a visitor who opened this agent's public page" in ctx["profile_full"]
            assert "Ana" in ctx["profile_compact"]
            assert ctx["instructions"] == ""  # the owner gave it none
            assert chat["type"] == "chat" and chat["content"] == "hello"
            g = sg.lookup(chat[sg.CHAT_GRANT_FIELD])
            assert g is not None and g.public and g.speaker == guest and g.owner == ADMIN
            quota = json.loads(_recv(s)["text"])
            assert quota["type"] == "fd_quota" and quota["quota"]["messages"]["used"] == 1
            # A visitor sees their allowance, not the owner's plan or keys.
            assert set(quota["quota"]) <= set(usage_quota.GUEST_STATUS_KEYS)
            # The message counts for the guest; the owner's messages don't move.
            day = usage_quota.today()
            assert pws.portal.call(pws.db.get_daily_usage, guest, day)["messages"] == 1
            assert pws.portal.call(pws.db.get_daily_usage, ADMIN, day)["messages"] == 0
        finally:
            cm.__exit__(None, None, None)

    def test_the_agent_gets_its_owners_instructions(self, pws):
        # Its job, rules and "always" lessons: an agent restarted since its
        # owner last chatted (idle sleep) answered visitors without them.
        pws.portal.call(pws.db.set_settings, ADMIN, {
            "fd:process-fleet-instructions": json.dumps({"helper": "Never name the fund."}),
        })
        cm, s, _ = _open_visitor(pws, _visitor_token(pws, name="Ana"))
        try:
            s.send_json({"type": "chat", "content": "hello"})
            ctx = pws.agent.wait_frames(2)[0]
            assert ctx["type"] == "fd_speaker_context"
            assert ctx["instructions"] == "Never name the fund."
        finally:
            cm.__exit__(None, None, None)

    def test_a_message_that_cant_reach_the_agent_isnt_counted(self, pws, monkeypatch):
        # The agent's socket died under the message (it slept, it restarted):
        # the page sends it again, so it is given back to the day's allowance.
        from websockets.asyncio.client import ClientConnection
        from websockets.exceptions import ConnectionClosedError

        token = _visitor_token(pws, name="Ana")
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        real = ClientConnection.send

        async def send(self, message, *a, **kw):
            if '"type": "chat"' in str(message):
                raise ConnectionClosedError(None, None)
            return await real(self, message, *a, **kw)

        monkeypatch.setattr(ClientConnection, "send", send)
        cm, s, _ = _open_visitor(pws, token)
        try:
            s.send_json({"type": "chat", "content": "hello"})
            quota = json.loads(_recv(s)["text"])
            assert quota["type"] == "fd_quota" and quota["quota"]["messages"]["used"] == 1
            day = usage_quota.today()

            async def given_back():
                with anyio.fail_after(5):
                    while (await pws.db.get_daily_usage(guest, day))["messages"]:
                        await asyncio.sleep(0.02)

            pws.portal.call(given_back)
        finally:
            cm.__exit__(None, None, None)

    def test_unnamed_visitor(self, pws):
        cm, s, welcome = _open_visitor(pws, _visitor_token(pws))
        try:
            assert pws.agent.wait_requests(1)[0]["payload"]["name"] == "Visitor"
        finally:
            cm.__exit__(None, None, None)

    def test_narration_reaches_the_visitor(self, pws):
        """What the agent says between its steps never lands in the reply, so
        the page shows it (plan §5.4): it reaches the visitor as the agent sent it."""
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            pws.agent.wait_frames(1)  # fd_speaker_context: the agent's side is up
            line = {"type": "narration", "text": "Looking up this year's fee table.", "iteration": 1}
            pws.agent.push(0, line)
            assert _recv_json(s) == line
        finally:
            cm.__exit__(None, None, None)

    def test_code_limit_on_the_socket(self, pws):
        code = _make_code(pws, messages_per_day=1)
        cm, s, _ = _open_visitor(pws, _visitor_token(pws, code))
        try:
            s.send_json({"type": "chat", "content": "one"})
            assert json.loads(_recv(s)["text"])["type"] == "fd_quota"
            s.send_json({"type": "chat", "content": "two"})
            refused = _recv_json(s)
            assert refused["type"] == "error" and refused["code"] == "quota_exceeded"
            assert "for this code" in refused["message"]
            assert set(refused["quota"]) <= set(usage_quota.GUEST_STATUS_KEYS)
            end = _recv_json(s)
            assert end["type"] == "status" and end["turn_end"]
            chats = [f for f in pws.agent.wait_frames(2) if f["type"] == "chat"]
            assert [c["content"] for c in chats] == ["one"]
        finally:
            cm.__exit__(None, None, None)

    @pytest.mark.parametrize("token,slug,code", [
        ("", SLUG, 4001),
        ("not-a-token", SLUG, 4001),
        (None, "no-such-page", 4404),
    ])
    def test_refusals(self, pws, token, slug, code):
        token = _visitor_token(pws) if token is None else token
        with _visitor(pws, token, slug=slug) as s:
            assert len(_expect_close(s, code)) == 1
        assert pws.agent.requests == []

    def test_deck_token_is_refused(self, pws):
        with _visitor(pws, create_access_token(MEMBER)) as s:
            _expect_close(s, 4001)

    def test_guest_cannot_use_the_member_socket(self, pws):
        guest = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        url = f"{WS_FD}/fd/agent-ws-shared?ref={REF}&fd_token={create_access_token(guest)}"
        with pws.client.websocket_connect(url) as s:
            _expect_close(s, 4001)
        assert pws.agent.requests == []

    def test_flag_off(self, pws, monkeypatch):
        token = _visitor_token(pws)
        monkeypatch.setattr(pa, "PUBLIC_ENABLED", False)
        with _visitor(pws, token) as s:
            _expect_close(s, 4503)

    def test_paused_at_connect(self, pws):
        token = _visitor_token(pws)
        pws.client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "paused": True},
                       headers=_hdr(ADMIN))
        with _visitor(pws, token) as s:
            _expect_close(s, 4423)

    def test_revoke_closes(self, pws):
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            r = pws.client.patch(f"{HTTP_FD}/fd/public-agents/codes/{pws.code['id']}",
                                 json={"active": False}, headers=_hdr(ADMIN))
            assert r.status_code == 200
            frames = _expect_close(s, 4403, timeout=3)
            assert frames[-1]["reason"] == "This code no longer works"
        finally:
            cm.__exit__(None, None, None)

    def test_pause_closes(self, pws):
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            pws.client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "paused": True},
                           headers=_hdr(ADMIN))
            _expect_close(s, 4423, timeout=3)
        finally:
            cm.__exit__(None, None, None)

    def test_unpublish_closes(self, pws):
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            pws.client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "on": False},
                           headers=_hdr(ADMIN))
            _expect_close(s, 4404, timeout=3)
        finally:
            cm.__exit__(None, None, None)

    def test_expiry_closes_within_a_watchdog_tick(self, pws, monkeypatch):
        monkeypatch.setattr(sharing, "RECHECK_INTERVAL_S", 0.1)
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            past = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()

            async def _expire():
                await pws.db._db.execute("UPDATE public_codes SET expires_at = ?", (past,))
                await pws.db._db.commit()

            pws.portal.call(_expire)
            frames = _expect_close(s, 4403, timeout=3)
            assert frames[-1]["reason"] == "This code has expired"
        finally:
            cm.__exit__(None, None, None)

    def test_pause_closes_with_the_owners_message(self, pws, monkeypatch):
        """A long message in other scripts: the fd_close frame carries all of
        it, the socket's own close reason what fits a close frame."""
        monkeypatch.setattr(sharing, "RECHECK_INTERVAL_S", 0.1)
        said = ("Zatvoreno do ponedjeljka — hvala na strpljenju! " * 7).strip()[:300]
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents",
                           json={"ref": REF, "settings": {"paused_message": said}}, headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            pws.portal.call(functools.partial(pws.db.update_public_agent, REF, ADMIN, paused=1))
            frames: list[dict] = []
            while True:
                msg = _recv(s, 3)
                if msg["type"] == "websocket.close":
                    break
                frames.append(json.loads(msg["text"]))
            assert msg["code"] == 4423
            assert frames[-1] == {"type": "fd_close", "code": 4423, "reason": said}
            assert len(msg["reason"].encode()) <= 123 and msg["reason"].endswith("…")
            assert said.startswith(msg["reason"][:-1])
        finally:
            cm.__exit__(None, None, None)

    def test_pause_in_the_db_closes_within_a_watchdog_tick(self, pws, monkeypatch):
        monkeypatch.setattr(sharing, "RECHECK_INTERVAL_S", 0.1)
        cm, s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            pws.portal.call(functools.partial(pws.db.update_public_agent, REF, ADMIN, paused=1))
            _expect_close(s, 4423, timeout=3)
        finally:
            cm.__exit__(None, None, None)


class TestDeletedCodePurge:
    """Deleting a code takes its visitor's conversations, files and tables
    off every agent it opened: now when the agent is up, else once it is."""

    @staticmethod
    def _fake_agent(monkeypatch, seen: list, status: int = 200):
        from captain_claw.flight_deck import shared_workspace as sw

        def handler(request: httpx.Request) -> httpx.Response:
            header = request.headers.get(sharing.SPEAKER_HEADER, "")
            body = header.split(".")[1]
            payload = json.loads(__import__("base64").urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            seen.append((request.method, request.url.port, request.url.path, payload))
            resp = (httpx.Response(200, json={"ok": True, "sessions": 2, "files": 1, "tables": 1})
                    if status == 200 else httpx.Response(status, text="Not Found"))
            if status == 200:
                resp.headers[sw.SPEAKER_ACK_HEADER] = sharing.speaker_ack_for(header)
            return resp

        monkeypatch.setattr(sw, "_agent_client", lambda timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), timeout=timeout, trust_env=False))

    async def test_now_on_a_running_agent_later_on_a_sleeping_one(self, pdeck, monkeypatch):
        seen: list = []
        self._fake_agent(monkeypatch, seen)
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c, also=[SLEEPY_REF])
            token = await _guest_token(c, code["code"])
            r = await c.put(f"/fd/public/a/{SLUG}/me", json={"name": "Mira"}, headers=_bearer(token))
            assert r.status_code == 200, r.text
            guest = await _guest_id(pdeck.db, code["id"])
            r = await c.delete(f"/fd/public-agents/codes/{code['id']}", headers=_hdr(ADMIN))
            assert r.json() == {"ok": True}

        ((method, port, path, claims),) = seen            # the helper only: sleepy is asleep
        assert (method, port, path) == ("POST", 24987, "/api/speaker/purge")
        assert (claims["sub"], claims["kind"], claims["ref"]) == (guest, "public", REF)
        assert claims["name"] == "Mira"
        pending = json.loads(await pdeck.db.get_system_setting(pa.PURGE_PENDING_KEY))
        assert [(p["ref"], p["guest"], p["name"]) for p in pending] == [(SLEEPY_REF, guest, "Mira")]

        assert await pa.retry_purges(pdeck.db) == 1            # still asleep: kept, not called
        assert len(seen) == 1
        pdeck.running.add("sleepy")
        assert await pa.retry_purges(pdeck.db) == 0
        (_m, port, path, claims) = seen[-1]
        assert (port, path, claims["sub"], claims["ref"]) == (24901, "/api/speaker/purge",
                                                              guest, SLEEPY_REF)
        assert json.loads(await pdeck.db.get_system_setting(pa.PURGE_PENDING_KEY)) == []

    async def test_an_older_agent_is_asked_again_and_a_removed_one_is_not(self, pdeck, monkeypatch):
        seen: list = []
        self._fake_agent(monkeypatch, seen, status=404)        # no purge route: an old agent
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            guest = await _guest_id(pdeck.db, code["id"])
            assert (await c.delete(f"/fd/public-agents/codes/{code['id']}",
                                   headers=_hdr(ADMIN))).json() == {"ok": True}
        assert len(seen) == 1
        pending = json.loads(await pdeck.db.get_system_setting(pa.PURGE_PENDING_KEY))
        assert [(p["ref"], p["guest"]) for p in pending] == [(REF, guest)]
        assert await pa.retry_purges(pdeck.db) == 1 and len(seen) == 2

        reg = server._load_process_registry()                  # the agent is deleted
        del reg["helper"]
        server._save_process_registry(reg)
        assert await pa.retry_purges(pdeck.db) == 0 and len(seen) == 2

    async def test_a_revoked_code_keeps_its_visitors_data(self, pdeck, monkeypatch):
        seen: list = []
        self._fake_agent(monkeypatch, seen)
        async with _client() as c:
            await _publish(c)
            (code,) = await _codes(c)
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.json()["status"] == "revoked"
        assert seen == []
        assert await pdeck.db.get_system_setting(pa.PURGE_PENDING_KEY) is None

    async def test_old_entries_are_dropped(self, pdeck):
        old = (datetime.now(UTC) - timedelta(days=pa.PURGE_KEEP_DAYS + 1)).isoformat()
        await pdeck.db.set_system_setting(pa.PURGE_PENDING_KEY, json.dumps(
            [{"ref": SLEEPY_REF, "guest": "g-old", "name": "", "at": old}]))
        assert await pa.retry_purges(pdeck.db) == 0
