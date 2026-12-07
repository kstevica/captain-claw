# ruff: noqa: F811 — `pws`, `data` and `deck` are fixtures imported from other tests
"""Visitors' own accounts on connected systems (public agents plan §5.15).

A server whose record carries ``visitor_auth`` takes each visitor's own key
or sign-in for their calls, in place of the owner's. Flight Deck keeps it
sealed per guest and server; it never reaches the agent, the chat or the
console. Without one, a visitor's call doesn't go out: the agent gets a tool
error that says how they connect, and their page a card.
"""

from __future__ import annotations

import base64
import json
import time
import types
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI

from captain_claw import speaker
from captain_claw.flight_deck import (
    agent_identity,
    fd_crypto,
    mcp_api,
    mcp_calls,
    mcp_client_oauth,
    mcp_manager,
    mcp_routes,
    mcp_storage,
    speaker_grants,
    visitor_accounts,
    visitor_memory,
)
from captain_claw.flight_deck.auth import get_current_user
from test_flight_deck.test_agent_sharing import ADMIN, HTTP_FD, REF, _hdr
from test_flight_deck.test_external_tools import LOOPBACK, data, deck  # noqa: F401
from test_flight_deck.test_public_agents import SLUG, _bearer, _visitor_token, pws  # noqa: F401

BASE = "https://api.example.test/v1"
OPS = [{"name": "my_orders", "method": "GET", "path": "/orders"},
       {"name": "find_order", "method": "GET", "path": "/orders/{number}"}]
KEY_AUTH = {"mode": "key", "title": "Acme Shop", "kind": "header", "name": "X-Customer-Key",
            "label": "Your customer key", "help": "Under Account in the shop"}
OAUTH_AUTH = {"mode": "oauth", "title": "Acme Shop", "authorize_url": "https://login.example.test/authorize",
              "token_url": "https://login.example.test/token", "client_id": "page-client",
              "client_secret": "page-client-secret", "scope": "orders:read"}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("CAPTAIN_CLAW_FD_MCP_PATH", str(tmp_path / "mcp_servers.json"))
    monkeypatch.setenv("FD_DATA_KEY_FILE", str(tmp_path / "data_key"))
    fd_crypto.reset_for_tests()
    mcp_calls.reset_for_tests()
    mcp_manager._manager = None  # noqa: SLF001
    visitor_accounts._tickets.clear()  # noqa: SLF001
    visitor_accounts._pending.clear()  # noqa: SLF001
    yield
    mcp_calls.reset_for_tests()
    mcp_manager._manager = None  # noqa: SLF001
    fd_crypto.reset_for_tests()


def _api(owner: str = ADMIN, auth: dict | None = None, **over) -> dict:
    rec = {"name": "shop", "transport": "api", "url": BASE, "api_auth": "header",
           "api_key_name": "X-Api-Key", "client_secret": "owner-key", "operations": OPS,
           "headers": {"X-App": "page-app"}, "owner_id": owner, "deck_wide": False,
           "visitor_auth": auth if auth is not None else KEY_AUTH}
    rec.update(over)
    return mcp_storage._coerce_record(rec)  # noqa: SLF001


# ── The owner's setting ────────────────────────────────────────────────────


def test_a_key_goes_where_the_owner_says():
    cfg = visitor_accounts.clean_config(KEY_AUTH, "api")
    assert cfg == {**KEY_AUTH}
    assert visitor_accounts.clean_config({"mode": "key"}, "http") == {
        "mode": "key", "title": "", "kind": "bearer", "name": "", "label": "Your key", "help": ""}
    basic = visitor_accounts.clean_config({"mode": "key", "kind": "basic"}, "api")
    assert basic["label"] == "Your user name and password"
    assert visitor_accounts.clean_config({"mode": ""}, "api") == {"mode": ""}
    assert visitor_accounts.clean_config(None, "http") == {"mode": ""}


@pytest.mark.parametrize("raw, transport, words", [
    ({"mode": "key", "kind": "query", "name": "k"}, "http", "bearer token"),
    ({"mode": "key", "kind": "header", "name": ""}, "api", "Name the header"),
    ({"mode": "key", "kind": "header", "name": "Bad Name"}, "api", "Name the header"),
    ({"mode": "key", "kind": "header", "name": "Host"}, "api", "can't go in the Host header"),
    ({"mode": "key", "kind": "header", "name": "authorization"}, "api", "can't go in"),
    ({"mode": "oauth", "client_id": "c"}, "api", "authorization address"),
    ({**OAUTH_AUTH, "token_url": "http://login.example.com/token"}, "api", "must start with https"),
    ({**OAUTH_AUTH, "authorize_url": "https://u:p@login.example.test/a"}, "api", "plain address"),
    ({**OAUTH_AUTH, "client_id": ""}, "api", "client ID"),
    ({"mode": "key"}, "stdio", "Only an HTTP MCP server or an API"),
    ({"mode": "other"}, "api", "own key or their own sign-in"),
])
def test_a_bad_setting_is_refused(raw, transport, words):
    with pytest.raises(ValueError, match=words):
        visitor_accounts.clean_config(raw, transport)


def test_an_mcp_servers_sign_in_needs_no_endpoints_and_a_masked_secret_is_kept():
    cfg = visitor_accounts.clean_config({"mode": "oauth", "title": "Wiki"}, "http")
    assert cfg["authorize_url"] == cfg["token_url"] == cfg["client_id"] == cfg["client_secret"] == ""
    kept = visitor_accounts.clean_config({**OAUTH_AUTH, "client_secret": "••••••••"}, "api", OAUTH_AUTH)
    assert kept["client_secret"] == "page-client-secret"
    # A local test host may be plain http.
    local = {**OAUTH_AUTH, "authorize_url": "http://localhost:9/a", "token_url": "http://login.test/t"}
    assert visitor_accounts.clean_config(local, "api")["token_url"] == "http://login.test/t"


def test_the_stored_record_keeps_it_and_every_view_masks_the_client_secret():
    rec = _api(auth=OAUTH_AUTH)
    assert rec["visitor_auth"]["client_secret"] == "page-client-secret"
    view = mcp_storage._public_view(rec)  # noqa: SLF001
    assert view["visitor_auth"]["client_secret"] == "••••••••"
    assert view["visitor_auth"]["client_secret_set"] is True
    assert "page-client-secret" not in json.dumps(view)
    # Broken or absent: no visitor_auth at all (the owner's connection).
    assert "visitor_auth" not in _api(auth={"mode": "key", "kind": "header"})
    assert "visitor_auth" not in mcp_storage._coerce_record(  # noqa: SLF001
        {"name": "s", "transport": "stdio", "command": "x", "visitor_auth": KEY_AUTH})


def test_what_drops_visitors_accounts():
    old = _api()
    assert not visitor_accounts.changed(old, _api(auth={**KEY_AUTH, "label": "New words"}))
    assert visitor_accounts.changed(old, _api(url="https://other.example.test/v1"))
    assert visitor_accounts.changed(old, _api(auth={**KEY_AUTH, "name": "X-Other"}))
    assert visitor_accounts.changed(old, _api(auth={"mode": ""}))
    assert not visitor_accounts.changed(None, old)


# ── A visitor's call takes their credential, never the owner's ────────────


def _cred(**data) -> dict:
    return {"data": data, "sealed": "", "connected_at": ""}


def test_a_visitors_key_replaces_the_owners_sign_in():
    rec = _api()
    out = visitor_accounts.visitor_record(rec, _cred(key="visitor-key", user=""))
    assert out["api_auth"] == "header" and out["api_key_name"] == "X-Customer-Key"
    assert out["client_secret"] == "visitor-key"
    assert out["headers"] == {"X-App": "page-app"}
    assert "visitor_auth" not in out and "owner-key" not in json.dumps(out)
    q = visitor_accounts.visitor_record(_api(auth={**KEY_AUTH, "kind": "query", "name": "key"}),
                                        _cred(key="k1"))
    assert (q["api_auth"], q["api_key_name"], q["client_secret"]) == ("query", "key", "k1")
    b = visitor_accounts.visitor_record(_api(auth={"mode": "key", "kind": "basic"}),
                                        _cred(key="pw", user="ana"))
    assert (b["api_auth"], b["client_id"], b["client_secret"]) == ("basic", "ana", "pw")


def test_on_an_mcp_server_the_key_goes_in_a_header():
    rec = mcp_storage._coerce_record({  # noqa: SLF001
        "name": "wiki", "url": "https://mcp.example.test/mcp", "auth": "oauth", "client_id": "owner",
        "client_secret": "owner-secret", "headers": {"X-App": "a"}, "visitor_auth": {"mode": "key"}})
    out = visitor_accounts.visitor_record(rec, _cred(key="v-token"))
    assert out["headers"] == {"X-App": "a", "Authorization": "Bearer v-token"}
    assert out["auth"] == out["client_id"] == out["client_secret"] == ""
    rec["visitor_auth"] = {"mode": "key", "kind": "basic"}
    out = visitor_accounts.visitor_record(rec, _cred(key="pw", user="ana"))
    assert out["headers"]["Authorization"] == "Basic " + base64.b64encode(b"ana:pw").decode()
    # A sign-in: nothing of the owner's, the token comes from the source.
    rec["visitor_auth"] = {"mode": "oauth"}
    out = visitor_accounts.visitor_record(rec, None)
    assert "Authorization" not in out["headers"] and out["auth"] == ""


# ── What Flight Deck keeps ────────────────────────────────────────────────


async def test_a_key_is_kept_sealed_for_that_guest_and_address(deck):
    rec, guest = _api(owner=deck.admin["id"]), deck.user["id"]
    await visitor_accounts.save_key(deck.db, guest, rec, "  visitor-key-123  ")
    row = await deck.db.get_visitor_account(guest, "shop")
    assert row["kind"] == "key" and row["server_url"] == BASE
    assert "visitor-key-123" not in row["sealed"]
    cred = await visitor_accounts.credential(deck.db, guest, rec)
    assert cred["data"] == {"key": "visitor-key-123", "user": ""}
    assert await visitor_accounts.credential(deck.db, deck.other["id"], rec) is None
    # Re-pointed: the row is for another address, so it's dropped.
    moved = {**rec, "url": "https://other.example.test/v1"}
    assert await visitor_accounts.credential(deck.db, guest, moved) is None
    assert await deck.db.get_visitor_account(guest, "shop") is None


@pytest.mark.parametrize("key, user, kind, words", [
    ("", "", "header", "Enter your key"),
    ("a\nb", "", "header", "line breaks"),
    ("x" * 5000, "", "header", "too long"),
    ("pw", "", "basic", "Enter your user name"),
    ("pw", "a:b", "basic", "colon"),
])
async def test_a_bad_key_is_refused(deck, key, user, kind, words):
    rec = _api(auth={**KEY_AUTH, "kind": kind})
    with pytest.raises(visitor_accounts.VisitorAccountError, match=words):
        await visitor_accounts.save_key(deck.db, deck.user["id"], rec, key, user)


async def test_a_sign_in_server_takes_no_key_and_without_encryption_nothing_is_kept(deck, monkeypatch):
    with pytest.raises(visitor_accounts.VisitorAccountError, match="doesn't take a key"):
        await visitor_accounts.save_key(deck.db, deck.user["id"], _api(auth=OAUTH_AUTH), "k")

    def no_crypto(_value):
        raise fd_crypto.CryptoUnavailable("none")

    monkeypatch.setattr(fd_crypto, "seal", no_crypto)
    with pytest.raises(visitor_accounts.VisitorAccountError, match="can't keep visitors' accounts"):
        await visitor_accounts.save_key(deck.db, deck.user["id"], _api(), "k")


async def test_accounts_go_with_the_guest_and_with_the_server(deck):
    rec = _api(owner=deck.admin["id"])
    await visitor_accounts.save_key(deck.db, deck.user["id"], rec, "k1")
    await visitor_accounts.save_key(deck.db, deck.other["id"], rec, "k2")
    assert await visitor_accounts.connected_count(deck.db, rec) == 2
    assert await deck.db.delete_user(deck.user["id"])
    assert await visitor_accounts.connected_count(deck.db, rec) == 1
    await visitor_accounts.forget_server(deck.db, "shop")
    assert await visitor_accounts.connected_count(deck.db, rec) == 0


# ── A visitor's call (the agent route) ────────────────────────────────────


@pytest.fixture
async def visitor_call(deck, monkeypatch):
    """The admin's helper is public with the shop API ticked; the agent call
    route acts for a visitor (deck.user as the guest). Upstream requests are
    recorded by a mock transport."""
    ref = "process:helper:0123456789abcdef"
    await deck.db.publish_agent(ref, deck.admin["id"], "helper")
    await deck.db.update_public_agent(ref, deck.admin["id"],
                                      connections=json.dumps({"tools": {"shop": ["my_orders"]}}))
    who = {"member": deck.user["id"], "public": True}

    def caller(request, what=""):
        return agent_identity.AgentCaller(slug="helper", owner=deck.admin["id"])

    monkeypatch.setattr(mcp_routes, "require_agent_caller", caller)
    monkeypatch.setattr(agent_identity, "require_agent_caller", caller)
    monkeypatch.setattr(speaker_grants, "member_request", lambda request: who["member"] is not None)

    async def acting(request, **_):
        return speaker_grants.ActingMember(user_id=who["member"], owner=deck.admin["id"], agent_ref=ref,
                                           lane="A", turn="t", slug="helper", name="Helper",
                                           public=who["public"])

    monkeypatch.setattr(speaker_grants, "acting_member", acting)
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.headers.get("Authorization") == "Bearer old-token":
            return httpx.Response(401, text="expired")
        return httpx.Response(200, json={"orders": [7]})

    async def http(self):
        if self._client is None:  # noqa: SLF001
            self._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
        return self._client  # noqa: SLF001

    monkeypatch.setattr(mcp_api.ApiTransport, "_http", http)
    frames: list[dict] = []

    class Page:
        closed = False

        async def send(self, frame):
            frames.append(frame)

    page = Page()
    page.ref = ref
    visitor_memory.attach(deck.user["id"], page)
    app = FastAPI()
    app.include_router(mcp_routes.router)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=LOOPBACK), base_url="http://deck.test")

    async def server(auth: dict) -> dict:
        return await mcp_storage.upsert_server({**_api(owner=deck.admin["id"], auth=auth), "deck_wide": True})

    try:
        yield types.SimpleNamespace(client=client, who=who, sent=sent, frames=frames, deck=deck,
                                    server=server, guest=deck.user["id"])
    finally:
        visitor_memory.detach(deck.user["id"], page)
        await client.aclose()


async def _call(vc, tool: str = "my_orders", n: int = 1) -> dict:
    r = await vc.client.post("/fd/mcp/agent/calls", json={
        "server": "shop", "tool": tool, "arguments": {}, "call_id": f"xm_{n:016x}", "wait": 5})
    assert r.status_code == 200, r.text
    return r.json()["result"]


async def test_without_their_account_nothing_goes_out_and_the_page_shows_connect(visitor_call):
    vc = visitor_call
    await vc.server(KEY_AUTH)
    out = await _call(vc)
    assert out["isError"] is True
    assert "hasn't connected their own account" in out["content"][0]["text"]
    assert "Never ask for their key" in out["content"][0]["text"]
    assert vc.sent == []
    assert vc.frames == [{"type": "fd_account_needed", "server": "shop", "title": "Acme Shop", "mode": "key"}]


async def test_with_their_key_the_call_carries_it_and_never_the_owners(visitor_call):
    vc = visitor_call
    rec = await vc.server(KEY_AUTH)
    await visitor_accounts.save_key(vc.deck.db, vc.guest, rec, "visitor-key")
    out = await _call(vc)
    assert out["isError"] is False and "orders" in out["content"][0]["text"]
    req = vc.sent[-1]
    assert req.headers["X-Customer-Key"] == "visitor-key"
    assert req.headers["X-App"] == "page-app"
    assert "X-Api-Key" not in req.headers and "owner-key" not in str(req.headers)
    # An unticked tool is still refused before anything else.
    r = await vc.client.post("/fd/mcp/agent/calls", json={
        "server": "shop", "tool": "find_order", "arguments": {"number": "1"}, "call_id": "xm_00000000000000f9", "wait": 5})
    assert r.status_code == 403


async def test_the_owners_own_turn_still_uses_the_owners_connection(visitor_call):
    vc = visitor_call
    rec = await vc.server(KEY_AUTH)
    await visitor_accounts.save_key(vc.deck.db, vc.guest, rec, "visitor-key")
    vc.who["member"] = None
    await _call(vc)
    req = vc.sent[-1]
    assert req.headers["X-Api-Key"] == "owner-key" and "X-Customer-Key" not in req.headers


async def _signed_in(vc, **tokens) -> dict:
    rec = await vc.server(OAUTH_AUTH)
    pending = {"discovered": {"token_endpoint": OAUTH_AUTH["token_url"]},
               "client": mcp_client_oauth.hand_client("page-client", "page-client-secret"), "scope": ""}
    await visitor_accounts.save_tokens(vc.deck.db, vc.guest, rec, {
        "access_token": "a1", "refresh_token": "r1", "token_type": "Bearer",
        "expires_at": time.time() + 3600, "scope": "", **tokens}, pending)
    return rec


async def test_a_sign_in_sends_their_token_and_refreshes_it_when_due(visitor_call, monkeypatch):
    vc = visitor_call
    rec = await _signed_in(vc, expires_at=time.time() + 10)  # inside the refresh skew
    seen: list[dict] = []

    async def refresh(grant):
        seen.append(grant)
        return {"access_token": "a2", "refresh_token": "r2", "token_type": "Bearer",
                "expires_at": time.time() + 3600, "scope": ""}

    monkeypatch.setattr(mcp_client_oauth, "refresh_tokens", refresh)
    out = await _call(vc)
    assert out["isError"] is False
    assert vc.sent[-1].headers["Authorization"] == "Bearer a2"
    assert seen[0]["refresh_token"] == "r1" and seen[0]["token_endpoint"] == OAUTH_AUTH["token_url"]
    data = (await visitor_accounts.credential(vc.deck.db, vc.guest, rec))["data"]
    assert (data["access_token"], data["refresh_token"]) == ("a2", "r2")


async def test_a_refused_token_is_refreshed_once_and_retried(visitor_call, monkeypatch):
    vc = visitor_call
    await _signed_in(vc, access_token="old-token")

    async def refresh(grant):
        return {"access_token": "a2", "refresh_token": "", "token_type": "Bearer",
                "expires_at": time.time() + 3600, "scope": ""}

    monkeypatch.setattr(mcp_client_oauth, "refresh_tokens", refresh)
    out = await _call(vc)
    assert out["isError"] is False
    assert [r.headers["Authorization"] for r in vc.sent] == ["Bearer old-token", "Bearer a2"]


async def test_a_dead_sign_in_is_forgotten_and_the_visitor_asked_again(visitor_call, monkeypatch):
    vc = visitor_call
    rec = await _signed_in(vc, expires_at=time.time() - 5)

    async def refresh(grant):
        raise mcp_client_oauth.MCPOAuthRequired("invalid_grant")

    monkeypatch.setattr(mcp_client_oauth, "refresh_tokens", refresh)
    out = await _call(vc)
    assert out["isError"] is True and "sign-in has ended" in out["content"][0]["text"]
    assert vc.sent == []
    assert await visitor_accounts.credential(vc.deck.db, vc.guest, rec) is None
    assert vc.frames[-1]["type"] == "fd_account_needed"


async def test_a_visitors_session_is_theirs_and_never_in_the_status(visitor_call):
    vc = visitor_call
    rec = await vc.server(KEY_AUTH)
    await visitor_accounts.save_key(vc.deck.db, vc.guest, rec, "visitor-key")
    await _call(vc)
    manager = mcp_manager.get_manager()
    assert list(manager._visitor_states) == [("shop", vc.guest)]  # noqa: SLF001
    assert "visitor-key" not in json.dumps(manager.status_snapshot())
    await manager.forget_server("shop")
    assert manager._visitor_states == {}  # noqa: SLF001


async def test_idle_visitor_sessions_are_closed(visitor_call, monkeypatch):
    vc = visitor_call
    rec = await vc.server(KEY_AUTH)
    manager = mcp_manager.get_manager()
    one = visitor_accounts.visitor_record(rec, _cred(key="k1"))
    st = await manager._visitor_state(one, "g1")  # noqa: SLF001
    st.used_at -= mcp_manager._VISITOR_IDLE_SECONDS + 1  # noqa: SLF001
    await manager._visitor_state(one, "g2")  # noqa: SLF001
    assert list(manager._visitor_states) == [("shop", "g2")]  # noqa: SLF001
    monkeypatch.setattr(mcp_manager, "_VISITOR_STATES_MAX", 2)
    for g in ("g3", "g4"):
        await manager._visitor_state(one, g)  # noqa: SLF001
    assert list(manager._visitor_states) == [("shop", "g3"), ("shop", "g4")]  # noqa: SLF001


# ── The owner's form and console ──────────────────────────────────────────


async def test_the_owner_saves_whose_account_and_a_change_drops_visitors_accounts(deck):
    app = FastAPI()
    app.include_router(mcp_routes.router)
    app.dependency_overrides[get_current_user] = lambda: deck.admin
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=LOOPBACK),
                                 base_url="http://deck.test") as c:
        body = {"name": "shop", "transport": "api", "url": BASE, "operations": OPS,
                "visitor_auth": OAUTH_AUTH}
        r = await c.post("/fd/mcp/servers", json=body)
        assert r.status_code == 200, r.text
        assert r.json()["server"]["visitor_auth"]["client_secret"] == "••••••••"
        r = await c.get("/fd/mcp/servers")
        assert r.json()["visitor_callback"] == "http://deck.test/fd/public/accounts/callback"
        assert "page-client-secret" not in r.text
        # Sent back masked: the secret stays.
        masked = {**OAUTH_AUTH, "client_secret": "••••••••", "title": "Shop"}
        r = await c.post("/fd/mcp/servers", json={**body, "visitor_auth": masked})
        assert mcp_storage.get_server("shop")["visitor_auth"]["client_secret"] == "page-client-secret"
        rec = mcp_storage.get_server("shop")
        await visitor_accounts.save_tokens(deck.db, deck.user["id"], rec, {"access_token": "t"}, {})
        # A new title keeps visitors' accounts; another token address drops them.
        assert await visitor_accounts.connected_count(deck.db, rec) == 1
        r = await c.post("/fd/mcp/servers", json={
            **body, "visitor_auth": {**masked, "token_url": "https://login.example.test/v2/token"}})
        assert r.status_code == 200
        assert await deck.db.get_visitor_account(deck.user["id"], "shop") is None
        r = await c.post("/fd/mcp/servers", json={**body, "visitor_auth": {"mode": "key", "kind": "nope"}})
        assert r.status_code == 400
        # Removing the server takes every visitor's account with it.
        await visitor_accounts.save_tokens(deck.db, deck.user["id"], mcp_storage.get_server("shop"),
                                           {"access_token": "t"}, {})
        assert await deck.db.get_visitor_account(deck.user["id"], "shop") is not None
        r = await c.delete("/fd/mcp/servers/shop")
        assert r.status_code == 200, r.text
        assert await deck.db.get_visitor_account(deck.user["id"], "shop") is None


# ── The visitor's page ────────────────────────────────────────────────────


def _page_setup(env, auth: dict, tools: dict | None = None) -> dict:
    rec = env.portal.call(mcp_storage.upsert_server,
                          {**_api(owner=ADMIN, auth=auth), "deck_wide": True})
    env.portal.call(lambda: env.db.update_public_agent(
        REF, ADMIN, connections=json.dumps({"tools": tools or {"shop": ["my_orders"]}})))
    return rec


def test_the_page_lists_its_own_accounts_and_takes_a_key(pws):
    env = pws
    _page_setup(env, KEY_AUTH)
    tok = _visitor_token(env)
    base = f"{HTTP_FD}/fd/public/a/{SLUG}/accounts"
    r = env.client.get(base, headers=_bearer(tok))
    assert r.status_code == 200, r.text
    assert r.json() == {"available": True, "accounts": [{
        "server": "shop", "title": "Acme Shop", "mode": "key", "kind": "header",
        "label": "Your customer key", "help": "Under Account in the shop", "connected": False,
        "connected_at": ""}]}
    r = env.client.put(f"{base}/shop", json={"key": "visitor-key-9"}, headers=_bearer(tok))
    assert r.status_code == 200, r.text
    assert r.json()["accounts"][0]["connected"] is True and "visitor-key-9" not in r.text
    r = env.client.put(f"{base}/shop", json={"key": ""}, headers=_bearer(tok))
    assert r.status_code == 400 and "Enter your key" in r.text
    assert env.client.put(f"{base}/other", json={"key": "k"}, headers=_bearer(tok)).status_code == 404
    assert env.client.post(f"{base}/shop/connect", headers=_bearer(tok)).status_code == 400
    r = env.client.delete(f"{base}/shop", headers=_bearer(tok))
    assert r.json()["accounts"][0]["connected"] is False
    assert env.client.get(base).status_code == 401
    # The owner's console counts, never says who.
    r = env.client.put(f"{base}/shop", json={"key": "visitor-key-9"}, headers=_bearer(tok))
    r = env.client.get(f"{HTTP_FD}/fd/public-agents/connections?ref={REF}", headers=_hdr(ADMIN))
    shop = next(s for s in r.json()["servers"] if s["name"] == "shop")
    assert shop["visitor"] == {"mode": "key", "title": "Acme Shop", "connected": 1}
    assert "visitor-key-9" not in r.text


def test_a_server_on_the_owners_connection_isnt_listed(pws):
    env = pws
    _page_setup(env, {"mode": ""})
    tok = _visitor_token(env)
    r = env.client.get(f"{HTTP_FD}/fd/public/a/{SLUG}/accounts", headers=_bearer(tok))
    assert r.json()["accounts"] == []


def _token_answer(monkeypatch, seen: list) -> None:
    async def token_request(endpoint, form, headers):
        seen.append((endpoint, dict(form)))
        return {"access_token": "visitor-access", "refresh_token": "visitor-refresh",
                "token_type": "Bearer", "expires_at": time.time() + 3600, "scope": "orders:read"}

    monkeypatch.setattr(mcp_client_oauth, "_token_request", token_request)


def test_a_sign_in_runs_in_this_browser_only_and_keeps_the_tokens(pws, monkeypatch):
    env = pws
    _page_setup(env, OAUTH_AUTH)
    tok = _visitor_token(env)
    seen: list = []
    _token_answer(monkeypatch, seen)
    r = env.client.post(f"{HTTP_FD}/fd/public/a/{SLUG}/accounts/shop/connect", headers=_bearer(tok))
    assert r.status_code == 200, r.text
    login = r.json()["url"]
    assert login.startswith("/fd/public/accounts/login?ticket=")
    # Another browser (no ticket cookie) can't use the link.
    other = type(env.client)(env.client.app)
    r = other.get(f"{HTTP_FD}{login}", follow_redirects=False)
    assert r.status_code == 401
    r = env.client.post(f"{HTTP_FD}/fd/public/a/{SLUG}/accounts/shop/connect", headers=_bearer(tok))
    r = env.client.get(f"{HTTP_FD}{r.json()['url']}", follow_redirects=False)
    assert r.status_code == 302, r.text
    to = urlsplit(r.headers["location"])
    q = parse_qs(to.query)
    assert f"{to.scheme}://{to.netloc}{to.path}" == OAUTH_AUTH["authorize_url"]
    assert q["client_id"] == ["page-client"] and q["scope"] == ["orders:read"]
    assert q["redirect_uri"] == [f"{HTTP_FD}/fd/public/accounts/callback"]
    assert q["code_challenge_method"] == ["S256"] and "resource" not in q
    state = q["state"][0]
    # The callback from another browser: refused, nothing kept.
    r = other.get(f"{HTTP_FD}/fd/public/accounts/callback?code=c1&state={state}")
    assert "wasn't started in this browser" in r.text
    assert seen == []
    # Started again in this browser, it completes.
    r = env.client.post(f"{HTTP_FD}/fd/public/a/{SLUG}/accounts/shop/connect", headers=_bearer(tok))
    r = env.client.get(f"{HTTP_FD}{r.json()['url']}", follow_redirects=False)
    state = parse_qs(urlsplit(r.headers["location"]).query)["state"][0]
    r = env.client.get(f"{HTTP_FD}/fd/public/accounts/callback?code=c2&state={state}")
    assert r.status_code == 200 and "Your Acme Shop account is connected" in r.text
    assert "captain-claw-visitor-account" in r.text and '"/a/helper"' in r.text
    endpoint, form = seen[-1]
    assert endpoint == OAUTH_AUTH["token_url"] and form["code"] == "c2" and form["code_verifier"]
    r = env.client.get(f"{HTTP_FD}/fd/public/a/{SLUG}/accounts", headers=_bearer(tok))
    assert r.json()["accounts"][0]["connected"] is True
    assert "visitor-access" not in r.text
    # The state is used up.
    r = env.client.get(f"{HTTP_FD}/fd/public/accounts/callback?code=c3&state={state}")
    assert "expired" in r.text


def test_a_sign_in_for_an_account_the_page_stopped_offering_saves_nothing(pws, monkeypatch):
    env = pws
    _page_setup(env, OAUTH_AUTH)
    tok = _visitor_token(env)
    seen: list = []
    _token_answer(monkeypatch, seen)
    r = env.client.post(f"{HTTP_FD}/fd/public/a/{SLUG}/accounts/shop/connect", headers=_bearer(tok))
    r = env.client.get(f"{HTTP_FD}{r.json()['url']}", follow_redirects=False)
    state = parse_qs(urlsplit(r.headers["location"]).query)["state"][0]
    env.portal.call(lambda: env.db.update_public_agent(REF, ADMIN, connections=json.dumps({"tools": {}})))
    r = env.client.get(f"{HTTP_FD}/fd/public/accounts/callback?code=c1&state={state}")
    assert "changed during the sign-in" in r.text and seen == []


# ── The agent ──────────────────────────────────────────────────────────────


def test_the_agent_is_told_to_send_visitors_to_connected_accounts():
    note = speaker.CONNECTED_TOOLS_NOTE
    assert "Connected accounts" in note
    assert "Never ask a visitor for a key, token or password in the chat" in note
