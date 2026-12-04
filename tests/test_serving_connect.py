"""Serving decks, connecting accounts (P5 of docs/serving-closed-agents-plan.md, §6.4).

A served user never signs in to the deck: their system asks for a connect link
(POST /link/users/<id>/connect), the user opens it in their own browser, and
Google / Microsoft / an inbox lands under that user — asked only for what the
template's tools need. An agent that tries an account tool first gets the deck
to send a connect_needed event with a fresh link. A real DB and FD_DATA_DIR
per test; Google, Microsoft and mail servers are stand-ins.
"""

from __future__ import annotations

import json
import time
import types
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import yaml

from captain_claw.flight_deck import serving_deck

LINK_KEY = "cc_link_" + "c" * 40
APP = "https://fd.test"
G = "https://www.googleapis.com/auth/"
MAIL_TOOLS = ["google_mail", "google_drive", "microsoft_mail", "imap_mail", "web_search"]


async def _add_user(db, uid: str, role: str = "user") -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')", (uid, f"{uid}@x.co", uid, role))
    await db._db.commit()


def _template(data: Path, serving: dict, agent: str = "helper", version: str = "v1") -> None:
    folder = data / "templates" / agent / version
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.dump({"model": {"provider": "anthropic"}, "serving": serving}))
    (data / "templates" / agent / "current").write_text(version + "\n")


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A serving deck: manager "mgr"'s link "Shop" to agent "helper", whose
    template uses Gmail, Drive, Outlook mail and an inbox; Google's and
    Microsoft's apps set up; one served user, "u1"."""
    from captain_claw.flight_deck import agent_link as al
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import microsoft_oauth_routes as ms
    from captain_claw.flight_deck import rate_limiter, server, serving_routes
    from captain_claw.flight_deck import serving_connect as sc
    from captain_claw.flight_deck.db import FlightDeckDB

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    fd_auth.set_auth_db(db)
    await _add_user(db, "mgr", role="admin")
    link = await db.create_agent_link("mgr", name="Shop", agent_slug="helper", instructions="",
                                      key_hash=fd_auth.hash_token(LINK_KEY), key_hint="cccc")
    data = tmp_path / "fd-data"
    data.mkdir()
    _template(data, {"tools": MAIL_TOOLS})
    monkeypatch.setenv("FD_SERVING", "1")
    monkeypatch.setenv("FD_PUBLIC_URL", APP)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(serving_routes, "_locks", {})
    for name in ("_links", "_pages", "_needed"):
        monkeypatch.setattr(sc, name, {})
    for name in ("_turns", "_queues", "_seen", "_workers", "_live", "_headless", "_http_waits",
                 "_systems", "_served"):
        monkeypatch.setattr(al, name, {})
    monkeypatch.setattr(g, "_pending_oauth", {})
    monkeypatch.setattr(ms, "_pending_oauth", {})
    await db.set_system_setting(g._K_CLIENT_ID, "app-id.apps.example")
    await db.set_system_setting(g._K_CLIENT_SECRET, "app-secret")
    await db.set_system_setting(g._K_SCOPES, json.dumps(
        ["openid", "email", "profile", G + "gmail.readonly", G + "gmail.compose", G + "gmail.send",
         G + "drive.file", G + "calendar", G + "cloud-platform"]))
    await db.set_system_setting(ms._K_CLIENT_ID, "ms-app-id")

    uid, _made = await serving_routes.ensure("mgr", "helper", "u1", "Pat")
    key = serving_deck.user_key("mgr", "helper", "u1")
    # The user's process, as the deck knows it from its X-Agent-Auth.
    callers = {"proc-u1": (True, uid, serving_deck.slug_for(key)), "mgr-agent": (True, "mgr", "helper")}
    monkeypatch.setattr(server, "_agent_caller_ok", lambda request: True)
    monkeypatch.setattr(server, "_find_agent_by_auth", lambda token: callers.get(token, (False, "", "")))
    try:
        yield types.SimpleNamespace(db=db, link=link, uid=uid, data=data, callers=callers)
    finally:
        await db.close()
        fd_auth._db = prev


def _client(base: str = APP) -> httpx.AsyncClient:
    from captain_claw.flight_deck import server

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=("203.0.113.9", 40001)),
                             base_url=base)


def _key() -> dict:
    return {"Authorization": f"Bearer {LINK_KEY}"}


BROWSER = {"Origin": APP}


async def _link(c: httpx.AsyncClient, account: str, user: str = "u1") -> str:
    r = await c.post(f"/link/users/{user}/connect", headers=_key(), json={"account": account})
    assert r.status_code == 200, r.text
    return urlsplit(r.json()["url"]).path


async def _events(db, link_id: str) -> list[dict]:
    from captain_claw.flight_deck.agent_link_http import public_event

    return [public_event(e) for e in await db.link_events_after(link_id, 0, 100)]


# ── Scopes: what the template's tools need ───────────────────────────


def test_google_scopes_are_what_the_tools_need():
    assert serving_deck.google_scopes({"tools": ["google_mail", "web_search"]}) == [
        "openid", "email", "profile", G + "gmail.readonly", G + "gmail.compose"]
    assert serving_deck.google_scopes({"tools": ["google_drive", "google_calendar"]}) == [
        "openid", "email", "profile", G + "calendar", G + "drive.file"]
    assert serving_deck.google_scopes({"tools": ["web_search"]}) == []
    assert serving_deck.google_scopes({}) == []  # the default tools have no account


def test_a_template_may_ask_less_never_cloud_platform():
    asked = serving_deck.google_scopes({"tools": ["google_mail"], "google_scopes": [
        "gmail.send", G + "cloud-platform", "made.up", "drive"]})
    assert asked == ["openid", "email", "profile", G + "gmail.send", G + "drive"]
    # Scopes without a Google tool to use them: nothing is asked.
    assert serving_deck.google_scopes({"tools": ["web_search"], "google_scopes": ["gmail.send"]}) == []


def test_microsoft_scopes_are_what_the_tools_need():
    from captain_claw.microsoft_oauth import REQUIRED_SCOPES

    assert serving_deck.microsoft_scopes({"tools": ["microsoft_mail"]}) == [*REQUIRED_SCOPES, "Mail.ReadWrite"]
    assert serving_deck.microsoft_scopes({"tools": ["microsoft_mail"], "microsoft_scopes": ["Mail.Read"]}) == [
        *REQUIRED_SCOPES, "Mail.Read"]
    assert serving_deck.microsoft_scopes({"tools": ["imap_mail"]}) == []


def test_a_tool_outside_the_cap_counts_for_nothing():
    assert serving_deck.template_tools({"tools": ["shell", "google_mail"]}) == {"google_mail"}


def test_scopes_beyond_the_app():
    assert serving_deck.scopes_beyond(["openid", "email", G + "gmail.send"], [G + "drive.file"],
                                      serving_deck.GOOGLE_IDENTITY) == [G + "gmail.send"]


# ── The system asks for a link ───────────────────────────────────────


async def test_a_connect_link_for_a_user(deck):
    async with _client() as c:
        r = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
    assert r.status_code == 200
    body = r.json()
    assert body["user"] == "u1" and body["account"] == "google"
    assert body["url"].startswith(f"{APP}/link/connect/") and body["expires_at"].endswith("Z")


@pytest.mark.parametrize("account,status,words", [
    ("dropbox", 400, "account: one of google, microsoft, imap, disconnect"),
    ("", 400, "account: one of"),
])
async def test_a_link_names_a_known_account(deck, account, status, words):
    async with _client() as c:
        r = await c.post("/link/users/u1/connect", headers=_key(), json={"account": account})
    assert r.status_code == status and words in r.json()["detail"]


async def test_no_link_for_a_stranger_or_without_the_key(deck):
    async with _client() as c:
        ghost = await c.post("/link/users/ghost/connect", headers=_key(), json={"account": "google"})
        keyless = await c.post("/link/users/u1/connect", json={"account": "google"})
    assert ghost.status_code == 404 and keyless.status_code == 401


async def test_no_link_off_a_serving_deck(deck, monkeypatch):
    monkeypatch.delenv("FD_SERVING")
    async with _client() as c:
        r = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
    assert r.status_code == 404


async def test_no_link_for_an_account_the_template_doesnt_use(deck):
    from captain_claw.flight_deck import server

    entry = server._load_process_registry()[serving_deck.slug_for(serving_deck.user_key("mgr", "helper", "u1"))]
    _template(deck.data, {"tools": ["web_search"]}, version="v2")
    entry["template"] = "helper@v2"
    server._save_process_registry({serving_deck.slug_for(serving_deck.user_key("mgr", "helper", "u1")): entry})
    async with _client() as c:
        r = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
        bye = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "disconnect"})
    assert r.status_code == 409 and "doesn't use Google" in r.json()["detail"]
    assert bye.status_code == 200  # disconnecting is always there


async def test_no_link_until_the_app_is_set_up_or_allows_the_scopes(deck):
    from captain_claw.flight_deck import google_oauth_routes as g

    await deck.db.set_system_setting(g._K_SCOPES, json.dumps([G + "drive.file"]))
    async with _client() as c:
        narrow = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
        await deck.db.set_system_setting(g._K_CLIENT_ID, "")
        unset = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
    assert narrow.status_code == 409
    assert f"doesn't allow {G}gmail.readonly, {G}gmail.compose" in narrow.json()["detail"]
    assert unset.status_code == 409 and "isn't set up on this deck" in unset.json()["detail"]


async def test_a_link_needs_an_https_address(deck, monkeypatch):
    monkeypatch.delenv("FD_PUBLIC_URL")
    async with _client("http://fd.test") as c:
        plain = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
    async with _client("http://localhost") as c:
        local = await c.post("/link/users/u1/connect", headers=_key(), json={"account": "google"})
    assert plain.status_code == 409 and "FD_PUBLIC_URL" in plain.json()["detail"]
    assert local.status_code == 200 and local.json()["url"].startswith("http://localhost/link/connect/")


# ── The page and its button ──────────────────────────────────────────


async def test_the_page_says_what_for_whom_and_spends_nothing(deck):
    async with _client() as c:
        path = await _link(c, "google")
        first = await c.get(path)
        again = await c.get(path)
    assert first.status_code == again.status_code == 200
    page = first.text
    assert "Connect your Google account" in page and "<b>Shop</b>" in page and "<b>Pat</b>" in page
    assert "Gmail" in page and "Continue to Google" in page and "<script" not in page
    assert first.headers["cache-control"] == "no-store" and first.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in first.headers["content-security-policy"]
    assert first.headers["referrer-policy"] == "no-referrer"


async def test_google_goes_to_consent_with_the_templates_scopes(deck):
    from captain_claw.flight_deck import google_oauth_routes as g

    async with _client() as c:
        path = await _link(c, "google")
        r = await c.post(path, headers=BROWSER)
        spent = await c.get(path)
    assert r.status_code == 302
    target = urlsplit(r.headers["location"])
    assert target.netloc == "accounts.google.com"
    query = parse_qs(target.query)
    assert query["scope"] == [f"openid email profile {G}drive.file {G}gmail.readonly {G}gmail.compose"]
    assert query["redirect_uri"] == [f"{APP}/fd/google/callback"]
    pending = g._pending_oauth[query["state"][0]]
    assert pending["owner"] == deck.uid and pending["fd_user"] == "Pat"
    assert "fd_google_oauth=" in r.headers["set-cookie"] and "Secure" in r.headers["set-cookie"]
    assert spent.status_code == 410  # single use


async def test_a_new_link_replaces_the_old_one_and_links_expire(deck, monkeypatch):
    from captain_claw.flight_deck import serving_connect as sc

    async with _client() as c:
        old = await _link(c, "google")
        new = await _link(c, "google")
        imap = await _link(c, "imap")
        assert (await c.get(old)).status_code == 410
        assert (await c.get(new)).status_code == 200
        for entry in sc._links.values():
            entry["ts"] -= sc.LINK_TTL_S + 1
        assert (await c.get(new)).status_code == 410
        assert (await c.post(imap, headers=BROWSER)).status_code == 410


async def test_google_connects_the_served_user_and_tells_their_system(deck, monkeypatch):
    from captain_claw.flight_deck import fd_crypto
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.google_oauth import GoogleOAuthTokens

    async def exchange(**kw):
        return GoogleOAuthTokens(access_token="at", refresh_token="rt", expires_at=time.time() + 3600,
                                 scope=f"openid {G}gmail.readonly {G}gmail.compose")

    async def who(token):
        return {"sub": "g-1", "email": "pat@example.com"}

    monkeypatch.setattr(g, "exchange_code_for_tokens", exchange)
    monkeypatch.setattr(g, "fetch_user_info", who)
    async with _client() as c:
        r = await c.post(await _link(c, "google"), headers=BROWSER)
        state = parse_qs(urlsplit(r.headers["location"]).query)["state"][0]
        done = await c.get("/fd/google/callback", params={"code": "c0de", "state": state})
    assert done.status_code == 200
    assert "Your assistant can now use pat@example.com" in done.text
    assert "Flight Deck" not in done.text and "window.location.href" not in done.text
    assert await g.is_google_connected(deck.uid) and not await g.is_google_connected("mgr")
    raw = await deck.db.get_setting(deck.uid, g._K_TOKENS)
    assert fd_crypto.is_sealed(raw)
    events = await _events(deck.db, deck.link["id"])
    assert [(e["type"], e["user"], e["account"], e["connected"]) for e in events] == [
        ("account", "u1", "google", True)]


async def test_microsoft_asks_and_exchanges_the_templates_scopes(deck, monkeypatch):
    from captain_claw.flight_deck import microsoft_oauth_routes as ms
    from captain_claw.microsoft_oauth import REQUIRED_SCOPES, MicrosoftOAuthTokens

    asked: list = []

    async def exchange(**kw):
        asked.append(kw["scopes"])
        return MicrosoftOAuthTokens(access_token="at", refresh_token="rt", expires_at=time.time() + 3600,
                                    scope="https://graph.microsoft.com/Mail.ReadWrite User.Read")

    async def who(token):
        return {"sub": "m-1", "email": "pat@example.org"}

    monkeypatch.setattr(ms, "exchange_code_for_tokens", exchange)
    monkeypatch.setattr(ms, "fetch_user_info", who)
    async with _client() as c:
        r = await c.post(await _link(c, "microsoft"), headers=BROWSER)
        query = parse_qs(urlsplit(r.headers["location"]).query)
        done = await c.get("/fd/microsoft/callback", params={"code": "c0de", "state": query["state"][0]})
    want = [*REQUIRED_SCOPES, "Mail.ReadWrite"]
    assert urlsplit(r.headers["location"]).netloc == "login.microsoftonline.com"
    assert "Mail.ReadWrite" in query["scope"][0] and "Files" not in query["scope"][0]
    assert asked == [want]
    assert "Your assistant can now use pat@example.org" in done.text
    assert await ms.is_microsoft_connected(deck.uid)


def test_a_served_users_refresh_asks_only_what_they_granted(monkeypatch):
    from captain_claw.flight_deck import microsoft_oauth_routes as ms
    from captain_claw.microsoft_oauth import REQUIRED_SCOPES, MicrosoftOAuthTokens

    tokens = MicrosoftOAuthTokens(access_token="a", refresh_token="r",
                                  scope="https://graph.microsoft.com/Mail.ReadWrite openid")
    client = {"scopes": ["Mail.ReadWrite", "Files.ReadWrite.All"]}
    monkeypatch.delenv("FD_SERVING", raising=False)
    assert ms._refresh_scopes(tokens, client) == client["scopes"]
    monkeypatch.setenv("FD_SERVING", "1")
    assert set(ms._refresh_scopes(tokens, client)) == {*REQUIRED_SCOPES, "Mail.ReadWrite"}


# ── The inbox form ───────────────────────────────────────────────────


async def _open_imap(c: httpx.AsyncClient) -> str:
    r = await c.post(await _link(c, "imap"), headers=BROWSER)
    assert r.status_code == 303 and r.headers["location"] == "/link/connect"
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("fd_connect=") and "HttpOnly" in cookie and "Secure" in cookie
    assert "Path=/link/connect" in cookie and "samesite=lax" in cookie.lower()
    page = await c.get("/link/connect")
    assert page.status_code == 200 and "Connect your inbox" in page.text
    return page.text.split('name="form" value="', 1)[1].split('"', 1)[0]


@pytest.fixture
def mail_server(monkeypatch):
    """A public mail server that takes any password; the logins it saw."""
    from captain_claw.flight_deck import imap_routes
    from captain_claw.flight_deck import serving_connect as sc

    seen: list = []

    def test_account(acct):
        seen.append((acct.imap_host, acct.password))
        return {"imap": {"ok": True, "roles": []}, "smtp": {"ok": True}}

    async def public(host, port):
        return "" if host.endswith("example.com") else f"{host} isn't a public address."

    monkeypatch.setattr(imap_routes.imap_mail, "test_account", test_account)
    monkeypatch.setattr(sc, "public_host_problem", public)
    return seen


async def test_an_inbox_connects_with_its_password_sealed(deck, mail_server):
    from captain_claw.flight_deck import imap_routes

    async with _client() as c:
        form = await _open_imap(c)
        r = await c.post("/link/connect", headers=BROWSER, data={
            "form": form, "email": "pat@example.com", "password": "app-pass-1",
            "imap_host": "imap.example.com", "smtp_host": "smtp.example.com"})
        after = await c.get("/link/connect")
    assert r.status_code == 200 and "Your assistant can now use pat@example.com" in r.text
    assert mail_server == [("imap.example.com", "app-pass-1")]
    recs = await imap_routes._load(deck.db, deck.uid)
    assert [(x["email"], x["agents"]) for x in recs] == [("pat@example.com", [])]
    assert "app-pass-1" not in json.dumps(recs)
    assert after.status_code == 410  # the page is spent
    events = await _events(deck.db, deck.link["id"])
    assert [(e["type"], e["account"], e["connected"]) for e in events] == [("account", "imap", True)]
    assert "app-pass-1" not in json.dumps(events)


async def test_a_mail_server_must_be_a_public_address():
    from captain_claw.flight_deck import serving_connect as sc

    assert await sc.public_host_problem("127.0.0.1", 993) == "127.0.0.1 isn't a public address."
    assert await sc.public_host_problem("10.1.2.3", 993) == "10.1.2.3 isn't a public address."
    assert await sc.public_host_problem("169.254.169.254", 993) == "169.254.169.254 isn't a public address."
    assert await sc.public_host_problem("8.8.8.8", 993) == ""


async def test_an_inbox_on_a_private_address_is_refused(deck, mail_server):
    async with _client() as c:
        form = await _open_imap(c)
        r = await c.post("/link/connect", headers=BROWSER, data={
            "form": form, "email": "pat@example.com", "password": "x", "imap_host": "127.0.0.1"})
    assert r.status_code == 400 and "127.0.0.1 isn&#x27;t a public address." in r.text
    assert mail_server == []


async def test_the_form_needs_its_page(deck, mail_server):
    async with _client() as c:
        await _open_imap(c)
        forged = await c.post("/link/connect", headers=BROWSER, data={
            "form": "guess", "email": "pat@example.com", "password": "x", "imap_host": "imap.example.com"})
    async with _client() as other:  # another browser: no cookie
        cookieless = await other.post("/link/connect", headers=BROWSER, data={"form": "x"})
    assert forged.status_code == cookieless.status_code == 410
    assert mail_server == []


async def test_an_oversized_form_is_refused(deck, mail_server):
    async with _client() as c:
        form = await _open_imap(c)
        r = await c.post("/link/connect", headers=BROWSER, data={
            "form": form, "email": "pat@example.com", "password": "x", "imap_host": "imap.example.com",
            "smtp_username": "x" * 30_000})
    async with _client() as other:  # no page in this browser: refused before the body is read
        cookieless = await other.post("/link/connect", headers=BROWSER, data={"form": "x", "pad": "x" * 30_000})
    assert r.status_code == 413 and cookieless.status_code == 410
    assert mail_server == []


async def test_empty_server_settings_are_looked_up(deck, mail_server, monkeypatch):
    from captain_claw.flight_deck import imap_routes

    async def suggest(email="", _user=None):
        return {"imap_host": "imap.example.com", "imap_port": 993, "imap_security": "ssl",
                "smtp_host": "smtp.example.com", "smtp_port": 465, "smtp_security": "ssl", "source": "preset"}

    monkeypatch.setattr(imap_routes, "imap_suggest", suggest)
    async with _client() as c:
        form = await _open_imap(c)
        r = await c.post("/link/connect", headers=BROWSER, data={
            "form": form, "email": "pat@example.com", "password": "pw"})
    assert r.status_code == 200 and mail_server == [("imap.example.com", "pw")]


# ── Connected accounts, and disconnecting them ───────────────────────


async def test_the_user_sees_and_disconnects_their_accounts(deck, mail_server, monkeypatch):
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import imap_routes
    from captain_claw.google_oauth import GoogleOAuthTokens

    revoked: list = []

    async def revoke(token):
        revoked.append(token)

    monkeypatch.setattr(g, "revoke_token", revoke)
    await g._store_tokens(deck.db, deck.uid, GoogleOAuthTokens(access_token="a", refresh_token="rt-1",
                                                              expires_at=time.time() + 3600))
    await g._store_user(deck.db, deck.uid, {"sub": "g-1", "email": "pat@example.com"})
    async with _client() as c:
        form = await _open_imap(c)
        await c.post("/link/connect", headers=BROWSER, data={
            "form": form, "email": "pat@example.com", "password": "pw", "imap_host": "imap.example.com",
            "smtp_host": "smtp.example.com"})
        inbox = (await imap_routes._load(deck.db, deck.uid))[0]["id"]
        r = await c.post(await _link(c, "disconnect"), headers=BROWSER)
        page = await c.get("/link/connect")
        form = page.text.split('name="form" value="', 1)[1].split('"', 1)[0]
        assert "Google · pat@example.com" in page.text and "Email · pat@example.com" in page.text
        off = await c.post("/link/connect", headers=BROWSER, data={"form": form, "account": "imap", "id": inbox})
        off2 = await c.post("/link/connect", headers=BROWSER, data={"form": form, "account": "google"})
    assert r.status_code == 303 and off.status_code == off2.status_code == 200
    assert "Disconnected." in off2.text and "Google ·" not in off2.text
    assert await imap_routes._load(deck.db, deck.uid) == []
    assert not await g.is_google_connected(deck.uid) and revoked == ["rt-1"]
    events = [(e["account"], e["connected"]) for e in await _events(deck.db, deck.link["id"])]
    assert events == [("imap", True), ("imap", False), ("google", False)]


# ── connect_needed: the agent tried an account tool ──────────────────


async def _needed(c: httpx.AsyncClient, account: str, auth: str = "proc-u1") -> httpx.Response:
    return await c.post("/fd/serving/connect-needed", headers={"X-Agent-Auth": auth}, json={"account": account})


async def test_connect_needed_sends_a_fresh_link_once_in_a_while(deck):
    from captain_claw.flight_deck import serving_connect as sc

    async with _client() as c:
        first = await _needed(c, "google")
        again = await _needed(c, "google")
        inbox = await _needed(c, "imap")
        events = await _events(deck.db, deck.link["id"])
        page = await c.get(urlsplit(events[0]["url"]).path)
        for k in list(sc._needed):
            sc._needed[k] -= sc.NEEDED_EVERY_S + 1
        later = await _needed(c, "google")
    assert first.json()["sent"] is True and "sent to them in Shop" in first.json()["text"]
    assert again.json()["sent"] is False and "a few minutes ago" in again.json()["text"]
    assert inbox.json()["sent"] is True and later.json()["sent"] is True
    kinds = [(e["type"], e["user"], e["account"]) for e in await _events(deck.db, deck.link["id"])]
    assert kinds == [("connect_needed", "u1", "google"), ("connect_needed", "u1", "imap"),
                     ("connect_needed", "u1", "google")]
    assert events[0]["url"].startswith(f"{APP}/link/connect/") and events[0]["expires_at"]
    assert "Pat needs to connect their Google account" in events[0]["text"]
    assert page.status_code == 200 and "Connect your Google account" in page.text


async def test_connect_needed_only_for_a_served_users_own_process(deck):
    deck.callers["stray"] = (True, deck.uid, "helper")
    async with _client() as c:
        manager = await _needed(c, "google", auth="mgr-agent")
        stray = await _needed(c, "google", auth="stray")
        unknown = await _needed(c, "dropbox")
    assert manager.status_code == stray.status_code == 403 and unknown.status_code == 400
    assert await _events(deck.db, deck.link["id"]) == []


async def test_connect_needed_when_it_cant_be_sent(deck, monkeypatch):
    from captain_claw.flight_deck import google_oauth_routes as g

    async with _client() as c:
        monkeypatch.delenv("FD_PUBLIC_URL")
        no_address = await _needed(c, "google")
        monkeypatch.setenv("FD_PUBLIC_URL", APP)
        await deck.db.set_system_setting(g._K_CLIENT_ID, "")
        no_app = await _needed(c, "google")
    for r in (no_address, no_app):
        assert r.json()["sent"] is False and "can't be connected from here" in r.json()["text"]
    assert await _events(deck.db, deck.link["id"]) == []


async def test_connect_needed_once_connected(deck, monkeypatch):
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.google_oauth import GoogleOAuthTokens

    await g._store_tokens(deck.db, deck.uid, GoogleOAuthTokens(access_token="a", refresh_token="r",
                                                              expires_at=time.time() + 3600))
    async with _client() as c:
        r = await _needed(c, "google")
    assert r.json() == {"sent": False, "text": "The user's Google account is connected now: try again."}


async def test_events_go_on_the_systems_socket_and_wait_for_it(deck):
    from captain_claw.flight_deck import agent_link as al
    from captain_claw.flight_deck import agent_link_http

    class Sock:
        closed = False

        def __init__(self):
            self.sent: list = []
            self.link = deck.link

        async def send_json(self, obj):
            self.sent.append(obj)

    sock = Sock()
    al._systems[deck.link["id"]] = sock
    async with _client() as c:
        await _needed(c, "google")
    frame = sock.sent[0]
    assert frame["type"] == "connect_needed" and frame["user"] == "u1" and frame["account"] == "google"
    assert "re" not in frame and "files" not in frame
    rows = await deck.db.link_events_after(deck.link["id"], 0)
    assert rows[0]["delivered"] == "socket"

    del al._systems[deck.link["id"]]
    async with _client() as c:
        await _needed(c, "imap")
    stale = await deck.db.add_link_event(deck.link["id"], "connect_needed", "", {
        "user": "u1", "account": "microsoft", "url": "x", "expires_at": "2020-01-01T00:00:00Z"})
    late = Sock()
    await agent_link_http.send_system_backlog(late)
    assert [f["account"] for f in late.sent] == ["imap"]  # not the one whose link ran out
    assert stale["seq"] not in [f["seq"] for f in late.sent]


# ── The deck's app: a scope change on a serving deck ─────────────────


async def test_a_narrower_app_disconnects_only_grants_beyond_it(deck):
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.google_oauth import GoogleOAuthTokens

    await _add_user(deck.db, "u2")
    await g._store_tokens(deck.db, deck.uid, GoogleOAuthTokens(
        access_token="a", refresh_token="r", scope=f"openid https://www.googleapis.com/auth/userinfo.email "
                                                  f"{G}gmail.readonly {G}gmail.compose"))
    await g._store_tokens(deck.db, "u2", GoogleOAuthTokens(access_token="a", refresh_token="r",
                                                           scope=f"openid {G}drive.file"))
    out = await g.google_config_post(g.GoogleConfigUpdate(scopes=["openid", "email", G + "drive.file"]),
                                     _admin={"id": "mgr", "role": "admin"})
    assert out["scopes_changed"] is True
    assert await g._load_tokens(deck.db, deck.uid) is None
    assert await g._load_tokens(deck.db, "u2") is not None


async def test_a_narrower_microsoft_app_too(deck):
    from captain_claw.flight_deck import microsoft_oauth_routes as ms
    from captain_claw.microsoft_oauth import MicrosoftOAuthTokens

    await _add_user(deck.db, "u2")
    await ms._store_tokens(deck.db, deck.uid, MicrosoftOAuthTokens(
        access_token="a", refresh_token="r", scope="https://graph.microsoft.com/Files.ReadWrite.All openid"))
    await ms._store_tokens(deck.db, "u2", MicrosoftOAuthTokens(
        access_token="a", refresh_token="r", scope="https://graph.microsoft.com/Mail.ReadWrite"))
    out = await ms.microsoft_config_post(ms.MicrosoftConfigUpdate(scopes=["Mail.ReadWrite"]),
                                         _admin={"id": "mgr", "role": "admin"})
    assert out["disconnected_all"] is False
    assert await ms._load_tokens(deck.db, deck.uid) is None
    assert await ms._load_tokens(deck.db, "u2") is not None


# ── The agent side: account tools stay listed and ask ────────────────


@pytest.fixture
def served(tmp_path, monkeypatch):
    from captain_claw import serving
    from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

    class Mail(Tool):
        name = "google_mail"
        description = "Gmail"
        parameters = {"type": "object", "properties": {}}

        async def execute(self, **kwargs):
            return ToolResult(success=True, content="mail")

    reg = ToolRegistry(base_path=tmp_path)
    reg.register(Mail(), metadata={"requires_google": True})
    asked: list = []

    async def connect_needed(account):
        asked.append(account)
        return "A link was sent."

    monkeypatch.setattr(serving, "connect_needed", connect_needed)
    monkeypatch.setattr(serving, "tool_allowed", lambda name: True)
    monkeypatch.setattr(serving, "allowed_tools", lambda cfg=None: frozenset({"google_mail"}))
    return types.SimpleNamespace(reg=reg, asked=asked, serving=serving)


async def test_a_served_agent_keeps_its_account_tools_and_asks(served, monkeypatch, tmp_path):
    from captain_claw.exceptions import ToolBlockedError

    monkeypatch.delenv(served.serving.TEMPLATE_ENV, raising=False)
    assert "google_mail" not in served.reg.list_tools()
    monkeypatch.setenv(served.serving.TEMPLATE_ENV, str(tmp_path))
    assert "google_mail" in served.reg.list_tools()
    with pytest.raises(ToolBlockedError) as exc:
        await served.reg._execute_call("google_mail", {}, runtime_base_path=tmp_path)
    assert "A link was sent." in str(exc.value) and served.asked == ["google"]


async def test_the_agent_asks_the_deck(monkeypatch):
    from captain_claw import serving

    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content), request.headers.get("x-agent-auth")))
        return httpx.Response(200, json={"sent": True, "text": "Sent to them in Shop."})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("FD_URL", "http://127.0.0.1:9")
    monkeypatch.setattr("captain_claw.fd_client._agent_web_auth_token", lambda: "proc-u1")
    assert await serving.connect_needed("google") == "Sent to them in Shop."
    assert seen == [("/fd/serving/connect-needed", {"account": "google"}, "proc-u1")]
    monkeypatch.delenv("FD_URL")
    assert "can't be connected from here" in await serving.connect_needed("imap")
