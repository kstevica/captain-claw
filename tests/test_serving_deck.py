"""Serving decks, the deck side (P2 of docs/serving-closed-agents-plan.md).

serving_deck.py: the route wall, templates, end users as deck users of their
own; serving_routes.py: the link-keyed user API; server.py: a served user's
process recorded with ``owner`` = that user. The plan's P2 test is here: a
user's process with nothing connected asks for Gmail and gets a refusal,
never the manager's mailbox.

Every deck test runs on a temporary DB and FD_DATA_DIR; nothing is spawned
(Popen is faked where a start is under test).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
import yaml
from starlette.requests import Request

from captain_claw.flight_deck import serving_deck

# ── the wall ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("method,path", [
    ("POST", "/link/users"),
    ("POST", "/link/messages"),
    ("GET", "/link/users/ext-1"),
    ("POST", "/fd/auth/login"),
    ("GET", "/fd/auth/status"),
    ("GET", "/fd/admin/users"),
    ("GET", "/fd/links"),
    ("PATCH", "/fd/links/abc"),
    ("GET", "/fd/google/access_token"),
    ("GET", "/fd/imap/accounts"),
    ("POST", "/fd/deep-memory/agent/search"),
    ("POST", "/fd/processes/srv-0123456789abcdef/announce-port"),
    ("GET", "/fd/health"),
    ("GET", "/"),
    ("GET", "/assets/index-abc.js"),
    ("GET", "/console/users"),
    ("GET", "/favicon.ico"),
])
def test_wall_lets_through(method, path):
    assert not serving_deck.route_refused(method, path)


@pytest.mark.parametrize("method,path", [
    ("GET", "/fd/processes"),
    ("POST", "/fd/processes/spawn"),
    ("POST", "/fd/processes/srv-0123456789abcdef/stop"),
    ("GET", "/fd/agent-config/process/helper"),
    ("GET", "/fd/lesson-proposals"),
    ("GET", "/fd/linksx"),           # a prefix is a whole path segment
    ("GET", "/fd/googlex/access_token"),
    ("GET", "/fd/vfs/list"),
    ("POST", "/"),                   # the page is read, never posted to
    ("POST", "/assets/x.js"),
    ("GET", "/fd/agent-ws/24101"),
    ("GET", "/api/anything"),
])
def test_wall_refuses(method, path):
    assert serving_deck.route_refused(method, path)


async def _inner(scope, receive, send):
    if scope["type"] == "websocket":
        await send({"type": "websocket.accept"})
        return
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inner"})


async def test_wall_middleware_http():
    app = serving_deck.ServingGuardMiddleware(_inner)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fd.test") as c:
        ok = await c.post("/link/users")
        refused = await c.get("/fd/processes")
    assert ok.status_code == 200 and ok.text == "inner"
    assert refused.status_code == 404
    assert refused.json() == {"detail": serving_deck.REFUSED}


@pytest.mark.parametrize("path,passes", [("/link/ws", True), ("/fd/ws", False), ("/fd/agent-ws/1", False)])
async def test_wall_middleware_websocket(path, passes):
    app = serving_deck.ServingGuardMiddleware(_inner)
    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "websocket.connect"}

    await app({"type": "websocket", "path": path, "root_path": ""}, receive, send)
    assert sent == ([{"type": "websocket.accept"}] if passes
                    else [{"type": "websocket.close", "code": 4404}])


def test_apply_env_only_on_a_serving_deck(monkeypatch):
    monkeypatch.delenv("FD_SERVING", raising=False)
    monkeypatch.setenv("FD_CREW", "on")
    serving_deck.apply_env()
    assert serving_deck.active() is False
    import os

    assert os.environ["FD_CREW"] == "on"
    monkeypatch.setenv("FD_SERVING", "1")
    for key in serving_deck._FORCED_ENV:
        monkeypatch.setenv(key, "whatever")  # monkeypatch restores them after
    serving_deck.apply_env()
    assert os.environ["FD_CREW"] == "off"
    assert os.environ["FD_SCHEDULER_DISABLED"] == "true"


# ── templates and users ──────────────────────────────────────────────


def _template(data: Path, agent: str = "helper", version: str = "v1", *, current: bool = True) -> Path:
    folder = data / "templates" / agent / version
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.dump({"model": {"provider": "anthropic", "model": "claude-haiku-5-5"}}))
    if current:
        (data / "templates" / agent / "current").write_text(version + "\n")
    return folder


def test_current_template(tmp_path):
    assert serving_deck.current_template(tmp_path, "helper") is None
    folder = _template(tmp_path)
    assert serving_deck.current_template(tmp_path, "helper") == ("v1", folder.resolve())
    (tmp_path / "templates" / "helper" / "current").write_text("v2")
    assert serving_deck.current_template(tmp_path, "helper") is None     # no such version
    (tmp_path / "templates" / "helper" / "v2").mkdir()
    assert serving_deck.current_template(tmp_path, "helper") is None     # no config in it
    (tmp_path / "templates" / "helper" / "current").write_text("../other")
    assert serving_deck.current_template(tmp_path, "helper") is None
    assert serving_deck.current_template(tmp_path, "../helper") is None
    assert serving_deck.current_template(tmp_path, "Helper") is None


def test_template_folder(tmp_path):
    root = (tmp_path / "templates" / "helper").resolve()
    assert serving_deck.template_folder(tmp_path, "helper@v1") == root / "v1"
    for bad in ("helper", "helper@", "helper@../x", "../x@v1", "Helper@v1", "", "helper@v1/../../x"):
        assert serving_deck.template_folder(tmp_path, bad) is None, bad


def test_user_helpers():
    a = serving_deck.user_key("m1", "helper", "ext-1")
    assert a == serving_deck.user_key("m1", "helper", "ext-1")
    assert len({a, serving_deck.user_key("m2", "helper", "ext-1"),
                serving_deck.user_key("m1", "other", "ext-1"),
                serving_deck.user_key("m1", "helper", "ext-2")}) == 4
    # No joining trick makes two different users one.
    assert serving_deck.user_key("m1", "helper", "a") != serving_deck.user_key("m1", "helpe", "ra")
    assert serving_deck.slug_for(a) == "srv-" + a[:16]
    assert serving_deck.email_for(a).endswith("@serving.invalid")
    assert serving_deck.clean_external_id(42) == "42"
    assert serving_deck.clean_external_id("  ext-1 ") == "ext-1"
    for bad in (True, None, "", "  ", "x" * 201, "a\nb", "a\x00b", ["x"], 1.5):
        assert serving_deck.clean_external_id(bad) == "", bad
    assert serving_deck.clean_name("  Ana \n  K.  ") == "Ana K."
    assert serving_deck.is_serving_user({"metadata": json.dumps(serving_deck.serving_metadata("helper", "m1"))})
    assert not serving_deck.is_serving_user({"metadata": "{}"})
    assert not serving_deck.is_serving_user({"metadata": "not json"})
    assert not serving_deck.is_serving_user(None)


def test_manager_of():
    entry = serving_deck.registry_entry(slug="srv-x", agent="helper", version="v1", user_id="u1",
                                        manager_id="m1", home=Path("/h"), web_port=24100, web_auth="t")
    assert entry["owner"] == "u1" and serving_deck.manager_of(entry) == "m1"
    assert serving_deck.manager_of({"owner": "o1"}) == "o1"
    assert serving_deck.manager_of(None) == ""


def test_remove_home_only_inside_homes(tmp_path):
    home = tmp_path / "homes" / "helper" / "k1"
    serving_deck.make_home(home)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert serving_deck.remove_home(tmp_path, outside) is False and outside.is_dir()
    assert serving_deck.remove_home(tmp_path, tmp_path / "homes") is False
    assert serving_deck.remove_home(tmp_path, "") is False
    assert serving_deck.remove_home(tmp_path, home) is True and not home.exists()


# ── the deck ─────────────────────────────────────────────────────────

LINK_KEY = "cc_link_" + "k" * 40
OTHER_LINK_KEY = "cc_link_" + "o" * 40


async def _add_user(db, uid: str, role: str = "user", created: str = "2026-01-01T00:00:00Z") -> None:
    await db._db.execute(
        "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
        " VALUES (?, ?, 'h', ?, ?, ?, ?)", (uid, f"{uid}@x.co", uid, role, created, created))
    await db._db.commit()


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from captain_claw.flight_deck import agent_secret, google_oauth_routes, rate_limiter, server
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck.db import FlightDeckDB

    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    fd_auth.set_auth_db(db)
    await _add_user(db, "mgr", role="admin")
    await _add_user(db, "other-mgr", created="2026-01-02T00:00:00Z")
    await db.create_agent_link("mgr", name="Shop", agent_slug="helper", instructions="",
                               key_hash=fd_auth.hash_token(LINK_KEY), key_hint="kkkk")
    await db.create_agent_link("other-mgr", name="Other", agent_slug="helper", instructions="",
                               key_hash=fd_auth.hash_token(OTHER_LINK_KEY), key_hint="oooo")
    data = tmp_path / "fd-data"
    data.mkdir()
    _template(data)
    monkeypatch.setenv("FD_SERVING", "1")
    # Process starts here are about what starts and where; the OS sandbox around
    # them is test_serving_sandbox.py's.
    monkeypatch.setenv("FD_SERVING_SANDBOX", "off")
    # Plain processes here; the forked start is test_serving_fork.py's.
    monkeypatch.setenv("FD_SERVING_FORK", "off")
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.delenv("FD_AGENT_SHARED_SECRET", raising=False)
    # A process start hands it the agent secret: this deck's own, never the real one.
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    agent_secret.reset_cache_for_tests()
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(google_oauth_routes, "_primary_owner_cache", {"id": None, "at": 0.0})
    # The manager's own, normal agent: what a credential route would answer for them.
    server._save_process_registry({"mgr-agent": {"slug": "mgr-agent", "name": "Mine", "web_port": 24101,
                                                 "web_auth": "mgr-agent-token", "owner": "mgr", "pid": None}})
    try:
        yield db
    finally:
        await db.close()
        fd_auth._db = prev
        agent_secret.reset_cache_for_tests()


def _client(host: str = "203.0.113.9", port: int = 40001):
    from captain_claw.flight_deck import server

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app, client=(host, port)),
                             base_url="http://fd.test")


def _link(key: str = LINK_KEY) -> dict:
    return {"Authorization": f"Bearer {key}"}


async def _served(c, external: str = "ext-1", key: str = LINK_KEY) -> dict:
    """The served user's deck row, registry entry and slug, made through the API."""
    from captain_claw.flight_deck import auth as fd_auth
    from captain_claw.flight_deck import server

    r = await c.post("/link/users", headers=_link(key), json={"user": external, "name": "Ana"})
    assert r.status_code == 200, r.text
    manager = "mgr" if key == LINK_KEY else "other-mgr"
    row = await fd_auth.get_db().get_serving_user(manager, "helper", external)
    slug = serving_deck.slug_for(serving_deck.user_key(manager, "helper", external))
    return {"row": row, "slug": slug, "entry": server._load_process_registry()[slug], "body": r.json()}


async def test_users_api_makes_one_user_once(deck):
    from captain_claw.flight_deck import server

    async with _client() as c:
        first = await _served(c)
        again = await c.post("/link/users", headers=_link(), json={"user": "ext-1"})
        got = await c.get("/link/users/ext-1", headers=_link())
    assert first["body"] == {"user": "ext-1", "created": True, "running": False}
    assert again.json() == {"user": "ext-1", "created": False, "running": False}

    uid = first["row"]["user_id"]
    user = await deck.get_user_by_id(uid)
    assert serving_deck.is_serving_user(user) and user["role"] == "user"
    assert user["email"].endswith("@serving.invalid") and user["display_name"] == "Ana"
    assert json.loads(user["metadata"]) == {"serving": {"agent": "helper", "manager": "mgr"}}

    entry = first["entry"]
    assert entry["owner"] == uid != "mgr"
    assert entry["manager"] == "mgr" and entry["template"] == "helper@v1"
    assert entry["stopped"] is True and entry["web_auth"] and entry["web_port"] >= 24080
    assert entry["web_auth"] != "mgr-agent-token"
    home = Path(entry["serving"]["home"])
    assert home == server.DATA_DIR / "homes" / "helper" / serving_deck.user_key("mgr", "helper", "ext-1")
    assert (home / ".captain-claw").is_dir() and (home / "workspace").is_dir()
    assert first["row"]["home"] == str(home)

    body = got.json()
    assert got.status_code == 200 and body["template"] == "helper@v1" and body["running"] is False
    assert body["last_seen_at"]  # the second POST touched it


async def test_users_api_keeps_managers_apart(deck):
    async with _client() as c:
        mine = await _served(c)
        theirs = await _served(c, key=OTHER_LINK_KEY)
        # One manager's link can't see the other's user of the same id.
        await c.delete("/link/users/ext-1", headers=_link(OTHER_LINK_KEY))
        still = await c.get("/link/users/ext-1", headers=_link())
    assert mine["row"]["user_id"] != theirs["row"]["user_id"]
    assert mine["entry"]["web_auth"] != theirs["entry"]["web_auth"]
    assert mine["entry"]["web_port"] != theirs["entry"]["web_port"]
    assert still.status_code == 200


async def test_users_api_refusals(deck, monkeypatch):
    async with _client() as c:
        assert (await c.post("/link/users", json={"user": "ext-1"})).status_code == 401
        assert (await c.post("/link/users", headers=_link("cc_link_nope"), json={"user": "x"})).status_code == 401
        assert (await c.post("/link/users", headers=_link(), json={"user": ""})).status_code == 400
        assert (await c.post("/link/users", headers=_link(), json={"user": True})).status_code == 400
        assert (await c.get("/link/users/nobody", headers=_link())).status_code == 404
        assert (await c.post("/link/users/nobody/start", headers=_link())).status_code == 404
        assert (await c.delete("/link/users/nobody", headers=_link())).status_code == 404
        # No template for the link's agent: nobody is made.
        (serving_deck.templates_dir(__import__("captain_claw.flight_deck.server", fromlist=["x"]).DATA_DIR)
         / "helper" / "current").unlink()
        r = await c.post("/link/users", headers=_link(), json={"user": "ext-9"})
        assert r.status_code == 409
        assert await deck.get_serving_user("mgr", "helper", "ext-9") is None
        # Not a serving deck: no such API.
        monkeypatch.delenv("FD_SERVING")
        assert (await c.post("/link/users", headers=_link(), json={"user": "ext-1"})).status_code == 404


async def test_users_api_delete_takes_everything(deck):
    from captain_claw.flight_deck import server

    async with _client() as c:
        made = await _served(c)
        home = Path(made["entry"]["serving"]["home"])
        (home / "workspace" / "notes.md").write_text("theirs")
        log_dir = server.DATA_DIR / "serving-logs" / made["slug"]
        log_dir.mkdir(parents=True)
        r = await c.delete("/link/users/ext-1", headers=_link())
        gone = await c.get("/link/users/ext-1", headers=_link())
    assert r.json() == {"user": "ext-1", "deleted": True}
    assert gone.status_code == 404
    assert not home.exists() and not log_dir.exists()
    assert made["slug"] not in server._load_process_registry()
    assert await deck.get_user_by_id(made["row"]["user_id"]) is None
    assert await deck.get_serving_user_by_id(made["row"]["user_id"]) is None


async def test_a_failed_setup_is_undone(deck, monkeypatch):
    from captain_claw.flight_deck import server

    async def broken(**_kw):
        raise OSError("disk full")

    monkeypatch.setattr(server, "register_serving_process", broken)
    async with _client() as c:
        r = await c.post("/link/users", headers=_link(), json={"user": "ext-1"})
    assert r.status_code == 500
    assert await deck.get_serving_user("mgr", "helper", "ext-1") is None
    assert not (server.DATA_DIR / "homes" / "helper" / serving_deck.user_key("mgr", "helper", "ext-1")).exists()
    async with deck._db.execute("SELECT COUNT(*) FROM users WHERE email LIKE '%@serving.invalid'") as cur:
        assert (await cur.fetchone())[0] == 0


# The plan's P2 test.
async def test_gmail_for_a_served_user_is_theirs_never_the_managers(deck):
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import server
    from captain_claw.google_oauth import GoogleOAuthTokens

    # The deck has a Google app; the manager connected their Gmail, per user
    # and through the deployment-wide (legacy) key the primary owner inherits.
    await deck.set_system_setting(g._K_CLIENT_ID, "client-id")
    await deck.set_system_setting(g._K_CLIENT_SECRET, "client-secret")
    manager_tokens = GoogleOAuthTokens(access_token="MANAGER-MAILBOX-TOKEN", refresh_token="r",
                                       expires_at=time.time() + 3600, scope="gmail")
    await g._store_tokens(deck, "mgr", manager_tokens)
    await deck.set_system_setting(g._K_TOKENS, json.dumps(manager_tokens.to_dict()))

    async with _client() as c:
        made = await _served(c)
    token = made["entry"]["web_auth"]
    assert server._find_agent_by_auth(token) == (True, made["row"]["user_id"], made["slug"])

    async with _client("127.0.0.1") as agent:  # an agent of this deck: loopback
        control = await agent.get("/fd/google/access_token", headers={"X-Agent-Auth": "mgr-agent-token"})
        served = await agent.get("/fd/google/access_token", headers={"X-Agent-Auth": token})
        status = await agent.get("/fd/google/agent_status", headers={"X-Agent-Auth": token})
        mine = await agent.get("/fd/google/agent_status", headers={"X-Agent-Auth": "mgr-agent-token"})
    # The setup does hand out the manager's token — to the manager's own agent.
    assert control.status_code == 200 and control.json()["access_token"] == "MANAGER-MAILBOX-TOKEN"
    # The served user's process asks for its user, who connected nothing.
    assert served.status_code == 404, served.text
    assert served.json()["detail"] == "No stored Google OAuth tokens"
    assert "MANAGER-MAILBOX-TOKEN" not in served.text
    assert status.json()["connected"] is False and mine.json()["connected"] is True


async def test_two_users_of_one_agent_never_reach_each_others_accounts(deck):
    """The deck side of the leak test (§8): every credential route a served
    user's process may call answers for its own user — never the other
    user's, never the manager's."""
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import imap_routes
    from captain_claw.flight_deck import microsoft_oauth_routes as ms
    from captain_claw.google_oauth import GoogleOAuthTokens
    from captain_claw.microsoft_oauth import MicrosoftOAuthTokens

    await deck.set_system_setting(g._K_CLIENT_ID, "client-id")
    await deck.set_system_setting(g._K_CLIENT_SECRET, "client-secret")
    await deck.set_system_setting(ms._K_CLIENT_ID, "ms-client-id")
    await deck.set_system_setting(ms._K_CLIENT_SECRET, "ms-client-secret")
    async with _client() as c:
        ana, ben =await _served(c, "ext-ana"), await _served(c, "ext-ben")
    people = {"mgr": "MGR", ana["row"]["user_id"]: "ANA", ben["row"]["user_id"]: "BEN"}
    for uid, mark in people.items():
        await g._store_tokens(deck, uid, GoogleOAuthTokens(
            access_token=f"{mark}-GOOGLE", refresh_token="r", expires_at=time.time() + 3600, scope="gmail"))
        await ms._store_tokens(deck, uid, MicrosoftOAuthTokens(
            access_token=f"{mark}-MICROSOFT", refresh_token="r", expires_at=time.time() + 3600,
            scope="openid Mail.ReadWrite User.Read"))
        await imap_routes._save(deck, uid, [{
            "id": f"{mark.lower()}-inbox", "label": mark, "email": f"{mark.lower()}@example.com",
            "imap_host": "imap.example.com", "smtp_host": "", "agents": []}])
    callers = {"MGR": "mgr-agent-token", "ANA": ana["entry"]["web_auth"], "BEN": ben["entry"]["web_auth"]}
    routes = ("/fd/google/access_token", "/fd/google/agent_status", "/fd/microsoft/access_token",
              "/fd/microsoft/agent_status", "/fd/imap/agent_status")
    async with _client("127.0.0.1") as agent:
        for mark, token in callers.items():
            seen = ""
            for route in routes:
                r = await agent.get(route, headers={"X-Agent-Auth": token})
                assert r.status_code == 200, (mark, route, r.text)
                seen += r.text
            assert f"{mark}-GOOGLE" in seen and f"{mark}-MICROSOFT" in seen and f"{mark.lower()}@example.com" in seen
            for other in set(callers) - {mark}:
                assert other not in seen and other.lower() + "@" not in seen, (mark, other)


async def test_deep_memory_and_usage_name_a_served_caller_by_its_token(deck, monkeypatch):
    """No token, or one the deck doesn't know: refused — never the agent
    whose port the call came from (here the manager's)."""
    from fastapi import HTTPException

    from captain_claw.flight_deck import deep_memory_routes as dm

    def request(headers: dict, port: int) -> Request:
        return Request({"type": "http", "method": "POST", "path": "/fd/deep-memory/agent/search",
                        "query_string": b"", "client": ("127.0.0.1", port),
                        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]})

    async with _client() as c:
        made = await _served(c)
    assert dm._agent_owner(request({"X-Agent-Auth": made["entry"]["web_auth"]}, 40000)) == made["row"]["user_id"]
    for headers in ({}, {"X-Agent-Auth": "not-a-token"}):
        with pytest.raises(HTTPException) as exc:
            dm._agent_owner(request(headers, 24101))   # the manager's agent's port
        assert exc.value.status_code == 403
    async with _client("127.0.0.1", 24101) as agent:
        usage = await agent.post("/fd/quota/agent/usage", json={"tokens": 5})
    assert usage.status_code == 403 and "mgr" not in usage.text
    # An older agent on a person's own deck, sending no token: its port, as before.
    monkeypatch.delenv("FD_SERVING")
    assert dm._agent_owner(request({}, 24101)) == "mgr"


async def test_a_served_process_keeps_its_port(deck):
    from captain_claw.flight_deck import server

    async with _client() as c:
        made = await _served(c)
        own = made["entry"]["web_port"]
        body = {"auth": made["entry"]["web_auth"]}
        taken = await c.post(f"/fd/processes/{made['slug']}/announce-port", json={**body, "port": 24101})
        same = await c.post(f"/fd/processes/{made['slug']}/announce-port", json={**body, "port": own})
    assert taken.status_code == 403 and same.status_code == 200
    assert server._load_process_registry()[made["slug"]]["web_port"] == own


async def test_no_google_app_secret_for_a_served_process(deck):
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.google_oauth import GoogleOAuthTokens

    await deck.set_system_setting(g._K_CLIENT_ID, "client-id")
    await deck.set_system_setting(g._K_CLIENT_SECRET, "DECK-APP-SECRET")
    await deck.set_system_setting(g._K_PROJECT_ID, "a-project")
    async with _client() as c:
        made = await _served(c)
    await g._store_tokens(deck, made["row"]["user_id"], GoogleOAuthTokens(
        access_token="a", refresh_token="r", expires_at=time.time() + 3600, scope="cloud-platform"))
    async with _client("127.0.0.1") as agent:
        r = await agent.get("/fd/google/credentials", headers={"X-Agent-Auth": made["entry"]["web_auth"]})
    assert r.status_code == 404 and "DECK-APP-SECRET" not in r.text


async def test_only_an_admin_sets_up_deep_memory(deck):
    from captain_claw.flight_deck import auth as fd_auth

    body = {"host": "typesense.example.com", "port": 443, "protocol": "https", "api_key": "k"}
    async with _client() as c:
        for path, method in (("/fd/deep-memory/connection", "put"), ("/fd/deep-memory/connection/test", "post"),
                             ("/fd/deep-memory/claim-unowned", "post")):
            r = await getattr(c, method)(path, headers={
                "Authorization": f"Bearer {fd_auth.create_access_token('other-mgr')}"},
                **({"json": body} if method == "put" else {}))
            assert r.status_code == 403, (path, r.text)


async def test_served_users_never_sign_in(deck):
    from captain_claw.flight_deck import auth as fd_auth

    async with _client() as c:
        made = await _served(c)
        uid = made["row"]["user_id"]
        user = await deck.get_user_by_id(uid)
        # Even with a password set by hand, and a token minted for them.
        await deck.update_user(uid, password_hash=fd_auth.hash_password("known-pass-123"))
        login = await c.post("/fd/auth/login", json={"email": user["email"], "password": "known-pass-123"})
        me = await c.get("/fd/auth/me", headers={"Authorization": f"Bearer {fd_auth.create_access_token(uid)}"})
        mgr_me = await c.get("/fd/auth/me", headers={"Authorization": f"Bearer {fd_auth.create_access_token('mgr')}"})
    assert login.status_code == 401
    assert me.status_code == 401
    assert mgr_me.status_code == 200


async def test_admins_never_act_for_a_served_user(deck):
    from fastapi import HTTPException

    from captain_claw.flight_deck import auth as fd_auth

    async with _client() as c:
        made = await _served(c)
    admin = await deck.get_user_by_id("mgr")

    def request(target: str) -> Request:
        return Request({"type": "http", "method": "GET", "path": "/fd/processes", "query_string": b"",
                        "headers": [(b"x-fd-act-as", target.encode())]})

    with pytest.raises(HTTPException) as refused:
        await fd_auth.act_as_target(request(made["row"]["user_id"]), admin)
    assert refused.value.status_code == 403
    acted = await fd_auth.act_as_target(request("other-mgr"), admin)  # a person: as before
    assert acted["id"] == "other-mgr"


async def test_served_processes_stay_off_agent_pages(deck):
    from fastapi import HTTPException

    from captain_claw.flight_deck import server

    async with _client() as c:
        made = await _served(c)
    uid = made["row"]["user_id"]
    for who in (uid, "mgr"):
        with pytest.raises(HTTPException) as refused:
            server._verify_process_owner(made["slug"], who)
        assert refused.value.status_code == 404
    assert server._verify_process_owner("mgr-agent", "mgr")["owner"] == "mgr"
    assert [a["slug"] for a in server.byok_owner_agents(uid)] == []


async def test_a_served_process_starts_from_its_template_in_its_home(deck, monkeypatch):
    from captain_claw.flight_deck import server

    async with _client() as c:
        made = await _served(c)
    started: dict = {}

    class FakeProc:
        pid = 4242

        def poll(self):
            return None

    def popen(argv, *, cwd, env, **_kw):
        started.update(argv=argv, cwd=cwd, env=env)
        return FakeProc()

    monkeypatch.setenv("CLAW_MODEL__MODEL", "deck-setting-not-the-agents")
    monkeypatch.setattr(server, "_resolve_cc_web_bin", lambda: "cc-web")
    monkeypatch.setattr(server.subprocess, "Popen", popen)
    entry = dict(made["entry"])
    assert server._start_registered_process(made["slug"], entry) is True
    home = Path(entry["serving"]["home"]).resolve()
    env = started["env"]
    assert started["cwd"] == str(home)
    assert started["argv"] == ["cc-web", "--port", str(entry["web_port"])]
    assert env["HOME"] == str(home)
    assert env["CLAW_TEMPLATE_DIR"] == str((server.DATA_DIR / "templates" / "helper" / "v1").resolve())
    assert env["CLAW_WEB__AUTH_TOKEN"] == entry["web_auth"]
    assert env["FD_OWNER_ID"] == made["row"]["user_id"]
    assert env["FD_AGENT_SLUG"] == made["slug"]
    assert "CLAW_MODEL__MODEL" not in env
    assert (server.DATA_DIR / "serving-logs" / made["slug"]).is_dir()
    assert not any(p.name.endswith(".log") for p in home.rglob("*"))   # the log is the deck's
    assert entry["pid"] == 4242


async def test_a_served_process_is_forked_when_the_parent_is_ready(deck, monkeypatch):
    from captain_claw.flight_deck import server, serving_forker

    async with _client() as c:
        made = await _served(c)
    asked: dict = {}

    def start_user(**kw):
        asked.update(kw)
        return 4343

    monkeypatch.setattr(serving_forker, "wanted", lambda env=None: True)
    monkeypatch.setattr(serving_forker, "start_user", start_user)
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    monkeypatch.setattr(server, "_resolve_cc_web_bin", lambda: "cc-web")
    server._processes[made["slug"]] = object()   # a handle from an earlier plain start
    entry = dict(made["entry"])
    assert server._start_registered_process(made["slug"], entry) is True
    home = Path(entry["serving"]["home"]).resolve()
    assert entry["pid"] == 4343 and made["slug"] not in server._processes
    assert asked["home"] == home and asked["port"] == entry["web_port"]
    assert asked["sandbox"] is None   # this deck runs without the sandbox (FD_SERVING_SANDBOX=off)
    assert asked["env"]["HOME"] == str(home) and asked["env"]["FD_OWNER_ID"] == made["row"]["user_id"]
    assert asked["log_file"].parent == server.DATA_DIR / "serving-logs" / made["slug"]


async def test_without_a_ready_parent_a_served_process_starts_plain(deck, monkeypatch):
    from captain_claw.flight_deck import server, serving_forker

    async with _client() as c:
        made = await _served(c)
    warmed: list = []

    class FakeProc:
        pid = 4444

        def poll(self):
            return None

    monkeypatch.setattr(serving_forker, "wanted", lambda env=None: True)
    monkeypatch.setattr(serving_forker, "start_user", lambda **kw: None)
    monkeypatch.setattr(serving_forker, "warm", lambda data, basics, **kw: warmed.append(basics) or True)
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(server, "_resolve_cc_web_bin", lambda: "cc-web")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    entry = dict(made["entry"])
    assert server._start_registered_process(made["slug"], entry) is True
    assert entry["pid"] == 4444
    # The parent is started for the next one, with no key in its environment.
    assert len(warmed) == 1 and "OPENAI_API_KEY" not in warmed[0] and "PATH" in warmed[0]


async def test_a_serving_deck_runs_no_normal_agent(deck, monkeypatch):
    from captain_claw.flight_deck import server

    (server.DATA_DIR / "mgr-agent").mkdir()
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: pytest.fail("spawned"))
    assert server._start_registered_process("mgr-agent", server._load_process_registry()["mgr-agent"]) is False


async def test_deleting_a_served_user_from_the_console_takes_their_home(deck):
    from captain_claw.flight_deck import server

    async with _client() as c:
        made = await _served(c)
    home = Path(made["entry"]["serving"]["home"])
    removed = await server.remove_agents_of(made["row"]["user_id"])
    assert removed == [made["slug"]]
    assert not home.exists() and made["slug"] not in server._load_process_registry()
    assert "mgr-agent" in server._load_process_registry()


async def test_spend_counts_a_served_users_calls_as_theirs(deck):
    from captain_claw.flight_deck import usage_spend

    async with _client() as c:
        made = await _served(c)
    db_path = Path(made["entry"]["serving"]["home"]) / ".captain-claw" / "sessions.db"
    assert made["slug"] not in usage_spend._agents()      # nothing yet
    db_path.write_bytes(b"")
    assert usage_spend._agents()[made["slug"]] == (made["row"]["user_id"], db_path)


async def test_primary_owner_is_never_a_served_user(deck):
    from captain_claw.flight_deck import server

    async with _client() as c:
        made = await _served(c)
    await deck._db.execute("UPDATE users SET role = 'user' WHERE id = 'mgr'")
    await deck._db.execute("DELETE FROM users WHERE id IN ('mgr', 'other-mgr')")
    await deck._db.commit()
    assert await deck.get_user_by_id(made["row"]["user_id"])
    assert await server._resolve_primary_owner(deck) == ""


async def test_lifespan_refuses_a_serving_deck_without_sign_in(monkeypatch):
    from captain_claw.flight_deck import server

    monkeypatch.setenv("FD_SERVING", "1")
    monkeypatch.setattr(server, "AUTH_ENABLED", False)
    with pytest.raises(RuntimeError, match="FD_SERVING needs sign-in"):
        async with server.lifespan(server.app):
            pass


async def test_users_api_starts_a_process_once(deck, monkeypatch):
    from captain_claw.flight_deck import server

    spawned: list[str] = []

    class FakeProc:
        pid = 99_999_999   # no such process: nothing real is ever signalled

        def poll(self):
            return None

    def popen(argv, *, cwd, **_kw):
        spawned.append(cwd)
        return FakeProc()

    monkeypatch.setattr(server, "_resolve_cc_web_bin", lambda: "cc-web")
    monkeypatch.setattr(server.subprocess, "Popen", popen)
    async with _client() as c:
        first = await c.post("/link/users", headers=_link(), json={"user": "ext-1", "start": True})
        again = await c.post("/link/users/ext-1/start", headers=_link())
    assert first.json() == {"user": "ext-1", "created": True, "running": True}
    assert again.json() == {"user": "ext-1", "running": True}
    slug = serving_deck.slug_for(serving_deck.user_key("mgr", "helper", "ext-1"))
    entry = server._load_process_registry()[slug]
    assert entry["pid"] == FakeProc.pid and "stopped" not in entry
    assert spawned == [entry["serving"]["home"]]
