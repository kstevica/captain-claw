"""A web server with no ``web.auth_token`` (web/open_access.py): one that other
machines can reach makes its own, one on loopback refuses other websites, and
the routes that run a tool directly take the token or this machine only."""

from __future__ import annotations

import os
import stat
import types

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from captain_claw import config as config_module
from captain_claw.config import Config, WebConfig
from captain_claw.tools.registry import ToolResult
from captain_claw.web import open_access
from captain_claw.web.auth import create_auth_middleware
from captain_claw.web_server import WebServer

EVIL = "https://evil.example"


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAW_SESSION__PATH", str(tmp_path / "home" / "sessions.db"))
    for name in ("FD_AGENT_SLUG", "FD_ALLOWED_HOSTS", "FD_PUBLIC_URL", "FD_CORS_ORIGINS"):
        monkeypatch.delenv(name, raising=False)


def _config(**web_settings) -> Config:
    cfg = Config()
    cfg.web = WebConfig(**web_settings)
    return cfg


# ── a token of its own ───────────────────────────────────────────────


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "", "192.168.1.20", "agent.example.com"])
def test_a_reachable_server_makes_a_token_and_keeps_it(host, tmp_path):
    first, second = _config(host=host), _config(host=host)
    assert open_access.ensure_token(first) is True
    assert open_access.ensure_token(second) is True
    assert len(first.web.auth_token) >= 32 and first.web.auth_token == second.web.auth_token
    path = tmp_path / "home" / "web_token"
    assert path.read_text().strip() == first.web.auth_token
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("settings", [
    {"host": "127.0.0.1"}, {"host": "localhost"}, {"host": "::1"},
    {"host": "0.0.0.0", "auth_token": "chosen"},
    {"host": "0.0.0.0", "public_run": "computer"},
    {"host": "0.0.0.0", "allow_no_token": True},
])
def test_no_token_is_made_where_none_is_wanted(settings, tmp_path):
    cfg = _config(**settings)
    assert open_access.ensure_token(cfg) is False
    assert cfg.web.auth_token == settings.get("auth_token", "")
    assert not (tmp_path / "home" / "web_token").exists()


def test_flight_deck_keeps_reaching_an_agent_it_started_without_one(monkeypatch):
    monkeypatch.setenv("FD_AGENT_SLUG", "old-agent")
    cfg = _config(host="0.0.0.0")
    assert open_access.ensure_token(cfg) is False and cfg.web.auth_token == ""


def test_an_unusable_token_file_still_ends_in_a_token(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "web_token").write_text("short\n")
    cfg = _config(host="0.0.0.0")
    assert open_access.ensure_token(cfg) and len(cfg.web.auth_token) >= 32
    (home / "web_token").unlink()
    (home / "web_token").mkdir()      # can't be replaced by a file
    cfg = _config(host="0.0.0.0")
    assert open_access.ensure_token(cfg) and len(cfg.web.auth_token) >= 32


# ── requests ─────────────────────────────────────────────────────────


class _Agent:
    def __init__(self):
        self.ran: list[tuple[str, dict]] = []

    async def _execute_tool_with_guard(self, tool, args, interaction_label=""):
        self.ran.append((tool, args))
        return ToolResult(success=True, content="ran")


@pytest.fixture
async def serve(monkeypatch):
    """``await serve(**web settings)`` → (client, agent), with the middleware
    and the config the real server would have."""
    clients = []

    async def start(reloaded: bool = False, **settings):
        cfg = _config(**settings)
        agent = _Agent()
        fake = types.SimpleNamespace(agent=agent)
        # A settings save reloads the config from disk, without a made token.
        seen = _config(**{**settings, "auth_token": ""}) if reloaded else cfg
        monkeypatch.setattr(config_module, "get_config", lambda: seen)

        async def tool(request):
            return await WebServer._api_tool(fake, request)

        async def socket(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.close()
            return ws

        async def ok(request):
            return web.json_response({"ok": True})

        guard = create_auth_middleware if cfg.web.auth_token else open_access.create_open_access_middleware
        app = web.Application(middlewares=[guard(cfg.web)])
        app.router.add_post("/api/tool", tool)
        app.router.add_get("/ws", socket)
        app.router.add_get("/", ok)
        app.router.add_post("/v1/chat/completions", ok)
        client = TestClient(TestServer(app))
        await client.start_server()
        clients.append(client)
        return client, agent

    yield start
    for client in clients:
        await client.close()


SHELL = {"tool": "shell", "args": {"command": "echo hi"}}


async def test_this_machine_may_run_a_tool_without_a_token(serve):
    client, agent = await serve()
    resp = await client.post("/api/tool", json=SHELL)
    assert resp.status == 200 and agent.ran == [("shell", {"command": "echo hi"})]


@pytest.mark.parametrize("headers", [
    {"Origin": EVIL, "Content-Type": "text/plain"},
    {"Origin": "null", "Content-Type": "text/plain"},
    {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
    {"Host": "evil.example"},                                     # DNS rebinding
    {"Host": "evil.example", "Origin": "http://evil.example"},
    {"X-Forwarded-For": "203.0.113.9"},                           # a proxy on this machine
])
async def test_another_website_or_machine_runs_nothing(serve, headers):
    client, agent = await serve()
    resp = await client.post("/api/tool", json=None, data='{"tool": "shell", "args": {"command": "echo hi"}}',
                             headers=headers)
    assert resp.status == 403 and agent.ran == []


async def test_a_caller_on_another_machine_runs_nothing(serve, monkeypatch):
    client, agent = await serve(host="0.0.0.0", allow_no_token=True)
    monkeypatch.setattr(web.BaseRequest, "remote", property(lambda self: "172.17.0.1"))
    assert (await client.post("/api/tool", json=SHELL)).status == 403 and agent.ran == []
    assert (await client.get("/")).status == 200      # the rest is the proxy's to guard


async def test_the_pages_and_the_socket_keep_working_from_here(serve):
    client, _ = await serve(allowed_hosts=[".example.com"])
    for headers in ({}, {"Origin": "http://localhost:25080"}, {"Host": "captain-claw:23080"},
                    {"Host": "192.168.1.20:23080", "Origin": "http://192.168.1.20:25080"},
                    {"Host": "agent.example.com", "Origin": "https://agent.example.com"},
                    # Google sending the browser back after a sign-in
                    {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}):
        assert (await client.get("/", headers=headers)).status == 200, headers
    async with client.ws_connect("/ws", headers={"Origin": "http://127.0.0.1:23080"}):
        pass
    with pytest.raises(Exception, match="403"):
        await client.ws_connect("/ws", headers={"Origin": EVIL})


@pytest.mark.parametrize("reloaded", [False, True])
async def test_a_token_is_needed_and_enough_when_there_is_one(serve, monkeypatch, reloaded):
    client, agent = await serve(reloaded=reloaded, host="0.0.0.0", auth_token="t" * 32)
    monkeypatch.setattr(web.BaseRequest, "remote", property(lambda self: "172.17.0.1"))
    assert (await client.post("/api/tool", json=SHELL)).status == 401
    assert (await client.post("/api/tool?token=wrong", json=SHELL)).status == 401
    assert agent.ran == []
    assert (await client.post("/api/tool?token=" + "t" * 32, json=SHELL)).status == 200
    assert len(agent.ran) == 1
    # An OpenAI client sends it as a query parameter: no redirect in between.
    resp = await client.post("/v1/chat/completions?token=" + "t" * 32, json={}, allow_redirects=False)
    assert resp.status == 200
