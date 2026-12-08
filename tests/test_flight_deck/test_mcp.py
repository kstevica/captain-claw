"""End-to-end smoke tests for Flight Deck's MCP layer.

Covers:

* :mod:`captain_claw.flight_deck.mcp_storage` — round-trip CRUD on a
  temp file, including secret masking and atomic-write behaviour.
* :class:`captain_claw.flight_deck.mcp_manager.MCPManager` — handshake
  + tools/list + tools/call against a fake upstream server using
  :class:`httpx.MockTransport` (every :class:`HttpTransport` is routed to
  it, see :func:`_route_upstream`).
* :mod:`captain_claw.flight_deck.mcp_routes` — the FastAPI routes via
  :class:`fastapi.testclient.TestClient` with auth dependency
  overridden, exercising both the admin and agent-facing surfaces.

These tests are deliberately self-contained: they avoid real network,
real disk outside ``tmp_path`` and real Flight Deck auth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from captain_claw.flight_deck import mcp_manager, mcp_routes, mcp_storage, mcp_transport


# ── shared fixtures ─────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _isolate_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect mcp_storage to a temp file for every test."""
    target = tmp_path / "mcp_servers.json"
    monkeypatch.setenv("CAPTAIN_CLAW_FD_MCP_PATH", str(target))
    return target


@pytest.fixture
def reset_manager() -> None:
    """Tear down the global manager before/after each test."""
    if mcp_manager._manager is not None:  # noqa: SLF001
        mcp_manager._manager = None  # noqa: SLF001
    yield
    if mcp_manager._manager is not None:  # noqa: SLF001
        mcp_manager._manager = None  # noqa: SLF001


# ── fake upstream MCP server (httpx MockTransport) ──────────────────


class FakeMCPServer:
    """Tiny in-process MCP server used by manager + route tests.

    Implements just enough JSON-RPC to exercise initialize / tools/list
    / tools/call. The transport handler echoes ``Mcp-Session-Id`` back
    so the manager's session-tracking path is exercised too.
    """

    def __init__(self, tools: list[dict[str, Any]] | None = None) -> None:
        self.tools = tools or [
            {
                "name": "echo",
                "description": "Echo back the input.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                },
            }
        ]
        self.requests: list[dict[str, Any]] = []
        self.session_id = "session-abc"
        self.access_tokens_issued = 0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/oauth/token"):
            self.access_tokens_issued += 1
            return httpx.Response(200, json={"access_token": "tok-123", "token_type": "Bearer"})

        body = json.loads(request.content) if request.content else {}
        self.requests.append({"path": path, "body": body})
        method = body.get("method")

        if method == "initialize":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "serverInfo": {"name": "fake", "version": "0"},
                    },
                },
                headers={"Mcp-Session-Id": self.session_id},
            )
        if method == "notifications/initialized":
            return httpx.Response(202, content=b"")
        if method == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {"tools": self.tools},
                },
            )
        if method == "tools/call":
            params = body.get("params") or {}
            tool = params.get("name")
            args = params.get("arguments") or {}
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"called {tool} with {json.dumps(args, sort_keys=True)}",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(400, json={"error": f"unknown method {method}"})


def _route_upstream(monkeypatch: pytest.MonkeyPatch, transport: httpx.MockTransport) -> None:
    """Send every HTTP MCP transport's requests to ``transport``.

    Each :class:`mcp_transport.HttpTransport` makes its own client lazily,
    so the client is built on first use (inside whichever loop runs it).
    """

    async def _http(self: mcp_transport.HttpTransport) -> httpx.AsyncClient:
        if self._client is None:  # noqa: SLF001
            self._client = httpx.AsyncClient(transport=transport)  # noqa: SLF001
        return self._client  # noqa: SLF001

    monkeypatch.setattr(mcp_transport.HttpTransport, "_http", _http)


# ── storage tests ───────────────────────────────────────────────────


def test_storage_path_is_per_instance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The servers file follows the instance's isolation env, so several
    Flight Decks on one host don't share (and leak) MCP config.

    Precedence: CAPTAIN_CLAW_FD_MCP_PATH > CAPTAIN_CLAW_FD_HOME >
    FD_DATA_DIR > legacy ~/.captain-claw-fd.
    """
    explicit = tmp_path / "explicit.json"
    home = tmp_path / "home"
    data = tmp_path / "data"

    # Explicit file wins over everything.
    monkeypatch.setenv("CAPTAIN_CLAW_FD_MCP_PATH", str(explicit))
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(home))
    monkeypatch.setenv("FD_DATA_DIR", str(data))
    assert mcp_storage._storage_path() == explicit  # noqa: SLF001

    # FD_HOME beats FD_DATA_DIR (mcp_servers.json sits beside agent_secret/apps).
    monkeypatch.delenv("CAPTAIN_CLAW_FD_MCP_PATH", raising=False)
    assert mcp_storage._storage_path() == home.resolve() / "mcp_servers.json"  # noqa: SLF001

    # FD_DATA_DIR is used when FD_HOME is unset — this is what the user's
    # isolated decks set, so each gets its own file.
    monkeypatch.delenv("CAPTAIN_CLAW_FD_HOME", raising=False)
    assert mcp_storage._storage_path() == data.resolve() / "mcp_servers.json"  # noqa: SLF001

    # With no isolation env, fall back to the shared legacy default.
    monkeypatch.delenv("FD_DATA_DIR", raising=False)
    assert mcp_storage._storage_path() == mcp_storage._DEFAULT_PATH  # noqa: SLF001


@pytest.mark.asyncio
async def test_storage_round_trip_with_masking(_isolate_storage: Path) -> None:
    assert mcp_storage.load_servers() == []

    record = await mcp_storage.upsert_server(
        {
            "name": "fricmcp",
            "url": "https://example.com/mcp",
            "client_id": "abc",
            "client_secret": "supersecret",
            "token_endpoint": "/oauth/token",
            "headers": {"X-Custom": "hi"},
        }
    )
    assert record["client_secret"] == "supersecret"
    assert record["added_at"] > 0

    on_disk = json.loads(_isolate_storage.read_text())
    assert len(on_disk) == 1
    assert on_disk[0]["client_secret"] == "supersecret"

    public = mcp_storage.list_servers_public()
    assert public[0]["client_secret"] != "supersecret"
    assert public[0]["client_secret_set"] is True

    # Update preserves added_at on re-insert
    earlier_added = record["added_at"]
    updated = await mcp_storage.upsert_server(
        {
            "name": "fricmcp",
            "url": "https://example.com/mcp/v2",
            "client_id": "abc",
            "client_secret": "newsecret",
        }
    )
    assert updated["url"] == "https://example.com/mcp/v2"
    assert updated["added_at"] == earlier_added

    # Delete returns True only when something was removed
    assert await mcp_storage.delete_server("fricmcp") is True
    assert await mcp_storage.delete_server("fricmcp") is False
    assert mcp_storage.load_servers() == []


@pytest.mark.asyncio
async def test_storage_rejects_records_missing_required_fields(
    _isolate_storage: Path,
) -> None:
    with pytest.raises(ValueError):
        await mcp_storage.upsert_server({"name": "", "url": "https://x"})
    with pytest.raises(ValueError):
        await mcp_storage.upsert_server({"name": "x", "url": ""})


# ── manager tests ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_manager_initializes_and_caches_tools_list(
    _isolate_storage: Path, reset_manager: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMCPServer()
    await mcp_storage.upsert_server(
        {
            "name": "fake",
            "url": "https://upstream.example/mcp",
            "client_id": "id",
            "client_secret": "sec",
            "token_endpoint": "/oauth/token",
        }
    )
    manager = mcp_manager.get_manager()
    _route_upstream(monkeypatch, fake.transport())

    tools_a = await manager.list_tools("fake")
    tools_b = await manager.list_tools("fake")
    assert tools_a == tools_b
    assert tools_a[0]["name"] == "echo"

    # Initialise + token endpoint hit exactly once. Tools/list cached
    # so the second call doesn't re-issue an upstream request.
    rpc_calls = [r for r in fake.requests if r["body"].get("method") in {"initialize", "tools/list"}]
    assert sum(1 for r in rpc_calls if r["body"]["method"] == "initialize") == 1
    assert sum(1 for r in rpc_calls if r["body"]["method"] == "tools/list") == 1
    assert fake.access_tokens_issued == 1

    # Force-refresh skips the cache.
    await manager.list_tools("fake", force_refresh=True)
    assert sum(1 for r in fake.requests if r["body"].get("method") == "tools/list") == 2

    await manager.close()


@pytest.mark.asyncio
async def test_manager_call_tool_returns_result_and_tracks_session(
    _isolate_storage: Path, reset_manager: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMCPServer()
    await mcp_storage.upsert_server(
        {"name": "fake", "url": "https://upstream.example/mcp"}
    )
    manager = mcp_manager.get_manager()
    _route_upstream(monkeypatch, fake.transport())

    result = await manager.call_tool("fake", "echo", {"message": "hi"})
    assert "called echo" in result["content"][0]["text"]

    # The HTTP transport keeps the upstream's Mcp-Session-Id and replays it.
    state = manager._states["fake"]  # noqa: SLF001
    assert state.transport._session_id == fake.session_id  # noqa: SLF001
    await manager.close()


@pytest.mark.asyncio
async def test_manager_probe_record_does_not_persist_state(
    _isolate_storage: Path, reset_manager: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMCPServer()
    manager = mcp_manager.get_manager()
    _route_upstream(monkeypatch, fake.transport())

    record = {
        "name": "transient",
        "url": "https://upstream.example/mcp",
        "client_id": "",
        "client_secret": "",
        "token_endpoint": "",
        "headers": {},
        "enabled": True,
    }
    result = await manager.probe_record(record)
    assert result["ok"] is True
    assert result["tools_count"] == 1
    assert "transient" not in manager._states  # noqa: SLF001
    assert mcp_storage.load_servers() == []
    await manager.close()


@pytest.mark.asyncio
async def test_manager_test_server_reports_failure(
    _isolate_storage: Path, reset_manager: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing_transport = httpx.MockTransport(
        lambda request: httpx.Response(500, json={"error": "boom"})
    )
    await mcp_storage.upsert_server(
        {"name": "broken", "url": "https://upstream.example/mcp"}
    )
    manager = mcp_manager.get_manager()
    _route_upstream(monkeypatch, failing_transport)

    result = await manager.test_server("broken")
    assert result["ok"] is False
    assert result.get("status_code") == 500
    assert "error" in result
    await manager.close()


# ── route tests (FastAPI) ───────────────────────────────────────────


def _make_app(monkeypatch: pytest.MonkeyPatch, fake: FakeMCPServer) -> FastAPI:
    """Build a FastAPI app with the mcp router and auth bypass."""
    app = FastAPI()
    app.include_router(mcp_routes.router)
    # Override the auth dependency so admin endpoints don't require a real user.
    from captain_claw.flight_deck.auth import get_current_user

    # u1 owns what it adds — the agent registry below records owner u1 too.
    app.dependency_overrides[get_current_user] = lambda: {"id": "u1", "username": "test", "role": "user"}

    # Replace the global manager so its httpx client uses our mock.
    if mcp_manager._manager is not None:  # noqa: SLF001
        mcp_manager._manager = None  # noqa: SLF001
    manager = mcp_manager.get_manager()
    _route_upstream(monkeypatch, fake.transport())
    return app


def test_routes_full_admin_flow(
    monkeypatch: pytest.MonkeyPatch, _isolate_storage: Path
) -> None:
    fake = FakeMCPServer()
    app = _make_app(monkeypatch, fake)
    client = TestClient(app)

    # Initially empty.
    resp = client.get("/fd/mcp/servers")
    assert resp.status_code == 200
    assert resp.json()["servers"] == []

    # Add a server.
    payload = {
        "name": "fake",
        "url": "https://upstream.example/mcp",
        "client_id": "id",
        "client_secret": "sec",
        "token_endpoint": "/oauth/token",
    }
    resp = client.post("/fd/mcp/servers", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["server"]["name"] == "fake"
    assert body["server"]["client_secret"] != "sec"  # masked in public view

    # List shows it.
    resp = client.get("/fd/mcp/servers")
    assert len(resp.json()["servers"]) == 1

    # Test endpoint runs initialize + tools/list.
    resp = client.post("/fd/mcp/servers/fake/test")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert resp.json()["tools_count"] == 1

    # Re-saving with empty client_secret preserves the stored one.
    resp = client.post(
        "/fd/mcp/servers",
        json={
            "name": "fake",
            "url": "https://upstream.example/mcp",
            "client_id": "id",
            "client_secret": "",
            "token_endpoint": "/oauth/token",
        },
    )
    assert resp.status_code == 200
    on_disk = mcp_storage.get_server("fake")
    assert on_disk is not None and on_disk["client_secret"] == "sec"

    # Delete.
    resp = client.delete("/fd/mcp/servers/fake")
    assert resp.status_code == 200
    assert mcp_storage.get_server("fake") is None

    # 404 on missing server.
    resp = client.delete("/fd/mcp/servers/fake")
    assert resp.status_code == 404


def test_routes_agent_facing_endpoints(
    monkeypatch: pytest.MonkeyPatch, _isolate_storage: Path
) -> None:
    fake = FakeMCPServer()
    app = _make_app(monkeypatch, fake)
    client = TestClient(app)

    # Agent endpoints need the transport gate (loopback OR matching
    # X-Agent-Secret — TestClient doesn't show as loopback, so set the secret)
    # AND the agent's own X-Agent-Auth token, resolved from FD's records.
    from captain_claw.flight_deck import server as fd_server

    monkeypatch.setattr(fd_server, "_load_process_registry", lambda: {
        "alpha": {"web_auth": "tok-alpha", "owner": "u1", "web_port": 24001},
    })

    def _no_docker():
        raise RuntimeError("docker unavailable in tests")

    monkeypatch.setattr(fd_server, "get_docker", _no_docker)
    monkeypatch.setenv("FD_AGENT_SHARED_SECRET", "shh")
    agent_headers = {"X-Agent-Secret": "shh", "X-Agent-Auth": "tok-alpha"}

    client.post(
        "/fd/mcp/servers",
        json={
            "name": "fake",
            "url": "https://upstream.example/mcp",
            "enabled": True,
        },
    )

    # Agent discovery.
    resp = client.get("/fd/mcp/agent/servers", headers=agent_headers)
    assert resp.status_code == 200
    assert resp.json() == {"servers": [{"name": "fake"}]}

    # Missing/wrong secret -> 401
    resp = client.get("/fd/mcp/agent/servers", headers={"X-Agent-Auth": "tok-alpha"})
    assert resp.status_code == 401
    resp = client.get(
        "/fd/mcp/agent/servers",
        headers={"X-Agent-Secret": "nope", "X-Agent-Auth": "tok-alpha"},
    )
    assert resp.status_code == 401

    # Secret alone proves "an agent", not which one -> 403.
    resp = client.get("/fd/mcp/agent/servers", headers={"X-Agent-Secret": "shh"})
    assert resp.status_code == 403
    resp = client.get(
        "/fd/mcp/agent/servers",
        headers={"X-Agent-Secret": "shh", "X-Agent-Auth": "not-ours"},
    )
    assert resp.status_code == 403

    # Tools list passthrough.
    resp = client.get("/fd/mcp/fake/tools", headers=agent_headers)
    assert resp.status_code == 200
    assert resp.json()["tools"][0]["name"] == "echo"

    # Tool call passthrough.
    resp = client.post(
        "/fd/mcp/fake/call",
        headers=agent_headers,
        json={"tool": "echo", "arguments": {"message": "hi"}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["server"] == "fake"
    assert "called echo" in body["result"]["content"][0]["text"]

    # 404 path for unknown server.
    resp = client.get("/fd/mcp/nope/tools", headers=agent_headers)
    assert resp.status_code == 404


def test_routes_probe_does_not_persist(
    monkeypatch: pytest.MonkeyPatch, _isolate_storage: Path
) -> None:
    fake = FakeMCPServer()
    app = _make_app(monkeypatch, fake)
    client = TestClient(app)

    resp = client.post(
        "/fd/mcp/probe",
        json={
            "name": "probe-only",
            "url": "https://upstream.example/mcp",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    # Nothing was persisted.
    assert mcp_storage.load_servers() == []
