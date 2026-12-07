# ruff: noqa: F811 — `pws`, `pdeck`, `data` and `deck` are fixtures imported from other tests
"""Connected systems for a public agent's visitors (public agents plan §5.14).

An owner connects an HTTP API as one more kind of MCP connection
(``transport: "api"``): Flight Deck serves its operations as tools. On a
public page the owner ticks the tools of the agent's servers and APIs that
visitors may use. Flight Deck signs those tools into the visitor's speaker
assertion, the agent adds them to the visitor's tool set, and Flight Deck
checks every visitor call against the page as it is then.
"""

from __future__ import annotations

import json
import types

import httpx
import pytest
from fastapi import FastAPI

from captain_claw import speaker
from captain_claw.flight_deck import (
    agent_identity,
    mcp_api,
    mcp_calls,
    mcp_manager,
    mcp_routes,
    mcp_storage,
    speaker_grants,
)
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck.auth import get_current_user
from captain_claw.flight_deck.mcp_transport import MCPTransportError, build_transport
from captain_claw.mcp_names import proxy_tool_name
from test_flight_deck.test_agent_sharing import ADMIN, REF, _client, _hdr
from test_flight_deck.test_external_tools import LOOPBACK, data, deck  # noqa: F401
from test_flight_deck.test_public_agents import (  # noqa: F401
    _open_visitor,
    _visitor_token,
    pdeck,
    pws,
)

BASE = "https://api.example.test/v1"
OPS = [
    {"name": "find_order", "description": "Look up an order", "method": "GET",
     "path": "/orders/{number}"},
    {"name": "add_note", "method": "POST", "path": "/orders/{number}/notes",
     "input_schema": {"type": "object", "properties": {"text": {"type": "string"},
                                                       "notify": {"type": "boolean"}}},
     "query": ["notify"]},
    {"name": "cancel_order", "method": "DELETE", "path": "/orders/{number}"},
]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.setenv("CAPTAIN_CLAW_FD_MCP_PATH", str(tmp_path / "mcp_servers.json"))
    mcp_calls.reset_for_tests()
    mcp_manager._manager = None  # noqa: SLF001
    yield
    mcp_calls.reset_for_tests()
    mcp_manager._manager = None  # noqa: SLF001


def _api_record(**over) -> dict:
    rec = {"name": "shop", "transport": "api", "url": BASE, "api_auth": "header",
           "api_key_name": "X-Api-Key", "client_secret": "test-key", "operations": OPS,
           "owner_id": ADMIN, "deck_wide": False}
    rec.update(over)
    return rec


def _transport(handler, **over) -> mcp_api.ApiTransport:
    rec = mcp_storage._coerce_record(_api_record(**over))  # noqa: SLF001
    t = build_transport(rec)
    assert isinstance(t, mcp_api.ApiTransport)
    t._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
    return t


class _Seen:
    def __init__(self, status: int = 200, body: bytes = b'{"ok": true}', headers: dict | None = None):
        self.requests: list[httpx.Request] = []
        self.status, self.body, self.headers = status, body, headers or {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, content=self.body, headers=self.headers)


# ── An HTTP API as an MCP connection ──────────────────────────────────────


async def test_its_operations_are_tools():
    t = _transport(_Seen())
    assert (await t.request("initialize", {}))["serverInfo"]["name"] == "shop"
    tools = (await t.request("tools/list"))["tools"]
    assert [x["name"] for x in tools] == ["find_order", "add_note", "cancel_order"]
    # A {placeholder} is an input the call needs.
    assert tools[0]["inputSchema"] == {"type": "object", "properties": {"number": {"type": "string"}},
                                       "required": ["number"]}
    with pytest.raises(MCPTransportError):
        await t.request("tools/call", {"name": "drop_tables", "arguments": {}})


async def test_path_inputs_stay_in_the_path():
    seen = _Seen()
    t = _transport(seen)
    for number in ("A/1 ?x=1", "..", "."):
        out = await t.request("tools/call", {"name": "find_order", "arguments": {"number": number}})
        assert out["isError"] is False
    urls = [str(r.url) for r in seen.requests]
    assert urls == [f"{BASE}/orders/A%2F1%20%3Fx%3D1", f"{BASE}/orders/%2E%2E", f"{BASE}/orders/%2E"]
    assert all(r.url.host == "api.example.test" for r in seen.requests)


async def test_other_inputs_go_to_the_query_or_the_body():
    seen = _Seen()
    t = _transport(seen)
    await t.request("tools/call", {"name": "add_note", "arguments": {
        "number": "7", "text": "call back", "notify": True, "undeclared": "x"}})
    await t.request("tools/call", {"name": "cancel_order", "arguments": {"number": "7"}})
    post, delete = seen.requests
    assert post.method == "POST" and str(post.url) == f"{BASE}/orders/7/notes?notify=true"
    assert json.loads(post.content) == {"text": "call back"}  # not what the operation doesn't declare
    assert delete.method == "DELETE" and not delete.content


@pytest.mark.parametrize(("auth", "extra", "check"), [
    ("bearer", {}, lambda r: r.headers["authorization"] == "Bearer test-key"),
    ("header", {"api_key_name": "X-Api-Key"}, lambda r: r.headers["x-api-key"] == "test-key"),
    ("query", {"api_key_name": "key"}, lambda r: r.url.params["key"] == "test-key"),
    ("basic", {"client_id": "svc"}, lambda r: r.headers["authorization"].startswith("Basic ")),
    ("", {}, lambda r: "authorization" not in r.headers and "x-api-key" not in r.headers),
])
async def test_each_way_to_sign_in(auth, extra, check):
    seen = _Seen()
    t = _transport(seen, api_auth=auth, **extra)
    await t.request("tools/call", {"name": "find_order", "arguments": {"number": "1"}})
    assert check(seen.requests[0])


async def test_errors_redirects_and_long_answers():
    t = _transport(_Seen(404, b"no such order"))
    out = await t.request("tools/call", {"name": "find_order", "arguments": {"number": "9"}})
    assert out["isError"] is True and out["content"][0]["text"] == "HTTP 404\nno such order"

    t = _transport(_Seen(302, b"", {"location": "https://elsewhere.example/"}))
    out = await t.request("tools/call", {"name": "find_order", "arguments": {"number": "9"}})
    assert out["isError"] is True and "isn't followed" in out["content"][0]["text"]

    t = _transport(_Seen(200, b"x" * (mcp_api.MAX_ANSWER_BYTES + 500)))
    text = (await t.request("tools/call", {"name": "find_order", "arguments": {"number": "9"}}))["content"][0]["text"]
    assert text.startswith("x" * 100) and text.endswith("(the answer was cut at 100 KB)")
    assert len(text) < mcp_api.MAX_ANSWER_BYTES + 100

    out = await t.request("tools/call", {"name": "find_order", "arguments": {}})
    assert out == {"content": [{"type": "text", "text": "Missing input: number"}], "isError": True}


async def test_a_failure_never_shows_the_key():
    def down(request):
        raise httpx.ConnectError("refused", request=request)

    t = _transport(down, api_auth="query", api_key_name="key")
    with pytest.raises(MCPTransportError) as exc:
        await t.request("tools/call", {"name": "find_order", "arguments": {"number": "1"}})
    assert "test-key" not in str(exc.value)


@pytest.mark.parametrize(("ops", "why"), [
    ([{"name": "a b", "path": "/x"}], "name"),
    ([{"name": "a", "path": "x"}], "path"),
    ([{"name": "a", "path": "/x?y=1"}], "path"),
    ([{"name": "a", "method": "TRACE", "path": "/x"}], "method"),
    ([{"name": "a", "path": "/x"}, {"name": "a", "path": "/y"}], "Two"),
    ([{"name": "a", "path": "/x", "query": ["nope"]}], "query"),
    ([{"name": "a", "path": "/{bad name}"}], "placeholder"),
])
def test_operations_are_checked(ops, why):
    with pytest.raises(ValueError, match=why):
        mcp_api.clean_operations(ops)


@pytest.mark.parametrize("url", ["ftp://api.example.test", "https://", "https://u:p@api.example.test",
                                 "https://api.example.test/v1?x=1", "api.example.test"])
def test_the_base_address_is_checked(url):
    with pytest.raises(ValueError):
        mcp_api.clean_base_url(url)


def test_a_stored_record_keeps_only_valid_operations():
    rec = mcp_storage._coerce_record(_api_record(  # noqa: SLF001
        operations=[*OPS, {"name": "bad name", "path": "/x"}], api_auth="weird"))
    assert [o["name"] for o in rec["operations"]] == ["find_order", "add_note", "cancel_order"]
    assert rec["api_auth"] == "" and rec["transport"] == "api"
    assert "operations" not in mcp_storage._coerce_record({"name": "m", "url": BASE})  # noqa: SLF001


def test_openapi_becomes_operations():
    spec = {
        "openapi": "3.0.0", "servers": [{"url": "https://api.example.test/v2/"}],
        "paths": {
            "/pets/{id}": {
                "parameters": [{"$ref": "#/components/parameters/Id"}],
                "get": {"operationId": "getPet", "summary": "Get a pet",
                        "parameters": [{"name": "fields", "in": "query"},
                                       {"name": "X-Trace", "in": "header"}]},
                "put": {"requestBody": {"content": {"application/json": {
                    "schema": {"$ref": "#/components/schemas/Pet"}}}}},
            },
            "/bulk": {"post": {"requestBody": {"content": {"application/json": {
                "schema": {"type": "array", "items": {"type": "string"}}}}}}},
        },
        "components": {
            "parameters": {"Id": {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}},
            # A schema that holds itself stops a few levels down.
            "schemas": {"Pet": {"type": "object", "required": ["name"], "properties": {
                "name": {"type": "string"}, "kids": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}}}},
        },
    }
    got = mcp_api.from_openapi(json.dumps(spec))
    assert got["base_url"] == "https://api.example.test/v2" and got["skipped"] == 0
    ops = {o["name"]: o for o in got["operations"]}
    assert set(ops) == {"getPet", "put_pets_id", "post_bulk"}
    assert ops["getPet"]["input_schema"]["properties"] == {"id": {"type": "integer"}, "fields": {"type": "string"}}
    assert ops["getPet"]["input_schema"]["required"] == ["id"]
    assert set(ops["put_pets_id"]["input_schema"]["required"]) == {"id", "name"}
    assert ops["post_bulk"]["body"] == "body"
    with pytest.raises(ValueError):
        mcp_api.from_openapi("{not json")
    with pytest.raises(ValueError):
        mcp_api.from_openapi({"openapi": "3.0.0"})


# ── The Connections routes take an API ────────────────────────────────────


def _mcp_client(user: dict) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(mcp_routes.router)
    app.dependency_overrides[get_current_user] = lambda: user
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=LOOPBACK),
                             base_url="http://deck.test")


async def test_any_user_saves_and_probes_an_api(deck):
    async with _mcp_client(deck.user) as c:
        bad = await c.post("/fd/mcp/servers", json={"name": "shop", "transport": "api",
                                                    "url": "ftp://x", "operations": OPS})
        assert bad.status_code == 400
        empty = await c.post("/fd/mcp/servers", json={"name": "shop", "transport": "api", "url": BASE})
        assert empty.status_code == 400 and "operation" in empty.json()["detail"]
        probe = await c.post("/fd/mcp/probe", json={"name": "shop", "transport": "api", "url": BASE,
                                                    "operations": OPS})
        assert probe.json()["ok"] is True and probe.json()["tools_count"] == 3
        saved = await c.post("/fd/mcp/servers", json={
            "name": "shop", "transport": "api", "url": BASE + "/", "api_auth": "bearer",
            "client_secret": "test-key", "operations": OPS})
        assert saved.status_code == 200, saved.text
        server = saved.json()["server"]
        assert server["url"] == BASE and server["api_auth"] == "bearer"
        assert server["client_secret"] != "test-key" and server["client_secret_set"] is True
        # Sent back masked, the secret is kept.
        again = await c.post("/fd/mcp/servers", json={**server, "operations": OPS[:1]})
        assert again.status_code == 200
    stored = mcp_storage.get_server("shop")
    assert stored["client_secret"] == "test-key" and len(stored["operations"]) == 1
    assert stored["owner_id"] == deck.user["id"]


async def test_openapi_route_reads_a_pasted_document(deck):
    spec = {"openapi": "3.0.0", "paths": {"/ping": {"get": {"summary": "Ping"}}}}
    async with _mcp_client(deck.user) as c:
        ok = await c.post("/fd/mcp/api/openapi", json={"spec": json.dumps(spec)})
        assert ok.status_code == 200 and ok.json()["operations"][0]["name"] == "get_ping"
        bad = await c.post("/fd/mcp/api/openapi", json={"spec": "nope"})
        assert bad.status_code == 400


# ── The page's pick ───────────────────────────────────────────────────────


def test_the_pick_is_bounded():
    assert pa.clean_connections({"tools": {"shop": ["find_order", "find_order"]}}) == {"shop": ["find_order"]}
    with pytest.raises(ValueError, match="at most"):
        pa.clean_connections({"tools": {"shop": [f"t{i}" for i in range(pa.MAX_CONNECTED_TOOLS + 1)]}})
    with pytest.raises(ValueError, match="can't be offered"):
        pa.clean_connections({"tools": {"shop": ["has/slash"]}})
    with pytest.raises(ValueError):
        pa.clean_connections({"tools": {"shop": "find_order"}})
    assert pa.connected_tool_names(json.dumps({"tools": {"my.shop": ["find order"]}})) == ["mcp_my_shop_find_order"]
    assert pa.load_connections("not json") == {}


def test_the_agents_tool_names_match_flight_decks():
    from captain_claw.tools.mcp_connector import MCPProxyConnector, MCPProxyTool

    tool = MCPProxyTool("find.order", "", {}, "my shop", MCPProxyConnector("my shop"))
    assert tool.name == proxy_tool_name("my shop", "find.order") == "mcp_my_shop_find_order"


async def test_the_owner_picks_tools_of_servers_the_agent_can_use(pdeck):
    await mcp_storage.upsert_server(_api_record())
    await mcp_storage.upsert_server(_api_record(name="others", owner_id="someone-else"))
    async with _client() as c:
        r = await c.put("/fd/public-agents", json={"ref": REF, "on": True}, headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        assert r.json()["public"]["connections"] == {}

        listed = (await c.get("/fd/public-agents/connections", params={"ref": REF}, headers=_hdr(ADMIN))).json()
        assert listed["process"] is True and listed["chosen"] == {}
        assert [s["name"] for s in listed["servers"]] == ["shop"]  # not another user's
        assert [t["name"] for t in listed["servers"][0]["tools"]] == ["find_order", "add_note", "cancel_order"]

        async def pick(tools: dict) -> httpx.Response:
            return await c.put("/fd/public-agents", json={"ref": REF, "connections": {"tools": tools}},
                               headers=_hdr(ADMIN))

        assert (await pick({"others": ["find_order"]})).status_code == 400
        assert (await pick({"shop": ["drop_tables"]})).status_code == 400
        ok = await pick({"shop": ["find_order"]})
        assert ok.status_code == 200 and ok.json()["public"]["connections"] == {"shop": ["find_order"]}
        listed = (await c.get("/fd/public-agents/connections", params={"ref": REF}, headers=_hdr(ADMIN))).json()
        assert listed["chosen"] == {"shop": ["find_order"]}

        # The server goes: the pick is shown, to untick.
        await mcp_storage.delete_server("shop")
        listed = (await c.get("/fd/public-agents/connections", params={"ref": REF}, headers=_hdr(ADMIN))).json()
        assert listed["servers"][-1]["name"] == "shop" and listed["servers"][-1]["error"]
        assert (await pick({})).json()["public"]["connections"] == {}


# ── The visitor's assertion and the agent's tool set ─────────────────────


class TestVisitorSocketTools:
    def test_the_assertion_carries_the_pick(self, pws):
        pws.portal.call(lambda: pws.db.update_public_agent(
            REF, ADMIN, connections=json.dumps({"tools": {"shop": ["find_order", "add_note"]}})))
        cm, _s, _ = _open_visitor(pws, _visitor_token(pws, name="Ana"))
        try:
            p = pws.agent.wait_requests(1)[0]["payload"]
            assert p["kind"] == "public"
            assert p["tools"] == ["mcp_shop_find_order", "mcp_shop_add_note"]
        finally:
            cm.__exit__(None, None, None)

    def test_none_picked_none_sent(self, pws):
        cm, _s, _ = _open_visitor(pws, _visitor_token(pws))
        try:
            assert "tools" not in pws.agent.wait_requests(1)[0]["payload"]
        finally:
            cm.__exit__(None, None, None)


WEB_AUTH = "test-web-auth-token"
AGENT_REF = "process:helper:0123456789abcdef"


def _signed(**kw) -> str:
    payload = sharing.speaker_payload(speaker_id="g-1", name="Ana", owner="o-1", owner_name="Olga",
                                      ref=AGENT_REF, lane="A", conn="c-1", **kw)
    return sharing.sign_speaker_assertion(WEB_AUTH, payload)


def test_the_agent_reads_a_visitors_tools():
    p = speaker.verify_assertion(_signed(kind="public", tools=["mcp_shop_find_order"]), WEB_AUTH)
    assert p.tools == frozenset({"mcp_shop_find_order"})
    assert "mcp_shop_find_order" in speaker.allowed_tools(p)
    assert "mcp_shop_add_note" not in speaker.allowed_tools(p)
    # A member's assertion never carries any (and wouldn't count if it did).
    assert "tools" not in sharing.speaker_payload(speaker_id="m", name="", owner="o", owner_name="",
                                                  ref=AGENT_REF, lane="A", conn="c", tools=["mcp_x_y"])
    member = speaker.Principal("m-1", "Mo", "Olga", "A", AGENT_REF, tools=frozenset({"mcp_shop_find_order"}))
    assert not speaker.connected_tools(member) and "mcp_shop_find_order" not in speaker.allowed_tools(member)


@pytest.mark.parametrize("tools", [["not_mcp"], ["mcp_" + "x" * 200], "mcp_shop_find_order",
                                   [f"mcp_t{i}" for i in range(speaker.CONNECTED_TOOLS_MAX + 1)]])
def test_a_bad_tools_field_is_refused(tools):
    payload = sharing.speaker_payload(speaker_id="g-1", name="", owner="o", owner_name="", ref=AGENT_REF,
                                      lane="A", conn="c", kind="public")
    payload["tools"] = tools
    with pytest.raises(speaker.SpeakerAuthError):
        speaker.verify_assertion(sharing.sign_speaker_assertion(WEB_AUTH, payload), WEB_AUTH)


def test_the_header_stays_small_with_the_most_tools():
    # As many tools as a page may pick, their names as long as clean_connections lets through.
    each = pa.CONNECTED_NAMES_MAX_CHARS // pa.MAX_CONNECTED_TOOLS
    names = [f"mcp_{i:02d}_" + "t" * (each - 7) for i in range(pa.MAX_CONNECTED_TOOLS)]
    assert sum(map(len, names)) <= pa.CONNECTED_NAMES_MAX_CHARS
    header = _signed(kind="public", via="agent", via_name="A" * 80, tools=names)
    assert len(header) < speaker._MAX_HEADER_LEN  # noqa: SLF001
    assert speaker.verify_assertion(header, WEB_AUTH).tools == frozenset(names)


def test_a_connected_tool_passes_the_tool_rules_and_others_dont():
    visitor = speaker.Principal("g-1", "Ana", "Olga", "A", AGENT_REF, kind="public",
                                tools=frozenset({"mcp_shop_find_order"}))
    agent = types.SimpleNamespace(_speaker_scoped=True, _speaker_principal=visitor)
    tok = speaker.bind(visitor)
    try:
        assert speaker.apply_tool_rules("mcp_shop_find_order", {"number": "1"}, agent) == ({"number": "1"}, None)
        assert speaker.apply_tool_rules("mcp_shop_cancel_order", {}, agent)[1] == speaker.NOT_ALLOWED_MESSAGE
        note = speaker.speaker_mode_note(visitor)
        assert "mcp_shop_find_order" in note and "owner's account" in note
    finally:
        speaker.reset(tok)
    plain = speaker.Principal("g-2", "Bo", "Olga", "A", AGENT_REF, kind="public")
    assert "connected tools" not in speaker.speaker_mode_note(plain)


async def test_a_visitors_call_needs_their_turns_grant():
    from captain_claw.tools.mcp_connector import VISITOR_NO_GRANT, MCPProxyConnector

    class _FD:
        def __init__(self):
            self.posts: list = []

        async def post(self, path, *, json=None, params=None, headers=None):
            self.posts.append((path, headers or {}))
            body = {"server": "shop", "tool": "find_order", "result": {"content": [{"type": "text", "text": "ok"}]}}
            return httpx.Response(200, json=body, request=httpx.Request("POST", "http://fd" + path))

    visitor = speaker.Principal("g-1", "Ana", "Olga", "A", AGENT_REF, kind="public",
                                tools=frozenset({"mcp_shop_find_order"}))
    fd = _FD()
    conn = MCPProxyConnector("shop", fd_client=fd, calls_client=fd)
    tok = speaker.bind(visitor)
    try:
        with pytest.raises(RuntimeError, match=VISITOR_NO_GRANT):
            await conn.call_tool("find_order", {})
        assert fd.posts == []
        gtok = speaker.bind_grant("g" * 43)
        try:
            assert await conn.call_tool("find_order", {}) == "ok"
        finally:
            speaker.reset_grant(gtok)
    finally:
        speaker.reset(tok)
    assert fd.posts[0][1].get(speaker.GRANT_HEADER) == "g" * 43


# ── Flight Deck checks every visitor call ────────────────────────────────


def test_a_visitors_grant_reaches_the_call_route_only():
    assert "/fd/mcp/agent/calls" in speaker_grants.GUEST_GRANT_PATHS
    assert "/fd/mcp/agent/calls/follow" not in speaker_grants.GUEST_GRANT_PATHS


@pytest.fixture
async def visitor_call(deck, monkeypatch):
    """A public page of the admin's helper with the shop API, and an agent
    call route that acts for ``who`` (a visitor's grant when ``public``)."""
    ref = "process:helper:0123456789abcdef"
    await deck.db.publish_agent(ref, deck.admin["id"], "helper")
    await mcp_storage.upsert_server(_api_record(owner_id=deck.admin["id"]))
    who = {"member": "guest-1", "public": True}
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
    calls: list = []

    async def fake_call(self, name, tool_name, arguments=None, *, on_progress=None, asker=None):
        calls.append((name, tool_name, arguments, asker))
        return {"content": [{"type": "text", "text": "order 7: shipped"}], "isError": False}

    monkeypatch.setattr(mcp_manager.MCPManager, "call_tool", fake_call)
    app = FastAPI()
    app.include_router(mcp_routes.router)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=LOOPBACK), base_url="http://deck.test")

    async def pick(tools: dict, **fields) -> None:
        await deck.db.update_public_agent(ref, deck.admin["id"], connections=json.dumps({"tools": tools}), **fields)

    try:
        yield types.SimpleNamespace(client=client, who=who, calls=calls, pick=pick, deck=deck)
    finally:
        await client.aclose()


def _body(tool: str, n: int) -> dict:
    return {"server": "shop", "tool": tool, "arguments": {"number": "7"}, "origin": "web",
            "session_id": "chat-1", "wait": 1, "call_id": f"xm_{n:016x}"}


async def test_a_visitor_calls_a_ticked_tool_with_no_one_to_ask(visitor_call):
    await visitor_call.pick({"shop": ["find_order"]})
    r = await visitor_call.client.post("/fd/mcp/agent/calls", json=_body("find_order", 1))
    assert r.status_code == 200, r.text
    assert r.json()["result"]["content"][0]["text"] == "order 7: shipped"
    # On the owner's connection: nobody is asked mid-call.
    assert visitor_call.calls == [("shop", "find_order", {"number": "7"}, None)]


async def test_an_unticked_tool_or_a_paused_page_is_refused(visitor_call):
    await visitor_call.pick({"shop": ["find_order"]})
    r = await visitor_call.client.post("/fd/mcp/agent/calls", json=_body("cancel_order", 2))
    assert r.status_code == 403 and r.json()["detail"] == mcp_routes.VISITOR_TOOL_DETAIL
    await visitor_call.pick({"shop": ["find_order"]}, paused=1)
    r = await visitor_call.client.post("/fd/mcp/agent/calls", json=_body("find_order", 3))
    assert r.status_code == 403
    assert visitor_call.calls == []


async def test_a_member_or_the_owner_isnt_held_to_the_page(visitor_call):
    visitor_call.who.update(member="member-1", public=False)
    r = await visitor_call.client.post("/fd/mcp/agent/calls", json=_body("cancel_order", 4))
    assert r.status_code == 200
    visitor_call.who.update(member=None)
    r = await visitor_call.client.post("/fd/mcp/agent/calls", json=_body("cancel_order", 5))
    assert r.status_code == 200
    assert [c[1] for c in visitor_call.calls] == ["cancel_order", "cancel_order"]
    # A member's server questions go to them; the owner's to the owner.
    assert [c[3].user_id for c in visitor_call.calls] == ["member-1", visitor_call.deck.admin["id"]]


async def test_a_server_the_agent_cant_use_stays_hidden_from_its_visitors(visitor_call):
    await mcp_storage.upsert_server(_api_record(name="shop", owner_id="someone-else"))
    await visitor_call.pick({"shop": ["find_order"]})
    r = await visitor_call.client.post("/fd/mcp/agent/calls", json=_body("find_order", 6))
    assert r.status_code == 404

