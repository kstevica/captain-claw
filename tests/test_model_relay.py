"""The deck's model relay (``captain_claw/model_relay``) and the agent's stand-in
for LiteLLM (``llm/relay_client.py``): an agent gets the same answers, errors
and heals through the relay as from LiteLLM in its own process, and never
loads LiteLLM (docs/agent-without-litellm-plan.md, R1); only the deck's
agents may call it, each where Flight Deck's list lets it, and a stream its
agent stops reading is ended (R2). LiteLLM's other calls (a picture or audio
read, an image made, embeddings) and Flight Deck's own calls go there too, and
an agent works with no LiteLLM installed (R4).

The relay runs in-process here, reached through ASGI; LiteLLM's own parsers
read made-up provider answers, so only the network is faked.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import litellm
import pytest
from starlette.testclient import TestClient
from structlog.testing import capture_logs

from captain_claw import exceptions, fd_client, semantic_memory
from captain_claw.llm import LiteLLMProvider, Message, model_calls, relay_client
from captain_claw.llm import anthropic_tool_search as ats
from captain_claw.model_relay import MAX_REQUEST_BYTES, TOKEN_ENV, URL_ENV
from captain_claw.model_relay import access as relay_access
from captain_claw.model_relay import server as relay_server

TOKEN = "test-relay-token"
CONTROL = "test-relay-control"
AGENT = "test-agent-web-token"
REPO = Path(__file__).resolve().parent.parent


def _snapshot(*, agents: dict[str, Any] | None = None, secret: str = "") -> dict[str, Any]:
    agents = {AGENT: None} if agents is None else agents
    return {"version": "v-test", "secret_sha256": relay_access.token_hash(secret) if secret else "",
            "agents": {relay_access.token_hash(token): {"slug": f"agent-{i}", "owner": "u",
                                                        "endpoints": endpoints}
                       for i, (token, endpoints) in enumerate(agents.items())}}


def _app(snapshot: dict[str, Any] | None = None, *, ready: bool = True):
    """The relay, with Flight Deck's snapshot (by default: this test's agent, any endpoint)."""
    app = relay_server.create_app(TOKEN, CONTROL)
    if ready:
        app.state.access.load(snapshot or _snapshot())
    return app


def _use(monkeypatch: pytest.MonkeyPatch, app: Any) -> None:
    """This process is an agent of a deck running *app* as its relay."""
    monkeypatch.setenv(URL_ENV, "http://relay.test")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=None)
    monkeypatch.setattr(relay_client, "_client", lambda: client)
    # Sync callers (embeddings) get a client of their own for each call.
    monkeypatch.setattr(relay_client, "_fresh_client",
                        lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=None))


@pytest.fixture(autouse=True)
def _an_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in shows this agent's web token, as a spawned agent does."""
    monkeypatch.setattr(fd_client, "_agent_web_auth_token", lambda: AGENT)
    monkeypatch.delenv("FD_AGENT_SHARED_SECRET", raising=False)
    # Not the host's endpoint settings (a shell may name a gateway).
    for names in relay_client.PROVIDER_BASE_ENV.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)


# ── Fixtures ─────────────────────────────────────────────────────────────


class _Calls(list):
    """The LiteLLM calls the fake provider saw, and what it answers."""

    def __init__(self) -> None:
        super().__init__()
        self.answer: Any = None


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    """``litellm.acompletion`` and ``litellm.completion`` as a provider that
    answers with ``calls.answer(kwargs)``: the same for the agent's own LiteLLM
    and the relay's."""
    seen = _Calls()

    async def _acompletion(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return seen.answer(kwargs)

    def _completion(**kwargs: Any) -> Any:
        seen.append({**kwargs, "_sync": True})
        return seen.answer(kwargs)

    monkeypatch.setattr(litellm, "acompletion", _acompletion)
    monkeypatch.setattr(litellm, "completion", _completion)
    return seen


@pytest.fixture
def relay_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process is an agent whose deck runs a relay; the relay is in-process."""
    _use(monkeypatch, _app())


@pytest.fixture
def relay_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(URL_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)


# ── Made-up provider answers, read by LiteLLM's own parsers ──────────────


def _search_blocks() -> list[dict[str, Any]]:
    return [
        {"type": "server_tool_use", "id": "srvtoolu_r1", "name": ats.SEARCH_TOOL_NAME,
         "input": {"query": "frobnicate"}},
        {"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_r1", "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [{"type": "tool_reference", "tool_name": "frobnicate"}]}},
    ]


def _anthropic_message() -> dict[str, Any]:
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [
            {"type": "text", "text": "Looking."},
            *_search_blocks(),
            {"type": "tool_use", "id": "toolu_f1", "name": "frobnicate", "input": {"widget": "w-17"}},
        ],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 40,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": 5000},
    }


def _anthropic_plain(_kwargs: dict[str, Any]) -> Any:
    from litellm import ModelResponse
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    return AnthropicConfig().transform_parsed_response(
        completion_response=_anthropic_message(),
        raw_response=httpx.Response(200, json=_anthropic_message()),
        model_response=ModelResponse(),
    )


def _anthropic_events() -> list[dict[str, Any]]:
    search_use, search_result = _search_blocks()
    return [
        {"type": "message_start", "message": {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [], "stop_reason": None,
            "usage": {"input_tokens": 120, "output_tokens": 1, "cache_read_input_tokens": 5000,
                      "cache_creation_input_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Looking."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {**search_use, "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {
            "type": "input_json_delta", "partial_json": json.dumps(search_use["input"])}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": search_result},
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {
            "type": "tool_use", "id": "toolu_f1", "name": "frobnicate", "input": {}}},
        {"type": "content_block_delta", "index": 3, "delta": {
            "type": "input_json_delta", "partial_json": '{"widget": "w-17"}'}},
        {"type": "content_block_stop", "index": 3},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
         "usage": {"output_tokens": 40}},
        {"type": "message_stop"},
    ]


def _anthropic_stream(_kwargs: dict[str, Any]) -> Any:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    async def _lines():
        for event in _anthropic_events():
            yield f"data: {json.dumps(event)}"

    return ModelResponseIterator(streaming_response=_lines(), sync_stream=False)


def _answer(kwargs: dict[str, Any]) -> Any:
    return _anthropic_stream(kwargs) if kwargs.get("stream") else _anthropic_plain(kwargs)


def _openai_plain(kwargs: dict[str, Any]) -> Any:
    return litellm.ModelResponse(
        id="x", model="gpt-test", choices=[{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "Fix the login page"}}],
        usage={"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13})


def _history() -> list[Message]:
    return [Message(role="system", content="You help."), Message(role="user", content="Frobnicate w-17.")]


def _tools() -> list[dict[str, Any]]:
    frobnicate = {"type": "function", "function": {
        "name": "frobnicate", "description": "Frobnicate a widget",
        "parameters": {"type": "object", "properties": {"widget": {"type": "string"}}}}}
    return [{**frobnicate, "defer_loading": True}, ats.search_tool()]


def _view(response: Any) -> dict[str, Any]:
    return {"content": response.content, "finish": response.finish_reason, "usage": response.usage,
            "tools": [(c.id, c.name, c.arguments) for c in response.tool_calls],
            "server_blocks": response.server_blocks}


async def _run_all(provider: LiteLLMProvider) -> dict[str, Any]:
    chunks: list[str] = []
    streamed = await provider.complete_with_callback(_history(), tools=_tools(), on_chunk=chunks.append)
    plain = await provider.complete(_history(), tools=_tools())
    return {"streamed": _view(streamed), "chunks": "".join(chunks), "plain": _view(plain)}


# ── Same answers ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_relay_gives_the_agent_what_its_own_litellm_gave(calls, monkeypatch) -> None:
    assert ats.install()
    calls.answer = _answer
    monkeypatch.delenv(URL_ENV, raising=False)
    direct = await _run_all(LiteLLMProvider("anthropic", "claude-haiku-5-5", api_key="k"))
    direct_calls = list(calls)
    calls.clear()

    _use(monkeypatch, _app())
    relayed = await _run_all(LiteLLMProvider("anthropic", "claude-haiku-5-5", api_key="k"))

    assert relayed == direct
    # The tool search came back with the answer, as it does from the agent's own LiteLLM.
    assert relayed["streamed"]["server_blocks"] == _search_blocks()
    assert relayed["plain"]["tools"] == [("toolu_f1", "frobnicate", {"widget": "w-17"})]
    # LiteLLM got the same call either way: the relay changes nothing on the way.
    assert [json.loads(json.dumps(c, default=str)) for c in calls] == [
        json.loads(json.dumps(c, default=str)) for c in direct_calls]


@pytest.mark.asyncio
async def test_task_naming_goes_through_the_relay(calls, relay_on) -> None:
    from captain_claw.web.chat_handler import _generate_task_name

    calls.answer = _openai_plain
    name = await _generate_task_name("the login page is broken", [], "openai/gpt-test", api_key="k")
    assert name == "Fix the login page"
    assert calls and calls[0]["model"] == "openai/gpt-test" and calls[0]["api_key"] == "k"


@pytest.mark.asyncio
async def test_gemini_runs_litellms_sync_call_in_the_relay(calls, relay_on) -> None:
    calls.answer = _openai_plain
    provider = LiteLLMProvider("gemini", "gemini-test", api_key="k")
    response = await provider.complete(_history())
    assert response.content == "Fix the login page"
    assert calls[0].get("_sync") is True


# ── Errors and heals ─────────────────────────────────────────────────────


def _rate_limited(_kwargs: dict[str, Any]) -> Any:
    raise litellm.RateLimitError(
        message="AnthropicException - rate limited, slow down", llm_provider="anthropic",
        model="claude-haiku-5-5",
        response=httpx.Response(429, headers={"retry-after": "7"},
                                request=httpx.Request("POST", "https://provider.test")))


async def _error_of(provider: LiteLLMProvider) -> BaseException:
    with pytest.raises(Exception) as info:
        await provider.complete(_history())
    return info.value


@pytest.mark.asyncio
async def test_a_providers_error_reaches_the_agent_as_it_was(calls, monkeypatch) -> None:
    calls.answer = _rate_limited
    monkeypatch.delenv(URL_ENV, raising=False)
    direct = await _error_of(LiteLLMProvider("anthropic", "claude-haiku-5-5", api_key="k"))

    _use(monkeypatch, _app())
    relayed = await _error_of(LiteLLMProvider("anthropic", "claude-haiku-5-5", api_key="k"))

    for err in (direct, relayed):
        assert getattr(err, "status_code", None) == 429
        assert exceptions.is_busy(err)
        assert exceptions.retry_after(err) == 7.0
        assert "rate limited, slow down" in str(err)
    assert type(relayed) is type(direct)


@pytest.mark.asyncio
async def test_a_rejected_parameter_is_healed_through_the_relay(calls, relay_on) -> None:
    """The heal reads the provider's words in the error, which come through whole."""
    def _no_temperature(kwargs: dict[str, Any]) -> Any:
        if "temperature" in kwargs:
            raise litellm.BadRequestError(
                message="OpenAIException - invalid temperature: only 1 is allowed for this model",
                model="gpt-test", llm_provider="openai")
        return _openai_plain(kwargs)

    calls.answer = _no_temperature
    response = await LiteLLMProvider("openai", "gpt-test", api_key="k").complete(_history())
    assert response.content == "Fix the login page"
    assert "temperature" in calls[0] and "temperature" not in calls[1]


@pytest.mark.asyncio
async def test_a_stream_that_breaks_raises_where_it_broke(calls, relay_on) -> None:
    async def _breaks():
        yield litellm.ModelResponseStream(id="x", choices=[{"index": 0, "delta": {"content": "Hal"}}])
        raise litellm.InternalServerError(message="upstream went away", llm_provider="openai",
                                          model="gpt-test")

    calls.answer = lambda kwargs: _breaks()
    stream = await relay_client.acompletion(model="openai/gpt-test", messages=[], stream=True)
    seen = []
    with pytest.raises(relay_client.RelayCallError) as info:
        async for chunk in stream:
            seen.append(chunk["choices"][0]["delta"]["content"])
    assert seen == ["Hal"]
    assert "upstream went away" in str(info.value) and info.value.status_code == 500


@pytest.mark.asyncio
async def test_a_relay_that_isnt_there_fails_the_call(monkeypatch) -> None:
    monkeypatch.setenv(URL_ENV, "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(relay_client, "CONNECT_RETRY_SECONDS", 0.5)
    with pytest.raises(relay_client.RelayCallError) as info:
        await relay_client.acompletion(model="openai/gpt-test", messages=[])
    assert info.value.relay and "isn't answering" in str(info.value)


# ── The wire ─────────────────────────────────────────────────────────────


def test_the_request_keeps_litellms_routing_apart() -> None:
    body = relay_client._request_body(
        {"model": "anthropic/claude-x", "messages": [{"role": "user", "content": "hi"}],
         "api_key": "k", "api_base": "https://b.test", "temperature": 0.2, "stream": True,
         "extra_headers": {"x": "1"}}, sync=False)
    assert body["model"] == "claude-x" and body["temperature"] == 0.2 and body["stream"] is True
    assert body["route"] == {"model": "anthropic/claude-x", "api_key": "k", "api_base": "https://b.test",
                             "extra_headers": {"x": "1"}}
    assert "relay" not in body
    assert relay_client._request_body({"model": "gemini/g"}, sync=True)["relay"] == {"sync": True}


def test_the_agents_own_endpoint_setting_goes_with_the_call(monkeypatch) -> None:
    """LiteLLM in the agent read OPENAI_BASE_URL and its kin; the relay has
    none of them, so the call carries the agent's."""
    from captain_claw.flight_deck.server import _PROVIDER_BASE_ENV

    assert relay_client.PROVIDER_BASE_ENV == _PROVIDER_BASE_ENV
    assert "api_base" not in relay_client._request_body({"model": "openai/m"}, sync=False)["route"]
    monkeypatch.setenv("OPENAI_API_BASE", "http://second.test/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://first.test/v1")  # LiteLLM's first choice
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://claude-gateway.test")
    route = relay_client._request_body({"model": "openai/m"}, sync=False)["route"]
    assert route["api_base"] == "http://first.test/v1"
    assert relay_client._request_body({"model": "m", "custom_llm_provider": "openai"},
                                      sync=False)["route"]["api_base"] == "http://first.test/v1"
    assert relay_client._request_body({"model": "anthropic/c"}, sync=False)["route"]["api_base"] \
        == "http://claude-gateway.test"
    # One the call names wins.
    assert relay_client._request_body({"model": "openai/m", "api_base": "http://own.test"},
                                      sync=False)["route"]["api_base"] == "http://own.test"
    assert "api_base" not in relay_client._request_body({"model": "gemini/g"}, sync=False)["route"]


def test_the_relay_answers_only_its_agents(calls) -> None:
    client = TestClient(_app())
    good = {"authorization": f"Bearer {TOKEN}", "x-agent-auth": AGENT}
    call = {"messages": [], "route": {"model": "openai/gpt-test"}}

    assert client.post("/v1/acompletion", json=call).status_code == 401
    assert client.post("/v1/acompletion", json=call, headers={"authorization": "Bearer nope"}).status_code == 401
    # A browser never, token or not.
    assert client.post("/v1/acompletion", json=call, headers={**good, "origin": "https://x.test"}).status_code == 403
    assert client.post("/v1/acompletion", json=call, headers={**good, "sec-fetch-site": "cross-site"}).status_code == 403
    assert client.get("/health").status_code == 401
    assert client.post("/v1/acompletion", content=b"[1]", headers=good).status_code == 400
    assert client.post("/v1/acompletion", json={"messages": []}, headers=good).status_code == 400
    assert client.post("/v1/acompletion", content=b"{}", headers={
        **good, "content-length": str(MAX_REQUEST_BYTES + 1)}).status_code == 413
    assert calls == []  # none of these reached a provider

    health = client.get("/health", headers=good).json()
    assert health["ok"] and health["protocol"] == 1 and health["code"]
    assert health["snapshot"] == "v-test" and health["agents"] == 1


def test_the_relay_never_uses_a_key_of_its_own(calls, monkeypatch) -> None:
    """A call without a key reaches LiteLLM without one: the relay adds nothing
    from its environment (it has none: Flight Deck starts it without)."""
    calls.answer = _openai_plain
    client = TestClient(_app())
    r = client.post("/v1/acompletion", json={"messages": [], "route": {"model": "openai/gpt-test"}},
                    headers={"authorization": f"Bearer {TOKEN}", "x-agent-auth": AGENT})
    assert r.status_code == 200 and "api_key" not in calls[0]
    assert r.json()["choices"][0]["message"]["content"] == "Fix the login page"


# ── Who may call, and where (R2) ─────────────────────────────────────────


def _post(client: TestClient, route: dict[str, Any], **headers: str) -> httpx.Response:
    return client.post("/v1/acompletion", json={"messages": [], "route": route},
                       headers={"authorization": f"Bearer {TOKEN}", **headers})


def test_only_an_agent_flight_deck_listed_may_call(calls) -> None:
    calls.answer = _openai_plain
    route = {"model": "openai/gpt-test"}
    client = TestClient(_app(_snapshot(secret="deck-secret")))

    unknown = _post(client, route)
    assert unknown.status_code == 403 and unknown.json()["error"]["type"] == "RelayUnknownAgent"
    assert _post(client, route, **{"x-agent-auth": "someone-else"}).status_code == 403
    # The deck's agent secret, when one comes, must be this deck's.
    wrong = _post(client, route, **{"x-agent-auth": AGENT, "x-agent-secret": "another-decks"})
    assert wrong.status_code == 403
    assert calls == []
    assert _post(client, route, **{"x-agent-auth": AGENT, "x-agent-secret": "deck-secret"}).status_code == 200
    assert _post(client, route, **{"x-agent-auth": AGENT}).status_code == 200


def test_a_relay_without_flight_decks_list_answers_not_yet(calls) -> None:
    client = TestClient(_app(ready=False))
    r = _post(client, {"model": "openai/gpt-test"}, **{"x-agent-auth": AGENT})
    assert r.status_code == 503 and r.json()["error"]["type"] == "RelayNotReady"
    assert calls == []


@pytest.mark.asyncio
async def test_the_agent_waits_while_the_relay_has_no_list_yet(calls, monkeypatch) -> None:
    calls.answer = _openai_plain
    app = _app(ready=False)
    _use(monkeypatch, app)

    async def flight_deck_sends_it() -> None:
        await asyncio.sleep(0.4)
        app.state.access.load(_snapshot())

    sender = asyncio.create_task(flight_deck_sends_it())
    response = await LiteLLMProvider("openai", "gpt-test", api_key="k").complete(_history())
    await sender
    assert response.content == "Fix the login page" and len(calls) == 1


@pytest.mark.asyncio
async def test_an_agent_the_relay_never_learns_of_fails_its_call(calls, monkeypatch) -> None:
    _use(monkeypatch, _app(_snapshot(agents={"another-agent": None})))
    monkeypatch.setattr(relay_client, "CONNECT_RETRY_SECONDS", 0.6)
    with pytest.raises(relay_client.RelayCallError) as info:
        await relay_client.acompletion(model="openai/gpt-test", messages=[], api_key="k")
    assert info.value.status_code == 403 and "isn't one Flight Deck started" in str(info.value)
    assert calls == []


def test_a_served_process_calls_only_its_templates_endpoints(calls) -> None:
    calls.answer = _openai_plain
    endpoints = [["openai", "http://127.0.0.1:8080/v1"], ["anthropic", ""]]
    client = TestClient(_app(_snapshot(agents={AGENT: endpoints})))
    me = {"x-agent-auth": AGENT}

    # The same place however it's spelled.
    assert _post(client, {"model": "openai/m", "api_base": "http://localhost:8080/v1/"}, **me).status_code == 200
    assert _post(client, {"model": "anthropic/claude-x"}, **me).status_code == 200
    assert _post(client, {"model": "anthropic/claude-x", "api_base": "https://api.anthropic.com"},
                 **me).status_code == 200
    for elsewhere in ({"model": "openai/m", "api_base": "http://10.0.0.5:8080/v1"},
                      {"model": "openai/m"},  # OpenAI's own endpoint isn't its template's
                      {"model": "ollama/m"},  # nor LiteLLM's local default
                      {"model": "m", "custom_llm_provider": "openai", "base_url": "http://10.0.0.5:9/v1"},
                      # LiteLLM's completion goes to base_url over api_base.
                      {"model": "openai/m", "api_base": "http://127.0.0.1:8080/v1",
                       "base_url": "http://10.0.0.5:8080/v1"},
                      {"model": "anthropic/claude-x", "api_base": "http://127.0.0.1:8080/v1"}):
        r = _post(client, elsewhere, **me)
        assert r.status_code == 403 and r.json()["error"]["type"] == "RelayTargetRefused", elsewhere
    assert len(calls) == 3


def test_only_flight_deck_sends_the_list() -> None:
    app = _app(ready=False)
    client = TestClient(app)
    body = json.dumps(_snapshot())
    assert client.put("/control/snapshot", content=body).status_code == 401
    # Not with the agents' token.
    assert client.put("/control/snapshot", content=body,
                      headers={"authorization": f"Bearer {TOKEN}"}).status_code == 401
    assert client.put("/control/snapshot", content=body,
                      headers={"authorization": f"Bearer {CONTROL}", "origin": "https://x.test"}).status_code == 403
    assert not app.state.access.ready

    control = {"authorization": f"Bearer {CONTROL}"}
    r = client.put("/control/snapshot", content=body, headers=control)
    assert r.status_code == 200 and r.json() == {"ok": True, "version": "v-test", "agents": 1}
    # A bad one changes nothing.
    assert client.put("/control/snapshot", content=b'{"version": "v2", "agents": {"short": {}}}',
                      headers=control).status_code == 400
    assert client.get("/health", headers=control).json()["snapshot"] == "v-test"

    with pytest.raises(ValueError):
        relay_server.create_app(TOKEN, TOKEN)  # the two tokens are never the same


# ── Streams the agent stops reading (R2) ─────────────────────────────────


class _Upstream:
    """A provider's stream: *n* chunks of *size* characters, one per loop turn."""

    def __init__(self, n: int, size: int = 10) -> None:
        self.n, self.size, self.sent, self.closed = n, size, 0, False

    def __aiter__(self) -> _Upstream:
        return self

    async def __anext__(self) -> Any:
        if self.closed or self.sent >= self.n:
            raise StopAsyncIteration
        await asyncio.sleep(0.001)
        self.sent += 1
        return litellm.ModelResponseStream(
            id="x", choices=[{"index": 0, "delta": {"content": "y" * self.size}}])

    async def aclose(self) -> None:
        self.closed = True


async def _framed(upstream: _Upstream) -> tuple[Any, Any]:
    stats = relay_server._Stats()
    stats.in_flight = 1
    first = await upstream.__anext__()
    frames = relay_server._frames(upstream, upstream, first, stats=stats, agent="a", model="m",
                                  started=0.0)
    return frames, stats


@pytest.mark.asyncio
async def test_a_stopped_turn_closes_the_providers_stream() -> None:
    upstream = _Upstream(n=10_000)
    frames, stats = await _framed(upstream)
    assert (await frames.__anext__()).startswith(b"data: ")
    await asyncio.sleep(0.05)
    await frames.aclose()  # the agent went away
    assert upstream.closed and upstream.sent < upstream.n
    assert stats.in_flight == 0


@pytest.mark.asyncio
async def test_an_answer_the_agent_stops_reading_is_ended(monkeypatch) -> None:
    monkeypatch.setattr(relay_server, "STREAM_BUFFER_CAP", 64 * 1024)
    upstream = _Upstream(n=10_000, size=2_000)
    frames, stats = await _framed(upstream)
    assert (await frames.__anext__()).startswith(b"data: ")
    await asyncio.sleep(0.5)  # not reading: the relay holds what comes, up to the cap
    rest = [frame async for frame in frames]
    assert upstream.closed and upstream.sent < upstream.n
    assert rest[-1].startswith(b"event: error") and b"RelayBackpressure" in rest[-1]
    assert sum(len(f) for f in rest) < 64 * 1024 + 8_000
    assert stats.in_flight == 0 and stats.errors == 1


# ── What the relay writes down (R2) ──────────────────────────────────────


@pytest.mark.asyncio
async def test_the_relays_log_holds_no_words_of_a_call(calls, relay_on) -> None:
    canary = "CANARY-relay-5d1e"

    def _says_it(kwargs: dict[str, Any]) -> Any:
        if kwargs.get("stream"):
            async def chunks():
                yield litellm.ModelResponseStream(id="x", choices=[{"index": 0, "delta": {"content": canary}}])
            return chunks()
        if "temperature" in kwargs:
            raise litellm.BadRequestError(message=f"OpenAIException - {canary} is not allowed",
                                          model="gpt-test", llm_provider="openai")
        return litellm.ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": canary}}])

    calls.answer = _says_it
    asked = [{"role": "user", "content": f"please repeat {canary}"}]
    with capture_logs() as logged:
        out = await relay_client.acompletion(model="openai/gpt-test", messages=asked, api_key=canary)
        stream = await relay_client.acompletion(model="openai/gpt-test", messages=asked, stream=True)
        streamed = [c async for c in stream]
        with pytest.raises(relay_client.RelayCallError):
            await relay_client.acompletion(model="openai/gpt-test", messages=asked, temperature=0.3)
    assert canary in json.dumps(out, default=str) and streamed  # the answers came through
    relay_lines = [e for e in logged if str(e.get("event", "")).startswith("Relay call")]
    assert len(relay_lines) == 3
    assert canary not in json.dumps(logged, default=str)


# ── The agent without LiteLLM ────────────────────────────────────────────


def test_relay_mode_counts_tokens_without_litellm(relay_on) -> None:
    provider = LiteLLMProvider("openai", "gpt-test", api_key="k")
    assert provider.count_tokens("abcd" * 25) == 25


# ── LiteLLM's other calls (R4) ───────────────────────────────────────────


def _picture_call() -> dict[str, Any]:
    """What image_ocr / browser_vision / the visualization style read send."""
    return {"model": "openai/gpt-test", "timeout": 60, "drop_params": True, "api_key": "k",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Read the text in this picture."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}}]}]}


async def test_a_picture_read_goes_through_the_relay_as_litellms_sync_call(calls, monkeypatch) -> None:
    calls.answer = _openai_plain
    monkeypatch.delenv(URL_ENV, raising=False)
    own = await model_calls.completion(**_picture_call())
    _use(monkeypatch, _app())
    relayed = await model_calls.completion(**_picture_call())

    assert relayed.choices[0].message.content == own.choices[0].message.content == "Fix the login page"
    assert relayed["usage"]["total_tokens"] == 13
    first, second = calls
    assert first["_sync"] and second["_sync"]  # LiteLLM's sync completion, both ways
    assert {k: v for k, v in second.items() if k != "_sync"} == {
        k: v for k, v in first.items() if k != "_sync"}


async def test_gemini_speech_to_text_goes_through_the_relay(calls, relay_on) -> None:
    from captain_claw.tools import stt

    calls.answer = _openai_plain
    assert await stt._transcribe_gemini("k-gemini", b"RIFF-test") == "Fix the login page"
    call = calls[-1]
    assert call["model"] == "gemini/gemini-2.0-flash" and call["api_key"] == "k-gemini"
    assert call["messages"][0]["content"][1]["type"] == "audio_url"


def _images(seen: list[dict[str, Any]]) -> Any:
    def image_generation(**kwargs: Any) -> Any:
        seen.append(kwargs)
        if kwargs.get("size") == "3x3":
            raise litellm.BadRequestError(message="size must be one of 1024x1024", model="gpt-image-test",
                                          llm_provider="openai")
        return litellm.ImageResponse(data=[{"b64_json": "aGk=", "revised_prompt": "a cat"}])
    return image_generation


async def test_an_image_is_made_through_the_relay(relay_on, monkeypatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(litellm, "image_generation", _images(seen))
    response = await model_calls.image_generation(
        model="openai/gpt-image-test", prompt="a cat", n=1, size="1024x1024", timeout=60,
        drop_params=True, response_format="b64_json", api_key="k")
    assert response.data[0].b64_json == "aGk=" and response.data[0]["revised_prompt"] == "a cat"
    assert seen == [{"model": "openai/gpt-image-test", "prompt": "a cat", "n": 1, "size": "1024x1024",
                     "timeout": 60, "drop_params": True, "response_format": "b64_json", "api_key": "k"}]

    # The provider's refusal reaches the tool as it was.
    with pytest.raises(relay_client.RelayCallError) as failed:
        await model_calls.image_generation(model="openai/gpt-image-test", prompt="a cat", size="3x3",
                                           api_key="k")
    assert failed.value.status_code == 400 and not failed.value.relay
    assert "size must be one of 1024x1024" in str(failed.value)


def _embeddings(seen: list[dict[str, Any]]) -> Any:
    def embedding(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return litellm.EmbeddingResponse(model="m", data=[
            {"object": "embedding", "index": i, "embedding": [3.0, 4.0]} for i, _ in enumerate(kwargs["input"])])
    return embedding


def test_memorys_embeddings_go_through_the_relay(relay_on, monkeypatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(litellm, "embedding", _embeddings(seen))
    provider = semantic_memory._LiteLLMEmbeddingProvider(
        "openai/text-embedding-test", api_key="k", base_url="http://127.0.0.1:8080/v1")
    assert provider.embed_batch(["one", "two"]) == [[0.6, 0.8], [0.6, 0.8]]
    # api_base: LiteLLM's embedding has no base_url (it went to the provider's own URL).
    assert seen == [{"model": "openai/text-embedding-test", "input": ["one", "two"], "api_key": "k",
                     "api_base": "http://127.0.0.1:8080/v1"}]


async def test_an_embedding_asked_for_on_an_event_loop_still_comes_back(relay_on, monkeypatch) -> None:
    monkeypatch.setattr(litellm, "embedding", _embeddings([]))
    provider = semantic_memory._LiteLLMEmbeddingProvider("openai/text-embedding-test", api_key="k")
    assert provider.embed_batch(["one"]) == [[0.6, 0.8]]


def test_other_calls_answer_only_the_decks_agents_where_they_may_go(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(litellm, "embedding", _embeddings(seen))
    monkeypatch.setattr(litellm, "image_generation", _images(seen))
    app = _app(_snapshot(agents={AGENT: [["openai", "http://127.0.0.1:8080/v1"]]}))
    _use(monkeypatch, app)

    # A served process: only its template's endpoint.
    assert model_calls.embedding(model="openai/text-embedding-test", input=["a"], api_key="k",
                                 api_base="http://127.0.0.1:8080/v1")["data"]
    # Nor does a base_url get one past: LiteLLM's embedding and image calls
    # don't take it (they'd go to OpenAI's own URL).
    for elsewhere in ({}, {"base_url": "http://127.0.0.1:8080/v1"}):
        with pytest.raises(relay_client.RelayCallError) as refused:
            model_calls.embedding(model="openai/text-embedding-test", input=["a"], api_key="k", **elsewhere)
        assert refused.value.status_code == 403 and refused.value.error_type == "RelayTargetRefused"
    assert len(seen) == 1

    with TestClient(app) as client:
        for kind in ("embedding", "image_generation"):
            body = {"input": ["a"], "prompt": "a cat", "route": {"model": "openai/m", "api_key": "k"}}
            answer = client.post(f"/v1/{kind}", json=body, headers={"authorization": f"Bearer {TOKEN}",
                                                                   "x-agent-auth": "not-an-agent"})
            assert answer.status_code == 403 and answer.json()["error"]["type"] == "RelayUnknownAgent"
            assert client.post(f"/v1/{kind}", json=body).status_code == 401
    assert len(seen) == 1


async def test_flight_deck_calls_the_relay_as_itself(calls, monkeypatch) -> None:
    """Flight Deck's own model calls: the caller token it listed for itself,
    given in code (its children inherit its environment, not this)."""
    deck = "flight-deck-caller-token"
    app = _app(_snapshot(agents={deck: None}))  # not this test's agent token
    monkeypatch.delenv(URL_ENV, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.setattr(relay_client, "CONNECT_RETRY_SECONDS", 0.5)
    _use(monkeypatch, app)
    monkeypatch.delenv(URL_ENV)
    monkeypatch.delenv(TOKEN_ENV)
    assert not relay_client.enabled()
    calls.answer = _openai_plain
    relay_client.use("http://relay.test", TOKEN, deck)
    try:
        assert relay_client.enabled() and URL_ENV not in os.environ
        provider = LiteLLMProvider("openai", "gpt-test", api_key="k")
        assert (await provider.complete([Message(role="user", content="hi")])).content == "Fix the login page"
        assert (await model_calls.completion(**_picture_call())).choices[0].message.content
    finally:
        relay_client.use(None)
    assert not relay_client.enabled()
    assert len(calls) == 2


_AGENT_SCRIPT = textwrap.dedent('''
    import asyncio, importlib.machinery, json, os, sys

    if os.environ.get("TEST_WITHOUT_LITELLM"):
        # As if they weren't installed: Python's own path search doesn't find them.
        GONE = {"litellm", "openai", "tiktoken"}
        PathFinder = importlib.machinery.PathFinder

        class Without(PathFinder):
            @classmethod
            def find_spec(cls, name, path=None, target=None):
                if name.split(".")[0] in GONE:
                    return None
                return PathFinder.find_spec(name, path, target)

        sys.meta_path[:] = [Without if f is PathFinder else f for f in sys.meta_path]
        try:
            import litellm  # noqa: F401
            raise SystemExit("litellm is still importable")
        except ModuleNotFoundError:
            pass

    import httpx
    import captain_claw.agent, captain_claw.web_server  # what an agent process loads
    from captain_claw import semantic_memory
    from captain_claw.llm import Message, create_provider, model_calls, relay_client
    from captain_claw.llm.vision import known_vision_model
    from captain_claw.tools import stt

    CHUNKS = [
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}]},
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]

    def relay(request):
        body = json.loads(request.content)
        if request.url.path == "/v1/image_generation":
            return httpx.Response(200, json={"created": 0, "data": [{"b64_json": "aGk="}]})
        if request.url.path == "/v1/embedding":
            return httpx.Response(200, json={"object": "list", "data": [
                {"object": "embedding", "index": 0, "embedding": [3.0, 4.0]}]})
        if body.get("stream"):
            text = "".join("data: " + json.dumps(c) + "\\n\\n" for c in CHUNKS)
            text += "event: done\\ndata: {\\"kept_blocks\\": []}\\n\\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "hello"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            "_relay": {"kept_blocks": []}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(relay))
    relay_client._client = lambda: client
    relay_client._fresh_client = lambda: httpx.AsyncClient(transport=httpx.MockTransport(relay))

    async def main():
        out = {}
        for name in ("openai", "anthropic", "gemini"):
            provider = create_provider(provider=name, model="test-model", api_key="k")
            plain = await provider.complete([Message(role="user", content="hi")])
            streamed = await provider.complete_with_callback(
                [Message(role="user", content="hi")], on_chunk=lambda c: None)
            out[name] = [plain.content, streamed.content, provider.count_tokens("abcd" * 10)]
        # Calls don't make the agent grow (USS: what only this process holds).
        import gc, psutil
        me = psutil.Process()
        gc.collect()
        before = me.memory_full_info().uss
        for _ in range(40):
            for name in ("openai", "anthropic", "gemini"):
                provider = create_provider(provider=name, model="test-model", api_key="k")
                await provider.complete([Message(role="user", content="hi")])
                await provider.complete_with_callback([Message(role="user", content="hi")],
                                                      on_chunk=lambda c: None)
        gc.collect()
        out["growth_mb"] = (me.memory_full_info().uss - before) / 2**20
        # LiteLLM's other calls (R4).
        picture = await model_calls.completion(model="openai/test-model", api_key="k", messages=[
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}])
        image = await model_calls.image_generation(model="openai/test-image", prompt="p", api_key="k")
        vectors = semantic_memory._LiteLLMEmbeddingProvider("openai/test-embed", "k").embed_batch(["a"])
        out["side"] = [picture.choices[0].message.content, image.data[0].b64_json, vectors,
                       await stt._transcribe_gemini("k", b"RIFF")]
        out["vision"] = known_vision_model("openai", "an-unlisted-test-model")
        out["loaded"] = sorted(m for m in ("litellm", "tiktoken", "openai") if m in sys.modules)
        print("RESULT " + json.dumps(out))

    asyncio.run(main())
''')


@pytest.mark.parametrize("installed", [True, False], ids=["litellm-installed", "no-litellm"])
def test_an_agent_on_the_relay_never_loads_litellm(tmp_path: Path, installed: bool) -> None:
    env = {k: v for k, v in os.environ.items()
           if not k.endswith("_API_KEY") and not k.startswith(("CLAW_", "FD_"))}
    env.update({"HOME": str(tmp_path), URL_ENV: "http://relay.test", TOKEN_ENV: TOKEN,
                "PYTHONPATH": str(REPO)})
    if not installed:
        env["TEST_WITHOUT_LITELLM"] = "1"
    run = subprocess.run([sys.executable, "-c", _AGENT_SCRIPT], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=180)
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    out = json.loads(lines[-1][len("RESULT "):])
    for name in ("openai", "anthropic", "gemini"):
        assert out[name] == ["hello", "hello", 10], (name, out)
    assert out["side"] == ["hello", "aGk=", [[0.6, 0.8]], "hello"], out
    assert out["vision"] is False
    assert out["loaded"] == [], out["loaded"]
    assert out["growth_mb"] < 5, out["growth_mb"]
