"""The deck's model relay (``captain_claw/model_relay``) and the agent's stand-in
for LiteLLM (``llm/relay_client.py``): an agent gets the same answers, errors
and heals through the relay as from LiteLLM in its own process, and never
loads LiteLLM (docs/agent-without-litellm-plan.md, R1).

The relay runs in-process here, reached through ASGI; LiteLLM's own parsers
read made-up provider answers, so only the network is faked.
"""

from __future__ import annotations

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

from captain_claw import exceptions
from captain_claw.llm import LiteLLMProvider, Message, relay_client
from captain_claw.llm import anthropic_tool_search as ats
from captain_claw.model_relay import MAX_REQUEST_BYTES, TOKEN_ENV, URL_ENV
from captain_claw.model_relay import server as relay_server

TOKEN = "test-relay-token"
REPO = Path(__file__).resolve().parent.parent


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
    app = relay_server.create_app(TOKEN)
    monkeypatch.setenv(URL_ENV, "http://relay.test")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=None)
    monkeypatch.setattr(relay_client, "_client", lambda: client)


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

    app = relay_server.create_app(TOKEN)
    monkeypatch.setenv(URL_ENV, "http://relay.test")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=None)
    monkeypatch.setattr(relay_client, "_client", lambda: client)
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

    app = relay_server.create_app(TOKEN)
    monkeypatch.setenv(URL_ENV, "http://relay.test")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=None)
    monkeypatch.setattr(relay_client, "_client", lambda: client)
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


def test_the_relay_answers_only_its_agents(calls) -> None:
    client = TestClient(relay_server.create_app(TOKEN))
    good = {"authorization": f"Bearer {TOKEN}"}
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


def test_the_relay_never_uses_a_key_of_its_own(calls, monkeypatch) -> None:
    """A call without a key reaches LiteLLM without one: the relay adds nothing
    from its environment (it has none: Flight Deck starts it without)."""
    calls.answer = _openai_plain
    client = TestClient(relay_server.create_app(TOKEN))
    r = client.post("/v1/acompletion", json={"messages": [], "route": {"model": "openai/gpt-test"}},
                    headers={"authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200 and "api_key" not in calls[0]
    assert r.json()["choices"][0]["message"]["content"] == "Fix the login page"


# ── The agent without LiteLLM ────────────────────────────────────────────


def test_relay_mode_counts_tokens_without_litellm(relay_on) -> None:
    provider = LiteLLMProvider("openai", "gpt-test", api_key="k")
    assert provider.count_tokens("abcd" * 25) == 25


_AGENT_SCRIPT = textwrap.dedent('''
    import asyncio, json, sys
    import httpx
    import captain_claw.agent, captain_claw.web_server  # what an agent process loads
    from captain_claw.llm import Message, create_provider, relay_client
    from captain_claw.llm.vision import known_vision_model

    CHUNKS = [
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}]},
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]

    def relay(request):
        body = json.loads(request.content)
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

    async def main():
        out = {}
        for name in ("openai", "anthropic", "gemini"):
            provider = create_provider(provider=name, model="test-model", api_key="k")
            plain = await provider.complete([Message(role="user", content="hi")])
            streamed = await provider.complete_with_callback(
                [Message(role="user", content="hi")], on_chunk=lambda c: None)
            out[name] = [plain.content, streamed.content, provider.count_tokens("abcd" * 10)]
        out["vision"] = known_vision_model("openai", "an-unlisted-test-model")
        out["loaded"] = sorted(m for m in ("litellm", "tiktoken", "openai") if m in sys.modules)
        print("RESULT " + json.dumps(out))

    asyncio.run(main())
''')


def test_an_agent_on_the_relay_never_loads_litellm(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items()
           if not k.endswith("_API_KEY") and not k.startswith(("CLAW_", "FD_"))}
    env.update({"HOME": str(tmp_path), URL_ENV: "http://relay.test", TOKEN_ENV: TOKEN,
                "PYTHONPATH": str(REPO)})
    run = subprocess.run([sys.executable, "-c", _AGENT_SCRIPT], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=180)
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    out = json.loads(lines[-1][len("RESULT "):])
    for name in ("openai", "anthropic", "gemini"):
        assert out[name] == ["hello", "hello", 10], (name, out)
    assert out["vision"] is False
    assert out["loaded"] == [], out["loaded"]
