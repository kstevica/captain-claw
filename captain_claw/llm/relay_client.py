"""The agent's stand-in for LiteLLM's ``acompletion``: the deck's model relay.

When Flight Deck runs a model relay (``captain_claw/model_relay``) it gives the
agents it spawns its address (``CAPTAIN_LLM_RELAY_URL``) and token
(``CAPTAIN_LLM_RELAY_TOKEN``). The provider then sends every LiteLLM call there
with the same arguments, and this process never imports LiteLLM.

What comes back is what the provider's code already reads through ``_obj_get``:

* not streamed: the response as a dict;
* streamed: an async iterator of chunk dicts;
* a failure: :class:`RelayCallError`, which carries the provider's status,
  LiteLLM's whole message (the heals in ``llm/__init__.py`` read the provider's
  words in it) and the provider's ``retry-after`` (``exceptions.retry_after``).

A relay that doesn't answer (it is restarting) is tried again for up to
:data:`CONNECT_RETRY_SECONDS`, then the call fails like any model call. There is
no fallback to LiteLLM in this process: on a deck with many agents, one relay
outage would make every agent load LiteLLM at once.

LiteLLM's other calls go the same way (R4): :func:`completion` (its sync
``completion``, for a picture or audio read), :func:`image_generation` and
:func:`embedding`. Their answers come back as :class:`Answer`: a dict that also
reads like LiteLLM's objects (``response.choices[0].message.content``).
``llm/model_calls.py`` picks these or LiteLLM in this process.

Flight Deck uses the relay for its own calls too: it calls :func:`use` with the
relay's address, token and the caller token it listed for itself, instead of
setting them in its environment, which its children would inherit.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from captain_claw.logging import get_logger
from captain_claw.model_relay import ROUTE_KEYS, TOKEN_ENV, URL_ENV

log = get_logger(__name__)

CONNECT_RETRY_SECONDS = 30.0
# The relay is on this machine: connecting is quick or it isn't there.
_CONNECT_TIMEOUT = 5.0
# Past the call's own timeout (LiteLLM's, applied in the relay), the relay has
# had its chance to answer with the provider's own timeout error.
_READ_MARGIN = 30.0
_DEFAULT_TIMEOUT = 600.0


# Set by :func:`use` in a process Flight Deck runs (Flight Deck itself).
_used: dict[str, str] = {}


def use(url: str | None, token: str = "", caller: str = "") -> None:
    """This process's relay, given in code rather than by its environment:
    *caller* is the token the relay knows this process by (``X-Agent-Auth``).
    ``use(None)``: no relay (LiteLLM in this process again)."""
    _used.clear()
    if url:
        _used.update(url=str(url).strip().rstrip("/"), token=str(token or ""), caller=str(caller or ""))


def relay_url() -> str:
    return (os.environ.get(URL_ENV) or "").strip().rstrip("/") or _used.get("url", "")


def enabled() -> bool:
    """Whether this process sends its model calls to a relay."""
    return bool(relay_url())


class _ErrorResponse:
    """What ``exceptions.retry_after`` reads off an error: ``.headers``."""

    def __init__(self, status_code: int | None, headers: dict[str, str]) -> None:
        self.status_code = status_code
        self.headers = headers


class RelayCallError(Exception):
    """A model call that failed in the relay (the provider's error, passed on)
    or on the way to it (``relay=True``)."""

    def __init__(self, message: str, *, status_code: int | None = None,
                 headers: dict[str, str] | None = None, error_type: str = "",
                 relay: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.relay = relay
        self.response = _ErrorResponse(status_code, dict(headers or {}))
        self.litellm_response_headers = self.response.headers

    def __str__(self) -> str:
        return self.message


def _error_from(payload: Any, *, http_status: int | None = None) -> RelayCallError:
    err = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(err, dict):
        return RelayCallError(f"Model relay answered HTTP {http_status}", status_code=http_status,
                              relay=True)
    status = err.get("status_code")
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    headers = err.get("headers") if isinstance(err.get("headers"), dict) else {}
    return RelayCallError(str(err.get("message") or f"Model relay answered HTTP {http_status}"),
                          status_code=status, headers={str(k): str(v) for k, v in headers.items()},
                          error_type=str(err.get("type") or ""), relay=bool(err.get("relay")))


def _keep_blocks(extras: Any) -> None:
    """Hand the tool-search results the relay kept to this process's store,
    where ``anthropic_tool_search.split_tool_calls`` pairs them with their calls."""
    blocks = extras.get("kept_blocks") if isinstance(extras, dict) else None
    if not blocks:
        return
    from captain_claw.llm import anthropic_tool_search

    for block in blocks:
        anthropic_tool_search._keep(block)


# One client per event loop: an httpx client's pool belongs to the loop it
# was first used on, and some callers run model calls on loops of their own.
_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    weakref.WeakKeyDictionary())


def _client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None or client.is_closed:
        # The relay is on 127.0.0.1: never through the host's HTTP proxy.
        client = httpx.AsyncClient(timeout=None, trust_env=False,
                                   limits=httpx.Limits(max_connections=64, max_keepalive_connections=16))
        _clients[loop] = client
    return client


# Where LiteLLM looks, in the agent's environment, for a provider's endpoint
# when a call names none (litellm/main.py), in its order. The relay's
# environment has none of them, so the stand-in sends the agent's along.
# Flight Deck's ``_PROVIDER_BASE_ENV`` lists the same names.
PROVIDER_BASE_ENV = {
    "anthropic": ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"),
    "openai": ("OPENAI_BASE_URL", "OPENAI_API_BASE"),
    "gemini": ("GEMINI_API_BASE",),
    "xai": ("XAI_API_BASE",),
    "openrouter": ("OPENROUTER_API_BASE",),
}


def _env_base(route: dict[str, Any]) -> str:
    """The endpoint the agent's environment names for this call's provider."""
    provider = str(route.get("custom_llm_provider") or "").strip()
    if not provider:
        model = str(route.get("model") or "")
        provider = model.split("/", 1)[0] if "/" in model else ""
    for name in PROVIDER_BASE_ENV.get(provider.lower(), ()):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def _request_body(kwargs: dict[str, Any], *, sync: bool) -> dict[str, Any]:
    """The OpenAI request at the top, LiteLLM's routing in ``route``."""
    route = {k: v for k, v in kwargs.items() if k in ROUTE_KEYS}
    if not route.get("api_base") and not route.get("base_url"):
        base = _env_base(route)
        if base:
            route["api_base"] = base
    body = {k: v for k, v in kwargs.items() if k not in ROUTE_KEYS}
    model = str(route.get("model") or "")
    body["model"] = model.split("/", 1)[1] if "/" in model else model
    body["route"] = route
    if sync:
        body["relay"] = {"sync": True}
    return body


def _headers() -> dict[str, str]:
    """The relay's token, and who this agent is: the headers Flight Deck's own
    agent routes take (``X-Agent-Auth`` = this agent's web token), which the
    relay checks against Flight Deck's list of its agents. A process set up
    with :func:`use` shows the caller token it was given."""
    token = (os.environ.get(TOKEN_ENV) or "").strip()
    if not token and _used.get("caller"):
        return {"content-type": "application/json", "authorization": f"Bearer {_used.get('token', '')}",
                "x-agent-auth": _used["caller"]}
    from captain_claw import fd_client

    headers = {"content-type": "application/json", "authorization": f"Bearer {token}"}
    headers.update({k.lower(): v for k, v in fd_client.flight_deck_headers().items()})
    return headers


# The relay's answers that mean "not yet": it just started and has no list of
# agents from Flight Deck, or Flight Deck hasn't told it of an agent it just
# started. Both clear within seconds.
_WAIT_KINDS = frozenset({"RelayNotReady", "RelayUnknownAgent"})


async def _not_yet(response: httpx.Response) -> RelayCallError | None:
    """The error of a "not yet" answer (read and closed), else None."""
    if response.status_code not in (403, 503):
        return None
    try:
        raw = await response.aread()
    finally:
        await response.aclose()
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    err = _error_from(payload, http_status=response.status_code)
    if err.error_type in _WAIT_KINDS:
        return err
    raise err


def _call_timeout(kwargs: dict[str, Any]) -> httpx.Timeout:
    try:
        seconds = float(kwargs.get("timeout") or _DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        seconds = _DEFAULT_TIMEOUT
    return httpx.Timeout(connect=_CONNECT_TIMEOUT, read=seconds + _READ_MARGIN, write=60.0, pool=60.0)


async def _send(url: str, content: bytes, timeout: httpx.Timeout, *, path: str = "/v1/acompletion",
                client: httpx.AsyncClient | None = None) -> httpx.Response:
    """POST the call, trying again while the relay doesn't answer, or answers
    "not yet" (:data:`_WAIT_KINDS`)."""
    client = client or _client()
    deadline = time.monotonic() + CONNECT_RETRY_SECONDS
    delay = 0.25
    warned = False
    while True:
        request = client.build_request("POST", f"{url}{path}", content=content,
                                       headers=_headers(), timeout=timeout)
        try:
            response = await client.send(request, stream=True)
            waiting = await _not_yet(response)
            if waiting is None:
                return response
            failure: Exception = waiting
            why = waiting.message
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            failure = RelayCallError(f"The deck's model relay at {url} isn't answering: {exc}", relay=True)
            failure.__cause__ = exc
            why = str(exc)
        if time.monotonic() + delay > deadline:
            raise failure
        if not warned:
            log.warning("Model relay not ready for this call; trying again", url=url, reason=why)
            warned = True
        await asyncio.sleep(delay)
        delay = min(delay * 2, 4.0)


class _RelayStream:
    """The relay's SSE as chunk dicts. ``event: done`` ends it (its extras go to
    this process's stores), ``event: error`` raises the provider's error at that
    point of the stream, as LiteLLM's own stream raises it."""

    def __init__(self, response: httpx.Response) -> None:
        self._response = response

    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        return self._chunks()

    async def _chunks(self) -> AsyncIterator[dict[str, Any]]:
        event = "message"
        data: list[str] = []
        done = False
        try:
            async for line in self._response.aiter_lines():
                if line:
                    if line.startswith(":"):
                        continue
                    field, _, value = line.partition(":")
                    value = value[1:] if value.startswith(" ") else value
                    if field == "event":
                        event = value.strip() or "message"
                    elif field == "data":
                        data.append(value)
                    continue
                if not data:
                    event = "message"
                    continue
                payload = json.loads("\n".join(data))
                kind, event, data = event, "message", []
                if kind == "done":
                    _keep_blocks(payload)
                    done = True
                elif kind == "error":
                    raise _error_from(payload)
                else:
                    yield payload
        except (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ReadError) as exc:
            raise RelayCallError(f"The model relay's stream broke off: {exc}", relay=True) from exc
        finally:
            await self._response.aclose()
        if not done:
            raise RelayCallError("The model relay's stream ended before the answer did", relay=True)


async def acompletion(**kwargs: Any) -> Any:
    """``litellm.acompletion(**kwargs)``, run by the deck's relay.

    ``relay_sync=True`` asks the relay to use LiteLLM's sync ``completion`` in a
    thread (the Gemini path in ``LiteLLMProvider.complete``)."""
    url = relay_url()
    if not url:
        raise RelayCallError("No model relay is configured for this agent", relay=True)
    sync = bool(kwargs.pop("relay_sync", False))
    content = json.dumps(_request_body(kwargs, sync=sync), default=str).encode()
    response = await _send(url, content, _call_timeout(kwargs))
    if response.status_code != 200:
        try:
            raw = await response.aread()
        finally:
            await response.aclose()
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
        raise _error_from(payload, http_status=response.status_code)
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        return _RelayStream(response)
    try:
        raw = await response.aread()
    finally:
        await response.aclose()
    data = json.loads(raw)
    if isinstance(data, dict):
        _keep_blocks(data.pop("_relay", None))
    return data


# ── LiteLLM's other calls (R4) ───────────────────────────────────────────


class Answer(dict):
    """A relay's JSON answer that reads like LiteLLM's response objects too:
    ``answer.choices[0].message.content`` as well as ``answer["choices"]``."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def as_answer(value: Any) -> Any:
    if isinstance(value, dict):
        return Answer({k: as_answer(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_answer(v) for v in value]
    return value


async def _call(path: str, kwargs: dict[str, Any], *, sync: bool = False,
                client: httpx.AsyncClient | None = None) -> Any:
    """One call that isn't streamed: its JSON answer, or :class:`RelayCallError`."""
    url = relay_url()
    if not url:
        raise RelayCallError("No model relay is configured for this agent", relay=True)
    content = json.dumps(_request_body(kwargs, sync=sync), default=str).encode()
    response = await _send(url, content, _call_timeout(kwargs), path=path, client=client)
    try:
        raw = await response.aread()
    finally:
        await response.aclose()
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    if response.status_code != 200:
        raise _error_from(payload, http_status=response.status_code)
    if not isinstance(payload, dict):
        raise RelayCallError("Model relay answered with something that isn't JSON", relay=True)
    _keep_blocks(payload.pop("_relay", None))
    return payload


def _fresh_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=None, trust_env=False)


def _blocking(call: Callable[[httpx.AsyncClient], Awaitable[Any]]) -> Any:
    """Run *call* to its end from sync code, on a client of its own (a client's
    pool belongs to one event loop). From a thread already running a loop, in
    a thread of its own."""
    async def run() -> Any:
        async with _fresh_client() as client:
            return await call(client)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(run())
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="relay-call") as pool:
        return pool.submit(asyncio.run, run()).result()


async def completion(**kwargs: Any) -> Answer:
    """LiteLLM's sync ``completion(**kwargs)``, run by the relay in a thread,
    as the agent ran it (a picture or audio read: never streamed)."""
    kwargs.pop("stream", None)
    return as_answer(await _call("/v1/acompletion", kwargs, sync=True))


async def image_generation(**kwargs: Any) -> Answer:
    """LiteLLM's ``image_generation(**kwargs)``, run by the relay."""
    return as_answer(await _call("/v1/image_generation", kwargs))


def embedding(**kwargs: Any) -> Answer:
    """LiteLLM's ``embedding(**kwargs)``, run by the relay. Sync, as the
    embedding providers call it."""
    return as_answer(_blocking(lambda client: _call("/v1/embedding", kwargs, client=client)))
