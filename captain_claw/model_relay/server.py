"""The model relay's server (see ``captain_claw/model_relay/__init__.py``).

Run by Flight Deck as ``python -m captain_claw.model_relay --port N`` with
``CAPTAIN_LLM_RELAY_TOKEN`` in its environment and no provider key: an agent
sends its own key with each call, and a call without one never picks up a key
from the relay's environment. It listens on 127.0.0.1 only and refuses any
request without the token, and any request a browser made.

It never logs a request's or an answer's content: only who called, the model,
the status, the chunks, time to first chunk and duration.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import sys
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from captain_claw.logging import get_logger
from captain_claw.model_relay import (
    ERROR_HEADER_PREFIXES,
    MAX_REQUEST_BYTES,
    PROTOCOL,
    TOKEN_ENV,
    code_version,
)

log = get_logger(__name__)

HOST = "127.0.0.1"

# LiteLLM's sync ``completion`` (the Gemini path, ``relay.sync``) runs here, so
# a burst of them can't take every thread of the loop's default pool.
_SYNC_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="relay-sync")

_SERVER_ID_PREFIX = "srvtoolu_"


class _Stats:
    def __init__(self) -> None:
        self.started_at = time.time()
        self.in_flight = 0
        self.calls = 0
        self.errors = 0


# ── Helpers ──────────────────────────────────────────────────────────────


def _refusal(status: int, message: str) -> JSONResponse:
    """The relay's own refusal (not the provider's)."""
    return JSONResponse({"error": {"message": message, "type": "RelayRefused",
                                   "status_code": status, "relay": True}}, status_code=status)


def _is_browser(request: Request) -> bool:
    names = {str(k).lower() for k in request.headers.keys()}
    return "origin" in names or any(n.startswith("sec-fetch-") for n in names)


def _authorized(request: Request, token: str) -> Response | None:
    """``None`` when the caller may use the relay, else the refusal."""
    if _is_browser(request):
        return _refusal(403, "The model relay is for this deck's agents, not browsers")
    given = request.headers.get("authorization", "")
    if given.lower().startswith("bearer "):
        given = given[7:]
    if not token or not hmac.compare_digest(given.strip().encode(), token.encode()):
        return _refusal(401, "Model relay: missing or wrong token")
    return None


def _dump(obj: Any) -> Any:
    """A LiteLLM response or chunk as plain JSON-able data. Usage rides on a
    chunk as an attribute LiteLLM sets after the fact, so it is read on its own
    when the dump left it out."""
    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
        return obj
    data: Any = None
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            data = dump(exclude_none=True)
        except Exception:  # noqa: BLE001 — fall back to the attributes below
            data = None
    if not isinstance(data, dict):
        data = {k: v for k, v in vars(obj).items() if not k.startswith("_")} if hasattr(obj, "__dict__") else {}
    usage = getattr(obj, "usage", None)
    if usage is not None and not data.get("usage"):
        data["usage"] = _dump(usage)
    return data


def _json_bytes(data: Any) -> bytes:
    return json.dumps(data, default=_json_default, separators=(",", ":")).encode()


def _json_default(obj: Any) -> Any:
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(exclude_none=True)
        except Exception:  # noqa: BLE001
            pass
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


def _status_of(exc: BaseException) -> int | None:
    try:
        status = getattr(exc, "status_code", None)
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _error_body(exc: BaseException) -> dict[str, Any]:
    """A failed call as the agent's stand-in rebuilds it: LiteLLM's whole message
    (it carries the provider's own words, which the agent's heals read), the
    provider's status and its retry and rate-limit headers."""
    headers: dict[str, str] = {}
    for source in (getattr(getattr(exc, "response", None), "headers", None),
                   getattr(exc, "litellm_response_headers", None)):
        try:
            items = dict(source or {}).items()
        except Exception:  # noqa: BLE001 — no readable headers on this one
            continue
        for key, value in items:
            name = str(key).lower()
            if name.startswith(ERROR_HEADER_PREFIXES):
                headers.setdefault(name, str(value))
    return {"error": {"message": str(exc), "type": type(exc).__name__,
                      "status_code": _status_of(exc), "headers": headers}}


def _error_response(exc: BaseException) -> Response:
    body = _error_body(exc)
    status = body["error"]["status_code"]
    http_status = status if isinstance(status, int) and 400 <= status <= 599 else 502
    return Response(_json_bytes(body), status_code=http_status, media_type="application/json")


def _server_call_ids(data: Any, *, delta: bool) -> set[str]:
    """Anthropic tool-search call ids (``srvtoolu_…``) in a response or chunk."""
    ids: set[str] = set()
    if not isinstance(data, dict):
        return ids
    for choice in data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        part = choice.get("delta" if delta else "message") or {}
        for call in (part.get("tool_calls") if isinstance(part, dict) else None) or []:
            call_id = str(call.get("id") or "") if isinstance(call, dict) else ""
            if call_id.startswith(_SERVER_ID_PREFIX):
                ids.add(call_id)
    return ids


def _kept_blocks(ids: set[str]) -> list[dict[str, Any]]:
    """The tool-search results LiteLLM dropped and the hook kept, for *ids*."""
    if not ids:
        return []
    from captain_claw.llm import anthropic_tool_search

    blocks = []
    for call_id in sorted(ids):
        block = anthropic_tool_search._take(call_id)
        if block is not None:
            blocks.append(block)
    return blocks


def _prepare(kwargs: dict[str, Any]) -> None:
    """What the agent used to do to LiteLLM's own state before a call: tell
    its model map that a new Claude model thinks and takes this effort."""
    model = str(kwargs.get("model") or "")
    if model.startswith("anthropic/") and ("thinking" in kwargs or "output_config" in kwargs):
        effort = (kwargs.get("output_config") or {}).get("effort") if isinstance(
            kwargs.get("output_config"), dict) else None
        from captain_claw.llm import _teach_litellm_reasoning

        _teach_litellm_reasoning(model, effort)


def _call_kwargs(body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The LiteLLM call and the relay's own flags from a request body."""
    route = body.pop("route", None) or {}
    flags = body.pop("relay", None) or {}
    if not isinstance(route, dict) or not isinstance(flags, dict):
        raise ValueError("route and relay must be objects")
    kwargs = dict(body)
    kwargs.update(route)
    if not isinstance(kwargs.get("model"), str) or not kwargs["model"].strip():
        raise ValueError("route.model is required")
    return kwargs, flags


def _quiet_litellm(litellm: Any) -> None:
    """Never a request's content in LiteLLM's own log lines."""
    for name, value in (("turn_off_message_logging", True), ("redact_messages_in_exceptions", True),
                        ("suppress_debug_info", True), ("set_verbose", False)):
        with contextlib.suppress(Exception):
            setattr(litellm, name, value)


async def _close_stream(stream: Any) -> None:
    """Stop reading upstream: the agent went away (a stopped turn), so nobody
    pays for tokens no one reads."""
    for target in (stream, getattr(stream, "completion_stream", None)):
        close = getattr(target, "aclose", None)
        if callable(close):
            with contextlib.suppress(Exception):
                await close()


# ── The app ──────────────────────────────────────────────────────────────


def create_app(token: str) -> Starlette:
    stats = _Stats()
    version = code_version()

    async def health(request: Request) -> Response:
        denied = _authorized(request, token)
        if denied is not None:
            return denied
        return JSONResponse({
            "ok": True, "pid": os.getpid(), "code": version, "protocol": PROTOCOL,
            "in_flight": stats.in_flight, "calls": stats.calls, "errors": stats.errors,
            "uptime_s": round(time.time() - stats.started_at, 1),
        })

    async def acompletion(request: Request) -> Response:
        denied = _authorized(request, token)
        if denied is not None:
            return denied
        try:
            length = int(request.headers.get("content-length") or 0)
        except ValueError:
            length = 0
        if length > MAX_REQUEST_BYTES:
            return _refusal(413, "Model relay: request too large")
        raw = await request.body()
        if len(raw) > MAX_REQUEST_BYTES:
            return _refusal(413, "Model relay: request too large")
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            kwargs, flags = _call_kwargs(body)
        except ValueError as exc:
            return _refusal(400, f"Model relay: bad request ({exc})")
        agent = request.headers.get("x-agent-slug", "")[:80]
        return await _run(kwargs, flags, agent)

    async def _run(kwargs: dict[str, Any], flags: dict[str, Any], agent: str) -> Response:
        import litellm

        started = time.monotonic()
        model = str(kwargs.get("model") or "")
        streamed = bool(kwargs.get("stream"))
        stats.calls += 1
        stats.in_flight += 1
        handed_off = False  # the stream's own frames() settles in_flight from then on
        try:
            _prepare(kwargs)
            if not streamed and flags.get("sync"):
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(_SYNC_POOL, partial(litellm.completion, **kwargs))
            else:
                result = await litellm.acompletion(**kwargs)
            if not hasattr(result, "__aiter__"):
                data = _dump(result)
                data["_relay"] = {"kept_blocks": _kept_blocks(_server_call_ids(data, delta=False))}
                log.info("Relay call", agent=agent, model=model, stream=False, status=200,
                         ms=round((time.monotonic() - started) * 1000))
                return Response(_json_bytes(data), media_type="application/json")
            # A stream (asked for, or what a provider returned for stream=False):
            # its first chunk is read here, so a request the provider refuses
            # while the stream starts still answers with the provider's status.
            iterator = result.__aiter__()
            try:
                first: Any = await iterator.__anext__()
            except StopAsyncIteration:
                first = None
            handed_off = True
            return StreamingResponse(
                _frames(result, iterator, first, agent=agent, model=model, started=started),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"})
        except Exception as exc:  # noqa: BLE001 — every failure goes back to the agent
            stats.errors += 1
            log.info("Relay call failed", agent=agent, model=model, stream=streamed,
                     status=_status_of(exc), error_type=type(exc).__name__,
                     ms=round((time.monotonic() - started) * 1000))
            return _error_response(exc)
        finally:
            if not handed_off:
                stats.in_flight -= 1

    async def _frames(stream: Any, iterator: Any, first: Any, *, agent: str, model: str,
                      started: float) -> AsyncIterator[bytes]:
        ids: set[str] = set()
        chunks = 0
        first_at = time.monotonic()
        status = 200
        try:
            if first is not None:
                data = _dump(first)
                ids |= _server_call_ids(data, delta=True)
                chunks += 1
                yield b"data: " + _json_bytes(data) + b"\n\n"
            async for chunk in iterator:
                data = _dump(chunk)
                ids |= _server_call_ids(data, delta=True)
                chunks += 1
                yield b"data: " + _json_bytes(data) + b"\n\n"
            yield b"event: done\ndata: " + _json_bytes({"kept_blocks": _kept_blocks(ids)}) + b"\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            status = 499  # the agent went away (a stopped turn)
            await _close_stream(stream)
            raise
        except Exception as exc:  # noqa: BLE001 — the stream broke after it started
            stats.errors += 1
            status = _status_of(exc) or 502
            yield b"event: error\ndata: " + _json_bytes(_error_body(exc)) + b"\n\n"
        finally:
            stats.in_flight -= 1
            log.info("Relay call", agent=agent, model=model, stream=True, status=status,
                     chunks=chunks, first_chunk_ms=round((first_at - started) * 1000),
                     ms=round((time.monotonic() - started) * 1000))

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        # LiteLLM loads once, before the first call, with the hooks the
        # agent's calls rely on.
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        _quiet_litellm(litellm)
        from captain_claw.llm import anthropic_tool_search

        anthropic_tool_search.install()
        log.info("Model relay ready", pid=os.getpid(), code=version)
        yield
        _SYNC_POOL.shutdown(wait=False, cancel_futures=True)

    return Starlette(routes=[
        Route("/health", health, methods=["GET"]),
        Route("/v1/acompletion", acompletion, methods=["POST"]),
    ], lifespan=lifespan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m captain_claw.model_relay",
                                     description="The deck's model relay: one LiteLLM for its agents.")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    token = os.environ.pop(TOKEN_ENV, "").strip()
    if not token:
        print(f"The model relay needs {TOKEN_ENV} in its environment.", file=sys.stderr)
        return 2
    import uvicorn

    uvicorn.run(create_app(token), host=HOST, port=args.port, log_level="warning",
                access_log=False, timeout_keep_alive=75, timeout_graceful_shutdown=30)
    return 0
