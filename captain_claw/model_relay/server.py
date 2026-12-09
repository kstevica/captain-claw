"""The model relay's server (see ``captain_claw/model_relay/__init__.py``).

Run by Flight Deck as ``python -m captain_claw.model_relay --port N
--control-file F`` with ``CAPTAIN_LLM_RELAY_TOKEN`` in its environment and no
provider key: an agent sends its own key with each call, and a call without one
never picks up a key from the relay's environment. It listens on 127.0.0.1 only
and refuses any request a browser made, any call without the token, and any
call from an agent that isn't in Flight Deck's snapshot or that goes where its
snapshot entry doesn't let it (``access.py``). *F* holds the control token
Flight Deck sends the snapshot with; agents never get it.

A stream is read from the provider as it comes, and held for the agent up to
:data:`STREAM_BUFFER_CAP` bytes: an agent that stops reading its answer has it
ended with an error then, so a stuck agent can't make the relay hold it all.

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
from captain_claw.model_relay import access as relay_access

log = get_logger(__name__)

HOST = "127.0.0.1"

# LiteLLM's sync calls run in a pool of the relay's own (one per app, ended
# with it), so a burst of them can't take every thread of the loop's default
# pool: ``completion`` (the Gemini path and the agents' picture and audio
# reads, ``relay.sync``), ``image_generation``, ``embedding``.
SYNC_WORKERS = 16

# The routes for LiteLLM's other calls (R4) and the LiteLLM function each runs.
SIDE_CALLS = {"image_generation": "image_generation", "embedding": "embedding"}

_SERVER_ID_PREFIX = "srvtoolu_"

# What the relay holds of one stream that its agent hasn't read yet.
STREAM_BUFFER_CAP = 32 * 1024 * 1024


class _Stats:
    def __init__(self) -> None:
        self.started_at = time.time()
        self.in_flight = 0
        self.calls = 0
        self.errors = 0


# ── Helpers ──────────────────────────────────────────────────────────────


def _refusal(status: int, message: str, kind: str = "RelayRefused") -> JSONResponse:
    """The relay's own refusal (not the provider's)."""
    return JSONResponse({"error": {"message": message, "type": kind,
                                   "status_code": status, "relay": True}}, status_code=status)


def _is_browser(request: Request) -> bool:
    names = {str(k).lower() for k in request.headers.keys()}
    return "origin" in names or any(n.startswith("sec-fetch-") for n in names)


def _authorized(request: Request, token: str) -> Response | None:
    """``None`` when the request shows *token*, else the refusal. Never a browser."""
    if _is_browser(request):
        return _refusal(403, "The model relay is for this deck's agents, not browsers")
    given = request.headers.get("authorization", "")
    if given.lower().startswith("bearer "):
        given = given[7:]
    if not token or not hmac.compare_digest(given.strip().encode(), token.encode()):
        return _refusal(401, "Model relay: missing or wrong token")
    return None


async def _read_body(request: Request) -> bytes | Response:
    try:
        length = int(request.headers.get("content-length") or 0)
    except ValueError:
        length = 0
    if length > MAX_REQUEST_BYTES:
        return _refusal(413, "Model relay: request too large")
    raw = await request.body()
    if len(raw) > MAX_REQUEST_BYTES:
        return _refusal(413, "Model relay: request too large")
    return raw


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


async def _frames(stream: Any, iterator: Any, first: Any, *, stats: _Stats, agent: str, model: str,
                  started: float) -> AsyncIterator[bytes]:
    """The answer's SSE frames. The provider's stream is read by a task of
    its own, as fast as the provider sends; the agent reads from what it
    holds. Past :data:`STREAM_BUFFER_CAP` unread, the stream ends."""
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    held = 0
    chunks = 0
    status = 200
    first_at = time.monotonic()

    def put(frame: bytes) -> None:
        nonlocal held
        queue.put_nowait(frame)
        held += len(frame)

    async def pump() -> None:
        nonlocal chunks, status
        ids: set[str] = set()
        try:
            pending = [first] if first is not None else []
            for chunk in pending:
                data = _dump(chunk)
                ids |= _server_call_ids(data, delta=True)
                chunks += 1
                put(b"data: " + _json_bytes(data) + b"\n\n")
            async for chunk in iterator:
                if held > STREAM_BUFFER_CAP:
                    status = 507
                    stats.errors += 1
                    await _close_stream(stream)
                    put(b"event: error\ndata: " + _json_bytes({"error": {
                        "message": ("The model relay ended this answer: the agent stopped reading it "
                                    f"(over {STREAM_BUFFER_CAP // (1024 * 1024)} MB waiting)"),
                        "type": "RelayBackpressure", "status_code": None, "relay": True}}) + b"\n\n")
                    return
                data = _dump(chunk)
                ids |= _server_call_ids(data, delta=True)
                chunks += 1
                put(b"data: " + _json_bytes(data) + b"\n\n")
            put(b"event: done\ndata: " + _json_bytes({"kept_blocks": _kept_blocks(ids)}) + b"\n\n")
        except asyncio.CancelledError:
            await _close_stream(stream)
            raise
        except Exception as exc:  # noqa: BLE001 — the stream broke after it started
            stats.errors += 1
            status = _status_of(exc) or 502
            put(b"event: error\ndata: " + _json_bytes(_error_body(exc)) + b"\n\n")
        finally:
            queue.put_nowait(None)

    task = asyncio.get_running_loop().create_task(pump())
    try:
        while True:
            frame = await queue.get()
            if frame is None:
                break
            held -= len(frame)
            yield frame
    except (asyncio.CancelledError, GeneratorExit):
        status = 499  # the agent went away (a stopped turn)
        raise
    finally:
        if not task.done():
            task.cancel()  # pump() closes the provider's stream
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        stats.in_flight -= 1
        log.info("Relay call", agent=agent, model=model, stream=True, status=status,
                 chunks=chunks, first_chunk_ms=round((first_at - started) * 1000),
                 ms=round((time.monotonic() - started) * 1000))


# ── The app ──────────────────────────────────────────────────────────────


def create_app(token: str, control_token: str) -> Starlette:
    """*token*: what agents show; *control_token*: what Flight Deck shows to
    send the snapshot of who may call (``access.py``)."""
    if not token or not control_token or hmac.compare_digest(token, control_token):
        raise ValueError("the relay needs two different tokens")
    stats = _Stats()
    pool = ThreadPoolExecutor(max_workers=SYNC_WORKERS, thread_name_prefix="relay-sync")
    version = code_version()
    access = relay_access.Access()

    async def health(request: Request) -> Response:
        denied = _authorized(request, token)
        if denied is not None:
            denied = _authorized(request, control_token)
        if denied is not None:
            return denied
        return JSONResponse({
            "ok": True, "pid": os.getpid(), "code": version, "protocol": PROTOCOL,
            "snapshot": access.version, "agents": len(access),
            "in_flight": stats.in_flight, "calls": stats.calls, "errors": stats.errors,
            "uptime_s": round(time.time() - stats.started_at, 1),
        })

    async def snapshot(request: Request) -> Response:
        denied = _authorized(request, control_token)
        if denied is not None:
            return denied
        raw = await _read_body(request)
        if isinstance(raw, Response):
            return raw
        try:
            access.load(json.loads(raw))
        except ValueError as exc:
            return _refusal(400, f"Model relay: bad snapshot ({exc})")
        log.info("Model relay: agents updated", version=access.version, agents=len(access))
        return JSONResponse({"ok": True, "version": access.version, "agents": len(access)})

    async def _admit(request: Request, *, side: bool = False,
                     ) -> tuple[relay_access.Caller, dict[str, Any], dict[str, Any]] | Response:
        """The caller and its LiteLLM call, or the refusal: the token, the
        agent, the body, then where the call goes. LiteLLM's embedding and
        image calls (*side*) don't take ``base_url``, only ``api_base``: it is
        taken out, so it never decides where one goes or passes the check."""
        denied = _authorized(request, token)
        if denied is not None:
            return denied
        try:
            caller = access.caller(request.headers)
        except relay_access.Refused as refused:
            return _refusal(refused.status, refused.message, refused.kind)
        raw = await _read_body(request)
        if isinstance(raw, Response):
            return raw
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
            kwargs, flags = _call_kwargs(body)
        except ValueError as exc:
            return _refusal(400, f"Model relay: bad request ({exc})")
        if side:
            kwargs.pop("base_url", None)
        try:
            access.check_target(caller, kwargs)
        except relay_access.Refused as refused:
            log.warning("Relay call refused", agent=caller.slug, model=str(kwargs.get("model") or ""),
                        reason=refused.kind)
            return _refusal(refused.status, refused.message, refused.kind)
        return caller, kwargs, flags

    async def acompletion(request: Request) -> Response:
        admitted = await _admit(request)
        if isinstance(admitted, Response):
            return admitted
        caller, kwargs, flags = admitted
        return await _run(kwargs, flags, caller.slug)

    async def side_call(request: Request) -> Response:
        """LiteLLM's ``image_generation`` or ``embedding``: its sync function in
        the relay's pool, as the agent ran it, and its answer as JSON."""
        kind = request.url.path.rsplit("/", 1)[-1]
        admitted = await _admit(request, side=True)
        if isinstance(admitted, Response):
            return admitted
        caller, kwargs, _flags = admitted
        import litellm

        started = time.monotonic()
        model = str(kwargs.get("model") or "")
        stats.calls += 1
        stats.in_flight += 1
        try:
            run = getattr(litellm, SIDE_CALLS[kind])
            result = await asyncio.get_running_loop().run_in_executor(pool, partial(run, **kwargs))
            data = _dump(result)
            log.info("Relay call", kind=kind, agent=caller.slug, model=model, status=200,
                     ms=round((time.monotonic() - started) * 1000))
            return Response(_json_bytes(data), media_type="application/json")
        except Exception as exc:  # noqa: BLE001 — every failure goes back to the agent
            stats.errors += 1
            log.info("Relay call failed", kind=kind, agent=caller.slug, model=model,
                     status=_status_of(exc), error_type=type(exc).__name__,
                     ms=round((time.monotonic() - started) * 1000))
            return _error_response(exc)
        finally:
            stats.in_flight -= 1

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
                result = await loop.run_in_executor(pool, partial(litellm.completion, **kwargs))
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
                _frames(result, iterator, first, stats=stats, agent=agent, model=model, started=started),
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
        pool.shutdown(wait=False, cancel_futures=True)

    app = Starlette(routes=[
        Route("/health", health, methods=["GET"]),
        Route("/v1/acompletion", acompletion, methods=["POST"]),
        *(Route(f"/v1/{kind}", side_call, methods=["POST"]) for kind in SIDE_CALLS),
        Route("/control/snapshot", snapshot, methods=["PUT"]),
    ], lifespan=lifespan)
    app.state.access = access
    app.state.stats = stats
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m captain_claw.model_relay",
                                     description="The deck's model relay: one LiteLLM for its agents.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--control-file", required=True,
                        help="the file holding the token Flight Deck sends the snapshot with")
    args = parser.parse_args(argv)
    token = os.environ.pop(TOKEN_ENV, "").strip()
    try:
        with open(args.control_file, encoding="utf-8") as fh:
            control_token = fh.read().strip()
    except OSError as exc:
        print(f"The model relay can't read its control file: {exc}", file=sys.stderr)
        return 2
    if not token or not control_token:
        print(f"The model relay needs {TOKEN_ENV} in its environment and a control token.", file=sys.stderr)
        return 2
    import uvicorn

    uvicorn.run(create_app(token, control_token), host=HOST, port=args.port, log_level="warning",
                access_log=False, timeout_keep_alive=75, timeout_graceful_shutdown=30)
    return 0
