"""An A2A door: JSON-RPC requests in, an agent's turns out.

Both of Flight Deck's doors use it: a public agent's (``public_agent_a2a``,
visitors with a code) and an owner's own agents' (``agent_a2a``, a personal
access token). What differs — who may call, how a turn runs, where its files
are — is the door's :class:`Backend`; this module does the protocol:

* ``SendMessage`` starts a turn and waits for it (``BLOCK_S``, then the task
  comes back still working: ``GetTask`` or ``SubscribeToTask`` follow it);
  ``returnImmediately`` / v0.3's ``blocking: false`` answer at once.
* ``SendStreamingMessage`` / ``SubscribeToTask``: Server-Sent Events — the
  task, its progress as status updates, its reply and files as artifacts,
  the end state; the stream then closes.
* ``GetTask``, ``ListTasks``, ``CancelTask`` on the caller's own tasks only.
* No push notifications and no extended card (the card says so).

A task is one turn of the agent. A follow-up goes as a new task in the same
``contextId`` (a task that has ended takes no more messages, as the spec
asks). Tasks are kept in memory for ``TASK_KEEP_S`` after they end.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi.responses import JSONResponse, Response, StreamingResponse

from captain_claw.flight_deck import a2a_wire as w
from captain_claw.logging import get_logger

log = get_logger(__name__)

BLOCK_S_DEFAULT = 100.0        # a blocking send waits this long, then answers "working"
POLL_S = 0.5                   # a stream looks at its turn this often
KEEPALIVE_S = 15.0
TASK_KEEP_S = 3600.0           # an ended task, kept for GetTask
MAX_TASKS = 5000
MAX_CONTEXTS = 20_000
LIST_PAGE_DEFAULT = 50
LIST_PAGE_MAX = 100
BODY_MAX = 40 * 1024 * 1024    # 25 MB of files as base64, and the rest


def block_seconds() -> float:
    try:
        value = float(os.environ.get("FD_A2A_BLOCK_SECONDS", "") or BLOCK_S_DEFAULT)
    except ValueError:
        return BLOCK_S_DEFAULT
    return min(max(value, 5.0), 600.0)


@dataclass
class Snap:
    """A turn as it stands: what the door turns into a Task."""
    state: str                        # an a2a_wire task state
    doing: str = ""                   # a line on what it is doing now
    reply: str = ""
    files: list[dict] = field(default_factory=list)   # url parts (a2a_wire.url_part)
    error: str = ""
    changed: float = field(default_factory=time.time)


class Rejected(Exception):  # noqa: N818 — reads as the outcome
    """The agent won't take this message now (a limit, a busy chat): the
    task is created already ended, rejected, with this reason."""


class Backend:
    """What one door does for one request. ``key`` names whose tasks these
    are; a task made under one key is unknown under any other."""

    key: str = ""

    def new_context(self, msg: w.InMessage) -> dict:
        """State kept with a new context (e.g. which chat it is)."""
        return {}

    async def start(self, msg: w.InMessage, context: dict) -> Any:
        """Start a turn for *msg*; its handle. Rejected or A2AError otherwise."""
        raise NotImplementedError

    def snap(self, handle: Any) -> Snap:
        raise NotImplementedError

    async def wait(self, handle: Any, seconds: float) -> None:
        """Until the turn ends or *seconds* pass."""
        await asyncio.sleep(seconds)

    async def cancel(self, handle: Any) -> bool:
        """Begin cancelling the turn; False when this door can't."""
        return False


@dataclass
class Record:
    id: str
    key: str
    context_id: str
    message: dict                     # the caller's message (v1.0, for history)
    handle: Any = None
    rejected: str = ""
    canceled: bool = False
    created: float = field(default_factory=time.time)
    ended: float = 0.0
    final: Snap | None = None         # the last snap once it ended


_TASKS: dict[str, Record] = {}
_CONTEXTS: dict[tuple[str, str], dict] = {}


def _prune() -> None:
    now = time.time()
    for tid in [r.id for r in _TASKS.values() if r.ended and now - r.ended > TASK_KEEP_S]:
        _TASKS.pop(tid, None)
    while len(_TASKS) >= MAX_TASKS:
        oldest = min((r for r in _TASKS.values() if r.ended), key=lambda r: r.ended, default=None)
        if oldest is None:
            break
        _TASKS.pop(oldest.id, None)
    while len(_CONTEXTS) >= MAX_CONTEXTS:
        _CONTEXTS.pop(next(iter(_CONTEXTS)))


def _snap(backend: Backend, rec: Record) -> Snap:
    if rec.final is not None:
        return rec.final
    if rec.rejected:
        snap = Snap(w.REJECTED, error=rec.rejected, changed=rec.created)
    else:
        try:
            snap = backend.snap(rec.handle)
        except Exception as exc:  # noqa: BLE001 — a turn we can't read has failed
            log.warning("A2A turn unreadable", error=type(exc).__name__)
            snap = Snap(w.FAILED, error="The agent's turn was lost.")
        if rec.canceled and snap.state not in w.TERMINAL:
            snap = Snap(w.CANCELED, doing="", reply=snap.reply, files=snap.files)
    if snap.state in w.TERMINAL:
        rec.ended = rec.ended or time.time()
        rec.final = snap
    return snap


def _artifacts(snap: Snap) -> list[dict]:
    out: list[dict] = []
    if snap.reply:
        out.append({"artifactId": "reply", "name": "reply",
                    "parts": [w.text_part(snap.reply, "text/markdown")]})
    for i, part in enumerate(snap.files):
        out.append({"artifactId": f"file-{i + 1}", "name": part.get("filename") or f"file {i + 1}",
                    "parts": [part]})
    return out


def _status(rec: Record, snap: Snap) -> dict:
    words = snap.error if snap.state in (w.FAILED, w.REJECTED) else (
        snap.doing if snap.state in (w.WORKING, w.SUBMITTED) else "")
    msg = w.agent_message([w.text_part(words)], task_id=rec.id, context_id=rec.context_id) if words else None
    return w.status(snap.state, message=msg, timestamp=w.iso_of(snap.changed))


def task_view(backend: Backend, rec: Record, history_length: object = None) -> dict:
    snap = _snap(backend, rec)
    history = [rec.message]
    if snap.reply and snap.state in w.TERMINAL:
        history.append(w.agent_message([w.text_part(snap.reply)], task_id=rec.id,
                                       context_id=rec.context_id, message_id=f"{rec.id}-reply"))
    return w.task(rec.id, rec.context_id, _status(rec, snap),
                  artifacts=_artifacts(snap) if snap.state in w.TERMINAL else None,
                  history=w.history_slice(history, history_length))


def _own(backend: Backend, task_id: object) -> Record:
    rec = _TASKS.get(str(task_id or ""))
    if rec is None or rec.key != backend.key:
        raise w.A2AError("TASK_NOT_FOUND")
    return rec


# ── Methods ───────────────────────────────────────────────────────────────


def _config(params: dict) -> dict:
    conf = params.get("configuration")
    return conf if isinstance(conf, dict) else {}


def _blocking(params: dict, version: str) -> bool:
    conf = _config(params)
    if version == w.V03:
        return conf.get("blocking") is not False
    return conf.get("returnImmediately") is not True


async def _send(backend: Backend, params: dict) -> Record:
    """The message as a new task (started, or rejected)."""
    if _config(params).get("taskPushNotificationConfig") or _config(params).get("pushNotificationConfig"):
        raise w.A2AError("PUSH_NOTIFICATION_NOT_SUPPORTED")
    msg = w.read_message(params)
    if msg.task_id:
        earlier = _own(backend, msg.task_id)
        if msg.context_id and msg.context_id != earlier.context_id:
            raise w.A2AError("INVALID_PARAMS", "message.contextId doesn't match the task's")
        state = _snap(backend, earlier).state
        raise w.A2AError("UNSUPPORTED_OPERATION",
                         "That task has ended; send the next message without a taskId, in its contextId"
                         if state in w.TERMINAL else
                         "That task is still being answered; wait for it to end")
    _prune()
    context_id = msg.context_id or w.new_id("ctx-")
    ctx_key = (backend.key, context_id)
    context = _CONTEXTS.get(ctx_key)
    if context is None:
        context = backend.new_context(msg)
        _CONTEXTS[ctx_key] = context
    msg.context_id = context_id
    rec = Record(id=w.new_id("task-"), key=backend.key, context_id=context_id,
                 message={**msg.wire, "contextId": context_id})
    rec.message["taskId"] = rec.id
    try:
        rec.handle = await backend.start(msg, context)
    except Rejected as exc:
        rec.rejected = str(exc) or "The agent can't take this message now."
    _TASKS[rec.id] = rec
    return rec


async def _wait(backend: Backend, rec: Record, seconds: float) -> None:
    if rec.handle is None or rec.rejected or _snap(backend, rec).state in w.TERMINAL:
        return
    try:
        await backend.wait(rec.handle, seconds)
    except Exception:  # noqa: BLE001 — the snap says how it went
        pass


async def _list(backend: Backend, params: dict) -> dict:
    size = params.get("pageSize", LIST_PAGE_DEFAULT)
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= LIST_PAGE_MAX:
        raise w.A2AError("INVALID_PARAMS", f"pageSize is 1 to {LIST_PAGE_MAX}")
    try:
        start = int(params.get("pageToken") or 0)
    except (TypeError, ValueError):
        raise w.A2AError("INVALID_PARAMS", "pageToken isn't one this server gave") from None
    want_ctx = str(params.get("contextId") or "")
    want_state = str(params.get("status") or "")
    if want_state and not want_state.startswith("TASK_STATE_"):
        want_state = w._STATE_V1.get(want_state, want_state)
    rows = []
    for rec in _TASKS.values():
        if rec.key != backend.key or (want_ctx and rec.context_id != want_ctx):
            continue
        snap = _snap(backend, rec)
        if want_state and snap.state != want_state:
            continue
        rows.append((snap.changed, rec))
    rows.sort(key=lambda r: r[0], reverse=True)
    page = rows[start:start + size]
    tasks = []
    for _changed, rec in page:
        t = task_view(backend, rec, params.get("historyLength", 0))
        if params.get("includeArtifacts") is not True:
            t.pop("artifacts", None)
        tasks.append(t)
    nxt = start + size
    return {"tasks": tasks, "nextPageToken": str(nxt) if nxt < len(rows) else "",
            "pageSize": size, "totalSize": len(rows)}


async def _cancel(backend: Backend, params: dict) -> dict:
    rec = _own(backend, params.get("id"))
    if _snap(backend, rec).state in w.TERMINAL or rec.handle is None:
        raise w.A2AError("TASK_NOT_CANCELABLE", "That task has already ended")
    if not await backend.cancel(rec.handle):
        raise w.A2AError("TASK_NOT_CANCELABLE", "This agent's turns can't be cancelled; it will answer")
    rec.canceled = True
    return task_view(backend, rec)


async def call(backend: Backend, method: str, params: dict, version: str) -> Any:
    """A non-streaming method's result (v1.0 shape), or A2AError."""
    if method == "SendMessage":
        rec = await _send(backend, params)
        if _blocking(params, version):
            await _wait(backend, rec, block_seconds())
        return {"task": task_view(backend, rec, _config(params).get("historyLength"))}
    if method == "GetTask":
        rec = _own(backend, params.get("id"))
        return task_view(backend, rec, params.get("historyLength"))
    if method == "ListTasks":
        return await _list(backend, params)
    if method == "CancelTask":
        return await _cancel(backend, params)
    if "PushNotificationConfig" in method:
        raise w.A2AError("PUSH_NOTIFICATION_NOT_SUPPORTED")
    if method == "GetExtendedAgentCard":
        raise w.A2AError("UNSUPPORTED_OPERATION", "This agent has no extended card")
    raise w.A2AError("METHOD_NOT_FOUND", f"Method not found: {method}")


async def stream(backend: Backend, rec: Record) -> AsyncIterator[dict]:
    """The task, then its progress, its artifacts and its end (v1.0 events)."""
    last_doing = _snap(backend, rec).doing
    yield {"task": task_view(backend, rec)}
    while True:
        snap = _snap(backend, rec)
        if snap.state in w.TERMINAL:
            for art in _artifacts(snap):
                yield {"artifactUpdate": w.artifact_update(rec.id, rec.context_id, art)}
            yield {"statusUpdate": w.status_update(rec.id, rec.context_id, _status(rec, snap))}
            return
        if snap.doing != last_doing:
            last_doing = snap.doing
            if snap.doing:
                yield {"statusUpdate": w.status_update(rec.id, rec.context_id, _status(rec, snap))}
        await _wait(backend, rec, POLL_S)


def _sse_response(events: AsyncIterator[dict], req_id: Any, version: str) -> StreamingResponse:
    async def body() -> AsyncIterator[bytes]:
        queue: asyncio.Queue = asyncio.Queue()

        async def pump() -> None:
            try:
                async for ev in events:
                    await queue.put(w.result(req_id, ev if version == w.V1 else w.legacy(ev)))
            except w.A2AError as exc:
                await queue.put(w.error(req_id, exc, version))
            except Exception as exc:  # noqa: BLE001 — told in the stream, never a broken one
                log.warning("A2A stream failed", error=type(exc).__name__)
                await queue.put(w.error(req_id, w.A2AError("INTERNAL"), version))
            finally:
                await queue.put(None)

        task = asyncio.create_task(pump())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_S)
                except TimeoutError:
                    yield w.KEEPALIVE
                    continue
                if item is None:
                    return
                yield w.sse(item)
        finally:
            task.cancel()

    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def handle(backend: Backend, body: Any, headers: Any) -> Response:
    """One JSON-RPC request to this door, answered (JSON, or an event stream)."""
    no_store = {"Cache-Control": "no-store"}
    if not isinstance(body, dict) or body.get("jsonrpc") != "2.0" or "method" not in body:
        req_id = body.get("id") if isinstance(body, dict) else None
        return JSONResponse(w.error(req_id, w.A2AError("INVALID_REQUEST")), headers=no_store)
    req_id = body.get("id")
    version = w.V03 if str(body.get("method") or "") in w.METHODS_V03 else w.V1
    try:
        method, version = w.method_of(body.get("method"), headers)
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        if req_id is None:   # a notification: A2A has none to act on
            return Response(status_code=204)
        if method in ("SendStreamingMessage", "SubscribeToTask"):
            if method == "SendStreamingMessage":
                rec = await _send(backend, params)
            else:
                rec = _own(backend, params.get("id"))
                if _snap(backend, rec).state in w.TERMINAL:
                    raise w.A2AError("UNSUPPORTED_OPERATION", "That task has ended; GetTask has its result")
            return _sse_response(stream(backend, rec), req_id, version)
        value = await call(backend, method, params, version)
    except w.A2AError as exc:
        return JSONResponse(w.error(req_id, exc, version), headers=no_store)
    if version == w.V03 and method in ("SendMessage", "GetTask", "CancelTask"):
        value = w.legacy(value if method == "SendMessage" else {"task": value})
    elif version == w.V03 and method == "ListTasks":
        value = {**value, "tasks": [w.legacy_task(t) for t in value["tasks"]]}
    return JSONResponse(w.result(req_id, value), headers=no_store)


async def read_body(request: Any) -> tuple[Any, Response | None]:
    """The request's JSON, or the error response to send instead."""
    try:
        length = int(request.headers.get("content-length") or 0)
    except ValueError:
        length = 0
    if length > BODY_MAX:
        return None, JSONResponse(w.error(None, w.A2AError("INVALID_REQUEST", "The request is too large")),
                                  status_code=413)
    try:
        raw = await request.body()
        if len(raw) > BODY_MAX:
            raise ValueError
        return json.loads(raw), None
    except Exception:  # noqa: BLE001
        return None, JSONResponse(w.error(None, w.A2AError("PARSE_ERROR")), status_code=400)


def card_response(card: dict, request: Any = None, *, private: bool = False) -> Response:
    """A card with an ETag (304 when the caller has it), cacheable for five
    minutes: by anyone, or only by the caller when it took a sign-in."""
    import hashlib

    raw = json.dumps(card, ensure_ascii=False, sort_keys=True).encode()
    etag = '"' + hashlib.sha256(raw).hexdigest()[:32] + '"'
    headers = {"Cache-Control": ("private" if private else "public") + ", max-age=300", "ETag": etag}
    if not private:
        headers["Access-Control-Allow-Origin"] = "*"
    if request is not None and etag in str(request.headers.get("if-none-match") or ""):
        return Response(status_code=304, headers=headers)
    return JSONResponse(card, headers=headers)
