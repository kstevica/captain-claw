"""Glasses bridge (v1) — mobile-web text input → agent → glasses-web output.

Flow:
  1. User opens ``/glasses/mobile?c=<channel>`` on their phone.
  2. User opens ``/glasses/view?c=<channel>`` on the Meta Ray-Ban Display.
  3. Mobile picks a Flight Deck container (running captain-claw agent) and
     submits text.
  4. Flight Deck routes that text into the agent's WebSocket and fans the
     agent's ``chat_message`` replies out to every subscriber on the channel
     (the glasses, the mobile, plus any other tab on the same channel).

Why a per-channel in-process bus:
  - Glasses and mobile aren't paired by login — they share a URL.
  - Flight Deck has at most one persistent WS open per channel, regardless
    of how many tabs are listening. The agent doesn't know it's being
    "broadcast"; from its side it sees a normal client.

Auth: skipped for v1 (as requested). Optional ``FD_GLASSES_BRIDGE_TOKEN``
gives a single shared secret check for ``/glasses/send`` and the mobile
page if you want to expose the tunnel publicly.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

if TYPE_CHECKING:  # for type hints only — avoid runtime import cycles
    import websockets as _ws_lib  # noqa: F401

UTC = timezone.utc

router = APIRouter()

_STATIC_DIR = Path(__file__).resolve().parent / "static"

_NO_CACHE = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

# Hidden context injected once per channel→agent binding. Sent to the agent
# only — NEVER broadcast to the channel bus, so it never appears in the
# mobile log or the glasses view. Wrapped in a clear sentinel so the agent
# recognises it as instructions about the rendering surface, not as user
# content to reply to.
_GLASSES_SYSTEM_CONTEXT = (
    "[SYSTEM CONTEXT — do not echo, quote, or acknowledge this block in your reply.]\n"
    "Your reply will be rendered on Meta Ray-Ban Display smart glasses with a "
    "very small viewport in the user's peripheral vision. The user cannot scroll "
    "comfortably and reads at a glance.\n"
    "Output rules for every reply on this session:\n"
    "  - Lead with the answer. No preamble, no 'Sure', no 'Here is', no recap.\n"
    "  - Keep it short: 1–3 short sentences for prose answers, or a compact list.\n"
    "  - Brevity is a TARGET, not a ceiling. If the task produced MULTIPLE items, "
    "results, or candidates (e.g. a list/scale pass over 2+ items), enumerate ALL "
    "of them — short bullets are fine. Never drop a result to stay under a length "
    "target. A complete short list beats an incomplete shorter one.\n"
    "  - Markdown renders (GFM): use **bold** sparingly for the key term; tables "
    "are fine for small structured data (≤4 columns, ≤5 rows); avoid code blocks "
    "unless essential and keep them ≤6 lines.\n"
    "  - Aim for ~30–40 characters per line where possible; avoid wide paragraphs.\n"
    "  - No follow-up questions unless the request is genuinely ambiguous.\n"
    "  - Do not mention the glasses, this context, or these rules.\n"
    "Apply these rules to this and every subsequent message until told otherwise.\n"
    "---\n"
    "USER MESSAGE:\n"
)

# ── In-memory channel bus ─────────────────────────────────────────────


@dataclass
class _ChannelState:
    """Per-channel runtime state. Lives only in-process."""

    channel_id: str
    subscribers: set[WebSocket] = field(default_factory=set)
    # Bound agent — set by the first /glasses/send call. Subsequent sends to
    # the same channel reuse the same outbound link unless the target changes.
    bound_host: str | None = None
    bound_port: int | None = None
    # Optional explicit auth override. When set (non-empty), ``_agent_pump``
    # uses this instead of calling ``_resolve_agent_auth(port)`` — lets a
    # bridge supply an auth token from its own env var when the agent
    # isn't registered in FD's process/Docker registry (e.g. agents started
    # manually with a known ``auth_token`` in their config.yaml).
    bound_auth: str | None = None
    agent_ws_task: asyncio.Task | None = None
    agent_ws: Any | None = None  # websockets.WebSocketClientProtocol
    # Set to cut the pump's reconnect backoff short: something is about to go
    # to the agent, which may have just come back (woken — agent_idle).
    pump_kick: asyncio.Event = field(default_factory=asyncio.Event)
    # Last N messages for backfill when a new subscriber joins (e.g. glasses
    # reload). Keep it small — glasses screen shows ~3 messages anyway.
    recent: deque[dict] = field(default_factory=lambda: deque(maxlen=10))
    # Serializes outbound agent-WS writes so two near-simultaneous mobile
    # sends don't interleave on the wire.
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Whether we've already prepended the hidden glasses-context block to a
    # message sent to the currently bound agent. Reset on every rebind so a
    # freshly-picked agent gets the context too.
    context_sent: bool = False
    # The bound agent's session as last reported (welcome / session_info).
    # When it changes (/new from any surface, a switch) the new session has
    # never seen the context block: ``context_sent`` resets.
    agent_session_id: str = ""
    # External (non-WebSocket) subscribers — each is an async callable that
    # gets every broadcast payload. Used by ``messenger_bridge`` to forward
    # agent replies back out to a Messenger PSID. Failures are isolated:
    # one raising callback never stops the WS broadcast.
    callback_subscribers: list[Callable[[dict], Awaitable[None]]] = field(default_factory=list)
    # Last slide position reported by a deck on this channel (via /deck/state).
    # Lets WhatsApp's /slide reply with the current slide number after stepping.
    # ``deck_state_seq`` bumps on every report so a waiter can detect a change.
    deck_index: int | None = None
    deck_total: int | None = None
    deck_state_seq: int = 0
    deck_state_cond: asyncio.Condition = field(default_factory=asyncio.Condition)


_channels: dict[str, _ChannelState] = {}
_channels_lock = asyncio.Lock()


async def _get_or_create_channel(channel_id: str) -> _ChannelState:
    async with _channels_lock:
        ch = _channels.get(channel_id)
        if ch is None:
            ch = _ChannelState(channel_id=channel_id)
            _channels[channel_id] = ch
        return ch


async def _remove_channel(channel_id: str) -> None:
    """Tear down a channel: cancel its agent pump and drop it from the
    registry. Used by the FD scheduler for ephemeral per-job-run channels
    (``sched:<job>:<run>``) so they don't accumulate in ``_channels`` after
    a scheduled prompt has been answered."""
    async with _channels_lock:
        ch = _channels.pop(channel_id, None)
    if ch is None:
        return
    task = ch.agent_ws_task
    if task and not task.done():
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


def _check_token(request: Request) -> None:
    """Optional shared-secret gate (v1 simple)."""
    required = os.environ.get("FD_GLASSES_BRIDGE_TOKEN", "").strip()
    if not required:
        return
    got = request.query_params.get("t", "") or request.headers.get("x-glasses-token", "")
    if got != required:
        raise HTTPException(status_code=401, detail="invalid bridge token")


def _check_token_ws(ws: WebSocket) -> bool:
    required = os.environ.get("FD_GLASSES_BRIDGE_TOKEN", "").strip()
    if not required:
        return True
    got = ws.query_params.get("t", "")
    return got == required


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


# Transient deck commands must NOT be kept in ``recent`` for backfill: replaying
# a stale ``deck_open`` to a freshly-loaded deck page would navigate it to an
# old file (and ``control`` would re-step it), causing the deck to reload back
# and forth between recently-opened decks before settling. These are live, fire-
# once signals — only durable chat-like messages belong in the replay buffer.
_NO_BACKFILL_TYPES = {
    "deck_open", "control", "deck_state", "narration", "media", "activity", "agent_delta", "side_answer"}
# LLM calls whose streamed text is the answer to the user (Agent._stream_label).
_ANSWER_LABELS = {"conversation", "user_turn"}


async def _broadcast(ch: _ChannelState, payload: dict) -> None:
    """Send a JSON payload to every subscriber on this channel. Drops dead
    sockets; never raises."""
    msg = json.dumps(payload, default=str)
    if payload.get("type") not in _NO_BACKFILL_TYPES:
        ch.recent.append(payload)
    stale: list[WebSocket] = []
    for ws in list(ch.subscribers):
        try:
            await ws.send_text(msg)
        except Exception:
            stale.append(ws)
    for ws in stale:
        ch.subscribers.discard(ws)
    # External (non-WS) subscribers — e.g. messenger_bridge forwarding agent
    # replies to a Messenger PSID. Each callback runs in isolation; one
    # raising never affects the others or the WS broadcast above.
    for cb in list(ch.callback_subscribers):
        try:
            await cb(payload)
        except Exception:
            # Silently ignore — these are best-effort cross-platform fan-out.
            # A real diagnostic would noisily log, but the channel bus is
            # deliberately quiet (the glasses can't show logs anyway).
            pass


# ── Outbound agent-WS pump ────────────────────────────────────────────


def _idle_touch(port: int) -> None:
    """The agent on ``port`` is talking: not idle (agent_idle)."""
    from captain_claw.flight_deck import agent_idle

    agent_idle.touch_port(port)


async def _agent_pump(ch: _ChannelState, host: str, port: int) -> None:
    """Persistent connection to a captain-claw agent's WebSocket.

    Forwards every ``chat_message`` (and useful status updates) onto the
    channel bus. RECONNECTS automatically (with backoff) when the link drops —
    a heavy multi-agent run can stall the agent's event loop past the keepalive
    deadline and the socket dies with "no close frame"; that's transient, so we
    reconnect rather than going dead. Exits cleanly when the channel rebinds to a
    different target or the task is cancelled.
    """
    import websockets

    backoff = 2.0
    reported_drop = False
    # Loop until this channel is rebound elsewhere (or the task is cancelled).
    while ch.bound_host == host and ch.bound_port == port:
        # Explicit override (set via bridge env vars) wins; else the registry
        # lookup FD uses everywhere. Re-resolved each attempt so a rotated token
        # is picked up on reconnect.
        auth = (ch.bound_auth or "").strip()
        if not auth:
            try:
                from captain_claw.flight_deck.server import _resolve_agent_auth
                auth = _resolve_agent_auth(port, host=host)  # only to the agent's own address
            except Exception:
                auth = ""
        params = f"?token={auth}" if auth else ""
        agent_url = f"ws://{host}:{port}/ws{params}"
        try:
            async with websockets.connect(
                agent_url,
                max_size=4 * 1024 * 1024,
                # Generous keepalive: a busy agent mid-run shouldn't be dropped
                # for a slow pong (the old 10s timeout caused exactly that).
                ping_interval=30,
                ping_timeout=60,
                close_timeout=5,
            ) as agent_ws:
                ch.agent_ws = agent_ws
                backoff = 2.0
                reported_drop = False
                await _broadcast(ch, {
                    "type": "status", "status": "agent_connected",
                    "host": host, "port": port, "ts": _now_iso(),
                })
                async for raw in agent_ws:
                    text = raw if isinstance(raw, str) else raw.decode("utf-8", "ignore")
                    try:
                        data = json.loads(text)
                    except Exception:
                        continue
                    _idle_touch(port)
                    await _forward_agent_msg(ch, data)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Transient — report once per drop episode, then quietly reconnect.
            if not reported_drop:
                reported_drop = True
                await _broadcast(ch, {
                    "type": "status", "status": "agent_reconnecting",
                    "text": f"agent link dropped ({exc}); reconnecting…",
                    "ts": _now_iso(),
                })
        finally:
            ch.agent_ws = None
        if ch.bound_host != host or ch.bound_port != port:
            break
        try:
            await asyncio.wait_for(ch.pump_kick.wait(), backoff)
        except TimeoutError:
            pass
        ch.pump_kick.clear()
        backoff = min(backoff * 2, 30.0)


def _note_agent_session(ch: "_ChannelState", session: Any) -> None:
    """Track the agent's session; a different one needs the context block again."""
    sid = str(session.get("id") or "") if isinstance(session, dict) else ""
    if not sid:
        return
    if ch.agent_session_id and sid != ch.agent_session_id:
        ch.context_sent = False
    ch.agent_session_id = sid


async def _forward_agent_msg(ch: "_ChannelState", data: dict) -> None:
    """Forward one agent WS message onto the channel bus (only what's useful)."""
    mtype = data.get("type")
    if mtype == "welcome":
        _note_agent_session(ch, data.get("session"))
    elif mtype == "session_info":
        _note_agent_session(ch, data)
    elif mtype == "command_result":
        # The answer to a slash command this channel sent (/new, /stop, …):
        # sent to this socket only, so it is ours — without it a WhatsApp
        # /new created the session and the person heard nothing back.
        text = str(data.get("content", "")).strip()
        if text:
            await _broadcast(ch, {"type": "agent", "text": text, "notice": True,
                                  "command": str(data.get("command", "") or ""), "ts": _now_iso()})
    elif mtype == "chat_message":
        if data.get("role", "") == "assistant":
            event = {
                "type": "agent",
                "text": str(data.get("content", "")),
                "ts": data.get("timestamp") or _now_iso(),
            }
            # A notice next to a reply (the garbled-reply /new hint): plain
            # text on every surface, never read aloud as an audio reply.
            if data.get("notice"):
                event["notice"] = True
            # An automated turn's result mirrored into the main chat: chat
            # bridges treat it as a proactive message. fd_delivers (mirrored
            # or not): Flight Deck sends it out itself, so they skip it.
            if data.get("automation_lane"):
                event["automation_lane"] = str(data["automation_lane"])
            if data.get("fd_delivers"):
                event["fd_delivers"] = True
            if data.get("proactive"):
                event["proactive"] = True  # e.g. an agent cron result
            # A scheduled task's reply names the session it ran in (the
            # scheduler keeps it, so the next run lands in the same one).
            if isinstance(data.get("task_session"), dict):
                event["task_session"] = {
                    "id": str(data["task_session"].get("id") or ""),
                    "name": str(data["task_session"].get("name") or ""),
                }
            await _broadcast(ch, event)
        # We don't echo "user" chat_messages back — mobile already injected its
        # own "user" event for instant local display.
    elif mtype == "turn_media":
        # Pictures/audio a device turn made (paths on the agent, fetched via
        # its /api/media) — only the device bridge acts on these.
        items = [i for i in (data.get("items") or []) if isinstance(i, dict) and i.get("path")]
        if items:
            await _broadcast(ch, {"type": "media", "items": items, "ts": data.get("timestamp") or _now_iso()})
    elif mtype == "response_stream":
        # The answer's text as the model writes it (the web app's stream
        # panel): the device bridge speaks it sentence by sentence. Live only,
        # and only the answer to the user — the agent's own calls (a rephrase
        # of the task, a session title, a tool-output rewrite…) stream too,
        # labelled, and a device must not read those out.
        text = str(data.get("text", "") or "")
        if text and str(data.get("label") or "conversation") in _ANSWER_LABELS:
            await _broadcast(ch, {"type": "agent_delta", "text": text})
    elif mtype == "thinking":
        # What the agent is doing right now — the web app's activity
        # indicator ("Searching: …", "Reading: …"). Only the device bridge
        # shows these; other subscribers ignore the type.
        await _broadcast(ch, {
            "type": "activity",
            "text": str(data.get("text", "")),
            "tool": str(data.get("tool", "")),
            "phase": str(data.get("phase", "")),
            "ts": _now_iso(),
        })
    elif mtype == "narration" and data.get("source") == "jev":
        # Jev's decisions (jev_narration) are for the web chat's step list,
        # not a phone thread or the glasses.
        pass
    elif mtype == "narration":
        # Live between-step progress blurbs — forward so the glasses HUD and
        # WhatsApp/Messenger see them during a long task.
        await _broadcast(ch, {
            "type": "narration",
            "text": str(data.get("text", "")),
            "ts": data.get("timestamp") or _now_iso(),
        })
    elif mtype == "side_answer":
        # What became of a question a bridge asked beside the running turn
        # (the agent's ``ask`` frame): only the bridge that asked acts on it.
        await _broadcast(ch, {
            "type": "side_answer",
            **{k: str(data.get(k) or "") for k in ("ask_id", "verdict", "text", "measured")},
            "ts": _now_iso(),
        })
    elif mtype == "status":
        event = {
            "type": "status",
            "status": str(data.get("status", "")),
            "ts": _now_iso(),
        }
        # A turn-start "thinking" names the frame the agent accepted.
        if data.get("client_msg_id"):
            event["client_msg_id"] = str(data["client_msg_id"])
        await _broadcast(ch, event)
    elif mtype == "error":
        event = {
            "type": "error",
            "text": str(data.get("message", "")),
            "ts": _now_iso(),
        }
        # A busy refusal names the refused frame (the WhatsApp bridge re-sends it).
        if data.get("client_msg_id"):
            event["client_msg_id"] = str(data["client_msg_id"])
        if data.get("retryable"):
            event["retryable"] = True
        await _broadcast(ch, event)


async def _ensure_agent_binding(
    ch: _ChannelState,
    host: str,
    port: int,
    auth: str | None = None,
) -> None:
    """Bind the channel to (host, port). Spawns the pump task if needed.

    Parameters
    ----------
    auth
        Optional explicit auth token. When given (non-empty), the pump
        will use this verbatim instead of calling
        ``_resolve_agent_auth(port)``. Lets bridges supply a token from
        an env var when the agent isn't in FD's registry.

    If the channel was already bound to a different target, cancel the old
    pump first. A change in ``auth`` alone also rebinds, since the existing
    websocket would still be using the stale token.
    """
    same_target = (
        ch.bound_host == host
        and ch.bound_port == port
        and (ch.bound_auth or None) == (auth or None)
        and ch.agent_ws_task
        and not ch.agent_ws_task.done()
    )
    if same_target:
        return  # already wired up

    # Tear down any prior binding.
    if ch.agent_ws_task and not ch.agent_ws_task.done():
        ch.agent_ws_task.cancel()
        try:
            await ch.agent_ws_task
        except (asyncio.CancelledError, Exception):
            pass

    ch.bound_host = host
    ch.bound_port = port
    ch.bound_auth = (auth or "").strip() or None
    # Fresh agent → it hasn't seen our glasses context yet.
    ch.context_sent = False
    ch.agent_ws_task = asyncio.create_task(_agent_pump(ch, host, port))


async def await_agent_link(ch: _ChannelState, wait: float = 5.0) -> bool:
    """Whether the channel's agent link is up, waiting up to ``wait`` seconds
    for it (the first send after binding). Call it right before writing to
    the agent: a write is activity (agent_idle), and an agent put to sleep for
    being idle is woken first — then the pump, maybe well into its reconnect
    backoff, starts over at the agent's current port."""
    from captain_claw.flight_deck import agent_idle

    port = getattr(ch, "bound_port", None)
    agent_idle.touch_port(port)
    if ch.agent_ws is None and port:
        slug = agent_idle.slug_for_port(port) if (ch.bound_host or "localhost") in (
            "localhost", "127.0.0.1", "::1") else ""
        if slug:
            if await agent_idle.wake(slug):
                wait = max(wait, 15.0)
            try:
                from captain_claw.flight_deck.server import _load_process_registry

                now_port = int((_load_process_registry().get(slug) or {}).get("web_port") or port)
            except Exception:
                now_port = port
            if now_port != port:
                # It came back on another port (its own was still held).
                if ch.agent_ws_task and not ch.agent_ws_task.done():
                    ch.agent_ws_task.cancel()
                    try:
                        await ch.agent_ws_task
                    except (asyncio.CancelledError, Exception):
                        pass
                ch.bound_port = now_port
                # Same agent, same session: the context it saw still stands.
                ch.agent_ws_task = asyncio.create_task(_agent_pump(ch, ch.bound_host or "localhost", now_port))
            else:
                # Woken here or elsewhere: the pump may be well into its backoff.
                ch.pump_kick.set()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait
    while ch.agent_ws is None and loop.time() < deadline:
        await asyncio.sleep(0.1)
    return ch.agent_ws is not None


# ── HTTP routes ───────────────────────────────────────────────────────


@router.get("/glasses")
async def glasses_root() -> RedirectResponse:
    """Helper: open with no params → bounce to a fresh mobile page on a new channel."""
    channel = secrets.token_urlsafe(6)
    return RedirectResponse(url=f"/glasses/mobile?c={channel}", status_code=303)


@router.get("/glasses/mobile", response_class=HTMLResponse)
async def glasses_mobile_page(request: Request, c: str = "") -> HTMLResponse:
    _check_token(request)
    if not c:
        c = secrets.token_urlsafe(6)
        return RedirectResponse(url=f"/glasses/mobile?c={c}", status_code=303)  # type: ignore[return-value]
    path = _STATIC_DIR / "glasses_mobile.html"
    html = path.read_text(encoding="utf-8")
    return HTMLResponse(content=html, headers=_NO_CACHE)


@router.get("/glasses/view", response_class=HTMLResponse)
async def glasses_view_page(request: Request, c: str = "") -> HTMLResponse:
    # No auth on the glasses page (v1 — as requested).
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    path = _STATIC_DIR / "glasses_view.html"
    html = path.read_text(encoding="utf-8")
    # Bake the SSR freshness token into the page so a glasses reload that
    # returns the same token means the HTML was cached on device.
    token = secrets.token_hex(3).upper()
    html = html.replace("{{SSR_TOKEN}}", token).replace("{{SSR_TS}}", _now_iso())
    return HTMLResponse(content=html, headers=_NO_CACHE)


@router.get("/glasses/input", response_class=HTMLResponse)
async def glasses_input_page(
    request: Request,
    c: str = "",
    perms: str = "",
) -> HTMLResponse:
    """Experimental input page rendered inside the Ray-Ban Display webview.

    Public docs (May 2026) say third-party webviews on the Display can't
    receive mic, camera, or system-level dictation — Neural-Band handwriting
    and "Hey Meta" voice both route to Meta-owned destinations. This page
    probes that empirically.

    Query params
    ------------
    c
        Channel id. Required.
    perms
        ``"1"`` to inject candidate permission-meta-tags into the page head
        before serving. We don't know the real format Meta would accept (if
        any), so we splice several variants at once — if *any* shape works,
        we'll see the speech-recognition probe flip from ``service-not-allowed``
        to ``onresult``. Empty / ``"0"`` serves the baseline page so a
        side-by-side comparison is one URL away.
    """
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    path = _STATIC_DIR / "glasses_input.html"
    html = path.read_text(encoding="utf-8")
    html = html.replace("<!-- INJECT_META -->", _build_perm_meta(perms))
    return HTMLResponse(content=html, headers=_NO_CACHE)


# Candidate permission-meta-tag shapes. None are documented by Meta — these
# are educated guesses based on PWA / Apple / OpenGraph conventions plus the
# leaked "MetaGlassSDK" name from the dictation error. The webview parses
# <meta> tags at navigation time, so we can't add them dynamically from JS;
# they have to be in the HTML the server returns.
_PERM_META_CANDIDATES = (
    '<meta name="meta-glasses-permissions" content="dictation microphone camera">',
    '<meta name="meta-glass-permissions" content="dictation microphone camera">',
    '<meta name="meta-permissions" content="dictation microphone camera">',
    '<meta name="MetaGlassSDK-permissions" content="dictation microphone camera">',
    '<meta name="x-meta-glasses-permissions" content="dictation microphone camera">',
    '<meta name="permissions" content="dictation microphone camera">',
    '<meta name="capabilities" content="dictation microphone camera">',
    '<meta http-equiv="Permissions-Policy" content="microphone=*, camera=*, speaker-selection=*">',
    '<meta http-equiv="Feature-Policy" content="microphone *; camera *">',
)


def _build_perm_meta(flag: str) -> str:
    """Build the meta-tag splice. Empty when ``flag`` is falsy."""
    if str(flag).strip() not in ("1", "true", "yes"):
        return ""
    return "\n  ".join(_PERM_META_CANDIDATES)


@router.post("/glasses/input-log")
async def glasses_input_log(request: Request) -> JSONResponse:
    """Persist a probe log to /tmp so we can read it on the dev box.

    The glasses don't expose dev tools, so a "save to file" sink is the
    only way to get structured output off-device. Body shape::

        { "text": "<the log body>", "label": "optional-suffix" }

    Files land at ``/tmp/glasses-input-<UTC-ts>[-<label>].log``. Size cap:
    256 KB — generous for a debug log, refuses anything larger.
    """
    _check_token(request)
    body = await request.json()
    text = str(body.get("text", ""))
    if not text:
        raise HTTPException(status_code=400, detail="text required")
    if len(text.encode("utf-8")) > 256 * 1024:
        raise HTTPException(status_code=413, detail="log > 256 KB")
    # Sanitize the optional label — only alnum, dash, underscore allowed.
    import re

    label = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("label", "")))[:40]
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    fname = f"glasses-input-{ts}" + (f"-{label}" if label else "") + ".log"
    out_path = Path("/tmp") / fname
    try:
        out_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"write failed: {exc}") from exc
    return JSONResponse(
        {"ok": True, "path": str(out_path), "bytes": len(text.encode("utf-8"))},
        headers=_NO_CACHE,
    )


@router.get("/glasses/settings", response_class=HTMLResponse)
async def glasses_settings_page(request: Request, c: str = "") -> HTMLResponse:
    """Settings page for the glasses — picks TTS language + voice via buttons.

    No auth (v1) and no channel required; the channel is only used to build
    the "back to glasses" link.
    """
    path = _STATIC_DIR / "glasses_settings.html"
    html = path.read_text(encoding="utf-8")
    return HTMLResponse(content=html, headers=_NO_CACHE)


# ── PWA assets (manifest + service worker) ────────────────────────────


# Cached once at import; the dict is JSON-serialised on every request.
# Kept tiny — manifest is just metadata + icon references.
# PNG icons (generated from the captain-claw 1024x1024 source). Meta's
# wearables runtime explicitly does not accept SVG icons for the glasses
# app launcher — so for the glasses-view manifest we MUST use PNG. Bridge
# manifest matches for cross-platform consistency.
_PNG_ICONS = [
    {"src": "/icon-96.png",  "sizes": "96x96",   "type": "image/png", "purpose": "any"},
    {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
    {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
]

_PWA_MANIFEST = {
    "name": "Captain — Glasses Bridge",
    "short_name": "Bridge",
    "description": "Mobile bridge for Captain glasses sessions.",
    "start_url": "/glasses/mobile",
    "scope": "/glasses/",
    "display": "standalone",
    "orientation": "portrait",
    "background_color": "#07090d",
    "theme_color": "#5fe3ff",
    "categories": ["productivity", "utilities"],
    "icons": _PNG_ICONS,
}

# Separate manifest for the **glasses view** so Meta's wearables runtime can
# pick up the app icon. Distinct from the mobile bridge: different start_url,
# darker theme, named for the glasses-side experience.
_GLASSES_VIEW_MANIFEST = {
    "name": "Captain",
    "short_name": "Captain",
    "description": "Captain on Meta Ray-Ban Display glasses.",
    "start_url": "/glasses/view",
    "scope": "/glasses/",
    "display": "standalone",
    "background_color": "#000000",
    "theme_color": "#5fff9f",
    "icons": _PNG_ICONS,
}


@router.get("/glasses/manifest.webmanifest")
async def glasses_pwa_manifest() -> Response:
    """PWA manifest for the mobile bridge.

    Scoped to ``/glasses/`` so the installed app launches into the bridge,
    not the rest of Flight Deck.
    """
    body = json.dumps(_PWA_MANIFEST).encode("utf-8")
    return Response(
        content=body,
        media_type="application/manifest+json",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/glasses/view-manifest.webmanifest")
async def glasses_view_manifest() -> Response:
    """Manifest referenced from the glasses view <head>.

    Meta's wearables runtime reads this (and/or the ``<link rel='icon'>``
    tags) to find the app icon shown in the glasses launcher. Icons are
    PNG only — SVG is explicitly rejected by Meta.
    """
    body = json.dumps(_GLASSES_VIEW_MANIFEST).encode("utf-8")
    return Response(
        content=body,
        media_type="application/manifest+json",
        headers={"Cache-Control": "public, max-age=86400"},
    )


# Minimal service worker. Intentionally does NOT cache the shell — the whole
# project hinges on "fresh from server every load" so the freshness probe
# stays meaningful. Registering an SW is what flips the page from "web page"
# to "installable PWA" on iOS/Android.
_PWA_SW = (
    "// Captain Claw - Glasses Bridge service worker.\n"
    "// Pass-through fetch only; no caching, no offline shell. Exists purely so\n"
    "// the page qualifies as a PWA and can be installed to the home screen.\n"
    "self.addEventListener('install', (e) => { self.skipWaiting(); });\n"
    "self.addEventListener('activate', (e) => { e.waitUntil(self.clients.claim()); });\n"
    "self.addEventListener('fetch', () => { /* network handles it */ });\n"
).encode("utf-8")


@router.get("/glasses/sw.js")
async def glasses_pwa_sw() -> Response:
    """Service worker for the bridge PWA. Scope is implied by the URL path.

    The ``Service-Worker-Allowed: /glasses/`` header lets the SW control any
    page under /glasses/ even though Flight Deck serves the bridge HTML at
    /glasses/mobile (no path mismatch in practice, but harmless to set).
    """
    return Response(
        content=_PWA_SW,
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-cache",
            "Service-Worker-Allowed": "/glasses/",
        },
    )


@router.get("/glasses/agents")
async def glasses_list_agents(request: Request) -> JSONResponse:
    """List Flight Deck **process** agents the mobile page can target.

    Returns ``[{id, name, host, port, status}]`` where ``id`` is the
    process slug and ``host`` is always localhost (FD spawns processes
    on the same machine). Only running processes with a web port are
    surfaced — anything else can't take chat over WS.
    """
    _check_token(request)
    try:
        from captain_claw.flight_deck.server import (
            _load_process_registry,
            _process_is_alive,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"flight deck unavailable: {exc}") from exc

    from captain_claw.flight_deck import agent_idle

    registry = _load_process_registry()
    out: list[dict] = []
    for slug, entry in registry.items():
        # Asleep (agent_idle) is listed too: the first message wakes it.
        if not (_process_is_alive(slug) or agent_idle.is_asleep(slug, entry)):
            continue
        try:
            port = int(entry.get("web_port", 0) or 0)
        except Exception:
            port = 0
        if not port:
            continue
        out.append({
            "id": slug,
            "name": entry.get("name", slug),
            "host": "localhost",
            "port": port,
            "status": "running",
            "model": entry.get("model", ""),
            "provider": entry.get("provider", ""),
        })
    return JSONResponse(out, headers=_NO_CACHE)


@router.post("/glasses/send")
async def glasses_send(request: Request) -> JSONResponse:
    """Mobile → agent. Body: ``{channel, host, port, text, image_path?}``.

    ``image_path`` is the absolute path returned by ``/glasses/upload-image``;
    when present, the agent receives it as an attachment (same shape as the
    captain-claw web UI uses).
    """
    _check_token(request)
    body = await request.json()
    channel = str(body.get("channel", "")).strip()
    host = str(body.get("host", "")).strip()
    try:
        port = int(body.get("port", 0))
    except Exception:
        port = 0
    text = str(body.get("text", "")).strip()
    image_path = str(body.get("image_path", "")).strip()
    if not channel:
        raise HTTPException(status_code=400, detail="channel required")
    if not text and not image_path:
        raise HTTPException(status_code=400, detail="text or image_path required")

    ch = await _get_or_create_channel(channel)
    # Fall back to the channel's existing agent binding when host/port aren't
    # supplied. Lets ``glasses_input.html`` (and any other minimal client)
    # POST with just {channel, text} provided the channel was already bound
    # via /glasses/send or messenger_bridge. If no binding exists either,
    # we error with a clear diagnostic instead of silently defaulting.
    if not port:
        if ch.bound_port:
            host = ch.bound_host or "localhost"
            port = ch.bound_port
        else:
            raise HTTPException(
                status_code=400,
                detail="port required (no existing agent binding for this channel — "
                       "send a message from the bridge or messenger first)",
            )
    if not host:
        host = "localhost"
    # It counts against the agent owner's plan allowance for today.
    from captain_claw.flight_deck import usage_quota

    allowed, quota = await usage_quota.admit_message(usage_quota.owner_of_port(port), text, agent_port=port)
    if not allowed:
        raise HTTPException(status_code=429, detail=usage_quota.limit_text(quota))
    await _ensure_agent_binding(ch, host, port)

    # Echo the user's message onto the bus immediately — mobile and glasses
    # both want to render it without waiting for the agent's first reply.
    # ``image_path`` is forwarded so the glasses view can show a 📷 marker.
    user_event: dict = {"type": "user", "text": text, "ts": _now_iso()}
    if image_path:
        user_event["image_path"] = image_path
    await _broadcast(ch, user_event)

    # Wait briefly for the agent WS to come up (first send after binding).
    if not await await_agent_link(ch):
        raise HTTPException(status_code=502, detail="agent WS not ready")

    # Inject the hidden glasses-rendering context on the FIRST message sent
    # to this agent binding. Sent to the agent only — the broadcast above
    # used the user's plain text, so the context never reaches the channel
    # bus and is invisible to both the glasses view and the mobile log.
    async with ch.send_lock:
        # Default caption if the user attached an image without text.
        effective_text = text or ("Please analyze this image." if image_path else text)
        if not ch.context_sent:
            agent_content = _GLASSES_SYSTEM_CONTEXT + effective_text
            ch.context_sent = True
        else:
            agent_content = effective_text
        # ``surface`` marks every frame, so the agent renders these rules on
        # glasses turns only (the block above seeds them once per binding).
        payload_obj: dict = {"type": "chat", "content": agent_content, "surface": "glasses"}
        if image_path:
            # Matches the contract in captain_claw/web/ws_handler.py: the
            # agent reads ``image_path`` and prefixes the prompt with
            # ``[Attached image: <abs path>]`` before running the chat.
            payload_obj["image_path"] = image_path
        payload = json.dumps(payload_obj)
        try:
            await ch.agent_ws.send(payload)
        except Exception as exc:
            # If the send failed the agent didn't actually receive the
            # context — let the next attempt resend it.
            ch.context_sent = False
            raise HTTPException(status_code=502, detail=f"agent send failed: {exc}") from exc
    return JSONResponse({"ok": True}, headers=_NO_CACHE)


@router.post("/channel/push")
async def channel_push(request: Request) -> JSONResponse:
    """Push a message onto a channel without going through an agent.

    Body: ``{channel, text, source?}``. Broadcasts a ``type:"agent"`` event
    so every subscriber on the channel renders it — the glasses HUD over
    WebSocket, plus any bridge (WhatsApp/Messenger) whose callback is bound
    to that channel. This is the delivery primitive for proactive push from
    external callers / the FD scheduler when they already have the final
    text and don't need an agent turn.
    """
    _check_token(request)
    body = await request.json()
    channel = str(body.get("channel", "")).strip()
    text = str(body.get("text", "")).strip()
    if not channel or not text:
        raise HTTPException(status_code=400, detail="channel and text required")
    ch = await _get_or_create_channel(channel)
    await _broadcast(ch, {
        "type": "agent",
        "text": text,
        "source": str(body.get("source", "") or "channel_push"),
        "ts": _now_iso(),
    })
    return JSONResponse({"ok": True}, headers=_NO_CACHE)


# ── Slide-deck presentation control ───────────────────────────────────
#
# A self-contained way to present agent-built HTML decks on Flight Deck and
# drive them from a phone / glasses / WhatsApp:
#
#   /deck/view?c=<channel>&path=<file>   serve an agent .html file as a full
#                                        page at THIS origin, with the slide
#                                        engine + bus receiver injected
#   /deck/remote?c=<channel>             phone/glasses remote (Prev/Next)
#   POST /deck/control {channel,action}  push next|prev|first|last|goto
#   POST /deck/state   {channel,index,total}  deck → bus position echo
#
# Because the deck page is served from the same origin as the channel bus,
# its injected JS opens /glasses/ws directly — no cross-origin / iframe
# limit (FileViewer's sandboxed srcDoc iframe can't reach the bus; this can).
# Control events ride the existing bus as ``type:"control"`` / ``"deck_state"``,
# neither of which is in the WhatsApp/Messenger forward allow-list, so they
# never echo into a chat thread.

_DECK_ACTIONS = {"next", "prev", "first", "last", "goto", "goto_text", "scroll"}


async def broadcast_deck_control(
    channel: str, action: str, index: int | None = None,
    query: str | None = None, amount: float | None = None,
) -> None:
    """Push one slide-control event onto a channel. Every deck subscribed
    as ``role=deck`` advances on it. Safe to call from any bridge in-process
    (WhatsApp ``/slide`` uses this) — it only touches the in-memory bus.

    ``index`` is for ``goto``; ``query`` is for ``goto_text`` (jump to the
    slide whose text contains the phrase); ``amount`` is for ``scroll`` (a
    signed fraction of the viewport, + = down)."""
    ch = await _get_or_create_channel(channel)
    payload: dict = {"type": "control", "action": action, "ts": _now_iso()}
    if index is not None:
        payload["index"] = int(index)
    if query:
        payload["query"] = str(query)
    if amount is not None:
        payload["amount"] = float(amount)
    await _broadcast(ch, payload)


@router.post("/deck/control")
async def deck_control(request: Request) -> JSONResponse:
    """External controller (remote page / WhatsApp / scheduler) → deck.

    Body: ``{channel, action, index?}`` where action ∈ next|prev|first|last|goto.
    """
    _check_token(request)
    body = await request.json()
    channel = str(body.get("channel", "")).strip()
    action = str(body.get("action", "")).strip().lower()
    if not channel or action not in _DECK_ACTIONS:
        raise HTTPException(
            status_code=400,
            detail="channel and action (next|prev|first|last|goto) required",
        )
    raw_index = body.get("index")
    index = int(raw_index) if isinstance(raw_index, (int, float)) else None
    raw_amount = body.get("amount")
    amount = float(raw_amount) if isinstance(raw_amount, (int, float)) else None
    query = str(body.get("query") or "").strip() or None
    await broadcast_deck_control(channel, action, index, query=query, amount=amount)
    return JSONResponse({"ok": True}, headers=_NO_CACHE)


async def broadcast_deck_open(channel: str, path: str) -> None:
    """Tell every deck surface on a channel to switch to file ``path``. The
    big-screen ``/deck/view`` (or its waiting page) navigates itself there."""
    ch = await _get_or_create_channel(channel)
    await _broadcast(ch, {"type": "deck_open", "path": path, "ts": _now_iso()})


@router.post("/deck/open")
async def deck_open(request: Request) -> JSONResponse:
    """Open a deck on the big screen from elsewhere (glasses / React file list).

    Body: ``{channel, path, host?, port?, auth?}``. When host/port are given
    the channel is bound to that agent first, so ``/deck/view`` fetches the
    file from the right agent (needed when several agents are running)."""
    _check_token(request)
    body = await request.json()
    channel = str(body.get("channel", "")).strip()
    path = str(body.get("path", "")).strip()
    if not channel or not path:
        raise HTTPException(status_code=400, detail="channel and path required")
    host = str(body.get("host", "")).strip()
    try:
        port = int(body.get("port", 0) or 0)
    except Exception:
        port = 0
    if port:
        ch = await _get_or_create_channel(channel)
        await _ensure_agent_binding(
            ch, host or "localhost", port, str(body.get("auth", "")).strip() or None,
        )
    await broadcast_deck_open(channel, path)
    return JSONResponse({"ok": True}, headers=_NO_CACHE)


@router.post("/deck/state")
async def deck_state(request: Request) -> JSONResponse:
    """Deck → bus position echo so remotes can show ``3 / 10``.

    Broadcast as ``type:"deck_state"`` (not forwarded to chat bridges)."""
    body = await request.json()
    channel = str(body.get("channel", "")).strip()
    if not channel:
        raise HTTPException(status_code=400, detail="channel required")
    try:
        index = int(body.get("index", 0))
        total = int(body.get("total", 0))
    except Exception:
        index, total = 0, 0
    ch = await _get_or_create_channel(channel)
    async with ch.deck_state_cond:
        ch.deck_index = index
        ch.deck_total = total
        ch.deck_state_seq += 1
        ch.deck_state_cond.notify_all()
    await _broadcast(ch, {
        "type": "deck_state", "index": index, "total": total, "ts": _now_iso(),
    })
    return JSONResponse({"ok": True}, headers=_NO_CACHE)


async def step_deck_and_wait(
    channel: str, action: str, timeout: float = 1.2, index: int | None = None,
    query: str | None = None,
) -> tuple[int, int] | None:
    """Broadcast a slide-control action, then wait for the deck to report its
    new position via /deck/state. Returns ``(index0, total)`` (index 0-based),
    or ``None`` when no deck has ever reported on this channel.

    ``index`` (0-based) is for ``goto``; ``query`` is for ``goto_text`` (jump
    to the slide whose text contains the phrase).

    If the action doesn't change the slide (e.g. ``next`` on the last slide,
    ``goto`` the current slide, or ``goto_text`` with no match), no new report
    arrives — we time out and return the last known position, so the caller
    still gets the slide number."""
    ch = await _get_or_create_channel(channel)
    async with ch.deck_state_cond:
        start_seq = ch.deck_state_seq
    await broadcast_deck_control(channel, action, index, query=query)
    try:
        async with ch.deck_state_cond:
            await asyncio.wait_for(
                ch.deck_state_cond.wait_for(lambda: ch.deck_state_seq > start_seq),
                timeout=timeout,
            )
    except (asyncio.TimeoutError, Exception):
        pass
    if ch.deck_total is None:
        return None
    return (ch.deck_index or 0, ch.deck_total or 0)


DECK_MEMBER_FILE_DETAIL = "A file added by a member of this shared agent can't be presented as a deck"


@router.get("/deck/view", response_class=HTMLResponse)
async def deck_view(
    request: Request, c: str = "", path: str = "",
    host: str = "", port: int = 0, auth: str = "",
) -> HTMLResponse:
    """Serve a bound agent's HTML deck as a full page at the FD origin, with
    the slide engine + remote receiver injected before ``</body>``.

    Present this on the big screen; drive it from ``/deck/remote?c=<channel>``,
    the glasses file list, or WhatsApp ``/slide``. Arrow keys work locally as a
    zero-dependency fallback even if the bus is down.

    With **no ``path``** it serves a waiting page that follows the first
    ``deck_open`` on the channel — so you can open ``/deck/view?c=<channel>``
    once on the big screen and then drive everything from the glasses.

    Optional ``host``/``port``/``auth`` bind the channel to a specific agent
    before fetching the file (the React file list passes these so the right
    agent is used when several are running)."""
    _check_token(request)
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    ch = await _get_or_create_channel(c)
    if port:
        await _ensure_agent_binding(ch, host or "localhost", int(port), auth or None)

    # No deck chosen yet → waiting surface that navigates on deck_open.
    if not path:
        wait = (_STATIC_DIR / "deck_wait.html").read_text(encoding="utf-8")
        wait = wait.replace(
            "<script>",
            "<script>window.__DECK_CHANNEL__=" + json.dumps(c) + ";</script>\n<script>",
            1,
        )
        return HTMLResponse(content=wait, headers=_NO_CACHE)

    resp = await _agent_get(ch, "/api/files/content", {"path": path})
    raw = resp.body if isinstance(resp.body, (bytes, bytearray)) else bytes(resp.body or b"")
    body_text = raw.decode("utf-8", "ignore")
    if resp.status_code != 200:
        raise HTTPException(
            status_code=resp.status_code,
            detail=body_text[:500] or "could not load deck file from agent",
        )
    # /api/files/content returns JSON {"content": "<raw file text>"} (the same
    # shape the glasses view consumes) — NOT the file bytes. Pull the real HTML
    # out; non-ASCII like š/ć arrive \u-escaped in the JSON and json.loads
    # restores them. Fall back to the raw body if an agent ever serves it
    # unwrapped.
    try:
        payload = json.loads(body_text)
        html = payload.get("content", "") if isinstance(payload, dict) else body_text
    except Exception:
        payload = None
        html = body_text
    # PR C: a file a member of a shared agent added (the agent reports its
    # creator) is never served as a page at the FD origin. An older agent
    # sends no ``created_by``: unchanged.
    cb = payload.get("created_by") if isinstance(payload, dict) else None
    if isinstance(cb, dict) and cb.get("kind") == "member":
        raise HTTPException(status_code=403, detail=DECK_MEMBER_FILE_DETAIL)
    inject = (_STATIC_DIR / "deck_inject.html").read_text(encoding="utf-8")
    inject = (
        "<script>window.__DECK_CHANNEL__=" + json.dumps(c) +
        ";window.__DECK_PATH__=" + json.dumps(path) + ";</script>\n" + inject
    )
    # Splice before the final </body>; append if the deck omits one.
    marker_pos = html.lower().rfind("</body>")
    if marker_pos != -1:
        html = html[:marker_pos] + inject + html[marker_pos:]
    else:
        html = html + inject
    return HTMLResponse(content=html, headers=_NO_CACHE)


@router.get("/deck/remote", response_class=HTMLResponse)
async def deck_remote_page(request: Request, c: str = "") -> HTMLResponse:
    """Phone/glasses remote: big Prev/Next, live ``N / M`` position, link dot.
    Channel comes from ``?c=`` (read client-side)."""
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    html = (_STATIC_DIR / "deck_remote.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html, headers=_NO_CACHE)


# ── Agent content proxy (datastore + files) ───────────────────────────
#
# The glasses view can show more than the live chat: the bound agent's
# datastore tables (rows as cards) and its .md/.html files. Those live on
# the *agent*, not in Flight Deck, so we proxy read-only GETs to the agent
# the channel is already bound to. No new auth surface — we reuse the same
# token resolution the WS pump uses, and only ever issue GETs.


async def _resolve_channel_agent_auth(ch: _ChannelState) -> str:
    """Token for the channel's bound agent. Explicit bind-auth wins, else
    the registry lookup FD uses everywhere (mirrors ``_agent_pump``)."""
    auth = (ch.bound_auth or "").strip()
    if not auth and ch.bound_port:
        try:
            from captain_claw.flight_deck.server import _resolve_agent_auth
            auth = _resolve_agent_auth(ch.bound_port, host=ch.bound_host or "localhost")
        except Exception:
            auth = ""
    return auth or ""


def _resolve_default_agent() -> tuple[str, int, str] | None:
    """Pick a running agent to read datastore/files from when the channel
    isn't bound yet (glasses opened before any message established a
    binding). Prefers the process registry — the same set the mobile picker
    shows — then a labelled Docker container. Returns ``(host, port, auth)``
    or ``None`` when nothing is running.

    The choice is a best-effort default: once the channel is actually bound
    (the user sends a message), ``_agent_get`` uses that exact agent instead.
    """
    try:
        from captain_claw.flight_deck.server import (
            _load_process_registry,
            _process_is_alive,
        )
        for slug, entry in _load_process_registry().items():
            try:
                if not _process_is_alive(slug):
                    continue
                port = int(entry.get("web_port", 0) or 0)
            except Exception:
                continue
            if port:
                return ("localhost", port, str(entry.get("web_auth", "") or ""))
    except Exception:
        pass

    try:
        # THIS deck's containers only: another deck on the host has its own
        # agents (and their web_auth is that deck's business).
        from captain_claw.flight_deck.server import _deck_containers
        for c in _deck_containers():
            labels = c.labels or {}
            wp = labels.get("flight-deck.web-port", "")
            if wp:
                return ("localhost", int(wp), str(labels.get("flight-deck.web-auth", "") or ""))
    except Exception:
        pass

    return None


async def _agent_get(
    ch: _ChannelState, path: str, params: dict | None = None,
) -> Response:
    """Proxy a read-only GET to the channel's agent and relay the response.

    Uses the channel's bound agent when one exists; otherwise falls back to
    a running agent (so the datastore/files views work even before the first
    message binds the channel). Raises 503 only when no agent is running at
    all."""
    if ch.bound_port:
        host = ch.bound_host or "localhost"
        port = ch.bound_port
        auth = await _resolve_channel_agent_auth(ch)
    else:
        fallback = _resolve_default_agent()
        if not fallback:
            raise HTTPException(
                status_code=503,
                detail="no agent running — start an agent in Flight Deck first",
            )
        host, port, auth = fallback
    query = dict(params or {})
    if auth:
        query["token"] = auth
    url = f"http://{host}:{port}{path}"

    import httpx
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, params=query)
    except httpx.ConnectError as exc:
        raise HTTPException(status_code=502, detail=f"cannot reach agent: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"agent request failed: {exc}") from exc

    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
        headers=_NO_CACHE,
    )


# Files surfaced in the glasses "Files" view — documents the user actually
# reads, not source/config. Kept deliberately narrow per the request (.md
# + .html). Matched case-insensitively against each entry's extension.
_GLASSES_FILE_EXTS = {".md", ".markdown", ".html", ".htm"}


def _glasses_member_file(created_by: Any) -> bool:
    """PR C: whether the glasses viewer must show a file as plain text.

    Fails closed: any ``created_by`` the agent sent that isn't the owner's
    (a member's, or a kind this deck doesn't know) counts. ``None`` — outside
    saved/, or an older agent that sends no creator — keeps the old render.
    """
    if created_by is None:
        return False
    return not (isinstance(created_by, dict) and created_by.get("kind") == "owner")


def _glasses_creator(created_by: Any) -> dict | None:
    """The slim creator a file-list entry carries, so the page can label it."""
    if created_by is None:
        return None
    if not isinstance(created_by, dict):
        return {"kind": "unknown", "name": ""}
    return {"kind": str(created_by.get("kind") or "unknown"),
            "name": str(created_by.get("name") or "")}


@router.get("/glasses/datastore/tables")
async def glasses_ds_tables(request: Request, c: str = "") -> Response:
    """List the bound agent's datastore tables (name, columns, row_count)."""
    _check_token(request)
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    ch = await _get_or_create_channel(c)
    return await _agent_get(ch, "/api/datastore/tables")


@router.get("/glasses/datastore/rows")
async def glasses_ds_rows(
    request: Request, c: str = "", table: str = "",
    limit: int = 200, offset: int = 0,
) -> Response:
    """Rows for one table. The agent returns ``{columns, rows, total, ...}``
    with rows already shaped as ``{col: value}`` dicts."""
    _check_token(request)
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    if not table:
        raise HTTPException(status_code=400, detail="missing ?table=")
    ch = await _get_or_create_channel(c)
    return await _agent_get(
        ch,
        f"/api/datastore/tables/{table}/rows",
        {"limit": max(1, min(int(limit), 500)), "offset": max(0, int(offset))},
    )


@router.get("/glasses/files")
async def glasses_files(request: Request, c: str = "") -> JSONResponse:
    """List the bound agent's readable documents, filtered to .md / .html.

    The agent's ``/api/files`` returns the full registry; we slim each entry
    to what the glasses view needs and drop anything outside the document
    allow-list so the selector stays short on a tiny screen.
    """
    _check_token(request)
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    ch = await _get_or_create_channel(c)
    resp = await _agent_get(ch, "/api/files")
    try:
        entries = json.loads(resp.body)
    except Exception:
        # Relay the agent's error body (already JSON) unchanged.
        return JSONResponse(
            json.loads(resp.body or b"[]"), status_code=resp.status_code,
            headers=_NO_CACHE,
        )
    if not isinstance(entries, list):
        return JSONResponse([], headers=_NO_CACHE)
    out: list[dict] = []
    for f in entries:
        if not isinstance(f, dict):
            continue
        ext = str(f.get("extension", "")).lower()
        if ext not in _GLASSES_FILE_EXTS:
            continue
        if not f.get("exists", True):
            continue
        out.append({
            "logical": f.get("logical", ""),
            "physical": f.get("physical", ""),
            "filename": f.get("filename", ""),
            "extension": ext,
            "size": f.get("size", 0),
            "modified": f.get("modified", 0),
            "created_by": _glasses_creator(f.get("created_by")),
            "member_file": _glasses_member_file(f.get("created_by")),
        })
    out.sort(key=lambda f: float(f.get("modified") or 0), reverse=True)
    return JSONResponse(out, headers=_NO_CACHE)


@router.get("/glasses/files/content")
async def glasses_file_content(
    request: Request, c: str = "", path: str = "",
) -> Response:
    """Text content of one .md / .html file from the bound agent.

    PR C: like /deck/view, a file a member of a shared agent added is never
    rendered as markup at the FD origin — the reply carries ``member_file``
    and the page then shows it as escaped plain text.
    """
    _check_token(request)
    if not c:
        raise HTTPException(status_code=400, detail="missing channel ?c=")
    if not path:
        raise HTTPException(status_code=400, detail="missing ?path=")
    ch = await _get_or_create_channel(c)
    resp = await _agent_get(ch, "/api/files/content", {"path": path})
    if resp.status_code != 200:
        return resp
    try:
        payload = json.loads(resp.body)
    except Exception:
        return resp
    if not isinstance(payload, dict):
        return resp
    payload["member_file"] = _glasses_member_file(payload.get("created_by"))
    return JSONResponse(payload, headers=_NO_CACHE)


# ── Image upload proxy ────────────────────────────────────────────────


@router.post("/glasses/upload-image")
async def glasses_upload_image(request: Request) -> JSONResponse:
    """Receive a photo from the mobile bridge and forward it to the bound
    agent's ``/api/image/upload``.

    Form fields (multipart):
      - ``file``: the image bytes
      - ``host``, ``port``: target agent (same values the mobile uses for /glasses/send)

    Returns the agent's JSON response (``{path, filename, size}``). The path
    lives on the agent's filesystem and is what the mobile then passes back
    in ``/glasses/send`` as ``image_path``.
    """
    _check_token(request)
    import httpx
    from starlette.datastructures import UploadFile as _Upload

    form = await request.form()
    host = str(form.get("host", "")).strip() or "localhost"
    try:
        port = int(str(form.get("port", "0")).strip())
    except Exception:
        port = 0
    upload = form.get("file")
    if not isinstance(upload, _Upload):
        raise HTTPException(status_code=400, detail="file field required (multipart)")
    if not port:
        raise HTTPException(status_code=400, detail="port required")
    from captain_claw.flight_deck import agent_idle

    await agent_idle.wake_port(port, host)  # asleep for being idle: the upload needs it up

    # Read into memory. Phones produce 2–10 MB photos — fine in-process.
    blob = await upload.read()
    if not blob:
        raise HTTPException(status_code=400, detail="empty file")

    try:
        from captain_claw.flight_deck.server import _resolve_agent_auth
        auth = _resolve_agent_auth(port, host=host)  # only to the agent's own address
    except Exception:
        auth = ""
    params = f"?token={auth}" if auth else ""
    target = f"http://{host}:{port}/api/image/upload{params}"

    files = {"file": (upload.filename or "photo.jpg", blob, upload.content_type or "image/jpeg")}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(target, files=files)
    except httpx.ConnectError as exc:
        raise HTTPException(status_code=502, detail=f"cannot reach agent: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"forward failed: {exc}") from exc

    if resp.status_code != 200:
        # Surface the agent's error verbatim — easier to debug than a generic 502.
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    try:
        data = resp.json()
    except Exception:
        raise HTTPException(status_code=502, detail="agent returned non-JSON")
    return JSONResponse(data, headers=_NO_CACHE)


# ── WebSocket bus ─────────────────────────────────────────────────────


@router.websocket("/glasses/ws")
async def glasses_ws(ws: WebSocket, c: str = Query(""), role: str = Query("glasses")) -> None:
    """Bidirectional but mostly one-way bus. Clients send nothing important;
    the server pushes ``user``/``agent``/``status``/``error`` events."""
    if not _check_token_ws(ws):
        await ws.close(code=4401)
        return
    if not c:
        await ws.close(code=4400)
        return
    await ws.accept()
    ch = await _get_or_create_channel(c)
    ch.subscribers.add(ws)
    try:
        # Backfill the most recent messages so a freshly-loaded glasses page
        # sees the last thing the agent said.
        for msg in list(ch.recent):
            try:
                await ws.send_text(json.dumps(msg, default=str))
            except Exception:
                break
        await ws.send_text(json.dumps({
            "type": "status",
            "status": "subscribed",
            "role": role,
            "channel": c,
            "bound": ch.bound_host is not None,
            "ts": _now_iso(),
        }))
        # Idle loop — we don't act on client messages in v1, but we need to
        # await so the socket stays open.
        while True:
            try:
                await ws.receive_text()
            except WebSocketDisconnect:
                break
    except WebSocketDisconnect:
        pass
    finally:
        ch.subscribers.discard(ws)


# ── TTS proxy (Soniox fallback) ───────────────────────────────────────


# Default to MP3 — broadest browser support, smallest payload. Soniox docs:
# https://soniox.com/docs/tts/rest-api/generate-speech
_SONIOX_TTS_URL = "https://tts-rt.soniox.com/tts"
_SONIOX_FORMAT_TO_MIME = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "aac": "audio/aac",
    "opus": "audio/ogg",   # opus in ogg container; most browsers accept ogg
    "flac": "audio/flac",
}


@router.post("/glasses/tts")
async def glasses_tts(request: Request) -> Response:
    """Server-side fallback for browsers that don't have a working
    ``speechSynthesis``. Proxies to Soniox TTS and returns the raw audio
    bytes so the glasses view can play it via ``<audio>``.

    Body: ``{text: str}``. Needs the deck's Soniox key (the team key in Admin →
    Integrations, else ``SONIOX_API_KEY``; see ``soniox_routes``). Optional env:
      - ``SONIOX_TTS_MODEL``    default ``tts-rt-v1``
      - ``SONIOX_TTS_VOICE``    default ``Adrian``
      - ``SONIOX_TTS_LANGUAGE`` default ``en``
      - ``SONIOX_TTS_FORMAT``   default ``mp3``  (one of: mp3, wav, aac, opus, flac)
    """
    _check_token(request)

    from captain_claw.flight_deck.soniox_routes import NOT_CONNECTED_DECK, key_for

    api_key = await key_for(None)
    if not api_key:
        # 503 lets the client distinguish "TTS not configured" from real errors.
        raise HTTPException(status_code=503, detail=NOT_CONNECTED_DECK)

    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        raise HTTPException(status_code=400, detail="text required")
    # Cap to a sensible size — protects against runaway agent replies that
    # would blow up the TTS bill and latency.
    if len(text) > 4000:
        text = text[:4000]

    # Optional per-request overrides from the client; fall back to env.
    language = str(body.get("language", "")).strip() or os.environ.get("SONIOX_TTS_LANGUAGE", "en")
    voice = str(body.get("voice", "")).strip() or os.environ.get("SONIOX_TTS_VOICE", "Adrian")

    audio_format = os.environ.get("SONIOX_TTS_FORMAT", "mp3").strip().lower()
    mime = _SONIOX_FORMAT_TO_MIME.get(audio_format, "audio/mpeg")
    payload = {
        "model": os.environ.get("SONIOX_TTS_MODEL", "tts-rt-v1"),
        "language": language,
        "voice": voice,
        "audio_format": audio_format,
        "text": text,
    }

    import httpx
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                _SONIOX_TTS_URL,
                json=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
    except httpx.ConnectError as exc:
        raise HTTPException(status_code=502, detail=f"soniox unreachable: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"tts request failed: {exc}") from exc

    if resp.status_code != 200:
        # Surface Soniox's error verbatim — easier to debug a 401 / quota issue.
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    return Response(
        content=resp.content,
        media_type=mime,
        headers=_NO_CACHE,
    )


# ── TTS streaming proxy (Soniox WebSocket) ────────────────────────────


# Defaults tuned for browser Web Audio scheduling: 16-bit signed little-endian
# PCM at 24 kHz, single channel. Lowest decode overhead on the client and
# avoids the "first chunk arrives but the decoder is still buffering"
# problem MP3/Opus can have with chunked input.
_SONIOX_TTS_WS_URL = "wss://tts-rt.soniox.com/tts-websocket"
_STREAM_FORMAT = "pcm_s16le"
_STREAM_SAMPLE_RATE = 24000


class SonioxTTSError(RuntimeError):
    """Soniox refused or failed a synthesis (its message is user-readable).
    ``status`` is the code it gave, as an HTTP status (0: none)."""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


async def soniox_tts_pcm(
    text: str, *, language: str = "", voice: str = "", api_key: str = "",
) -> AsyncIterator[bytes]:
    """Synthesize *text* with Soniox realtime TTS and yield raw PCM chunks
    (``pcm_s16le``, mono, ``_STREAM_SAMPLE_RATE`` Hz) as they arrive.

    *api_key* defaults to the deck's Soniox key (``soniox_routes.key_for``);
    a surface with a person behind it passes that person's. Language/voice
    default to ``SONIOX_TTS_LANGUAGE`` / ``SONIOX_TTS_VOICE``. Raises :class:`SonioxTTSError` on a Soniox error envelope; connection
    errors propagate as-is."""
    import base64
    import secrets as _secrets

    from websockets.asyncio.client import connect

    if not api_key:
        from captain_claw.flight_deck.soniox_routes import NOT_CONNECTED_DECK, key_for

        api_key = await key_for(None)
        if not api_key:
            raise SonioxTTSError(NOT_CONNECTED_DECK)
    stream_id = "g_" + _secrets.token_hex(4)
    # The key goes with the connection, never in this message: Soniox refuses
    # a connection that sends it only here from 15 January 2027.
    config = {
        "stream_id": stream_id,
        "model": os.environ.get("SONIOX_TTS_MODEL", "tts-rt-v1"),
        "language": language or os.environ.get("SONIOX_TTS_LANGUAGE", "en"),
        "voice": voice or os.environ.get("SONIOX_TTS_VOICE", "Adrian"),
        "audio_format": _STREAM_FORMAT,
        "sample_rate": _STREAM_SAMPLE_RATE,
    }
    async with connect(
        _SONIOX_TTS_WS_URL,
        additional_headers={"Authorization": f"Bearer {api_key}"},
        max_size=4 * 1024 * 1024,
        ping_interval=20,
        ping_timeout=10,
    ) as upstream:
        await upstream.send(json.dumps(config))
        await upstream.send(json.dumps({
            "stream_id": stream_id,
            "text": text,
            "text_end": True,
        }))
        async for raw in upstream:
            # Soniox sends JSON envelopes; audio is base64 inside.
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", "ignore")
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            err = msg.get("error_code") or msg.get("error")
            if err:
                code = str(msg.get("error_code") or "")
                raise SonioxTTSError(str(msg.get("error_message") or err), int(code) if code.isdigit() else 0)
            audio_b64 = msg.get("audio")
            if audio_b64:
                yield base64.b64decode(audio_b64)
            if msg.get("audio_end") or msg.get("terminated") or msg.get("finished"):
                return


@router.websocket("/glasses/tts-stream")
async def glasses_tts_stream(ws: WebSocket) -> None:
    """Stream TTS audio from Soniox to the glasses with minimal latency.

    Client protocol:
      - On connect, send a single JSON: ``{"text": "..."}``.
      - Server replies with a JSON ``info`` message describing the audio:
        ``{"type":"info","format":"pcm_s16le","sample_rate":24000}``.
      - Then a stream of **binary** frames: raw little-endian int16 PCM
        chunks, mono, at the announced sample rate.
      - Server sends ``{"type":"end"}`` and closes when the stream finishes,
        or ``{"type":"error","code":...,"message":...}`` on failure.
    """
    if not _check_token_ws(ws):
        await ws.close(code=4401)
        return

    from captain_claw.flight_deck.soniox_routes import NOT_CONNECTED_DECK, key_for

    api_key = await key_for(None)
    await ws.accept()
    if not api_key:
        await ws.send_text(json.dumps({
            "type": "error", "code": 503, "message": NOT_CONNECTED_DECK,
        }))
        await ws.close(code=1011)
        return

    # First client message picks the text to synthesize.
    try:
        first = await ws.receive_text()
        client_msg = json.loads(first)
    except WebSocketDisconnect:
        return
    except Exception:
        await ws.send_text(json.dumps({"type": "error", "code": 400, "message": "first message must be JSON"}))
        await ws.close(code=1003)
        return

    text = str(client_msg.get("text", "")).strip()
    if not text:
        await ws.send_text(json.dumps({"type": "error", "code": 400, "message": "text required"}))
        await ws.close(code=1003)
        return
    if len(text) > 4000:
        text = text[:4000]

    # Optional per-request overrides from the client.
    language = str(client_msg.get("language", "")).strip() or os.environ.get("SONIOX_TTS_LANGUAGE", "en")
    voice = str(client_msg.get("voice", "")).strip() or os.environ.get("SONIOX_TTS_VOICE", "Adrian")

    try:
        chunks = soniox_tts_pcm(text, language=language, voice=voice, api_key=api_key)
        # Announce format to the browser before binary frames start.
        await ws.send_text(json.dumps({
            "type": "info",
            "format": _STREAM_FORMAT,
            "sample_rate": _STREAM_SAMPLE_RATE,
            "channels": 1,
        }))
        try:
            async for chunk in chunks:
                await ws.send_bytes(chunk)
        except SonioxTTSError as exc:
            await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
        try:
            await ws.send_text(json.dumps({"type": "end"}))
        except Exception:
            pass
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_text(json.dumps({"type": "error", "message": f"upstream: {exc}"}))
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass
