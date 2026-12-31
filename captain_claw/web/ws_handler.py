"""WebSocket protocol handler for the web UI."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from aiohttp import web

from captain_claw import drive, feel, mail_authority
from captain_claw.agent import Agent
from captain_claw.llm import reasoning
from captain_claw.logging import get_logger

if TYPE_CHECKING:
    from captain_claw.web_server import WebServer

log = get_logger(__name__)


async def ws_handler(server: WebServer, request: web.Request) -> web.WebSocketResponse:
    """Handle WebSocket connections.

    ``heartbeat=20`` makes aiohttp send a ping every 20s when idle so
    intermediaries (FD proxy, reverse proxies) don't drop the connection.
    """
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, heartbeat=20)
    await ws.prepare(request)

    from captain_claw.config import get_config
    cfg = get_config()
    public_mode = bool(cfg.web.public_run)

    # ── Shared-agent member (Flight Deck speaker handshake) ───────
    # A verified X-FD-Speaker socket is a different principal: its own
    # instance, its own session, never in `clients` / `_lane_sockets`.
    # Without the header nothing below changes.
    _speaker_header = request.headers.get("X-FD-Speaker")
    if _speaker_header:
        from captain_claw.web.speaker_ws import speaker_ws_session
        return await speaker_ws_session(server, ws, request, _speaker_header, public_mode)

    # ── Public-mode authentication & session binding ──────────────
    public_session_id: str | None = None
    if public_mode:
        from captain_claw.web.public_auth import _is_admin
        if _is_admin(request, cfg.web):
            ws._is_admin = True  # type: ignore[attr-defined]
        else:
            from captain_claw.web.public_session import read_public_cookie
            identity = read_public_cookie(request, cfg.web.auth_token)
            if identity is None:
                await ws.close(code=4001, message=b"No valid public session")
                return ws
            public_session_id = identity[0]
            ws._is_admin = False  # type: ignore[attr-defined]
            ws._public_session_id = public_session_id  # type: ignore[attr-defined]
    else:
        ws._is_admin = True  # type: ignore[attr-defined]

    # ── Lane binding ──────────────────────────────────────────────
    # `?lane=B` puts this socket on a parallel context with its own agent,
    # session and busy flag. Absent or unrecognised → lane A, which IS the
    # shared main agent, so every existing client is unaffected.
    lane = server.normalize_lane(request.query.get("lane", ""))
    # A public visitor has one session of their own; they never watch a lane
    # (the automation lane carries the owner's scheduled and autonomous work).
    if getattr(ws, "_public_session_id", None):
        lane = server.LANE_MAIN
    ws._lane = lane  # type: ignore[attr-defined]
    server._lane_sockets.setdefault(lane, set()).add(ws)

    server.clients.add(ws)

    # Send welcome payload
    from captain_claw.web_server import COMMANDS

    models = server.agent.get_allowed_models() if server.agent else []

    # Available user profiles for the persona selector.
    from captain_claw.personality import list_user_personalities
    user_personalities = list_user_personalities()
    approved = getattr(server, "_approved_telegram_users", {})
    for up in user_personalities:
        uid = str(up.get("user_id", "")).strip()
        up["id"] = uid
        up["is_telegram"] = uid in approved
    personalities = user_personalities

    # Fetch available playbooks for the playbook override selector.
    from captain_claw.session import get_session_manager as _get_sm
    _sm = _get_sm()
    _pb_entries = await _sm.list_playbooks(limit=100)
    _playbook_list = [
        {"id": p.id, "name": p.name, "task_type": p.task_type,
         "trigger_description": p.trigger_description or ""}
        for p in _pb_entries
    ]

    # Whether a turn is on for this socket's agent right now: a client that
    # (re)connects mid-turn — a phone back from the lock screen — keeps the
    # lane busy instead of reading the replay's end as the turn's.
    _turn_on = False
    # For public users, build session info from their specific session.
    if public_session_id:
        pub_session = await _sm.load_session(public_session_id)
        session_info = {
            "id": public_session_id,
            "name": pub_session.name if pub_session else "Public",
        }
        _sess_meta = (pub_session.metadata if pub_session else {}) or {}
    else:
        # A lane socket must see ITS lane's session in the welcome payload and
        # in the replay below — otherwise lane B opens showing lane A's name,
        # model and entire history.
        _welcome_agent = await server.resolve_agent(ws)
        session_info = server._session_info(_welcome_agent)
        if _welcome_agent is not None:
            _turn_on = turn_in_flight(server, ws, _welcome_agent)
            # The admin's model list for the picker, fetched again when old
            # (the next session_info carries it).
            try:
                from captain_claw.llm import model_switch as _model_switch

                _home = _welcome_agent._switch_home()
                if _home[0]:
                    _model_switch.maybe_refresh(_home[0], _home[2])
            except Exception:
                pass
        _sess_meta = {}
        if _welcome_agent and _welcome_agent.session:
            _sess_meta = _welcome_agent.session.metadata or {}

    await server._send(ws, {
        "type": "welcome",
        "session": session_info,
        "models": models,
        "commands": COMMANDS if not public_session_id else [],
        "personalities": personalities,
        "playbooks": _playbook_list,
        "is_public": bool(public_session_id),
        "busy": _turn_on,
        "public_code": _sess_meta.get("public_code", ""),
        "session_settings": {
            "session_name": _sess_meta.get("session_display_name", ""),
            "session_description": _sess_meta.get("session_description", ""),
            "session_instructions": _sess_meta.get("session_instructions", ""),
            "locked": bool(_sess_meta.get("session_settings_locked", False)),
        },
    })

    # Replay existing session messages for the connecting client.
    replay_session = None
    if public_session_id:
        replay_session = await _sm.load_session(public_session_id)
    elif _welcome_agent and _welcome_agent.session:
        replay_session = _welcome_agent.session

    # `?replay=0`: Flight Deck's own connections (a result, a hand-over, a
    # lane note to deliver) don't read the history — on a long session it is
    # one frame of many MB, and a client that drops it drops the message it
    # came to deliver too. They still get replay_done, which they wait for.
    want_replay = request.query.get("replay", "").strip().lower() not in ("0", "false", "no", "off")
    if replay_session:
        batch = _build_replay_batch(replay_session) if want_replay else None
        if batch:
            await server._send(ws, {"type": "replay_batch", "messages": batch})
        await server._send(ws, {"type": "replay_done"})

    # Team up: the lane's teams (live and recent), so the chat rebuilds its
    # cards and panel after a reload or a reconnect.
    from captain_claw.speaker import speaker_key_of as _speaker_key_of

    if not public_session_id and _speaker_key_of(ws) is None:
        try:
            await _send_team_sync(server, ws)
        except Exception as exc:  # noqa: BLE001 — cards recover on the next sync
            log.debug("Team sync on connect failed", error=str(exc))

    # ConnectionResetError comes from aiohttp's internal PONG-on-PING write
    # when the peer transport is already closing (FD page refresh, network
    # blip). It surfaces through `async for raw_msg in ws` and would
    # otherwise dump a 500-style traceback for what is just a clean
    # disconnect — treat it as end-of-iteration.
    from aiohttp.client_exceptions import ClientConnectionResetError
    try:
        async for raw_msg in ws:
            if raw_msg.type in (
                web.WSMsgType.TEXT,
            ):
                try:
                    data = json.loads(raw_msg.data)
                except json.JSONDecodeError:
                    await server._send(ws, {"type": "error", "message": "Invalid JSON"})
                    continue
                await handle_ws_message(server, ws, data)
            elif raw_msg.type == web.WSMsgType.ERROR:
                log.error("WebSocket error", error=str(ws.exception()))
    except (ClientConnectionResetError, ConnectionResetError, ConnectionError):
        # Peer hung up; nothing to do but exit the receive loop quietly.
        pass
    finally:
        server.clients.discard(ws)
        server._lane_sockets.get(getattr(ws, "_lane", ""), set()).discard(ws)

    return ws


async def _send_team_sync(server: Any, ws: Any) -> None:
    """Every team on this socket's lane, as snapshot frames."""
    from captain_claw import team_up

    lane = server.normalize_lane(getattr(ws, "_lane", ""))
    frames = team_up.sync_frames(lane)
    await server._send(ws, {"type": "team", "event": "sync", "lane": lane,
                            "teams": [f["team"] for f in frames]})


async def _send_team_transcript(server: Any, ws: Any, data: dict) -> None:
    """One helper's transcript for the Team panel (its own messages only)."""
    from captain_claw import team_up

    lane = server.normalize_lane(getattr(ws, "_lane", ""))
    team_id = str(data.get("team_id") or "")
    out = await team_up.transcript(lane, team_id, str(data.get("helper") or ""))
    await server._send(ws, {"type": "team", "event": "transcript", "team_id": team_id,
                            "helper_id": out.get("helper_id") or str(data.get("helper") or ""),
                            "messages": out.get("messages") or [], "total": out.get("total", 0),
                            **({"error": out["error"]} if out.get("error") else {})})


async def _handle_team_action(server: Any, ws: Any, data: dict) -> None:
    """A tap on a team card: start / dismiss / stop (one helper or all), send a finished
    team a follow-up, or remove a run from the history."""
    from captain_claw import team_up

    team = team_up.find(str(data.get("team_id") or ""))
    lane = server.normalize_lane(getattr(ws, "_lane", ""))
    action = str(data.get("action") or "").strip().lower()
    if action == "continue":
        # More work for a finished team (in memory or only in its record).
        error = await team_up.continue_team(lane, str(data.get("team_id") or ""), str(data.get("text") or ""))
        if error:
            await server._send(ws, {"type": "team", "event": "error",
                                    "team_id": str(data.get("team_id") or ""), "message": error})
        return
    if action == "remove":
        # From the run history: a run in memory or only in its record.
        error = await team_up.remove(lane, str(data.get("team_id") or ""))
        if error:
            await server._send(ws, {"type": "team", "event": "error",
                                    "team_id": str(data.get("team_id") or ""), "message": error})
        return
    if team is None or team.lane != lane:
        await server._send(ws, {"type": "team", "event": "error", "team_id": str(data.get("team_id") or ""),
                                "message": "That team isn't here any more."})
        return
    error = ""
    if action == "start":
        error = await team_up.start(team, by="person", from_tap=True)
    elif action == "dismiss":
        error = team_up.dismiss(team)
    elif action == "stop":
        error = team_up.stop(team, str(data.get("helper") or ""), by="you")
    else:
        error = f"Unknown team action {action!r}."
    if error:
        await server._send(ws, {"type": "team", "event": "error", "team_id": team.id, "message": error})


_FLEET_EVENTS_KEPT = 40

# A chat frame's ``attachment_notes``: at most this many, each cut to this length.
_MAX_ATTACHMENT_NOTES = 20
_MAX_ATTACHMENT_NOTE_CHARS = 8000  # chat_handler trims to 4000, marked


def _attachment_notes(raw: object) -> list[str]:
    """The frame's ``attachment_notes`` as a capped list of strings
    (non-strings and blank entries are dropped; chat_handler sanitises)."""
    if not isinstance(raw, list):
        return []
    notes: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        notes.append(item[:_MAX_ATTACHMENT_NOTE_CHARS])
        if len(notes) >= _MAX_ATTACHMENT_NOTES:
            break
    return notes


async def _fleet_notice_to_automation_lane(server, text: str) -> bool:
    """Keep a fleet notice out of the main chat when the automation lane is
    on: the notice is stored in that lane's session (where the user can read
    it) and the main session keeps only the event, for the one-line "fleet
    changes" note. False when there is no automation lane."""
    import os
    from datetime import datetime, timezone

    from captain_claw.agent_reasoning_mixin import _is_fd_spawned_worker
    from captain_claw.config import get_config

    lane = server.normalize_lane(get_config().session.automation_lane or "")
    if lane == server.LANE_MAIN:
        return False
    # FD workers and beings keep notices where they were (no lane of their own).
    if _is_fd_spawned_worker() or str(os.environ.get("CLAW_BEING_WORKER", "")).strip().lower() in (
            "1", "true", "yes"):
        return False
    try:
        auto = await server._get_lane_agent(lane)
    except Exception as exc:
        log.warning("Automation lane unavailable for a fleet notice", error=str(exc))
        return False
    if getattr(auto, "session", None) is None:
        return False
    auto.session.add_message("user", text, origin="fleet_notice")
    events = server.agent.session.metadata.setdefault("fleet_events", [])
    events.append({"text": text, "at": datetime.now(timezone.utc).isoformat()})
    del events[: max(0, len(events) - _FLEET_EVENTS_KEPT)]
    try:      # the main session saves with its next turn, as notices always did
        await auto.session_manager.save_session(auto.session)
    except Exception as exc:
        log.debug("Could not save the automation lane after a fleet notice", error=str(exc))
    return True


def notification_origin(text: str) -> str:
    """The origin of a notification frame's text, as clients label it: a
    fleet notice, a relayed result (delegated_result) … else "notification"."""
    from captain_claw import msg_origin

    found = msg_origin.detect_literal(text)
    return found[0] if found else "notification"


def _build_replay_batch(session) -> list[dict]:
    """The ``replay_batch`` messages that rebuild *session*'s transcript in a
    freshly connected client (chat, rephrase panels, monitor cards)."""
    batch: list[dict] = []
    for msg in session.messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        tool_name = msg.get("tool_name", "")
        timestamp = msg.get("timestamp", "")
        model = msg.get("model", "")
        if role in ("user", "assistant"):
            if msg.get("origin_detail") in ("cut_off", "continue_cut_off"):
                continue        # plumbing of a continued answer; the joined reply follows
            payload = {
                "type": "chat_message",
                "role": role,
                "content": content,
                "replay": True,
                "timestamp": timestamp,
                "model": model,
            }
            if role == "assistant" and msg.get("tool_calls"):
                # A step of a turn (the model calling tools, often with no
                # words, or a line of narration) — live it was activity, not
                # the reply: a client merging the replay into a transcript it
                # already has must not show it as one.
                payload["step"] = True
            if role == "assistant" and isinstance(msg.get("mac_receipt"), dict):
                payload["mac"] = msg["mac_receipt"]      # the line under the reply (mac_ledger)
            if isinstance(msg.get("task"), dict):
                # A scheduled task's result mirrored here: the client shows
                # (and matches) the result itself, with the task's label —
                # the bracketed note line is for the model.
                payload["task"] = msg["task"]
                head, sep, rest = content.partition("\n")
                if sep and head.startswith("[") and head.endswith("]"):
                    payload["content"] = rest
            if msg.get("origin_detail") == "automation_result":
                # An automated turn's result mirrored here (as the live frame's
                # automation_label): older rows only have it in the note line.
                label = str(msg.get("automation_label") or "")
                head = content.partition("\n")[0]
                if not label and head.startswith("[") and head.endswith("]"):
                    label = head[1:-1].partition(" — ")[0].strip()
                payload["automation_label"] = label or "Automated turn"
            if msg.get("origin_detail") == "owner_message" and isinstance(msg.get("owner_note"), dict):
                # The owner's message to a public page's visitor: the page
                # shows the owner's words as theirs; the lead line is the model's.
                note = msg["owner_note"]
                payload["owner_note"] = {"name": str(note.get("name") or "")}
                payload["content"] = str(note.get("text") or "")
                payload["id"] = str(msg.get("message_id") or "")
            if role == "assistant" and isinstance(msg.get("checkin"), dict):
                # A check-in the agent sent a public page's visitor on its own
                # (checkin_turn): the page marks it as one.
                kind = str(msg["checkin"].get("kind") or "")
                payload["checkin"] = {"kind": kind if kind in ("question", "finding") else "question"}
                payload["id"] = str(msg.get("message_id") or "")
            if msg.get("feedback"):
                payload["feedback"] = msg["feedback"]
            # Where the message came from (human, corrective, fleet notice…),
            # so a client can label synthetic rows instead of showing them as
            # something the user typed.
            from captain_claw import msg_origin

            payload["origin"] = msg_origin.origin_of(msg)
            if msg.get("channel"):
                payload["channel"] = msg["channel"]
            if msg_origin.is_agent_sent(msg):
                # A public visitor's AI agent sent it (§5.13): the page says so.
                payload["via_agent"] = {"name": msg_origin.agent_sent_name(msg)}
            if role == "user" and isinstance(msg.get("words"), str):
                # What the person typed, when the stored turn holds more (a
                # picture's lines and the agent's guidance for it): the chat
                # matches its log on these, and shows them if it heals the turn.
                payload["words"] = msg["words"]
            batch.append(payload)
        elif role == "tool" and tool_name == "task_rephrase":
            batch.append({
                "type": "chat_message",
                "role": "rephrase",
                "content": content,
                "replay": True,
            })
        elif role == "tool" and tool_name and not Agent._is_monitor_only_tool_name(tool_name):
            batch.append({
                "type": "monitor",
                "tool_name": tool_name,
                "arguments": msg.get("tool_arguments", {}),
                "output": content,
                "replay": True,
            })
    return batch


async def _handle_telegram_delegate_result(
    server: WebServer,
    tg_agent: Agent,
    user_id: str,
    chat_id: int,
    content: str,
) -> None:
    """Process a delegate result that originated from a Telegram session.

    Runs the content through the telegram user's agent and sends the
    response back to the Telegram chat (not the web UI).
    """
    import asyncio

    import contextlib

    from captain_claw.web.telegram import _tg_get_user_lock, _tg_owner_lane, _tg_send

    lock = _tg_get_user_lock(server, user_id)

    async def _run() -> None:
        async with lock, contextlib.AsyncExitStack() as owner_lane:
            if tg_agent is server.agent:
                # The owner's chat: the result is a turn on the main conversation.
                await owner_lane.enter_async_context(_tg_owner_lane(server, chat_id, user_id))
            try:
                # Another agent's result, not the Telegram user typing.
                with mail_authority.bound(mail_authority.automated("peer_relay", "", "deny")):
                    from captain_claw import msg_origin as _msg_origin

                    _msg_origin.hint_turn_provenance(
                        tg_agent, turn_origin="delegated_result", channel="telegram",
                    )
                    response = await tg_agent.complete(content)
                if response and chat_id:
                    await _tg_send(server, chat_id, response)
                    log.info("Telegram delegate result sent to chat",
                             user_id=user_id, chat_id=chat_id, response_len=len(response))
                # Broadcast the assistant response to FD UI for visibility
                if response:
                    from datetime import datetime, timezone
                    server._broadcast({
                        "type": "chat_message",
                        "role": "assistant",
                        "content": response,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "notification": True,
                    })
            except Exception as exc:
                log.error("Failed to process telegram delegate result",
                          user_id=user_id, error=str(exc))

    asyncio.ensure_future(_run())


def turn_in_flight(server: WebServer, ws: web.WebSocketResponse, agent: Agent) -> bool:
    """Whether *agent* (the one *ws* talks to) is in the middle of a turn:
    its own busy flag on a public session or a side lane, the server's on
    the main lane (``_run_agent`` sets and clears them)."""
    if getattr(ws, "_public_session_id", None):
        return bool(getattr(agent, "_public_busy", False))
    lane = server.normalize_lane(getattr(ws, "_lane", ""))
    if lane != server.LANE_MAIN:
        return bool(getattr(agent, "_lane_busy", False))
    return bool(getattr(server, "_busy", False))


_ASIDE_TASKS: set[Any] = set()


async def _answer_aside(server: WebServer, ws: web.WebSocketResponse, data: dict) -> None:
    """Answer an ``ask`` frame, to the socket that asked only.

    ``side_answer`` says what became of it: ``asking`` (at once: it is being
    looked at), then ``answer`` with the text, or ``later`` — not a question
    about the running step, or nothing is running: the message goes the way
    any message does. An ``ask`` without content is the chat's "What's
    happening?" and always gets an answer."""
    from captain_claw import run_watch

    question = str(data.get("content") or "").strip()
    frame: dict[str, Any] = {"type": "side_answer", "ask_id": str(data.get("ask_id") or "")[:80]}
    answer = None
    try:
        agent = await server.resolve_agent(ws)
        # A visitor's or a member's turn is not watched (run_watch).
        if agent is not None and not getattr(ws, "_public_session_id", None):
            await server._send(ws, {**frame, "verdict": "asking"})
            answer = await run_watch.ask(agent, question)
            # The turn ended while the model wrote: the message is on its way
            # as a turn of its own, and is answered there.
            if question and not turn_in_flight(server, ws, agent):
                answer = None
    except Exception as exc:
        log.warning("Side question failed", error=str(exc))
    if answer is None:
        await server._send(ws, {**frame, "verdict": "later"})
        return
    await server._send(ws, {
        **frame, "verdict": "answer", "question": question,
        "text": answer.text, "measured": answer.measured,
    })


async def handle_ws_message(
    server: WebServer, ws: web.WebSocketResponse, data: dict
) -> None:
    """Dispatch incoming WebSocket messages."""
    # Shared-agent member: frame allowlist + member-only handling first.
    from captain_claw.speaker import speaker_key_of
    if speaker_key_of(ws) is not None:
        from captain_claw.web.speaker_ws import speaker_gate
        if not await speaker_gate(server, ws, data):
            return
    msg_type = data.get("type", "")
    # Serving a closed agent (serving.py): conversation frames only.
    from captain_claw import serving as _serving
    if not _serving.frame_allowed(msg_type):
        await server._send(ws, {"type": "error", "message": _serving.TOOL_REFUSED})
        return
    # Every frame resets it: a turn this frame starts (even via /code or the
    # plan-auto route) echoes the frame's own id, never a previous frame's.
    from captain_claw.web.chat_handler import set_frame_client_msg_id
    set_frame_client_msg_id(str(data.get("client_msg_id") or "").strip()[:64])

    if msg_type == "chat":
        content = str(data.get("content", "")).strip()
        rewind_to = str(data.get("rewind_to", "")).strip() or None
        # When the message arrived over WhatsApp, the bridge tags it with the
        # originating WAID so tools can target "the current WhatsApp chat".
        whatsapp_waid = str(data.get("whatsapp_waid", "")).strip() or None
        # Durable origin descriptor ({kind, address}) so an async/cron result
        # can be routed back to this source later. Bridges may send it
        # explicitly; otherwise handle_chat synthesizes one from whatsapp_waid.
        origin = data.get("origin") if isinstance(data.get("origin"), dict) else None
        # The chat surface this frame came from (glasses / whatsapp /
        # messenger), sent by the bridges on every frame: the turn renders
        # that surface's rules, and only on that surface's turns.
        surface = str(data.get("surface", "") or "").strip().lower() or None
        # A bridge talks over its own socket: remember its surface for the
        # frames that don't carry one (slash-routed turns, older bridges,
        # whose first message carries the surface rules block instead).
        if not surface:
            from captain_claw import msg_origin as _msg_origin

            if _msg_origin.SURFACE_BLOCK_RE.search(content):
                _wa = whatsapp_waid or str((origin or {}).get("kind", "")).lower() == "whatsapp"
                surface = "whatsapp" if _wa else "glasses"
            else:
                surface = getattr(ws, "_claw_surface", None)
        if surface:
            try:
                ws._claw_surface = surface
            except Exception:
                pass

        # Multi-file support: collect all image/file paths into lists.
        image_paths: list[str] = []
        file_paths: list[str] = []
        # Single-file (backward compat)
        _ip = str(data.get("image_path", "")).strip()
        if _ip:
            image_paths.append(_ip)
        _fp = str(data.get("file_path", "")).strip()
        if _fp:
            file_paths.append(_fp)
        # Multi-file arrays
        for p in (data.get("image_paths") or []):
            v = str(p).strip()
            if v and v not in image_paths:
                image_paths.append(v)
        for p in (data.get("file_paths") or []):
            v = str(p).strip()
            if v and v not in file_paths:
                file_paths.append(v)
        # Lines a bridge wrote about what it attached (a voice note's length,
        # a file it couldn't fetch, …). They reach the model beside the
        # attachments — never as the user's words.
        attachment_notes = _attachment_notes(data.get("attachment_notes"))
        # Lines about where the message came from (a handheld device's
        # battery and sensors as it sent it). Context, never the user's
        # words — and unlike notes they don't make the frame an attachment.
        context_notes = _attachment_notes(data.get("context_notes"))
        # A bridge's id for this frame, echoed in a busy refusal (retry exactly it).
        client_msg_id = str(data.get("client_msg_id") or "").strip()[:64]
        # A frame carrying attachments is always a chat turn: a caption that
        # starts with "/" is not a command, and neither route takes files.
        has_attachments = bool(image_paths or file_paths or attachment_notes)

        # Automated-turn marker (Flight Deck: autonomy, scheduler, flows,
        # peers …). Absent = a human turn. An automated frame never runs a
        # slash command or the plan-auto route — it goes to handle_chat,
        # which binds it for the mail-write guard.
        automation = (
            mail_authority.from_wire(data.get("automation"), default_kind="unknown")
            if "automation" in data else None
        )
        # Flight Deck delivers this automated turn's result itself (a nudge's
        # push, a scheduled job's delivery): its mirror into the main chat is
        # shown there but not relayed again by the chat bridges.
        fd_delivers = bool(isinstance(data.get("automation"), dict)
                           and data["automation"].get("fd_delivers") is True)
        # A Flight Deck scheduled task: its turn runs in the task's own session.
        from captain_claw.web.chat_handler import task_marker
        task = (task_marker(data["automation"].get("task"))
                if automation is not None and isinstance(data.get("automation"), dict) else None)
        # What the automation runs for (an Autonomous Work action, a connected
        # system's message): the Taskboard's record of the turn names it.
        from captain_claw import turn_register
        turn_register.note_frame_automation(data.get("automation") if automation is not None else None)
        # The chat a bridge's frame came from (a device, a Messenger thread):
        # the Taskboard's record of the turn, never the session's origin.
        turn_register.note_frame_origin(data.get("turn_origin"))

        if not content and not has_attachments:
            return
        # "Nova tema: …" / "new topic" opening a typed message: a new session
        # first (as /new), then the rest of the message is the turn. Never for
        # a public visitor (their /new would reach the owner's session).
        if (automation is None and not content.startswith("/")
                and not getattr(ws, "_public_session_id", None)):
            from captain_claw import msg_origin as _cue_origin
            from captain_claw.web.slash_commands import handle_command, rotation_cue

            # A bridge's first message carries the surface rules block ahead
            # of what the person wrote: the cue is in the person's words.
            _block, _said = _cue_origin.split_surface_block(content)
            rest = rotation_cue(_said)
            if rest is not None:
                _cue_agent = await server.resolve_agent(ws)
                _cue_busy = (getattr(_cue_agent, "_lane_busy", False)
                             if _cue_agent is not server.agent else server._busy)
                if _cue_busy:
                    from captain_claw.web.chat_handler import busy_refusal_fields
                    await server._send(ws, {
                        "type": "error",
                        "message": "Still answering the previous message — start the new "
                                   "session once it is done (or stop it first).",
                        **busy_refusal_fields(client_msg_id),
                    })
                    return
                # On this socket's own agent: a lane's or lane A.
                await handle_command(server.lane_view(ws, _cue_agent), ws, "/new")
                content = (_block + rest) if (_block and rest) else rest
                if rest:
                    # The client cleared its transcript for the new session;
                    # what the person asked goes back in.
                    await server._send(ws, {"type": "chat_message", "role": "user", "content": rest,
                                            "rotation_cue": True})
                if not rest and not has_attachments:
                    return
        # The reasoning effort picked in the chat box (absent = the model's
        # default). Scoped to this frame: the turn's task inherits it.
        # Likewise the Drive level (absent = the agent's default) and the
        # person's mood, "I feel…" (absent = the usual). A frame an automation
        # sent never carries a person's pick.
        # A Basna/Vatra worker's frame names the run's goal and the worker's
        # part (task_course): the task anchor reads them instead of the prompt.
        from captain_claw import task_course as _task_course

        with reasoning.turn_effort(data.get("reasoning_effort")), \
                drive.turn_drive(data.get("drive") if automation is None else None), \
                feel.turn_feel(data.get("feel") if automation is None else None), \
                _task_course.turn_frame(data.get("course")):
            if automation is None and not has_attachments and content.startswith("/"):
                from captain_claw.web.slash_commands import handle_command
                # On this socket's own agent, as a "command" frame is: a lane's
                # /new must not switch lane A's session.
                _cmd_agent = await server.resolve_agent(ws)
                await handle_command(server.lane_view(ws, _cmd_agent), ws, content)
            elif (automation is None and not has_attachments
                  and getattr(server.agent, "plan_mode_auto", False)):
                from captain_claw.web.plan_auto_route import handle_plan_auto_route
                with mail_authority.bound(mail_authority.interactive(content)):
                    await handle_plan_auto_route(server, ws, content)
            else:
                from captain_claw.web.chat_handler import handle_chat
                await handle_chat(
                    server, ws, content,
                    image_path=image_paths[0] if len(image_paths) == 1 else None,
                    file_path=file_paths[0] if len(file_paths) == 1 else None,
                    image_paths=image_paths if len(image_paths) > 1 else None,
                    file_paths=file_paths if len(file_paths) > 1 else None,
                    attachment_notes=attachment_notes or None,
                    context_notes=context_notes or None,
                    client_msg_id=client_msg_id,
                    rewind_to=rewind_to,
                    whatsapp_waid=whatsapp_waid,
                    origin=origin,
                    surface=surface,
                    no_flow=bool(data.get("no_flow", False)),
                    deny_tools=[str(t) for t in (data.get("deny_tools") or [])],
                    no_tools=bool(data.get("no_tools", False)),
                    no_broadcast=bool(data.get("no_broadcast", False)),
                    # Queue-dispatched turns skip the post-turn "what next?" call.
                    no_next_steps=bool(data.get("no_next_steps", False)),
                    no_rephrase=bool(data.get("no_rephrase", False)),
                    automation=automation,
                    fd_delivers=fd_delivers,
                    task=task,
                    # A scheduled job delivering to WhatsApp: where its files go.
                    whatsapp_media_to=str(data.get("whatsapp_media_to", "") or "").strip() or None,
                    # Where the frame says it was sent from (the device
                    # bridge, the app) — turn_source settles the turn's.
                    source=str(data.get("source", "") or "").strip() or None,
                    source_label=str(data.get("source_label", "") or "").strip() or None,
                )

    elif msg_type == "run_tool":
        # Deterministic, structured tool invocation (the autonomous action rail).
        # Run ONE named tool with structured args through the guard and return the
        # ToolResult — no LLM. Used by the action catalog / autonomous loop.
        req_id = str(data.get("req_id", ""))
        tool = str(data.get("tool", "")).strip()
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        if not tool or not server.agent:
            await server._send(ws, {"type": "tool_result", "req_id": req_id,
                                    "ok": False, "error": "no tool or agent"})
            return
        try:
            # Refresh the Google-connected cache. The registry auto-hides Google
            # tools when that flag is stale/False, and it's normally refreshed only
            # during an agent turn — which run_tool skips — so a connected agent
            # would otherwise look disconnected and get policy-blocked.
            try:
                from captain_claw.google_oauth_manager import GoogleOAuthManager
                await GoogleOAuthManager(server.agent.session_manager).is_connected()
            except Exception:
                pass
            try:
                from captain_claw.microsoft_oauth_manager import MicrosoftOAuthManager
                await MicrosoftOAuthManager().is_connected()
            except Exception:
                pass
            try:
                from captain_claw import jev_client
                await jev_client.refresh_connected()
            except Exception:
                pass
            try:
                from captain_claw import external_memory_client
                await external_memory_client.refresh()
            except Exception:
                pass
            try:
                from captain_claw import soniox_client
                await soniox_client.available()
            except Exception:
                pass
            try:
                from captain_claw import telegram_inbox_client
                await telegram_inbox_client.refresh_connected()
            except Exception:
                pass
            try:
                from captain_claw import whatsapp_web_client
                await whatsapp_web_client.refresh_connected()
            except Exception:
                pass
            # The action catalog is the authority for a deterministic invocation,
            # so explicitly allow the named tool past the per-session tool policy
            # (which exists to constrain the LLM mid-turn). The script_tool guard
            # still runs; if the tool lacks creds it errors normally.
            # No marker = deny mail writes (fail closed); FD sends
            # mail_write="allow" only for a human-approved action.
            _auth = (
                mail_authority.from_wire(data.get("automation"), default_kind="autonomy_tool")
                or mail_authority.automated("autonomy_tool", "", "deny")
            )
            with mail_authority.bound(_auth):
                res = await server.agent._execute_tool_with_guard(
                    tool, args, "autonomous-action",
                    task_policy={"also_allow": [tool]},
                )
            await server._send(ws, {
                "type": "tool_result", "req_id": req_id,
                "ok": bool(getattr(res, "success", False)),
                "content": getattr(res, "content", "") or "",
                "error": getattr(res, "error", None),
            })
        except Exception as exc:
            log.warning("run_tool failed", tool=tool, error=str(exc))
            await server._send(ws, {"type": "tool_result", "req_id": req_id,
                                    "ok": False, "error": str(exc)})

    elif msg_type == "command":
        command = str(data.get("command", "")).strip()
        if command:
            from captain_claw.web.slash_commands import handle_command
            # On a lane, `/new`, `/model`, `/planning` … must act on THAT
            # lane's agent and reply into that lane, not lane A's.
            _cmd_agent = await server.resolve_agent(ws)
            await handle_command(server.lane_view(ws, _cmd_agent), ws, command)

    elif msg_type == "notification":
        # System notification — inject into session history without triggering LLM.
        # Used for fleet events, delegated results, etc. Does NOT set _busy.
        # If trigger_response=true AND the agent is free, process as a chat message
        # so the agent can act on it (e.g. relay delegated results to the user).
        notif_content = str(data.get("content", "")).strip()
        if not notif_content:
            return
        trigger = data.get("trigger_response", False)
        _pub_sid = getattr(ws, "_public_session_id", None)
        origin_platform = data.get("origin_platform", "web")
        origin_user_id = str(data.get("origin_user_id", ""))
        origin_chat_id = int(data.get("origin_chat_id", 0))

        # ── Telegram-origin delegate results → route to the telegram session ──
        if trigger and origin_platform == "telegram" and origin_user_id:
            log.info("Telegram-origin delegate result, routing to telegram session",
                     user_id=origin_user_id, chat_id=origin_chat_id,
                     content_len=len(notif_content))
            tg_agent = server._telegram_agents.get(origin_user_id)
            from captain_claw.web.telegram import _tg_is_owner
            if tg_agent is None and _tg_is_owner(server, origin_user_id):
                tg_agent = server.agent  # the owner's chat is the main conversation
            if tg_agent:
                # Process with the telegram agent and send result to telegram;
                # the turn records the result as its opening message (writing
                # it here as well stored every relayed result twice).
                await _handle_telegram_delegate_result(
                    server, tg_agent, origin_user_id, origin_chat_id, notif_content,
                )
            else:
                log.warning("Telegram agent not found for delegate result, falling through to web",
                            user_id=origin_user_id)
            # Also broadcast to FD UI for visibility
            from datetime import datetime, timezone
            server._broadcast({
                "type": "chat_message",
                "role": "user",
                "content": notif_content,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "notification": True,
                "origin": notification_origin(notif_content),
            })
            return

        # Broadcast to UI so the inbound message appears in the chat — as a
        # note (``origin``), never as something the user typed.
        from datetime import datetime, timezone
        server._broadcast({
            "type": "chat_message",
            "role": "user",
            "content": notif_content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "notification": True,
            "origin": notification_origin(notif_content),
        })

        if trigger and not _pub_sid:
            # Route ALL triggered peer notifications through the serialized
            # inbound queue — the single consumer drains them one-at-a-time only
            # when the agent is free. This replaces the old "route directly when
            # free / append to a list when busy" split, which raced and caused
            # duplicate "waiting" replies + re-planning.
            server._inbound_queue.put_nowait(notif_content)
            log.info("Triggered notification enqueued", content_len=len(notif_content),
                     queue_size=server._inbound_queue.qsize(), agent_busy=server._busy)
            return

        # No trigger requested — inject silently into session history.
        _target_agent = await server.resolve_agent(ws)
        if _target_agent and _target_agent.session:
            from captain_claw import msg_origin

            _found = msg_origin.detect_literal(notif_content)
            _fleet = bool(_found and _found[0] == "fleet_notice")
            if _fleet and _target_agent is server.agent and await _fleet_notice_to_automation_lane(
                    server, notif_content):
                return
            _target_agent.session.add_message(
                "user", notif_content,
                origin="fleet_notice" if _fleet else "notification",
            )
            log.info("Notification injected into session", content_len=len(notif_content),
                     agent_busy=server._busy, trigger=trigger)

    elif msg_type == "line_item":
        # An item from the owner's Line in Flight Deck (they picked this agent
        # for it): a card in the main chat and context — no turn, no reply.
        if getattr(ws, "_public_session_id", None):
            return
        import asyncio

        from captain_claw.web.chat_handler import mirror_line_item

        asyncio.create_task(mirror_line_item(
            server, str(data.get("title") or ""), str(data.get("body") or "")[:8000],
            fd_delivers=data.get("fd_delivers") is True))

    elif msg_type == "btw":
        # Inject additional instructions while a task is running. The reply
        # says whether a turn was on to take them (`busy`); without one the
        # note waits for the next turn (the council sends its context that
        # way, right before its first turn). A queued task handed to the
        # running turn (the queue's Insert now) sends `running_only`: it
        # wants the turn that is on, not the next one, so with none in
        # flight it is refused and the client runs the task on its own.
        btw_content = str(data.get("content", "")).strip()
        _target_agent = await server.resolve_agent(ws)
        if btw_content and _target_agent:
            _running = turn_in_flight(server, ws, _target_agent)
            if bool(data.get("running_only")) and not _running:
                await server._send(ws, {
                    "type": "command_result",
                    "command": "/btw",
                    "busy": False,
                    "content": "Nothing is running right now — it goes as its own message instead.",
                })
            else:
                if not hasattr(_target_agent, "_btw_instructions"):
                    _target_agent._btw_instructions = []
                _target_agent._btw_instructions.append(btw_content)
                log.info("BTW instruction added", count=len(_target_agent._btw_instructions),
                         running=_running)
                await server._send(ws, {
                    "type": "command_result",
                    "command": "/btw",
                    "busy": _running,
                    "content": f"Got it — noted for the remaining steps: *{btw_content}*",
                })

    elif msg_type == "ask":
        # A question about the step that is running now, answered beside the
        # run (run_watch) — off this socket's reader: Stop must still get in.
        import asyncio

        task = asyncio.create_task(_answer_aside(server, ws, data))
        _ASIDE_TASKS.add(task)
        task.add_done_callback(_ASIDE_TASKS.discard)

    elif msg_type == "set_model":
        # Switch model for the current session via direct WebSocket message.
        # Public users cannot change the model — it affects the shared agent.
        _is_pub = getattr(ws, "_public_session_id", None)
        if _is_pub:
            await server._send(ws, {
                "type": "command_result",
                "command": "/session model",
                "content": "Model selection is not available in public mode.",
            })
        else:
            selector = str(data.get("selector", "")).strip()
            if selector and server.agent:
                ok, msg = await server.agent.set_session_model(selector, persist=True)
                if ok:
                    server._broadcast({"type": "session_info", **server._session_info()})
                await server._send(ws, {
                    "type": "command_result",
                    "command": "/session model",
                    "content": msg,
                })

    elif msg_type == "switch_model":
        # The chat box's model picker: another model of the agent's provider
        # (same key, same endpoint) for this conversation from now on —
        # llm/model_switch.py. Members and public visitors can't.
        # A refusal comes back as its own frame: a command_result would end a
        # turn that is running in the chat.
        if getattr(ws, "_public_session_id", None):
            await server._send(ws, {"type": "model_switch",
                                    "error": "Model selection is not available in public mode."})
        else:
            _sw_agent = await server.resolve_agent(ws)
            _sw_view = server.lane_view(ws, _sw_agent)
            selector = str(data.get("model", "")).strip()
            if not selector or _sw_agent is None:
                ok, msg = False, "Pick a model."
            else:
                ok, msg, _choice = await _sw_agent.switch_model(selector, scope="setting")
            # The picker shows what the agent runs on, switched or not.
            if _sw_agent is not None and getattr(_sw_agent, "session", None) is not None:
                _sw_view._broadcast({"type": "session_info", **_sw_view._session_info(_sw_agent)})
            if not ok:
                await server._send(ws, {"type": "model_switch", "error": msg})

    elif msg_type == "set_byok":
        # BYOK: public user supplies their own LLM provider/model/API key.
        _pub_sid = getattr(ws, "_public_session_id", None)
        if not _pub_sid:
            await server._send(ws, {
                "type": "byok_status",
                "active": False,
                "provider": "",
                "model": "",
                "error": "BYOK is only available in public mode.",
            })
        else:
            _byok_provider = str(data.get("provider", "")).strip()
            _byok_model = str(data.get("model", "")).strip()
            _byok_key = str(data.get("api_key", "")).strip()
            try:
                _pub_agent = await server._get_public_agent(_pub_sid)
                ok, err = _pub_agent.set_byok_provider(_byok_provider, _byok_model, _byok_key)
                if ok:
                    await server._send(ws, {
                        "type": "byok_status",
                        "active": True,
                        "provider": _byok_provider,
                        "model": _byok_model,
                        "error": None,
                    })
                else:
                    await server._send(ws, {
                        "type": "byok_status",
                        "active": False,
                        "provider": "",
                        "model": "",
                        "error": err,
                    })
            except Exception as _byok_exc:
                await server._send(ws, {
                    "type": "byok_status",
                    "active": False,
                    "provider": "",
                    "model": "",
                    "error": str(_byok_exc),
                })

    elif msg_type == "clear_byok":
        # Revert public user to server's default LLM provider.
        _pub_sid = getattr(ws, "_public_session_id", None)
        if _pub_sid:
            try:
                _pub_agent = await server._get_public_agent(_pub_sid)
                _server_provider = server.agent.provider if server.agent else None
                if _server_provider:
                    _pub_agent.clear_byok_provider(_server_provider)
            except Exception:
                pass
        await server._send(ws, {
            "type": "byok_status",
            "active": False,
            "provider": "",
            "model": "",
            "error": None,
        })

    elif msg_type == "set_personality":
        # Switch the active user profile for the web chat session.
        # Public users cannot change personality — it affects the shared agent.
        _is_pub = getattr(ws, "_public_session_id", None)
        if _is_pub:
            await server._send(ws, {
                "type": "command_result",
                "command": "/user-profile",
                "content": "User profile selection is not available in public mode.",
            })
        else:
            personality_id = str(data.get("personality_id", "")).strip() or None
            if server.agent:
                server.agent._active_personality_id = personality_id
                # Clear instruction caches so the prompt rebuilds with new user context.
                if hasattr(server.agent, "instructions") and hasattr(server.agent.instructions, "_cache"):
                    server.agent.instructions._cache.pop("system_prompt.md", None)
                    server.agent.instructions._cache.pop("micro_system_prompt.md", None)
                server._broadcast({"type": "session_info", **server._session_info()})
                # Report the change.
                if personality_id:
                    from captain_claw.personality import load_user_personality
                    up = load_user_personality(personality_id)
                    label = up.name if up else personality_id
                    msg_text = f"User profile set to **{label}**. Responses will be tailored to this user's perspective."
                else:
                    msg_text = "User profile cleared. Using default context."
                await server._send(ws, {
                    "type": "command_result",
                    "command": "/user-profile",
                    "content": msg_text,
                })

    elif msg_type == "set_playbook":
        # Override which playbook the agent uses for retrieval.
        playbook_id = str(data.get("playbook_id", "")).strip()
        # Resolve the target agent — public users have their own agent.
        _pub_sid = getattr(ws, "_public_session_id", None)
        _target_agent = await server.resolve_agent(ws)
        if not _target_agent:
            _target_agent = server.agent  # fallback
        if _target_agent:
                _target_agent._playbook_override = playbook_id or None
                # Report the change.
                if not playbook_id:
                    _target_agent._playbook_override_name = "Auto"
                    msg_text = "Playbook mode set to **Auto**. The system will automatically select relevant playbooks."
                elif playbook_id == "__none__":
                    _target_agent._playbook_override_name = "None"
                    msg_text = "Playbook mode set to **None**. No playbook guidance will be injected."
                else:
                    from captain_claw.session import get_session_manager as _get_sm
                    _sm = _get_sm()
                    pb = await _sm.load_playbook(playbook_id)
                    label = pb.name if pb else playbook_id
                    _target_agent._playbook_override_name = label
                    msg_text = f"Playbook override set to **{label}**. This playbook will be used for all tasks."
                if not _pub_sid:
                    server._broadcast({"type": "session_info", **server._session_info()})
                await server._send(ws, {
                    "type": "command_result",
                    "command": "/playbook",
                    "content": msg_text,
                })

    elif msg_type == "set_force_script":
        enabled = bool(data.get("enabled", False))
        _is_pub = getattr(ws, "_public_session_id", None)
        if _is_pub:
            pass  # Public users cannot toggle force-script mode.
        elif server.agent:
            server.agent._force_script_mode = enabled
            server._broadcast({"type": "session_info", **server._session_info()})
            log.info("Force script mode toggled", enabled=enabled)

    elif msg_type == "message_feedback":
        # Store like/dislike feedback on a session message.
        ts = str(data.get("timestamp", "")).strip()
        fb = data.get("feedback")  # "good", "bad", or null to clear
        _pub_sid = getattr(ws, "_public_session_id", None)
        _fb_agent = await server.resolve_agent(ws)
        if ts and _fb_agent and _fb_agent.session:
            from captain_claw.session import get_session_manager
            session = _fb_agent.session
            for msg in session.messages:
                if msg.get("timestamp") == ts and msg.get("role") == "assistant":
                    if fb:
                        msg["feedback"] = fb
                    else:
                        msg.pop("feedback", None)
                    break
            sm = get_session_manager()
            await sm.save_session(session)

    elif msg_type in ("team_action", "team_sync", "team_transcript"):
        # Team up (team_up.py): the chat's card and panel — start or dismiss a
        # proposed team, stop a helper or the whole team, re-sync the cards, or
        # read one helper's transcript.
        # The owner's own chat only: never a public visitor or a member.
        if getattr(ws, "_public_session_id", None) or speaker_key_of(ws) is not None:
            await server._send(ws, {"type": "error", "message": "Team up isn't available here."})
            return
        if msg_type == "team_sync":
            await _send_team_sync(server, ws)
            return
        if msg_type == "team_transcript":
            await _send_team_transcript(server, ws, data)
            return
        await _handle_team_action(server, ws, data)

    elif msg_type == "cancel":
        _pub_sid = getattr(ws, "_public_session_id", None)
        # (A socket whose automated turn moved to the automation lane is on
        # that lane for the turn, so this cancels that turn.)
        _cancel_agent = await server.resolve_agent(ws)
        if _cancel_agent and hasattr(_cancel_agent, "cancel_event"):
            _cancel_agent.cancel_event.set()
            log.info("Cancel signal received via WebSocket", public=bool(_pub_sid))

    elif msg_type == "session_settings":
        # Update session name, description, and/or instructions.
        # Works for both public and admin sessions.
        _pub_sid = getattr(ws, "_public_session_id", None)
        _is_ws_admin = getattr(ws, "_is_admin", False)
        _target_agent = await server.resolve_agent(ws)
        if not _target_agent:
            _target_agent = server.agent
        if _target_agent and _target_agent.session:
            from captain_claw.session import get_session_manager
            session = _target_agent.session
            # Enforce lock: public users cannot edit locked sessions.
            _locked = (session.metadata or {}).get("session_settings_locked", False)
            if _locked and not _is_ws_admin:
                await server._send(ws, {
                    "type": "error",
                    "code": "not_allowed",
                    "message": "Session settings are locked by the administrator.",
                })
                return
            # A shared-agent member's values are persisted and go into every
            # system prompt of their session: bounded.
            from captain_claw.speaker import SESSION_SETTINGS_LIMITS
            _limits = SESSION_SETTINGS_LIMITS if speaker_key_of(ws) is not None else {}

            def _setting(key: str) -> str:
                val = data[key].strip()
                cap = _limits.get(key)
                return val[:cap].strip() if cap else val

            changed = False
            if "session_name" in data and isinstance(data["session_name"], str):
                val = _setting("session_name")
                if val:
                    session.metadata["session_display_name"] = val
                    changed = True
            if "session_description" in data and isinstance(data["session_description"], str):
                session.metadata["session_description"] = _setting("session_description")
                changed = True
            if "session_instructions" in data and isinstance(data["session_instructions"], str):
                session.metadata["session_instructions"] = _setting("session_instructions")
                changed = True
            if changed:
                sm = get_session_manager()
                await sm.save_session(session)
                # Clear instruction cache so the system prompt rebuilds with new settings.
                if hasattr(_target_agent, "instructions") and hasattr(_target_agent.instructions, "_cache"):
                    _target_agent.instructions._cache.pop("system_prompt.md", None)
                    _target_agent.instructions._cache.pop("micro_system_prompt.md", None)
                log.info(
                    "Session settings updated",
                    session_id=session.id,
                    public=bool(_pub_sid),
                )
            await server._send(ws, {
                "type": "session_settings_saved",
                "session_name": session.metadata.get("session_display_name", ""),
                "session_description": session.metadata.get("session_description", ""),
                "session_instructions": session.metadata.get("session_instructions", ""),
            })

    elif msg_type == "peer_agents":
        # Flight Deck sends info about other available agents so this
        # agent can be aware of its peers and recommend handoffs.
        _pub_sid = getattr(ws, "_public_session_id", None)
        _target_agent = await server.resolve_agent(ws)
        if not _target_agent:
            _target_agent = server.agent
        if _target_agent:
            agents_list = data.get("agents", [])
            fd_url = data.get("fd_url", "")
            if isinstance(agents_list, list):
                if fd_url:
                    # Rewrite localhost to host.docker.internal only when
                    # the agent is running inside a Docker container.
                    import os as _os
                    _in_docker = _os.path.exists("/.dockerenv") or _os.environ.get("CAPTAIN_CLAW_DOCKER")
                    if _in_docker:
                        import re as _re
                        fd_url = _re.sub(
                            r"(https?://)localhost(:\d+)?",
                            r"\1host.docker.internal\2",
                            fd_url,
                        )
                # Store self identity so agent knows its fleet name
                self_identity = data.get("self", None)
                if isinstance(self_identity, dict):
                    if _target_agent.session:
                        _target_agent.session.metadata["fleet_identity"] = self_identity
                    _target_agent._fleet_identity = self_identity

                    # Extract and store fleet-level instructions
                    _fleet_inst = self_identity.get("fleet_instructions", "")
                    if _target_agent.session:
                        _target_agent.session.metadata["fleet_instructions"] = _fleet_inst
                    _target_agent._fleet_instructions = _fleet_inst

                # Store on session metadata if session exists
                if _target_agent.session:
                    _target_agent.session.metadata["peer_agents"] = agents_list
                    if fd_url:
                        _target_agent.session.metadata["fd_url"] = fd_url
                # Also store directly on agent as fallback (session may
                # not exist yet at welcome time or may be swapped later)
                _target_agent._peer_agents = agents_list
                _target_agent._fd_url = fd_url
                # Clear instruction cache so system prompt rebuilds
                if hasattr(_target_agent, "instructions") and hasattr(_target_agent.instructions, "_cache"):
                    _target_agent.instructions._cache.pop("system_prompt.md", None)
                    _target_agent.instructions._cache.pop("micro_system_prompt.md", None)
                log.info("Peer agents updated", count=len(agents_list), fd_url=fd_url, has_session=bool(_target_agent.session), public=bool(_pub_sid))

    elif msg_type == "approval_response":
        request_id = str(data.get("id", ""))
        approved = bool(data.get("approved", False))
        if request_id:
            server.resolve_playbook_approval(request_id, approved)
