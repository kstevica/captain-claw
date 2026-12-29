"""Chat message handler for the web UI."""

from __future__ import annotations

import asyncio
import contextvars
import os
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from aiohttp import web

from captain_claw import exam_turn, mac_ledger, mail_authority
from captain_claw.config import get_config
from captain_claw.logging import get_logger
from captain_claw.ws_utils import fire_and_forget_send
from captain_claw.next_steps import extract_next_steps, next_steps_to_dicts

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from captain_claw.web_server import WebServer

log = get_logger(__name__)

# ── Task naming helpers ──────────────────────────────────────────────

# Patterns that indicate the user wants to continue the previous task
# rather than starting a new one.
_CONTINUATION_RE = re.compile(
    r"^("
    r"continue|go\s*on|more|keep\s*going|proceed|next|"
    r"go\s*ahead|do\s*it|yes|ok|okay|sure|yep|yea|yeah|"
    r"sounds?\s*good|that'?s?\s*(fine|good|great|correct|right)|"
    r"perfect|exactly|confirmed?|thanks?|thank\s*you|"
    # Croatian: yes / go on / carry on / fine / great / thanks.
    r"da|može|moze|nastavi|nastavljaj|dalje|još|jos|naprijed|samo\s*naprijed|idemo|"
    r"ajde|hajde|važi|vazi|u\s*redu|ok\s*je|dobro|super|odlično|odlicno|"
    r"potvrđujem|potvrdjujem|slažem\s*se|slazem\s*se|može\s*tako|moze\s*tako|"
    r"hvala(?:\s+(?:ti|vam|puno|lijepa))?"
    r")[\s!.\-,]*$",
    re.IGNORECASE,
)
# A "name" that is the instruction itself, or the model saying there is none:
# "Name the task", "Nazovi zadatak", "Write task name", "NEMA task" (cohort001
# usage rows, 2026-11). Such a name is dropped for the message's own words.
_ECHO_NAME_RE = re.compile(
    r"(?i)^(?:name|write|give|naziv|nazovi|napi[šs]i|opis|imenuj)\b.{0,30}\b"
    r"(?:task|zadat\w*|name|naziv)\b"
    r"|^(?:nema|none|no|n/?a|null|untitled|task|zadatak|naziv)"
    r"(?:\s+(?:task|zadat\w*|name|naziv\w*))?\s*$"
)
# Words a message needs before it is worth a naming call of its own.
_MIN_NAMING_WORDS = 2

# Recent user prompts kept for context when naming continuations.
_MAX_RECENT_PROMPTS = 3


def _is_continuation(text: str) -> bool:
    """Return True if *text* looks like a continuation/affirmation."""
    stripped = text.strip().rstrip("!.,")
    return bool(_CONTINUATION_RE.match(stripped)) and len(stripped) < 60


def _fallback_task_name(text: str) -> str:
    """The message's own first words, when the model's name is no name."""
    words = re.sub(r"[`*_#>\[\]()\"]+", " ", str(text or "")).split()
    if len(words) < _MIN_NAMING_WORDS:
        return ""
    name = " ".join(words[:6]).strip(" .,:;!?-")
    return name[:60].rsplit(" ", 1)[0] if len(name) > 60 else name


def _usable_task_name(name: str, user_text: str) -> str:
    """*name*, or the message's first words when the model echoed its
    instruction or said there is no task."""
    cleaned = str(name or "").strip().strip("\"'.").strip()
    if not cleaned or _ECHO_NAME_RE.search(cleaned):
        return _fallback_task_name(user_text)
    return cleaned


async def _generate_task_name(
    user_text: str,
    recent_prompts: list[str],
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    extra_headers: dict | None = None,
    restore: Callable[[str], Awaitable[str]] | None = None,
) -> str:
    """Fire a micro LLM call to name the task in ≤6 words.

    *recent_prompts* provides context for continuation messages.
    Uses the cheapest/fastest model available via litellm. *restore* puts
    the real values back into a name made from ⟦…⟧ tokens (the privacy gate).
    """
    try:
        # litellm has no provider mapping for ``litert/...`` model
        # strings, so calling acompletion with one raises BadRequestError
        # every single turn and spams the log. Skip task naming entirely
        # for litert — it's a cosmetic feature and not worth the noise.
        if (model or "").strip().lower().startswith("litert/"):
            log.info("Task naming: skipped (litert provider)", model=model)
            return ""

        # ChatGPTResponsesProvider authenticates via OAuth headers from
        # ~/.codex/auth.json (no api_key) and talks to chatgpt.com's
        # Responses endpoint, which litellm doesn't know about. Skip
        # task naming in that case rather than spamming auth errors.
        _has_oauth_header = bool(
            extra_headers and any(
                str(k).lower() == "authorization" for k in extra_headers.keys()
            )
        )
        if not api_key and (_has_oauth_header or "chatgpt.com" in (base_url or "")):
            log.info("Task naming: skipped (chatgpt oauth provider)", model=model)
            return ""

        from captain_claw.llm import _completion_entry, _obj_get

        acompletion = _completion_entry()  # the deck's model relay, or LiteLLM here

        # Nothing to name: a single word, or a "go on" / "thanks" with no
        # earlier task to name instead — the model only echoed the instruction.
        _continues = _is_continuation(user_text)
        if ((_continues and not recent_prompts)
                or (not _continues and len(str(user_text or "").split()) < _MIN_NAMING_WORDS)):
            log.info("Task naming: skipped (nothing to name)")
            return ""

        # Build the naming prompt.
        if _is_continuation(user_text) and recent_prompts:
            # Combine last few prompts so the namer knows the real task.
            history = "\n".join(f"- {p}" for p in recent_prompts[-_MAX_RECENT_PROMPTS:])
            user_block = (
                f"Recent user messages:\n{history}\n\n"
                f"Latest message (continuation): {user_text}"
            )
        else:
            user_block = user_text

        log.info(
            "Task naming: calling LLM",
            model=model,
            has_api_key=bool(api_key),
            user_text_len=len(user_block),
            is_continuation=_is_continuation(user_text),
        )

        kwargs: dict = dict(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Name the user's task in 5-6 words max. "
                        "Reply ONLY with the short name, no quotes, no punctuation."
                    ),
                },
                {"role": "user", "content": user_block},
            ],
            max_tokens=25,
            timeout=8,
        )
        # Same temperature rules as the agent's own calls: a model known to
        # reject the value (Claude Haiku 5.5: "`temperature` is deprecated")
        # gets none, instead of failing the naming call every turn.
        from captain_claw.llm import (
            _apply_reasoning_plan,
            _is_reasoning_field_refused_error,
            _is_temperature_rejected_error,
            _normalize_temperature_for_model,
            _remember_temperature_unsupported,
            _strip_reasoning_fields,
            reasoning,
        )
        _provider = model.split("/", 1)[0] if "/" in (model or "") else ""
        temperature = _normalize_temperature_for_model(_provider, model, 0.0)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["api_base"] = base_url
        if extra_headers:
            kwargs["extra_headers"] = extra_headers
        # Thinking off where the model can switch it off: a thinking model
        # (Qwen 3.8 on llama.cpp) thought through all 25 tokens and the name
        # came back empty on every turn.
        _plan = reasoning.quiet_plan(_provider, model, base_url, max_tokens=25)
        if _plan is not None:
            _apply_reasoning_plan(kwargs, _plan, _provider)

        try:
            resp = await acompletion(**kwargs)
        except Exception as e:
            msg = str(e).lower()
            if "temperature" in kwargs and _is_temperature_rejected_error(msg):
                _remember_temperature_unsupported(model)
                kwargs.pop("temperature")
            elif _plan is not None and _is_reasoning_field_refused_error(msg) and _strip_reasoning_fields(kwargs):
                reasoning.remember_refused(model)
            else:
                raise
            resp = await acompletion(**kwargs)
        _choices = _obj_get(resp, "choices", None) or [{}]
        name = str(_obj_get(_obj_get(_choices[0], "message", {}), "content", "") or "").strip().strip('"\'.')
        # A continuation names the task it continues; fall back on the last
        # real message, not on "da".
        fallback_text = (recent_prompts[-1] if _is_continuation(user_text) and recent_prompts
                         else user_text)
        name = _usable_task_name(name, fallback_text)
        if restore is not None and name:
            name = (await restore(name)).strip()
        # Safety: truncate if the model got chatty
        if len(name) > 60:
            name = name[:60].rsplit(" ", 1)[0]
        log.info("Task naming: result", task_name=name)
        return name
    except Exception as e:
        log.warning("Task naming failed", error=str(e), error_type=type(e).__name__)
        return ""


# Automated turns (mail_authority kinds) that run on the automation lane, and
# those whose result is meant for the user and so is mirrored into the main
# chat. Delegated results and flow consults stay where they are: they carry
# on a conversation (or a flow step) that lives in the main chat.
REROUTED_AUTOMATION_KINDS = frozenset({
    "fd_scheduler", "cron", "autonomy", "autonomy_tool", "plan", "peer", "botport", "mcp_task", "a2a_task", "link",
    "taskboard", "line", "colleague", "inbox",
})
MIRRORED_AUTOMATION_KINDS = frozenset({"fd_scheduler", "cron", "autonomy", "autonomy_tool", "plan", "taskboard", "line"})


def _reply_waid(whatsapp_waid: str | None, origin: dict | None,
                media_to: str | None = None) -> str:
    """The WhatsApp chat a turn answers ("" when none): where it came from,
    or — for a scheduled job delivering to WhatsApp — where Flight Deck
    said its files may go."""
    if whatsapp_waid:
        return str(whatsapp_waid).lstrip("+").strip()
    if isinstance(origin, dict) and str(origin.get("kind", "")).strip().lower() == "whatsapp":
        return str(origin.get("address", "")).lstrip("+").strip()
    return str(media_to or "").lstrip("+").strip()


# What a handheld device (surface "device") can show or play: pictures and
# audio — no documents.
_DEVICE_IMAGE_EXT = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_DEVICE_AUDIO_EXT = frozenset({".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wav", ".flac"})
_LINK_MAX_FILES = 10  # files one turn hands back to a connected system


async def _send_device_media(
    send: Any, agent: Any, turn_start_idx: int, reply: str, started_at: float,
    *, link: bool = False,
) -> None:
    """After a turn that came from a handheld device: name the pictures and
    audio it made, so Flight Deck fetches them (``/api/media``) and shows or
    plays them there. A connected system's turn (*link*, an agent link) names
    every file the turn made for it — documents too, ``kind`` "file" (Flight
    Deck fetches those with ``/api/files/download``). Never raises."""
    from captain_claw.tools.whatsapp_send_file import collect_turn_media

    try:
        paths = await collect_turn_media(
            agent, turn_start_idx, reply, started_at,
            nameable=None if link else set(_DEVICE_IMAGE_EXT | _DEVICE_AUDIO_EXT))
        items = []
        for path in paths:
            ext = path.suffix.lower()
            kind = ("image" if ext in _DEVICE_IMAGE_EXT else "audio" if ext in _DEVICE_AUDIO_EXT
                    else "file" if link else "")
            if kind:
                items.append({"path": str(path), "name": path.name, "kind": kind})
        if items:
            send({
                "type": "turn_media", "items": items[:_LINK_MAX_FILES if link else 6],
                "timestamp": datetime.now(UTC).isoformat(),
            })
    except Exception as exc:
        log.warning("Device media listing failed", error=str(exc))


# Tool outputs that already put a card in the web chat as the turn ran
# (web_server's tool-output callbacks): pictures, and the pages write and
# visualize made.
_CARDED_IMAGE_TOOLS = ("image_gen", "image_manipulation", "visualize", "termux", "browser")
_WRITTEN_PAGE_RE = re.compile(r"to\s+(\S+\.(?:html|htm|svg))")
_VISUALIZE_PAGE_RE = re.compile(r"^HTML:\s*(\S+\.html?)\s*$", re.M)
_CARD_IMAGE_EXT = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
_CARD_PAGE_EXT = frozenset({".html", ".htm", ".svg"})


def _carded_this_turn(messages: list[dict], base: Path | None) -> set[str]:
    """Resolved paths of the files the turn's tool outputs already showed in
    the web chat (relative ones are read against the agent's runtime base)."""
    from captain_claw.platform_adapter import (
        extract_image_paths_from_tool_output,
        given_mac_pictures,
    )

    raw: list[str] = []
    for msg in messages:
        if str(msg.get("role", "")) != "tool":
            continue
        tool = str(msg.get("tool_name", "")).strip().lower()
        content = str(msg.get("content", "") or "")
        if content.strip().lower().startswith("error"):
            continue
        if tool in _CARDED_IMAGE_TOOLS:
            raw.extend(str(p) for p in extract_image_paths_from_tool_output(content))
        elif tool == "mac":      # a picture of their Mac taken for the person (shot with send=true)
            raw.extend(str(p) for p in given_mac_pictures(content))
        if tool == "write":
            m = _WRITTEN_PAGE_RE.search(content)
            if m:
                raw.append(m.group(1).strip())
        elif tool == "visualize":
            raw.extend(m.group(1) for m in _VISUALIZE_PAGE_RE.finditer(content))
    return {_resolved(path, base) for path in raw}


def _resolved(path: Any, base: Path | None) -> str:
    p = Path(str(path))
    if not p.is_absolute() and base is not None:
        p = base / p
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


def file_card_frame(path: Path, *, shown_as: str = "") -> dict[str, Any]:
    """The web chat's card for a file a turn made: a picture, a page, or any
    other file (``role`` "file", with its name and size). ``content`` is the
    path on the agent — the client opens it through the file routes and shows
    only the name — or *shown_as*: a file in the shared folders goes as
    ``vfs:<folder>/<path>``, which Flight Deck opens through its folder
    routes."""
    ext = path.suffix.lower()
    role = "image" if ext in _CARD_IMAGE_EXT else "html_file" if ext in _CARD_PAGE_EXT else "file"
    frame: dict[str, Any] = {
        "type": "chat_message", "role": role, "content": shown_as or str(path),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    if role == "file":
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        frame.update({"name": path.name, "size": size})
    return frame


async def _send_reply_images(
    send: Any, agent: Any, turn_start_idx: int, reply: str, started_at: float,
    *, own_session_only: bool = False,
) -> None:
    """After the reply: show in the web chat the pictures it hands the person
    that no tool output put there already (:mod:`captain_claw.reply_images`
    finds them; Jev decides when the reply names no file), then a card for
    every other file the turn made in ``saved/`` — by a script, a shell
    command, the docx/xlsx/pdf tools — so the person can open or download
    it instead of reading a server path, and for every file in the shared
    folders (``vfs:``) it wrote, or named and changed. *own_session_only*: a
    member's or a public session's turn sees only its session's folders, and
    gets no shared-folder cards. Never raises."""
    from captain_claw import reply_images
    from captain_claw import turn_deliverables as _deliverables
    from captain_claw.platform_adapter import effective_turn_start_idx

    try:
        session = getattr(agent, "session", None)
        start = effective_turn_start_idx(agent, turn_start_idx)
        root = _deliverables.saved_root_of(agent)
        base = root.parent if root is not None else None
        # Read before the first await: the next turn may start meanwhile.
        turn_messages = list(session.messages[start:]) if session is not None else []
        shown = _carded_this_turn(turn_messages, base)
        for path in await reply_images.find(agent, reply, turn_start_idx, started_at):
            key = _resolved(path, base)
            if key not in shown:
                shown.add(key)
                send({"type": "chat_message", "role": "image", "content": str(path),
                      "timestamp": datetime.now(UTC).isoformat()})
        made = await asyncio.to_thread(
            _deliverables.new_files_this_turn, agent, started_at,
            own_session_only=own_session_only)
        # …and the documents a tool said it made, tmp/ included (a bare file
        # name lands in saved/tmp/<session>/, which the scan above skips).
        slug = ""
        if own_session_only:
            try:
                slug = str(agent._current_session_slug() or "")
            except Exception:
                slug = ""
        if root is not None and (slug or not own_session_only):
            made = [*made, *await asyncio.to_thread(
                _deliverables.tool_made_files, turn_messages, root, started_at, session_slug=slug)]
        for path in made:
            key = _resolved(path, base)
            if key in shown:
                continue
            shown.add(key)
            send(file_card_frame(path))
        # …and the files it wrote in the shared folders, which Flight Deck
        # serves itself. The owner's turns only: a member's folders are their
        # own, and a visitor has none.
        if not own_session_only:
            for shown_as, path in await asyncio.to_thread(
                    _deliverables.vfs_files_this_turn, turn_messages, reply, started_at):
                key = _resolved(path, base)
                if key in shown:
                    continue
                shown.add(key)
                send(file_card_frame(path, shown_as=shown_as))
    except Exception as exc:
        log.warning("Reply pictures and file cards not shown", error=str(exc))


def automation_lane_for(server: Any, automation: Any, lane: str, is_public: bool) -> str:
    """The lane an automated turn on the main chat moves to ("" = it stays)."""
    if automation is None or is_public or lane != server.LANE_MAIN:
        return ""
    if getattr(automation, "kind", "") not in REROUTED_AUTOMATION_KINDS:
        return ""
    import os

    from captain_claw.agent_reasoning_mixin import _is_fd_spawned_worker

    if _is_fd_spawned_worker() or str(os.environ.get("CLAW_BEING_WORKER", "")).strip().lower() in (
            "1", "true", "yes"):
        return ""
    target = server.normalize_lane(get_config().session.automation_lane or "")
    return "" if target == server.LANE_MAIN else target


_AUTOMATION_WAIT_TICKS = 1200          # x 0.5 s: how long automation queues for its lane
_MIRROR_WAIT_TICKS = 900               # x 1 s: how long a result waits for lane A to idle
PENDING_RESULTS_KEY = "automation_results"
_PENDING_RESULTS_KEPT = 20


def _borrow_socket(server: Any, ws: Any, lane: str) -> None:
    """Move *ws* from its own lane to *lane* until ``_return_socket``."""
    if ws is None or getattr(ws, "_claw_borrowed_lane", None):
        return
    home = server.normalize_lane(getattr(ws, "_lane", ""))
    server._lane_sockets.get(home, set()).discard(ws)
    server._lane_sockets.setdefault(lane, set()).add(ws)
    ws._claw_home_lane = home
    ws._claw_borrowed_lane = lane
    ws._lane = lane


def _return_socket(server: Any, ws: Any, lane: str) -> None:
    """Send a borrowed socket back to its own lane."""
    if ws is None or getattr(ws, "_claw_borrowed_lane", None) != lane:
        return
    server._lane_sockets.get(lane, set()).discard(ws)
    home = getattr(ws, "_claw_home_lane", server.LANE_MAIN)
    ws._lane = home
    ws._claw_borrowed_lane = None
    if not getattr(ws, "closed", False):
        server._lane_sockets.setdefault(home, set()).add(ws)


# The main agent's state an automated turn needs: who it is in the fleet,
# its instructions and peers, and where its chats are (WhatsApp, origin).
_SHARED_AGENT_ATTRS = ("_fleet_identity", "_fleet_instructions", "_peer_agents", "_fd_url")
_SHARED_SESSION_KEYS = ("whatsapp_waid", "origin", "peer_agents", "fleet_identity",
                        "fleet_instructions", "fd_url", "model_selection")


def _sync_automation_agent(server: Any, agent: Any) -> None:
    """Bring the automation lane's agent up to the main agent's state before
    a turn: fleet identity, instructions, peers, chat origin, memory, and the
    model it runs on."""
    import copy

    main = getattr(server, "agent", None)
    if main is None or agent is main:
        return
    for attr in _SHARED_AGENT_ATTRS:
        if hasattr(main, attr):
            setattr(agent, attr, getattr(main, attr))
    src = getattr(getattr(main, "session", None), "metadata", None)
    dst = getattr(getattr(agent, "session", None), "metadata", None)
    if isinstance(src, dict) and isinstance(dst, dict):
        for key in _SHARED_SESSION_KEYS:
            if key in src:
                dst[key] = src[key]
    if getattr(agent, "memory", None) is None and getattr(main, "memory", None) is not None:
        agent.memory = main.memory
    base, mine = getattr(main, "provider", None), getattr(agent, "provider", None)
    if base is not None and (getattr(base, "provider", None), getattr(base, "model", None)) != (
            getattr(mine, "provider", None), getattr(mine, "model", None)):
        try:
            agent.provider = copy.copy(base)
        except Exception:
            agent.provider = base


# ── Scheduled tasks: one agent session per task ──────────────────────
#
# A Flight Deck scheduled task (``automation.task`` on its frame) runs on the
# automation lane's agent, but in the task's OWN session — found by the id
# Flight Deck learned from its last run, else by name, else created — and the
# lane goes back to its own session when the turn ends. So each task's runs
# read as one conversation (searchable like any session, resumable in chat)
# and the agent sees what it said last time.
#
# A connected system (an agent link, automation kind "link") rides the same
# marker with ``link: true``: each link talks in a session of its own.

_TASK_ID_MAX = 64


def task_marker(raw: Any) -> dict | None:
    """``automation.task`` from a frame, cleaned: ``{id, name, session_id,
    mirror}`` (and ``link`` for an agent link's), or None when it names no
    task."""
    if not isinstance(raw, dict):
        return None
    tid = re.sub(r"[^A-Za-z0-9_-]", "", str(raw.get("id") or ""))[:_TASK_ID_MAX]
    if not tid:
        return None
    name = " ".join(str(raw.get("name") or "").split())[:80] or "Scheduled task"
    return {
        "id": tid, "name": name,
        "session_id": str(raw.get("session_id") or "").strip()[:128],
        "mirror": raw.get("mirror") is not False,
        **({"link": True} if raw.get("link") is True else {}),
        **({"board": True} if raw.get("board") is True else {}),
    }


def task_session_name(task: dict) -> str:
    return f"{'🔗' if task.get('link') else '📋' if task.get('board') else '⏰'} {task['name']}"


def _live_session(server: Any, session_id: str) -> Any:
    """The Session object a live agent of this process has open with
    *session_id* (main, a lane, a public or member instance), or None."""
    holders = [getattr(server, "agent", None)]
    for pool in ("_lane_agents", "_public_agents", "_speaker_agents"):
        holders.extend((getattr(server, pool, None) or {}).values())
    for holder in holders:
        session = getattr(holder, "session", None)
        if session is not None and getattr(session, "id", None) == session_id:
            return session
    return None


async def _task_session(server: Any, agent: Any, task: dict) -> Any:
    """The task's session: its known one, else the newest of its name, else a
    new one. Only a session marked as this task's is adopted (never someone
    else's session that happens to share the id or name, never a member's)."""
    from captain_claw.speaker import is_member_session

    sm = agent.session_manager

    def _ours(session: Any) -> bool:
        meta = getattr(session, "metadata", None) or {}
        return (session is not None and meta.get("scheduled_task") == task["id"]
                and not is_member_session(session))

    session = None
    if task["session_id"]:
        # Open elsewhere right now (the user reading it in chat): share that
        # very object, so neither agent's save clobbers the other's turns.
        session = _live_session(server, task["session_id"]) or await sm.load_session(task["session_id"])
        if not _ours(session):
            session = None
    name = task_session_name(task)
    if session is None:
        by_name = await sm.load_session_by_name(name)
        if _ours(by_name):
            session = _live_session(server, by_name.id) or by_name
    if session is None:
        return await sm.create_session(name=name, metadata={
            "scheduled_task": task["id"], "title": name,
        })
    if session.name != name:  # the task was renamed
        session.name = name
        session.metadata["title"] = name
    return session


async def enter_task_session(server: Any, agent: Any, task: dict) -> Any:
    """Put *agent* on the task's session for this turn. Returns the session to
    go back to afterwards, or None when there is nothing to undo."""
    try:
        session = await _task_session(server, agent, task)
    except Exception as exc:
        log.warning("Scheduled task session unavailable — running on the lane's own",
                    task=task.get("id"), error=str(exc))
        return None
    previous = getattr(agent, "session", None)
    if session is previous:
        return None
    agent.session = session
    agent.refresh_session_runtime_flags()
    return previous if previous is not None else False


async def leave_task_session(agent: Any, previous: Any, discard: bool = False) -> None:
    """Save the task's session — or, *discard*, delete it (an onboarding
    exam's question keeps nothing) — and put *agent* back on *previous*."""
    if previous is None:
        return
    try:
        if discard:
            await agent.session_manager.delete_session(agent.session.id)
        else:
            await agent.session_manager.save_session(agent.session)
    except Exception as exc:
        log.warning("Could not save a scheduled task's session", error=str(exc), discard=discard)
    if previous is not False:
        agent.session = previous
        agent.refresh_session_runtime_flags()


async def _mirror_automation_result(
    server: Any, ws: Any, automation: Any, reply: str, lane: str, *, fd_delivers: bool = False,
    task: dict | None = None,
) -> None:
    """Bring an automated turn's result into the main chat (and the channels
    bound to it) once lane A is idle: shown live, and kept in the main
    session so a follow-up there has it as context. While lane A is busy the
    result waits in the session's metadata; the next lane-A turn takes it in
    first if it is still waiting then. ``fd_delivers``: Flight Deck sends the
    result out itself, so the chat bridges show it but don't relay it."""
    text = str(reply or "").strip()
    main = getattr(server, "agent", None)
    session = getattr(main, "session", None)
    if not text or session is None:
        return
    label = mail_authority.KIND_LABELS.get(getattr(automation, "kind", ""), "automated turn")
    label = label[:1].upper() + label[1:]
    if task:
        label = f'Scheduled task "{task["name"]}"'
    await _queue_result(server, ws, label, lane, text, fd_delivers=fd_delivers, task=task)


LINE_LANE = "Line"


async def mirror_line_item(server: Any, title: str, body: str, *, fd_delivers: bool = False) -> None:
    """An item from the owner's Line, sent by Flight Deck to the one agent the
    owner picked for it: into the main chat as a result card, kept as a lane
    note — context the model reads as someone else's, never a turn."""
    title = " ".join(str(title or "").replace("[", "(").replace("]", ")").split())[:200]
    text = str(body or "").strip() or title
    if not title or getattr(getattr(server, "agent", None), "session", None) is None:
        return
    await _queue_result(server, None, f"Line · {title}", LINE_LANE, text, fd_delivers=fd_delivers)


async def _queue_result(
    server: Any, ws: Any, label: str, lane: str, text: str, *, fd_delivers: bool = False,
    task: dict | None = None,
) -> None:
    """Keep a result for the main chat and show it once lane A is idle."""
    session = server.agent.session
    pending = session.metadata.setdefault(PENDING_RESULTS_KEY, [])
    pending.append({"label": label, "lane": lane, "text": text,
                    "at": datetime.now(UTC).isoformat(),
                    **({"fd_delivers": True} if fd_delivers else {}),
                    **({"task": {k: task[k] for k in ("id", "name", "session_id", "board") if k in task}} if task else {})})
    del pending[: max(0, len(pending) - _PENDING_RESULTS_KEPT)]
    for _ in range(_MIRROR_WAIT_TICKS):
        if not server._busy:
            break
        await asyncio.sleep(1)
    await flush_automation_results(server, exclude=ws)


async def flush_automation_results(server: Any, exclude: Any = None) -> int:
    """Move results waiting in the main session's metadata into the session
    (and show them live), if lane A is idle. Returns how many moved."""
    main = getattr(server, "agent", None)
    session = getattr(main, "session", None)
    if session is None or server._busy or not isinstance(session.metadata, dict):
        return 0
    pending = session.metadata.pop(PENDING_RESULTS_KEY, None) or []
    for item in pending:
        text = str(item.get("text") or "")
        task = item.get("task") if isinstance(item.get("task"), dict) else None
        label = item.get("label") or "Automated turn"
        server._broadcast({
            "type": "chat_message", "role": "assistant", "content": text,
            "timestamp": item.get("at") or datetime.now(UTC).isoformat(),
            "automation_lane": item.get("lane") or "",
            # What ran it, as a person reads it: the chat shows the result as
            # an automatic one ("Autonomous Work") rather than a reply.
            "automation_label": label,
            **({"fd_delivers": True} if item.get("fd_delivers") else {}),
            # A scheduled task's result: the chat labels it and links the task.
            **({"task": task} if task else {}),
        }, exclude=exclude)
        where = (f"ran in its own session \"{task_session_name(task)}\"" if task
                 else f"from the {item.get('lane') or 'automation'} lane")
        session.add_message(
            "assistant", f"[{label} — {where}]\n{text}",
            origin="system_note", origin_detail="automation_result",
        )
        # A replay shows it as the live frame did: the result, labelled.
        session.messages[-1]["automation_label"] = label
        if task:
            session.messages[-1]["task"] = task
    if pending:
        try:
            await main.session_manager.save_session(session)
        except Exception as exc:
            log.debug("Could not save the mirrored automation results", error=str(exc))
    return len(pending)


# ── Attachment prefix ────────────────────────────────────────────────
# The lines ahead of the user's message that name what came with it. The
# ``[Attached image: …]`` / ``[Attached file: …]`` format is matched
# elsewhere (Ollama inlining, retrieval noise, eco intent) — keep it.

_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")
_TEXT_EXTS = frozenset({
    ".csv", ".tsv", ".txt", ".md", ".json", ".xml", ".html", ".htm",
    ".ics", ".vcf", ".log", ".yaml", ".yml", ".rtf",
})
_AUDIO_EXTS = frozenset({
    ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".amr", ".wav", ".weba", ".flac",
})
# What a reader tool from google_drive._READER_BY_SUFFIX opens, for the hint.
_READER_KINDS = {
    "pdf_extract": "PDF document", "docx_extract": "Word document",
    "xlsx_extract": "spreadsheet", "pptx_extract": "presentation",
    "image_vision": "image",
}
_NO_READER = ("no built-in reader — convert it with shell if a converter such as "
              "libreoffice is installed, otherwise tell the user plainly what you can't open")
# Bidi embedding/override/isolate marks: they reorder how a note reads.
_BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f")
_MAX_NOTE_CHARS = 4000


class AttachmentPrefix(NamedTuple):
    lines: list[str]        # every line, in prompt order
    base_lines: list[str]   # only the [Attached …] lines and the image/video guidance
    videos: list[str]       # attached videos (analyzed server-side before the turn)


def sanitize_attachment_note(note: Any) -> str:
    """One line of a bridge's note: control characters and line/paragraph
    separators become spaces, bidi marks go, whitespace collapses. Square
    brackets turn into parentheses so a note can't pass for an
    ``[Attached image: …]`` marker (Ollama inlines those) or a context block."""
    text = "".join(
        " " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c
        for c in str(note or "") if c not in _BIDI_CONTROLS
    )
    text = " ".join(text.replace("[", "(").replace("]", ")").split())
    if len(text) > _MAX_NOTE_CHARS:
        text = text[: _MAX_NOTE_CHARS - 12].rstrip() + " (truncated)"
    return text


_MAX_CONTEXT_NOTES = 4


def context_note_lines(notes: list[str] | None) -> list[str]:
    """``[Context: …]`` lines for a turn's context notes (a device's
    readings), sanitised like attachment notes; at most a few."""
    lines = [f"[Context: {n}]" for n in map(sanitize_attachment_note, notes or ()) if n]
    return lines[:_MAX_CONTEXT_NOTES]


def _transcription_usable() -> bool:
    """Whether this agent can transcribe a recording (the ``audio`` tool shows)."""
    try:
        from captain_claw import soniox_client

        return soniox_client.soniox_usable()
    except Exception:
        return False


def attachment_reader_hint(path: str) -> str | None:
    """``(<name>: <kind> — open it with <tool>.)`` for an attached data file;
    None for a video (analyzed automatically). A weak model otherwise gets a
    bare ``[Attached file: ….xlsx]`` and no idea which tool opens it."""
    raw = str(path or "").rstrip("/\\")
    name = os.path.basename(raw) or raw
    ext = os.path.splitext(name)[1].lower()
    if ext in _VIDEO_EXTS:
        return None
    try:
        is_dir = os.path.isdir(raw)
    except (OSError, ValueError):
        is_dir = False
    from captain_claw.tools.google_drive import _READER_BY_SUFFIX

    if is_dir:
        desc = "folder — list it with glob"
    elif ext == ".zip":
        desc = "archive — list or extract it with shell (unzip -l / unzip)"
    elif ext in _AUDIO_EXTS:
        desc = ("audio recording — transcribe it with the audio tool (action='transcribe') "
                "when its content matters" if _transcription_usable() else
                "audio recording — there is no transcription tool; use any transcript "
                "in the notes, otherwise tell the user plainly")
    elif ext in _READER_BY_SUFFIX:
        reader = _READER_BY_SUFFIX[ext]
        verb = "view" if reader == "image_vision" else "open"
        desc = f"{_READER_KINDS.get(reader, 'file')} — {verb} it with {reader}"
    elif ext in _TEXT_EXTS:
        desc = "text file — open it with read"
    else:
        desc = _NO_READER
    return f"({name}: {desc}.)"


def build_attachment_prefix(
    images: list[str],
    files: list[str],
    notes: list[str] | None = None,
    *,
    sees_inline: bool = False,
) -> AttachmentPrefix:
    """The attachment lines of a turn — pure, apart from telling an extracted
    zip's folder from a file.

    Order: the bridge's notes and one reader hint per data file first, then
    the ``[Attached …]`` lines and the image/video guidance (``base_lines``).
    Notes and hints are never the user's words, and a message with no text of
    its own binds ``base_lines`` + its default line for flows and the mail
    guard — which must be the END of the stored message (the mail guard finds
    the turn by suffix), so notes and hints go before it.
    """
    images = [str(p) for p in images]
    files = [str(p) for p in files]
    attached = [f"[Attached image: {p}]" for p in images]
    attached += [f"[Attached file: {p}]" for p in files]
    note_lines = [f"[Attachment note: {n}]" for n in map(sanitize_attachment_note, notes or ()) if n]
    videos = [p for p in files if p.lower().endswith(_VIDEO_EXTS)]

    guidance: list[str] = []
    # Image guidance is capability-aware. Ollama-backed agents receive the image
    # INLINE (see _convert_messages_for_ollama) — i.e. they can SEE it directly,
    # so telling them to call image_vision makes them flail on a tool they may
    # not even have. Other providers get the description injected server-side.
    # Both are about the image(s) only: a weak model applies "no tool" to the
    # whole turn, and a file beside the image still needs its reader.
    if images:
        _this_msg_only = (
            " Describe the image attached in THIS message only — do NOT reuse earlier "
            "images or remembered/previous descriptions from the conversation."
        )
        if sees_inline:
            guidance.append(
                "(The image(s) above are attached and you can SEE them directly — "
                "describe/analyze them from what you see. For the image(s), do NOT call "
                "image_vision, do NOT delegate, and do NOT use read; just look and answer."
                + _this_msg_only + ")"
            )
        else:
            # Auto-analyze server-side (a vision model or a multimodal peer) and inject
            # the description — the image mirror of the video path (_prefix_image_analysis
            # in _run_agent). The model no longer has to pick the right tool: it kept
            # grabbing the always-on `cv` tool and returning pixel stats instead of a
            # description. Now the answer is already in the turn.
            guidance.append(
                "(An automatic visual description of the image(s) — including any visible "
                "text — is included below. Answer the user from it; you usually need no tool "
                "for the image(s). Only call image_ocr if the user needs exact/complete text "
                "extraction from an image, or cv for a pixel task they explicitly asked for "
                "(QR, blur, diff)." + _this_msg_only + ")"
            )
    # Video is analyzed deterministically server-side (see _run_agent) and the
    # analysis is injected into this turn — so we do NOT ask the model to call
    # video_vision or (worse) write its own extraction script.
    if videos:
        guidance.append(
            "(The attached video(s) are being analyzed automatically — frames + audio "
            "transcript — and the analysis is included in this message. Use it to answer; "
            "do NOT call video_vision yourself and do NOT write any extraction script.)"
        )
    hints = [h for h in map(attachment_reader_hint, files) if h]
    return AttachmentPrefix(
        lines=note_lines + hints + attached + guidance,
        base_lines=attached + guidance,
        videos=videos,
    )


# The client_msg_id of the WebSocket frame being handled (set by ws_handler
# for every frame), so a turn started by a route that doesn't pass it on —
# /code, /publish, /orchestrate, plan-auto — still echoes it.
_FRAME_CLIENT_MSG_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "frame_client_msg_id", default="")


def set_frame_client_msg_id(client_msg_id: str) -> None:
    _FRAME_CLIENT_MSG_ID.set(client_msg_id)


def busy_refusal_fields(client_msg_id: str = "") -> dict[str, Any]:
    """Fields a busy refusal carries: ``retryable`` and the refused frame's
    ``client_msg_id`` when it had one — a bridge (WhatsApp) re-sends exactly
    that turn instead of guessing which of its frames was refused."""
    out: dict[str, Any] = {"retryable": True}
    client_msg_id = client_msg_id or _FRAME_CLIENT_MSG_ID.get()
    if client_msg_id:
        out["client_msg_id"] = client_msg_id
    return out


def fd_still_delivers(fd_delivers: bool, automation: Any, ws: Any) -> bool:
    """Does Flight Deck still deliver this automated turn's result itself? Only
    while it is listening: once it gave up waiting (its socket closed — a job
    capture or a nudge collector timed out) nothing else will send it, so the
    chat bridges must."""
    return bool(fd_delivers and automation is not None and not getattr(ws, "closed", False))


def accepted_fields(client_msg_id: str = "") -> dict[str, Any]:
    """The turn-start ``thinking`` names the frame it accepted, so a bridge
    sending turns one at a time knows this one is taken."""
    client_msg_id = client_msg_id or _FRAME_CLIENT_MSG_ID.get()
    return {"client_msg_id": client_msg_id} if client_msg_id else {}


def turn_via(surface: str | None, ws: Any, whatsapp_waid: str = "", origin: Any = None) -> str:
    """Where a turn came from, as the clients on the lane see it: the frame's
    surface ("device", "glasses" …), "whatsapp" for the WhatsApp bridge,
    else "web"."""
    via = str(surface or getattr(ws, "_claw_surface", None) or "").strip().lower()
    if not via:
        kind = str((origin or {}).get("kind", "") or "").strip().lower() if isinstance(origin, dict) else ""
        if whatsapp_waid or kind == "whatsapp":
            via = "whatsapp"
    return via or "web"


def user_turn_frame(
    content: str, via: str, client_msg_id: str = "", source: str = "", source_label: str = "",
) -> dict[str, Any]:
    """The user turn as every client on the lane sees it. ``via`` names the
    surface it came from and ``client_msg_id`` the frame, so a web tab can
    tell its own echo (dropped) from another surface's turn (kept, labelled
    "via WhatsApp", "via stick"); ``source`` / ``source_label`` say where it
    was sent from more closely (``turn_source``: the app, which device)."""
    return {
        "type": "chat_message", "role": "user",
        "content": content,
        "timestamp": datetime.now(UTC).isoformat(),
        "via": via,
        **({"source": source} if source else {}),
        **({"source_label": source_label} if source_label else {}),
        **accepted_fields(client_msg_id),
    }


async def handle_chat(
    server: WebServer,
    ws: web.WebSocketResponse,
    content: str,
    *,
    image_path: str | None = None,
    file_path: str | None = None,
    image_paths: list[str] | None = None,
    file_paths: list[str] | None = None,
    attachment_notes: list[str] | None = None,
    context_notes: list[str] | None = None,
    rewind_to: str | None = None,
    whatsapp_waid: str | None = None,
    origin: dict | None = None,
    surface: str | None = None,
    no_flow: bool = False,
    deny_tools: list[str] | None = None,
    no_tools: bool = False,
    no_broadcast: bool = False,
    no_next_steps: bool = False,
    no_rephrase: bool = False,
    automation: mail_authority.Authority | None = None,
    speaker_turn: str | None = None,
    speaker_grant: str | None = None,
    whatsapp_media_to: str | None = None,
    client_msg_id: str = "",
    fd_delivers: bool = False,
    task: dict | None = None,
    source: str | None = None,
    source_label: str | None = None,
) -> bool:
    """Process a chat message through the agent.

    The actual work is launched as a background asyncio task so that the
    WebSocket read-loop stays free to process incoming messages (most
    importantly ``cancel`` signals) while the agent is running.

    If *rewind_to* is an ISO-8601 timestamp string (from Computer history
    branching), the session's message list is truncated to only include
    messages whose timestamp is ≤ that value before the new message is
    processed.  This lets the user "fork" from an earlier point in the
    conversation.

    Returns True iff the ``_run_agent`` task was launched (it then owns the
    turn's final ``ready`` frame). Every early return is False and emits no
    ready frame — on a shared-agent member socket the speaker gate owns it.
    Existing callers ignore the return value.

    *automation* (an automated turn's :class:`mail_authority.Authority`, from
    the frame's ``automation`` marker) is bound for the turn; ``None`` is a
    human turn. A member's turn ignores it.

    *attachment_notes* are lines a bridge wrote about the attachments (a
    voice note's length, a file it couldn't fetch, …). Each is sanitised to
    one line and shown after the ``[Attached …]`` lines; they never count as
    the user's words (task naming, flows and the mail guard don't see them).

    *context_notes* are lines a bridge wrote about where the message came
    from (a handheld device's battery and sensor readings when it sent the
    turn). They open the turn as ``[Context: …]`` lines and, like the notes,
    never count as the user's words.

    *task* (a Flight Deck scheduled task, :func:`task_marker`) runs the
    rerouted turn in the task's own session (see :func:`enter_task_session`).

    *source* / *source_label* are what the frame says of where it was sent
    from (the device bridge, the app); :func:`turn_source.for_frame` settles
    the turn's source from them, its automation kind and its surface.
    """
    from captain_claw.card_scrub import scrub_user_text
    from captain_claw.speaker import speaker_error, speaker_key_of

    # Card numbers / CVVs never go further — not to the echo, task naming,
    # flows or the agent (card_scrub; Captain never needs them).
    content = scrub_user_text(content)
    speaker_key = speaker_key_of(ws)
    if not server.agent:
        await server._send(ws, speaker_error("invalid", "Agent not initialized")
                           if speaker_key is not None
                           else {"type": "error", "message": "Agent not initialized"})
        return False

    # ── Shared-agent member: own instance, own busy flag, own sockets ──
    # Handled entirely apart from the owner path below, so a member turn
    # never reads WhatsApp/origin stamping, attachments or flows.
    if speaker_key is not None:
        return await _handle_speaker_chat(
            server, ws, content, speaker_key,
            rewind_to=rewind_to,
            no_next_steps=no_next_steps,
            no_rephrase=no_rephrase,
            speaker_turn=speaker_turn or "",
            speaker_grant=speaker_grant or "",
        )

    # ── Resolve the agent to use ─────────────────────────────────
    public_session_id: str | None = getattr(ws, "_public_session_id", None)
    is_public = bool(public_session_id)
    # Lane A is the main agent, so `lane` only changes anything for B, C, …
    lane = server.normalize_lane(getattr(ws, "_lane", ""))
    # An automated turn from Flight Deck runs on the automation lane's own
    # session, not in the main chat (results meant for the user are mirrored
    # back when it ends).
    rerouted = automation_lane_for(server, automation, lane, is_public)
    if rerouted:
        lane = rerouted
        no_next_steps = True
    # An onboarding exam's question (exam_turn): read-only, keeping nothing,
    # on the exam lane in a session of its own that goes when it ends.
    exam = automation is not None and getattr(automation, "kind", "") == exam_turn.KIND and not is_public

    if is_public:
        # Per-session agent for public users — no global busy check.
        # Each public session has its own agent so multiple users can
        # chat concurrently.
        try:
            agent = await server._get_public_agent(public_session_id)
        except Exception as e:
            await server._send(ws, {"type": "error", "message": f"Session error: {e}"})
            return False
        # Check if this specific agent is busy.
        if getattr(agent, "_public_busy", False):
            await server._send(ws, {
                "type": "error",
                "message": "Your session is busy processing. Please wait.",
                **busy_refusal_fields(client_msg_id),
            })
            return False
        # Register the WS for this session so callbacks can reach it.
        server._public_active_ws[public_session_id] = ws
    elif lane != server.LANE_MAIN:
        # A parallel lane: its own agent, its own busy flag, its own sockets.
        # Runs concurrently with lane A and every other lane.
        try:
            agent = await server._get_lane_agent(lane)
        except Exception as e:
            await server._send(ws, {"type": "error", "message": f"Lane error: {e}"})
            return False
        if rerouted or exam:
            # Automation waits its turn on the automation lane rather than
            # bouncing: a "busy" reply would leave its caller listening to
            # lane A.
            for _ in range(_AUTOMATION_WAIT_TICKS):
                if not getattr(agent, "_lane_busy", False):
                    break
                await asyncio.sleep(0.5)
        if getattr(agent, "_lane_busy", False):
            await server._send(ws, {
                "type": "error",
                "message": f"Lane {lane} is busy processing another request. Please wait.",
                **busy_refusal_fields(client_msg_id),
            })
            return False
        # Claimed now, not when the turn task starts: a second frame arriving
        # in between must see the lane taken.
        agent._lane_busy = True  # type: ignore[attr-defined]
        if (rerouted or exam) and task:
            task = {**task, "previous": await enter_task_session(server, agent, task)}
        if rerouted:
            _sync_automation_agent(server, agent)
    else:
        # Admin / normal mode — use the main shared agent (lane A).
        if server._busy:
            await server._send(ws, {
                "type": "error",
                "message": "Agent is busy processing another request. Please wait.",
                **busy_refusal_fields(client_msg_id),
            })
            return False
        agent = server.agent
        # Automation results still waiting go in ahead of this turn.
        if isinstance(getattr(getattr(agent, "session", None), "metadata", None), dict) \
                and agent.session.metadata.get(PENDING_RESULTS_KEY):
            await flush_automation_results(server)

    # ── Remember the originating WhatsApp chat (if any) ──
    # Lets tools like whatsapp_send_file default to "the current chat".
    if whatsapp_waid and getattr(agent, "session", None) is not None:
        try:
            agent.session.metadata["whatsapp_waid"] = whatsapp_waid
        except Exception:
            pass

    # ── Stamp the durable origin so async/cron results can route back here ──
    # Explicit origin from the bridge wins; otherwise synthesize from the WAID.
    if getattr(agent, "session", None) is not None:
        try:
            from captain_claw.origin import (
                KIND_WHATSAPP,
                normalize_origin,
                set_session_origin,
            )
            norm = normalize_origin(origin)
            if norm:
                set_session_origin(agent.session, norm["kind"], norm["address"])
            elif whatsapp_waid:
                set_session_origin(agent.session, KIND_WHATSAPP, whatsapp_waid)
        except Exception:
            pass

    # ── History branching: rewind session to a prior point ──
    await _rewind_session(agent, rewind_to)

    # Build attachment prefix — supports single or multiple files.
    effective_content = content
    _all_images = [str(p) for p in ([image_path] if image_path else []) + list(image_paths or [])]
    _all_files = [str(p) for p in ([file_path] if file_path else []) + list(file_paths or [])]
    _sees_inline = agent_sees_attached_images(agent)
    _prefix = build_attachment_prefix(_all_images, _all_files, attachment_notes,
                                      sees_inline=_sees_inline)
    video_attachments: list[str] = list(_prefix.videos)  # auto-analyzed server-side before the turn
    # Non-inline images are auto-analyzed server-side (see _prefix_image_analysis).
    image_attachments: list[str] = [] if _sees_inline else list(_all_images)
    # What the person said — the text flows match and the mail guard reads. A
    # message with no text of its own falls back to the attachment lines as
    # before, never to the bridge's notes or the reader hints.
    user_words = content

    if _prefix.lines:
        _n_attached = len(_all_images) + len(_all_files)
        if _n_attached > 1:
            default_msg = "Please analyze these files."
        elif _all_images:
            default_msg = "Please analyze this image."
        elif _all_files:
            default_msg = "I've attached a file."
        else:  # only a note (e.g. something the bridge couldn't fetch)
            default_msg = "I've sent an attachment — see the note above."
        effective_content = "\n".join(_prefix.lines) + "\n" + (content or default_msg)
        if not content:
            user_words = "\n".join(_prefix.base_lines + [default_msg])
    _context = context_note_lines(context_notes)
    if _context:
        effective_content = "\n".join(_context) + "\n" + effective_content

    # A rerouted turn's caller (a lane-A socket) moves to the automation lane
    # for this turn: it gets every frame that lane sends (Flight Deck's
    # collectors read the reply, the tool activity and the final "ready"),
    # and none of lane A's, which runs freely meanwhile.
    if rerouted:
        _borrow_socket(server, ws, lane)

    # Where the message was sent from (turn_source): recorded on it, shown
    # beside it, and the key of the agent's reasoning effort for the turn.
    from captain_claw import turn_source as _turn_source

    _src_origin_kind = str((origin or {}).get("kind", "") or "").strip().lower() if isinstance(origin, dict) else ""
    _src = _turn_source.for_frame(
        frame_source=source,
        automation_kind=automation.kind if automation is not None else "",
        surface=surface or getattr(ws, "_claw_surface", None),
        whatsapp=bool(whatsapp_waid) or _src_origin_kind == "whatsapp",
        public=is_public,
    )
    _src_label = _turn_source.label_for(_src, source_label if _src == _turn_source.normalize(source) else "")

    # ── Send to the right targets ────────────────────────────────
    # For public users we send directly to their WS; for admin we
    # broadcast to all admin connections.
    if is_public or lane != server.LANE_MAIN:
        import json as _json_mod
        # A lane echoes to every socket watching it; a public session to the
        # one socket it owns.
        if is_public:
            def _send_msg(msg: dict) -> None:
                fire_and_forget_send(ws, _json_mod.dumps(msg, default=str))
        else:
            _send_msg = server._lane_send(lane)
        _send_msg({"type": "status", "status": "thinking", **accepted_fields(client_msg_id)})
        _send_msg(user_turn_frame(
            effective_content, turn_via(surface, ws, whatsapp_waid, origin), client_msg_id,
            _src, _src_label))
    else:
        server._busy = True
        server._broadcast({"type": "status", "status": "thinking", **accepted_fields(client_msg_id)})
        server._thinking_callback("Thinking\u2026", phase="reasoning")
        server._broadcast(user_turn_frame(
            effective_content, turn_via(surface, ws, whatsapp_waid, origin), client_msg_id,
            _src, _src_label))

    # ── Task naming (alongside the agent, or after it on a self-hosted model) ─
    if not hasattr(server, "_recent_prompts"):
        server._recent_prompts: list[str] = []

    # An exam's question names nothing, and isn't kept to name the user's next tasks by.
    naming_after = None if exam else _naming_after_turn(agent)
    naming_task = None if exam else _start_task_naming(
        agent, content, server._recent_prompts, after_turn=naming_after)
    if not exam:
        _remember_prompt(server._recent_prompts, content)

    # The surface this turn arrived on, recorded on its opening message
    # (a bridge's socket remembers it for frames routed here without one).
    surface = surface or getattr(ws, "_claw_surface", None)
    _origin_kind = str((origin or {}).get("kind", "") or "").strip().lower()
    if surface:
        turn_channel = surface
    elif whatsapp_waid or _origin_kind == "whatsapp":
        turn_channel = "whatsapp"
    elif is_public:
        turn_channel = "public"
    else:
        turn_channel = "web"

    # Launch the heavy work as a background task.
    task = asyncio.create_task(_run_agent(
        server, ws, agent, effective_content, naming_task,
        naming_after_turn=naming_after,
        person_words=content,
        is_public=is_public,
        turn_channel=turn_channel,
        turn_source=_src,
        turn_source_label=_src_label,
        lane=lane,
        public_session_id=public_session_id,
        video_attachments=video_attachments,
        image_attachments=image_attachments,
        no_flow=no_flow,
        deny_tools=deny_tools,
        no_tools=no_tools,
        no_broadcast=no_broadcast,
        no_next_steps=no_next_steps,
        no_rephrase=no_rephrase,
        automation=automation,
        fd_delivers=fd_delivers,
        rerouted=bool(rerouted),
        task=task if rerouted else None,
        reply_waid=_reply_waid(whatsapp_waid, origin, whatsapp_media_to if automation is not None else None),
        flow_text=user_words,
        flow_attach={
            "image_path": image_path or (image_paths[0] if image_paths else ""),
            "video_path": video_attachments[0] if video_attachments else "",
            "file_path": file_path or (file_paths[0] if file_paths else ""),
        },
        non_image_attached=bool(_all_files),
    ))

    if is_public or lane != server.LANE_MAIN:
        # Store per-session/per-lane so it isn't garbage-collected.
        agent._public_task = task  # type: ignore[attr-defined]
    else:
        server._active_task = task
    return True


async def _rewind_session(agent: Any, rewind_to: str | None) -> None:
    """History branching: truncate *agent*'s session to messages at or before
    *rewind_to* (an ISO-8601 timestamp) and persist it."""
    if not rewind_to or not agent.session:
        return
    session = agent.session
    before = len(session.messages)
    session.messages = [
        m for m in session.messages
        if (m.get("timestamp") or "") <= rewind_to
    ]
    after = len(session.messages)
    if before != after:
        log.info(
            "Session rewound for history branch",
            before=before, after=after, rewind_to=rewind_to,
        )
        try:
            from captain_claw.session import get_session_manager
            sm = get_session_manager()
            await sm.save_session(session)
        except Exception as e:
            log.warning("Failed to persist rewound session", error=str(e))


async def _naming_input(
    agent: Any, content: str, recent_prompts: list[str],
) -> tuple[str | None, list[str], Callable[[str], Awaitable[str]] | None]:
    """(message, earlier messages, restore) the namer may send the model.

    With the person's privacy gate covering the whole chat, the model never
    sees their words: the namer gets the message as the turn's model does
    (one shared call), earlier messages only as already anonymized, and the
    name comes back with the real values. A message that can't be
    anonymized gets no name (None) — never the raw text.
    """
    from captain_claw import anonymize_gate_client as _gate

    gate = await _gate.decision(agent)
    if gate is None or not gate.chat:
        return content, recent_prompts, None
    try:
        clean = await _gate.anonymize_user_text(gate, content)
    except Exception as e:  # noqa: BLE001 — the turn says why; the name just isn't there
        log.info("Task naming: skipped (privacy gate)", error_type=type(e).__name__)
        return None, [], None
    earlier = [hit for p in recent_prompts if (hit := _gate.known(p)) is not None]

    async def restore(name: str) -> str:
        return await _gate.restore_text(gate, name, "task-name")

    return clean, earlier, restore


def _naming_after_turn(agent: Any) -> asyncio.Event | None:
    """An event the turn sets when it's over, for naming it then — or None to
    name it alongside the turn. On a self-hosted model the naming call, sent
    just before the turn's first call, pushed the conversation out of the
    server's cache: that call read ~90k tokens again (~25 s) to name the task
    in six words. A cloud API caches per prompt, so there it runs alongside."""
    from captain_claw import side_calls

    return asyncio.Event() if side_calls.evicts_cache(getattr(agent, "provider", None)) else None


# Longest a deferred task name waits for its turn to end.
_NAMING_AFTER_TURN_MAX_S = 3600.0


def _start_task_naming(
    agent: Any, content: str, recent_prompts: list[str], *, speaker_grant: str | None = None,
    after_turn: asyncio.Event | None = None,
) -> asyncio.Task:
    """Name the task with a micro LLM call, concurrently with the turn.

    *recent_prompts* is read when the naming call runs (after the caller
    has recorded *content* in it), so continuations get their context.
    *speaker_grant* (a shared agent's member turn) makes the call the
    member's: their privacy gate, their vault. *after_turn* (see
    ``_naming_after_turn``): the call waits until the turn sets it, then puts
    the name on the usage rows the turn left unnamed.
    """
    turn_started = datetime.now(UTC).isoformat()
    _naming_model = getattr(agent.provider, "model", "")
    _naming_provider = getattr(agent.provider, "provider", "")
    if _naming_model and "/" not in _naming_model and _naming_provider:
        _naming_model = f"{_naming_provider}/{_naming_model}"
    _naming_api_key = getattr(agent.provider, "api_key", None)
    _naming_base_url = getattr(agent.provider, "base_url", None)
    _naming_extra_headers = getattr(agent.provider, "extra_headers", None)
    # Mark provider class so the namer can skip litellm entirely for
    # the ChatGPT/Codex OAuth path (no api_key, OAuth headers attached
    # only just-in-time inside complete()).
    _naming_provider_class = type(agent.provider).__name__

    log.info(
        "Task naming: setup",
        model=_naming_model,
        has_key=bool(_naming_api_key),
        key_prefix=(_naming_api_key[:8] + "...") if _naming_api_key else "none",
    )

    async def _name_and_store() -> None:
        # A headless FD worker (Basna/Vatra/Council/Code, or an Iskra being) has
        # no conversation to name — skip the extra, concurrent naming LLM call.
        from captain_claw.agent_reasoning_mixin import _is_fd_spawned_worker
        if _is_fd_spawned_worker() or _naming_provider_class == "ChatGPTResponsesProvider":
            agent._current_task_name = ""
            return
        if speaker_grant is not None:
            # This task's own context: the member it names the message for.
            from captain_claw import speaker as _speaker
            _speaker.bind(getattr(agent, "_speaker_principal", None))
            _speaker.bind_grant(speaker_grant)
        agent._current_task_name = ""
        sessions = [_session_slug(agent)]
        if after_turn is not None:
            try:
                await asyncio.wait_for(after_turn.wait(), timeout=_NAMING_AFTER_TURN_MAX_S)
            except asyncio.TimeoutError:
                return
        text, earlier, restore = await _naming_input(agent, content, recent_prompts)
        if text is None:
            return
        name = await _generate_task_name(
            text, earlier, _naming_model, _naming_api_key,
            _naming_base_url, _naming_extra_headers, restore,
        )
        if after_turn is None:
            agent._current_task_name = name
            return
        # Named after the turn: never set live (the next turn may be running
        # by now) — put it on the rows this turn and its after-jobs left unnamed.
        sessions.append(_session_slug(agent))
        manager = getattr(agent, "session_manager", None)
        if name and manager is not None and hasattr(manager, "name_unnamed_usage"):
            try:
                await manager.name_unnamed_usage(sessions, turn_started, name)
            except Exception as exc:  # noqa: BLE001 — a label, never a failed turn
                log.debug("Task naming: usage rows not named", error=str(exc))

    return asyncio.create_task(_name_and_store())


def _session_slug(agent: Any) -> str:
    """The session id usage rows are recorded under (``_current_session_slug``)."""
    try:
        return str(agent._current_session_slug() or "")
    except Exception:
        return ""


def _remember_prompt(recent_prompts: list[str], content: str) -> None:
    """Keep the last few non-continuation prompts for naming continuations."""
    if not _is_continuation(content):
        recent_prompts.append(content[:500])
        if len(recent_prompts) > _MAX_RECENT_PROMPTS:
            recent_prompts.pop(0)


async def _handle_speaker_chat(
    server: WebServer,
    ws: web.WebSocketResponse,
    content: str,
    speaker_key: tuple[str, str],
    *,
    rewind_to: str | None,
    no_next_steps: bool,
    no_rephrase: bool,
    speaker_turn: str,
    speaker_grant: str = "",
) -> bool:
    """A shared-agent member's chat turn on their own instance.

    Returns True iff ``_run_agent`` was launched (it then sends the single
    ``ready``/``turn_end`` frame). Busy/capacity/instance errors go out as
    ``error`` frames and return False — the speaker gate sends turn_end.
    Those early returns never touch ``agent._turn_grant``: a rejected
    second chat must not overwrite the running turn's grant.
    """
    from captain_claw import msg_origin as _msg_origin_mod
    from captain_claw import speaker as _speaker_mod
    from captain_claw.speaker import speaker_error
    from captain_claw.web_server import SpeakerCapacityError

    try:
        agent = await server._get_speaker_agent(ws._speaker_principal)
    except SpeakerCapacityError:
        await server._send(ws, speaker_error(
            "capacity", "This agent is at member capacity. Try again later.",
        ))
        return False
    except Exception as e:
        log.error("Speaker instance error", error=str(e))
        await server._send(ws, speaker_error(
            "invalid", "Couldn't open your conversation on this agent.",
        ))
        return False
    if getattr(agent, "_lane_busy", False):
        await server._send(ws, speaker_error(
            "busy", "Your previous message is still being answered.",
        ))
        return False
    # Claim the instance synchronously — no await between the check and the
    # claim, so a second frame (or a second tab) can't start a parallel turn
    # before the task below gets to run.
    agent._lane_busy = True  # type: ignore[attr-defined]
    try:
        main = server.agent
        agent._fleet_identity = getattr(main, "_fleet_identity", None)  # type: ignore[attr-defined]
        from captain_claw.speaker import instructions_for

        agent._fleet_instructions = instructions_for(agent, main)  # type: ignore[attr-defined]
        agent._fd_url = getattr(main, "_fd_url", "") or ""  # type: ignore[attr-defined]

        await _rewind_session(agent, rewind_to)

        # A visitor's AI agent sending for them (Flight Deck's MCP door): the
        # message is recorded as its, and every socket on the chat shows so.
        _p = getattr(ws, "_speaker_principal", None)
        _via_agent = getattr(_p, "via", "") == _speaker_mod.VIA_AGENT
        _via_name = str(getattr(_p, "via_name", "") or "") if _via_agent else ""

        send = server._speaker_send(speaker_key)
        send({"type": "status", "status": "thinking"})
        send({
            "type": "chat_message", "role": "user",
            "content": content,
            "timestamp": datetime.now(UTC).isoformat(),
            **({"via_agent": {"name": _via_name}} if _via_agent else {}),
        })

        recent = getattr(agent, "_recent_prompts", None)
        if not isinstance(recent, list):
            recent = []
            agent._recent_prompts = recent  # type: ignore[attr-defined]
        naming_after = _naming_after_turn(agent)
        naming_task = _start_task_naming(agent, content, recent, speaker_grant=speaker_grant or "",
                                         after_turn=naming_after)
        _remember_prompt(recent, content)

        task = asyncio.create_task(_run_agent(
            server, ws, agent, content, naming_task,
            naming_after_turn=naming_after,
            lane=speaker_key[1],
            no_flow=True,
            no_next_steps=no_next_steps,
            no_rephrase=no_rephrase,
            flow_text=content,
            speaker_key=speaker_key,
            speaker_turn=speaker_turn,
            speaker_grant=speaker_grant,
            turn_channel="member",
            turn_source=_msg_origin_mod.AGENT_SOURCE if _via_agent else "",
            turn_source_label=(_via_name or "AI agent") if _via_agent else "",
        ))
        agent._public_task = task  # type: ignore[attr-defined]
        return True
    except BaseException:
        agent._lane_busy = False  # type: ignore[attr-defined]
        raise


async def _prefix_video_analysis(
    agent: Any, content: str, video_paths: list[str], send: Any,
) -> str:
    """Run video_vision server-side for each attached video and prepend the
    constructed analysis to the user message. Deterministic — the agent only
    consumes the result, it never extracts frames itself."""
    from pathlib import Path as _Path

    blocks: list[str] = []
    for vp in video_paths:
        name = _Path(vp).name
        try:
            send({"type": "status", "status": f"\U0001F3AC Analyzing attached video {name}…"})
            res = await agent._execute_tool_with_guard(
                "video_vision", {"path": vp}, interaction_label="video_autorun",
            )
        except Exception as exc:
            log.warning("Auto video analysis failed", path=vp, error=str(exc))
            blocks.append(f"[Video {name}: automatic analysis failed: {exc}]")
            continue
        if res is not None and getattr(res, "success", False):
            blocks.append(f"[Automatic analysis of attached video {name}]\n{res.content}")
        else:
            err = getattr(res, "error", "unknown error") if res is not None else "no result"
            blocks.append(f"[Video {name}: automatic analysis failed: {err}]")

    if not blocks:
        return content
    analysis = "\n\n".join(blocks)
    return (
        f"{analysis}\n\n---\n"
        "The attached video(s) have ALREADY been fully analyzed above (frames + "
        "audio transcript). Reply to the user in plain text using ONLY that "
        "analysis. Do NOT call video_vision again, do NOT write or run any script "
        "(no cv2, no ffmpeg, no shell), and do NOT save anything to a file unless "
        "the user explicitly asked you to.\n\n"
        f"{content}"
    )


def agent_sees_attached_images(agent: Any) -> bool:
    """Whether this turn's attached pictures go to the agent's own model inline
    instead of being described server-side by a vision model or a peer."""
    sees = getattr(agent, "sees_images", None)
    if not callable(sees):
        return str(getattr(getattr(agent, "provider", None), "provider", "")).lower() == "ollama"
    try:
        return bool(sees())
    except Exception as exc:
        log.debug("Vision capability check failed", error=str(exc))
        return False


_DESCRIBE_PROMPT = (
    "Describe this image in detail for someone who cannot see it. Include: how "
    "many people are present (count them), the main objects, any visible text "
    "(quote it), and what is happening."
)


async def describe_images_without_vision(
    agent: Any, image_paths: list[str], prompt: str, send: Any = None,
) -> list[tuple[str, str | None]]:
    """``(path, description)`` per image, for an agent whose own model doesn't see
    images: a locally-configured vision model if there is one, otherwise a
    multimodal peer over Flight Deck. The description is None when neither
    exists; a failure reads ``(automatic analysis failed: …)``."""
    from pathlib import Path as _Path

    from captain_claw.tools.image_ocr import ImageVisionTool

    kwargs = {"_agent": agent, "_session": getattr(agent, "session", None)}

    # Resolve the vision path once (not per image): local model, else a peer.
    has_local = ImageVisionTool()._find_model() is not None
    peer = fdt = fd_url = None
    if not has_local:
        from captain_claw.tools.video_vision import _find_vision_peer

        peer = _find_vision_peer(kwargs)
        if peer:
            from captain_claw.tools.flight_deck import FlightDeckTool

            fdt = FlightDeckTool()
            fd_url = fdt._get_fd_url(**kwargs)
            if not fd_url:
                peer = None  # no way to reach the peer → no description

    described: list[tuple[str, str | None]] = []
    for ip in image_paths:
        name = _Path(ip).name
        if send is not None:
            try:
                send({"type": "status", "status": f"\U0001F5BC️ Analyzing attached image {name}…"})
            except Exception:
                pass
        desc: str | None
        try:
            if has_local:
                res = await agent._execute_tool_with_guard(
                    "image_vision", {"path": ip, "prompt": prompt},
                    interaction_label="image_autorun",
                )
                if res is not None and getattr(res, "success", False):
                    desc = res.content
                else:
                    err = getattr(res, "error", "unknown error") if res is not None else "no result"
                    desc = f"(automatic analysis failed: {err})"
            elif peer:
                from captain_claw.tools.video_vision import _describe_frame_via_peer

                desc = await _describe_frame_via_peer(fdt, fd_url, peer, _Path(ip), prompt, kwargs)
            else:
                desc = None
        except Exception as exc:
            log.warning("Auto image analysis failed", path=ip, error=str(exc))
            desc = f"(automatic analysis failed: {exc})"
        described.append((ip, desc))
    return described


async def _prefix_image_analysis(
    agent: Any, content: str, image_paths: list[str], send: Any,
) -> str:
    """Describe attached image(s) server-side and prepend it to the user message —
    the image mirror of ``_prefix_video_analysis``. Routes like ``video_vision``
    does internally (see ``describe_images_without_vision``). When neither a
    vision model nor a peer exists it injects an explicit "couldn't see it" note
    so the model tells the truth instead of hallucinating.

    This is what actually fixes the failure the naming/prompt work only nudged: a
    weak, non-vision model no longer has to *choose* image_vision over the always-on
    `cv` tool — the description is already in the turn.
    """
    from pathlib import Path as _Path

    blocks: list[str] = []
    described = 0
    for ip, desc in await describe_images_without_vision(agent, image_paths, _DESCRIBE_PROMPT, send):
        if desc is None or desc.startswith("(automatic analysis failed"):
            desc = desc or (
                "(not described automatically — this session has no vision model or "
                "multimodal peer.)"
            )
        else:
            described += 1
        blocks.append(f"[Automatic analysis of attached image {_Path(ip).name}]\n{desc}")

    if not blocks:
        return content
    analysis = "\n\n".join(blocks)
    if not described:
        # Nothing could describe it here — the agent's own image_vision may still
        # (it falls back to the agent's model). Never forbid the one tool left.
        return (
            f"{analysis}\n\n---\n"
            "Call image_vision on the image path to look at it. If that fails too, tell "
            "the user plainly that you can't see the image here; do NOT guess what it "
            "shows, and do NOT convert it to another format to get around this.\n\n"
            f"{content}"
        )
    return (
        f"{analysis}\n\n---\n"
        "The attached image(s) were described above by a vision model (the description "
        "includes any visible text). Answer the user from that description — for "
        "'what/who/how many/what does it say' you need no further tool. Only call "
        "image_ocr if the user needs exact/complete text beyond what's quoted, or cv "
        "for an explicit pixel task (QR decode, blur/quality, diff). Do NOT re-describe "
        "via image_vision, and do NOT use the cv tool to 'read' or 'understand' it.\n\n"
        f"{content}"
    )


async def _maybe_run_flow(
    agent: Any, text: str, *, is_public: bool, attach: dict | None = None, automated: str = "",
    automated_mail_write: str = "",
) -> dict | None:
    """Ask Flight Deck whether a Flow matches this message.

    Returns None to take a normal agent turn, or a dict:
      {"output": text}  → relay this text, end the turn (inline simple flow);
                           plus ``"member_private"`` when the run returned
                           members' private data (PR D)
      {"deferred": True} → flow took over (runs in FD bg, delivers via channel);
                           end the turn silently. Also covers resuming a paused
                           input step. Best-effort; never raises.

    *automated* (the bound automation kind; "" for a human turn) tells FD the
    trigger text wasn't typed by a person, so it never counts as a request
    for email. *automated_mail_write* (that turn's ``mail_write``) goes with
    it: a flow started by a ``deny`` turn may not write email in any step."""
    attach = attach or {}
    has_attach = any(attach.get(k) for k in ("image_path", "video_path", "audio_path", "file_path"))
    # Need either text or an attachment to be worth evaluating.
    text = (text or "").strip()
    if not text and not has_attach:
        return None
    import os as _os
    meta = getattr(getattr(agent, "session", None), "metadata", {}) or {}
    # Prefer the loopback FD_URL (set at spawn) over the public metadata URL —
    # the agent and FD share a host, so skip Caddy/TLS.
    fd_url = str(_os.environ.get("FD_URL") or _os.environ.get("FD_INTERNAL_URL") or meta.get("fd_url") or "").rstrip("/")
    if not fd_url:
        return None
    channel = "glasses" if is_public else "web"
    # Tell FD which agent this turn arrived at, so a step's `on: origin` targets
    # THIS agent (not a random pool member).
    fid = meta.get("fleet_identity") or {}
    origin_port = int(fid.get("port") or 0)
    try:
        if not origin_port:
            from captain_claw.config import get_config as _gc
            origin_port = int(getattr(_gc().web, "port", 0) or 0)
    except Exception:
        pass
    body = {
        "channel": channel, "text": text,
        "origin_host": "localhost", "origin_port": origin_port,
        "origin_name": str(fid.get("name") or ""),
        "image_path": str(attach.get("image_path") or ""),
        "video_path": str(attach.get("video_path") or ""),
        "audio_path": str(attach.get("audio_path") or ""),
    }
    if not automated:
        # A caller that didn't say (the /flow slash command): the bound
        # authority — in a worker or a being that's the deny default.
        _cur = mail_authority.current()
        if _cur.mode == "automated":
            automated, automated_mail_write = _cur.kind, _cur.mail_write
    if automated:
        body["automated"] = automated
        body["automated_mail_write"] = automated_mail_write or "deny"
    try:
        import httpx
        async with httpx.AsyncClient(timeout=600.0) as client:
            r = await client.post(f"{fd_url}/fd/flows/evaluate", json=body)
        if r.status_code != 200:
            return None
        data = r.json() or {}
        if not data.get("matched"):
            return None
        # Deferred: the flow runs in FD's background and delivers via the channel
        # (agent chat-push). The agent must end its turn WITHOUT a normal reply.
        if data.get("deferred"):
            return {"deferred": True}
        out = str(data.get("output") or "").strip()
        if out:
            _private = data.get("member_private")
            if _private in ("data", "content"):
                return {"output": out, "member_private": _private}
            return {"output": out}
    except Exception as exc:
        log.debug("flow evaluate skipped: %s", exc)
    return None


def remote_lane_denies(lane: str | None) -> list[str]:
    """Tools a remote-deck lane ("BP…") never gets — see WebServer.REMOTE_LANE_DENY."""
    from captain_claw.web_server import WebServer

    if str(lane or "").upper().startswith(WebServer.REMOTE_LANE_PREFIX):
        return list(WebServer.REMOTE_LANE_DENY)
    return []


async def _run_agent(
    server: WebServer,
    ws: web.WebSocketResponse,
    agent: Any,
    content: str,
    naming_task: asyncio.Task | None = None,
    *,
    naming_after_turn: asyncio.Event | None = None,
    is_public: bool = False,
    lane: str = "A",
    public_session_id: str | None = None,
    video_attachments: list[str] | None = None,
    image_attachments: list[str] | None = None,
    no_flow: bool = False,
    deny_tools: list[str] | None = None,
    no_tools: bool = False,
    no_broadcast: bool = False,
    no_next_steps: bool = False,
    no_rephrase: bool = False,
    automation: mail_authority.Authority | None = None,
    fd_delivers: bool = False,
    rerouted: bool = False,
    reply_waid: str = "",
    flow_text: str = "",
    flow_attach: dict | None = None,
    speaker_key: tuple[str, str] | None = None,
    speaker_turn: str = "",
    speaker_grant: str = "",
    turn_channel: str | None = None,
    turn_source: str = "",
    turn_source_label: str = "",
    non_image_attached: bool = False,
    task: dict | None = None,
    person_words: str | None = None,
) -> None:
    """Background coroutine that drives the agent and finalises the turn.

    With *speaker_key* (a shared-agent member's turn) the member's principal
    is bound for the whole turn, output goes only to that member's sockets,
    flows never run, and the final ``ready`` frame carries
    ``turn_end=speaker_turn`` — exactly one per launched turn, on every path.

    A2: *speaker_grant* (Flight Deck's per-turn grant for this message) is
    bound for the turn only — cleared before the post-turn jobs and again in
    ``finally`` before the lane is freed — and the turn and its post-turn
    jobs count as member work in flight (``speaker.identity_lost``).

    The mail-write authority is bound for the whole turn: *automation* when
    the frame carried one, else ``interactive(<the message as received>)``
    (a human turn, or a worker's / being's automated deny default).
    """
    import json as _json

    def _send_to_ws(msg: dict) -> None:
        """Send directly to this user's WebSocket."""
        fire_and_forget_send(ws, _json.dumps(msg, default=str))

    # Choose the right send function.
    # no_broadcast (flow consult): reply ONLY to the requesting socket, never
    # broadcast to the agent's channels/UI — prevents double-delivery when the
    # step runs on a channel-connected agent (e.g. the WhatsApp origin agent).
    # A lane streams to every socket watching that lane; lane A (and anything
    # with no lane) still broadcasts, because lane A IS the main agent.
    # A member's turn is a side lane of its own, whatever its lane letter.
    _is_side_lane = bool(speaker_key) or lane != server.LANE_MAIN
    # An onboarding exam's question (exam_turn): read-only, keeping nothing.
    exam = automation is not None and automation.kind == exam_turn.KIND and not is_public
    if speaker_key:
        send = server._speaker_send(speaker_key)
        no_flow = True
    elif is_public or no_broadcast:
        send = _send_to_ws
    elif _is_side_lane:
        send = server._lane_send(lane)
    else:
        send = lambda msg: server._broadcast(msg)

    if no_rephrase:
        agent._suppress_rephrase = True  # type: ignore[attr-defined]

    if is_public:
        agent._public_busy = True  # type: ignore[attr-defined]
    elif _is_side_lane:
        agent._lane_busy = True  # type: ignore[attr-defined]

    # A long step of a turn its owner waits on reports on itself and can be
    # asked about. Not a visitor's or a member's (it names commands and files),
    # nor one no person reads (a job, a worker, another agent's request).
    from captain_claw import run_watch
    from captain_claw.agent_reasoning_mixin import _is_fd_spawned_worker

    run_watch.begin_turn(agent, watched=not (
        is_public or speaker_key or no_broadcast or automation is not None or _is_fd_spawned_worker()))

    # Who started this turn — read by the mail-write guard and soft checks.
    # A frame without a marker is a person typing — except in an FD-spawned
    # worker or a being, where the process default (deny) stays (J7).
    # The WhatsApp chat this turn answers ("" when none) and nothing sent to
    # it yet — set for every path of the turn (flows and /orchestrate too),
    # so no earlier turn's chat lingers as the tool's default recipient.
    from captain_claw.tools import whatsapp_send_file as _wa_files

    _wa_files.reset_turn(agent, reply_waid, automated=automation is not None)
    _auth_tok = mail_authority.bind(
        automation if automation is not None else mail_authority.interactive(flow_text or content)
    )
    _video_policy_slug = None  # set when a video turn restricts script/shell tools
    _speaker_tok = None
    _grant_tok = None
    _training_tok = None
    _counted = False
    try:
        if exam:
            exam_turn.begin(agent)
            # Its tokens are the owner's training allowance's (fd_usage_report).
            from captain_claw import fd_usage_report as _usage_report
            _training_tok = _usage_report.bind_training()
        if speaker_key:
            from captain_claw import speaker as _speaker
            _speaker_tok = _speaker.bind(getattr(agent, "_speaker_principal", None))
            _grant_tok = _speaker.bind_grant(speaker_grant)
            agent._turn_grant = _speaker.sanitize_grant(speaker_grant)  # type: ignore[attr-defined]
            _speaker.turn_started()
            _counted = True
            # Commons caches (insights, intuitions) are refreshed for member
            # turns when stale; the owner's caches never are.
            import time as _time
            _now = _time.monotonic()
            _refreshed = float(getattr(agent, "_speaker_cache_refreshed_at", 0.0) or 0.0)
            if _now - _refreshed > _speaker.SPEAKER_CACHE_REFRESH_S:
                for _refresh in ("_refresh_insights_context_cache", "_refresh_nervous_system_cache"):
                    try:
                        await getattr(agent, _refresh)()
                    except Exception:
                        pass
                agent._speaker_cache_refreshed_at = _now  # type: ignore[attr-defined]

        # A name made after the turn (naming_after_turn) isn't waited for.
        if naming_task is not None and naming_after_turn is None:
            try:
                await asyncio.wait_for(naming_task, timeout=5.0)
            except (asyncio.TimeoutError, Exception):
                pass

        model_details = agent.get_runtime_model_details() if agent else {}
        model_label = f"{model_details.get('provider', '')}:{model_details.get('model', '')}" if model_details else ""

        # Flow engine: agent-handled channels (web/glasses) ask Flight Deck
        # whether a Flow trigger matches this message. If one does, FD runs it
        # and we relay its output instead of taking a normal agent turn.
        if not no_flow:
            _turn_auth = mail_authority.current()
            _automated = _turn_auth.mode == "automated"
            _flow = await _maybe_run_flow(
                agent, flow_text or content, is_public=is_public, attach=flow_attach,
                automated=_turn_auth.kind if _automated else "",
                automated_mail_write=_turn_auth.mail_write if _automated else "",
            )
            if _flow is not None:
                # Inline output → relay it. Deferred → the flow delivers its own
                # messages asynchronously via /api/chat/push; end the turn quietly.
                if _flow.get("output"):
                    # PR D: the level marks the frame (FD's consult / delegate
                    # relays add the header); the text a person reads stays plain.
                    send({
                        "type": "chat_message", "role": "assistant",
                        "content": _flow["output"], "timestamp": datetime.now(UTC).isoformat(),
                        "model": "flow",
                        **({"member_private": _flow["member_private"]} if _flow.get("member_private") else {}),
                    })
                return  # the `finally` resets busy + emits "ready"

        # Provenance: an automated turn is marked as not typed by the user —
        # except an exam's question, which must reach it as a user's would.
        if automation is not None and not exam:
            content = mail_authority.automated_prefix() + "\n" + content

        # Deterministic video preprocessing: when a video was attached, run
        # video_vision server-side (fixed-cadence frames + transcript + synthesis)
        # and feed the constructed analysis into the agent's turn. The agent never
        # chooses tools or counts frames. Mirrors the audio-transcription path.
        if video_attachments:
            content = await _prefix_video_analysis(agent, content, video_attachments, send)

        # Deterministic image preprocessing (mirror of video): when a non-inline
        # image was attached, describe it server-side (a vision model, else a
        # multimodal peer) and inject the description. The agent never has to pick
        # image_vision vs the pixel-only `cv` tool — the answer is already in-turn.
        if image_attachments:
            content = await _prefix_image_analysis(agent, content, image_attachments, send)

        # Deterministic per-turn tool denials (guardrails that do NOT rely on the
        # model obeying instructions). Cleared in `finally` below.
        #   • video turn → no scripts/shell (the analysis is already injected)
        #   • relaying a delegated result → no flight_deck/consult_peer, so the
        #     originating agent CANNOT auto-resend the task. This is the gate that
        #     stops the inter-agent resend flood: once a result (even an error)
        #     comes back, the relay turn can only relay it, never re-delegate.
        # Image-describe turn: suppress memory/insights injection so the model
        # describes the freshly-attached image instead of regurgitating a
        # remembered description of an earlier one (rich-session contamination).
        # Only when images are all that came: a spreadsheet (or any other file)
        # beside the photo makes it a working turn that needs its context.
        _img_turn = (isinstance(content, str) and "[Attached image:" in content
                     and not non_image_attached)
        if _img_turn:
            try:
                agent._suppress_memory_context = True  # type: ignore[attr-defined]
            except Exception:
                pass

        _deny_tools: list[str] = list(deny_tools or [])  # caller-requested (e.g. consult)
        # Another Flight Deck's request (BotPort): enforced here, whatever the
        # deck that relayed it asked for.
        _deny_tools += remote_lane_denies(lane)
        if video_attachments:
            _deny_tools += ["scripts", "shell"]
        # NB: image turns deliberately do NOT deny tools. The description is injected
        # (so describe/understand questions are already answered in-context), but a
        # user may still legitimately want image_ocr (precise text) or cv (QR, blur,
        # diff) on the same image — denying them would break those. The injection,
        # not a deny, is what stops the "grabbed cv for a describe" failure.
        if isinstance(content, str) and "[Delegated result from" in content:
            _deny_tools += ["flight_deck", "consult_peer"]
        # no_tools wins: an empty allow-list filters every tool away, so the agent
        # can only answer in text (used by reflection-only turns like the Council
        # action-points extraction, which must describe work, never execute it).
        _turn_policy: dict | None = None
        if no_tools:
            _turn_policy = {"allow": []}
        elif _deny_tools:
            _turn_policy = {"deny": sorted(set(_deny_tools))}
        if _turn_policy is not None:
            try:
                _video_policy_slug = agent._current_session_slug()
                agent.tools.set_session_policy(_video_policy_slug, _turn_policy)
            except Exception as exc:
                log.warning("Could not set per-turn tool policy", error=str(exc))
                _video_policy_slug = None

        # PR D: the level of a turn that read members' private data ("" when
        # none) — marks the final frame (FD's peer relays keep the header on
        # the relayed text) and skips the post-turn learning jobs below.
        from captain_claw import member_privacy as _member_privacy
        _private_level = ""

        # Route /orchestrate requests to the orchestrator (admin only).
        stripped = content.strip()
        if (not is_public and not speaker_key
                and stripped.lower().startswith("/orchestrate ") and server._orchestrator):
            orchestrate_input = stripped[len("/orchestrate "):].strip()
            if not orchestrate_input:
                send({"type": "error", "message": "Usage: /orchestrate <request>"})
            else:
                response = await server._orchestrator.orchestrate(orchestrate_input)
                _private_level = _member_privacy.header_level(response)
                send({
                    "type": "chat_message",
                    "role": "assistant",
                    "content": response,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "model": model_label,
                    **({"member_private": _private_level} if _private_level else {}),
                })
        else:
            from captain_claw import msg_origin as _msg_origin

            _msg_origin.hint_turn_provenance(
                agent, channel=turn_channel, source=turn_source, source_label=turn_source_label,
                words=person_words)
            # A WhatsApp turn: what it produces for the user goes back into
            # that chat once the reply is out.
            _wa_turn_start = len(agent.session.messages) if getattr(agent, "session", None) else 0
            import time as _wa_time

            _wa_started_at = _wa_time.time()
            agent._last_call_model = None
            response = await agent.complete(content)
            # What was done on the person's Mac, counted by code: shown under the reply.
            _mac_done = agent._mac_receipt() if mac_ledger.concerns(agent) else None
            # Read right away, before any other await: a concurrent turn on
            # this Agent object could reset it (contract part 0c NB7). The
            # output level also covers a reply that carry-over flagged (it
            # restated member text from context without reading it again).
            _private_level = _member_privacy.output_level(agent)
            # The model that wrote the reply, when the agent switched during
            # the turn (model_switch) — the label above is the turn's start.
            _reply_model = getattr(agent, "_last_call_model", None)
            if isinstance(_reply_model, tuple) and _reply_model[1]:
                model_label = f"{_reply_model[0]}:{_reply_model[1]}"

            log.info(
                "Agent complete() returned",
                response_len=len(response) if response else 0,
                response_preview=(response[:200] if response else "<empty>"),
                public=is_public,
            )
            # Team up's budget is a multiple of a normal turn: the person's own
            # chat turns on this agent, recorded as they end (team_up.note_turn).
            if automation is None and not is_public and not speaker_key and not exam:
                try:
                    from captain_claw import team_up as _team_up

                    _team_up.note_turn(getattr(agent, "last_usage", None))
                except Exception:
                    pass

            _fd_delivers_now = fd_still_delivers(fd_delivers, automation, ws)
            send({
                "type": "chat_message",
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now(UTC).isoformat(),
                "model": model_label,
                **({"member_private": _private_level} if _private_level else {}),
                **({"mac": _mac_done} if _mac_done else {}),
                # Flight Deck delivers this automated result itself: a chat
                # bridge on this lane (automation lane off) must not relay it.
                **({"fd_delivers": True} if _fd_delivers_now else {}),
                # A scheduled task: the session it ran in, for Flight Deck.
                **({"task_session": {"id": agent.session.id, "name": agent.session.name}}
                   if task and getattr(agent, "session", None) is not None else {}),
                # An exam's question: what it looked up, and its tokens, for the grader.
                **({"exam": exam_turn.report(agent)} if exam else {}),
            })
            if (rerouted and automation is not None and automation.kind in MIRRORED_AUTOMATION_KINDS
                    and (task is None or task.get("mirror", True))):
                _task_ref = ({**task, "session_id": agent.session.id}
                             if task and getattr(agent, "session", None) is not None else task)
                asyncio.create_task(_mirror_automation_result(
                    server, ws, automation, response, lane, fd_delivers=_fd_delivers_now,
                    task=_task_ref))
            if reply_waid:
                asyncio.create_task(_wa_files.deliver_turn_media(
                    agent, reply_waid, _wa_turn_start, reply=str(response or ""),
                    turn_started_at=_wa_started_at,
                    already_sent=_wa_files.sent_this_turn(agent),
                ))
            # Pictures the reply hands over that no tool output showed: into
            # the web chat beside it (awaited below, before 'ready').
            from captain_claw.agent_reasoning_mixin import _is_fd_spawned_worker
            _images_task: asyncio.Task | None = None
            if not no_broadcast and not _is_fd_spawned_worker():
                _images_task = asyncio.create_task(_send_reply_images(
                    send, agent, _wa_turn_start, str(response or ""), _wa_started_at,
                    own_session_only=bool(is_public or speaker_key)))
            if turn_channel == "device":
                asyncio.create_task(_send_device_media(
                    send, agent, _wa_turn_start, str(response or ""), _wa_started_at))
            elif automation is not None and automation.kind == "link":
                # A connected system: the files the turn made for it are named
                # before "ready", so they reach it with the answer.
                await _send_device_media(
                    send, agent, _wa_turn_start, str(response or ""), _wa_started_at, link=True)

            # A person's reply that came out garbled gets a /new hint (Jev
            # judges; it runs beside the next-steps call, awaited below so the
            # hint lands before 'ready').
            _garble_task: asyncio.Task | None = None
            if (automation is None and not is_public and not speaker_key and not no_broadcast
                    and not _is_fd_spawned_worker()):
                from captain_claw import garbled_reply as _garbled_reply
                _garble_task = asyncio.create_task(
                    _garbled_reply.is_garbled(str(response or ""), flow_text or content))

            # Extract and broadcast suggested next steps — skip for FD-spawned
            # workers (Basna/Vatra/Council/Code): they're orchestrated, headless,
            # and have no interactive user to offer follow-ups to (each call is
            # also an extra LLM round-trip we don't want to spend per worker turn).
            #
            # A queue-dispatched turn is the same situation wearing a different
            # hat: the next message is already written and waiting, so asking
            # the model "what next?" buys nothing and costs a round-trip per
            # queued item. The client sets no_next_steps for those.
            if get_config().ui.next_steps and not no_next_steps and not _is_fd_spawned_worker():
                try:
                    steps = await extract_next_steps(agent.provider, response)
                    if steps:
                        send({
                            "type": "next_steps",
                            "options": next_steps_to_dicts(steps),
                        })
                except Exception as ns_err:
                    log.debug("Next steps extraction error", error=str(ns_err))

            if _garble_task is not None and await _garble_task:
                send(_garbled_reply.hint_frame())
            if _images_task is not None:
                await _images_task

        # Send updated usage/session info.
        send({
            "type": "usage",
            "last": agent.last_usage,
            "total": agent.total_usage,
            "context_window": agent.last_context_window,
        })

        if not is_public:
            # Built from the agent that just ran, and delivered to the lane
            # that ran it — lane B's header must not describe lane A.
            _info = {"type": "session_info", **server._session_info(agent)}
            if _is_side_lane:
                send(_info)
            else:
                server._broadcast(_info)

        # A member turn's grant ends HERE: the post-turn jobs below copy this
        # context (create_task) and carry the principal but never the grant —
        # they can't reach the member's Google or deep memory.
        if speaker_key:
            _speaker.clear_grant()
            agent._turn_grant = ""  # type: ignore[attr-defined]

        def _post_turn(coro: Any) -> asyncio.Task:
            """create_task for a post-turn job; a member turn's jobs count as
            member work in flight until they finish (fail closed on a lost
            context in any bare thread they spawn)."""
            task = asyncio.create_task(coro)
            if speaker_key:
                _speaker.track_member_task(task)
            return task

        # Consciousness background jobs — each an EXTRA, CONCURRENT LLM call
        # fired after the turn (create_task, not awaited).
        import os as _os_w
        from captain_claw.agent_reasoning_mixin import _is_fd_spawned_worker
        _worker = _is_fd_spawned_worker()
        _being_worker = str(_os_w.environ.get("CLAW_BEING_WORKER", "")).strip(
            ).lower() in ("1", "true", "yes")

        # Reflection / insight / dreaming / topic-classification feed each agent's
        # OWN memory and would just be parallel generations for a headless worker
        # — skip for ALL FD workers (Basna/Vatra/Council/Code + beings). A being
        # already dreams and reflects through its tick engine.
        # On a member's turn only insights and topics run, stamped as that
        # member's and read by no other member (learning_scope); reflection and
        # dreaming are the owner's alone and never run on a member's turn.
        # PR D: a turn that read members' private data feeds no shared learnings (U3).
        # Nor does an exam's question: it keeps nothing (exam_turn).
        _private = bool(_private_level) or exam
        if not _worker and not _private:
            # Auto-reflection (admin only; never a member's turn).
            if not is_public and not speaker_key:
                try:
                    from captain_claw.reflections import maybe_auto_reflect
                    _post_turn(maybe_auto_reflect(agent))
                except Exception:
                    pass

            # Auto-extract insights (periodic trigger).
            try:
                from captain_claw.insights import maybe_extract_insights
                _post_turn(maybe_extract_insights(agent, trigger="periodic"))
            except Exception:
                pass

            # Nervous system dreaming (background synthesis; the owner's only).
            if not speaker_key:
                try:
                    from captain_claw.nervous_system import maybe_dream
                    _post_turn(maybe_dream(agent))
                except Exception:
                    pass

            # Conversation topic classification (background; clusters comms
            # traffic into persistent topics recalled via the `topics` tool).
            try:
                from captain_claw.conversation_topics import maybe_classify_topics
                _post_turn(maybe_classify_topics(agent))
            except Exception:
                pass

            # A lesson from what the owner just wrote ("too long", "always CC
            # Marko"), drafted for them to approve in Flight Deck. Only the
            # owner's own words: no member, public chat, automation or relay.
            # While serving, the person is a user, who only ever arrives
            # through the agent link (lesson_proposals.person_turn).
            from captain_claw.lesson_proposals import person_turn as _person_turn

            if _person_turn(automation) and not is_public and not speaker_key and not no_broadcast:
                try:
                    from captain_claw.lesson_proposals import maybe_propose_lesson
                    _post_turn(maybe_propose_lesson(agent, channel=turn_channel or ""))
                except Exception:
                    pass
                # And a custom tool, when the job looked like code's: drafted
                # for the owner to build or dismiss on the Custom tools page.
                try:
                    from captain_claw.tool_proposals import maybe_propose_tool
                    _post_turn(maybe_propose_tool(agent, channel=turn_channel or ""))
                except Exception:
                    pass

        # Proactive intentions — a BEING's autonomous nervous system: the way it
        # surfaces observations/proposals to its parent on its own. Kept for
        # beings (and normal agents) but NOT other FD task workers. Internally
        # throttled (cooldown + max/day + quiet hours), so it fires rarely, not
        # the per-faculty-call thrash — one occasional generation is acceptable.
        # Never for a member's turn: proposals go to the owner's channels.
        if (not _worker or _being_worker) and not is_public and not speaker_key and not _private:
            try:
                import asyncio as _asyncio4
                from captain_claw.intentions_generator import maybe_auto_propose
                _asyncio4.create_task(maybe_auto_propose(agent, trigger="periodic"))
            except Exception:
                pass

        # Record cognitive tempo metric (non-blocking).
        try:
            tempo = getattr(agent, "_cognitive_tempo", None)
            if tempo:
                import asyncio as _asyncio4
                from captain_claw.cognitive_metrics import get_cognitive_metrics_manager
                cm = get_cognitive_metrics_manager()
                _asyncio4.create_task(cm.record_event(
                    "tempo_detected", "tempo",
                    session_id=str(agent.session.id) if agent.session else None,
                    payload={"tempo": tempo.combined_tempo, "mode": tempo.mode,
                             "signals": tempo.signals},
                ))
        except Exception:
            pass

    except Exception as e:
        log.error("Chat error", error=str(e), public=is_public, speaker=bool(speaker_key))
        if speaker_key:
            # A member never sees the exception text: it can carry the
            # owner's provider errors, LLM base URLs or key fragments.
            from captain_claw.speaker import TURN_FAILED_MESSAGE, speaker_error

            send(speaker_error("invalid", TURN_FAILED_MESSAGE))
        else:
            send({"type": "error", "message": f"Error: {str(e)}"})
    finally:
        # The turn is over: a task name held for it (a self-hosted model) runs now.
        if naming_after_turn is not None:
            naming_after_turn.set()
        elif naming_task is not None and not naming_task.done():
            naming_task.cancel()   # too late to label this turn's calls
        # The name labels this turn's calls only: a cron run or an automation
        # turn after it was booked under the last chat's name (473 calls
        # under one name on one agent).
        try:
            agent._current_task_name = ""  # type: ignore[attr-defined]
        except Exception:
            pass
        try:
            agent._suppress_memory_context = False  # type: ignore[attr-defined]
            agent._suppress_rephrase = False  # type: ignore[attr-defined]
        except Exception:
            pass
        if _video_policy_slug is not None:
            try:
                agent.tools.clear_session_policy(_video_policy_slug)
            except Exception:
                pass
        # A member turn's grant and in-flight count end BEFORE the lane is
        # freed: once it is, a new chat may set `_turn_grant` for its turn.
        if speaker_key:
            from captain_claw import speaker as _spk_end

            try:
                agent._turn_grant = ""  # type: ignore[attr-defined]
            except Exception:
                pass
            if _grant_tok is not None:
                _spk_end.reset_grant(_grant_tok)
            if _counted:
                _spk_end.turn_ended()
        # A scheduled task's session is saved and the lane goes back to its
        # own BEFORE the lane is freed (the next turn must find it there).
        if exam:
            exam_turn.end(agent)
        if _training_tok is not None:
            from captain_claw import fd_usage_report as _usage_report
            _usage_report.reset_training(_training_tok)
        if task and task.get("previous") is not None:
            await leave_task_session(agent, task["previous"], discard=exam)
        if is_public:
            agent._public_busy = False  # type: ignore[attr-defined]
        elif _is_side_lane:
            agent._lane_busy = False  # type: ignore[attr-defined]
        else:
            server._busy = False
            server._active_task = None
        run_watch.end_turn(agent)
        # Clear any /btw instructions accumulated during this task. One added after the model was last
        # asked (while the final answer was being written) was read by nobody: whoever added it is told
        # which, and sends it as its own message.
        if hasattr(agent, "_btw_instructions"):
            _added = list(agent._btw_instructions or [])
            _read = int(getattr(agent, "_btw_read", 0) or 0)
            agent._btw_instructions = []
            agent._btw_read = 0  # type: ignore[attr-defined]
            if _added:
                send({"type": "btw_unread", "items": [str(t) for t in _added[_read:]]})
        send({
            "type": "status", "status": "ready",
            **({"turn_end": speaker_turn} if speaker_key else {}),
        })
        # A `sessions` tool call asked to move the conversation: now that the
        # turn is over and the reply delivered, switch or start the session
        # (never for a public visitor's or a member's turn).
        if not is_public and not speaker_key:
            try:
                from captain_claw.web.slash_commands import apply_pending_session_change
                _change_view = server if lane == server.LANE_MAIN else server.lane_view(ws, agent)
                await apply_pending_session_change(_change_view, agent)
            except Exception as exc:
                log.warning("Pending session change failed", error=str(exc))
        # The turn's WhatsApp chat ends with it (a later cron or channel turn
        # on this session must not inherit it).
        _wa_files.reset_turn(agent)
        _return_socket(server, ws, lane)
        if _speaker_tok is not None:
            _speaker.reset(_speaker_tok)
        mail_authority.reset(_auth_tok)
        # Inbound peer notifications are now drained by the serialized
        # _inbound_queue_consumer (web_server.py), which waits for _busy to
        # clear — no ad-hoc draining needed here.
