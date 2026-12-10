"""A public page's visitor's check-in: does the agent have one short thing
worth sending them now?

Flight Deck asks (flight_deck/public_checkins.py) on a socket it signs as the
visitor's check-in (``Principal.checkin``): nobody types on it, and nothing
of it reaches the visitor's pages. Its one chat frame runs here, not as a
message:

- on an instance of its own (the visitor's own one stays as it is, held so
  no turn of theirs starts meanwhile), in a scratch session deleted when it
  ends, so their conversation keeps nothing of the check;
- reading their conversations: the current one and the ends of their earlier
  ones, theirs only (:func:`visitor_context`), and their memory notes;
- it keeps nothing — no insights, topics, memory, reflections — and runs only
  tools that read (:data:`CHECKIN_TOOLS`): it may look something up on the web
  or in their files and the agent's documents, never save, send or change a
  thing (fail closed);
- its whole answer goes back to Flight Deck, which keeps it only when it is
  ``QUESTION: …`` or ``FINDING: …`` and no filler, and then puts it in the
  visitor's chat (``POST /api/speaker/checkin_message``). ``NOTHING`` — the
  usual answer — leaves no trace.

The flag is the instance's ``_checkin_turn``, set for the run.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from typing import Any

from captain_claw import exam_turn
from captain_claw.logging import get_logger

log = get_logger(__name__)

CAPABILITY = "visitor_checkin"   # /api/version "capabilities": Flight Deck asks first
ATTR = "_checkin_turn"
NOTHING = "NOTHING"

# What a check-in may run (tool → actions; None = every action): reading only,
# and the web, to check something the visitor left open.
CHECKIN_TOOLS: dict[str, frozenset[str] | None] = {
    **exam_turn.EXAM_TOOLS,
    "web_search": None,
    "web_fetch": None,
}

REFUSED = ("{tool} isn't available here: this is a check-in, where nothing is saved, sent or "
           "changed. Read or look up what you need, then answer NOTHING, QUESTION: … or FINDING: ….")

# What the check reads of the visitor's conversations.
CURRENT_MESSAGES = 30
CURRENT_CHARS = 900
EARLIER_SESSIONS = 3
EARLIER_MESSAGES = 8
EARLIER_CHARS = 400
CONTEXT_MAX = 18_000
LOCAL_TIME_MAX = 120

_SPACE = re.compile(r"[ \t]+")


def active(agent: Any) -> bool:
    """Whether *agent* is running a check-in right now."""
    return getattr(agent, ATTR, False) is True


def keeps_nothing(agent: Any) -> bool:
    """An exam's question or a check-in: neither keeps anything."""
    return exam_turn.active(agent) or active(agent)


def tool_block(name: str, arguments: Any, agent: Any) -> str | None:
    """The refusal for a tool call in a check-in, else None."""
    if agent is None or not active(agent):
        return None
    args = arguments if isinstance(arguments, dict) else {}
    action = str(args.get("action") or "").strip().lower()
    allowed = CHECKIN_TOOLS.get(str(name), False)
    if allowed is False or (allowed is not None and action not in allowed):
        return REFUSED.format(tool=f"{name} {action}" if action else str(name))
    return None


# ── What it reads ──────────────────────────────────────────────────────────


def _clip(text: str, limit: int) -> str:
    text = _SPACE.sub(" ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _stamp(msg: dict) -> str:
    raw = str(msg.get("timestamp") or "")
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def transcript_lines(messages: list, *, limit: int, chars: int) -> list[str]:
    """The conversation as the visitor saw it, newest last: their words, the
    agent's replies and check-ins, the owner's notes to them. No tool rows,
    no steps, nothing the agent's machinery added."""
    from captain_claw import msg_origin

    out: list[str] = []
    for msg in messages if isinstance(messages, list) else []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        who = ""
        text = ""
        if role == "user" and msg_origin.is_human_input(msg):
            who, text = "Visitor", msg_origin.model_view_text(msg)
        elif role == "assistant" and msg_origin.is_owner_note(msg):
            who, text = "Your owner", msg_origin.owner_note_text(msg)
        elif (role == "assistant" and not msg.get("tool_calls")
              and msg_origin.origin_of(msg) in ("model", "command")):
            who = "You (check-in)" if isinstance(msg.get("checkin"), dict) else "You"
            text = str(msg.get("content") or "")
        if not who or not str(text).strip():
            continue
        stamp = _stamp(msg)
        out.append(f"[{stamp}] {who}: {_clip(text, chars)}" if stamp else f"{who}: {_clip(text, chars)}")
    return out[-limit:]


def _owned(session: Any, speaker_id: str) -> bool:
    meta = getattr(session, "metadata", None)
    return (isinstance(meta, dict) and meta.get("speaker_id") == speaker_id
            and not meta.get("checkin_scratch"))


async def visitor_context(server: Any, principal: Any, current: Any) -> str:
    """This visitor's conversations as the check reads them: *current* (their
    chat now) and the ends of up to EARLIER_SESSIONS earlier ones. Only
    sessions of theirs (``metadata.speaker_id``) are ever read."""
    from captain_claw.session import get_session_manager

    sid = str(principal.speaker_id)
    parts: list[str] = []
    if current is not None and _owned(current, sid):
        lines = transcript_lines(getattr(current, "messages", []), limit=CURRENT_MESSAGES,
                                 chars=CURRENT_CHARS)
        if lines:
            parts.append("## Your conversation with them now (newest last)\n" + "\n".join(lines))
    sm = get_session_manager()
    try:
        ids = json.loads(await sm.get_app_state(server._speaker_sessions_key(sid)) or "[]")
    except Exception:
        ids = []
    earlier = []
    for other in ids if isinstance(ids, list) else []:
        if not isinstance(other, str) or (current is not None and other == getattr(current, "id", "")):
            continue
        try:
            session = await sm.load_session(other)
        except Exception:
            session = None
        if session is None or not _owned(session, sid):
            continue
        earlier.append(session)
    earlier.sort(key=lambda s: str(getattr(s, "updated_at", "") or ""), reverse=True)
    for session in earlier[:EARLIER_SESSIONS]:
        lines = transcript_lines(getattr(session, "messages", []), limit=EARLIER_MESSAGES,
                                 chars=EARLIER_CHARS)
        if lines:
            parts.append("## The end of an earlier conversation\n" + "\n".join(lines))
    text = "\n\n".join(parts)
    return text[-CONTEXT_MAX:] if len(text) > CONTEXT_MAX else text


def local_time(content: str) -> str:
    """The visitor's local time Flight Deck put in the check's frame, if any."""
    try:
        data = json.loads(content)
    except ValueError:
        return ""
    value = data.get("local_time") if isinstance(data, dict) else ""
    return _clip(value, LOCAL_TIME_MAX) if isinstance(value, str) else ""


PROMPT = """[A check-in, not a message from the visitor. Flight Deck asks, on your behalf, whether you have
ONE short thing worth sending this visitor now. They see nothing of this unless you answer with a message.]

{when}Read your conversations with this visitor below. Is there one thing, drawn from them, genuinely worth
a short message now?
- a follow-up on something they said they would do, try or find out, or were waiting for;
- a small finding: something they asked that was left open or unanswered, which you can check now (you may
  search the web, or read their files and your documents; nothing can be saved, sent or changed here);
- a question you still need answered to finish something they asked you for.

Never filler: no greeting on its own, no "just checking in", no "anything else I can help with", no offer of
help, no recap of what they already know, nothing generic that would fit anyone. Never repeat or rephrase a
check-in you already sent. If they would have to wonder why you wrote, don't. If nothing clears that bar —
usually the case — answer exactly:
NOTHING

Otherwise answer with exactly one line, in the language they write in, as you would write to them here:
QUESTION: <at most two short sentences>
FINDING: <at most three short sentences: what you checked and what you found>

{conversation}"""


def build_prompt(context: str, when: str = "") -> str:
    lead = f"Their local time now: {when}.\n\n" if when else ""
    return PROMPT.format(when=lead, conversation=context)


# ── One check ──────────────────────────────────────────────────────────────


async def _send(server: Any, ws: Any, frame: dict) -> None:
    try:
        await server._send(ws, frame)
    except Exception:
        pass


def _quiet(_msg: dict) -> None:
    """The check-in instance's frames go nowhere: Flight Deck reads its answer."""


async def _helper(server: Any, principal: Any, session: Any, home: Any) -> Any:
    """An instance of the agent for this check alone, on *session*, with what
    the visitor's own instance (*home*) was told of them and its owner."""
    from captain_claw import saved_attribution
    from captain_claw.speaker import instructions_for

    saved_attribution.note_member_session(session.id, principal.speaker_id, principal.display_name)
    agent = await server._build_scoped_agent(session, _quiet, register_tools=False,
                                             warm_owner_caches=False, approval_owner=None)
    main = server.agent
    if main is not None:  # the registry's fallback approval callback goes back to main
        try:
            main.tools.set_approval_callback(main.approval_callback)
        except Exception:
            pass
    agent._speaker_scoped = True
    agent._speaker_principal = principal
    agent._speaker_profile = getattr(home, "_speaker_profile", ("", "")) or ("", "")
    agent._speaker_notes = str(getattr(home, "_speaker_notes", "") or "")
    agent._user_id = None
    agent._active_personality_id = None
    agent._recent_prompts = []
    agent._lane_busy = False
    agent._turn_grant = ""
    agent._peer_agents = []
    agent._speaker_cache_refreshed_at = time.monotonic()
    agent._fleet_identity = getattr(main, "_fleet_identity", None) if main else None
    agent._fd_owner_instructions = str(getattr(home, "_fd_owner_instructions", "") or "")
    agent._fleet_instructions = instructions_for(agent, main)
    agent._fd_url = (getattr(main, "_fd_url", "") if main else "") or ""
    agent._suppress_rephrase = True
    server._register_speaker_keys(agent)
    return agent


async def _ask(agent: Any, principal: Any, grant: str, prompt: str) -> str:
    """The check's answer: one run of the agent, as the visitor's turn (their
    principal and Flight Deck's grant: what it spends is theirs), keeping nothing."""
    from captain_claw import mail_authority, msg_origin
    from captain_claw import speaker as _speaker

    speaker_tok = _speaker.bind(principal)
    grant_tok = _speaker.bind_grant(grant)
    auth_tok = mail_authority.bind(mail_authority.automated("unknown"))
    agent._turn_grant = _speaker.sanitize_grant(grant)
    setattr(agent, ATTR, True)
    _speaker.turn_started()
    try:
        msg_origin.hint_turn_provenance(agent, turn_origin="automated", origin_detail="checkin",
                                        channel="member")
        return str(await agent.complete(prompt) or "")
    finally:
        _speaker.turn_ended()
        setattr(agent, ATTR, False)
        agent._turn_grant = ""
        mail_authority.reset(auth_tok)
        _speaker.reset_grant(grant_tok)
        _speaker.reset(speaker_tok)


async def _drop(server: Any, agent: Any, session: Any) -> None:
    from captain_claw.session import get_session_manager

    if agent is not None:
        for key in list(getattr(agent, "_speaker_registry_keys", None) or ()):
            try:
                agent.tools.unregister_speaker_session(key)
            except Exception:
                pass
    if session is not None:
        try:
            await get_session_manager().delete_session(session.id)
        except Exception as exc:
            log.warning("A check-in's scratch session wasn't deleted", error=type(exc).__name__)


async def run(server: Any, ws: Any, data: dict) -> None:
    """The one chat frame of a check-in socket: the answer as an assistant
    ``chat_message`` (``NOTHING`` when there is nothing to read), then exactly
    one ``turn_end``. Refused as ``busy`` while the visitor's own turn runs."""
    from captain_claw.session import get_session_manager
    from captain_claw.speaker import CHAT_GRANT_FIELD, sanitize_grant, speaker_error
    from captain_claw.web_server import SpeakerCapacityError

    tid = str(data.get("_fd_turn", ""))[:32]
    principal = ws._speaker_principal
    home = None
    held = False
    helper = None
    scratch = None
    try:
        try:
            home = await server._get_speaker_agent(principal)
        except SpeakerCapacityError:
            await _send(server, ws, speaker_error("capacity", "This agent is at member capacity."))
            return
        if getattr(home, "_lane_busy", False):
            await _send(server, ws, speaker_error("busy", "Their previous message is still being answered."))
            return
        home._lane_busy = True  # no turn of theirs starts while the check reads their chat
        held = True
        context = await visitor_context(server, principal, getattr(home, "session", None))
        answer = NOTHING
        if context.strip():
            meta = {**server._speaker_session_metadata(principal), "checkin_scratch": True}
            scratch = await get_session_manager().create_session(name=f"checkin-{tid or 'x'}", metadata=meta)
            helper = await _helper(server, principal, scratch, home)
            prompt = build_prompt(context, local_time(str(data.get("content") or "")))
            answer = (await _ask(helper, principal, sanitize_grant(data.get(CHAT_GRANT_FIELD)), prompt)).strip() \
                or NOTHING
        await _send(server, ws, {"type": "chat_message", "role": "assistant", "content": answer,
                                 "timestamp": datetime.now(UTC).isoformat()})
    except Exception as exc:
        log.error("A check-in failed", error=type(exc).__name__)
        await _send(server, ws, speaker_error("invalid", "The check-in couldn't run."))
    finally:
        await _drop(server, helper, scratch)
        if held:
            home._lane_busy = False
        await _send(server, ws, {"type": "status", "status": "ready", "turn_end": tid})
