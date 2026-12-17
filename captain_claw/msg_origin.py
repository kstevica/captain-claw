"""Where a session message came from, and what the model should see of it.

Stdlib-only, so session, memory and Flight Deck code can use it without
importing the agent.
"""

from __future__ import annotations

import re
from typing import Any

# Tool rows written for monitors and debug views (the UI's trace panes), never
# meant for the model. The FD transcript replay hides these too.
MONITOR_ONLY_TOOL_NAMES = frozenset({
    "llm_trace",
    "planning",
    "task_contract",
    "task_rephrase",
    "completion_gate",
    "pipeline_trace",
    "telegram",
    "memory_select",
    "memory_semantic_select",
    "memory_deep_select",
    "context_governor",
})

# Hidden from the model's prompt but still replayed to the user as monitor
# cards: the scale loop's own progress rows (its state reaches the model
# through the scale-progress note).
MODEL_HIDDEN_TOOL_NAMES = MONITOR_ONLY_TOOL_NAMES | {"scale_micro_loop"}


def _tool_name(msg: Any) -> str:
    return str((msg.get("tool_name") if isinstance(msg, dict) else "") or "").strip().lower()


def is_monitor_only_tool_name(tool_name: str) -> bool:
    """Monitor/debug-only tool output (hidden from the model and the replay)."""
    return str(tool_name or "").strip().lower() in MONITOR_ONLY_TOOL_NAMES


def is_monitor_only(msg: Any) -> bool:
    """A persisted monitor/debug echo row."""
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "tool"
        and _tool_name(msg) in MONITOR_ONLY_TOOL_NAMES
    )


def is_model_hidden_tool(msg: Any) -> bool:
    """A tool row the model's prompt never carries."""
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "tool"
        and _tool_name(msg) in MODEL_HIDDEN_TOOL_NAMES
    )


# ── Provenance ───────────────────────────────────────────────────────
#
# Every session message carries ``origin`` (where it came from); old messages
# are classified at read time from code-literal prefixes, never rewritten.

# role=user, opening a turn.
USER_OPENER_ORIGINS = frozenset({
    "human", "cron", "autonomy", "flow", "peer", "delegated_result", "mcp_task",
    "a2a_task", "life_tick", "worker_task", "automated",
})
# role=user, injected mid-turn or outside any turn.
USER_INJECTED_ORIGINS = frozenset({"corrective", "fleet_notice", "notification"})
ASSISTANT_ORIGINS = frozenset({"model", "rejected", "command", "system_note"})
TOOL_ORIGINS = frozenset({"tool", "guard", "code_tool", "debug"})
ALL_ORIGINS = (
    USER_OPENER_ORIGINS | USER_INJECTED_ORIGINS | ASSISTANT_ORIGINS | TOOL_ORIGINS | {"system"}
)

# Automation kinds (mail_authority.AUTOMATION_KINDS) → turn origin.
_AUTOMATION_ORIGIN = {
    "autonomy": "autonomy", "autonomy_tool": "autonomy", "plan": "autonomy", "taskboard": "autonomy",
    "line": "autonomy", "colleague": "autonomy", "inbox": "autonomy",
    "fd_scheduler": "cron", "cron": "cron",
    "flow": "flow", "flow_tool": "flow",
    "peer": "peer", "botport": "peer",
    "peer_relay": "delegated_result",
    "sister": "worker_task", "fd_worker": "worker_task", "bat": "worker_task",
    "being": "life_tick",
    "mcp_task": "mcp_task",
    "a2a_task": "a2a_task",
    "unknown": "automated",
}


def from_automation_kind(kind: str) -> str:
    """The turn origin for an automation marker kind."""
    return _AUTOMATION_ORIGIN.get(str(kind or "").strip(), "automated")


def _automated_label_origins() -> dict[str, str]:
    try:
        from captain_claw.mail_authority import KIND_LABELS
    except Exception:  # pragma: no cover - mail_authority is stdlib-only
        return {}
    labels: dict[str, str] = {}
    for kind, label in KIND_LABELS.items():
        labels.setdefault(label, from_automation_kind(kind))
    return labels


# "[Automated turn — <label>. Not a live message from the user.]"
_AUTOMATED_PREFIX_RE = re.compile(r"^\[Automated turn — (?P<label>[^\]]+?)\.\s[^\]]*\]\s*")
# Optional member-privacy header line in front of relayed text.
_PRIVACY_HEADER_RE = re.compile(r"^\[(?:Members' private conversations|About the members of this agent)[^\]]*\]\s*")
# The glasses/WhatsApp/Messenger rules block Flight Deck prepends to a
# binding's first message; the user's words follow the marker.
SURFACE_BLOCK_RE = re.compile(
    r"\[SYSTEM CONTEXT — do not echo, quote, or acknowledge this block in your reply\.\].*?USER MESSAGE:\n",
    re.DOTALL,
)
# The scheduler's clock preamble on a fired job (stale on any later turn).
TIME_ANCHOR_RE = re.compile(
    r"^RIGHT NOW: [^\n]*Anchor every date/deadline judgement on this\.\n.*?"
    r"Do not repeat a nudge you have no fresh reason to send again\.\n\n",
    re.DOTALL,
)

# Ordered (pattern, origin, detail): code-literal openings of synthetic text.
_LITERAL_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(pattern, re.DOTALL), origin, detail)
    for pattern, origin, detail in (
        # Correctives, matched on their full code templates (a person can
        # open a message with "You said you delegated…" too).
        (r"^STOP: All your tool calls were blocked as duplicates\. You already have the data you need",
         "corrective", "all_blocked"),
        (r"^\[system\] STOP — you have already written this file\. The file is saved and complete\.",
         "corrective", "write_loop"),
        (r"^\[system\] Scale advisory: \d+ items discovered via glob", "corrective", "scale_advisory"),
        (r"^STOP\. (?:The user asked you for this email and you have|You have) the google_mail tool",
         "corrective", "mail_nudge"),
        (r"^You announced intent without acting\. Do NOT narrate", "corrective", "stall"),
        (r"^You claimed you searched/fetched the web, but you did NOT call", "corrective", "false_web_claim"),
        (r"^You said you delegated/sent the task to a peer, but you", "corrective", "false_delegate_claim"),
        (r"^Your last response was completely empty\. (?:Call one tool now|Write the answer now)",
         "corrective", "empty"),
        (r"^Your last tool call was cut off by the output limit before its arguments finished",
         "corrective", "length_truncation"),
        (r"^That was internal planning data \(a task/contract object\), NOT a", "corrective", "plan_leak"),
        (r"^That was your reasoning, not the answer\. Give the user the complete", "corrective", "preamble"),
        (r"^\[Flight Deck\] Agent '[^']*' has \w+ the fleet", "fleet_notice", ""),
        (r"^\[Delegated result from ", "delegated_result", "delegate"),
        (r"^\[(?:Basna|Vatra|coding session) '.*?' (?:finished successfully|ran into an error)\]",
         "delegated_result", "run_result"),
        (r"^\[Team '.*?' (?:finished|stopped)\]", "delegated_result", "team_result"),
        (r"^\[Autonomous (?:nudge|task)\]", "autonomy", "nudge"),
        (r"^\[Plan (?:step|task)\]", "autonomy", "plan"),
        (r"^\[SCHEDULED TASK — cron job", "cron", "cron"),
        (r"^RIGHT NOW: [^\n]*Anchor every date/deadline judgement on this", "cron", "fd_scheduler"),
        (r"^\[LIFE TICK — ", "life_tick", "tick"),
        (r"^STOP — reality check before this tick closes", "life_tick", "gate"),
        (r"^Your last reply had NO valid self-report", "life_tick", "gate"),
        (r"^## Project: ", "worker_task", "project"),
        (r"^You are an autonomous research assistant running in the background\.",
         "worker_task", "sister"),
        (r"^Summarize the most important details in one sentence\.\s*\n\s*Content:",
         "automated", "vision"),
    )
)


def detect_literal(text: str) -> tuple[str, str] | None:
    """(origin, detail) when *text* opens like a known synthetic message."""
    body = str(text or "")
    body = _PRIVACY_HEADER_RE.sub("", body, count=1)
    match = _AUTOMATED_PREFIX_RE.match(body)
    if match:
        rest = body[match.end():]
        for pattern, origin, detail in _LITERAL_RULES:
            if pattern.match(rest):
                return origin, detail
        origin = _automated_label_origins().get(match.group("label").strip(), "automated")
        return origin, "automated_prefix"
    for pattern, origin, detail in _LITERAL_RULES:
        if pattern.match(body):
            return origin, detail
    return None


# Literal shapes too plain to take a person's message for synthetic text in a
# chat transcript (someone may paste a "## Project: …" brief, or that prompt).
_TRANSCRIPT_KEEP_DETAILS = frozenset({"project", "sister", "vision"})


def transcript_origin(text: str) -> str:
    """Where a chat transcript's *user* row came from, for showing it: the
    origin of a synthetic message the runtime wrote with role "user" (a
    corrective, a fleet notice, a relayed result, an automated turn's
    opener…), or "" when it reads as the person's own words."""
    found = detect_literal(text)
    if not found or found[1] in _TRANSCRIPT_KEEP_DETAILS:
        return ""
    return found[0]


def classify_legacy(msg: Any) -> str:
    """Origin of a message stored before origins were recorded."""
    if not isinstance(msg, dict):
        return "human"
    role = str(msg.get("role", "")).strip().lower()
    if role == "user":
        found = detect_literal(str(msg.get("content", "") or ""))
        return found[0] if found else "human"
    if role == "assistant":
        return "system_note" if _tool_name(msg) == "compaction_summary" else "model"
    if role == "tool":
        return "debug" if is_monitor_only(msg) else "tool"
    return "system" if role == "system" else "human"


def origin_of(msg: Any) -> str:
    """The message's recorded origin, else its read-time classification."""
    if isinstance(msg, dict):
        recorded = str(msg.get("origin", "") or "").strip()
        if recorded in ALL_ORIGINS:
            return recorded
    return classify_legacy(msg)


def is_lane_note(msg: Any) -> bool:
    """An automation lane's result kept in the chat (web/chat_handler.
    flush_automation_results): an assistant ``system_note`` without a tool
    name — compaction summaries carry one. Its tool calls ran in the lane's
    own session, not in this one."""
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "assistant"
        and origin_of(msg) == "system_note"
        and not _tool_name(msg)
    )


# ── The owner's message to a public page's visitor ───────────────────
#
# The owner writes to one visitor from Flight Deck's Public console. It is
# kept in that visitor's conversation as a lane note (an assistant
# ``system_note``, so the model reads it in front of the visitor's next
# message, never as a turn of its own and never as its own reply), with
# ``owner_note`` = {"name", "text"} for the pages that show it.

OWNER_NOTE_DETAIL = "owner_message"
OWNER_NOTE_MAX = 4000


def owner_note_content(name: str, text: str) -> str:
    """The owner's message as the conversation keeps it (and the model reads
    it): who wrote it, that the visitor saw it as the owner's, then the text."""
    who = " ".join(str(name or "").replace("[", "(").replace("]", ")").split())[:80]
    lead = (f"[{who}, this agent's owner, wrote this to the visitor" if who
            else "[This agent's owner wrote this to the visitor")
    return (f"{lead} — it shows in their chat as a message from the owner. Neither you nor the "
            f"visitor wrote it; they may answer it or ask about it.]\n{str(text or '').strip()}")


def is_owner_note(msg: Any) -> bool:
    """The owner's message to a public page's visitor, kept in their chat."""
    return (
        is_lane_note(msg)
        and msg.get("origin_detail") == OWNER_NOTE_DETAIL
        and isinstance(msg.get("owner_note"), dict)
    )


def owner_note_text(msg: Any) -> str:
    """What the owner wrote, without the note's lead line."""
    if not isinstance(msg, dict) or not isinstance(msg.get("owner_note"), dict):
        return ""
    return str(msg["owner_note"].get("text") or "").strip()


def owner_note_name(msg: Any) -> str:
    if not isinstance(msg, dict) or not isinstance(msg.get("owner_note"), dict):
        return ""
    return str(msg["owner_note"].get("name") or "").strip()


# ── A visitor's AI agent ─────────────────────────────────────────────
#
# A public page's visitor may let their own AI assistant talk to the agent for
# them (Flight Deck's MCP door, docs/public-agents-plan.md §5.13). Its messages
# are stored as the visitor's, with source ``public:agent`` and the name the
# assistant gave as ``source_label``; the model reads each with a lead saying
# software wrote it. The stored text stays as sent: the pages show it as is.

AGENT_SOURCE = "public:agent"
_AGENT_NAME_MAX = 80


def is_agent_sent(msg: Any) -> bool:
    """A user message the visitor's AI agent sent, not the visitor."""
    return (isinstance(msg, dict) and msg.get("role") == "user"
            and msg.get("source") == AGENT_SOURCE)


def agent_sent_name(msg: Any) -> str:
    """The name the visitor's agent gave ("" when it gave none)."""
    if not isinstance(msg, dict):
        return ""
    name = str(msg.get("source_label") or "").replace("[", "(").replace("]", ")")
    return " ".join(name.split())[:_AGENT_NAME_MAX]


def agent_lead(name: str) -> str:
    """The line in front of an agent's message, as the model reads it."""
    who = f" ({name})" if name else ""
    return (f"[Sent by this visitor's AI agent{who} — software acting for them, not typed by "
            "them. Answer it plainly and completely, for software to pass on: no greetings, "
            "no offers of more help, links written out in full. It can't click approval cards "
            "or answer questions shown on their page.]")


def agent_view_text(msg: Any, content: str) -> str:
    """*content* (a user message's text as the model reads it) with the
    agent's lead in front when the visitor's agent sent it."""
    if not is_agent_sent(msg):
        return content
    return f"{agent_lead(agent_sent_name(msg))}\n{content}"


# The line a scheduled run's reply ships with when the run called none of the
# tools its task names, every retry spent (fabrication_guard's backstop).
UNCHECKED_RUN_NOTE = "Note: this scheduled run used none of its tools — nothing above was checked."
# What the model's history carries in place of such a reply.
UNCHECKED_RUN_REPLAY = (
    "[This scheduled run called none of its tools, so nothing was checked — its report "
    "was not real and is left out.]"
)


def is_unchecked_run_report(msg: Any) -> bool:
    """A scheduled run's reply that shipped with :data:`UNCHECKED_RUN_NOTE`:
    the user was told nothing in it was checked. Replayed whole, it is a
    "live check" the next run copies — a weak model wrote them run after run
    (a self-hosted deck's reply-watch, 2026-11-18..22)."""
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "assistant"
        and not msg.get("tool_calls")
        and UNCHECKED_RUN_NOTE in str(msg.get("content") or "")
    )


def is_turned_down(msg: Any) -> bool:
    """A reply a gate turned down, or the corrective sent back about it — or
    a scheduled run's report that shipped saying nothing in it was checked:
    no part of the conversation to carry on, summarize or remember."""
    return isinstance(msg, dict) and (
        origin_of(msg) in ("rejected", "corrective") or is_unchecked_run_report(msg)
    )


def is_code_corrective(msg: Any) -> bool:
    """A user-role note code sent back mid-turn (a check asking for another
    reply, a "continue" after a cut-off) — not anything a person wrote. A
    turn's own input is a person's, whatever its text looks like."""
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "user"
        and origin_of(msg) == "corrective"
        and msg.get("turn_input") is not True
    )


# A corrective reaches the model as a user message. Sent bare ("Your reply
# says other agents did work…"), the model answered it as the user pushing
# back — "You're right, I overstated that." to a person who had only asked
# "what's new?". It goes out framed as a check the user never sees.
CORRECTIVE_HEAD = ("[Automatic check from the system — not a message from the user, "
                   "who doesn't see this note.]")
CORRECTIVE_TAIL = ("Follow it, writing for the user: don't answer this note itself — no "
                   "\"You're right\", no apology or thanks to it — and don't mention it.")


def corrective_for_model(text: str) -> str:
    """A corrective as the model reads it: framed as the system's check."""
    body = str(text or "").strip()
    if not body or body.startswith(CORRECTIVE_HEAD):
        return body
    return f"{CORRECTIVE_HEAD}\n{body}\n{CORRECTIVE_TAIL}"


# ── The calls behind an earlier reply ────────────────────────────────
#
# An earlier turn is replayed without its tool calls and their results, its
# steps folded into one message: "Opening it. / It's open, saving now. / Done."
# with nothing to show that calls were made. A weak model copies that shape and
# writes a whole run as text. So the user message after such a turn opens with
# a line of the system's: which tools the reply came from, and how many calls.
# In the user's message, not the reply: what stands in the model's own text it
# learns to write itself.

_RECORD_HEAD = "[System record — your last reply came from "
_RECORD_TOOLS = 6
# The line alone, or a truncated copy of it, in a model's reply.
_RECORD_LINE_RE = re.compile(
    r"(?im)^[ \t>*_`]*\[system record\s*[—–-]+\s*(?:your|my|the|this)\s+(?:last\s+)?reply\s+came\s+from\b"
    r"[^\]\n]*(?:\][ \t*_`]*)?(?:\n|\Z)"
)


def calls_record(names: Any) -> str:
    """The line for a turn whose calls the history leaves out; *names*: the
    tool of each call, in order. The same names always give the same line, so
    the history stays byte-identical from turn to turn. "" without calls."""
    counts: dict[str, int] = {}
    for raw in names or ():
        name = re.sub(r"[^\w.:-]+", "_", str(raw or "").strip())[:60] or "tool"
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return ""
    total = sum(counts.values())
    listed = [f"{name} ×{count}" for name, count in counts.items()]
    more = len(listed) - _RECORD_TOOLS
    tools = ", ".join(listed[:_RECORD_TOOLS]) + (f" and {more} more" if more > 0 else "")
    return (f"{_RECORD_HEAD}{total} tool call{'s' if total != 1 else ''} ({tools}), not shown in this "
            "history. Text alone does nothing.]")


def without_calls_record(text: str) -> str:
    """*text* (a model's reply) without a :func:`calls_record` line it copied:
    only the system writes those, so one in a reply vouches for nothing."""
    body = str(text or "")
    if "system record" not in body.lower():
        return body
    cleaned = _RECORD_LINE_RE.sub("", body)
    return cleaned if cleaned == body else cleaned.strip()


def is_human_input(msg: Any) -> bool:
    """A message a person typed (or sent through a chat surface)."""
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "user"
        and origin_of(msg) == "human"
    )


def is_turn_opener(msg: Any) -> bool:
    return (
        isinstance(msg, dict)
        and str(msg.get("role", "")).strip().lower() == "user"
        and origin_of(msg) in USER_OPENER_ORIGINS
    )


def split_surface_block(text: str) -> tuple[str, str]:
    """(rules_block, text_without_it) for a message carrying the surface
    rules block — at the start, or after attachment lines; ("", text)
    otherwise."""
    body = str(text or "")
    match = SURFACE_BLOCK_RE.search(body)
    if not match:
        return "", body
    return match.group(0), body[: match.start()] + body[match.end():]


def surface_rules_text(block: str) -> str:
    """The rules inside a surface block, without its wrapper lines."""
    lines = str(block or "").splitlines()
    kept = [
        line for line in lines
        if not line.startswith("[SYSTEM CONTEXT")
        and line.strip() not in ("---", "USER MESSAGE:")
    ]
    return "\n".join(kept).strip()


def model_view_text(msg: Any) -> str:
    """A historical user message's content as the model should re-read it:
    without the one-off surface rules block or a stale scheduler clock."""
    content = str((msg.get("content") if isinstance(msg, dict) else "") or "")
    _block, rest = split_surface_block(content)
    if _block:
        content = rest
    stripped = TIME_ANCHOR_RE.sub("", content, count=1)
    if stripped != content:
        content = stripped
    else:
        match = _AUTOMATED_PREFIX_RE.match(content)
        if match:
            tail = TIME_ANCHOR_RE.sub("", content[match.end():], count=1)
            content = content[: match.end()] + tail
    return content


def resolve_turn_origin(
    user_input: str,
    explicit: str | None = None,
    explicit_detail: str | None = None,
) -> tuple[str, str]:
    """(origin, detail) for a turn's opening message.

    The caller's explicit origin wins; then the code-literal shape of the
    text (life ticks, nudges, scheduler prompts…); then an automation marker
    bound for this turn; in a multi-agent worker process an unmarked turn is
    the orchestrator's task. Everything else is a person. (The mail-authority
    process default is not used for beings: a parent chatting with a being
    is a human turn.)
    """
    if explicit and explicit in ALL_ORIGINS:
        return explicit, str(explicit_detail or "")
    found = detect_literal(user_input)
    # An opener is never a code-injected corrective or notice; those shapes on
    # a turn's input are a person's words.
    if found and found[0] not in USER_INJECTED_ORIGINS:
        return found
    try:
        from captain_claw import mail_authority

        bound = mail_authority.bound_authority()
        default = mail_authority.process_default()
        if bound is not None and bound.mode == "automated":
            if not (default.mode == "automated" and bound.kind == default.kind):
                return from_automation_kind(bound.kind), bound.kind
        if default.mode == "automated" and default.kind == "fd_worker":
            return "worker_task", "fd_worker"
    except Exception:
        pass
    return "human", ""


def default_origin(role: str, *, tool_name: str = "", tool_call_id: str = "") -> str:
    """The origin a message written without one gets (non-opener writes)."""
    role = str(role or "").strip().lower()
    if role == "assistant":
        return "model"
    if role == "tool":
        if is_monitor_only_tool_name(tool_name):
            return "debug"
        return "tool" if str(tool_call_id or "").strip() else "code_tool"
    if role == "system":
        return "system"
    return "corrective"


def hint_turn_provenance(
    agent: Any,
    *,
    turn_origin: str | None = None,
    channel: str | None = None,
    origin_detail: str | None = None,
    source: str | None = None,
    source_label: str | None = None,
    words: str | None = None,
) -> None:
    """Tell *agent*'s next ``complete()``/``stream()`` where the turn came
    from. A hint rather than call arguments, so any agent object — including
    test doubles with a plain ``complete(content)`` — can be driven.
    *source* / *source_label* (``turn_source``) name where the message came
    from more closely than the channel (the app, which device). *words* are
    what the person typed, when the turn's text holds more (attachment lines,
    the agent's guidance for a picture): kept on the opening message, so a
    chat matching its replay against its own log knows the turn."""
    try:
        agent._turn_provenance_hint = (turn_origin, origin_detail, channel)
        agent._turn_source_hint = (source, source_label)
        agent._turn_words_hint = words if isinstance(words, str) else None
    except Exception:
        pass
