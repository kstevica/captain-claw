"""Self-reflection system for Captain Claw.

Periodically generates self-improvement instructions by reviewing recent
interactions, memory, and task history.  Reflections are persisted as
timestamped Markdown files in ``~/.captain-claw/reflections/``.

The latest reflection is injected into the system prompt via the
``{reflection_block}`` placeholder.  Only the newest file matters so
the prompt stays lean.

Follows the personality.py pattern: dataclass -> markdown file -> mtime
caching -> prompt block with ``_esc()``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from captain_claw import msg_origin
from captain_claw.logging import get_logger

if TYPE_CHECKING:
    from captain_claw.agent import Agent

log = get_logger(__name__)

# Finish reasons that mean the reply stopped before it was done.
_CUT_OFF_FINISH_REASONS = frozenset({"length", "max_tokens", "interrupted"})

from captain_claw import serving as _serving

# The template's reflections while serving (serving.py): read, never written.
REFLECTIONS_DIR = _serving.agent_path("reflections")

# Auto-reflection cooldown in seconds (4 hours).
AUTO_REFLECT_COOLDOWN_SECONDS = 4 * 60 * 60

# Minimum messages since last reflection to trigger auto-reflect.
AUTO_REFLECT_MIN_MESSAGES = 20


# ── Data model ────────────────────────────────────────────────────────


@dataclass
class Reflection:
    """A single self-reflection record."""

    timestamp: str = ""  # ISO 8601
    summary: str = ""  # The self-improvement instructions
    topics_reviewed: list[str] = field(default_factory=list)
    token_usage: dict[str, int] = field(default_factory=dict)
    # "owner" when built only from the owner's own conversations — the only
    # kind a shared-agent member's prompt carries ("" = unknown: legacy,
    # merged from an import).
    source: str = ""


OWNER_SOURCE = "owner"


# ── Markdown serialization ────────────────────────────────────────────


def reflection_to_markdown(r: Reflection) -> str:
    """Serialize a ``Reflection`` to the canonical Markdown format."""
    lines: list[str] = []
    lines.append("# Reflection\n")
    lines.append("## Timestamp\n")
    lines.append(r.timestamp)
    lines.append("")
    lines.append("## Summary\n")
    lines.append(r.summary.strip())
    lines.append("")
    lines.append("## Topics Reviewed\n")
    for topic in r.topics_reviewed:
        lines.append(f"- {topic.strip()}")
    lines.append("")
    if r.token_usage:
        lines.append("## Token Usage\n")
        for key, value in r.token_usage.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    if r.source:
        lines.append("## Source\n")
        lines.append(r.source.strip())
        lines.append("")
    return "\n".join(lines)


def markdown_to_reflection(text: str) -> Reflection:
    """Parse a Markdown reflection file back to a ``Reflection`` dataclass.

    Only our own known ``## Section`` headers are treated as delimiters.
    Any markdown headers inside the LLM-generated summary are preserved
    as content.
    """
    _KNOWN_SECTIONS = {"timestamp", "summary", "topics reviewed", "token usage", "source"}

    sections: dict[str, str] = {}
    current_section: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        header_match = re.match(r"^##\s+(.+)$", line)
        if header_match:
            section_name = header_match.group(1).strip().lower()
            if section_name in _KNOWN_SECTIONS:
                # Flush previous section.
                if current_section is not None:
                    sections[current_section] = "\n".join(current_lines).strip()
                current_section = section_name
                current_lines = []
                continue
        if re.match(r"^#\s+Reflection\s*$", line):
            # Skip the top-level ``# Reflection`` heading only.
            continue
        current_lines.append(line)

    if current_section is not None:
        sections[current_section] = "\n".join(current_lines).strip()

    timestamp = sections.get("timestamp", "").strip()
    summary = sections.get("summary", "").strip()

    # Parse topics bullet list.
    topics_raw = sections.get("topics reviewed", "")
    topics: list[str] = []
    for item_line in topics_raw.splitlines():
        item_line = item_line.strip()
        if item_line.startswith("- "):
            item_line = item_line[2:].strip()
        elif item_line.startswith("* "):
            item_line = item_line[2:].strip()
        if item_line:
            topics.append(item_line)

    # Parse token usage.
    token_usage: dict[str, int] = {}
    usage_raw = sections.get("token usage", "")
    for item_line in usage_raw.splitlines():
        item_line = item_line.strip()
        if item_line.startswith("- "):
            item_line = item_line[2:].strip()
        if ": " in item_line:
            key, val = item_line.split(": ", 1)
            try:
                token_usage[key.strip()] = int(val.strip())
            except ValueError:
                pass

    return Reflection(
        timestamp=timestamp,
        summary=summary,
        topics_reviewed=topics,
        token_usage=token_usage,
        source=sections.get("source", "").strip().splitlines()[0].strip() if sections.get("source", "").strip() else "",
    )


# ── Dict conversion ──────────────────────────────────────────────────


def reflection_to_dict(r: Reflection) -> dict[str, Any]:
    """Convert a ``Reflection`` to a JSON-serializable dict."""
    return {
        "timestamp": r.timestamp,
        "summary": r.summary,
        "topics_reviewed": list(r.topics_reviewed),
        "token_usage": dict(r.token_usage),
        "source": r.source,
    }


# ── File I/O ──────────────────────────────────────────────────────────


def _safe_filename(timestamp: str) -> str:
    """Turn an ISO timestamp into a safe filename."""
    return timestamp.replace(":", "-").replace(" ", "_") + ".md"


def save_reflection(r: Reflection) -> Path:
    """Write a reflection to disk and return the file path."""
    global _cached_reflection, _cached_mtime

    if _serving.active():
        raise PermissionError(_serving.READ_ONLY_REFUSED)
    REFLECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(r.timestamp)
    path = REFLECTIONS_DIR / filename
    path.write_text(reflection_to_markdown(r), encoding="utf-8")

    # Invalidate cache so next load picks up the new file.
    _cached_reflection = r
    try:
        _cached_mtime = path.stat().st_mtime
    except OSError:
        _cached_mtime = 0.0

    # Into the owner's external memory too, when one is connected and
    # reflections are mirrored (off unless the person turns them on).
    try:
        from captain_claw import external_memory_client

        external_memory_client.mirror(
            "reflection", r.timestamp or filename, r.summary,
            title=f"how to work better ({(r.timestamp or '')[:10]})".strip(),
            created_at=r.timestamp,
            meta={"source": ("topics: " + ", ".join(r.topics_reviewed[:8])) if r.topics_reviewed else ""},
        )
    except Exception:
        pass

    return path


def list_reflections(limit: int = 50) -> list[Reflection]:
    """Return all reflections sorted newest-first, up to *limit*."""
    if not REFLECTIONS_DIR.is_dir():
        return []

    files = sorted(REFLECTIONS_DIR.glob("*.md"), reverse=True)
    result: list[Reflection] = []
    for f in files[:limit]:
        try:
            text = f.read_text(encoding="utf-8")
            result.append(markdown_to_reflection(text))
        except Exception:
            continue
    return result


def import_reflections_archive(
    items: list[dict[str, Any]],
    *,
    source_label: str = "imported",
) -> dict[str, int]:
    """Stage externally-supplied reflections under an ``imported/<source>/`` subdir.

    Critically, files are written to a subdirectory so ``load_latest_reflection()``
    (which only globs the top-level ``REFLECTIONS_DIR``) ignores them — the
    receiving agent's *active* personality is never overwritten silently.

    To promote one to active, the user must explicitly run a merge flow.
    Refused while serving: the reflections are the template's.
    Returns counters: stored, skipped_invalid, skipped_duplicate.
    """
    if _serving.active():
        raise PermissionError(_serving.READ_ONLY_REFUSED)
    stats = {"stored": 0, "skipped_invalid": 0, "skipped_duplicate": 0}
    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", source_label or "imported") or "imported"
    target_dir = REFLECTIONS_DIR / "imported" / safe_label
    target_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        if not isinstance(item, dict):
            stats["skipped_invalid"] += 1
            continue
        timestamp = str(item.get("timestamp", "")).strip()
        summary = str(item.get("summary", "")).strip()
        if not timestamp or not summary:
            stats["skipped_invalid"] += 1
            continue
        topics = item.get("topics_reviewed") or []
        if not isinstance(topics, list):
            topics = []
        token_usage = item.get("token_usage") or {}
        if not isinstance(token_usage, dict):
            token_usage = {}

        r = Reflection(
            timestamp=timestamp,
            summary=summary,
            topics_reviewed=[str(t) for t in topics],
            token_usage={k: int(v) for k, v in token_usage.items() if isinstance(v, (int, float))},
        )
        path = target_dir / _safe_filename(timestamp)
        if path.is_file():
            stats["skipped_duplicate"] += 1
            continue
        path.write_text(reflection_to_markdown(r), encoding="utf-8")
        stats["stored"] += 1

    return stats


def list_imported_reflections() -> list[dict[str, Any]]:
    """List every reflection staged under ``reflections/imported/<label>/``.

    Returns one entry per imported subdir with the parsed reflection objects
    inside, newest-first. Used by the Flight Deck merge UI and the
    ``/reflection merge`` slash command to let the user pick which imported
    personality to promote.
    """
    root = REFLECTIONS_DIR / "imported"
    if not root.is_dir():
        return []

    sources: list[dict[str, Any]] = []
    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        files = sorted(label_dir.glob("*.md"), reverse=True)
        entries: list[dict[str, Any]] = []
        for f in files:
            try:
                text = f.read_text(encoding="utf-8")
                r = markdown_to_reflection(text)
            except Exception:
                continue
            entries.append(
                {
                    "filename": f.name,
                    "path": f"{label_dir.name}/{f.name}",
                    "timestamp": r.timestamp,
                    "summary": r.summary,
                    "topics_reviewed": list(r.topics_reviewed),
                }
            )
        if entries:
            latest_mtime = 0.0
            try:
                latest_mtime = max(f.stat().st_mtime for f in files)
            except Exception:
                pass
            sources.append(
                {
                    "label": label_dir.name,
                    "count": len(entries),
                    "latest_mtime": latest_mtime,
                    "reflections": entries,
                }
            )
    sources.sort(key=lambda s: s.get("latest_mtime", 0.0), reverse=True)
    return sources


def load_imported_reflection(label: str, filename: str) -> Reflection | None:
    """Load a single imported reflection by ``<label>/<filename>``."""
    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", label or "")
    # Allow '+' in filenames so ISO timestamps with timezone offsets
    # (e.g. 2026-04-09T05-01-59+00-00.md) round-trip correctly.
    safe_filename = re.sub(r"[^A-Za-z0-9_.+-]", "_", filename or "")
    if not safe_label or not safe_filename:
        return None
    path = REFLECTIONS_DIR / "imported" / safe_label / safe_filename
    if not path.is_file():
        return None
    try:
        return markdown_to_reflection(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_reflection(timestamp: str) -> bool:
    """Delete a reflection by its timestamp.  Returns True if found."""
    global _cached_reflection, _cached_mtime

    if _serving.active() or not REFLECTIONS_DIR.is_dir():
        return False

    filename = _safe_filename(timestamp)
    path = REFLECTIONS_DIR / filename
    if path.is_file():
        path.unlink()
        # Invalidate cache.
        _cached_reflection = None
        _cached_mtime = 0.0
        return True
    return False


# ── Cached loading (mtime-based) ─────────────────────────────────────

_cached_reflection: Reflection | None = None
_cached_mtime: float = 0.0


def load_latest_reflection() -> Reflection | None:
    """Load the newest reflection from disk, using cache when unchanged."""
    global _cached_reflection, _cached_mtime

    if not REFLECTIONS_DIR.is_dir():
        return None

    files = sorted(REFLECTIONS_DIR.glob("*.md"), reverse=True)
    if not files:
        return None

    newest = files[0]
    try:
        mtime = newest.stat().st_mtime
    except OSError:
        return _cached_reflection

    if _cached_reflection is not None and mtime == _cached_mtime:
        return _cached_reflection

    try:
        text = newest.read_text(encoding="utf-8")
        _cached_reflection = markdown_to_reflection(text)
        _cached_mtime = mtime
    except Exception:
        _cached_reflection = None
        _cached_mtime = 0.0

    return _cached_reflection


_cached_owner: tuple[tuple[str, float], Reflection | None] | None = None


def load_latest_owner_reflection() -> Reflection | None:
    """The newest reflection built only from the owner's own conversations
    (``source == "owner"``) — what a shared-agent member's prompt may carry;
    None when there is none."""
    global _cached_owner

    if not REFLECTIONS_DIR.is_dir():
        return None
    files = sorted(REFLECTIONS_DIR.glob("*.md"), reverse=True)
    if not files:
        return None
    try:
        key = (files[0].name, files[0].stat().st_mtime)
    except OSError:
        key = (files[0].name, 0.0)
    if _cached_owner is not None and _cached_owner[0] == key:
        return _cached_owner[1]
    found: Reflection | None = None
    for f in files[:50]:
        try:
            r = markdown_to_reflection(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if r.source == OWNER_SOURCE and r.summary.strip():
            found = r
            break
    _cached_owner = (key, found)
    return found


# ── Prompt block rendering ────────────────────────────────────────────


def _esc(s: str) -> str:
    """Double curly braces for ``str.format_map`` safety."""
    return s.replace("{", "{{").replace("}", "}}")


def reflection_to_prompt_block(r: Reflection | None) -> str:
    """Render the latest reflection as a block for system prompt injection.

    Returns an empty string when no reflection exists (the template
    placeholder collapses cleanly).
    """
    if r is None or not r.summary.strip():
        return ""

    return (
        "\nSelf-reflection (latest self-assessment and improvement directives):\n"
        + _esc(r.summary.strip())
        + "\n"
    )


# ── LLM-based reflection generation ──────────────────────────────────


def _tool_call_label(call: Any) -> str:
    """A stored tool call as its name and, when it has one, its ``action``
    argument ("google_mail send")."""
    if not isinstance(call, dict):
        return "tool"
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = str(call.get("name") or fn.get("name") or "tool").strip()
    args: Any = call.get("arguments", fn.get("arguments"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (TypeError, ValueError):
            args = {}
    action = str(args.get("action") or "").strip() if isinstance(args, dict) else ""
    return f"{name} {action}".strip()


# How the transcript labels what isn't the model's own reply: an automation
# lane's result (its tool calls ran in that lane's session) and a compaction
# summary. Read as "[assistant]" lines with no call marker, both looked like
# claims made without a call.
_LANE_NOTE_LABEL = "automation result — another run; its tool calls ran there"
_OWNER_NOTE_LABEL = "the owner's message to this visitor — not the user's, not yours"
_SUMMARY_LABEL = "summary"
_CHECK_LABEL = "automatic check, not the user — the user never saw it"


def _reflection_transcript(messages: list[dict[str, Any]]) -> str:
    """Recent messages as the reflection reads them: ``[role] content``, and
    each tool call an assistant step made as ``[assistant → google_mail send]``.
    Without the calls, a reply that only CLAIMS an action ("**Sent** to Ana")
    reads exactly like one that did it — and a reflection written from such a
    turn taught the model to keep announcing actions it never took. A reply a
    check turned down is marked as rejected, and the check's note as the
    check's, not the user's; a lane's result and a compaction summary carry
    their own labels."""
    lines: list[str] = []
    for m in messages:
        role = m.get("role", "unknown")
        content = str(m.get("content", ""))[:500]
        calls = (m.get("tool_calls") or []) if role == "assistant" else []
        if content.strip() or not calls:
            if msg_origin.is_owner_note(m):
                label = _OWNER_NOTE_LABEL
            elif msg_origin.is_lane_note(m):
                label = _LANE_NOTE_LABEL
            elif role == "assistant" and str(m.get("tool_name") or "") == "compaction_summary":
                label = _SUMMARY_LABEL
            elif m.get("origin") == "rejected":
                label = f"{role} (rejected)"
            elif msg_origin.is_code_corrective(m):
                # Not the user's words: read as theirs, a check's note became
                # "when the owner points out an unsupported claim, …".
                label = _CHECK_LABEL
            else:
                label = role
            lines.append(f"[{label}] {content}")
        lines.extend(f"[assistant → {_tool_call_label(call)}]" for call in calls)
    return "\n".join(lines)


# ── Course (Phase 3): a goal the agent suggests for itself ────────────

_GOAL_LINE = re.compile(r"^[ \t]*GOAL_PROPOSAL:[ \t]*(\{.*\})[ \t]*$", re.MULTILINE)
_GOAL_LINE_ANY = re.compile(r"^[ \t]*GOAL_PROPOSAL:.*$\n?", re.MULTILINE)


def course_ask() -> str:
    """The reflection prompt's Course addendum — only under Flight Deck on the
    owner's own turns (``course_client.usable``); "" otherwise."""
    try:
        from captain_claw import course_client
        from captain_claw.tenant_context import load_course_context

        if not course_client.usable():
            return ""
        current = load_course_context(compact=True) or "You have no goals yet."
    except Exception:
        return ""
    return (
        "## Your course (optional)\n"
        f"{current}\n\n"
        "If — and only if — the work above clearly shows an outcome you should hold as a goal "
        "of your own (medium-term or short-term, serving one of the goals above when one fits), "
        "add ONE final line, exactly:\n"
        'GOAL_PROPOSAL: {"horizon": "medium" or "short", "title": "a few words", '
        '"success": "how you\'ll know it\'s done", "rationale": "why, in one sentence", '
        '"parent_id": "G:<id> of the goal it serves, or empty"}\n'
        "Your owner decides whether it goes on your course. Never suggest a goal about your own "
        "state, mood or behaviour, nor one already on your course. Most of the time, write no "
        "such line."
    )


def take_goal_proposal(text: str) -> tuple[str, dict[str, Any] | None]:
    """``(the reflection without any GOAL_PROPOSAL line, the first proposal)``.
    A proposal is kept only with a title and a medium or short horizon."""
    found = None
    m = _GOAL_LINE.search(text or "")
    if m:
        try:
            data = json.loads(m.group(1))
        except ValueError:
            data = None
        if isinstance(data, dict) and str(data.get("title") or "").strip() \
                and data.get("horizon") in ("medium", "short"):
            found = {"horizon": data["horizon"], "title": str(data["title"]).strip(),
                     "success": str(data.get("success") or "").strip(),
                     "rationale": str(data.get("rationale") or "").strip(),
                     "parent_id": str(data.get("parent_id") or "").strip()}
    return _GOAL_LINE_ANY.sub("", text or "").strip(), found


async def _send_goal_proposal(proposal: dict[str, Any]) -> None:
    """Hand the suggestion to Flight Deck; its rules (limits, duplicates, the
    owner's answer) decide what happens. Never raises."""
    try:
        from captain_claw import course_client

        await course_client.propose(scope="agent", **proposal)
        log.info("Goal suggested from a self-reflection", title=proposal["title"][:80])
    except Exception as exc:
        log.info("Goal suggestion not made", error=str(getattr(exc, "message", exc))[:200])


async def generate_reflection(agent: Agent) -> Reflection:
    """Generate a new self-reflection using the LLM.

    Gathers recent context (session messages, memory, previous reflection)
    and produces self-improvement instructions.
    """
    from captain_claw import learning_scope
    from captain_claw.config import get_config
    from captain_claw.llm import LLMResponse, Message
    from captain_claw.session import get_session_manager

    # A reflection is the owner's: built from the owner's own conversations
    # only, never a shared-agent member's (their chats teach the agent things
    # only they may read).
    if learning_scope.creator_for(agent) != learning_scope.OWNER:
        raise PermissionError("A reflection is built from the owner's own conversations only.")

    # 1. Load previous reflection. One that may hold members' conversations
    # (from before reflections were marked, on an agent that had members)
    # isn't carried into the owner's new one.
    prev = load_latest_reflection()
    carry = prev is not None
    if prev is not None and prev.source != OWNER_SOURCE:
        try:
            carry = not await learning_scope.had_members()
        except Exception:
            carry = False
    previous_summary = prev.summary.strip() if prev and carry else "No previous reflection."

    # 2. Gather recent session messages.
    recent_messages_text = ""
    topics: list[str] = []
    if agent.session and agent.session.messages:
        # PR D: members' private data never feeds shared reflections.
        from captain_claw import member_privacy
        messages = member_privacy.learnable(agent.session.messages)[-20:]  # Last 20 messages
        recent_messages_text = _reflection_transcript(messages)
        topics.append("recent conversation messages")

    # 3. Gather memory facts.
    memory_text = ""
    try:
        if agent.session and hasattr(agent, "session_manager"):
            sm = agent.session_manager
            if hasattr(sm, "get_memory_facts"):
                facts = await sm.get_memory_facts(limit=30)
                if facts:
                    memory_text = "\n".join(f"- {f}" for f in facts)
                    topics.append("memory facts")
    except Exception:
        pass

    # 4. Gather completed tasks/cron since last reflection.
    tasks_text = ""
    try:
        if hasattr(agent, "session_manager"):
            sm = agent.session_manager
            if hasattr(sm, "get_recent_cron_history"):
                since = prev.timestamp if prev else None
                history = await sm.get_recent_cron_history(since=since, limit=20)
                if history:
                    lines = [f"- {h.get('task_name', 'unknown')}: {h.get('status', '')}" for h in history]
                    tasks_text = "\n".join(lines)
                    topics.append("completed tasks/cron jobs")
    except Exception:
        pass

    # 4b. What the agent's tool calls did since then, counted by Flight Deck's
    # register: per tool, repeated failures, repeated calls. Owner turns only —
    # members' calls are theirs, as their messages are (step 2).
    tool_record_text = ""
    try:
        from captain_claw import tool_audit

        since_ts: float | None = None
        if prev and prev.timestamp:
            try:
                since_ts = datetime.fromisoformat(prev.timestamp).timestamp()
            except (ValueError, TypeError):
                since_ts = None
        tool_record_text = await tool_audit.reflection_digest(since_ts)
        if tool_record_text:
            topics.append("tool-call record")
    except Exception:
        pass

    if not topics:
        topics.append("general self-assessment")

    # 5. Build LLM messages.
    system_prompt = agent.instructions.load("reflection_system_prompt.md")
    user_prompt = agent.instructions.render(
        "reflection_user_prompt.md",
        previous_reflection=previous_summary,
        recent_messages=recent_messages_text or "(No recent messages available.)",
        memory_facts=memory_text or "(No memory facts available.)",
        tasks_summary=tasks_text or "(No task history available.)",
        tool_record=tool_record_text or "(No tool-call record available.)",
    )
    goal_ask = course_ask()
    if goal_ask:
        user_prompt = f"{user_prompt}\n\n{goal_ask}"

    messages = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=user_prompt),
    ]

    # 6. Call the LLM.
    cfg = get_config()
    max_tokens = min(1500, int(cfg.model.max_tokens))

    import time as _time
    t0 = _time.monotonic()

    response: LLMResponse = await agent._complete_with_guards(
        messages=messages,
        tools=None,
        interaction_label="reflection",
        max_tokens=max_tokens,
    )

    latency_ms = int((_time.monotonic() - t0) * 1000)
    # A reflection that ran out of room is half a reflection — or, from a
    # thinking model that used the whole budget thinking, its draft notes
    # ("Potential final 12 bullets: …"). The agent reads the latest one back
    # in its prompt, so it keeps the one it has; every caller reports the error.
    if str(getattr(response, "finish_reason", "") or "").strip().lower() in _CUT_OFF_FINISH_REASONS:
        raise RuntimeError(
            f"the reflection was cut off at the {max_tokens}-token output limit "
            "and was not saved; the previous one stays"
        )
    # A goal suggestion is a line for Flight Deck, never part of the reflection
    # the agent reads back in its prompt.
    summary, goal_proposal = take_goal_proposal((response.content or "").strip())
    if goal_proposal and goal_ask:
        await _send_goal_proposal(goal_proposal)
    usage = response.usage or {}

    # 7. Build and save reflection.
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reflection = Reflection(
        timestamp=now_iso,
        summary=summary,
        topics_reviewed=topics,
        token_usage={
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
        source=OWNER_SOURCE,
    )

    save_reflection(reflection)

    # 8. Log token usage.
    try:
        sm = get_session_manager()
        await sm.record_llm_usage(
            session_id=agent.session.id if agent.session else None,
            interaction="reflection",
            provider=str(getattr(agent.provider, "provider", "") or getattr(agent.provider, "provider_name", "") or ""),
            model=str(getattr(agent.provider, "model", "") or ""),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
            cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
            max_tokens=max_tokens,
            latency_ms=latency_ms,
            task_name="self_reflection",
            byok=bool(getattr(agent, "_byok_active", False)),
        )
    except Exception as exc:
        log.warning("Failed to record reflection LLM usage", error=str(exc))

    log.info(
        "Self-reflection generated",
        timestamp=now_iso,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )

    return reflection


# ── Personality-preserving merge ──────────────────────────────────────


async def merge_reflection_with_import(
    agent: Agent,
    *,
    label: str,
    filename: str | None = None,
) -> Reflection:
    """Merge an imported reflection into the active personality via LLM.

    Loads the current top-level reflection plus an imported reflection from
    ``reflections/imported/<label>/[<filename>]`` (newest in the subdir if
    ``filename`` is omitted) and asks the LLM to synthesize a new reflection
    that preserves the agent's current personality while absorbing new
    knowledge/directives from the imported one. The result is saved as a new
    top-level reflection (becoming the active personality).

    The imported file is left in place so the merge is reversible — the user
    can re-run it or pick a different imported bundle.
    """
    from captain_claw.config import get_config
    from captain_claw.llm import LLMResponse, Message
    from captain_claw.session import get_session_manager

    safe_label = re.sub(r"[^A-Za-z0-9_.-]", "_", label or "")
    if not safe_label:
        raise ValueError("label required")

    # 1. Locate the imported reflection.
    source_dir = REFLECTIONS_DIR / "imported" / safe_label
    if not source_dir.is_dir():
        raise FileNotFoundError(f"No imported reflections under label '{safe_label}'")

    if filename:
        # Preserve '+' so ISO timezone offsets in filenames match the real files.
        safe_filename = re.sub(r"[^A-Za-z0-9_.+-]", "_", filename)
        candidate = source_dir / safe_filename
        if not candidate.is_file():
            raise FileNotFoundError(f"Imported reflection not found: {safe_label}/{safe_filename}")
        source_path = candidate
    else:
        md_files = sorted(source_dir.glob("*.md"), reverse=True)
        if not md_files:
            raise FileNotFoundError(f"No .md files under imported/{safe_label}")
        source_path = md_files[0]

    try:
        imported = markdown_to_reflection(source_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse imported reflection: {exc}") from exc

    if not imported.summary.strip():
        raise ValueError("Imported reflection has an empty summary")

    # 2. Load the current active reflection (may be None on a fresh agent).
    current = load_latest_reflection()
    current_summary = current.summary.strip() if current else "(No existing reflection — this is the first personality directive.)"
    current_topics = ", ".join(current.topics_reviewed) if (current and current.topics_reviewed) else "(none)"
    imported_topics = ", ".join(imported.topics_reviewed) if imported.topics_reviewed else "(none)"

    # 3. Build merge prompt. Try a dedicated template first; fall back to
    #    an inline prompt if ops haven't added the template yet.
    try:
        system_prompt = agent.instructions.load("reflection_merge_system_prompt.md")
    except Exception:
        system_prompt = (
            "You are the agent's reflection synthesizer. You preserve the "
            "agent's existing personality, values, and working style while "
            "selectively absorbing useful knowledge, directives, and lessons "
            "from an imported reflection (from a peer agent on another "
            "machine). Your output is a new self-reflection that will replace "
            "the active personality. Output ONLY the merged reflection body "
            "in the same voice and format as the current reflection — no "
            "preamble, no meta-commentary, no headings beyond what the "
            "current reflection already uses."
        )

    try:
        user_prompt = agent.instructions.render(
            "reflection_merge_user_prompt.md",
            current_reflection=current_summary,
            current_topics=current_topics,
            imported_reflection=imported.summary.strip(),
            imported_topics=imported_topics,
            imported_label=safe_label,
            imported_timestamp=imported.timestamp or "(unknown)",
        )
    except Exception:
        user_prompt = (
            f"## Current reflection (active personality — preserve this voice)\n\n"
            f"{current_summary}\n\n"
            f"Current topics reviewed: {current_topics}\n\n"
            f"## Imported reflection (from peer agent '{safe_label}', "
            f"timestamp {imported.timestamp or 'unknown'})\n\n"
            f"{imported.summary.strip()}\n\n"
            f"Imported topics reviewed: {imported_topics}\n\n"
            f"## Task\n\n"
            f"Produce a NEW reflection that:\n"
            f"1. Keeps the active voice, tone, and core commitments of the "
            f"current reflection verbatim where they conflict with the import.\n"
            f"2. Absorbs any NEW factual knowledge, workflow improvements, "
            f"safety lessons, or explicit directives from the imported one "
            f"that don't contradict the current personality.\n"
            f"3. Explicitly rejects any import content that conflicts with "
            f"the active personality (do not mention the rejection in the "
            f"output — just drop it silently).\n"
            f"4. Is no longer than the current reflection + 30%.\n\n"
            f"Output only the merged reflection body."
        )

    messages = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=user_prompt),
    ]

    # 4. Call the LLM (reuses the same guards as generate_reflection).
    cfg = get_config()
    max_tokens = min(2000, int(cfg.model.max_tokens))

    import time as _time
    t0 = _time.monotonic()

    response: LLMResponse = await agent._complete_with_guards(
        messages=messages,
        tools=None,
        interaction_label="reflection_merge",
        max_tokens=max_tokens,
    )

    latency_ms = int((_time.monotonic() - t0) * 1000)
    summary = (response.content or "").strip()
    usage = response.usage or {}

    if not summary:
        raise RuntimeError("LLM returned empty merge result")

    # 5. Save as a new top-level reflection.
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    merged_topics: list[str] = ["merged from imported personality", f"source: {safe_label}"]
    if current and current.topics_reviewed:
        merged_topics.extend(current.topics_reviewed)
    for t in imported.topics_reviewed:
        if t not in merged_topics:
            merged_topics.append(t)

    merged = Reflection(
        timestamp=now_iso,
        summary=summary,
        topics_reviewed=merged_topics,
        token_usage={
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    )
    save_reflection(merged)

    # 6. Record usage.
    try:
        sm = get_session_manager()
        await sm.record_llm_usage(
            session_id=agent.session.id if agent.session else None,
            interaction="reflection_merge",
            provider=str(getattr(agent.provider, "provider", "") or getattr(agent.provider, "provider_name", "") or ""),
            model=str(getattr(agent.provider, "model", "") or ""),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
            cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
            max_tokens=max_tokens,
            latency_ms=latency_ms,
            task_name="reflection_merge",
            byok=bool(getattr(agent, "_byok_active", False)),
        )
    except Exception as exc:
        log.warning("Failed to record reflection_merge LLM usage", error=str(exc))

    log.info(
        "Reflection merged from imported source",
        source=safe_label,
        source_file=source_path.name,
        timestamp=now_iso,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )

    return merged


# ── Auto-reflection trigger ───────────────────────────────────────────


async def maybe_auto_reflect(agent: Agent) -> Reflection | None:
    """Conditionally trigger a self-reflection after an agent turn.

    Runs only when:
      - At least ``AUTO_REFLECT_COOLDOWN_SECONDS`` since last reflection
      - At least ``AUTO_REFLECT_MIN_MESSAGES`` in the current session

    Returns the new Reflection or None if skipped (always, while serving:
    the reflections are the template's).
    """
    if not _serving.job_allowed("reflection"):
        return None
    try:
        # Never from a shared-agent member's conversation (nor one whose
        # person can't be told): only the owner's own use shapes the
        # reflection every prompt carries.
        from captain_claw import learning_scope

        if learning_scope.creator_for(agent) != learning_scope.OWNER:
            return None
        # Check session has enough messages.
        if not agent.session or len(agent.session.messages) < AUTO_REFLECT_MIN_MESSAGES:
            return None

        # Check cooldown.
        prev = load_latest_reflection()
        if prev and prev.timestamp:
            try:
                last_dt = datetime.fromisoformat(prev.timestamp)
                now = datetime.now(timezone.utc)
                elapsed = (now - last_dt).total_seconds()
                if elapsed < AUTO_REFLECT_COOLDOWN_SECONDS:
                    return None
            except (ValueError, TypeError):
                pass  # Can't parse timestamp — allow reflection.

        log.info("Auto-reflection triggered")
        return await generate_reflection(agent)

    except Exception as exc:
        log.warning("Auto-reflection failed (non-fatal)", error=str(exc))
        return None
