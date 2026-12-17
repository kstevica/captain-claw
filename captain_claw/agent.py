"""Agent orchestration for Captain Claw."""

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from captain_claw.agent_chunked_processing_mixin import AgentChunkedProcessingMixin
from captain_claw.agent_completion_mixin import AgentCompletionMixin
from captain_claw.agent_context_governor_mixin import AgentContextGovernorMixin
from captain_claw.agent_context_mixin import AgentContextMixin
from captain_claw.agent_file_ops_mixin import AgentFileOpsMixin
from captain_claw.agent_guard_mixin import AgentGuardMixin
from captain_claw.agent_model_mixin import AgentModelMixin
from captain_claw.agent_orchestration_mixin import AgentOrchestrationMixin
from captain_claw.agent_pipeline_mixin import AgentPipelineMixin
from captain_claw.agent_playbook_mixin import AgentPlaybookMixin
from captain_claw.agent_reasoning_mixin import AgentReasoningMixin
from captain_claw.agent_research_mixin import AgentResearchMixin
from captain_claw.agent_scale_detection_mixin import AgentScaleDetectionMixin
from captain_claw.agent_scale_loop_mixin import AgentScaleLoopMixin
from captain_claw.agent_session_mixin import AgentSessionMixin
from captain_claw.agent_skills_mixin import AgentSkillsMixin
from captain_claw.agent_tool_loop_mixin import AgentToolLoopMixin
from captain_claw.config import get_config
from captain_claw.file_registry import FileRegistry
from captain_claw.instructions import InstructionLoader
from captain_claw.llm import LLMProvider, Message
from captain_claw.llm_session_logger import get_llm_session_logger
from captain_claw.session import Session, get_session_manager
from captain_claw.tools import get_tool_registry

# mrav_mode.txt cache: path → (mtime, tri-state). Mirrors the eco/nano
# runtime-flag pattern in InstructionLoader (mtime-guarded re-read so the
# Flight Deck toggle takes effect without a restart).
_MRAV_FLAG_CACHE: dict[str, tuple[float, bool | None]] = {}

# Monitor outputs routed through _emit_tool_output (live UI cards + the trace
# log), and the subset still persisted as session rows because something reads
# them back: the rephrase is replayed into the transcript, the scale loop's
# progress rows replay as monitor cards.
_TRACED_TOOL_OUTPUTS = frozenset({
    "planning", "task_contract", "task_rephrase", "completion_gate", "scale_micro_loop",
    "memory_select", "memory_semantic_select", "memory_deep_select",
})
_PERSISTED_TOOL_OUTPUTS = frozenset({"task_rephrase", "scale_micro_loop"})
# Entries kept in session.metadata["pipeline_trace"].
_PIPELINE_TRACE_CAP = 300


def _mrav_flag_state(path: Path | None = None) -> bool | None:
    """Tri-state Mrav runtime flag: True/False from mrav_mode.txt, None when absent.

    None means "no runtime override" — the caller falls back to config.
    Unlike eco/nano (present=on), this flag stores an explicit on/off so it
    can also force-disable an agent whose config.yaml enables mrav.
    """
    if path is None:
        try:
            from captain_claw import serving

            path = serving.agent_file("mrav_mode.txt")  # the template's while serving
        except Exception:
            path = Path("/tmp/.captain-claw/mrav_mode.txt")
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        _MRAV_FLAG_CACHE.pop(key, None)
        return None
    except Exception:
        cached = _MRAV_FLAG_CACHE.get(key)
        return cached[1] if cached else None
    cached = _MRAV_FLAG_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        text = path.read_text(encoding="utf-8").strip().lower()
    except Exception:
        return cached[1] if cached else None
    if text in ("on", "true", "1", "yes"):
        state: bool | None = True
    elif text in ("off", "false", "0", "no"):
        state = False
    else:
        state = None
    _MRAV_FLAG_CACHE[key] = (mtime, state)
    return state



def _env_max_iterations(default: int) -> int:
    """Per-message tool-call budget: ``CLAW_MAX_ITERATIONS`` when it is a positive
    integer, else *default*."""
    try:
        value = int(str(os.environ.get("CLAW_MAX_ITERATIONS", "")).strip() or 0)
    except ValueError:
        return default
    return value if value > 0 else default

class Agent(
    AgentOrchestrationMixin,
    AgentCompletionMixin,
    AgentFileOpsMixin,
    AgentContextMixin,
    AgentContextGovernorMixin,
    AgentGuardMixin,
    AgentModelMixin,
    AgentPipelineMixin,
    AgentReasoningMixin,
    AgentResearchMixin,
    AgentScaleDetectionMixin,
    AgentScaleLoopMixin,
    AgentChunkedProcessingMixin,
    AgentSessionMixin,
    AgentSkillsMixin,
    AgentPlaybookMixin,
    AgentToolLoopMixin,
):
    """Main agent orchestrator."""

    # The latest message handed to complete()/stream(). Only a soft fallback
    # for mail_authority.human_turn_text (nudges) — never stored or forwarded
    # intent, which reads the bound ContextVar only.
    _turn_user_text: str = ""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        status_callback: Callable[[str], None] | None = None,
        tool_output_callback: Callable[[str, dict[str, Any], str], None] | None = None,
        approval_callback: Callable[[str], bool] | None = None,
        thinking_callback: Callable[[str, str, str], None] | None = None,
        tool_stream_callback: Callable[[str], None] | None = None,
        narration_callback: Callable[[str, int], None] | None = None,
    ):
        """Initialize the agent.

        Args:
            provider: Optional LLM provider override
            status_callback: Optional runtime status callback
            approval_callback: Optional callback for guard approval prompts
            thinking_callback: Optional callback for inline thinking/reasoning updates
            tool_stream_callback: Optional callback for streaming tool output chunks
        """
        self.provider = provider
        self.status_callback = status_callback
        self.tool_output_callback = tool_output_callback
        self.approval_callback = approval_callback
        self.playbook_approval_callback: Callable[[str], Any] | None = None
        self.thinking_callback = thinking_callback
        self._tool_stream_callback = tool_stream_callback
        self.narration_callback = narration_callback
        self.response_stream_callback: Callable[[str], None] | None = None
        self.tools = get_tool_registry()
        self.tools.set_approval_callback(self.approval_callback)
        self.runtime_base_path = Path.cwd().resolve()
        cfg = get_config()
        self.workspace_base_path = cfg.resolved_workspace_path(self.runtime_base_path)
        self.tools.set_runtime_base_path(self.workspace_base_path)
        self.session_manager = get_session_manager()
        self.session: Session | None = None
        self._initialized = False
        # Max tool calls per message. CLAW_MAX_ITERATIONS lets a spawner raise it — Vatra
        # workers run with the scale loop off, so its iteration bumps no longer apply.
        self.max_iterations = _env_max_iterations(40)
        self.last_usage: dict[str, int] = self._empty_usage()
        self.total_usage: dict[str, int] = self._empty_usage()
        self.last_context_window: dict[str, int | float] = {}
        self._last_memory_debug_signature: str | None = None
        self.pipeline_mode: str = "loop"  # "loop" (fast/simple) | "contracts" (planner+critic)
        self.planning_enabled: bool = False
        self.plan_mode_auto: bool = False  # /planning on: auto-route chat → /plan + /plan-execute
        self.plan_mode_level: str = "plain"  # plain | enriched | insightful | complete
        self._is_worker: bool = False  # Set True for orchestrator worker agents
        self._last_complete_success: bool = True  # Updated by finish() in complete()
        self._last_complete_cancelled: bool = False  # The user's Stop ended the last complete()
        self.monitor_trace_llm: bool = bool(getattr(cfg.ui, "monitor_trace_llm", False))
        self.monitor_trace_pipeline: bool = bool(getattr(cfg.ui, "monitor_trace_pipeline", True))
        self.instructions = InstructionLoader()
        self._provider_override = provider is not None
        self._runtime_model_details: dict[str, Any] = {}
        self._skills_snapshot_cache = None
        self.memory = None
        self._last_semantic_memory_debug_signature: str | None = None
        # File registry for cross-task/cross-session file path resolution.
        # Set per orchestration run or per session for single-agent mode.
        self._file_registry: FileRegistry | None = None
        # External cancellation event — set by the UI layer (TUI/web) when
        # the user presses Ctrl+C / ESC or sends a cancel WS message.
        # The main iteration loop checks this at the top of every iteration
        # and breaks cleanly rather than running to completion.
        self.cancel_event: asyncio.Event = asyncio.Event()
        # LLM session logger — writes every LLM call to logs/<session>/session_log.md
        self.llm_session_logging: bool = bool(getattr(cfg.logging, "llm_session_logging", False))
        self._llm_logger = get_llm_session_logger(self.workspace_base_path / "logs")
        self._refresh_runtime_model_details(source="startup")

    @staticmethod
    def _empty_usage() -> dict[str, int]:
        """Create an empty usage bucket."""
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

    @staticmethod
    def _is_monitor_only_tool_name(tool_name: str) -> bool:
        """Whether tool output is monitor-only and should not feed model context."""
        from captain_claw.msg_origin import is_monitor_only_tool_name

        return is_monitor_only_tool_name(tool_name)

    # ── Activity timing ──────────────────────────────────────────────
    # We stamp a few coarse timestamps into session metadata so the agent
    # always knows, in addition to the current clock, when things last
    # happened: the last real user message, its own last reply, and the
    # last automated (cron/scheduler) run. Injected into the system prompt
    # each turn so the model can reason about idle gaps and recency.

    def _record_timing_event(self, kind: str) -> None:
        """Stamp a timing event (UTC ISO) into ``session.metadata['timing']``."""
        if not self.session or not isinstance(self.session.metadata, dict):
            return
        timing = self.session.metadata.get("timing")
        if not isinstance(timing, dict):
            timing = {}
            self.session.metadata["timing"] = timing
        from datetime import datetime
        now_iso = datetime.now(UTC).isoformat()
        # The turn's own message is stamped before its prompt is built, so
        # "last user message" always reads "just now"; keep the one before it
        # so the idle gap stays visible.
        if kind == "last_user_msg_at" and timing.get(kind):
            timing["prev_user_msg_at"] = timing[kind]
        timing[kind] = now_iso
        # First activity we ever see for this session doubles as its start.
        timing.setdefault("session_started_at", now_iso)

    @staticmethod
    def _humanize_age(seconds: float) -> str:
        """Compact relative-age string: '12s', '5m', '3h', '2d' ago."""
        s = int(max(0, seconds))
        if s < 60:
            return f"{s}s ago" if s else "just now"
        m = s // 60
        if m < 60:
            return f"{m}m ago"
        h = m // 60
        if h < 24:
            return f"{h}h ago"
        return f"{h // 24}d ago"

    @staticmethod
    def _humanize_until(seconds: float) -> str:
        """Compact forward-looking string: 'in 5m', 'in 3h', 'in 2d'.

        Rounds to the nearest unit (not floor) so an ETA a few microseconds
        under 2h reads 'in 2h', not a misleading 'in 1h'."""
        s = max(0.0, float(seconds))
        if s < 60:
            return "in <1m"
        minutes = s / 60
        if minutes < 60:
            return f"in {round(minutes)}m"
        hours = minutes / 60
        if hours < 24:
            return f"in {round(hours)}h"
        return f"in {round(hours / 24)}d"

    @staticmethod
    def _part_of_day(hour: int) -> str:
        """Map an hour (0-23) to a coarse part-of-day label."""
        if 5 <= hour < 12:
            return "morning"
        if 12 <= hour < 17:
            return "afternoon"
        if 17 <= hour < 22:
            return "evening"
        return "night"

    def _build_timing_block(self, detail_level: str = "normal") -> str:
        """Render the activity-timing lines for the system prompt.

        Returns ``""`` for nano prompts or when nothing has been recorded."""
        if detail_level == "nano":
            return ""
        if not self.session or not isinstance(self.session.metadata, dict):
            return ""
        timing = self.session.metadata.get("timing")
        if not isinstance(timing, dict) or not timing:
            return ""
        from datetime import datetime
        now = datetime.now(UTC)

        def _ago(iso: str) -> str | None:
            try:
                dt = datetime.fromisoformat(str(iso))
            except (ValueError, TypeError):
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return self._humanize_age((now - dt).total_seconds())

        # Next scheduled/cron run ETA (forward-looking), from the cache the
        # async refresh populated before this turn.
        next_cron = getattr(self, "_next_cron_cache", None)
        next_run_str = ""
        if isinstance(next_cron, dict) and next_cron.get("eta_iso"):
            try:
                dt = datetime.fromisoformat(str(next_cron["eta_iso"]))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                until = self._humanize_until((dt - now).total_seconds())
                label = str(next_cron.get("label", "") or "").strip()
                next_run_str = f"{until} ({label})" if label else until
            except (ValueError, TypeError):
                next_run_str = ""

        # Part-of-day + weekday, from the user's LOCAL time (the absolute clock
        # is already in the system-info block; this is a derived tone hint).
        # Use the configured timezone, not naive now() — on the UTC server the
        # latter would name the wrong weekday/part-of-day for the user.
        try:
            from captain_claw.config import get_config
            from captain_claw.system_info import user_local_now

            local_now = user_local_now(get_config().context.timezone or None)
        except Exception:
            local_now = datetime.now()
        weekday = local_now.strftime("%A")
        is_weekend = local_now.weekday() >= 5
        part = self._part_of_day(local_now.hour)
        when_str = f"{weekday} {part}" + (" (weekend)" if is_weekend else "")

        # Conversation cadence: user+assistant message count this session.
        msg_count = 0
        try:
            msg_count = sum(
                1 for m in (self.session.messages or [])
                if str(m.get("role", "")).strip().lower() in ("user", "assistant")
            )
        except Exception:
            msg_count = 0

        # (key, full label, compact label)
        rows = (
            ("last_user_msg_at", "Last user message", "user"),
            ("prev_user_msg_at", "Previous user message", "prev user"),
            ("last_assistant_at", "Last reply", "reply"),
            ("last_cron_at", "Last scheduled/cron run", "cron"),
            ("session_started_at", "Session started", "started"),
        )
        if detail_level == "micro":
            parts = [
                f"{compact} {_ago(timing[key])}"
                for key, _full, compact in rows
                if timing.get(key) and _ago(timing[key])
            ]
            parts.append(when_str.lower())
            if msg_count:
                parts.append(f"{msg_count} msgs")
            if next_run_str:
                parts.append(f"next {next_run_str}")
            return ("Activity: " + " | ".join(parts)) if parts else ""
        lines = []
        for key, full, _compact in rows:
            iso = timing.get(key)
            if not iso:
                continue
            ago = _ago(iso)
            if not ago:
                continue
            lines.append(f"- {full}: {ago}")
        lines.append(f"- Local time: {when_str}")
        if msg_count:
            lines.append(f"- Conversation: {msg_count} messages this session")
        if next_run_str:
            lines.append(f"- Next scheduled run: {next_run_str}")
        if not lines:
            return ""
        return "Activity timing:\n" + "\n".join(lines)

    @staticmethod
    def _accumulate_usage(target: dict[str, int], usage: dict[str, int] | None) -> None:
        """Add usage values into target totals."""
        if not usage:
            return
        prompt = int(usage.get("prompt_tokens", 0))
        completion = int(usage.get("completion_tokens", 0))
        total = int(usage.get("total_tokens", prompt + completion))
        target["prompt_tokens"] += prompt
        target["completion_tokens"] += completion
        target["total_tokens"] += total
        # Cache tokens (Anthropic via LiteLLM)
        target.setdefault("cache_creation_input_tokens", 0)
        target.setdefault("cache_read_input_tokens", 0)
        target["cache_creation_input_tokens"] += int(usage.get("cache_creation_input_tokens", 0))
        target["cache_read_input_tokens"] += int(usage.get("cache_read_input_tokens", 0))

    def _finalize_turn_usage(self, turn_usage: dict[str, int]) -> None:
        """Persist usage for the last turn and aggregate global totals."""
        self.last_usage = turn_usage
        self._accumulate_usage(self.total_usage, turn_usage)

    def _set_runtime_status(self, status: str) -> None:
        """Forward runtime status updates when callback is configured."""
        if self.status_callback:
            try:
                self.status_callback(status)
            except Exception:
                pass

    def _emit_thinking(self, text: str, tool: str = "", phase: str = "tool") -> None:
        """Forward inline thinking/reasoning updates to the UI."""
        if self.thinking_callback:
            try:
                self.thinking_callback(text, tool, phase)
            except Exception:
                pass

    def _emit_narration(self, text: str, iteration: int = 0) -> bool:
        """Forward an intermediate narration blurb — the short text the model
        emits alongside its tool calls (e.g. "Now let me apply the edits…") — to
        the UI and channel bridges as a LIVE progress event, so the user sees
        what's happening during a long task instead of only at the end.

        Returns True when a callback is wired, so the caller can skip folding
        the same text into the final combined answer (avoids showing it twice)."""
        # Buffer narration for the conversation-topics classifier (comms output).
        try:
            from captain_claw.conversation_topics import record_narration
            record_narration(self, text)
        except Exception:
            pass
        cb = getattr(self, "narration_callback", None)
        if not cb:
            return False
        # A line in English for a person who writes another language is not
        # shown ("Starting to collect…" in a Croatian chat). It still counts
        # as handled: folded into the answer it would land there instead.
        try:
            from captain_claw import narration_language

            hidden = narration_language.out_of_language(
                text, narration_language.last_human_text(self.session))
        except Exception:
            hidden = False
        if hidden:
            return True
        try:
            cb(text, iteration)
        except Exception:
            pass
        return True

    def _emit_jev_narration(self, text: str, source: str = "jev") -> bool:
        """Jev's decision as a narration line for the chat's step list
        (jev_narration), marked ``source="jev"`` — or another deck decision
        marked with its own *source* ("steps": a raised step limit, which the
        chat shows as a plain line). Only a narration callback
        that takes a ``source`` gets it — the web UI's; Telegram's doesn't —
        and the channel relay and Basna/Vatra's board skip it. Never saved
        into the session, never folded into the answer."""
        cb = getattr(self, "narration_callback", None)
        if not cb or not str(text or "").strip():
            return False
        try:
            import inspect

            params = inspect.signature(cb).parameters
            takes = "source" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            takes = False
        if not takes:
            return False
        try:
            cb(str(text).strip(), 0, source=source or "jev")
        except Exception:
            return False
        return True

    def _emit_tool_output(self, tool_name: str, arguments: dict[str, Any], output: str) -> None:
        """Forward raw tool output to UI callback when configured."""
        if tool_name == "completion_gate" and isinstance(arguments, dict) and arguments.get("passed") is False:
            # A gate that kept the turn from finishing (a file not written, a
            # script never run…): the turn register keeps which one.
            from captain_claw import turn_register
            turn_register.note_check("completion_gate", "sent_back", str(arguments.get("step") or ""))
        if self.session and tool_name in _TRACED_TOOL_OUTPUTS:
            # Only rows something reads back are persisted: the rephrase
            # (shown on transcript replay) and the scale loop's progress
            # cards. The rest reach the live monitor only — stored, they were
            # half of a session's messages and fed compaction and semantic
            # memory with retrieval dumps.
            if tool_name in _PERSISTED_TOOL_OUTPUTS:
                self._add_session_message(
                    role="tool",
                    content=str(output or ""),
                    tool_name=tool_name,
                    tool_arguments=arguments if isinstance(arguments, dict) else {},
                )
            if self.monitor_trace_pipeline:
                trace_payload = self._build_pipeline_trace_payload(
                    source_tool=tool_name,
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
                self._record_pipeline_trace(trace_payload)
        if not self.tool_output_callback:
            return
        try:
            self.tool_output_callback(tool_name, arguments, output)
        except Exception:
            pass

    def _record_pipeline_trace(self, payload: dict[str, Any]) -> None:
        """Append a compact trace entry to the session's capped trace log
        (``session.metadata["pipeline_trace"]``, read by ``/session export``)."""
        if not self.session or not isinstance(self.session.metadata, dict):
            return
        trace = self.session.metadata.get("pipeline_trace")
        if not isinstance(trace, list):
            trace = []
        # Long strings (a memory query carries the whole turn's text) are
        # clipped: the log is for tracing the pipeline, not a transcript.
        entry = {
            key: (value[:200] + "…" if isinstance(value, str) and len(value) > 200 else value)
            for key, value in payload.items()
        }
        entry["timestamp"] = datetime.now(UTC).isoformat()
        trace.append(entry)
        if len(trace) > _PIPELINE_TRACE_CAP:
            del trace[: len(trace) - _PIPELINE_TRACE_CAP]
        self.session.metadata["pipeline_trace"] = trace

    def _log_llm_call(
        self,
        interaction_label: str,
        messages: list[Message],
        response: Any,
        tools_enabled: bool = False,
        max_tokens: int | None = None,
        instruction_files: list[str] | None = None,
    ) -> None:
        """Write an LLM call entry to the file-based session log."""
        from captain_claw import serving

        # Never while serving, whatever a session asked: it holds the
        # template's whole prompt, in a folder the user's tools can read.
        if not self.llm_session_logging or serving.active():
            return
        try:
            # Ensure logger is pointed at the current session
            slug = self._current_session_slug()
            self._llm_logger.set_session(slug)

            # Drain recently-loaded instruction files if not explicitly provided.
            if not instruction_files:
                instruction_files = self.instructions.drain_recent_files()

            model = str(getattr(self.provider, "model", "") or "")
            self._llm_logger.log_call(
                interaction_label=interaction_label,
                model=model,
                messages=messages,
                response=response,
                instruction_files=instruction_files,
                tools_enabled=tools_enabled,
                max_tokens=max_tokens,
            )
        except Exception:
            pass

    # ── Mrav micro runtime (docs/mrav-micro-agent-plan.md) ──────────────
    # Parallel small-model loop: when `mrav.enabled` is set in config, the
    # chat surface delegates to MravRuntime. Everything else about this
    # Agent — session store, callbacks, web/WS wiring — stays identical,
    # and with the flag off these overrides are pure pass-throughs.

    def _mrav_enabled(self) -> bool:
        # A shared-agent member's instance always runs the classic loop: its
        # tool allowlist, prompt and privacy rules are built around it.
        if getattr(self, "_speaker_scoped", False) is True:
            return False
        # Runtime flag file (Flight Deck toggle, like eco/nano) overrides
        # config in BOTH directions: "on" enables a classic-spawned agent,
        # "off" disables a mrav-spawned one. Absent → config decides.
        flag = _mrav_flag_state()
        if flag is not None:
            return flag
        try:
            cfg = get_config()
            # `is True` on purpose: a mocked/partial config must never route
            # chat into the micro runtime by accident (mock attrs are truthy).
            return getattr(getattr(cfg, "mrav", None), "enabled", False) is True
        except Exception:
            return False

    def _set_turn_origin(
        self,
        user_input: str,
        turn_origin: str | None,
        channel: str | None,
        origin_detail: str | None,
    ) -> None:
        """Record where this turn came from; its opening message carries it.

        Arguments win; otherwise a hint left by the caller
        (``msg_origin.hint_turn_provenance``) fills in. The hint is consumed."""
        from captain_claw import mac_ledger, msg_origin

        from captain_claw import turn_source

        mac_ledger.begin(self)         # nothing done on the person's Mac yet in this turn
        hint = getattr(self, "_turn_provenance_hint", None)
        self._turn_provenance_hint = None
        if isinstance(hint, tuple) and len(hint) == 3:
            turn_origin = turn_origin or hint[0]
            origin_detail = origin_detail or hint[1]
            channel = channel or hint[2]
        origin, detail = msg_origin.resolve_turn_origin(user_input, turn_origin, origin_detail)
        self._turn_origin = (origin, detail, str(channel or "") or None)
        # Where the message came from (the app, which device, a scheduled
        # job …): recorded on it, and the key of the agent's reasoning effort.
        source_hint = getattr(self, "_turn_source_hint", None)
        self._turn_source_hint = None
        hinted, label = source_hint if isinstance(source_hint, tuple) and len(source_hint) == 2 else ("", "")
        source = turn_source.resolve(hinted=hinted, channel=channel, origin=origin, origin_detail=detail)
        self._turn_source = (source, turn_source.label_for(source, label) if source else "")
        # What the person typed, when the turn's text holds more (msg_origin.hint_turn_provenance).
        words = getattr(self, "_turn_words_hint", None)
        self._turn_words_hint = None
        self._turn_words = words if isinstance(words, str) else None
        # A level the agent set for one turn only (reasoning_effort tool) ends with it,
        # and so does a step down after a call ran out of output room.
        self._turn_effort_override = None
        self._turn_effort_overflow = None
        # …and a Drive level it set for one turn only (drive_level tool).
        self._turn_drive_override = None
        # …and so does a model switched to for one turn only (model_switch), if
        # the last turn didn't put it back; the admin's model list is fetched
        # again when it is old (llm/model_switch.py).
        if not getattr(self, "_turn_depth", 0):
            restore = getattr(self, "_restore_turn_model", None)
            if callable(restore):
                restore()
        home = getattr(self, "_switch_home", None)
        if callable(home):
            try:
                from captain_claw.llm import model_switch

                provider, _model, base_url = home()
                if provider:
                    model_switch.maybe_refresh(provider, base_url)
            except Exception:
                pass
        # A model this conversation may no longer run (the team's tiers hold a
        # non-admin's agent to its configured model) goes back to that one.
        drop = getattr(self, "_drop_disallowed_switch", None)
        if callable(drop) and not getattr(self, "_turn_depth", 0):
            try:
                drop()
            except Exception:
                pass

    def _absorb_surface_block(self, user_input: str, surface: str | None = None) -> tuple[str, bool]:
        """Take a chat surface's rules block (prepended by Flight Deck to a
        glasses / WhatsApp / Messenger / device binding's first message) out
        of the turn's text, keeping its rules in session metadata: they are
        rendered on that surface's turns, and the stored message is what the
        user wrote. Kept per *surface* too, so two bridges on one session
        don't overwrite each other's rules. Returns (text, had_block)."""
        from captain_claw import msg_origin

        block, rest = msg_origin.split_surface_block(user_input)
        if not block:
            return user_input, False
        rules = msg_origin.surface_rules_text(block)
        if rules and self.session is not None and isinstance(self.session.metadata, dict):
            entry = {"text": rules, "seen_at": datetime.now(UTC).isoformat()}
            self.session.metadata["surface_rules"] = entry
            if surface:
                by_surface = self.session.metadata.get("surface_rules_by")
                if not isinstance(by_surface, dict):
                    by_surface = {}
                by_surface[str(surface)] = entry
                self.session.metadata["surface_rules_by"] = by_surface
        return rest, True

    def _hinted_channel(self) -> str | None:
        hint = getattr(self, "_turn_provenance_hint", None)
        return hint[2] if isinstance(hint, tuple) and len(hint) == 3 and hint[2] else None

    def _turn_origin_kwargs(self) -> dict[str, Any]:
        """This turn's origin as ``complete()`` keyword arguments (for re-entry)."""
        turn = getattr(self, "_turn_origin", None)
        if not (isinstance(turn, tuple) and len(turn) == 3):
            return {}
        return {"turn_origin": turn[0], "origin_detail": turn[1] or None, "channel": turn[2]}

    async def complete(
        self,
        user_input: str,
        *,
        turn_origin: str | None = None,
        channel: str | None = None,
        origin_detail: str | None = None,
    ) -> str:
        from captain_claw.card_scrub import scrub_user_text

        user_input = scrub_user_text(str(user_input or ""))   # no card data, ever
        user_input, _had_surface = self._absorb_surface_block(
            str(user_input or ""), surface=channel or self._hinted_channel())
        user_input, refused = await self._gate_user_text(user_input)
        if refused:
            return refused
        self._turn_user_text = user_input
        self._set_turn_origin(
            self._turn_user_text, turn_origin,
            channel or self._hinted_channel() or ("glasses" if _had_surface else None),
            origin_detail,
        )
        # The micro runtime below never records a turn start; clear the last
        # turn's so callers slicing this turn's messages don't reuse it.
        self.last_turn_start_idx = None
        # PR D: every turn starts untainted (no member data read yet) and
        # marks its first user message as the turn's input. The level it
        # reaches gates tools only while the turn runs (enter/exit_turn).
        from captain_claw import member_privacy, turn_register
        member_privacy.begin_turn(self)
        member_privacy.enter_turn(self)
        # The Taskboard's record of the turn (None when nested in one, or off).
        turn = turn_register.open_turn(self)
        outcome, reply = "error", ""
        self._turn_depth = getattr(self, "_turn_depth", 0) + 1
        try:
            if self._mrav_enabled():
                reply = await self._mrav_complete(user_input)
            else:
                reply = await super().complete(user_input)
            outcome = turn_register.outcome_of(self, reply)
            return reply
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            member_privacy.exit_turn(self)
            self._flush_write_compactions()
            turn_register.close_turn(turn, outcome, reply, agent=self)
            self._turn_over_browser()

    async def _gate_user_text(self, text: str) -> tuple[str, str]:
        """(the message as the turn may use it, a refusal): with the person's
        privacy gate covering the whole chat, the message is anonymized before
        anything reads it — the rephrase, the guards, the history, the model.
        When that can't be done the turn doesn't run (fail closed)."""
        from captain_claw import anonymize_gate_client as _gate

        gate = await _gate.decision(self)
        if gate is None or not gate.chat or not text.strip():
            return text, ""
        if _gate.known(text) is None:
            self._gate_status(_gate.working(gate, "your message"))
        try:
            return await _gate.anonymize_user_text(gate, text), ""
        except Exception as exc:  # noqa: BLE001
            from captain_claw.logging import get_logger

            get_logger(__name__).warning("Privacy gate: message not anonymized", error=type(exc).__name__)
            return text, (f"The privacy gate couldn't check your message, so it wasn't sent to the model "
                          f"({_gate.why(exc)}). Try again in a moment.")

    def _turn_over_browser(self) -> None:
        """The outermost turn is over: the person's Chrome may go back to their
        tab, and a model switched to for that turn only goes back."""
        self._turn_depth = max(0, getattr(self, "_turn_depth", 1) - 1)
        if self._turn_depth == 0:
            from captain_claw.tools import web_playbook
            from captain_claw.tools.browser_chrome import turn_over

            turn_over(self)
            web_playbook.turn_over(self)   # a playbook's stop lasts the turn it ran in
            from captain_claw.tools import mac as mac_tool

            mac_tool.turn_over(self)       # the frame comes off; "only now" apps are forgotten
            try:
                self._restore_turn_model()
            except Exception as exc:
                from captain_claw.logging import get_logger

                get_logger(__name__).warning("Couldn't switch back to the turn's model", error=str(exc))

    async def stream(
        self,
        user_input: str,
        *,
        turn_origin: str | None = None,
        channel: str | None = None,
        origin_detail: str | None = None,
    ) -> AsyncIterator[str]:
        # Not a ContextVar bind: this is an async generator (a set here would
        # leak into the caller between yields).
        from captain_claw.card_scrub import scrub_user_text

        user_input = scrub_user_text(str(user_input or ""))   # no card data, ever
        user_input, _had_surface = self._absorb_surface_block(
            str(user_input or ""), surface=channel or self._hinted_channel())
        user_input, refused = await self._gate_user_text(user_input)
        if refused:
            yield refused
            return
        self._turn_user_text = user_input
        self._set_turn_origin(
            self._turn_user_text, turn_origin,
            channel or self._hinted_channel() or ("glasses" if _had_surface else None),
            origin_detail,
        )
        self.last_turn_start_idx = None
        from captain_claw import member_privacy, turn_register
        member_privacy.begin_turn(self)
        member_privacy.enter_turn(self)
        # The Taskboard's record of the turn, opened here so the complete()
        # this re-enters is part of it. Its id is a ContextVar the caller
        # sees between yields; close_turn ends it however the stream ends.
        turn = turn_register.open_turn(self)
        outcome, reply = "error", turn_register.ReplyHead()
        self._turn_depth = getattr(self, "_turn_depth", 0) + 1
        try:
            if not self._mrav_enabled():
                async for chunk in super().stream(user_input):
                    reply.add(chunk)
                    yield chunk
                outcome = turn_register.outcome_of(self, reply.text)
                return
            self._set_runtime_status("thinking")
            content = await self._mrav_complete(user_input)
            reply.add(content)
            self._set_runtime_status("streaming")
            chunk_size = 24
            for idx in range(0, len(content), chunk_size):
                yield content[idx : idx + chunk_size]
            self._set_runtime_status("waiting")
            outcome = turn_register.outcome_of(self, content)
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "cancelled"
            raise
        finally:
            member_privacy.exit_turn(self)
            self._flush_write_compactions()
            turn_register.close_turn(turn, outcome, reply.text, agent=self)
            self._turn_over_browser()

    def _mrav_runtime_instance(self) -> Any:
        cached = getattr(self, "_mrav_runtime_cache", None)
        if cached is not None:
            return cached
        from captain_claw.llm import create_provider
        from captain_claw.mrav import MravRuntime

        cfg = get_config()
        mc = cfg.mrav
        # Dedicated provider: micro context sizing (for Ollama, num_ctx must
        # cover input + generation) and thinking off — never the classic
        # 160k allocation.
        provider = create_provider(
            provider=cfg.model.provider,
            model=cfg.model.model,
            api_key=(cfg.model.api_key or None),
            base_url=(cfg.model.base_url or None),
            temperature=mc.temperature,
            max_tokens=mc.output_cap,
            num_ctx=mc.input_cap + mc.output_cap,
            tokens_per_minute=cfg.model.tokens_per_minute,
            think=False,
        )
        escalate_provider = None
        if mc.escalate and mc.escalate_model:
            escalate_provider = create_provider(
                provider=(mc.escalate_provider or cfg.model.provider),
                model=mc.escalate_model,
                api_key=(mc.escalate_api_key or cfg.model.api_key or None),
                base_url=(mc.escalate_base_url or None),
                temperature=mc.temperature,
                max_tokens=mc.output_cap,
                num_ctx=mc.input_cap + mc.output_cap,
                think=False,
            )
        try:
            session_key = str(self._current_session_slug() or "default")
        except Exception:
            session_key = "default"
        runtime = MravRuntime(
            provider=provider,
            tools=self.tools,
            config=mc,
            session_key=session_key,
            state_dir=self.workspace_base_path / "mrav",
            session_id=getattr(self.session, "id", None),
            escalate_provider=escalate_provider,
            status_callback=self.status_callback,
            tool_output_callback=self.tool_output_callback,
            llm_observer=self._mrav_llm_observer,
            file_registry_provider=lambda: getattr(self, "_file_registry", None),
            agent=self,
        )
        self._mrav_runtime_cache = runtime
        return runtime

    def _mrav_llm_observer(
        self,
        label: str,
        response: Any,
        messages: list[Message],
        max_tokens: int,
        latency_ms: int,
    ) -> None:
        """Give every mrav LLM call the same visibility as a classic one.

        Same channels, same gating: an ``llm_trace`` monitor card + session
        entry (only when ``ui.monitor_trace_llm`` is on, exactly like the
        classic loop) and the fire-and-forget per-call usage DB record.
        """
        try:
            self._emit_llm_trace(
                interaction_label=label,
                response=response,
                messages=messages,
                tools=None,
                max_tokens=max_tokens,
            )
        except Exception:
            pass
        try:
            self._record_usage_to_db(
                interaction_label=label,
                messages=messages,
                response=response,
                tools_enabled=False,
                max_tokens=max_tokens,
                latency_ms=latency_ms,
                error=False,
            )
        except Exception:
            pass

    async def _mrav_complete(self, user_input: str) -> str:
        if not self._initialized:
            await self.initialize()
        self._add_session_message(role="user", content=user_input)
        runtime = self._mrav_runtime_instance()
        try:
            reply = await runtime.run(user_input, cancel_event=self.cancel_event)
            self._last_complete_success = True
        except Exception as exc:
            # Honest failure — surface it in chat instead of a dead socket;
            # the step trace next to the blackboard has the details.
            reply = f"Mrav runtime error: {type(exc).__name__}: {exc}"
            self._last_complete_success = False
        self.last_usage = self._empty_usage()
        for key, value in (runtime.last_usage or {}).items():
            if key in self.last_usage:
                try:
                    self.last_usage[key] = int(value)
                    self.total_usage[key] = self.total_usage.get(key, 0) + int(value)
                except (TypeError, ValueError):
                    continue
        self._add_session_message(role="assistant", content=reply)
        return reply
