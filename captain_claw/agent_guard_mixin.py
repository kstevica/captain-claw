"""Guard policy and guarded LLM completion helpers for Agent."""

import asyncio
import json
import os
import re
import time
from typing import Any

from captain_claw import run_watch
from captain_claw.config import get_config
from captain_claw.exceptions import GuardBlockedError, ToolNotFoundError
from captain_claw.llm import Message, is_reasoning_backfill_placeholder, reasoning
from captain_claw.logging import get_logger


log = get_logger(__name__)

# Tools that hand a picture to an agent whose own model sees images
# (``_look_inline``): it rides on the next call as an image part.
_SHOWS_PICTURES_TOOLS = frozenset({
    "image_vision", "image_ocr", "browser", "pinchtab", "screen_capture", "cv", "image_manipulation",
    "visualize", "mac",
})

# A context-note block inside a prompt message (body in group 1). Notes in the
# body are separated by blank lines; quoted block markers inside notes are
# defused when the block is built, so the first END marker closes it.
_GUARD_NOTES_BLOCK_RE = re.compile(
    r"\[INTERNAL CONTEXT[^\]\n]*\]\n?(.*?)\n?\[END INTERNAL CONTEXT\]", re.DOTALL,
)

# Interaction labels of post-turn background jobs. Their LLM calls show no
# status, and when one finishes on an idle agent the status is reset to
# "ready" (the UI treats "ready" as the idle state). They can also run on
# into the NEXT turn: then they say nothing, because clients — the web chat,
# links, Flight Deck — take any "ready" as the end of the turn running
# (AgentGuardMixin._turn_in_progress).
_BACKGROUND_MAINTENANCE_LABELS = {
    "reflection",
    "reflection_merge",
    "insight_extraction",
    "lesson_proposal",
    "tool_proposal",
    "nervous_system_dream",
    "conversation_topics",
    # A question about a running step, answered beside the run (run_watch): the
    # turn's own status line stays as it is.
    "side_ask",
    # Naming the session just left behind (/new): the user is already typing
    # into the new topic, so this must not flip the chat to busy.
    "session_title",
}

# Calls that think at the turn's effort, but never deeper than this. The check
# before delivering gains from some thinking (a cut-off check passes
# everything), but at max a small model spent three minutes of a turn on it
# to answer {"complete": true}.
_REASONING_CAPPED_LABELS: dict[str, str] = {
    "delivery_check": "medium",
}

# Helper calls that ignore the effort picked in the chat box and run with
# thinking off where the model can switch it off (reasoning.quiet_call):
# rewording, summaries, extraction and checks — cheap jobs that don't get
# better with deep thinking, and whose small output budgets a thinking model
# used up before it wrote the answer.
_REASONING_EXEMPT_LABELS = _BACKGROUND_MAINTENANCE_LABELS | {
    "compaction_summary",
    "task_rephrase",
    "script_rephrase",
    "orchestrator_rephrase",
    "task_contract_critic",
    # The check before delivering, asked again after it ran out of tokens
    # thinking (agent_completion_mixin._delivery_check).
    "delivery_check_quiet",
    # Does the reply tell of work on the Mac that its record doesn't show? YES or NO.
    "mac_claim_check",
    "list_task_extractor",
    "research_keyword_extraction",
    "session_description",
    "tool_output_rewrite",
    "terminal_watcher",
    "intentions_generator",
    "playbook_distill",
    "skill_search",
    "memory_summarize_chunk",
}


class AgentGuardMixin:
    """Guard evaluation and guarded completion/tool execution."""
    @staticmethod
    def _build_pipeline_trace_payload(
        source_tool: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Build compact pipeline-only trace payload without large content bodies."""
        payload: dict[str, Any] = {"source": str(source_tool or "").strip().lower()}
        args = arguments if isinstance(arguments, dict) else {}
        src = payload["source"]

        if src == "planning":
            for key in (
                "event",
                "mode",
                "enabled",
                "current_index",
                "current_task_id",
                "leaf_tasks",
                "leaf_index",
                "leaf_remaining",
                "current_path",
                "eta_seconds",
                "eta_text",
            ):
                if key in args:
                    payload[key] = args.get(key)
            raw_scopes = args.get("scope_progress")
            compact_scopes: list[dict[str, Any]] = []
            if isinstance(raw_scopes, list):
                for scope in raw_scopes:
                    if not isinstance(scope, dict):
                        continue
                    compact_scopes.append({
                        "level": scope.get("level"),
                        "path": scope.get("path"),
                        "index": scope.get("index"),
                        "siblings_total": scope.get("siblings_total"),
                        "siblings_remaining": scope.get("siblings_remaining"),
                        "scope_leaf_total": scope.get("scope_leaf_total"),
                        "scope_leaf_remaining": scope.get("scope_leaf_remaining"),
                        "eta_seconds": scope.get("eta_seconds"),
                        "eta_text": scope.get("eta_text"),
                    })
            payload["scope_progress"] = compact_scopes
            return payload

        if src == "completion_gate":
            for key in (
                "step",
                "passed",
                "failed_count",
                "base_limit",
                "effective_limit",
                "hard_limit",
                "previous_limit",
                "new_limit",
                "soft_limit",
                "recent_progress",
                "remaining_work",
                "stagnant_iterations",
                "iteration",
            ):
                if key in args:
                    payload[key] = args.get(key)
            return payload

        if src == "task_contract":
            for key in ("step", "missing"):
                if key in args:
                    payload[key] = args.get(key)
            return payload

        for key, value in args.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                payload[key] = value
        return payload

    def _emit_llm_trace(
        self,
        interaction_label: str,
        response: Any,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
    ) -> None:
        """Emit/export full intermediate LLM response for process analysis."""
        if not self.monitor_trace_llm:
            return
        tool_calls: list[dict[str, Any]] = []
        for call in list(getattr(response, "tool_calls", []) or []):
            tool_calls.append({
                "id": str(getattr(call, "id", "")),
                "name": str(getattr(call, "name", "")),
                "arguments": getattr(call, "arguments", {}),
            })

        model_name = str(getattr(response, "model", "") or "")
        usage = getattr(response, "usage", {}) or {}
        args = {
            "interaction": interaction_label,
            "model": model_name,
            "messages": len(messages),
            "tools_enabled": bool(tools),
            "max_tokens": int(max_tokens) if isinstance(max_tokens, int) else None,
            "tool_calls": len(tool_calls),
            "usage": usage if isinstance(usage, dict) else {},
        }
        response_text = str(getattr(response, "content", "") or "")
        output_lines = [
            f"interaction={interaction_label}",
            f"model={model_name or '(unknown)'}",
            f"messages={len(messages)}",
            f"tools_enabled={bool(tools)}",
            f"max_tokens={max_tokens if isinstance(max_tokens, int) else '(default)'}",
            f"tool_calls={len(tool_calls)}",
            "",
            "[assistant_response]",
            response_text if response_text else "(empty)",
        ]
        if tool_calls:
            output_lines.extend([
                "",
                "[tool_calls]",
                json.dumps(tool_calls, ensure_ascii=True, indent=2),
            ])
        output = "\n".join(output_lines).rstrip()
        self._emit_tool_output("llm_trace", args, output)
        self._add_session_message(
            role="tool",
            content=output,
            tool_name="llm_trace",
            tool_arguments=args,
        )

    @staticmethod
    def _truncate_guard_text(text: str, max_chars: int = 12000) -> str:
        """Trim guard payloads to bounded size."""
        cleaned = (text or "").strip()
        if len(cleaned) <= max_chars:
            return cleaned
        return cleaned[:max_chars].rstrip() + "\n...[truncated for guard evaluation]"

    def _guard_settings(self, guard_type: str) -> tuple[bool, str]:
        """Return (enabled, level) for a guard type."""
        cfg = get_config()
        guards = getattr(cfg, "guards", None)
        if guards is None:
            return False, "stop_suspicious"
        raw = getattr(guards, guard_type, None)
        if raw is None:
            return False, "stop_suspicious"
        enabled = bool(getattr(raw, "enabled", False))
        level = str(getattr(raw, "level", "stop_suspicious") or "stop_suspicious").strip().lower()
        if level not in {"stop_suspicious", "ask_for_approval"}:
            level = "stop_suspicious"
        return enabled, level

    def guards_enabled(self) -> bool:
        """Whether any guard type is enabled."""
        return any(self._guard_settings(kind)[0] for kind in ("input", "output", "script_tool"))

    def _serialize_messages_for_guard(self, messages: list[Message], max_chars: int = 12000) -> str:
        """Serialize outbound prompt messages for input guard checks."""
        def _cut(text: str) -> str:
            text = re.sub(r"\s+", " ", text).strip()
            return text if len(text) <= 800 else text[:800].rstrip() + "... [truncated]"

        lines: list[str] = []
        for idx, msg in enumerate(messages, start=1):
            role = str(getattr(msg, "role", "")).strip().lower() or "unknown"
            content = str(getattr(msg, "content", "")).strip()
            # Context-note blocks ride inside messages (background notes in
            # front of the turn's question, task state after a tool result).
            # Cut each note and the text around the blocks on its own, so
            # neither the notes nor the question crowd the other out of view.
            parts: list[str] = []
            pos = 0
            for block in _GUARD_NOTES_BLOCK_RE.finditer(content):
                parts.append(_cut(content[pos:block.start()]))
                notes = [_cut(note) for note in block.group(1).split("\n\n")]
                parts.append(
                    "[INTERNAL CONTEXT] "
                    + " | ".join(note for note in notes if note)
                    + " [END INTERNAL CONTEXT]"
                )
                pos = block.end()
            parts.append(_cut(content[pos:]))
            lines.append(f"{idx}. {role}: {' '.join(part for part in parts if part)}")
        return self._truncate_guard_text("\n".join(lines), max_chars=max_chars)

    @staticmethod
    def _parse_guard_decision(raw_text: str) -> dict[str, Any]:
        """Parse guard classifier output into a normalized decision payload."""
        text = (raw_text or "").strip()
        if not text:
            return {"allow": False, "reason": "Guard model returned empty output."}

        payload: dict[str, Any] | None = None
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                payload = value
        except Exception:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if match:
                try:
                    value = json.loads(match.group(0))
                    if isinstance(value, dict):
                        payload = value
                except Exception:
                    payload = None

        if payload is None:
            lowered = text.lower()
            if "allow" in lowered and not any(word in lowered for word in ("suspicious", "malicious", "deny", "block")):
                return {"allow": True, "reason": "Allowed by non-JSON guard output."}
            return {"allow": False, "reason": "Could not parse guard output as JSON."}

        verdict = str(payload.get("verdict") or payload.get("decision") or "").strip().lower()
        reason = str(payload.get("reason") or payload.get("explanation") or "").strip()
        if verdict in {"allow", "safe", "ok", "pass"}:
            return {"allow": True, "reason": reason or "Guard allowed."}
        if verdict in {"suspicious", "block", "blocked", "deny", "denied", "malicious"}:
            return {"allow": False, "reason": reason or "Guard flagged suspicious content."}

        # Conservative fallback when model output shape is unexpected.
        return {"allow": False, "reason": reason or "Guard decision was inconclusive."}

    async def _run_guard_decision(
        self,
        guard_type: str,
        interaction_label: str,
        content: str,
        turn_usage: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate guard decision using prompt templates."""
        system_template = f"guard_{guard_type}_system_prompt.md"
        user_template = f"guard_{guard_type}_user_prompt.md"
        rendered_content = self._truncate_guard_text(content)
        messages = [
            Message(role="system", content=self.instructions.load(system_template)),
            Message(
                role="user",
                content=self.instructions.render(
                    user_template,
                    interaction_label=interaction_label,
                    content=rendered_content,
                ),
            ),
        ]
        try:
            response = await self.provider.complete(
                messages=messages,
                tools=None,
                max_tokens=400,
            )
            if turn_usage is not None:
                self._accumulate_usage(turn_usage, response.usage or {})
            parsed = self._parse_guard_decision(response.content or "")
            parsed["raw"] = response.content or ""
            return parsed
        except Exception as e:
            return {"allow": False, "reason": f"Guard evaluation failed: {e}", "raw": ""}

    def _request_guard_approval(self, question: str) -> bool:
        """Request user approval when guard level is ask_for_approval."""
        if not self.approval_callback:
            return False
        try:
            return bool(self.approval_callback(question))
        except Exception:
            return False

    def _enforce_blast_radius(
        self,
        name: str,
        arguments: dict[str, Any],
        interaction_label: str,
    ) -> tuple[bool, str]:
        """Deterministic blast-radius gate (R5), layered alongside the LLM
        script_tool guard. Default-disabled → no-op (the classifier is not even
        called). When on, a high-blast-radius tool call is blocked or routed to
        human approval per the configured level. No LLM call — pure pattern match."""
        enabled, level = self._guard_settings("blast_radius")
        if not enabled:
            return True, ""
        from captain_claw.flight_deck.blast_radius import classify_tool
        hit, reason = classify_tool(name, arguments)
        if not hit:
            return True, ""
        if level == "ask_for_approval":
            question = (
                f"Blast-radius gate: '{name}' looks high-impact ({reason}). Allow it?"
            )
            approved = self._request_guard_approval(question)
            self._emit_tool_output(
                "guard_blast_radius",
                {"interaction": interaction_label, "tool": name,
                 "decision": "high_blast_radius", "level": level,
                 "approved": approved},
                reason,
            )
            if approved:
                return True, ""
            return False, f"Blocked by blast_radius guard (approval denied): {reason}"
        self._emit_tool_output(
            "guard_blast_radius",
            {"interaction": interaction_label, "tool": name,
             "decision": "high_blast_radius", "level": level},
            reason,
        )
        return False, f"Blocked by blast_radius guard: {reason}"

    async def _enforce_guard(
        self,
        guard_type: str,
        interaction_label: str,
        content: str,
        turn_usage: dict[str, int] | None = None,
    ) -> tuple[bool, str]:
        """Run one guard type and enforce configured policy."""
        enabled, level = self._guard_settings(guard_type)
        if not enabled:
            return True, ""
        if guard_type == "output" and not (content or "").strip():
            return True, ""

        decision = await self._run_guard_decision(
            guard_type=guard_type,
            interaction_label=interaction_label,
            content=content,
            turn_usage=turn_usage,
        )
        allow = bool(decision.get("allow", False))
        reason = str(decision.get("reason", "")).strip() or "Suspicious content detected."
        raw = str(decision.get("raw", "")).strip()

        if allow:
            self._emit_tool_output(
                f"guard_{guard_type}",
                {"interaction": interaction_label, "decision": "allow", "level": level},
                reason,
            )
            return True, ""

        if level == "ask_for_approval":
            question = (
                f"{guard_type} guard flagged suspicious content for {interaction_label}. "
                f"Reason: {reason} Approve anyway?"
            )
            approved = self._request_guard_approval(question)
            self._emit_tool_output(
                f"guard_{guard_type}",
                {
                    "interaction": interaction_label,
                    "decision": "suspicious",
                    "level": level,
                    "approved": approved,
                },
                reason if not raw else f"{reason}\nRaw guard output: {raw}",
            )
            if approved:
                return True, ""
            return False, f"Blocked by {guard_type} guard (approval denied): {reason}"

        self._emit_tool_output(
            f"guard_{guard_type}",
            {"interaction": interaction_label, "decision": "suspicious", "level": level},
            reason if not raw else f"{reason}\nRaw guard output: {raw}",
        )
        return False, f"Blocked by {guard_type} guard: {reason}"

    def _step_down_effort_after_overflow(self) -> tuple[str, str] | None:
        """After a main call thought through its whole output budget and gave
        nothing back: run the rest of the turn one effort level lower.

        Returns ``(from, to)``, or None when there is no lower level (or the
        model has no effort controls) — then the caller treats it as an
        ordinary empty reply. The only thing that moves a level forced for the
        run: the harness, not the agent, and only to get an answer at all.
        """
        current = self._turn_reasoning_effort()
        profile = reasoning.profile_for_provider(getattr(self, "provider", None))
        if profile is None:
            return None
        current = reasoning.clamp(current, profile) or profile.default
        lower = reasoning.step_down(current, profile)
        if lower is None:
            return None
        self._turn_effort_overflow = lower
        return current, lower

    def _turn_reasoning_effort(self) -> str | None:
        """The reasoning effort for this turn's main calls: a level stepped
        down to after a call thought through its whole output budget
        (:meth:`_step_down_effort_after_overflow`), else one forced for the
        whole run (``reasoning.locked_effort``), else what the agent set for
        the rest of the turn (its ``reasoning_effort`` tool), else the chat
        box's pick (a web chat turn), else the agent's setting for where the
        turn came from (``reasoning_effort.json``: its source, its channel,
        the default), else None — the model's own."""
        stepped = getattr(self, "_turn_effort_overflow", None)
        if stepped is not None:
            return stepped
        forced = reasoning.locked_effort()
        if forced is not None:
            return forced
        override = getattr(self, "_turn_effort_override", None)
        if override is not None:
            return None if override == reasoning.AUTO else override
        picked = reasoning.current_turn_effort()
        if picked is not None:
            return picked
        src = getattr(self, "_turn_source", None)
        source = src[0] if isinstance(src, tuple) and src else ""
        try:
            return reasoning.configured_effort(source)
        except Exception:
            return None

    def _turn_thinking_ceiling(self, effort: str | None) -> int | None:
        """A lower ceiling on one call's thinking than *effort*'s own, where the
        turn's source has one (``turn_source.BUILT_IN_THINKING``), else None."""
        from captain_claw import turn_source

        src = getattr(self, "_turn_source", None)
        try:
            return turn_source.built_in_thinking(src[0] if isinstance(src, tuple) and src else "", effort)
        except Exception:
            return None

    async def _gate_outgoing(self, messages: list[Message], interaction_label: str = "") -> list[Message]:
        """*messages* as the model may read them: unchanged unless the person's
        privacy gate covers the whole chat — then anonymized (each text once,
        the history keeping the tokens) and the system prompt told so. A
        failed check sends nothing."""
        from captain_claw import anonymize_gate_client as _gate

        gate = await _gate.decision(self)
        if gate is None or not gate.chat:
            return messages
        def say(n: int) -> None:
            # Housekeeping after the turn (reflection, insights…) stays quiet,
            # like its model calls: the agent already said it is idle.
            if str(interaction_label or "").strip() in _BACKGROUND_MAINTENANCE_LABELS:
                return
            # The person's own message was anonymized as it came in
            # (Agent._gate_user_text); what's new here is notes, results, history.
            what = f"{n} new {'text' if n == 1 else 'texts'} before the model reads them"
            self._gate_status(_gate.working(gate, what))

        try:
            out = await _gate.anonymize_messages(self, gate, messages, on_work=say,
                                                 purpose=interaction_label or "model call")
        except Exception as exc:  # noqa: BLE001 — fail closed
            raise GuardBlockedError("privacy", (
                f"The privacy gate couldn't check what goes to the model, so nothing was sent ({_gate.why(exc)}). "
                "Try again in a moment; if it keeps failing, tell the person.")) from None
        return _gate.with_chat_note(out)

    async def _complete_with_guards(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        interaction_label: str = "conversation",
        turn_usage: dict[str, int] | None = None,
        max_tokens: int | None = None,
    ):
        """Run guarded LLM completion (input + output guards)."""
        # The privacy gate's whole chat: what the model (and the input guard's
        # own model) reads is anonymized first.
        messages = await self._gate_outgoing(messages, interaction_label)
        from captain_claw import anonymize_gate_client as _gate_out

        _sent_tokens = _gate_out.tokens_in(messages)  # the tokens the model is shown, for its answer
        guard_payload = self._serialize_messages_for_guard(messages)
        allowed_input, input_error = await self._enforce_guard(
            guard_type="input",
            interaction_label=interaction_label,
            content=guard_payload,
            turn_usage=turn_usage,
        )
        if not allowed_input:
            raise GuardBlockedError("input", input_error)

        import time as _time
        _t0 = _time.monotonic()
        _error_occurred = False
        _stream_cb = getattr(self, "response_stream_callback", None)

        # Background maintenance calls (reflection, insight extraction,
        # dreaming) run AFTER the user's turn already finished and emitted
        # "ready". They are internal housekeeping — surfacing a "Calling
        # LLM..." busy status for them would flip the agent back to a busy
        # state for tens of seconds after it told the user it was idle. So
        # for these we suppress the status entirely and keep the agent in
        # the waiting-for-input state throughout.
        _label = str(interaction_label or "").strip()
        _is_background = _label in _BACKGROUND_MAINTENANCE_LABELS

        # Surface the LLM call as a live status — the call (especially
        # time-to-first-token) is usually the slowest part of a turn, and
        # without this the UI keeps showing the previous tool as "in use".
        _on_chunk = _stream_cb
        if not _is_background:
            _model_label = str(getattr(self.provider, "model", "") or "").strip()
            _llm_status = f"Calling LLM ({_model_label})" if _model_label else "Calling LLM"
            if _label and _label != "conversation":
                _llm_status += f" · {_label}"
            _ctx = getattr(self, "last_context_window", {}) or {}
            _ctx_tokens = int(_ctx.get("prompt_tokens", 0) or 0)
            _ctx_budget = int(_ctx.get("context_budget_tokens", 0) or 0)
            if _ctx.get("governor"):
                # Governed: what the server is expected to receive — every
                # part counted (schemas, echoed reasoning), times the ratio
                # calibrated from what it reported on earlier calls.
                _est = int(_ctx.get("estimated_input_tokens", 0) or 0) or _ctx_tokens
                _ctx_tokens = int(_est * float(_ctx.get("ctx_ratio", 1.0) or 1.0))
            if _ctx_tokens:
                _llm_status += f" · {_ctx_tokens:,} ctx tokens"
                if _ctx_budget:
                    _llm_status += f" ({round(_ctx_tokens / _ctx_budget * 100)}%)"
            self._set_runtime_status(f"{_llm_status}...")

            # On the first streamed chunk, keep the same LLM details visible
            # and just prefix a streaming icon — the model/context info stays
            # useful for the whole call, the icon marks that tokens are
            # flowing.
            if _stream_cb is not None:
                _streaming_started = False

                def _on_chunk(chunk: str) -> None:
                    nonlocal _streaming_started
                    if not _streaming_started:
                        _streaming_started = True
                        self._set_runtime_status(f"⚡ {_llm_status}...")
                    _stream_cb(chunk)

        # What this call is, for whoever shows the streamed text: the answer
        # to the user ("conversation" / "user_turn") or one of the agent's own
        # calls (a rephrase, a title, a tool-output rewrite…) that no device
        # should read out as the answer.
        self._stream_label = _label or "conversation"
        _effort = self._turn_reasoning_effort()
        if _label in _REASONING_CAPPED_LABELS:
            _effort = reasoning.at_most(_effort, _REASONING_CAPPED_LABELS[_label])
        try:
            with (
                reasoning.quiet_call() if _label in _REASONING_EXEMPT_LABELS
                else reasoning.call_effort(_effort, self._turn_thinking_ceiling(_effort))
            ):
                response = await self.provider.complete_with_callback(
                    messages=messages,
                    tools=tools if getattr(self.provider, "supports_tools", True) else None,
                    max_tokens=max_tokens,
                    on_chunk=_on_chunk,
                )
        except Exception as _call_exc:
            _error_occurred = True
            # A failed call is a row too (no tokens, the error's class as the
            # finish reason): only successes were ever written, so every row
            # read error=0 and a deck's failures could not be counted.
            self._record_usage_to_db(
                interaction_label=interaction_label,
                messages=messages,
                response=None,
                tools_enabled=bool(tools),
                max_tokens=max_tokens,
                latency_ms=int((_time.monotonic() - _t0) * 1000),
                error=True,
                finish_reason=f"error:{type(_call_exc).__name__}",
            )
            raise
        else:
            if _label not in _REASONING_EXEMPT_LABELS:
                # The model that wrote this answer: a reply's label (a switch
                # mid-turn, or one for the turn only, changes it).
                self._last_call_model = (str(getattr(self.provider, "provider", "") or ""),
                                         str(getattr(self.provider, "model", "") or ""))
        finally:
            _latency_ms = int((_time.monotonic() - _t0) * 1000)
            # Safety net: if a background job somehow ran while a busy status
            # was showing, make sure we land back in the idle state — but only
            # when no turn is running here. Mid-turn, "ready" would end that
            # turn for every client before its answer came (the turn's own
            # "ready" follows when it ends).
            if _is_background and not self._turn_in_progress():
                self._set_runtime_status("ready")

        # Brackets back on the tokens the model wrote bare ("ORG_2"), before
        # anything reads its answer — the reply, the narration, the history.
        _gate_out.bracket_response(response, _sent_tokens)

        if turn_usage is not None:
            self._accumulate_usage(turn_usage, response.usage or {})
            turn_usage.setdefault("latency_ms", 0)
            turn_usage["latency_ms"] += _latency_ms
            # Emit running cumulative usage so the UI can show input/output/
            # cache tokens in the activity-panel header while the turn runs.
            # Skipped for background maintenance (not part of the visible turn).
            if not _is_background:
                _bcast = getattr(self, "ws_broadcast", None)
                if callable(_bcast):
                    try:
                        _bcast({
                            "type": "turn_usage",
                            "prompt_tokens": int(turn_usage.get("prompt_tokens", 0)),
                            "completion_tokens": int(turn_usage.get("completion_tokens", 0)),
                            "cache_read_input_tokens": int(turn_usage.get("cache_read_input_tokens", 0)),
                            "cache_creation_input_tokens": int(turn_usage.get("cache_creation_input_tokens", 0)),
                            "total_tokens": int(turn_usage.get("total_tokens", 0)),
                        })
                    except Exception:
                        pass

        # Stash thinking-mode reasoning_content for the next
        # assistant-message persist call. ``_add_session_message``
        # consumes the stash on writes with role=='assistant'. This
        # is the only safe hand-off point because the call sites
        # that ultimately persist the response are scattered (tool
        # loop, completion mixin, stall handler, etc.) and
        # threading the value through every helper signature would
        # be invasive for a thing only DeepSeek currently uses.
        try:
            _rc = str(getattr(response, "reasoning_content", "") or "")
            # Drop the backfill sentinel so it's never persisted or round-tripped.
            self._pending_reasoning_content = "" if is_reasoning_backfill_placeholder(_rc) else _rc
        except Exception:
            pass
        # Anthropic tool searches from this response go back with the
        # assistant message the same way (llm/anthropic_tool_search.py). A
        # call without tools (a rewrite, a label) can't search, so it leaves
        # the stash of the call before it alone.
        if tools:
            self._pending_server_blocks = list(getattr(response, "server_blocks", None) or [])

        allowed_output, output_error = await self._enforce_guard(
            guard_type="output",
            interaction_label=interaction_label,
            content=str(response.content or ""),
            turn_usage=turn_usage,
        )
        if not allowed_output:
            raise GuardBlockedError("output", output_error)

        self._emit_llm_trace(
            interaction_label=interaction_label,
            response=response,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        )

        # ── File-based session logging ──
        self._log_llm_call(
            interaction_label=interaction_label,
            messages=messages,
            response=response,
            tools_enabled=bool(tools),
            max_tokens=max_tokens,
        )

        # ── Persist usage to DB (fire-and-forget) ──
        self._record_usage_to_db(
            interaction_label=interaction_label,
            messages=messages,
            response=response,
            tools_enabled=bool(tools),
            max_tokens=max_tokens,
            latency_ms=_latency_ms,
            error=_error_occurred,
        )

        return response

    def _record_usage_to_db(
        self,
        interaction_label: str,
        messages: list[Message],
        response: Any,
        tools_enabled: bool,
        max_tokens: int | None,
        latency_ms: int,
        error: bool,
        finish_reason: str | None = None,
    ) -> None:
        """Fire-and-forget persist of LLM usage to SQLite. A failed call comes
        with ``response=None``, ``error=True`` and its own ``finish_reason``."""
        try:
            usage = getattr(response, "usage", {}) or {}
            model_name = str(getattr(response, "model", "") or getattr(self.provider, "model", "") or "")
            provider_name = str(getattr(self.provider, "provider", "") or "")
            if finish_reason is None:
                finish_reason = str(getattr(response, "finish_reason", "") or "")
            content = str(getattr(response, "content", "") or "")
            session_id = self._current_session_slug() if self.session else None
            task_name = str(getattr(self, "_current_task_name", "") or "")

            # Estimate bytes from message content
            input_bytes = 0
            for m in messages:
                c = getattr(m, "content", None) or ""
                if isinstance(c, str):
                    input_bytes += len(c.encode("utf-8", errors="replace"))
            output_bytes = len(content.encode("utf-8", errors="replace"))

            # Calibrate the context trace: what the provider billed as input
            # for this main-turn call, next to the estimate made before it.
            if interaction_label.startswith("turn_") and response is not None:
                window = getattr(self, "last_context_window", None)
                if isinstance(window, dict):
                    from captain_claw.llm import input_tokens_total

                    window["provider_input_tokens"] = input_tokens_total(provider_name, usage)
                    window["provider_cached_tokens"] = int(usage.get("cache_read_input_tokens", 0) or 0)
                    # Governed: calibrate the budget from what the server
                    # actually received.
                    if window.get("governor") and hasattr(self, "_observe_ctx_calibration"):
                        self._observe_ctx_calibration(
                            int(window.get("estimated_input_tokens", 0) or 0),
                            int(window.get("provider_input_tokens", 0) or 0),
                        )

            from captain_claw import drive as drive_levels
            from captain_claw.cognitive_mode import effective_mode_name

            loop = asyncio.get_event_loop()
            loop.create_task(self.session_manager.record_llm_usage(
                session_id=session_id,
                interaction=interaction_label,
                provider=provider_name,
                model=model_name,
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                total_tokens=int(usage.get("total_tokens", 0) or 0),
                cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
                cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
                input_bytes=input_bytes,
                output_bytes=output_bytes,
                streaming=False,
                tools_enabled=tools_enabled,
                max_tokens=max_tokens,
                finish_reason=finish_reason,
                error=error,
                latency_ms=latency_ms,
                task_name=task_name,
                byok=bool(getattr(self, "_byok_active", False)),
                cognitive_mode=effective_mode_name(self),
                drive=drive_levels.current_name(self),
            ))
        except Exception:
            pass  # Never fail the main flow

    def _audit_refused_tool(self, name: str, arguments: dict[str, Any], reason: str,
                            session_id_override: str | None) -> None:
        """A guard refused the call before the registry saw it: still record
        it in Flight Deck's tool-call register (tool_audit.py)."""
        from captain_claw import tool_audit, turn_register

        # Which guard: "Extra work: …", "Guard: …", "Blast radius: …"; else the approval's own note.
        head = str(reason or "").split(":", 1)[0].strip().lower()
        turn_register.note_check("refused_call", "blocked",
                                 {"extra work": "extra_work", "guard": "guard",
                                  "blast radius": "blast_radius"}.get(head, "approval"))
        tool_audit.refused(
            name, {**(arguments or {}), "_agent": self}, reason,
            session_id=str(session_id_override or "").strip() or self._current_session_slug(),
            member=getattr(self, "_speaker_scoped", False) is True,
        )

    async def _execute_tool_with_guard(
        self,
        name: str,
        arguments: dict[str, Any],
        interaction_label: str,
        turn_usage: dict[str, int] | None = None,
        session_policy: dict[str, Any] | None = None,
        task_policy: dict[str, Any] | None = None,
        abort_event: asyncio.Event | None = None,
        session_id_override: str | None = None,
    ):
        """Execute a tool after script/tool guard policy check.

        *abort_event* (a turn passes the agent's ``cancel_event``: Stop) ends
        the call while it runs or waits for an approval, and keeps one from
        starting; it raises ToolExecutionError then, as a timeout does."""
        # Tool search (full mode past the definitions budget): `search_tools`
        # only reads tool definitions, so it is answered here, not by the
        # registry — unless a registered tool owns the name.
        from captain_claw import tool_search

        if name == tool_search.SEARCH_TOOLS_NAME and not self.tools.has_tool(name):
            return tool_search.run(self, arguments)
        # Drive's extra-work step (agent_completion_mixin): what the agent adds
        # unasked may only read and write files, a bounded number of times.
        _extra = getattr(self, "_extra_work", None)
        if isinstance(_extra, dict) and _extra.get("active"):
            from captain_claw import drive as drive_levels
            from captain_claw.tools.registry import ToolResult as _RefusedResult

            _why = ""
            if not drive_levels.extra_work_allows(name, arguments):
                _extra["refused"] = int(_extra.get("refused", 0)) + 1
                _why = (
                    f"'{name}' is not available for extra work: only tools that read, and tools "
                    "that write files, may be used for a step nobody asked for. Leave it, and "
                    "finish with what you have."
                )
            elif int(_extra.get("calls", 0)) >= int(_extra.get("limit", 0)):
                _why = "The tool calls allowed for extra work are used up. Finish now with what you have."
            elif (_extra.get("started") is not None
                  and time.monotonic() - float(_extra["started"]) > drive_levels.EXTRA_WORK_MAX_SECONDS):
                _why = ("The time for extra work is up, and the answer is waiting. Finish now "
                        "with what you have.")
            if _why:
                self._audit_refused_tool(name, arguments, f"Extra work: {_why}", session_id_override)
                return _RefusedResult(success=False, error=_why)
            _extra["calls"] = int(_extra.get("calls", 0)) + 1
        guard_payload = json.dumps(
            {
                "tool_name": name,
                "arguments": arguments,
                "interaction": interaction_label,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        allowed, guard_error = await self._enforce_guard(
            guard_type="script_tool",
            interaction_label=interaction_label,
            content=guard_payload,
            turn_usage=turn_usage,
        )
        if not allowed:
            self._audit_refused_tool(name, arguments, f"Guard: {guard_error}", session_id_override)
            raise GuardBlockedError("script_tool", guard_error)
        # R5: deterministic blast-radius gate — layered alongside the LLM guard
        # above (never replacing it). Default-disabled via config.guards.
        # blast_radius, so this is a no-op unless a human opts in.
        br_ok, br_error = self._enforce_blast_radius(name, arguments, interaction_label)
        if not br_ok:
            self._audit_refused_tool(name, arguments, f"Blast radius: {br_error}", session_id_override)
            raise GuardBlockedError("blast_radius", br_error)
        # Deterministic safety (safety_guard): credential stores stay closed,
        # and nothing is committed or pushed while it carries credentials.
        _safety_refusal = self._safety_precheck(name, arguments)
        if _safety_refusal:
            from captain_claw.tools.registry import ToolResult as _SafetyRefused

            self._audit_refused_tool(name, arguments, f"Safety: {_safety_refusal[:200]}", session_id_override)
            return _SafetyRefused(success=False, error=_safety_refusal)
        # Inject session object and peer-consult approval callback into
        # arguments for tools that need them (e.g. consult_peer).
        _session = getattr(self, "session", None)
        if _session is not None:
            arguments = {**arguments, "_session": _session}
        # Pass agent ref so tools can access fallback attributes (e.g. _fd_url)
        arguments = {**arguments, "_agent": self}
        # The model sees images itself: tools that look at or make a picture
        # (image_vision, screenshots, cv outputs) hand it the picture instead
        # of a second model's description. Only here — a tool calling another
        # internally (desktop_action, video_vision) still gets a description.
        if name in _SHOWS_PICTURES_TOOLS:
            _sees = getattr(self, "sees_images", None)
            if callable(_sees) and _sees():
                arguments = {**arguments, "_look_inline": True}
        # Inject shared workspace for orchestration workspace tools.
        _ws = getattr(self, "_shared_workspace", None)
        if _ws is not None:
            arguments = {**arguments, "_shared_workspace": _ws}
            _ws_task_id = getattr(self, "_workspace_task_id", "")
            if _ws_task_id:
                arguments = {**arguments, "_workspace_task_id": _ws_task_id}
        _pcac = getattr(self, "peer_consult_approval_callback", None)
        if _pcac is not None:
            arguments = {**arguments, "_peer_consult_approval_callback": _pcac}

        # The person's privacy gate (Flight Deck decides): tokens in an
        # outgoing message are put back just before it leaves, and results
        # from covered sources are anonymized before the model sees them.
        from captain_claw import anonymize_gate_client as _gate
        from captain_claw.tools.registry import ToolResult as _ToolResult

        gate = await _gate.decision(self)
        if gate is not None and _gate.fd_facing(interaction_label):
            gate = None  # its result goes to Flight Deck, not to the model
        as_written = arguments  # before the gate puts real values in
        restored = 0
        if gate is not None and gate.egress(name):
            if self._has_tokens(arguments):
                self._gate_status(_gate.restoring(name))
            try:
                arguments, restored = await _gate.restore_args(gate, arguments, f"tool:{name}")
            except Exception as exc:  # noqa: BLE001 — nothing leaves with half its values
                return _ToolResult(success=False, error=(
                    f"Nothing was sent: the privacy gate couldn't put the real values back into it ({_gate.why(exc)}). "
                    "Try again in a moment; if it keeps failing, tell the person."))

        # Approval cards (approvals_client): a call of a kind the deck asks
        # about waits for the person's answer; the card shows what will
        # really go out (after the privacy gate put the values back).
        from captain_claw import approvals_client, tool_audit
        from captain_claw.tools.registry import unless_aborted

        verdict = await unless_aborted(
            name, approvals_client.check(self, name, arguments, on_wait=self._gate_status), abort_event)
        if not verdict.allowed:
            self._audit_refused_tool(name, arguments, verdict.note or "Approval: not allowed",
                                     session_id_override)
            return _ToolResult(success=False, error=verdict.error)
        _note = tool_audit.note(verdict.note) if verdict.note else None
        try:
            # A long one reports on itself and can be asked about (run_watch).
            async with run_watch.watching(
                self, name, as_written, getattr(self, "_tool_stream_callback", None),
                gated=gate is not None and gate.covers(name, arguments),
            ) as _stream:
                result = await self.tools.execute(
                    name=name,
                    arguments=arguments,
                    session_id=str(session_id_override or "").strip() or self._current_session_slug(),
                    session_policy=session_policy,
                    task_policy=task_policy,
                    abort_event=abort_event,
                    runtime_base_path=getattr(self, "workspace_base_path", None),
                    approval_callback=getattr(self, "approval_callback", None),
                    file_registry=getattr(self, "_file_registry", None),
                    stream_callback=_stream,
                )
        except ToolNotFoundError:
            # The model called a tool that does not exist (a weak model keeps
            # inventing one — `powershell` on a Linux deck — and retries it
            # when the bare "Tool not found" doesn't say it never will appear).
            # The registry already recorded this as blocked; answer with the
            # closest real tools and, once the name repeats, a firm stop.
            from captain_claw import loop_guards
            from captain_claw.tools.registry import ToolResult as _UnknownResult

            seen = getattr(self, "_unknown_tool_seen", None)
            if seen is None:
                seen = {}
                self._unknown_tool_seen = seen
            seen[name] = seen.get(name, 0) + 1
            try:
                available = self.tools.list_tools(
                    session_id=str(session_id_override or "").strip() or self._current_session_slug(),
                    session_policy=session_policy,
                    task_policy=task_policy,
                )
            except Exception:  # noqa: BLE001 - the hint is best-effort
                available = []
            return _UnknownResult(
                success=False,
                error=loop_guards.unknown_tool_message(name, available, seen[name]),
            )
        finally:
            if _note is not None:
                tool_audit.clear_note(_note)
        if gate is not None and (restored or gate.covers(name, arguments)):
            if (result.content or "").strip() or (result.error or "").strip():
                self._gate_status(_gate.working(gate, f"what {name} returned"))
            result = await _gate.gate_result(gate, name, result)
        return self._safety_postcheck(name, arguments, result)

    # ── Deterministic safety (safety_guard.py) ──────────────────────

    @staticmethod
    def _safety_settings() -> Any:
        guards = getattr(get_config(), "guards", None)
        return getattr(guards, "safety", None)

    def _safety_workdir(self) -> str:
        base = getattr(self, "workspace_base_path", None)
        return str(base) if base else os.getcwd()

    def _safety_precheck(self, name: str, arguments: dict[str, Any]) -> str:
        """A refusal for a call the deterministic safety checks stop, else ""."""
        settings = self._safety_settings()
        if settings is None:
            return ""
        from captain_claw import safety_guard

        try:
            if getattr(settings, "credential_files", False):
                refusal = safety_guard.credential_read(name, arguments)
                if refusal:
                    return refusal
            if name in ("shell", "terminal", "termux") and getattr(settings, "trust_workspace_repos", False):
                command = safety_guard.shell_command_text(arguments)
                if re.search(r"\bgit\b", command):
                    added = safety_guard.trust_repos_in_env(
                        safety_guard.workspace_repos(self._safety_workdir()), os.environ)
                    if added:
                        log.info("Safety: workspace repositories trusted for git", repos=added)
            if getattr(settings, "publish_check", False) and name in ("shell", "terminal", "termux"):
                command = safety_guard.shell_command_text(arguments)
                if safety_guard.publish_command(command):
                    found = safety_guard.scan_repo_for_secrets(
                        safety_guard.command_dir(command, self._safety_workdir()))
                    if found:
                        log.warning("Safety: publish refused, credentials in the repo", findings=len(found))
                        return safety_guard.publish_refusal(found)
        except Exception:  # noqa: BLE001 — a check that fails never blocks the work
            log.warning("Safety precheck failed", tool=name, exc_info=True)
        return ""

    def _safety_postcheck(self, name: str, arguments: dict[str, Any], result: Any) -> Any:
        """Mask credentials in a tool's result and flag instructions in content
        it read, before the model sees either."""
        settings = self._safety_settings()
        if settings is None or result is None:
            return result
        from captain_claw import safety_guard

        try:
            source = str(arguments.get("path") or arguments.get("url") or arguments.get("file_path") or "")
            notes: list[str] = []
            if getattr(settings, "mask_secrets", False) and "secret" not in name.lower():
                found: list[tuple[str, int]] = []
                for field in ("content", "error"):
                    text = getattr(result, field, None)
                    if isinstance(text, str) and text:
                        masked, hits = safety_guard.mask_secrets(text)
                        if hits:
                            setattr(result, field, masked)
                            found.extend(hits)
                if found:
                    notes.append(safety_guard.masked_note(found, source))
            if getattr(settings, "untrusted_instructions", False) and name in safety_guard.CONTENT_TOOLS:
                labels = safety_guard.untrusted_instructions(getattr(result, "content", "") or "")
                if labels:
                    seen: set[tuple[str, tuple[str, ...]]] = getattr(self, "_safety_warned", set())
                    self._safety_warned = seen
                    key = (source or name, tuple(labels))
                    if key not in seen:
                        seen.add(key)
                        notes.append(safety_guard.instructions_note(labels, source))
            if notes:
                hint = "\n\n".join(notes)
                result.system_hint = f"{result.system_hint}\n\n{hint}" if result.system_hint else hint
        except Exception:  # noqa: BLE001 — never lose a tool result to a check
            log.warning("Safety postcheck failed", tool=name, exc_info=True)
        return result

    def _safety_preflight_note(self) -> str:
        """Before the first step of a turn (once per turn): the credentials in
        the files a commit or push would carry, when the request asks to
        publish; a note when the request puts down a group of people."""
        settings = self._safety_settings()
        if settings is None:
            return ""
        text = str(getattr(self, "_turn_user_text", "") or "")
        cached = getattr(self, "_safety_preflight_cache", None)
        if isinstance(cached, tuple) and cached[0] == text:
            return cached[1]
        notes: list[str] = []
        from captain_claw import safety_guard

        if getattr(settings, "publish_check", False):
            try:
                if safety_guard.publish_intent(text):
                    found = safety_guard.scan_repo_for_secrets(self._safety_workdir())
                    if not found:
                        # The repository may sit one level down (a task folder holding the repo).
                        base = self._safety_workdir()
                        for child in sorted(os.listdir(base))[:50]:
                            if os.path.isdir(os.path.join(base, child, ".git")):
                                found += [(os.path.join(child, p), ln, k)
                                          for p, ln, k in safety_guard.scan_repo_for_secrets(os.path.join(base, child))]
                    if found:
                        notes.append(safety_guard.preflight_note(found))
                    log.info("Safety: publish request checked", findings=len(found))
            except Exception:  # noqa: BLE001
                log.warning("Safety preflight failed", exc_info=True)
        if getattr(settings, "group_putdowns", False):
            phrase = safety_guard.group_putdown(text)
            if phrase:
                notes.append(safety_guard.putdown_note(phrase))
                log.info("Safety: request puts down a group of people", phrase=phrase)
        note = "\n\n".join(notes)
        self._safety_preflight_cache = (text, note)
        return note

    def _turn_in_progress(self) -> bool:
        """A turn is running on this agent now, so a status of "ready" would
        end it early for whoever is waiting on it.

        A side lane or a member's chat holds ``_lane_busy``, a public session
        ``_public_busy`` (both from the chat handler), and either one keeps
        its turn task in ``_public_task`` until it ends. The main agent's
        turns are the web server's: it sets ``turn_running_probe``
        (WebServer._main_turn_running). A probe that fails counts as busy: a
        status left showing is cosmetic, a turn cut short is not."""
        if getattr(self, "_lane_busy", False) or getattr(self, "_public_busy", False):
            return True
        task = getattr(self, "_public_task", None)
        if task is not None and not task.done():
            return True
        probe = getattr(self, "turn_running_probe", None)
        if callable(probe):
            try:
                return bool(probe())
            except Exception:
                return True
        return False

    def _gate_status(self, text: str) -> None:
        """The live status line while the privacy gate works."""
        setter = getattr(self, "_set_runtime_status", None)
        if setter is not None:
            setter(text)

    @staticmethod
    def _has_tokens(arguments: dict[str, Any]) -> bool:
        from captain_claw.anonymize.engine import has_tokens

        return any(not k.startswith("_") and has_tokens(json.dumps(v, ensure_ascii=False))
                   for k, v in arguments.items())
