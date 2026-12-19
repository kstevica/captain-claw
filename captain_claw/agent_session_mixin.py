"""Session memory/compaction/runtime-flag helpers for Agent."""

import copy
import json
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from captain_claw.config import get_config
from captain_claw.llm import Message
from captain_claw.logging import get_logger
from captain_claw.session import Session

log = get_logger(__name__)

# Tools whose results are what the model read off a picture: card numbers in
# them are scrubbed before they're stored (see _add_session_message).
_CARD_SCRUBBED_TOOLS = frozenset({"image_ocr", "image_vision", "video_vision", "cv"})

# Compaction also runs when everything stored (old tool output included)
# passes this many times the context budget, even if little of it is sent.
_STORAGE_COMPACTION_FACTOR = 4
# The compaction digest lists at most this many topics and loose exchanges,
# and carries this much of the summary an earlier compaction left.
_DIGEST_TOPICS = 12
_DIGEST_LOOSE = 12
_DIGEST_EARLIER_CHARS = 1500
_SUMMARY_PREFIX = "Conversation summary of earlier messages (compacted memory):\n"


def _previous_summary(messages: list[dict[str, Any]]) -> str:
    """The text of the newest earlier compaction summary among *messages*
    (without its heading), so a digest carries it forward."""
    for msg in reversed(messages):
        if msg.get("tool_name") == "compaction_summary" or msg.get("origin_detail") == "compaction":
            text = str(msg.get("content") or "")
            if text.startswith(_SUMMARY_PREFIX):
                text = text[len(_SUMMARY_PREFIX):]
            lines = text.strip().splitlines()
            if lines and lines[0].startswith("Digest of the earlier part"):
                lines = lines[1:]
            return " ".join(line.strip() for line in lines if line.strip())
    return ""


class AgentSessionMixin:
    """Session token accounting, compaction, and runtime flag sync."""
    def _count_tokens(self, text: str) -> int:
        """Count tokens with provider support and safe fallback."""
        if not text:
            return 0
        if self.provider:
            try:
                return max(0, int(self.provider.count_tokens(text)))
            except Exception:
                pass
        return max(1, len(text) // 4)

    def _ensure_message_token_count(self, msg: dict[str, Any]) -> int:
        """Ensure persisted token_count exists on a session message.

        Includes tool_calls arguments in the count because they are sent
        to the LLM and consume prompt tokens.  Without this, assistant
        messages with large write-file payloads are severely undercounted
        and the context budget system cannot prune them.
        """
        has_tool_calls = bool(msg.get("tool_calls"))
        self._ensure_reasoning_token_count(msg)
        value = msg.get("token_count")
        # Cached value is only reliable when tool_calls have been
        # accounted for (flagged by ``_tc_counted``).  Legacy messages
        # stored before this fix have content-only counts.
        tc_counted = msg.get("_tc_counted", False)
        if isinstance(value, int) and value >= 0 and (tc_counted or not has_tool_calls):
            return value
        text = str(msg.get("content", ""))
        if has_tool_calls:
            for tc in msg["tool_calls"]:
                args_str = (tc.get("function") or {}).get("arguments", "")
                if args_str:
                    text += args_str
            msg["_tc_counted"] = True
        count = self._count_tokens(text)
        msg["token_count"] = count
        return count

    def _ensure_reasoning_token_count(self, msg: dict[str, Any]) -> int:
        """Tokens of a thinking model's replayed ``reasoning_content``, kept
        apart from ``token_count``: the context trace reports it, while the
        history budget and compaction don't weigh it (yet)."""
        reasoning = msg.get("reasoning_content")
        if not (isinstance(reasoning, str) and reasoning):
            return 0
        value = msg.get("reasoning_token_count")
        if isinstance(value, int) and value >= 0 and msg.get("_rc_counted"):
            return value
        value = self._count_tokens(reasoning)
        msg["reasoning_token_count"] = value
        msg["_rc_counted"] = True
        return value

    def _recount_message_tokens(self, msg: dict[str, Any]) -> int:
        """Recount a message after its content was rewritten in place."""
        for key in ("token_count", "_tc_counted", "_rc_counted", "reasoning_token_count"):
            msg.pop(key, None)
        return self._ensure_message_token_count(msg)

    def _session_token_count(self, messages: list[dict[str, Any]] | None = None) -> int:
        """What the session's history costs as the next turn would send it."""
        source = messages if messages is not None else (self.session.messages if self.session else [])
        return self._history_send_weight(source)

    def _stored_token_count(self, messages: list[dict[str, Any]]) -> int:
        """Everything stored that the model could see (incl. old tool output)."""
        from captain_claw.msg_origin import is_model_hidden_tool

        return sum(
            self._ensure_message_token_count(msg) for msg in messages
            if not is_model_hidden_tool(msg)
        )

    def _content_token_count(self, msg: dict[str, Any]) -> int:
        """Tokens of a message's text alone (tool-call arguments are dropped
        once the turn is over)."""
        if not msg.get("tool_calls"):
            return self._ensure_message_token_count(msg)
        content = str(msg.get("content", "") or "")
        return self._count_tokens(content) if content.strip() else 0

    def _history_send_weight(self, messages: list[dict[str, Any]]) -> int:
        """The tokens ``messages`` cost when replayed as earlier turns'
        history (see ``_send_weights``)."""
        return sum(self._send_weights(messages))

    def _send_weights(self, messages: list[dict[str, Any]]) -> list[int]:
        """Each message's share of what ``messages`` cost when replayed as
        earlier turns' history, following _build_messages: hidden synthetic
        rows and tool output weigh nothing, tool-call-only steps vanish,
        earlier openers lose their surface rules / stale clock, and a run of
        assistant messages carries its last reasoning once (on the message
        that has it)."""
        weights = [0] * len(messages)
        if not messages:
            return weights
        from captain_claw import msg_origin

        hidden: set[int] = set()
        provenance = getattr(self, "_provenance_hidden_messages", None)
        if callable(provenance):
            try:
                hidden, _events = provenance(messages, len(messages))
            except Exception:
                hidden = set()
        last_opener = max(
            (i for i, m in enumerate(messages) if msg_origin.is_turn_opener(m)), default=-1,
        )
        replays = self._replays_reasoning()
        run_reasoning: tuple[int, int] | None = None     # (index, tokens)
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "")).strip().lower()
            if idx in hidden or msg_origin.is_model_hidden_tool(msg) or role not in ("user", "assistant"):
                continue
            if role == "user":
                if run_reasoning:
                    weights[run_reasoning[0]] += run_reasoning[1]
                run_reasoning = None
                stored = self._ensure_message_token_count(msg)
                if idx != last_opener:
                    view = msg_origin.model_view_text(msg)
                    if view != str(msg.get("content", "") or ""):
                        stored = self._count_tokens(view)
                weights[idx] = stored
                continue
            content_tokens = self._content_token_count(msg)
            if not content_tokens:
                continue                         # a stripped tool-call step
            weights[idx] = content_tokens
            if replays:
                reasoning = self._ensure_reasoning_token_count(msg)
                if reasoning:
                    run_reasoning = (idx, reasoning)   # a merged run keeps its last
        if run_reasoning:
            weights[run_reasoning[0]] += run_reasoning[1]
        return weights

    def _history_budget_estimate(self) -> int:
        """The history budget the last request had (tier window less the
        system prompt and tool schemas), else the tier window."""
        max_tokens = max(1, int(get_config().context.max_tokens))
        window = getattr(self, "last_context_window", None)
        budget = int(window.get("history_budget_tokens") or 0) if isinstance(window, dict) else 0
        return budget if 0 < budget <= max_tokens else max_tokens

    def _replays_reasoning(self) -> bool:
        """Whether this agent's provider carries ``reasoning_content`` on
        replayed assistant messages into the model's context. Known for
        DeepSeek (its thinking mode requires it on every later request once
        tools are in use) and Gemini (LiteLLM sends it as thought parts);
        anything else is not counted."""
        try:
            from captain_claw.llm import LiteLLMProvider

            provider = getattr(self, "provider", None)
            if not isinstance(provider, LiteLLMProvider):
                return False
            name = str(getattr(provider, "provider", "") or "").strip().lower()
            model = str(getattr(provider, "model", "") or "").strip().lower()
            return name in ("deepseek", "gemini") or "deepseek" in model
        except Exception:
            return False

    def _wire_token_count(self, msg: dict[str, Any]) -> int:
        """Tokens a stored message costs as sent: content and tool-call
        arguments, plus replayed reasoning where the provider carries it."""
        tokens = self._ensure_message_token_count(msg)
        if self._replays_reasoning():
            tokens += self._ensure_reasoning_token_count(msg)
        return tokens

    @staticmethod
    def _compact_role(role: str) -> str:
        """Normalize role label for summaries."""
        normalized = (role or "").strip().lower()
        return normalized if normalized else "unknown"

    def _format_compaction_messages(
        self,
        messages: list[dict[str, Any]],
        max_total_chars: int = 24000,
        max_item_chars: int = 600,
    ) -> str:
        """Format messages for compaction summarization prompt."""
        from captain_claw.msg_origin import is_model_hidden_tool, is_turned_down

        lines: list[str] = []
        consumed = 0
        # Debug echoes would fill the excerpt budget with retrieval dumps; a
        # reply a gate turned down and its corrective (which quotes made-up
        # IDs back) are no part of the conversation to carry on.
        messages = [msg for msg in messages
                    if not is_model_hidden_tool(msg) and not is_turned_down(msg)]
        for idx, msg in enumerate(messages, start=1):
            role = self._compact_role(str(msg.get("role", "")))
            tool_name = str(msg.get("tool_name", "")).strip()
            label = f"{idx}. {role}"
            if tool_name:
                label += f"({tool_name})"
            content = re.sub(r"\s+", " ", str(msg.get("content", "")).strip())
            if len(content) > max_item_chars:
                content = content[:max_item_chars].rstrip() + "... [truncated]"
            line = f"{label}: {content}"
            if consumed + len(line) > max_total_chars:
                lines.append("[... older conversation excerpt truncated for compaction ...]")
                break
            lines.append(line)
            consumed += len(line)
        return "\n".join(lines)

    def _fallback_compaction_summary(self, messages: list[dict[str, Any]]) -> str:
        """Fallback summary when LLM-based compaction summarization fails."""
        from captain_claw.msg_origin import is_turned_down

        if not messages:
            return "No prior messages available for summary."
        highlights: list[str] = []
        for msg in [msg for msg in messages if not is_turned_down(msg)][-8:]:
            role = self._compact_role(str(msg.get("role", "")))
            content = re.sub(r"\s+", " ", str(msg.get("content", "")).strip())
            if not content:
                continue
            snippet = content[:180].rstrip()
            if len(content) > 180:
                snippet += "..."
            highlights.append(f"- {role}: {snippet}")
        if not highlights:
            return "Prior conversation compacted."
        return "Key points from earlier conversation:\n" + "\n".join(highlights)

    async def _compaction_summary_text(self, messages: list[dict[str, Any]]) -> str:
        """The summary that replaces folded messages: a deterministic digest
        grouped by topic (``context.compaction_summary: digest``, the
        default), or the agent's model summarising them (``model``)."""
        mode = str(getattr(get_config().context, "compaction_summary", "digest") or "digest")
        if mode.strip().lower() == "digest":
            try:
                digest = self._digest_for_compaction(messages)
                if digest:
                    return digest
            except Exception as exc:
                log.warning("Compaction digest failed; summarising with the model", error=str(exc))
        return await self._summarize_for_compaction(messages)

    def _digest_for_compaction(self, messages: list[dict[str, Any]]) -> str:
        """A digest of folded messages, no LLM call: each exchange a person
        started (what they asked, the reply they got) grouped under its
        conversation topic with the topic's id, the rest as dated one-liners,
        and a count of the automated turns and tool results folded with them.
        The full text stays reachable: ``topics get <id>`` and the history
        search (compaction archives the folded messages first)."""
        from captain_claw import msg_origin
        from captain_claw.conversation_topics import _conversation_items, get_topics_manager

        items = _conversation_items(self, messages)
        exchanges: list[dict[str, Any]] = []
        for item in items:
            if item["role"] == "user" or not exchanges:
                exchanges.append({"ask": None, "reply": None, "ids": [], "ts": item["ts"]})
            if item["role"] == "user":
                exchanges[-1]["ask"] = exchanges[-1]["ask"] or item["excerpt"]
            else:
                exchanges[-1]["reply"] = item["excerpt"]     # the last one (a relayed result)
            exchanges[-1]["ids"].append(item["msg_id"])
        if not exchanges:
            return ""        # nothing a person started: the model summarises it
        try:
            topic_of = get_topics_manager().topics_for_msg_ids(
                [mid for ex in exchanges for mid in ex["ids"]])
        except Exception:
            topic_of = {}
        groups: dict[str, list[dict[str, Any]]] = {}
        labels: dict[str, str] = {}
        loose: list[dict[str, Any]] = []
        for ex in exchanges:
            hit = next((topic_of[mid] for mid in ex["ids"] if mid in topic_of), None)
            if hit is None:
                loose.append(ex)
                continue
            groups.setdefault(hit[0], []).append(ex)
            labels[hit[0]] = hit[1]

        automated: dict[str, int] = {}
        tool_results = 0
        for msg in messages:
            role = str(msg.get("role", ""))
            if role == "tool" and not msg_origin.is_model_hidden_tool(msg):
                tool_results += 1
            elif role == "user" and msg_origin.is_turn_opener(msg) and not msg_origin.is_human_input(msg):
                origin = msg_origin.origin_of(msg)
                automated[origin] = automated.get(origin, 0) + 1

        def _clip(text: str | None, limit: int) -> str:
            flat = " ".join(str(text or "").split())
            return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"

        def _reply_clip(text: str | None, limit: int) -> str:
            # No double quote inside: the made-up ID check cuts a quoted reply
            # out of the summary up to its closing quote (fabrication_guard.
            # without_digest_replies) — the model's words, not what it was given.
            return _clip(str(text or "").replace('"', "'"), limit)

        lines = [
            "Digest of the earlier part of this conversation (folded by compaction; "
            "`topics get <id>` and the history search have the full text):",
        ]
        earlier = _previous_summary(messages)
        if earlier:
            lines.append("Before that: " + _clip(earlier, _DIGEST_EARLIER_CHARS))
        if groups:
            lines.append("By topic:")
            # The topics nearest the kept conversation first to survive the cut.
            newest = sorted(groups.items(), key=lambda kv: kv[1][-1]["ts"])[-_DIGEST_TOPICS:]
            for topic_id, group in newest:
                first, last = group[0]["ts"][:10], group[-1]["ts"][:10]
                span = first if first == last else f"{first} → {last}"
                lines.append(f"- {labels[topic_id]} [{topic_id}] — {len(group)} exchange(s), {span}")
                if group[-1]["ask"]:
                    lines.append(f"  last asked: \"{_clip(group[-1]['ask'], 160)}\"")
                if group[-1]["reply"]:
                    lines.append(f"  last reply: \"{_reply_clip(group[-1]['reply'], 200)}\"")
            if len(groups) > _DIGEST_TOPICS:
                lines.append(f"- … and {len(groups) - _DIGEST_TOPICS} more topic(s)")
        if loose:
            lines.append("Other exchanges:")
            for ex in loose[-_DIGEST_LOOSE:]:
                ask = _clip(ex["ask"], 120) if ex["ask"] else "(reply)"
                reply = f" → \"{_reply_clip(ex['reply'], 140)}\"" if ex["reply"] else ""
                lines.append(f"- {ex['ts'][:10]} \"{ask}\"{reply}")
            if len(loose) > _DIGEST_LOOSE:
                lines.append(f"- … and {len(loose) - _DIGEST_LOOSE} earlier exchange(s)")
        folded = []
        if automated:
            folded.append(", ".join(f"{n} {kind}" for kind, n in sorted(automated.items())) + " turn(s)")
        if tool_results:
            folded.append(f"{tool_results} tool result(s)")
        if folded:
            lines.append("Also folded: " + "; ".join(folded) + ".")
        return "\n".join(lines)

    async def _summarize_for_compaction(self, messages: list[dict[str, Any]]) -> str:
        """Summarize older messages for long-session compaction."""
        if not messages:
            return "No prior messages available for summary."

        formatted = self._format_compaction_messages(messages)
        if not formatted.strip():
            return self._fallback_compaction_summary(messages)

        prompt = self.instructions.render(
            "compaction_summary_user_prompt.md",
            formatted=formatted,
        )
        rewrite_messages = [
            Message(
                role="system",
                content=self.instructions.load("compaction_summary_system_prompt.md"),
            ),
            Message(role="user", content=prompt),
        ]
        try:
            max_tokens = min(2048, int(get_config().model.max_tokens))
            try:
                response = await self._complete_with_guards(
                    messages=rewrite_messages,
                    tools=None,
                    interaction_label="compaction_summary",
                    max_tokens=max_tokens,
                )
            except Exception as e:
                # A stream that breaks before its first token raises; the
                # summary replaces the old history, so it gets one more try.
                log.warning("Compaction summary call failed; retrying once", error=str(e))
                response = await self._complete_with_guards(
                    messages=rewrite_messages,
                    tools=None,
                    interaction_label="compaction_summary",
                    max_tokens=max_tokens,
                )
            # A thinking model can spend the cap on reasoning and stop mid
            # summary, or the stream can break; the summary replaces the old
            # history, so a cut-off one is retried once, with room to finish.
            _reason = str(getattr(response, "finish_reason", "") or "").lower()
            if _reason in ("length", "max_tokens", "interrupted"):
                larger = min(4 * max_tokens, max(max_tokens, int(get_config().model.max_tokens)))
                if larger > max_tokens or _reason == "interrupted":
                    response = await self._complete_with_guards(
                        messages=rewrite_messages,
                        tools=None,
                        interaction_label="compaction_summary",
                        max_tokens=larger,
                    )
            summary = (response.content or "").strip()
            if summary and str(getattr(response, "finish_reason", "") or "").lower() not in ("length", "max_tokens", "interrupted"):
                return summary
            if summary:
                log.warning("Compaction summary was cut off; using it with the fallback appended")
                return summary + "\n\n" + self._fallback_compaction_summary(messages)
        except Exception as e:
            log.warning("Compaction summarization failed, using fallback", error=str(e))
        return self._fallback_compaction_summary(messages)

    @staticmethod
    def _limit_description_sentences(text: str, max_sentences: int = 5) -> str:
        """Normalize description text and cap sentence count."""
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        if not cleaned:
            return ""
        if max_sentences <= 0:
            return cleaned
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
        if not parts:
            return cleaned
        return " ".join(parts[:max_sentences]).strip()

    def sanitize_session_description(self, text: str, max_sentences: int = 5) -> str:
        """Public helper to normalize session descriptions."""
        return self._limit_description_sentences(text, max_sentences=max_sentences)

    def _fallback_session_description(self, target_session: Session) -> str:
        """Build deterministic description when LLM description generation fails."""
        user_messages = [
            re.sub(r"\s+", " ", str(msg.get("content", "")).strip())
            for msg in target_session.messages
            if str(msg.get("role", "")).strip().lower() == "user"
        ]
        tool_names = [
            str(msg.get("tool_name", "")).strip()
            for msg in target_session.messages
            if str(msg.get("role", "")).strip().lower() == "tool" and str(msg.get("tool_name", "")).strip()
        ]

        pieces: list[str] = []
        if user_messages:
            latest = user_messages[-1]
            if len(latest) > 180:
                latest = latest[:180].rstrip() + "..."
            pieces.append(f"Active focus: {latest}")
        if tool_names:
            unique_tools: list[str] = []
            for tool_name in tool_names:
                if tool_name in unique_tools:
                    continue
                unique_tools.append(tool_name)
            pieces.append(f"Common tools used: {', '.join(unique_tools[:5])}.")
        pieces.append(
            f'Session "{target_session.name}" has {len(target_session.messages)} messages and captures an ongoing task thread.'
        )

        raw = " ".join(pieces).strip()
        return self._limit_description_sentences(raw, max_sentences=5)

    async def generate_session_description(
        self,
        target_session: Session | None = None,
        max_sentences: int = 5,
    ) -> str:
        """Generate a short session description from session context and tasks."""
        session = target_session or self.session
        if not session:
            return ""
        if not session.messages:
            return self._limit_description_sentences(
                f'Session "{session.name}" has no conversation history yet.',
                max_sentences=max_sentences,
            )

        formatted = self._format_compaction_messages(
            session.messages,
            max_total_chars=18000,
            max_item_chars=500,
        )
        if not formatted.strip():
            return self._fallback_session_description(session)

        messages = [
            Message(
                role="system",
                content=self.instructions.load("session_description_system_prompt.md"),
            ),
            Message(
                role="user",
                content=self.instructions.render(
                    "session_description_user_prompt.md",
                    session_name=session.name,
                    max_sentences=max_sentences,
                    conversation_excerpt=formatted,
                ),
            ),
        ]
        try:
            max_tokens = min(400, int(get_config().model.max_tokens))
            self._set_runtime_status("thinking")
            response = await self._complete_with_guards(
                messages=messages,
                tools=None,
                interaction_label="session_description",
                max_tokens=max_tokens,
            )
            generated = self._limit_description_sentences(
                response.content or "",
                max_sentences=max_sentences,
            )
            if generated:
                return generated
        except Exception as e:
            log.warning("Session description generation failed, using fallback", error=str(e))

        return self._fallback_session_description(session)

    # ── Topic titles ─────────────────────────────────────────────────

    @staticmethod
    def fallback_session_title(target_session: Session | None) -> str:
        """The first user turn, trimmed — what a Topics list would show anyway.
        Typed slash commands are control lines, not turns."""
        for msg in (getattr(target_session, "messages", None) or []):
            if msg.get("role") != "user":
                continue
            text = " ".join(str(msg.get("content") or "").split())
            if not text or text.startswith("/"):
                continue
            if len(text) <= 48:
                return text
            cut = text[:47]
            if " " in cut:
                cut = cut.rsplit(" ", 1)[0]   # whole words only
            return cut.rstrip(" ,;:") + "…"
        return ""

    @staticmethod
    def sanitize_session_title(text: str) -> str:
        """The title in a model reply, or "" when there is none to trust.

        Trusted: what is between ``<title>`` tags (the prompt asks for them),
        else a reply that is a single short line once ``<think>`` blocks are
        gone. Anything longer — a reasoning model that spent its budget
        thinking out loud, a paraphrase of the prompt — yields "" so the
        caller falls back to the first user message rather than labelling a
        topic with leaked reasoning. Quotes and a "Title:" prefix stripped,
        no trailing punctuation, at most 8 words and 60 characters."""
        raw = (text or "").strip()
        if not raw:
            return ""
        tagged = re.search(r"<title>(.*?)</title>", raw, flags=re.IGNORECASE | re.DOTALL)
        if tagged:
            line = " ".join(tagged.group(1).split())
        else:
            body = re.sub(
                r"<\s*(think|thinking|reasoning)\s*>.*?(?:<\s*/\s*\1\s*>|$)", " ", raw,
                flags=re.IGNORECASE | re.DOTALL,
            )
            lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
            if len(lines) != 1 or len(lines[0].split()) > 8:
                return ""
            line = lines[0]
        line = line.strip("\"'`“”«»*_ ").strip()
        line = re.sub(r"^(?:title|topic|naslov|tema)\s*:\s*", "", line, flags=re.IGNORECASE)
        line = line.strip("\"'`“”«»*_ ").rstrip(".!?:;,").strip()
        words = line.split()
        if len(words) > 8:
            line = " ".join(words[:8])
        return line[:60].strip()

    async def generate_session_title(self, target_session: Session | None = None) -> str:
        """A short title (≤ 6 words) for *target_session* from its opening
        turns — one small LLM call; the first user message when that fails.
        Empty for a session with no messages."""
        session = target_session or self.session
        if not session or not session.messages:
            return ""
        fallback = self.fallback_session_title(session)
        formatted = self._format_compaction_messages(
            session.messages[:8],
            max_total_chars=4000,
            max_item_chars=400,
        )
        if not formatted.strip():
            return fallback
        messages = [
            Message(
                role="system",
                content=self.instructions.load("session_title_system_prompt.md"),
            ),
            Message(
                role="user",
                content=self.instructions.render(
                    "session_title_user_prompt.md",
                    conversation_excerpt=formatted,
                ),
            ),
        ]
        try:
            response = await self._complete_with_guards(
                messages=messages,
                tools=None,
                interaction_label="session_title",
                max_tokens=120,
            )
            title = self.sanitize_session_title(response.content or "")
            if title:
                return title
        except Exception as e:
            log.warning("Session title generation failed, using fallback", error=str(e))
        return fallback

    def archive_current_session_to_history(self) -> int:
        """Freeze the active session's raw messages into append-only history
        memory — the same verbatim preservation compaction does before dropping
        messages, but for the WHOLE session when the user starts a new one. So a
        conversation stays searchable (and topic-able) after it's left behind.

        Idempotent (history_id is a content hash), so re-archiving the same
        messages is a no-op and overlap with a prior compaction snapshot is
        harmless. No-op when there's no session/memory or the session is empty.
        Never raises. Returns the number of messages archived (0 if none).
        """
        session = getattr(self, "session", None)
        memory = getattr(self, "memory", None)
        if session is None or memory is None:
            return 0
        messages = list(getattr(session, "messages", None) or [])
        if not messages:
            return 0
        try:
            return memory.archive_session_history(
                session_id=session.id,
                session_name=getattr(session, "name", "") or session.id,
                messages=messages,
            )
        except Exception as exc:
            log.warning("Failed to archive session history on new session", error=str(exc))
            return 0

    async def compact_session(
        self,
        force: bool = False,
        trigger: str = "manual",
    ) -> tuple[bool, dict[str, Any]]:
        """Compact session by summarizing older messages and keeping recent context."""
        # Compaction rewrites session.messages: the governor's cut point (a
        # session index) no longer means anything.
        _reset = getattr(self, "_reset_turn_window", None)
        if callable(_reset):
            _reset()
        if not self.session:
            return False, {"reason": "no_session"}

        cfg = get_config()
        messages = self.session.messages
        if len(messages) < 3:
            return False, {"reason": "too_few_messages", "message_count": len(messages)}

        max_tokens = max(1, int(cfg.context.max_tokens))
        # Measured against the room history really has (the system prompt
        # and tool schemas come off the tier window first), or history would
        # be trimmed out of the prompt without ever being summarised.
        history_budget = self._history_budget_estimate()
        threshold_tokens = max(1, int(history_budget * float(cfg.context.compaction_threshold)))
        # What the next request would actually carry as history — and, as a
        # guard on storage, everything stored (old tool output can pile up
        # far past what is ever sent).
        total_tokens = self._session_token_count(messages)
        stored_tokens = self._stored_token_count(messages)
        storage_limit = _STORAGE_COMPACTION_FACTOR * max_tokens
        if not force and total_tokens <= threshold_tokens and stored_tokens <= storage_limit:
            return False, {
                "reason": "below_threshold",
                "total_tokens": total_tokens,
                "stored_tokens": stored_tokens,
                "threshold_tokens": threshold_tokens,
            }

        ratio = float(cfg.context.compaction_ratio)
        ratio = min(max(ratio, 0.05), 0.95)
        target_recent_tokens = max(1, int(history_budget * ratio))

        max_keep_if_compacting = max(1, len(messages) - 1)
        min_keep_messages = min(4, max_keep_if_compacting)
        keep_count = 0
        kept_tokens = 0
        # Compacting for storage — or forced (a /compact, an orphan_fix that
        # must fold broken tool pairs away): the kept tail is measured by what
        # it stores (tool output included), or little would be folded away.
        from captain_claw.msg_origin import is_model_hidden_tool

        storage_triggered = force or (
            total_tokens <= threshold_tokens and stored_tokens > storage_limit
        )
        send_weights = [] if storage_triggered else self._send_weights(messages)
        for pos in range(len(messages) - 1, -1, -1):
            msg = messages[pos]
            if storage_triggered:
                token_count = 0 if is_model_hidden_tool(msg) else self._ensure_message_token_count(msg)
            else:
                token_count = send_weights[pos]
            if keep_count < min_keep_messages or kept_tokens + token_count <= target_recent_tokens:
                keep_count += 1
                kept_tokens += token_count
                continue
            break

        if keep_count >= len(messages):
            if force and len(messages) > 1:
                keep_count = len(messages) - 1
            else:
                return False, {"reason": "nothing_to_compact", "message_count": len(messages)}

        old_messages = messages[:-keep_count]
        recent_messages = messages[-keep_count:]
        # What the folded messages showed stays known to the made-up ID check
        # (a message some writer added past the session's ledger included).
        try:
            from captain_claw import fabrication_guard

            _ledger = fabrication_guard.ledger_with_all(
                self.session.metadata.get(fabrication_guard.ID_LEDGER_KEY), old_messages)
            if _ledger is not None:
                self.session.metadata[fabrication_guard.ID_LEDGER_KEY] = _ledger
        except Exception:
            pass

        # Freeze the raw messages we're about to drop into append-only history
        # memory so they remain verbatim-searchable after compaction — the
        # summary alone loses specifics (exact models, names, lists).
        memory = getattr(self, "memory", None)
        if memory is not None:
            try:
                memory.archive_session_history(
                    session_id=self.session.id,
                    session_name=getattr(self.session, "name", "") or self.session.id,
                    messages=old_messages,
                )
            except Exception as exc:
                log.warning("Failed to archive history before compaction", error=str(exc))

        # PR D: members' private data is never folded into a summary (the
        # archive above leaves flagged messages out too).
        from captain_claw import member_privacy

        _learnable = member_privacy.learnable(old_messages)
        summary_text = (await self._compaction_summary_text(_learnable) if _learnable
                        else member_privacy.COMPACTION_PRIVATE_NOTE)
        summary_content = (
            "Conversation summary of earlier messages (compacted memory):\n"
            f"{summary_text.strip()}"
        )
        now_iso = datetime.now(UTC).isoformat()
        summary_message = {
            "role": "assistant",
            "content": summary_content,
            "tool_call_id": None,
            "tool_name": "compaction_summary",
            "tool_arguments": {
                "trigger": trigger,
                "compacted_messages": len(old_messages),
                "kept_messages": len(recent_messages),
            },
            "token_count": self._count_tokens(summary_content),
            "timestamp": now_iso,
            "message_id": uuid.uuid4().hex[:12],
            "origin": "system_note",
            "origin_detail": "compaction",
        }

        self.session.messages = [summary_message, *recent_messages]
        self.session.updated_at = now_iso
        # PR D: the carry-over cache rescans the rewritten session.
        setattr(self, member_privacy.CARRY_ATTR, None)

        after_tokens = self._session_token_count(self.session.messages)
        if storage_triggered:
            # Folded tool output is what shrank: report stored sizes, or a
            # /compact could read as growth (a summary outweighs terse text).
            total_tokens = stored_tokens
            after_tokens = self._stored_token_count(self.session.messages)
        compact_meta = self.session.metadata.setdefault("compaction", {})
        compact_meta["count"] = int(compact_meta.get("count", 0)) + 1
        compact_meta[f"{trigger}_count"] = int(compact_meta.get(f"{trigger}_count", 0)) + 1
        compact_meta["last_trigger"] = trigger
        compact_meta["last_before_tokens"] = total_tokens
        compact_meta["last_after_tokens"] = after_tokens
        compact_meta["last_compacted_messages"] = len(old_messages)
        compact_meta["last_kept_messages"] = len(recent_messages)
        compact_meta["last_compacted_at"] = now_iso

        await self.session_manager.save_session(self.session)

        monitor_output = (
            f"Compaction trigger={trigger}\n"
            f"before_tokens={total_tokens}\n"
            f"after_tokens={after_tokens}\n"
            f"compacted_messages={len(old_messages)}\n"
            f"kept_messages={len(recent_messages)}"
        )
        self._emit_tool_output(
            "compaction",
            {
                "trigger": trigger,
                "force": force,
                "before_tokens": total_tokens,
                "after_tokens": after_tokens,
            },
            monitor_output,
        )

        return True, {
            "before_tokens": total_tokens,
            "after_tokens": after_tokens,
            "compacted_messages": len(old_messages),
            "kept_messages": len(recent_messages),
            "trigger": trigger,
        }

    async def _compact_messages_snapshot(
        self,
        messages: list[dict[str, Any]],
        trigger: str = "procreate",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Compact a copied message list without mutating source session messages."""
        snapshot = copy.deepcopy(messages)
        if len(snapshot) < 3:
            return snapshot, {"reason": "too_few_messages", "message_count": len(snapshot)}

        cfg = get_config()
        ratio = float(cfg.context.compaction_ratio)
        ratio = min(max(ratio, 0.05), 0.95)
        target_recent_tokens = max(1, int(self._history_budget_estimate() * ratio))

        max_keep_if_compacting = max(1, len(snapshot) - 1)
        min_keep_messages = min(4, max_keep_if_compacting)
        keep_count = 0
        kept_tokens = 0
        send_weights = self._send_weights(snapshot)
        for pos in range(len(snapshot) - 1, -1, -1):
            token_count = send_weights[pos]
            if keep_count < min_keep_messages or kept_tokens + token_count <= target_recent_tokens:
                keep_count += 1
                kept_tokens += token_count
                continue
            break

        if keep_count >= len(snapshot):
            if len(snapshot) > 1:
                keep_count = len(snapshot) - 1
            else:
                return snapshot, {"reason": "nothing_to_compact", "message_count": len(snapshot)}

        old_messages = snapshot[:-keep_count]
        recent_messages = snapshot[-keep_count:]
        # PR D: members' private data is never folded into a summary.
        from captain_claw import member_privacy

        _learnable = member_privacy.learnable(old_messages)
        summary_text = (await self._compaction_summary_text(_learnable) if _learnable
                        else member_privacy.COMPACTION_PRIVATE_NOTE)
        summary_content = (
            "Conversation summary of earlier messages (compacted memory):\n"
            f"{summary_text.strip()}"
        )
        now_iso = datetime.now(UTC).isoformat()
        summary_message = {
            "role": "assistant",
            "content": summary_content,
            "tool_call_id": None,
            "tool_name": "compaction_summary",
            "tool_arguments": {
                "trigger": trigger,
                "compacted_messages": len(old_messages),
                "kept_messages": len(recent_messages),
            },
            "token_count": self._count_tokens(summary_content),
            "timestamp": now_iso,
            "message_id": uuid.uuid4().hex[:12],
            "origin": "system_note",
            "origin_detail": "compaction",
        }
        compacted_messages = [summary_message, *recent_messages]
        setattr(self, member_privacy.CARRY_ATTR, None)
        return compacted_messages, {
            "compacted_messages": len(old_messages),
            "kept_messages": len(recent_messages),
            "before_messages": len(snapshot),
            "after_messages": len(compacted_messages),
            "trigger": trigger,
        }

    def is_session_memory_protected(self) -> bool:
        """Return whether current session blocks memory reset operations."""
        if not self.session or not isinstance(self.session.metadata, dict):
            return False

        protection_meta = self.session.metadata.get("memory_protection")
        if isinstance(protection_meta, dict):
            return bool(protection_meta.get("enabled", False))

        legacy_value = self.session.metadata.get("memory_protected")
        if isinstance(legacy_value, bool):
            return legacy_value
        return False

    async def set_session_memory_protection(
        self,
        enabled: bool,
        persist: bool = True,
    ) -> tuple[bool, str]:
        """Enable or disable memory reset protection for the active session."""
        if not self.session:
            return False, "No active session"

        protection_meta = self.session.metadata.setdefault("memory_protection", {})
        protection_meta["enabled"] = bool(enabled)
        protection_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)
        if enabled:
            return True, "Session memory protection enabled"
        return True, "Session memory protection disabled"

    async def procreate_sessions(
        self,
        parent_one: Session,
        parent_two: Session,
        new_name: str,
        persist: bool = True,
    ) -> tuple[Session, dict[str, Any]]:
        """Create a child session by merging compacted memory from two parent sessions."""
        if parent_one.id == parent_two.id:
            raise ValueError("Choose two different parent sessions for /session procreate")

        name = new_name.strip()
        if not name:
            raise ValueError("Usage: /session procreate <id|name|#index> <id|name|#index> <new-name>")

        self._emit_tool_output(
            "session_procreate",
            {
                "step": "start",
                "parent_one_id": parent_one.id,
                "parent_two_id": parent_two.id,
                "new_name": name,
            },
            (
                "step=start\n"
                f'parent_one="{parent_one.name}" ({parent_one.id})\n'
                f'parent_two="{parent_two.name}" ({parent_two.id})\n'
                f'child_name="{name}"'
            ),
        )
        self._emit_tool_output(
            "session_procreate",
            {"step": "compact_parent_one", "session_id": parent_one.id, "session_name": parent_one.name},
            f'step=compact_parent_one\nworking_on="{parent_one.name}" ({parent_one.id})',
        )
        compacted_one, stats_one = await self._compact_messages_snapshot(
            parent_one.messages,
            trigger="procreate_parent_one",
        )
        self._emit_tool_output(
            "session_procreate",
            {"step": "compact_parent_one_done", "session_id": parent_one.id},
            (
                "step=compact_parent_one_done\n"
                f"compacted_messages={int(stats_one.get('compacted_messages', 0))}\n"
                f"kept_messages={int(stats_one.get('kept_messages', 0))}"
            ),
        )
        self._emit_tool_output(
            "session_procreate",
            {"step": "compact_parent_two", "session_id": parent_two.id, "session_name": parent_two.name},
            f'step=compact_parent_two\nworking_on="{parent_two.name}" ({parent_two.id})',
        )
        compacted_two, stats_two = await self._compact_messages_snapshot(
            parent_two.messages,
            trigger="procreate_parent_two",
        )
        self._emit_tool_output(
            "session_procreate",
            {"step": "compact_parent_two_done", "session_id": parent_two.id},
            (
                "step=compact_parent_two_done\n"
                f"compacted_messages={int(stats_two.get('compacted_messages', 0))}\n"
                f"kept_messages={int(stats_two.get('kept_messages', 0))}"
            ),
        )

        self._emit_tool_output(
            "session_procreate",
            {"step": "merge_memory"},
            "step=merge_memory\nstatus=combining_compacted_parent_memories",
        )
        merged_messages = [*compacted_one, *compacted_two]
        now_iso = datetime.now(UTC).isoformat()
        metadata = {
            "procreate": {
                "created_at": now_iso,
                "parent_one": {"id": parent_one.id, "name": parent_one.name, "stats": stats_one},
                "parent_two": {"id": parent_two.id, "name": parent_two.name, "stats": stats_two},
                "merged_messages": len(merged_messages),
            }
        }

        self._emit_tool_output(
            "session_procreate",
            {"step": "create_child_session", "new_name": name},
            f'step=create_child_session\nchild_name="{name}"',
        )
        child = await self.session_manager.create_session(name=name, metadata=metadata)
        child.messages = merged_messages
        child.updated_at = now_iso
        if persist:
            self._emit_tool_output(
                "session_procreate",
                {"step": "save_child_session", "session_id": child.id},
                f'step=save_child_session\nsession_id="{child.id}"',
            )
            await self.session_manager.save_session(child)

        self._emit_tool_output(
            "session_procreate",
            {"step": "done", "session_id": child.id, "merged_messages": len(merged_messages)},
            (
                "step=done\n"
                f'session_id="{child.id}"\n'
                f"merged_messages={len(merged_messages)}"
            ),
        )
        return child, {
            "parent_one_compacted": int(stats_one.get("compacted_messages", 0)),
            "parent_two_compacted": int(stats_two.get("compacted_messages", 0)),
            "merged_messages": len(merged_messages),
        }

    async def ensure_pipeline_subagent_contexts(
        self,
        pipeline: dict[str, Any] | None,
        *,
        task_ids: list[str] | None = None,
    ) -> list[str]:
        """Ensure active/selected tasks have isolated subagent session contexts."""
        if not isinstance(pipeline, dict):
            return []
        self._refresh_pipeline_task_order(pipeline)
        graph = pipeline.get("task_graph")
        if not isinstance(graph, dict) or not graph:
            return []

        subagent_meta = pipeline.setdefault("subagents", {})
        if not isinstance(subagent_meta, dict):
            pipeline["subagents"] = {}
            subagent_meta = pipeline["subagents"]
        enabled = bool(subagent_meta.get("enabled", True))
        if not enabled:
            return []

        max_spawn_depth = max(0, int(subagent_meta.get("max_spawn_depth", 2)))
        max_active_children = max(1, int(subagent_meta.get("max_active_children", 5)))
        allow_agents = subagent_meta.get("allow_agents")
        if not isinstance(allow_agents, list) or not allow_agents:
            allow_agents = ["*"]
            subagent_meta["allow_agents"] = allow_agents
        active_child_ids = [
            str(item).strip()
            for item in subagent_meta.get("active_child_session_ids", [])
            if str(item).strip()
        ]
        subagent_meta["active_child_session_ids"] = active_child_ids

        targets: list[str] = []
        for task_id in task_ids or list(pipeline.get("active_task_ids", [])):
            cleaned = str(task_id).strip()
            if cleaned and cleaned not in targets:
                targets.append(cleaned)
        if not targets:
            return []

        parent_session_id = str(self.session.id) if self.session else ""
        parent_spawn_depth = 0
        if self.session and isinstance(self.session.metadata, dict):
            session_subagent = self.session.metadata.get("subagent")
            if isinstance(session_subagent, dict):
                parent_spawn_depth = max(0, int(session_subagent.get("spawn_depth", 0)))

        create_session = getattr(self.session_manager, "create_session", None)
        created_child_ids: list[str] = []
        for task_id in targets:
            node = graph.get(task_id)
            if not isinstance(node, dict):
                continue
            execution_context = node.get("execution_context")
            if not isinstance(execution_context, dict):
                execution_context = {}
                node["execution_context"] = execution_context
            execution_context.setdefault("context_id", f"context_{task_id}")
            execution_context.setdefault("spawned_by", parent_session_id)
            execution_context.setdefault("parent_task_id", "")
            execution_context.setdefault("token_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            execution_context.setdefault("compaction_count", 0)
            execution_context.setdefault("history", [])
            execution_context.setdefault("artifacts", [])
            execution_context.setdefault("variables", {})
            execution_context.setdefault("allow_agents", allow_agents)
            execution_context.setdefault("max_children", max_active_children)
            execution_context.setdefault("tool_allowlist", ["shell", "write", "read"])
            execution_context.setdefault("timeout_seconds", 120)

            existing_session_id = str(execution_context.get("session_id", "")).strip()
            if existing_session_id:
                continue

            spawn_depth = max(1, int(execution_context.get("spawn_depth", parent_spawn_depth + 1)))
            execution_context["spawn_depth"] = spawn_depth
            if spawn_depth > max_spawn_depth:
                execution_context["spawn_state"] = "depth_limited"
                continue
            if len(active_child_ids) >= max_active_children:
                execution_context["spawn_state"] = "active_children_capped"
                continue
            if not callable(create_session):
                execution_context["session_id"] = f"virtual:{task_id}"
                execution_context["spawn_state"] = "virtual"
                continue

            child_name_base = self.session.name if self.session else "session"
            child_name = f"{child_name_base} :: task {task_id}"
            child_metadata = {
                "subagent": {
                    "spawned_by": parent_session_id,
                    "task_id": task_id,
                    "spawn_depth": spawn_depth,
                    "allow_agents": allow_agents,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            }
            # A member's or visitor's task session is as private as theirs.
            parent_meta = getattr(self.session, "metadata", None) if self.session else None
            if isinstance(parent_meta, dict):
                for key in ("speaker_id", "speaker_lane", "speaker_name"):
                    if parent_meta.get(key):
                        child_metadata[key] = parent_meta[key]
            try:
                child = await create_session(name=child_name[:120], metadata=child_metadata)
                child_id = str(child.id).strip()
                if not child_id:
                    execution_context["spawn_state"] = "spawn_failed"
                    execution_context["spawn_error"] = "missing_child_id"
                    continue
                execution_context["session_id"] = child_id
                execution_context["spawn_state"] = "spawned"
                active_child_ids.append(child_id)
                created_child_ids.append(child_id)
            except Exception as e:
                execution_context["spawn_state"] = "spawn_failed"
                execution_context["spawn_error"] = str(e)[:240]

        subagent_meta["active_child_session_ids"] = active_child_ids
        return created_child_ids

    async def _auto_compact_if_needed(self) -> None:
        """Compact session automatically when context usage exceeds threshold."""
        compacted, stats = await self.compact_session(force=False, trigger="auto")
        if compacted:
            log.info(
                "Auto compaction completed",
                before_tokens=stats.get("before_tokens"),
                after_tokens=stats.get("after_tokens"),
                compacted_messages=stats.get("compacted_messages"),
            )

    def _turn_start_after_compaction(
        self,
        turn_user_msg: dict[str, Any] | None,
        captured_idx: int,
    ) -> int:
        """Where the current turn starts in ``session.messages``.

        ``captured_idx`` (the length before the turn's user message went in)
        goes stale when compaction swaps the list for ``[summary, *tail]``.
        The turn's user message is found by identity, since compaction keeps
        the newest messages as the same objects. If it was folded into the
        summary itself (a forced mid-turn compaction), the turn starts after
        the summary — past any leading tool results, whose tool_calls went
        into the summary too: sent as orphans they would repeat the very 400
        the forced compaction was meant to clear. (``captured_idx`` indexes
        the list before compaction, so it plays no part there.) When the
        message is found the index only ever moves back, so a turn with no
        compaction keeps the start it captured.
        """
        if not self.session:
            return 0
        messages = self.session.messages
        if turn_user_msg is not None:
            for idx in range(len(messages) - 1, -1, -1):
                if messages[idx] is turn_user_msg:
                    return min(captured_idx, idx)
            start = 0
            if messages and str(messages[0].get("tool_name", "") or "") == "compaction_summary":
                start = 1
            while start < len(messages) and str(messages[start].get("role", "")) == "tool":
                start += 1
            return start
        return max(0, min(captured_idx, len(messages)))

    def _sync_runtime_flags_from_session(self) -> None:
        """Load runtime feature flags from active session metadata."""
        from captain_claw.plan_mode import DEFAULT_PLAN_LEVEL, normalize_plan_level

        cfg = get_config()
        pipeline_mode = "loop"
        plan_mode_auto = False
        plan_mode_level = DEFAULT_PLAN_LEVEL
        monitor_trace_llm = bool(getattr(cfg.ui, "monitor_trace_llm", False))
        monitor_trace_pipeline = bool(getattr(cfg.ui, "monitor_trace_pipeline", True))
        llm_session_logging = bool(getattr(cfg.logging, "llm_session_logging", False))
        if self.session and isinstance(self.session.metadata, dict):
            planning_meta = self.session.metadata.get("planning")
            if isinstance(planning_meta, dict):
                raw_mode = str(planning_meta.get("mode", "")).strip().lower()
                if raw_mode in {"loop", "contracts"}:
                    pipeline_mode = raw_mode
                elif bool(planning_meta.get("enabled", False)):
                    # Backward compatibility with older session metadata.
                    pipeline_mode = "contracts"
                plan_mode_auto = bool(planning_meta.get("plan_mode_auto", False))
                plan_mode_level = normalize_plan_level(
                    planning_meta.get("plan_mode_level")
                )
            monitor_meta = self.session.metadata.get("monitor")
            if isinstance(monitor_meta, dict) and "trace_llm" in monitor_meta:
                monitor_trace_llm = bool(monitor_meta.get("trace_llm", False))
            if isinstance(monitor_meta, dict) and "trace_pipeline" in monitor_meta:
                monitor_trace_pipeline = bool(monitor_meta.get("trace_pipeline", True))
            if isinstance(monitor_meta, dict) and "llm_session_logging" in monitor_meta:
                llm_session_logging = bool(monitor_meta.get("llm_session_logging", False))
        self.pipeline_mode = pipeline_mode
        self.planning_enabled = self.pipeline_mode == "contracts"
        self.plan_mode_auto = plan_mode_auto
        self.plan_mode_level = plan_mode_level
        self.monitor_trace_llm = monitor_trace_llm
        self.monitor_trace_pipeline = monitor_trace_pipeline
        self.llm_session_logging = llm_session_logging
        memory = getattr(self, "memory", None)
        if memory is not None:
            memory.set_active_session(self.session.id if self.session else None)
        self._skills_snapshot_cache = None
        selection = self._session_model_selection()
        if selection:
            model_id = str(selection.get("id", "")).strip()
            try:
                self._apply_model_option(selection, source="session", model_id=model_id,
                                         make_global=not getattr(self, "_provider_override", False))
                return
            except Exception as e:
                log.warning(
                    "Failed to apply session model selection, using default config",
                    error=str(e),
                )
        self._apply_default_config_model_if_needed()

    def refresh_session_runtime_flags(self) -> None:
        """Public helper to reload runtime flags after session switch."""
        self._sync_runtime_flags_from_session()

    async def set_pipeline_mode(self, mode: str, persist: bool = True) -> None:
        """Set execution pipeline mode for current session/runtime."""
        normalized = str(mode or "").strip().lower()
        if normalized not in {"loop", "contracts"}:
            raise ValueError("Invalid pipeline mode. Use 'loop' or 'contracts'.")
        self.pipeline_mode = normalized
        self.planning_enabled = self.pipeline_mode == "contracts"
        if not self.session:
            return
        planning_meta = self.session.metadata.setdefault("planning", {})
        planning_meta["mode"] = self.pipeline_mode
        planning_meta["enabled"] = self.planning_enabled  # backward-compat mirror
        planning_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)

    async def set_planning_mode(self, enabled: bool, persist: bool = True) -> None:
        """Backward-compatible alias for setting pipeline mode."""
        await self.set_pipeline_mode("contracts" if bool(enabled) else "loop", persist=persist)

    async def set_plan_mode_auto(self, enabled: bool, persist: bool = True) -> None:
        """Toggle plan-mode auto-routing for the current session."""
        self.plan_mode_auto = bool(enabled)
        if not self.session:
            return
        planning_meta = self.session.metadata.setdefault("planning", {})
        planning_meta["plan_mode_auto"] = self.plan_mode_auto
        planning_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)

    async def set_plan_mode_level(self, level: str, persist: bool = True) -> str:
        """Set plan-mode enrichment level (plain|enriched|insightful|complete).

        Returns the normalized level actually applied. Unknown values are
        coerced to ``DEFAULT_PLAN_LEVEL`` (``plain``) so the caller never has
        to validate before calling.
        """
        from captain_claw.plan_mode import normalize_plan_level

        normalized = normalize_plan_level(level)
        self.plan_mode_level = normalized
        if not self.session:
            return normalized
        planning_meta = self.session.metadata.setdefault("planning", {})
        planning_meta["plan_mode_level"] = normalized
        planning_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)
        return normalized

    async def set_monitor_trace_llm(self, enabled: bool, persist: bool = True) -> None:
        """Enable or disable full intermediate LLM tracing in monitor history."""
        self.monitor_trace_llm = bool(enabled)
        if not self.session:
            return
        monitor_meta = self.session.metadata.setdefault("monitor", {})
        monitor_meta["trace_llm"] = self.monitor_trace_llm
        monitor_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)

    async def set_monitor_trace_pipeline(self, enabled: bool, persist: bool = True) -> None:
        """Enable or disable compact pipeline trace logging in session history."""
        self.monitor_trace_pipeline = bool(enabled)
        if not self.session:
            return
        monitor_meta = self.session.metadata.setdefault("monitor", {})
        monitor_meta["trace_pipeline"] = self.monitor_trace_pipeline
        monitor_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)

    async def set_llm_session_logging(self, enabled: bool, persist: bool = True) -> None:
        """Enable or disable file-based LLM session logging."""
        self.llm_session_logging = bool(enabled)
        if not self.session:
            return
        monitor_meta = self.session.metadata.setdefault("monitor", {})
        monitor_meta["llm_session_logging"] = self.llm_session_logging
        monitor_meta["updated_at"] = datetime.now(UTC).isoformat()
        if persist:
            await self.session_manager.save_session(self.session)

    def _add_session_message(
        self,
        role: str,
        content: str,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_arguments: dict[str, Any] | None = None,
        system_hint: str | None = None,
        reasoning_content: str | None = None,
        *,
        origin: str | None = None,
        origin_detail: str | None = None,
    ) -> None:
        """Append message to session with per-message token metadata.

        ``origin`` defaults from context: the first user message of a
        ``complete()``/``stream()`` call is the turn's opener and carries the
        turn's origin and channel; any later user message is code-injected
        (a corrective) unless its text says otherwise.

        For assistant messages, ``reasoning_content`` is pulled from
        the per-call stash on the agent (set by
        :meth:`_complete_with_guards` whenever the provider returns
        thinking-mode output) if not passed explicitly. Stash is
        consumed (cleared) on use so each assistant message gets the
        reasoning that produced it, and a later non-LLM-driven
        ``_add_session_message`` call (e.g. a synthesized stall
        nudge) doesn't accidentally re-attach a stale value.
        """
        if not self.session:
            return
        # A model that read a photo of a card must not keep or repeat its
        # number: the agent's own words and what the vision / OCR tools read
        # are scrubbed before they're stored (other tool results carry IDs the
        # agent must use verbatim, so they're left alone).
        if content and (role == "assistant" or (role == "tool" and tool_name in _CARD_SCRUBBED_TOOLS)):
            from captain_claw.card_scrub import scrub

            content = scrub(content)[0]
        # DeepSeek's call markup (captain_claw/dsml.py) is a call, never words:
        # left in the history, a broken call teaches the model to write it again
        # instead of calling the tool. An emptied message is skipped in context.
        if content and role == "assistant":
            from captain_claw.dsml import has_dsml, strip_dsml

            if has_dsml(content):
                content = strip_dsml(content)
            # So is the call markup of any other model's template (call_markup.py).
            from captain_claw.call_markup import has_call_markup, strip_call_markup

            if has_call_markup(content):
                content = strip_call_markup(content)
        # Attach model label for assistant messages so the UI can display it.
        model_label = ""
        if role == "assistant":
            details = getattr(self, "_runtime_model_details", None) or {}
            provider = details.get("provider", "")
            model = details.get("model", "")
            if provider and model:
                model_label = f"{provider}:{model}"
            # Pull from stash if caller didn't pass one explicitly.
            # Required for DeepSeek thinking-mode round-trip — see
            # :class:`LLMResponse.reasoning_content`.
            if reasoning_content is None:
                stashed = getattr(self, "_pending_reasoning_content", "") or ""
                if stashed:
                    reasoning_content = stashed
            # Consume the stash unconditionally on assistant writes so
            # it can't bleed into the next message.
            try:
                self._pending_reasoning_content = ""
            except Exception:
                pass
        # The response's Anthropic tool searches ride on the assistant message
        # that stores it (stashed by _complete_with_guards, consumed here).
        _server_blocks: list[dict[str, Any]] = []
        if role == "assistant":
            _server_blocks = list(getattr(self, "_pending_server_blocks", None) or [])
            self._pending_server_blocks = []
        # Compute token count including tool_calls arguments — these
        # are sent to the LLM and must be budgeted accurately.
        _token_text = content
        if tool_calls:
            for _tc in tool_calls:
                _args_str = (_tc.get("function") or {}).get("arguments", "")
                if _args_str:
                    _token_text += _args_str
        if _server_blocks:
            _token_text += json.dumps(_server_blocks, separators=(",", ":"))
        # A thinking model's replayed reasoning, counted on its own.
        _reasoning_tokens = self._count_tokens(reasoning_content) if reasoning_content else 0
        _channel: str | None = None
        _source, _source_label = "", ""
        _words: str | None = None
        if origin is None:
            from captain_claw import member_privacy, msg_origin

            if role == "user" and getattr(self, member_privacy.SEEN_ATTR, False) is not True:
                turn = getattr(self, "_turn_origin", None)
                if isinstance(turn, tuple) and len(turn) == 3:
                    origin, origin_detail, _channel = turn
                    _src = getattr(self, "_turn_source", None)
                    if isinstance(_src, tuple) and len(_src) == 2:
                        _source, _source_label = _src
                    # The person's own words, for the turn's opening message only.
                    _words = getattr(self, "_turn_words", None)
                    self._turn_words = None
                else:
                    origin, origin_detail = msg_origin.resolve_turn_origin(content)
            elif role == "user":
                found = msg_origin.detect_literal(content)
                origin, origin_detail = found if found else ("corrective", origin_detail)
            else:
                origin = msg_origin.default_origin(
                    role, tool_name=tool_name or "", tool_call_id=tool_call_id or "",
                )
        self.session.add_message(
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_calls=tool_calls,
            tool_arguments=tool_arguments,
            token_count=self._count_tokens(_token_text),
            model=model_label,
            system_hint=system_hint,
            reasoning_content=reasoning_content,
            origin=origin,
            origin_detail=origin_detail or None,
            channel=_channel or None,
            source=_source or None,
            source_label=_source_label or None,
        )
        _added = self.session.messages[-1]
        if role == "assistant" and origin == "model" and not tool_calls:
            # The turn's reply: what was done on the person's Mac, counted by code, shown under it.
            from captain_claw import mac_ledger

            _receipt = self._mac_receipt() if mac_ledger.concerns(self) else None
            if _receipt:
                _added["mac_receipt"] = _receipt
        if isinstance(_words, str) and _words.strip() != str(content or "").strip():
            # The turn's text holds more than the person typed (a picture's
            # lines and guidance): their words, as their chat shows them.
            _added["words"] = _words
        if _server_blocks:
            _added["server_blocks"] = _server_blocks
        if tool_calls:
            _added["_tc_counted"] = True
        if _reasoning_tokens:
            _added["reasoning_token_count"] = _reasoning_tokens
            _added["_rc_counted"] = True
        # PR D: the turn's own input is marked (J17), and a message that holds
        # members' private data is flagged so no shared learning reads it.
        try:
            from captain_claw import member_privacy

            _m = self.session.messages[-1]
            member_privacy.mark_turn_input(self, _m)
            member_privacy.flag_new_message(self, _m)
        except Exception:
            pass
        memory = getattr(self, "memory", None)
        if memory is not None:
            memory.record_message(role, content)

    # ------------------------------------------------------------------
    # Post-write tool_call compaction
    # ------------------------------------------------------------------

    # A write this small stays whole in the model's history while the context
    # has room. Shortening every write past 200 characters left the model a
    # history in which each of its own write calls read ``content="[written to
    # disk: …]"``; Qwen models took that for how a write call is made and sent
    # a made-up note as the text of the next NEW file (5 of 18 writes in one
    # run, each refused by write_guard and paid for with a step).
    _KEEP_WRITE_CHARS = 8_000
    # Writes kept whole are shortened once a request fills this share of the
    # context budget: from there on the room is worth more.
    _KEEP_WRITES_UNTIL_SHARE = 0.5
    # A write under this is never worth shortening: the note is about as long.
    _WRITE_REF_MIN_CHARS = 200

    def _context_share(self) -> float:
        """How full the last request built was: 0.0–1.0 of the context budget
        (0.0 before the first request)."""
        window = getattr(self, "last_context_window", None) or {}
        try:
            budget = int(window.get("context_budget_tokens", 0) or 0)
            used = int(window.get("prompt_tokens", 0) or 0)
        except (TypeError, ValueError):
            return 0.0
        return used / budget if budget > 0 else 0.0

    def _context_is_tight(self) -> bool:
        """The last request filled its share of the budget, or history was
        already being left out of it."""
        window = getattr(self, "last_context_window", None) or {}
        try:
            dropped = int(window.get("dropped_messages", 0) or 0)
        except (TypeError, ValueError):
            dropped = 0
        return dropped > 0 or self._context_share() >= self._KEEP_WRITES_UNTIL_SHARE

    def _queue_write_compaction(
        self,
        call_id: str,
        arguments: dict[str, Any],
    ) -> None:
        """Record a successful write; shorten it in history only when that pays.

        The write just made always keeps its content until the next write or
        the end of the turn (:meth:`_flush_write_compactions`). Compacting it
        at once meant the model's very next call showed its own write holding
        only the marker, and a careful model (Claude Haiku on glasses staging)
        read that as "I saved a placeholder": it rewrote the file, hit the
        blind-rewrite guard, and told the user the finished report was broken.

        After that, a small write (:attr:`_KEEP_WRITE_CHARS`) stays whole for
        as long as the context has room, and a large one is shortened.
        """
        self._flush_write_compactions()
        self._compact_write_tool_call(call_id, arguments, compact=False)
        self._pending_write_compactions = [(call_id, dict(arguments))]
        self._shorten_kept_writes_if_tight()

    def _flush_write_compactions(self) -> None:
        """Settle every write still waiting in :meth:`_queue_write_compaction`:
        a large one is shortened, and so is a small one when the context is
        tight; otherwise a small one stays whole."""
        pending = getattr(self, "_pending_write_compactions", None) or []
        self._pending_write_compactions = []
        tight = self._context_is_tight()
        for call_id, arguments in pending:
            if not tight and len(str(arguments.get("content", ""))) <= self._KEEP_WRITE_CHARS:
                continue
            self._compact_write_tool_call(call_id, arguments, record=False)

    def _shorten_kept_writes_if_tight(self) -> int:
        """Once the context is tight, shorten every write call still whole in
        history, except the one just made. Returns how many were shortened."""
        if not self.session or not self._context_is_tight():
            return 0
        import json as _json

        waiting = {
            str(call_id).strip()
            for call_id, _ in getattr(self, "_pending_write_compactions", None) or []
        }
        shortened = 0
        freed = 0
        for msg in self.session.messages:
            if msg.get("role") != "assistant" or not msg.get("tool_calls"):
                continue
            for tc_stored in msg["tool_calls"]:
                func = tc_stored.get("function") or {}
                if str(func.get("name", "")).strip().lower() != "write":
                    continue
                if str(tc_stored.get("id", "")).strip() in waiting:
                    continue
                raw_args = func.get("arguments", "")
                try:
                    args_dict = _json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except (ValueError, TypeError):
                    continue
                if not isinstance(args_dict, dict):
                    continue
                content = str(args_dict.get("content", ""))
                ref = self._write_ref(str(args_dict.get("path", "")), content)
                if ref is None:
                    continue
                args_dict["content"] = ref
                func["arguments"] = _json.dumps(args_dict, ensure_ascii=True)
                msg.pop("token_count", None)
                msg.pop("_tc_counted", None)
                shortened += 1
                freed += len(content)
        if shortened:
            log.info(
                "Kept writes shortened: context is tight",
                writes=shortened,
                chars=freed,
                context_share=round(self._context_share(), 2),
            )
        return shortened

    def _write_ref(self, path: str, content: str) -> str | None:
        """The note that stands in for a saved file's text in history, or
        ``None`` when this write is not to be shortened (tiny, already a note,
        or the worker's own short notes)."""
        if not content or len(content) < self._WRITE_REF_MIN_CHARS:
            # Not worth compacting tiny writes — the overhead of the
            # reference string is comparable to the original content.
            return None
        if content.lstrip().startswith("[written to disk:"):
            return None
        # In-turn context governor: a short notes write stays readable — the
        # notes are what the worker keeps once its sources are folded.
        _is_notes = getattr(self, "_is_notes_path", None)
        if (
            callable(_is_notes) and _is_notes(path)
            and len(content) <= int(getattr(self, "_NOTE_INLINE_CHARS", 0) or 0)
            and getattr(self, "_governor_on", lambda: False)()
        ):
            return None
        lines = content.count("\n") + 1
        size_kb = len(content.encode("utf-8", errors="replace")) / 1024
        # Says outright that the text WAS saved: a model reading only
        # "[written to disk: …]" as its own write's content took it for the
        # file body and "fixed" a placeholder that never existed.
        return (
            f"[written to disk: {path}, {lines} lines, {size_kb:.1f}KB"
            f" — the full text was saved; this note only shortens the call in"
            f" your history. Use read tool to view it.]"
        )

    def _compact_write_tool_call(
        self,
        call_id: str,
        arguments: dict[str, Any],
        *,
        record: bool = True,
        compact: bool = True,
    ) -> None:
        """Replace full file content in stored tool_call with compact ref.

        After a successful file write, the content lives on disk.  Keeping
        the full body inside the assistant message's ``tool_calls`` wastes
        context budget — especially in multi-file generation tasks where
        tens of thousands of tokens of code accumulate in history.

        This walks backwards through session messages, finds the parent
        assistant message for *call_id*, and replaces the ``content``
        argument with a short pointer (path + line count + size).
        *record* / *compact* split the manifest entry from the compaction,
        so a deferred compaction records the write once, when it happens.
        """
        if not self.session:
            return
        path = str(arguments.get("path", ""))
        content = str(arguments.get("content", ""))
        lines = content.count("\n") + 1 if content else 0
        size_kb = len(content.encode("utf-8", errors="replace")) / 1024 if content else 0

        # Record in workspace manifest — lightweight tracking of all
        # files created/modified this session for context injection.
        if record:
            self._record_workspace_write(path, lines, size_kb)
        if not compact:
            return

        compact_ref = self._write_ref(path, content)
        if compact_ref is None:
            return

        import json as _json

        for msg in reversed(self.session.messages):
            if msg.get("role") != "assistant" or not msg.get("tool_calls"):
                continue
            for tc_stored in msg["tool_calls"]:
                if str(tc_stored.get("id", "")).strip() != str(call_id).strip():
                    continue
                # Found the matching tool_call — compact its arguments.
                func = tc_stored.get("function") or {}
                raw_args = func.get("arguments", "")
                try:
                    args_dict = (
                        _json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else dict(raw_args)
                    )
                    args_dict["content"] = compact_ref
                    func["arguments"] = _json.dumps(
                        args_dict, ensure_ascii=True
                    )
                except (ValueError, TypeError):
                    return  # malformed — leave as-is
                # Invalidate cached token count so _ensure_message_token_count
                # recomputes with the smaller payload.
                msg.pop("token_count", None)
                msg.pop("_tc_counted", None)
                log.info(
                    "Write tool_call compacted",
                    call_id=call_id,
                    path=path,
                    original_chars=len(content),
                )
                return

    def _compact_shell_tool_call(
        self,
        call_id: str,
        arguments: dict[str, Any],
    ) -> None:
        """Compact large shell commands in stored tool_call arguments.

        When the LLM uses shell heredocs (``cat > file << 'EOF'...EOF``)
        to write files instead of the write tool, the full file content
        accumulates in the assistant message's tool_call arguments,
        bypassing ``_compact_write_tool_call``.  This method detects
        large shell commands and replaces the command text with a
        compact summary, preserving only a leading snippet so the LLM
        can remember the intent.
        """
        if not self.session:
            return
        command = str(arguments.get("command", ""))
        if not command or len(command) < 500:
            return  # not worth compacting

        # Build a compact reference: first 120 chars + ellipsis + size.
        # Keep the opening line(s) so the LLM knows what was executed.
        snippet_lines = command.split("\n", 4)[:4]
        snippet = "\n".join(snippet_lines)
        if len(snippet) > 200:
            snippet = snippet[:200]
        lines_total = command.count("\n") + 1
        size_kb = len(command.encode("utf-8", errors="replace")) / 1024
        compact = (
            f"{snippet}\n\n"
            f"[... shell command truncated — {lines_total} lines, "
            f"{size_kb:.1f}KB total — files written to disk, "
            f"use read tool to view]"
        )

        import json as _json

        for msg in reversed(self.session.messages):
            if msg.get("role") != "assistant" or not msg.get("tool_calls"):
                continue
            for tc_stored in msg["tool_calls"]:
                if str(tc_stored.get("id", "")).strip() != str(call_id).strip():
                    continue
                func = tc_stored.get("function") or {}
                raw_args = func.get("arguments", "")
                try:
                    args_dict = (
                        _json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else dict(raw_args)
                    )
                    args_dict["command"] = compact
                    func["arguments"] = _json.dumps(
                        args_dict, ensure_ascii=True,
                    )
                except (ValueError, TypeError):
                    return
                msg.pop("token_count", None)
                msg.pop("_tc_counted", None)
                log.info(
                    "Shell tool_call compacted",
                    call_id=call_id,
                    original_chars=len(command),
                    compact_chars=len(compact),
                )
                return

    # ------------------------------------------------------------------
    # Workspace manifest — track files created/modified this session
    # ------------------------------------------------------------------

    def _record_workspace_write(
        self, path: str, lines: int, size_kb: float
    ) -> None:
        """Record a file write in the workspace manifest.

        The manifest is stored in session metadata so it persists across
        session resumes.  Duplicate paths are updated (last-write-wins).
        """
        if not self.session or not path:
            return
        manifest: list[dict[str, Any]] = self.session.metadata.setdefault(
            "workspace_manifest", []
        )
        # Update existing entry or append new one.
        for entry in manifest:
            if entry.get("path") == path:
                entry["lines"] = lines
                entry["size_kb"] = round(size_kb, 1)
                entry["writes"] = entry.get("writes", 1) + 1
                return
        manifest.append({
            "path": path,
            "lines": lines,
            "size_kb": round(size_kb, 1),
            "writes": 1,
        })

    def _build_workspace_manifest_note(self) -> str:
        """Build a compact context note listing files created this session.

        Injected into the LLM context so it always knows what files
        exist in the workspace without needing full contents in history.
        When large files exist, includes a hint to prefer edit over write.
        """
        if not self.session:
            return ""
        manifest: list[dict[str, Any]] = self.session.metadata.get(
            "workspace_manifest", []
        )
        if not manifest:
            return ""
        # Only inject once the project has meaningful size.
        if len(manifest) < 3:
            return ""
        header = "## Workspace files created/modified this session\n"
        lines_parts: list[str] = []
        total_lines = 0
        has_large_files = False
        has_rewrites = False
        for entry in manifest:
            p = entry.get("path", "?")
            ln = entry.get("lines", 0)
            sk = entry.get("size_kb", 0)
            writes = entry.get("writes", 1)
            total_lines += ln
            rewrite_tag = f"  ⚠️ rewritten {writes}x" if writes > 1 else ""
            lines_parts.append(f"- {p}  ({ln} lines, {sk}KB){rewrite_tag}")
            if ln > 50 or sk > 2.0:
                has_large_files = True
            if writes > 1:
                has_rewrites = True
        footer = f"\n_Total: {len(manifest)} files, ~{total_lines} lines_"

        # Contextual hints based on workspace state.
        hints: list[str] = []
        if has_large_files:
            hints.append(
                "**Tip:** For files already on disk, prefer the `edit` tool "
                "(replace_string, insert_after, delete_lines, etc.) for "
                "targeted changes. Only use `write` for new files or "
                "complete rewrites. This saves context tokens and avoids "
                "accidental regressions."
            )
        if has_rewrites:
            hints.append(
                "**Note:** Some files above were written multiple times. "
                "Use `read` to check existing content before deciding "
                "whether a full rewrite is needed, or use `edit` for "
                "surgical changes."
            )
        hint_block = "\n".join(hints)
        if hint_block:
            hint_block = "\n\n" + hint_block
        return header + "\n".join(lines_parts) + footer + hint_block
