"""Topics tool — recall the conversation's auto-clustered topic memory.

The agent uses this to pull a whole thread's context at once ("the Munich trip",
"the Vesna VC deal") instead of re-deriving it from a long transcript. Topics are
built automatically by the periodic classifier in conversation_topics.py.
"""

import asyncio
from typing import Any

from captain_claw.conversation_topics import get_topics_manager, topic_embedder
from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult

log = get_logger(__name__)


class TopicsTool(Tool):
    """Browse and recall auto-clustered conversation topics.

    On a shared agent each topic is its owner's (learning_scope): a member
    reads the owner's topics (summaries, no excerpts) and their own (with
    their own excerpts), never another member's; the owner's results leave
    members' topics out unless asked (``include_members``), and any topic
    that may hold members' messages makes the turn private (member_privacy)."""

    name = "topics"
    description = (
        "Recall the conversation's automatically-maintained TOPICS — durable "
        "clusters of past comms (the Munich trip, the Vesna VC deal, the weekly "
        "brief…), each with a summary and recent message excerpts. Use it to pull "
        "the full context of a thread the user returns to, instead of scrolling "
        "history. Actions: 'recall' (the best topic for a question, in full, in "
        "one call), 'search' (ranked topics for keywords), 'list' (recent topics), "
        "'get' (one topic's summary + excerpts by id or label), 'pin' / 'unpin' "
        "(keep a topic in your context for the next few turns — tool results "
        "are not carried into later turns, a pin is)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["recall", "search", "list", "get", "pin", "unpin"],
                "description": (
                    "recall = best topic for 'query', in full; search = ranked topics; "
                    "list = recent topics; get = one topic in full; pin / unpin = keep "
                    "'topic' in context for 'turns' turns (unpin without a topic drops all)."
                ),
            },
            "query": {"type": "string", "description": "What to look for (recall/search)."},
            "topic": {"type": "string", "description": "Topic id or label (get/pin/unpin)."},
            "limit": {"type": "integer", "description": "Max results for list/search, or excerpts for get/recall."},
            "turns": {"type": "integer", "description": "How many turns a pin lasts (default 5, max 20)."},
            "include_members": {
                "type": "boolean",
                "description": (
                    "Owner only, for list/search/get/recall: also include the topics of this "
                    "agent's members' conversations (labelled). Off by default."
                ),
            },
        },
        "required": ["action"],
    }

    async def execute(
        self,
        action: str,
        query: str | None = None,
        topic: str | None = None,
        limit: int | None = None,
        turns: int | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        try:
            from captain_claw import learning_scope

            # Who reads (learning_scope): a member reads the owner's topics and
            # their own — summaries and keywords, their OWN excerpts only, no
            # counts; the owner reads everything but members' topics unless
            # asked for them.
            agent = kwargs.get("_agent")
            scope = learning_scope.scope_for(agent)
            member = learning_scope.is_member_scope(scope)
            if not member and learning_scope.truthy(kwargs.get("include_members")):
                scope = learning_scope.ALL
            mgr = get_topics_manager()
            n = int(limit) if limit else 15
            if action == "list":
                rows = mgr.list_topics(limit=n, scope=scope)
                return ToolResult(success=True, content=_shown(_fmt_overview(
                    rows, "Recent topics", show_counts=not member, scope=scope), rows, member, agent))
            if action == "search":
                # Ranked (FTS + embedding when available); off the event loop,
                # since a first search may embed every topic once.
                rows = await asyncio.to_thread(
                    mgr.search_topics, query or "", n, embedder=topic_embedder(agent), scope=scope,
                )
                return ToolResult(success=True, content=_shown(_fmt_overview(
                    rows, f"Topics matching {query!r}", show_counts=not member, scope=scope),
                    rows, member, agent))
            if action == "get":
                if not topic:
                    return ToolResult(success=False, error="'topic' (id or label) is required for get.")
                return await _get_topic(mgr, topic, scope, agent, int(limit) if limit else _GET_EXCERPTS)
            if action == "recall":
                if not str(query or "").strip():
                    return ToolResult(success=False, error="'query' is required for recall.")
                rows = await asyncio.to_thread(
                    mgr.rank_topics, str(query), 5, embedder=topic_embedder(agent), scope=scope,
                )
                if not rows:
                    return ToolResult(success=True, content=f"No topic matches {query!r}.")
                result = await _get_topic(mgr, rows[0]["id"], scope, agent,
                                          int(limit) if limit else _GET_EXCERPTS)
                others = [f"[{r['id']}] {r.get('label', '')}" for r in rows[1:3]]
                if result.success and others:
                    result.content = _shown(result.content + "\n\nAlso close: " + "; ".join(others),
                                            rows[1:3], member, agent)
                return result
            if action in ("pin", "unpin"):
                return _pin_action(mgr, action, topic, turns, scope, agent)
            return ToolResult(success=False, error=f"Unknown action: {action}")
        except Exception as e:
            log.error("Topics tool error", action=action, error=str(e))
            return ToolResult(success=False, error=str(e))


_GET_EXCERPTS = 12


async def _get_topic(mgr: Any, topic: str, scope: Any, agent: Any, max_excerpts: int) -> ToolResult:
    """One topic in full, as the caller (*scope*, learning_scope) may see it;
    a topic they may not read is not found."""
    from captain_claw import learning_scope

    if not learning_scope.is_member_scope(scope):
        t = mgr.get_topic(topic, max_excerpts=max_excerpts, scope=scope)
        if not t:
            return ToolResult(success=False, error=f"No topic found for {topic!r}.")
        if any(str(m.get("speaker") or "").strip() for m in t.get("messages", [])):
            result = await _owner_topic_with_members(t, agent, scope)
        else:
            result = ToolResult(success=True, content=_fmt_topic(t, scope=scope))
        result.content = _shown(result.content, [t], False, agent)
        return result
    if not learning_scope.is_member_creator(scope):
        # Unverified member: the owner's topics only, never an excerpt.
        t = mgr.get_topic(topic, max_excerpts=1, scope=learning_scope.OWNER_ONLY)
        if not t:
            return ToolResult(success=False, error=f"No topic found for {topic!r}.")
        return ToolResult(success=True, content=_fmt_topic(
            t, include_messages=False, show_count=False))
    t = mgr.get_topic(topic, max_excerpts=max_excerpts, speaker=scope, scope=scope)
    if not t:
        return ToolResult(success=False, error=f"No topic found for {topic!r}.")
    return ToolResult(success=True, content=_fmt_topic(t, own_messages=True))


def _pin_action(mgr: Any, action: str, topic: str | None, turns: int | None,
                scope: Any, agent: Any) -> ToolResult:
    """Pin a topic into this session's context block, or drop pins. The
    owner pins only the owner's own topics (what the owner's context block
    carries); a member the owner's and their own."""
    from captain_claw import learning_scope, topic_recall
    from captain_claw.config import get_config

    session = getattr(agent, "session", None)
    if session is None:
        return ToolResult(success=False, error="No active session to pin into.")
    if action == "unpin":
        target = None
        if topic:
            found = mgr.get_topic(topic, max_excerpts=1, scope=scope)
            target = found["id"] if found else str(topic)
        removed = topic_recall.unpin(session, target)
        return ToolResult(success=True, content=(
            f"Unpinned: {', '.join(removed)}." if removed else "Nothing was pinned."))
    if not topic:
        return ToolResult(success=False, error="'topic' (id or label) is required for pin.")
    found = mgr.get_topic(topic, max_excerpts=1, scope=scope)
    if found and not learning_scope.is_member_scope(scope) and found.get("owner") != learning_scope.OWNER:
        return ToolResult(success=False, error=(
            f"Topic {found['id']!r} holds members' conversations and can't be pinned."))
    if not found:
        return ToolResult(success=False, error=f"No topic found for {topic!r}.")
    if found.get("hidden"):
        return ToolResult(success=False, error=f"Topic {found['id']!r} is hidden from recall.")
    granted = topic_recall.pin(
        session, found["id"], int(turns) if turns else int(get_config().conversation_topics.pin_turns),
    )
    return ToolResult(success=True, content=(
        f"Pinned [{found['id']}] {found.get('label', '')} for the next {granted} turn(s): its "
        "summary and latest messages ride your context until then (unpin to drop it)."))


async def _owner_topic_with_members(t: dict[str, Any], agent: Any, scope: Any = "") -> ToolResult:
    """PR D (J19): the owner's ``get`` of a topic holding members' excerpts.

    A current member's excerpts from since their current ``shared_at`` are
    shown and make this a turn that read members' private text (header +
    level); ex-members' — and every member's when Flight Deck can't say who
    the members are — are dropped. The owner's own excerpts always show.
    A member excerpt shows only when its message is one ``read_conversation``
    would show (``shared_usage.shown_message_ids``): never a reply grounded in
    their Google or private deep memory, never the agent's own follow-up
    prompts, never narration, never one whose message can't be found."""
    from captain_claw import member_privacy, shared_usage

    scope, ok = await shared_usage.member_scope(agent)
    candidates: list[tuple[dict[str, Any], Any]] = []
    for m in t.get("messages", []):
        spk = str(m.get("speaker") or "").strip()
        if not spk:
            candidates.append((m, None))
            continue
        member = scope.get(spk) if ok else None
        since = shared_usage.since_of(member) if member is not None else None
        ts = shared_usage._parse_ts(m.get("ts"))
        if since is None or ts is None or ts < since:
            continue
        if m.get("role") not in ("user", "agent") or not str(m.get("msg_id") or ""):
            continue
        candidates.append((m, member))
    shown_ids: set[str] = set()
    members = {mb.user_id: mb for _m, mb in candidates if mb is not None}
    if members:
        shown_ids = await shared_usage.shown_message_ids(list(members.values()))
    kept: list[dict[str, Any]] = []
    members_shown = 0
    for m, member in candidates:
        if member is not None:
            if str(m.get("msg_id") or "") not in shown_ids:
                continue
            members_shown += 1
        kept.append(m)
    text = _fmt_topic({**t, "messages": kept}, scope=scope)
    if members_shown:
        member_privacy.mark_private_read(agent, member_privacy.LEVEL_CONTENT)
        text = member_privacy.PRIVATE_HEADER + "\n" + text
    return ToolResult(success=True, content=text)


def _shown(text: str, rows: list[dict[str, Any]], member: bool, agent: Any) -> str:
    """The owner's result holding a topic that may carry members' messages
    (a member's, or an unattributed legacy one): a turn that read members'
    private data (header + level, member_privacy) — never shared onwards."""
    from captain_claw import learning_scope, member_privacy

    if member or all(r.get("owner") == learning_scope.OWNER for r in rows):
        return text
    if text.startswith(member_privacy.PRIVATE_HEADER):
        return text
    member_privacy.mark_private_read(agent, member_privacy.LEVEL_CONTENT)
    return member_privacy.PRIVATE_HEADER + "\n" + text


def _owner_label(r: dict[str, Any], scope: Any, names: dict[str, str] | None = None) -> str:
    """" [member: Ana]" on a member's topic in the owner's view with members
    (*scope* None)."""
    from captain_claw import learning_scope

    if scope is not None:
        return ""
    return learning_scope.label(r.get("owner"), names)


def _fmt_overview(rows: list[dict[str, Any]], header: str, *, show_counts: bool = True,
                  scope: Any = "") -> str:
    from captain_claw import learning_scope

    if not rows:
        return f"{header}: (none yet)"
    names = (learning_scope.member_names(
        {r.get("owner") for r in rows if learning_scope.is_member_creator(r.get("owner"))})
        if scope is None else {})
    lines = [f"{header} ({len(rows)}):"]
    for r in rows:
        kw = (r.get("keywords") or "").replace(",", ", ")
        lines.append(
            f"- [{r['id']}] {r['label']}{_owner_label(r, scope, names)} — {r.get('summary', '')[:160]}"
            + (f"  · {r.get('msg_count', 0)} msgs" if show_counts and r.get("msg_count") else "")
            + (f"  · tags: {kw}" if kw else "")
        )
    lines.append("\nUse action='get' with the [id] in brackets to see a topic's messages.")
    return "\n".join(lines)


def _fmt_topic(t: dict[str, Any], include_messages: bool = True, *,
               show_count: bool = True, own_messages: bool = False, scope: Any = "") -> str:
    from captain_claw import learning_scope

    names = (learning_scope.member_names({t.get("owner")})
             if scope is None and learning_scope.is_member_creator(t.get("owner")) else {})
    lines = [
        f"Topic: {t['label']}  [{t['id']}]{_owner_label(t, scope, names)}",
        f"Summary: {t.get('summary', '') or '(none)'}",
    ]
    if t.get("keywords"):
        lines.append(f"Tags: {t['keywords'].replace(',', ', ')}")
    if not include_messages:
        if show_count:
            lines.append(f"Messages: {t.get('msg_count', 0)} total (excerpts are private).")
        else:
            lines.append("Messages: excerpts are private.")
        return "\n".join(lines)
    if own_messages:
        # A shared-agent member: only their own excerpts, with their own count.
        lines.append(f"Your messages in this topic ({len(t.get('messages', []))}):")
    else:
        lines.append(f"Messages ({t.get('msg_count', 0)} total, showing recent):")
    for m in t.get("messages", []):
        ts = str(m.get("ts", ""))[:16].replace("T", " ")
        lines.append(f"  [{ts}] ({m.get('role', '')}) {m.get('excerpt', '')[:280]}")
    return "\n".join(lines)
