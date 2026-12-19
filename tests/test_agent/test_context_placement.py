"""Where context notes sit in the request, and the shape of earlier turns.

Weak models misbehave once a session gets crowded. Three causes are pinned
here: context notes that trailed the user's question as assistant turns,
the turn start going stale on the turn where auto-compaction runs (the model
then lost every tool result of that turn), and earlier turns' tool steps
replayed as empty or announce-and-stop assistant messages.
"""

from __future__ import annotations

import pytest

from captain_claw import msg_origin
from captain_claw.agent import Agent
from captain_claw.config import get_config, set_config
from captain_claw.llm import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from captain_claw.platform_adapter import effective_turn_start_idx
from captain_claw.session import Session
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult


class _StubProvider(LLMProvider):
    provider = "openai"
    model = "stub-model"

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(content="ok")

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len([part for part in text.split() if part]) or 1


class _AnthropicStubProvider(_StubProvider):
    provider = "anthropic"


class _DummySessionManager:
    async def save_session(self, session: Session) -> None:
        return None


class _DummyTool(Tool):
    name = "dummy"
    description = "Dummy test tool"
    parameters = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }

    async def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, content="dummy tool output")


def _call(call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "dummy", "arguments": "{\"value\": \"v\"}"},
    }


def _agent(provider: LLMProvider | None = None) -> Agent:
    agent = Agent(provider=provider or _StubProvider())
    agent.session = Session(id="s1", name="default")
    # The clock note is pinned in the block; leave it out of these budget
    # sums (it has its own tests in test_context_engine_p0.py).
    agent._build_env_now_text = lambda: ""
    return agent


def _followup_session(agent: Agent) -> int:
    """An earlier turn with a tool result, then the new question."""
    agent.session.add_message("user", "extract titles")
    agent.session.add_message("tool", "Title: Alpha", tool_name="web_fetch")
    agent.session.add_message("assistant", "Found Alpha.")
    turn_start = len(agent.session.messages)
    agent.session.add_message("user", "details for Alpha")
    return turn_start


# ── Fix 1: notes ride on the turn's question ─────────────────────────


@pytest.mark.parametrize("provider_cls", [_StubProvider, _AnthropicStubProvider])
def test_background_notes_ride_on_the_question_and_request_ends_on_it(provider_cls):
    agent = _agent(provider_cls())
    agent._build_todo_context_note = lambda: "Pending todos: water the plants"
    turn_start = _followup_session(agent)

    messages = agent._build_messages(
        tool_messages_from_index=turn_start, query="details for Alpha",
    )

    last = messages[-1]
    assert last.role == "user"
    assert last.content.endswith("details for Alpha")
    assert last.content.startswith("[INTERNAL CONTEXT")
    assert "Continuity note from earlier tool outputs" in last.content
    assert "water the plants" in last.content
    assert last.content.index("[END INTERNAL CONTEXT]") < last.content.index("details for Alpha")
    assert "[System context]" not in last.content
    # One block, and nothing else carries the notes (the system prompt
    # names the marker in its own guidance, so it is left out).
    joined = "\n".join(m.content for m in messages[1:])
    assert joined.count("[INTERNAL CONTEXT") == 1
    assert sum("water the plants" in m.content for m in messages) == 1
    assert agent.last_context_window["context_notes_used"] == 2


def test_notes_ride_on_the_turn_opener_not_on_a_later_nudge():
    agent = _agent()
    agent._build_todo_context_note = lambda: "Pending todos: water the plants"
    agent.session.add_message("user", "earlier question")
    agent.session.add_message("assistant", "earlier answer")
    turn_start = len(agent.session.messages)
    agent.session.add_message("user", "do the thing")
    agent.session.add_message("assistant", "", tool_calls=[_call("c1")])
    agent.session.add_message("tool", "result one", tool_call_id="c1", tool_name="dummy")
    agent.session.add_message("user", "[system] STOP repeating that call")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")

    opener = next(m for m in messages if m.role == "user" and m.content.endswith("do the thing"))
    assert "water the plants" in opener.content
    nudge = next(m for m in messages if "STOP repeating" in m.content)
    assert "water the plants" not in nudge.content
    assert messages[-1] is nudge


_PIPELINE = {
    "tasks": [{"id": "task_1", "title": "Gather constraints", "status": "in_progress"}],
    "current_index": 0,
    "state": "active",
}


def test_live_task_state_rides_on_the_question_before_any_tool_call():
    agent = _agent()
    agent.session.add_message("user", "help me plan deployment")

    messages = agent._build_messages(query="deployment", planning_pipeline=_PIPELINE)

    last = messages[-1]
    assert last.role == "user"
    assert last.content.startswith("help me plan deployment")
    assert last.content.index("help me plan deployment") < last.content.index("Planning mode is ON")
    assert last.content.endswith("[END INTERNAL CONTEXT]")
    assert not any(m.role == "assistant" for m in messages)
    assert agent.last_context_window["planning_note_used"] == 1


def test_live_task_state_rides_on_the_last_tool_result():
    agent = _agent()
    turn_start = len(agent.session.messages)
    agent.session.add_message("user", "do the thing")
    agent.session.add_message("assistant", "", tool_calls=[_call("c1")])
    agent.session.add_message("tool", "result one", tool_call_id="c1", tool_name="dummy")

    messages = agent._build_messages(
        tool_messages_from_index=turn_start, query="do the thing", planning_pipeline=_PIPELINE,
    )

    # The request still ends on the tool result (no new user turn after the
    # chain), with the task state as its suffix.
    last = messages[-1]
    assert last.role == "tool"
    assert last.tool_call_id == "c1"
    assert last.content.startswith("result one")
    assert "Planning mode is ON" in last.content
    assert sum("Planning mode is ON" in m.content for m in messages) == 1
    # The session's tool message itself is untouched.
    assert agent.session.messages[-1]["content"] == "result one"


def test_background_notes_are_frozen_for_the_turn():
    agent = _agent()
    todo = ["Pending todos: first"]
    agent._build_todo_context_note = lambda: todo[0]
    agent.session.add_message("user", "earlier question")
    agent.session.add_message("assistant", "earlier answer")
    turn_start = len(agent.session.messages)
    agent.session.add_message("user", "do the thing")

    first = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")
    # Mid-turn: the tool loop runs and a note's source changes.
    todo[0] = "Pending todos: second"
    agent.session.add_message("assistant", "", tool_calls=[_call("c1")])
    agent.session.add_message("tool", "result one", tool_call_id="c1", tool_name="dummy")
    second = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")

    opener_1 = next(m for m in first if m.content.endswith("do the thing"))
    opener_2 = next(m for m in second if m.content.endswith("do the thing"))
    assert opener_1.content == opener_2.content
    assert "first" in opener_2.content
    # complete() appends advisories to the query mid-turn; the notes stay put.
    agent._turn_user_text = "do the thing"
    agent._turn_context_notes = None
    base = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")
    todo[0] = "Pending todos: third"
    advised = agent._build_messages(
        tool_messages_from_index=turn_start, query="do the thing\n--- SCALE ADVISORY ---",
    )
    opener_base = next(m for m in base if m.content.endswith("do the thing"))
    opener_advised = next(m for m in advised if m.content.endswith("do the thing"))
    assert opener_base.content == opener_advised.content
    # A new turn (complete()/stream() reset the cache) renders it afresh.
    agent._turn_context_notes = None
    third = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")
    assert "third" in next(m for m in third if m.content.endswith("do the thing")).content


def test_notes_outrank_the_tool_chain_and_drop_one_by_one():
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 140
    set_config(cfg)
    try:
        agent = _agent()
        agent._build_system_prompt = lambda: "sys"
        agent._build_todo_context_note = lambda: "Pending todos: water the plants"
        agent._build_insights_context_note = lambda: "Persistent insights: " + "big " * 200
        agent.session.add_message("user", "old question")
        agent.session.add_message("assistant", "old answer")
        turn_start = len(agent.session.messages)
        agent.session.add_message("user", "do the thing")
        for n in range(1, 6):
            agent.session.add_message("assistant", "", tool_calls=[_call(f"c{n}")])
            agent.session.add_message("tool", f"result {n} " + "data " * 20,
                                      tool_call_id=f"c{n}", tool_name="dummy")

        messages = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")

        opener = next(m for m in messages if m.content.endswith("do the thing"))
        assert "water the plants" in opener.content       # the small note survives
        assert "Persistent insights" not in opener.content  # the oversized one is left out
        assert agent.last_context_window["todo_note_used"] == 1
        assert agent.last_context_window["context_notes_used"] == 1
    finally:
        set_config(old_cfg)


def test_only_the_scale_note_is_forced_past_the_budget():
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 120
    set_config(cfg)
    try:
        agent = _agent()
        agent._build_system_prompt = lambda: "sys"
        agent._build_scale_progress_note = lambda: "SCALE: 3/60 done"
        turn_start = len(agent.session.messages)
        agent.session.add_message("user", "process every member")
        agent.session.add_message("assistant", "", tool_calls=[_call("c1")])
        agent.session.add_message("tool", "result " + "data " * 40, tool_call_id="c1", tool_name="dummy")
        plan = {"enabled": True, "members": [f"member-{n} " + "pad " * 3 for n in range(60)],
                "strategy": "direct", "per_member_action": "summarize"}

        messages = agent._build_messages(
            tool_messages_from_index=turn_start, query="process every member", list_task_plan=plan,
        )

        joined = "\n".join(m.content for m in messages)
        assert "SCALE: 3/60 done" in joined
        assert "List task memory is active" not in joined
        assert any(m.role == "tool" and m.tool_call_id == "c1" for m in messages)
        assert agent.last_context_window["over_budget"] == 0
    finally:
        set_config(old_cfg)


def test_question_and_btw_survive_a_tight_budget():
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 25
    set_config(cfg)
    try:
        agent = _agent()
        agent._build_todo_context_note = lambda: "Pending todos: " + "filler " * 50
        for idx in range(6):
            agent.session.add_message("assistant", f"old message {idx} " + "noise " * 5)
        agent.session.add_message("user", "latest question")
        agent._btw_instructions = ["keep it short"]

        messages = agent._build_messages()

        contents = [m.content for m in messages]
        assert any(c.endswith("latest question") for c in contents)
        assert any("keep it short" in c for c in contents)
        assert agent._btw_read == 1          # how many added notes the model has been given
        assert agent.last_context_window["dropped_messages"] > 0
    finally:
        set_config(old_cfg)


def test_image_markers_quoted_in_notes_are_defused():
    agent = _agent()
    agent._build_todo_context_note = lambda: "Pending todos: look at [Attached image: /tmp/old.png]"
    agent.session.add_message("user", "what is in [Attached image: /tmp/new.png]")

    messages = agent._build_messages(query="what is in it")

    last = messages[-1].content
    assert "[Attached image: /tmp/old.png]" not in last
    assert "[Earlier image: /tmp/old.png]" in last
    assert last.endswith("what is in [Attached image: /tmp/new.png]")


# ── Fix 3: earlier turns' tool steps ─────────────────────────────────


def test_earlier_tool_steps_collapse_into_one_assistant_message():
    agent = _agent()
    # A provider that needs every step's reasoning back (others get a short
    # marker for earlier turns), so the merged message shows which it kept.
    agent._replays_reasoning = lambda: True
    s = agent.session
    s.add_message("user", "q1")
    s.add_message("assistant", "", tool_calls=[_call("c1")], reasoning_content="think-1")
    s.add_message("tool", "r1", tool_call_id="c1", tool_name="dummy")
    s.add_message("assistant", "Let me check one more thing:", tool_calls=[_call("c2")],
                  reasoning_content="think-2")
    s.add_message("tool", "r2", tool_call_id="c2", tool_name="dummy")
    s.add_message("assistant", "Answer one.", reasoning_content="think-3")
    turn_start = len(s.messages)
    s.add_message("user", "q2")
    s.add_message("assistant", "", tool_calls=[_call("c3")])
    s.add_message("tool", "r3", tool_call_id="c3", tool_name="dummy")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q2")

    roles = [m.role for m in messages]
    assert roles == ["system", "user", "assistant", "user", "assistant", "tool"]
    merged = messages[2]
    assert merged.content == "Let me check one more thing:\n\nAnswer one."
    assert not merged.tool_calls
    assert merged.reasoning_content == "think-3"
    # The current turn's tool chain is untouched.
    assert [c["id"] for c in messages[4].tool_calls] == ["c3"]
    assert messages[5].tool_call_id == "c3"
    assert not any(m.role == "assistant" and not m.content.strip() and not m.tool_calls
                   for m in messages)
    assert agent.last_context_window["empty_assistant_skipped"] == 1
    assert agent.last_context_window["historical_assistant_merged"] == 1
    # The session itself is not rewritten.
    assert s.messages[3]["content"] == "Let me check one more thing:"
    assert s.messages[3]["tool_calls"]


def _two_worked_turns(agent: Agent) -> None:
    """Two earlier turns that called tools, and a chat turn that called none."""
    s = agent.session
    s.add_message("user", "open the garden list")
    s.add_message("assistant", "Opening it.", tool_calls=[_call("a1")])
    s.add_message("tool", "opened", tool_call_id="a1", tool_name="mac")
    s.add_message("assistant", "It's open, saving now.", tool_calls=[_call("a2"), _call("a3")])
    s.add_message("tool", "saved", tool_call_id="a2", tool_name="mac")
    s.add_message("tool", "ok", tool_call_id="a3", tool_name="write")
    s.add_message("assistant", "Done ✅")
    s.add_message("user", "nice, what is a trellis?")
    s.add_message("assistant", "A frame plants climb.")
    s.add_message("user", "check the seeds")
    s.add_message("assistant", "", tool_calls=[_call("b1")])
    s.add_message("tool", "12", tool_call_id="b1", tool_name="read")
    s.add_message("assistant", "Twelve packets.")


def test_the_message_after_a_worked_turn_says_which_calls_it_made():
    """Folded into text, "Opening it. / It's open, saving now. / Done ✅" shows
    no sign of the calls behind it, and a weak model answers the next request
    in that shape without making any."""
    agent = _agent()
    _two_worked_turns(agent)
    turn_start = len(agent.session.messages)
    agent.session.add_message("user", "now copy it")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="now copy it")

    replies = [m.content for m in messages if m.role == "assistant"]
    # Never in the model's own text: what stands there it learns to write.
    assert replies == ["Opening it.\n\nIt's open, saving now.\n\nDone ✅", "A frame plants climb.",
                       "Twelve packets."]
    asked = [m.content for m in messages if m.role == "user"]
    assert asked[0] == "open the garden list"
    assert asked[1] == (
        "[System record — your last reply came from 3 tool calls (mac ×2, write ×1), not shown in "
        "this history. Text alone does nothing.]\nnice, what is a trellis?")
    assert asked[2] == "check the seeds"          # the turn before it called nothing
    assert asked[3].endswith(f"{msg_origin.calls_record(['read'])}\nnow copy it")
    assert agent.last_context_window["historical_call_records"] == 2
    # Rendered only: the stored messages keep the person's words.
    assert agent.session.messages[7]["content"] == "nice, what is a trellis?"


def test_calls_made_before_a_check_mid_turn_still_count():
    """A check code sent back is not where the turn ended: the calls on both
    sides of it are behind the reply the person saw."""
    agent = _agent()
    s = agent.session
    s.add_message("user", "open the garden list")
    s.add_message("assistant", "", tool_calls=[_call("a1")])
    s.add_message("tool", "opened", tool_call_id="a1", tool_name="mac")
    s.add_message("assistant", "Saving it next.")
    s.add_message("user", "Call the tool now.", origin="corrective")
    s.add_message("assistant", "", tool_calls=[_call("a2")])
    s.add_message("tool", "saved", tool_call_id="a2", tool_name="write")
    s.add_message("assistant", "Saved ✅")
    turn_start = len(s.messages)
    s.add_message("user", "thanks")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="thanks")

    record = msg_origin.calls_record(["mac", "write"])
    assert [m.content for m in messages if record in m.content] == [messages[-1].content]
    assert sum(m.content.count("[System record") for m in messages) == 1
    assert messages[-1].content.endswith(f"{record}\nthanks")


def test_the_calls_record_is_the_same_on_every_later_turn():
    """Earlier messages never change under the provider's prompt cache."""
    agent = _agent()
    _two_worked_turns(agent)
    s = agent.session
    first = len(s.messages)
    s.add_message("user", "now copy it")
    before = agent._build_messages(tool_messages_from_index=first, query="now copy it")
    s.add_message("assistant", "", tool_calls=[_call("c1")])
    s.add_message("tool", "copied", tool_call_id="c1", tool_name="mac")
    mid_turn = agent._build_messages(tool_messages_from_index=first, query="now copy it")
    s.add_message("assistant", "Copied.")
    later_start = len(s.messages)
    s.add_message("user", "thanks")
    after = agent._build_messages(tool_messages_from_index=later_start, query="thanks")

    def prior(messages, upto):
        return [(m.role, m.content) for m in messages[1:upto]]

    opener = next(i for i, m in enumerate(before) if m.content.endswith("now copy it"))
    assert prior(before, opener) == prior(mid_turn, opener) == prior(after, opener)
    assert after[opener].content == f"{msg_origin.calls_record(['read'])}\nnow copy it"


def test_the_calls_record_is_counted_and_stays_out_of_the_current_turn():
    agent = _agent()
    s = agent.session
    s.add_message("user", "open it")
    s.add_message("assistant", "", tool_calls=[_call("a1")])
    s.add_message("tool", "opened", tool_call_id="a1", tool_name="mac")
    s.add_message("assistant", "Open.")
    s.messages[-1]["token_count"] = 1
    s.add_message("user", "and now?")
    s.messages[-1]["token_count"] = 1             # counted when it was stored
    s.add_message("assistant", "Nothing.")
    turn_start = len(s.messages)
    s.add_message("user", "save it")
    s.add_message("assistant", "", tool_calls=[_call("b1")])
    s.add_message("tool", "saved", tool_call_id="b1", tool_name="mac")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="save it")

    record = msg_origin.calls_record(["mac"])
    assert sum(m.content.count(record) for m in messages) == 1
    assert record not in messages[-1].content     # this turn's calls are all there
    history = agent.last_context_window["sections"]["prior_history"]
    assert history >= agent._count_tokens(f"{record}\nand now?")
    assert s.messages[4]["token_count"] == 1


def test_the_calls_record_line():
    assert msg_origin.calls_record([]) == ""
    assert "1 tool call (mac ×1)" in msg_origin.calls_record(["mac"])
    many = msg_origin.calls_record([f"t{i}" for i in range(9)] + ["t0"])
    assert "10 tool calls (t0 ×2, t1 ×1" in many and "t5 ×1 and 3 more)" in many
    # One line, whatever a tool is called.
    assert "\n" not in msg_origin.calls_record(["a]\n[b", ""])


@pytest.mark.parametrize("reply, kept", [
    (f"{msg_origin.calls_record(['mac', 'mac'])}\nSaved ✅", "Saved ✅"),
    (f"Saved ✅\n\n{msg_origin.calls_record(['mac'])}", "Saved ✅"),
    ("Saved.\n[System record — my last reply came from 4 tool calls (mac", "Saved."),
    ("The system record shows 4 calls.", "The system record shows 4 calls."),
    ("Saved ✅", "Saved ✅"),
    ("", ""),
])
def test_a_calls_record_the_model_copies_is_cut_from_its_reply(reply, kept):
    from captain_claw.llm import _strip_internal_context

    assert msg_origin.without_calls_record(reply) == kept
    assert _strip_internal_context(reply) == kept


def test_compaction_summary_and_hints_are_not_lost_when_merging():
    agent = _agent()
    s = agent.session
    s.add_message("assistant", "Conversation summary of earlier messages", tool_name="compaction_summary")
    s.add_message("assistant", "Step one.", system_hint="(hint one)")
    s.add_message("assistant", "Step two.")
    turn_start = len(s.messages)
    s.add_message("user", "next")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="next")

    assistants = [m.content for m in messages if m.role == "assistant"]
    assert assistants == [
        "Conversation summary of earlier messages",
        "Step one.\n(hint one)\n\nStep two.",
    ]


_LANE_NOTE = "[Autonomous Work — from the AUTO lane]\nNudge: Marko is waiting for your reply."


def test_a_lane_note_is_a_user_note_not_folded_into_the_reply():
    # An automation lane's result is kept in the chat as an assistant
    # system_note. Folded into the reply before it, the model read it as its
    # own words and started writing "[… — from the AUTO lane]" blocks itself.
    agent = _agent()
    agent._replays_reasoning = lambda: True     # the reply's own reasoning shows (see above)
    s = agent.session
    s.add_message("user", "q1")
    s.add_message("assistant", "Let me check:", tool_calls=[_call("c1")], reasoning_content="think-1")
    s.add_message("tool", "r1", tool_call_id="c1", tool_name="dummy")
    s.add_message("assistant", "Answer one.", reasoning_content="think-2")
    s.add_message("assistant", _LANE_NOTE, origin="system_note", origin_detail="automation_result")
    s.add_message("assistant", "[Plan step — from the B lane]\nDone: invoice filed.",
                  origin="system_note", origin_detail="automation_result")
    turn_start = len(s.messages)
    s.add_message("user", "q2")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q2")

    # The notes open the next user message: roles still alternate (two or
    # three user turns in a row break strict chat templates).
    roles = [m.role for m in messages]
    assert roles == ["system", "user", "assistant", "user"]
    # The model's own reply keeps its text and reasoning, and nothing else.
    reply = messages[2]
    assert reply.content == "Let me check:\n\nAnswer one."
    assert reply.reasoning_content == "think-2"
    turn = messages[3]
    notes = (
        "[Note from the AUTO lane — Autonomous Work: another run's result, not your reply]\n"
        "Nudge: Marko is waiting for your reply.\n\n"
        "[Note from the B lane — Plan step: another run's result, not your reply]\n"
        "Done: invoice filed.\n\n"
    )
    # The notes, then the turn's context block, then the question.
    assert turn.content.startswith(notes + "[INTERNAL CONTEXT")
    record, question = turn.content.rsplit("[END INTERNAL CONTEXT]\n\n", 1)[1].split("\n")
    assert record == msg_origin.calls_record(["dummy"]) and question == "q2"
    assert not turn.reasoning_content
    assert "— from the AUTO lane]" not in "\n".join(m.content for m in messages)
    # The stored note is not rewritten.
    assert s.messages[4]["content"] == _LANE_NOTE and s.messages[4]["role"] == "assistant"


def test_a_lane_note_in_earlier_history_opens_the_next_user_message():
    agent = _agent()
    s = agent.session
    s.add_message("user", "q1")
    s.add_message("assistant", "Answer one.")
    s.add_message("assistant", _LANE_NOTE, origin="system_note", origin_detail="automation_result")
    s.add_message("user", "q2")
    s.add_message("assistant", "Answer two.")
    turn_start = len(s.messages)
    s.add_message("user", "q3")

    first = agent._build_messages(tool_messages_from_index=turn_start, query="q3")

    assert [m.role for m in first] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert first[3].content == (
        "[Note from the AUTO lane — Autonomous Work: another run's result, not your reply]\n"
        "Nudge: Marko is waiting for your reply.\n\nq2"
    )
    assert first[-1].content.endswith("q3")
    # The next turn sends the earlier opener (and all before it) unchanged:
    # the cached prefix holds.
    s.add_message("assistant", "Answer three.")
    next_start = len(s.messages)
    s.add_message("user", "q4")
    again = agent._build_messages(tool_messages_from_index=next_start, query="q4")
    assert [(m.role, m.content) for m in again[1:5]] == [(m.role, m.content) for m in first[1:5]]


def test_a_lane_note_never_becomes_the_turn_message():
    agent = _agent()
    s = agent.session
    s.add_message("user", "q1")
    s.add_message("assistant", "Answer one.")
    s.add_message("assistant", _LANE_NOTE, origin="system_note", origin_detail="automation_result")

    messages = agent._build_messages(query="q1")

    # Without a turn start, the background block rides on the last real user
    # message — never on the note that followed it.
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1].content.endswith("q1")
    assert messages[3].content.startswith("[Note from the AUTO lane")


def test_lane_notes_before_the_turn_are_fitted_to_the_budget():
    # A night of cron digests right before the user's message: the turn's
    # message is always sent, so notes merged into it would be forced past
    # the budget and push out the memory notes.
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 2000
    set_config(cfg)
    try:
        agent = _agent()
        agent._build_system_prompt = lambda: "sys"
        agent._build_todo_context_note = lambda: "Pending todos: water the plants"
        s = agent.session
        s.add_message("user", "q1")
        s.add_message("assistant", "Answer one.")
        for n in range(12):
            s.add_message("assistant", f"[Digest {n} — from the AUTO lane]\nnote-{n} " + "word " * 300,
                          origin="system_note", origin_detail="automation_result")
        turn_start = len(s.messages)
        s.add_message("user", "q2")

        messages = agent._build_messages(tool_messages_from_index=turn_start, query="q2")

        window = agent.last_context_window
        assert window["over_budget"] == 0
        assert window["todo_note_used"] == 1
        assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
        opener = messages[-1]
        assert opener.content.endswith("q2") and "water the plants" in opener.content
        # The newest note is sent; the older ones are counted, not sent.
        assert "note-11 " in opener.content and "note-10 " not in opener.content
        assert opener.content.startswith("[11 older lane notes left out")
        # The same choice on the next call of the turn: the cached prefix holds.
        again = agent._build_messages(tool_messages_from_index=turn_start, query="q2")
        assert again[-1].content == opener.content
    finally:
        set_config(old_cfg)


def test_compaction_summary_stays_an_assistant_message():
    agent = _agent()
    s = agent.session
    s.messages.append({"role": "assistant", "content": "Conversation summary: q0 answered.",
                       "tool_name": "compaction_summary", "origin": "system_note"})
    turn_start = len(s.messages)
    s.add_message("user", "next")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="next")

    assert [m.role for m in messages] == ["system", "assistant", "user"]
    assert messages[1].content == "Conversation summary: q0 answered."


def test_an_earlier_false_mail_claim_is_not_replayed():
    from captain_claw import fabrication_guard

    corrective = fabrication_guard.mail_corrective()
    agent = _agent()
    s = agent.session
    s.add_message("user", "send the reply to Ana")
    s.add_message("assistant", "**Sent** to Ana — ID `1a2b3c4d`.", origin="rejected",
                  origin_detail="false_mail_send")
    s.add_message("user", corrective, origin="corrective", origin_detail="false_mail_send")
    s.add_message("assistant", "", tool_calls=[_call("c1")])
    s.add_message("tool", "Email sent.\n  Message ID: m-1", tool_call_id="c1", tool_name="dummy")
    s.add_message("assistant", "Email sent to Ana — Message ID m-1.")
    turn_start = len(s.messages)
    s.add_message("user", "thanks")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="thanks")

    joined = "\n".join(m.content for m in messages)
    assert "1a2b3c4d" not in joined
    assert "Your reply says an email was sent" not in joined
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2].content == "Email sent to Ana — Message ID m-1."


def test_current_turn_assistant_messages_are_not_merged():
    agent = _agent()
    s = agent.session
    turn_start = len(s.messages)
    s.add_message("user", "go")
    s.add_message("assistant", "Working on it.")
    s.add_message("assistant", "Still working.")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="go")

    assert [m.content for m in messages if m.role == "assistant"] == ["Working on it.", "Still working."]


# ── Fix 2: turn start after compaction ───────────────────────────────


class _ToolThenAnswerProvider(_StubProvider):
    def __init__(self):
        self.tool_called = False
        self.followup_messages: list[Message] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        if tools and not self.tool_called:
            self.tool_called = True
            return LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="dummy", arguments={"value": "v"})],
            )
        if tools:
            self.followup_messages = list(messages)
            return LLMResponse(content="final")
        return LLMResponse(content="")


@pytest.mark.asyncio
async def test_compaction_turn_keeps_its_own_tool_results():
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 200
    cfg.context.compaction_threshold = 0.8
    cfg.context.compaction_ratio = 0.4
    set_config(cfg)
    try:
        provider = _ToolThenAnswerProvider()
        agent = _agent(provider)
        agent._initialized = True
        agent.session_manager = _DummySessionManager()
        registry = ToolRegistry()
        registry.register(_DummyTool())
        agent.tools = registry
        agent._build_system_prompt = lambda: "You are a test agent."

        async def _summary(_messages):
            return "earlier stuff"

        agent._summarize_for_compaction = _summary
        # 240 counted tokens of history: over the 160-token threshold, so
        # the turn opens with an auto-compaction.
        for idx in range(8):
            role = "user" if idx % 2 == 0 else "assistant"
            agent.session.add_message(role, f"message {idx} " + "word " * 28)

        result = await agent.complete("run tool")

        assert result == "final"
        assert agent.session.metadata.get("compaction", {}).get("auto_count") == 1
        sent = provider.followup_messages
        tool_msgs = [m for m in sent if m.role == "tool"]
        assert [m.tool_call_id for m in tool_msgs] == ["c1"]
        prev = sent[sent.index(tool_msgs[0]) - 1]
        assert prev.role == "assistant"
        assert [c["id"] for c in prev.tool_calls] == ["c1"]
        start = agent.last_turn_start_idx
        assert agent.session.messages[start]["role"] == "user"
        assert agent.session.messages[start]["content"] == "run tool"
    finally:
        set_config(old_cfg)


def test_turn_start_after_compaction_finds_the_turn_message():
    agent = _agent()
    s = agent.session
    for idx in range(6):
        s.add_message("user" if idx % 2 == 0 else "assistant", f"m{idx}")
    captured = len(s.messages)
    s.add_message("user", "this turn")
    turn_msg = s.messages[-1]

    # No compaction: the captured start stands.
    assert agent._turn_start_after_compaction(turn_msg, captured) == captured

    summary = {"role": "assistant", "content": "summary", "tool_name": "compaction_summary"}
    s.messages = [summary, *s.messages[-3:]]
    assert agent._turn_start_after_compaction(turn_msg, captured) == 3

    # The turn's own message folded into the summary: the turn starts after
    # it, past leading tool results whose calls were folded with it.
    s.messages = [summary, {"role": "assistant", "content": "a"}]
    assert agent._turn_start_after_compaction(turn_msg, captured) == 1
    s.messages = [
        summary,
        {"role": "tool", "content": "r1", "tool_call_id": "c1"},
        {"role": "tool", "content": "r2", "tool_call_id": "c2"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c3")]},
        {"role": "tool", "content": "r3", "tool_call_id": "c3"},
    ]
    assert agent._turn_start_after_compaction(turn_msg, captured) == 3
    # captured_idx indexes the list before compaction: a fresh session's 0
    # must not pull the start back onto the orphans.
    assert agent._turn_start_after_compaction(turn_msg, 0) == 3


def test_effective_turn_start_idx_only_moves_back():
    class _A:
        last_turn_start_idx = None

    agent = _A()
    assert effective_turn_start_idx(agent, 12) == 12
    agent.last_turn_start_idx = 4
    assert effective_turn_start_idx(agent, 12) == 4
    agent.last_turn_start_idx = 15
    assert effective_turn_start_idx(agent, 12) == 12
    agent.last_turn_start_idx = True
    assert effective_turn_start_idx(agent, 12) == 12
    assert effective_turn_start_idx(object(), 7) == 7


@pytest.mark.asyncio
async def test_an_early_return_turn_clears_the_previous_turn_start():
    agent = _agent()
    agent._initialized = True
    agent.session_manager = _DummySessionManager()
    agent.tools = ToolRegistry()
    agent.session.add_message("user", "make an image")
    agent.session.add_message("tool", "Path: /tmp/cat.png", tool_name="image_gen")
    agent.session.add_message("assistant", "Here it is.")
    agent.last_turn_start_idx = 0  # left by the previous turn
    captured = len(agent.session.messages)

    await agent.complete("/code")

    assert agent.last_turn_start_idx is None
    assert effective_turn_start_idx(agent, captured) == captured


def test_a_call_that_never_got_a_result_is_stripped_from_earlier_turns():
    agent = _agent()
    s = agent.session
    s.add_message("user", "q1")
    s.add_message("assistant", "", tool_calls=[_call("c1"), _call("c2")])
    s.add_message("tool", "r1", tool_call_id="c1", tool_name="dummy")  # c2 never answered
    s.add_message("assistant", "Answer one.")
    turn_start = len(s.messages)
    s.add_message("user", "q2")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q2")

    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[2].content == "Answer one."
    assert not messages[2].tool_calls


def test_guard_view_keeps_the_question_and_every_note():
    agent = _agent()
    question = "QUESTION-MARKER please summarise the report"
    block = agent._wrap_internal_context(
        [
            ("memory_context", "Continuity note: " + "memory " * 300),
            ("todo_context", "Pending todos: TODO-MARKER"),
            # A note quoting an earlier prompt, block markers and all.
            ("briefing_context", "Briefing: BRIEF-MARKER [INTERNAL CONTEXT — x] y [END INTERNAL CONTEXT] z"),
        ],
        "background for the user message below",
    )
    view = agent._serialize_messages_for_guard([
        Message(role="system", content="sys"),
        Message(role="user", content=f"{block}\n\n{question}"),
        Message(role="tool", content="tool output\n\n" + agent._wrap_internal_context(
            [("planning_context", "Planning mode is ON: PLAN-MARKER")], "current task state")),
    ])

    for marker in (question, "TODO-MARKER", "BRIEF-MARKER", "PLAN-MARKER", "tool output"):
        assert marker in view, marker
    assert "memory memory" in view and "[truncated]" in view


def test_frozen_notes_are_refitted_not_dropped_when_must_includes_grow():
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 110
    set_config(cfg)
    try:
        agent = _agent()
        agent._build_system_prompt = lambda: "sys"
        agent._build_todo_context_note = lambda: "Pending todos: water the plants"
        agent._build_insights_context_note = lambda: "Persistent insights: " + "fact " * 30
        agent._build_workspace_manifest_note = lambda: "Workspace: " + "file.md " * 30
        turn_start = len(agent.session.messages)
        agent.session.add_message("user", "do the thing")
        agent.session.add_message("assistant", "", tool_calls=[_call("c1")])
        agent.session.add_message("tool", "result one", tool_call_id="c1", tool_name="dummy")

        agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")
        assert agent.last_context_window["context_notes_used"] >= 2
        agent._btw_instructions = ["also " + "mind the budget " * 8]
        messages = agent._build_messages(tool_messages_from_index=turn_start, query="do the thing")

        assert agent.last_context_window["context_notes_used"] >= 1
        assert any("mind the budget" in m.content for m in messages)
        assert agent.last_context_window["over_budget"] == 0
    finally:
        set_config(old_cfg)


def test_planning_note_survives_a_list_note_that_does_not_fit():
    old_cfg = get_config().model_copy(deep=True)
    cfg = old_cfg.model_copy(deep=True)
    cfg.context.max_tokens = 200
    set_config(cfg)
    try:
        agent = _agent()
        agent._build_system_prompt = lambda: "sys"
        agent.session.add_message("user", "plan and process every member")
        plan = {"enabled": True, "members": [f"member-{n} " + "pad " * 3 for n in range(60)],
                "strategy": "direct", "per_member_action": "summarize"}

        messages = agent._build_messages(
            query="plan", planning_pipeline=_PIPELINE, list_task_plan=plan,
        )

        joined = "\n".join(m.content for m in messages)
        assert "Planning mode is ON" in joined
        assert "List task memory is active" not in joined
    finally:
        set_config(old_cfg)


def test_block_with_no_user_message_opens_the_turn_instead_of_trailing_it():
    agent = _agent()
    agent._build_todo_context_note = lambda: "Pending todos: water the plants"
    s = agent.session
    s.messages.append({"role": "assistant", "content": "Conversation summary", "tool_name": "compaction_summary"})
    turn_start = len(s.messages)
    s.add_message("assistant", "", tool_calls=[_call("c3")])
    s.add_message("tool", "r3", tool_call_id="c3", tool_name="dummy")

    messages = agent._build_messages(tool_messages_from_index=turn_start, query="go on")

    roles = [m.role for m in messages]
    assert roles == ["system", "assistant", "user", "assistant", "tool"]
    assert "water the plants" in messages[2].content
    assert messages[-1].tool_call_id == "c3"


class _QuarterCountProvider(_StubProvider):
    def count_tokens(self, text: str) -> int:
        return len(text) // 4


def test_fitted_notes_are_always_sent_with_a_coarse_token_counter():
    notes = ["Pending todos: " + "x" * 37, "Insights: " + "y" * 51, "Workspace: " + "z" * 63,
             "Contacts: " + "w" * 29, "Briefing: " + "v" * 45]
    for max_tokens in range(60, 260, 3):
        old_cfg = get_config().model_copy(deep=True)
        cfg = old_cfg.model_copy(deep=True)
        cfg.context.max_tokens = max_tokens
        set_config(cfg)
        try:
            agent = _agent(_QuarterCountProvider())
            agent._build_system_prompt = lambda: "sys"
            agent._collect_background_context_notes = (
                lambda *a, **k: [(f"n{i}", text) for i, text in enumerate(notes)]
            )
            agent.session.add_message("user", "go")
            agent._build_messages(query="go")
            frozen = agent._turn_context_notes[1]
            assert agent.last_context_window["context_notes_used"] == len(frozen), max_tokens
        finally:
            set_config(old_cfg)
