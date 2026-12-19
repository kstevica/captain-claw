"""A tool call written into a reply as text, in the tags of the model's own chat template.

A local model, after a long stretch of thinking, answered with its template's
call markup as plain content: no structured tool call arrived, the words left
were "making the call", and the turn ended there, silently, in the middle of a
task. The call is read and run; markup no call can be read from goes back to
the model instead of ending the turn."""

from __future__ import annotations

import pytest

from captain_claw import call_markup as cm
from captain_claw.agent import Agent
from captain_claw.agent_orchestration_mixin import (
    _CALL_AS_TEXT_RETRY,
    MAX_CALL_AS_TEXT_RETRIES,
    _unrun_call_markup,
)
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.session import Session
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

_TAGS = ("(Making the call now.)<tool_call> <function=note> <parameter=action> look </parameter> "
         "<parameter=title> Weekly plan </parameter> </function> </tool_call>")
_JSON = 'Now.\n<tool_call>\n{"name": "read", "arguments": {"path": "notes.md", "limit": 40}}\n</tool_call>'


def _calls(text, props=None):
    return [(c.name, c.typed(props)) for c in cm.markup_calls(text)]


# ── the reader ────────────────────────────────────────────────────────


def test_a_call_in_function_tags_is_read_and_taken_out_of_the_words():
    assert _calls(_TAGS) == [("note", {"action": "look", "title": "Weekly plan"})]
    assert cm.has_call_markup(_TAGS)
    assert cm.strip_call_markup(_TAGS) == "(Making the call now.)"


def test_a_call_as_json_in_the_wrapper_is_read_too():
    assert _calls(_JSON) == [("read", {"path": "notes.md", "limit": 40})]
    assert cm.strip_call_markup(_JSON) == "Now."
    # The closer left out: whole JSON is a whole call. Arguments as a JSON string, and the nested shape.
    assert _calls('<tool_call>{"name": "read", "arguments": "{\\"path\\": \\"a\\"}"}') == [("read", {"path": "a"})]
    assert _calls('<tool_call>{"function": {"name": "read", "arguments": {"path": "a"}}}</tool_call>') == [("read", {"path": "a"})]


def test_bare_values_are_typed_by_the_tools_own_schema():
    text = "<function=type><parameter=text>42</parameter><parameter=n>3</parameter><parameter=at>[500, 400]</parameter></function>"
    # Text stays text where the tool says it is text; the rest is read as JSON when it is JSON.
    assert _calls(text, {"text": {"type": "string"}, "n": {"type": "number"}}) == [("type", {"text": "42", "n": 3, "at": [500, 400]})]
    assert _calls(text) == [("type", {"text": 42, "n": 3, "at": [500, 400]})]
    # A block keeps its own lines; only the template's line breaks around it go.
    block = "<function=write>\n<parameter=content>\n  first\n\nsecond\n</parameter>\n</function>"
    assert _calls(block, {"content": {"type": "string"}}) == [("write", {"content": "  first\n\nsecond"})]


def test_closers_left_out_and_several_calls():
    # </function> left out: the wrapper's closer ends the call.
    open_fn = "Go.\n<function=glob>\n<parameter=pattern>\n**/draft*\n</parameter>\n<parameter=limit>5</parameter>\n</tool_call>"
    assert _calls(open_fn) == [("glob", {"pattern": "**/draft*", "limit": 5})]
    assert cm.strip_call_markup(open_fn) == "Go."
    two = "<tool_call><function=a><parameter=x>1</parameter></function>\n<function=b></function></tool_call> done"
    assert _calls(two) == [("a", {"x": 1}), ("b", {})]
    assert cm.strip_call_markup(two) == "done"


@pytest.mark.parametrize("cut", [
    "Checking.\n<tool_call>\n<function=read>\n<parameter=pa",
    "Checking.\n<tool_call>\n<function=read>\n<parameter=path>notes",
    "Checking.\n<function=read>",
    'Checking.\n<tool_call>\n{"name": "read", "argum',
])
def test_a_call_cut_off_never_runs_and_is_still_taken_out(cut):
    assert cm.markup_calls(cut) == []
    assert cm.has_call_markup(cut)
    assert cm.strip_call_markup(cut) == "Checking."


def test_markup_no_call_can_be_read_from_is_still_markup():
    bad = '<tool_call>{"name": "read", "arguments": {"path": }}</tool_call> after'
    assert cm.markup_calls(bad) == [] and cm.has_call_markup(bad) and cm.strip_call_markup(bad) == "after"
    # Words inside a call: it ended at the tag before them, and doesn't run.
    mused = "<tool_call><function=read> I should read the file first. <parameter=path>a</parameter></function></tool_call>"
    assert cm.markup_calls(mused) == [] and cm.has_call_markup(mused)


@pytest.mark.parametrize("text", [
    "A | table | row\n<b>bold</b> and a < b, f(x) = y > 2",
    "A model writes `<tool_call>` and then JSON:\n```\n<tool_call>{\"name\": \"x\", \"arguments\": {}}</tool_call>\n```\nThat is all.",
    "It emits a <tool_call> tag and then the call, closed by </tool_call>. Nothing else to add.",
    "Use <function=read> when you want a file, then <function=write> for the other.",
    "",
])
def test_ordinary_text_and_markup_shown_or_named_is_left_alone(text):
    assert cm.markup_calls(text) == []
    assert not cm.has_call_markup(text)
    assert cm.strip_call_markup(text) == text
    assert _unrun_call_markup(text) is None


def test_what_is_left_of_a_reply_whose_markup_did_not_run():
    assert _unrun_call_markup("Checking.\n<tool_call>\n<function=read>\n<parameter=pa") == "Checking."
    assert _unrun_call_markup("<tool_call>\n<function=read>") == ""
    assert _unrun_call_markup("All done, the file is saved.") is None
    assert _unrun_call_markup(None) is None


# ── the agent ─────────────────────────────────────────────────────────


class _Note(Tool):
    name = "note"
    description = "keeps a note"
    parameters = {"type": "object", "properties": {"action": {"type": "string"}, "title": {"type": "string"},
                                                   "count": {"type": "number"}}}

    def __init__(self):
        self.seen: list[dict] = []

    async def execute(self, **kwargs):
        self.seen.append({k: v for k, v in kwargs.items() if not k.startswith("_")})
        return ToolResult(success=True, content="The note says: hello.")


class _Scripted(LLMProvider):
    provider = "openai"
    model = "stub"

    def __init__(self, replies):
        self.replies = list(replies)
        self.asked: list[list] = []
        self.forced: list[bool] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.asked.append(list(messages))
        self.forced.append(getattr(self, "_tool_choice_override", None) == "required")
        self._tool_choice_override = None
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply if isinstance(reply, LLMResponse) else LLMResponse(content=reply)

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text):
        return len(text.split()) or 1


def _agent(replies) -> tuple[Agent, _Scripted, _Note]:
    provider = _Scripted(replies)
    agent = Agent(provider=provider)
    agent.session = Session(id="s1", name="default")
    agent._build_env_now_text = lambda: ""
    agent._initialized = True

    class _SM:
        async def save_session(self, session):
            return None

    agent.session_manager = _SM()
    agent.tools = ToolRegistry()
    tool = _Note()
    agent.tools.register(tool)
    return agent, provider, tool


def _said(messages) -> str:
    return "\n".join(str(getattr(m, "content", "") or (m.get("content") if isinstance(m, dict) else "")) for m in messages)


def test_the_loop_reads_the_call_only_for_a_tool_there_is():
    agent, _, _ = _agent(["ok"])
    calls = agent._extract_tool_calls_from_content(_TAGS + "\n<function=note><parameter=count>3</parameter><parameter=title>7</parameter></function>")
    assert [(c.name, c.arguments) for c in calls] == [
        ("note", {"action": "look", "title": "Weekly plan"}), ("note", {"count": 3, "title": "7"})]
    assert agent._extract_tool_calls_from_content("<function=no_such_tool><parameter=a>1</parameter></function>") == []


@pytest.mark.asyncio
async def test_a_call_written_as_text_is_run_and_the_turn_goes_on():
    agent, provider, tool = _agent([_TAGS, "The note says hello."])
    answer = await agent.complete("what does my weekly plan note say?")
    assert tool.seen == [{"action": "look", "title": "Weekly plan"}]
    # What it said before the call is kept as words; the markup is in neither.
    assert str(answer).endswith("The note says hello.")
    assert "<tool_call>" not in str(answer) and "<function=" not in str(answer)
    assert len(provider.asked) == 2
    assert not any("<tool_call>" in str(m.get("content") or "") or "<function=" in str(m.get("content") or "")
                   for m in agent.session.messages)


@pytest.mark.asyncio
async def test_markup_that_cannot_be_run_goes_back_instead_of_ending_the_turn():
    cut = "(Making the call.)<tool_call> <function=note> <parameter=action> look"
    real = LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="note", arguments={"action": "look"})])
    agent, provider, tool = _agent([cut, real, "The note says hello."])
    answer = await agent.complete("what does my note say?")
    assert tool.seen == [{"action": "look"}]
    assert str(answer).endswith("The note says hello.") and "<tool_call>" not in str(answer)
    # The second request carries the word that the call was not made, and has to call a tool.
    assert _CALL_AS_TEXT_RETRY in _said(provider.asked[1])
    assert provider.forced[:2] == [False, True]
    assert not any("<tool_call>" in str(m.get("content") or "") for m in agent.session.messages)


@pytest.mark.asyncio
async def test_a_model_that_only_ever_writes_broken_markup_ends_with_words_not_markup():
    agent, provider, tool = _agent(["Reading it now.\n<tool_call>\n<function=nope>\n<parameter=a>1</parameter>\n</function>\n</tool_call>"])
    answer = await agent.complete("what does my note say?")
    assert tool.seen == []
    assert "<tool_call>" not in str(answer) and "<function=" not in str(answer)
    sent_back = sum(1 for asked in provider.asked if _CALL_AS_TEXT_RETRY in _said(asked[-1:]))
    assert sent_back == MAX_CALL_AS_TEXT_RETRIES
    assert len(provider.asked) <= 12
