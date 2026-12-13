"""Every agent bounds and counts the reasoning it sends back; an overflow is retried.

From a Pi run (2026-12-13): a local thinking model wrote up to ~120k characters
of reasoning a step, 1.09M over 42 steps of one turn. Every step's reasoning
went back with each request (the server renders it into the prompt), but the
count only included it for DeepSeek and Gemini: the agent estimated 44k
tokens, the server read 414k against a 393k window, and the turn ended on the
error. The bound on replayed reasoning and the retry after an overflow both ran
only for governed (Vatra) workers. Now, for every agent:

* the newest few steps keep their reasoning while it fits a quarter of the
  history budget (the newest always), older steps send a short marker, and
  what is sent is counted;
* a context overflow is learned from (the server's numbers hold the rest of the
  turn under its window), the turn is cut again and the call retried;
* the model server's wording "prompt (N tokens) leaves no room to answer in the
  context (C)" is read for its numbers.
"""

from __future__ import annotations

from typing import Any

import pytest

from captain_claw.agent import Agent
from captain_claw.agent_context_governor_mixin import AgentContextGovernorMixin
from captain_claw.config import get_config, set_config
from captain_claw.exceptions import LLMAPIError
from captain_claw.llm import (
    LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition, _context_overflow,
    _output_budget_that_fits,
)
from captain_claw.session import Session
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

MARKER = "[earlier reasoning omitted]"
OVERFLOW = ("openai streaming callback failed: litellm.BadRequestError: OpenAIException - "
            "request exceeds the context window: prompt (414256 tokens) leaves no room to "
            "answer in the context (393216); requests are never truncated")


class _StubProvider(LLMProvider):
    provider = "openai"
    model = "stub-local-thinking"

    async def complete(self, messages: list[Message], tools: list[ToolDefinition] | None = None,
                       temperature: float | None = None, max_tokens: int | None = None) -> LLMResponse:
        return LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


@pytest.fixture()
def budget():
    old = get_config().model_copy(deep=True)

    def _set(tokens: int) -> None:
        cfg = old.model_copy(deep=True)
        cfg.context.max_tokens = tokens
        set_config(cfg)

    yield _set
    set_config(old)


@pytest.fixture(autouse=True)
def _ungoverned(monkeypatch):
    for name in ("CLAW_CTX_GOVERNOR", "CLAW_VFS_PROJECT", "CLAW_VATRA_SESSION",
                 "CLAW_VATRA_SUBTASK", "CLAW_CODE_AGENT"):
        monkeypatch.delenv(name, raising=False)


def _agent() -> Agent:
    agent = Agent(provider=_StubProvider())
    agent.session = Session(id="s1", name="default")
    agent._build_env_now_text = lambda: ""
    agent._build_system_prompt = lambda: "system prompt"
    agent._last_tool_schema_tokens = 0
    return agent


def _call(cid: str) -> dict:
    return {"id": cid, "type": "function", "function": {"name": "dummy", "arguments": "{}"}}


def _turn(agent: Agent, steps: int, *, result_words: int = 5, reasoning_words: int = 100,
          start: int | None = None, opener: str = "judge the rows") -> int:
    if start is None:
        start = len(agent.session.messages)
        agent.session.add_message("user", opener)
    base = len(agent.session.messages)
    for i in range(steps):
        cid = f"c{base}-{i}"
        agent.session.add_message("assistant", "", tool_calls=[_call(cid)])
        agent.session.messages[-1]["reasoning_content"] = " ".join([f"t{base + i}"] * reasoning_words)
        agent.session.add_message("tool", " ".join([f"r{i}"] * result_words),
                                  tool_call_id=cid, tool_name="dummy")
    return start


def _steps(messages: list[Message]) -> list[Message]:
    return [m for m in messages if m.role == "assistant"]


def _sent_words(messages: list[Message]) -> int:
    return sum(len(str(m.content or "").split()) + len(str(getattr(m, "reasoning_content", "") or "").split())
               for m in messages)


# ── the bound, for an agent without the governor ─────────────────────


def test_reasoning_past_its_share_folds_to_markers_without_the_governor(budget):
    budget(2_000)        # a quarter of the history budget ~ 500; 8 steps x 100 words = 800
    agent = _agent()
    turn_start = _turn(agent, 8)
    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q")
    steps = _steps(messages)
    assert [m.reasoning_content == MARKER for m in steps] == [True] * 5 + [False] * 3
    assert all(m.reasoning_content for m in steps)                  # never an empty field
    window = agent.last_context_window
    assert window["governor"] == 0 and window["reasoning_in_budget"] == 1
    assert window["reasoning_tokens"] == 3 * 100 + 5 * 3            # what is sent is counted
    # The next call (one more step) leaves the earlier messages as they were.
    _turn(agent, 1, start=turn_start)
    again = agent._build_messages(tool_messages_from_index=turn_start, query="q")
    assert [m.reasoning_content for m in _steps(again)][:8] == [m.reasoning_content for m in steps]


def test_reasoning_that_fits_its_share_goes_whole(budget):
    budget(100_000)
    agent = _agent()
    turn_start = _turn(agent, 6, reasoning_words=20)
    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q")
    assert [m.reasoning_content != MARKER for m in _steps(messages)] == [True] * 6
    assert agent.last_context_window["prompt_tokens"] >= 6 * 20     # and counted


def test_a_step_that_thought_longer_than_the_share_keeps_only_the_newest(budget):
    budget(2_000)        # share ~500; each step thought 600 words
    agent = _agent()
    turn_start = _turn(agent, 4, reasoning_words=600)
    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q")
    assert [m.reasoning_content == MARKER for m in _steps(messages)] == [True, True, True, False]
    assert _sent_words(messages) <= 2_000


def test_a_long_thinking_turn_stays_inside_the_window(budget):
    # The Pi turn's shape: 42 steps whose reasoning together is ~8x the window.
    budget(10_000)
    agent = _agent()
    turn_start = _turn(agent, 42, result_words=40, reasoning_words=2_000)
    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q")
    assert _sent_words(messages) <= 10_000                          # it was ~86,000
    assert agent.last_context_window["prompt_tokens"] <= 10_000
    assert _steps(messages)[-1].reasoning_content != MARKER          # the newest step thinks on


def test_earlier_turns_send_the_marker(budget):
    budget(100_000)
    agent = _agent()
    _turn(agent, 2, opener="first task")
    agent.session.add_message("assistant", "first task done")
    agent.session.messages[-1]["reasoning_content"] = "why it is done " * 10
    turn_start = _turn(agent, 1, opener="second task")
    messages = agent._build_messages(tool_messages_from_index=turn_start, query="second task")
    done = [m for m in messages if m.role == "assistant" and m.content == "first task done"]
    assert done and done[0].reasoning_content == MARKER
    assert _steps(messages)[-1].reasoning_content != MARKER


def test_a_provider_that_needs_every_steps_reasoning_gets_it_whole(budget, monkeypatch):
    budget(100_000)
    agent = _agent()
    monkeypatch.setattr(agent, "_replays_reasoning", lambda: True)   # DeepSeek, Gemini
    turn_start = _turn(agent, 8)
    messages = agent._build_messages(tool_messages_from_index=turn_start, query="q")
    assert all(m.reasoning_content != MARKER for m in _steps(messages))
    assert agent.last_context_window["prompt_tokens"] >= 8 * 100


# ── the model server's overflow ──────────────────────────────────────


def test_the_servers_overflow_wording_is_read():
    overflow = _context_overflow(OVERFLOW.lower())
    assert overflow is not None
    assert (overflow.capacity, overflow.prompt_tokens) == (393_216, 414_256)
    assert _output_budget_that_fits(OVERFLOW.lower()) is None       # no room to shrink the answer into


def test_an_overflow_holds_the_turn_to_what_the_servers_count_allows():
    agent = _agent()
    agent.last_context_window = {"estimated_input_tokens": 44_000}
    cap = agent._overflow_turn_cap(393_216, 414_256)
    assert 30_000 < cap < 37_000                # 44k by our count was 414k on the server
    agent.last_context_window = {"estimated_input_tokens": 50_000}
    assert agent._overflow_turn_cap(393_216, 300_000) == cap        # never loosens within a turn
    agent._reset_turn_window()
    assert agent._turn_overflow_cap == 0                            # a new turn starts afresh


class _Packer(AgentContextGovernorMixin):
    def __init__(self):
        self._turn_window = None

    def _forget_dropped_call_guards(self, messages):
        return []


def test_a_forced_cut_cuts_even_when_everything_fits():
    packer = _Packer()
    msgs = [{"role": ("user", "assistant", "tool")[i % 3], "content": f"m{i}"} for i in range(90)]
    sidx = list(range(90))                                          # 900 of 1,000: it all fits
    packer._turn_force_recut = True
    selected: set[int] = set()
    used, dropped = packer._plain_fill(msgs, sidx, selected, 0, 1_000, None, lambda p: 10)
    assert dropped > 0 and used <= 600                              # down to the low mark
    assert packer._turn_force_recut is False


class _Rows(Tool):
    name = "dummy"
    description = "Judge a batch of rows"
    parameters = {"type": "object", "properties": {"batch": {"type": "number"}}}

    async def execute(self, batch: int = 0, **_: Any) -> ToolResult:
        return ToolResult(success=True, content=" ".join([f"row{batch}"] * 300))


class _Overflowing(LLMProvider):
    """Three steps of work, then the server refuses one request as too big."""
    provider = "openai"
    model = "stub-local-thinking"

    def __init__(self):
        self.seen: list[list[Any]] = []
        self.refused = False

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.seen.append(list(messages))
        calls = len(self.seen)
        if calls <= 3:
            return LLMResponse(content="", reasoning_content=" ".join(["hmm"] * 400), tool_calls=[
                ToolCall(id=f"b{calls}", name="dummy", arguments={"batch": calls})])
        if not self.refused:
            self.refused = True
            raise LLMAPIError(OVERFLOW, status_code=400)
        return LLMResponse(content="Judged batches 1-3.")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


class _NoSave:
    async def save_session(self, session) -> None:
        return None


@pytest.mark.asyncio
async def test_an_overflow_is_cut_and_retried_instead_of_ending_the_turn(budget):
    budget(60_000)
    provider = _Overflowing()
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _NoSave()
    agent._build_env_now_text = lambda: ""
    registry = ToolRegistry()
    registry.register(_Rows())
    agent.tools = registry

    reply = await agent.complete("Judge batches 1 to 3 of the rows, one per step.")

    assert provider.refused and len(provider.seen) == 5
    refused, retried = provider.seen[3], provider.seen[4]
    assert _sent_words(retried) < _sent_words(refused)              # cut before the retry
    assert "Judged batches 1-3." in reply
    assert agent._turn_overflow_cap > 0
