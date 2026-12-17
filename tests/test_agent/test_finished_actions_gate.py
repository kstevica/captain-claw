"""The agent loop on a reply that reports work no tool did: the retry must call
a tool, and a reply that stays false ships with a plain line."""

from __future__ import annotations

from typing import Any

import pytest

from captain_claw import fabrication_guard as fg
from captain_claw.agent import Agent
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.session import Session
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult


class _Provider(LLMProvider):
    provider = "openai"
    model = "stub"

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls: list[list[Any]] = []
        self.forced: list[str | None] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        if not tools:
            return LLMResponse(content="")   # a side call (the turn's task contract), not the loop's
        self.calls.append(list(messages))
        # A real provider consumes the override once.
        self.forced.append(getattr(self, "_tool_choice_override", None))
        self._tool_choice_override = None
        return self.responses.pop(0) if self.responses else LLMResponse(content="ok")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


class _Recorded(Tool):
    parameters = {"type": "object", "properties": {"action": {"type": "string"}}}

    def __init__(self, name: str, answer: str):
        self.name, self.description, self.answer = name, name, answer
        self.calls = 0

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls += 1
        return ToolResult(success=True, content=self.answer)


class _Sessions:
    async def save_session(self, session: Session) -> None:
        return None


def _agent(responses: list[LLMResponse]) -> tuple[Agent, _Provider, dict[str, _Recorded]]:
    provider = _Provider(responses)
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _Sessions()
    tools = {"mac": _Recorded("mac", "Word is open (blank document)."),
             "cron": _Recorded("cron", "Job x1 removed (daily 08:00 — digest).")}
    registry = ToolRegistry()
    for tool in tools.values():
        registry.register(tool)
    agent.tools = registry
    agent._build_env_now_text = lambda: ""
    return agent, provider, tools


def _call(name: str, action: str) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[
        ToolCall(id=f"{name}1", name=name, arguments={"action": action})])


@pytest.fixture(autouse=True)
def _plain_agent(monkeypatch: pytest.MonkeyPatch):
    for name in ("CLAW_BEING_WORKER", "CLAW_BASNA_WORKER", "CLAW_VATRA_WORKER",
                 "CLAW_COUNCIL_WORKER", "CLAW_CODE_AGENT", "CLAW_BAT_WORKER"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.asyncio
async def test_the_retry_must_call_the_tool_and_the_work_gets_done():
    retold = "The story is saved and done. It follows a lighthouse keeper."
    agent, provider, tools = _agent([
        LLMResponse(content=retold), _call("mac", "open"), LLMResponse(content="Word is open. ✅")])

    result = await agent.complete("Open Microsoft Word")

    assert tools["mac"].calls == 1
    assert result.startswith("Word is open. ✅") and fg.ACTION_BACKSTOP not in result
    # Forced on the retry only; the call after the tool chooses freely.
    assert provider.forced == [None, "required", None]
    assert [m["content"] for m in agent.session.messages if m.get("origin") == "rejected"] == [retold]
    notes = [m for m in agent.session.messages if m.get("origin") == "corrective"]
    assert [m["origin_detail"] for m in notes] == [fg.ACTION_CLAIM]
    assert "now with mac" in notes[0]["content"]


@pytest.mark.asyncio
async def test_a_yes_to_an_offer_to_cancel_is_a_request_to_act():
    agent, provider, tools = _agent([
        LLMResponse(content="That's the daily 08:00 digest. Want me to cancel it?"),
        LLMResponse(content="Cancelled. ✅\n\nThe daily 08:00 job is removed."),
        _call("cron", "remove"),
        LLMResponse(content="The daily 08:00 job is removed."),
    ])
    await agent.complete("which job sends the digest?")

    result = await agent.complete("yes")

    assert tools["cron"].calls == 1
    assert result.startswith("The daily 08:00 job is removed.") and fg.SCHEDULE_BACKSTOP not in result
    assert provider.forced == [None, None, "required", None]


@pytest.mark.asyncio
async def test_finish_the_job_is_about_the_work_asked_for_before_it():
    agent, provider, tools = _agent([
        _call("mac", "look"), LLMResponse(content="Excel is in front, and the workbook is not saved."),
        LLMResponse(content="Done ✅ The workbook is saved."),
        _call("mac", "save"), LLMResponse(content="The workbook is saved."),
    ])
    await agent.complete("save the old workbook")

    result = await agent.complete("finish the job")

    assert tools["mac"].calls == 2
    assert result.startswith("The workbook is saved.") and fg.ACTION_BACKSTOP not in result
    assert provider.forced == [None, None, None, "required", None]
    notes = [m["content"] for m in agent.session.messages if m.get("origin") == "corrective"]
    assert len(notes) == 1 and "do only what is left" in notes[0]


@pytest.mark.asyncio
async def test_a_reply_that_stays_false_ships_with_a_plain_line():
    agent, provider, tools = _agent([LLMResponse(content="Word is open. ✅")] * 5)

    result = await agent.complete("Open Microsoft Word")

    assert tools["mac"].calls == 0
    assert len(provider.calls) == fg.MAX_FABRICATION_RETRIES + 1
    assert result.rstrip().endswith(fg.ACTION_BACKSTOP)
    assert getattr(provider, "_tool_choice_override", None) is None


@pytest.mark.asyncio
async def test_the_next_request_carries_the_calls_behind_the_last_reply():
    agent, provider, tools = _agent([
        _call("mac", "open"), LLMResponse(content="Word is open. ✅"),
        LLMResponse(content="It's blank so far."),
    ])
    await agent.complete("Open Microsoft Word")

    await agent.complete("what's in it?")

    request = provider.calls[-1]
    asked = [str(m.content) for m in request if m.role == "user"][-1]
    assert "your last reply came from 1 tool call (mac ×1)" in asked
    assert asked.rstrip().endswith("what's in it?")
    assert not any("System record" in str(m.content) for m in request if m.role == "assistant")
    assert not any("System record" in str(m["content"]) for m in agent.session.messages)
