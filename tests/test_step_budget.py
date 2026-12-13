"""An agent raises its own step limit when the work needs it.

From a Pi run (2026-12-13): an agent judging ~4,000 rows a hundred at a time
needed ~330 steps; its turn's ceiling (Ambitious: 6x the planned 40) was 240,
so it would stop with a quarter of the rows left. The agent never saw its
limit and had no way to ask for more — and the tool loop ran
``range(hard_turn_iterations)``, fixed at the start, so even the raises the
deck made itself (a glob that found a list) never added a step.
"""

from __future__ import annotations

import types
from typing import Any

import pytest

from captain_claw import drive, step_budget
from captain_claw.agent import Agent
from captain_claw.config import get_config, set_config
from captain_claw.llm import LLMProvider, LLMResponse, ToolCall
from captain_claw.session import Session
from captain_claw.tools.drive_level import DriveLevelTool
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult


@pytest.fixture(autouse=True)
def _own_drive(monkeypatch, tmp_path):
    monkeypatch.setattr(drive, "SETTING_PATH", tmp_path / "drive.txt")   # never this machine's file
    monkeypatch.setattr(drive, "mode_suggestion", lambda agent=None: None)
    monkeypatch.delenv(drive.LOCK_ENV, raising=False)
    old = get_config()
    set_config(old.model_copy(deep=True))
    yield
    set_config(old)


def _max_steps(value: int) -> None:
    cfg = get_config().model_copy(deep=True)
    cfg.drive.max_turn_steps = value
    set_config(cfg)


def _agent(used: int = 180, hard: int = 240, progress: bool = True, source: str = "web:chat"):
    said: list[tuple[str, str]] = []
    agent = types.SimpleNamespace(
        _turn_steps={"used": used, "hard": hard, "progress": progress},
        _turn_steps_grant=None,
        _turn_source=(source, ""),
        _turn_drive_override=None,
        _emit_jev_narration=lambda text, source="jev": said.append((source, text)) or True,
    )
    agent.said = said
    return agent


# ── the note ────────────────────────────────────────────────────────


def test_no_note_before_seventy_percent():
    assert step_budget.note(_agent(used=100, hard=240)) == ""


def test_the_note_says_where_the_turn_stands_and_how_to_ask():
    text = step_budget.note(_agent(used=180, hard=240))
    assert "used 180 of its 240 steps (60 left)" in text
    assert "drive_level action=more_steps" in text and "up to 1000" in text


@pytest.mark.parametrize("setup", ["locked", "relaxed", "public", "off", "at_most"])
def test_no_note_when_the_turn_cannot_take_more(setup, monkeypatch):
    agent = _agent(used=200, hard=240)
    if setup == "locked":
        monkeypatch.setenv(drive.LOCK_ENV, "diligent")
    elif setup == "relaxed":
        agent._turn_drive_override = "relaxed"
    elif setup == "public":
        agent._turn_source = ("public:visitor-1", "")
    elif setup == "off":
        _max_steps(0)
    else:
        agent._turn_steps["hard"] = 1000
        agent._turn_steps["used"] = 900
    assert step_budget.note(agent) == ""


def test_no_note_outside_a_turn():
    agent = _agent()
    agent._turn_steps = None
    assert step_budget.note(agent) == ""


# ── asking ──────────────────────────────────────────────────────────


def test_a_raise_is_granted_and_shown_with_the_reason():
    agent = _agent(used=190, hard=240)
    ok, answer = step_budget.ask(agent, 100, "1,800 of 4,000 rows left, about 8 steps per 100")
    assert ok
    assert "may now take 340 steps (150 left; it had 240)" in answer
    assert agent._turn_steps["hard"] == 340 and agent._turn_steps_grant == 340
    assert agent.said == [("steps", "Step limit for this turn raised 240 → 340: "
                                    "1,800 of 4,000 rows left, about 8 steps per 100")]


def test_a_raise_stops_at_the_most_a_turn_may_take():
    _max_steps(300)
    agent = _agent(used=200, hard=240)
    ok, answer = step_budget.ask(agent, 500, "lots of rows left to judge")
    assert ok and agent._turn_steps_grant == 300
    assert "the most a turn may take" in answer


def test_two_asks_in_one_step_add_up():
    agent = _agent(used=190, hard=240)
    step_budget.ask(agent, 50, "first half of what's left")
    step_budget.ask(agent, 50, "second half of what's left")
    assert agent._turn_steps_grant == 340


@pytest.mark.parametrize("steps,left,expect", [
    (100, "", "Say what is left"),
    (100, "rows", "Say what is left"),
    ("many", "2,000 rows left", "whole number"),
    (0, "2,000 rows left", "at least 1"),
])
def test_an_ask_needs_a_number_and_a_reason(steps, left, expect):
    agent = _agent()
    ok, answer = step_budget.ask(agent, steps, left)
    assert not ok and expect in answer
    assert agent._turn_steps_grant is None and agent.said == []


def test_no_raise_without_recent_progress():
    agent = _agent(progress=False)
    ok, answer = step_budget.ask(agent, 100, "2,000 rows left to judge")
    assert not ok and "no progress" in answer
    assert agent._turn_steps["hard"] == 240


def test_no_raise_past_the_most_a_turn_may_take():
    _max_steps(240)
    ok, answer = step_budget.ask(_agent(hard=240), 100, "2,000 rows left to judge")
    assert not ok and "already has the most steps" in answer


@pytest.mark.parametrize("setup,expect", [
    ("relaxed", "Relaxed"), ("locked", "locked"), ("member", "owner"), ("speaker", "owner"),
])
def test_who_may_not_raise(setup, expect, monkeypatch):
    agent = _agent()
    if setup == "relaxed":
        agent._turn_drive_override = "relaxed"
    elif setup == "locked":
        monkeypatch.setenv(drive.LOCK_ENV, "persistent")
    elif setup == "member":
        agent._turn_source = ("member:sam", "")
    else:
        agent._speaker_scoped = True
    ok, answer = step_budget.ask(agent, 100, "2,000 rows left to judge")
    assert not ok and expect in answer


def test_outside_a_turn_there_is_nothing_to_raise():
    agent = _agent()
    agent._turn_steps = None
    ok, answer = step_budget.ask(agent, 10, "2,000 rows left to judge")
    assert not ok and "No step loop" in answer


# ── the tool ────────────────────────────────────────────────────────


async def test_drive_level_more_steps_asks_and_get_shows_the_turn():
    agent = _agent(used=190, hard=240)
    tool = DriveLevelTool()
    res = await tool.execute(action="more_steps", steps=60, left="600 rows left, 10 steps per 100",
                             _agent=agent)
    assert res.success and "may now take 300 steps" in res.content
    got = await tool.execute(action="get", _agent=agent)
    assert "This turn: 190 of 300 steps used." in got.content


async def test_drive_level_more_steps_refusal_is_an_error():
    res = await DriveLevelTool().execute(action="more_steps", steps=60, left="", _agent=_agent())
    assert not res.success and "Say what is left" in res.error


# ── a whole turn ────────────────────────────────────────────────────


class _Scripted(LLMProvider):
    provider = "openai"
    model = "stub-local"

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls = 0

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.calls += 1
        return self.responses.pop(0) if self.responses else LLMResponse(content="Stopped.")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) or 1


class _Rows(Tool):
    name = "judge_rows"
    description = "Judge one batch of rows"
    parameters = {"type": "object", "properties": {"batch": {"type": "integer"}}}

    def __init__(self):
        self.batches: list[int] = []

    async def execute(self, batch: int = 0, **_: Any) -> ToolResult:
        self.batches.append(int(batch))
        return ToolResult(success=True, content=f"batch {batch}: 100 rows judged and saved")


class _NoSave:
    async def save_session(self, session) -> None:
        return None


def _work(batch: int) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[
        ToolCall(id=f"b{batch}", name="judge_rows", arguments={"batch": batch})])


@pytest.mark.asyncio
async def test_a_turn_that_asks_for_more_steps_runs_past_its_first_ceiling(monkeypatch):
    for name in ("CLAW_BEING_WORKER", "CLAW_BASNA_WORKER", "CLAW_VATRA_WORKER",
                 "CLAW_COUNCIL_WORKER", "CLAW_CODE_AGENT", "CLAW_BAT_WORKER",
                 "CLAW_FLOATING_BUDGET", "CLAW_MAX_ITERATIONS"):
        monkeypatch.delenv(name, raising=False)
    responses = [_work(i) for i in range(1, 6)]
    responses.append(LLMResponse(content="", tool_calls=[ToolCall(
        id="more", name="drive_level",
        arguments={"action": "more_steps", "steps": 20, "left": "15 of 20 batches left, one step each"})]))
    responses += [_work(i) for i in range(6, 21)]
    responses.append(LLMResponse(content="All 20 batches are judged and saved."))
    provider = _Scripted(responses)
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _NoSave()
    agent._build_env_now_text = lambda: ""
    agent.max_iterations = 3          # Diligent: a ceiling of 12 steps
    rows = _Rows()
    registry = ToolRegistry()
    registry.register(rows)
    registry.register(DriveLevelTool())
    agent.tools = registry
    narrated: list[tuple[str, str]] = []
    agent.narration_callback = lambda text, iteration=0, source="": narrated.append((source, text))

    result = await agent.complete("Judge the 20 batches of rows, one batch per step.")

    assert rows.batches == list(range(1, 21))          # it used to stop at the 12th step
    assert result == "All 20 batches are judged and saved."
    assert ("steps", "Step limit for this turn raised 12 → 32: "
                     "15 of 20 batches left, one step each") in narrated


class _Recording(_Scripted):
    def __init__(self, responses: list[LLMResponse]):
        super().__init__(responses)
        self.seen: list[str] = []

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        self.seen.append("\n".join(str(getattr(m, "content", "") or "") for m in messages))
        return await super().complete(messages, tools, temperature, max_tokens)


@pytest.mark.asyncio
async def test_a_turn_that_never_asks_stops_at_its_ceiling_without_inviting_a_raise(monkeypatch):
    for name in ("CLAW_BEING_WORKER", "CLAW_BASNA_WORKER", "CLAW_VATRA_WORKER",
                 "CLAW_COUNCIL_WORKER", "CLAW_CODE_AGENT", "CLAW_BAT_WORKER",
                 "CLAW_FLOATING_BUDGET", "CLAW_MAX_ITERATIONS"):
        monkeypatch.delenv(name, raising=False)
    provider = _Recording([_work(i) for i in range(1, 31)])
    agent = Agent(provider=provider)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _NoSave()
    agent._build_env_now_text = lambda: ""
    agent.max_iterations = 3
    rows = _Rows()
    registry = ToolRegistry()
    registry.register(rows)
    registry.register(DriveLevelTool())
    agent.tools = registry

    await agent.complete("Judge the 30 batches of rows, one batch per step.")

    assert len(rows.batches) == 12                       # the ceiling still holds
    assert any("[Step budget] This turn has used 9 of its 12 steps" in s for s in provider.seen)
    assert "[Step budget]" not in provider.seen[-1]      # the closing summary
    assert agent._turn_steps is None
