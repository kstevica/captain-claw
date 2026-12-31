"""I feel… (captain_claw/feel.py): the moods, the turn scope, what the prompt
ends with, and Miss(ter) Know-It-All's harder thinking."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from captain_claw import feel
from captain_claw.agent_guard_mixin import AgentGuardMixin
from captain_claw.llm import reasoning


def _agent(**over):
    fields = {"provider": None, "_turn_source": ("web", "the web chat"), "_turn_origin": ("human", "", "web")}
    return SimpleNamespace(**{**fields, **over})


@pytest.fixture()
def medium_model(monkeypatch):
    """A model that thinks at medium by itself and goes up to max."""
    profile = reasoning.Profile("t", ("off", "low", "medium", "high", "max"), "medium")
    monkeypatch.setattr(reasoning, "profile_for_provider", lambda _p: profile)
    monkeypatch.setattr(reasoning, "configured_effort", lambda _s: None)
    monkeypatch.delenv(reasoning.LOCK_ENV, raising=False)
    return profile


def test_moods_run_from_chatty_to_know_it_all():
    assert [f.name for f in feel.list_feels()] == ["chatty", "curious", "nerdy", "know_it_all"]
    for name, mood in feel.FEELS.items():
        assert mood.name == name and mood.label and mood.summary and mood.guidance and mood.reminder


@pytest.mark.parametrize("raw, want", [
    ("Chatty", "chatty"), (" nerdy ", "nerdy"), ("know-it-all", "know_it_all"), ("Know It All", "know_it_all"),
    ("", None), (None, None), ("auto", None), ("grumpy", None), (3, None),
])
def test_normalize(raw, want):
    assert feel.normalize(raw) == want


def test_nothing_picked_is_the_usual_and_adds_nothing():
    assert feel.current() is None and feel.current(_agent()) is None
    assert feel.prompt_note(_agent()) == feel.message_note(_agent()) == ""
    assert feel.raised_effort(_agent()) is None


def test_a_pick_holds_for_its_turn_only():
    with feel.turn_feel("chatty") as picked:
        assert picked == "chatty" and feel.current().label == "Chatty"
        with feel.turn_feel(None):                      # an inner turn that picked nothing
            assert feel.current() is None
        assert feel.prompt_note(_agent()) == feel.FEELS["chatty"].guidance
    assert feel.current() is None


async def test_tasks_started_in_the_turn_inherit_it_and_others_do_not():
    async def seen():
        await asyncio.sleep(0)
        mood = feel.current()
        return mood.name if mood else None

    with feel.turn_feel("nerdy"):
        inside = asyncio.create_task(seen())
    outside = asyncio.create_task(seen())
    assert await inside == "nerdy" and await outside is None


def test_a_worker_reporting_to_another_agent_leaves_it_alone(medium_model):
    """A team's helpers run inside the person's turn; the lead reads them."""
    helper = _agent(_turn_origin=("worker_task", "", "web"))
    with feel.turn_feel("know_it_all"):
        assert feel.prompt_note(helper) == feel.message_note(helper) == ""
        assert feel.raised_effort(helper) is None
        assert feel.prompt_note(_agent()) and feel.raised_effort(_agent()) == "high"
        assert feel.prompt_note(SimpleNamespace())      # an agent that never said where its turn came from


# ── What the model is told ────────────────────────────────────────────


@pytest.mark.parametrize("name", list(feel.FEELS))
def test_every_mood_changes_the_talk_and_not_the_work(name):
    text = feel.FEELS[name].guidance
    assert text.startswith("The person feels ")
    assert "outranks the general guidance on reply length" in text
    assert "It does not change the work" in text and "what failed" in text
    assert "If their message asks for another length or tone, that wins." in text
    # No shouting (the lesson of the old mode texts).
    assert not any(w.isupper() and len(w) > 3 for w in text.split())


# ── Thinking harder ───────────────────────────────────────────────────


def test_know_it_all_thinks_harder_only_where_nobody_picked_an_effort(medium_model):
    effort = AgentGuardMixin._turn_reasoning_effort
    assert effort(_agent()) is None
    with feel.turn_feel("chatty"):                      # no mood lowers it
        assert effort(_agent()) is None
    with feel.turn_feel("know_it_all"):
        assert effort(_agent()) == "high"
        assert effort(_agent(_turn_effort_override=reasoning.AUTO)) == "high"
        assert effort(_agent(_turn_effort_override="low")) == "low"
        with reasoning.turn_effort("low"):              # the chat box's own pick
            assert effort(_agent()) == "low"


def test_the_agents_own_setting_goes_before_the_mood(medium_model, monkeypatch):
    monkeypatch.setattr(reasoning, "configured_effort", lambda _s: "low")
    with feel.turn_feel("know_it_all"):
        assert AgentGuardMixin._turn_reasoning_effort(_agent()) == "low"


@pytest.mark.parametrize("levels, default, want", [
    (("off", "low", "medium", "high"), "medium", "high"),
    (("off", "low", "high", "max"), "high", None),      # already there
    (("low", "high", "max"), "max", None),              # never lowered
    (("off", "on"), "off", "on"),
    (("off", "on"), "on", None),
    (("minimal", "low", "medium"), "low", "medium"),    # as near as the model goes
])
def test_at_least(levels, default, want):
    assert reasoning.at_least("high", reasoning.Profile("t", levels, default)) == want
    assert reasoning.at_least("high", None) is None


def test_the_effort_tool_says_why_auto_runs_higher(medium_model, monkeypatch):
    from captain_claw.tools import reasoning_effort as tool

    monkeypatch.setattr(reasoning, "load_settings", lambda *a: {"channels": {}})
    monkeypatch.setattr(tool, "_model_of", lambda _a: ("p", "m"))
    line = next(x for x in tool._report(_agent(), "web", medium_model).splitlines() if x.startswith("This message"))
    assert "Know-It-All" not in line
    with feel.turn_feel("know_it_all"):
        line = next(x for x in tool._report(_agent(), "web", medium_model).splitlines()
                    if x.startswith("This message"))
    assert "High" in line and "Miss(ter) Know-It-All" in line


# ── The chat frame and the picker ─────────────────────────────────────


@pytest.mark.parametrize("frame, want", [
    ({"feel": "chatty"}, "chatty"),
    ({}, None),
    ({"feel": "grumpy"}, None),
    ({"feel": "chatty", "automation": {"kind": "fd_scheduler"}}, None),   # not a person's pick
])
async def test_the_chat_frame_sets_the_turns_mood(monkeypatch, frame, want):
    from captain_claw.web import chat_handler, ws_handler

    seen = []

    async def fake_chat(*_a, **_k):
        mood = feel.current()
        seen.append(mood.name if mood else None)

    monkeypatch.setattr(chat_handler, "handle_chat", fake_chat)
    server = SimpleNamespace(agent=SimpleNamespace(plan_mode_auto=False), _busy=False)
    await ws_handler.handle_ws_message(server, SimpleNamespace(), {"type": "chat", "content": "hi", **frame})
    assert seen == [want] and feel.current() is None


def test_the_picker_offers_the_same_moods():
    """Flight Deck's copy (services/feels.ts) names the agent's moods."""
    ts = (Path(feel.__file__).resolve().parents[1] / "flight-deck/src/services/feels.ts").read_text(encoding="utf-8")
    rows = re.findall(r"\{ id: '(\w+)', label: '([^']+)', hint: '([^']+)'(?:, thinkAtLeast: '(\w+)')?", ts)
    assert rows == [(f.name, f.label, f.summary, f.think_at_least or "") for f in feel.list_feels()]


def test_the_mood_ends_the_system_prompt_and_stands_beside_the_message(monkeypatch, tmp_path):
    """Last in the prompt, after Drive's paragraph: it outranks the reply-length
    rules before it. And in the note on the message, where the tone is decided."""
    from captain_claw import drive
    from captain_claw.agent import Agent
    from captain_claw.llm import LLMProvider, LLMResponse
    from captain_claw.session import Session

    class Stub(LLMProvider):
        async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
            return LLMResponse(content="ok")

        async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
            yield ""

        def count_tokens(self, text):
            return len(text.split()) or 1

    monkeypatch.setattr(drive, "SETTING_PATH", tmp_path / "drive.txt")     # never this machine's own file
    agent = Agent(provider=Stub())
    agent.session = Session(id="s1", name="default")
    agent.session.add_message("user", "why is the sky blue?")

    def prompt() -> str:
        return agent._build_messages(query="why is the sky blue?")[0].content

    def message() -> str:
        return agent._build_messages(tool_messages_from_index=0, query="why is the sky blue?")[-1].content

    usual = prompt()
    assert "The person feels" not in usual and "How your reply should read" not in message()
    with drive.turn_drive("ambitious"), feel.turn_feel("chatty"):
        text = prompt()
        assert text.rstrip().endswith(feel.FEELS["chatty"].guidance)
        assert text.index(drive.LEVELS["ambitious"].guidance) < text.index(feel.FEELS["chatty"].guidance)
        beside = message()
        assert feel.message_note(agent) in beside and beside.endswith("why is the sky blue?")
        assert "How your reply should read" not in text
    assert prompt() == usual                                              # the frozen prompt never keeps it
