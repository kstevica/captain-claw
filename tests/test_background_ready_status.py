"""A housekeeping call that ends while a turn runs doesn't say "ready".

The agent's own background calls (reflection, insights, conversation topics…)
show no status, and when one finishes it sets the status back to "ready" in
case anything was left showing. Topic classification starts after one turn and
can still be running when the next turn starts: its "ready" then reached the
web chat, Flight Deck and every link in the middle of that turn, and they all
take "ready" as the turn's end — a link delivered the turn with no answer, and
the next message got "Agent is busy". Now it says "ready" only when no turn is
running on the agent (the main chat, a side lane, a member's chat or a public
session); on an idle agent it still does.
"""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from captain_claw.config import get_config
from captain_claw.llm import LLMProvider, LLMResponse, Message
from captain_claw.session import Session
from captain_claw.web_server import WebServer

_MSGS = [Message(role="user", content="hi")]
_REPLY = "Two meetings today: 10:00 and 15:00."


class _Provider(LLMProvider):
    """Answers at once, or — with *held* — once ``release`` is set."""

    provider = "stub"
    model = "stub"

    def __init__(self, held: bool = False):
        self.held = held
        self.release = asyncio.Event()

    async def complete(self, messages, tools=None, temperature=None, max_tokens=None):
        if self.held:
            await self.release.wait()
        return LLMResponse(content="[]")

    async def complete_streaming(self, messages, tools=None, temperature=None, max_tokens=None):
        if False:
            yield ""

    def count_tokens(self, text: str) -> int:
        return 1


class _NoUsage:
    """Usage rows go nowhere (not into a real session database)."""

    async def record_llm_usage(self, **kwargs):
        return None


def _agent(provider: LLMProvider, statuses: list[str] | None = None):
    from captain_claw.agent import Agent

    agent = Agent(provider=provider, status_callback=statuses.append if statuses is not None else None)
    agent._initialized = True
    agent.session = Session(id="s1", name="default")
    agent.session_manager = _NoUsage()
    return agent


async def _topics_call(agent) -> None:
    """What conversation_topics._classify_and_store sends."""
    await agent._complete_with_guards(
        messages=_MSGS, tools=None, interaction_label="conversation_topics", max_tokens=100)


# ── the agent alone ────────────────────────────────────────────────────


async def test_on_an_idle_agent_a_housekeeping_call_still_says_ready():
    statuses: list[str] = []
    agent = _agent(_Provider(), statuses)
    await _topics_call(agent)
    assert statuses == ["ready"]


async def test_the_main_agent_says_ready_once_its_chat_is_free():
    statuses: list[str] = []
    agent = _agent(_Provider(), statuses)
    agent.turn_running_probe = lambda: False
    await _topics_call(agent)
    assert statuses == ["ready"]


async def test_a_turn_call_still_shows_its_own_status():
    statuses: list[str] = []
    agent = _agent(_Provider(), statuses)
    agent._lane_busy = True
    await agent._complete_with_guards(messages=_MSGS, tools=None, interaction_label="conversation")
    assert statuses and statuses[0].startswith("Calling LLM") and "ready" not in statuses


async def _never_done():
    await asyncio.Event().wait()


@pytest.mark.parametrize("taken", ["main chat", "side lane", "public session", "turn task", "probe fails"])
async def test_while_a_turn_runs_a_housekeeping_call_says_nothing(taken):
    statuses: list[str] = []
    agent = _agent(_Provider(), statuses)
    running = None
    if taken == "main chat":
        agent.turn_running_probe = lambda: True
    elif taken == "side lane":                 # a lane B/C… or a member's chat
        agent._lane_busy = True
    elif taken == "public session":
        agent._public_busy = True
    elif taken == "turn task":                 # accepted, its task not yet marked busy
        running = asyncio.create_task(_never_done())
        agent._public_task = running
    else:
        def _broken():
            raise RuntimeError("no server")
        agent.turn_running_probe = _broken
    try:
        await _topics_call(agent)
    finally:
        if running is not None:
            running.cancel()
    assert statuses == []


async def test_a_finished_turn_task_does_not_count():
    statuses: list[str] = []
    agent = _agent(_Provider(), statuses)
    done = asyncio.create_task(asyncio.sleep(0))
    await done
    agent._public_task = done
    await _topics_call(agent)
    assert statuses == ["ready"]


def test_the_web_server_reports_its_main_chat_taken():
    s = WebServer.__new__(WebServer)
    s._busy, s._active_task = False, None
    assert s._main_turn_running() is False
    s._busy = True                             # a chat turn, a cron job, a Telegram owner turn
    assert s._main_turn_running() is True


# ── a whole web turn, with the last turn's topics still running ─────────


class _FakeWS:
    def __init__(self, lane: str = ""):
        self.closed = False
        self.sent: list[str] = []
        if lane:
            self._lane = lane

    def frames(self) -> list[dict]:
        return [json.loads(d) for d in self.sent]


@pytest.fixture
def web(monkeypatch):
    def _send(ws, data):
        ws.sent.append(data)

    monkeypatch.setattr("captain_claw.web_server.fire_and_forget_send", _send)
    monkeypatch.setattr("captain_claw.web.chat_handler.fire_and_forget_send", _send)

    async def _noop(*a, **k):
        return None

    for target in ("captain_claw.reflections.maybe_auto_reflect",
                   "captain_claw.insights.maybe_extract_insights",
                   "captain_claw.nervous_system.maybe_dream",
                   "captain_claw.conversation_topics.maybe_classify_topics",
                   "captain_claw.intentions_generator.maybe_auto_propose",
                   "captain_claw.lesson_proposals.maybe_propose_lesson",
                   "captain_claw.garbled_reply.is_garbled"):
        monkeypatch.setattr(target, _noop)
    monkeypatch.setattr(get_config().ui, "next_steps", False)

    s = WebServer.__new__(WebServer)
    s._lane_agents, s._lane_locks, s._lane_sockets, s._public_agents = {}, {}, {}, {}
    s._busy, s._active_task, s._orchestrator = False, None, None
    s.clients = set()
    return s


async def _turn_with_topics_finishing_mid_turn(s: WebServer, agent, viewer, lane: str) -> list[dict]:
    """The last turn's topic classification is in flight when the next turn
    starts, and finishes while that turn is still working."""
    from captain_claw.web import chat_handler

    provider = agent.provider
    background = asyncio.create_task(_topics_call(agent))  # left over from the last turn
    await asyncio.sleep(0)

    async def complete(content):
        provider.release.set()          # the classification answers now…
        await background                # …and is done before this turn's answer
        frames_mid_turn.extend(viewer.frames())
        return _REPLY

    frames_mid_turn: list[dict] = []
    agent.complete = complete
    agent.get_runtime_model_details = lambda: {"provider": "stub", "model": "stub"}

    if lane == s.LANE_MAIN:
        s._busy = True                  # handle_chat takes the main chat first
        s._active_task = asyncio.create_task(chat_handler._run_agent(
            s, viewer, agent, "what's on today?", None, lane=lane, no_flow=True))
        await s._active_task
    else:
        agent._lane_busy = True         # handle_chat claims the lane first
        agent._public_task = asyncio.create_task(chat_handler._run_agent(
            s, viewer, agent, "what's on today?", None, lane=lane, no_flow=True))
        await agent._public_task
    for _ in range(5):
        await asyncio.sleep(0)
    assert background.done()
    assert not any(f.get("status") == "ready" for f in frames_mid_turn)
    return viewer.frames()


def _kinds(frames: list[dict]) -> list[str]:
    out = []
    for f in frames:
        if f.get("type") == "chat_message" and f.get("role") == "assistant":
            out.append("reply")
        elif f.get("type") == "status" and f.get("status") == "ready":
            out.append("ready")
    return out


async def test_the_main_chat_ends_its_turn_once_after_the_answer(web):
    s = web
    viewer = _FakeWS()
    s.clients = {viewer}
    agent = _agent(_Provider(held=True))
    # As WebServer._init_agent wires the main agent.
    agent.status_callback = s._status_callback
    agent.ws_broadcast = s._broadcast
    agent.turn_running_probe = s._main_turn_running
    s.agent = agent

    frames = await _turn_with_topics_finishing_mid_turn(s, agent, viewer, s.LANE_MAIN)
    assert _kinds(frames) == ["reply", "ready"]


async def test_a_side_lane_ends_its_turn_once_after_the_answer(web):
    s = web
    viewer = _FakeWS(lane="B")
    s._lane_sockets["B"] = {viewer}
    s.agent = types.SimpleNamespace()       # lane A, not in this turn
    agent = _agent(_Provider(held=True))
    send = s._lane_send("B")
    # As WebServer._build_scoped_agent wires a lane's agent.
    agent.status_callback = lambda status: send({"type": "status", "status": status})
    agent.ws_broadcast = send

    frames = await _turn_with_topics_finishing_mid_turn(s, agent, viewer, "B")
    assert _kinds(frames) == ["reply", "ready"]
