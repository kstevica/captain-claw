"""A question about the running step, through the doors it comes in by.

``run_watch.ask`` is tested in test_run_watch.py; here: the chat's ``ask``
frame, Telegram, whose turns can be asked about, and what the agent is told.
"""

from __future__ import annotations

import asyncio
import types

import pytest
from test_btw_insert_now import _Server
from test_dropped_results import _call, agent  # noqa: F401 — the fixture

from captain_claw import run_watch
from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult
from captain_claw.web import telegram as tg
from captain_claw.web import ws_handler
from captain_claw.web.ws_handler import handle_ws_message


@pytest.fixture()
def said(monkeypatch):
    """What the model side answers; records what it was asked."""
    box = types.SimpleNamespace(answer=run_watch.Answer("On step 3 of 9.", "Running 5 min"), asked=[], hold=None)

    async def ask(_agent, question=""):
        box.asked.append(question)
        if box.hold is not None:
            await box.hold.wait()
        if isinstance(box.answer, Exception):
            raise box.answer
        return box.answer

    monkeypatch.setattr(run_watch, "ask", ask)
    return box


async def _ask(server, ws=None, **frame):
    await handle_ws_message(server, ws or types.SimpleNamespace(), {"type": "ask", "ask_id": "a1", **frame})
    await asyncio.gather(*list(ws_handler._ASIDE_TASKS))
    return server.sent


# ── the chat's frame ─────────────────────────────────────────────────


async def test_a_question_is_heard_at_once_and_then_answered(said):
    sent = await _ask(_Server(types.SimpleNamespace(), busy=True), content=" how far? ")
    assert [f["verdict"] for f in sent] == ["asking", "answer"]
    assert sent[1] == {"type": "side_answer", "ask_id": "a1", "verdict": "answer", "question": "how far?",
                       "text": "On step 3 of 9.", "measured": "Running 5 min"}


async def test_what_is_not_for_here_is_sent_back(said):
    said.answer = None
    sent = await _ask(_Server(types.SimpleNamespace(), busy=True), content="also add a footer")
    assert [f["verdict"] for f in sent] == ["asking", "later"]


async def test_a_failure_sends_it_back_too(said):
    said.answer = RuntimeError("boom")
    sent = await _ask(_Server(types.SimpleNamespace(), busy=True), content="how far?")
    assert sent[-1]["verdict"] == "later"


async def test_an_answer_later_than_the_turn_is_dropped_for_a_typed_message(said):
    """With the turn over, the chat has sent the message as its own turn."""
    sent = await _ask(_Server(types.SimpleNamespace(), busy=False), content="how far?")
    assert sent[-1]["verdict"] == "later"
    # The button sends no message: its answer still stands.
    sent = await _ask(_Server(types.SimpleNamespace(), busy=False))
    assert sent[-1]["verdict"] == "answer"


async def test_stop_gets_in_while_a_question_is_being_answered(said):
    """The socket is read on: the question is not awaited there."""
    said.hold = asyncio.Event()
    server = _Server(types.SimpleNamespace(), busy=True)
    await asyncio.wait_for(handle_ws_message(
        server, types.SimpleNamespace(), {"type": "ask", "ask_id": "a1", "content": "how far?"}), 1)
    said.hold.set()
    await asyncio.gather(*list(ws_handler._ASIDE_TASKS))
    assert server.sent[-1]["verdict"] == "answer"


async def test_a_visitor_is_not_told_about_the_owners_run(said):
    sent = await _ask(_Server(types.SimpleNamespace(), busy=True),
                      ws=types.SimpleNamespace(_public_session_id="s1"), content="what is it doing?")
    assert [f["verdict"] for f in sent] == ["later"] and said.asked == []


def test_a_member_of_a_shared_agent_cannot_ask():
    """A member's socket takes only the frames listed; and its turns, like a
    visitor's, are not watched at all (run_watch.begin_turn)."""
    from captain_claw.speaker import SPEAKER_FRAME_ALLOWLIST

    assert "ask" not in SPEAKER_FRAME_ALLOWLIST


# ── Telegram ─────────────────────────────────────────────────────────


def _telegram():
    sent: list[tuple[str, int | None]] = []

    class Bridge:
        async def send_message(self, chat_id, text, *, reply_to_message_id=None):
            sent.append((text, reply_to_message_id))

        async def send_chat_action(self, chat_id, action):
            pass

    server = types.SimpleNamespace(_telegram_bridge=Bridge(), _telegram_user_locks={}, _orchestrator=None,
                                   _broadcast=lambda _m: None)
    return server, sent, types.SimpleNamespace(chat_id=7, message_id=42)


def _running(seconds):
    call = run_watch.Call(name="shell", arguments={"command": "make"})
    call.started -= seconds
    return types.SimpleNamespace(_running_calls=[call])


async def test_telegram_answers_a_question_as_a_reply_to_it(said):
    server, sent, message = _telegram()
    assert await tg._tg_answer_aside(server, message, _running(60), "how far?", owner=False) is True
    assert sent == [("On step 3 of 9.\n\n(Running 5 min)", 42)]


async def test_telegram_lets_anything_else_wait_its_turn(said):
    server, sent, message = _telegram()
    said.answer = None
    assert await tg._tg_answer_aside(server, message, _running(60), "also add a footer", owner=False) is False
    assert sent == []
    # Nothing running, or only just: not even asked.
    said.asked.clear()
    assert await tg._tg_answer_aside(server, message, _running(1), "how far?", owner=False) is False
    assert await tg._tg_answer_aside(server, message, types.SimpleNamespace(), "how far?", owner=False) is False
    assert said.asked == []


async def test_a_telegram_turn_is_watched_and_its_reports_stay_out_of_the_answer(monkeypatch):
    from captain_claw import garbled_reply

    async def _no(*_a, **_k):
        return False

    async def _none(*_a, **_k):
        return []

    monkeypatch.delenv("STREAM_NARRATION", raising=False)
    monkeypatch.setattr(garbled_reply, "is_garbled", _no)
    monkeypatch.setattr(tg, "extract_next_steps", _none)
    server, sent, _ = _telegram()
    mirrored: list[dict] = []
    server._broadcast = mirrored.append

    class Agent:
        session = provider = narration_callback = None
        last_usage = total_usage = {}
        watched = None

        async def complete(self, _text):
            self.watched = self._watch_turn
            self.narration_callback("Running the scan.", 0)
            run_watch._say(self, "Still running after 2 min: `scan`.")
            return "Done."

    who = Agent()
    await tg._tg_process_with_typing(server, 7, "scan it", 1, user_agent=who, user_id="u1")
    assert [t for t, _ in sent] == ["Running the scan.", "Still running after 2 min: `scan`.", "Done."]
    assert who.watched is True and who._watch_turn is False
    [reply] = [m["content"] for m in mirrored if m.get("type") == "chat_message" and m.get("role") == "assistant"]
    assert "Still running" not in reply


# ── what the agent reads next ────────────────────────────────────────


class _Slow(Tool):
    name = "slow"
    description = "Takes a while"
    parameters = {"type": "object", "properties": {}}
    fails = False

    def __init__(self, during):
        self.during = during

    async def execute(self, **_):
        self.during()
        if self.fails:
            raise RuntimeError("it broke")
        return ToolResult(success=True, content="finished")


@pytest.mark.parametrize("fails", [False, True])
async def test_the_steps_result_says_what_the_person_was_told(agent, fails):  # noqa: F811
    run_watch.begin_turn(agent, watched=True)
    seen = []

    def during():
        call = run_watch.current(agent)
        seen.append((call.name, call.gated))
        agent._asked_aside.append(("how far?", "On step 3 of 9."))

    tool = _Slow(during)
    tool.fails = fails
    agent.tools = ToolRegistry(base_path=agent.workspace_base_path)
    agent.tools.register(tool)
    await _call(agent, "slow")
    assert seen == [("slow", False)]                       # the guarded call is the watched one
    result = [m for m in agent.session.messages if m.get("role") == "tool"][-1]["content"]
    assert "how far?" in result and "On step 3 of 9." in result
    assert run_watch.current(agent) is None and agent._asked_aside == []
