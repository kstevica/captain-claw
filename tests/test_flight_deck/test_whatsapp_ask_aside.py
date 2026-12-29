"""A WhatsApp message that asks about the running step is answered at once.

A message sent while the agent works used to get "⏳ busy" and wait for the end
of the turn — five minutes, for a question about those five minutes. The bridge
now puts a refused message to the agent as a question first (its ``ask``
frame): answered beside the run, it is done; anything else waits as before.
"""

from __future__ import annotations

import asyncio

import pytest

from captain_claw.flight_deck import glasses_bridge as gb
from captain_claw.flight_deck import whatsapp_bridge as wb

from .test_whatsapp_inbound_files import (  # noqa: F401 — the fixture
    READY,
    WAID,
    _accept,
    _refuse,
    _settle,
    _text,
    _turns,
    bridge,
)


@pytest.fixture(autouse=True)
def _waits(bridge, monkeypatch):  # noqa: F811
    monkeypatch.setattr(wb, "_ASK_HEARD_WAIT", 0.3)
    monkeypatch.setattr(wb, "_ASK_ANSWER_WAIT", 2.0)


def _asks(st):
    return [f for f in st.ch.agent_ws.sent if f.get("type") == "ask"]


async def _until(check):
    for _ in range(60):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it never happened")


async def _say(st, ask, verdict, **more):
    await wb._on_agent_frame(st.ch, wb._agent_state(st.ch), {
        "type": "side_answer", "ask_id": ask["ask_id"], "verdict": verdict, **more})


async def _refused(st, body):
    """The user writes *body* while the agent works; what the agent is asked."""
    n = len(_asks(st))
    await wb._handle_message(WAID, _text(f"wamid.{body[:12]}", body))
    await wb._on_agent_frame(st.ch, wb._agent_state(st.ch), _refuse(_turns(st)[-1]))
    await _until(lambda: len(_asks(st)) > n)
    return _asks(st)[-1]


async def test_a_question_is_answered_and_never_becomes_a_turn(bridge):  # noqa: F811
    ask = await _refused(bridge, "what's happening?")
    assert ask["content"] == "what's happening?"
    await _say(bridge, ask, "asking")
    await _say(bridge, ask, "answer", text="It is on step 3 of 9.", measured="Running 5 min")
    await _settle(bridge, rounds=1)
    assert bridge.texts == ["It is on step 3 of 9.\n\n(Running 5 min)"]      # no "⏳ busy"
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), READY)
    await _settle(bridge, rounds=2)
    assert len(_turns(bridge)) == 1 and not wb._agent_state(bridge.ch).queue


async def test_an_instruction_waits_and_the_user_is_told(bridge):  # noqa: F811
    ask = await _refused(bridge, "also add a footer")
    await _say(bridge, ask, "asking")
    assert bridge.texts == []                                                # not told before it is known
    await _say(bridge, ask, "later")
    await _until(lambda: bridge.texts)
    assert len(bridge.texts) == 1 and bridge.texts[0].startswith("⏳ The agent is busy")
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), READY)
    await _settle(bridge, rounds=3)
    assert [t["content"] for t in _turns(bridge)] == ["also add a footer"] * 2


async def test_a_message_being_asked_is_not_sent_as_a_turn_meanwhile(bridge):  # noqa: F811
    """Answered twice otherwise: beside the run, and by a turn of its own."""
    ask = await _refused(bridge, "is it stuck?")
    await _say(bridge, ask, "asking")
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), READY)
    await asyncio.sleep(0.5)
    assert len(_turns(bridge)) == 1
    await _say(bridge, ask, "answer", text="No, it is computing.")
    await _settle(bridge, rounds=2)
    assert len(_turns(bridge)) == 1 and bridge.texts == ["No, it is computing."]


async def test_a_question_behind_a_waiting_message_is_answered_too(bridge):  # noqa: F811
    """Behind another it is never sent, so never refused."""
    first = await _refused(bridge, "then email the file")
    await _say(bridge, first, "later")
    await _until(lambda: bridge.texts)
    await wb._handle_message(WAID, _text("wamid.second", "how long still?"))
    await _until(lambda: len(_asks(bridge)) == 2)
    second = _asks(bridge)[1]
    await _say(bridge, second, "asking")
    await _say(bridge, second, "answer", text="No way to tell.")
    await _until(lambda: len(bridge.texts) == 2)
    assert bridge.texts[1] == "No way to tell."
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), READY)
    await _settle(bridge, rounds=3)
    assert [t["content"] for t in _turns(bridge)] == ["then email the file"] * 2


async def test_an_agent_that_falls_silent_does_not_lose_the_message(bridge, monkeypatch):  # noqa: F811
    monkeypatch.setattr(wb, "_ASK_ANSWER_WAIT", 0.2)
    ask = await _refused(bridge, "how far are you?")
    await _say(bridge, ask, "asking")                                        # …and then nothing
    await _until(lambda: bridge.texts)
    assert bridge.texts[0].startswith("⏳")
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), READY)
    await _until(lambda: len(_turns(bridge)) == 2)
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), _accept(_turns(bridge)[1]))
    await _settle(bridge, rounds=1)
    await _say(bridge, ask, "answer", text="too late")                       # its turn is on: dropped
    await _settle(bridge, rounds=1)
    assert len(bridge.texts) == 1


async def test_a_message_with_files_is_work_not_a_question(bridge):  # noqa: F811
    await wb._handle_message(WAID, _text("wamid.F1", "look at these"))
    await wb._on_agent_frame(bridge.ch, wb._agent_state(bridge.ch), _refuse(_turns(bridge)[0]))
    [turn] = wb._agent_state(bridge.ch).queue
    assert wb._can_ask(turn)
    for field in ("file_paths", "image_paths"):
        turn.payload[field] = ["/a"]
        assert not wb._can_ask(turn)
        del turn.payload[field]
    turn.payload["content"] = "  "
    assert not wb._can_ask(turn)
    wb._agent_state(bridge.ch).worker.cancel()


async def test_the_agents_answer_passes_through_the_channel_but_is_not_replayed(monkeypatch):
    got = []

    async def _broadcast(_ch, payload):
        got.append(payload)

    monkeypatch.setattr(gb, "_broadcast", _broadcast)
    await gb._forward_agent_msg(gb._ChannelState(channel_id="x"), {
        "type": "side_answer", "ask_id": "a1", "verdict": "answer", "text": "On step 3.", "measured": "Running"})
    assert got[0]["type"] == "side_answer" and got[0]["ask_id"] == "a1" and got[0]["text"] == "On step 3."
    assert "side_answer" in gb._NO_BACKFILL_TYPES
