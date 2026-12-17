"""The line under a reply that says what was done on the person's Mac, and the
folded line over a turn's activity: run in Node like test_shared_agent_ui.py.

* only tool calls are steps: a turn that did nothing never reads "worked
  through 4 steps";
* a receipt survives a replay and a malformed one is left out.
"""

from __future__ import annotations

from pathlib import Path

from captain_claw import mac_ledger
from captain_claw.session import Session
from captain_claw.web.ws_handler import _build_replay_batch
from test_flight_deck.test_shared_agent_ui import _lift, pytestmark  # noqa: F401

_LINE = Path(__file__).resolve().parents[2] / "flight-deck" / "src" / "utils" / "activityLine.ts"


def test_only_tool_calls_are_steps():
    out = _lift([(_LINE, ["activityLine"])], """
      out = [activityLine('Scout', 4, false), activityLine('Scout', 1, true),
             activityLine('Scout', 0, false), activityLine('Scout', 0, true)];
    """)
    assert out == ["Scout worked through 4 steps", "Scout is on it · 1 step so far",
                   "Scout wrote along the way · no steps recorded", "Scout is on it"]


def test_a_receipt_is_read_or_left_out():
    out = _lift([(_LINE, ["macReceipt"])], """
      out = [macReceipt({text: ' On your Mac: 2 actions ', acted: 2}), macReceipt({acted: 2}) ?? null,
             macReceipt('x') ?? null, macReceipt(undefined) ?? null];
    """)
    assert out == [{"text": "On your Mac: 2 actions", "acted": 2}, None, None, None]


def test_the_receipt_comes_back_with_a_replayed_reply():
    session = Session(id="s", name="s")
    session.add_message("assistant", "The sheet is in.", origin="model")
    session.messages[-1]["mac_receipt"] = {"text": mac_ledger.NOTHING, "acted": 0}
    session.add_message("assistant", "Hello.", origin="model")
    first, second = [p for p in _build_replay_batch(session) if p["type"] == "chat_message"]
    assert first["mac"] == {"text": mac_ledger.NOTHING, "acted": 0} and "mac" not in second
