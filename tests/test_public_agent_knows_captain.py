"""A public page's agent knows what it runs on: on a deck whose pages say
"Powered by Captain", Flight Deck signs ``captain`` into a visitor's
assertion, and the visitor's turn is told that the agent runs on Captain, an
open-source platform people can run themselves. Off when the admin hid the
"Powered by Captain" line, and never for members."""

from __future__ import annotations

import pytest

from captain_claw import speaker
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.speaker import CAPTAIN_NOTE, Principal, sign_assertion, verify_assertion

WEB_AUTH = "test-web-auth"
NOW = 1760000010
KW = dict(speaker_id="u-guest", name="Alex", owner="u-owner", owner_name="Olga",
          ref="process:helper:0123456789abcdef", lane="A", conn="c0ffee00c0ffee00", now=NOW - 10)


@pytest.fixture(autouse=True)
def fresh_nonces():
    speaker._NONCES.clear()
    yield
    speaker._NONCES.clear()


def _verify(payload):
    return verify_assertion(sign_assertion(payload, WEB_AUTH), WEB_AUTH, now=NOW)


def test_flight_deck_signs_captain_only_for_a_visitor():
    assert sharing.speaker_payload(kind="public", captain=True, **KW)["captain"] is True
    assert "captain" not in sharing.speaker_payload(kind="public", **KW)
    assert "captain" not in sharing.speaker_payload(captain=True, **KW)  # a member


def test_the_agent_reads_it_only_for_a_visitor():
    assert _verify(sharing.speaker_payload(kind="public", captain=True, **KW)).captain is True
    assert _verify(sharing.speaker_payload(kind="public", **KW)).captain is False
    member = sharing.speaker_payload(**KW)
    member["captain"] = True  # never a member's, whatever is signed
    assert _verify(member).captain is False
    odd = sharing.speaker_payload(kind="public", **KW)
    odd["captain"] = "yes"  # only a real true
    assert _verify(odd).captain is False


def _visitor(ref="process:helper:0123456789abcdef", captain=True):
    return Principal("u-guest", "Alex", "Olga", "A", ref, kind="public", captain=captain)


def test_a_visitors_turn_is_told_what_it_runs_on():
    note = speaker.speaker_mode_note(_visitor())
    assert note == f"{speaker.PUBLIC_MODE_NOTE} {CAPTAIN_NOTE}"
    chat = speaker.speaker_mode_note(_visitor(ref="docker:helper:0123456789abcdef"))
    assert chat == f"{speaker.PUBLIC_MODE_NOTE_CHAT} {CAPTAIN_NOTE}"
    assert "open-source" in CAPTAIN_NOTE and "captain-claw.com" in CAPTAIN_NOTE
    assert "own computer or server" in CAPTAIN_NOTE


def test_not_when_the_deck_hides_powered_by_nor_for_members():
    assert speaker.speaker_mode_note(_visitor(captain=False)) == speaker.PUBLIC_MODE_NOTE
    member = Principal("u-member", "Ana", "Olga", "A", "process:helper:0123456789abcdef")
    assert CAPTAIN_NOTE not in speaker.speaker_mode_note(member)


@pytest.mark.asyncio
async def test_the_deck_follows_its_branding_switch(monkeypatch):
    from captain_claw.flight_deck import agent_sharing_routes, creators

    async def config(on):
        return {"show_powered_by": on}

    monkeypatch.setattr(creators, "deck_config", lambda db: config(True))
    assert await agent_sharing_routes._powered_by(None) is True
    monkeypatch.setattr(creators, "deck_config", lambda db: config(False))
    assert await agent_sharing_routes._powered_by(None) is False
