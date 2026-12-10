"""A visitor's check-in, on the agent (checkin_turn.py).

* **Signed**: only a public page's visitor's socket can be a check-in —
  never a member's, never their AI agent's.
* **The socket**: no replay of their chat, no live frames of it, nothing but
  its context and one question; exactly one turn end.
* **What it reads**: that visitor's conversations only, never a scratch
  session, never another visitor's.
* **Keeps nothing**: a scratch session deleted after, their own conversation
  untouched, only reading tools.
* **Shown as a check-in** when their chat replays.
"""

# ruff: noqa: F811 — the fixtures come from test_speaker_ws
from __future__ import annotations

import asyncio
import base64
import json
import secrets
import types

import aiohttp.web
import pytest
from test_speaker_ws import (  # noqa: F401 — fixtures
    WEB_AUTH,
    FakeWS,
    agent_config,
    fresh_nonces,
    isolated_home,
    make_header,
    quiet_background,
    server,
    sm,
    sync_sends,
    wait_for,
)

from captain_claw import checkin_turn as ct
from captain_claw import speaker
from captain_claw.speaker import Principal, sign_assertion, verify_assertion
from captain_claw.web.ws_handler import _build_replay_batch, ws_handler

REF = "process:helper:0123456789abcdef"
ANA = Principal("u-ana", "Ana", "Olga", "A", REF, kind=speaker.PUBLIC_KIND, checkin=True)


# ── Signed ───────────────────────────────────────────────────────────────


def _verified(**over):
    return verify_assertion(make_header(**over), WEB_AUTH)


def test_only_a_visitors_socket_can_be_a_check_in():
    assert _verified(kind="public", checkin=True).checkin is True
    assert _verified(kind="public").checkin is False
    assert _verified(checkin=True).checkin is False                         # a member: never
    assert _verified(kind="public", via="agent", via_name="Bot", checkin=True).checkin is False
    assert _verified(kind="public", checkin="yes").checkin is False         # only a real true


def test_the_flag_is_signed():
    # Added to a visitor's payload after signing, it breaks the signature.
    head, body, sig = make_header(kind="public").split(".")
    payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    payload["checkin"] = True
    forged = sign_assertion(payload, "another-agents-token").split(".")[1]
    with pytest.raises(speaker.SpeakerAuthError):
        verify_assertion(f"{head}.{forged}.{sig}", WEB_AUTH)


# ── Only reading ─────────────────────────────────────────────────────────


def test_a_check_in_only_reads():
    agent = types.SimpleNamespace(**{ct.ATTR: True})
    for name, args in (("read", {}), ("glob", {}), ("web_search", {}), ("web_fetch", {}),
                       ("datastore", {"action": "query"}), ("knowledge", {"action": "search"})):
        assert ct.tool_block(name, args, agent) is None, name
    for name, args in (("write", {}), ("edit", {}), ("shell", {}), ("send_mail", {}),
                       ("datastore", {"action": "insert"}), ("todo", {"action": "add"}),
                       ("visitor_schedule", {"action": "create"}), ("apps", {}), ("docx", {"action": "write"})):
        assert ct.tool_block(name, args, agent), name
    # Not a check-in: nothing of this applies.
    assert ct.tool_block("write", {}, types.SimpleNamespace()) is None
    assert ct.tool_block("write", {}, None) is None


async def test_the_registry_refuses_what_a_check_in_may_not_run():
    from captain_claw.exceptions import ToolBlockedError
    from captain_claw.tools.registry import Tool, ToolRegistry, ToolResult

    class Writer(Tool):
        name = "write"
        description = "write"
        parameters = {"type": "object", "properties": {}, "required": []}
        ran = False

        async def execute(self, **kwargs):
            Writer.ran = True
            return ToolResult(success=True)

    registry = ToolRegistry()
    registry.register(Writer())
    # A visitor may write files (their own) — but not in a check-in.
    assert "write" in speaker.allowed_tools(ANA)
    agent = types.SimpleNamespace(_speaker_scoped=True, _speaker_principal=ANA, **{ct.ATTR: True})
    tok = speaker.bind(ANA)
    try:
        with pytest.raises(ToolBlockedError) as refused:
            await registry.execute("write", {"path": "notes.txt", "content": "y", "_agent": agent})
    finally:
        speaker.reset(tok)
    assert "check-in" in str(refused.value) and Writer.ran is False


def test_keeps_nothing_while_it_runs():
    agent = types.SimpleNamespace()
    assert not ct.keeps_nothing(agent)
    setattr(agent, ct.ATTR, True)
    assert ct.keeps_nothing(agent)


# ── What it reads ────────────────────────────────────────────────────────


def _msgs() -> list[dict]:
    return [
        {"role": "user", "content": "I'll ask the landlord about the deposit tomorrow.", "origin": "human",
         "timestamp": "2026-06-01T10:00:00+00:00"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "read"}}],
         "origin": "model"},
        {"role": "tool", "content": "SECRET TOOL OUTPUT", "tool_name": "read"},
        {"role": "assistant", "content": "Good idea — ask for it in writing.", "origin": "model"},
        {"role": "user", "content": "[automated] reminder", "origin": "automated"},
        {"role": "assistant", "content": "Any news on the deposit?", "origin": "model",
         "checkin": {"kind": "question"}},
    ]


def test_their_conversation_as_they_saw_it():
    lines = ct.transcript_lines(_msgs(), limit=30, chars=900)
    assert lines == [
        "[2026-06-01 10:00 UTC] Visitor: I'll ask the landlord about the deposit tomorrow.",
        "You: Good idea — ask for it in writing.",
        "You (check-in): Any news on the deposit?",
    ]
    assert not any("SECRET" in line or "reminder" in line for line in lines)
    assert len(ct.transcript_lines(_msgs(), limit=1, chars=900)) == 1
    assert ct.transcript_lines([{"role": "user", "content": "x" * 50, "origin": "human"}],
                               limit=5, chars=10)[0].endswith("…")


async def test_it_reads_only_that_visitors_conversations(server, sm):
    mine = await sm.create_session("a", metadata={"speaker_id": "u-ana"})
    mine.add_message("user", "My earlier question about ferries.", origin="human")
    await sm.save_session(mine)
    current = await sm.create_session("b", metadata={"speaker_id": "u-ana"})
    current.add_message("user", "Now about the flat.", origin="human")
    theirs = await sm.create_session("c", metadata={"speaker_id": "u-ben"})
    theirs.add_message("user", "BEN'S PRIVATE WORDS", origin="human")
    await sm.save_session(theirs)
    scratch = await sm.create_session("d", metadata={"speaker_id": "u-ana", "checkin_scratch": True})
    scratch.add_message("user", "SCRATCH PROMPT", origin="human")
    await sm.save_session(scratch)
    # Their list names another's session too (a damaged map): never read.
    await sm.set_app_state(server._speaker_sessions_key("u-ana"),
                           json.dumps([mine.id, current.id, theirs.id, scratch.id]))
    text = await ct.visitor_context(server, ANA, current)
    assert "Now about the flat." in text and "My earlier question about ferries." in text
    assert "BEN'S" not in text and "SCRATCH" not in text
    # Another visitor's session handed in as theirs now: not read either.
    assert "BEN'S" not in await ct.visitor_context(server, ANA, theirs)


def test_their_local_time_from_the_frame():
    assert ct.local_time(json.dumps({"checkin": True, "local_time": "Monday 12:00"})) == "Monday 12:00"
    assert ct.local_time("not json") == "" and ct.local_time(json.dumps({"local_time": 5})) == ""
    assert "Their local time now: Monday 12:00." in ct.build_prompt("ctx", "Monday 12:00")


# ── The socket ───────────────────────────────────────────────────────────


async def _checkin_socket(server, monkeypatch, sub="u-ana"):
    ws = FakeWS()
    header = make_header(sub=sub, kind="public", checkin=True)
    monkeypatch.setattr(aiohttp.web, "WebSocketResponse", lambda *a, **k: ws)
    request = types.SimpleNamespace(headers={"X-FD-Speaker": header}, query={}, cookies={})
    ws.task = asyncio.create_task(ws_handler(server, request))
    server.test_sockets.append(ws)
    await wait_for(lambda: ws.closed or ws.of_type("replay_done"))
    return ws


async def _seed(server, sub="u-ana") -> object:
    """Their instance, with something in their chat."""
    home = await server._get_speaker_agent(Principal(sub, "Ana", "Olga", "A", REF, kind=speaker.PUBLIC_KIND))
    home.session.add_message("user", "I'll ask the landlord about the deposit tomorrow.", origin="human")
    return home


async def test_no_replay_no_live_frames_and_one_answer(server, sm, monkeypatch):
    home = await _seed(server)
    asked = []

    async def ask(agent, principal, grant, prompt):
        asked.append((agent, principal, prompt, home._lane_busy))
        return "  QUESTION: Did the landlord answer?  "

    monkeypatch.setattr(ct, "_ask", ask)
    ws = await _checkin_socket(server, monkeypatch)
    assert not ws.of_type("replay_batch")                       # their chat isn't replayed to it
    assert ws not in server._speaker_sockets.get(("u-ana", "A"), set())
    before = [dict(m) for m in home.session.messages]
    tid = secrets.token_hex(8)
    ws.feed({"type": "chat", "content": json.dumps({"checkin": True, "local_time": "Monday 12:00"}),
             "_fd_turn": tid})
    await wait_for(lambda: ws.turn_ends(tid) >= 1)
    await asyncio.sleep(0.05)
    assert ws.turn_ends(tid) == 1
    answers = [f for f in ws.of_type("chat_message") if f.get("role") == "assistant"]
    assert [a["content"] for a in answers] == ["QUESTION: Did the landlord answer?"]
    ((helper, principal, prompt, held),) = asked
    assert held is True                                         # no turn of theirs meanwhile
    assert helper is not home and principal.speaker_id == "u-ana" and principal.checkin
    assert "landlord" in prompt and "Their local time now: Monday 12:00." in prompt
    # Nothing kept: their conversation as it was, the scratch session gone, the hold released.
    assert home.session.messages == before and home._lane_busy is False
    assert not [s for s in await sm.list_sessions(limit=200)
                if (getattr(s, "metadata", None) or {}).get("checkin_scratch")]


async def test_a_turn_of_theirs_under_way_is_never_interrupted(server, monkeypatch):
    home = await _seed(server)
    home._lane_busy = True

    async def ask(*a):
        raise AssertionError("never asked while their turn runs")

    monkeypatch.setattr(ct, "_ask", ask)
    ws = await _checkin_socket(server, monkeypatch)
    tid = secrets.token_hex(8)
    ws.feed({"type": "chat", "content": "{}", "_fd_turn": tid})
    await wait_for(lambda: ws.turn_ends(tid) >= 1)
    assert [f.get("code") for f in ws.of_type("error")] == ["busy"]
    assert home._lane_busy is True                              # still theirs


async def test_nothing_to_read_is_nothing_to_say(server, monkeypatch):
    async def ask(*a):
        raise AssertionError("nothing to read: never asked")

    monkeypatch.setattr(ct, "_ask", ask)
    ws = await _checkin_socket(server, monkeypatch, sub="u-new")
    tid = secrets.token_hex(8)
    ws.feed({"type": "chat", "content": "{}", "_fd_turn": tid})
    await wait_for(lambda: ws.turn_ends(tid) >= 1)
    answers = [f["content"] for f in ws.of_type("chat_message") if f.get("role") == "assistant"]
    assert answers == [ct.NOTHING]


async def test_only_its_context_and_one_question(server, monkeypatch):
    ws = await _checkin_socket(server, monkeypatch)
    for frame in ({"type": "cancel"}, {"type": "approval_response", "id": "x", "approved": True},
                  {"type": "set_playbook", "playbook": "x"}):
        ws.feed(frame)
    await wait_for(lambda: len(ws.of_type("error")) >= 3)
    assert {f.get("code") for f in ws.of_type("error")} == {"not_allowed"}


# ── Shown as a check-in ──────────────────────────────────────────────────


def test_a_replayed_check_in_carries_its_mark():
    session = types.SimpleNamespace(messages=[
        {"role": "user", "content": "hi", "origin": "human", "message_id": "m1"},
        {"role": "assistant", "content": "Any news on the deposit?", "origin": "model",
         "checkin": {"kind": "question"}, "message_id": "m2"},
        {"role": "assistant", "content": "A plain reply.", "origin": "model", "message_id": "m3"},
    ], id="s1", metadata={})
    batch = _build_replay_batch(session)
    marked = [m for m in batch if m.get("checkin")]
    assert [(m["content"], m["checkin"], m["id"]) for m in marked] == [
        ("Any news on the deposit?", {"kind": "question"}, "m2")]
