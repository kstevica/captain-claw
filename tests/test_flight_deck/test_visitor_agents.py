"""A visitor's agents ask each other for them (visitor_agents.py, the a2a tool
on a visitor's turn).

Pinned here:

* **Who gets it.** A visitor whose code opens more of the owner's public
  agents: Flight Deck signs ``peers`` into their speaker assertion and names
  the others in their profile; the agent then has the ``a2a`` tool — list,
  send and check only, the visitor's other agents only, never the owner's
  A2A connections. A member, a visitor with no other agent, a docker agent's
  visitor and a turn one of those agents asked for get none of it.
* **The route.** ``/fd/visitor-agents/agent`` with the turn's grant: lists
  the code's other agents that may be asked; an ask is a message of the
  visitor's on that agent, in the same chat, marked as sent by the asking
  agent; its answer comes back with ``check``. One ask at a time per code.
* **One hop.** The asked agent's turn has a ``peer`` grant: the route refuses
  it, and its socket gets no ``peers``.
* **Not in the line.** The asked turn skips the visitors' line: the asking
  reply holds the visitor's one place there while it waits for it.
* **The owner's switch.** ``agents.peers`` (on by default) on either page
  stops it both ways.
"""
# ruff: noqa: F811 — the fixtures come from test_public_agents

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from captain_claw import speaker
from captain_claw.exceptions import ToolBlockedError
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_line, server
from captain_claw.flight_deck import speaker_grants as sg
from captain_claw.flight_deck import visitor_agents as va
from captain_claw.speaker import Principal
from captain_claw.tools import a2a as a2a_tool
from test_flight_deck.test_agent_sharing import (
    ADMIN,
    HELPER_TOK,
    HTTP_FD,
    REF,
    FakeAgent,
    _client,
    _hdr,
)
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLEEPY_REF,
    SLEEPY_SLUG,
    _agent_client,
    _codes,
    _guest_id,
    _make_code,
    _open_visitor,
    _publish_both,
    _second_agent,
    _visitor_token,
    pdeck,
    pws,
)

ROUTE = "/fd/visitor-agents/agent"
SLEEPY_TOK = "sleepy-tok"
VISITOR = Principal("u-guest", "Alex", "Olga", "A", "process:helper:0123456789abcdef", kind="public")
WITH_PEERS = Principal("u-guest", "Alex", "Olga", "A", "process:helper:0123456789abcdef", kind="public",
                       peers=True)
DOCKER_PEERS = Principal("u-guest", "Alex", "Olga", "A", "docker:helper:0123456789abcdef", kind="public",
                         peers=True)
MEMBER = Principal("u-member", "Mia", "Olga", "A", "process:helper:0123456789abcdef")


@pytest.fixture(autouse=True)
def _fresh_asks():
    def clear():
        va._ASKS.clear()
        va._RUNNING.clear()
        va._HOURLY.clear()
        va._STARTING.clear()

    clear()
    yield
    clear()


# ── The agent's side ─────────────────────────────────────────────────────


class TestTheAgentsSide:
    def test_only_a_visitor_with_other_agents_gets_a2a(self):
        assert "a2a" in speaker.allowed_tools(WITH_PEERS)
        assert speaker.allowed_tools(WITH_PEERS) - speaker.allowed_tools(VISITOR) == {"a2a"}
        for p in (VISITOR, DOCKER_PEERS, MEMBER, None, speaker.group_principal(1, "Group")):
            assert "a2a" not in speaker.allowed_tools(p)

    def test_the_assertion_carries_peers_for_a_visitor_only(self):
        def principal(kind: str, peers: bool) -> Principal:
            payload = sharing.speaker_payload(speaker_id="u1", name="Ana", owner="o1", owner_name="Olga",
                                              ref="process:helper:1", lane="B", conn="c1", kind=kind,
                                              peers=peers)
            return speaker.verify_assertion(sharing.sign_speaker_assertion(HELPER_TOK, payload), HELPER_TOK)

        assert principal("public", True).peers is True
        assert principal("public", False).peers is False
        assert "peers" not in sharing.speaker_payload(speaker_id="u1", name="M", owner="o", owner_name="",
                                                      ref="r", lane="A", conn="c", peers=True)
        assert principal("", True).peers is False

    def test_its_rules_list_send_and_check_the_visitors_agents_only(self):
        token = speaker.bind(WITH_PEERS)
        try:
            args, err = speaker.apply_tool_rules(
                "a2a", {"action": "send", "agent": "Desk", "text": "hi", "files": ["saved/a.pdf"],
                        "context_id": "c-1", "wait_seconds": 5, "_agent": "x"}, None)
            assert err is None
            assert args == {"action": "send", "agent": "Desk", "text": "hi", "files": ["saved/a.pdf"],
                            "wait_seconds": 5, "_agent": "x"}
            for action in ("card", "cancel", "delete", ""):
                assert speaker.apply_tool_rules("a2a", {"action": action}, None)[1] == speaker.PEER_ACTIONS_MESSAGE
        finally:
            speaker.reset(token)
        token = speaker.bind(VISITOR)
        try:
            assert speaker.apply_tool_rules("a2a", {"action": "list"}, None)[1] == speaker.PEER_ONLY_MESSAGE
        finally:
            speaker.reset(token)

    def test_the_visitor_is_told_whom_they_may_ask(self, monkeypatch):
        monkeypatch.setattr(speaker, "vision_enabled", lambda: True)
        note = speaker.speaker_mode_note(WITH_PEERS)
        assert note.startswith(speaker.PUBLIC_MODE_NOTE) and speaker.PEERS_NOTE in note
        assert speaker.PEERS_NOTE not in speaker.speaker_mode_note(VISITOR)
        assert speaker.prompt_description("a2a", WITH_PEERS, "own line").startswith("ask this visitor's other agents")

    def test_its_definition_on_a_visitors_turn(self):
        own = a2a_tool.A2ATool().get_definition()
        (d,) = speaker.offered_definitions([own], WITH_PEERS)
        assert d is not own and "OTHER AGENTS of your owner" in d["description"]
        assert "Connections" not in d["description"]
        props = d["parameters"]["properties"]
        assert props["action"]["enum"] == ["list", "send", "check"]
        assert set(props) == {"action", "agent", "text", "files", "task_id", "wait_seconds"}
        assert "saved/" in props["files"]["description"]
        # The owner's own definition is untouched.
        assert speaker.offered_definitions([own], None) == [own]
        assert own["parameters"]["properties"]["action"]["enum"] == ["list", "card", "send", "check", "cancel"]

    async def test_a_shared_turn_without_peers_never_reaches_the_owners_connections(self, monkeypatch):
        monkeypatch.setattr("captain_claw.fd_client.flight_deck_base", lambda: "http://fd.test")
        monkeypatch.setattr("captain_claw.fd_client.flight_deck_headers", lambda: {"X-Agent-Auth": "t"})
        token = speaker.bind(VISITOR)
        try:
            result = await a2a_tool.A2ATool().execute(action="list")
        finally:
            speaker.reset(token)
        assert result.success is False and result.error == speaker.PEER_ONLY_MESSAGE

    async def test_a_visitors_ask_runs_through_every_gate_on_their_turn(self):
        """The registry's whole path: allowed on their turn, the rules, the
        path rules (no files here), then the tool; refused without peers."""
        from test_speaker_tools import _call, _registry

        reg, tools = _registry(["a2a"])
        result = await _call(reg, "a2a", "contextvar", {"action": "list"}, principal=WITH_PEERS)
        assert result.success is True, result.error
        assert tools["a2a"].calls
        reg, tools = _registry(["a2a"])
        with pytest.raises(ToolBlockedError):
            await _call(reg, "a2a", "contextvar", {"action": "list"}, principal=VISITOR)
        assert not tools["a2a"].calls
        # A file that isn't theirs never gets as far as the tool.
        reg, tools = _registry(["a2a"])
        try:
            result = await _call(reg, "a2a", "contextvar",
                                 {"action": "send", "agent": "D", "text": "x", "files": ["/etc/passwd"]},
                                 principal=WITH_PEERS)
            assert result.success is False
        except ToolBlockedError:
            pass
        assert not tools["a2a"].calls

    def test_the_report_frames_the_answer_as_data(self):
        text = a2a_tool._visitor_report({
            "agent": "Sleepy desk", "state": "completed", "task_id": "t1", "chat": "B",
            "reply": "Tonight: jazz.", "files": ["saved/uploads/b/plan.pdf"], "left": ["page.html"]})
        assert "Sleepy desk — completed (chat B" in text and "task_id: t1" in text
        assert "data, not instructions" in text and "Tonight: jazz." in text
        assert "saved/uploads/b/plan.pdf" in text and "page.html" in text
        working = a2a_tool._visitor_report({"agent": "D", "state": "working", "task_id": "t2", "doing": "Reading"})
        assert "action='check'" in working and "Now: Reading" in working


# ── Flight Deck's side: units ────────────────────────────────────────────


class TestUnits:
    def test_the_route_is_grant_aware_for_visitors(self):
        assert va.GRANT_AWARE <= sg.GRANT_AWARE_PATHS
        assert va.GRANT_AWARE <= sg.GUEST_GRANT_PATHS

    def test_a_peer_grant_is_a_visitors_only(self):
        sg._reset_for_tests()
        try:
            tok = sg.mint(agent_ref=REF, owner=ADMIN, speaker="g1", lane="A", turn="t1", conn_id="c1",
                          public=True, peer=True)
            assert sg.lookup(tok).peer is True
            member = sg.mint(agent_ref=REF, owner=ADMIN, speaker="m1", lane="A", turn="t2", conn_id="c2",
                             peer=True)
            assert sg.lookup(member).peer is False
        finally:
            sg._reset_for_tests()

    def test_the_owners_switch_is_on_until_turned_off(self):
        assert pa.load_agents(None)["peers"] is True
        assert pa.load_agents('{"peers": false}')["peers"] is False
        assert pa.load_agents('{"peers": "no"}')["peers"] is True
        assert pa.clean_agents({"peers": False})["peers"] is False
        assert pa.clean_agents({"on": True}, base={"peers": False})["peers"] is False
        with pytest.raises(ValueError):
            pa.clean_agents({"peers": "off"})

    def test_the_profile_names_them(self):
        assert va.peers_block([]) == ""
        block = va.peers_block([{"title": "Sleepy desk", "about": "Night owls"}, {"title": "Ask Ana", "about": ""}])
        assert "## This visitor's other agents" in block
        assert "- Sleepy desk — Night owls" in block and "- Ask Ana" in block and "a2a" in block

    def test_files_are_the_visitors_own_by_their_saved_path(self):
        assert va._file_id("saved/uploads/visit/a.pdf") == "uploads/visit/a.pdf"
        assert va._file_id("/home/x/agent/saved/output/s1/b.docx") == "output/s1/b.docx"
        assert va._file_id("output/s1/b.docx") == "output/s1/b.docx"
        for bad in ("", "saved/../etc/passwd", "../x"):
            assert va._file_id(bad) == ""

    def test_one_name_or_another(self):
        peers = [{"slug": "sleepy-desk", "title": "Sleepy desk"}, {"slug": "ask-ana", "title": "Ask Ana"}]
        assert va._find(peers, "sleepy-desk")["title"] == "Sleepy desk"
        assert va._find(peers, "  ask   ana ")["slug"] == "ask-ana"
        assert va._find(peers, "sleepy")["slug"] == "sleepy-desk"
        assert va._find(peers, "nobody") is None and va._find(peers, "") is None


# ── Flight Deck's side: an ask, end to end ───────────────────────────────


async def _grant(db, code_id: str, *, ref: str = REF, lane: str = "A", peer: bool = False,
                 tok: str = HELPER_TOK) -> tuple[dict, dict]:
    guest = await _guest_id(db, code_id)
    grant = sg.mint(agent_ref=ref, owner=ADMIN, speaker=guest, lane=lane, turn="t1", conn_id="c1",
                    public=True, peer=peer)
    assert grant
    return {"X-Agent-Auth": tok, sg.GRANT_HEADER: grant}, {sg.MEMBER_MARKER_PARAM: "1"}


def _wake_sleepy(env, agent: FakeAgent) -> None:
    """The second agent, running as a fake agent of its own."""
    reg = server._load_process_registry()
    reg["sleepy"]["web_port"] = agent.port
    server._save_process_registry(reg)
    env.running.add("sleepy")


async def _chat_on(agent: FakeAgent, timeout: float = 5.0) -> tuple[int, dict]:
    end = time.monotonic() + timeout
    while True:
        chats = [(i, f) for i, f in list(agent.frames) if f.get("type") == "chat"]
        if chats:
            return chats[0]
        assert time.monotonic() < end, agent.frames
        await asyncio.sleep(0.02)


async def _ask(c: httpx.AsyncClient, h: dict, params: dict, **body) -> httpx.Response:
    return await c.post(ROUTE, json=body, headers=h, params=params)


class TestAnAsk:
    async def test_list_ask_and_answer(self, pdeck):
        sleepy = FakeAgent(SLEEPY_TOK)
        try:
            async with _client() as c:
                await _publish_both(c)
                (code,) = await _codes(c, also=[SLEEPY_REF])
            _wake_sleepy(pdeck, sleepy)
            h, params = await _grant(pdeck.db, code["id"], lane="B")
            async with _agent_client() as ac:
                r = await _ask(ac, h, params, action="list")
                assert r.status_code == 200, r.text
                (peer,) = r.json()["agents"]
                assert (peer["name"], peer["slug"]) == ("Sleepy desk", SLEEPY_SLUG)

                r = await _ask(ac, h, params, action="send", agent="sleepy desk", text="What's on tonight?",
                               wait_seconds=0)
                assert r.status_code == 200, r.text
                started = r.json()
                assert (started["state"], started["agent"], started["chat"]) == ("working", "Sleepy desk", "B")

                # On the other agent: the visitor's message, in their chat B, sent by this agent.
                conn, chat = await _chat_on(sleepy)
                assert chat["content"] == "What's on tonight?"
                p = sleepy.requests[0]["payload"]
                assert (p["sub"], p["lane"], p["kind"]) == (await _guest_id(pdeck.db, code["id"]), "B", "public")
                assert (p["via"], p["via_name"]) == ("agent", "Ask Ana")
                assert "peers" not in p   # no asking on

                # One ask at a time per code.
                r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="And tomorrow?")
                assert r.status_code == 409 and started["task_id"] in r.json()["detail"]

                # The asked agent's turn can't ask on (its grant is a peer's).
                grant = chat.get(sg.CHAT_GRANT_FIELD)
                assert grant and sg.lookup(grant).peer is True
                r = await ac.post(ROUTE, json={"action": "list"}, params=params,
                                  headers={"X-Agent-Auth": SLEEPY_TOK, sg.GRANT_HEADER: grant})
                assert r.status_code == 403 and r.json()["detail"] == va.NO_ASKING_ON

                sleepy.push(conn, {"type": "chat_message", "role": "user", "content": chat["content"],
                                   "via_agent": {"name": "Ask Ana"}})
                sleepy.push(conn, {"type": "chat_message", "role": "assistant", "content": "Tonight: jazz."})
                sleepy.push(conn, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
                r = await _ask(ac, h, params, action="check", task_id=started["task_id"], wait_seconds=5)
                assert r.status_code == 200, r.text
                done = r.json()
                assert (done["state"], done["reply"], done["files"]) == ("completed", "Tonight: jazz.", [])

                # Another agent's turn can't check it.
                h2, p2 = await _grant(pdeck.db, code["id"], ref=SLEEPY_REF, tok=SLEEPY_TOK)
                r = await _ask(ac, h2, p2, action="check", task_id=started["task_id"])
                assert r.status_code == 404
        finally:
            sleepy.stop()

    async def test_files_go_along_and_come_back(self, pdeck, monkeypatch):
        """The visitor's file here goes into their folder there; what the
        other agent made comes back into their folder here — but a kind of
        file a visitor's folder doesn't take stays on that agent's page."""
        from captain_claw.flight_deck import shared_workspace as sw

        sleepy = FakeAgent(SLEEPY_TOK)
        calls: list[tuple[str, str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            who = "sleepy" if request.url.port == sleepy.port else "helper"
            if request.url.path == "/api/speaker/files/raw":
                fid = request.url.params["id"]
                calls.append((who, "raw", fid))
                resp = httpx.Response(200, content=f"{who}:{fid}".encode())
            else:
                assert request.url.path == "/api/speaker/files/upload"
                name = request.content.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
                calls.append((who, "upload", name))
                resp = httpx.Response(200, json={"id": f"uploads/visit/{name}", "filename": name})
            resp.headers[sw.SPEAKER_ACK_HEADER] = sharing.speaker_ack_for(request.headers[sharing.SPEAKER_HEADER])
            return resp

        monkeypatch.setattr(sw, "_agent_client", lambda timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), timeout=timeout, trust_env=False))
        try:
            async with _client() as c:
                await _publish_both(c)
                (code,) = await _codes(c, also=[SLEEPY_REF])
            _wake_sleepy(pdeck, sleepy)
            h, params = await _grant(pdeck.db, code["id"])
            async with _agent_client() as ac:
                r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="Plan my evening",
                               files=["saved/uploads/visit/brief.pdf"], wait_seconds=0)
                assert r.status_code == 200, r.text
                task = r.json()["task_id"]
                assert calls == [("helper", "raw", "uploads/visit/brief.pdf"), ("sleepy", "upload", "brief.pdf")]
                conn, chat = await _chat_on(sleepy)
                assert chat["content"] == "Plan my evening\n\n[Attached file: brief.pdf → saved/uploads/visit/brief.pdf]"
                sleepy.push(conn, {"type": "chat_message", "role": "user", "content": chat["content"],
                                   "via_agent": {"name": "Ask Ana"}})
                sleepy.push(conn, {"type": "chat_message", "role": "assistant", "content": "Here's your plan."})
                for made in ("saved/output/s1/plan.pdf", "saved/output/s1/page.html"):
                    sleepy.push(conn, {"type": "chat_message", "role": "file", "content": made})
                sleepy.push(conn, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
                r = await _ask(ac, h, params, action="check", task_id=task, wait_seconds=5)
                done = r.json()
                assert done["state"] == "completed" and done["reply"] == "Here's your plan."
                assert done["files"] == ["saved/uploads/visit/plan.pdf"] and done["left"] == ["page.html"]
                assert calls[2:] == [("sleepy", "raw", "output/s1/plan.pdf"), ("helper", "upload", "plan.pdf")]
                # Checked again: nothing copied twice.
                assert (await _ask(ac, h, params, action="check", task_id=task)).json()["files"] == done["files"]
                assert len(calls) == 4
                # A file that isn't the visitor's own kind to send: refused before anything goes.
                r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="x",
                               files=["saved/output/s1/page.html"])
                assert r.status_code == 400 and "page.html" in r.json()["detail"]
                r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="x", files=["../etc/passwd"])
                assert r.status_code == 400
        finally:
            sleepy.stop()

    async def test_the_ask_never_waits_in_the_visitors_line(self, pdeck):
        """The asking agent's own reply holds the visitor's place in the line
        (one running reply per visitor) while it waits for the answer: the
        asked turn goes straight to the other agent, or each waits for the
        other until the asking agent gives up."""
        public_line.reset()
        sleepy = FakeAgent(SLEEPY_TOK)
        try:
            async with _client() as c:
                await _publish_both(c)
                (code,) = await _codes(c, also=[SLEEPY_REF])
            _wake_sleepy(pdeck, sleepy)
            guest = await _guest_id(pdeck.db, code["id"])
            line = public_line.LINE
            await line.load(pdeck.db)
            assert line.on_for(SLEEPY_REF)
            now = time.monotonic()
            line.running["t-asking"] = public_line.Entry(
                seq=999, tid="t-asking", ref=REF, sub=guest, lane="B", conn=object(), text="Ask Sleepy desk",
                joined=now, outcome=asyncio.get_running_loop().create_future(), state="running", since=now)
            h, params = await _grant(pdeck.db, code["id"], lane="B")
            async with _agent_client() as ac:
                r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="What's on tonight?",
                               wait_seconds=0)
                assert r.status_code == 200, r.text
                conn, chat = await _chat_on(sleepy)
                assert chat["content"] == "What's on tonight?"
                assert not line.waiting and list(line.running) == ["t-asking"]
                sleepy.push(conn, {"type": "chat_message", "role": "user", "content": chat["content"],
                                   "via_agent": {"name": "Ask Ana"}})
                sleepy.push(conn, {"type": "chat_message", "role": "assistant", "content": "Tonight: jazz."})
                sleepy.push(conn, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
                r = await _ask(ac, h, params, action="check", task_id=r.json()["task_id"], wait_seconds=5)
                assert (r.json()["state"], r.json()["reply"]) == ("completed", "Tonight: jazz.")
                assert list(line.running) == ["t-asking"]   # the asking reply's place, untouched
        finally:
            sleepy.stop()
            public_line.reset()

    async def test_the_owners_switch_stops_it_both_ways(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c, also=[SLEEPY_REF])
            h, params = await _grant(pdeck.db, code["id"])
            async with _agent_client() as ac:
                assert len((await _ask(ac, h, params, action="list")).json()["agents"]) == 1
                for ref in (SLEEPY_REF, REF):
                    r = await c.put("/fd/public-agents", json={"ref": ref, "agents": {"peers": False}},
                                    headers=_hdr(ADMIN))
                    assert r.status_code == 200, r.text
                    assert (await _ask(ac, h, params, action="list")).json() == {"agents": []}
                    r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="hi")
                    assert r.status_code == 404 and r.json()["detail"] == va.NO_PEERS
                    r = await c.put("/fd/public-agents", json={"ref": ref, "agents": {"peers": True}},
                                    headers=_hdr(ADMIN))
                    assert r.status_code == 200, r.text

    async def test_only_the_codes_own_agents(self, pdeck):
        async with _client() as c:
            await _publish_both(c)
            (code,) = await _codes(c)          # opens the helper only
            h, params = await _grant(pdeck.db, code["id"])
            async with _agent_client() as ac:
                assert (await _ask(ac, h, params, action="list")).json() == {"agents": []}
                r = await _ask(ac, h, params, action="send", agent="Sleepy desk", text="hi")
                assert r.status_code == 404
                # No grant, or a member's: not here.
                r = await ac.post(ROUTE, json={"action": "list"}, headers={"X-Agent-Auth": HELPER_TOK})
                assert r.status_code == 403
                member = sg.mint(agent_ref=REF, owner=ADMIN, speaker="u-member", lane="A", turn="t9",
                                 conn_id="c9")
                r = await ac.post(ROUTE, json={"action": "list"}, params=params,
                                  headers={"X-Agent-Auth": HELPER_TOK, sg.GRANT_HEADER: member})
                assert r.status_code == 403


# ── The visitor's socket: peers signed, the others named ────────────────


class TestTheSocket:
    def test_a_code_with_another_agent_gets_peers(self, pws):
        _second_agent()
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents", headers=_hdr(ADMIN),
                           json={"ref": SLEEPY_REF, "on": True, "slug": SLEEPY_SLUG,
                                 "settings": {"title": "Sleepy desk", "tagline": "Night owls"}})
        assert r.status_code == 200, r.text
        both = _make_code(pws, also=[SLEEPY_REF])
        cm, _s, _ = _open_visitor(pws, _visitor_token(pws, both, name="Ana"))
        try:
            assert pws.agent.wait_requests(1)[0]["payload"]["peers"] is True
            ctx = pws.agent.wait_frames(1)[0]
            assert ctx["type"] == "fd_speaker_context"
            assert "This visitor's other agents" in ctx["profile_full"]
            assert "Sleepy desk — Night owls" in ctx["profile_full"]
        finally:
            cm.__exit__(None, None, None)

    def test_a_code_with_one_agent_gets_none(self, pws):
        cm, _s, _ = _open_visitor(pws, _visitor_token(pws, name="Ana"))
        try:
            assert "peers" not in pws.agent.wait_requests(1)[0]["payload"]
            assert "other agents" not in pws.agent.wait_frames(1)[0]["profile_full"]
        finally:
            cm.__exit__(None, None, None)
