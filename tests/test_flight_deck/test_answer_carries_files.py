"""An answer's files travel with it (server ``_carry_answer_files``).

Seen 2026-12-17: an agent asked another for a report so it could put it on
the person's Mac. The other could only send the file back as a NEW task,
which reached the asker in its background lane, not the conversation that
asked; the file never got to the Mac. Now the files an answer names in the
answering agent's own folder are uploaded to the asker, and the answer says
where they are on its side. Only between one owner's process agents; read
like an attachment (a regular file inside the workspace, no symlink followed).
"""

from __future__ import annotations

import json

import pytest

from captain_claw.flight_deck import answer_files as af
from captain_claw.flight_deck import server as fd_server

from .test_peer_route_auth import (  # noqa: F401 — fixtures and helpers
    ALICE_PEER_PORT,
    ALICE_PORT,
    LOOPBACK,
    _agent,
    _client,
    _drain_delegations,
    deck,
)

REPORT = "# Year in review\n\n- 1,600 applications\n- median decision in 6 days\n"


@pytest.fixture
def peer_files(deck, monkeypatch):
    """alice-peer (alice's second agent) holds a report; uploads and result
    deliveries are recorded; nobody is asleep."""
    ws = deck.ws("alice-peer")
    (ws / "saved" / "showcase" / "s1").mkdir(parents=True)
    (ws / "saved" / "showcase" / "s1" / "report.md").write_text(REPORT, encoding="utf-8")
    delivered: list[dict] = []

    async def _deliver(url, payload, **_kw):
        delivered.append({"url": url, **payload})
        return True

    async def _awake(*_a, **_kw):
        return False

    monkeypatch.setattr(fd_server.agent_ws, "deliver", _deliver)
    monkeypatch.setattr(fd_server.agent_idle, "wake_port", _awake)
    deck.delivered = delivered
    return ws


# ── picking the files ────────────────────────────────────────────────


class TestOwnFiles:
    def test_relative_and_absolute_paths_in_the_workspace(self, tmp_path):
        ws = tmp_path / "kid" / "data" / "workspace"
        text = (f"Wrote saved/showcase/s1/report.md (also at `{ws}/saved/showcase/s1/report.md`) "
                f"and {ws}/saved/out.csv.")
        assert af.own_files(text, workspace=ws) == [
            ("saved/showcase/s1/report.md", ("saved", "showcase", "s1", "report.md")),
            (f"{ws}/saved/out.csv", ("saved", "out.csv")),
        ]

    def test_not_outside_the_workspace(self, tmp_path):
        ws = tmp_path / "kid" / "data" / "workspace"
        other = tmp_path / "top" / "data" / "workspace" / "saved" / "x.md"
        text = (f"Read {other}, {tmp_path}/fd.db, {ws}/../secret.md, saved/../../../.env.md "
                "and https://example.com/a/b.html.")
        assert af.own_files(text, workspace=ws) == []


class TestCarriedNote:
    def test_brought_and_left(self):
        note = af.carried_note([("saved/r.md", "/me/saved/downloads/s/r-1.md", 9144)],
                               [("saved/big.zip", "61.2 MB; at most 25 MB a file")], who="Screener")
        assert note.startswith("[Files from Screener, brought over by Flight Deck.")
        assert "- `saved/r.md` → `/me/saved/downloads/s/r-1.md` (9,144 bytes)" in note
        assert note.endswith("Not brought: `saved/big.zip` (61.2 MB; at most 25 MB a file). "
                             "Ask Screener to put them in a shared folder (vfs:) instead.]")

    def test_none_brought(self):
        note = af.carried_note([], [("saved/big.zip", "too big")], who="Screener")
        assert note.startswith("[Flight Deck could not bring over the files Screener names: `saved/big.zip`")

    def test_nothing(self):
        assert af.carried_note([], [], who="Screener") == ""


# ── the carry itself ─────────────────────────────────────────────────


class TestCarry:
    async def test_brought_to_the_asker(self, deck, peer_files):
        answer = "Here it is: saved/showcase/s1/report.md (9 KB)."
        got, n = await fd_server._carry_answer_files(answer, who="Alice peer", answerer="alice-peer",
                                                     asker="alice-agent")
        assert n == 1
        [up] = deck.uploads
        assert (up["port"], up["auth"], up["filename"]) == (ALICE_PORT, "tok-alice", "report.md")
        assert up["blob"] == REPORT.encode()
        assert got.startswith(answer + "\n\n[Files from Alice peer, brought over by Flight Deck.")
        assert f"- `saved/showcase/s1/report.md` → `/target/report.md` ({len(REPORT.encode()):,} bytes)" in got

    async def test_not_between_two_owners_or_to_itself(self, deck, peer_files):
        answer = "saved/showcase/s1/report.md"
        for asker in ("bob-agent", "orphan", "alice-peer", "nobody"):
            got, n = await fd_server._carry_answer_files(answer, who="P", answerer="alice-peer", asker=asker)
            assert (got, n) == (answer, 0), asker
        assert deck.uploads == []

    async def test_no_symlink_out_of_the_workspace(self, deck, peer_files, monkeypatch):
        # Tiny limit: a size read through the link would show as "Not brought (… MB)".
        monkeypatch.setattr(af, "MAX_CARRY_BYTES", 1)
        (peer_files / "saved" / "leak.md").symlink_to(deck.data_dir / "flight-deck.db")
        (peer_files / "saved" / "dir").symlink_to(deck.data_dir, target_is_directory=True)
        answer = "See saved/leak.md and saved/dir/flight-deck.db."
        got, n = await fd_server._carry_answer_files(answer, who="P", answerer="alice-peer", asker="alice-agent")
        assert (got, n) == (answer, 0)
        assert deck.uploads == []

    async def test_a_missing_file_is_skipped(self, deck, peer_files):
        answer = "Wrote saved/never.md"
        assert await fd_server._carry_answer_files(answer, who="P", answerer="alice-peer",
                                                   asker="alice-agent") == (answer, 0)

    async def test_too_big_and_too_many(self, deck, peer_files, monkeypatch):
        monkeypatch.setattr(af, "MAX_CARRIED", 2)
        monkeypatch.setattr(af, "MAX_CARRY_BYTES", 40)
        for name in ("a.md", "b.md", "c.md"):
            (peer_files / "saved" / name).write_text("small")
        answer = "saved/showcase/s1/report.md saved/a.md saved/b.md saved/c.md"
        got, n = await fd_server._carry_answer_files(answer, who="P", answerer="alice-peer", asker="alice-agent")
        assert n == 1 and [u["filename"] for u in deck.uploads] == ["a.md"]
        assert "`saved/showcase/s1/report.md` (0.0 MB; at most 0 MB a file)" in got
        assert "`saved/b.md` (at most 2 files come with one answer)" in got
        assert "`saved/c.md` (at most 2 files come with one answer)" in got

    async def test_a_failed_upload_is_said(self, deck, peer_files, monkeypatch):
        async def _refused(*_a, **_kw):
            return [], []

        monkeypatch.setattr(fd_server, "_upload_to_agent", _refused)
        got, n = await fd_server._carry_answer_files("saved/showcase/s1/report.md", who="P",
                                                     answerer="alice-peer", asker="alice-agent")
        assert n == 0 and "`saved/showcase/s1/report.md` (the upload to you failed)" in got


# ── through the routes ───────────────────────────────────────────────


class _AnsweringWs:
    """The delegate target's socket: handshake, take the task, answer."""

    def __init__(self, sent: list, answer: str, **frame):
        self.sent, self.answer, self.frame = sent, answer, frame
        self.inbox = [{"type": "welcome"}, {"type": "replay_done"}]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def recv(self):
        if self.inbox:
            return json.dumps(self.inbox.pop(0))
        if self.sent:
            return json.dumps({"type": "chat_message", "role": "assistant", "content": self.answer, **self.frame})
        raise ConnectionError("closed")

    async def send(self, raw):
        self.sent.append(json.loads(raw))


def _target_answers(monkeypatch, answer: str, **frame) -> list:
    import websockets

    sent: list = []
    monkeypatch.setattr(websockets, "connect", lambda url, **_kw: _AnsweringWs(sent, answer, **frame))
    return sent


class TestDelegate:
    async def test_the_result_brings_the_file(self, deck, peer_files, monkeypatch):
        sent = _target_answers(monkeypatch, "Done: saved/showcase/s1/report.md")
        async with _client(LOOPBACK) as c:
            r = await c.post("/fd/delegate-peer", headers=_agent("tok-alice"), json={
                "target_port": ALICE_PEER_PORT, "target_name": "Alice peer", "message": "send me the report"})
        assert r.status_code == 200 and r.json()["ok"] is True
        await _drain_delegations()
        # The task told the peer how to hand a file back.
        assert fd_server.ANSWER_FILES_HINT in sent[0]["content"]
        [up] = deck.uploads
        assert up["port"] == ALICE_PORT and up["blob"] == REPORT.encode()
        [res] = deck.delivered
        assert res["url"].startswith(f"ws://localhost:{ALICE_PORT}/ws")
        assert "`saved/showcase/s1/report.md` → `/target/report.md`" in res["content"]
        # It may use the files (a step with them), still never re-delegate.
        assert "if what the user asked for needs a step with them, do it" in res["content"]
        assert "do NOT call any tool" not in res["content"]

    async def test_no_files_keeps_the_relay_only_wording(self, deck, peer_files, monkeypatch):
        _target_answers(monkeypatch, "Nothing to send.")
        async with _client(LOOPBACK) as c:
            await c.post("/fd/delegate-peer", headers=_agent("tok-alice"), json={
                "target_port": ALICE_PEER_PORT, "message": "anything?"})
        await _drain_delegations()
        [res] = deck.delivered
        assert "do NOT call any tool" in res["content"] and deck.uploads == []

    async def test_a_member_private_answer_brings_none(self, deck, peer_files, monkeypatch):
        _target_answers(monkeypatch, "saved/showcase/s1/report.md", member_private="data")
        async with _client(LOOPBACK) as c:
            await c.post("/fd/delegate-peer", headers=_agent("tok-alice"), json={
                "target_port": ALICE_PEER_PORT, "message": "the report"})
        await _drain_delegations()
        assert deck.uploads == [] and "brought over" not in deck.delivered[0]["content"]

    async def test_a_second_delegation_while_one_runs_says_not_sent(self, deck):
        key = (ALICE_PORT, ALICE_PEER_PORT)
        fd_server._active_delegates.add(key)
        try:
            async with _client(LOOPBACK) as c:
                r = await c.post("/fd/delegate-peer", headers=_agent("tok-alice"), json={
                    "target_port": ALICE_PEER_PORT, "target_name": "Alice peer", "message": "one more thing"})
        finally:
            fd_server._active_delegates.discard(key)
        body = r.json()
        assert body["ok"] is True and body["sent"] is False
        assert body["message"].startswith("Not sent: your earlier task to Alice peer is still running, "
                                          "so this message did not reach it.")


class TestConsult:
    async def test_the_answer_brings_the_file(self, deck, peer_files, monkeypatch):
        async def _answers(host, port, auth, message, **kw):
            deck.consults.append({"message": message})
            yield {"ok": True, "done": True, "response": "It's saved/showcase/s1/report.md"}

        monkeypatch.setattr(fd_server, "_consult_peer_events", _answers)
        async with _client(LOOPBACK) as c:
            r = await c.post("/fd/consult-peer", headers=_agent("tok-alice"),
                             json={"port": ALICE_PEER_PORT, "message": "where's the report?"})
        last = [json.loads(x) for x in r.text.splitlines() if x.strip()][-1]
        assert last["ok"] is True
        assert last["response"].startswith("It's saved/showcase/s1/report.md\n\n[Files from alice-peer")
        assert [u["port"] for u in deck.uploads] == [ALICE_PORT]
        assert fd_server.ANSWER_FILES_HINT in deck.consults[0]["message"]

    async def test_a_member_private_answer_brings_none(self, deck, peer_files, monkeypatch):
        async def _answers(host, port, auth, message, **kw):
            yield {"ok": True, "done": True, "response": "saved/showcase/s1/report.md", "member_private": "content"}

        monkeypatch.setattr(fd_server, "_consult_peer_events", _answers)
        async with _client(LOOPBACK) as c:
            await c.post("/fd/consult-peer", headers=_agent("tok-alice"),
                         json={"port": ALICE_PEER_PORT, "message": "q"})
        assert deck.uploads == []


class TestFamily:
    async def test_an_ask_or_task_answer_brings_the_file(self, deck, peer_files, monkeypatch):
        async def _answers(host, port, auth, message, **kw):
            yield {"ok": True, "done": True, "response": "Made saved/showcase/s1/report.md"}

        monkeypatch.setattr(fd_server, "_consult_peer_events", _answers)
        res = await fd_server._fanout_one(deck.registry, "alice-agent", "alice-peer", "make it",
                                          timeout=5, intent="")
        assert res["ok"] and "`saved/showcase/s1/report.md` → `/target/report.md`" in res["answer"]
        assert [u["port"] for u in deck.uploads] == [ALICE_PORT]


def test_the_hint_only_where_files_travel(deck):
    hinted = fd_server._with_sender({"kind": "process", "slug": "alice-agent"}, ALICE_PEER_PORT, "m")
    assert hinted.endswith(f"\n{fd_server.ANSWER_FILES_HINT}\n\nm")
    # An admin's agent driving another user's agent: no files come back, no hint.
    deck.registry["admin-agent"] = {"web_port": 24401, "web_auth": "tok-admin", "owner": deck.admin["id"]}
    plain = fd_server._with_sender({"kind": "process", "slug": "admin-agent"}, ALICE_PEER_PORT, "m")
    assert fd_server.ANSWER_FILES_HINT not in plain
