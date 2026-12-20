"""Today's agents (``/fd/today/agents``): when each was last used, what was
talked about, what it can do.

* last used = the later of the person's last message in this deck's chat
  (any lane; a slash command or a runtime line stored as theirs doesn't
  count) and the newest of the agent's own topics;
* topics: the agent's own (never a visitor's or a member's, never a hidden
  one) and the person's chat topic dividers here, newest first, each once;
* can: the written skill cards' titles, less "What can you do?" and the
  "Pick up <topic>" cards; none written, none asked for;
* an agent nobody talked to (only scheduled runs) has no last use;
* each person sees their own agents only.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import rate_limiter, server
from captain_claw.flight_deck import today_agents
from captain_claw.flight_deck.auth import create_access_token, set_auth_db
from captain_claw.flight_deck.db import FlightDeckDB

BOB = "user-bob"
CAROL = "user-carol"
NOW = datetime.now(timezone.utc)


def _iso(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def _epoch(days_ago: float) -> float:
    return (NOW - timedelta(days=days_ago)).timestamp()


@pytest.fixture
async def deck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Auth-enabled deck: Bob owns two process agents, Carol one."""
    prev = fd_auth._db
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    set_auth_db(db)
    for uid in (BOB, CAROL):
        await db._db.execute(
            "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
            " VALUES (?, ?, 'h', ?, 'user', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (uid, f"{uid}@x.co", uid))
    await db._db.commit()

    data = tmp_path / "fd-data"
    data.mkdir()
    monkeypatch.setattr(server, "DATA_DIR", data)
    monkeypatch.setattr(server, "PROCESS_REGISTRY_FILE", data / ".processes.json")
    monkeypatch.setattr(server, "_processes", {})
    monkeypatch.setattr(server, "AUTH_ENABLED", True)
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    monkeypatch.setenv("FD_ALLOWED_HOSTS", "fd.test")
    monkeypatch.delenv("FD_LOCKDOWN", raising=False)
    monkeypatch.setattr(rate_limiter, "_api_limiter", rate_limiter._SlidingWindow())
    monkeypatch.setattr(today_agents, "_CACHE", {})

    server._save_process_registry({
        "researcher": {"slug": "researcher", "name": "Researcher", "owner": BOB, "pid": None},
        "scheduler": {"slug": "scheduler", "name": "Morning brief", "owner": BOB, "pid": None},
        "carol-agent": {"slug": "carol-agent", "name": "Carol's agent", "owner": CAROL, "pid": None},
    })
    for slug in ("researcher", "scheduler", "carol-agent"):
        (data / slug / "data" / "home-config-parent" / ".captain-claw").mkdir(parents=True)
    try:
        yield db
    finally:
        await db.close()
        fd_auth._db = prev


def _topics(slug: str, rows: list[tuple[str, str, int, str | None]]) -> None:
    """The agent's topic store: (label, last_seen, hidden, owner) rows."""
    path = server.DATA_DIR / slug / "data" / "home-config-parent" / ".captain-claw" / "conversation_topics.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE topics (id TEXT PRIMARY KEY, label TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',"
        " keywords TEXT NOT NULL DEFAULT '', msg_count INTEGER NOT NULL DEFAULT 0,"
        " starred INTEGER NOT NULL DEFAULT 0, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,"
        " hidden INTEGER NOT NULL DEFAULT 0, owner TEXT DEFAULT NULL)")
    for i, (label, seen, hidden, owner) in enumerate(rows):
        conn.execute(
            "INSERT INTO topics (id, label, first_seen, last_seen, hidden, owner) VALUES (?, ?, ?, ?, ?, ?)",
            (f"t{i}", label, seen, seen, hidden, owner))
    conn.commit()
    conn.close()


def _cards(slug: str, cards: list[dict]) -> None:
    (server.DATA_DIR / slug / "kiosk_skills.json").write_text(json.dumps({
        "fingerprint": "x", "generated_at": 0, "skills": cards, "source": "model", "model": "m", "error": ""}))


async def _chat(db: FlightDeckDB, user: str, session: str, agent_id: str,
                rows: list[tuple[str, str, str, str]]) -> None:
    """One chat lane: (role, content, metadata, created_at) rows."""
    await db.upsert_chat_session(session, user, agent_id, agent_id)
    for role, content, meta, at in rows:
        await db._db.execute(
            "INSERT INTO chat_messages (session_id, role, content, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
            (session, role, content, meta, at))
    await db._db.commit()


def _divider(title: str) -> str:
    return json.dumps({"topic": {"action": "new", "title": title}})


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app, client=("203.0.113.9", 40001)), base_url="http://fd.test")


def _auth(uid: str) -> dict:
    return {"Authorization": f"Bearer {create_access_token(uid)}"}


async def _read(uid: str) -> dict:
    async with _client() as c:
        resp = await c.get("/fd/today/agents", headers=_auth(uid))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["now"] == pytest.approx(datetime.now(timezone.utc).timestamp(), abs=60)
    return body["agents"]


# ── The chat log ──────────────────────────────────────────────────────


async def test_chat_digest_last_message_and_topics_across_lanes(deck):
    await _chat(deck, BOB, "lane-a", "proc-researcher", [
        ("system", "", _divider("Older lane topic"), _iso(9)),
        ("user", "first question", "{}", _iso(9)),
        ("assistant", "an answer", "{}", _iso(9)),
    ])
    await _chat(deck, BOB, "lane-b", "proc-researcher", [
        ("system", "", _divider("Quarterly numbers"), _iso(3)),
        ("user", "what were the numbers?", "{}", _iso(3)),
        ("assistant", "these", "{}", _iso(3)),
        # Neither is the person writing.
        ("user", "/clear", "{}", _iso(1)),
        ("user", "[SCHEDULED TASK — cron job 4] brief me", "{}", _iso(1)),
    ])
    got = await deck.chat_digest(BOB)
    assert set(got) == {"proc-researcher"}
    assert got["proc-researcher"]["last_user_at"] == _iso(3)
    assert [t for t, _ in got["proc-researcher"]["topics"]] == ["Quarterly numbers", "Older lane topic"]
    assert await deck.chat_digest(CAROL) == {}


# ── The route ─────────────────────────────────────────────────────────


async def test_topics_cards_and_last_use(deck):
    _topics("researcher", [
        ("Supplier contract review", _iso(2), 0, ""),
        ("Pricing research", _iso(6), 0, None),
        ("Hidden thing", _iso(1), 1, ""),
        ("A visitor's question", _iso(0.5), 0, "visitor-123"),
    ])
    _cards("researcher", [
        {"title": "Research a question", "source": "archetype"},
        {"title": "Pick up Pricing research", "source": "topic"},
        {"title": "Fact-check my draft", "source": "experience"},
        {"title": "What can you do?", "source": "archetype"},
    ])
    await _chat(deck, BOB, "lane-a", "proc-researcher", [
        ("system", "", _divider("Supplier contract review"), _iso(4)),
        ("user", "read this contract", "{}", _iso(4)),
    ])
    agents = await _read(BOB)
    r = agents["proc-researcher"]
    # The newest topic of the agent's (2 days) is later than the last chat (4).
    assert r["last_used_at"] == pytest.approx(_epoch(2), abs=1)
    assert r["topics"] == ["Supplier contract review", "Pricing research"]
    assert r["can"] == ["Research a question", "Fact-check my draft"]


async def test_scheduled_only_agent_has_no_last_use(deck):
    _cards("scheduler", [{"title": "Brief my day", "source": "schedule"}])
    agents = await _read(BOB)
    assert agents["proc-scheduler"] == {"last_used_at": None, "topics": [], "can": ["Brief my day"]}


async def test_each_person_sees_their_own_agents(deck):
    _topics("carol-agent", [("Carol's topic", _iso(1), 0, "")])
    _topics("researcher", [("Bob's topic", _iso(1), 0, "")])
    bob = await _read(BOB)
    carol = await _read(CAROL)
    assert "proc-carol-agent" not in bob
    assert set(carol) == {"proc-carol-agent"}
    assert carol["proc-carol-agent"]["topics"] == ["Carol's topic"]


async def test_store_from_before_owners_is_read(deck):
    path = server.DATA_DIR / "researcher" / "data" / "home-config-parent" / ".captain-claw" / "conversation_topics.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE topics (id TEXT PRIMARY KEY, label TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',"
                 " keywords TEXT NOT NULL DEFAULT '', msg_count INTEGER NOT NULL DEFAULT 0,"
                 " starred INTEGER NOT NULL DEFAULT 0, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,"
                 " hidden INTEGER NOT NULL DEFAULT 0)")
    conn.execute("INSERT INTO topics (id, label, first_seen, last_seen) VALUES ('a', 'Old topic', ?, ?)",
                 (_iso(20), _iso(20)))
    conn.commit()
    conn.close()
    agents = await _read(BOB)
    assert agents["proc-researcher"]["topics"] == ["Old topic"]
    assert agents["proc-researcher"]["last_used_at"] == pytest.approx(_epoch(20), abs=1)
