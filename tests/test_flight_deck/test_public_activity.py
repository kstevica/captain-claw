"""What a public agent's visitors do, for its owner (public_activity.py).

* **Read from the agent's own stores**, read-only: its sessions.db and its
  topics store, so an agent asleep or stopped still shows its history.
* **Only the visitors' conversations**: the owner's own sessions, a team
  member's, another agent's visitors' never show; a session id that isn't one
  of this agent's visitors' is not found.
* **As their page showed it**: what the visitor typed (not the page's lines
  or the agent's notes), the agent's steps with their tools, its replies with
  the files it made; host paths from saved/ on.
* **The overview**: today or the last 7, 30 or 90 days; per day and hour in
  the owner's time zone, what they ask (topics, words, recent questions),
  tools, files, who came most and who came back; scheduled runs counted
  apart.
* **The list's filters**: conversations started today, active today or this
  week (since Monday, in the owner's zone), with how many each would show.
* **The routes**: admins only, the agent's owner only, a public agent only.
"""

# ruff: noqa: F811 — the fixtures come from test_public_agents
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from captain_claw.flight_deck import public_activity as act
from test_flight_deck.test_agent_sharing import ADMIN, OTHER, REF, _client, _hdr
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    _codes,
    _guest_id,
    _publish,
    pdeck,
)

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
ANA, BEN = "g-ana", "g-ben"
HOST_SAVED = "/srv/fd-data/helper/workspace/saved/"


def _sessions_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, name TEXT, messages TEXT,"
                 " created_at TEXT, updated_at TEXT, metadata TEXT)")
    return conn


def _add(conn: sqlite3.Connection, sid: str, messages: list[dict], meta: dict,
         updated: str = "2026-12-07T11:00:00+00:00") -> None:
    conn.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
                 (sid, sid, json.dumps(messages), "2026-12-01T08:00:00+00:00", updated, json.dumps(meta)))
    conn.commit()


def _u(text: str, ts: str, **kw) -> dict:
    return {"role": "user", "content": text, "timestamp": ts, "origin": "human", **kw}


def _a(text: str, ts: str, calls: list[tuple[str, str]] = ()) -> dict:
    msg = {"role": "assistant", "content": text, "timestamp": ts, "origin": "model"}
    if calls:
        msg["tool_calls"] = [{"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}
                             for cid, name in calls]
    return msg


def _t(name: str, cid: str, content: str, ts: str) -> dict:
    return {"role": "tool", "tool_name": name, "tool_call_id": cid, "content": content, "timestamp": ts,
            "origin": "tool"}


ANA_TALK = [
    _u("[Attached file: menu.pdf → saved/uploads/menu-20261205-101500-a1b2c3.pdf]\n"
       "Make a tasting menu page from this menu", "2026-12-05T10:15:00+00:00",
       words="Make a tasting menu page from this menu"),
    _a("Reading the menu first.", "2026-12-05T10:15:05+00:00", [("c1", "read")]),
    _t("read", "c1", "Starters: soup, salad…", "2026-12-05T10:15:06+00:00"),
    _a("", "2026-12-05T10:15:20+00:00", [("c2", "write")]),
    _t("write", "c2", f"Written 900 chars (30 lines) to {HOST_SAVED}tasting-menu.html",
       "2026-12-05T10:15:21+00:00"),
    _a(f"Here it is: `{HOST_SAVED}tasting-menu.html`", "2026-12-05T10:15:30+00:00"),
    {"role": "user", "content": "[Automatic check from the system — not a message from the user] fix it",
     "timestamp": "2026-12-05T10:15:31+00:00", "origin": "corrective"},
    _u("Which wines go with the tasting menu?", "2026-12-06T19:40:00+00:00"),
    _a("A crisp white with the starters.", "2026-12-06T19:40:09+00:00"),
]
BEN_TALK = [
    _u("⏰ Scheduled task: the daily menu check", "2026-12-07T06:00:00+00:00"),
    _a("Nothing new on the menu today.", "2026-12-07T06:00:10+00:00"),
    _u("What wines pair with fish?", "2026-12-07T09:30:00+00:00"),
    _a("", "2026-12-07T09:30:02+00:00", [("c9", "web_search")]),
    _t("web_search", "c9", "Error: the search failed", "2026-12-07T09:30:03+00:00"),
    _a("A dry white.", "2026-12-07T09:30:20+00:00"),
]


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """An agent's stores: Ana's and Ben's sessions, the owner's and a team
    member's, and topics by speaker."""
    from captain_claw.flight_deck import server

    monkeypatch.setattr(server, "DATA_DIR", tmp_path / "fd-data")
    home = tmp_path / "fd-data" / "helper" / "data" / "home-config-parent" / ".captain-claw"
    conn = _sessions_db(home / "sessions.db")
    _add(conn, "s-ana", ANA_TALK, {"speaker_id": ANA, "speaker_lane": "A", "speaker_name": "Ana"},
         updated="2026-12-06T19:40:09+00:00")
    _add(conn, "s-ben", BEN_TALK, {"speaker_id": BEN, "speaker_lane": "A"})
    _add(conn, "s-owner", [_u("my own secret plan", "2026-12-07T08:00:00+00:00")], {})
    _add(conn, "s-member", [_u("a team member asks", "2026-12-07T08:00:00+00:00")],
         {"speaker_id": "u-member", "speaker_lane": "A"})
    conn.close()
    topics = sqlite3.connect(home / "conversation_topics.db")
    topics.executescript("""
        CREATE TABLE topics (id TEXT PRIMARY KEY, label TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '',
          keywords TEXT NOT NULL DEFAULT '', msg_count INTEGER NOT NULL DEFAULT 0, starred INTEGER NOT NULL
          DEFAULT 0, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL, hidden INTEGER NOT NULL DEFAULT 0,
          owner TEXT DEFAULT NULL);
        CREATE TABLE topic_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id TEXT NOT NULL,
          role TEXT NOT NULL DEFAULT '', channel TEXT NOT NULL DEFAULT '', excerpt TEXT NOT NULL DEFAULT '',
          msg_id TEXT NOT NULL DEFAULT '', ts TEXT NOT NULL, speaker TEXT NOT NULL DEFAULT '',
          session_id TEXT NOT NULL DEFAULT '');
        INSERT INTO topics VALUES ('wine', 'Wine pairing', 'Which wines go with dishes', '', 3, 0,
          '2026-12-06', '2026-12-07', 0, NULL);
        INSERT INTO topics VALUES ('plan', 'Owner plan', '', '', 1, 0, '2026-12-07', '2026-12-07', 0, NULL);
        INSERT INTO topics VALUES ('junk', 'Hidden', '', '', 1, 0, '2026-12-07', '2026-12-07', 1, NULL);
        INSERT INTO topic_messages (topic_id, role, ts, speaker) VALUES
          ('wine', 'user', '2026-12-06T19:40:00+00:00', 'g-ana'),
          ('wine', 'agent', '2026-12-06T19:40:09+00:00', 'g-ana'),
          ('wine', 'user', '2026-12-07T09:30:00+00:00', 'g-ben'),
          ('plan', 'user', '2026-12-07T08:00:00+00:00', ''),
          ('junk', 'user', '2026-12-07T09:00:00+00:00', 'g-ben');
    """)
    topics.close()
    act._CACHE.clear()
    return home


def _visitors(**names) -> dict[str, act.Visitor]:
    rows = [{"id": "code-ana", "user_id": ANA, "label": names.get("ana", ""), "guest_name": "",
             "created_at": "2026-12-01T08:00:00+00:00", "last_seen_at": "2026-12-06T19:40:00+00:00"},
            {"id": "code-ben", "user_id": BEN, "label": "", "guest_name": "Ben",
             "created_at": "2026-11-01T08:00:00+00:00", "last_seen_at": ""}]
    return act.visitors_of(rows)


# ── What a visitor typed, and what the agent made ─────────────────────────


def test_a_visitors_words_without_the_pages_lines():
    text, files = act.visitor_words(ANA_TALK[0])
    assert text == "Make a tasting menu page from this menu"
    assert files == []       # "words" is what they typed: the attachment line isn't in it
    msg = {"role": "user", "content": "[Attached file: menu.pdf → saved/uploads/menu-20261205-101500-a1b2c3.pdf]\n"
                                      "(The image(s) above are attached for you to see.)\nWhat is this?"}
    assert act.visitor_words(msg) == ("What is this?", ["menu.pdf"])


def test_files_a_tool_made():
    assert act.made_files("write", f"Written 9 chars (1 lines) to {HOST_SAVED}a.html") == ["a.html"]
    assert act.made_files("write", f"Written 9 chars (1 lines) to {HOST_SAVED}tool.py") == []
    assert act.made_files("docx", "Created saved/report.docx (2,048 bytes)") == ["report.docx"]
    assert act.made_files("docx", "Error: Created nothing") == []
    assert act.made_files("read", "Created saved/x.docx (1 bytes)") == []


def test_host_paths_from_saved_on():
    assert act.shown_path(f"See {HOST_SAVED}a.html and file://{HOST_SAVED}b.md") == "See saved/a.html and saved/b.md"


# ── The overview ──────────────────────────────────────────────────────────


def test_the_overview_counts_only_the_visitors(agent):
    out = act.overview("helper", _visitors(), days=7, tz="Europe/Zagreb", now=NOW)
    assert out["available"] is True
    t = out["totals"]
    assert t["visitors"] == 2 and t["active"] == 2
    assert t["questions"] == 3              # Ana 2, Ben 1; the scheduled run apart
    assert t["scheduled_runs"] == 1
    assert t["files"] == 1 and t["conversations"] == 2
    assert t["new"] == 1                    # Ana's code is from this week
    texts = [q["text"] for q in out["recent"]]
    assert texts == ["What wines pair with fish?", "Which wines go with the tasting menu?",
                     "Make a tasting menu page from this menu"]
    assert not any("secret" in q or "team member" in q for q in texts)
    assert {q["visitor"]["name"] for q in out["recent"]} == {"Ana", "Ben"}
    assert out["files"][0]["name"] == "tasting-menu.html"
    assert [t["name"] for t in out["tools"]] == ["read", "web_search", "write"]


def test_days_and_hours_in_the_owners_zone(agent):
    out = act.overview("helper", _visitors(), days=7, tz="Europe/Zagreb", now=NOW)
    assert [d["day"] for d in out["per_day"]] == [f"2026-12-0{i}" for i in range(1, 8)]
    by_day = {d["day"]: d["questions"] for d in out["per_day"]}
    assert by_day["2026-12-05"] == 1 and by_day["2026-12-06"] == 1 and by_day["2026-12-07"] == 1
    assert out["hours"][11] == 1 and out["hours"][20] == 1 and out["hours"][10] == 1   # UTC+1
    assert sum(out["hours"]) == 3
    assert act.overview("helper", _visitors(), days=7, tz="Mars/Olympus", now=NOW)["tz"] == "UTC"


def test_what_they_ask_about(agent):
    out = act.overview("helper", _visitors(), days=7, tz="UTC", now=NOW)
    assert [(t["label"], t["visitors"], t["asked"]) for t in out["topics"]] == [("Wine pairing", 2, 2)]
    terms = {t["term"]: t["count"] for t in out["terms"]}
    assert terms.get("wines") == 2 and terms.get("menu") == 2
    assert "what" not in terms and "which" not in terms


def test_who_came_most(agent):
    out = act.overview("helper", _visitors(ana="Table 4"), days=7, tz="UTC", now=NOW)
    top = out["visitors"]
    assert [v["name"] for v in top] == ["Table 4", "Ben"]     # the owner's label wins
    assert top[0]["questions"] == 2 and top[0]["days"] == 2 and top[0]["files"] == 1


def test_a_short_window_leaves_older_out(agent):
    out = act.overview("helper", _visitors(), days=7, tz="UTC", now=datetime(2026, 12, 20, tzinfo=UTC))
    assert out["totals"]["questions"] == 0 and out["recent"] == [] and out["topics"] == []
    assert act.window_days(14) == act.DEFAULT_WINDOW and act.window_days("90") == 90


def test_today(agent):
    out = act.overview("helper", _visitors(), days=1, tz="UTC", now=NOW)
    assert [d["day"] for d in out["per_day"]] == ["2026-12-07"]
    t = out["totals"]
    assert t["questions"] == 1 and t["scheduled_runs"] == 1 and t["active"] == 1
    assert t["returning"] == 0               # Ben asked for the first time today
    assert out["hours"][9] == 1 and sum(out["hours"]) == 1
    assert act.window_days(1) == 1


def test_who_came_back(agent):
    week = act.overview("helper", _visitors(), days=7, tz="UTC", now=NOW)
    assert week["totals"]["returning"] == 1  # Ana, on two days
    ana = {k: v for k, v in _visitors().items() if k == ANA}
    today = act.overview("helper", ana, days=1, tz="UTC", now=datetime(2026, 12, 6, 20, 0, tzinfo=UTC))
    assert today["totals"]["active"] == 1 and today["totals"]["returning"] == 1   # she asked the day before too


def test_no_store_is_said(tmp_path, monkeypatch):
    from captain_claw.flight_deck import server

    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    assert act.overview("helper", _visitors(), now=NOW)["available"] is False
    assert act.conversations("helper", _visitors())["available"] is False


# ── Conversations ─────────────────────────────────────────────────────────


def test_the_visitors_conversations(agent):
    out = act.conversations("helper", _visitors())
    rows = out["conversations"]
    assert [r["id"] for r in rows] == ["s-ben", "s-ana"]
    ana = rows[1]
    assert ana["title"] == "Make a tasting menu page from this menu"
    assert ana["questions"] == 2 and ana["files"] == 1 and ana["visitor"] == {"code_id": "code-ana", "name": "Ana"}
    assert rows[0]["title"] == "What wines pair with fish?" and rows[0]["scheduled"] == 1
    assert [r["id"] for r in act.conversations("helper", _visitors(), code_id="code-ana")["conversations"]] == ["s-ana"]
    assert [r["id"] for r in act.conversations("helper", _visitors(), query="  FISH ")["conversations"]] == ["s-ben"]


def test_conversations_of_today_and_this_week(agent):
    today = act.conversations("helper", _visitors(), when="active_today", tz="Europe/Zagreb", now=NOW)
    assert [r["id"] for r in today["conversations"]] == ["s-ben"]
    assert today["counts"] == {"all": 2, "started_today": 1, "active_today": 1, "active_week": 1,
                               "agents": 0}
    started = act.conversations("helper", _visitors(), when="started_today", now=NOW)
    assert [r["id"] for r in started["conversations"]] == ["s-ben"]
    saturday = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    week = act.conversations("helper", _visitors(), when="active_week", now=saturday)
    assert [r["id"] for r in week["conversations"]] == ["s-ben"]    # Ana's was on Sunday, last week
    assert week["counts"]["active_today"] == 0
    sunday = datetime(2026, 12, 6, 21, 0, tzinfo=UTC)
    assert act.conversations("helper", _visitors(), when="active_week", now=sunday)["counts"]["active_week"] == 2
    anything = act.conversations("helper", _visitors(), when="whenever", now=NOW)
    assert len(anything["conversations"]) == 2      # an unknown filter shows them all
    only_ana = act.conversations("helper", _visitors(), code_id="code-ana", when="active_today", now=NOW)
    assert only_ana["conversations"] == [] and only_ana["counts"]["all"] == 1


def test_a_conversation_as_the_page_showed_it(agent):
    out = act.transcript("helper", _visitors(), "s-ana")
    kinds = [i["kind"] for i in out["items"]]
    assert kinds == ["user", "step", "reply", "user", "reply"]
    step = out["items"][1]
    assert step["text"] == "Reading the menu first."
    assert [(t["name"], t["ok"]) for t in step["tools"]] == [("read", True), ("write", True)]
    assert step["tools"][1]["files"] == ["tasting-menu.html"]
    assert step["tools"][1]["summary"] == "Written 900 chars (30 lines) to saved/tasting-menu.html"
    reply = out["items"][2]
    assert reply["text"] == "Here it is: `saved/tasting-menu.html`" and reply["files"] == ["tasting-menu.html"]
    assert "Automatic check" not in json.dumps(out)
    ben = act.transcript("helper", _visitors(), "s-ben")
    assert ben["items"][0]["scheduled"] is True
    assert [i["kind"] for i in ben["items"]] == ["user", "reply", "user", "step", "reply"]
    assert ben["items"][3]["tools"][0]["ok"] is False


def test_only_the_visitors_sessions_open(agent):
    for sid in ("s-owner", "s-member", "nope", ""):
        assert act.transcript("helper", _visitors(), sid) is None
    only_ben = {k: v for k, v in _visitors().items() if k == BEN}
    assert act.transcript("helper", only_ben, "s-ana") is None


def test_a_changed_session_is_read_again(agent):
    assert act.conversations("helper", _visitors())["conversations"][1]["questions"] == 2
    conn = sqlite3.connect(agent / "sessions.db")
    _add(conn, "s-ana", [*ANA_TALK, _u("And for dessert?", "2026-12-07T10:00:00+00:00")],
         {"speaker_id": ANA, "speaker_lane": "A"}, updated="2026-12-07T10:00:00+00:00")
    conn.close()
    rows = act.conversations("helper", _visitors())["conversations"]
    assert rows[0]["id"] == "s-ana" and rows[0]["questions"] == 3


# ── The routes ────────────────────────────────────────────────────────────


def _store_for(pdeck, guest: str) -> None:
    home = pdeck.data / "helper" / "data" / "home-config-parent" / ".captain-claw"
    conn = _sessions_db(home / "sessions.db")
    _add(conn, "s-1", ANA_TALK, {"speaker_id": guest, "speaker_lane": "A"})
    _add(conn, "s-owner", [_u("my own secret plan", "2026-12-07T08:00:00+00:00")], {})
    conn.close()
    act._CACHE.clear()


class TestRoutes:
    async def test_the_owner_reads_their_visitors(self, pdeck):
        async with _client() as c:
            await _publish(c, settings={"title": "Ask Ana"})
            (code,) = await _codes(c, label="Table 4")
            _store_for(pdeck, await _guest_id(pdeck.db, code["id"]))
            h = _hdr(ADMIN)
            r = await c.get("/fd/public-agents/activity", params={"ref": REF, "days": 90, "tz": "UTC"}, headers=h)
            assert r.status_code == 200, r.text
            assert r.json()["days"] == 90 and r.json()["totals"]["visitors"] == 1
            r = await c.get("/fd/public-agents/conversations", params={"ref": REF}, headers=h)
            rows = r.json()["conversations"]
            assert [x["id"] for x in rows] == ["s-1"] and rows[0]["visitor"]["name"] == "Table 4"
            r = await c.get("/fd/public-agents/conversations",
                            params={"ref": REF, "when": "active_today", "tz": "Europe/Zagreb"}, headers=h)
            assert r.status_code == 200 and r.json()["counts"]["all"] == 1
            r = await c.get("/fd/public-agents/activity", params={"ref": REF, "days": 1}, headers=h)
            assert r.json()["days"] == 1
            r = await c.get("/fd/public-agents/conversations/s-1", params={"ref": REF}, headers=h)
            assert r.status_code == 200 and r.json()["items"][0]["kind"] == "user"
            r = await c.get("/fd/public-agents/conversations/s-owner", params={"ref": REF}, headers=h)
            assert r.status_code == 404

    async def test_no_one_else(self, pdeck):
        async with _client() as c:
            r = await c.get("/fd/public-agents/activity", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 409          # not public yet
            await _publish(c)
            for path in ("/fd/public-agents/activity", "/fd/public-agents/conversations",
                         "/fd/public-agents/conversations/s-1"):
                # Not their agent: as if there were none (creators mode lets
                # every user reach the owner's routes, for their own agents).
                r = await c.get(path, params={"ref": REF}, headers=_hdr(OTHER))
                assert r.status_code == 404, path
                r = await c.get(path, params={"ref": REF})
                assert r.status_code == 401, path


# ── A visitor's AI agent (public MCP door, §5.13) ─────────────────────────


def test_what_a_visitors_agent_sent(agent):
    conn = _sessions_db(agent / "sessions.db")
    _add(conn, "s-ana-b", [
        _u("Book a table for two", "2026-12-07T10:00:00+00:00", source="public:agent", source_label="Claude Code"),
        _a("Booked for eight.", "2026-12-07T10:00:09+00:00"),
        _u("And for four?", "2026-12-07T10:05:00+00:00", source="public:agent"),
        _a("Also fine.", "2026-12-07T10:05:09+00:00"),
    ], {"speaker_id": ANA, "speaker_lane": "B"}, updated="2026-12-07T10:05:09+00:00")
    conn.close()
    act._CACHE.clear()
    out = act.conversations("helper", _visitors())
    assert out["counts"]["agents"] == 1
    rows = {r["id"]: r for r in out["conversations"]}
    assert rows["s-ana-b"]["agents"] == 2 and rows["s-ben"]["agents"] == 0
    only = act.conversations("helper", _visitors(), who="agents")
    assert [r["id"] for r in only["conversations"]] == ["s-ana-b"] and only["counts"]["all"] == 3
    items = act.transcript("helper", _visitors(), "s-ana-b")["items"]
    users = [i for i in items if i["kind"] == "user"]
    assert [u.get("agent") for u in users] == ["Claude Code", act.AGENT_NAME]
    assert "agent" not in act.transcript("helper", _visitors(), "s-ben")["items"][0]
