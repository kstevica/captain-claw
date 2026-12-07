# ruff: noqa: F811 — `deck` and `pdeck` are fixtures imported from other tests
"""Apps (public agents plan §5.16), Flight Deck's side.

The owner makes small web apps for the people who use an agent: its public
page's visitors, or the people it is shared with (an agent is one or the
other, never both). Flight Deck keeps the app (its HTML, its fields, who may
open it); the records live in one table of the owner's on the agent, opened
for members' rows. Flight Deck serves the app in a sandboxed frame from a
signed address, and carries each person's records to the agent with that
person's own assertion — never the owner's routes. The owner reads everyone's
records, each with who saved it, and downloads them as CSV.

The agent is a fake here: its owner routes (``agent_apps._owner_call``) and
its member routes (``shared_workspace.call_agent``) answer from memory.
"""

from __future__ import annotations

import functools
import json
import re
import time

import httpx
import pytest

from captain_claw.flight_deck import agent_apps as apps
from captain_claw.flight_deck import agent_apps_routes as routes
from captain_claw.flight_deck import shared_workspace as sw
from test_flight_deck.test_agent_sharing import (  # noqa: F401
    HTTP_FD,
    MEMBER,
    OTHER,
    OWNER,
    REF,
    _client,
    _hdr,
    _share_body,
    deck,
)
from test_flight_deck.test_public_agents import (  # noqa: F401
    ADMIN,
    SLUG,
    _bearer,
    _codes,
    _guest_id,
    _guest_token,
    _open_visitor,
    _publish,
    _visitor_token,
    pdeck,
    pws,
)

HTML = """<!doctype html><html><head><title>Log</title>
<script type="application/json" id="captain-app">
{"name": "Workout log", "icon": "🏃", "table": "workouts",
 "fields": {"activity": "text", "minutes": "integer", "saved_at": "datetime"}}
</script></head><body><h1>Log</h1></body></html>"""


class FakeAgent:
    """The agent's datastore routes, from memory."""

    def __init__(self, *, outdated: bool = False):
        self.outdated = outdated
        self.tables: dict[str, list[dict]] = {}
        self.opened: set[str] = set()
        self.owner_calls: list[tuple] = []
        self.member_calls: list[tuple] = []
        self.rows: list[dict] = []
        self.owner_params: list[dict | None] = []
        self.own: list[dict] = []          # the owner's own records (/api/datastore/app/...)

    async def owner_call(self, rec, method, path, *, json_body=None, params=None, timeout=0.0):
        self.owner_calls.append((method, path, json_body))
        self.owner_params.append(params)
        mine = re.fullmatch(r"/api/datastore/app/([a-z0-9_]+)/rows(/update|/delete)?", path)
        if mine:
            return self.own_rows(method, mine.group(2) or "", json_body)
        if method == "POST" and path == "/api/datastore/tables":
            self.tables[json_body["name"]] = list(json_body["columns"])
            return httpx.Response(200, json={"ok": True})
        m = re.fullmatch(r"/api/datastore/tables/([a-z0-9_]+)(/columns|/open|/rows)?", path)
        assert m, path
        name, tail = m.group(1), m.group(2) or ""
        if not tail:
            if name not in self.tables:
                return httpx.Response(404, json={"error": "No such table"})
            return httpx.Response(200, json={"name": name, "columns": self.tables[name],
                                             "created_by": {"kind": "owner", "user_id": "", "name": ""}})
        if tail == "/columns":
            self.tables[name].append(json_body)
            return httpx.Response(200, json={"ok": True})
        if tail == "/open":
            if self.outdated:
                return httpx.Response(404, text="Not Found")
            self.opened.add(name)
            return httpx.Response(200, json={"name": name, "open_rows": True})
        cols = ["_id", "activity", "minutes", "saved_at", "_created_by", "_created_by_name"]
        return httpx.Response(200, json={"columns": cols, "rows": self.rows, "total": len(self.rows)})

    def own_rows(self, method, tail, body):
        if self.outdated:
            return httpx.Response(404, text="Not Found")
        if method == "GET":
            return httpx.Response(200, json={"columns": [], "rows": self.own[::-1], "total": len(self.own)})
        if tail == "/update":
            row = next((r for r in self.own if r["_id"] == body["id"]), None)
            if row is None:
                return httpx.Response(404, json={"error": "No such record"})
            row.update(body["values"])
            return httpx.Response(200, json={"row": row})
        if tail == "/delete":
            self.own = [r for r in self.own if r["_id"] != body["id"]]
            return httpx.Response(200, json={"ok": True})
        if any("nope" in r for r in body["rows"]):
            return httpx.Response(400, json={"error": "Unknown field: nope"})
        added = [{"_id": len(self.own) + i + 1, **r} for i, r in enumerate(body["rows"])]
        self.own += added
        return httpx.Response(200, json={"rows": added})

    async def call_agent(self, db, user, rec, method, path, *, lane="A", params=None, json_body=None,
                         files=None, timeout=0.0):
        self.member_calls.append((str(user["id"]), method, path, params, json_body))
        assert path.startswith("/api/speaker/datastore/app/")
        if method == "GET":
            return httpx.Response(200, json={"rows": [{"_id": 1, "activity": "run"}], "total": 1})
        if path.endswith("/update"):
            return httpx.Response(200, json={"row": {"_id": json_body["id"], **json_body["values"]}})
        if path.endswith("/delete"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"rows": [{"_id": i + 1, **r} for i, r in enumerate(json_body["rows"])]})


@pytest.fixture
def agent(monkeypatch):
    fake = FakeAgent()
    monkeypatch.setattr(apps, "_owner_call", fake.owner_call)
    monkeypatch.setattr(sw, "call_agent", fake.call_agent)
    return fake


async def _make(c, who: str = OWNER, **over) -> dict:
    body = {"ref": REF, "name": "Workout log", "html": HTML,
            "columns": [{"name": "activity", "type": "text"}, {"name": "minutes", "type": "integer"}],
            **over}
    r = await c.post("/fd/agent-apps", json=body, headers=_hdr(who))
    assert r.status_code == 200, r.text
    return r.json()


async def _share(c) -> None:
    r = await c.post("/fd/shares", json=_share_body(), headers=_hdr(OWNER))
    assert r.status_code == 200, r.text


# ── Unit ─────────────────────────────────────────────────────────────────


class TestUnit:
    def test_the_apps_a_chat_keeps(self):
        """What a conversation's agent gets for its apps tool: the apps live
        for that audience, with fields (an app without any keeps nothing)."""
        cols = json.dumps([{"name": "activity", "type": "text"}])
        base = {"agent_ref": REF, "enabled": 1, "visitors": 1, "members": 0, "columns": cols,
                "description": "Log workouts", "table_name": "app_log"}
        rows = [{**base, "name": "Log"},
                {**base, "name": "Off", "enabled": 0},
                {**base, "name": "Members", "visitors": 0, "members": 1},
                {**base, "name": "Elsewhere", "agent_ref": "process:other:0123456789abcdef"},
                {**base, "name": "Bare", "columns": "[]"}]
        log = {"name": "Log", "description": "Log workouts", "table": "app_log",
               "fields": [{"name": "activity", "type": "text"}]}
        assert apps.speaker_apps(rows, REF, public=True) == [log]
        assert [a["name"] for a in apps.speaker_apps(rows, REF, public=False)] == ["Members"]

    def test_the_manifest(self):
        m = apps.read_manifest(HTML)
        assert m == {"name": "Workout log", "icon": "🏃", "table": "app_workouts",
                     "columns": [{"name": "activity", "type": "text"},
                                 {"name": "minutes", "type": "integer"}]}
        assert apps.read_manifest("<html>nothing</html>") == {}
        assert apps.read_manifest('<script id="captain-app">{not json</script>') == {}
        bad = '<script id="captain-app">{"name": "X", "fields": {"Bad Name": "text"}}</script>'
        assert apps.read_manifest(bad) == {"name": "X"}

    def test_names(self):
        assert apps.full_table("Workout log!") == "app_workout_log"
        assert apps.full_table("app_x") == "app_x"
        assert apps.full_table("2024 runs") == "app_t_2024_runs"
        assert apps.full_table("") == "app_records"

    def test_the_form(self):
        out = apps.clean_fields({"name": "  Workout\nlog ", "html": "<p>x</p>",
                                 "columns": {"minutes": "integer"}, "chat": False}, partial=False)
        assert out["name"] == "Workout log" and out["table_name"] == "app_workout_log"
        assert out["columns"] == [{"name": "minutes", "type": "integer"}] and out["chat"] == 0
        assert apps.clean_fields({"icon": "🏃🏃🏃🏃🏃🏃🏃🏃🏃"}, partial=True) == {"icon": "🏃🏃🏃🏃🏃🏃🏃🏃"}
        for body, message in (({"html": "x", "columns": [{"name": "a"}]}, "name"),
                              ({"name": "A", "columns": [{"name": "a"}]}, "no HTML"),
                              ({"name": "A", "html": "x", "columns": []}, "at least one"),
                              ({"name": "A", "html": "x", "columns": [{"name": "saved_at"}]}, "at least one"),
                              ({"name": "A", "html": "x", "columns": [{"name": "a", "type": "blob"}]}, "unknown type"),
                              ({"name": "A", "html": "x", "columns": [{"name": "a"}, {"name": "a"}]}, "twice"),
                              ({"name": "A", "html": "x" * (apps.HTML_MAX + 1), "columns": [{"name": "a"}]}, "too large")):
            with pytest.raises(apps.AppError, match=message):
                apps.clean_fields(body, partial=False)

    def test_the_bridge_goes_in_front_of_the_apps_scripts(self):
        app = {"id": "0" * 16, "name": "A</script><b>", "columns": '[{"name": "k", "type": "text"}]',
               "html": "<!doctype html><html lang=en><head><script>mine()</script></head></html>"}
        out = apps.frame_html(app)
        assert out.index("window.captain") < out.index("mine()")
        assert out.startswith("<!doctype html><html lang=en><head><script>(function(){")
        assert "A</script>" not in out and "A<\\/script>" in out
        assert '"saved_at"' in out
        for html, start in (("<html><body>x</body></html>", "<html><script>"),
                            ("<!DOCTYPE html><p>x</p>", "<!DOCTYPE html><script>"),
                            ("<p>x</p>", "<script>")):
            assert apps.frame_html({**app, "html": html}).startswith(start), html

    def test_the_frames_address(self):
        app = {"id": "0123456789abcdef", "version": 3}
        url = apps.frame_url(app)
        q = dict(re.findall(r"[?&](\w)=([^&]+)", url))
        assert url.startswith("/fd/app-frames/0123456789abcdef?v=3&")
        assert apps.check(app["id"], q["e"], q["s"])
        assert not apps.check("fedcba9876543210", q["e"], q["s"])
        assert not apps.check(app["id"], str(int(q["e"]) + 1), q["s"])
        assert not apps.check(app["id"], q["e"], q["s"], now=time.time() + apps.TICKET_TTL_S + 5)
        assert not apps.check(app["id"], "soon", q["s"])

    def test_drafts(self):
        url = apps.add_draft("u1", name="A", html="<p>x</p>", columns=[], now=1000.0)
        token = url.rsplit("/", 1)[1]
        assert apps.draft(token, now=1001.0)["html"] == "<p>x</p>"
        assert apps.draft(token, now=1000.0 + apps.TICKET_TTL_S + 1) is None
        assert apps.draft("nope") is None

    def test_what_the_model_answers(self):
        assert apps.html_from_reply("Here:\n```html\n<!doctype html><p>a</p>\n```\nEnjoy") == "<!doctype html><p>a</p>"
        assert apps.html_from_reply("Sure. <!DOCTYPE html><p>b</p>") == "<!DOCTYPE html><p>b</p>"
        assert apps.html_from_reply("I can't do that.") == ""
        msgs = apps.generate_messages("a log", "<p>old</p>")
        assert msgs[0]["role"] == "system" and "captain-app" in msgs[0]["content"]
        assert "Change this app: a log" in msgs[1]["content"] and "<p>old</p>" in msgs[1]["content"]


# ── The owner ────────────────────────────────────────────────────────────


class TestOwner:
    async def test_an_app_and_its_table(self, deck, agent):
        async with _client() as c:
            out = await _make(c)
            app = out["app"]
            assert app["table_name"] == "app_workout_log" and app["enabled"] and app["chat"]
            assert app["columns"] == [{"name": "activity", "type": "text"},
                                      {"name": "minutes", "type": "integer"}]
            assert out["notes"] == [] and app["html"] == HTML
            # The table: made with saved_at, then opened for members' rows.
            assert [(m, p) for m, p, _b in agent.owner_calls] == [
                ("GET", "/api/datastore/tables/app_workout_log"),
                ("POST", "/api/datastore/tables"),
                ("POST", "/api/datastore/tables/app_workout_log/open")]
            assert [col["name"] for col in agent.tables["app_workout_log"]] == ["activity", "minutes", "saved_at"]
            assert agent.opened == {"app_workout_log"}

            r = await c.get("/fd/agent-apps", params={"ref": REF}, headers=_hdr(OWNER))
            listed = r.json()
            assert listed["process"] is True and listed["max"] == apps.APPS_PER_AGENT
            assert [a["id"] for a in listed["apps"]] == [app["id"]] and "html" not in listed["apps"][0]
            assert "window.captain" in listed["guide"] or "captain." in listed["guide"]
            for who in (MEMBER, OTHER):
                r = await c.get("/fd/agent-apps", params={"ref": REF}, headers=_hdr(who))
                assert r.status_code == 404
                r = await c.get(f"/fd/agent-apps/{app['id']}", headers=_hdr(who))
                assert r.status_code == 404

    async def test_an_existing_table_gains_fields_and_keeps_its_types(self, deck, agent):
        agent.tables["app_workout_log"] = [{"name": "activity", "type": "text"},
                                           {"name": "minutes", "type": "text"}]
        async with _client() as c:
            out = await _make(c, columns=[{"name": "activity", "type": "text"},
                                          {"name": "minutes", "type": "integer"},
                                          {"name": "notes", "type": "text"}])
        assert out["notes"] == ["“minutes” stays text (the table already has it)"]
        added = [b["name"] for m, p, b in agent.owner_calls if p.endswith("/columns")]
        assert added == ["notes", "saved_at"]

    async def test_a_member_table_of_that_name_or_an_outdated_agent(self, deck, agent, monkeypatch):
        async with _client() as c:
            agent.outdated = True
            r = await c.post("/fd/agent-apps", json={"ref": REF, "name": "Log", "html": HTML,
                                                     "columns": {"a": "text"}}, headers=_hdr(OWNER))
            assert r.status_code == 409 and r.json()["detail"] == apps.AGENT_OUTDATED
            agent.outdated = False

            async def members_table(rec, method, path, **kw):
                return httpx.Response(200, json={"name": "app_log", "columns": [],
                                                 "created_by": {"kind": "member", "user_id": "u-x"}})

            monkeypatch.setattr(apps, "_owner_call", members_table)
            r = await c.post("/fd/agent-apps", json={"ref": REF, "name": "Log", "html": HTML,
                                                     "columns": {"a": "text"}}, headers=_hdr(OWNER))
            assert r.status_code == 400 and "member's table" in r.json()["detail"]
            r = await c.get("/fd/agent-apps", params={"ref": REF}, headers=_hdr(OWNER))
            assert r.json()["apps"] == []

    async def test_change_and_delete(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            agent.owner_calls.clear()
            r = await c.put(f"/fd/agent-apps/{app['id']}", json={"name": "Runs", "enabled": False},
                            headers=_hdr(OWNER))
            assert r.status_code == 200
            assert r.json()["app"]["name"] == "Runs" and r.json()["app"]["enabled"] is False
            assert r.json()["app"]["version"] == app["version"] + 1
            assert agent.owner_calls == []      # nothing for the agent to change
            r = await c.put(f"/fd/agent-apps/{app['id']}", json={"columns": {"distance": "real"}},
                            headers=_hdr(OWNER))
            assert r.status_code == 200
            assert "distance" in [col["name"] for col in agent.tables["app_workout_log"]]
            r = await c.put(f"/fd/agent-apps/{app['id']}", json={"name": "X"}, headers=_hdr(OTHER))
            assert r.status_code == 404
            r = await c.delete(f"/fd/agent-apps/{app['id']}", headers=_hdr(OWNER))
            assert r.json() == {"ok": True, "table": "app_workout_log"}
            assert not any(m == "DELETE" for m, _p, _b in agent.owner_calls)   # its records stay
            r = await c.get(f"/fd/agent-apps/{app['id']}", headers=_hdr(OWNER))
            assert r.status_code == 404

    async def test_describe_it(self, deck, agent, monkeypatch):
        seen = {}

        async def generate(rec, description, current_html=""):
            seen.update(ref=rec.ref, description=description, current=current_html)
            return HTML, 1234

        monkeypatch.setattr(apps, "generate", generate)
        async with _client() as c:
            r = await c.post("/fd/agent-apps/generate", json={"ref": REF, "description": "a log",
                                                              "html": "<p>old</p>"}, headers=_hdr(OWNER))
            assert r.status_code == 200, r.text
            assert r.json()["html"] == HTML and r.json()["manifest"]["table"] == "app_workouts"
            assert seen == {"ref": REF, "description": "a log", "current": "<p>old</p>"}
            r = await c.post("/fd/agent-apps/generate", json={"ref": REF, "description": "a log"},
                             headers=_hdr(OTHER))
            assert r.status_code == 404

    async def test_a_preview_before_saving(self, deck, agent):
        async with _client() as c:
            r = await c.post("/fd/agent-apps/preview", json={"ref": REF, "name": "Log", "html": HTML,
                                                             "columns": {"activity": "text"}},
                             headers=_hdr(OWNER))
            assert r.status_code == 200, r.text
            url = r.json()["url"]
            assert url.startswith("/fd/app-frames/draft/")
            assert r.json()["fields"] == [{"name": "activity", "type": "text"}, apps.STAMP_COLUMN]
            r = await c.get(url)
            assert r.status_code == 200 and "window.captain" in r.text and "<h1>Log</h1>" in r.text
            assert "sandbox" in r.headers["content-security-policy"]
            # Only for the owner of an agent that can have apps.
            r = await c.post("/fd/agent-apps/preview", json={"ref": REF, "html": HTML}, headers=_hdr(OTHER))
            assert r.status_code == 404
            r = await c.post("/fd/agent-apps/preview", json={"html": HTML}, headers=_hdr(OWNER))
            assert r.status_code == 400
            r = await c.get("/fd/app-frames/draft/not-a-token")
            assert r.status_code == 404

    async def test_everyones_records_and_the_csv(self, deck, agent):
        agent.rows = [
            {"_id": 3, "activity": "=cmd()", "minutes": 5, "saved_at": "2026-01-02T00:00:00+00:00",
             "_creator": {"kind": "member", "user_id": MEMBER, "name": "Mia"}},
            {"_id": 2, "activity": "run", "minutes": 30, "saved_at": "2026-01-01T00:00:00+00:00",
             "_creator": {"kind": "owner", "user_id": "", "name": ""}},
        ]
        async with _client() as c:
            app = (await _make(c))["app"]
            r = await c.get(f"/fd/agent-apps/{app['id']}/entries", headers=_hdr(OWNER))
            data = r.json()
            assert data["total"] == 2
            assert data["columns"] == ["_id", "activity", "minutes", "saved_at"]
            assert [row["_who"] for row in data["rows"]] == [
                {"kind": "member", "name": "Mia Member"}, {"kind": "owner", "name": "You"}]
            assert all("_creator" not in row for row in data["rows"])
            r = await c.get(f"/fd/agent-apps/{app['id']}/entries/export", headers=_hdr(OWNER))
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
            assert 'filename="workout_log.csv"' in r.headers["content-disposition"]
            lines = r.text.lstrip("﻿").splitlines()
            assert lines[0] == "Saved by,_id,activity,minutes,saved_at"
            assert lines[1].startswith("Mia Member,3,'=cmd(),5,")
            r = await c.get(f"/fd/agent-apps/{app['id']}/entries", headers=_hdr(MEMBER))
            assert r.status_code == 404
            # No datastore file on this deck: the agent's rows, nothing to narrow.
            assert data["narrowing"] is False
            r = await c.get(f"/fd/agent-apps/{app['id']}/entries/values",
                            params={"col": "activity"}, headers=_hdr(OWNER))
            assert r.status_code == 409


# ── Entries: searched, sorted and filtered from the agent's datastore ─────

ENTRY_ROWS = [   # (activity, minutes, saved_at, who saved it, their name then)
    ("run", 30, "2026-01-01T08:00:00Z", "", ""),
    ("swim", 45, "2026-01-02T08:00:00Z", MEMBER, "Mia"),
    ("Run fast", 10, "2026-01-03T08:00:00Z", MEMBER, "Mia"),
    ("yoga", 60, "2026-01-04T08:00:00Z", "u-ghost", "Gina"),
]


async def _fill_store(table: str) -> None:
    """The agent's datastore file, where the deck reads it, with rows saved
    by the owner, a member and someone who left."""
    import sqlite3

    from captain_claw.datastore import DatastoreManager
    from captain_claw.flight_deck import server

    path = server.DATA_DIR / "helper" / "data" / "home-config-parent" / ".captain-claw" / "datastore.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    mgr = DatastoreManager(db_path=path)
    await mgr.create_table(table, [{"name": "activity", "type": "text"}, {"name": "minutes", "type": "integer"},
                                   {"name": "saved_at", "type": "datetime"}])
    await mgr.insert_rows(table, [{"activity": a, "minutes": m, "saved_at": t} for a, m, t, _, _ in ENTRY_ROWS])
    await mgr.close()
    with sqlite3.connect(path) as conn:
        for i, (_, _, _, uid, name) in enumerate(ENTRY_ROWS, start=1):
            conn.execute(f'UPDATE "ds_{table}" SET "_created_by" = ?, "_created_by_name" = ? WHERE "_id" = ?',
                         (uid, name, i))


class TestEntriesView:
    async def test_search_sort_and_filters_read_the_agents_datastore(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            await _fill_store(app["table_name"])
            agent.owner_calls.clear()
            url = f"/fd/agent-apps/{app['id']}/entries"

            async def ids(**params) -> list[int]:
                if "filters" in params:
                    params["filters"] = json.dumps(params["filters"])
                r = await c.get(url, params=params, headers=_hdr(OWNER))
                assert r.status_code == 200, r.text
                return [row["_id"] for row in r.json()["rows"]]

            r = await c.get(url, headers=_hdr(OWNER))
            data = r.json()
            assert data["narrowing"] is True and data["total"] == data["all_total"] == 4
            assert data["columns"] == ["_id", "activity", "minutes", "saved_at"]
            assert data["types"]["minutes"] == "integer"
            assert [row["_id"] for row in data["rows"]] == [4, 3, 2, 1]      # newest first
            assert [row["_who"]["name"] for row in data["rows"]] == [
                "Gina (former member)", "Mia Member", "Mia Member", "You"]
            assert all("__by" not in row and "_created_by" not in row for row in data["rows"])

            # Search: every word somewhere in the record, or in who saved it.
            r = await c.get(url, params={"q": "RUN"}, headers=_hdr(OWNER))
            assert [row["_id"] for row in r.json()["rows"]] == [3, 1]
            assert (r.json()["total"], r.json()["all_total"]) == (2, 4)
            assert await ids(q="mia") == [3, 2]
            assert await ids(q="mia fast") == [3]
            # Sort by a column, or by who saved it.
            assert await ids(sort="minutes", dir="desc") == [4, 2, 1, 3]
            assert await ids(sort="activity", dir="asc") == [1, 3, 2, 4]
            assert await ids(sort="_who", dir="asc") == [4, 3, 2, 1]
            # Filters: the Data library's on a column, and on "Saved by" by name.
            assert await ids(filters=[{"col": "minutes", "op": "gte", "value": "30", "kind": "number"}]) == [4, 2, 1]
            assert await ids(filters=[{"col": "_who", "op": "in", "values": ["You", "gina (former member)"],
                                       "kind": "text"}]) == [4, 1]
            assert await ids(filters=[{"col": "_who", "op": "not_in", "values": ["You"], "kind": "text"}]) == [4, 3, 2]
            assert await ids(filters=[{"col": "_who", "op": "contains", "value": "mia", "kind": "text"},
                                      {"col": "minutes", "op": "lt", "value": "20", "kind": "number"}]) == [3]
            assert await ids(q="yoga", filters=[{"col": "_who", "op": "eq", "value": "You", "kind": "text"}]) == []
            for bad in ([{"col": "nope", "op": "eq", "value": "x", "kind": "text"}],
                        [{"col": "_who", "op": "top", "value": "2", "kind": "text"}], {"col": "minutes"}):
                r = await c.get(url, params={"filters": json.dumps(bad)}, headers=_hdr(OWNER))
                assert r.status_code == 400, bad

            # The pickers: names with their counts, a column's values.
            vals = f"{url}/values"
            r = await c.get(vals, params={"col": "_who"}, headers=_hdr(OWNER))
            assert r.json()["values"] == [{"value": "Mia Member", "count": 2},
                                          {"value": "Gina (former member)", "count": 1},
                                          {"value": "You", "count": 1}]
            r = await c.get(vals, params={"col": "_who", "q": "run"}, headers=_hdr(OWNER))
            assert r.json()["values"] == [{"value": "Mia Member", "count": 1}, {"value": "You", "count": 1}]
            r = await c.get(vals, params={"col": "_who", "search": "gin"}, headers=_hdr(OWNER))
            assert [v["value"] for v in r.json()["values"]] == ["Gina (former member)"]
            r = await c.get(vals, params={"col": "minutes", "kind": "number"}, headers=_hdr(OWNER))
            assert (r.json()["min"], r.json()["max"], r.json()["distinct"]) == (10, 60, 4)
            r = await c.get(vals, params={"col": "nope"}, headers=_hdr(OWNER))
            assert r.status_code == 400

            # The CSV is what Entries shows: the same search, filters and order.
            r = await c.get(f"{url}/export", params={"q": "run", "sort": "minutes", "dir": "asc"}, headers=_hdr(OWNER))
            lines = r.text.lstrip("\ufeff").splitlines()
            assert lines[0] == "Saved by,_id,activity,minutes,saved_at"
            assert [ln.split(",")[:3] for ln in lines[1:]] == [["Mia Member", "3", "Run fast"], ["You", "1", "run"]]

            # Read from the file: the agent wasn't asked (or woken).
            assert not [call for call in agent.owner_calls if "/rows" in call[1]]
            # Only the owner.
            for who in (MEMBER, OTHER):
                assert (await c.get(url, headers=_hdr(who))).status_code == 404
                assert (await c.get(f"{url}/values", params={"col": "_who"}, headers=_hdr(who))).status_code == 404


# ── The people it is shared with ─────────────────────────────────────────


class TestMembers:
    async def test_a_member_opens_an_app_and_keeps_records(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            r = await c.get("/fd/agent-apps/use", params={"ref": REF}, headers=_hdr(MEMBER))
            assert r.status_code == 404                      # not shared yet
            await _share(c)
            r = await c.get("/fd/agent-apps/use", params={"ref": REF}, headers=_hdr(MEMBER))
            assert r.json() == {"apps": [{"id": app["id"], "name": "Workout log", "icon": "",
                                          "description": "", "chat": True, "version": 1}]}
            r = await c.get("/fd/shared-agents", headers=_hdr(MEMBER))
            assert [a["apps"] for a in r.json()["agents"]] == [1]

            r = await c.post(f"/fd/agent-apps/use/{app['id']}/open", headers=_hdr(MEMBER))
            opened = r.json()
            assert opened["app"]["name"] == "Workout log" and "html" not in opened["app"]
            assert opened["fields"][-1] == apps.STAMP_COLUMN
            r = await c.get(opened["url"])
            assert r.status_code == 200 and "<h1>Log</h1>" in r.text
            csp = r.headers["content-security-policy"]
            assert "connect-src 'none'" in csp and "sandbox allow-scripts" in csp
            assert r.headers["cache-control"] == "no-store"

            base = f"/fd/agent-apps/use/{app['id']}/records"
            r = await c.post(base, json={"rows": [{"activity": "run"}]}, headers=_hdr(MEMBER))
            assert r.json() == {"rows": [{"_id": 1, "activity": "run"}]}
            r = await c.get(base, params={"order": "oldest", "limit": 9999}, headers=_hdr(MEMBER))
            assert r.json() == {"rows": [{"_id": 1, "activity": "run"}], "total": 1}
            r = await c.post(f"{base}/1", json={"values": {"minutes": 3}}, headers=_hdr(MEMBER))
            assert r.json() == {"row": {"_id": 1, "minutes": 3}}
            r = await c.post(f"{base}/1/delete", headers=_hdr(MEMBER))
            assert r.json() == {"ok": True}
            path = "/api/speaker/datastore/app/app_workout_log/rows"
            assert [(u, m, p) for u, m, p, _q, _b in agent.member_calls] == [
                (MEMBER, "POST", path), (MEMBER, "GET", path),
                (MEMBER, "POST", path + "/update"), (MEMBER, "POST", path + "/delete")]
            assert agent.member_calls[1][3] == {"limit": routes.RECORDS_LIMIT_MAX, "offset": 0,
                                                "order_dir": "asc"}
            assert agent.member_calls[3][4] == {"id": 1}

    async def test_who_may_not(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            await _share(c)
            for who in (OWNER, OTHER):
                r = await c.post(f"/fd/agent-apps/use/{app['id']}/open", headers=_hdr(who))
                assert r.status_code == 404, who
                r = await c.post(f"/fd/agent-apps/use/{app['id']}/records", json={"rows": [{"a": 1}]},
                                 headers=_hdr(who))
                assert r.status_code == 404, who
            await c.put(f"/fd/agent-apps/{app['id']}", json={"enabled": False}, headers=_hdr(OWNER))
            r = await c.post(f"/fd/agent-apps/use/{app['id']}/open", headers=_hdr(MEMBER))
            assert r.status_code == 404
            r = await c.get("/fd/agent-apps/use", params={"ref": REF}, headers=_hdr(MEMBER))
            assert r.json() == {"apps": []}
            assert agent.member_calls == []

    async def test_the_frame_needs_its_signed_address(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            good = apps.frame_url(app)
            r = await c.get(good.replace("&s=", "&s=0"))
            assert r.status_code == 403 and "expired" in r.text and "<h1>" not in r.text
            r = await c.get(apps.frame_url(app, now=time.time() - apps.TICKET_TTL_S - 5))
            assert r.status_code == 403
            r = await c.get(f"/fd/app-frames/{app['id']}")
            assert r.status_code == 403
            await c.delete(f"/fd/agent-apps/{app['id']}", headers=_hdr(OWNER))
            r = await c.get(good)
            assert r.status_code == 404


# ── The app check on HTML the owner brought ─────────────────────────────


class TestCheck:
    async def test_the_owner_checks_html_they_brought(self, deck, agent, monkeypatch):
        from captain_claw.flight_deck import app_check

        seen = []

        async def browser(html, manifest, report):
            seen.append(manifest.get("table"))
            report.notes.append("browser ran")

        monkeypatch.setattr(app_check, "check_in_browser", browser)
        async with _client() as c:
            r = await c.post("/fd/agent-apps/check", json={"ref": REF, "html": HTML}, headers=_hdr(OWNER))
            out = r.json()
            assert r.status_code == 200 and out["ok"] is False
            assert any("captain.list()" in e for e in out["errors"]), out
            assert out["notes"] == ["browser ran"] and seen == ["app_workouts"]
            good = HTML.replace("<h1>Log</h1>", "<h1>Log</h1><script>captain.list()</script>")
            r = await c.post("/fd/agent-apps/check", json={"ref": REF, "html": good}, headers=_hdr(OWNER))
            assert r.json()["ok"] is True
            r = await c.post("/fd/agent-apps/check", json={"ref": REF, "html": "  "}, headers=_hdr(OWNER))
            assert r.status_code == 400
            for who in (MEMBER, OTHER):
                r = await c.post("/fd/agent-apps/check", json={"ref": REF, "html": HTML}, headers=_hdr(who))
                assert r.status_code == 404, who
            assert agent.owner_calls == []          # nothing reaches the agent

    async def test_a_slow_browser_check_stops_and_the_file_check_stays(self, deck, agent, monkeypatch):
        import asyncio

        from captain_claw.flight_deck import app_check

        async def slow(html, manifest, report):
            await asyncio.sleep(5)

        monkeypatch.setattr(app_check, "check_in_browser", slow)
        monkeypatch.setattr(routes, "CHECK_TIMEOUT_S", 0.05)
        async with _client() as c:
            r = await c.post("/fd/agent-apps/check", json={"ref": REF, "html": HTML}, headers=_hdr(OWNER))
            out = r.json()
            assert any("captain.list()" in e for e in out["errors"])
            assert any("took too long" in n for n in out["notes"])


# ── The owner, using their own apps ─────────────────────────────────────


class TestOwnerUse:
    async def test_the_owner_uses_an_app_with_their_own_records(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            r = await c.get("/fd/shared-agents", headers=_hdr(OWNER))
            assert r.json()["my_apps"] == {REF: 1}
            r = await c.get("/fd/agent-apps/live", params={"ref": REF}, headers=_hdr(OWNER))
            assert r.json() == {"apps": [{"id": app["id"], "name": "Workout log", "icon": "",
                                          "description": "", "chat": True, "version": 1}]}
            r = await c.post(f"/fd/agent-apps/{app['id']}/open", headers=_hdr(OWNER))
            opened = r.json()
            assert opened["app"]["name"] == "Workout log" and opened["fields"][-1] == apps.STAMP_COLUMN
            r = await c.get(opened["url"])
            assert r.status_code == 200 and "<h1>Log</h1>" in r.text

            agent.owner_calls.clear()
            agent.owner_params.clear()
            base = f"/fd/agent-apps/{app['id']}/records"
            r = await c.post(base, json={"rows": [{"activity": "run"}]}, headers=_hdr(OWNER))
            assert r.json() == {"rows": [{"_id": 1, "activity": "run"}]}
            r = await c.get(base, params={"order": "oldest", "limit": 9999}, headers=_hdr(OWNER))
            assert r.json() == {"rows": [{"_id": 1, "activity": "run"}], "total": 1}
            r = await c.post(f"{base}/1", json={"values": {"minutes": 3}}, headers=_hdr(OWNER))
            assert r.json() == {"row": {"_id": 1, "activity": "run", "minutes": 3}}
            r = await c.post(f"{base}/1/delete", headers=_hdr(OWNER))
            assert r.json() == {"ok": True}
            # The agent's owner routes, never a member's (no assertion: the owner's token).
            path = "/api/datastore/app/app_workout_log/rows"
            assert [(m, p) for m, p, _b in agent.owner_calls] == [
                ("POST", path), ("GET", path), ("POST", path + "/update"), ("POST", path + "/delete")]
            assert agent.owner_params[1] == {"limit": routes.RECORDS_LIMIT_MAX, "offset": 0, "order_dir": "asc"}
            assert agent.member_calls == []

    async def test_only_the_owner_and_only_a_live_app(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            await _share(c)
            base = f"/fd/agent-apps/{app['id']}"
            for who in (MEMBER, OTHER):
                r = await c.get("/fd/agent-apps/live", params={"ref": REF}, headers=_hdr(who))
                assert r.status_code == 404, who
                r = await c.post(f"{base}/open", headers=_hdr(who))
                assert r.status_code == 404, who
                r = await c.post(f"{base}/records", json={"rows": [{"activity": "a"}]}, headers=_hdr(who))
                assert r.status_code == 404, who
                r = await c.get("/fd/shared-agents", headers=_hdr(who))
                assert r.json()["my_apps"] == {}, who
            await c.put(base, json={"enabled": False}, headers=_hdr(OWNER))
            r = await c.get("/fd/agent-apps/live", params={"ref": REF}, headers=_hdr(OWNER))
            assert r.json() == {"apps": []}
            r = await c.post(f"{base}/open", headers=_hdr(OWNER))
            assert r.status_code == 404
            r = await c.get(f"{base}/records", headers=_hdr(OWNER))
            assert r.status_code == 404
            r = await c.get("/fd/shared-agents", headers=_hdr(OWNER))
            assert r.json()["my_apps"] == {}
            assert agent.own == [] and agent.member_calls == []

    async def test_the_agents_refusals_and_an_outdated_agent(self, deck, agent):
        async with _client() as c:
            app = (await _make(c))["app"]
            base = f"/fd/agent-apps/{app['id']}/records"
            r = await c.post(base, json={"rows": [{"nope": 1}]}, headers=_hdr(OWNER))
            assert r.status_code == 400 and r.json()["detail"] == "Unknown field: nope"
            r = await c.post(f"{base}/9", json={"values": {"minutes": 1}}, headers=_hdr(OWNER))
            assert r.status_code == 404 and r.json()["detail"] == "No such record"
            r = await c.post(base, json={"rows": []}, headers=_hdr(OWNER))
            assert r.status_code == 400
            agent.outdated = True
            r = await c.get(base, headers=_hdr(OWNER))
            assert r.status_code == 409 and r.json()["detail"] == apps.AGENT_OUTDATED

    async def test_the_skill_for_coding_agents(self, deck, agent):
        import io
        import zipfile

        async with _client() as c:
            await _make(c)
            r = await c.get("/fd/agent-apps/skill", params={"ref": REF}, headers=_hdr(OWNER))
            assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
            assert "captain-app-skill.zip" in r.headers["content-disposition"]
            z = zipfile.ZipFile(io.BytesIO(r.content))
            assert sorted(z.namelist()) == sorted([
                "captain-app/SKILL.md", "captain-app/check_app.py", "captain-app/harness.html",
                "captain-app/example/index.html", "captain-app/apps/app_workout_log.html"])
            skill = z.read("captain-app/SKILL.md").decode()
            assert skill.startswith("---\nname: captain-app\ndescription: ")
            assert apps.GUIDE in skill and "**Workout log**" in skill and "table `app_workout_log`" in skill
            assert z.read("captain-app/apps/app_workout_log.html").decode() == HTML
            for who in (MEMBER, OTHER):
                r = await c.get("/fd/agent-apps/skill", params={"ref": REF}, headers=_hdr(who))
                assert r.status_code == 404, who


# ── A public page's visitors ─────────────────────────────────────────────


class TestVisitors:
    async def test_a_visitor_opens_an_app_and_keeps_records(self, pdeck, agent):
        async with _client() as c:
            await _publish(c)
            app = (await _make(c, ADMIN))["app"]
            hidden = (await _make(c, ADMIN, name="Hidden", table="hidden", enabled=False))["app"]
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            guest = await _guest_id(pdeck.db, code["id"])

            r = await c.get(f"/fd/public/a/{SLUG}/apps", headers=_bearer(token))
            assert [a["id"] for a in r.json()["apps"]] == [app["id"]]
            r = await c.post(f"/fd/public/a/{SLUG}/apps/{app['id']}/open", headers=_bearer(token))
            assert r.status_code == 200 and r.json()["url"].startswith(f"/fd/app-frames/{app['id']}?")
            r = await c.post(f"/fd/public/a/{SLUG}/apps/{hidden['id']}/open", headers=_bearer(token))
            assert r.status_code == 404
            r = await c.get(f"/fd/public/a/{SLUG}/apps")
            assert r.status_code in (401, 403)

            base = f"/fd/public/a/{SLUG}/apps/{app['id']}/records"
            r = await c.post(base, json={"rows": [{"activity": "swim"}]}, headers=_bearer(token))
            assert r.status_code == 200, r.text
            r = await c.get(base, headers=_bearer(token))
            assert r.json()["total"] == 1
            r = await c.post(f"{base}/1/delete", headers=_bearer(token))
            assert r.json() == {"ok": True}
            assert {u for u, *_rest in agent.member_calls} == {guest}

            # Its owner reads the visitor's records by their code's name.
            agent.rows = [{"_id": 1, "activity": "swim",
                           "_creator": {"kind": "member", "user_id": guest, "name": "typed"}}]
            r = await c.get(f"/fd/agent-apps/{app['id']}/entries", headers=_hdr(ADMIN))
            who = r.json()["rows"][0]["_who"]
            assert who["kind"] == "visitor" and who["code_id"] == code["id"]


class TestTheChat:
    """A conversation's agent learns which apps are live for its person (its
    apps tool keeps their records from the chat), when it connects and again
    whenever the owner changes an app."""

    def _app(self, env, **over) -> dict:
        fields = {"name": "Workout log", "description": "Log workouts", "icon": "", "html": HTML,
                  "table_name": "app_log", "visitors": 1, "members": 1, "chat": 0, "enabled": 1,
                  "position": 0, "columns": json.dumps([{"name": "activity", "type": "text"},
                                                        {"name": "minutes", "type": "integer"}]),
                  **over}
        return env.portal.call(functools.partial(env.db.add_agent_app, agent_ref=REF,
                                                 owner_id=ADMIN, fields=fields))

    def test_sent_on_connect_and_on_every_change(self, pws):
        pws.agent.extra_welcome = {"speaker_apps": True}
        app = self._app(pws)
        self._app(pws, name="No fields", table_name="app_bare", columns="[]")
        token = _visitor_token(pws, name="Ana")
        cm, _s, _ = _open_visitor(pws, token)
        try:
            ctx, live = pws.agent.wait_frames(2)[:2]
            assert ctx["type"] == "fd_speaker_context"
            assert live == {"type": "fd_speaker_apps", "apps": [
                {"name": "Workout log", "description": "Log workouts", "table": "app_log",
                 "fields": [{"name": "activity", "type": "text"},
                            {"name": "minutes", "type": "integer"}]}]}
            # The owner switches it off: the open chat's agent hears at once.
            r = pws.client.put(f"{HTTP_FD}/fd/agent-apps/{app['id']}", json={"enabled": False},
                               headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert pws.agent.wait_frames(3)[2] == {"type": "fd_speaker_apps", "apps": []}
            r = pws.client.put(f"{HTTP_FD}/fd/agent-apps/{app['id']}", json={"enabled": True},
                               headers=_hdr(ADMIN))
            assert pws.agent.wait_frames(4)[3]["apps"][0]["name"] == "Workout log"
            r = pws.client.delete(f"{HTTP_FD}/fd/agent-apps/{app['id']}", headers=_hdr(ADMIN))
            assert r.status_code == 200
            assert pws.agent.wait_frames(5)[4] == {"type": "fd_speaker_apps", "apps": []}
        finally:
            cm.__exit__(None, None, None)
        assert not apps._OPEN

    def test_an_agent_from_before_gets_none(self, pws):
        self._app(pws)
        token = _visitor_token(pws, name="Ana")
        cm, _s, _ = _open_visitor(pws, token)
        try:
            assert pws.agent.wait_frames(1)[0]["type"] == "fd_speaker_context"
            time.sleep(0.3)
            assert [f["type"] for f in pws.agent.wait_frames(1)] == ["fd_speaker_context"]
        finally:
            cm.__exit__(None, None, None)
