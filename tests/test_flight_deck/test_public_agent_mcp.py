"""Public agents over MCP, P10 (docs/public-agents-plan.md §5.13).

Pinned here:

* the door at ``/a/<slug>/mcp``: no key → 401 naming where to sign in; the
  page's code as the key, or a token from the deck's OAuth sign-in for that
  page only; the owner's "Other AI agents" switch; wrong codes counted with
  the page's own sign-in, and past the limit no code is looked at;
* JSON-RPC: initialize (the client's name, the version, the instructions),
  ping, tools/list, a notification, a batch, an unknown tool or method;
* ``ask``: one turn on the visitor's chat over a socket Flight Deck holds,
  the assertion saying an AI agent sends it; the reply counted only after
  its message reached the agent; another turn's end is not this one's; files
  in (uploaded to the visitor's folder) and out (as signed links); a busy
  chat retried; one ask at a time, a gap between two, an hourly cap;
  ``check`` for a long one;
* ``read``, ``files`` and ``inbox`` on the visitor's own things;
* OAuth: sign in with a code; "make me a code" (an agent's code, the
  agents' daily limits); the token opens that page's door and nothing else,
  and a deleted code's refresh fails;
* the owner's settings for agents and agent codes.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest

from captain_claw.flight_deck import auth as fd_auth
from captain_claw.flight_deck import mcp_oauth_routes as oauth
from captain_claw.flight_deck import public_activity as activity
from captain_claw.flight_deck import public_agent_mcp as pam
from captain_claw.flight_deck import public_agent_routes as par
from captain_claw.flight_deck import public_agents as pa
from test_flight_deck.test_agent_sharing import ADMIN, HTTP_FD, REF, _client, _hdr
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    CODE_RE,
    SLUG,
    _codes,
    _guest_id,
    _make_code,
    _publish,
    _set,
    _visitor_token,
    pdeck,
    pws,
)
from test_flight_deck.test_visitor_browsers import _uploads

MCP = f"{HTTP_FD}/a/{SLUG}/mcp"
CALLBACK = "https://assistant.example/callback"


@pytest.fixture(autouse=True)
def _fresh_state():
    for store in (pam._TURNS, pam._RUNNING, pam._HOURLY, pam._LAST, pam._SESSIONS, pam._INBOX_SEEN):
        store.clear()
    pam._STARTING.clear()
    yield
    for store in (pam._TURNS, pam._RUNNING, pam._HOURLY, pam._LAST, pam._SESSIONS, pam._INBOX_SEEN):
        store.clear()
    pam._STARTING.clear()


# ── Unit ──────────────────────────────────────────────────────────────────


class TestScopes:
    def test_a_pages_scope_and_resource(self):
        assert pam.scope_of("helper") == "public:helper"
        assert pam.slug_of_scope("public:helper") == "helper"
        assert pam.slug_of_scope("mcp") == pam.slug_of_scope(None) == ""
        assert pam.resource_path("helper") == "/a/helper/mcp"
        assert pam.slug_of_resource("https://deck.example/a/helper/mcp") == "helper"
        assert pam.slug_of_resource("https://deck.example/a/helper/mcp/?x=1") == "helper"
        assert pam.slug_of_resource("/a/my-desk/mcp") == "my-desk"
        for other in ("https://deck.example/fd/mcp-server", "https://deck.example/a/helper",
                      "https://deck.example/a/Bad_Slug/mcp", "", None):
            assert pam.slug_of_resource(other) == ""

    def test_the_sign_in_is_for_the_door_the_client_names(self):
        assert oauth.scope_for("mcp", "https://deck.example/a/helper/mcp") == "public:helper"
        assert oauth.scope_for("mcp rooms", "https://deck.example/a/helper/mcp") == "public:helper"
        assert oauth.scope_for("mcp", "https://deck.example/fd/mcp-server") == "mcp"
        # Without a resource it is never a page's: a client can't ask its way in.
        assert oauth.scope_for("public:helper", "") == "mcp"


class TestSettings:
    def test_defaults_and_what_is_kept(self):
        assert pa.load_agents(None) == pa.AGENT_DEFAULTS and pa.AGENT_DEFAULTS["on"] is False
        assert pa.load_agents('{"on": true, "per_hour": 3}') == {**pa.AGENT_DEFAULTS, "on": True, "per_hour": 3}
        assert pa.load_agents("not json") == pa.AGENT_DEFAULTS
        assert pa.load_agents({"per_hour": -1, "messages_per_day": True}) == pa.AGENT_DEFAULTS

    def test_the_owners_change_is_checked(self):
        base = {"on": True, "per_hour": 9}
        assert pa.clean_agents({"per_hour": 0}, base=base) == {**pa.AGENT_DEFAULTS, "on": True, "per_hour": 0}
        assert pa.clean_agents({"on": False}, base=base)["per_hour"] == 9
        for bad in ({"on": "yes"}, {"per_hour": pa.AGENT_PER_HOUR_MAX + 1}, {"per_hour": True},
                    {"per_hour": -1}, "on"):
            with pytest.raises(ValueError):
                pa.clean_agents(bad)


class TestFilesIn:
    def _b64(self, data: bytes) -> str:
        return base64.b64encode(data).decode()

    def test_good_files(self):
        out = pam._files_in([{"name": "../notes.txt", "content_base64": self._b64(b"hi")}])
        assert out == [("notes.txt", b"hi")]
        assert pam._files_in(None) == []

    @pytest.mark.parametrize("raw, says", [
        ("notes.txt", "must be a list"),
        ([{"name": "run.exe", "content_base64": "aGk="}], "this page takes"),
        ([{"name": "", "content_base64": "aGk="}], "needs a name"),
        ([{"name": ".env", "content_base64": "aGk="}], "needs a name"),
        ([{"name": "a.txt", "content_base64": "not base64!"}], "isn't base64"),
        ([{"name": "a.txt"}], "content_base64 is missing"),
        ([{"name": "a.txt", "content_base64": "aGk="}] * (pam.MAX_FILES_IN + 1), "At most"),
    ])
    def test_bad_files(self, raw, says):
        with pytest.raises(pam.ToolError, match=says):
            pam._files_in(raw)

    def test_sizes(self, monkeypatch):
        monkeypatch.setattr(pam, "FILE_IN_MAX_BYTES", 10)
        monkeypatch.setattr(pam, "FILES_IN_TOTAL_BYTES", 15)
        with pytest.raises(pam.ToolError, match="over"):
            pam._files_in([{"name": "a.txt", "content_base64": self._b64(b"x" * 11)}])
        with pytest.raises(pam.ToolError, match="in all"):
            pam._files_in([{"name": f"{n}.txt", "content_base64": self._b64(b"x" * 8)} for n in "ab"])


def test_paths_below_saved():
    assert activity.saved_rel("/srv/fd-data/helper/workspace/saved/reports/plan.md") == "reports/plan.md"
    assert activity.saved_rel("file:///workspace/saved/a.html") == "a.html"
    assert activity.saved_rel("./saved/b.pdf") == activity.saved_rel("saved/b.pdf") == "b.pdf"
    assert activity.saved_rel("/tmp/elsewhere.txt") == ""
    assert activity.made_paths("write", "Written 9 chars (1 lines) to /x/workspace/saved/p.html") == [
        "/x/workspace/saved/p.html"]
    assert activity.made_paths("write", "Error: no") == []


# ── The door ──────────────────────────────────────────────────────────────


def _agents_on(env, **kw) -> dict:
    r = env.client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "agents": {"on": True, **kw}},
                       headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text
    return r.json()


def _rpc(env, key: str, method: str, params: dict | None = None, *, session: str = "",
         rid: int = 1) -> httpx.Response:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if session:
        headers["Mcp-Session-Id"] = session
    return env.client.post(MCP, headers=headers,
                           json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})


def _call(env, key: str, name: str, session: str = "", **args) -> tuple[bool, object]:
    r = _rpc(env, key, "tools/call", {"name": name, "arguments": args}, session=session)
    assert r.status_code == 200, r.text
    result = r.json()["result"]
    text = result["content"][0]["text"]
    return result["isError"], (text if result["isError"] else json.loads(text))


def _initialize(env, key: str, name: str = "Claude Code") -> str:
    r = _rpc(env, key, "initialize", {"protocolVersion": "2025-06-18",
                                      "clientInfo": {"name": "claude-code", "title": name}})
    assert r.status_code == 200, r.text
    return r.headers["mcp-session-id"]


def _chats(env, n: int, timeout: float = 5.0) -> list[dict]:
    """The first *n* chat frames the fake agent got."""
    end = time.monotonic() + timeout
    while True:
        chats = [f for _, f in list(env.agent.frames) if f.get("type") == "chat"]
        if len(chats) >= n or time.monotonic() > end:
            assert len(chats) >= n, env.agent.frames
            return chats
        time.sleep(0.02)


def _answer(env, conn: int, chat: dict, reply: str, *, echo: bool = True, extra: list[dict] = ()) -> None:
    if echo:
        env.agent.push(conn, {"type": "chat_message", "role": "user", "content": chat["content"],
                              "via_agent": {"name": "Claude Code"}})
    env.agent.push(conn, {"type": "chat_message", "role": "assistant", "content": reply})
    for frame in extra:
        env.agent.push(conn, frame)
    env.agent.push(conn, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})


class TestDoor:
    def test_no_key_says_where_to_sign_in(self, pws):  # noqa: F811
        _agents_on(pws)
        r = _rpc(pws, "", "initialize")
        assert r.status_code == 401 and r.json()["error"] == "signed_out"
        meta = r.headers["www-authenticate"]
        assert meta.startswith('Bearer resource_metadata="') and meta.endswith(
            '/.well-known/oauth-protected-resource/a/helper/mcp"')
        prm = pws.client.get(f"{HTTP_FD}/.well-known/oauth-protected-resource/a/{SLUG}/mcp").json()
        assert prm["resource"].endswith("/a/helper/mcp") and prm["scopes_supported"] == ["public:helper"]
        assert pws.client.get(MCP).status_code == 405
        assert pws.client.delete(MCP).status_code == 405

    def test_the_owner_lets_agents_in(self, pws):  # noqa: F811
        key = pws.code["code"]
        r = _rpc(pws, key, "initialize")
        assert r.status_code == 403 and r.json()["error"] == "agents_off"
        page = pws.client.get(f"{HTTP_FD}/fd/public/a/{SLUG}").json()
        assert page["mcp"] == ""
        _agents_on(pws)
        assert pws.client.get(f"{HTTP_FD}/fd/public/a/{SLUG}").json()["mcp"] == "/a/helper/mcp"
        r = _rpc(pws, key, "initialize", {"protocolVersion": "1999-01-01", "clientInfo": {"name": "x"}})
        assert r.status_code == 200, r.text
        result = r.json()["result"]
        assert result["protocolVersion"] == pam.PROTOCOL_VERSIONS[0]
        assert result["capabilities"] == {"tools": {"listChanged": False}}
        assert "Call about first" in result["instructions"]
        assert r.headers["mcp-session-id"] and r.headers["cache-control"] == "no-store"
        # Off again: the same key is refused.
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents", json={"ref": REF, "agents": {"on": False}},
                           headers=_hdr(ADMIN))
        assert r.status_code == 200
        assert _rpc(pws, key, "ping").status_code == 403

    def test_a_paused_page_and_a_revoked_code(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        assert _rpc(pws, key, "ping").json()["result"] == {}
        r = pws.client.patch(f"{HTTP_FD}/fd/public-agents/codes/{pws.code['id']}",
                             json={"active": False}, headers=_hdr(ADMIN))
        assert r.status_code == 200, r.text
        assert _rpc(pws, key, "ping").status_code in (401, 403)

    def test_wrong_codes_count_with_the_pages_sign_in(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        monkeypatch.setattr(par, "REDEEM_LIMIT", (3, 60.0))
        for _ in range(3):
            assert _rpc(pws, "AAAA-BBBB-CCCC", "ping").status_code in (401, 403, 404)
        # Past the limit even the right code isn't looked at.
        r = _rpc(pws, pws.code["code"], "ping")
        assert r.status_code == 429 and r.json()["error"] == "rate_limited"
        # A right code doesn't count: on another network it still works.
        monkeypatch.setattr(par, "_redeem_net", None)
        monkeypatch.setattr(par, "_redeem_hourly", None)
        monkeypatch.setattr(par, "_redeem_page", None)
        for _ in range(5):
            assert _rpc(pws, pws.code["code"], "ping").status_code == 200

    def test_not_a_code_nor_a_token(self, pws):  # noqa: F811
        _agents_on(pws)
        assert _rpc(pws, "hello there", "ping").status_code == 401
        other_page = fd_auth.create_mcp_access_token("someone", "cid", "public:other-page")
        assert _rpc(pws, other_page, "ping").status_code == 401
        fleet = fd_auth.create_mcp_access_token(ADMIN, "cid", "mcp")
        assert _rpc(pws, fleet, "ping").status_code == 401

    def test_json_rpc(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        tools = _rpc(pws, key, "tools/list").json()["result"]["tools"]
        assert [t["name"] for t in tools] == ["about", "ask", "check", "read", "files", "inbox"]
        assert all(t["inputSchema"]["type"] == "object" for t in tools)
        assert _rpc(pws, key, "nope").json()["error"]["code"] == -32601
        r = _rpc(pws, key, "tools/call", {"name": "nope"})
        assert r.json()["error"]["code"] == -32602
        h = {"Authorization": f"Bearer {key}"}
        note = pws.client.post(MCP, headers=h, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert note.status_code == 202
        batch = pws.client.post(MCP, headers=h, json=[
            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}])
        assert [x["id"] for x in batch.json()] == [1, 2]
        bad = pws.client.post(MCP, headers=h, content=b"{not json")
        assert bad.status_code == 400 and bad.json()["error"]["code"] == -32700

    def test_about(self, pws):  # noqa: F811
        _agents_on(pws, per_hour=7)
        err, out = _call(pws, pws.code["code"], "about")
        assert not err
        assert out["agent"]["page"].endswith("/a/helper") and out["you"]["code_for"] == "person"
        assert out["agent_limits"] == {"messages_per_hour": 7, "left_this_hour": 7,
                                       "seconds_between_asks": pam.MIN_GAP_S}
        assert [c["chat"] for c in out["chats"]] == ["A", "B", "C"]
        assert "messages" in json.dumps(out["allowance_today"])


# ── ask ───────────────────────────────────────────────────────────────────


class TestAsk:
    def test_a_turn_as_the_visitor_from_their_agent(self, pws, monkeypatch):  # noqa: F811
        from captain_claw.flight_deck import visitor_push

        spawned: list = []
        monkeypatch.setattr(visitor_push, "_spawn", lambda coro: (spawned.append(coro), coro.close()))
        _agents_on(pws)
        key = pws.code["code"]
        gid = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        session = _initialize(pws, key)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, key, "ask", session, message="What's on tonight?")
            chat = _chats(pws, 1)[0]
            assert chat["content"] == "What's on tonight?"
            p = pws.agent.wait_requests(1)[0]["payload"]
            assert p["sub"] == gid and p["lane"] == "A"
            assert p["kind"] == "public" and p["via"] == "agent" and p["via_name"] == "Claude Code"
            # Before its message reached the agent, a reply is another one's;
            # another turn's end (the visitor's open page) isn't this one's.
            pws.agent.push(0, {"type": "chat_message", "role": "assistant", "content": "Not this one."})
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": "from-the-page"})
            _answer(pws, 0, chat, "A concert at eight.", extra=[
                {"type": "chat_message", "role": "file", "content": "/workspace/saved/visit/plan.md"},
                {"type": "monitor", "tool_name": "write",
                 "output": "Written 9 chars (1 lines) to /srv/x/workspace/saved/visit/map.html"}])
            err, out = fut.result(10)
        assert not err, out
        assert out["status"] == "done" and out["chat"] == "A" and out["reply"] == "A concert at eight."
        assert [f["path"] for f in out["files"]] == ["saved/visit/plan.md", "saved/visit/map.html"]
        link = out["files"][0]["download"]
        assert "/fd/public/a/helper/files/download?id=visit%2Fplan.md&token=" in link
        assert out["links_expire_in_s"] == pam.LINK_TTL_S
        # The link is the visitor's, for that page: it opens their file route.
        token = parse_qs(urlsplit(link).query)["token"][0]
        claims = fd_auth.decode_public_token(token)
        assert claims and claims["sub"] == gid
        assert pws.portal.call(pws.db.get_public_code, pws.code["id"])["last_seen_at"]
        assert spawned == []      # no "a reply is in" on the person's phone: their agent has it

    def test_a_long_answer_and_check(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        monkeypatch.setattr(pam, "WAIT_S", 0.2)
        err, out = _call(pws, key, "ask", message="Plan my week", chat="b")
        assert not err and out["status"] == "working" and out["chat"] == "B" and out["turn"]
        assert "check" in out["next"]
        # Only one at a time.
        err, said = _call(pws, key, "ask", message="And another")
        assert err and "still being answered" in said and out["turn"] in said
        chat = _chats(pws, 1)[0]
        _answer(pws, 0, chat, "Monday: rest.")
        monkeypatch.setattr(pam, "WAIT_S", 5.0)
        err, done = _call(pws, key, "check", turn=out["turn"])
        assert not err and done["status"] == "done" and done["reply"] == "Monday: rest."
        # Another code's agent can't read this turn.
        other = _make_code(pws)
        err, said = _call(pws, other["code"], "check", turn=out["turn"])
        assert err and "No such turn" in said

    def test_a_gap_and_an_hourly_cap(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws, per_hour=2)
        key = pws.code["code"]
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, key, "ask", message="One")
            _answer(pws, 0, _chats(pws, 1)[0], "1")
            assert fut.result(10)[1]["status"] == "done"
        err, said = _call(pws, key, "ask", message="Two")
        assert err and said.startswith("Wait ") and said.endswith("before the next ask.")
        monkeypatch.setattr(pam, "MIN_GAP_S", 0)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, key, "ask", message="Two")
            _answer(pws, 1, _chats(pws, 2)[1], "2")
            assert fut.result(10)[1]["status"] == "done"
        err, said = _call(pws, key, "ask", message="Three")
        assert err and "2 messages an hour" in said
        _err, about = _call(pws, key, "about")
        assert about["agent_limits"]["left_this_hour"] == 0
        # Another code has its own hour.
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, _make_code(pws)["code"], "ask", message="Mine")
            _answer(pws, 2, _chats(pws, 3)[2], "yours")
            assert fut.result(10)[1]["reply"] == "yours"

    def test_a_busy_chat_is_asked_again(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        monkeypatch.setattr(pam, "_busy_pause", lambda tries: 0.0)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, pws.code["code"], "ask", message="Hello?")
            first = _chats(pws, 1)[0]
            pws.agent.push(0, {"type": "error", "code": "busy", "message": "Still answering"})
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": first["_fd_turn"]})
            again = _chats(pws, 2)[1]
            assert again["content"] == "Hello?" and again["_fd_turn"] != first["_fd_turn"]
            _answer(pws, 0, again, "Hi.")
            err, out = fut.result(10)
        assert not err and out["status"] == "done" and out["reply"] == "Hi."

    def test_a_refusal_is_told(self, pws):  # noqa: F811
        _agents_on(pws)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, pws.code["code"], "ask", message="Hello?")
            chat = _chats(pws, 1)[0]
            pws.agent.push(0, {"type": "error", "code": "not_allowed", "message": "Not on this page"})
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
            err, out = fut.result(10)
        assert not err and out["status"] == "error" and out["error"] == "Not on this page"

    def test_files_go_to_the_visitors_folder(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        uploads = _uploads(monkeypatch)
        data = base64.b64encode(b"Guest list: 12").decode()
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_call, pws, pws.code["code"], "ask", message="Seat them",
                            files=[{"name": "guests.txt", "content_base64": data}])
            chat = _chats(pws, 1)[0]
            assert chat["content"] == "Seat them\n\n[Attached file: guests.txt → saved/uploads/visit/guests.txt]"
            _answer(pws, 0, chat, "Done.")
            err, out = fut.result(10)
        assert not err and out["reply"] == "Done."
        assert uploads == ["guests.txt"]

    def test_what_isnt_asked(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        for args, says in (({}, "Write a message"), ({"message": "x", "chat": "D"}, "chat is A, B or C"),
                           ({"message": "x" * (pam.MESSAGE_MAX + 1)}, "at most")):
            err, said = _call(pws, key, "ask", **args)
            assert err and says in said
        assert pws.agent.frames == [] and pam._HOURLY == {}


# ── read, files, inbox ────────────────────────────────────────────────────


class TestTheVisitorsThings:
    def test_read(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        err, out = _call(pws, key, "read")
        assert not err and out == {"chat": "A", "messages": [], "note": "Nothing in this chat yet."}
        gid = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        digest = activity.Digest(id="s1", guest_id=gid, lane="B", typed_name="", created_at="", updated_at="")
        monkeypatch.setattr(activity, "sessions", lambda slug, guests: [digest])
        items = [
            {"kind": "user", "ts": "2026-12-07T09:00:00+00:00", "text": "Hi", "files": []},
            {"kind": "user", "ts": "2026-12-07T09:01:00+00:00", "text": "Plan it", "files": [],
             "agent": "Claude Code"},
            {"kind": "step", "text": "thinking"},
            {"kind": "reply", "ts": "2026-12-07T09:02:00+00:00", "text": "Planned.", "files": ["p.md"]},
            {"kind": "owner", "name": "Olga", "text": "We close early."},
            {"kind": "user", "text": "⏰ Scheduled task: check", "scheduled": True, "files": []},
        ]
        seen = {}

        def transcript(slug, visitors, sid):
            seen["visitors"], seen["sid"] = visitors, sid
            return {"items": items}

        monkeypatch.setattr(activity, "transcript", transcript)
        err, out = _call(pws, key, "read", chat="b", limit=4)
        assert not err and out["chat"] == "B" and out["earlier"] == 1
        title = pws.client.get(f"{HTTP_FD}/fd/public/a/{SLUG}").json()["title"]
        assert [m["from"] for m in out["messages"]] == [
            "visitor's agent (Claude Code)", title, "owner (Olga)", "scheduled task"]
        assert out["messages"][1]["files"] == ["p.md"] and out["messages"][0]["at"].startswith("2026-12-07")
        assert seen["sid"] == "s1" and list(seen["visitors"]) == [gid]
        err, said = _call(pws, key, "read", limit=0)
        assert err and "limit is 1 to" in said

    def test_files(self, pws, monkeypatch):  # noqa: F811
        from captain_claw.flight_deck import shared_workspace_routes as swr

        _agents_on(pws)
        gid = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        asked = {}

        async def list_files(*, ref, user):
            asked["ref"], asked["user"] = ref, user["id"]
            return {"files": [{"id": "uploads/visit/guests.txt", "filename": "guests.txt", "size": 14,
                               "modified": "2026-12-07T09:00:00+00:00"}, {"id": "../escape"}]}

        monkeypatch.setattr(swr, "list_files", list_files)
        err, out = _call(pws, pws.code["code"], "files")
        assert not err and asked == {"ref": REF, "user": gid}
        assert [f["path"] for f in out["files"]] == ["saved/uploads/visit/guests.txt"]
        assert "id=uploads%2Fvisit%2Fguests.txt&token=" in out["files"][0]["view"]

    def test_inbox(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        monkeypatch.setattr(activity, "sessions", lambda slug, guests: [])
        pws.portal.call(lambda: pws.db.add_public_owner_message(
            code_id=pws.code["id"], agent_ref=REF, owner_id=ADMIN, text="We close at ten.",
            lane="A", session_id="s1", delivered=""))
        err, out = _call(pws, key, "inbox")
        assert not err and [i["text"] for i in out["items"]] == ["We close at ten."]
        assert out["items"][0]["kind"] == "owner_message"
        # Since the last call: nothing new.
        err, out = _call(pws, key, "inbox")
        assert out["items"] == []
        err, out = _call(pws, key, "inbox", since="2020-01-01T00:00:00+00:00")
        assert len(out["items"]) == 1
        err, said = _call(pws, key, "inbox", since="yesterday-ish")
        assert err and "ISO" in said


# ── OAuth: sign in with the page's code ───────────────────────────────────


async def _register(c: httpx.AsyncClient, name: str = "Claude") -> str:
    r = await c.post("/register", json={"redirect_uris": [CALLBACK], "client_name": name})
    assert r.status_code in (200, 201), r.text
    return r.json()["client_id"]


def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(40)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


async def _authorize(c: httpx.AsyncClient, cid: str, challenge: str, slug: str = SLUG) -> httpx.Response:
    q = urlencode({"response_type": "code", "client_id": cid, "redirect_uri": CALLBACK, "state": "s",
                   "code_challenge": challenge, "code_challenge_method": "S256", "scope": "mcp",
                   "resource": f"http://fd.test/a/{slug}/mcp"})
    return await c.get(f"/authorize?{q}")


def _blob(page: str) -> str:
    return html.unescape(re.search(r"name=request value='([^']+)'", page).group(1))


async def _form(c: httpx.AsyncClient, path: str, **fields) -> httpx.Response:
    return await c.post(path, content=urlencode(fields),
                        headers={"Content-Type": "application/x-www-form-urlencoded"})


async def _exchange(c: httpx.AsyncClient, done: httpx.Response, cid: str, verifier: str) -> dict:
    assert done.status_code == 302, done.text
    code = parse_qs(urlsplit(done.headers["location"]).query)["code"][0]
    r = await _form(c, "/token", grant_type="authorization_code", code=code, redirect_uri=CALLBACK,
                    client_id=cid, code_verifier=verifier)
    assert r.status_code == 200, r.text
    return r.json()


async def _mcp(c: httpx.AsyncClient, token: str, method: str = "ping", path: str = f"/a/{SLUG}/mcp"):
    return await c.post(path, headers={"Authorization": f"Bearer {token}"},
                        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": {}})


class TestSignIn:
    async def test_with_a_code(self, pdeck):  # noqa: F811
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            cid = await _register(c)
            verifier, challenge = _pkce()
            page = await _authorize(c, cid, challenge)
            assert page.status_code == 403 and "take AI agents" in page.text
            assert (await _set(c, agents={"on": True})).status_code == 200
            page = await _authorize(c, cid, challenge)
            assert page.status_code == 200 and "Connect to" in page.text and "name=code" in page.text
            assert "Make me a code" not in page.text          # the page makes no codes
            blob = _blob(page.text)
            wrong = await _form(c, "/authorize", request=blob, decision="approve", code="AAAA-BBBB-CCCC")
            assert wrong.status_code in (401, 403, 404) and "Connect to" in wrong.text
            denied = await _form(c, "/authorize", request=blob, decision="deny", code=code["code"])
            assert denied.status_code == 302 and "error=access_denied" in denied.headers["location"]
            done = await _form(c, "/authorize", request=blob, decision="approve", code=code["code"])
            tok = await _exchange(c, done, cid, verifier)
            assert tok["scope"] == "public:helper"
            access = tok["access_token"]
            init = await _mcp(c, access, "initialize")
            assert init.status_code == 200, init.text
            # The client's registered name is the agent's name when it gives none.
            assert pam._SESSIONS[init.headers["mcp-session-id"]].client == "Claude"
            claims = fd_auth.decode_mcp_access_token(access)
            assert claims["sub"] == await _guest_id(pdeck.db, code["id"])
            # The token opens this page's door and nothing else on the deck.
            fleet = await c.post("/fd/mcp-server", headers={"Authorization": f"Bearer {access}"},
                                 json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert fleet.status_code == 401
            assert (await c.get("/fd/public-agents", params={"ref": REF},
                                headers={"Authorization": f"Bearer {access}"})).status_code == 401
            # Revoked: the token stops working at once.
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert (await _mcp(c, access)).status_code in (401, 403)
            # Deleted: the refresh fails.
            assert (await c.delete(f"/fd/public-agents/codes/{code['id']}", headers=_hdr(ADMIN))).status_code == 200
            r = await _form(c, "/token", grant_type="refresh_token", refresh_token=tok["refresh_token"],
                            client_id=cid)
            assert r.status_code == 400 and r.json()["error"] == "invalid_grant"

    async def test_make_me_a_code(self, pdeck):  # noqa: F811
        async with _client() as c:
            await _publish(c)
            assert (await _set(c, agents={"on": True, "messages_per_day": 4, "tokens_per_day": 9000},
                               auto_codes={"on": True})).status_code == 200
            cid = await _register(c)
            verifier, challenge = _pkce()
            page = await _authorize(c, cid, challenge)
            assert "Make me a code" in page.text
            made = await _form(c, "/authorize", request=_blob(page.text), decision="new")
            assert made.status_code == 200 and "Your code for" in made.text
            shown = re.search(r"[0-9A-Z]{4}-[0-9A-Z]{4}-[0-9A-Z]{4}", made.text).group(0)
            assert CODE_RE.match(shown)
            step = _blob(made.text)
            # The shown-once step can't be replayed as the first one.
            assert (await _form(c, "/authorize", request=step, decision="approve")).status_code == 400
            done = await _form(c, "/authorize/public", request=step, decision="approve")
            tok = await _exchange(c, done, cid, verifier)
            assert (await _mcp(c, tok["access_token"])).status_code == 200
            codes = (await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))).json()
            mine = next(x for x in codes["codes"] if x.get("code") == shown)
            assert mine["kind"] == "agent"
            assert mine["messages_per_day"] == 4 and mine["tokens_per_day"] == 9000

    async def test_a_page_that_takes_no_agents_makes_no_codes(self, pdeck):  # noqa: F811
        async with _client() as c:
            await _publish(c)
            assert (await _set(c, auto_codes={"on": True})).status_code == 200
            with pytest.raises(Exception) as exc:
                await par.make_agent_code(pdeck.db, SLUG)
            assert "AI agents" in str(getattr(exc.value, "detail", exc.value))


# ── The owner's settings ──────────────────────────────────────────────────


class TestOwner:
    async def test_settings_for_agents(self, pdeck):  # noqa: F811
        async with _client() as c:
            out = await _publish(c)
            assert out["public"]["agents"] == pa.AGENT_DEFAULTS
            assert out["public"]["mcp_path"] == "/a/helper/mcp"
            r = await _set(c, agents={"on": True, "per_hour": 12})
            assert r.status_code == 200, r.text
            assert r.json()["public"]["agents"] == {**pa.AGENT_DEFAULTS, "on": True, "per_hour": 12}
            r = await _set(c, agents={"per_hour": pa.AGENT_PER_HOUR_MAX + 1})
            assert r.status_code in (400, 422)
            r = await _set(c, agents={"messages_per_day": 3})
            assert r.json()["public"]["agents"]["per_hour"] == 12    # the rest kept

    async def test_codes_for_agents(self, pdeck):  # noqa: F811
        async with _client() as c:
            await _publish(c)
            await _set(c, agents={"messages_per_day": 6, "tokens_per_day": 7000})
            made = (await _codes(c, kind="agent"))[0]
            assert made["kind"] == "agent"
            assert made["messages_per_day"] == 6 and made["tokens_per_day"] == 7000
            person = (await _codes(c))[0]
            assert person["kind"] == "person"
            r = await c.post("/fd/public-agents/codes", json={"ref": REF, "count": 1, "kind": "robot"},
                             headers=_hdr(ADMIN))
            assert r.status_code in (400, 422)
            st = (await c.get("/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))).json()
            assert {x["kind"] for x in st["codes"]} == {"agent", "person"}
