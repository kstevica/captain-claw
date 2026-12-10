"""Public agents over A2A (public_agent_a2a.py, a2a_door.py).

Pinned here:

* the card at ``/a/<slug>/.well-known/agent-card.json`` (and its two other
  addresses): only while the page takes AI agents; the page's title, line
  and starters, never its owner; how to sign in (the code as a bearer, the
  deck's OAuth naming this door as the resource); v1.0 and v0.3 in one card,
  a pure v1.0 one when asked;
* the door at ``/a/<slug>/a2a``: the MCP door's sign-in and switch (no key →
  401 naming where to sign in);
* ``SendMessage`` (v1.0) and ``message/send`` (v0.3): one turn on the
  visitor's chat, the reply and files as artifacts and history; a context is
  a chat (metadata picks B, ``new`` starts it afresh);
* ``returnImmediately`` + ``GetTask``; ``SendStreamingMessage`` as events;
* the MCP door's limits: one turn at a time per code, across both doors (a
  refusal is a rejected task); a task is the caller's own; no cancel; no
  push notifications; an ended task takes no more messages; ``ListTasks``.
"""

from __future__ import annotations

import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlsplit

import pytest

from captain_claw.flight_deck import a2a_door as door
from captain_claw.flight_deck import public_agent_mcp as pam
from test_flight_deck.test_agent_sharing import ADMIN, HTTP_FD, REF, _hdr
from test_flight_deck.test_public_agent_mcp import _agents_on, _answer, _chats
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _make_code,
    pdeck,
    pws,
)
from test_flight_deck.test_visitor_browsers import _uploads

A2A = f"{HTTP_FD}/a/{SLUG}/a2a"
CARD = f"{HTTP_FD}/a/{SLUG}/.well-known/agent-card.json"


@pytest.fixture(autouse=True)
def _fresh_state():
    def clear():
        for store in (pam._TURNS, pam._RUNNING, pam._HOURLY, pam._LAST, door._TASKS, door._CONTEXTS):
            store.clear()
        pam._STARTING.clear()

    clear()
    yield
    clear()


def _rpc(env, key: str, method: str, params: dict | None = None, *, rid: int = 1, headers: dict | None = None):
    h = {"Authorization": f"Bearer {key}"} if key else {}
    return env.client.post(A2A, headers={**h, **(headers or {})},
                           json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})


def _msg(text: str, **kw) -> dict:
    return {"message": {"messageId": "m-1", "role": "ROLE_USER", "parts": [{"text": text}], **kw}}


def _send(env, key: str, text: str, **kw) -> dict:
    r = _rpc(env, key, "SendMessage", _msg(text, **kw))
    assert r.status_code == 200, r.text
    assert "result" in r.json(), r.json()
    return r.json()["result"]["task"]


class TestCard:
    def test_only_while_the_page_takes_agents(self, pws):  # noqa: F811
        r = pws.client.get(CARD)
        assert r.status_code == 404 and r.json()["error"] == "agents_off"
        _agents_on(pws)
        assert pws.client.get(CARD).status_code == 200
        for other in (f"/a/{SLUG}/.well-known/agent.json", f"/a/{SLUG}/agent-card.json"):
            assert pws.client.get(f"{HTTP_FD}{other}").json()["name"] == pws.client.get(CARD).json()["name"]
        assert pws.client.get(f"{HTTP_FD}/a/no-such-page/.well-known/agent-card.json").status_code == 404

    def test_what_it_says(self, pws):  # noqa: F811
        r = pws.client.put(f"{HTTP_FD}/fd/public-agents", headers=_hdr(ADMIN), json={
            "ref": REF, "agents": {"on": True},
            "settings": {"title": "Event desk", "tagline": "Tickets and times",
                         "starters": ["What's on tonight?", "Book two seats"]}})
        assert r.status_code == 200, r.text
        r = pws.client.get(CARD)
        assert r.headers["etag"] and "max-age=300" in r.headers["cache-control"]
        card = r.json()
        assert card["name"] == "Event desk" and card["description"] == "Tickets and times"
        door_url = card["url"]
        assert door_url.endswith(f"/a/{SLUG}/a2a") and card["preferredTransport"] == "JSONRPC"
        assert card["protocolVersion"] == "0.3.0"
        assert card["supportedInterfaces"] == [
            {"url": door_url, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"},
            {"url": door_url, "protocolBinding": "JSONRPC", "protocolVersion": "0.3"}]
        assert card["capabilities"] == {"streaming": True, "pushNotifications": False, "extendedAgentCard": False}
        skill = card["skills"][0]
        assert skill["examples"] == ["What's on tonight?", "Book two seats"]
        assert "access code" in skill["description"] and '{"chat": "B"}' in skill["description"]
        assert card["documentationUrl"].endswith(f"/a/{SLUG}")
        assert card["securitySchemes"]["code"] == {"type": "http", "scheme": "bearer", "bearerFormat": "access code",
                                                   "description": "This page's access code, sent as a bearer token."}
        flow = card["securitySchemes"]["oauth"]["flows"]["authorizationCode"]
        assert flow["scopes"] == {"public:helper": "Visit Event desk as one of its visitors"}
        assert parse_qs(urlsplit(flow["authorizationUrl"]).query)["resource"] == [door_url]
        assert card["security"] == [{"code": []}, {"oauth": ["public:helper"]}]
        # Never the owner, the agent's ref, host or port.
        text = json.dumps(card)
        assert REF not in text and ADMIN not in text and str(pws.agent.port) not in text
        # The same ETag again: nothing to send.
        assert pws.client.get(CARD, headers={"If-None-Match": r.headers["etag"]}).status_code == 304

    def test_a_pure_v1_card_when_asked(self, pws):  # noqa: F811
        _agents_on(pws)
        for asked in ({"headers": {"A2A-Version": "1.0"}}, {"params": {"A2A-Version": "1.0"}}):
            card = pws.client.get(CARD, **asked).json()
            assert "url" not in card and "preferredTransport" not in card and "security" not in card
            assert card["securitySchemes"]["code"] == {"httpAuthSecurityScheme": {
                "scheme": "Bearer", "bearerFormat": "access code",
                "description": "This page's access code, sent as a bearer token."}}
            assert card["securitySchemes"]["oauth"]["oauth2SecurityScheme"]["flows"]["authorizationCode"][
                "pkceRequired"] is True
            assert card["securityRequirements"][1] == {"schemes": {"oauth": {"list": ["public:helper"]}}}


class TestDoor:
    def test_no_key_says_where_to_sign_in(self, pws):  # noqa: F811
        _agents_on(pws)
        r = _rpc(pws, "", "SendMessage", _msg("hi"))
        assert r.status_code == 401 and r.json()["error"] == "signed_out"
        meta = r.headers["www-authenticate"]
        assert meta.endswith('/.well-known/oauth-protected-resource/a/helper/a2a"')
        prm = pws.client.get(f"{HTTP_FD}/.well-known/oauth-protected-resource/a/{SLUG}/a2a").json()
        assert prm["resource"].endswith("/a/helper/a2a") and prm["scopes_supported"] == ["public:helper"]
        got = pws.client.get(A2A)
        assert got.status_code == 405 and got.json()["card"].endswith(f"/a/{SLUG}/.well-known/agent-card.json")

    def test_the_owners_switch(self, pws):  # noqa: F811
        r = _rpc(pws, pws.code["code"], "GetTask", {"id": "x"})
        assert r.status_code == 403 and r.json()["error"] == "agents_off"
        _agents_on(pws)
        r = _rpc(pws, pws.code["code"], "GetTask", {"id": "x"})
        assert r.json()["error"]["code"] == -32001
        assert r.json()["error"]["data"][0]["reason"] == "TASK_NOT_FOUND"

    def test_json_rpc_errors(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        assert _rpc(pws, key, "Nope").json()["error"]["code"] == -32601
        r = _rpc(pws, key, "SendMessage", {}, headers={"A2A-Version": "2.0"})
        assert r.json()["error"]["code"] == -32009
        assert _rpc(pws, key, "SendMessage", {"message": {"role": "ROLE_AGENT", "parts": [{"text": "x"}]}}
                    ).json()["error"]["code"] == -32602
        assert _rpc(pws, key, "SendMessage", {"message": {"role": "ROLE_USER", "parts": []}}
                    ).json()["error"]["code"] == -32602
        for method in ("CreateTaskPushNotificationConfig", "tasks/pushNotificationConfig/set"):
            assert _rpc(pws, key, method, {"taskId": "x"}).json()["error"]["code"] == -32003
        assert _rpc(pws, key, "GetExtendedAgentCard").json()["error"]["code"] == -32004
        bad = pws.client.post(A2A, headers={"Authorization": f"Bearer {key}"}, content=b"{nope")
        assert bad.status_code == 400 and bad.json()["error"]["code"] == -32700
        not_rpc = pws.client.post(A2A, headers={"Authorization": f"Bearer {key}"}, json=[{"x": 1}])
        assert not_rpc.json()["error"]["code"] == -32600
        assert pws.agent.frames == []


class TestSend:
    def test_a_turn_as_the_visitor(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_send, pws, key, "What's on tonight?")
            chat = _chats(pws, 1)[0]
            assert chat["content"] == "What's on tonight?"
            p = pws.agent.wait_requests(1)[0]["payload"]
            assert p["lane"] == "A" and p["via"] == "agent" and p["via_name"] == "AI agent (A2A)"
            _answer(pws, 0, chat, "A concert at eight.", extra=[
                {"type": "chat_message", "role": "file", "content": "/workspace/saved/visit/plan.md"}])
            task = fut.result(10)
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert task["id"].startswith("task-") and task["contextId"].startswith("ctx-")
        assert task["artifacts"][0] == {"artifactId": "reply", "name": "reply",
                                        "parts": [{"text": "A concert at eight.", "mediaType": "text/markdown"}]}
        file_part = task["artifacts"][1]["parts"][0]
        assert file_part["filename"] == "plan.md" and file_part["mediaType"] == "text/markdown"
        assert "/fd/public/a/helper/files/download?id=visit%2Fplan.md&token=" in file_part["url"]
        assert [m["role"] for m in task["history"]] == ["ROLE_USER", "ROLE_AGENT"]
        assert task["history"][0]["parts"] == [{"text": "What's on tonight?"}]
        assert task["history"][1]["parts"] == [{"text": "A concert at eight."}]
        assert "kind" not in json.dumps(task)
        # The task is this code's: GetTask has it, another code doesn't.
        again = _rpc(pws, key, "GetTask", {"id": task["id"], "historyLength": 0}).json()["result"]
        assert again["status"]["state"] == "TASK_STATE_COMPLETED" and "history" not in again
        other = _make_code(pws)["code"]
        assert _rpc(pws, other, "GetTask", {"id": task["id"]}).json()["error"]["code"] == -32001
        # An ended task takes no more messages; the next one goes in its context.
        r = _rpc(pws, key, "SendMessage", _msg("And then?", taskId=task["id"]))
        assert r.json()["error"]["code"] == -32004 and "contextId" in r.json()["error"]["message"]

    def test_v03(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        params = {"message": {"kind": "message", "messageId": "m1", "role": "user",
                              "parts": [{"kind": "text", "text": "Hello"}]}}
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_rpc, pws, key, "message/send", params)
            _answer(pws, 0, _chats(pws, 1)[0], "Hi there.")
            r = fut.result(10)
        task = r.json()["result"]
        assert task["kind"] == "task" and task["status"]["state"] == "completed"
        assert task["artifacts"][0]["parts"] == [{"kind": "text", "text": "Hi there."}]
        assert task["history"][1]["role"] == "agent" and task["history"][1]["kind"] == "message"
        got = _rpc(pws, key, "tasks/get", {"id": task["id"]}).json()["result"]
        assert got["kind"] == "task" and got["status"]["state"] == "completed"

    def test_a_context_is_a_chat(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        monkeypatch.setattr(pam, "MIN_GAP_S", 0)
        key = pws.code["code"]
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_send, pws, key, "In B, fresh", metadata={"chat": "B", "new": True})
            new_chat = _chats(pws, 1)[0]
            assert new_chat["content"] == "/new"
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": new_chat["_fd_turn"]})
            chat = _chats(pws, 2)[1]
            assert chat["content"] == "In B, fresh"
            assert pws.agent.wait_requests(1)[0]["payload"]["lane"] == "B"
            _answer(pws, 0, chat, "B it is.")
            first = fut.result(10)
        # The same context: chat B again, and not afresh.
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_send, pws, key, "Still B?", contextId=first["contextId"], metadata={"new": True})
            chat = _chats(pws, 3)[2]
            assert chat["content"] == "Still B?"
            _answer(pws, 1, chat, "Yes.")
            second = fut.result(10)
        assert second["contextId"] == first["contextId"] and second["id"] != first["id"]
        r = _rpc(pws, key, "SendMessage", _msg("x", metadata={"chat": "D"}))
        assert r.json()["error"]["code"] == -32602

    def test_return_immediately_then_get_and_one_at_a_time(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        r = _rpc(pws, key, "SendMessage", {**_msg("Plan my week"), "configuration": {"returnImmediately": True}})
        task = r.json()["result"]["task"]
        assert task["status"]["state"] == "TASK_STATE_WORKING"
        assert task["status"]["message"]["role"] == "ROLE_AGENT" and "artifacts" not in task
        # One turn at a time per code, whichever door: a rejected task here…
        busy = _send(pws, key, "And another")
        assert busy["status"]["state"] == "TASK_STATE_REJECTED"
        assert "still being answered" in busy["status"]["message"]["parts"][0]["text"]
        # …and the MCP door's ask waits as well.
        r = pws.client.post(f"{HTTP_FD}/a/{SLUG}/mcp", headers={"Authorization": f"Bearer {key}"}, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "ask", "arguments": {"message": "MCP too"}}})
        assert r.json()["result"]["isError"] is True
        # Not cancellable.
        r = _rpc(pws, key, "CancelTask", {"id": task["id"]})
        assert r.json()["error"]["code"] == -32002
        _answer(pws, 0, _chats(pws, 1)[0], "Monday: rest.")
        end = time.monotonic() + 5
        while True:
            got = _rpc(pws, key, "GetTask", {"id": task["id"]}).json()["result"]
            if got["status"]["state"] != "TASK_STATE_WORKING" or time.monotonic() > end:
                break
            time.sleep(0.05)
        assert got["status"]["state"] == "TASK_STATE_COMPLETED"
        assert got["artifacts"][0]["parts"][0]["text"] == "Monday: rest."
        listed = _rpc(pws, key, "ListTasks", {}).json()["result"]
        assert listed["totalSize"] == 2 and listed["nextPageToken"] == ""
        assert {t["status"]["state"] for t in listed["tasks"]} == {"TASK_STATE_COMPLETED", "TASK_STATE_REJECTED"}
        assert all("artifacts" not in t and "history" not in t for t in listed["tasks"])
        only = _rpc(pws, key, "ListTasks", {"status": "TASK_STATE_REJECTED"}).json()["result"]
        assert [t["id"] for t in only["tasks"]] == [busy["id"]]
        paged = _rpc(pws, key, "ListTasks", {"pageSize": 1}).json()["result"]
        assert len(paged["tasks"]) == 1 and paged["nextPageToken"] == "1"
        assert _rpc(pws, _make_code(pws)["code"], "ListTasks", {}).json()["result"]["totalSize"] == 0

    def test_a_stream(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        events: list[dict] = []

        def read() -> None:
            with pws.client.stream("POST", A2A, headers={"Authorization": f"Bearer {key}"}, json={
                    "jsonrpc": "2.0", "id": 7, "method": "SendStreamingMessage", "params": _msg("Stream it")}) as r:
                assert r.headers["content-type"].startswith("text/event-stream")
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))

        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(read)
            chat = _chats(pws, 1)[0]
            _answer(pws, 0, chat, "Streamed.")
            fut.result(10)
        assert all(e["jsonrpc"] == "2.0" and e["id"] == 7 for e in events)
        results = [e["result"] for e in events]
        assert next(iter(results[0])) == "task" and results[0]["task"]["status"]["state"] == "TASK_STATE_WORKING"
        arts = [r["artifactUpdate"] for r in results if "artifactUpdate" in r]
        assert arts and arts[0]["artifact"]["parts"][0]["text"] == "Streamed." and arts[0]["lastChunk"] is True
        assert results[-1]["statusUpdate"]["status"]["state"] == "TASK_STATE_COMPLETED"
        assert results[-1]["statusUpdate"]["taskId"] == results[0]["task"]["id"]
        # A task that has ended can't be subscribed to.
        tid = results[0]["task"]["id"]
        assert _rpc(pws, key, "SubscribeToTask", {"id": tid}).json()["error"]["code"] == -32004

    def test_a_v03_stream_says_final(self, pws):  # noqa: F811
        _agents_on(pws)
        key = pws.code["code"]
        events: list[dict] = []
        params = {"message": {"kind": "message", "messageId": "m1", "role": "user",
                              "parts": [{"kind": "text", "text": "Go"}]}}

        def read() -> None:
            with pws.client.stream("POST", A2A, headers={"Authorization": f"Bearer {key}"}, json={
                    "jsonrpc": "2.0", "id": "s", "method": "message/stream", "params": params}) as r:
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:])["result"])

        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(read)
            _answer(pws, 0, _chats(pws, 1)[0], "Gone.")
            fut.result(10)
        assert events[0]["kind"] == "task"
        assert [e["kind"] for e in events[1:]][-2:] == ["artifact-update", "status-update"]
        assert events[-1]["final"] is True and events[-1]["status"]["state"] == "completed"

    def test_files_go_to_the_visitors_folder(self, pws, monkeypatch):  # noqa: F811
        _agents_on(pws)
        uploads = _uploads(monkeypatch)
        data = base64.b64encode(b"Guest list: 12").decode()
        params = {"message": {"messageId": "m", "role": "ROLE_USER", "parts": [
            {"text": "Seat them"}, {"raw": data, "filename": "guests.txt", "mediaType": "text/plain"},
            {"data": {"tables": 3}}]}}
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_rpc, pws, pws.code["code"], "SendMessage", params)
            chat = _chats(pws, 1)[0]
            assert chat["content"] == ('Seat them\n\n```json\n{\n "tables": 3\n}\n```\n\n'
                                       "[Attached file: guests.txt → saved/uploads/visit/guests.txt]")
            _answer(pws, 0, chat, "Done.")
            task = fut.result(10).json()["result"]["task"]
        assert uploads == ["guests.txt"]
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert task["history"][0]["parts"][1] == {"filename": "guests.txt", "mediaType": "text/plain",
                                                  "text": "[file: guests.txt]"}

    def test_a_file_the_page_doesnt_take(self, pws):  # noqa: F811
        _agents_on(pws)
        params = {"message": {"messageId": "m", "role": "ROLE_USER", "parts": [
            {"raw": base64.b64encode(b"MZ").decode(), "filename": "run.exe"}]}}
        r = _rpc(pws, pws.code["code"], "SendMessage", params)
        assert r.json()["error"]["code"] == -32005 and "this page takes" in r.json()["error"]["message"]
        assert pws.agent.frames == [] and pam._HOURLY == {}

    def test_a_failed_turn(self, pws):  # noqa: F811
        _agents_on(pws)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(_send, pws, pws.code["code"], "Hello?")
            chat = _chats(pws, 1)[0]
            pws.agent.push(0, {"type": "error", "code": "not_allowed", "message": "Not on this page"})
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
            task = fut.result(10)
        assert task["status"]["state"] == "TASK_STATE_FAILED"
        assert task["status"]["message"]["parts"] == [{"text": "Not on this page"}]


def test_page_view_names_the_card(pws):  # noqa: F811
    mine = pws.client.get(f"{HTTP_FD}/fd/public-agents", params={"ref": REF}, headers=_hdr(ADMIN))
    assert mine.status_code == 200, mine.text
    assert f'"a2a_card_path": "/a/{SLUG}/.well-known/agent-card.json"' in json.dumps(mine.json())

