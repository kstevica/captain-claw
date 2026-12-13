"""The agent list shows an agent working when it says it is in a turn, with no
chat open in the browser (agent_busy): a parent's children set to work looked
idle before."""

from __future__ import annotations

import httpx
import pytest

from captain_claw.flight_deck import agent_busy
from captain_claw.flight_deck import server
from captain_claw.flight_deck.auth import create_access_token

from .test_spawn_owner_integrity import (  # noqa: F401 — fixtures
    BOB, REMOTE, deck, fd_db, users,
)

_RealClient = httpx.AsyncClient  # the fixture below patches httpx itself


class _Agents:
    """Stands in for the agents' web servers: port → busy (None = no answer)."""

    def __init__(self, busy: dict[int, bool | None]):
        self.busy = busy
        self.asked: list[int] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        port = request.url.port
        self.asked.append(port)
        assert request.url.path == "/api/activity"
        state = self.busy.get(port)
        if state is None:
            raise httpx.ConnectError("no answer", request=request)
        return httpx.Response(200, json={"busy": state, "last_active_at": 1.0})


@pytest.fixture
def agents(monkeypatch):
    agent_busy.reset()
    fake = _Agents({})

    def _client(**kw):
        kw.pop("trust_env", None)
        return _RealClient(transport=httpx.MockTransport(fake.handler), **kw)

    monkeypatch.setattr(agent_busy.httpx, "AsyncClient", _client)
    yield fake
    agent_busy.reset()


def _entry(port: int) -> dict:
    return {"web_port": port, "web_auth": f"t{port}"}


class TestBusySlugs:
    async def test_only_the_agents_that_say_so(self, agents):
        agents.busy = {24101: True, 24102: False}
        got = await agent_busy.busy_slugs({"kid-1": _entry(24101), "kid-2": _entry(24102)}, now=100.0)
        assert got == {"kid-1"}

    async def test_an_answer_is_used_again_for_a_few_seconds(self, agents):
        agents.busy = {24101: True}
        assert await agent_busy.busy_slugs({"kid": _entry(24101)}, now=100.0) == {"kid"}
        agents.busy = {24101: False}
        assert await agent_busy.busy_slugs({"kid": _entry(24101)}, now=102.0) == {"kid"}
        assert agents.asked == [24101]
        assert await agent_busy.busy_slugs({"kid": _entry(24101)}, now=100.0 + agent_busy.CACHE_S) == set()
        assert agents.asked == [24101, 24101]

    async def test_no_answer_keeps_the_last_one(self, agents):
        agents.busy = {24101: True}
        await agent_busy.busy_slugs({"kid": _entry(24101)}, now=100.0)
        agents.busy = {24101: None}
        assert await agent_busy.busy_slugs({"kid": _entry(24101)}, now=110.0) == {"kid"}

    async def test_never_answered_is_not_busy(self, agents):
        assert await agent_busy.busy_slugs({"old": _entry(24101), "no-port": {}}, now=100.0) == set()

    async def test_nothing_running_asks_nobody(self, agents):
        assert await agent_busy.busy_slugs({}) == set()
        assert agents.asked == []


class TestProcessList:
    async def test_the_list_says_who_is_working(self, deck, users, agents, monkeypatch):
        reg = server._load_process_registry()
        reg["bob-kid"] = {"slug": "bob-kid", "name": "bob-kid", "web_port": 24103,
                          "web_auth": "kid-token", "owner": BOB, "parent": "bob-agent"}
        reg["bob-off"] = {"slug": "bob-off", "name": "bob-off", "web_port": 24104,
                          "web_auth": "off-token", "owner": BOB}
        server._save_process_registry(reg)
        monkeypatch.setattr(server, "_process_is_alive", lambda slug: slug != "bob-off")
        agents.busy = {24101: True, 24102: False, 24103: True, 24104: True}
        async with _RealClient(transport=httpx.ASGITransport(app=server.app, client=REMOTE),
                                     base_url="http://fd.test") as c:
            r = await c.get("/fd/processes", headers={"Authorization": f"Bearer {create_access_token(BOB)}"})
        assert r.status_code == 200, r.text
        busy = {p["slug"]: p["busy"] for p in r.json()}
        assert busy == {"bob-agent": False, "bob-kid": True, "bob-off": False}
        # Only Bob's running agents were asked: not Alice's, not the stopped one.
        assert sorted(agents.asked) == [24102, 24103]

    async def test_served_users_processes_are_not_asked(self, deck, users, agents, monkeypatch):
        monkeypatch.setattr(server, "_process_is_alive", lambda slug: True)
        monkeypatch.setattr(server.serving_deck, "is_serving_entry", lambda e: e.get("slug") == "bob-agent")
        agents.busy = {24102: True}
        async with _RealClient(transport=httpx.ASGITransport(app=server.app, client=REMOTE),
                                     base_url="http://fd.test") as c:
            r = await c.get("/fd/processes", headers={"Authorization": f"Bearer {create_access_token(BOB)}"})
        assert r.status_code == 200, r.text
        assert [p["busy"] for p in r.json()] == [False]
        assert agents.asked == []
