"""The deck's reflection reads the owner's own conversations, never a shared
agent member's or a public page visitor's: those are marked in the agent's
session list, and so are the task sessions under them."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from captain_claw.flight_deck import consciousness

OWNER_TEXT = "owner: plan the spring newsletter"
VISITOR_TEXT = "visitor: my own private plans"


def _sessions():
    return [
        {"id": "s1", "name": "Newsletter", "message_count": 4, "updated_at": "2026-01-02T10:00:00",
         "member": False},
        {"id": "s2", "name": "spk-guest-a", "message_count": 9, "updated_at": "2026-01-02T11:00:00",
         "member": True},
        # An agent from before the mark: the name still gives it away.
        {"id": "s3", "name": "spk-guest-a :: task task_1", "message_count": 2,
         "updated_at": "2026-01-02T12:00:00"},
    ]


@pytest.fixture
def agent(monkeypatch):
    agent = {"slug": "helper", "name": "Helper"}
    details = {"s1": [{"role": "user", "content": OWNER_TEXT}],
               "s2": [{"role": "user", "content": VISITOR_TEXT}],
               "s3": [{"role": "user", "content": VISITOR_TEXT}]}
    read: list[str] = []

    async def get_json(url):
        if url.endswith("/api/sessions"):
            return _sessions()
        sid = url.rsplit("/", 1)[-1]
        read.append(sid)
        return {"messages": details[sid]}

    monkeypatch.setattr(consciousness, "_user_agents", lambda uid: [agent])
    monkeypatch.setattr(consciousness, "_get_json", get_json)
    monkeypatch.setattr(consciousness, "_agent_url", lambda a, path: f"http://agent{path}")
    monkeypatch.setattr(consciousness, "get_store",
                        lambda: SimpleNamespace(get_state=lambda uid: {}))
    return read


@pytest.mark.asyncio
async def test_reflection_never_reads_members_or_visitors_chats(agent):
    delta = await consciousness._gather_delta("owner1")
    assert [s["id"] for s in delta["all_sessions"]] == ["s1"]
    assert [s["id"] for s in delta["touched_sessions"]] == ["s1"]
    assert delta["new_messages"] == 4 and delta["new_sessions"] == 1
    text = await consciousness._read_recent_text(delta["touched_sessions"])
    assert OWNER_TEXT in text and VISITOR_TEXT not in text
    assert agent == ["s1"]


@pytest.mark.asyncio
async def test_the_session_list_marks_private_sessions(monkeypatch):
    from captain_claw.web import rest_sessions

    rows = [SimpleNamespace(id="a", name="Mine", messages=[1], created_at="", updated_at="",
                            metadata={}),
            SimpleNamespace(id="b", name="spk-guest-a", messages=[1, 2], created_at="",
                            updated_at="", metadata={"speaker_id": "g1", "speaker_lane": "a"})]
    sm = MagicMock()

    async def list_sessions(limit=100):
        return rows

    sm.list_sessions = list_sessions
    monkeypatch.setattr("captain_claw.session.get_session_manager", lambda: sm)
    resp = await rest_sessions.list_sessions(None, SimpleNamespace(query={}))
    import json

    body = json.loads(resp.body)
    assert [(r["id"], r["member"]) for r in body] == [("a", False), ("b", True)]


@pytest.mark.asyncio
async def test_a_members_task_sessions_are_theirs_too():
    from captain_claw.agent_session_mixin import AgentSessionMixin

    made: list[dict] = []

    async def create_session(name, metadata):
        made.append(metadata)
        return SimpleNamespace(id=f"child{len(made)}")

    class _Agent(AgentSessionMixin):
        def __init__(self, metadata):
            self.session = SimpleNamespace(id="parent", name="spk-guest-a", metadata=metadata)
            self.session_manager = SimpleNamespace(create_session=create_session)

        @staticmethod
        def _refresh_pipeline_task_order(pipeline):
            return list(pipeline["task_graph"])

    pipeline = {"task_graph": {"t1": {}}, "active_task_ids": ["t1"]}
    await _Agent({"speaker_id": "g1", "speaker_lane": "a", "speaker_name": "Guest"}) \
        .ensure_pipeline_subagent_contexts(pipeline)
    assert made[-1]["speaker_id"] == "g1" and made[-1]["speaker_lane"] == "a"
    assert made[-1]["subagent"]["spawned_by"] == "parent"

    pipeline = {"task_graph": {"t1": {}}, "active_task_ids": ["t1"]}
    await _Agent({}).ensure_pipeline_subagent_contexts(pipeline)
    assert "speaker_id" not in made[-1]  # the owner's own stays the owner's
