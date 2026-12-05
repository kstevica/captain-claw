"""What the agent learns from a shared-agent member's chats is that member's.

learning_scope: a member's insights, playbooks and topics reach only that
member's own turns (and the owner, labelled as a member's); the owner's reach
every member, read-only; a legacy item that can't be tied to the owner or to
exactly one member is hidden from members. Reflections and intuitions are the
owner's alone: a member's prompt carries only a reflection built from the
owner's own conversations and no intuition, and neither is built on a
member's turn. The owner's semantic index never holds a member's session.

Every test runs with HOME, FD_DATA_DIR, the config DB paths, the reflections
folder and the session store in a tmp dir (nothing here may reach
~/.captain-claw). Fictional people only.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from captain_claw import learning_scope, member_privacy, speaker
from captain_claw.config import get_config
from captain_claw.session import Session
from captain_claw.speaker import Principal

REF = "process:helper:0123456789abcdef"
ANA = Principal("u-ana", "Ana", "Olga", "A", REF)
BEN = Principal("u-ben", "Ben", "Olga", "A", REF)

OWNER_FACT = "The office router sits in the storage room"
ANA_FACT = "Ana has a dentist appointment on Thursday"
BEN_FACT = "Ben keeps his bicycle at the north entrance"
LEGACY_FACT = "The quarterly newsletter goes out on the first Monday"

_DB_FIELDS = (
    ("memory", "path"), ("session", "path"), ("insights", "db_path"),
    ("conversation_topics", "db_path"), ("nervous_system", "db_path"),
    ("sister_session", "db_path"), ("cognitive_metrics", "db_path"),
    ("datastore", "path"), ("autonomous_work", "db_path"),
)
_ENV_CLEARED = (
    "CLAW_VFS_ROOT", "CLAW_VFS_USER", "FD_OWNER_ID", "CLAW_VFS_PROJECT", "CLAW_VFS_SCOPE",
    "CLAW_WRITE_DIRECT", "FD_URL", "FD_INTERNAL_URL", "FD_AGENT_SHARED_SECRET",
    "CLAW_AGENT_LABEL", "CLAW_VATRA_OWNER",
)


# ── isolation ────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
async def iso(tmp_path, monkeypatch):
    import captain_claw.conversation_topics as ct
    import captain_claw.insights as ins
    import captain_claw.nervous_system as ns
    import captain_claw.reflections as refl
    from captain_claw import saved_attribution as sa
    from captain_claw import session as _session

    home = tmp_path / "home"
    cc = home / ".captain-claw"
    cc.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    (tmp_path / "fd-data" / "vfs").mkdir(parents=True)
    monkeypatch.setenv("FD_DATA_DIR", str(tmp_path / "fd-data"))
    for var in _ENV_CLEARED:
        monkeypatch.delenv(var, raising=False)
    cfg = get_config()
    for section, attr in _DB_FIELDS:
        monkeypatch.setattr(getattr(cfg, section), attr, str(cc / f"{section}.db"))
    ws = (tmp_path / "workspace").resolve()
    (ws / "saved").mkdir(parents=True)
    monkeypatch.setattr(cfg.workspace, "path", str(ws))
    monkeypatch.setattr(cfg.web, "public_run", "")
    monkeypatch.setattr(cfg.insights, "enabled", True)
    monkeypatch.setattr(cfg.insights, "inject_in_context", True)
    monkeypatch.setattr(cfg.nervous_system, "enabled", True)
    monkeypatch.setattr(cfg.nervous_system, "inject_in_context", True)
    sm = _session.SessionManager(cc / "s.db")
    monkeypatch.setattr(_session, "_manager", sm)
    monkeypatch.setattr(ct, "_MANAGER", None)
    monkeypatch.setattr(ins, "_manager", None)
    monkeypatch.setattr(ns, "_manager", None)
    monkeypatch.setattr(refl, "REFLECTIONS_DIR", cc / "reflections")
    monkeypatch.setattr(refl, "_cached_owner", None)
    monkeypatch.setattr(refl, "_cached_reflection", None)
    monkeypatch.setattr(refl, "_cached_mtime", 0.0)
    monkeypatch.setattr(speaker, "_IN_FLIGHT", 0)
    monkeypatch.setattr(speaker, "_MAIN_LOOP", None)
    learning_scope.clear_cache()
    yield types.SimpleNamespace(home=home, cc=cc, sm=sm)
    learning_scope.clear_cache()
    for mgr in (ins._manager, ns._manager):
        if mgr is not None:
            await mgr.close()
    if ct._MANAGER is not None and ct._MANAGER._conn is not None:
        ct._MANAGER._conn.close()
    await sm.close()
    with sa._LOCK:
        for conn in sa._CONNS.values():
            conn.close()
        sa._CONNS.clear()


async def _session(sm, who: Principal | None, name: str) -> Session:
    meta = ({"speaker_id": who.speaker_id, "speaker_lane": "A", "speaker_name": who.display_name}
            if who is not None else {})
    return await sm.create_session(name=name, metadata=meta)


def _member(p: Principal, session: Session) -> types.SimpleNamespace:
    return types.SimpleNamespace(session=session, _speaker_scoped=True, _speaker_principal=p)


def _owner(session: Session) -> types.SimpleNamespace:
    return types.SimpleNamespace(session=session)


async def _people(iso):
    return types.SimpleNamespace(
        owner=_owner(await _session(iso.sm, None, "owner-main")),
        ana=_member(ANA, await _session(iso.sm, ANA, "spk-ana-a")),
        ben=_member(BEN, await _session(iso.sm, BEN, "spk-ben-a")),
    )


# ── insights ─────────────────────────────────────────────────────────


async def _seed_insights():
    from captain_claw.insights import get_insights_manager

    mgr = get_insights_manager()
    ids = {}
    for key, content, creator in (("owner", OWNER_FACT, ""), ("ana", ANA_FACT, "u-ana"),
                                  ("ben", BEN_FACT, "u-ben"), ("legacy", LEGACY_FACT, "?")):
        ids[key] = await mgr.add(content=content, category="fact", importance=8, creator=creator)
        assert ids[key]
    return mgr, ids


async def test_insights_tool_a_member_reads_the_owners_and_their_own_read_only(iso):
    from captain_claw.tools.insights import InsightsTool

    mgr, ids = await _seed_insights()
    p = await _people(iso)
    tool = InsightsTool()
    res = await tool.execute(action="list", _agent=p.ben)
    assert OWNER_FACT in res.content and BEN_FACT in res.content
    assert ANA_FACT not in res.content and LEGACY_FACT not in res.content
    assert "(2 of 2)" in res.content                     # the count is only what Ben reads
    res = await tool.execute(action="search", query="dentist appointment Thursday", _agent=p.ben)
    assert ANA_FACT not in res.content
    # Read-only: the owner's insight can't be changed or deleted by a member.
    for action in ("update", "delete"):
        res = await tool.execute(action=action, insight_id=ids["owner"], content="changed",
                                 _agent=p.ben)
        assert not res.success
    assert (await mgr.get(ids["owner"], scope=None))["content"] == OWNER_FACT
    # What Ben adds is his: Ana never reads it.
    res = await tool.execute(action="add", content="Ben prefers meetings before ten",
                             category="preference", _agent=p.ben)
    assert res.success
    res = await tool.execute(action="list", _agent=p.ana)
    assert ANA_FACT in res.content and OWNER_FACT in res.content
    for hidden in ("before ten", BEN_FACT, LEGACY_FACT):
        assert hidden not in res.content
    assert member_privacy.turn_level(p.ana) == ""


async def test_insights_the_owner_sees_everything_members_labelled_when_asked(iso):
    from captain_claw.tools.insights import InsightsTool

    await _seed_insights()
    p = await _people(iso)
    res = await InsightsTool().execute(action="list", _agent=p.owner)
    assert OWNER_FACT in res.content and LEGACY_FACT in res.content
    assert ANA_FACT not in res.content and BEN_FACT not in res.content
    assert member_privacy.turn_level(p.owner) == ""
    res = await InsightsTool().execute(action="list", include_members=True, _agent=p.owner)
    for fact in (OWNER_FACT, ANA_FACT, BEN_FACT, LEGACY_FACT):
        assert fact in res.content
    assert res.content.startswith(member_privacy.PRIVATE_HEADER)
    assert "[member: " in res.content and "[unattributed]" in res.content
    assert member_privacy.turn_level(p.owner) == "content"
    # A member asking for everyone's still reads only their own and the owner's.
    res = await InsightsTool().execute(action="list", include_members=True, _agent=p.ben)
    assert ANA_FACT not in res.content and BEN_FACT in res.content


async def test_insights_in_the_prompt_follow_whose_turn_it_is(iso):
    from captain_claw.agent_context_mixin import AgentContextMixin as M

    await _seed_insights()
    p = await _people(iso)
    await M._refresh_insights_context_cache(p.ben)
    note = M._build_insights_context_note(p.ben)
    assert OWNER_FACT in note and BEN_FACT in note
    assert ANA_FACT not in note and LEGACY_FACT not in note
    await M._refresh_insights_context_cache(p.owner)
    note = M._build_insights_context_note(p.owner)
    assert OWNER_FACT in note
    assert ANA_FACT not in note and BEN_FACT not in note
    # A cache filled for someone else never shows Ben another person's insight.
    p.ben._insights_context_cache = [
        {"content": ANA_FACT, "category": "fact", "importance": 9, "creator": "u-ana"},
        {"content": LEGACY_FACT, "category": "fact", "importance": 9, "creator": "?"},
        {"content": OWNER_FACT, "category": "fact", "importance": 9, "creator": ""},
    ]
    note = M._build_insights_context_note(p.ben)
    assert OWNER_FACT in note and ANA_FACT not in note and LEGACY_FACT not in note


class _Instructions:
    def load(self, name):
        return "SYSTEM"

    def render(self, name, **kw):
        return json.dumps(kw)


def _extractor(agent, reply: list[dict], prompts: list[str]):
    from captain_claw.llm import LLMResponse

    async def _complete(messages, tools=None, interaction_label="", max_tokens=0):
        prompts.append("\n".join(str(m.content) for m in messages))
        return LLMResponse(content=json.dumps(reply))

    agent.instructions = _Instructions()
    agent._complete_with_guards = _complete
    agent.provider = types.SimpleNamespace(provider="stub", model="stub")
    return agent


async def test_insight_extraction_on_a_members_turn_is_theirs_alone(iso, monkeypatch):
    from captain_claw.insights import extract_insights

    async def _no_sister(*a, **k):
        raise AssertionError("a member's insights never start the owner's sister session")

    monkeypatch.setattr("captain_claw.sister_session.on_insights_stored", _no_sister)
    mgr, _ids = await _seed_insights()
    p = await _people(iso)
    p.ben.session.messages = [{"role": "user", "content": "I moved to the riverside office",
                               "message_id": "m-ben-1"}]
    prompts: list[str] = []
    _extractor(p.ben, [{"content": "Ben works from the riverside office", "category": "fact"}],
               prompts)
    stored = await extract_insights(p.ben)
    assert stored and len(prompts) == 1
    # The extractor is shown only what Ben reads.
    assert OWNER_FACT in prompts[0] and BEN_FACT in prompts[0]
    assert ANA_FACT not in prompts[0] and LEGACY_FACT not in prompts[0]
    new = [i for i in await mgr.list_recent(50, scope=None) if "riverside" in i["content"]]
    assert [i["creator"] for i in new] == ["u-ben"]
    assert not [i for i in await mgr.list_recent(50, scope="u-ana") if "riverside" in i["content"]]
    assert not [i for i in await mgr.list_recent(50, scope=learning_scope.OWNER)
                if "riverside" in i["content"]]


async def test_insight_extraction_whose_person_cant_be_told_stores_nothing(iso):
    from captain_claw.insights import extract_insights

    await _seed_insights()
    lost = types.SimpleNamespace(session=Session(id="s-x", name="x"), _speaker_scoped=True,
                                 _speaker_principal=None)
    prompts: list[str] = []
    _extractor(lost, [{"content": "Should never be stored", "category": "fact"}], prompts)
    assert learning_scope.creator_for(lost) is None
    assert await extract_insights(lost) == [] and prompts == []


# ── playbooks ────────────────────────────────────────────────────────


async def _seed_playbooks(sm):
    out = {}
    for key, name, creator in (("owner", "Owner research flow", ""),
                               ("ana", "Ana conference flow", "u-ana"),
                               ("ben", "Ben travel flow", "u-ben"),
                               ("legacy", "Legacy mixed flow", "?")):
        out[key] = await sm.create_playbook(name, "web-research", do_pattern=f"{name} steps",
                                            trigger_description="research a flow",
                                            creator=creator)
    return out


async def test_playbooks_tool_a_member_reads_the_owners_and_their_own_read_only(iso):
    from captain_claw.tools.playbooks import PlaybooksTool

    pbs = await _seed_playbooks(iso.sm)
    p = await _people(iso)
    tool = PlaybooksTool()
    res = await tool.execute(action="list", _agent=p.ben)
    assert "Owner research flow" in res.content and "Ben travel flow" in res.content
    assert "Ana conference" not in res.content and "Legacy" not in res.content
    res = await tool.execute(action="search", query="conference flow", _agent=p.ben)
    assert "Ana conference" not in res.content
    for pid in (pbs["ana"].id, pbs["legacy"].id):
        res = await tool.execute(action="info", playbook_id=pid, _agent=p.ben)
        assert not res.success and "Ana" not in str(res) and "Legacy" not in str(res)
    for action in ("update", "remove"):
        res = await tool.execute(action=action, playbook_id=pbs["owner"].id, name="Changed",
                                 _agent=p.ben)
        assert not res.success
    assert (await iso.sm.load_playbook(pbs["owner"].id, scope=None)).name == "Owner research flow"
    res = await tool.execute(action="add", name="Ben booking flow", task_type="web-research",
                             do_pattern="compare three sites", _agent=p.ben)
    assert res.success
    res = await tool.execute(action="list", _agent=p.ana)
    assert "Ana conference flow" in res.content and "Owner research flow" in res.content
    assert "Ben" not in res.content and "Legacy" not in res.content


async def test_playbooks_the_owner_sees_everything_members_labelled_when_asked(iso):
    from captain_claw.tools.playbooks import PlaybooksTool

    await _seed_playbooks(iso.sm)
    p = await _people(iso)
    res = await PlaybooksTool().execute(action="list", _agent=p.owner)
    assert "Owner research flow" in res.content and "Legacy mixed flow" in res.content
    assert "Ana conference" not in res.content and "Ben travel" not in res.content
    res = await PlaybooksTool().execute(action="list", include_members=True, _agent=p.owner)
    for name in ("Owner research flow", "Ana conference flow", "Ben travel flow", "Legacy mixed flow"):
        assert name in res.content
    assert res.content.startswith(member_privacy.PRIVATE_HEADER)
    assert "[member: " in res.content
    assert member_privacy.turn_level(p.owner) == "content"


async def test_playbook_retrieval_for_a_members_prompt(iso):
    from captain_claw.agent_playbook_mixin import AgentPlaybookMixin as M

    pbs = await _seed_playbooks(iso.sm)
    p = await _people(iso)
    for who in (p.ben, p.owner):
        who._emit_playbook_event = lambda *a, **k: None
    got = await M._retrieve_playbooks(p.ben, "research a flow", "web-research", max_results=10)
    assert {e.id for e in got} == {pbs["owner"].id, pbs["ben"].id}
    got = await M._retrieve_playbooks(p.owner, "research a flow", "web-research", max_results=10)
    assert {e.id for e in got} == {pbs["owner"].id, pbs["legacy"].id}
    # An override naming another member's playbook finds nothing.
    p.ben._playbook_override = pbs["ana"].id
    got = await M._retrieve_playbooks(p.ben, "research a flow", "web-research", max_results=10)
    assert pbs["ana"].id not in {e.id for e in got}
    # A member's use counts only on their own playbook.
    assert not M._counts_playbook_use(p.ben, pbs["owner"])
    assert M._counts_playbook_use(p.ben, pbs["ben"])
    assert M._counts_playbook_use(p.owner, pbs["ana"])


async def test_a_playbook_distilled_from_a_members_session_is_theirs(iso):
    p = await _people(iso)
    pb = await iso.sm.create_playbook("From Ana's chat", "web-research", do_pattern="x",
                                      source_session=p.ana.session.id, creator="")
    assert pb.creator == "u-ana"
    assert await iso.sm.load_playbook(pb.id, scope="u-ben") is None
    assert await iso.sm.load_playbook(pb.id, scope=learning_scope.OWNER) is None
    assert (await iso.sm.load_playbook(pb.id, scope=None)).creator == "u-ana"


# ── topics ───────────────────────────────────────────────────────────


def _topics():
    from captain_claw.conversation_topics import get_topics_manager

    return get_topics_manager()


async def test_topic_classifier_input_is_one_persons_own(iso, monkeypatch):
    from captain_claw.conversation_topics import _classify_and_store
    from captain_claw.llm import LLMResponse

    p = await _people(iso)
    mgr = _topics()
    owner_t = mgr.upsert_topic("Office move", summary="OWNER-SUMMARY of the office move")
    ana_t = mgr.upsert_topic("Dentist", summary="ANA-SUMMARY of her dentist visits", owner="u-ana")
    ben_t = mgr.upsert_topic("Bicycle", summary="BEN-SUMMARY of his bicycle parking", owner="u-ben")
    assert len({owner_t, ana_t, ben_t}) == 3
    prompts: list[str] = []

    async def _complete(messages, tools=None, interaction_label="", max_tokens=0):
        prompts.append(str(messages[-1].content))
        return LLMResponse(content=json.dumps([{"label": "Weekend plans", "summary": "plans",
                                                "messages": [0]}]))

    agent = types.SimpleNamespace(session=p.owner.session, _complete_with_guards=_complete,
                                  memory=None)
    items = [
        {"role": "user", "excerpt": "OWNER-LINE about the weekend", "msg_id": "o-1", "ts": "2026-10-01T09:00",
         "speaker": "", "channel": ""},
        {"role": "user", "excerpt": "ANA-LINE about the weekend", "msg_id": "a-1", "ts": "2026-10-01T09:01",
         "speaker": "u-ana", "channel": ""},
        {"role": "user", "excerpt": "LOST-LINE about the weekend", "msg_id": "x-1", "ts": "2026-10-01T09:02",
         "speaker": "?", "channel": ""},
    ]
    await _classify_and_store(agent, items)
    assert len(prompts) == 2                               # one call per person; '?' dropped
    owner_p = next(x for x in prompts if "OWNER-LINE" in x)
    ana_p = next(x for x in prompts if "ANA-LINE" in x)
    assert "ANA" not in owner_p and "BEN" not in owner_p and "LOST" not in owner_p
    assert "OWNER" not in ana_p and "BEN" not in ana_p and "LOST" not in ana_p
    assert "OWNER-SUMMARY" in owner_p and "ANA-SUMMARY" in ana_p
    owners = {t["owner"] for t in mgr.list_topics(scope=None) if t["label"] == "Weekend plans"}
    assert owners == {"", "u-ana"}
    ben_view = mgr.get_topic("Weekend plans", speaker="u-ben", scope="u-ben")
    assert ben_view is not None and ben_view["owner"] == ""      # the owner's, never Ana's
    assert not ben_view["messages"]


async def test_topics_tool_and_recall_never_show_another_members_topic(iso, monkeypatch):
    from captain_claw import topic_recall
    from captain_claw.tools.conversation_topics import TopicsTool

    p = await _people(iso)
    mgr = _topics()
    owner_t = mgr.upsert_topic("Office move", summary="Moving the office to the riverside")
    mgr.add_messages(owner_t, [{"role": "user", "excerpt": "OWNER-EXCERPT office move", "msg_id": "o-1"}])
    ana_t = mgr.upsert_topic("Dentist visits", summary="Ana's dentist visits on Thursday mornings",
                             keywords=["dentist"], owner="u-ana")
    mgr.add_messages(ana_t, [{"role": "user", "excerpt": "ANA-EXCERPT dentist Thursday",
                              "msg_id": "a-1", "speaker": "u-ana"}])
    tool = TopicsTool()
    res = await tool.execute(action="get", topic=ana_t, _agent=p.ben)
    assert not res.success and "ANA" not in str(res)
    for action, extra in (("list", {}), ("search", {"query": "dentist Thursday"}),
                          ("recall", {"query": "dentist visits Thursday"})):
        res = await tool.execute(action=action, _agent=p.ben, **extra)
        assert "Dentist" not in res.content and "ANA" not in res.content, action
    res = await tool.execute(action="get", topic=owner_t, _agent=p.ben)
    assert res.success and "riverside" in res.content and "OWNER-EXCERPT" not in res.content
    res = await tool.execute(action="get", topic=ana_t, _agent=p.ana)
    assert "ANA-EXCERPT" in res.content
    # Automatic recall for Ben never picks Ana's topic; for Ana it may.
    d = topic_recall.decide(mgr, "dentist visits on Thursday mornings", scope="u-ben")
    assert d["topic"] != ana_t and all(c["id"] != ana_t for c in d["candidates"])
    assert topic_recall.decide(mgr, "dentist visits on Thursday mornings", scope="u-ana")["topic"] == ana_t
    # The owner's automatic recall never picks a member's topic either.
    d = topic_recall.decide(mgr, "dentist visits on Thursday mornings", scope=learning_scope.OWNER)
    assert d["topic"] != ana_t
    # The owner's tool reads it only when asked, and as private (its excerpts
    # then follow read_conversation's view of Ana's chats).
    res = await tool.execute(action="get", topic=ana_t, _agent=p.owner)
    assert not res.success
    res = await tool.execute(action="get", topic=ana_t, include_members=True, _agent=p.owner)
    assert res.success and "Ana's dentist visits" in res.content
    assert res.content.startswith(member_privacy.PRIVATE_HEADER)
    assert member_privacy.turn_level(p.owner) == "content"


async def test_topic_recall_in_a_members_prompt(iso, monkeypatch):
    from captain_claw.agent_context_mixin import AgentContextMixin as M

    monkeypatch.setattr(get_config().conversation_topics, "recall", "on")
    p = await _people(iso)
    mgr = _topics()
    ana_t = mgr.upsert_topic("Dentist visits", summary="ANA-SUMMARY dentist visits Thursday mornings",
                             keywords=["dentist"], owner="u-ana")
    mgr.add_messages(ana_t, [{"role": "user", "excerpt": "ANA-EXCERPT dentist Thursday mornings",
                              "msg_id": "a-1", "speaker": "u-ana"}])
    for who in (p.ben, p.ana):
        who._turn_origin = ("human", "", None)
        who._turn_user_text = "remind me about the dentist visits on Thursday mornings"
    ben_notes = M._topic_context_notes(p.ben)
    assert "ANA" not in json.dumps(ben_notes)
    ana_notes = M._topic_context_notes(p.ana)
    assert "ANA-EXCERPT" in json.dumps(ana_notes)


async def test_legacy_topics_are_attributed_and_mixed_ones_hidden_from_members(iso):
    p = await _people(iso)
    mgr = _topics()
    solo = mgr.upsert_topic("Ana only", summary="ANA-ONLY")
    mgr.add_messages(solo, [{"role": "user", "excerpt": "a", "msg_id": "a-1", "speaker": "u-ana"}])
    mine = mgr.upsert_topic("Owner only", summary="OWNER-ONLY")
    mgr.add_messages(mine, [{"role": "user", "excerpt": "o", "msg_id": "o-1", "speaker": "",
                             "session_id": p.owner.session.id}])
    # The owner's speaker on a member's session counts as that member's.
    theirs = mgr.upsert_topic("Ben session", summary="BEN-SESSION")
    mgr.add_messages(theirs, [{"role": "user", "excerpt": "b", "msg_id": "b-1", "speaker": "",
                               "session_id": p.ben.session.id}])
    mixed = mgr.upsert_topic("Mixed", summary="MIXED")
    mgr.add_messages(mixed, [{"role": "user", "excerpt": "o2", "msg_id": "o-2", "speaker": ""},
                             {"role": "user", "excerpt": "b2", "msg_id": "b-2", "speaker": "u-ben"}])
    with mgr._lock:
        mgr._c().execute("UPDATE topics SET owner = NULL")
        mgr._c().commit()
    mgr._attribute_owners()
    owner_of = {t["id"]: t["owner"] for t in mgr.list_topics(scope=None)}
    assert owner_of == {solo: "u-ana", mine: "", theirs: "u-ben", mixed: "?"}
    ben_ids = {t["id"] for t in mgr.list_topics(scope="u-ben")}
    assert ben_ids == {mine, theirs}
    assert mgr.get_topic(mixed, scope="u-ben") is None and mgr.get_topic(mixed, scope="u-ana") is None
    assert {t["id"] for t in mgr.list_topics(scope=learning_scope.OWNER)} == {mine, mixed}


# ── reflections ──────────────────────────────────────────────────────


class _Stub:
    provider = "openai"
    model = "stub"

    def count_tokens(self, text):
        return len(str(text or "").split()) or 1


def _real_agent(session: Session, principal: Principal | None = None):
    from captain_claw.agent import Agent

    agent = Agent(provider=_Stub())
    agent.session = session
    if principal is not None:
        agent._speaker_scoped = True
        agent._speaker_principal = principal
    return agent


def _reflect(summary: str, ts: str, source: str = ""):
    from captain_claw.reflections import Reflection, save_reflection

    return save_reflection(Reflection(timestamp=ts, summary=summary, source=source))


async def test_a_members_prompt_carries_only_an_owner_built_reflection(iso):
    from captain_claw import reflections as refl

    _reflect("ZQ-OWNER-REFL keep replies short", "2026-10-01T09:00:00+00:00", refl.OWNER_SOURCE)
    _reflect("ZQ-LEGACY-REFL mentions Ana's dentist", "2026-10-02T09:00:00+00:00")
    assert "ZQ-OWNER-REFL" in refl.load_latest_owner_reflection().summary
    assert "ZQ-LEGACY-REFL" in refl.load_latest_reflection().summary
    p = await _people(iso)
    member = _real_agent(p.ben.session, BEN)
    prompt = member._build_system_prompt()
    assert "ZQ-OWNER-REFL" in prompt and "ZQ-LEGACY-REFL" not in prompt
    owner = _real_agent(p.owner.session)
    assert "ZQ-LEGACY-REFL" in owner._build_system_prompt()
    # No owner-built reflection at all: a member's prompt carries none.
    for f in refl.REFLECTIONS_DIR.glob("*.md"):
        if "ZQ-OWNER-REFL" in f.read_text(encoding="utf-8"):
            f.unlink()
    refl._cached_owner = None
    prompt = _real_agent(p.ben.session, BEN)._build_system_prompt()
    assert "ZQ-" not in prompt


async def test_reflection_and_its_prompt_are_never_built_on_a_members_turn(iso, monkeypatch):
    from captain_claw import reflections as refl

    p = await _people(iso)
    with pytest.raises(PermissionError):
        await refl.generate_reflection(p.ana)
    built: list[object] = []

    async def _generate(agent):
        built.append(agent)

    monkeypatch.setattr(refl, "generate_reflection", _generate)
    for i in range(refl.AUTO_REFLECT_MIN_MESSAGES + 2):
        p.ana.session.add_message("user" if i % 2 == 0 else "assistant", f"line {i}")
    assert await refl.maybe_auto_reflect(p.ana) is None
    assert built == []
    assert not refl.REFLECTIONS_DIR.exists() or not list(refl.REFLECTIONS_DIR.glob("*.md"))


async def test_a_reflection_saved_by_the_owner_is_marked_owner_built(iso):
    from captain_claw import reflections as refl

    path = _reflect("OWNER-REFLECTION", "2026-10-03T09:00:00+00:00", refl.OWNER_SOURCE)
    back = refl.markdown_to_reflection(Path(path).read_text(encoding="utf-8"))
    assert back.source == refl.OWNER_SOURCE and back.summary == "OWNER-REFLECTION"
    assert refl.reflection_to_dict(back)["source"] == refl.OWNER_SOURCE


# ── intuitions ───────────────────────────────────────────────────────


async def test_intuitions_never_reach_a_member_and_never_dream_on_their_turn(iso):
    from captain_claw import nervous_system as ns
    from captain_claw.agent_context_mixin import AgentContextMixin as M

    mgr = ns.get_nervous_system_manager()
    iid = await mgr.add("OWNER-INTUITION the riverside move links to the lease", "connection",
                        confidence=0.95, importance=9)
    assert iid
    await mgr._db.execute("UPDATE intuitions SET maturation_state = 'mature'")
    await mgr._db.commit()
    p = await _people(iso)
    for who in (p.ana, p.ben):
        await M._refresh_nervous_system_cache(who)
        assert who._nervous_system_cache == []
        who._nervous_system_cache = [{"content": "OWNER-INTUITION", "confidence": 0.9}]
        assert M._build_nervous_system_context_note(who) == ""
        assert M._build_nervous_system_block(who) == ""
        assert await ns.dream(who) == []
        assert await ns.maybe_dream(who) is None
    await M._refresh_nervous_system_cache(p.owner)
    assert any("OWNER-INTUITION" in i["content"] for i in p.owner._nervous_system_cache)
    assert "OWNER-INTUITION" in M._build_nervous_system_context_note(p.owner)


# ── semantic index ───────────────────────────────────────────────────


async def test_the_semantic_index_never_holds_a_members_session(iso):
    from captain_claw.semantic_memory import SemanticMemoryIndex, SemanticMemoryResult

    p = await _people(iso)
    p.owner.session.add_message("user", "OWNER-NOTE about the riverside office")
    p.ana.session.add_message("user", "ANA-NOTE about her dentist")
    await iso.sm.save_session(p.owner.session)
    await iso.sm.save_session(p.ana.session)
    idx = SemanticMemoryIndex.__new__(SemanticMemoryIndex)
    idx.session_db_path = Path(iso.sm.db_path)
    docs = idx._collect_session_documents()
    assert any("OWNER-NOTE" in d.text for d in docs)
    assert not any("ANA-NOTE" in d.text for d in docs)
    # Hits left over from before (a member's session indexed earlier) are dropped.
    learning_scope.clear_cache()

    def _hit(ref):
        return SemanticMemoryResult(chunk_id=ref, source="session", reference=ref, path="",
                                    start_line=0, end_line=0, snippet="", score=1.0,
                                    text_score=1.0, vector_score=0.0, updated_at="")

    kept = idx._without_member_sessions([_hit(p.owner.session.id), _hit(p.ana.session.id)])
    assert [r.reference for r in kept] == [p.owner.session.id]


class _Recall:
    """Stands in for LayeredMemory / the deep archive: records any search."""

    def __init__(self):
        self.asked = []

    def build_semantic_note(self, query, **kw):
        self.asked.append(query)
        return "OWNER-RECALL from saved/tmp/other-member/notes.md", "dbg"

    def build_context_note(self, query, **kw):
        self.asked.append(query)
        return "OWNER-ARCHIVE", "dbg"


async def test_a_members_turn_never_gets_the_owners_semantic_or_archive_recall(iso):
    # The owner's index holds their conversations and every workspace file —
    # saved/ included, where other members' files are too.
    p = await _people(iso)
    owner = _real_agent(p.owner.session)
    member = _real_agent(p.ana.session, ANA)
    for agent in (owner, member):
        agent.memory = _Recall()
        agent._deep_memory = _Recall()
        agent._gate_covers = lambda group: False
    assert member._build_semantic_memory_note("riverside office") == ("", "")
    assert member._build_deep_memory_note("riverside office") == ("", "")
    assert member.memory.asked == [] and member._deep_memory.asked == []
    # The owner's turn still recalls.
    assert "OWNER-RECALL" in owner._build_semantic_memory_note("riverside office")[0]
    assert owner._build_deep_memory_note("riverside office")[0] == "OWNER-ARCHIVE"


# ── legacy insights and playbooks ────────────────────────────────────


async def test_legacy_insights_and_playbooks_are_attributed_fail_closed(iso):
    from captain_claw.insights import get_insights_manager

    p = await _people(iso)
    mgr = get_insights_manager()
    rows = {
        "owner-session": (OWNER_FACT, p.owner.session.id),
        "ana-session": (ANA_FACT, p.ana.session.id),
        "gone-session": ("GONE-FACT from a deleted chat", "deleted-session-id"),
        "imported": ("IMPORTED-FACT", "imported:other:s-1"),
        "no-session": ("PLAIN-FACT", None),
    }
    ids = {k: await mgr.add(content=c, category="fact", source_session=s, creator="")
           for k, (c, s) in rows.items()}
    await mgr._db.execute("UPDATE insights SET creator = NULL")
    await mgr._db.commit()
    await mgr._attribute_legacy()
    stamp = {k: (await mgr.get(i, scope=None))["creator"] for k, i in ids.items()}
    assert stamp == {"owner-session": "", "ana-session": "u-ana", "gone-session": "?",
                     "imported": "?", "no-session": ""}
    ben = {i["content"] for i in await mgr.list_recent(50, scope="u-ben")}
    assert ben == {OWNER_FACT, "PLAIN-FACT"}

    pbs = {k: await iso.sm.create_playbook(f"PB {k}", "web-research", do_pattern="x",
                                           source_session=s, creator="")
           for k, (_c, s) in rows.items() if k != "ana-session"}
    pbs["ana-session"] = await iso.sm.create_playbook("PB ana-session", "web-research",
                                                      do_pattern="x", creator="")
    await iso.sm._db.execute("UPDATE playbooks SET creator = NULL")
    await iso.sm._db.execute("UPDATE playbooks SET source_session = ? WHERE id = ?",
                             (p.ana.session.id, pbs["ana-session"].id))
    await iso.sm._db.commit()
    await iso.sm._attribute_legacy_playbooks()
    got = {k: (await iso.sm.load_playbook(pb.id, scope=None)).creator for k, pb in pbs.items()}
    assert got == {"owner-session": "", "ana-session": "u-ana", "gone-session": "?",
                   "imported": "?", "no-session": ""}
    names = {pb.name for pb in await iso.sm.list_playbooks(limit=50, scope="u-ben")}
    assert names == {"PB owner-session", "PB no-session"}
