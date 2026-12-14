"""Knowledge bases attached to agents (flight_deck/knowledge_bases.py and the
agent's tools/knowledge.py): the second phase — attachments, the routes an
agent asks by its identity, its knowledge tool searching them with its own
documents, and the turn's note.

* a person attaches their knowledge base to their own agents and detaches it;
* the agent finds a passage that is only in the knowledge base, labelled with
  it — in search, list, outline, section and the turn's pointers;
* detaching holds from the agent's next call, whatever it remembers;
* a knowledge base not attached to the calling agent is never served: not to
  another agent, not to another person's, not to a browser;
* removing an agent drops its attachments; a public page's visitor gets none.

The agent's calls go through its real ``_deck``: httpx reaches the deck app,
with the agent's token, as from the agent's own process.
"""

from __future__ import annotations

import concurrent.futures
import json
import types
from pathlib import Path

import httpx
import pytest

from captain_claw import fd_client, speaker
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.flight_deck import server
from captain_claw.tools import knowledge as kn
from captain_claw.tools.knowledge import KnowledgeTool

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from .test_agent_preset import BOB, CAROL, _auth, _client, _spawn
from .test_knowledge_bases import _kb_dir, _new, _seeded, _synced

deck = preset_tests.deck                        # a database with Bob and Carol, its own data folder
_local_embeddings = kb_tests._local_embeddings  # indexes embed with the local hash model

_SITE = "# Site\n\n## Roof\n\nThe roof was redone in 2019 by a local firm.\n\n## Parking\n\nForty spaces, two for vans.\n"
_LEASE = "# Lease\n\n## Term\n\nThe lease runs until 31 March 2031.\n"


@pytest.fixture
def agents(deck, monkeypatch):
    """Agents' calls reach the deck as from their own processes: each token is an agent of Bob's or Carol's."""
    who: dict[str, tuple[bool, str, str]] = {}
    acting = {"token": ""}
    real = httpx.AsyncClient

    def through_deck(*args, **kwargs):
        kwargs.setdefault("transport", httpx.ASGITransport(app=server.app, client=("127.0.0.1", 50001)))
        return real(*args, **kwargs)

    monkeypatch.setenv("FD_URL", "http://fd.test")
    monkeypatch.setattr(httpx, "AsyncClient", through_deck)
    monkeypatch.setattr(fd_client, "_agent_web_auth_token", lambda: acting["token"])
    monkeypatch.setattr(server, "_find_agent_by_auth", lambda token: who.get(token, (False, "", "")))
    monkeypatch.setattr(kn, "POINTER_MIN", 0.0)     # the local hash model's scores are low: any match points

    class Agents:
        def add(self, token: str, owner: str, slug: str) -> None:
            who[token] = (True, owner, slug)

        def tool(self, token: str, workspace: Path | None = None) -> KnowledgeTool:
            """An agent's knowledge tool, calling as *token* (its own documents under *workspace*)."""
            acting["token"] = token
            tool = KnowledgeTool()
            tool._agent = types.SimpleNamespace(memory=None, workspace_base_path=workspace)
            return tool

        def act_as(self, token: str) -> None:
            acting["token"] = token

    return Agents()


async def _base_with_site() -> dict:
    base = await _new(BOB, "Falcon data room")
    _seeded(base["id"], {"site.md": _SITE, "lease.md": _LEASE})
    _synced(base["id"])
    return base


async def _attach(uid: str, kb_id: str, slug: str) -> httpx.Response:
    async with _client() as c:
        return await c.post(f"/fd/kb/{kb_id}/agents", headers=_auth(uid), json={"agent": slug})


async def _detach(uid: str, kb_id: str, slug: str) -> httpx.Response:
    async with _client() as c:
        return await c.delete(f"/fd/kb/{kb_id}/agents/{slug}", headers=_auth(uid))


def _own_knowledge(workspace: Path) -> Path:
    folder = workspace / "knowledge"
    folder.mkdir(parents=True)
    (folder / "INDEX.md").write_text("# Knowledge\n\n- [Handbook](handbook.md) — How we work.\n", encoding="utf-8")
    (folder / "handbook.md").write_text("# Handbook\n\n## Returns\n\nReturns are taken within 30 days.\n",
                                        encoding="utf-8")
    return folder


# ── Attaching ─────────────────────────────────────────────────────────


async def test_a_person_attaches_their_knowledge_base_to_their_own_agents(deck):
    base = await _new(BOB, "Falcon data room")
    lead = await _spawn(BOB, "Lead", 24301)
    carols = await _spawn(CAROL, "Helper", 24302)
    r = await _attach(BOB, base["id"], lead)
    assert r.status_code == 200 and r.json()["attached"] is True
    assert r.json()["kb"]["users"] == 1 and [a["name"] for a in r.json()["kb"]["agents"]] == ["Lead"]
    assert (await _attach(BOB, base["id"], lead)).json()["attached"] is False          # already
    assert (await _attach(BOB, base["id"], carols)).status_code == 404                  # not Bob's agent
    assert (await _attach(CAROL, base["id"], carols)).status_code == 404                # not Carol's knowledge base
    async with _client() as c:
        got = (await c.get(f"/fd/kb/for/{lead}", headers=_auth(BOB))).json()["bases"]
        assert [b["name"] for b in got] == ["Falcon data room"]
        assert (await c.get(f"/fd/kb/for/{lead}", headers=_auth(CAROL))).status_code == 404
        assert (await c.get(f"/fd/kb/{base['id']}", headers=_auth(BOB))).json()["agents"][0]["slug"] == lead
    r = await _detach(BOB, base["id"], lead)
    assert r.json()["detached"] is True and r.json()["kb"]["agents"] == []
    assert (await _detach(BOB, base["id"], lead)).json()["detached"] is False
    assert (await _detach(CAROL, base["id"], lead)).status_code == 404


# ── An agent searching what is attached to it ─────────────────────────


async def test_an_agent_finds_a_passage_only_in_its_knowledge_base_and_detaching_stops_it(deck, agents, tmp_path):
    base = await _base_with_site()
    lead = await _spawn(BOB, "Lead", 24303)
    agents.add("tok-lead", BOB, lead)
    tool = agents.tool("tok-lead", tmp_path / "ws")
    _own_knowledge(tmp_path / "ws")
    assert await tool.bases() == []                                                   # nothing attached yet
    got = await tool.execute("search", query="when was the roof redone")
    assert "2019" not in got.content
    await _attach(BOB, base["id"], lead)
    await tool.bases(fresh=True)                                                      # a new turn asks again

    got = await tool.execute("search", query="when was the roof redone")
    assert got.success and "2019" in got.content
    assert "in your knowledge and knowledge bases" in got.content
    assert "knowledge base “Falcon data room”" in got.content
    assert "doc='Falcon data room/Site'" in got.content                             # how to read it whole
    assert "knowledge-bases" not in got.content and str(_kb_dir(base["id"])) not in got.content
    got = await tool.execute("search", query="returns within 30 days")               # its own documents too
    assert "Returns are taken within 30 days." in got.content and "knowledge/handbook.md" in got.content

    listed = (await tool.execute("list")).content
    assert "Handbook — knowledge/handbook.md" in listed
    assert "Knowledge base “Falcon data room” — 2 documents:" in listed and "- Site" in listed
    got = await tool.execute("section", doc="Falcon data room/Site", section="Roof")
    assert got.success and got.content.startswith("[Knowledge base “Falcon data room”] Site › Site › Roof — "
                                                  "Falcon data room: site.md, from line ")
    assert "redone in 2019" in got.content and "knowledge/" not in got.content
    got = await tool.execute("outline", doc="Site")                                   # a bare name finds it too
    assert got.success and "Roof" in got.content and "Parking" in got.content
    got = await tool.execute("search", query="spaces", doc="Falcon data room/Site")
    assert "Forty spaces" in got.content and "Returns" not in got.content
    got = await tool.execute("section", doc="Handbook", section="Returns")            # its own, as before
    assert got.success and "knowledge/handbook.md" in got.content

    # The turn: the knowledge bases named, and the section the message bears on.
    pointers = await tool.pointers("When was the roof of the site redone?")
    assert pointers and pointers[0]["kb_name"] == "Falcon data room" and pointers[0]["doc_ref"] == "Falcon data room/Site"
    note = kn.knowledge_note(pointers, tool.bases_seen())
    assert note.startswith("Knowledge bases attached to you") and "“Falcon data room” (2 documents: " in note
    assert "in the knowledge base “Falcon data room” (doc='Falcon data room/Site', section='Roof')" in note

    await _detach(BOB, base["id"], lead)
    assert tool.bases_seen()                                                          # it still remembers…
    got = await tool.execute("search", query="when was the roof redone")              # …but the deck says no
    assert "2019" not in got.content
    got = await tool.execute("section", doc="Falcon data room/Site", section="Roof")
    assert not got.success and "No document matches" in got.error
    assert await tool.base_facts() == []                                             # the next turn: lessons first…
    assert await tool.pointers("When was the roof of the site redone?") == []        # …then its pointers
    assert tool.bases_seen() == []


async def test_an_agent_with_only_a_knowledge_base_searches_it(deck, agents, tmp_path):
    base = await _base_with_site()
    lead = await _spawn(BOB, "Lead", 24304)
    agents.add("tok-lead", BOB, lead)
    tool = agents.tool("tok-lead", tmp_path / "empty")
    got = await tool.execute("search", query="roof")
    assert not got.success and "no knowledge/ folder" in got.error
    await _attach(BOB, base["id"], lead)
    await tool.bases(fresh=True)                                                      # a new turn asks again
    got = await tool.execute("search", query="roof")
    assert got.success and "2019" in got.content
    assert (await tool.execute("list")).content.startswith("Knowledge base “Falcon data room”")


async def test_a_knowledge_base_not_attached_to_the_calling_agent_is_never_served(deck, agents):
    base = await _base_with_site()
    lead, other = await _spawn(BOB, "Lead", 24305), await _spawn(BOB, "Other", 24306)
    carols = await _spawn(CAROL, "Helper", 24307)
    await _attach(BOB, base["id"], lead)
    agents.add("tok-other", BOB, other)
    agents.add("tok-carol", CAROL, carols)
    # An attachment Carol's agent should never have had (written past the routes): still not served.
    kb.store().attach(carols, base["id"], CAROL)
    for token in ("tok-other", "tok-carol"):
        tool = agents.tool(token)
        assert await tool.bases() == []
        got = await tool.execute("search", query="roof")
        assert not got.success                                                        # nothing to search at all
    query = {"query": "roof"}
    async with _client() as c:                                                        # from another machine
        r = await c.post("/fd/kb/agent/search", json=query, headers={"X-Agent-Auth": "tok-other"})
        assert r.status_code == 401                                                   # …without the deck's secret
    loopback = httpx.ASGITransport(app=server.app, client=("127.0.0.1", 50002))
    async with httpx.AsyncClient(transport=loopback, base_url="http://fd.test") as c:
        r = await c.post("/fd/kb/agent/search", json=query, headers={"X-Agent-Auth": "tok-carol"})
        assert r.status_code == 200 and r.json() == {"passages": []}
        r = await c.post("/fd/kb/agent/search", json=query, headers={"X-Agent-Auth": "forged"})
        assert r.status_code == 403
        r = await c.post("/fd/kb/agent/search", json=query, headers={"X-Agent-Auth": "tok-other", "Origin": "http://x"})
        assert r.status_code == 403                                                   # a browser, never
        r = await c.post("/fd/kb/agent/read", json={"action": "list"}, headers={"X-Agent-Auth": "tok-other"})
        assert r.status_code == 404


async def test_removing_an_agent_drops_its_attachments(deck, agents):
    base = await _new(BOB, "Falcon data room")
    lead = await _spawn(BOB, "Lead", 24308)
    await _attach(BOB, base["id"], lead)
    async with _client() as c:
        r = await c.delete(f"/fd/processes/{lead}", headers=_auth(BOB))
    assert r.status_code == 200, r.text
    assert kb.store().agents(base["id"]) == []


async def test_a_public_pages_visitor_gets_no_knowledge_bases(deck, agents):
    base = await _base_with_site()
    lead = await _spawn(BOB, "Lead", 24309)
    agents.add("tok-lead", BOB, lead)
    await _attach(BOB, base["id"], lead)
    tool = agents.tool("tok-lead")
    assert [b["name"] for b in await tool.bases()] == ["Falcon data room"]
    visitor = speaker.Principal(speaker_id="v1", display_name="Visitor", owner_name="Bob", lane="v1",
                                agent_ref=lead, kind=speaker.PUBLIC_KIND)
    token = speaker.bind(visitor)
    try:
        assert await tool.bases(fresh=True) == [] and tool.bases_seen() == []
        got = await tool.execute("search", query="roof")
        assert not got.success
        assert await tool.pointers("When was the roof of the site redone?") == []
    finally:
        speaker.reset(token)
    assert await tool.pointers("When was the roof redone?", bases=False) == []     # the agent says so itself too


# ── The person's page: browsing one, and the model that reads into it ─


async def test_a_knowledge_base_is_browsed_as_an_agents_knowledge_is(deck):
    base = await _new(BOB, "Falcon data room")
    _seeded(base["id"], {"site.md": _SITE, "lease.md": _LEASE}, facts=["The service charge is 12 EUR per square metre."])
    _synced(base["id"])
    at = f"/fd/kb/{base['id']}/browse"
    async with _client() as c:
        got = (await c.get(at, headers=_auth(BOB))).json()
        assert got["agent"] == "Falcon data room" and sorted(d["title"] for d in got["documents"]) == ["Lease", "Site"]
        assert {"id": "facts.md", "title": "Facts"} in got["extras"]
        site = next(d for d in got["documents"] if d["title"] == "Site")
        doc = (await c.get(f"{at}/doc", headers=_auth(BOB), params={"id": site["id"]})).json()
        roof = next(s for s in doc["sections"] if s["title"] == "Roof")
        text = (await c.get(f"{at}/section", headers=_auth(BOB), params={"id": site["id"], "i": roof["i"]})).json()
        assert "redone in 2019" in text["text"]
        facts = (await c.get(f"{at}/extra", headers=_auth(BOB), params={"id": "facts.md"})).json()
        assert "12 EUR per square metre" in facts["text"]
        hits = (await c.get(f"{at}/search", headers=_auth(BOB), params={"q": "when was the roof redone"})).json()["results"]
        assert hits and hits[0]["title"] == "Site" and hits[0]["section"] == "Roof"
        for path, params in ((at, {}), (f"{at}/doc", {"id": site["id"]}), (f"{at}/search", {"q": "roof"})):
            assert (await c.get(path, headers=_auth(CAROL), params=params)).status_code == 404   # Bob's alone
        assert (await c.get(f"{at}/extra", headers=_auth(BOB), params={"id": "owner-rules.md"})).status_code == 404


async def test_the_person_picks_the_model_that_reads_into_a_knowledge_base(deck, monkeypatch):
    from captain_claw.flight_deck.agent_bundle import restore

    theirs = {"balanced": "model-b", "fast": "model-f"}

    async def tiers(owner_id):
        return [{"tier": t, "provider": "p", "model": m} for t, m in theirs.items()]

    async def resolve(owner_id, prefer=()):
        return next(({"provider": "p", "model": theirs[t]} for t in prefer if t in theirs), None)

    monkeypatch.setattr(restore, "tiers", tiers)
    monkeypatch.setattr(ap, "_resolve_tier", resolve)
    base = await _new(BOB, "Falcon data room")
    async with _client() as c:
        async def reader(**q):
            return (await c.get("/fd/agent-preset/reader", headers=_auth(BOB), params={"kb": base["id"], **q})).json()

        got = await reader()
        assert got["tier"] == "balanced" and got["model"] == "model-b" and [t["tier"] for t in got["tiers"]] == ["balanced", "fast"]
        got = await reader(tier="fast")
        assert got["tier"] == "fast" and got["model"] == "model-f" and got["via"] == "tiers"
        got = await reader(tier="nothing-like-it")
        assert got["tier"] == "balanced" and got["model"] == "model-b"
        r = await c.get("/fd/agent-preset/reader", headers=_auth(CAROL), params={"kb": base["id"]})
        assert r.status_code == 404


async def test_an_agent_called_search_still_has_its_knowledge_bases_listed(deck):
    base = await _new(BOB, "Falcon data room")
    slug = await _spawn(BOB, "search", 24310)
    assert slug == "search"                                                           # the route it could be taken for
    await _attach(BOB, base["id"], slug)
    async with _client() as c:
        r = await c.get(f"/fd/kb/for/{slug}", headers=_auth(BOB))
    assert r.status_code == 200 and [b["name"] for b in r.json()["bases"]] == ["Falcon data room"]


def test_a_document_is_read_once_however_many_searches_ask(tmp_path):
    folder = tmp_path / "knowledge"
    folder.mkdir()
    (folder / "INDEX.md").write_text("# Knowledge\n\n- [Site](site.md)\n", encoding="utf-8")
    (folder / "site.md").write_text(_SITE * 50, encoding="utf-8")
    tool = KnowledgeTool()
    [doc] = tool.documents(folder)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: tool.load(folder, doc), range(16)))
    assert len(doc.sections) == len({(s["start"], s["title"]) for s in doc.sections}) == 150


# ── P3: its facts as lessons, its suggestions, exams over it ──────────


async def test_a_specialist_has_its_knowledge_bases_facts_with_its_lessons(deck, agents, tmp_path, monkeypatch):
    from captain_claw import lessons

    monkeypatch.setattr(lessons, "PATH", tmp_path / "home" / "lessons.json")
    base = await _new(BOB, "Falcon data room")
    _seeded(base["id"], {"lease.md": _LEASE}, facts=["The service charge is 12 EUR per square metre a month."])
    lead = await _spawn(BOB, "Lead", 24311)
    agents.add("tok-lead", BOB, lead)
    tool = agents.tool("tok-lead", tmp_path / "ws")
    assert await tool.base_facts() == []                                              # nothing attached yet
    await _attach(BOB, base["id"], lead)
    asked: list[str] = []
    real_deck = tool._deck

    async def counting(method, route, payload=None, timeout=kn._DECK_TIMEOUT):
        asked.append(route)
        return await real_deck(method, route, payload, timeout)

    tool._deck = counting
    [path] = await tool.base_facts()
    assert path.parent == tmp_path / "home" / "kb-facts" and path.name == f"{base['id']}-v0.json"
    book = lessons.LessonBook(tmp_path / "home" / "lessons.json")
    book.set_bases([path])
    [fact] = book.relevant("What is the service charge per square metre?")
    assert fact["kb"] == "Falcon data room" and fact["taught_by"] == "kb" and "12 EUR" in fact["text"]
    assert book.relevant("What is the service charge per square metre?", bases=False) == []

    asked.clear()
    assert await tool.base_facts() == [path]                                          # kept while it stays as it is
    assert not any("/facts" in r for r in asked)
    _seeded(base["id"], {"site.md": _SITE}, facts=["The roof was redone in 2019."])
    kb.store().update(base["id"], version=1)                                          # as an apply moves it
    [newer] = await tool.base_facts()
    assert newer.name == f"{base['id']}-v1.json" and not path.exists()
    book.set_bases([newer])
    assert "2019" in book.relevant("When was the roof redone?")[0]["text"]

    carols = await _spawn(CAROL, "Helper", 24312)
    agents.add("tok-carol", CAROL, carols)
    other = agents.tool("tok-carol", tmp_path / "ws2")
    assert await other._deck("GET", f"/fd/kb/agent/facts?kb={base['id']}") == (
        404, {"detail": "That knowledge base isn't attached to you."})
    agents.act_as("tok-lead")
    await _detach(BOB, base["id"], lead)
    assert await tool.base_facts() == []


async def test_a_knowledge_bases_suggestions_go_to_an_agent_it_is_attached_to(deck):
    from captain_claw.flight_deck import agent_lessons

    base = await _new(BOB, "Falcon data room")
    preset_id = ap.save_docs(BOB, [{"name": "lease.md", "text": _LEASE, "chars": len(_LEASE)}], "")
    kb.seed(_kb_dir(base["id"]), BOB, {**ap.normalise({
        "rules": [{"text": "Quote the lease clause when you answer about rent."}],
        "escalation": [{"text": "Ask before you promise a tenant a rent reduction."}],
        "templates": [{"name": "Rent reminder", "body": "Dear tenant, the rent for {month} is due on the 1st."}],
        "intents": [{"name": "rent-review", "when": "A tenant asks about the yearly rent review",
                     "steps": ["Find the indexation clause", "Work out the new rent"]}]}),
        "id": preset_id, "knowledge": [{"doc": "lease.md", "title": "Lease", "summary": ""}]})
    lead = await _spawn(BOB, "Lead", 24313)
    at = f"/fd/kb/{base['id']}"
    async with _client() as c:
        got = (await c.get(f"{at}/suggestions", headers=_auth(BOB))).json()
        assert [r["text"] for r in got["rules"]] == ["Quote the lease clause when you answer about rent."]
        assert got["intents"][0]["name"] == "rent-review" and got["templates"][0]["name"] == "Rent reminder"
        assert (await c.get(f"{at}/suggestions", headers=_auth(CAROL))).status_code == 404
        r = await c.post(f"{at}/agents/{lead}/suggestions", headers=_auth(BOB), json={})
        assert r.status_code == 409 and "Attach Falcon data room" in r.json()["detail"]
    await _attach(BOB, base["id"], lead)
    async with _client() as c:
        r = await c.post(f"{at}/agents/{lead}/suggestions", headers=_auth(BOB),
                         json={"pick": {"rules": [0], "intents": [0]}})
        assert r.status_code == 200
        assert r.json()["added"] == {"rules": 1, "escalation": 0, "templates": 0, "intents": 1}
        assert (await c.post(f"{at}/agents/{lead}/suggestions", headers=_auth(BOB),
                             json={"pick": {"rules": []}})).status_code == 400
        r = await c.post(f"{at}/agents/{lead}/suggestions", headers=_auth(BOB), json={})   # all: the rest is new
        assert r.json()["added"] == {"rules": 0, "escalation": 1, "templates": 1, "intents": 0}
    agent_dir = server.DATA_DIR / lead
    record = ap.read_record(agent_dir)
    assert [(x["text"], x["taught_by"]) for x in record["rules"]] == [
        ("Quote the lease clause when you answer about rent.", "kb")]
    assert record["skills"] == ["rent-review"] and record["templates"][0]["name"] == "Rent reminder"
    taught = {x["text"] for x in agent_lessons.from_record(record)}
    assert "Ask before you promise a tenant a rent reduction." in taught
    # A setup that replaces its own keeps what a knowledge base gave it.
    entry = server._load_process_registry()[lead]
    workspace = Path(entry["workspace"]) if entry.get("workspace") else agent_dir / "data" / "workspace"
    ap.seed(agent_dir, workspace, BOB, {"rules": [{"text": "Answer in English."}]}, "replace")
    assert {x["text"] for x in ap.read_record(agent_dir)["rules"]} == {
        "Answer in English.", "Quote the lease clause when you answer about rent."}


def _long(title: str, sections: dict[str, str]) -> str:
    """A document whose sections are long enough to ask about (an exam's 400 characters)."""
    return f"# {title}\n\n" + "".join(f"## {h}\n\n{(body + ' ') * 12}\n\n" for h, body in sections.items())


async def test_an_exam_samples_the_attached_knowledge_bases_sections(deck, tmp_path):
    from captain_claw.flight_deck import agent_exam as ex

    base = await _new(BOB, "Falcon data room")
    _seeded(base["id"], {
        "site.md": _long("Site", {"Roof": "The roof was redone in 2019 by a local firm.",
                                  "Parking": "There are forty spaces, two of them for vans."}),
        "lease.md": _long("Lease", {"Term": "The lease runs until 31 March 2031, with one option to renew."})})
    lead = await _spawn(BOB, "Lead", 24314)
    workspace = tmp_path / "ws"
    (workspace / "knowledge").mkdir(parents=True)
    (workspace / "knowledge" / "INDEX.md").write_text("# Knowledge\n\n- [Handbook](handbook.md) — How we work.\n",
                                                    encoding="utf-8")
    (workspace / "knowledge" / "handbook.md").write_text(
        _long("Handbook", {"Returns": "Returns are taken within 30 days of delivery."}), encoding="utf-8")
    assert [s.title for s in await ex.sources(lead, workspace, BOB)] == ["Handbook"]  # nothing attached yet
    await _attach(BOB, base["id"], lead)
    assert [s.title for s in await ex.sources(lead, workspace)] == ["Handbook"]       # no owner: its own only
    srcs = await ex.sources(lead, workspace, BOB)
    assert sorted((s.title, s.kb) for s in srcs) == [
        ("Handbook", ""), ("Lease", "Falcon data room"), ("Site", "Falcon data room")]
    site = next(s for s in srcs if s.title == "Site")
    assert site.file.startswith(f"kb:{base['id']}/")
    assert site.file in await ex.exam_files(lead, workspace, BOB)
    picks = ex.sample(srcs, 10, "", 1)
    assert {p.get("kb", "") for p in picks} == {"", "Falcon data room"}             # its own, and the base's
    roof = next(c for c in ex.candidates(site) if c["title"] == "Roof")
    assert roof["kb"] == "Falcon data room" and "2019" in ex.section_text(srcs, roof)
    opened = [{"tool": "knowledge", "args": {"action": "section", "doc": "Falcon data room/Site", "section": "Roof"},
               "result": "…"}]
    assert ex.reached(roof, opened, None)
    async with _client() as c:
        got = (await c.get(f"/fd/agent-exam/{lead}", headers=_auth(BOB))).json()
    assert {m["title"]: m.get("kb", "") for m in got["materials"]} == {"Site": "Falcon data room",
                                                                         "Lease": "Falcon data room"}
    # The writer's question keeps its base (the page shows it; teaching names it), and so does one asked again.
    reply = '{"questions": [{"section": 1, "kind": "ask", "question": "When was the roof redone?", ' \
            '"answer": "The roof was redone in 2019.", "points": ["2019"]}]}'
    [written] = ex.parse_questions(reply, [roof])
    assert written["kb"] == "Falcon data room" and written["doc"] == roof["doc"]
    # Its answer taught: a fact naming the base's document, as the agent reads it there.
    job = ex.ExamJob(id="e1", agent=lead, owner_id=BOB, owner=ap.owner_key(BOB), questions=[{"id": "q1", **written}])
    assert ex.again_questions(job)[0]["kb"] == "Falcon data room"
    assert ex.teach_questions(job, workspace, {"q1"}) == 1
    [fact] = [x for x in ap.read_record(server.DATA_DIR / lead)["lessons"] if x["kind"] == "fact"]
    assert fact["source"] == {"doc": f"Falcon data room/{roof['doc_name'] or 'Site'}", "section": "Roof"}


async def test_lessons_taught_from_a_base_by_its_id_are_named_as_the_agent_reads_it(deck, tmp_path):
    """Exam questions used to drop their base, so their answers were taught
    as "kb:<id>/<file>", a name the knowledge tool doesn't take: the deck's
    start names them "<base>/<file>", and so does the agent's next lesson."""
    from captain_claw.flight_deck import agent_exam as ex
    from captain_claw.flight_deck import agent_lessons

    base = await _new(BOB, "Falcon data room")
    _seeded(base["id"], {"site.md": _long("Site", {"Roof": "The roof was redone in 2019 by a local firm."})})
    lead = await _spawn(BOB, "Lead", 24315)
    agent_dir = server.DATA_DIR / lead
    old = {"id": "q1", "doc": f"kb:{base['id']}/site.md", "doc_title": "Site", "doc_name": "site.md",
           "title": "Roof", "question": "When was the roof redone?", "expected": "The roof was redone in 2019."}
    assert ex.taught_doc(old) == "Falcon data room/site.md"                    # a question from before: its base
    assert ex.taught_doc({**old, "doc": "kb:gone/site.md"}) == "kb:gone/site.md"   # a base since deleted: as it was
    assert ex.taught_doc({**old, "doc": "site.md"}) == "site.md"                   # the agent's own document

    def lesson(text: str, doc: str) -> dict:
        return {"kind": "fact", "text": text, "source": {"doc": doc, "section": "Roof"}, "taught_by": "exam"}

    record = {**ap.read_record(agent_dir), "lessons": [
        lesson("The roof was redone in 2019.", f"kb:{base['id']}/site.md"),
        lesson("There are forty spaces.", "kb:gone/site.md"),
        lesson("Returns are taken within 30 days.", "handbook.md")]}
    (agent_dir / ap._RECORD).write_text(json.dumps(record), encoding="utf-8")
    agent_lessons.write(agent_dir, record)

    assert agent_lessons.ensure_all(server.DATA_DIR) >= 1
    docs = [x["source"]["doc"] for x in ap.read_record(agent_dir)["lessons"]]
    assert docs == ["Falcon data room/site.md", "kb:gone/site.md", "handbook.md"]
    shown = json.loads(agent_lessons.path(agent_dir).read_text(encoding="utf-8"))["lessons"]
    assert "Falcon data room/site.md" in {x["source"]["doc"] for x in shown}
    assert agent_lessons._kb_named_on_disk(agent_dir) == 0                      # once: nothing left to name
    assert agent_lessons.kb_named({"lessons": []}) == ({"lessons": []}, 0)
