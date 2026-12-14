"""Knowledge bases (flight_deck/knowledge_bases.py): documents read once into
one place that many agents search (their first phase: the store, reading
into it, and the deck's search).

* a person makes, names, lists, renames and deletes their own; nobody else
  sees them;
* the setup's read takes a knowledge base as its target: read with the
  person's tier, one read per knowledge base, the bell names it;
* applying writes the documents, facts, glossary and tables into it and
  keeps the rules, when-to-ask, templates and skills found as suggestions;
  adding keeps what it held (a document given again replaces its copy,
  a fact said again in other words is kept once), replacing starts again;
* what was read of each document is kept, and the rest read later;
* more documents than it keeps are refused before anything is written;
* the deck searches it through one index of its own, loaded on first use
  and let go when unused.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

import pytest

from captain_claw.datastore import DatastoreManager
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.semantic_memory import _EmbeddingProviderChain, _LocalHashEmbeddingProvider

from . import test_agent_preset as preset_tests
from .test_agent_preset import BOB, CAROL, _auth, _chaptered, _client, _model, _stage, _wait

deck = preset_tests.deck          # the agent setup's deck: a database with Bob and Carol, its own data folder


@pytest.fixture(autouse=True)
def _local_embeddings(monkeypatch):
    """Search indexes embed with the local hash model: no embedding server in tests."""
    monkeypatch.setattr(kb, "_embeddings", lambda: _EmbeddingProviderChain([_LocalHashEmbeddingProvider()]))
    yield
    for key in kb.INDEXES.loaded():
        kb.INDEXES.drop(Path(key))


async def _new(uid: str, name: str) -> dict:
    async with _client() as c:
        r = await c.post("/fd/kb", headers=_auth(uid), json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()


async def _read_into(uid: str, kb_id: str, files: list[tuple[str, bytes]], notes: list[dict] | None = None,
                     **extra) -> dict:
    staged = (await _stage(uid, files))["docs"]
    docs = [{"id": d["id"], **((notes or [])[i] if i < len(notes or []) else {})} for i, d in enumerate(staged)]
    async with _client() as c:
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(uid),
                         json={"kb": kb_id, "instructions": "", "docs": docs, **extra})
    assert r.status_code == 200, r.text
    return await _wait(uid, r.json()["id"])


async def _apply(uid: str, kb_id: str, job: dict, mode: str = "add", **edits) -> dict:
    preset = {**job["result"]["preset"], "id": job["result"]["id"], **edits}
    async with _client() as c:
        r = await c.post(f"/fd/kb/{kb_id}/apply", headers=_auth(uid), json={"preset": preset, "mode": mode})
    assert r.status_code == 200, r.text
    return r.json()


def _reply(**groups) -> str:
    return json.dumps({"rules": [], "escalation": [], "facts": [], "glossary": [], "templates": [], "intents": [],
                       "knowledge": [], **groups})


def _kb_dir(kb_id: str) -> Path:
    return kb.folder_of(kb_id)


# ── Making them ───────────────────────────────────────────────────────


async def test_a_person_makes_names_and_lists_their_own_knowledge_bases(deck):
    falcon = await _new(BOB, "  Falcon   data room ")
    assert falcon["name"] == "Falcon data room" and falcon["docs"] == 0 and falcon["documents"] == []
    assert _kb_dir(falcon["id"]).is_dir()
    await _new(BOB, "Handbook")
    async with _client() as c:
        r = await c.post("/fd/kb", headers=_auth(BOB), json={"name": "falcon DATA room"})
        assert r.status_code == 409 and "already have" in r.json()["detail"]
        listed = (await c.get("/fd/kb", headers=_auth(BOB))).json()
        assert [b["name"] for b in listed["bases"]] == ["Falcon data room", "Handbook"]
        assert listed["max_docs"] == kb.MAX_DOCS
        assert (await c.get("/fd/kb", headers=_auth(CAROL))).json()["bases"] == []
        # Nobody else's: not seen, not renamed, not deleted, not searched.
        for call in (c.get(f"/fd/kb/{falcon['id']}", headers=_auth(CAROL)),
                     c.patch(f"/fd/kb/{falcon['id']}", headers=_auth(CAROL), json={"name": "Mine"}),
                     c.get(f"/fd/kb/{falcon['id']}/search", headers=_auth(CAROL), params={"q": "x"}),
                     c.delete(f"/fd/kb/{falcon['id']}", headers=_auth(CAROL))):
            assert (await call).status_code == 404
        assert (await c.get("/fd/kb/not-an-id", headers=_auth(BOB))).status_code == 404
        r = await c.patch(f"/fd/kb/{falcon['id']}", headers=_auth(BOB), json={"name": "Handbook"})
        assert r.status_code == 409
        r = await c.patch(f"/fd/kb/{falcon['id']}", headers=_auth(BOB), json={"name": "Project Falcon"})
        assert r.status_code == 200 and r.json()["name"] == "Project Falcon" and r.json()["version"] == 1


# ── Reading into one ──────────────────────────────────────────────────


_FOUND = _reply(
    rules=[{"text": "Always quote the clause number.", "source": {"doc": "lease.md", "section": "Terms"}}],
    escalation=[{"text": "Ask before sharing a counterparty's name."}],
    templates=[{"name": "Finding", "body": "Clause {n}: {finding}"}],
    intents=[{"name": "Review a lease", "when": "Someone asks about a lease.", "steps": ["Find the clause."]}],
    facts=[{"content": "The lease runs until 31 March 2031.", "importance": 8,
            "source": {"doc": "lease.md", "section": "Term"}},
           {"content": "Rent rises 3% a year.", "source": {"doc": "lease.md", "section": "Rent"}}],
    glossary=[{"term": "Break clause", "meaning": "When the tenant may leave early."}],
    knowledge=[{"doc": "lease.md", "title": "Head lease", "summary": "The main lease."},
               {"doc": "notes.md", "title": "Site notes", "summary": "Notes from the visit."}])


async def test_documents_are_read_into_a_knowledge_base_and_kept_there(deck, monkeypatch):
    base = await _new(BOB, "Falcon data room")
    calls = _model(monkeypatch, _FOUND)
    job = await _read_into(BOB, base["id"], [("lease.md", b"# Lease\n\nThe lease runs until 31 March 2031.\n"),
                                             ("notes.md", b"# Notes\n\nThe roof was redone in 2019.\n")],
                           notes=[{}, {"read": False}])
    assert job["state"] == "done", job
    assert (job["target"], job["agent"], job["agent_name"], job["via"]) == (
        f"kb:{base['id']}", "", "Falcon data room", "tiers")
    assert len(calls) == 1 and "The lease runs until" in calls[0]["user"]
    assert "roof" not in calls[0]["user"]                                  # knowledge only: not read

    done = await _apply(BOB, base["id"], job)
    assert done["counts"]["knowledge"] == 2 and done["counts"]["facts"] == 2 and done["counts"]["rules"] == 1
    folder = _kb_dir(base["id"]) / "knowledge"
    assert sorted(p.name for p in folder.iterdir()) == ["INDEX.md", "facts.md", "glossary.md", "lease.md", "notes.md"]
    index = (folder / "INDEX.md").read_text()
    assert index.startswith("# Knowledge base: Falcon data room\n\nThe documents in this knowledge base.")
    assert "- [Head lease](lease.md) — The main lease." in index
    facts = (folder / "facts.md").read_text()
    assert facts.startswith("# Facts") and "- Rent rises 3% a year. (from lease.md — Rent)" in facts
    assert "**Break clause**" in (folder / "glossary.md").read_text()
    # How to work isn't the knowledge base's: kept as suggestions, written nowhere an agent reads.
    record = kb.read_record(_kb_dir(base["id"]))
    assert [r["text"] for r in record["suggestions"]["rules"]] == ["Always quote the clause number."]
    assert [i["name"] for i in record["suggestions"]["intents"]] == ["review-a-lease"]
    assert record["suggestions"]["escalation"] and record["suggestions"]["templates"]
    assert "clause number" not in "".join(p.read_text() for p in folder.iterdir())
    assert record["version"] == 1 and record["model"] == job["model"] != ""
    assert done["kb"]["docs"] == 2 and done["kb"]["facts"] == 2 and done["kb"]["suggestions"]["rules"] == 1
    assert done["kb"]["bytes"] > 0 and done["kb"]["version"] == 1
    assert [d["title"] for d in done["kb"]["documents"]] == ["Head lease", "Site notes"]
    # The read is spent: its documents are gone, and no agent was touched.
    assert ap.load_docs(BOB, job["result"]["id"]) == []
    assert not any(p.name not in (".agent-presets", "knowledge-bases") and p.is_dir()
                   for p in ap._data_dir().iterdir())


async def test_a_knowledge_base_is_read_with_the_persons_chosen_tier(deck, monkeypatch):
    base = await _new(BOB, "Handbook")
    asked: list[tuple] = []

    async def tier(uid, prefer=()):
        asked.append(prefer)
        return {"provider": "ollama", "model": f"{prefer[0]}-model", "base_url": "http://127.0.0.1:1"}

    monkeypatch.setattr(ap, "_resolve_tier", tier)
    _model(monkeypatch, _FOUND)
    job = await _read_into(BOB, base["id"], [("lease.md", b"# Lease\n\nShort.\n")], tier="reason")
    assert job["model"] == "reason-model" and asked[-1] == ("reason", *ap._TIERS)
    async with _client() as c:
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB),
                         json={"kb": base["id"], "agent": "some-agent", "docs": [], "instructions": "x"})
        assert r.status_code == 400 and "not both" in r.json()["detail"]
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(CAROL),
                         json={"kb": base["id"], "docs": [], "instructions": "x"})
        assert r.status_code == 404


async def test_one_read_per_knowledge_base_and_the_dialog_finds_its_own(deck, monkeypatch):
    a, b = await _new(BOB, "A"), await _new(BOB, "B")
    _model(monkeypatch, _FOUND)
    first = await _read_into(BOB, a["id"], [("lease.md", b"# Lease\n\nOne.\n")])
    other = await _read_into(BOB, b["id"], [("lease.md", b"# Lease\n\nTwo.\n")])
    async with _client() as c:
        got = (await c.get("/fd/agent-preset/prepare", headers=_auth(BOB), params={"kb": a["id"]})).json()["job"]
        assert got["id"] == first["id"]
        assert (await c.get("/fd/agent-preset/prepare", headers=_auth(BOB))).json()["job"] is None  # a new agent's
    again = await _read_into(BOB, a["id"], [("lease.md", b"# Lease\n\nThree.\n")])
    async with _client() as c:
        got = (await c.get("/fd/agent-preset/prepare", headers=_auth(BOB), params={"kb": a["id"]})).json()["job"]
        assert got["id"] == again["id"]                                   # the new read replaced the first
        got = (await c.get("/fd/agent-preset/prepare", headers=_auth(BOB), params={"kb": b["id"]})).json()["job"]
        assert got["id"] == other["id"]                                   # the other one's stays


async def test_the_bell_names_the_knowledge_base(deck):
    job = ap.ReadJob(id="0" * 24, owner=BOB, owner_id=BOB, target="kb:" + "a" * 24, agent_name="Falcon data room",
                     state="done", steps=3, tokens=1200)
    await ap._tell(job)
    [note] = await deck.list_notifications(BOB)
    assert note["title"] == "The documents for Falcon data room are read and ready to review"
    assert (note["ref_type"], note["ref_id"]) == ("knowledge_base", "a" * 24)


# ── Adding and replacing ──────────────────────────────────────────────


async def test_adding_keeps_what_it_held_and_replacing_starts_again(deck, monkeypatch):
    base = await _new(BOB, "Falcon data room")
    _model(monkeypatch, _FOUND)
    await _apply(BOB, base["id"], await _read_into(
        BOB, base["id"], [("lease.md", b"# Lease\n\nUntil 2031.\n"), ("notes.md", b"# Notes\n\nRoof.\n")]))
    folder = _kb_dir(base["id"]) / "knowledge"

    # Added: a new document, the lease given again, a fact said again in other words, a new fact.
    _model(monkeypatch, _reply(
        facts=[{"content": "Rent rises by 3% each year.", "source": {"doc": "lease.md"}},
               {"content": "Service charge is 12 EUR per square metre.", "source": {"doc": "costs.md"}}],
        glossary=[{"term": "break clause", "meaning": "When the tenant may leave early, with 6 months' notice."}],
        knowledge=[{"doc": "lease.md", "title": "Head lease (signed)", "summary": "The signed lease."},
                   {"doc": "costs.md", "title": "Costs", "summary": "Running costs."}]))
    done = await _apply(BOB, base["id"], await _read_into(
        BOB, base["id"], [("lease.md", b"# Lease\n\nUntil 2031, signed.\n"), ("costs.md", b"# Costs\n\n12 EUR.\n")]))
    assert done["totals"]["knowledge"] == 3 and done["counts"]["knowledge"] == 2
    assert "signed" in (folder / "lease.md").read_text()
    assert sorted(p.name for p in folder.glob("*.md")) == [
        "INDEX.md", "costs.md", "facts.md", "glossary.md", "lease.md", "notes.md"]
    record = kb.read_record(_kb_dir(base["id"]))
    assert [f["content"] for f in record["facts"]] == [
        "The lease runs until 31 March 2031.",
        "Rent rises by 3% each year.",                               # said again: the wordier one, in its place
        "Service charge is 12 EUR per square metre."]
    [term] = record["glossary"]                                       # one term, the fuller meaning
    assert term["term"].lower() == "break clause" and "6 months" in term["meaning"]
    assert record["version"] == 2 and done["kb"]["version"] == 2
    assert [r["text"] for r in record["suggestions"]["rules"]] == ["Always quote the clause number."]

    # Replaced: only this read's documents and facts.
    _model(monkeypatch, _reply(facts=[{"content": "Only this."}],
                               knowledge=[{"doc": "fresh.md", "title": "Fresh", "summary": ""}]))
    done = await _apply(BOB, base["id"], await _read_into(BOB, base["id"], [("fresh.md", b"# Fresh\n\nNew.\n")]),
                        mode="replace")
    assert sorted(p.name for p in folder.glob("*.md")) == ["INDEX.md", "facts.md", "fresh.md"]
    record = kb.read_record(_kb_dir(base["id"]))
    assert [f["content"] for f in record["facts"]] == ["Only this."] and record["glossary"] == []
    assert record["suggestions"]["rules"] == [] and done["totals"]["knowledge"] == 1


async def test_more_documents_than_it_keeps_are_refused_before_anything_is_written(deck, monkeypatch):
    base = await _new(BOB, "Small")
    _model(monkeypatch, _FOUND)
    await _apply(BOB, base["id"], await _read_into(BOB, base["id"], [("lease.md", b"# L\n\nA.\n")]))
    monkeypatch.setattr(kb, "MAX_DOCS", 2)
    job = await _read_into(BOB, base["id"], [("notes.md", b"# N\n\nB.\n"), ("other.md", b"# O\n\nC.\n")])
    preset = {**job["result"]["preset"], "id": job["result"]["id"],
              "knowledge": [{"doc": "notes.md", "title": "N", "summary": ""}, {"doc": "other.md", "title": "O", "summary": ""}]}
    before = sorted(p.name for p in (_kb_dir(base["id"]) / "knowledge").iterdir())
    async with _client() as c:
        r = await c.post(f"/fd/kb/{base['id']}/apply", headers=_auth(BOB), json={"preset": preset})
    assert r.status_code == 400 and "at most 2 documents" in r.json()["detail"]
    assert sorted(p.name for p in (_kb_dir(base["id"]) / "knowledge").iterdir()) == before
    assert ap.load_docs(BOB, job["result"]["id"])                       # still there to apply another way


async def test_a_spreadsheet_becomes_a_table_in_the_knowledge_base(deck, monkeypatch):
    base = await _new(BOB, "Prices")
    _model(monkeypatch, _reply(knowledge=[{"doc": "prices.csv", "title": "Prices", "summary": "Plans."}]))
    job = await _read_into(BOB, base["id"], [("prices.csv", b"plan,price,seats\nStarter,19,3\nTeam,49,10\n")])
    done = await _apply(BOB, base["id"], job)
    assert done["tables"] == ["prices"] and done["tables_made"] == 1
    tables = DatastoreManager(_kb_dir(base["id"]) / "tables.db")
    try:
        got = await tables.query("prices")
        rows = got["rows"] if isinstance(got, dict) else got
        assert len(rows) == 2
    finally:
        await tables.close()
    assert kb.read_record(_kb_dir(base["id"]))["tables"][0]["rows"] == 2


# ── What was read ─────────────────────────────────────────────────────


async def test_what_was_read_is_kept_and_the_rest_read_later(deck, monkeypatch):
    monkeypatch.setattr(ap.psel, "BUDGETS", {**ap.psel.BUDGETS, "quick": 500})      # 2,000 characters
    base = await _new(BOB, "Handbook")
    _model(monkeypatch, _reply(knowledge=[{"doc": "handbook.md", "title": "Handbook", "summary": "Chapters."}]))
    await _apply(BOB, base["id"], await _read_into(BOB, base["id"], [("handbook.md", _chaptered().encode())],
                                                   budget="quick"))
    [doc] = kb.view(kb.store().get(base["id"]), kb.read_record(_kb_dir(base["id"])))["documents"]
    assert doc["read"]["state"] == "partial" and 0 < doc["read"]["sections"] < doc["read"]["of"]
    first = doc["read"]["sections"]

    async with _client() as c:
        r = await c.post(f"/fd/kb/{base['id']}/stage", headers=_auth(BOB), json={"docs": ["handbook.md", "gone.md"]})
    staged = r.json()
    assert [d["name"] for d in staged["docs"]] == ["handbook.md"] and staged["docs"][0]["origin"] == "knowledge"
    assert staged["docs"][0]["read"]["sections"] == first and "gone.md" in staged["warnings"][0]
    async with _client() as c:
        r = await c.post("/fd/agent-preset/prepare", headers=_auth(BOB), json={
            "kb": base["id"], "instructions": "", "docs": [{"id": staged["docs"][0]["id"]}], "budget": "all"})
    job = await _wait(BOB, r.json()["id"])
    done = await _apply(BOB, base["id"], job)
    assert done["counts"]["read_again"] == 1 and done["totals"]["knowledge"] == 1
    [doc] = done["kb"]["documents"]
    assert doc["read"]["state"] == "full" and doc["read"]["sections"] == doc["read"]["of"]
    async with _client() as c:
        r = await c.post(f"/fd/kb/{base['id']}/stage", headers=_auth(BOB), json={"docs": ["handbook.md"]})
    assert r.json()["docs"] == [] and "all of it is read already" in r.json()["warnings"][0]


def test_a_document_from_an_agents_knowledge_joins_a_knowledge_base_as_a_new_one(deck):
    kb_dir = kb.folder_of("b" * 24)
    text = "# Handbook\n\nHow returns work.\n"
    preset_id = ap.save_docs(BOB, [{"name": "handbook.md", "text": text, "chars": len(text), "origin": "knowledge",
                                    "agent": "helpdesk"}], "")
    assert ap.load_docs(BOB, preset_id)[0]["agent"] == "helpdesk"
    done = kb.seed(kb_dir, BOB, {**ap.normalise({}), "id": preset_id,
                                 "knowledge": [{"doc": "handbook.md", "title": "Handbook", "summary": ""}]})
    assert done["counts"]["read_again"] == 0 and done["totals"]["knowledge"] == 1
    assert "How returns work." in (kb_dir / "knowledge" / "handbook.md").read_text()


# ── Search ────────────────────────────────────────────────────────────


def _seeded(kb_id: str, docs: dict[str, str], facts: list[str] = ()) -> None:
    preset_id = ap.save_docs(BOB, [{"name": n, "text": t, "chars": len(t)} for n, t in docs.items()], "")
    kb.seed(_kb_dir(kb_id), BOB, {**ap.normalise({"facts": [{"content": f} for f in facts]}), "id": preset_id,
                                  "knowledge": [{"doc": n, "title": Path(n).stem.title(), "summary": ""} for n in docs]})


def _synced(kb_id: str) -> None:
    """Its index open and holding every document (the sync it starts with, waited for; then one more)."""
    index, _tool = kb.INDEXES.get(_kb_dir(kb_id))
    deadline = time.monotonic() + 60
    while getattr(index, "_sync_running", False) and time.monotonic() < deadline:
        time.sleep(0.02)
    index._sync_once()


async def test_the_deck_searches_a_knowledge_base_through_one_index(deck):
    base = await _new(BOB, "Falcon data room")
    _seeded(base["id"], {
        "lease.md": "# Lease\n\n## Term\n\nThe lease runs until 31 March 2031.\n\n## Rent\n\nRent rises 3% a year.\n",
        "site.md": "# Site\n\n## Roof\n\nThe roof was redone in 2019 by a local firm.\n"},
        facts=["The service charge is 12 EUR per square metre."])
    _synced(base["id"])
    async with _client() as c:
        r = await c.get(f"/fd/kb/{base['id']}/search", headers=_auth(BOB), params={"q": "when was the roof redone"})
        [best, *_] = r.json()["passages"]
        assert best["doc"] == "Site" and "2019" in best["text"] and best["where"].startswith("Site")
        assert best["file"] == "site.md" and best["first"] >= 1
        r = await c.get(f"/fd/kb/{base['id']}/search", headers=_auth(BOB), params={"q": "service charge"})
        assert any("12 EUR" in p["text"] and p["file"] == "facts.md" for p in r.json()["passages"])
        r = await c.get(f"/fd/kb/{base['id']}/search", headers=_auth(BOB), params={"q": "rent", "doc": "Lease"})
        assert {p["doc"] for p in r.json()["passages"]} == {"Lease"}
        r = await c.get(f"/fd/kb/{base['id']}/search", headers=_auth(BOB), params={"q": "rent", "doc": "Nope"})
        assert r.status_code == 404
    index, _ = kb.INDEXES.get(_kb_dir(base["id"]))
    assert Path(index.db_path).parent == _kb_dir(base["id"]) / "index"
    paths = {r[0] for r in index._conn_or_raise().execute("SELECT DISTINCT path FROM memory_chunks").fetchall()}
    assert paths and all(p.startswith("knowledge/") for p in paths)       # its documents alone


async def test_the_deck_keeps_a_few_indexes_and_lets_go_of_the_least_used(deck, monkeypatch):
    monkeypatch.setattr(kb, "_OPEN", 2)
    bases = [await _new(BOB, f"KB {n}") for n in range(3)]
    for b in bases:
        _seeded(b["id"], {"a.md": f"# A\n\nSomething about {b['name']}.\n"})
        _synced(b["id"])
    assert kb.INDEXES.loaded() == [str(_kb_dir(b["id"])) for b in bases[1:]]
    kb.INDEXES.get(_kb_dir(bases[1]["id"]))                                 # used again: the newest
    kb.INDEXES.get(_kb_dir(bases[0]["id"]))
    assert kb.INDEXES.loaded() == [str(_kb_dir(bases[1]["id"])), str(_kb_dir(bases[0]["id"]))]
    monkeypatch.setattr(kb, "_IDLE_S", 0.0)
    await asyncio.sleep(0.01)
    kb.INDEXES.get(_kb_dir(bases[2]["id"]))
    assert kb.INDEXES.loaded() == [str(_kb_dir(bases[2]["id"]))]          # the unused ones let go


async def test_a_creator_in_studio_keeps_fewer_documents(deck, monkeypatch):
    from captain_claw.flight_deck import creators

    async def studio(db, user):
        return {"on": True, "full_captain": False}

    monkeypatch.setattr(creators, "studio_state", studio)
    async with _client() as c:
        assert (await c.get("/fd/kb", headers=_auth(BOB))).json()["max_docs"] == kb.STUDIO_MAX_DOCS == 500


async def test_deleting_takes_everything_with_it_and_stops_its_read(deck, monkeypatch):
    base = await _new(BOB, "Gone soon")
    _model(monkeypatch, _FOUND)
    waiting = await _read_into(BOB, base["id"], [("lease.md", b"# Lease\n\nOne.\n")])
    _seeded(base["id"], {"a.md": "# A\n\nText.\n"})
    _synced(base["id"])
    running = ap.ReadJob(id="1" * 24, owner=ap.owner_key(BOB), owner_id=BOB, target=f"kb:{base['id']}")
    ap._JOBS[running.id] = running
    try:
        async with _client() as c:
            r = await c.delete(f"/fd/kb/{base['id']}", headers=_auth(BOB))
            assert r.status_code == 200
            assert (await c.get(f"/fd/kb/{base['id']}", headers=_auth(BOB))).status_code == 404
        assert not _kb_dir(base["id"]).exists() and kb.INDEXES.loaded() == []
        assert running.stopping
        assert ap.load_docs(BOB, waiting["result"]["id"]) == []            # the read waiting for review went too
        async with _client() as c:
            got = await c.get("/fd/agent-preset/prepare", headers=_auth(BOB), params={"kb": base["id"]})
            assert got.json()["job"] is None
    finally:
        ap._JOBS.pop(running.id, None)


_TOPICS = ("lease", "payroll", "pension", "warranty", "insurance", "licence", "tax", "debt", "supplier", "customer")


def _synthetic(n: int) -> str:
    """Document *n* of a made-up data room: ten sections of a few paragraphs, each with its own numbers."""
    topic = _TOPICS[n % len(_TOPICS)]
    out = [f"# {topic.title()} file {n}", ""]
    for s in range(10):
        out += [f"## Section {s + 1}: {topic} schedule {n}-{s}", ""]
        for p in range(3):
            out += [f"The {topic} agreement {n}-{s}-{p} sets an amount of {1000 + n * 7 + s * 3 + p} EUR, "
                    f"reviewed every {12 + s} months by the {('finance', 'legal', 'operations')[p]} team. "
                    f"Counterparty reference {n * 100 + s}-{p}; notice period {30 + p * 15} days.", ""]
    return "\n".join(out)


async def test_a_knowledge_base_of_400_documents_answers_search_quickly(deck):
    base = await _new(BOB, "Large data room")
    _seeded(base["id"], {f"doc-{n:03d}.md": _synthetic(n) for n in range(400)})
    _synced(base["id"])
    index, _ = kb.INDEXES.get(_kb_dir(base["id"]))
    files = index._conn_or_raise().execute("SELECT COUNT(DISTINCT path) FROM memory_chunks").fetchone()[0]
    assert files == 400 + 1                                                # the documents and INDEX.md
    times = []
    for q in ("pension agreement notice period", "warranty reviewed by the legal team", "tax schedule 217-4",
              "Counterparty reference 31205-1", "insurance amount EUR", "who reviews supplier agreements"):
        start = time.perf_counter()
        found = await kb.search(_kb_dir(base["id"]), q, limit=5)
        times.append(time.perf_counter() - start)
        assert found, q
    assert statistics.median(times) <= 0.2, times
    found = await kb.search(_kb_dir(base["id"]), "Counterparty reference 31205-1", limit=5)
    assert found[0]["file"] == "doc-312.md"
