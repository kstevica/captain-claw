"""A knowledge base made from an agent (shared-knowledge plan P4): its
documents, setup facts, glossary and tables move — nothing read again — into a
new knowledge base attached back to it; it keeps how it works. Its exam asks
about the same sections before and after."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from captain_claw.datastore import DatastoreManager
from captain_claw.flight_deck import agent_exam as ex
from captain_claw.flight_deck import agent_lessons
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_preset_tables as ptables
from captain_claw.flight_deck import kb_from_agent as kfa
from captain_claw.flight_deck import knowledge_bases as kb
from captain_claw.flight_deck import server
from captain_claw.flight_deck.data_library import datastore_file

from . import test_agent_preset as preset_tests
from . import test_knowledge_bases as kb_tests
from .test_agent_preset import BOB, CAROL, _auth, _client, _setup, _sheet_doc, _spawn, _xlsx

deck = preset_tests.deck                        # a database with Bob and Carol, its own data folder
_local_embeddings = kb_tests._local_embeddings  # indexes embed with the local hash model


def _long(title: str, sections: dict[str, str]) -> str:
    """A document whose sections are long enough to ask about (an exam's 400 characters)."""
    return f"# {title}\n\n" + "".join(f"## {h}\n\n{(body + ' ') * 12}\n\n" for h, body in sections.items())


_SITE = _long("Site", {"Roof": "The roof was redone in 2019 by a local firm.",
                       "Parking": "There are forty spaces, two of them for vans."})
_LEASE = _long("Lease", {"Term": "The lease runs until 31 March 2031, with one option to renew."})


def _place(slug: str) -> tuple[Path, Path]:
    entry = server._load_process_registry()[slug]
    agent_dir = server.DATA_DIR / slug
    return agent_dir, Path(entry["workspace"]) if entry.get("workspace") else agent_dir / "data" / "workspace"


async def _share(uid: str, slug: str, name: str):
    async with _client() as c:
        return await c.post("/fd/kb/from-agent", headers=_auth(uid), json={"agent": slug, "name": name})


async def _onboarded(tmp_path: Path, monkeypatch) -> tuple[str, Path, Path]:
    """Bob's agent, off, set up with two documents and a workbook (its tables waiting for its next start),
    a rule, a skill, two facts and a term — and a fact an exam taught it, and a note of its own."""
    monkeypatch.setattr(server, "_process_is_alive", lambda s: False)
    lead = await _spawn(BOB, "Lead", 24320)
    agent_dir, workspace = _place(lead)
    done = ap.seed(agent_dir, workspace, BOB, _setup(
        BOB, [{"name": "site.md", "text": _SITE}, {"name": "lease.md", "text": _LEASE},
              _sheet_doc(_xlsx(tmp_path / "src" / "Price list.xlsx"))],
        rules=[{"text": "Quote the lease clause when you answer about rent."}],
        intents=[{"name": "rent-review", "when": "A tenant asks about the rent review", "steps": ["Find 2.2"]}],
        facts=[{"content": "The roof was redone in 2019."}, {"content": "The lease runs until 31 March 2031."}],
        glossary=[{"term": "Break clause", "meaning": "The tenant's right to end the lease early"}]))
    ptables.leave_tables(agent_dir, done["drop"], done["tables"])
    record = agent_lessons.taught_facts(ap.read_record(agent_dir), [{"content": "Rent is due on the 1st."}],
                                        taught_by="exam")
    ap.rewrite_lessons(agent_dir, workspace, record)
    (workspace / "knowledge" / "my-notes.md").write_text("# Notes\n\nWhat I noted myself.\n", encoding="utf-8")
    return lead, agent_dir, workspace


def _sections(srcs: list) -> list[tuple[str, str, str]]:
    return sorted((s.title, c["title"], ex.section_text(srcs, {**c, "doc": s.file, **({"kb": s.kb} if s.kb else {})})
                   or "") for s in srcs for c in ex.candidates(s))


async def test_an_agents_knowledge_moves_into_a_knowledge_base_attached_back(deck, tmp_path, monkeypatch):
    lead, agent_dir, workspace = await _onboarded(tmp_path, monkeypatch)
    own = await ex.sources(lead, workspace, BOB)
    before = _sections(own)
    assert {t for t, _, _ in before} == {"Site", "Lease"} and all(t for _, _, t in before)
    lease = next(s for s in own if s.title == "Lease")
    old = {**next(c for c in ex.candidates(lease) if c["title"] == "Term"), "doc": lease.file, "doc_title": "Lease"}

    async def no_read(*a, **k):
        raise AssertionError("nothing is read again")

    monkeypatch.setattr(ap, "_call", no_read)
    assert (await _share(CAROL, lead, "Riverside data room")).status_code == 404     # not hers
    r = await _share(BOB, lead, "Riverside data room")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["moved"] == {"knowledge": 3, "facts": 2, "glossary": 1, "tables": 2}
    assert body["warnings"] == [] and body["running"] is False
    base = body["kb"]
    assert base["name"] == "Riverside data room" and base["docs"] == 3 and base["facts"] == 2
    assert [a["slug"] for a in base["agents"]] == [lead]
    assert {t["name"] for t in base["tables"]} == {"price_list_plans", "price_list_add_ons"}

    # The knowledge base: the same files, its index, facts and glossary, its tables with their rows.
    kb_dir = kb.folder_of(base["id"])
    folder = kb_dir / "knowledge"
    assert {"site.md", "lease.md", "price-list.md", "INDEX.md", "facts.md", "glossary.md"} <= {
        p.name for p in folder.iterdir()}
    assert (folder / "INDEX.md").read_text().startswith("# Knowledge base: Riverside data room")
    assert "The roof was redone in 2019." in (folder / "facts.md").read_text()
    db = DatastoreManager(kb_dir / "tables.db")
    try:
        got = await db.query("price_list_plans")
        assert [r[1:3] for r in got["rows"]] == [["00123", "Basic"], ["00124", "Pro"]]
    finally:
        await db.close()
    assert {x["text"] for x in kb.fact_lessons(kb.read_record(kb_dir), base["name"])} == {
        "The roof was redone in 2019.", "The lease runs until 31 March 2031."}

    # The agent: how it works stays, with what an exam taught it and its own note; the rest is gone.
    record = ap.read_record(agent_dir)
    assert record["knowledge"] == [] and record["tables"] == [] and record["glossary"] == []
    assert [x["text"] for x in record["rules"]] == ["Quote the lease clause when you answer about rent."]
    assert record["skills"] == ["rent-review"]
    taught = {(x["kind"], x["text"]) for x in agent_lessons.from_record(record)}
    assert ("fact", "Rent is due on the 1st.") in taught and ("fact", "The roof was redone in 2019.") not in taught
    own = {p.name for p in (workspace / "knowledge").iterdir()}
    assert "my-notes.md" in own and "owner-rules.md" in own
    assert not own & {"site.md", "lease.md", "price-list.md", "INDEX.md", "glossary.md"}
    waiting = json.loads(ptables.pending_path(agent_dir).read_text())
    assert waiting["tables"] == [] and set(waiting["drop"]) == {"price_list_plans", "price_list_add_ons"}
    assert "price_list" not in body["block"] and "Your tables" not in body["block"] and "rent-review" in body["block"]

    # Its exam asks about the same sections, now from the knowledge base; and a question from before finds its own.
    after = await ex.sources(lead, workspace, BOB)
    assert _sections(after) == before and {s.kb for s in after if ex.candidates(s)} == {"Riverside data room"}
    assert "31 March 2031" in (ex.section_text(after, old) or "")
    looked = [{"tool": "knowledge", "args": {"action": "section", "doc": "Riverside data room/Lease", "section": "Term"},
               "result": ""}]
    assert ex.reached(old, looked, None)

    # Nothing left to share; a name it has is taken.
    assert (await _share(BOB, lead, "Another")).status_code == 400
    other = await _spawn(BOB, "Other", 24321)
    assert (await _share(BOB, other, "Riverside data room")).status_code == 409


async def test_an_agent_with_a_public_page_keeps_its_documents(deck, tmp_path, monkeypatch):
    from captain_claw.flight_deck import agent_sharing
    from captain_claw.flight_deck.auth import get_db

    lead, agent_dir, _ = await _onboarded(tmp_path, monkeypatch)

    async def page(self, ref):
        return {"agent_ref": ref}

    monkeypatch.setattr(agent_sharing, "process_ref", lambda slug, entry: f"process:{slug}")
    monkeypatch.setattr(type(get_db()), "get_public_agent", page)
    r = await _share(BOB, lead, "Riverside data room")
    assert r.status_code == 409 and "public page" in r.json()["detail"]
    assert len(ap.read_record(agent_dir)["knowledge"]) == 3


async def test_a_running_agents_tables_are_read_from_its_datastore(tmp_path):
    agent = tmp_path / "agent"
    store = DatastoreManager(datastore_file(agent))
    await store.create_table("stock", [{"name": "sku", "type": "text"}, {"name": "qty", "type": "integer"}])
    await store.insert_rows("stock", [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 2}])
    await store.close()
    got, missed = kfa.export_tables(agent, [{"name": "stock", "doc": "Stock.csv", "sheet": None},
                                            {"name": "gone", "doc": "Old.csv", "sheet": None}])
    assert missed == ["gone"]
    assert got == [{"name": "stock", "doc": "Stock.csv", "sheet": None, "cut": False,
                    "columns": [{"name": "sku", "type": "text"}, {"name": "qty", "type": "integer"}],
                    "rows": [["A", 1], ["B", 2]]}]


def test_what_its_admin_gave_as_its_base_stays_when_its_user_moves_the_rest():
    record = {"knowledge": [{"doc": "a.md", "file": "a.md"}, {"doc": "b.md", "file": "b.md", "layer": "base"}],
              "glossary": [{"term": "X", "meaning": "x", "layer": "base"}],
              "tables": [{"name": "t", "layer": "base"}],
              "lessons": [{"kind": "fact", "text": "f1", "taught_by": "setup"},
                          {"kind": "fact", "text": "f2", "taught_by": "exam"},
                          {"kind": "fact", "text": "f3", "taught_by": "setup", "layer": "base"}]}
    theirs = kfa.moving(record, keep_base=True)
    assert [e["doc"] for e in theirs["knowledge"]] == ["a.md"] and theirs["glossary"] == [] and theirs["tables"] == []
    assert [x["text"] for x in theirs["facts"]] == ["f1"]
    everything = kfa.moving(record, keep_base=False)
    assert [e["doc"] for e in everything["knowledge"]] == ["a.md", "b.md"] and len(everything["tables"]) == 1
    assert [x["text"] for x in everything["facts"]] == ["f1", "f3"]


@pytest.fixture(autouse=True)
def _quiet_index(monkeypatch):
    """No agent to ask to index its knowledge in these tests."""
    monkeypatch.setattr(ap, "schedule_index", lambda *a, **k: None)
