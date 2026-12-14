"""Starting an agent's knowledge over (flight_deck/agent_reset.py).

* a reset takes away what setups gave the agent — its documents, skills and
  the rules, facts and glossary read from them — and leaves what it was
  taught since and its exams;
* with ``lessons`` the taught lessons go too, and its exams' answers are no
  longer "taught"; with ``exams`` its exams, loops and curves go;
* an admin's base stays when the agent's own user resets it;
* it is refused while an exam is under way, and a running agent's index is
  told its documents are gone.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
from fastapi import HTTPException

from captain_claw.flight_deck import agent_exam as ex
from captain_claw.flight_deck import agent_exam_loop as el
from captain_claw.flight_deck import agent_exam_progress as pg
from captain_claw.flight_deck import agent_lessons
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_reset as rs

SLUG = "helpdesk"
_REQUEST = types.SimpleNamespace(state=types.SimpleNamespace())


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """An agent a setup gave a document, a skill, rules, facts and a glossary;
    then taught a rule by hand, and examined once (one answer taught)."""
    from captain_claw.flight_deck import server as srv

    monkeypatch.setattr(srv, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ap, "_auth_enabled", lambda: False)
    monkeypatch.setattr(ex, "_RUNNING", {})
    monkeypatch.setattr(el, "_RUNNING", {})
    agent_dir, workspace = tmp_path / SLUG, tmp_path / SLUG / "data" / "workspace"
    monkeypatch.setattr(rs.ak, "_place", lambda slug, user: ({"workspace": str(workspace)}, agent_dir, workspace))
    delivered: list[dict] = []

    async def deliver(slug, entry, owner_id, agent_dir, done):
        delivered.append(dict(done))
        return False, "", True

    monkeypatch.setattr(ap, "deliver", deliver)
    preset_id = ap.save_docs("", [{"name": "faq.md", "text": "# FAQ\n\nRefunds take 14 days.\n", "description": "",
                                   "usage": "reference"}], "")
    ap.seed(agent_dir, workspace, "", {
        "id": preset_id,
        "rules": [{"text": "Always answer in Croatian."}],
        "escalation": [{"text": "Ask before any refund over 200 EUR."}],
        "facts": [{"content": "The warehouse closes at 15:00 on Fridays.", "importance": 5}],
        "glossary": [{"term": "RMA", "meaning": "A return's number."}],
        "intents": [{"name": "Refund a parcel", "when": "A customer wants money back.", "steps": ["Check the date."]}],
        "knowledge": [{"doc": "faq.md", "title": "FAQ", "summary": "Questions customers ask."}],
    })
    record = ap.read_record(agent_dir)                   # a rule taught by hand, as the Lessons page keeps it
    record = {**record, "rules": [{"text": "Never promise a delivery date.", "always": False, "taught_by": "you",
                                   "source": {"doc": "instructions", "section": ""}}, *record["rules"]]}
    record, _ = agent_lessons.taught(record, "fact", "Refunds take 14 days.", taught_by="exam",
                                     asked="How long does a refund take?")
    ap.rewrite_lessons(agent_dir, workspace, record)
    job = ex.ExamJob(id="abc123def4567890", agent=SLUG, state="done", started=1.0, finished=2.0)
    job.questions = [{"id": "q1", "question": "How long does a refund take?", "expected": "Refunds take 14 days.",
                      "doc": "faq.md", "title": "FAQ", "kind": "ask", "verdict": "wrong", "taught": True}]
    ex.save(job)
    pg.record(job)
    return {"dir": agent_dir, "ws": workspace, "delivered": delivered}


def _lessons(agent_dir: Path) -> set[str]:
    return {x["text"] for x in json.loads(agent_lessons.path(agent_dir).read_text())["lessons"]}


async def test_a_reset_takes_what_setups_gave_and_leaves_what_was_taught(agent):
    before = (await rs.what_goes(SLUG, {}))["has"]
    assert before == {"documents": 1, "tables": 0, "skills": 1, "rules": 2, "facts": 1, "glossary": 1, "templates": 0,
                      "lessons": 2, "exams": 1}
    knowledge = agent["ws"] / "knowledge"
    assert (knowledge / "faq.md").is_file() and (knowledge / "glossary.md").is_file()

    out = await rs.reset(SLUG, rs.ResetBody(), _REQUEST, {})
    assert out["had"] == before and out["running"] is True
    assert out["has"] == {**dict.fromkeys(before, 0), "lessons": 2, "exams": 1}
    assert not (knowledge / "faq.md").exists() and not (knowledge / "INDEX.md").exists()
    assert not (knowledge / "glossary.md").exists()
    assert not list((agent["dir"] / "data" / "home-config-parent" / ".captain-claw" / "skills").glob("*/SKILL.md"))
    assert _lessons(agent["dir"]) == {"Never promise a delivery date.", "Refunds take 14 days."}
    assert "Never promise a delivery date." in (knowledge / "owner-rules.md").read_text()   # what it was taught, still written
    assert ex.history(SLUG)[0].questions[0]["taught"] is True
    assert agent["delivered"][0]["knowledge"]                       # a running agent's index is told
    assert (await rs.reset(SLUG, rs.ResetBody(), _REQUEST, {}))["has"] == out["has"]        # again: nothing more goes


async def test_with_lessons_what_it_was_taught_goes_and_its_exams_answers_can_be_taught_again(agent):
    out = await rs.reset(SLUG, rs.ResetBody(lessons=True), _REQUEST, {})
    assert out["has"] == {**dict.fromkeys(out["had"], 0), "exams": 1}
    assert _lessons(agent["dir"]) == set() and not (agent["ws"] / "knowledge" / "owner-rules.md").exists()
    assert "Never promise" not in out["block"]
    kept = ex.history(SLUG)
    assert len(kept) == 1 and "taught" not in kept[0].questions[0]
    assert [q["t"] for e in pg._read(SLUG) for q in e["q"]] == [False]


async def test_with_exams_its_exams_loops_and_curves_go(agent):
    loops = ex._folder(SLUG) / "loops"
    loops.mkdir(parents=True)
    (loops / "loop12345678.json").write_text("{}")
    out = await rs.reset(SLUG, rs.ResetBody(exams=True), _REQUEST, {})
    assert out["has"]["exams"] == 0 and out["has"]["lessons"] == 2
    assert ex.history(SLUG) == [] and not list(loops.glob("*.json")) and pg._read(SLUG) == []


async def test_an_admins_base_stays_when_its_own_user_resets_it(agent, monkeypatch):
    ap.seed(agent["dir"], agent["ws"], "", {"rules": [{"text": "Never share a customer's address."}]}, "add", "base")
    monkeypatch.setattr(ap, "_auth_enabled", lambda: True)
    monkeypatch.setattr(agent_lessons, "teaching", lambda request, user: ("", True))        # its own user
    out = await rs.reset(SLUG, rs.ResetBody(lessons=True, exams=True), _REQUEST, {"id": "user-bob"})
    assert _lessons(agent["dir"]) == {"Never share a customer's address."} and out["has"]["rules"] == 1
    monkeypatch.setattr(agent_lessons, "teaching", lambda request, user: ("base", False))   # an admin, for them
    out = await rs.reset(SLUG, rs.ResetBody(lessons=True), _REQUEST, {"id": "user-bob"})
    assert _lessons(agent["dir"]) == set() and out["has"]["rules"] == 0


async def test_no_reset_while_an_exam_is_under_way(agent):
    ex._RUNNING[SLUG] = ex.ExamJob(id="ffff0000ffff0000", agent=SLUG)
    assert (await rs.what_goes(SLUG, {}))["busy"]
    with pytest.raises(HTTPException) as err:
        await rs.reset(SLUG, rs.ResetBody(lessons=True, exams=True), _REQUEST, {})
    assert err.value.status_code == 409
    assert (agent["ws"] / "knowledge" / "faq.md").is_file() and len(ex.history(SLUG)) == 1   # nothing went
