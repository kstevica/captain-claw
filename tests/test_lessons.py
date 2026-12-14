"""The agent's lessons, brought in with the messages they bear on (lessons.py).

* the lessons a message is about are found by its words — two of them, its
  only word, or one rare one — and by meaning, when the agent has a local
  embedding model, fused by rank;
* none already in its instructions comes again; a turn gets a few, within a
  character budget; the file is read again when it changes, and nothing is
  found without one;
* the turn's note says what each is and where it came from.
"""

from __future__ import annotations

import json
import os
import time
import types

from captain_claw import lessons
from captain_claw.agent_context_mixin import AgentContextMixin


def _write(path, items) -> None:
    path.write_text(json.dumps({"version": 1, "lessons": [
        {"id": f"l{n}", "kind": k, "text": t, "source": s, "always": False} for n, (k, t, s) in enumerate(items)]}))


_ITEMS = [
    ("rule", "Refunds are paid within 14 days of the returned parcel arriving.", {"doc": "policy.pdf", "section": "Refunds"}),
    ("ask_first", "Ask the owner before any refund over 200 EUR.", {"doc": "", "section": ""}),
    ("fact", "The warehouse closes at 15:00 on Fridays.", {"doc": "delivery.md", "section": "12. Warehouse"}),
    ("rule", "Always answer in Croatian unless the customer writes in English.", {"doc": "", "section": ""}),
    ("fact", "Express shipping to Zone B costs 11.40 EUR.", {"doc": "rates.md", "section": "Zone B"}),
]


def test_a_message_brings_the_lessons_its_words_are_about(tmp_path):
    _write(tmp_path / "lessons.json", _ITEMS)
    book = lessons.LessonBook(tmp_path / "lessons.json")
    got = [x["text"] for x in book.relevant("A customer wants a refund for a returned parcel")]
    assert got[0].startswith("Refunds are paid within 14 days")
    assert not any("Warehouse" in t or "warehouse" in t for t in got)
    assert [x["kind"] for x in book.relevant("warehouse")] == ["fact"]          # its only word
    assert book.relevant("hello there") == [] and book.relevant("   ") == []


def test_meaning_finds_what_the_words_miss(tmp_path):
    _write(tmp_path / "lessons.json", _ITEMS)
    book = lessons.LessonBook(tmp_path / "lessons.json")
    topics = {"money": ("refund", "money back", "eur"), "time": ("friday", "weekend", "closes")}

    def embed(texts):
        return [[float(any(w in t.lower() for w in words)) for words in topics.values()] + [0.1] for t in texts]

    got = [x["text"] for x in book.relevant("Can I have my money back?", embed=embed)]
    assert any(t.startswith("Refunds are paid") for t in got)
    assert book.relevant("Can I have my money back?") == []                     # words alone: nothing


def test_none_already_in_its_instructions_comes_again_and_a_turn_gets_a_few(tmp_path):
    _write(tmp_path / "lessons.json", _ITEMS)
    book = lessons.LessonBook(tmp_path / "lessons.json")
    instructions = "## Your owner's rules\n- Refunds are paid within 14 days of the returned   parcel arriving.\n"
    got = [x["text"] for x in book.relevant("refund for a returned parcel over 200 EUR", instructions=instructions)]
    assert got and not any(t.startswith("Refunds are paid") for t in got)
    assert len(book.relevant("refund parcel EUR shipping zone warehouse", limit=2)) <= 2
    one = book.relevant("refund parcel EUR shipping zone", budget=10)
    assert len(one) == 1                                                        # the first always fits


def test_the_file_is_read_again_when_it_changes(tmp_path):
    path = tmp_path / "lessons.json"
    book = lessons.LessonBook(path)
    assert book.relevant("warehouse") == []                                     # no file: nothing
    _write(path, _ITEMS[:2])
    assert book.relevant("warehouse") == []
    _write(path, _ITEMS)
    later = time.time() + 2
    os.utime(path, (later, later))
    assert [x["kind"] for x in book.relevant("warehouse")] == ["fact"]
    path.write_text("{not json")
    os.utime(path, (later + 2, later + 2))
    assert book.relevant("warehouse") == []


def test_the_turns_note_says_what_each_is_and_where_it_came_from():
    note = lessons.note([{"kind": "rule", "text": "Refunds take 14 days.", "source": {"doc": "policy.pdf", "section": "Refunds"}},
                         {"kind": "ask_first", "text": "Ask before refunds.", "source": {"doc": "", "section": ""}},
                         {"kind": "fact", "text": "Zone B is 11.40 EUR.", "source": {"doc": "rates.md", "section": ""}}])
    assert note.startswith("Your owner's lessons that bear on this message")
    assert "- [rule] Refunds take 14 days. (from policy.pdf — Refunds)" in note
    assert "- [ask your owner first] Ask before refunds." in note
    assert "- [fact] Zone B is 11.40 EUR. (from rates.md)" in note
    assert lessons.note([]) == ""


async def test_a_turn_gets_its_lessons_in_its_context(tmp_path, monkeypatch):
    _write(tmp_path / "lessons.json", _ITEMS)
    monkeypatch.setattr(lessons, "_BOOK", lessons.LessonBook(tmp_path / "lessons.json"))
    agent = types.SimpleNamespace(
        session=types.SimpleNamespace(metadata={"fleet_instructions": "- Ask the owner before any refund over 200 EUR."}),
        memory=None, _suppress_memory_context=False)
    await AgentContextMixin._refresh_lessons_context_cache(agent, "refund over 200 EUR for a returned parcel")
    texts = [x["text"] for x in agent._lessons_context_cache]
    assert texts and not any(t.startswith("Ask the owner") for t in texts)     # already in its instructions
    note = AgentContextMixin._build_lessons_context_note(agent)
    assert "[rule] Refunds are paid within 14 days" in note
    agent._suppress_memory_context = True
    assert AgentContextMixin._build_lessons_context_note(agent) == ""
    await AgentContextMixin._refresh_lessons_context_cache(agent, "")
    assert agent._lessons_context_cache == []


def _base_facts(path, name, items) -> None:
    path.write_text(json.dumps({"version": 1, "lessons": [
        {"id": f"k{n}", "kind": "fact", "text": t, "source": src, "kb": name} for n, (t, src) in enumerate(items)]}))


def test_a_knowledge_bases_facts_join_its_own_lessons_but_not_a_visitors_turn(tmp_path):
    _write(tmp_path / "lessons.json", _ITEMS)
    _base_facts(tmp_path / "kb-a.json", "Falcon data room", [
        ("The service charge is 12 EUR per square metre a month.", {"doc": "lease.md", "section": "Service charge"}),
        ("Express shipping to Zone B costs 11.40 EUR.", {"doc": "rates.md", "section": ""})])     # one it has
    book = lessons.LessonBook(tmp_path / "lessons.json")
    assert book.relevant("what is the service charge per square metre?") == []
    book.set_bases([tmp_path / "kb-a.json"])
    got = book.relevant("what is the service charge per square metre?")
    assert [x["kb"] for x in got] == ["Falcon data room"]
    assert "(from Falcon data room/lease.md — Service charge)" in lessons.note(got)
    assert "facts from your knowledge bases" in lessons.note(got)
    assert book.relevant("what is the service charge per square metre?", bases=False) == []
    zone = book.relevant("Express shipping to Zone B")
    assert zone[0]["id"] == "l4" and not zone[0].get("kb")                       # its own counts, once
    book.set_bases([])
    assert book.relevant("what is the service charge per square metre?") == []


async def test_a_turn_brings_its_knowledge_bases_facts_unless_a_visitor_asks(tmp_path, monkeypatch):
    from captain_claw import speaker

    _write(tmp_path / "lessons.json", _ITEMS)
    _base_facts(tmp_path / "kb-a.json", "Falcon data room", [("The lease runs until 31 March 2031.", {})])
    monkeypatch.setattr(lessons, "_BOOK", lessons.LessonBook(tmp_path / "lessons.json"))

    class Knowledge:
        async def base_facts(self):
            return [tmp_path / "kb-a.json"]

    agent = types.SimpleNamespace(session=types.SimpleNamespace(metadata={}), memory=None,
                                  _suppress_memory_context=False, tools={"knowledge": Knowledge()})
    await AgentContextMixin._refresh_lessons_context_cache(agent, "until when does the lease run?")
    assert [x.get("kb") for x in agent._lessons_context_cache] == ["Falcon data room"]
    assert "(from the knowledge base Falcon data room)" in AgentContextMixin._build_lessons_context_note(agent)
    visitor = speaker.Principal(speaker_id="v1", display_name="Visitor", owner_name="Bob", lane="public",
                                agent_ref="lead", kind=speaker.PUBLIC_KIND)
    monkeypatch.setattr(speaker, "current", lambda: visitor)
    await AgentContextMixin._refresh_lessons_context_cache(agent, "until when does the lease run?")
    assert agent._lessons_context_cache == []


def test_thousands_of_lessons_are_embedded_in_batches_and_scored_at_once(tmp_path):
    # A setup keeps every fact it found: each is embedded once, a batch at a time, then every
    # message is scored against all of them in one go.
    items = [("fact", f"Parcel {n} to zone {n % 9} costs {n}.40 EUR.", {"doc": "rates.md", "section": ""})
             for n in range(1000)]
    items[700] = ("fact", "The warehouse closes at 15:00 on Fridays.", {"doc": "delivery.md", "section": ""})
    _write(tmp_path / "lessons.json", items)
    book = lessons.LessonBook(tmp_path / "lessons.json")
    calls: list[int] = []

    def embed(texts):
        calls.append(len(texts))
        return [[1.0, 0.0, 0.1] if ("closes" in t.lower() or "weekend" in t.lower()) else [0.0, 1.0, 0.1]
                for t in texts]

    got = [x["text"] for x in book.relevant("Are you open at the weekend?", embed=embed)]
    assert got[0] == "The warehouse closes at 15:00 on Fridays."
    assert calls == [1, 256, 256, 256, 232]                                     # the message, then the lessons
    book.relevant("When do you open on a weekend?", embed=embed)
    assert calls[5:] == [1]                                                     # kept: only the message now

    def other_model(texts):                                                     # another size: made again
        calls.append(len(texts))
        return [[1.0, 0.0] if "closes" in t.lower() or "weekend" in t.lower() else [0.0, 1.0] for t in texts]

    assert book.relevant("weekend?", embed=other_model)[0]["text"].startswith("The warehouse closes")
    assert calls[6:] == [1, 256, 256, 256, 232]


def test_a_lesson_taught_as_an_answer_is_found_by_its_question(tmp_path):
    """Among a setup's facts an answer alone shares too few words with what
    was asked: the question it answers is matched too."""
    answer = "Ring the depot before noon and ask for the night log."
    filler = [{"id": f"f{n}", "kind": "fact", "text": f"Late parcels are refunded under note {n} of the carrier terms.",
               "source": {}, "always": False, "taught_by": "setup"} for n in range(40)]
    taught = {"id": "t1", "kind": "fact", "text": answer, "source": {}, "always": False, "taught_by": "exam"}
    asked = "A parcel is three days late and the carrier terms say nothing: what do we do first?"
    path = tmp_path / "lessons.json"
    path.write_text(json.dumps({"version": 1, "lessons": [*filler, taught]}))
    book = lessons.LessonBook(path)
    assert answer not in [x["text"] for x in book.relevant(asked)]                 # buried under the setup's facts
    path.write_text(json.dumps({"version": 1, "lessons": [*filler, {**taught, "asked": asked}]}))
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert answer in [x["text"] for x in book.relevant(asked)]                     # asked again: what it was taught

    seen: list[str] = []

    def embed(texts):
        seen.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    book.relevant("anything about parcels at all", embed=embed)
    assert f"{asked}\n{answer}" in seen                                            # its vector is of both
    assert lessons.note([{**taught, "asked": asked}]).endswith(f"- [fact] {answer}")   # the note gives the lesson alone
