"""The onboarding exam's pieces that need no deck (flight_deck/agent_exam.py).

* sections worth a question are sampled, never the whole of the documents:
  every document gets a share (a long one more, not all), each from the parts
  a setup read and the parts it didn't, spread over the document; the most
  instructive become situations; the same exam id samples the same;
* the writer's and the grader's replies are cleaned — a section or item out
  of range, given twice or left empty is dropped;
* a wrong answer's cause comes from what the agent did: it didn't look, it
  looked and never reached the section, it reached it and still got it
  wrong, or it made things up;
* the score counts right as 1 and partly as ½, overall, by document, by kind
  and by whether the setup read that part;
* a long section (a book's chapter) is asked about in windows, the writer
  and the grader seeing the same one; a detail the grader finds outside its
  passage is made up only when it is nowhere in the agent's documents, its
  lessons or what it looked up.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from captain_claw.flight_deck import agent_exam as ex


def _handbook(chapters: int = 6) -> str:
    out = ["# Handbook\n\nAn introduction, long enough to be more than a heading line for the reader.\n"]
    for c in range(1, chapters + 1):
        out.append(f"## Chapter {c} story\n\n" + f"Long ago chapter {c} began in a small office by the sea. " * 12 + "\n")
        out.append(f"## Chapter {c} procedure\n\n" + "".join(
            f"{n}. Always check item {c}.{n} before you refund more than {n * 10} EUR.\n" for n in range(1, 9)) + "\n")
    return "\n".join(out)


def _src(file: str = "handbook.md", text: str | None = None, read: set[str] | None = None, **kw) -> ex.Source:
    return ex.Source(file=file, title=file.rsplit(".", 1)[0].title(), text=text or _handbook(),
                     read=read or set(), known=read is not None, **kw)


# ── Sampling ──────────────────────────────────────────────────────────


def test_shares_give_every_document_some_and_a_long_one_more():
    got = ex.shares([100, 4, 0], 10)
    assert sum(got) == 10 and got[2] == 0 and got[1] >= 1 and got[0] > got[1]
    assert ex.shares([2, 1], 10) == [2, 1]                     # never more than there is
    assert ex.shares([5, 5, 5], 2).count(0) == 1               # too few to go round


def test_a_base_of_many_documents_is_asked_about_all_over_not_its_longest_dozen():
    # Seen on a Pi: 10 exams over a knowledge base of a few hundred documents asked about the same dozen (the
    # longest), as each document's one question went to the longest first.
    assert ex.shares([5, 9, 7], 2) == [0, 1, 1]                 # no draw: the longest, as before
    rng = random.Random(3)
    drawn = ex.shares([4] * 30, 12, [1.0] * 30, rng)
    assert sum(drawn) == 12 and set(drawn) == {0, 1}
    assert ex.shares([2, 1], 10, None, rng) == [2, 1]           # enough questions to go round: no draw
    docs = [_src(f"doc{i:02}.md", _handbook(1 + i % 3).replace("Handbook", f"Doc {i}")) for i in range(40)]
    asked: set[str] = set()
    seen: set[str] = set()
    for seed in range(8):
        picks = ex.sample(docs, 10, "", seed, asked)
        assert len({p["doc"] for p in picks}) == len(picks)     # one each: more documents than questions
        asked |= {ex.progress.section_id(p) for p in picks}
        seen |= {p["doc"] for p in picks}
    assert len(seen) >= 30                                      # was the same 12 every time


def test_a_list_of_links_isnt_asked_about():
    index = "".join(f"  * [ ![Hero image for Article {n}](https://example.com/{n}.jpg) Article {n} A blurb about "
                    f"article {n} and what it says. --March 2025 | 1,900 words. ](</article-{n}/>)\n" for n in range(8))
    figures = "".join(f"![Chart {n}](https://example.com/c{n}.png)\n\n[source](<https://example.com/s{n}>)\n\n"
                      f"**Figure {n}**: Growth slows as the market fills, and the curve flattens near saturation. "
                      "Most products follow this shape once the easy customers are won.\n\n" for n in range(3))
    assert ex.listing(index) and not ex.listing(figures)
    assert not ex.listing("Read [the guide](https://example.com/g) before you refund more than 50 EUR, and ask "
                          "the duty manager when a customer disputes it. " * 5)   # prose with links in it
    menu = ("# Welcome\n\n  * [Podcast](<https://example.com/p>)\n  * [All Articles](</>)\n  * [Author](</about/>)\n"
            "\nMoon Sun\n\n[Subscribe](</subscribe/>)\n")
    assert ex.listing(menu)                                     # a page's menu: little but its links
    text = f"# Site\n\n## Welcome\n\n{index}\n## Growth\n\n{figures}"
    assert [c["title"] for c in ex.candidates(_src(text=text))] == ["Growth"]


def test_candidates_leave_out_short_and_boilerplate_sections():
    text = ("# Guide\n\nShort.\n\n## Changelog\n\n" + "Always update the version before release. " * 20
            + "\n\n## Returns\n\n" + "You must refund within 14 days of delivery. " * 20 + "\n")
    cands = ex.candidates(_src(text=text, read={"Guide › Returns"}))
    assert [c["title"] for c in cands] == ["Returns"]
    assert cands[0]["read"] is True and cands[0]["path"] == ["Guide"] and cands[0]["score"] > 0
    assert ex.candidates(_src(text=text))[0]["read"] is None   # read tracking not known: None


def test_sample_spreads_over_documents_and_read_and_unread_parts():
    read = {f"Handbook › Chapter {c} {k}" for c in (1, 2, 3) for k in ("story", "procedure")}
    picks = ex.sample([_src(read=read), _src("notes.md", text=_handbook(3).replace("Handbook", "Notes"))],
                      n=10, seed=7)
    assert len(picks) == 12                                    # 20% spare: the writer leaves some out
    assert {p["doc"] for p in picks} == {"handbook.md", "notes.md"}
    hand = [p for p in picks if p["doc"] == "handbook.md"]
    assert any(p["read"] is True for p in hand) and any(p["read"] is False for p in hand)
    keys = [p["key"] for p in picks]
    assert len(keys) == len(set(keys))
    # Situations only where a rule decides: the procedures, never the stories.
    assert any(p["kind"] == "situation" for p in picks)
    assert all("procedure" in p["title"] for p in picks if p["kind"] == "situation")
    assert ex.sample([_src(read=read)], n=10, seed=7) == ex.sample([_src(read=read)], n=10, seed=7)


def test_a_focus_leans_the_sample(monkeypatch):
    def near_three(texts, focus):
        return [1.0 if "chapter 3" in t.lower() else 0.0 for t in texts]

    monkeypatch.setattr(ex.psel, "focus_scores", near_three)
    hits = [sum("Chapter 3" in p["title"] for p in ex.sample([_src()], n=3, focus="chapter three", seed=s))
            for s in range(20)]
    plain = [sum("Chapter 3" in p["title"] for p in ex.sample([_src()], n=3, seed=s)) for s in range(20)]
    assert sum(hits) > sum(plain)


# ── The writer's and the grader's replies ─────────────────────────────


def _batch() -> list[dict]:
    return [c | {"kind": "situation" if "procedure" in c["title"] else "ask"}
            for c in ex.candidates(_src(read=set()))[:2]]


async def test_an_exam_on_picked_documents_asks_only_from_them(monkeypatch):
    written = iter(range(1000))

    class _Reply:
        def __init__(self, text: str) -> None:
            self.text = text

    async def call(reader, system, prompt, owner_id, job, max_tokens):
        return _Reply(json.dumps({"questions": [
            {"section": i, "question": f"Question {n}?", "answer": f"Answer {n}."}
            for i, n in zip(range(1, ex._WRITE_BATCH + 1), written)]}))

    monkeypatch.setattr(ex.ap, "_call", call)
    monkeypatch.setattr(ex, "save", lambda job: None)
    srcs = [_src("handbook.md"), _src("pricing.md"), _src("returns.md")]
    job = ex.ExamJob(id="abc123def4567890", agent="helpdesk", size="standard", docs=["pricing.md", "returns.md"])
    await ex._write(job, {}, srcs)
    assert job.questions and {q["doc"] for q in job.questions} == {"pricing.md", "returns.md"}
    with pytest.raises(ex._ExamError):
        await ex._write(ex.ExamJob(id="abc123def4567890", agent="helpdesk", docs=["gone.md"]), {}, srcs)
    assert ex.SIZES["marathon"] == 2 * ex.SIZES["deep"]


async def test_the_pick_is_kept_with_the_exam_and_asked_again(monkeypatch):
    from fastapi import HTTPException

    class _Doc:
        def __init__(self, file: str) -> None:
            self.file = file

    async def docs(workspace):
        return None, None, [_Doc("a.md"), _Doc("b.md"), _Doc("c.md")]

    async def no(*a):
        return False

    async def reader(*a):
        return {"model": "m"}

    async def run(job, reader, workspace):
        return None

    monkeypatch.setattr(ex, "_place", lambda slug, user: ("u1", {"name": "Helpdesk"}, Path("/nowhere")))
    monkeypatch.setattr(ex.ap, "_training_spent", no)
    monkeypatch.setattr(ex, "_reader", reader)
    monkeypatch.setattr(ex.ak, "_docs", docs)
    saved: list[ex.ExamJob] = []
    monkeypatch.setattr(ex, "run_exam", run)
    monkeypatch.setattr(ex, "save", saved.append)
    monkeypatch.setattr(ex, "_RUNNING", {})

    async def start(**body) -> dict:
        got = await ex.start("helpdesk", ex.StartBody(**body), user={})
        ex._RUNNING.clear()
        return got

    got = await start(size="marathon", docs=["b.md", "gone.md", "b.md"])
    assert got["docs"] == ["b.md"] and got["size"] == "marathon"      # known, once each
    assert (await start(docs=["c.md", "a.md", "b.md"]))["docs"] == []   # every one of them: all
    with pytest.raises(HTTPException):
        await start(docs=["gone.md"])
    earlier = ex.ExamJob(id="e1", agent="helpdesk", size="deep", docs=["a.md"],
                         questions=[{"id": "q1", "question": "Q?", "language": "English", "verdict": "right"}])
    monkeypatch.setattr(ex, "_exam", lambda slug, exam_id: earlier)
    again = await start(again="e1", docs=["c.md"])
    assert again["docs"] == ["a.md"] and again["size"] == "deep"      # as it was the first time
    # Each question with the language it was written in, for the grader's why; not how it went.
    assert saved[-1].questions == [{"id": "q1", "question": "Q?", "language": "English", "before": "right"}]


async def test_an_exam_keeps_the_pause_its_person_chose(monkeypatch):
    from pydantic import ValidationError

    async def no(*a):
        return False

    async def reader(*a):
        return {"model": "m"}

    async def run(job, reader, workspace):
        return None

    monkeypatch.setattr(ex, "_place", lambda slug, user: ("u1", {"name": "Helpdesk"}, Path("/nowhere")))
    monkeypatch.setattr(ex.ap, "_training_spent", no)
    monkeypatch.setattr(ex, "_reader", reader)
    monkeypatch.setattr(ex, "run_exam", run)
    saved: list[ex.ExamJob] = []
    monkeypatch.setattr(ex, "save", saved.append)
    monkeypatch.setattr(ex, "_RUNNING", {})
    monkeypatch.delenv("FD_SETUP_PAUSE_S", raising=False)
    monkeypatch.delenv("FD_SETUP_TOKENS_PER_MIN", raising=False)

    async def start(**body) -> dict:
        got = await ex.start("helpdesk", ex.StartBody(**body), user={})
        ex._RUNNING.clear()
        return got

    cloud = {"provider": "anthropic", "model": "m"}
    assert (await start(pause=10))["pause"] == 10
    assert ex.ap.pause_of(cloud, saved[-1]) == 10          # what its writing and grading calls wait
    assert saved[-1].data()["pause"] == 10                  # kept: a continued exam goes on with it
    assert (await start(pause=0))["pause"] == 0 and ex.ap.pause_of(cloud, saved[-1]) == 0
    assert (await start())["pause"] is None and ex.ap.pause_of(cloud, saved[-1]) == 5   # not chosen: the model's
    with pytest.raises(ValidationError):
        ex.StartBody(pause=7)                               # not one of the choices
    # Asked again without a choice: the pause it had the first time.
    earlier = ex.ExamJob(id="e1", agent="helpdesk", pause=3,
                         questions=[{"id": "q1", "question": "Q?", "language": "English", "verdict": "right"}])
    monkeypatch.setattr(ex, "_exam", lambda slug, exam_id: earlier)
    assert (await start(again="e1"))["pause"] == 3
    assert (await start(again="e1", pause=0))["pause"] == 0


def test_the_writers_questions_are_cleaned():
    batch = _batch()
    reply = json.dumps({"questions": [
        {"section": 1, "kind": "ask", "question": "When did chapter one begin?", "answer": "Long ago.",
         "points": ["long ago", "", 7]},
        {"section": 1, "question": "Again for one?", "answer": "No."},                # given twice
        {"section": 5, "question": "Out of range?", "answer": "No."},
        {"section": 2, "kind": "riddle", "question": "A customer wants 30 EUR back; what first?",
         "answer": "Check items 1.1 to 1.3."},
        {"section": 3, "question": "", "answer": "x"},
    ]})
    got = ex.parse_questions(f"Here you go:\n```json\n{reply}\n```", batch)
    assert [q["question"] for q in got] == ["When did chapter one begin?", "A customer wants 30 EUR back; what first?"]
    assert got[0]["points"] == ["long ago", "7"] and got[0]["doc"] == "handbook.md" and got[0]["read"] is False
    assert got[1]["kind"] == "situation" and got[1]["points"] == ["Check items 1.1 to 1.3."]
    assert ex.parse_questions("no json", batch) == []
    # An answer that only points at its section can't be graded against: no question.
    vague = json.dumps({"questions": [
        {"section": 1, "question": "What are the three areas to focus on?", "points": ["three areas named in the section"],
         "answer": "The section lists three focus areas; the exam expects them as given in the section."},
        {"section": 2, "question": "What must be checked first?", "answer": "Item 1.1.", "points": ["item 1.1"]}]})
    assert [q["question"] for q in ex.parse_questions(vague, batch)] == ["What must be checked first?"]


def test_the_graders_verdicts_are_cleaned():
    # A grader that gives verdicts, not points marked: taken at its word. No answer misses every point.
    batch = [{}, {"points": ["14 days"]}, {}]
    reply = json.dumps({"grades": [
        {"item": 1, "verdict": "Right", "why": "All there."},
        {"item": 2, "verdict": "No answer", "made_up": True, "missing": ["14 days"]},
        {"item": 3, "verdict": "maybe"},
        {"item": 9, "verdict": "wrong"},
    ]})
    got = ex.parse_grades(reply, batch)
    assert set(got) == {1, 2}
    assert got[1] == {"verdict": "right", "made_up": False, "unsupported": [], "missing": [], "contradicts": [],
                      "why": "All there."}
    assert got[2]["verdict"] == "no_answer" and got[2]["made_up"] is True and got[2]["missing"] == ["14 days"]
    # Details it lists outside the passage are checked (settle) before anything counts as made up.
    listed = ex.parse_grades(json.dumps({"grades": [
        {"item": 1, "verdict": "partly", "unsupported": ["0.28 points of TRS", "", 7], "made_up": True}]}), batch)
    assert listed[1]["unsupported"] == ["0.28 points of TRS", "7"] and listed[1]["made_up"] is False


def test_the_grader_marks_each_point_and_the_verdict_is_worked_out():
    batch = [{"points": ["14 days", "receipt"]}] * 5 + [{"points": ["a", "b", "c"]}]
    reply = json.dumps({"grades": [
        {"item": 1, "answered": True, "covered": [True, True], "contradicts": [], "why": "All there."},
        {"item": 2, "answered": True, "covered": [True, False], "why": "No receipt."},
        {"item": 3, "answered": True, "covered": [False, "false"]},
        {"item": 4, "answered": True, "covered": [True, True], "contradicts": ["says 30 days", ""]},
        {"item": 5, "answered": False, "covered": [True, True]},
        {"item": 6, "covered": [True]},                          # one of three marked: the rest weren't found
    ]})
    got = ex.parse_grades(reply, batch)
    assert [got[i]["verdict"] for i in range(1, 7)] == ["right", "partly", "wrong", "partly", "no_answer", "partly"]
    assert got[2]["missing"] == ["receipt"] and got[4]["missing"] == [] and got[4]["contradicts"] == ["says 30 days"]
    assert got[5]["missing"] == ["14 days", "receipt"] and got[6]["missing"] == ["b", "c"]
    # What it writes about a point, or about detail from elsewhere, has no say in the verdict.
    chatty = ex.parse_grades(json.dumps({"grades": [{"item": 1, "covered": [True, True], "verdict": "partly",
                                                     "missing": ["Points were covered; nothing required is missing."],
                                                     "why": "Right, but adds a Heineken example."}]}), batch)[1]
    assert chatty["verdict"] == "right" and chatty["missing"] == []
    assert ex.settle(got[4], [])["verdict"] == "partly"         # a contradiction is a reason


def test_the_writer_names_each_questions_language_and_the_grader_is_told_it():
    # Seen on claude-sonnet-5-5: English questions on English documents, two of ten whys in Spanish
    # and German. "The question's language" alone isn't enough: each grading call names it.
    batch = [c | {"kind": "ask"} for c in ex.candidates(_src(read=set()))[:4]]
    reply = json.dumps({"questions": [
        {"section": 1, "language": "English", "question": "When did chapter one begin?", "answer": "Long ago."},
        {"section": 2, "language": "Croatian", "question": "Kada je počelo drugo poglavlje?", "answer": "Davno."},
        {"section": 3, "language": "{\"x\": 1}", "question": "When did chapter three begin?", "answer": "Long ago."},
        {"section": 4, "language": "x" * 60, "question": "When did chapter four begin?", "answer": "Long ago."}]})
    got = ex.parse_questions(reply, batch)
    assert [q.get("language") for q in got] == ["English", "Croatian", None, None]   # a name, or nothing
    assert ex.parse_questions(json.dumps({"questions": [
        {"section": 1, "language": "Brazilian Portuguese", "question": "Quando começou?", "answer": "Há muito."}]}),
        batch)[0]["language"] == "Brazilian Portuguese"

    def items(*languages: str | None) -> list[dict]:
        return [{"id": f"q{i}", "question": f"Question {i}?", "expected": "x", "points": ["x"], "doc": "handbook.md",
                 "doc_title": "Handbook", "title": "Chapter 1 story", "answer": "y",
                 **({"language": lang} if lang else {})} for i, lang in enumerate(languages, 1)]

    prompt = ex.grading_prompt(items("English", "English", "english"), {})
    assert prompt.endswith("\n\nWrite every `why` in English.")       # the last thing it reads before it writes
    assert ex.grading_prompt(items("English", "Croatian", None), {}).endswith(
        "Write each `why` in its question's language: item 1 in English; item 2 in Croatian; "
        "item 3 in the language its question is written in.")
    # Questions from before the writer named it (an earlier exam asked again): their own language.
    assert ex.grading_prompt(items(None, None), {}).endswith(
        "Write each `why` in the language its question is written in.")
    system = ex._GRADE_PROMPT.read_text(encoding="utf-8")
    assert "the end of the items names" in system and "Never in\n  another language" in system
    assert '"language": "English"' in ex._QUESTIONS_PROMPT.read_text(encoding="utf-8")


# ── Why it went wrong ─────────────────────────────────────────────────


def _q(**kw) -> dict:
    return {"doc": "handbook.md", "doc_title": "Handbook", "title": "Chapter 2 procedure", "path": ["Handbook"],
            "key": "Handbook › Chapter 2 procedure", "points": ["x"], **kw}


def test_what_the_agent_looked_up_says_whether_it_reached_the_section():
    body = "1. Always check item 2.1 before you refund more than 10 EUR.\n2. Always check item 2.2 first."
    search = {"tool": "knowledge", "args": {"action": "search", "query": "refund"},
              "result": "[1] Handbook › Handbook › Chapter 2 procedure\n    knowledge/handbook.md, lines 40–48\n…"}
    opened = {"tool": "knowledge", "args": {"action": "section", "doc": "handbook", "section": "chapter 2 procedure"},
              "result": "(the section)"}
    quoted = {"tool": "grep", "args": {"pattern": "refund", "path": "knowledge/"},
              "result": "knowledge/handbook.md:41: 1. Always check item 2.1 before you refund more than 10 EUR."}
    elsewhere = {"tool": "knowledge", "args": {"action": "search", "query": "story"},
                 "result": "[1] Handbook › Handbook › Chapter 5 story\nLong ago chapter 5 began…"}
    web = {"tool": "web_search", "args": {"query": "refund policy"}, "result": "Some site."}
    assert ex.looked([search]) and ex.looked([quoted]) and not ex.looked([web]) and not ex.looked([])
    for found in (search, opened, quoted):
        assert ex.reached(_q(), [found], body), found["tool"]
    assert not ex.reached(_q(), [elsewhere, web], body)


def test_a_wrong_answer_gets_its_cause():
    assert ex.cause(_q(verdict="right", looked=False)) == ""
    assert ex.cause(_q(verdict="wrong", looked=False, found=False)) == "didnt_look"
    assert ex.cause(_q(verdict="no_answer", looked=True, found=False)) == "wrong_place"
    assert ex.cause(_q(verdict="partly", looked=True, found=True)) == "got_wrong"
    assert ex.cause(_q(verdict="wrong", looked=True, found=True, made_up=True)) == "made_up"


def test_the_score_counts_partly_as_half():
    qs = [_q(verdict="right", kind="ask", read=True), _q(verdict="partly", kind="situation", read=False,
                                                         cause="got_wrong"),
          _q(verdict="wrong", kind="ask", read=False, cause="didnt_look", made_up=True),
          _q(verdict="right", kind="situation", read=None, doc="notes.md", doc_title="Notes"), _q()]
    s = ex.summary(qs)
    assert (s["questions"], s["points"], s["pct"], s["right"]) == (4, 2.5, 62, 2)
    assert s["kinds"]["ask"]["pct"] == 50 and s["kinds"]["situation"]["pct"] == 75
    assert s["read"]["read"]["pct"] == 100 and s["read"]["unread"]["questions"] == 2
    assert s["causes"] == {"didnt_look": 1, "wrong_place": 0, "got_wrong": 1, "made_up": 0} and s["made_up"] == 1
    assert [(d["title"], d["questions"]) for d in s["docs"]] == [("Handbook", 3), ("Notes", 1)]
    assert ex.summary([])["pct"] is None


# ── A book's long chapters, and details from elsewhere in it ──────────


def _book() -> str:
    """A PDF made into Markdown: chapters as a number's heading and a title's,
    each one long section."""
    out = []
    for c in (1, 2):
        paras = [f"Chapter {c} paragraph {p}: managers must weigh growth against returns on capital, "
                 f"and case {c}.{p} shows why the spread over the cost of capital matters most." for p in range(120)]
        out.append(f"# **{c}**\n\n##### Value Topic {c}\n\n" + "\n\n".join(paras) + "\n")
    return "\n".join(out)


def test_a_long_chapter_is_asked_about_in_windows_named_as_the_outline_names_it():
    src = _src("book.md", text=_book())
    cands = [c for c in ex.candidates(src) if c["title"] == "1 Value Topic 1"]
    assert len(cands) > 1 and all(c["path"] == [] for c in cands)         # "**1**" › "Value Topic 1", tidied
    assert all(c["end"] - c["start"] <= ex._SECTION_CHARS for c in cands)
    assert cands[0]["at"][0] == 0 and cands[1]["at"][0] == cands[0]["at"][1]
    # The writer and the grader see the window the question came from, not the chapter's start.
    q = {**{k: cands[2][k] for k in ("doc", "key", "at")}}
    window = ex.section_text([src], q)
    assert window == src.text[cands[2]["start"]:cands[2]["end"]].strip() and "paragraph 0:" not in window
    whole = ex.section_text([src], {"doc": "book.md", "key": cands[0]["key"]})    # an earlier exam's: all of it
    assert whole.startswith("##### Value Topic 1") and "case 1.119 " in whole
    got = ex.parse_questions(json.dumps({"questions": [{"section": 1, "question": "Which matters most here?",
                                                        "answer": "The spread.", "points": ["spread"]}]}),
                            [{**cands[2], "kind": "ask"}])
    assert got[0]["at"] == cands[2]["at"]
    short = ex.candidates(_src())
    assert short and all("at" not in c for c in short)


def test_a_detail_from_elsewhere_in_its_documents_or_lessons_isnt_made_up():
    book = ("Chapter 22. General Dynamics began divesting in 1991; its shareholders earned an annualized 58 percent "
            "between 1991 and 1995, more than double its peers.\n" + "Filler text about other matters. " * 40
            + "\nAlmost 60 percent of the companies had executed two or fewer divestitures.").casefold()
    lessons = ["For each additional percentage point of growth, TRS is higher by 0.28 percentage points; "
               "for ROIC, by 0.08.".casefold()]
    corpus = {"documents": [book], "lessons": lessons, "looked_up": []}
    got = ex.check_details(["General Dynamics: ~58% annualized returns 1991–1995", "0.28 pp vs 0.08 pp",
                            "~60% made two or fewer divestitures", "FLORCK Capital Partners co-founder",
                            "General Dynamics returned 71% in 1991", "senior emeritus director at McKinsey"], corpus)
    assert [d["found"] for d in got] == ["documents", "lessons", "documents", "", "", ""]
    # A name its documents never use is made up, however close the rest is.
    crew = "the apollo 8 crew: frank borman, james lovell and william a. anders."
    assert not ex.found_in("Apollo 8 astronaut Bill Anderson", [crew])
    assert ex.found_in("Apollo 8's Anders and Lovell", [crew])
    # A figure must be the figure: 1991 isn't 991, and 58 isn't in 580.
    assert not ex.found_in("991 percent", [book]) and not ex.found_in("580 percent", ["it was 58 percent"])


def test_a_detail_is_found_however_the_book_writes_it():
    # Details from an exam on a converted book, all of them in it, written its own way.
    book = ex._checked(
        "Between 2005 and 2007, DuPont used an 8.74 percent expected return on plan assets.\n"
        "Reducing from six years to four the time it takes for a new drug to reach 80 percent of peak sales.\n"
        "Capital Expenditures = $300 _._ 0 million − $250 _._ 0 million + $23 _._ 8 million\n"
        "Both Coca-Cola’s and PepsiCo’s soft-drink businesses earn high returns.\n"
        "EXHIBIT 10.7 Home Depot: Invested Capital, 2006\n" + "Row of figures 12 34 56.\n" * 120
        + "Invested capital (excluding goodwill) 39,275 37,209\nInvested capital 46,543 38,567\n")
    for detail in ["DuPont: 8.74% for 2005–07", "time for a drug to reach 80% of peak sales (6 → 4 years)",
                   "Capex = $300.0m − $250.0m + $23.8m", "Coca-Cola and Pepsi earn high returns",
                   "Home Depot 2006: $39,275m excluding goodwill vs. $46,543m including it",
                   "cost of goods sold (COGS) for the 8.74 percent"]:
        assert ex.found_in(detail, [book]), detail
    # A reply in another language writes its decimals with a comma, or as a fraction (6½% is 6.5 percent).
    lessons = [ex._checked("One point of growth adds 0.28 percentage point to TRS; the long-run real return is 6.5 percent.")]
    assert ex.found_in("+1pp rasta ≈ +0,28pp TRS-a", lessons) and ex.found_in("long-run real average of 6½%", lessons)
    assert ex._detail_parts("od 0,28 do 6½% i ¼, a NPV je $3,143")[0] == ["0.28", "6.5", "0.25", "3,143"]
    assert ex.found_in("NPV jumps to $3,143", [ex._checked("contingent npv jumps to $3,143")])
    assert ex.found_in("a 6½% long-run real return", [ex._checked("that 6 [1] /2 percent long-term real return")])
    # A detail that joins two facts is found when each is, one in the book and one in a lesson.
    corpus = {"documents": [ex._checked("From 1982 to 1996 the S&P 500 returned 16 percent, 12 percent real.")],
              "lessons": lessons, "looked_up": []}
    joined = "S&P 500: 16% nominal / 12% real a year — over twice the 6½% long-run real return"
    assert ex.check_details([joined], corpus) == [{"text": joined, "found": "documents"}]
    assert ex.check_details([joined.replace("6½%", "9%")], corpus)[0]["found"] == ""
    # A figure it never gives is made up; wording with nothing to check it by isn't listed at all.
    assert not ex.found_in("t = 4.19 for the change in P/E", [book])
    corpus = {"documents": [book], "lessons": [], "looked_up": []}
    assert ex.check_details(["the stock approach is more stable", "t = 4.19"], corpus) == [
        {"text": "t = 4.19", "found": ""}]


def test_references_acronyms_and_arithmetic_are_read_for_what_they_are():
    # Details from a Pi exam: exhibits cited together pages apart, a plural acronym, facts joined by "…".
    book = ex._checked(
        "## 27 Leases\n\nEXHIBIT 27.4 Leasing Example: Current Capital Structure\n" + "A row of the table 12 34 56.\n" * 300
        + "EXHIBIT 27.6 Leasing Example: Free Cash Flow\n"
        + "A second adviser used a very high country risk premium of 11 percent on top of the WACC, with real "
          "sales growth of almost 10 percent and a ROIC increasing to 46 percent in the long term.\n")
    assert ex.found_in("Ch. 27, Exhibits 27.4–27.6", [book]) and not ex.found_in("Exhibit 27.9", [book])
    assert ex._detail_parts("see Exhibits 27.4–27.6 and pp. 12–15")[2] == ["27.4", "27.6", "12", "15"]
    assert ex.found_in("a second adviser used ~11% CRPs", [book])
    corpus = {"documents": [book], "lessons": [], "looked_up": []}
    joined = "advisers using ~11% CRPs... 10% real sales growth, ROIC rising to 46% in chemicals"
    assert ex.check_details([joined], corpus) == [{"text": joined, "found": "documents"}]
    # Its own arithmetic is worked out, not found: left out. A figure it states stays checked.
    for sum_ in ["PV(Testing) = 0.40 × 4,314 + 0.60 × 0 = $1,725.6M", "PV of investments (100 + 216) $316M",
                 "σ = 15%, T = 1 yr → u = e^0.15 = 1.1618", "WACC 10.5%, growth 6.5% → 1/(0.04) = 25x",
                 "Capex = 300 - 250 + 23.8"]:
        assert not ex.checkable(sum_), sum_
    for fact in ["t = 4.19", "R² = 0.45", "Ba2/BB spread of 577 bp", "General Dynamics, 1991–1995"]:
        assert ex.checkable(fact), fact
    assert ex.check_details(["0.06 × 4,314 = $258.8M", "Standard NPV −$57.2M"], corpus) == [
        {"text": "Standard NPV −$57.2M", "found": ""}]


def test_a_figure_is_found_however_its_thousands_are_grouped():
    # Seen on a Tender Writer: "EUR 1,850" in a right answer, the day-rate sheet extracted as a table
    # with no separators, and the answer marked "Partly right · Made things up".
    sheet = ["| partner | 1850 | sign-off and steering only |"]
    assert ex.found_in("partner rate EUR 1,850 a day", sheet)
    ways = ["1,850", "1850", "1.850", "1 850", "1\u00a0850", "1\u2009850", "1\u202f850", "1'850"]
    for said in ways:
        for written in ways:
            assert ex.found_in(f"partner EUR {said} a day", [ex._checked(f"partner: {written} a day")]), (said, written)
    corpus = {"documents": [ex._checked(sheet[0])], "lessons": [], "looked_up": []}
    details = ex.check_details(["partner rate EUR 1,850 a day"], corpus)
    assert details == [{"text": "partner rate EUR 1,850 a day", "found": "documents"}]
    right = {"verdict": "right", "made_up": False, "missing": [], "contradicts": [], "why": "All there."}
    assert ex.settle(right, details)["verdict"] == "right"
    # Bigger figures, decimals after them, and a decimal comma after grouping points (1.850,5) or spaces.
    assert ex.found_in("a fee of EUR 1,250,000", ["fee: 1.250.000"]) and ex.found_in("fee 1250000", ["fee 1 250 000"])
    assert ex.found_in("fee 12,500", ["fee 12500"]) and ex.found_in("fee 1850.5", [ex._checked("fee 1.850,5")])
    assert ex.found_in("fee 1,850.50", [ex._checked("fee 1 850,50")]) and ex.found_in("fee 1,850", ["fee 1,850.00"])
    # Decimals stay decimals: 1.5 isn't 15, 0.40 isn't 40, and 300.0 is still 300.
    assert not ex.found_in("rate 1.5", ["rate 15"]) and not ex.found_in("rate 15", ["rate 1.5"])
    assert ex.found_in("rate 0.40", ["rate 0.40"]) and not ex.found_in("rate 0.40", ["rate 40"])
    assert ex.found_in("rate 300.0", ["rate 300"]) and ex.found_in("rate 300", ["rate 300.0"])
    # A figure is the whole figure, grouped one way all through.
    for other in ["fee 1,850,000", "fee 18,500", "fee 1,850.5", "fee 11,850", "fee 1,8,50"]:
        assert not ex.found_in("fee 1850", [other]), other
    assert not ex.found_in("fee 1,850,000", ["fee 1,850.000"])
    assert ex._plain("1,850") == ex._plain("1.850") == ex._plain("1 850") == "1850"
    assert [ex._plain(f) for f in ("0.40", "1.5", "300.0", "27.4", "0,850")] == ["0.40", "1.5", "300.0", "27.4", "0,850"]
    # Figures a space keeps apart can be several: each found on its own, as before.
    assert ex.found_in("rooms 101 102", ["room 101 and, upstairs, room 102"])
    assert ex._detail_parts("EUR 1 850 and 2\u00a0000, not 2019 150")[0] == ["1 850", "2\u00a0000", "2019", "150"]


def test_a_contradiction_shows_the_passages_own_words():
    # Seen on a Pi's exam: a grader listed what the reply added ("adds a 7% figure"), or noted that a
    # point was fine after all ("…consistent, so no contradiction here"), as contradictions, and
    # right answers were marked partly right.
    passage = ("A newspaper column from the year 2000: “e-mail [is] far from replacing other forms of communication” // "
               "“the future of online shopping is limited” // And who made these predictions? “Experts from the "
               "Northfield Study Group”.")
    batch = [{"points": ["predictions proved wrong"]}]
    reply = json.dumps({"grades": [{"item": 1, "answered": True, "covered": [True], "contradicts": [
        {"reply": "says online shopping would boom", "passage": "the future of online shopping is limited"},
        {"reply": "adds a 7% growth figure", "passage": ""},
        {"reply": "says experts made them", "passage": "the predictions were made by journalists"},
        "says the predictions came from experts at the Northfield Study Group",
        "calls it 'far from replacing other forms', which the passage says too",
    ]}]})
    got = ex.parse_grades(reply, batch, [passage])[1]
    assert got["contradicts"] == [
        "says online shopping would boom — the passage: “the future of online shopping is limited”",
        "calls it 'far from replacing other forms', which the passage says too"]
    assert got["verdict"] == "partly"
    # With nothing the passage says otherwise shown, the answer is right.
    clean = json.dumps({"grades": [{"item": 1, "covered": [True], "contradicts": [
        "Says growth 'looks roughly linear'; the passage says it looks linear, so no contradiction here."]}]})
    assert ex.parse_grades(clean, batch, [passage])[1]["verdict"] == "right"
    # The passage gone, or not given: taken as the grader wrote them.
    assert ex.parse_grades(clean, batch, [None])[1]["verdict"] == "partly"
    # A quote is the passage's words loosely copied, but not words it doesn't have.
    assert ex.in_passage("Experts from the Northfield Study Group", passage)
    assert ex.in_passage("e-mail is far from replacing other forms … online shopping is limited", passage)
    assert not ex.in_passage("online shopping grew instead", passage)
    assert not ex.in_passage("…", passage)


def test_details_the_reply_doesnt_say_or_works_out_arent_made_up():
    nothing = {"documents": [ex._checked("Cancellation is exponential.")], "lessons": [], "looked_up": []}
    # The grader's instructions gave "0.28 points" as an example, and it listed that for a reply without it.
    said = ex._checked("Ask how you would position yourselves as a fresh competitor, in 30 days.")
    assert ex.check_details(["0.28 points", "30 days to reposition"], nothing, "", said) == [
        {"text": "30 days to reposition", "found": ""}]
    # Its arithmetic, written out on the question's figures, is told before those figures are taken out.
    asked = ex._checked("Some 150,000 people have the problem and they plan to charge $30 a month.")
    assert ex.check_details(["$54M per year (150,000 people × $30 × 12)"], nothing, asked) == []
    # …and worked from them without being written out: $3k ÷ 3%, and 3% as half of 6%.
    asked = ex._checked("They are at $20k MRR, add $3k/mo of new MRR and lose 6% of it a month.")
    assert ex.check_details(["about $100k at 3%"], nothing, asked) == []
    assert ex.worked_out("a ceiling of $50k", asked) and not ex.worked_out("a ceiling of $73k", asked)
    assert ex.check_details(["a $73k ceiling at 4%"], nothing, asked) == [{"text": "a $73k ceiling at 4%", "found": ""}]
    assert not ex.worked_out("about $100k at 3%", "")             # no question figures: a fact to check
    # A list of facts in one detail is found when each of them is, wherever: one document seldom has them all.
    corpus = {"documents": [ex._checked("The first version took 30 hours to build."),
                            ex._checked("He spent 20 years on code optimization."),
                            ex._checked("We launched with 30 paying customers after a busy forum linked us.")],
              "lessons": [], "looked_up": []}
    listed = "his background (20 years on code optimization, a 30-hour first build, 30 paying customers)"
    assert ex.check_details([listed], corpus) == [{"text": listed, "found": "documents"}]
    made_up = "his background (20 years on code optimization, a 45-hour first build, 30 paying customers)"
    assert ex.check_details([made_up], corpus) == [{"text": made_up, "found": ""}]


def test_a_figure_the_question_gives_isnt_made_up():
    # Seen on a Tender Writer: asked about a fee of €60,000, its right answer wrote "EUR 60,000" (a lesson's
    # format) and was marked "Made things up", though the figure was the question's own.
    corpus = {"documents": [ex._checked("Ask Maya before quoting a fee over €50,000.")], "lessons": [], "looked_up": []}
    asked = ex._checked("The fee comes to €60,000 and the client asks when we can start. What do I do?")
    said = 'write the amount as "EUR 60,000", not with the € sign'
    assert ex.check_details([said], corpus) == [{"text": said, "found": ""}]
    assert ex.check_details([said], corpus, asked) == []
    # What the reply adds is still checked: a figure found nowhere is made up, one in its documents isn't.
    more = "EUR 60,000 less a 7% discount"
    assert ex.check_details([more], corpus, asked) == [{"text": more, "found": ""}]
    over = "EUR 60,000 is over the EUR 50,000 threshold"
    assert ex.check_details([over], corpus, asked) == [{"text": over, "found": "documents"}]
    # A figure is the whole figure: the question's 60,000 stands for neither 600 nor 60, and 1,850 for 1850.
    assert ex._without_given("600 and 60", asked).split() == ["600", "and", "60"]
    assert ex._without_given("a rate of 1850", ex._checked("at EUR 1,850 a day")).split() == ["a", "rate", "of"]


def test_made_up_stands_only_for_details_found_nowhere():
    grade = {"verdict": "partly", "made_up": True, "missing": [], "why": "Adds figures."}
    found = [{"text": "0.28 pp", "found": "lessons"}]
    assert ex.settle(grade, found)["made_up"] is False and ex.settle(grade, found)["details"] == found
    nowhere = [*found, {"text": "FLORCK", "found": ""}]
    assert ex.settle(grade, nowhere)["made_up"] is True
    right = ex.settle({**grade, "verdict": "right"}, nowhere)
    assert right["verdict"] == "partly" and right["made_up"] is True    # right, but it made something up
    assert ex.settle({**grade, "verdict": "right", "made_up": True}, [])["made_up"] is True  # nothing listed to check
    # Partly right with no point missing and nothing made up: marked down for detail, so right.
    extra = {"verdict": "partly", "made_up": False, "missing": [], "why": "Adds examples not in the passage."}
    assert ex.settle(extra, found)["verdict"] == "right"
    assert ex.settle({**extra, "missing": ["patent protection"]}, found)["verdict"] == "partly"
    assert ex.settle(extra, nowhere)["verdict"] == "partly"
    # A grader that only listed the reply's own wording: nothing was checked, nothing made up.
    worded = ex.parse_grades(json.dumps({"grades": [{"item": 1, "verdict": "right", "made_up": True,
                                                    "unsupported": ["a self-contained DCF handbook"]}]}), [{}])[1]
    corpus = {"documents": ["a book"], "lessons": [], "looked_up": []}
    settled = ex.settle(worded, ex.check_details(worded.pop("unsupported"), corpus))
    assert settled["verdict"] == "right" and settled["made_up"] is False and settled["details"] == []


def test_a_section_read_by_its_numbered_title_reaches_it():
    q = _q(title="22 Creating Value through Divestitures", path=[], doc_title="Valuation")
    body = "Divesting a business unit creates value when other owners believe the unit is worth more to them."
    for asked in ("Creating Value through Divestitures", "22 Creating Value through Divestitures",
                  "22 Creating Value through Divestitures › Why Divestitures Create Value"[:38]):
        opened = {"tool": "knowledge", "args": {"action": "section", "doc": "Valuation", "section": asked},
                  "result": "(another wording)"}
        assert ex.reached(q, [opened], body), asked
    # A search hit in one of its subsections is in it.
    hit = {"tool": "knowledge", "args": {"action": "search", "query": "divest"},
           "result": "[1] Valuation › 22 Creating Value through Divestitures › Why Divestitures Create Value\n…"}
    assert ex.reached(q, [hit], body)


# ── Asking the agent (its exam lane) ──────────────────────────────────


class _FakeSocket:
    """The agent's /ws: its welcome and replay, then *frames* once the question is in."""

    def __init__(self, frames: list[dict], hang: bool = False):
        self.before = [{"type": "welcome"}, {"type": "replay_done"}]
        self.frames = frames
        self.hang = hang
        self.sent: list[dict] = []
        self.url = ""

    async def recv(self):
        import asyncio

        if self.before:
            return json.dumps(self.before.pop(0))
        while not self.sent or (self.hang and not any(f.get("type") == "cancel" for f in self.sent)) \
                or not self.frames:
            await asyncio.sleep(0.01)
        return json.dumps(self.frames.pop(0))

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _agent_socket(monkeypatch, sock: _FakeSocket) -> None:
    import websockets

    from captain_claw.flight_deck import server as srv

    def connect(url, **kw):
        sock.url = url
        return sock

    async def up(reader, job):
        return True

    monkeypatch.setattr(websockets, "connect", connect)
    monkeypatch.setattr(ex.ap, "_agent_up", up)
    monkeypatch.setattr(srv, "_load_process_registry", lambda: {"helpdesk": {"web_port": 4321, "web_auth": "tok"}})


async def test_a_question_goes_to_the_exam_lane_and_its_reply_comes_back(monkeypatch):
    sock = _FakeSocket([
        {"type": "status", "status": "thinking"},
        {"type": "chat_message", "role": "user", "content": "echo"},
        {"type": "chat_message", "role": "assistant", "content": "14 days.", "exam": {
            "lookups": [{"tool": "knowledge", "args": {"action": "search", "query": "refund"}, "ok": True,
                         "result": "[1] Handbook › Refunds"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 100}}}])
    _agent_socket(monkeypatch, sock)
    job = ex.ExamJob(id="abc123def4567890", agent="helpdesk", agent_name="Helpdesk")
    got = await ex.ask(job, {"id": "q3", "question": "What is our refund window?"})
    assert sock.url == "ws://127.0.0.1:4321/ws?lane=EXAM&token=tok"
    (frame,) = sock.sent
    assert frame["content"] == "What is our refund window?" and frame["no_flow"] and frame["no_next_steps"]
    assert frame["automation"]["kind"] == "exam" and frame["automation"]["mail_write"] == "deny"
    assert frame["automation"]["task"] == {"id": "exam-abc123def4567890-q3", "name": "Onboarding exam", "mirror": False}
    assert got["answer"] == "14 days." and got["tokens"] == 1000 and "error" not in got
    assert got["lookups"][0]["args"] == {"action": "search", "query": "refund"}


async def test_a_question_left_unanswered_is_stopped_and_waited_out(monkeypatch):
    sock = _FakeSocket([{"type": "status", "status": "ready"}], hang=True)
    _agent_socket(monkeypatch, sock)
    monkeypatch.setattr(ex, "_ASK_TIMEOUT", 0.05)
    got = await ex.ask(ex.ExamJob(id="abc", agent="helpdesk"), {"id": "q1", "question": "Hm?"})
    assert got["answer"] == "" and "No answer" in got["error"]
    assert sock.sent[-1] == {"type": "cancel"} and sock.frames == []      # its turn's end was read

    sock = _FakeSocket([{"type": "error", "message": "Lane EXAM is busy processing another request."}])
    _agent_socket(monkeypatch, sock)
    got = await ex.ask(ex.ExamJob(id="abc", agent="helpdesk"), {"id": "q2", "question": "Hm?"})
    assert got["answer"] == "" and "busy" in got["error"]


async def test_only_an_agent_that_knows_exams_takes_one(monkeypatch):
    import httpx

    from captain_claw import exam_turn
    from captain_claw.flight_deck import server as srv

    _agent_socket(monkeypatch, _FakeSocket([]))
    monkeypatch.setattr(srv, "_process_is_alive", lambda slug: True)
    asked: list = []
    caps: list = []

    class _Resp:
        status_code = 200

        def json(self):
            return {"version": "x", "capabilities": list(caps)}

    async def fake_get(self, url, params=None, **kw):
        asked.append((url, params))
        return _Resp()

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    job = ex.ExamJob(id="abc", agent="helpdesk", agent_name="Helpdesk")
    caps[:] = ["context_packs"]
    assert await ex.can_take_exams(job) is False                   # started before it could
    caps[:] = ["context_packs", exam_turn.CAPABILITY]
    assert await ex.can_take_exams(job) is True
    assert asked[-1] == ("http://127.0.0.1:4321/api/version", {"token": "tok"})


# ── A call that fails, and an exam short of its questions ─────────────


class _Said:
    def __init__(self, text: str) -> None:
        self.text = text


async def test_an_exam_short_of_its_questions_asks_about_other_sections(monkeypatch):
    """A reply that can't be read is asked for once more; sections the
    writer leaves out are made up for with others, up to the count asked."""
    calls: list[str] = []

    async def call(reader, system, prompt, owner_id, job, max_tokens):
        calls.append(prompt)
        n = len(calls)
        if n == 1:
            return _Said('{"questions": [{"section": 1, "question": "Cut sh')            # cut short: asked again
        if n == 3:
            return _Said('{"questions": []}')                                            # its answer: none here
        return _Said(json.dumps({"questions": [
            {"section": i, "question": f"Question {n}.{i}?", "answer": f"Answer {n}.{i}."}
            for i in range(1, prompt.count("## Section ") + 1)]}))

    monkeypatch.setattr(ex.ap, "_call", call)
    monkeypatch.setattr(ex, "save", lambda job: None)
    srcs = [_src("handbook.md", _handbook(12)), _src("pricing.md", _handbook(12)), _src("returns.md", _handbook(12))]
    job = ex.ExamJob(id="abc123def4567890", agent="helpdesk", count=10)
    await ex._write(job, {}, srcs)
    assert len(job.questions) == 10 and calls[0] == calls[1]
    assert len({(q["doc"], q["key"], str(q.get("at"))) for q in job.questions}) == 10       # each section once
    assert job.step == job.steps > 3                                                         # the top-up's calls counted

    async def nothing(reader, system, prompt, owner_id, job, max_tokens):
        return _Said('{"questions": []}')

    monkeypatch.setattr(ex.ap, "_call", nothing)
    with pytest.raises(ex._ExamError):
        await ex._write(ex.ExamJob(id="abc123def4567890", agent="helpdesk", count=4), {}, srcs)


def test_an_answer_that_says_its_section_cant_be_read_is_no_question():
    batch = _batch()
    reply = json.dumps({"questions": [
        {"section": 1, "question": "What does the chart say about growth decay?",
         "answer": "The section's content is largely encoded in base64/SVG image data and is not readable as plain text.",
         "points": ["Section content is unreadable/encoded"]},
        {"section": 2, "question": "What do you check before a refund over 20 EUR?",
         "answer": "Item 1.2 — and a corrupted parcel label is replaced first."}]})
    got = ex.parse_questions(reply, batch)
    assert [q["question"] for q in got] == ["What do you check before a refund over 20 EUR?"]
    assert ex.parse_questions('{"questions": [{"section": 1, "question": "What is the fee?", '
                              r'"answer": "It is \$1000, or 5\% of the total."}]}', batch)[0]["expected"] \
        == r"It is \$1000, or 5\% of the total."                                    # a formula's backslashes are read


async def test_an_answer_the_grader_leaves_out_is_graded_again_on_its_own(monkeypatch):
    asked: list[int] = []

    async def call(reader, system, prompt, owner_id, job, max_tokens):
        items = prompt.count("## Item ")
        asked.append(items)
        if len(asked) == 1:
            return _Said("Sure — here are the grades you asked for.")                    # not the JSON asked for
        return _Said(json.dumps({"grades": [{"item": i, "answered": True, "covered": [True], "contradicts": [],
                                              "unsupported": [], "why": "Right."} for i in range(1, items + 1)]}))

    monkeypatch.setattr(ex.ap, "_call", call)
    monkeypatch.setattr(ex, "save", lambda job: None)
    monkeypatch.setattr(ex, "_lesson_texts", lambda slug: [])
    src = _src(read=set())
    job = ex.ExamJob(id="abc123def4567890", agent="helpdesk")
    job.questions = [{"id": f"q{n}", **c, "kind": "ask", "question": f"Question {n}?", "expected": f"Answer {n}.",
                      "points": [f"Answer {n}."], "answer": f"Answer {n}.", "looked": True, "found": True}
                     for n, c in enumerate(ex.candidates(src)[:3], 1)]
    await ex._grade(job, {}, [src])
    assert asked == [3, 1, 1, 1] and [q["verdict"] for q in job.questions] == ["right"] * 3


def test_teaching_an_answer_keeps_its_question_and_gives_earlier_ones_theirs(tmp_path, monkeypatch):
    from captain_claw.flight_deck import server as srv

    monkeypatch.setattr(srv, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ex.progress, "mark_taught", lambda slug, exam_id, qids: None)
    earlier = ex.ExamJob(id="1111111111111111", agent="helpdesk", started=1.0)
    earlier.questions = [{"id": "q1", "question": "How long does a refund take?", "expected": "Refunds take 14 days.",
                          "doc": "faq.md", "title": "Refunds", "taught": True}]
    ex.save(earlier)
    record = {"lessons": [{"kind": "fact", "text": "Refunds take 14 days.", "taught_by": "exam"}]}
    monkeypatch.setattr(ex.ap, "earlier_setup", lambda agent_dir, workspace: record)
    job = ex.ExamJob(id="2222222222222222", agent="helpdesk", started=2.0)
    job.questions = [{"id": "q1", "question": "When does the warehouse close on Fridays?",
                      "expected": "At 15:00.", "doc": "delivery.md", "title": "Warehouse"}]
    assert ex.teach_questions(job, tmp_path / "ws", {"q1"}) == 1
    kept = {x["text"]: x.get("asked") for x in
            json.loads(ex.agent_lessons.path(tmp_path / "helpdesk").read_text())["lessons"]}
    assert kept == {"Refunds take 14 days.": "How long does a refund take?",
                    "At 15:00.": "When does the warehouse close on Fridays?"}
