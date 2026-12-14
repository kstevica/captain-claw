"""Exam loops and the agent's progress over exams (agent_exam_loop, agent_exam_progress).

* an answer's loss is -ln p of how close it came: right costs little, a
  wrong one far more than a partly right one gains back; perplexity is
  e^loss; asked again, what was taught and got right counts as baked, apart
  from the wrong answers that came right untaught and the right ones lost;
* a finished exam leaves an entry that outlives the exam: kept, backfilled
  from exams finished before the log, marked when its answers are taught,
  forgotten with the exam, and left out after the curves are started over;
* topics getting better or worse are their later answers against their
  earlier ones, fresh questions only or all;
* an exam leans away from sections asked about before, so rounds spread;
* a loop runs its rounds — exam, teaching what wasn't right, asking that
  again — stops early at the score aimed at, stops when training runs out
  and goes on from where it was, and holds off other exams while it runs;
* a creator working in Studio runs smaller loops: at most 10 exams of 20
  questions, refused past that, offered only that.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest

from captain_claw.flight_deck import agent_exam as ex
from captain_claw.flight_deck import agent_exam_loop as el
from captain_claw.flight_deck import agent_exam_progress as pg
from captain_claw.flight_deck import auth as fd_auth


def _q(i: int, verdict: str | None = None, **kw) -> dict:
    q = {"id": f"q{i}", "kind": "ask", "question": f"Question {i}?", "expected": f"Answer {i}.",
         "points": [f"point {i}a", f"point {i}b"], "doc": "handbook.md", "doc_title": "Handbook",
         "title": f"Section {i}", "path": ["Refunds" if i % 2 else "Pricing"], "key": f"k{i}", "read": i % 3 != 0}
    if verdict:
        q.update(answer="It said so.", verdict=verdict, missing=[] if verdict == "right" else q["points"][:1],
                 cause="" if verdict == "right" else "didnt_look")
    q.update(kw)
    return q


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    from captain_claw.flight_deck import server as srv
    monkeypatch.setattr(srv, "DATA_DIR", tmp_path)
    return tmp_path


# ── One answer, one exam ──────────────────────────────────────────────


def test_an_answers_loss_follows_how_close_it_came():
    right, wrong = pg.credit(_q(1, "right")), pg.credit(_q(1, "wrong"))
    half = pg.credit(_q(1, "partly"))          # one of its two points covered
    assert (right, wrong, half) == (1.0, 0.0, 0.5)
    assert pg.credit(_q(1, "partly", missing=[])) == 0.8                       # all covered, still partly: ⅘ at most
    assert pg.credit(_q(1, "partly", missing=[], made_up=True)) == 0.5         # … and made something up: ½
    assert pg.credit(_q(1, "partly", missing=["point 1a", "point 1b"])) == 0.2  # none covered, yet partly: ⅕ at least
    assert pg.credit(_q(1)) is None and pg.credit(_q(1, "no_answer")) == 0.0
    # A wrong answer costs far more than a partly right one gains back.
    assert pg.nll(1.0) < pg.nll(0.5) < pg.nll(0.0)
    assert pg.nll(0.0) - pg.nll(0.5) > pg.nll(0.5) - pg.nll(1.0)
    assert pg.nll(0.0) == pytest.approx(-math.log(pg.EPS))


def test_an_exams_numbers_by_kind_part_read_and_cause():
    qs = [_q(1, "right"), _q(2, "right", kind="situation"), _q(3, "wrong"), _q(4, "partly", kind="situation"), _q(5)]
    m = pg.metrics(qs)
    assert m["n"] == 4 and m["pct"] == round(100 * 2.5 / 4)        # ungraded left out
    assert m["ppl"] == pytest.approx(math.exp(m["loss"]), rel=1e-3)
    assert m["kinds"]["situation"]["n"] == 2 and m["kinds"]["ask"]["pct"] == 50
    assert m["read"]["unread"]["n"] == 1 and m["causes"]["didnt_look"] == 2
    # All right: perplexity near 1; all wrong: near 1/EPS.
    assert pg.metrics([_q(1, "right")])["ppl"] < 1.1
    assert pg.metrics([_q(1, "wrong")])["ppl"] == pytest.approx(1 / pg.EPS, rel=1e-3)


def test_asked_again_what_the_teaching_baked_in():
    qs = [_q(1, "right", before="wrong", taught_before=True), _q(2, "partly", before="wrong", taught_before=True),
          _q(3, "right", before="partly"), _q(4, "wrong", before="wrong"), _q(5, "wrong", before="right"),
          _q(6, "right", before="right")]
    m = pg.metrics(qs)
    assert m["baked"] == {"n": 2, "right": 1, "partly": 1}
    assert m["control"] == {"n": 2, "right": 1}      # wrong before, not taught: came right by itself
    assert m["held"] == {"n": 2, "right": 1}         # right before: one lost


# ── The log ───────────────────────────────────────────────────────────


def _done(id_: str, qs: list[dict], at: float, **kw) -> ex.ExamJob:
    return ex.ExamJob(id=id_, agent="helpdesk", state="done", questions=qs, started=at, finished=at + 60, **kw)


def test_the_log_keeps_backfills_marks_and_forgets(data_dir):
    first = _done("aaaaaa01", [_q(1, "wrong"), _q(2, "right")], 100)
    pg.record(first)
    later = _done("aaaaaa02", [_q(1, "right"), _q(2, "right")], 200)
    stopped = ex.ExamJob(id="aaaaaa03", agent="helpdesk", state="stopped", questions=[_q(1, "right")], started=300)
    rows = pg.load("helpdesk", [later, stopped, first])
    assert [r["id"] for r in rows] == ["aaaaaa01", "aaaaaa02"]          # finished ones only, oldest first
    assert rows[0]["kind"] == "fresh" and rows[0]["m"]["pct"] == 50
    pg.mark_taught("helpdesk", "aaaaaa01", {"q1"})
    rows = pg.load("helpdesk", [])
    assert rows[0]["m"]["taught"] == 1 and [q["t"] for q in rows[0]["q"]] == [True, False]
    pg.forget("helpdesk", "aaaaaa02")
    assert [r["id"] for r in pg.load("helpdesk", [])] == ["aaaaaa01"]
    pg.clear("helpdesk")
    assert pg.load("helpdesk", [first, later]) == []                   # exams from before stay out
    newer = _done("aaaaaa04", [_q(1, "right")], 10 ** 12)
    assert [r["id"] for r in pg.load("helpdesk", [newer])] == ["aaaaaa04"]
    pg.record(newer)
    assert ex.history("helpdesk") == []                                # the log is never taken for an exam


def test_kinds_of_exam_in_the_log():
    assert pg.kind_of(ex.ExamJob(id="x", agent="a")) == "fresh"
    assert pg.kind_of(ex.ExamJob(id="x", agent="a", again="y")) == "again"
    assert pg.kind_of(ex.ExamJob(id="x", agent="a", again="y", loop="z")) == "retest"


def test_topics_getting_better_and_worse():
    def refunds(v):
        return _q(1, v)          # path Refunds
    def pricing(v):
        return _q(2, v)          # path Pricing
    entries = []
    for i, (r, p) in enumerate([("wrong", "right"), ("wrong", "right"), ("right", "wrong"), ("right", "wrong")]):
        job = _done(f"bbbbbb0{i}", [refunds(r), pricing(p)], 100 + i, **({"again": "x"} if i == 3 else {}))
        entries.append(pg.entry(job))
    t = pg.trends(entries)
    assert [x["label"] for x in t["better"]] == ["Handbook › Refunds"] and t["better"][0]["delta"] == 100
    assert [x["label"] for x in t["worse"]] == ["Handbook › Pricing"]
    assert t["docs"][0]["n"] == 8
    # Fresh only: the last exam (asked again) left out — three answers each, too few to say.
    fresh = pg.trends(entries, fresh_only=True)
    assert fresh["better"] == [] and fresh["all"][0]["n"] == 3
    r = pg.report(entries, sections_now={"handbook.md#k1#0", "handbook.md#k9#0"})
    assert r["summary"]["coverage"] == {"asked": 1, "sections": 2}
    assert r["summary"]["first"]["pct"] == 50 and r["summary"]["fresh"] == 3 and r["summary"]["again"] == 1


def test_a_topic_is_its_documents_chapter():
    assert pg.topic(_q(1))[1] == "Handbook › Refunds"
    assert pg.topic(_q(1, path=[]))[1] == "Handbook › Section 1"
    assert pg.topic(_q(1, path=["Handbook", "Returns"]))[1] == "Handbook › Returns"   # its first heading is its title
    assert pg.section_id(_q(1, at=[6000, 12000])) == "handbook.md#k1#6000"


# ── Spreading over the documents ──────────────────────────────────────


def _handbook(chapters: int = 12) -> str:
    out = ["# Handbook\n\nAn introduction, long enough to be more than a heading line for the reader.\n"]
    for c in range(1, chapters + 1):
        out.append(f"## Chapter {c} procedure\n\n" + "".join(
            f"{n}. Always check item {c}.{n} before you refund more than {n * 10} EUR.\n" for n in range(1, 9)) + "\n")
    return "\n".join(out)


def test_an_exam_leans_away_from_sections_asked_before():
    src = ex.Source(file="handbook.md", title="Handbook", text=_handbook(30))
    cands = ex.candidates(src)
    avoid = {pg.section_id(c) for c in cands[: len(cands) // 2]}
    hits_without = hits_with = 0
    for seed in range(40):
        hits_without += sum(pg.section_id(c) in avoid for c in ex.sample([src], 3, seed=seed))
        hits_with += sum(pg.section_id(c) in avoid for c in ex.sample([src], 3, seed=seed, avoid=avoid))
    assert hits_with < hits_without / 2


def test_asking_again_keeps_the_window_how_it_went_and_what_was_taught():
    first = ex.ExamJob(id="e1", agent="a", questions=[
        _q(1, "wrong", at=[6000, 12000], taught=True), _q(2, "right")])
    again = ex.again_questions(first)
    assert again[0]["at"] == [6000, 12000] and again[0]["before"] == "wrong" and again[0]["taught_before"]
    assert "verdict" not in again[0] and "taught_before" not in again[1]
    assert [q["id"] for q in ex.again_questions(first, {"q2"})] == ["q2"]
    assert ex.questions_of(ex.ExamJob(id="x", agent="a", count=7)) == 7
    assert ex.questions_of(ex.ExamJob(id="x", agent="a", size="deep")) == ex.SIZES["deep"]
    assert ex.size_for(7) == "quick" and ex.size_for(30) == "deep" and ex.size_for(500) == "marathon"


# ── A loop ────────────────────────────────────────────────────────────


class _Agent:
    """A fake agent's exams: round r's new questions get *right_from(r)* of them right; asked again, a taught answer is
    right. Each exam runs as run_exam would: done, its progress kept, off the running list."""

    def __init__(self, right_in_round=lambda r: 1, stop_in: tuple[int, str] | None = None):
        self.right_in_round = right_in_round
        self.stop_in = stop_in
        self.runs: list[tuple[int, str, int]] = []

    async def run_exam(self, job, reader, workspace):
        try:
            which = "retest" if job.again else "exam"
            self.runs.append((job.round, which, len(job.questions)))
            if self.stop_in == (job.round, which):
                self.stop_in = None
                job.state, job.error = "error", "It stopped answering."
                return
            if not job.questions:
                job.questions = [_q(i) for i in range(1, job.count + 1)]
            right = self.right_in_round(job.round)
            for n, q in enumerate(job.questions):
                ok = q.get("taught_before") or (not job.again and n < right)
                q.update(answer="x", verdict="right" if ok else "wrong", missing=[] if ok else q["points"],
                         cause="" if ok else "didnt_look")
            job.tokens = 1000 * len(job.questions)
            job.state, job.summary = "done", ex.summary(job.questions)
            ex.save(job)
            pg.record(job)
        finally:
            if ex._RUNNING.get(job.agent) is job:
                ex._RUNNING.pop(job.agent, None)


@pytest.fixture
def loop_env(data_dir, monkeypatch):
    taught: list[set[str]] = []

    def teach(job, workspace, qids):
        taught.append(set(qids))
        for q in job.questions:
            if q["id"] in qids:
                q["taught"] = True
        pg.mark_taught(job.agent, job.id, qids)
        return len(qids)

    spent = {"now": False}

    async def training_spent(*a, **kw):
        return spent["now"]

    async def lead(owner_id):
        return "Today's training allowance is used up"

    async def tell(loop):
        return None

    monkeypatch.setattr(ex, "teach_questions", teach)
    monkeypatch.setattr(el.ap, "_training_spent", training_spent)
    monkeypatch.setattr(el.usage_quota, "training_spent_lead", lead)
    monkeypatch.setattr(el, "_tell", tell)
    monkeypatch.setattr(ex, "_RUNNING", {})
    monkeypatch.setattr(el, "_RUNNING", {})
    return {"taught": taught, "spent": spent}


def _loop(**kw) -> el.LoopJob:
    loop = el.LoopJob(id="cccccc01", agent="helpdesk", rounds=kw.pop("rounds", 3), count=kw.pop("count", 4), **kw)
    el._RUNNING[loop.agent] = loop
    return loop


async def test_a_loop_examines_teaches_and_asks_again(loop_env, monkeypatch):
    agent = _Agent(right_in_round=lambda r: r)          # 1, 2, 3 of 4 right
    monkeypatch.setattr(ex, "run_exam", agent.run_exam)
    loop = _loop()
    await el.run_loop(loop, {"model": "m"}, Path("/nowhere"))
    assert loop.state == "done" and loop.agent not in el._RUNNING
    # Each round: four new questions, then the ones it was taught again (3, 2, 1 of them).
    assert agent.runs == [(1, "exam", 0), (1, "retest", 3), (2, "exam", 0), (2, "retest", 2),
                          (3, "exam", 0), (3, "retest", 1)]
    assert [len(t) for t in loop_env["taught"]] == [3, 2, 1]
    assert [x["exam_m"]["pct"] for x in loop.log] == [25, 50, 75]
    assert all(x["baked"]["n"] == x["baked"]["right"] == x["taught"] for x in loop.log)
    assert loop.tokens == 1000 * (4 + 3 + 4 + 2 + 4 + 1)
    assert "25% → 75%" in el.headline(loop)
    rows = pg.load("helpdesk", [])
    assert [r["kind"] for r in rows] == ["fresh", "retest"] * 3 and rows[0]["loop"] == loop.id
    assert rows[0]["m"]["taught"] == 3                   # the teaching marked in its exam's entry


async def test_a_loops_exams_wait_the_pause_its_person_chose(loop_env, monkeypatch):
    agent = _Agent(right_in_round=lambda r: r)
    pauses: list[int | None] = []

    async def run_exam(job, reader, workspace):
        pauses.append(job.pause)
        await agent.run_exam(job, reader, workspace)

    monkeypatch.setattr(ex, "run_exam", run_exam)
    loop = _loop(rounds=2, pause=10)
    await el.run_loop(loop, {"model": "m"}, Path("/nowhere"))
    assert loop.state == "done" and pauses == [10, 10, 10, 10]      # each round's exam, and its asking again
    assert loop.view()["pause"] == 10 and el._load("helpdesk", loop.id).pause == 10
    with pytest.raises(ValueError):
        el.LoopBody(pause=7)                                         # not one of the choices


async def test_a_loop_asks_every_question_again_or_none(loop_env, monkeypatch):
    agent = _Agent()
    monkeypatch.setattr(ex, "run_exam", agent.run_exam)
    await el.run_loop(_loop(rounds=1, retest="all"), {}, Path("/nowhere"))
    assert agent.runs == [(1, "exam", 0), (1, "retest", 4)]
    agent.runs.clear()
    loop = _loop(rounds=2, teach=False, retest="taught")      # nothing taught: nothing to check
    await el.run_loop(loop, {}, Path("/nowhere"))
    assert agent.runs == [(1, "exam", 0), (2, "exam", 0)] and all(x["retest_skipped"] for x in loop.log)
    assert loop_env["taught"] == [{"q2", "q3", "q4"}]          # the first loop's only


async def test_a_loop_stops_at_the_score_aimed_at(loop_env, monkeypatch):
    agent = _Agent(right_in_round=lambda r: 4 if r >= 2 else 1)
    monkeypatch.setattr(ex, "run_exam", agent.run_exam)
    loop = _loop(rounds=5, target=90, retest="off")
    await el.run_loop(loop, {}, Path("/nowhere"))
    assert loop.state == "done" and loop.ended == "target" and len(loop.log) == 2


async def test_a_loop_stops_when_training_runs_out_and_goes_on_from_there(loop_env, monkeypatch):
    agent = _Agent(stop_in=(2, "exam"))
    monkeypatch.setattr(ex, "run_exam", agent.run_exam)
    loop = _loop()
    await el.run_loop(loop, {}, Path("/nowhere"))
    assert loop.state == "error" and loop.round == 2 and "stopped answering" in loop.error
    stopped_exam = loop.log[1]["exam"]
    # Continued: round 2's exam taken up (the same one), then the rest.
    el._RUNNING[loop.agent] = loop
    loop.state = "running"
    loop_env["spent"]["now"] = True
    await el.run_loop(loop, {}, Path("/nowhere"))
    assert loop.state == "error" and "training allowance" in loop.error
    loop_env["spent"]["now"] = False
    el._RUNNING[loop.agent] = loop
    await el.run_loop(loop, {}, Path("/nowhere"))
    assert loop.state == "done" and loop.log[1]["exam"] == stopped_exam
    assert [r[:2] for r in agent.runs] == [(1, "exam"), (1, "retest"), (2, "exam"), (2, "exam"), (2, "retest"),
                                            (3, "exam"), (3, "retest")]
    assert len(loop_env["taught"]) == 3                       # round 1 not taught twice


async def test_a_stopped_loop_is_kept_and_a_restart_marks_it_stopped(loop_env, monkeypatch):
    gate = asyncio.Event()

    async def slow(job, reader, workspace):
        try:
            await gate.wait()
        except asyncio.CancelledError:
            job.state = "stopped"
            raise
        finally:
            ex._RUNNING.pop(job.agent, None)

    monkeypatch.setattr(ex, "run_exam", slow)
    loop = _loop()
    task = asyncio.create_task(el.run_loop(loop, {}, Path("/nowhere")))
    await asyncio.sleep(0.05)
    assert ex._RUNNING["helpdesk"].loop == loop.id and loop.view()["current"]["round"] == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert loop.state == "stopped" and el._load("helpdesk", loop.id).state == "stopped"


async def test_no_other_exam_while_a_loop_runs(loop_env, monkeypatch):
    from fastapi import HTTPException

    _loop()
    with pytest.raises(HTTPException) as e:
        ex._refuse_if_busy("helpdesk")
    assert e.value.status_code == 409 and "loop" in e.value.detail
    monkeypatch.setattr(ex, "_place", lambda slug, user: ("u1", {"name": "Helpdesk"}, Path("/nowhere")))
    with pytest.raises(HTTPException) as e:
        await ex.start("helpdesk", ex.StartBody(), user={})
    assert e.value.status_code == 409
    el._RUNNING.clear()
    with pytest.raises(HTTPException) as e:
        await el.start("helpdesk", el.LoopBody(retest="sometimes"), user={})
    assert e.value.status_code == 400


async def test_a_studio_creator_runs_smaller_loops(loop_env, monkeypatch):
    from fastapi import HTTPException

    from captain_claw.flight_deck import creators

    studio = {"on": True}

    async def state(db, user):
        return dict(studio)

    monkeypatch.setattr(creators, "studio_state", state)
    monkeypatch.setattr(fd_auth, "get_db", lambda: None)
    monkeypatch.setattr(ex, "_place", lambda slug, user: ("u1", {"name": "Helpdesk"}, Path("/nowhere")))
    assert await el.limits({}) == {"rounds": el.STUDIO_ROUNDS, "count": el.STUDIO_COUNT, "studio": True}
    for body in (el.LoopBody(rounds=20, count=10), el.LoopBody(rounds=10, count=21)):
        with pytest.raises(HTTPException) as e:
            await el.start("helpdesk", body, user={})
        assert e.value.status_code == 400 and "Studio" in e.value.detail
    # A loop larger than that, from before, doesn't go on there.
    big = _loop(rounds=20, count=10, state="stopped")
    el._RUNNING.clear()
    el.save(big)
    with pytest.raises(HTTPException) as e:
        await el.resume("helpdesk", big.id, user={})
    assert e.value.status_code == 400 and "smaller" in e.value.detail
    # Not in Studio: the whole range.
    studio["on"] = False
    assert await el.limits({}) == {"rounds": el.MAX_ROUNDS, "count": ex.MAX_COUNT, "studio": False}


async def test_the_overview_offers_studio_only_what_it_allows(loop_env, monkeypatch):
    from captain_claw.flight_deck import creators

    async def state(db, user):
        return {"on": True}

    monkeypatch.setattr(creators, "studio_state", state)
    monkeypatch.setattr(fd_auth, "get_db", lambda: None)
    monkeypatch.setattr(ex, "_place", lambda slug, user: ("", {"name": "Helpdesk"}, Path("/nowhere")))
    out = await el.overview("helpdesk", user={})
    assert out["rounds"] == [2, 5, 10] and out["limits"] == {"rounds": 10, "count": 20, "studio": True}
