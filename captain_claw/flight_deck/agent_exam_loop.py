"""Exam loops — exams one after another, the agent taught between them.

A loop runs a number of rounds (2, 5, 10, 20 or 50), one at a time. Each
round:

1. **an exam** of new questions (as many as picked), from the documents and
   focus picked — leaning to sections no exam has asked about yet, so the
   rounds spread over the documents (agent_exam.sample, ``avoid``);
2. **teaching**, when asked for: every answer that wasn't right is taught to
   it, as "Teach it this" does (agent_exam.teach_questions);
3. **asking again**, when asked for: the questions it was taught (or all of
   them) again, to see whether the teaching stuck — "baked in";
4. it stops early once a round's exam reaches the score aimed at, if one was.

Every exam is an ordinary one (agent_exam), kept with the others and marked
with its loop and round; its numbers go to the agent's progress log
(agent_exam_progress). A loop is kept in ``exams/loops/<id>.json`` after each
step, so a restart stops it where it was and ``continue`` goes on — the
exam it was in included. The training allowance holds it like any training:
when it runs out the loop stops, and goes on tomorrow. A creator working in
Studio runs smaller loops: at most STUDIO_ROUNDS exams of STUDIO_COUNT
questions (:func:`limits`).

    GET    /fd/agent-exam-loop/{slug}                its loops, the one under way, what a round costs
    POST   /fd/agent-exam-loop/{slug}                start one
    GET    /fd/agent-exam-loop/{slug}/progress       the agent's exams over time: curves and topics
    DELETE /fd/agent-exam-loop/{slug}/progress       start the curves over
    GET    /fd/agent-exam-loop/{slug}/{id}           one loop, round by round
    DELETE /fd/agent-exam-loop/{slug}/{id}           stop it, or forget it
    POST   /fd/agent-exam-loop/{slug}/{id}/continue  go on with one that stopped
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from captain_claw.flight_deck import agent_exam as ex
from captain_claw.flight_deck import agent_exam_progress as progress
from captain_claw.flight_deck import agent_knowledge as ak
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import usage_quota
from captain_claw.flight_deck.auth import get_managed_user
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/agent-exam-loop", tags=["agent-exam"])

ROUNDS = (2, 5, 10, 20, 50)    # what the person picks from
MAX_ROUNDS = max(ROUNDS)
STUDIO_ROUNDS = 10             # a Studio creator's loop: at most this many exams …
STUDIO_COUNT = 20              # … of at most this many questions each
RETEST = ("off", "taught", "all")
_KEEP = 10                     # loops kept per agent


@dataclass
class LoopJob:
    """One exam loop of one agent."""
    id: str
    agent: str
    owner_id: str = ""
    owner: str = ""
    agent_name: str = ""
    rounds: int = 5
    count: int = 10                 # questions in each round's exam
    teach: bool = True              # teach it every answer that wasn't right
    retest: str = "taught"          # off | taught (ask again what it was taught) | all (every question again)
    target: int = 0                 # stop once a round's exam scores this much (0: never)
    focus: str = ""
    docs: list[str] = field(default_factory=list)
    pause: int | None = None        # seconds between its exams' writing and grading calls (ap.pause_of)
    state: str = "running"          # running | done | stopped | error
    stage: str = ""                 # exam | teaching | retest — where the round under way is
    round: int = 0                  # the round under way (or the last one)
    log: list[dict] = field(default_factory=list)   # each round: its exams, what was taught, how they went
    model: str = ""
    tokens: int = 0
    started: float = field(default_factory=time.time)
    finished: float | None = None
    error: str = ""
    ended: str = ""                 # why it ended before its last round: target
    notes: list[str] = field(default_factory=list)
    task: asyncio.Task | None = None

    _KEPT = ("id", "agent", "owner_id", "owner", "agent_name", "rounds", "count", "teach", "retest", "target", "focus",
             "docs", "pause", "state", "stage", "round", "log", "model", "tokens", "started", "finished", "error", "ended",
             "notes")

    def view(self) -> dict:
        out = {k: getattr(self, k) for k in self._KEPT if k not in ("owner_id", "owner")}
        current = ex._RUNNING.get(self.agent)
        out["current"] = current.view() if current is not None and current.loop == self.id else None
        return out

    def data(self) -> dict:
        return {k: getattr(self, k) for k in self._KEPT}


_RUNNING: dict[str, LoopJob] = {}   # agent slug → its loop under way


def _folder(slug: str) -> Path:
    return ex._folder(slug) / "loops"


def save(loop: LoopJob) -> None:
    folder = _folder(loop.agent)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{loop.id}.json.tmp"
    tmp.write_text(json.dumps(loop.data(), ensure_ascii=False), encoding="utf-8")
    tmp.replace(folder / f"{loop.id}.json")


def _load(slug: str, loop_id: str) -> LoopJob | None:
    if not re.fullmatch(r"[a-z0-9]{6,32}", loop_id or ""):
        return None
    try:
        data = json.loads((_folder(slug) / f"{loop_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    loop = LoopJob(id=loop_id, agent=slug)
    for k in LoopJob._KEPT:
        if k in data and k not in ("id", "agent"):
            setattr(loop, k, data[k])
    if loop.state == "running" and _RUNNING.get(slug) is None:
        loop.state = "stopped"   # Flight Deck restarted under it
    return loop


def history(slug: str) -> list[LoopJob]:
    folder = _folder(slug)
    loops = [x for p in folder.glob("*.json") if (x := _load(slug, p.stem)) is not None] if folder.is_dir() else []
    return sorted(loops, key=lambda x: -float(x.started or 0))


def _prune(slug: str) -> None:
    for old in history(slug)[_KEEP:]:
        (_folder(slug) / f"{old.id}.json").unlink(missing_ok=True)


class _LoopError(Exception):
    """Why a loop can't go on, for the person."""


# ── Running it ────────────────────────────────────────────────────────


def _round(loop: LoopJob, r: int) -> dict:
    """Round *r*'s record in the loop's log (made when it starts)."""
    got = next((x for x in loop.log if x.get("round") == r), None)
    if got is None:
        got = {"round": r}
        loop.log.append(got)
    return got


def _numbers(job: ex.ExamJob) -> dict:
    m = progress.metrics(job.questions)
    return {"n": m["n"], "pct": m["pct"], "loss": m["loss"], "ppl": m["ppl"], "tokens": int(job.tokens or 0)}


async def _asked_before(loop: LoopJob) -> set[str]:
    """The sections exams have asked about: the agent's progress log, and this loop's exams."""
    def read() -> set[str]:
        out = progress.asked(progress.load(loop.agent, []))
        for rnd in loop.log:
            for key in ("exam", "retest"):
                job = ex._load(loop.agent, str(rnd.get(key) or ""))
                if job is not None:
                    out |= {progress.section_id(q) for q in job.questions}
        return out
    return await asyncio.to_thread(read)


async def _exam(loop: LoopJob, rnd: dict, which: str, reader: dict, workspace: Path, make) -> ex.ExamJob:
    """The round's exam (*which*: its exam, or its asking again): taken up
    where it stopped, or made by *make* and run — returned when it's done."""
    slug = loop.agent
    job = ex._load(slug, str(rnd.get(which) or "")) if rnd.get(which) else None
    if job is not None and job.state == "done":
        return job
    if await ap._training_spent(loop.owner_id, slug, reader):
        raise _LoopError(f"{await usage_quota.training_spent_lead(loop.owner_id)}. "
                         "What's done is kept: continue the loop tomorrow.")
    if job is None:
        job = make()
        rnd[which] = job.id
    else:
        job.state, job.error, job.finished = "running", "", None
        job.owner_id, job.owner = loop.owner_id, loop.owner
    if which == "exam" and not job.questions:
        job.avoid = await _asked_before(loop)
    job.model = str(reader.get("model") or job.model or "")
    loop.stage = which
    ex._RUNNING[slug] = job
    ex.save(job)
    save(loop)
    await ex.run_exam(job, reader, workspace)
    rnd[f"{which}_m"] = _numbers(job)
    loop.tokens = sum(int((x.get(f"{k}_m") or {}).get("tokens") or 0) for x in loop.log for k in ("exam", "retest"))
    save(loop)
    if job.state != "done":
        raise _LoopError(job.error or f"Round {rnd['round']}'s exam stopped. Continue the loop to go on with it.")
    return job


def _fresh(loop: LoopJob, r: int) -> ex.ExamJob:
    return ex.ExamJob(id=secrets.token_hex(8), agent=loop.agent, owner_id=loop.owner_id, owner=loop.owner,
                      agent_name=loop.agent_name, size=ex.size_for(loop.count), count=loop.count, focus=loop.focus,
                      docs=list(loop.docs), via="agent", loop=loop.id, round=r, pause=loop.pause)


def _again(loop: LoopJob, r: int, first: ex.ExamJob, only: set[str] | None) -> ex.ExamJob:
    questions = ex.again_questions(first, only)
    return ex.ExamJob(id=secrets.token_hex(8), agent=loop.agent, owner_id=loop.owner_id, owner=loop.owner,
                      agent_name=loop.agent_name, size=first.size, count=len(questions), focus=first.focus,
                      docs=list(first.docs or []), again=first.id, via="agent", loop=loop.id, round=r,
                      pause=loop.pause, phase="asking", questions=questions)


def to_teach(job: ex.ExamJob) -> set[str]:
    """The questions of an exam whose answers weren't right — what a loop teaches."""
    return {q["id"] for q in job.questions if q.get("verdict") and q["verdict"] != "right" and not q.get("taught")}


async def run_loop(loop: LoopJob, reader: dict, workspace: Path) -> None:
    """The rounds, from the one it is in: exam, teaching, asking again —
    saving after each step."""
    slug = loop.agent
    try:
        for r in range(max(1, loop.round or 1), loop.rounds + 1):
            loop.round = r
            rnd = _round(loop, r)
            first = await _exam(loop, rnd, "exam", reader, workspace, lambda r=r: _fresh(loop, r))
            if loop.teach and not rnd.get("teach_done"):
                loop.stage = "teaching"
                save(loop)
                qids = to_teach(first)
                added = await asyncio.to_thread(ex.teach_questions, first, workspace, qids) if qids else 0
                ex.save(first)
                rnd.update(taught=len(qids), lessons=added, teach_done=True)
                save(loop)
            if loop.retest != "off" and not rnd.get("retest_done"):
                only = ({q["id"] for q in first.questions if q.get("taught")} if loop.retest == "taught" else None)
                if only is not None and not only:
                    rnd["retest_skipped"] = True   # nothing taught: nothing to check
                else:
                    again = await _exam(loop, rnd, "retest", reader, workspace,
                                        lambda r=r, first=first, only=only: _again(loop, r, first, only))
                    m = progress.metrics(again.questions)
                    rnd.update(baked=m["baked"], control=m["control"], held=m["held"])
                rnd["retest_done"] = True
                save(loop)
            pct = (rnd.get("exam_m") or {}).get("pct")
            if loop.target and pct is not None and pct >= loop.target and r < loop.rounds:
                loop.ended = "target"
                loop.notes.append(f"Round {r}'s exam scored {pct}%, reaching the {loop.target}% aimed at: "
                                  "the loop stopped there.")
                break
        loop.state = "done"
    except asyncio.CancelledError:
        loop.state = "stopped"
        raise
    except _LoopError as exc:
        loop.state, loop.error = "error", str(exc)
    except Exception as exc:
        log.warning("exam loop failed", agent=slug, exc_info=True)
        loop.state, loop.error = "error", f"The loop stopped: {exc}"
    finally:
        loop.finished = time.time()
        loop.stage = ""
        try:
            save(loop)
            _prune(slug)
        except OSError:
            log.warning("exam loop: couldn't keep the loop", agent=slug, exc_info=True)
        if _RUNNING.get(slug) is loop:
            _RUNNING.pop(slug, None)
        await _tell(loop)


def headline(loop: LoopJob) -> str:
    """How a loop went, in a line: its exams' first and last scores, what the teaching baked in."""
    scores = [(x.get("exam_m") or {}).get("pct") for x in sorted(loop.log, key=lambda x: x.get("round") or 0)]
    scores = [s for s in scores if s is not None]
    parts = []
    if scores:
        parts.append(f"exams {scores[0]}% → {scores[-1]}%" if len(scores) > 1 else f"exam {scores[0]}%")
    taught = sum((x.get("baked") or {}).get("n") or 0 for x in loop.log)
    if taught:
        right = sum((x.get("baked") or {}).get("right") or 0 for x in loop.log)
        parts.append(f"{right} of {taught} taught answers right when asked again")
    return "; ".join(parts)


async def _tell(loop: LoopJob) -> None:
    """The bell when a loop ends. Never raises."""
    if loop.state not in ("done", "error"):
        return
    name = loop.agent_name or loop.agent
    done = sum(1 for x in loop.log if (x.get("exam_m") or {}).get("n"))
    if loop.state == "done":
        kind, title = "success", f"{name}'s exam loop: {done} round{'s' if done != 1 else ''} done"
        body = (headline(loop) or "No exam finished.") + ". Open Exams → Progress to see the curves."
    else:
        kind, title, body = "error", f"{name}'s exam loop stopped in round {loop.round}", loop.error
    try:
        from captain_claw.flight_deck.auth import get_db
        from captain_claw.flight_deck.autonomy import _norm_user

        await get_db().add_notification(_norm_user(loop.owner_id), kind, title[:200], body[:2000],
                                        ref_type="agent_exam", ref_id=loop.agent)
    except Exception:
        log.debug("exam loop: bell notification failed", exc_info=True)


# ── Routes ────────────────────────────────────────────────────────────


def _loop(slug: str, loop_id: str) -> LoopJob:
    running = _RUNNING.get(slug)
    if running is not None and running.id == loop_id:
        return running
    loop = _load(slug, loop_id)
    if loop is None:
        raise HTTPException(404, "That loop isn't here any more.")
    return loop


def seconds_per_question(jobs: list[ex.ExamJob]) -> int:
    """About how long a question took in the agent's last finished exam — its answer, its share of the grading."""
    done = next((j for j in jobs if j.state == "done" and j.questions and j.finished), None)
    if done is None:
        return 0
    return round((float(done.finished) - float(done.started)) / len(done.questions))


async def limits(user: dict) -> dict:
    """How large a loop *user* may run: ``rounds`` exams of ``count``
    questions at most — smaller for a creator working in Studio."""
    from captain_claw.flight_deck import creators
    from captain_claw.flight_deck.auth import get_db

    try:
        studio = bool((await creators.studio_state(get_db(), user)).get("on"))
    except Exception:  # noqa: BLE001 — no deck database: no Studio either (as studio_state)
        studio = False
    if studio:
        return {"rounds": STUDIO_ROUNDS, "count": STUDIO_COUNT, "studio": True}
    return {"rounds": MAX_ROUNDS, "count": ex.MAX_COUNT, "studio": False}


def _too_large(loop_rounds: int, count: int, most: dict) -> str:
    """Why a loop is larger than *most* allows ("" when it isn't)."""
    if most["studio"] and (loop_rounds > most["rounds"] or count > most["count"]):
        return (f"In Studio a loop runs at most {most['rounds']} exams of {most['count']} questions each. "
                "Pick fewer.")
    if loop_rounds > most["rounds"] or count > most["count"]:
        return f"A loop runs at most {most['rounds']} exams of {most['count']} questions each."
    return ""


@router.get("/{slug}")
async def overview(slug: str, user: dict = Depends(get_managed_user)) -> dict:
    """The agent's loops (newest first), the one under way, and what a
    round's question takes — tokens and time, from its last exam — with
    its last exam's score, for how much asking again will cost."""
    owner_id, _, _ = ex._place(slug, user)
    running = _RUNNING.get(slug)
    loops = await asyncio.to_thread(history, slug)
    jobs = await asyncio.to_thread(ex.history, slug)
    last = next((j for j in jobs if j.state == "done" and j.summary and not j.again), None)
    training: dict[str, Any] | None = None
    try:
        from captain_claw.flight_deck.auth import get_db

        st = await usage_quota.training_status(get_db(), owner_id) if owner_id else None
        if st and not st.get("exempt") and not st.get("byok"):
            training = {"tokens": st.get("tokens"), "blocked": bool(st.get("blocked")), "resets_at": st.get("resets_at")}
    except Exception:
        training = None
    most = await limits(user)
    return {
        "loops": [x.view() for x in loops if not running or x.id != running.id],
        "running": running.view() if running else None,
        "rounds": [n for n in ROUNDS if n <= most["rounds"]],
        "limits": most,
        "per_question": ex.cost(1, ex.spent_per_question(jobs)),
        "seconds_per_question": seconds_per_question(jobs),
        "last_pct": (last.summary or {}).get("pct") if last else None,
        "training": training,
    }


class LoopBody(BaseModel):
    rounds: int = Field(5, ge=1, le=MAX_ROUNDS)
    count: int = Field(10, ge=1, le=ex.MAX_COUNT)
    teach: bool = True
    retest: str = Field("taught", max_length=10)
    target: int = Field(0, ge=0, le=100)
    focus: str = Field("", max_length=300)
    docs: list[str] = Field(default_factory=list, max_length=500)
    # Seconds its exams wait between the calls that write and grade (ap.PAUSES; not given: the model's own).
    pause: Literal[0, 1, 3, 5, 10, 20] | None = None


@router.post("/{slug}")
async def start(slug: str, body: LoopBody, user: dict = Depends(get_managed_user)) -> dict:
    """Start a loop in the background and return it; ``GET /{slug}/{id}`` follows it."""
    owner_id, entry, workspace = ex._place(slug, user)
    ex._refuse_if_busy(slug)
    if body.retest not in RETEST:
        raise HTTPException(400, "Asking again is off, the taught questions, or all of them.")
    if why := _too_large(body.rounds, body.count, await limits(user)):
        raise HTTPException(400, why)
    if await ap._training_spent(owner_id, slug):
        raise HTTPException(429, f"{await usage_quota.training_spent_lead(owner_id)}. Start the loop tomorrow.")
    reader = await ex._reader(owner_id, slug, entry)
    picked: list[str] = []
    if body.docs:
        _, _, docs = await ak._docs(workspace)
        files = {d.file for d in docs}
        picked = [f for f in dict.fromkeys(body.docs) if f in files]
        if not picked:
            raise HTTPException(400, "None of the documents picked are in its knowledge. Pick again.")
        if len(picked) == len(files):
            picked = []
    loop = LoopJob(id=secrets.token_hex(8), agent=slug, owner_id=owner_id, owner=ap.owner_key(owner_id),
                   agent_name=str(entry.get("name") or slug), rounds=body.rounds, count=body.count, teach=body.teach,
                   retest=body.retest, target=body.target, focus=body.focus.strip(), docs=picked, pause=body.pause,
                   model=str(reader.get("model") or ""))
    _RUNNING[slug] = loop
    save(loop)
    loop.task = asyncio.get_running_loop().create_task(usage_quota.as_training(slug, run_loop(loop, reader, workspace)))
    return loop.view()


@router.get("/{slug}/progress")
async def get_progress(slug: str, user: dict = Depends(get_managed_user)) -> dict:
    """The agent's exams over time — accuracy, loss and perplexity, by kind
    and by part read — the topics getting better or worse, and how much of
    its documents the exams have covered."""
    _, _, workspace = ex._place(slug, user)
    jobs = await asyncio.to_thread(ex.history, slug)
    entries = await asyncio.to_thread(progress.load, slug, jobs)
    try:
        srcs = await ex.sources(slug, workspace)
        sections = {progress.section_id(c) for s in srcs for c in ex.candidates(s)}
    except Exception:
        log.debug("exam progress: couldn't read its documents", agent=slug, exc_info=True)
        sections = None
    return await asyncio.to_thread(progress.report, entries, sections)


@router.delete("/{slug}/progress")
async def clear_progress(slug: str, user: dict = Depends(get_managed_user)) -> dict:
    """Start the curves over: the log is emptied (the exams stay, and no exam from before comes back into it)."""
    ex._place(slug, user)
    await asyncio.to_thread(progress.clear, slug)
    return {"ok": True}


@router.get("/{slug}/{loop_id}")
async def get_loop(slug: str, loop_id: str, user: dict = Depends(get_managed_user)) -> dict:
    ex._place(slug, user)
    return _loop(slug, loop_id).view()


@router.delete("/{slug}/{loop_id}")
async def stop_or_forget(slug: str, loop_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Stop the loop under way (what's done is kept: its exams, what it taught), or forget an earlier one."""
    ex._place(slug, user)
    loop = _loop(slug, loop_id)
    if _RUNNING.get(slug) is loop and loop.task is not None and not loop.task.done():
        loop.task.cancel()
        return {"ok": True, "stopped": True}
    (_folder(slug) / f"{loop.id}.json").unlink(missing_ok=True)
    return {"ok": True, "stopped": False}


@router.post("/{slug}/{loop_id}/continue")
async def resume(slug: str, loop_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Go on with a loop that stopped: the round it was in — its exam taken
    up where it stopped — then the rounds left."""
    owner_id, entry, workspace = ex._place(slug, user)
    ex._refuse_if_busy(slug)
    loop = _loop(slug, loop_id)
    if loop.state == "done":
        raise HTTPException(409, "That loop is done. Start a new one.")
    if why := _too_large(loop.rounds, loop.count, await limits(user)):
        raise HTTPException(400, why.replace("Pick fewer.", "Start a smaller one."))
    if await ap._training_spent(owner_id, slug):
        raise HTTPException(429, f"{await usage_quota.training_spent_lead(owner_id)}. Go on with the loop tomorrow.")
    reader = await ex._reader(owner_id, slug, entry)
    loop.state, loop.error, loop.finished, loop.owner_id = "running", "", None, owner_id
    loop.owner, loop.model = ap.owner_key(owner_id), str(reader.get("model") or loop.model)
    _RUNNING[slug] = loop
    save(loop)
    loop.task = asyncio.get_running_loop().create_task(usage_quota.as_training(slug, run_loop(loop, reader, workspace)))
    return loop.view()
