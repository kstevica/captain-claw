"""Start an agent's knowledge over — the Reset in its Onboarding's Materials.

Until now the only way to take away what setups gave an agent was to set it
up again with Replace, which needs new documents to read. ``POST
/fd/agent-preset/reset/{slug}`` takes it away with nothing put in its place:

- always, what setups gave it: its documents (knowledge/, and their index),
  the spreadsheets' datastore tables, its skills, and the rules, when-to-ask,
  facts, templates and glossary read from them — as a Replace with nothing
  (agent_preset.seed);
- with ``lessons``, what it was taught since: by its owner, a chat, a
  practice task or an exam (earlier exams' "taught" marks go with them, so
  an answer can be taught again);
- with ``exams``, its exams, exam loops and the curves over them.

What stays, as for a Replace: an admin's base, when the agent's own user
resets it (an admin acting for them takes the base too); practice tasks;
lessons waiting to be suggested; the agent's conversations and memory. A
running agent needs no restart: its instructions' block is written again,
its tables are dropped, and it is asked to index its (now empty) knowledge.
Refused while an exam or an exam loop is under way.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from captain_claw.flight_deck import agent_exam as ex
from captain_claw.flight_deck import agent_exam_loop as exam_loop
from captain_claw.flight_deck import agent_exam_progress as progress
from captain_claw.flight_deck import agent_knowledge as ak
from captain_claw.flight_deck import agent_lessons
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck.auth import get_managed_user
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/agent-preset", tags=["agent-preset"])

_COUNTED = ("documents", "tables", "skills", "rules", "facts", "glossary", "templates", "lessons", "exams")


class ResetBody(BaseModel):
    lessons: bool = False     # also what it was taught since its setups
    exams: bool = False       # also its exams, loops and curves


def counts(record: dict, exams: int) -> dict[str, int]:
    """What an agent has, as the reset's dialog and its result say it: a
    setup's rules and when-to-ask together, its facts, and the lessons
    taught since (everything nobody's setup wrote)."""
    lessons = agent_lessons.from_record(record)

    def from_setup(x: dict) -> bool:
        return x.get("taught_by") in (None, "", "setup")

    return {
        "documents": len([k for k in record.get("knowledge") or [] if isinstance(k, dict)]),
        "tables": len([t for t in record.get("tables") or [] if isinstance(t, dict)]),
        "skills": len([n for n in record.get("skills") or [] if isinstance(n, str)]),
        "rules": sum(1 for x in lessons if x["kind"] != "fact" and from_setup(x)),
        "facts": sum(1 for x in lessons if x["kind"] == "fact" and from_setup(x)),
        "glossary": len(record.get("glossary") or []),
        "templates": len(record.get("templates") or []),
        "lessons": sum(1 for x in lessons if not from_setup(x)),
        "exams": exams,
    }


def _exam_files(slug: str) -> list[Path]:
    folder = ex._folder(slug)
    return [*folder.glob("*.json"), *(folder / "loops").glob("*.json")] if folder.is_dir() else []


def forget_taught(agent_dir: Path, workspace: Path, keep_base: bool) -> dict:
    """Take away every lesson taught since the agent's setups (all but the
    base, with *keep_base*): the blocks its instructions now end with
    (agent_preset.rewrite_lessons)."""
    record = ap.read_record(agent_dir)

    def stays(i: object) -> bool:
        return keep_base and isinstance(i, dict) and i.get("layer") == "base"

    record = {**record, **{g: [i for i in record.get(g) or [] if stays(i)] for g in ("rules", "escalation", "lessons")}}
    return ap.rewrite_lessons(agent_dir, workspace, record)


def forget_exams(slug: str) -> int:
    """Take away the agent's exams, its loops and the curves over them; how many exams went."""
    gone = len(ex.history(slug))
    for path in _exam_files(slug):
        path.unlink(missing_ok=True)
    progress.clear(slug)
    return gone


def untaught(slug: str) -> None:
    """Its lessons are gone and its exams stay: no answer of theirs is "taught" any more."""
    for job in ex.history(slug):
        if any(q.get("taught") for q in job.questions):
            for q in job.questions:
                q.pop("taught", None)
            ex.save(job)
    progress.untaught(slug)


def _busy(slug: str) -> str:
    if ex._RUNNING.get(slug) is not None or exam_loop._RUNNING.get(slug) is not None:
        return "An exam is under way for this agent: stop it first, then reset."
    return ""


@router.get("/reset/{slug}")
async def what_goes(slug: str, user: dict = Depends(get_managed_user)) -> dict:
    """What a reset would take from one of the caller's agents — for its dialog."""
    _, agent_dir, workspace = ak._place(slug, user)
    record = await asyncio.to_thread(ap.earlier_setup, agent_dir, workspace)
    exams = len(await asyncio.to_thread(ex.history, slug))
    return {"has": counts(record, exams), "busy": _busy(slug)}


@router.post("/reset/{slug}")
async def reset(slug: str, body: ResetBody, request: Request, user: dict = Depends(get_managed_user)) -> dict:
    """Take away what setups gave one of the caller's agents — and, when
    asked, what it was taught and its exams. Returns what it had and has now
    (``had``, ``has``) and, as Apply does, its instructions for the chat."""
    owner_id = ap._owner(user)
    entry, agent_dir, workspace = ak._place(slug, user)
    busy = _busy(slug)
    if busy:
        raise HTTPException(409, busy)
    layer, keep_base = agent_lessons.teaching(request, user) if ap._auth_enabled() else ("", False)
    before = await asyncio.to_thread(ap.earlier_setup, agent_dir, workspace)
    had = counts(before, len(await asyncio.to_thread(ex.history, slug)))
    try:
        done = await asyncio.to_thread(ap.seed, agent_dir, workspace, owner_id, {}, "replace", layer, keep_base)
        if body.lessons:
            done.update(await asyncio.to_thread(forget_taught, agent_dir, workspace, keep_base))
            if not body.exams:
                await asyncio.to_thread(untaught, slug)
        if body.exams:
            await asyncio.to_thread(forget_exams, slug)
    except Exception:
        log.warning("agent reset: could not reset the agent's knowledge", agent=slug, exc_info=True)
        raise HTTPException(500, "The agent's knowledge couldn't be reset.")
    ak._TOOLS.pop(str(workspace), None)
    # Its documents are gone: a running agent's index is told now, not at its next search.
    done["knowledge"] = done["knowledge"] or bool(had["documents"])
    stored, instructions, running = await ap.deliver(slug, entry, owner_id, agent_dir, done)
    record = await asyncio.to_thread(ap.read_record, agent_dir)
    has = counts(record, len(await asyncio.to_thread(ex.history, slug)))
    log.info("agent reset: done", agent=slug, with_lessons=body.lessons, with_exams=body.exams,
             gone={k: had[k] - has[k] for k in _COUNTED if had[k] != has[k]})
    return {
        "ok": True,
        "had": had,
        "has": has,
        "stored": stored,
        "instructions": instructions,
        "block": done["block"] and f"{ap._BLOCK_OPEN}\n{done['block']}\n{ap._BLOCK_CLOSE}",
        "running": running,
    }
