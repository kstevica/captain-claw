"""Lessons from served users' chats, for the agent's manager (P6 of
docs/serving-closed-agents-plan.md, §6.7).

A served user's process may draft a lesson from what its user wrote
(captain_claw/lesson_proposals.py) — only when the template turns that on,
never from a turn that used more than the web, the template's documents or
asking the user, and never with personal details. It comes here, not to the
user: the agent's manager decides, and an approved lesson reaches every user.

    POST /fd/serving/lessons/propose                a user's own process proposes one
    GET  /fd/serving/lessons                        the manager: each agent's waiting
                                                    proposals, just learned, and lessons
    POST /fd/serving/lessons/{agent}/{id}/approve   teach it (as edited, else as drafted)
    POST /fd/serving/lessons/{agent}/{id}/dismiss   not a lesson; one like it isn't kept again
    POST /fd/serving/lessons/{agent}/{id}/undo      its lesson goes; it waits again
    GET  /fd/serving/lessons/{agent}/export         the approved lessons, for the dev deck
                                                    (POST /fd/agent-lessons/<slug>/import)

What the manager sees of a proposal: the lesson, the user's words it came
from (email addresses, phone and other long numbers, web addresses masked),
how many users proposed it, and a short hash per user — never who they are,
their message, the agent's answer or their conversation.

Where it is kept, on the serving deck:

* proposals: ``<FD_DATA_DIR>/serving-lessons/<agent>/proposals.json`` — the
  deck's data, which no user's process can read;
* approved lessons: ``templates/<agent>/lessons/lessons.json``
  (serving_deck.lessons_file), beside the template's versions so they
  outlive a release. Every user's process reads it as it changes
  (captain_claw/lessons.py, after the template's own).

A manager is whoever has a link to the agent; each sees the proposals from
their own users. An approved lesson is the agent's, for every user.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from captain_claw import retrieval
from captain_claw import serving as agent_serving
from captain_claw.flight_deck import agent_lessons, serving_deck
from captain_claw.flight_deck.auth import get_current_user
from captain_claw.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/fd/serving/lessons", tags=["serving-lessons"])

TEXT_MAX = 400
QUOTE_MAX = 300
WAITING_MAX = 100          # an agent's proposals waiting at once; more aren't kept
USER_WAITING_MAX = 5       # proposals one user raised that wait at once
LEARNED_DAYS = 14          # how long an approved one shows under "just learned"
EXPORT_FORMAT = "captain-served-lessons"
EXPORT_MAX = 500           # lessons one export (or import) carries
BELL_REF = "serving_lessons"

_LOCK = asyncio.Lock()


def _srv():
    from captain_claw.flight_deck import server

    return server


def _db():
    from captain_claw.flight_deck.auth import get_db

    return get_db()


def _store(agent: str) -> Path:
    return _srv().DATA_DIR / "serving-lessons" / agent / "proposals.json"


def _clean(text: Any, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


def _same(a: str, b: str) -> bool:
    return _clean(a, TEXT_MAX).casefold() == _clean(b, TEXT_MAX).casefold() or retrieval.same_fact(a, b)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load(agent: str) -> list[dict]:
    try:
        data = json.loads(_store(agent).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [x for x in data if isinstance(x, dict) and x.get("id")] if isinstance(data, list) else []


def _save(agent: str, items: list[dict]) -> None:
    _write_json(_store(agent), items)


def approved(agent: str) -> list[dict]:
    """The lessons the agent's managers approved, as every user's process reads them."""
    try:
        data = json.loads(serving_deck.lessons_file(_srv().DATA_DIR, agent).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("lessons") if isinstance(data, dict) else None
    return [x for x in items or [] if isinstance(x, dict) and x.get("id") and str(x.get("text") or "").strip()]


def _write_approved(agent: str, lessons: list[dict]) -> None:
    _write_json(serving_deck.lessons_file(_srv().DATA_DIR, agent),
                {"version": 1, "updated": time.time(), "lessons": lessons})


def _template_lessons(folder: Path | None) -> list[dict]:
    """The lessons a template shipped with (its own ``lessons.json``)."""
    if folder is None:
        return []
    try:
        data = json.loads((folder / ".captain-claw" / agent_serving.LESSONS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("lessons") if isinstance(data, dict) else None
    return [x for x in items or [] if isinstance(x, dict) and str(x.get("text") or "").strip()]


def shown(item: dict) -> dict:
    """A proposal as its manager sees it."""
    keys = ("id", "kind", "text", "always", "quote", "user", "created", "state", "lesson", "settled")
    return {**{k: item.get(k) for k in keys}, "users": len(item.get("users") or [])}


# ── A user's process proposes ────────────────────────────────────────


class ProposeBody(BaseModel):
    kind: str = Field("rule", max_length=20)
    text: str = Field(..., max_length=2000)
    always: bool = False
    quote: str = Field("", max_length=1000)


async def _ring(manager: str, agent: str, text: str) -> None:
    """The manager's bell for a new proposal — unless one about this agent is unread."""
    try:
        rows = await _db().list_notifications_by_ref(manager, BELL_REF, [agent])
        if any(not r["read"] and not r["resolved"] for r in rows):
            return
        await _db().add_notification(manager, "info", f"Users of {agent} taught it something — approve it?"[:200],
                                     text[:300], ref_type=BELL_REF, ref_id=agent)
    except Exception:
        log.debug("serving lessons: bell failed", exc_info=True)


async def _settle_bell(manager: str, agent: str) -> None:
    if any(x.get("state") == "waiting" and x.get("manager") == manager for x in _load(agent)):
        return
    try:
        await _db().resolve_line_items(manager, BELL_REF, [agent])
    except Exception:
        log.debug("serving lessons: resolving the bell failed", exc_info=True)


def known(agent: str, folder: Path | None, kind: str, text: str) -> bool:
    """Whether the agent has this lesson: approved here, or in its template."""
    lid = agent_lessons.lesson_id(kind, text)
    return any(str(x.get("id") or "") == lid or _same(text, str(x.get("text") or ""))
               for x in (*approved(agent), *_template_lessons(folder)))


@router.post("/propose")
async def propose(body: ProposeBody, request: Request) -> dict:
    """A served user's own process proposes a lesson its user taught. ``kept``
    false (with ``why``) when it isn't: ``personal`` (it names a person's
    details), ``known``, ``dismissed`` or ``full``. One like a waiting one
    counts its user beside the first (``also``)."""
    from captain_claw.flight_deck.agent_identity import require_agent_caller

    if not serving_deck.active():
        raise HTTPException(404, serving_deck.NOT_SERVING)
    caller = require_agent_caller(request, what="lesson proposals")
    entry = _srv()._load_process_registry().get(caller.slug)
    if not serving_deck.is_serving_entry(entry) or not caller.owner or str(entry.get("owner") or "") != caller.owner:
        raise HTTPException(403, "Only a served user's own process proposes lessons here.")
    folder = serving_deck.template_folder(_srv().DATA_DIR, str(entry.get("template") or ""))
    if not serving_deck.lesson_proposals_on(serving_deck.template_serving(folder)):
        raise HTTPException(409, "This agent's template doesn't take lesson proposals.")
    agent = str((entry.get("serving") or {}).get("agent") or "")
    manager = serving_deck.manager_of(entry)
    if not serving_deck.valid_agent(agent) or not manager:
        raise HTTPException(409, "This process has no agent or manager on record.")
    kind = body.kind if body.kind in agent_lessons.KINDS else "rule"
    text = _clean(body.text, TEXT_MAX)
    if not text:
        raise HTTPException(400, "A proposal needs its lesson.")
    found = agent_serving.personal_details(text)
    if found:
        log.info("serving lessons: one not kept", agent=agent, why="personal")
        return {"ok": True, "kept": False, "why": "personal"}
    tag = serving_deck.user_tag(caller.owner)
    async with _LOCK:
        items = await asyncio.to_thread(_load, agent)
        why = "known" if await asyncio.to_thread(known, agent, folder, kind, text) else ""
        # One of this manager's own: another manager's users' proposals are theirs.
        like = next((x for x in items if x.get("manager") == manager and _same(text, str(x.get("text") or ""))),
                    None) if not why else None
        if like is not None and like.get("state") == "declined":
            why = "dismissed"
        elif like is not None and like.get("state") == "taken":
            why = "known"
        elif like is not None:   # waiting: one more user taught it
            if tag not in like.setdefault("users", []):
                like["users"].append(tag)
                await asyncio.to_thread(_save, agent, items)
            return {"ok": True, "kept": True, "id": like["id"], "also": True}
        waiting = [x for x in items if x.get("state") == "waiting"]
        if not why and (len(waiting) >= WAITING_MAX
                        or sum(1 for x in waiting if x.get("user") == tag) >= USER_WAITING_MAX):
            why = "full"
        if why:
            log.info("serving lessons: one not kept", agent=agent, why=why)
            return {"ok": True, "kept": False, "why": why}
        item = {"id": secrets.token_hex(6), "kind": kind, "text": text,
                "always": bool(body.always) and kind != "fact",
                "quote": _clean(agent_serving.mask_personal(body.quote), QUOTE_MAX),
                "user": tag, "users": [tag], "manager": manager, "created": time.time(), "state": "waiting"}
        await asyncio.to_thread(_save, agent, [item, *items])
    await _ring(manager, agent, text)
    log.info("serving lessons: one waits for the manager", agent=agent, kind=kind)
    return {"ok": True, "kept": True, "id": item["id"]}


# ── The manager reviews ──────────────────────────────────────────────


async def _agents_of(user: dict) -> list[str]:
    """The served agents *user* has a link to — theirs to review."""
    links = await _db().list_agent_links(str(user.get("id") or ""))
    out: list[str] = []
    for ln in links:
        agent = str(ln.get("agent_slug") or "")
        if serving_deck.valid_agent(agent) and agent not in out:
            out.append(agent)
    return out


async def _manages(user: dict, agent: str) -> str:
    """The caller's id when they manage *agent*; 404 otherwise."""
    if not serving_deck.active():
        raise HTTPException(404, serving_deck.NOT_SERVING)
    if serving_deck.is_serving_user(user) or agent not in await _agents_of(user):
        raise HTTPException(404, "No such agent of yours.")
    return str(user["id"])


async def _own(agent: str, manager: str, pid: str, state: str) -> dict:
    got = next((x for x in await asyncio.to_thread(_load, agent)
                if x["id"] == pid and x.get("manager") == manager), None)
    if got is None or got.get("state") != state:
        raise HTTPException(404, "That proposal isn't waiting any more." if state == "waiting"
                            else "That lesson isn't among those approved.")
    return got


async def _mark(agent: str, pid: str, **changes: Any) -> dict:
    items = await asyncio.to_thread(_load, agent)
    got = next((x for x in items if x["id"] == pid), None)
    if got is None:
        raise HTTPException(404, "That proposal is gone.")
    got.update(changes)
    await asyncio.to_thread(_save, agent, items)
    return got


@router.get("")
async def overview(user: dict = Depends(get_current_user)) -> dict:
    """Each served agent the caller manages: their users' waiting proposals,
    those approved lately, and the agent's approved lessons."""
    if not serving_deck.active():
        raise HTTPException(404, serving_deck.NOT_SERVING)
    if serving_deck.is_serving_user(user):
        raise HTTPException(404, "No such agent of yours.")
    me, now = str(user["id"]), time.time()
    out = []
    for agent in await _agents_of(user):
        items = [x for x in await asyncio.to_thread(_load, agent) if x.get("manager") == me]
        out.append({
            "agent": agent,
            "waiting": [shown(x) for x in items if x.get("state") == "waiting"],
            "learned": [shown(x) for x in items if x.get("state") == "taken"
                        and float(x.get("settled") or 0) >= now - LEARNED_DAYS * 86400],
            "lessons": await asyncio.to_thread(approved, agent),
        })
    return {"agents": out, "waiting": sum(len(a["waiting"]) for a in out)}


class ApproveBody(BaseModel):
    kind: str | None = Field(None, max_length=20)
    text: str | None = Field(None, max_length=2000)
    always: bool | None = None


@router.post("/{agent}/{pid}/approve")
async def approve(agent: str, pid: str, body: ApproveBody = Body(default=ApproveBody()),
                  user: dict = Depends(get_current_user)) -> dict:
    """Teach it — as the manager edited it, else as drafted. Every user's
    agent has it from its next message."""
    me = await _manages(user, agent)
    async with _LOCK:
        s = await _own(agent, me, pid, "waiting")
        kind = body.kind or str(s.get("kind") or "rule")
        if kind not in agent_lessons.KINDS:
            raise HTTPException(400, "A lesson is a rule, something to ask first, or a fact.")
        text = _clean(body.text if body.text is not None else s.get("text"), TEXT_MAX)
        if not text:
            raise HTTPException(400, "Write the lesson first.")
        always = bool(body.always if body.always is not None else s.get("always")) and kind != "fact"
        lesson = agent_lessons._lesson(kind, text, always=always, taught_by="served", added=time.time())
        if lesson is None:
            raise HTTPException(400, "Write the lesson first.")
        lessons = await asyncio.to_thread(approved, agent)
        if not any(x["id"] == lesson["id"] for x in lessons):
            await asyncio.to_thread(_write_approved, agent, [*lessons, lesson])
        got = await _mark(agent, pid, state="taken", kind=kind, text=text, always=always,
                          lesson=lesson["id"], settled=time.time())
    await _settle_bell(me, agent)
    log.info("serving lessons: approved", agent=agent, kind=kind)
    return {"lesson": lesson, "proposal": shown(got)}


@router.post("/{agent}/{pid}/dismiss")
async def dismiss(agent: str, pid: str, user: dict = Depends(get_current_user)) -> dict:
    """Not a lesson. One like it isn't kept again."""
    me = await _manages(user, agent)
    async with _LOCK:
        await _own(agent, me, pid, "waiting")
        got = await _mark(agent, pid, state="declined", settled=time.time())
    await _settle_bell(me, agent)
    return {"proposal": shown(got)}


@router.post("/{agent}/{pid}/undo")
async def undo(agent: str, pid: str, user: dict = Depends(get_current_user)) -> dict:
    """An approved one was a mistake: its lesson leaves every user's agent,
    and the proposal waits again."""
    me = await _manages(user, agent)
    async with _LOCK:
        s = await _own(agent, me, pid, "taken")
        lessons = await asyncio.to_thread(approved, agent)
        kept = [x for x in lessons if x["id"] != str(s.get("lesson") or "")]
        if len(kept) != len(lessons):
            await asyncio.to_thread(_write_approved, agent, kept)
        got = await _mark(agent, pid, state="waiting", lesson="", settled=0)
    return {"proposal": shown(got)}


@router.get("/{agent}/export")
async def export(agent: str, user: dict = Depends(get_current_user)) -> JSONResponse:
    """The agent's approved lessons as a file for its dev deck, which
    imports them (``POST /fd/agent-lessons/<slug>/import``): the next release
    then carries them."""
    await _manages(user, agent)
    lessons = (await asyncio.to_thread(approved, agent))[:EXPORT_MAX]
    data = {
        "format": EXPORT_FORMAT, "version": 1, "agent": agent,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "lessons": [{"kind": x.get("kind"), "text": x.get("text"), "always": bool(x.get("always")),
                     "added": x.get("added")} for x in lessons],
    }
    return JSONResponse(data, headers={"Content-Disposition": f'attachment; filename="{agent}-lessons.json"',
                                       "Cache-Control": "no-store"})


def importable(data: Any) -> list[dict]:
    """The lessons an export file carries, cleaned; ValueError when it isn't one."""
    if not isinstance(data, dict) or data.get("format") != EXPORT_FORMAT or not isinstance(data.get("lessons"), list):
        raise ValueError("That isn't a file of lessons exported from a serving deck.")
    if len(data["lessons"]) > EXPORT_MAX:
        raise ValueError(f"A file of lessons carries at most {EXPORT_MAX}.")
    out = []
    for x in data["lessons"]:
        if not isinstance(x, dict) or x.get("kind") not in agent_lessons.KINDS:
            continue
        text = _clean(x.get("text"), TEXT_MAX)
        if text:
            out.append({"kind": x["kind"], "text": text, "always": x.get("always") is True and x["kind"] != "fact"})
    return out
