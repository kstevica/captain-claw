"""A public agent's visitor's scheduled tasks.

A visitor asks the agent to do something later or again ("every morning at 8,
send me the day's tide times"); the agent sets it up with its
``visitor_schedule`` tool, on the visitor's turn, through the turn's grant.
Each task is a job in Flight Deck's own scheduler (fd_scheduler: its run
history, quiet hours, the agent woken ahead of time), with
``delivery_kind = "visitor"`` and the guest as its owner, so no person on the
deck ever lists it.

When it fires, it runs as the visitor's page with nobody at it
(:func:`run_as_visitor`): a visitor socket opened by Flight Deck itself that
says the task's message in the chat it was set up from, listens to the agent
until that turn ends, and leaves. Everything a typed message goes through
applies: the code still active and unexpired, the page on and not paused, the
visitor's daily messages, the line, the per-turn grant, the visitor's memory.
The agent sends the turn to every page the visitor has open in that chat, so
one open there sees it live; otherwise it's there the next time they come.

Bounds: :data:`MAX_PER_VISITOR` tasks, repeating no more often than hourly; a
revoked or expired code, or a page that's gone, stops them; a visitor who
hasn't opened the page for the deck's idle-pause days (idle_pause) has theirs
paused; the owner can turn scheduling off for the page (setting
``schedules``).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from captain_claw.logging import get_logger

log = get_logger(__name__)

KIND = "visitor"  # fd_scheduler.VISITOR_KIND
# The agent names a task by its id; "job_" and a few characters more at least.
HANDLE_MIN = 8
MAX_PER_VISITOR = 5
MIN_INTERVAL_S = 3600
NAME_MAX = 80
PROMPT_MAX = 2000
# The time zone a visitor's page reports (the guest's own settings).
TZ_SETTING = "fd:visitor-tz"
# How long one run may take: a place in the line, then the agent's turn.
RUN_TIMEOUT_S = 900.0
# The lane busy with the visitor's own turn: try again this often, this long.
BUSY_RETRY_S = 60.0
BUSY_TRIES = 8

# The visitor socket's refusals a run reads (usage_quota, public_line).
QUOTA = "quota_exceeded"
LINE_FULL = "line_full"

# The message a run says in the visitor's chat: its first line marks it (the
# page shows it as a scheduled task; the agent's mode note explains it).
MARK = "⏰ Scheduled task: "

OFF_DETAIL = "This page's owner hasn't turned on scheduled tasks for visitors."
TOO_MANY = (f"This visitor already has {MAX_PER_VISITOR} scheduled tasks: delete one first "
            "(they can, on the page's side panel, or ask you).")
TOO_OFTEN = "A task can repeat at most once an hour."
NOT_YOURS = "No such scheduled task."
PAST = "That time has already passed."

_UNIT_S = {"m": 60, "h": 3600, "d": 86400}
_NAME_CLEAN = re.compile(r"\s+")


class ScheduleRefused(ValueError):  # noqa: N818 — reads as the condition
    """A task the visitor can't have, with the reason in plain words."""


def _store():
    from captain_claw.flight_deck import fd_scheduler

    return fd_scheduler.get_store()


def allowed(row: dict | None) -> bool:
    """The page lets its visitors schedule (on unless its owner turned it off)."""
    from captain_claw.flight_deck.public_agents import load_settings

    return bool(row) and load_settings(row.get("settings")).get("schedules", True) is not False


def clean_tz(value: object) -> str:
    name = str(value or "").strip()
    if not name or len(name) > 64:
        return ""
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ""
    return name


async def visitor_tz(db, guest_id: str) -> str:
    try:
        return clean_tz(await db.get_setting(guest_id, TZ_SETTING))
    except Exception:  # noqa: BLE001
        return ""


async def remember_tz(db, guest_id: str, tz: object) -> None:
    """The zone the visitor's page is in, for the times they give the agent."""
    name = clean_tz(tz)
    if not name or name == await visitor_tz(db, guest_id):
        return
    try:
        await db.set_settings(guest_id, {TZ_SETTING: name})
    except Exception:  # noqa: BLE001 — times then read in the deck's zone
        log.debug("Visitor time zone not kept", exc_info=True)


def check_schedule(schedule: str, tz: str) -> str:
    """The schedule, cleaned, in the deck's syntax; ScheduleRefused when it's
    malformed, repeats more often than hourly, or is a time already past."""
    from captain_claw.flight_deck import fd_scheduler as fs

    s = _NAME_CLEAN.sub(" ", str(schedule or "").strip())
    try:
        fs.validate_schedule(s, tz)
        nxt = fs.compute_next_run(s, tz=tz)
    except fs.ScheduleError as exc:
        raise ScheduleRefused(str(exc)) from None
    m = re.fullmatch(r"every\s+(\d+)\s*([mhd])", s.lower())
    if m and int(m.group(1)) * _UNIT_S[m.group(2)] < MIN_INTERVAL_S:
        raise ScheduleRefused(TOO_OFTEN)
    if fs.is_one_shot(s) and (nxt is None or nxt < time.time() - 60):
        raise ScheduleRefused(PAST)
    return s


def _delivery(job: dict) -> dict:
    try:
        d = json.loads(job.get("delivery") or "{}")
    except ValueError:
        d = {}
    return d if isinstance(d, dict) else {}


def mine(guest_id: str) -> list[dict]:
    """The visitor's own tasks: the only list that holds a visitor's task."""
    if not guest_id:
        return []
    return [j for j in _store().list(owner_id=guest_id, visitors=True) if j.get("delivery_kind") == KIND]


def find(guest_id: str, job_id: str) -> dict:
    """The visitor's task by its id; another's — a visitor's or a deck
    user's — is "not yours", the same as none."""
    job = _store().get(str(job_id or ""))
    if job is None or not guest_id or job.get("delivery_kind") != KIND or job.get("owner_id") != guest_id:
        raise ScheduleRefused(NOT_YOURS)
    return job


def find_by_handle(guest_id: str, wanted: str) -> dict:
    """The visitor's task by the id the agent was shown (its start will do,
    when it's long enough to be that one), among theirs only."""
    wanted = str(wanted or "").strip().strip("[]").lower()
    hits = [j for j in mine(guest_id) if len(wanted) >= HANDLE_MIN and j["id"].lower().startswith(wanted)]
    if len(hits) != 1:
        raise ScheduleRefused(NOT_YOURS)
    return hits[0]


async def create(db, *, guest_id: str, ref: str, lane: str, code_id: str, agent_slug: str,
                 name: str, prompt: str, schedule: str, tz: str = "") -> dict:
    """A new task for the visitor, in the chat (``ref``, ``lane``) it was set up from."""
    row = await db.get_public_agent(ref)
    if not allowed(row):
        raise ScheduleRefused(OFF_DETAIL)
    if len(mine(guest_id)) >= MAX_PER_VISITOR:
        raise ScheduleRefused(TOO_MANY)
    text = str(prompt or "").strip()
    if not text:
        raise ScheduleRefused("Say what the task should do (its message).")
    if len(text) > PROMPT_MAX:
        raise ScheduleRefused(f"A task's message has at most {PROMPT_MAX} characters.")
    title = _NAME_CLEAN.sub(" ", str(name or "").strip())[:NAME_MAX] or text.splitlines()[0][:NAME_MAX]
    zone = clean_tz(tz) or await visitor_tz(db, guest_id)
    cleaned = check_schedule(schedule, zone)
    return _store().create(
        owner_id=guest_id, prompt_author="agent", name=title, schedule=cleaned, tz=zone,
        agent_slug=agent_slug, prompt=text, delivery_kind=KIND, delivery_target=ref,
        delivery=json.dumps({"ref": ref, "lane": lane, "code": code_id}),
    )


def set_enabled(guest_id: str, job_id: str, on: bool) -> dict:
    job = find(guest_id, job_id)
    return _store().update(job["id"], enabled=on) or job


def delete(guest_id: str, job_id: str) -> None:
    _store().delete(find(guest_id, job_id)["id"])


def delete_all(guest_id: str) -> int:
    """A guest who's gone (their code deleted): their tasks go with them."""
    n = 0
    for job in mine(guest_id):
        n += int(_store().delete(job["id"]))
    return n


# ── What the visitor and the agent see ────────────────────────────────────

_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_SHORT = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def when(schedule: str) -> str:
    """The schedule in plain words ("Every day at 08:00")."""
    s = str(schedule or "").strip()
    low = s.lower()
    if m := re.fullmatch(r"every\s+(\d+)\s*([mhd])", low):
        n, unit = int(m.group(1)), {"m": "minute", "h": "hour", "d": "day"}[m.group(2)]
        return f"Every {unit}" if n == 1 else f"Every {n} {unit}s"
    if m := re.fullmatch(r"daily\s+(\d{1,2}):(\d{2})", low):
        return f"Every day at {int(m.group(1)):02d}:{m.group(2)}"
    if m := re.fullmatch(r"weekdays\s+(\d{1,2}):(\d{2})", low):
        return f"Weekdays at {int(m.group(1)):02d}:{m.group(2)}"
    if m := re.fullmatch(r"weekly\s+([a-z][a-z,\s]*?)\s+(\d{1,2}):(\d{2})", low):
        days = [_DAYS[_SHORT[d[:3]]] + "s" for d in re.split(r"[,\s]+", m.group(1))
                if d[:3] in _SHORT]
        listed = ", ".join(days[:-1]) + (" and " if len(days) > 1 else "") + days[-1] if days else ""
        return f"{listed} at {int(m.group(2)):02d}:{m.group(3)}"
    if low.startswith(("once ", "in ")):
        return "Once"
    return s


def _outcome(status: str) -> str:
    """A run's status as the visitor reads it: ok, failed, skipped or ''."""
    st = str(status or "")
    if not st:
        return ""
    if st.startswith("skipped"):
        return "skipped"
    if st.startswith(("error", "partial")):
        return "failed"
    return "ok"


def _iso(epoch: Any) -> str:
    try:
        return datetime.fromtimestamp(float(epoch), UTC).isoformat() if epoch else ""
    except (TypeError, ValueError, OSError):
        return ""


def view(job: dict, titles: dict[str, str] | None = None) -> dict:
    """A task as the visitor's page shows it (nothing of the deck's)."""
    d = _delivery(job)
    return {
        "id": job["id"], "name": job.get("name") or "", "prompt": job.get("prompt") or "",
        "schedule": job.get("schedule") or "", "when": when(job.get("schedule") or ""),
        "tz": job.get("tz") or "", "on": bool(job.get("enabled")),
        "next": _iso(job.get("next_run_at")), "last": _iso(job.get("last_run_at")),
        "outcome": _outcome(job.get("last_status") or ""),
        "note": _status_note(job.get("last_status") or ""),
        "agent": (titles or {}).get(str(d.get("ref") or ""), ""), "ref": str(d.get("ref") or ""),
        "lane": str(d.get("lane") or "A"),
    }


def _status_note(status: str) -> str:
    st = str(status or "")
    return {
        "skipped:quiet": "Waited for the deck's quiet hours to end.",
        "skipped:limit": "Skipped: today's messages were used up.",
        "skipped:busy": "Skipped: the chat was busy.",
        "skipped:away": "Paused: you haven't opened the page for a while.",
        "skipped:off": "Skipped: scheduled tasks are off on this page.",
        "skipped:paused": "Skipped: the agent was taking a break.",
        "skipped:agent-off": "Skipped: the agent was off.",
    }.get(st, "Stopped: the code no longer works." if st.startswith("skipped:code") else
          ("It didn't finish." if st.startswith("error") else ""))


def agent_view(job: dict) -> str:
    nxt = _iso(job.get("next_run_at"))
    state = "on" if job.get("enabled") else "paused"
    return (f"- [{job['id']}] {job.get('name') or ''} — {when(job.get('schedule') or '')}"
            f" ({job.get('schedule')}{', ' + job['tz'] if job.get('tz') else ''}), {state}"
            + (f", next {nxt}" if nxt and job.get("enabled") else "")
            + f": {str(job.get('prompt') or '')[:200]}")


# ── A run ─────────────────────────────────────────────────────────────────


class _Unattended:
    """The visitor's page with nobody at it: says one message, follows the
    agent's frames until that turn ends, then leaves (the browser side of a
    member socket, agent_sharing_routes._MemberConn.ws)."""

    def __init__(self, content: str):
        self.content = content
        self.said = False
        self.busy = False
        self.over = asyncio.Event()
        self.reply = ""
        self.problem = ""
        self.closed_code: int | None = None

    async def receive(self) -> dict:
        if not self.said:
            if self.busy:  # the visitor's own turn holds the chat: another time
                self.problem = "busy"
                return {"type": "websocket.disconnect"}
            self.said = True
            return {"type": "websocket.receive", "text": json.dumps({"type": "chat", "content": self.content})}
        await self.over.wait()
        return {"type": "websocket.disconnect"}

    async def send_text(self, text: str) -> None:
        try:
            frame = json.loads(text)
        except ValueError:
            return
        if not isinstance(frame, dict):
            return
        kind = frame.get("type")
        if kind == "welcome":
            self.busy = frame.get("busy") is True
        elif kind == "chat_message" and frame.get("role") == "assistant" and not frame.get("replay") \
                and not frame.get("automation_lane"):
            text_ = str(frame.get("content") or "").strip()
            if text_:
                self.reply = text_
        elif kind == "error" and self.said:
            self.problem = str(frame.get("code") or frame.get("message") or "refused")
        elif kind == "status" and frame.get("turn_end") and self.said:
            self.over.set()
        elif kind == "fd_close":
            self.closed_code = int(frame.get("code") or 0) or None
            self.over.set()

    async def close(self, code: int | None = None, reason: str = "") -> None:
        if self.closed_code is None:
            self.closed_code = code
        self.over.set()


async def run_as_visitor(db, guest: dict, ref: str, code: dict, lane: str, content: str,
                         *, timeout: float = RUN_TIMEOUT_S) -> _Unattended:
    """Say *content* as the visitor in their chat on *ref*'s *lane*, through
    the visitor socket's every check, and wait for the agent's turn to end."""
    from captain_claw.flight_deck import agent_sharing_routes as member_routes
    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck import visitor_memory as vm
    from captain_claw.flight_deck.public_agent_routes import guest_profile

    page = _Unattended(content)
    conn = member_routes._MemberConn(page)  # type: ignore[arg-type]
    conn.public = True
    conn.speaker_name = pa.guest_display_name(guest)
    conn.profile = guest_profile(conn.speaker_name)
    conn.jwt_exp = int(time.time() + timeout + 60)
    sub, cid = str(guest["id"]), str(code["id"])
    conn.reauth = lambda _value: None

    async def recheck() -> tuple[int, str] | None:
        row = await db.get_public_agent(ref)
        try:
            await pa.recheck_guest(db, str((row or {}).get("slug") or ""), ref, cid, sub)
        except pa.GuestRefused as exc:
            return 4403, exc.reason
        return None

    conn.recheck = recheck
    # Its reply's notification, when no page of theirs shows it (visitor_push).
    first = content.split("\n", 1)[0]
    if first.startswith(MARK):
        conn.push_title = "⏰ " + first[len(MARK):].strip()
    vm.attach(sub, conn)
    try:
        conn.notes = await vm.prompt_block(db, sub)
        await asyncio.wait_for(member_routes.serve_member_socket(conn, db, guest, ref, lane), timeout)
    except TimeoutError:
        page.problem = page.problem or "timeout"
        await conn.close(4502, "The scheduled task took too long")
    finally:
        vm.detach(sub, conn)
    return page


async def _stop(job: dict, status: str) -> tuple[str, str]:
    """A task that can't run again (its code or page is gone): paused."""
    _store().update(job["id"], enabled=False)
    return status, ""


async def _to_telegram(db, ref: str, code_id: str, title: str, reply: str) -> None:
    """A run's reply to the visitor's Telegram, when they use the page's own
    bot (public_telegram). Best effort: never raises."""
    try:
        from captain_claw.flight_deck import public_telegram

        await public_telegram.deliver(db, ref, code_id, reply, title=title)
    except Exception as exc:  # noqa: BLE001
        log.info("Scheduled reply not sent to Telegram", error=type(exc).__name__)


async def execute(job: dict, *, force: bool = False) -> tuple[str, str]:
    """One run of a visitor's task (fd_scheduler.execute_job): ``(status, reply)``."""
    from captain_claw.flight_deck import idle_pause
    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck.auth import get_db

    db = get_db()
    d = _delivery(job)
    ref, lane, cid = str(d.get("ref") or ""), str(d.get("lane") or "A"), str(d.get("code") or "")
    guest_id = str(job.get("owner_id") or "")
    if not pa.public_active():
        return "skipped:off", ""
    row = await db.get_public_agent(ref)
    if row is None or not row.get("enabled"):
        return await _stop(job, "skipped:code-page-gone")
    if not allowed(row):
        return "skipped:off", ""
    try:
        await pa.recheck_guest(db, str(row.get("slug") or ""), ref, cid, guest_id)
    except pa.GuestRefused as exc:
        if exc.code == "paused":
            return "skipped:paused", ""
        return await _stop(job, f"skipped:code-{exc.code}")
    code = await db.get_public_code(cid)
    guest = await db.get_user_by_id(guest_id)
    if code is None or guest is None:
        return await _stop(job, "skipped:code-gone")
    days = await idle_pause.pause_days()
    seen = idle_pause._epoch(code.get("last_seen_at") or code.get("created_at"))
    if not force and days > 0 and seen and time.time() - seen > days * 86400:
        return await _stop(job, "skipped:away")

    content = f"{MARK}{job.get('name') or 'Scheduled task'}\n\n{job.get('prompt') or ''}"
    for attempt in range(BUSY_TRIES):
        page = await run_as_visitor(db, guest, ref, code, lane, content)
        if page.problem not in ("busy", LINE_FULL):
            break
        if attempt + 1 < BUSY_TRIES:
            await asyncio.sleep(BUSY_RETRY_S)
    if page.problem in ("busy", LINE_FULL):
        return "skipped:busy", ""
    if not page.said:  # Flight Deck closed the visit before the message went
        if page.closed_code == 4409:
            return "skipped:agent-off", ""
        return f"error:closed-{page.closed_code or 'early'}", ""
    if page.problem == QUOTA:
        return "skipped:limit", ""
    if page.reply:
        # The reply is in their chat; the deck keeps none of it. A visitor
        # who talks to the page's own Telegram bot gets it there too.
        await _to_telegram(db, ref, cid, str(job.get("name") or ""), page.reply)
        return "ok", ""
    if page.problem:
        return f"error:{page.problem}", ""
    return "error:no-reply", ""


# ── The agent, on a visitor's turn (its visitor_schedule tool) ────────────

from fastapi import APIRouter, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

agent_router = APIRouter(prefix="/fd/visitor-schedules", tags=["visitor-schedules"])
AGENT_PATH = "/fd/visitor-schedules/agent"
# The agent route a visitor's turn reaches with its grant
# (speaker_grants.GRANT_AWARE_PATHS and GUEST_GRANT_PATHS).
GRANT_AWARE = frozenset({AGENT_PATH})
NOT_A_VISITOR = "Only on a visitor's turn on a public page."


class AgentScheduleBody(BaseModel):
    action: str = Field("list", max_length=20)
    name: str = Field("", max_length=400)
    message: str = Field("", max_length=8000)
    schedule: str = Field("", max_length=200)
    timezone: str = Field("", max_length=80)
    id: str = Field("", max_length=40)


@agent_router.post("/agent")
async def agent_schedules(body: AgentScheduleBody, request: Request) -> dict:
    """The visitor whose turn it is (its grant says who): list their tasks,
    set one up in this chat, pause, resume or delete one."""
    from captain_claw.flight_deck import speaker_grants
    from captain_claw.flight_deck.auth import get_db

    member = await speaker_grants.acting_member(request)
    if member is None or not member.public:
        raise HTTPException(403, NOT_A_VISITOR)
    db = get_db()
    guest = member.user_id
    action = body.action.strip().lower()
    try:
        if action == "list":
            return {"tasks": [agent_view(j) for j in mine(guest)], "max": MAX_PER_VISITOR,
                    "tz": await visitor_tz(db, guest),
                    "allowed": allowed(await db.get_public_agent(member.agent_ref))}
        if action == "create":
            code = await db.get_public_code_for_user(guest)
            if code is None:
                raise ScheduleRefused(NOT_A_VISITOR)
            job = await create(db, guest_id=guest, ref=member.agent_ref, lane=member.lane or "A",
                               code_id=str(code["id"]), agent_slug=member.slug, name=body.name,
                               prompt=body.message, schedule=body.schedule, tz=body.timezone)
            log.info("A visitor's task was set up", agent=member.slug, schedule=job["schedule"])
            return {"task": agent_view(job)}
        if action in ("pause", "resume"):
            job = find_by_handle(guest, body.id)
            return {"task": agent_view(set_enabled(guest, job["id"], action == "resume"))}
        if action == "delete":
            job = find_by_handle(guest, body.id)
            delete(guest, job["id"])
            return {"deleted": job["id"]}
    except ScheduleRefused as exc:
        raise HTTPException(422, str(exc)) from None
    raise HTTPException(400, "action is one of create, list, pause, resume, delete")
