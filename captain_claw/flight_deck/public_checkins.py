"""Check-ins: a public agent writes to a visitor first, now and then.

When a page's owner turns them on (page setting ``checkins``, off by default),
Flight Deck looks every :data:`LOOP_S` at the visitors it can reach right now
and, for each one that every rule lets through, asks the agent — on the
agent's own model, as that visitor's turn — whether it has ONE short thing
worth sending them: a quick question it still needs answered, or a small
finding it checked, drawn from their recent chat or from something left open
in their earlier conversations. Nothing worth saying is the usual answer, and
then nothing happens.

Who can be reached (:func:`reachable`): a visitor whose page or chat bubble
is open on this agent, one with notifications on a device for it (visitor_push:
a home-screen app on iPhone, any browser elsewhere), or one whose Telegram
speaks as them on the page's own bot (public_telegram). Nobody else is asked
about.

The rules (:func:`decide`), each a silence:

* the page's check-ins on, and the visitor hasn't turned them off (the page's
  menu, or /quiet on Telegram);
* at most one per visitor every ``every_hours`` (owner's, never under
  public_agents.CHECKINS_MIN_HOURS);
* the visitor answered the last one (wrote since); and wrote since the last
  check at all — one look per stretch of their activity;
* not mid-conversation (their last message :data:`IDLE_BEFORE_S` ago at
  least), nor a conversation gone cold (:data:`MAX_AGE_S`);
* not in quiet hours (:data:`QUIET_START`–:data:`QUIET_END`) in their time zone
  (the page's, fd:visitor-tz), or the deck's when theirs isn't known;
* their code, the agent's caps, its owner's visitor pot and the deck breaker
  not spent (usage_quota.admit_checkin). What the check spends is theirs
  and the pot's, as their own turn; a check-in that goes out counts as one of
  their messages, a silent one as none.

The check runs through the visitor's own member socket (agent_sharing_routes,
as their scheduled tasks do): the line, the per-turn grant, the page's
pause, hold and take-down, the code's re-checks. Flight Deck signs it as a
check-in, and the agent (captain_claw/checkin_turn.py) runs it apart from their
chat, reading only their own conversations, keeping nothing. Its answer is
kept only as ``QUESTION: …`` or ``FINDING: …``, short, and no filler
(:func:`parse_answer`); then it goes into their chat A as the agent's message
(the agent's ``/api/speaker/checkin_message``), so it is there whichever door
they open next and they answer it as any message. An open page shows it at
once; otherwise their devices are notified, and their Telegram gets it.

One visitor's check never reads, and its message never reaches, another's:
Flight Deck reads only this guest's sessions and delivers only to this
guest's devices and this code's Telegram accounts; the agent reads only
sessions of theirs.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from captain_claw.logging import get_logger

log = get_logger(__name__)

STATE_SETTING = "fd:visitor-checkins"   # the guest's own settings: {ref: state}
LANE = "A"                              # their first chat, where every door opens
LOOP_S = 15 * 60
FIRST_LOOK_S = 120
IDLE_BEFORE_S = 3 * 3600                # never mid-conversation
MAX_AGE_S = 14 * 86400                  # nor a conversation gone cold
QUIET_START, QUIET_END = 21, 9          # local hours: nothing from 21:00 to 09:00
PER_ROUND = 20                          # checks run per look, on the whole deck
AT_ONCE = 2
RUN_TIMEOUT_S = 300.0
TEXT_MIN, TEXT_MAX = 8, 600
CAPABILITY = "visitor_checkin"          # captain_claw.checkin_turn.CAPABILITY
CAPABILITY_TTL_S = 600.0

# The visitor socket's refusals a check reads (agent_sharing_routes, public_line).
BUSY = ("busy", "line_full")

TURNED_OFF = "Check-ins are off: {title} won't write to you first. Send /checkins to turn them back on."
TURNED_ON = "Check-ins are on: now and then {title} may write to you first — a quick question, or something it checked for you. Send /quiet to stop them."
PAGE_OFF = "{title} doesn't write to visitors first. If its owner turns that on, you'll be able to stop it here."


# ── The visitor's state, kept with the guest ──────────────────────────────


async def _states(db, guest_id: str) -> dict:
    try:
        raw = await db.get_setting(guest_id, STATE_SETTING)
        data = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        data = {}
    return data if isinstance(data, dict) else {}


async def state(db, guest_id: str, ref: str) -> dict:
    """``{off, sent_at, checked_at, last}`` of the visitor on page *ref*."""
    st = (await _states(db, guest_id)).get(ref)
    return dict(st) if isinstance(st, dict) else {}


# One visitor's states are one setting: two checks of theirs on different
# pages, or their switch during a check, never write over each other.
_LOCKS: dict[str, asyncio.Lock] = {}


async def _keep(db, guest_id: str, ref: str, **changes: Any) -> dict:
    async with _LOCKS.setdefault(guest_id, asyncio.Lock()):
        states = await _states(db, guest_id)
        st = dict(states.get(ref) or {})
        st.update(changes)
        states[ref] = st
        await db.set_settings(guest_id, {STATE_SETTING: json.dumps(states)})
        return st


async def is_off(db, guest_id: str, ref: str) -> bool:
    return (await state(db, guest_id, ref)).get("off") is True


async def set_off(db, guest_id: str, ref: str, off: bool) -> None:
    """The visitor stops (or lets again) the agent's check-ins on page *ref*."""
    await _keep(db, guest_id, ref, off=bool(off))


def page_settings(row: dict | None) -> dict:
    from captain_claw.flight_deck import public_agents as pa

    return pa.load_checkins(pa.load_settings((row or {}).get("settings")))


# ── Who can be reached ────────────────────────────────────────────────────


def page_open(guest_id: str, ref: str) -> bool:
    """A page or chat bubble of the visitor's is connected to this agent now."""
    from captain_claw.flight_deck import visitor_push

    return any(not getattr(c, "closed", True) and getattr(c, "ref", "") == ref
               and not getattr(c, "checkin", False)
               for c in visitor_push._PAGES.get(guest_id, ()))


async def telegram_linked(db, row: dict, code_id: str) -> bool:
    """A Telegram account speaks as this visitor on the page's bot, and the bot answers now."""
    from captain_claw.flight_deck import public_telegram

    if not public_telegram.bot_for_page(row):
        return False
    return bool(await db.public_telegram_users_of_code(str(row["agent_ref"]), code_id))


async def reachable(db, row: dict, guest_id: str, code_id: str) -> list[str]:
    """How a check-in would reach this visitor now: ``page``, ``push``,
    ``telegram`` (any of them); [] when it can't."""
    from captain_claw.flight_deck import visitor_push

    ref = str(row["agent_ref"])
    ways = []
    if page_open(guest_id, ref):
        ways.append("page")
    if await visitor_push.has_devices(db, guest_id, ref):
        ways.append("push")
    if await telegram_linked(db, row, code_id):
        ways.append("telegram")
    return ways


# ── The rules ─────────────────────────────────────────────────────────────


@dataclass
class Facts:
    """What :func:`decide` reads about one visitor of one page, now."""

    now: float
    page_on: bool
    every_hours: int
    off: bool = False
    sent_at: float = 0.0          # the last check-in that went to them
    checked_at: float = 0.0       # the last check, sent or silent
    last_said: float = 0.0        # their last message on this agent (0: none)
    ways: list[str] = field(default_factory=list)
    local_hour: int = 12
    blocked: str = ""             # usage_quota: their code, the caps, the pot, the breaker


def quiet_hour(hour: int) -> bool:
    return hour >= QUIET_START or hour < QUIET_END


def decide(f: Facts) -> str:
    """Why no check runs for this visitor now ("" when one may)."""
    from captain_claw.flight_deck import public_agents as pa

    if not f.page_on:
        return "page_off"
    if f.off:
        return "visitor_off"
    if not f.ways:
        return "unreachable"
    gap = max(pa.CHECKINS_MIN_HOURS, int(f.every_hours or pa.CHECKINS_DEFAULT_HOURS)) * 3600
    if f.sent_at and f.now - f.sent_at < gap:
        return "too_soon"
    if not f.last_said:
        return "no_conversation"
    if f.sent_at and f.last_said <= f.sent_at:
        return "unanswered"
    if f.checked_at and f.last_said <= f.checked_at:
        return "nothing_new"
    if f.now - f.last_said < IDLE_BEFORE_S:
        return "mid_conversation"
    if f.now - f.last_said > MAX_AGE_S:
        return "cold"
    if quiet_hour(f.local_hour):
        return "quiet_hours"
    if f.blocked:
        return "limit"
    return ""


def last_said(agent_slug: str, guest_id: str) -> float:
    """When this visitor last wrote to the agent (its slug, not the page's):
    their own words or their AI agent's — a scheduled task's run isn't them —
    from the agent's sessions read-only (public_activity); 0 when never or
    unreadable."""
    from captain_claw.flight_deck import public_activity as activity

    digests = activity.sessions(agent_slug, [guest_id]) or []
    times = [ts.timestamp() for d in digests if d.guest_id == guest_id
             for ts, _text, scheduled in d.asks if not scheduled]
    return max(times) if times else 0.0


def local_hour(tz: str, now: float) -> tuple[int, str]:
    """The hour and a readable time at *now* in the visitor's zone, else the deck's."""
    try:
        zone = ZoneInfo(tz) if tz else None
    except (ZoneInfoNotFoundError, ValueError):
        zone = None
    when = datetime.fromtimestamp(now, zone) if zone is not None else datetime.fromtimestamp(now).astimezone()
    label = when.strftime("%A %d %B %Y, %H:%M") + (f" ({tz})" if zone is not None else "")
    return when.hour, label


# ── The answer ────────────────────────────────────────────────────────────

_ANSWER = re.compile(r"^\s*\**\s*(QUESTION|FINDING)\s*\**\s*[:：]\s*\**\s*(.+?)\s*$", re.S | re.I)
_SPACE = re.compile(r"\s+")
# Words that fit anyone: a check-in carrying them says nothing of the visitor.
FILLER = tuple(re.compile(p, re.I) for p in (
    r"\bjust (checking|touching base|wanted to (check|see|say))\b",
    r"\bchecking in (on you|to see|with you)\b",
    r"^\W*checking in\b",
    r"\b(is there )?anything else (i|we) can (help|do)\b",
    r"\bhow can i (help|assist)\b",
    r"\bhope (you('| a)?re|you are|all is|everything is) (doing )?(well|good|great|fine)\b",
    r"\bdon'?t hesitate to\b",
    r"\bfeel free to (reach out|ask|contact|message|get in touch)\b",
    r"\bi'?m (always )?(here|available) (if|whenever|to help|for you)\b",
    r"\b(need|want) (any|more|some) (more )?help\b",
    r"\bsamo (provjeravam|se javljam|sam htio|sam htjela)\b",
    r"\b(mogu li|kako mogu) (vam|ti) (još )?(nešto |kako )?pomoći\b",
    r"\b(trebate|trebaš|treba li vam|treba li ti) (li )?(još )?(nešto|pomoć)\b",
    r"\bslobodno (mi )?se javi(te)?\b",
))


def _norm(text: str) -> str:
    return re.sub(r"[^\w]+", " ", str(text or "").lower()).strip()


def parse_answer(text: str, last: str = "") -> tuple[str, str] | None:
    """``(kind, message)`` of a check's answer worth sending — ``question``
    or ``finding`` — else None: ``NOTHING``, anything not in that shape, too
    short or too long, filler, or the last check-in again (fail closed)."""
    raw = str(text or "").strip()
    if not raw or raw.upper().startswith("NOTHING"):
        return None
    m = _ANSWER.match(raw)
    if m is None:
        return None
    kind = m.group(1).lower()
    message = _SPACE.sub(" ", m.group(2)).strip().strip("\"'“”").strip()
    if not TEXT_MIN <= len(message) <= TEXT_MAX or "NOTHING" in message.split():
        return None
    if any(p.search(message) for p in FILLER):
        return None
    if last and _norm(message) == _norm(last):
        return None
    return kind, message


# ── One visitor ───────────────────────────────────────────────────────────


class _CheckinPage:
    """A check-in's side of the visitor socket: says the one question, keeps
    the agent's answer, leaves at the turn's end (public_schedules._Unattended)."""

    def __init__(self, content: str):
        self.content = content
        self.said = False
        self.busy = False
        self.over = asyncio.Event()
        self.answer = ""
        self.problem = ""
        self.closed_code: int | None = None

    async def receive(self) -> dict:
        if not self.said:
            if self.busy:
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
        elif (kind == "chat_message" and frame.get("role") == "assistant" and self.said
              and not frame.get("replay")):
            self.answer = str(frame.get("content") or "").strip()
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


async def ask_agent(db, guest: dict, row: dict, code: dict, when: str,
                    *, timeout: float = RUN_TIMEOUT_S) -> _CheckinPage:
    """The check, through the visitor's own socket on chat A, signed as a
    check-in: every check a message of theirs goes through, and the agent's
    answer back."""
    from captain_claw.flight_deck import agent_sharing_routes as member_routes
    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck import visitor_memory as vm
    from captain_claw.flight_deck.public_agent_routes import guest_profile

    ref, slug = str(row["agent_ref"]), str(row["slug"])
    page = _CheckinPage(json.dumps({"checkin": True, "local_time": when}))
    conn = member_routes._MemberConn(page)  # type: ignore[arg-type]
    conn.public = True
    conn.checkin = True
    conn.line_pinned = True  # the visitor's chat, never a page's place in line (public_line)
    conn.speaker_name = pa.guest_display_name(guest)
    conn.profile = guest_profile(conn.speaker_name)
    conn.jwt_exp = int(time.time() + timeout + 60)
    sub, cid = str(guest["id"]), str(code["id"])
    conn.reauth = lambda _value: None

    async def recheck() -> tuple[int, str] | None:
        try:
            await pa.recheck_guest(db, slug, ref, cid, sub)
        except pa.GuestRefused as exc:
            return 4403, exc.reason
        return None

    conn.recheck = recheck
    try:
        conn.notes = await vm.prompt_block(db, sub)
        await asyncio.wait_for(member_routes.serve_member_socket(conn, db, guest, ref, LANE), timeout)
    except TimeoutError:
        page.problem = page.problem or "timeout"
        await conn.close(4502, "The check-in took too long")
    return page


async def store(db, guest: dict, rec, kind: str, text: str) -> bool:
    """The check-in into the visitor's chat A on the agent (shown at once on
    an open page of theirs). False when the agent didn't take it."""
    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck import shared_workspace as sw

    try:
        await sw.call_agent(db, {**guest, "display_name": pa.guest_display_name(guest)}, rec, "POST",
                            "/api/speaker/checkin_message", lane=LANE,
                            json_body={"text": text, "kind": kind})
    except Exception as exc:  # noqa: BLE001 — an HTTPException from the agent, or none at all
        log.info("A check-in wasn't kept by the agent", agent=rec.slug,
                 status=getattr(exc, "status_code", None) or type(exc).__name__)
        return False
    return True


async def deliver(db, row: dict, guest_id: str, code_id: str, text: str) -> list[str]:
    """Tell the visitor where no page of theirs shows chat A now: their
    devices (visitor_push) and their Telegram on the page's bot. Returns
    where it went (``page`` when an open page shows it)."""
    from captain_claw.flight_deck import public_telegram, visitor_push

    ref = str(row["agent_ref"])
    if visitor_push.someone_sees(guest_id, ref, LANE):
        return ["page"]
    went = []
    try:
        if await visitor_push.notify(db, guest_id, ref, LANE, body=text):
            went.append("push")
    except Exception as exc:  # noqa: BLE001 — a notification never stops the rest
        log.info("A check-in's notification didn't go", error=type(exc).__name__)
    if await public_telegram.deliver(db, ref, code_id, text):
        went.append("telegram")
    return went


_CAPS: dict[str, tuple[float, bool]] = {}


async def agent_takes_checkins(rec) -> bool:
    """Does the running agent run a check-in apart from the visitor's chat
    (``/api/version`` lists ``visitor_checkin``)? An agent from before would
    answer it as the visitor's own message, so it isn't asked."""
    import httpx

    if rec is None or not rec.running or not int(rec.port or 0):
        return False
    hit = _CAPS.get(rec.ref)
    if hit is not None and time.monotonic() - hit[0] < CAPABILITY_TTL_S:
        return hit[1]
    ok = False
    try:
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            resp = await client.get(f"http://localhost:{int(rec.port)}/api/version",
                                    params={"token": rec.web_auth})
        caps = resp.json().get("capabilities") if resp.status_code == 200 else None
        ok = isinstance(caps, list) and CAPABILITY in caps
    except Exception as exc:  # noqa: BLE001
        log.info("Check-in capability probe failed", agent=rec.slug, error=type(exc).__name__)
    _CAPS[rec.ref] = (time.monotonic(), ok)
    return ok


async def _awake(rec):
    """The agent's record once it runs (woken when it sleeps, as a visitor's
    opening its page would)."""
    from captain_claw.flight_deck import agent_idle
    from captain_claw.flight_deck import agent_sharing as sharing

    if rec is None or rec.running or rec.runtime != "process":
        return rec
    await agent_idle.wake(rec.slug)
    return await asyncio.to_thread(sharing.resolve_agent_record, rec.ref) or rec


async def facts_for(db, row: dict, rec, code: dict, guest: dict, now: float) -> tuple[Facts, str]:
    """The rules' facts for one visitor (cheap ones first: a visitor out on
    one reads no more), and their local time as the check tells the agent."""
    from captain_claw.flight_deck import public_schedules, usage_quota

    ref, gid = str(row["agent_ref"]), str(guest["id"])
    cfg = page_settings(row)
    st = await state(db, gid, ref)
    f = Facts(now=now, page_on=cfg["on"], every_hours=cfg["every_hours"], off=st.get("off") is True,
              sent_at=float(st.get("sent_at") or 0), checked_at=float(st.get("checked_at") or 0))
    if decide(f) != "unreachable":
        return f, ""
    f.ways = await reachable(db, row, gid, str(code["id"]))
    if decide(f) != "no_conversation":
        return f, ""
    f.last_said = await asyncio.to_thread(last_said, rec.slug, gid) if rec is not None else 0.0
    hour, when = local_hour(await public_schedules.visitor_tz(db, gid), now)
    f.local_hour = hour
    if decide(f) != "":
        return f, when
    ok, quota = await usage_quota.admit_checkin(guest, agent_owner=str(row.get("owner_id") or ""),
                                                agent_ref=ref)
    if not ok:
        f.blocked = str((quota or {}).get("blocked") or "limit")
    return f, when


async def check_visitor(db, row: dict, rec, code: dict, guest: dict,
                        *, now: float | None = None, facts: tuple[Facts, str] | None = None) -> str:
    """One visitor of one page: the rules, then (when they let it) the check,
    and the check-in kept and delivered. What happened, in a word:
    ``sent``, ``silent``, ``busy``, ``failed``, ``agent_old``, or the rule
    that held it (decide)."""
    now = time.time() if now is None else now
    ref, gid, cid = str(row["agent_ref"]), str(guest["id"]), str(code["id"])
    f, when = facts or await facts_for(db, row, rec, code, guest, now)
    why = decide(f)
    if why:
        return why
    rec = await _awake(rec)
    if rec is None or not rec.running:
        return "asleep"
    if not await agent_takes_checkins(rec):
        return "agent_old"
    page = await ask_agent(db, guest, row, code, when)
    if page.problem in BUSY or not page.said:
        return "busy" if page.problem in BUSY or page.busy else "failed"
    if page.problem:
        await _keep(db, gid, ref, checked_at=now)
        return "limit" if page.problem == "quota_exceeded" else "failed"
    st = await state(db, gid, ref)
    found = parse_answer(page.answer, str(st.get("last") or ""))
    if found is None:
        await _keep(db, gid, ref, checked_at=now)
        return "silent"
    kind, text = found
    # The look took a while: either switch may have gone off meanwhile.
    if await is_off(db, gid, ref):
        return "visitor_off"
    if not page_settings(await db.get_public_agent(ref))["on"]:
        return "page_off"
    # Their reply may have started meanwhile: the agent waits for it to end.
    if not await store(db, guest, rec, kind, text):
        await _keep(db, gid, ref, checked_at=now)
        return "failed"
    from captain_claw.flight_deck import usage_quota

    await usage_quota.count_checkin(guest, agent_owner=str(row.get("owner_id") or ""))
    await _keep(db, gid, ref, checked_at=now, sent_at=now, last=text)
    went = await deliver(db, row, gid, cid, text)
    log.info("A check-in went to a visitor", agent=rec.slug, kind=kind, ways=",".join(went) or "chat")
    return "sent"


# ── The deck's look, now and then ─────────────────────────────────────────


async def candidates(db, now: float | None = None) -> list[tuple[dict, Any, dict, dict]]:
    """``(page row, agent record, code, guest)`` of every visitor a check-in
    could reach now, on pages that have them on; newest visitors first."""
    from captain_claw.flight_deck import agent_sharing as sharing
    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck import usage_quota

    now = time.time() if now is None else now
    out = []
    for row in await db.list_public_agents():
        if not row.get("enabled") or pa.closed(row) or pa.taken_down(row) or not page_settings(row)["on"]:
            continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
        if pa.page_status(row, rec) not in ("open", "asleep"):
            continue
        for code in await db.list_public_codes(row["agent_ref"], str(row["owner_id"]), usage_quota.today()):
            if code.get("status") != "active" or pa.expired(code.get("expires_at") or ""):
                continue
            seen = _epoch(code.get("last_seen_at") or code.get("created_at"))
            if seen and now - seen > MAX_AGE_S:
                continue
            guest = await db.get_user_by_id(str(code["user_id"]))
            if guest is None:
                continue
            out.append((row, rec, code, guest))
    return out


def _epoch(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() if value else 0.0
    except ValueError:
        return 0.0


async def run_once(db, now: float | None = None) -> dict[str, int]:
    """One look over the deck: at most PER_ROUND checks, AT_ONCE at a time.
    Counts of what happened, by word (check_visitor)."""
    from captain_claw.flight_deck import public_agents as pa

    counts: dict[str, int] = {}
    if not pa.public_active():
        return counts
    gate = asyncio.Semaphore(AT_ONCE)
    ran = 0

    async def one(item) -> None:
        row, rec, code, guest = item
        async with gate:
            try:
                # Facts read again now: waiting its turn, they may have changed.
                what = await check_visitor(db, row, rec, code, guest, now=now)
            except Exception as exc:  # noqa: BLE001 — one visitor never stops the look
                log.warning("A check-in look failed", error=type(exc).__name__)
                what = "failed"
            counts[what] = counts.get(what, 0) + 1

    pending = []
    for item in await candidates(db, now):
        facts = await facts_for(db, item[0], item[1], item[2], item[3], time.time() if now is None else now)
        why = decide(facts[0])
        if why:
            counts[why] = counts.get(why, 0) + 1
            continue
        if ran >= PER_ROUND:
            counts["later"] = counts.get("later", 0) + 1
            continue
        ran += 1
        pending.append(asyncio.create_task(one(item)))
    if pending:
        await asyncio.gather(*pending)
    if counts.get("sent") or counts.get("silent"):
        log.info("Check-ins looked at", **counts)
    return counts


async def loop(db, stop: asyncio.Event) -> None:
    """Every LOOP_S until *stop*: one look (run_once). Never raises."""
    wait = FIRST_LOOK_S
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=wait)
            return
        except TimeoutError:
            pass
        wait = LOOP_S
        try:
            await run_once(db)
        except Exception as exc:  # noqa: BLE001
            log.warning("Check-ins look failed", error=type(exc).__name__)


# ── The visitor, from Telegram (public_telegram) ──────────────────────────


async def telegram_command(db, row: dict, rec, guest: dict, off: bool) -> str:
    """/quiet or /checkins on the page's bot: what to tell them."""
    from captain_claw.flight_deck import public_agents as pa

    title = pa.page_view(row, rec)["title"]
    await set_off(db, str(guest["id"]), str(row["agent_ref"]), off)
    if not page_settings(row)["on"]:
        return PAGE_OFF.format(title=title)
    return (TURNED_OFF if off else TURNED_ON).format(title=title)
