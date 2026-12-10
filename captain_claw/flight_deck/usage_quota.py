"""Daily plan allowances: human messages and LLM tokens per user per UTC day.

Each plan tier (``rate_limiter.PLAN_LIMITS``) carries ``messages_per_day`` and
``tokens_per_day`` (0 = unlimited; per-user overrides in the user's metadata,
like the other limits). What a user spent today lives in ``daily_usage``.

* **Messages** are counted where Flight Deck relays a human turn to an agent —
  the browser chat proxy, a shared agent's member socket, the device bridge,
  WhatsApp/Messenger and the deck's Telegram bot — each through
  :func:`admit_message`. Over the limit, the turn is refused with
  :func:`limit_text`, which the channel shows or sends back to the person.
* **Tokens** are reported by the agents themselves (``captain_claw/
  fd_usage_report.py`` → ``POST /fd/quota/agent/usage``): only the agent sees
  every token it spends. A shared agent's member turn is billed to the member,
  everything else to the agent's owner. Over the token limit, new messages are
  refused and scheduled tasks skip their run (:func:`automation_blocked`). A
  turn already running when a limit is reached finishes.

An admin can also give users **free resets** (``usage_reset_credits``): one,
several or every user gets N more, but nobody holds more than the deck's cap
(``fd:usage-reset-cap``), so repeated grants don't pile up. A user spends one
(``POST /fd/quota/reset``) to start the day's allowances over.

Admins, the standalone app and decks without sign-in are never held to these
limits (their usage is still counted, so an admin can see it). Neither is a
user running on their own API keys (``byok.py``) — on a shared agent, it is
the agent's owner's keys that count, since they pay for the turn. Tokens spent
on someone's own keys are kept apart (``byok_tokens``) and never count.

**A public agent's visitors** spend from their code's limits, then the agent's
daily caps, then their owner's **visitor pot** (``visitor_usage``: the plan's
``visitor_messages_per_day`` / ``visitor_tokens_per_day``, all the owner's
pages together), never the owner's own allowance: a busy page doesn't lock its
creator out of their own Captain. The pot doesn't bind admins or an owner on
their own keys. On top, the **deck breaker** (system config
``creators_visitor_tokens_per_day``, 0 = off) stops every non-admin creator's
pages on the deck's keys for the rest of the day once their visitors together
spent that many tokens; admins are told on their Line. Over the pot or the
breaker the visitor is told the agent reached its limit or is busy, and the
owner (once a day) or the admins (once a day) are told why.

**Teaching an agent** — its exams and practice, reading the documents it
works from, drafting lessons — spends from the person's **training
allowance** (``training_usage``: the plan's ``training_tokens_per_day``), not
their own day's tokens: a creator teaching their public agent isn't locked
out of their chat, and a long exam doesn't stop their scheduled tasks. The
work Flight Deck does runs inside :func:`training` (or :func:`as_training`
for a job), so :func:`record_tokens` counts it there; the agent's own exam
turns are reported with ``training`` (``fd_usage_report``), which counts only
while Flight Deck has that agent's training going (:func:`agent_training`).
Over it, training waits for tomorrow (:func:`training_blocked`); admins and
an owner on their own keys aren't held to it.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import time
from collections.abc import Awaitable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from captain_claw.flight_deck.admin_routes import require_admin
from captain_claw.flight_deck.auth import get_current_user, get_db, is_public_guest
from captain_claw.flight_deck.rate_limiter import (
    STANDALONE_MODE, get_user_limits, get_user_plan,
)
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd", tags=["quota"])

AGENT_USAGE_PATH = "/fd/quota/agent/usage"

# Share of an allowance after which the person is warned it is running out.
WARN_AT = 0.8


def finish_minutes() -> int:
    """The one message past a spent allowance, so a job isn't cut off a step
    before its end (cohort001: a multi-agent demo hit the cap on the approval
    for its last step): it goes through when the person's agents were at work
    in the last this-many minutes. FD_USAGE_FINISH_MINUTES (30); 0 turns it off."""
    try:
        return max(0, int(os.environ.get("FD_USAGE_FINISH_MINUTES", "").strip() or 30))
    except ValueError:
        return 30


def _finish_open(meta: dict) -> bool:
    """Is today's finishing message still there, with work going on lately?"""
    window = finish_minutes()
    if not window or meta.get("finish_used") or not meta.get("updated_at"):
        return False
    try:
        last = datetime.fromisoformat(str(meta["updated_at"]))
    except ValueError:
        return False
    if last.tzinfo is None:
        last = last.replace(tzinfo=UTC)
    return datetime.now(UTC) - last <= timedelta(minutes=window)

# Commands that never reach a model: not counted, and they still work when the
# day's allowance is spent. "/new" and "/clear" only without trailing text —
# "/new <question>" starts the new chat with that question.
_FREE_COMMANDS = frozenset({
    "/help", "/history", "/session", "/sessions", "/stop", "/exit", "/models",
    "/config", "/slash_commands", "/todo", "/contacts", "/skills", "/scripts",
    "/apis", "/monitor", "/approve",
})
_FREE_BARE_COMMANDS = frozenset({"/new", "/clear"})

# One report never moves the counter by more than this (a garbled or hostile
# report can't spend someone's whole month).
_MAX_TOKENS_PER_REPORT = 5_000_000

# The most free resets a user may hold, as an admin set it (system setting);
# a grant never takes anyone past it. MAX_RESETS bounds the cap and a grant.
RESET_CAP_SETTING = "fd:usage-reset-cap"
DEFAULT_RESET_CAP = 3
MAX_RESETS = 100


def today() -> str:
    """The current UTC day, ``YYYY-MM-DD`` — the key allowances are counted under."""
    return datetime.now(UTC).date().isoformat()


def resets_at(now: datetime | None = None) -> datetime:
    """When today's allowances start over: the next UTC midnight."""
    now = now or datetime.now(UTC)
    return datetime(now.year, now.month, now.day, tzinfo=UTC) + timedelta(days=1)


def _auth_enabled() -> bool:
    return os.environ.get("FD_AUTH_ENABLED", "true").lower() in ("true", "1", "yes")


def exempt(user: dict | None) -> bool:
    """Is *user* free of the daily allowances? Admins, the standalone app and a
    deck without sign-in are."""
    if STANDALONE_MODE or not _auth_enabled():
        return True
    return not user or str(user.get("role") or "user") == "admin"


def plan_label(plan: str) -> str:
    return str(plan or "free").replace("_", " ").title()


def is_free_command(content: Any) -> bool:
    """A chat frame's *content* is a command that never reaches a model."""
    text = str(content or "").strip()
    if not text.startswith("/"):
        return False
    head, _, rest = text.partition(" ")
    head = head.lower()
    if head in _FREE_BARE_COMMANDS:
        return not rest.strip()
    return head in _FREE_COMMANDS


def _allowance(used: int, limit: int) -> dict:
    return {
        "used": used,
        "limit": limit,  # 0 = unlimited
        "remaining": max(0, limit - used) if limit else None,
    }


async def _user(db, user_or_id: dict | str) -> dict | None:
    if isinstance(user_or_id, dict):
        return user_or_id
    try:
        return await db.get_user_by_id(str(user_or_id))
    except Exception:
        return None


async def _tokens_used(db, uid: str, day: str, used: dict, meta: dict) -> int:
    """Today's tokens: the agents' own reports, or — when more — what the spend
    ledger read from their records since the last reset. A report an agent
    never got through (cohort001: one user's meter showed 4,298 tokens against
    about 320,000 spent) can't hide the spend; the ledger lags by up to a pass
    (usage_spend.SYNC_EVERY_S), the reports don't. The ledger bills a shared
    agent's member turns to its owner, so an owner may count them too.

    A public agent's visitors' tokens are in the ledger too (it can't tell
    whose turn a call was), but they're the visitor pot's: they come off, and
    so do the training allowance's (an agent's exam turns). After a free reset
    that can take off what spend_base already did, which only lowers the
    floor; the reports still count in full."""
    try:
        ledger = await db.get_spend_tokens(uid, day) - int(meta.get("spend_base") or 0)
        ledger -= int((await db.get_visitor_usage(uid, day))["tokens"])
        ledger -= int((await db.get_training_usage(uid, day))["tokens"])
    except Exception as exc:
        log.debug("Spend ledger not read for the meter", error=type(exc).__name__)
        ledger = 0
    return max(int(used.get("tokens") or 0), ledger)


async def status(db, user_or_id: dict | str, *, agent_owner: str = "", agent_own: bool = False) -> dict:
    """The person's allowances today: plan, used / limit for messages and
    tokens, when they reset, and whether they are spent (``blocked``:
    ``"messages"`` / ``"tokens"`` / None) or running out (``warning``).

    ``agent_owner`` — the turn is on another user's agent (a shared agent's
    member): whether the turn runs on own keys is that owner's, not theirs.
    ``agent_own`` — the agent runs on a key its owner gave it
    (:func:`agent_on_own_keys`): no deck limits either, as with own keys."""
    from captain_claw.flight_deck import byok

    user = await _user(db, user_or_id)
    uid = str(user["id"]) if user else str(user_or_id)
    plan = get_user_plan(user) if user else "free"
    limits = get_user_limits(user) if user else {}
    day = today()
    used = await db.get_daily_usage(uid, day)
    meta = await db.get_daily_usage_meta(uid, day)
    used["tokens"] = await _tokens_used(db, uid, day, used, meta)
    resets_left = await db.get_usage_resets(uid)
    msg_limit = max(0, int(limits.get("messages_per_day") or 0))
    tok_limit = max(0, int(limits.get("tokens_per_day") or 0))
    may_bring_keys = await byok.allowed(db)
    own_keys = may_bring_keys and (agent_own or await byok.active(db, agent_owner or uid))
    guest = is_public_guest(user)
    # A public agent's guest is held to its code's limits whoever pays: the
    # owner set them (public_agents).
    free = (exempt(user) or own_keys) and not guest
    blocked = None
    warning = None
    if not free:
        if msg_limit and used["messages"] >= msg_limit:
            blocked = "messages"
        elif tok_limit and used["tokens"] >= tok_limit:
            blocked = "tokens"
        elif msg_limit and used["messages"] >= WARN_AT * msg_limit:
            warning = "messages"
        elif tok_limit and used["tokens"] >= WARN_AT * tok_limit:
            warning = "tokens"
    # Spent, but the job in hand may finish: one more message, shown as a
    # warning (the chat keeps its composer open), counted in admit_message.
    finish = None
    if blocked and not guest and _finish_open(meta):
        finish, blocked, warning = blocked, None, "finish"
    # All creators together reached the deck's cap on their own tokens
    # (creator_caps): no finishing message past that one.
    deck = None
    if not free and not guest and user is not None:
        from captain_claw.flight_deck import creator_caps

        deck = await creator_caps.own_block(db, user)
        if deck is not None:
            blocked, warning, finish = "deck", None, None
    return {
        "plan": plan,
        "plan_label": plan_label(plan),
        "day": day,
        "resets_at": resets_at().isoformat(),
        "exempt": free,
        "byok": own_keys,  # on their own API keys: no limits
        "byok_allowed": may_bring_keys,  # they could switch to their own keys
        "byok_tokens": int(used.get("byok_tokens") or 0),
        "messages": _allowance(used["messages"], msg_limit),
        "tokens": _allowance(used["tokens"], tok_limit),
        "blocked": blocked,
        "warning": warning,
        # Which allowance is spent while the one finishing message is open.
        "finish": finish,
        "resets_left": resets_left,  # free resets an admin gave them
        # blocked "deck": creators together used the deck's cap (creator_caps).
        "deck": deck,
    }


def _until(iso: str) -> str:
    try:
        left = datetime.fromisoformat(iso) - datetime.now(UTC)
    except (TypeError, ValueError):
        return ""
    minutes = max(1, int(left.total_seconds() // 60))
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def _messages(n: int) -> str:
    return f"{n} message{'' if n == 1 else 's'}"


def _resets(n: int) -> str:
    return f"{n} free reset{'' if n == 1 else 's'}"


def limit_text(st: dict) -> str:
    """What the person is told when a turn is refused: which allowance is
    spent, on which plan, and when it comes back."""
    if st.get("blocked") == "deck":
        from captain_claw.flight_deck import creator_caps

        return creator_caps.own_text(st.get("deck") or st)
    plan = st.get("plan_label") or "your"
    if st.get("blocked") == "tokens":
        what = f"today's {_fmt_tokens(st['tokens']['limit'])} AI tokens"
    else:
        what = f"today's {_messages(st['messages']['limit'])}"
    until = _until(st.get("resets_at") or "")
    when = f" It resets at midnight UTC, in {until}." if until else " It resets at midnight UTC."
    left = int(st.get("resets_left") or 0)
    more = (f" You have {_resets(left)}: use {'it' if left == 1 else 'one'} from the usage bar"
            " in the web chat to start today over." if left
            else " Ask your admin if you need a bigger plan.")
    return f"You've used {what} on the {plan} plan.{when}{more}"


def short_limit_text(st: dict) -> str:
    """:func:`limit_text` for a small screen."""
    if st.get("blocked") == "deck":
        from captain_claw.flight_deck import creator_caps

        return creator_caps.short_own_text(st.get("deck") or st)
    if st.get("blocked") == "tokens":
        what = f"{_fmt_tokens(st['tokens']['limit'])} tokens"
    else:
        what = _messages(st['messages']['limit'])
    until = _until(st.get("resets_at") or "")
    left = int(st.get("resets_left") or 0)
    return (f"Daily limit reached ({what}, {st.get('plan_label')} plan)."
            + (f" Resets in {until}." if until else "")
            + (f" {_resets(left).capitalize()} in the web chat." if left else ""))


_REFUSAL_TOLD: dict[str, str] = {}   # user id → the day they were told


async def _tell_finished(user_id: str, st: dict) -> None:
    """Say on the Line that the finishing message went, and what comes next."""
    what = "AI tokens" if st.get("finish") == "tokens" else "messages"
    until = _until(st.get("resets_at") or "")
    try:
        from captain_claw.flight_deck import line

        await line.post(
            user_id, "deck", "One message past today's limit went through",
            f"Today's {what} were used up, so this message went through as the day's one extra, "
            "so your agent can finish what it was doing. The next one waits until midnight UTC"
            + (f" (in {until})" if until else "") + ", or a free reset.",
            bell_type="info")
    except Exception as exc:
        log.debug("Finishing message not put on the Line", error=type(exc).__name__)


async def _tell_refused_once(user_id: str, st: dict) -> None:
    """Put the first refused message of the day on the person's Line too. A
    refusal only in the chat is easy to miss — or gone, when the chat they
    answered from closed (an approval sent one step before a job's end)."""
    day = str(st.get("day") or today())
    if _REFUSAL_TOLD.get(user_id) == day:
        return
    _REFUSAL_TOLD[user_id] = day
    try:
        from captain_claw.flight_deck import line

        await line.post(user_id, "deck", "Your message wasn't sent: today's allowance is used up",
                        limit_text(st), bell_type="warning", needs_you=True)
    except Exception as exc:
        log.debug("Allowance refusal not put on the Line", error=type(exc).__name__)


GUEST_AGENT_LIMIT_TEXT = ("This agent has reached its limit for today. "
                          "Try again after midnight UTC{when}.")
GUEST_BUSY_TEXT = ("This agent is busy: the deck it runs on has reached its limit "
                   "for visitors today. Try again after midnight UTC{when}.")
BREAKER_KEY = "creators_visitor_tokens_per_day"   # system config (admin_routes)


def guest_limit_text(st: dict) -> str:
    """What a public agent's visitor is told when a turn is refused: their
    code's allowance, or the agent's (its caps, or its owner's own)."""
    until = _until(st.get("resets_at") or "")
    when = f" (in {until})" if until else ""
    if st.get("blocked") == "agent":
        return GUEST_AGENT_LIMIT_TEXT.format(when=when)
    if st.get("blocked") == "busy":
        return GUEST_BUSY_TEXT.format(when=when)
    if st.get("blocked") == "tokens":
        what = f"today's {_fmt_tokens(st['tokens']['limit'])} AI tokens"
    else:
        what = f"today's {_messages(st['messages']['limit'])}"
    return f"You've used {what} for this code. It resets at midnight UTC{when}."


async def visitor_pot(db, owner_or_id: dict | str) -> dict:
    """What all of an owner's public agents' visitors spent today against
    their plan's visitor pot: used / limit for messages and tokens (0 =
    unlimited), and whether it's spent (``blocked``). ``exempt``: an admin or
    a deck without plans (no pot, no breaker); ``byok``: their agents run on
    their own keys (the pot doesn't bind, the breaker doesn't stop them)."""
    from captain_claw.flight_deck import byok, creators

    owner = await _user(db, owner_or_id)
    oid = str(owner["id"]) if owner else str(owner_or_id or "")
    day = today()
    used = await db.get_visitor_usage(oid, day)
    caps = creators.visitor_caps(owner)
    is_exempt = exempt(owner) or caps is None
    own_keys = not is_exempt and await byok.allowed(db) and await byok.active(db, oid)
    msg_limit, tok_limit = caps or (0, 0)
    blocked = None
    if not (is_exempt or own_keys):
        if msg_limit and used["messages"] >= msg_limit:
            blocked = "messages"
        elif tok_limit and used["tokens"] >= tok_limit:
            blocked = "tokens"
    return {
        "day": day,
        "resets_at": resets_at().isoformat(),
        "exempt": is_exempt,
        "byok": bool(own_keys),
        "messages": _allowance(used["messages"], msg_limit),
        "tokens": _allowance(used["tokens"], tok_limit),
        "byok_tokens": used["byok_tokens"],
        "blocked": blocked,
    }


async def breaker(db) -> dict:
    """The deck breaker today: the tokens every non-admin creator's visitors
    spent together on the deck's keys, against the admin's limit (0 = off)."""
    from captain_claw.flight_deck import creators

    cfg = await creators.deck_config(db)
    try:
        limit = max(0, int(cfg.get(BREAKER_KEY) or 0))
    except (TypeError, ValueError):
        limit = 0
    used = await db.creators_visitor_tokens(today())
    return {"limit": limit, "used": used, "tripped": bool(limit and used >= limit),
            "resets_at": resets_at().isoformat()}


_POT_TOLD: dict[str, str] = {}     # owner id → the day they were told
_BREAKER_TOLD = {"day": ""}        # the day admins were told


async def _tell_pot_once(db, owner_id: str, pot: dict) -> None:
    """Tell an owner on their Line, once a day, that their visitors spent the
    day's visitor pot. Never raises."""
    from captain_claw.flight_deck import byok

    day = str(pot.get("day") or today())
    if _POT_TOLD.get(owner_id) == day:
        return
    _POT_TOLD[owner_id] = day
    try:
        from captain_claw.flight_deck import line

        owner = await _user(db, owner_id)
        plan = plan_label(get_user_plan(owner)) if owner else "your"
        what = (f"{_fmt_tokens(pot['tokens']['limit'])} AI tokens" if pot.get("blocked") == "tokens"
                else _messages(pot["messages"]["limit"]))
        until = _until(pot.get("resets_at") or "")
        keys = " switch your agents to your own API keys, or" if await byok.allowed(db) else ""
        await line.post_once(
            owner_id, "deck", "Your public agents' visitors reached today's limit",
            f"The visitors of all your public agents together used today's {what} on the {plan} "
            "plan, so they can't send more until midnight UTC" + (f" (in {until})" if until else "")
            + f". Your own allowance isn't touched. To lift it,{keys} ask an admin for a bigger plan.",
            ref_type="visitor_pot", ref_id=day, bell_type="warning")
    except Exception as exc:
        log.debug("Visitor pot notice not put on the Line", error=type(exc).__name__)


async def _tell_breaker_once(db, br: dict) -> None:
    """Tell every admin, once a day, that the deck breaker stopped creators'
    pages (a Needs-you item). Never raises."""
    day = today()
    if _BREAKER_TOLD["day"] == day:
        return
    _BREAKER_TOLD["day"] = day
    try:
        from captain_claw.flight_deck import line

        until = _until(br.get("resets_at") or "")
        body = (f"Visitors of creators' public agents used the deck's {_fmt_tokens(br['limit'])} AI "
                "tokens for today (Settings → Creators). Their pages tell visitors they're busy "
                "until midnight UTC" + (f" (in {until})" if until else "")
                + ". Admins' pages, and creators on their own keys, keep going. Raise the limit "
                "to let them go on today.")
        for admin_id in await db.list_admin_ids():
            await line.post_once(admin_id, "deck", "Creators' public pages are busy for today", body,
                                 ref_type="creators_breaker", ref_id=day, bell_type="warning",
                                 needs_you=True)
    except Exception as exc:
        log.debug("Deck breaker notice not put on the Line", error=type(exc).__name__)


async def agent_block(db, owner_id: str, agent_ref: str = "") -> str | None:
    """Why a public agent takes no more visitor messages today, for all its
    visitors: ``"agent"`` (its daily caps, or its owner's visitor pot is
    spent) or ``"busy"`` (the deck breaker), else None. Tells the owner or the
    admins once a day."""
    row = await db.get_public_agent(agent_ref) if agent_ref else None
    if row is not None:
        msg_cap = max(0, int(row.get("daily_message_cap") or 0))
        tok_cap = max(0, int(row.get("daily_token_cap") or 0))
        if msg_cap or tok_cap:
            used = await db.public_agent_usage(agent_ref, today())
            if (msg_cap and used["messages"] >= msg_cap) or (tok_cap and used["tokens"] >= tok_cap):
                return "agent"
    if not owner_id:
        return None
    if agent_ref and await _own_keys_free(db, agent_ref):
        return None  # on a key its owner gave it: the deck pays nothing for its visitors
    pot = await visitor_pot(db, owner_id)
    if pot["blocked"]:
        await _tell_pot_once(db, owner_id, pot)
        return "agent"
    if not (pot["exempt"] or pot["byok"]):
        br = await breaker(db)
        if br["tripped"]:
            await _tell_breaker_once(db, br)
            return "busy"
    return None


async def guest_status(db, user: dict, agent_owner: str = "", agent_ref: str = "") -> dict:
    """A guest's :func:`status`, with the agent's block on top (its caps, its
    owner's visitor pot, the deck breaker): what the page shows before they
    type. Counts nothing."""
    from captain_claw.flight_deck import public_agents

    st = await status(db, user, agent_owner=agent_owner)
    if st["blocked"]:
        return st
    info = public_agents.guest_info(user)
    ref = str(agent_ref or info.get("ref") or "")
    block = await agent_block(db, str(info.get("owner") or agent_owner or ""), ref)
    if block:
        st = {**st, "blocked": block, "warning": None}
    return st


async def _admit_guest(db, user: dict, agent_owner: str,
                       agent_ref: str = "") -> tuple[bool, dict | None]:
    """:func:`admit_message` for a public agent's guest: their code's limits,
    then what holds for all of the agent's visitors (:func:`agent_block`: the
    caps of the agent they're talking to — ``agent_ref``; a code may open
    several — its owner's visitor pot, the deck breaker). Counts the message
    on the guest and on the owner's pot when it may go."""
    from captain_claw.flight_deck import public_agents

    uid = str(user["id"])
    st = await status(db, user, agent_owner=agent_owner)
    if st["blocked"]:
        st["message"] = guest_limit_text(st)
        return False, st
    info = public_agents.guest_info(user)
    ref = str(agent_ref or info.get("ref") or "")
    owner = str(info.get("owner") or agent_owner or "")
    block = await agent_block(db, owner, ref)
    if block:
        st = {**st, "blocked": block, "warning": None}
        st["message"] = guest_limit_text(st)
        return False, st
    await db.add_daily_usage(uid, st["day"], messages=1)
    if owner:
        await db.add_visitor_usage(owner, st["day"], messages=1)
        from captain_claw.flight_deck import creator_funnel

        await creator_funnel.visitor_message(db, owner)  # creators C8
    return True, await status(db, user, agent_owner=agent_owner)


async def admit_message(user_or_id: dict | str, content: Any = "", *,
                        agent_owner: str = "", agent_ref: str = "",
                        agent_port: int = 0, agent_slug: str = "") -> tuple[bool, dict | None]:
    """May this human message go to an agent? Counts it when it may.

    ``(True, status)`` after counting (status None for an uncounted free
    command); ``(False, status)`` when today's allowance is spent — the caller
    refuses the turn with :func:`limit_text`. ``agent_owner``: see
    :func:`status`; ``agent_ref`` / ``agent_port`` / ``agent_slug`` (a process
    agent's): the agent it goes to — one on a key its owner gave it holds
    nobody to the deck's day. Never raises: if the counters can't be read the
    message goes through (an outage of this bookkeeping must not take chat down)."""
    if is_free_command(content):
        return True, None
    try:
        db = get_db()
        user = await _user(db, user_or_id)
        if user is None:
            return True, None
        if is_public_guest(user):
            return await _admit_guest(db, user, agent_owner, agent_ref)
        own = await _own_keys_free(db, agent_ref, agent_port, agent_slug)
        st = await status(db, user, agent_owner=agent_owner, agent_own=own)
        if st["finish"]:
            if await db.use_finish_message(str(user["id"]), st["day"]):
                await _tell_finished(str(user["id"]), st)
            else:  # another message took it a moment ago
                st = await status(db, user, agent_owner=agent_owner, agent_own=own)
        if st["blocked"]:
            await _tell_refused_once(str(user["id"]), st)
            return False, st
        await db.add_daily_usage(str(user["id"]), st["day"], messages=1)
        return True, await status(db, user, agent_owner=agent_owner, agent_own=own)
    except Exception as exc:
        log.warning("Daily allowance check failed; letting the message through",
                    error=type(exc).__name__)
        return True, None


async def admit_checkin(user_or_id: dict | str, *, agent_owner: str = "",
                        agent_ref: str = "") -> tuple[bool, dict | None]:
    """May a check-in run for this public page's visitor now (public_checkins)?
    The same limits as their own message — their code's, the agent's caps,
    its owner's visitor pot, the deck breaker — counting nothing: only a
    check-in that goes out is counted (:func:`count_checkin`). A check that
    can't read the counters doesn't run (nobody asked for it)."""
    try:
        db = get_db()
        user = await _user(db, user_or_id)
        if user is None or not is_public_guest(user):
            return False, None
        st = await guest_status(db, user, agent_owner=agent_owner, agent_ref=agent_ref)
        if st.get("blocked"):
            st["message"] = guest_limit_text(st)
            return False, st
        return True, st
    except Exception as exc:
        log.warning("Check-in allowance check failed; not running it", error=type(exc).__name__)
        return False, None


async def count_checkin(user_or_id: dict | str, *, agent_owner: str = "") -> None:
    """A check-in went out to a public page's visitor: one of their messages
    today, and one on its owner's visitor pot (as :func:`admit_message`
    counts theirs). Never raises."""
    try:
        db = get_db()
        user = await _user(db, user_or_id)
        if user is None or not is_public_guest(user):
            return
        from captain_claw.flight_deck import public_agents

        day = today()
        await db.add_daily_usage(str(user["id"]), day, messages=1)
        owner = str(public_agents.guest_info(user).get("owner") or agent_owner or "")
        if owner:
            await db.add_visitor_usage(owner, day, messages=1)
    except Exception as exc:
        log.warning("A check-in wasn't counted", error=type(exc).__name__)


async def give_back_message(user_id: str, day: str) -> None:
    """Uncount a message :func:`admit_message` counted on ``day`` that never
    reached the agent (a public agent's visitor left the line). Never raises."""
    if not user_id or not day:
        return
    try:
        db = get_db()
        await db.give_back_daily_message(str(user_id), day)
        user = await db.get_user_by_id(str(user_id))
        if is_public_guest(user):  # and on the owner's visitor pot
            from captain_claw.flight_deck import public_agents

            owner = str(public_agents.guest_info(user).get("owner") or "")
            if owner:
                await db.give_back_visitor_message(owner, day)
    except Exception as exc:
        log.warning("Could not give a message back to the daily allowance",
                    error=type(exc).__name__)


async def spent(user_or_id: dict | str) -> dict | None:
    """Today's status when the person's allowance is spent, else None — a
    check before costly work (transcribing a voice note) that counts nothing.
    Never raises."""
    try:
        st = await status(get_db(), user_or_id)
    except Exception:
        return None
    return st if st["blocked"] else None


def agent_on_own_keys(agent_ref: str = "", port: int = 0, slug: str = "") -> bool:
    """Does the process agent behind *agent_ref* (or *slug*, or on *port*) run
    on its owner's own key (``byok.on_own_keys``)? By Flight Deck's records,
    never by the agent's claim; False for anything else or anything unknown."""
    try:
        from captain_claw.flight_deck.byok import on_own_keys
        from captain_claw.flight_deck.server import _load_process_registry

        registry = _load_process_registry()
        if agent_ref:
            from captain_claw.flight_deck.agent_sharing import parse_ref

            runtime, ref_slug, _instance = parse_ref(agent_ref)
            return runtime == "process" and on_own_keys(registry.get(ref_slug))
        if slug:
            return on_own_keys(registry.get(slug))
        if port:
            return any(on_own_keys(e) for e in registry.values()
                       if isinstance(e, dict) and int(e.get("web_port") or 0) == int(port))
    except Exception:
        return False
    return False


async def _own_keys_free(db, agent_ref: str = "", port: int = 0, slug: str = "") -> bool:
    """Is a turn on this agent free of the deck's limits because it runs on
    its owner's own key — while the deck allows own keys at all?"""
    if not (agent_ref or port or slug) or not agent_on_own_keys(agent_ref, port, slug):
        return False
    from captain_claw.flight_deck import byok

    try:
        return await byok.allowed(db)
    except Exception:
        return False


def owner_of_port(port: int) -> str:
    """The user who owns the agent on *port* ("" when unknown) — whose
    allowance a bridge's turn counts against."""
    try:
        from captain_claw.flight_deck.server import _resolve_agent_owner

        return _resolve_agent_owner(int(port)) or ""
    except Exception:
        return ""


def refusal_frame(st: dict) -> dict:
    """The chat-socket frame that refuses a turn over the allowance."""
    return {"type": "error", "code": "quota_exceeded",
            "message": st.get("message") or limit_text(st), "quota": st}


GUEST_STATUS_KEYS = ("day", "resets_at", "messages", "tokens", "blocked", "warning")


def guest_view(st: dict | None) -> dict | None:
    """What a public agent's visitor sees of a status: their allowances and
    when they reset — never the plan, the owner's keys or resets."""
    if st is None:
        return None
    return {k: st[k] for k in GUEST_STATUS_KEYS if k in st}


async def screen_chat_frame(user_id: str, text: str, agent_slug: str = "") -> tuple[bool, dict | None]:
    """A raw frame a person's chat socket sends their agent: ``(forward it?,
    a frame to send back to them or None)``. Only a human ``chat`` frame is
    counted; a refused one gets :func:`refusal_frame`, a counted one an
    ``fd_quota`` frame with the new totals (the chat's allowance meter).
    ``agent_slug``: the process agent it goes to (see :func:`admit_message`)."""
    if not user_id:
        return True, None
    try:
        frame = json.loads(text)
    except (TypeError, ValueError):
        return True, None
    if not isinstance(frame, dict) or frame.get("type") != "chat" or frame.get("automation"):
        return True, None
    allowed, st = await admit_message(user_id, frame.get("content"), agent_slug=agent_slug)
    if not allowed:
        return False, refusal_frame(st)
    return True, ({"type": "fd_quota", "quota": st} if st is not None else None)


async def automation_blocked(owner_id: str) -> dict | None:
    """The status when *owner_id*'s automated runs (scheduled tasks) should
    skip today — their token allowance is spent — else None. Never raises."""
    try:
        st = await status(get_db(), owner_id)
    except Exception:
        return None
    if st.get("blocked") == "deck":  # creators together used the deck's cap
        return st
    # Not by ``blocked``: it names the messages first, when both are spent.
    tokens = st["tokens"]
    if st["exempt"] or not tokens["limit"] or tokens["used"] < tokens["limit"]:
        return None
    return {**st, "blocked": "tokens"}


async def record_tokens(db, user_id: str, tokens: int, *, byok: bool = False,
                        training: bool | None = None) -> None:
    """Count *tokens* for *user_id* today — apart, when they were spent on the
    user's own key (``byok``): those never count against the plan. On the
    training allowance when ``training`` — by default, when called inside
    :func:`training`."""
    tokens = max(0, min(int(tokens or 0), _MAX_TOKENS_PER_REPORT))
    if not user_id or not tokens:
        return
    if training is None:
        training = in_training()
    if training:
        await db.add_training_usage(str(user_id), today(), **{"byok_tokens" if byok else "tokens": tokens})
        return
    if byok:
        await db.add_daily_usage(str(user_id), today(), byok_tokens=tokens)
    else:
        await db.add_daily_usage(str(user_id), today(), tokens=tokens)


async def record_visitor_tokens(db, owner_id: str, tokens: int, *, byok: bool = False) -> None:
    """Count a visitor turn's *tokens* on its owner's visitor pot (apart, on
    their own keys), and tell the admins when that trips the deck breaker."""
    tokens = max(0, min(int(tokens or 0), _MAX_TOKENS_PER_REPORT))
    if not owner_id or not tokens:
        return
    if byok:
        await db.add_visitor_usage(str(owner_id), today(), byok_tokens=tokens)
        return
    await db.add_visitor_usage(str(owner_id), today(), tokens=tokens)
    try:
        br = await breaker(db)
        if br["tripped"] and not exempt(await _user(db, owner_id)):
            await _tell_breaker_once(db, br)
    except Exception as exc:
        log.debug("Deck breaker not checked", error=type(exc).__name__)


# ── Training allowance ───────────────────────────────────────────────

# Inside training work: the agent's slug ("" when it isn't known).
_TRAINING: contextvars.ContextVar[str | None] = contextvars.ContextVar("fd_training", default=None)
_TRAINING_RUNS: dict[str, int] = {}       # agent slug → training jobs going now
_TRAINING_UNTIL: dict[str, float] = {}    # agent slug → monotonic time its last one ended
# An agent's exam turn may report its tokens a moment after Flight Deck's job
# ended (a stopped exam, a slow report): they still count as training.
TRAINING_GRACE_S = 120.0

T = TypeVar("T")


def in_training() -> bool:
    """Is the work running now teaching an agent (:func:`training`)?"""
    return _TRAINING.get() is not None


@contextlib.contextmanager
def training(slug: str = "") -> Iterator[None]:
    """Run the block as training *slug*'s agent: the model calls Flight Deck
    makes in it count on the training allowance (:func:`record_tokens`), and
    the agent's own reports marked ``training`` count there while it lasts."""
    slug = str(slug or "")
    token = _TRAINING.set(slug)
    if slug:
        _TRAINING_RUNS[slug] = _TRAINING_RUNS.get(slug, 0) + 1
    try:
        yield
    finally:
        _TRAINING.reset(token)
        if slug:
            left = _TRAINING_RUNS.get(slug, 1) - 1
            if left > 0:
                _TRAINING_RUNS[slug] = left
            else:
                _TRAINING_RUNS.pop(slug, None)
            _TRAINING_UNTIL[slug] = time.monotonic()


async def as_training(slug: str, work: Awaitable[T]) -> T:
    """Await *work* (a job's coroutine, for ``create_task``) inside :func:`training`."""
    with training(slug):
        return await work


def agent_training(slug: str) -> bool:
    """Is Flight Deck training *slug*'s agent now, or did it a moment ago?"""
    slug = str(slug or "")
    if not slug:
        return False
    if _TRAINING_RUNS.get(slug):
        return True
    ended = _TRAINING_UNTIL.get(slug)
    return ended is not None and time.monotonic() - ended <= TRAINING_GRACE_S


async def training_status(db, user_or_id: dict | str) -> dict:
    """The person's training allowance today: used / limit (0 = unlimited),
    and whether it's spent (``blocked``). ``exempt``: an admin or a deck
    without sign-in; ``byok``: their agents run on their own keys — neither
    is held to it."""
    from captain_claw.flight_deck import byok

    user = await _user(db, user_or_id)
    uid = str(user["id"]) if user else str(user_or_id or "")
    limits = get_user_limits(user) if user else {}
    day = today()
    used = await db.get_training_usage(uid, day)
    try:
        limit = max(0, int(limits.get("training_tokens_per_day") or 0))
    except (TypeError, ValueError):
        limit = 0
    is_exempt = exempt(user)
    own_keys = not is_exempt and await byok.allowed(db) and await byok.active(db, uid)
    blocked = not (is_exempt or own_keys) and bool(limit) and used["tokens"] >= limit
    # All creators' training together reached the deck's cap (creator_caps).
    deck = None
    message = ""
    if not (is_exempt or own_keys or blocked) and user is not None:
        from captain_claw.flight_deck import creator_caps

        deck = await creator_caps.training_block(db, user)
        blocked = deck is not None
        message = creator_caps.training_text(deck) if deck else ""
    return {
        "day": day,
        "resets_at": resets_at().isoformat(),
        "exempt": is_exempt,
        "byok": bool(own_keys),
        "tokens": _allowance(used["tokens"], limit),
        "byok_tokens": used["byok_tokens"],
        "blocked": blocked,
        # The deck's cap for all creators stopped it, not their own allowance.
        "deck": deck is not None,
        "message": message,
    }


TRAINING_SPENT_TEXT = "Today's training allowance is used up"
TRAINING_DECK_TEXT = "The training this deck gives all its creators is used up for today"


async def training_spent_lead(owner_id: str) -> str:
    """How a training refusal starts for *owner_id*: their own allowance, or
    the deck's cap for all creators (creator_caps). Never raises."""
    try:
        st = await training_status(get_db(), owner_id)
    except Exception:
        return TRAINING_SPENT_TEXT
    return TRAINING_DECK_TEXT if st.get("deck") else TRAINING_SPENT_TEXT


async def training_blocked(owner_id: str) -> dict | None:
    """The training status when *owner_id*'s training allowance is spent —
    training waits for tomorrow — else None. Never raises."""
    try:
        st = await training_status(get_db(), owner_id)
    except Exception:
        return None
    return st if st["blocked"] else None


# ── Routes ───────────────────────────────────────────────────────────


@router.get("/quota")
async def my_quota(user: dict = Depends(get_current_user)) -> dict:
    """The caller's allowances today, their training allowance too."""
    db = get_db()
    row = (await db.get_user_by_id(str(user["id"]))) or user
    st = await status(db, row)
    if not is_public_guest(row):
        st["training"] = await training_status(db, row)
    return st


@router.post("/quota/reset")
async def use_reset(user: dict = Depends(get_current_user)) -> dict:
    """Spend one of the caller's free resets: today's messages and tokens
    start over. Returns the new allowances."""
    db = get_db()
    row = (await db.get_user_by_id(str(user["id"]))) or user
    uid = str(row["id"])
    st = await status(db, row)
    if st["exempt"]:
        raise HTTPException(400, "You have no daily limits to reset")
    if not st["resets_left"]:
        raise HTTPException(409, "You have no free resets left")
    if st["blocked"] == "deck":
        # It would give back their own allowance, not the deck's: keep it.
        from captain_claw.flight_deck import creator_caps

        raise HTTPException(409, f"{creator_caps.short_own_text(st['deck'])} A free reset wouldn't change "
                                 "that, so it's kept for another day.")
    if not (st["messages"]["used"] or st["tokens"]["used"]):
        raise HTTPException(409, "Nothing used today yet, so there's nothing to reset")
    if not await db.use_usage_reset(uid, st["day"]):
        raise HTTPException(409, "You have no free resets left")
    await _log(db, uid, "usage_reset_used", {
        "day": st["day"], "messages": st["messages"]["used"], "tokens": st["tokens"]["used"],
        "left": st["resets_left"] - 1})
    return await status(db, row)


class AgentUsage(BaseModel):
    tokens: int = Field(ge=0)
    # Spent on an exam or practice turn (fd_usage_report): the training
    # allowance's, if Flight Deck is training that agent (agent_training).
    training: bool = False


async def _reporting_user(request: Request) -> str:
    """Who an agent's usage report bills: the member whose shared-agent turn
    it is (by the turn's grant), else the calling agent's owner."""
    from captain_claw.flight_deck import speaker_grants
    from captain_claw.flight_deck.context_packs import agent_transport_gate
    from captain_claw.flight_deck.deep_memory_routes import _agent_owner

    acting = await speaker_grants.acting_member(request)
    if acting is not None:
        return acting.user_id
    agent_transport_gate(request)  # agents only, never a browser
    return _agent_owner(request)


def _reporting_agent(request: Request) -> str:
    """The reporting agent's slug, by FD's records of it (its ``web_auth``),
    never by its claim; "" when unknown."""
    token = request.headers.get("X-Agent-Auth", "")
    if not token:
        return ""
    try:
        from captain_claw.flight_deck.server import _find_agent_by_auth

        matched, _owner, slug = _find_agent_by_auth(token)
        return str(slug or "") if matched else ""
    except Exception:
        return ""


def _reporting_agent_on_own_keys(request: Request) -> bool:
    """Does the reporting agent run on its owner's own keys? By FD's records
    of the agent (its ``web_auth``), never by its claim."""
    slug = _reporting_agent(request)
    if not slug:
        return False
    try:
        from captain_claw.flight_deck.byok import on_own_keys
        from captain_claw.flight_deck.server import _load_process_registry

        return on_own_keys(_load_process_registry().get(slug))
    except Exception:
        return False


async def _reported_training(request: Request, body: AgentUsage, uid: str, guest: dict | None) -> bool:
    """Does a report marked ``training`` go on the training allowance? Only
    the owner's own turn (no member's grant, no visitor) of an agent Flight
    Deck is training now (:func:`agent_training`)."""
    if not body.training or not uid or is_public_guest(guest):
        return False
    from captain_claw.flight_deck import speaker_grants

    if await speaker_grants.acting_member(request) is not None:
        return False
    return agent_training(_reporting_agent(request))


@router.post("/quota/agent/usage")
async def agent_usage(body: AgentUsage, request: Request) -> dict:
    """An agent reports LLM tokens it just spent."""
    uid = await _reporting_user(request)
    db = get_db()
    on_own_keys = _reporting_agent_on_own_keys(request)
    guest = await db.get_user_by_id(uid) if uid else None
    await record_tokens(db, uid, body.tokens, byok=on_own_keys,
                        training=await _reported_training(request, body, uid, guest))
    # A public agent's guest turn: the owner pays, from their visitor pot,
    # not their own allowance.
    if is_public_guest(guest):
        from captain_claw.flight_deck import public_agents

        owner = str(public_agents.guest_info(guest).get("owner") or "")
        if owner:
            await record_visitor_tokens(db, owner, body.tokens, byok=on_own_keys)
    return {"ok": True}


@router.get("/admin/usage/today")
async def usage_today(_admin: dict = Depends(require_admin)) -> dict:
    """Every user's messages and tokens today, the free resets each holds and
    the deck's cap on them (admin only)."""
    db = get_db()
    day = today()
    usage = await db.list_daily_usage(day)
    visitors = await db.list_visitor_usage(day)
    trained = await db.list_training_usage(day)
    for uid, tokens in (await db.list_spend_tokens(day)).items():
        row = usage.setdefault(uid, {"messages": 0, "tokens": 0, "byok_tokens": 0, "spend_base": 0})
        # The ledger has their visitors' and training tokens too: those are the
        # pot's and the training allowance's (_tokens_used).
        own = (tokens - row.get("spend_base", 0) - (visitors.get(uid) or {}).get("tokens", 0)
               - (trained.get(uid) or {}).get("tokens", 0))
        row["tokens"] = max(row["tokens"], own)
    for row in usage.values():
        row.pop("spend_base", None)  # bookkeeping, not usage
    # What each owner's public agents' visitors spent: their visitor pot.
    for uid, pot in visitors.items():
        usage.setdefault(uid, {"messages": 0, "tokens": 0, "byok_tokens": 0})["visitors"] = pot
    # What teaching their agents spent: their training allowance.
    for uid, spent_training in trained.items():
        usage.setdefault(uid, {"messages": 0, "tokens": 0, "byok_tokens": 0})["training"] = spent_training
    return {"day": day, "resets_at": resets_at().isoformat(),
            "usage": usage,
            "resets": await db.list_usage_resets(),
            "reset_cap": await reset_cap(db)}


@router.delete("/admin/users/{user_id}/usage/today")
async def reset_usage_today(user_id: str, admin: dict = Depends(require_admin)) -> dict:
    """Give a user today's allowances back (admin only)."""
    db = get_db()
    if not await db.get_user_by_id(user_id):
        raise HTTPException(404, "User not found")
    await db.reset_daily_usage(user_id, today())
    # Recent activity lists it, as it does a free reset someone spends.
    await _log(db, str(admin.get("id") or ""), "usage_reset_today", {"user_id": user_id, "day": today()})
    return {"ok": True}


# ── Free resets (admin) ──────────────────────────────────────────────


async def reset_cap(db) -> int:
    """The most free resets a user may hold on this deck."""
    try:
        raw = await db.get_system_setting(RESET_CAP_SETTING)
        return max(1, min(MAX_RESETS, int(raw))) if raw else DEFAULT_RESET_CAP
    except (TypeError, ValueError):
        return DEFAULT_RESET_CAP


async def _log(db, user_id: str, event: str, detail: dict) -> None:
    try:
        await db.log_usage(user_id, event, json.dumps(detail))
    except Exception:
        log.warning("Could not record a usage-reset event", event=event)


class GrantResets(BaseModel):
    count: int = Field(1, ge=1, le=MAX_RESETS)
    # The most a user may hold; saved as the deck's cap. Omitted: the saved one.
    cap: int | None = Field(None, ge=1, le=MAX_RESETS)
    # Every non-admin user on the deck, else just these (admins are skipped).
    all: bool = False
    user_ids: list[str] = Field(default_factory=list, max_length=10_000)


@router.post("/admin/usage/resets")
async def grant_resets(body: GrantResets, admin: dict = Depends(require_admin)) -> dict:
    """Give one, several or every user more free resets, up to the cap (admin only)."""
    db = get_db()
    ids = list(dict.fromkeys(str(u) for u in body.user_ids if u))
    if not body.all and not ids:
        raise HTTPException(400, "Pick the users to give resets to")
    if body.cap is not None:
        await db.set_system_setting(RESET_CAP_SETTING, str(body.cap))
    cap = await reset_cap(db)
    before = await db.list_usage_resets()
    balances = await db.grant_usage_resets(None if body.all else ids, body.count, cap)
    given = sum(1 for uid, n in balances.items() if n > before.get(uid, 0))
    detail = {"count": body.count, "cap": cap, "all": body.all, "users": len(balances), "given": given}
    if not body.all and len(balances) <= 20:
        detail["user_ids"] = [uid for uid in ids if uid in balances]  # so Recent activity can name them
    await _log(db, str(admin.get("id") or ""), "usage_resets_granted", detail)
    return {"ok": True, "cap": cap, "users": len(balances), "given": given, "balances": balances}


class SetResets(BaseModel):
    balance: int = Field(ge=0, le=MAX_RESETS)


@router.put("/admin/users/{user_id}/usage/resets")
async def set_resets(user_id: str, body: SetResets, admin: dict = Depends(require_admin)) -> dict:
    """Set how many free resets a user holds, e.g. to take some back (admin only)."""
    db = get_db()
    if not await db.get_user_by_id(user_id):
        raise HTTPException(404, "User not found")
    balance = await db.set_usage_resets(user_id, body.balance)
    await _log(db, str(admin.get("id") or ""), "usage_resets_set",
               {"user_id": user_id, "balance": balance})
    return {"ok": True, "balance": balance}
