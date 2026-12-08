"""How creators get on: the funnel from joining to a busy page (creators C8).

docs/public-agents-creators-plan.md §5.9. Each step a creator reaches is one
``usage_logs`` event (``creator_funnel``, ``{"step": ...}``), kept the first time
only:

1. ``signed_up``      became a creator: an account that starts as one, or an
                      admin marking someone a creator;
2. ``opened_studio``  opened Studio;
3. ``started_agent``  opened New public agent (Studio tells the deck);
4. ``published``      made a page public;
5. ``first_visitor``  their pages took a visitor's message;
6. ``tenth_visitor``  ... and the 10th;
7. ``came_back``      opened Studio on a later UTC day than the first time.

Only creators who aren't admins are counted (admins set the deck up, they
don't try it out), and a step is marked wherever it happens, but the admin's
card (:func:`view`) counts the people who became creators in the period it
shows, each step reached by any time, and the median time from becoming a
creator to the first page made public: the plan's goal is under 5 minutes.

Nothing here may hold up what it watches: every mark swallows its errors.

    GET  /fd/public-creators/funnel?days=  admin    the card
    POST /fd/studio/funnel {step}          creator  a step only the page sees
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, datetime, timedelta

from captain_claw.logging import get_logger

log = get_logger(__name__)

EVENT = "creator_funnel"
STEPS = ("signed_up", "opened_studio", "started_agent", "published", "first_visitor",
         "tenth_visitor", "came_back")
LABELS = {
    "signed_up": "Became a creator",
    "opened_studio": "Opened Studio",
    "started_agent": "Started a new public agent",
    "published": "Made a page public",
    "first_visitor": "First visitor message",
    "tenth_visitor": "10th visitor message",
    "came_back": "Came back another day",
}
# What Studio reports itself (the rest the deck sees happen).
CLIENT_STEPS = frozenset({"started_agent"})
GOAL_SECONDS = 5 * 60
# The card's periods, in days (0: everyone since the deck started counting).
PERIODS = (7, 30, 90, 0)
STEP_DETAIL = "Not a step Studio reports"
PERIOD_DETAIL = "Pick 7, 30 or 90 days, or 0 for all"

# Owners past both visitor steps, or not counted: their visitors' messages
# needn't be looked at again (until a restart).
_visitors_done: set[str] = set()


def counted(user: dict | None) -> bool:
    """Whether ``user``'s steps count: a person on the deck who isn't an admin."""
    from captain_claw.flight_deck import creators, serving_deck
    from captain_claw.flight_deck.auth import is_public_guest

    return bool(user) and not creators.is_admin(user) and not is_public_guest(user) \
        and not serving_deck.is_serving_user(user)


async def mark(db, user_id: str, step: str, user: dict | None = None) -> bool:
    """Note that ``user_id`` reached ``step``, the first time only; True when
    noted now. Never raises."""
    if step not in STEPS:
        raise ValueError(STEP_DETAIL)
    try:
        uid = str(user_id or "")
        person = user if user is not None else await db.get_user_by_id(uid)
        if not uid or not counted(person):
            return False
        if step in await db.funnel_steps(uid, EVENT):
            return False
        await db.log_usage(uid, EVENT, json.dumps({"step": step}))
        if step == "signed_up":
            _visitors_done.discard(uid)
        return True
    except Exception as exc:  # noqa: BLE001 — never in the way of what it watches
        log.warning("Couldn't note a creator's step", step=step, error=str(exc))
        return False


async def joined(db, user_id: str, before: dict | None = None) -> bool:
    """A new account, or one an admin changed (``before``: the account as it
    was): ``signed_up`` when it's a creator now (the deck's mode, or the mark)
    and wasn't one, counted, before."""
    from captain_claw.flight_deck import creators

    try:
        user = await db.get_user_by_id(str(user_id))
        cfg = await creators.deck_config(db)
        if user is None or not creators.is_creator(user, cfg):
            return False
        if before is not None and counted(before) and creators.is_creator(before, cfg):
            return False  # a creator already (from before the deck counted, say)
    except Exception as exc:  # noqa: BLE001
        log.warning("Couldn't check a new creator", error=str(exc))
        return False
    return await mark(db, str(user_id), "signed_up", user)


async def studio_opened(db, user: dict) -> None:
    """``opened_studio`` the first time; ``came_back`` the first time after
    that on a later UTC day."""
    if not counted(user):
        return
    uid = str(user["id"])
    try:
        steps = await db.funnel_steps(uid, EVENT)
    except Exception as exc:  # noqa: BLE001
        log.warning("Couldn't read a creator's steps", error=str(exc))
        return
    first = steps.get("opened_studio")
    if first is None:
        await mark(db, uid, "opened_studio", user)
    elif "came_back" not in steps and _at(first).date() < datetime.now(UTC).date():
        await mark(db, uid, "came_back", user)


async def visitor_message(db, owner_id: str) -> None:
    """A visitor's message was taken on one of ``owner_id``'s pages:
    ``first_visitor`` and ``tenth_visitor`` as their pages' total passes 1 and 10."""
    oid = str(owner_id or "")
    if not oid or oid in _visitors_done:
        return
    try:
        owner = await db.get_user_by_id(oid)
        if not counted(owner):
            _visitors_done.add(oid)
            return
        total = await db.visitor_messages_total(oid)
        if total >= 1:
            await mark(db, oid, "first_visitor", owner)
        if total >= 10:
            await mark(db, oid, "tenth_visitor", owner)
            _visitors_done.add(oid)
    except Exception as exc:  # noqa: BLE001
        log.warning("Couldn't note a creator's visitors", error=str(exc))


def _at(stamp: str) -> datetime:
    at = datetime.fromisoformat(str(stamp))
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def clean_days(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in PERIODS:
        raise ValueError(PERIOD_DETAIL)
    return value


async def view(db, days: int = 30, now: datetime | None = None) -> dict:
    """The admin's card: of the people who became creators in the last
    ``days`` (0: all), how many reached each step, and how long they took from
    becoming a creator to their first page made public."""
    now = now or datetime.now(UTC)
    since = now - timedelta(days=days) if days else None
    people: dict[str, dict[str, datetime]] = {}
    for e in await db.funnel_events(EVENT):
        try:
            people.setdefault(e["user_id"], {})[e["step"]] = _at(e["at"])
        except ValueError:
            continue
    joins = [p["signed_up"] for p in people.values() if "signed_up" in p]
    cohort = [p for p in people.values() if "signed_up" in p and (since is None or p["signed_up"] >= since)]
    waits = sorted(max(0.0, (p["published"] - p["signed_up"]).total_seconds())
                   for p in cohort if "published" in p)
    return {
        "days": days,
        "since": since.isoformat() if since else "",
        # When the deck began counting: no one before it is in any period.
        "counting_since": min(joins).isoformat() if joins else "",
        "steps": [{"step": s, "label": LABELS[s], "count": sum(1 for p in cohort if s in p)} for s in STEPS],
        "publish": {
            "published": len(waits),
            "median_seconds": round(statistics.median(waits)) if waits else None,
            "under_goal": sum(1 for w in waits if w <= GOAL_SECONDS),
            "goal_seconds": GOAL_SECONDS,
        },
    }
