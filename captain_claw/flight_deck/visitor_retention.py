"""How long public pages keep their visitors' conversations (creators mode
C7, docs/public-agents-creators-plan.md §5.8).

* **The deck's maximum** (system config :data:`DECK_KEY`, Settings →
  Creators): visitors' conversations on every public page — creators' and
  admins' — go after this many days. 0: no maximum.
* **A creator's own choice** (``creator_profiles.retention_days``, Studio →
  Visitors' data): one of :data:`CHOICES`; shorter than the deck's maximum
  wins, longer is held to it. 0: as long as the deck allows.

:func:`maybe_run` runs from the reconcile loop and does a round every
:data:`EVERY`: for each page with a limit, it reads the agent's sessions
store (read-only) for visitors with a conversation last written before the
cut-off, and asks the agent to delete those (``POST /api/speaker/expire``,
signed as the visitor; the agent runs it as its owner). A stopped agent
waits for a later round; a conversation open on a page right now too. Only
conversations go: a visitor's files, tables and memory notes stay until they
or the owner delete them.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from datetime import UTC, datetime, timedelta

from captain_claw.logging import get_logger

log = get_logger(__name__)

CHOICES = (0, 30, 90, 365)
DECK_KEY = "creators_retention_days"
LAST_RUN = "fd:visitor-retention-last"
EXPIRE_PATH = "/api/speaker/expire"
EXPIRE_TIMEOUT_S = 30.0
EVERY = timedelta(hours=6)
GUESTS_PER_ROUND = 2000  # visitors asked about in one round, all pages together

CHOICE_DETAIL = "Keep visitors' conversations for 30, 90 or 365 days, or without a limit (0)"

_running = asyncio.Lock()


def clean_days(value: object) -> int:
    """One of :data:`CHOICES`; ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in CHOICES:
        raise ValueError(CHOICE_DETAIL)
    return int(value)


def effective(own: int, deck_max: int) -> int:
    """Days a page's visitors' conversations are kept: the shorter of the
    creator's own choice and the deck's maximum (0: no limit on that side)."""
    limits = [d for d in (int(own or 0), int(deck_max or 0)) if d > 0]
    return min(limits) if limits else 0


async def deck_max(db) -> int:
    from captain_claw.flight_deck import creators

    try:
        return int((await creators.deck_config(db)).get(DECK_KEY) or 0)
    except (TypeError, ValueError):
        return 0


async def view(db, owner_id: str) -> dict:
    """What Studio shows: their own choice, the deck's maximum, what holds,
    and the choices (0: as long as the deck allows; none longer than its
    maximum)."""
    own = int((await db.get_creator_profile(owner_id)).get("retention_days") or 0)
    top = await deck_max(db)
    return {"days": own, "deck_max": top, "effective": effective(own, top),
            "choices": [d for d in CHOICES if not top or d <= top]}


def stale_guests(slug: str, guest_ids: list[str], before: datetime) -> list[str] | None:
    """Of ``guest_ids``, those with a conversation on agent ``slug`` last
    written before ``before``. None when the agent's sessions can't be read."""
    from captain_claw.flight_deck import public_activity as activity

    ids = sorted({g for g in guest_ids if g})
    if not ids:
        return []
    conn = activity._sessions_conn(slug)
    if conn is None:
        return None
    try:
        rows = conn.execute(
            "SELECT json_extract(metadata, '$.speaker_id') AS guest, updated_at FROM sessions"
            " WHERE json_valid(metadata) AND json_extract(metadata, '$.speaker_id')"
            " IN (SELECT value FROM json_each(?))", (json.dumps(ids),)).fetchall()
    except sqlite3.Error as exc:
        log.warning("Couldn't read a public agent's visitor sessions", agent=slug, error=str(exc))
        return None
    finally:
        conn.close()
    out: set[str] = set()
    for r in rows:
        at = activity._when(r[1])
        if at is not None and at < before:
            out.add(str(r[0]))
    return sorted(out)


async def _expire_on(db, rec, guest_id: str, before: datetime) -> dict | None:
    """Ask one agent to delete one visitor's conversations older than
    ``before``: its counts, or None when it couldn't be asked."""
    from fastapi import HTTPException

    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck import shared_workspace as sw

    guest = await db.get_user_by_id(guest_id) or pa._purge_user(guest_id, "")
    try:
        resp = await sw.call_agent(db, guest, rec, "POST", EXPIRE_PATH,
                                   json_body={"before": before.isoformat()},
                                   timeout=EXPIRE_TIMEOUT_S)
    except HTTPException as exc:
        log.info("An agent didn't delete a visitor's old conversations", agent=rec.slug,
                 status=exc.status_code)
        return None
    try:
        counts = resp.json()
    except ValueError:
        counts = None
    return counts if isinstance(counts, dict) else {}


async def run_once(db, now: datetime | None = None) -> dict:
    """One round over every public page: ``{"pages", "visitors", "sessions"}``
    — pages with a limit, visitors asked about, conversations deleted."""
    from captain_claw.flight_deck import agent_sharing as sharing
    from captain_claw.flight_deck import usage_quota

    now = now or datetime.now(UTC)
    top = await deck_max(db)
    own = await db.creator_retention_days()
    out = {"pages": 0, "visitors": 0, "sessions": 0}
    if not top and not own:
        return out
    budget = GUESTS_PER_ROUND
    day = usage_quota.today()
    for row in await db.list_public_agents():
        days = effective(own.get(str(row["owner_id"]), 0), top)
        if not days:
            continue
        out["pages"] += 1
        ref, owner = str(row["agent_ref"]), str(row["owner_id"])
        try:
            rec = await asyncio.to_thread(sharing.resolve_agent_record, ref, strict=True)
        except sharing.RecordUnavailable:
            continue
        if rec is None or not rec.running:
            continue  # a later round, once it runs again
        guests = [str(c["user_id"]) for c in await db.list_public_codes(ref, owner, day)
                  if c.get("user_id")]
        before = now - timedelta(days=days)
        stale = await asyncio.to_thread(stale_guests, rec.slug, guests, before)
        for guest_id in (stale or [])[:budget]:
            budget -= 1
            out["visitors"] += 1
            counts = await _expire_on(db, rec, guest_id, before)
            if counts:
                out["sessions"] += int(counts.get("sessions") or 0)
        if budget <= 0:
            break
    if out["sessions"]:
        log.info("Deleted visitors' old conversations", **out)
    return out


async def maybe_run(db) -> dict | None:
    """A round when the last one was :data:`EVERY` ago or more (the reconcile
    loop calls this each pass); None when it isn't time yet."""
    if _running.locked():
        return None
    async with _running:
        raw = await db.get_system_setting(LAST_RUN)
        try:
            last = float(raw or 0)
        except ValueError:
            last = 0.0
        if time.time() - last < EVERY.total_seconds():
            return None
        await db.set_system_setting(LAST_RUN, str(time.time()))
        return await run_once(db)
