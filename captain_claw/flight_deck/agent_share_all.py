"""Share an agent with everyone on this deck.

The owner's switch (``PUT /fd/shares/everyone`` in ``share_routes``) gives
every account on the deck a chat-only member row for the agent, and every
account made later gets one as it is created (``FlightDeckDB.create_user``).
The rows are ordinary ``resource_shares`` rows marked ``via_all``, so
membership checks, member counts, revoking and the members file read them as
they read any share; turning the switch off removes only those rows.

Here: what follows a change of membership in bulk. A toggle refreshes the
agent's members file once (not once per person); new accounts refresh it at
most once per ``REFRESH_DELAY_S`` per agent. And the bells.
"""

from __future__ import annotations

import asyncio

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.logging import get_logger

log = get_logger(__name__)

# New accounts joining an agent's members, batched into one members-file
# refresh: a deck taking in many accounts at once rewrites it once.
REFRESH_DELAY_S = 30.0

_PENDING: dict[str, tuple[object, asyncio.Task]] = {}


async def refresh_members(db, ref: str) -> None:
    """Rewrite ``ref``'s members file and shared context now. Best-effort."""
    try:
        from captain_claw.flight_deck import context_packs

        await context_packs.refresh_agent(db, ref)
    except Exception as exc:
        log.warning("Could not update a shared agent's member list", error=type(exc).__name__)


def schedule_refresh(db, ref: str) -> None:
    """Refresh ``ref``'s members file ``REFRESH_DELAY_S`` from now; a call while
    one is pending joins it."""
    pending = _PENDING.get(ref)
    if pending is not None and not pending[1].done():
        return

    async def run() -> None:
        await asyncio.sleep(REFRESH_DELAY_S)
        # Out of the pending set before the refresh: an account made during it
        # schedules the next one.
        _PENDING.pop(ref, None)
        await refresh_members(db, ref)

    _PENDING[ref] = (db, asyncio.create_task(run()))


async def flush() -> None:
    """Run every pending refresh now."""
    pending = list(_PENDING.items())
    _PENDING.clear()
    for ref, (db, task) in pending:
        task.cancel()
        await refresh_members(db, ref)


async def notify(db, user_ids, title: str, body: str, ref: str) -> None:
    """One bell each. Best-effort, like every share bell."""
    for uid in user_ids:
        try:
            await db.add_notification(uid, "share", title, body=body,
                                      ref_type=sharing.AGENT_RESOURCE, ref_id=ref)
        except Exception:
            pass


def sharer_name(user: dict | None) -> str:
    user = user or {}
    return user.get("display_name") or user.get("email") or "A teammate"


async def on_user_created(db, user: dict, everyone: list[tuple[str, str]]) -> None:
    """``FlightDeckDB`` listener: a new account was given these agents. Tell
    them, and refresh each agent's members file soon. Silent while agent
    sharing is off, and for an agent that is gone or changed hands (its row
    gives no access then: membership is checked against the current owner)."""
    if not everyone or not sharing.sharing_active():
        return
    for ref, owner_id in everyone:
        try:
            rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
        except Exception:
            rec = None
        if rec is None or rec.owner != owner_id:
            continue
        owner = await db.get_user_by_id(owner_id)
        await notify(db, [user["id"]],
                     f"{sharer_name(owner)} shared the agent “{rec.name}” with you", rec.name, ref)
        schedule_refresh(db, ref)
