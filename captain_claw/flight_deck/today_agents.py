"""Today's agents — when each was last used, what was talked about, what it can do.

The Today home lists the person's agents in two groups: the ones used in the
last two weeks and the rest. Next to each it says what they talked about and
what the agent can do. ``GET /fd/today/agents`` gives it that, per agent id
(the SPA's ``proc-<slug>`` for a process agent):

- ``last_used_at``: the later of the person's last message to it in this
  deck's chat (any lane) and the last time a conversation of theirs was filed
  under one of its topics (the agent's ``conversation_topics.db``, which
  also hears Telegram and WhatsApp). Scheduled runs are neither, so an agent
  that only runs on a schedule doesn't count as used. Epoch seconds, or null.
- ``topics``: the labels of its newest topics (the agent's own, never a
  member's or a visitor's), then the titles of the person's newest chat topic
  dividers here. Newest first, each once.
- ``can``: the titles of the "things I can do" cards the kiosk chat offers
  (``kiosk_skills.json``, written by ``agent_skills``), less the generic ones.
  Only what is already written: this read never asks a model for them.

Everything is read from disk and the deck's database, so a sleeping agent
stays asleep and a stopped one is read too. ``now`` is the deck's clock at
the read, so the home measures "the last two weeks" on the clock the times
were taken on. One answer per person is kept for ``_TTL`` seconds: the home
reads it every minute.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends

from captain_claw.flight_deck.auth import get_current_user, get_db
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/today", tags=["today"])

_TOPICS = 3          # topic labels per agent
_CAN = 3             # card titles per agent
_TTL = 90.0          # seconds one person's answer is kept
_CACHE: dict[str, tuple[float, dict]] = {}

# The cards every agent has, which say nothing about this one.
_GENERIC_CARDS = {"what can you do?"}


def _epoch(iso: str) -> float | None:
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _own_slugs(uid: str) -> list[str]:
    """The process agents the person owns (every one on a deck without sign-in)."""
    from captain_claw.flight_deck import serving_deck
    from captain_claw.flight_deck import server as srv

    out: list[str] = []
    for slug, entry in srv._load_process_registry().items():
        if not isinstance(entry, dict) or serving_deck.is_serving_entry(entry):
            continue
        if srv.AUTH_ENABLED and uid and str(entry.get("owner") or "") != uid:
            continue
        out.append(slug)
    return out


def _agent_topics(slug: str) -> list[tuple[str, float]]:
    """The agent's newest topic labels, each with when it was last talked
    about, newest first — the owner's topics only (a member's or a
    visitor's are theirs)."""
    from captain_claw.flight_deck import public_activity

    conn = public_activity._open_ro(public_activity._topics_db(slug))
    if conn is None:
        return []
    try:
        mine = "hidden = 0 AND (owner IS NULL OR owner IN ('', '?'))"
        try:
            rows = conn.execute(
                f"SELECT label, last_seen FROM topics WHERE {mine} ORDER BY last_seen DESC LIMIT ?",
                (_TOPICS * 2,)).fetchall()
        except sqlite3.OperationalError:
            # A store from before topics had owners: the agent adds the
            # column when it next starts. Everything in it is the owner's.
            mine = "hidden = 0"
            rows = conn.execute(
                f"SELECT label, last_seen FROM topics WHERE {mine} ORDER BY last_seen DESC LIMIT ?",
                (_TOPICS * 2,)).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    out: list[tuple[str, float]] = []
    for r in rows:
        label = " ".join(str(r["label"] or "").split())
        if label:
            out.append((label, _epoch(str(r["last_seen"] or "")) or 0.0))
    return out


def _can(slug: str) -> list[str]:
    """The titles of the agent's written skill cards, less the generic ones
    and the "Pick up <topic>" ones (its topics are said already)."""
    from captain_claw.flight_deck import agent_skills

    cache = agent_skills.read_cache(slug) or {}
    out: list[str] = []
    for card in cache.get("skills") or []:
        if not isinstance(card, dict) or card.get("source") == "topic":
            continue
        title = " ".join(str(card.get("title") or "").split())
        if title and title.casefold() not in _GENERIC_CARDS:
            out.append(title)
    return out[:_CAN]


def _once(items: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        key = x.casefold()
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out[:limit]


async def agents_digest(uid: str) -> dict[str, dict[str, Any]]:
    """Per agent id: ``last_used_at``, ``topics`` and ``can`` (see the module doc)."""
    try:
        chats = await get_db().chat_digest(uid)
    except Exception:
        log.warning("today agents: chat log not read", exc_info=True)
        chats = {}
    # Per agent: the person's last message, its topics with when, its cards.
    found: dict[str, dict[str, Any]] = {}
    for agent_id, chat in chats.items():
        found[agent_id] = {
            "last": _epoch(chat.get("last_user_at") or ""),
            "topics": [(t, _epoch(at) or 0.0) for t, at in chat.get("topics") or []],
            "can": [],
        }
    for slug in _own_slugs(uid):
        try:
            topics = _agent_topics(slug)
            can = _can(slug)
        except Exception:
            log.warning("today agents: agent not read", agent=slug, exc_info=True)
            continue
        entry = found.setdefault(f"proc-{slug}", {"last": None, "topics": [], "can": []})
        entry["topics"] += topics
        entry["can"] = can
        if topics and topics[0][1]:
            entry["last"] = max(entry["last"] or 0.0, topics[0][1])
    out: dict[str, dict[str, Any]] = {}
    for agent_id, entry in found.items():
        topics = sorted(entry["topics"], key=lambda t: t[1], reverse=True)
        out[agent_id] = {
            "last_used_at": entry["last"] or None,
            "topics": _once([t for t, _ in topics], _TOPICS),
            "can": entry["can"],
        }
    return out


@router.get("/agents")
async def today_agents(user: dict = Depends(get_current_user)) -> dict:
    uid = str(user.get("id") or "")
    now = time.monotonic()
    hit = _CACHE.get(uid)
    if hit and now - hit[0] < _TTL:
        return hit[1]
    body = {"agents": await agents_digest(uid), "now": time.time()}
    _CACHE[uid] = (now, body)
    return body
