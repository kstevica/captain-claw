"""Per-user rate limiting for Flight Deck SaaS.

In standalone builds (PyInstaller, or the desktop app's deck), all limits are bypassed.
"""

from __future__ import annotations

import os
import sys
import json
import time
from collections import defaultdict
from typing import TYPE_CHECKING

from fastapi import HTTPException, Request, status

# Standalone mode — no rate limiting or plan restrictions: the PyInstaller build, or
# the desktop app's deck (FD_DESKTOP=1), which now also runs from an installed venv.
STANDALONE_MODE = (
    getattr(sys, "_MEIPASS", None) is not None
    or os.environ.get("FD_DESKTOP", "").lower() in ("1", "true", "yes")
)

if TYPE_CHECKING:
    from captain_claw.flight_deck.db import FlightDeckDB

# ── Plan tier definitions ──
#
# ``messages_per_day`` and ``tokens_per_day`` are the daily allowances a user's
# agents may spend (``usage_quota``): human messages from any channel, and LLM
# tokens of every turn their agents run. 0 means unlimited. A day is a UTC day.

DEFAULT_PLAN_LIMITS: dict[str, dict] = {
    "free": {
        "max_agents": 2,
        "max_storage_mb": 500,
        "requests_per_minute": 60,
        "spawns_per_hour": 5,
        "messages_per_day": 30,
        "tokens_per_day": 300_000,
        # Public pages a creator may run at once (creators.py; admins: no limit).
        "max_public_agents": 1,
        # Their visitors' replies at once, all their pages together (public_line.py;
        # admins: the line's per_owner). 0 = no limit of their own.
        "replies_at_once": 2,
        # What their visitors may spend a day, all their pages together (usage_quota's
        # visitor pot, apart from their own allowance; admins: no limit). 0 = unlimited.
        "visitor_messages_per_day": 200,
        "visitor_tokens_per_day": 1_000_000,
        # What teaching their agents may spend a day — exams, practice, reading their
        # documents, drafting lessons (usage_quota's training allowance, apart from
        # tokens_per_day). 0 = unlimited.
        "training_tokens_per_day": 2_000_000,
    },
    "premium": {
        # Raised from 10 → 20 so a single Agent Forge run can stand up a large
        # 10–15 agent team without the tail agents hitting the concurrent cap.
        # Per-user overrides (admin_routes) still apply on top of this.
        "max_agents": 20,
        "max_storage_mb": 5000,
        "requests_per_minute": 300,
        # A 15-agent forge is one burst; give headroom to iterate within an hour.
        "spawns_per_hour": 100,
        "messages_per_day": 300,
        "tokens_per_day": 3_000_000,
        # Public pages a creator may run at once (creators.py; admins: no limit).
        "max_public_agents": 5,
        # Their visitors' replies at once, all their pages together (public_line.py;
        # admins: the line's per_owner). 0 = no limit of their own.
        "replies_at_once": 6,
        # What their visitors may spend a day, all their pages together (usage_quota's
        # visitor pot, apart from their own allowance; admins: no limit). 0 = unlimited.
        "visitor_messages_per_day": 2_000,
        "visitor_tokens_per_day": 10_000_000,
        # What teaching their agents may spend a day (usage_quota's training allowance,
        # apart from tokens_per_day). 0 = unlimited.
        "training_tokens_per_day": 10_000_000,
    },
    "enterprise": {
        "max_agents": 100,
        "max_storage_mb": 50000,
        "requests_per_minute": 1000,
        "spawns_per_hour": 500,
        "messages_per_day": 0,
        "tokens_per_day": 0,
        # Public pages a creator may run at once (creators.py; admins: no limit).
        "max_public_agents": 50,
        # Their visitors' replies at once, all their pages together (public_line.py;
        # admins: the line's per_owner). 0 = no limit of their own.
        "replies_at_once": 20,
        # What their visitors may spend a day, all their pages together (usage_quota's
        # visitor pot, apart from their own allowance; admins: no limit). 0 = unlimited.
        "visitor_messages_per_day": 0,
        "visitor_tokens_per_day": 0,
        # What teaching their agents may spend a day (usage_quota's training allowance,
        # apart from tokens_per_day). 0 = unlimited.
        "training_tokens_per_day": 0,
    },
}

# Plan names that were renamed: users and stored limits under the old name
# read as the new one ("pro" became "premium").
PLAN_ALIASES: dict[str, str] = {"pro": "premium"}

# Runtime plan limits — starts as defaults, overwritten from DB on startup
PLAN_LIMITS: dict[str, dict] = {k: {**v} for k, v in DEFAULT_PLAN_LIMITS.items()}

PLAN_FIELDS = ("max_agents", "max_storage_mb", "requests_per_minute", "spawns_per_hour",
               "messages_per_day", "tokens_per_day", "max_public_agents", "replies_at_once",
               "visitor_messages_per_day", "visitor_tokens_per_day", "training_tokens_per_day")

DEFAULT_PLAN = "free"


def canonical_plan(plan: str | None) -> str:
    """*plan* under its current name (an old name maps to its new one)."""
    name = str(plan or "").strip().lower()
    return PLAN_ALIASES.get(name, name)


def load_plan_limits_from_db_sync(raw: str | None) -> None:
    """Load plan limits from a DB-stored JSON string. Called on startup."""
    if not raw:
        return
    try:
        stored = json.loads(raw)
        for plan_name, limits in stored.items():
            plan_name = canonical_plan(plan_name)
            if plan_name in PLAN_LIMITS and isinstance(limits, dict):
                for field in PLAN_FIELDS:
                    if field in limits:
                        PLAN_LIMITS[plan_name][field] = limits[field]
    except (json.JSONDecodeError, TypeError):
        pass


def update_plan_limits(plan: str, limits: dict) -> None:
    """Update a single plan's limits in memory."""
    if plan not in PLAN_LIMITS:
        PLAN_LIMITS[plan] = {**DEFAULT_PLAN_LIMITS.get(DEFAULT_PLAN, {})}
    for field in PLAN_FIELDS:
        if field in limits:
            PLAN_LIMITS[plan][field] = limits[field]


def get_plan_limits_json() -> str:
    """Serialize current plan limits for DB storage."""
    return json.dumps(PLAN_LIMITS)


def get_user_plan(user: dict) -> str:
    """Extract plan from user metadata, default to free."""
    try:
        meta = json.loads(user.get("metadata") or "{}")
        plan = canonical_plan(meta.get("plan") or DEFAULT_PLAN)
        return plan if plan in PLAN_LIMITS else DEFAULT_PLAN
    except (json.JSONDecodeError, TypeError, AttributeError):
        return DEFAULT_PLAN


def get_plan_limits(plan: str) -> dict:
    """Return limits for a plan tier."""
    return PLAN_LIMITS.get(plan, PLAN_LIMITS.get(DEFAULT_PLAN, {}))


def get_user_limits(user: dict) -> dict:
    """Return limits for a user, with per-user overrides from metadata."""
    plan = get_user_plan(user)
    limits = {**get_plan_limits(plan)}
    # Allow per-user overrides in metadata
    try:
        meta = json.loads(user.get("metadata") or "{}")
        for key in PLAN_FIELDS:
            if key in meta:
                limits[key] = meta[key]
    except (json.JSONDecodeError, TypeError):
        pass
    return limits


# ── In-memory sliding window rate limiter ──

class _SlidingWindow:
    """Simple sliding-window counter per user."""

    def __init__(self):
        self._requests: dict[str, list[float]] = defaultdict(list)

    def check(self, user_id: str, max_count: int, window_seconds: float) -> bool:
        """Return True if the request is allowed, False if rate limited."""
        now = time.monotonic()
        cutoff = now - window_seconds
        entries = self._requests[user_id]
        # Prune old entries
        self._requests[user_id] = [t for t in entries if t > cutoff]
        if len(self._requests[user_id]) >= max_count:
            return False
        self._requests[user_id].append(now)
        return True

    def count(self, user_id: str, window_seconds: float) -> int:
        """Return current count in the window."""
        now = time.monotonic()
        cutoff = now - window_seconds
        entries = self._requests[user_id]
        self._requests[user_id] = [t for t in entries if t > cutoff]
        return len(self._requests[user_id])


# Global rate limiter instances
_api_limiter = _SlidingWindow()
_spawn_limiter = _SlidingWindow()


def check_api_rate_limit(user: dict) -> None:
    """Check per-minute API rate limit. Raises 429 if exceeded."""
    if STANDALONE_MODE:
        return
    limits = get_user_limits(user)
    rpm = limits["requests_per_minute"]
    if not _api_limiter.check(user["id"], rpm, 60.0):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit reached ({rpm} requests a minute). Wait a minute, or ask your admin for a higher limit.",
        )


def check_spawn_rate_limit(user: dict) -> None:
    """Check per-hour agent spawn rate limit. Raises 429 if exceeded."""
    if STANDALONE_MODE:
        return
    limits = get_user_limits(user)
    sph = limits["spawns_per_hour"]
    if not _spawn_limiter.check(user["id"], sph, 3600.0):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"You've started {sph} new agents in the last hour, the most your plan allows. Wait a while, or ask your admin for a higher limit.",
        )


async def check_agent_count_limit(user: dict, current_count: int) -> None:
    """Check if user has reached their max agent count. Raises 403 if exceeded."""
    if STANDALONE_MODE:
        return
    limits = get_user_limits(user)
    max_agents = limits["max_agents"]
    if current_count >= max_agents:
        plan = get_user_plan(user)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Agent limit reached: your '{plan}' plan allows {max_agents} agents. Remove one, or ask your admin for a higher limit.",
        )
