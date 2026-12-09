"""Creators mode: deck users who aren't admins make public agents
(docs/public-agents-creators-plan.md §5.1, §5.7).

Before this, only an admin could make an agent public. Now the deck's
``creators_mode`` (system config, like ``kiosk_mode``) says who else may:

* ``off`` — admins only, as before (the default);
* ``all`` — every person on the deck;
* ``selected`` — the people an admin marked (user metadata ``creator``), for
  example on approving them from the waitlist. ``creators_new_users`` marks
  accounts made from now on.

Admins are always creators. A public agent's guest never is.

**Trusted creators** (metadata ``creator_trusted``, set by an admin; admins
always are) may also turn on what can reach into a visitor's own things: the
agent working in the visitor's Chrome, and links in apps and HTML files that
open windows outside their sandbox. Everyone else's pages run without them.

**Held pages.** When someone stops being a creator (the mode changed, their
mark was taken off, they stopped being an admin), their pages pause for the
deck: ``public_agents.held = "not_creator"``, apart from the owner's own
pause, which they can't lift. Becoming a creator again releases them.
:func:`resync` keeps that true; it runs at start and after each such change.

**Suspended creators** (metadata ``creator_suspended``: the admin's reason,
when and who; plan §5.6): an admin stops one creator at once, whatever the
mode or their mark says. They aren't a creator while it lasts — no publishing,
no new codes — and every page of theirs is held (``held = "suspended"``), with
the reason in their panel and on their Line. Lifting it releases the pages
(still held when they aren't a creator for another reason). Admins can't be
suspended.

**Addresses.** A creator who isn't an admin can't give a page an address that
passes for the deck or its operator (:func:`refused_slug`): words like
"admin", "official" or "support" as one of its parts, the deck's own name,
and whatever an admin adds (``creators_reserved``).

**Studio** (plan §5.4): a creator who isn't an admin works in Studio — their
agents, their pages and their usage, nothing else of the deck's — while
creators mode is on. They stay there when suspended or no longer a creator but
still have pages, to read why and look after them. ``creators_full_captain``
lets them open the full Captain from there too (:func:`studio_state`).

**Who pays for visitors** (usage_quota.py): a creator's visitors spend from a
pot of their own (:func:`visitor_caps`), never from the creator's allowance,
and all non-admin creators' visitors together stop at the deck breaker
(``creators_visitor_tokens_per_day``) on the deck's keys.
"""

from __future__ import annotations

import json
import re
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

MODES = ("off", "all", "selected")
FLAG = "creator"                 # user metadata: a creator under "selected"
TRUSTED = "creator_trusted"      # user metadata: the features in the module notes
SUSPENDED = "creator_suspended"  # user metadata: {"reason", "at", "by"}, set by an admin
HELD_NOT_CREATOR = "not_creator"
HELD_SUSPENDED = "suspended"
# The holds this module sets and lifts; any other reason is someone else's.
_OWN_HOLDS = ("", HELD_NOT_CREATOR, HELD_SUSPENDED)
SUSPENSION_REASON_MAX = 500

NOT_CREATOR_DETAIL = ("Only creators can make an agent public on this deck. "
                      "Ask an admin to make you one.")
RESERVED_DETAIL = "That address is kept for the deck. Pick another one."
TRUST_DETAIL = "Only creators an admin trusts can turn this on for their visitors."
SUSPENDED_DETAIL = "An admin suspended you as a creator, so you can't publish on this deck right now."
ADMIN_SUSPEND_DETAIL = "Admins can't be suspended as creators. Take away their admin role first."
HELD_TEXT = {
    HELD_NOT_CREATOR: ("The deck paused this page: you can't publish on this deck right now. "
                       "Ask an admin to make you a creator again."),
    HELD_SUSPENDED: ("An admin suspended you as a creator, so your public pages are paused and you "
                     "can't publish."),
}

# A page address's parts that pass for the deck or its operator (§5.7).
RESERVED_WORDS = frozenset({
    "admin", "admins", "administrator", "official", "support", "login", "logon", "signin",
    "password", "passwords", "billing", "security", "verify", "verification", "staff",
    "moderator", "captain",
})
# Whole addresses kept for the deck (any of their parts is fine elsewhere).
RESERVED_EXACT = frozenset({"help", "account", "accounts", "team", "system", "root", "deck",
                            "flight-deck", "owner", "operator", "mod"})
RESERVED_EXTRA_MAX = 200         # entries an admin may add
RESERVED_ENTRY_MAX = 48
_ENTRY_RE = re.compile(r"[^a-z0-9]+")


# ── Who ───────────────────────────────────────────────────────────────────


def _meta(user: dict | None) -> dict:
    raw = (user or {}).get("metadata")
    if isinstance(raw, dict):
        return raw
    try:
        meta = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _guest(user: dict) -> bool:
    from captain_claw.flight_deck.auth import is_public_guest

    return is_public_guest(user)


def is_admin(user: dict | None) -> bool:
    return bool(user) and str(user.get("role") or "") == "admin" and not _guest(user)


def suspension(user: dict | None) -> dict | None:
    """An admin's suspension of ``user`` as a creator — ``{"reason", "at",
    "by"}`` (by: the admin's id) — or None. Admins never are."""
    if not user or _guest(user) or str(user.get("role") or "") == "admin":
        return None
    s = _meta(user).get(SUSPENDED)
    if not isinstance(s, dict):
        return None
    return {"reason": str(s.get("reason") or "")[:SUSPENSION_REASON_MAX],
            "at": str(s.get("at") or ""), "by": str(s.get("by") or "")}


def clean_reason(value: object) -> str:
    """A suspension's reason as the creator will read it: one paragraph."""
    return " ".join(str(value or "").split())[:SUSPENSION_REASON_MAX]


def held_text(held: str, owner: dict | None = None) -> str:
    """What the owner of a page held by the deck is told, with the admin's
    reason when they were suspended."""
    text = HELD_TEXT.get(held, "")
    if held == HELD_SUSPENDED:
        reason = (suspension(owner) or {}).get("reason") or ""
        if reason:
            text += f" The reason they gave: “{reason}”"
        text += " Ask an admin if you think it's a mistake."
    return text


def refusal_detail(user: dict | None) -> str:
    """Why ``user`` may not publish: suspended, or not a creator."""
    return SUSPENDED_DETAIL if suspension(user) else NOT_CREATOR_DETAIL


def is_creator(user: dict | None, cfg: dict) -> bool:
    """Whether ``user`` may make agents public under the deck config ``cfg``."""
    if not user or _guest(user):
        return False
    if str(user.get("role") or "") == "admin":
        return True
    if suspension(user) is not None:
        return False
    mode = cfg.get("creators_mode")
    if mode == "all":
        return True
    if mode == "selected":
        return _meta(user).get(FLAG) is True
    return False


def in_studio(user: dict | None, cfg: dict, *, has_pages: bool = False) -> bool:
    """Whether ``user`` works in Studio under the deck config ``cfg``: someone
    who isn't an admin, with creators mode on, who is a creator — or was one:
    suspended, or with pages of their own (``has_pages``)."""
    if not user or _guest(user) or is_admin(user):
        return False
    if cfg.get("creators_mode") not in ("all", "selected"):
        return False
    return is_creator(user, cfg) or suspension(user) is not None or has_pages


async def studio_state(db, user: dict) -> dict:
    """What the frontend needs to know at sign-in: ``on`` — they land in
    Studio; ``full_captain`` — they may open the full Captain from it."""
    from captain_claw.flight_deck import public_agents

    off = {"on": False, "full_captain": False}
    if not public_agents.public_active() or is_admin(user):
        return off
    try:
        fresh = await _fresh(db, user)
        cfg = await deck_config(db)
        pages = cfg.get("creators_mode") in ("all", "selected") and bool(
            await db.list_public_agents(str(fresh.get("id") or "")))
        if not in_studio(fresh, cfg, has_pages=pages):
            return off
        return {"on": True, "full_captain": bool(cfg.get("creators_full_captain"))}
    except Exception as exc:  # noqa: BLE001 — the usual layout rather than none
        log.warning("Could not tell whether the user works in Studio", error=type(exc).__name__)
        return off


def is_trusted(user: dict | None) -> bool:
    """Whether ``user``'s pages may use the features in the module notes."""
    if not user or _guest(user):
        return False
    return str(user.get("role") or "") == "admin" or _meta(user).get(TRUSTED) is True


def clean_mode(value: object) -> str:
    if value not in MODES:
        raise ValueError(f"creators_mode must be one of: {', '.join(MODES)}")
    return str(value)


async def deck_config(db) -> dict:
    from captain_claw.flight_deck.admin_routes import _load_system_config

    return _load_system_config(await db.get_system_setting("fd:system-config"))


async def _fresh(db, user: dict) -> dict:
    """``user``'s row as stored now (role and metadata), else what was given."""
    try:
        row = await db.get_user_by_id(str(user.get("id") or ""))
    except Exception:  # noqa: BLE001 — the caller's copy rather than a refusal
        row = None
    return row or user


async def may_publish(db, user: dict) -> bool:
    return is_creator(await _fresh(db, user), await deck_config(db))


async def owner_trusted(db, owner_id: str) -> bool:
    """Whether the owner behind a public agent row is a trusted creator."""
    try:
        user = await db.get_user_by_id(str(owner_id or ""))
    except Exception:  # noqa: BLE001 — fail closed: the features stay off
        return False
    return is_trusted(user)


async def owner_admin(db, owner_id: str) -> bool:
    try:
        return is_admin(await db.get_user_by_id(str(owner_id or "")))
    except Exception:  # noqa: BLE001 — fail closed: treated as a creator
        return False


# ── How many ─────────────────────────────────────────────────────────────


def page_cap(user: dict) -> int | None:
    """Public pages ``user`` may run at once: their plan's
    ``max_public_agents`` (with an admin's override), None for admins."""
    if is_admin(user):
        return None
    from captain_claw.flight_deck.rate_limiter import STANDALONE_MODE, get_user_limits

    if STANDALONE_MODE:
        return None
    try:
        return max(0, int(get_user_limits(user).get("max_public_agents", 0) or 0))
    except (TypeError, ValueError):
        return 0


def reply_cap(user: dict | None) -> int | None:
    """Visitors' replies at once across all of ``user``'s public agents: their
    plan's ``replies_at_once`` with an admin's override (0: no limit of their
    own). None for admins and a deck without plans: the visitor line's
    ``per_owner`` applies instead (public_line.py)."""
    if not user or is_admin(user):
        return None
    from captain_claw.flight_deck.rate_limiter import STANDALONE_MODE, get_user_limits

    if STANDALONE_MODE:
        return None
    try:
        return max(0, int(get_user_limits(user).get("replies_at_once", 0) or 0))
    except (TypeError, ValueError):
        return 0


def visitor_caps(user: dict | None) -> tuple[int, int] | None:
    """What all of ``user``'s public agents' visitors may spend a day together
    (usage_quota's visitor pot): ``(messages, tokens)`` from their plan's
    ``visitor_messages_per_day`` / ``visitor_tokens_per_day`` with an admin's
    override, 0 = unlimited. None for admins and a deck without plans."""
    if not user or is_admin(user):
        return None
    from captain_claw.flight_deck.rate_limiter import STANDALONE_MODE, get_user_limits

    if STANDALONE_MODE:
        return None
    limits = get_user_limits(user)
    out = []
    for key in ("visitor_messages_per_day", "visitor_tokens_per_day"):
        try:
            out.append(max(0, int(limits.get(key, 0) or 0)))
        except (TypeError, ValueError):
            out.append(0)
    return out[0], out[1]


def cap_detail(user: dict, cap: int) -> str:
    from captain_claw.flight_deck.rate_limiter import get_user_plan

    pages = "public page" if cap == 1 else "public pages"
    return (f"Your {get_user_plan(user)} plan runs {cap} {pages} at once. Make one private "
            "first, or ask an admin for more.")


async def check_cap(db, user: dict, ref: str) -> None:
    """ValueError (the person's text) when making ``ref`` public would run
    more pages than ``user``'s plan allows."""
    fresh = await _fresh(db, user)
    cap = page_cap(fresh)
    if cap is None:
        return
    live = [r for r in await db.list_public_agents(str(fresh["id"]))
            if r.get("enabled") and r["agent_ref"] != ref]
    if len(live) >= cap:
        raise ValueError(cap_detail(fresh, cap))


# ── Addresses ────────────────────────────────────────────────────────────


def _entry(value: str) -> str:
    return _ENTRY_RE.sub("-", value.lower()).strip("-")[:RESERVED_ENTRY_MAX].strip("-")


def clean_reserved(value: object) -> str:
    """An admin's extra reserved words: comma, space or line separated, each
    turned into address form; at most RESERVED_EXTRA_MAX. ValueError else."""
    if not isinstance(value, str):
        raise ValueError("creators_reserved must be text")
    seen: list[str] = []
    for part in re.split(r"[,\n;]+", value):
        word = _entry(part.strip())
        if word and word not in seen:
            seen.append(word)
    if len(seen) > RESERVED_EXTRA_MAX:
        raise ValueError(f"At most {RESERVED_EXTRA_MAX} reserved words")
    return ", ".join(seen)


def _sequences(cfg: dict) -> list[str]:
    """Reserved addresses of more than one part: the deck's name, and an
    admin's entries with a hyphen."""
    out = []
    name = _entry(str(cfg.get("instance_name") or ""))
    if name:
        out.append(name)
    for word in str(cfg.get("creators_reserved") or "").split(","):
        word = word.strip()
        if word:
            out.append(word)
    return out


def refused_slug(slug: str, cfg: dict) -> bool:
    """Whether a page address passes for the deck or its operator (for a
    creator who isn't an admin)."""
    if not slug:
        return False
    if slug in RESERVED_EXACT:
        return True
    parts = slug.split("-")
    if any(p in RESERVED_WORDS for p in parts):
        return True
    padded = f"-{slug}-"
    return any(f"-{seq}-" in padded for seq in _sequences(cfg))


def creator_slug(suggested: str, cfg: dict) -> str:
    """A suggested address (from the agent's name) without what
    :func:`refused_slug` keeps for the deck: those parts left out, "agent"
    if nothing usable is left."""
    if not refused_slug(suggested, cfg):
        return suggested
    kept = [p for p in suggested.split("-")
            if p and p not in RESERVED_WORDS and not refused_slug(p, cfg)]
    slug = "-".join(kept)
    return slug if slug and not refused_slug(slug, cfg) else "agent"


# ── Holds ────────────────────────────────────────────────────────────────


async def sync_holds(db, owner_id: str | None = None) -> dict[str, list[str]]:
    """Hold the pages of owners who may no longer publish, release those of
    owners who may again (every owner's, or ``owner_id``'s). Another reason
    to hold a page is left alone. Returns the open pages just ``held`` and
    just ``released``."""
    cfg = await deck_config(db)
    owners: dict[str, Any] = {}
    out: dict[str, list[str]] = {"held": [], "released": []}
    for row in await db.list_public_agents(owner_id):
        held = str(row.get("held") or "")
        if held not in _OWN_HOLDS:
            continue
        oid = str(row["owner_id"])
        if oid not in owners:
            owners[oid] = await db.get_user_by_id(oid)
        if suspension(owners[oid]) is not None:
            want = HELD_SUSPENDED
        else:
            want = "" if is_creator(owners[oid], cfg) else HELD_NOT_CREATOR
        if want == held:
            continue
        await db.set_public_agent_held(row["agent_ref"], want)
        log.info("Public agent held for the deck" if want else "Public agent released",
                 agent=row["agent_ref"], reason=want or held)
        if row.get("enabled"):
            out["held" if want else "released"].append(row["agent_ref"])
    return out


async def resync(db, owner_id: str | None = None) -> dict[str, list[str]]:
    """:func:`sync_holds`, then the pages just held close to visitors, the
    sign-in page's list follows, and the agents of pages held or released
    are told (their note on their page)."""
    from captain_claw.flight_deck import public_agents as pa
    from captain_claw.flight_deck import studio_guard

    studio_guard.forget(owner_id)  # who works only in Studio may have changed too
    none: dict[str, list[str]] = {"held": [], "released": []}
    if not pa.public_active():
        return none
    try:
        changed = await sync_holds(db, owner_id)
    except Exception as exc:  # noqa: BLE001 — never fails the admin's change
        log.warning("Could not update held public pages", error=type(exc).__name__)
        return none
    from captain_claw.flight_deck import public_agent_routes as par

    par._forget_listing()
    for ref in changed["held"]:
        await par._close_guests(ref, 4423, "This agent is taking a break. Try again later.")
    for ref in changed["held"] + changed["released"]:
        await par._refresh_members(db, ref)
    return changed
