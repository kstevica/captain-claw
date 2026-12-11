"""The public agents' audit log (creators mode, C6;
docs/public-agents-creators-plan.md §5.6).

Who changed what about public pages and the people who make them, and when:

* **publishing**: a page made public or private, paused or resumed, put on
  the deck's sign-in page by an admin or taken off it;
* **page**: its settings edited (look, address, limits, auto codes, other
  agents, connected tools, the sign-in page, replies at once);
* **creators**: a person marked a creator or not, trusted or not, given other
  creator limits, suspended or lifted; a page taken down or allowed again; a
  visitor's report closed; a creator's page address changed; a creator
  accepted the deck's terms or changed how long their visitors'
  conversations are kept;
* **deck**: the deck's creators settings, its terms for creators (the
  version, not the text) and the visitor line changed.

Each entry keeps the account that acted (only its id: names are read when the
log is shown, so a removed account isn't kept here by name), the page and the
person it's about, what changed — each field before and after, long text cut
short — and the reason an admin gave. Visitors' conversations, messages and
codes are never in it. Entries older than :data:`KEEP_DAYS` are dropped.

:func:`record` never fails the change it records.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

# Each action, and the kind the console filters it under.
ACTIONS: dict[str, str] = {
    "publish": "publishing",
    "unpublish": "publishing",
    "pause": "publishing",
    "resume": "publishing",
    "feature": "publishing",
    "unfeature": "publishing",
    "edit": "page",
    "telegram_on": "page",      # its own Telegram bot connected (public_telegram)
    "telegram_off": "page",
    "take_down": "creators",
    "allow": "creators",
    "suspend": "creators",
    "lift": "creators",
    "trust": "creators",
    "untrust": "creators",
    "creator_on": "creators",
    "creator_off": "creators",
    "limits": "creators",
    "report_closed": "creators",
    "handle": "creators",
    "terms_accepted": "creators",
    "retention": "creators",
    "deck_settings": "deck",
    "line_settings": "deck",
    "terms": "deck",
}
KINDS = ("publishing", "page", "creators", "deck")

TEXT_MAX = 200          # a value longer than this is cut, with "…"
CHANGES_MAX = 40        # fields one entry keeps
NOTE_MAX = 600
KEEP_DAYS = 730
PRUNE_EVERY = 200       # writes between two sweeps of old entries

# A page row's columns kept as they are; JSON columns are opened up below.
_PAGE_COLUMNS = ("slug", "daily_message_cap", "daily_token_cap", "listed", "line_limit")
_PAGE_JSON = ("auto_codes", "agents", "connections")

# A user's plan overrides that set what they may do as a creator.
CREATOR_LIMITS = ("max_public_agents", "replies_at_once", "visitor_messages_per_day",
                  "visitor_tokens_per_day")
# The deck's settings for creators (admin_routes system config).
DECK_SETTINGS = ("creators_mode", "creators_new_users", "creators_reserved",
                 "creators_visitor_tokens_per_day", "creators_full_captain", "creators_search",
                 "creators_retention_days", "creators_own_tokens_per_day",
                 "creators_training_tokens_per_day", "creators_max_agents",
                 "registration_open", "signup_daily_cap", "signup_block_disposable",
                 "signup_blocked_domains", "signup_verify_email", "signup_verify_via",
                 "signup_verify_sender")

_writes = 0


def _cut(value: Any) -> Any:
    """A value as the log keeps it: short text, numbers and flags as they are."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value if len(value) <= TEXT_MAX else value[:TEXT_MAX].rstrip() + "…"


def diff(before: dict, after: dict, keys: tuple[str, ...] | None = None) -> dict[str, list]:
    """``{key: [before, after]}`` for each key (all of both, or ``keys``) whose
    value changed; a key missing on one side counts as None."""
    names = keys if keys is not None else tuple(sorted(set(before) | set(after)))
    out: dict[str, list] = {}
    for k in names:
        old, new = before.get(k), after.get(k)
        if old != new:
            out[k] = [_cut(old), _cut(new)]
    return out


def _loads(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def page_changes(before: dict | None, after: dict | None) -> dict[str, list]:
    """What an edit changed on a public page: its settings (``title``,
    ``welcome``…), its columns, and its JSON columns key by key
    (``auto_codes.on``). Pausing is an action of its own, not an edit."""
    before, after = before or {}, after or {}
    out = diff(_loads(before.get("settings")), _loads(after.get("settings")))
    out.update(diff({k: before.get(k) for k in _PAGE_COLUMNS}, {k: after.get(k) for k in _PAGE_COLUMNS}))
    for col in _PAGE_JSON:
        for k, v in diff(_loads(before.get(col)), _loads(after.get(col))).items():
            out[f"{col}.{k}"] = v
    return out


async def record(db, actor: dict | None, action: str, *, ref: str = "", slug: str = "",
                 owner_id: str = "", changes: dict | None = None, note: str = "") -> None:
    """Add an entry: ``actor`` did ``action`` (to page ``ref`` at ``slug``,
    about the person ``owner_id``). ``actor`` None: the deck itself. Never raises."""
    global _writes
    try:
        if action not in ACTIONS:
            raise ValueError(action)
        from captain_claw.flight_deck import creators

        kept = dict(list((changes or {}).items())[:CHANGES_MAX])
        await db.add_public_audit(
            actor_id=str((actor or {}).get("id") or ""),
            actor_admin=bool(actor) and creators.is_admin(actor),
            action=action, agent_ref=ref, slug=slug, owner_id=str(owner_id or ""),
            changes=json.dumps(kept, ensure_ascii=False), note=str(note or "")[:NOTE_MAX])
        _writes += 1
        if _writes % PRUNE_EVERY == 0:
            await prune(db)
    except Exception as exc:  # noqa: BLE001 — the change stands without its entry
        log.warning("Public audit entry not written", action=action, error=type(exc).__name__)


async def new_account(db, actor: dict | None, user_id: str, meta: dict, note: str) -> None:
    """A new account that starts as a creator: ``creator_on``, with how it came."""
    from captain_claw.flight_deck import creators

    if meta.get(creators.FLAG) is True:
        await record(db, actor, "creator_on", owner_id=user_id, note=note)


def creator_state(meta: dict) -> dict:
    """What a user's metadata says about them as a creator, for :func:`user_changes`."""
    from captain_claw.flight_deck import creators

    return {"creator": meta.get(creators.FLAG) is True, "trusted": meta.get(creators.TRUSTED) is True,
            "plan": meta.get("plan"), **{k: meta.get(k) for k in CREATOR_LIMITS}}


async def user_changes(db, actor: dict, user_id: str, before: dict, after: dict) -> None:
    """Entries for an admin's change of a user: marked a creator or not, trusted
    or not, a plan or creator limits changed. ``before``/``after``: :func:`creator_state`."""
    if before["creator"] != after["creator"]:
        await record(db, actor, "creator_on" if after["creator"] else "creator_off", owner_id=user_id)
    if before["trusted"] != after["trusted"]:
        await record(db, actor, "trust" if after["trusted"] else "untrust", owner_id=user_id)
    changes = diff(before, after, ("plan", *CREATOR_LIMITS))
    if changes:
        await record(db, actor, "limits", owner_id=user_id, changes=changes)


async def prune(db) -> int:
    """Drop entries older than :data:`KEEP_DAYS`; how many went."""
    cutoff = (datetime.now(UTC) - timedelta(days=KEEP_DAYS)).isoformat(timespec="seconds")
    return await db.prune_public_audit(cutoff)
