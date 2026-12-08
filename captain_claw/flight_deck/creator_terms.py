"""The deck's terms for creators (creators mode C7, plan §5.8).

A creator who isn't an admin accepts the deck's terms before their first
public page goes public, and again after the terms change, before the next.
Admins run the deck: they set the terms and never accept them.

* **The text.** Flight Deck ships a short default (:data:`DEFAULT_TEXT`); an
  admin replaces it in Settings → Creators. Stored in the system setting
  :data:`SETTING` once an admin has saved any: ``{"text", "version", "at",
  "by"}``. Saving different text makes a new version (one more than the
  last); blank text goes back to the default, also as a new version.
* **Acceptance.** User metadata :data:`META_KEY`: ``{"version", "at"}`` — the
  version they accepted and when. Only the current version may be accepted,
  so a creator who read an older one is asked again.
* **Where it binds.** Making a page public (``public_agent_routes``): a
  creator who hasn't accepted the current version is refused with
  ``{"code": "terms", "version"}``, and Studio shows the terms to accept.
  Pages already public stay up when the terms change.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from captain_claw.flight_deck import creators

SETTING = "fd:creator-terms"
META_KEY = "creator_terms"
DEFAULT_VERSION = 1
TEXT_MAX = 20_000

TERMS_DETAIL = "Read and accept the deck's terms for creators before your page goes public."
STALE_DETAIL = "The terms changed while you were reading them. Read the new version and accept it."
TOO_LONG_DETAIL = f"The terms are at most {TEXT_MAX:,} characters"

DEFAULT_TEXT = """\
Terms for creators

You make public agents on this deck; its admins run it. By making a page public, you agree to these terms.

1. Your agents are yours to answer for. You decide what they do and say. Check what they tell visitors.

2. Be honest with visitors. Say what your agent is for. Don't pass it off as a real person, as someone else, or as this deck's own service.

3. Nothing harmful. No illegal content, harassment, scams or malware. Don't use your agents to collect passwords, payment card details or official identity numbers.

4. Visitors' data. You can read your visitors' conversations. Use them only to run and improve your agents; don't sell them or pass them on. Visitors can delete their data at any time, and their conversations are deleted after the time you or the deck set.

5. Stay within your limits. Keep to your plan. Don't try to get around its limits or to reach other people's agents or data.

6. The admins may step in. They may pause a page, take it down or suspend you as a creator if a page breaks these terms or harms visitors or the deck. When they take a page down or suspend you, they give the reason.

7. When these terms change, you're asked to accept the new version before you next make a page public.
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def clean_text(value: object) -> str:
    """Terms as stored: trimmed, Unix line ends, no runs of blank lines.
    ValueError past :data:`TEXT_MAX`."""
    if not isinstance(value, str):
        raise ValueError("The terms must be text")
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(ln.rstrip() for ln in text.strip().split("\n")))
    if len(text) > TEXT_MAX:
        raise ValueError(TOO_LONG_DETAIL)
    return text


def _stored(raw: str | None) -> dict | None:
    try:
        data = json.loads(raw or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        return None
    try:
        version = int(data.get("version") or 0)
    except (TypeError, ValueError):
        return None
    return {**data, "version": version} if version >= 1 else None


async def current(db) -> dict:
    """The terms now: ``{"version", "text", "custom", "at"}`` (custom: an
    admin's own text; at: when it was saved, '' for the default)."""
    s = _stored(await db.get_system_setting(SETTING))
    if s is None:
        return {"version": DEFAULT_VERSION, "text": DEFAULT_TEXT.strip(), "custom": False, "at": ""}
    text = s["text"] or DEFAULT_TEXT.strip()
    return {"version": s["version"], "text": text, "custom": bool(s["text"]), "at": str(s.get("at") or "")}


async def save(db, value: object, by: str) -> tuple[int, int] | None:
    """An admin's terms (blank: the default again). ``(old version, new
    version)``, or None when the text didn't change."""
    text = clean_text(value)
    now = await current(db)
    if (text or DEFAULT_TEXT.strip()) == now["text"]:
        return None  # what creators read stays the same
    version = now["version"] + 1
    await db.set_system_setting(SETTING, json.dumps(
        {"text": text, "version": version, "at": _now(), "by": str(by or "")}))
    return now["version"], version


def accepted(user: dict | None) -> dict | None:
    """The version ``user`` accepted and when, else None."""
    a = creators._meta(user).get(META_KEY) if user else None
    if not isinstance(a, dict):
        return None
    try:
        version = int(a.get("version") or 0)
    except (TypeError, ValueError):
        return None
    return {"version": version, "at": str(a.get("at") or "")} if version >= 1 else None


def bound(user: dict | None) -> bool:
    """Whether ``user`` publishes under the terms: a creator who isn't an
    admin (the deck's admins set the terms)."""
    return bool(user) and not creators.is_admin(user) and not creators._guest(user)


async def needed(db, user: dict | None, terms: dict | None = None) -> int:
    """The version ``user`` must accept before a page goes public, else 0."""
    if not bound(user):
        return 0
    terms = terms or await current(db)
    a = accepted(user)
    return 0 if a is not None and a["version"] == terms["version"] else terms["version"]


async def accept(db, user: dict, version: object) -> dict:
    """``user`` accepts ``version``, which must be the current one
    (ValueError :data:`STALE_DETAIL` otherwise). Returns what was stored."""
    terms = await current(db)
    try:
        wanted = int(version)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(STALE_DETAIL) from None
    if wanted != terms["version"]:
        raise ValueError(STALE_DETAIL)
    fresh = await db.get_user_by_id(str(user["id"])) or user
    meta = dict(creators._meta(fresh))
    meta[META_KEY] = {"version": wanted, "at": _now()}
    await db.update_user(str(fresh["id"]), metadata=json.dumps(meta))
    return meta[META_KEY]


async def view(db, user: dict) -> dict:
    """What Studio shows: the terms now, the version they accepted and
    when, and whether they must accept before publishing."""
    terms = await current(db)
    return {"version": terms["version"], "text": terms["text"], "updated_at": terms["at"],
            "accepted": accepted(user), "needed": bool(await needed(db, user, terms))}
