"""Creator pages (creators mode, C5; docs/public-agents-creators-plan.md §5.5).

Each creator may have a page of their own at ``/u/<handle>``: their name,
picture and a one-line bio, then their public agents that are ``listed`` and
open now. For a creator who isn't an admin, "listed" means "on my page"; the
deck's sign-in page shows admins' listed agents and creators' an admin
featured (``public_agents.featured``).

**Handles.** One namespace, apart from page addresses (``/a/``): the same
rules as a page's address (:func:`public_agents.clean_slug`) and, for a
creator who isn't an admin, the same words kept for the deck
(:func:`creators.refused_slug`). A handle let go — changed, taken away, or its
account removed — stays held for :data:`HOLD` so nobody can take it over at
once; meanwhile its old address leads to the creator's new one, and they may
take it back. At most :data:`CHANGES` changes in :data:`WINDOW`.

**What the page shows anyone** (:func:`page_view`): the creator's display
name (never their email), bio and picture, the deck's name, and for each
agent what the sign-in page would show (:func:`public_agents.listing_view`).
A creator who is suspended, or isn't a creator now, has no page.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import creators
from captain_claw.flight_deck import public_agents as pa
from captain_claw.logging import get_logger

log = get_logger(__name__)

HOLD = timedelta(days=30)        # a handle let go stays its creator's this long
WINDOW = timedelta(days=30)      # changes counted over this
CHANGES = 3                      # changes allowed in WINDOW
BIO_MAX = 160
PATH = "/u/{handle}"
PICTURE_PATH = "/fd/public/creators/{handle}/picture"
_IMAGE_ID = re.compile(r"[0-9a-f]{32}")
EMOJI_MAX = 16

TAKEN_DETAIL = "That address is taken. Pick another one."
TOO_SOON_DETAIL = ("You've changed your page's address {n} times in {days} days. "
                   "You can change it again on {when}.")


def _now() -> datetime:
    return datetime.now(UTC)


# ── Cleaning what a creator sends ─────────────────────────────────────────


def clean_handle(value: object, cfg: dict, *, admin: bool) -> str:
    """A handle as kept: the page address rules, and the deck's own words
    for anyone but an admin. '' (none) is allowed. ValueError else."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return ""
    handle = pa.clean_slug(value)
    if not admin and creators.refused_slug(handle, cfg):
        raise ValueError(creators.RESERVED_DETAIL)
    return handle


def clean_bio(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("The bio must be text")
    return pa.one_line(value, BIO_MAX)


def clean_picture(value: object) -> tuple[dict, str | None]:
    """A picture a creator sends: ``({"emoji"}, None)``, ``({"image": id},
    "<mime>;<base64>")`` for an uploaded one (a PNG, JPEG or WebP data URL,
    checked as an agent's picture is; its id a hash of its bytes), or
    ``({}, "")`` for none. ValueError else."""
    if value is None or value == {}:
        return {}, ""
    if not isinstance(value, dict):
        raise ValueError("Invalid picture")
    emoji, image = value.get("emoji"), value.get("image")
    if isinstance(emoji, str) and emoji.strip() and len(emoji.strip()) <= EMOJI_MAX:
        return {"emoji": emoji.strip()}, ""
    if isinstance(image, str) and image.startswith("data:"):
        mime, raw = _image(image)
        return ({"image": hashlib.sha256(raw).hexdigest()[:32]},
                f"{mime};{base64.b64encode(raw).decode('ascii')}")
    raise ValueError("Invalid picture")


def _image(data_url: str) -> tuple[str, bytes]:
    from captain_claw.flight_deck import agent_avatar_routes as av

    if len(data_url) > av.MAX_BYTES * 2:
        raise ValueError("That picture is too large")
    m = av._DATA_URL.match(data_url.strip())
    if not m:
        raise ValueError("A PNG, JPEG or WebP picture, please")
    mime = m.group(1)
    try:
        raw = base64.b64decode(re.sub(r"\s+", "", m.group(2)), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("That picture could not be read") from None
    if not raw or len(raw) > av.MAX_BYTES:
        raise ValueError("That picture is too large" if raw else "That picture is empty")
    if not av._looks_like(mime, raw):
        raise ValueError("That file is not the picture it says it is")
    return mime, raw


def load_picture(raw: object) -> dict:
    """The stored picture: ``{"emoji"}``, ``{"image": id}`` or ``{}``."""
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return {}
    if not isinstance(value, dict):
        return {}
    emoji, image = value.get("emoji"), value.get("image")
    if isinstance(emoji, str) and emoji.strip() and len(emoji.strip()) <= EMOJI_MAX:
        return {"emoji": emoji.strip()}
    if isinstance(image, str) and _IMAGE_ID.fullmatch(image):
        return {"image": image}
    return {}


async def read_image(db, user_id: str) -> tuple[str, bytes] | None:
    """``(mime, bytes)`` of the picture a creator uploaded for their page."""
    from captain_claw.flight_deck import agent_avatar_routes as av

    stored = await db.get_creator_image(user_id)
    if not stored or ";" not in stored:
        return None
    mime, b64 = stored.split(";", 1)
    try:
        raw = base64.b64decode(b64)
    except (binascii.Error, ValueError):
        return None
    return (mime if mime in av.IMAGE_TYPES else "application/octet-stream"), raw


# ── A creator's handle ────────────────────────────────────────────────────


class HandleTaken(ValueError):
    pass


class TooSoon(ValueError):
    pass


async def set_handle(db, user: dict, handle: str) -> str:
    """Give ``user`` the (clean) handle, '' to take theirs away. Returns
    their old one. HandleTaken / TooSoon with what to tell them."""
    now = _now()
    try:
        return await db.set_creator_handle(
            str(user["id"]), handle, held_after=(now - HOLD).isoformat(),
            window_after=(now - WINDOW).isoformat(), max_changes=CHANGES)
    except OverflowError as exc:
        free = datetime.fromisoformat(str(exc.args[0])) + WINDOW
        when = f"{free.day} {free.strftime('%B')}"
        raise TooSoon(TOO_SOON_DETAIL.format(n=CHANGES, days=WINDOW.days, when=when)) from None
    except ValueError as exc:
        if str(exc) == "taken":
            raise HandleTaken(TAKEN_DETAIL) from None
        raise


async def profile(db, user: dict) -> dict:
    """What Studio shows of the creator's page: its handle and address, their
    name, bio and picture, the handles they let go that are still held for
    them, and when they may change it next (None: now)."""
    uid = str(user["id"])
    rows = await db.list_creator_handles(uid)
    now = _now()
    current = next((r["handle"] for r in rows if not r["released_at"]), "")
    held, recent = [], []
    for r in rows:
        if not r["released_at"]:
            continue
        at = datetime.fromisoformat(r["released_at"])
        if at > now - HOLD:
            held.append({"handle": r["handle"], "until": (at + HOLD).isoformat(timespec="seconds")})
        if at > now - WINDOW:
            recent.append(at)
    recent.sort()
    stored = await db.get_creator_profile(uid)
    return {
        "handle": current,
        "path": PATH.format(handle=current) if current else "",
        "name": pa.one_line(user.get("display_name") or "", pa.PROVENANCE_NAME_MAX),
        "bio": str(stored.get("bio") or ""),
        "picture": load_picture(stored.get("picture")),
        "held": held,
        "next_change": ((recent[0] + WINDOW).isoformat(timespec="seconds")
                        if current and len(recent) >= CHANGES else None),
        "changes": {"max": CHANGES, "days": WINDOW.days, "hold_days": HOLD.days},
    }


# ── The page ──────────────────────────────────────────────────────────────


async def owner_of(db, handle: str) -> tuple[dict | None, str]:
    """``(the creator, their handle now)`` for an address: their own handle,
    or one they let go that's still held (its address leads to their new
    one). ``(None, "")`` when no page is there: unknown, free again, its
    account gone or a guest, or its creator suspended or not a creator now."""
    row = await db.get_creator_handle(handle)
    if row is None:
        return None, ""
    if row["released_at"]:
        if datetime.fromisoformat(row["released_at"]) <= _now() - HOLD:
            return None, ""
    user = await db.get_user_by_id(str(row["user_id"]))
    if user is None or creators._guest(user):
        return None, ""
    if not creators.is_creator(user, await creators.deck_config(db)):
        return None, ""
    now_handle = handle if not row["released_at"] else await db.current_creator_handle(str(user["id"]))
    return (user, now_handle) if now_handle else (None, "")


def picture_view(handle: str, picture: dict) -> dict | None:
    if picture.get("emoji"):
        return {"emoji": picture["emoji"]}
    if picture.get("image"):
        return {"image": PICTURE_PATH.format(handle=handle) + "?v=" + picture["image"][:12]}
    return None


async def page_agents(db, owner_id: str) -> list[dict]:
    """The creator's agents their page shows: listed, on, open now, as the
    sign-in page would show each (oldest first)."""
    out = []
    for row in await db.list_public_agents(owner_id):
        if not row.get("enabled") or not row.get("listed") or pa.closed(row):
            continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
        view = pa.listing_view(row, rec, picture=await pa.agent_picture(db, row, rec))
        if view is not None:
            out.append(view)
    return out


async def page_view(db, handle: str) -> dict | None:
    """``/u/<handle>`` as anyone sees it: ``{"moved": <handle>}`` for an
    address the creator let go, None when no page is there."""
    user, now_handle = await owner_of(db, handle)
    if user is None:
        return None
    if now_handle != handle:
        return {"moved": now_handle}
    uid = str(user["id"])
    stored = await db.get_creator_profile(uid)
    cfg = await creators.deck_config(db)
    return {
        "handle": handle,
        "path": PATH.format(handle=handle),
        "name": pa.one_line(user.get("display_name") or "", pa.PROVENANCE_NAME_MAX) or "A creator",
        "bio": str(stored.get("bio") or ""),
        "picture": picture_view(handle, load_picture(stored.get("picture"))),
        "deck": pa.one_line(cfg.get("instance_name") or "Captain", pa.PROVENANCE_NAME_MAX),
        "agents": await page_agents(db, uid),
        "powered_by": pa.shows_powered_by(cfg),
    }


async def handle_of(db, owner_id: str) -> str:
    """The creator's handle when their page can be opened now, else ''
    (for a page's "Made by" line)."""
    try:
        handle = await db.current_creator_handle(owner_id)
        if not handle:
            return ""
        user, now_handle = await owner_of(db, handle)
        return now_handle if user is not None else ""
    except Exception:  # noqa: BLE001 — the line without its link
        return ""
