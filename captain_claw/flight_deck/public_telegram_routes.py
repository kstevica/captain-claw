"""A public agent's own Telegram bot: its owner's routes (public_telegram.py).

    GET    /fd/public-telegram?ref=<agent_ref>   the bot, as its owner sees it
    PUT    /fd/public-telegram {ref, token}      connect a bot (checked with Telegram)
    DELETE /fd/public-telegram?ref=<agent_ref>   disconnect it

Each answers ``{connected, bot_username, bot_name, token_hint, link, status,
error, visitors}``; the token itself never comes back. The PUT body is read
by hand, so a malformed request never echoes the token into a log.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from captain_claw.flight_deck import public_audit
from captain_claw.flight_deck import public_telegram as pt
from captain_claw.flight_deck import telegram_shared as ts
from captain_claw.flight_deck.auth import get_current_user, get_db
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/public-telegram", tags=["public-agents"])

BODY_MAX = 4096
TOKEN_MAX = 200

BAD_TOKEN = "That doesn't look like a bot token. Copy the whole token @BotFather gave you."
SHARED_BOT = ("That's this deck's own Telegram bot. Make a new bot with @BotFather for this page "
              "and paste its token.")
BOT_TAKEN = "Another public agent already uses this bot. Make a new bot with @BotFather for this page."
NOT_SEALED = "This deck can't store a bot token safely right now. Ask the deck's admin."


def _at(username: object) -> str:
    """A bot as the audit log names it: its @username, never its token."""
    return f"@{username}" if username else ""


def _refuse(code: str, message: str) -> HTTPException:
    return HTTPException(400, {"code": code, "message": message})


async def _page(user: dict, ref: str) -> dict:
    """The caller's public agent row for ``ref``; 404 when it has none."""
    from captain_claw.flight_deck.public_agent_routes import _own_agent, _require_owner_side

    _require_owner_side(user)
    rec = await _own_agent(user, ref)
    row = await get_db().get_public_agent(rec.ref)
    if row is None or str(row.get("owner_id") or "") != str(user["id"]):
        raise HTTPException(404, "This agent has no public page")
    return row


@router.get("")
async def get_telegram(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    row = await _page(user, ref)
    return await pt.view(get_db(), row)


@router.put("")
async def put_telegram(request: Request, user: dict = Depends(get_current_user)) -> dict:
    """Connect the bot whose token is in the body: checked with Telegram
    (getMe), never the deck's shared bot or another page's."""
    from captain_claw.flight_deck import fd_crypto
    from captain_claw.flight_deck.public_agent_routes import _require_creator, _share_base

    raw = await request.body()
    try:
        data = json.loads(raw) if raw and len(raw) <= BODY_MAX else None
    except ValueError:
        data = None
    data = data if isinstance(data, dict) else {}
    ref = data.get("ref")
    if not isinstance(ref, str) or not ref:
        raise HTTPException(400, "ref is required")
    await _require_creator(user)
    row = await _page(user, ref)
    token = data.get("token")
    token = token.strip() if isinstance(token, str) else ""
    if (not token or len(token) > TOKEN_MAX or not (token.isascii() and token.isprintable())
            or any(c.isspace() for c in token) or ":" not in token):
        raise _refuse("bad_token", BAD_TOKEN)
    try:
        me = await ts.verify_token(token)
    except ValueError:
        raise _refuse("bad_token", "Telegram didn't accept this bot token. Check it and paste it again.") \
            from None
    if not me.get("is_bot", True):
        raise _refuse("bad_token", BAD_TOKEN)
    bot = str(me.get("id") or "")
    db = get_db()
    shared = {ts.bot_id()}
    try:
        shared.add(str((await ts.load_config(db)).get("bot_id") or ""))
    except Exception:  # noqa: BLE001
        pass
    if bot and bot in shared:
        raise _refuse("shared_bot", SHARED_BOT)
    for other in await db.list_public_agents_with_telegram():
        if other["agent_ref"] != row["agent_ref"] and pt.load(other.get("telegram")).get("bot_id") == bot:
            raise _refuse("bot_taken", BOT_TAKEN)
    if not fd_crypto.available():
        raise HTTPException(503, {"code": "no_key", "message": NOT_SEALED})
    try:
        value = pt.sealed_setting(token, me, base=_share_base(request), by=str(user["id"]))
    except fd_crypto.CryptoUnavailable:
        raise HTTPException(503, {"code": "no_key", "message": NOT_SEALED}) from None
    before = pt.load(row.get("telegram"))
    await db.set_public_agent_telegram(row["agent_ref"], value)
    await pt.setup_bot(token)
    row = await db.get_public_agent(row["agent_ref"]) or row
    await pt.restart(db, row["agent_ref"], row=row)
    username = str(me.get("username") or "")
    await public_audit.record(
        db, user, "telegram_on", ref=row["agent_ref"], slug=str(row.get("slug") or ""),
        owner_id=str(row.get("owner_id") or ""),
        changes=public_audit.diff({"telegram": _at(before.get("bot_username"))},
                                  {"telegram": _at(username)}))
    log.info("Public agent's Telegram bot connected", ref=row["agent_ref"])
    return await pt.view(db, row)


@router.delete("")
async def delete_telegram(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """Disconnect the bot. Who talked to it is kept: the same bot connected
    again finds its visitors where they were."""
    row = await _page(user, ref)
    db = get_db()
    before = pt.load(row.get("telegram"))
    await pt.stop(row["agent_ref"])
    if before:
        await db.set_public_agent_telegram(row["agent_ref"], "{}")
        await public_audit.record(
            db, user, "telegram_off", ref=row["agent_ref"], slug=str(row.get("slug") or ""),
            owner_id=str(row.get("owner_id") or ""),
            changes=public_audit.diff({"telegram": _at(before.get("bot_username"))},
                                      {"telegram": ""}))
        log.info("Public agent's Telegram bot disconnected", ref=row["agent_ref"])
    row = await db.get_public_agent(row["agent_ref"]) or row
    out: dict[str, Any] = await pt.view(db, row)
    return out
