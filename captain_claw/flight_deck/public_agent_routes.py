"""Public agents: the owner's API, the visitor's API and the visitor's socket.

See ``public_agents`` and docs/public-agents-plan.md.

Owner (a deck admin, signed in; only admins may make their agents public):

* ``GET    /fd/public-agents?ref=`` — the agent's public page, its codes
  (each with its code, so the owner can copy it again), today's use, the
  owner's other public agents (``others``: a code can open them too) and what
  the page shows when the look leaves a field empty (``page``);
* ``PUT    /fd/public-agents`` ``{ref, on?, slug?, settings?, paused?,
  daily_message_cap?, daily_token_cap?, auto_codes?, agents?, listed?,
  take_from_team?}`` — turn the page on or off, pause it, change its address,
  look and caps, whether new visitors get a code of their own
  (``auto_codes``: ``{on, messages_per_day, tokens_per_day, per_day,
  expires_days}``), whether other AI agents may connect over MCP
  (``agents``: ``{on, per_hour, messages_per_day, tokens_per_day}``,
  public_agent_mcp), whether the deck's sign-in page shows it
  (``listed``) and which connected systems' tools visitors may use
  (``connections``: ``{tools: {server: [tool, ...]}}``, plan §5.14).
  ``take_from_team`` with ``on``: first stop sharing it with people on this
  deck (one action);
* ``GET    /fd/public-agents/connections?ref=`` — the MCP servers and APIs
  the agent can use, their tools, and the ones visitors may use;
* ``POST   /fd/public-agents/codes`` ``{ref, count?, label?, messages_per_day?,
  tokens_per_day?, expires_at?, also?, kind?}`` — new codes (each a guest),
  made on ``ref`` and opening ``also`` (more of the owner's public agents)
  too; ``kind`` ``agent``: for software (the agent limits are its defaults);
* ``PATCH  /fd/public-agents/codes/{id}`` ``{label?, messages_per_day?,
  tokens_per_day?, expires_at?, active?, agents?}`` — change, revoke or
  restore one, or set the agents it opens;
* ``DELETE /fd/public-agents/codes/{id}`` — delete a code and its guest.

Admin console (any admin, whoever owns the agent):

* ``GET /fd/public-agents/all`` — every public agent: owner, codes, today;
* ``PUT /fd/public-agents/admin`` ``{ref, paused?, on?: false, featured?}`` —
  pause, resume or make private anyone's, or put a creator's on the deck's
  sign-in page (its owner is told).

Visitor (no account; ``/fd/public/a/{slug}``, under ``/fd/`` so the SPA
catch-all never answers for it):

* ``GET  …`` — the page: title, tagline, welcome, starters, colours, status;
* ``POST …/redeem`` ``{code, remember?}`` — a guest token, and with
  ``remember`` a refresh cookie scoped to this page (rate-limited);
* ``POST …/start`` ``{remember?}`` — a new visitor's own code, made by the
  page when its owner turned that on: a guest token and cookie as redeem's,
  and the code once (rate-limited per network, capped per day per page);
* ``POST …/refresh`` — a fresh guest token from the cookie;
* ``POST …/signout`` — forget this device;
* ``GET|PUT …/me`` — the visitor's name, today's allowance and the agents
  their code opens (``agents``: this page's marked ``current``);
* ``POST …/switch`` ``{to}`` — go to another agent the code opens: a session
  cookie for that page (as this one's), then the visitor opens ``/a/{to}``;
* ``WS   …/ws?lane=&token=`` — the chat: the member socket
  (``agent_sharing_routes.serve_member_socket``) with the guest as member;
* ``…/files``, ``…/files/view|download``, ``…/files/upload``, ``…/files/delete``
  — the member file routes (``shared_workspace_routes``) for the guest.
* ``GET …/datastore/tables``, ``…/tables/{name}/rows|export`` — the visitor's
  own tables only (the owner's stay hidden), rows without who added them;
* ``GET …/asks?wait&known`` / ``POST …/asks/{id}`` — the agent's questions and
  approval cards for this visitor (``person_asks``), this page's agent only.

The deck's sign-in page (no account):

* ``GET  /fd/public/agents`` — the public agents it shows (listed, open; an
  admin's or featured).

A creator's page (no account; creator_pages.py):

* ``GET  /u/{handle}`` — the page's shell; ``GET /fd/public/creators/{handle}``
  — what it shows: the creator's name, bio, picture and listed agents;
  ``…/picture`` — their picture.

Guest requests carry ``Authorization: Bearer <guest token>`` (``?token=`` for
the file view/download links). A refusal's ``detail`` is ``{"code",
"message"}``; the socket closes with ``fd_close`` first, as members' do:
4001 signed out, 4403 revoked or expired, 4404 page gone, 4423 paused, 4503
public agents off (and the member codes: 4409 stopped, 4429 capacity…).
"""

from __future__ import annotations

import asyncio
import csv
import html
import io
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, WebSocket
from pydantic import BaseModel, Field

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import agent_sharing_routes as member_routes
from captain_claw.flight_deck import (
    creator_funnel,
    creator_pages,
    creator_terms,
    creators,
    person_asks,
    public_checkins,
    public_line,
    public_owner,
    public_search,
    speaker_grants,
    usage_quota,
    visitor_push,
    visitor_retention,
)
from captain_claw.flight_deck import public_activity as activity
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_audit as audit
from captain_claw.flight_deck import public_schedules as ps
from captain_claw.flight_deck import shared_workspace_routes as swr
from captain_claw.flight_deck import visitor_accounts as va
from captain_claw.flight_deck import visitor_memory as vm
from captain_claw.flight_deck.auth import (
    create_public_token,
    decode_public_token,
    get_current_user,
    get_db,
    hash_token,
    is_public_guest,
)
from captain_claw.flight_deck.db import AgentIsShared, PublicDoorFull
from captain_claw.logging import get_logger

log = get_logger(__name__)

owner_router = APIRouter(prefix="/fd/public-agents", tags=["public-agents"])
creators_router = APIRouter(prefix="/fd/public-creators", tags=["public-creators"])
studio_router = APIRouter(prefix="/fd/studio", tags=["studio"])
visitor_router = APIRouter(prefix="/fd/public/a", tags=["public-agents-visitor"])
page_router = APIRouter(tags=["public-agents-page"])
listing_router = APIRouter(prefix="/fd/public", tags=["public-agents-listing"])

# The visitor's page: a Vite entry of its own (flight-deck/public.html →
# src/public/main.tsx), built into static/ beside the dashboard. It never
# loads the dashboard's bundle. Module-level so tests can monkeypatch it.
STATIC_DIR = Path(__file__).parent / "static"
PUBLIC_PAGE = "public.html"
PAGE_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
            "media-src 'self' blob:; frame-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'self'")
_PAGE_HEADERS = {"Cache-Control": "no-store", "Content-Security-Policy": PAGE_CSP,
                 "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"}

COOKIE = "fd_pub"
_WS_CLOSE = {"signed_out": 4001, "bad_code": 4001, "revoked": 4403, "expired": 4403,
             "gone": 4404, "paused": 4423, "off": 4503}
OFF_DETAIL = "Public agents are off on this Flight Deck"
ADMIN_DETAIL = "Only an admin can make an agent public"
REPLIES_PLAN_DETAIL = ("Your plan runs {n} visitors' replies at once across all your agents, "
                       "so one agent can have at most {n}.")
LINE_ADMIN_DETAIL = "Only an admin can change the visitor line"
SHARED_DETAIL = ("This agent is shared with people on this deck. Stop sharing it with them "
                 "before you make it public.")
SLUG_TAKEN_DETAIL = "Another public agent has that address"
# An admin took the page down (C6): the owner waits for an admin to allow it.
TAKEN_DOWN_DETAIL = ("An admin took this page down, so you can't make it public again "
                     "until an admin allows it.")
NOT_TAKEN_DOWN_DETAIL = "This page isn't taken down"
TERMS_ADMIN_DETAIL = "Admins set the deck's terms for creators; they don't accept them."

# Redeem: per client network, and per page for everyone together.
REDEEM_LIMIT = (10, 60.0)
REDEEM_HOURLY_LIMIT = (60, 3600.0)
REDEEM_PAGE_LIMIT = (300, 60.0)
# A new visitor's own code: few per network (each is a guest that can spend
# the owner's tokens), and per page for everyone together.
START_HOURLY_LIMIT = (5, 3600.0)
START_DAILY_LIMIT = (20, 86400.0)
START_PAGE_LIMIT = (30, 60.0)
START_TOO_MANY = "Too many new codes from your network. Try again later, or enter a code you have."


def _limiters():
    from captain_claw.flight_deck import auth_routes as ar

    return ar


_redeem_net = None
_redeem_hourly = None
_redeem_page = None


def _redeem_limiters():
    """Redeem's limiters: per network a minute and an hour, per page. A wrong
    code at an agent's door (public_agent_mcp) counts on them too."""
    global _redeem_net, _redeem_hourly, _redeem_page
    if _redeem_net is None:
        ar = _limiters()
        _redeem_net, _redeem_hourly, _redeem_page = (
            ar._PairLimiter(), ar._PairLimiter(), ar._PairLimiter())
    return _redeem_net, _redeem_hourly, _redeem_page


def _rate_limit_redeem(request: Request, slug: str) -> None:
    ar = _limiters()
    by_net, hourly, by_page = _redeem_limiters()
    net = ar._client_network(ar._client_ip(request))
    ar._rate_limit(by_net, net, REDEEM_LIMIT)
    ar._rate_limit(hourly, net, REDEEM_HOURLY_LIMIT)
    ar._rate_limit(by_page, slug, REDEEM_PAGE_LIMIT)


_start_hourly = None
_start_daily = None
_start_page = None


def _rate_limit_start(request: Request, slug: str) -> None:
    global _start_hourly, _start_daily, _start_page
    ar = _limiters()
    if _start_hourly is None:
        _start_hourly, _start_daily, _start_page = (
            ar._PairLimiter(), ar._PairLimiter(), ar._PairLimiter())
    net = ar._client_network(ar._client_ip(request))
    try:
        ar._rate_limit(_start_page, slug, START_PAGE_LIMIT)
        ar._rate_limit(_start_hourly, net, START_HOURLY_LIMIT)
        ar._rate_limit(_start_daily, net, START_DAILY_LIMIT)
    except HTTPException:
        raise HTTPException(429, {"code": "rate_limited", "message": START_TOO_MANY}) from None


def _refusal(exc: pa.GuestRefused) -> HTTPException:
    return HTTPException(exc.status, {"code": exc.code, "message": exc.reason})


def _require_on() -> None:
    if not pa.public_active():
        raise HTTPException(404, {"code": "off", "message": OFF_DETAIL})


# ── Owner ─────────────────────────────────────────────────────────────────


def _require_admin(user: dict, detail: str = ADMIN_DETAIL) -> None:
    if not pa.public_active():
        raise HTTPException(400, OFF_DETAIL)
    if str(user.get("role") or "") != "admin":
        raise HTTPException(403, detail)


def _require_owner_side(user: dict) -> None:
    """An owner's look at, or tidying of, their own pages: public agents on.
    Each route still checks the agent or code is the caller's. Someone who
    is no longer a creator can still read theirs and take them down."""
    if not pa.public_active():
        raise HTTPException(400, OFF_DETAIL)


async def _require_creator(user: dict) -> None:
    """Publishing, or widening a page: the deck's creators (creators.py),
    admins always."""
    _require_owner_side(user)
    db = get_db()
    if not await creators.may_publish(db, user):
        fresh = await db.get_user_by_id(str(user["id"])) or user
        raise HTTPException(403, creators.refusal_detail(fresh))


async def _own_agent(user: dict, ref: str) -> sharing.AgentRecord:
    """The caller's agent ``ref``, if it can be public; else the refusal."""
    try:
        sharing.parse_ref(ref)
    except ValueError:
        raise HTTPException(400, "Invalid agent reference") from None
    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None or rec.owner != str(user["id"]):
        raise HTTPException(404, "Agent not found")
    reason = sharing.check_shareable(rec, rec.owner)
    if reason:
        raise HTTPException(400, reason)
    if rec.runtime == "process":
        sharing.ensure_process_instance_persisted(rec.slug)
    return rec


def _code_view(row: dict, slug: str, pages: dict[str, dict] | None = None) -> dict:
    """One code for its owner. ``pages``: the owner's public agent rows by
    ref, to name the agents the code opens."""
    code = pa.open_code(row.get("code_enc") or "")
    limits = pa.guest_limits(row)
    agents = []
    for ref in pa.code_refs(row):
        page = (pages or {}).get(ref)
        if page is None or not page.get("enabled"):
            continue
        agents.append({"ref": ref, "slug": page["slug"],
                       "title": pa.load_settings(page.get("settings")).get("title") or ""})
    return {
        "id": row["id"],
        "code": code,
        "link": f"/a/{slug}#c={code}" if code else f"/a/{slug}",
        "agents": agents,
        "label": row.get("label") or "",
        "name": row.get("guest_name") or "",
        "status": "expired" if row["status"] == "active" and pa.expired(
            row.get("expires_at") or "") else row["status"],
        "expires_at": row.get("expires_at") or "",
        "created_at": row.get("created_at") or "",
        "last_seen_at": row.get("last_seen_at") or "",
        "messages_per_day": limits["messages_per_day"],
        "tokens_per_day": limits["tokens_per_day"],
        "messages_today": int(row.get("messages_today") or 0),
        "tokens_today": int(row.get("tokens_today") or 0),
        # "auto": a new visitor got it from the page, no one made it.
        "origin": row.get("origin") or "owner",
        # "agent": made for software (by the owner, or at an agent's sign-in).
        "kind": "agent" if row.get("kind") == "agent" else "person",
    }


def _agent_view(row: dict | None, owner: dict | None = None) -> dict | None:
    """The owner's page as their panel shows it; ``owner``: their user row (a
    suspended creator's held page says the admin's reason)."""
    if row is None or not row.get("enabled"):
        return None
    return {
        "slug": row["slug"],
        "path": f"/a/{row['slug']}",
        "paused": bool(row.get("paused")),
        "settings": pa.load_settings(row.get("settings")),
        "daily_message_cap": int(row.get("daily_message_cap") or 0),
        "daily_token_cap": int(row.get("daily_token_cap") or 0),
        "auto_codes": pa.load_auto(row.get("auto_codes")),
        # Other AI agents over MCP (public_agent_mcp), at this address.
        "agents": pa.load_agents(row.get("agents")),
        "mcp_path": f"/a/{row['slug']}/mcp",
        # …and over A2A: its Agent Card (public_agent_a2a).
        "a2a_card_path": f"/a/{row['slug']}/.well-known/agent-card.json",
        # The connected systems' tools its visitors may use (plan §5.14).
        "connections": pa.load_connections(row.get("connections")),
        "listed": bool(row.get("listed", 1)),
        # Its visitors' replies at once (public_line); 0: the deck's limit.
        "line_limit": int(row.get("line_limit") or 0),
        # Paused by the deck, not its owner (creators.py): why, and what to tell them.
        "held": str(row.get("held") or ""),
        "held_text": creators.held_text(str(row.get("held") or ""), owner) if row.get("held") else "",
        "created_at": row.get("created_at") or "",
    }


async def _owner_pages(db, uid: str) -> dict[str, dict]:
    """The owner's public agent rows (on or off), by ref."""
    return {r["agent_ref"]: r for r in await db.list_public_agents(uid)}


async def _other_pages(db, uid: str, ref: str) -> list[dict]:
    """The owner's other public agents: a code can open them too."""
    out = []
    for row in await db.list_public_agents(uid):
        if not row.get("enabled") or row["agent_ref"] == ref:
            continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
        if rec is None or rec.owner != uid:
            continue
        title = pa.load_settings(row.get("settings")).get("title") or rec.name
        out.append({"ref": row["agent_ref"], "slug": row["slug"], "title": title,
                    "name": rec.name, "paused": bool(row.get("paused"))})
    return out


async def _publishing(db, user: dict) -> dict:
    """What the owner may publish (creators.py): whether they may at all, and
    their plan's pages at once against how many are public (cap None: no limit)."""
    fresh = await db.get_user_by_id(str(user["id"])) or user
    live = sum(1 for r in await db.list_public_agents(str(user["id"])) if r.get("enabled"))
    suspended = creators.suspension(fresh)
    cfg = await creators.deck_config(db)
    return {"may": creators.is_creator(fresh, cfg),
            "admin": creators.is_admin(fresh), "trusted": creators.is_trusted(fresh),
            # They may let search engines find their pages (public_search).
            "search": creators.is_admin(fresh) or public_search.creators_may(cfg),
            "cap": creators.page_cap(fresh), "live": live,
            # Their own page's handle (C5): listed pages are shown there.
            "handle": await db.current_creator_handle(str(user["id"])),
            # An admin suspended them (creators.py): the reason they gave, and when.
            "suspended": {"reason": suspended["reason"], "at": suspended["at"]} if suspended else None,
            # The deck's terms for creators (C7): the version now, the one they
            # accepted and when, and whether publishing waits for them.
            "terms": await _terms_state(db, fresh)}


async def _terms_state(db, user: dict) -> dict:
    terms = await creator_terms.current(db)
    return {"version": terms["version"], "accepted": creator_terms.accepted(user),
            "needed": bool(await creator_terms.needed(db, user, terms))}


def _taken_down_view(row: dict | None) -> dict | None:
    """What the owner reads of an admin's take-down: the reason and when."""
    down = pa.taken_down(row)
    return {"reason": down["reason"], "at": down["at"]} if down else None


async def _owner_state(db, user: dict, rec: sharing.AgentRecord) -> dict:
    uid = str(user["id"])
    row = await db.get_public_agent(rec.ref)
    if row is not None and row.get("owner_id") != uid:
        row = None  # the agent changed hands: the old owner's page isn't theirs
    made_by, trusted = await pa.provenance(db, {"owner_id": uid})
    members = [r for r in await db.list_agent_members(rec.ref, uid) if not r.get("via_public")]
    view = _agent_view(row, await db.get_user_by_id(uid) or user)
    day = usage_quota.today()
    codes = []
    if row is not None:
        pages = await _owner_pages(db, uid)
        codes = [_code_view(c, row["slug"], pages)
                 for c in await db.list_public_codes(rec.ref, uid, day)]
    return {
        "agent_ref": rec.ref,
        "name": rec.name,
        "runtime": rec.runtime,
        "public": view,
        "suggested_slug": pa.suggest_slug(rec.name),
        "team": {"members": len(members),
                 "everyone": await db.agent_shared_with_everyone(rec.ref, uid)},
        "codes": codes,
        "others": await _other_pages(db, uid, rec.ref),
        # What the visitor's page shows where the look leaves a field empty,
        # and the editor's bounds (pa.clean_settings).
        "page": {"defaults": {"title": rec.name, "accent": pa.DEFAULT_ACCENT, "theme": "auto"},
                 "disclaimer": await _page_disclaimer(rec),
                 "files": rec.runtime == "process",
                 "status": pa.page_status(row, rec) if view is not None else "",
                 # The agent's id among the owner's pictures (fd:agent-avatars):
                 # the preview wears the one they gave it.
                 "avatar_key": await pa.avatar_key_of(rec),
                 "limits": {**pa.SETTINGS_LIMITS, "starters": pa.MAX_STARTERS},
                 # A creator's page names them and the deck (the preview shows it too).
                 "made_by": made_by, "trusted": trusted},
        "publishing": await _publishing(db, user),
        # An admin took this page down (C6): the reason, and that publishing it
        # again waits for an admin.
        "taken_down": _taken_down_view(row),
        "today": await db.public_agent_usage(rec.ref, day) if row is not None else
        {"messages": 0, "tokens": 0},
        # What all the owner's agents' visitors spent today against their plan's
        # visitor pot, and whether the deck breaker stops their pages (usage_quota).
        "visitors": await _visitor_pot_view(db, uid),
        # Codes new visitors got from the page today (auto_codes.per_day).
        "new_visitors_today": await db.count_auto_codes(rec.ref, pa.day_start())
        if row is not None else 0,
        # The visitor line now (public_line): the deck's limits and this agent's place in it.
        "line": await _agent_line(db, rec.ref, uid),
        # Voice for visitors (public_voice): whether the owner has a Soniox key
        # their visitors may use, and the languages and voices to pick from.
        "voice": await _voice_view(db, uid),
        "limits": {"max_codes": pa.MAX_CODES_PER_AGENT, "max_per_request": pa.MAX_CODES_PER_REQUEST,
                   "default_messages_per_day": pa.DEFAULT_MESSAGES_PER_DAY,
                   "default_tokens_per_day": pa.DEFAULT_TOKENS_PER_DAY,
                   "max_auto_codes": pa.MAX_AUTO_CODES_PER_AGENT,
                   "max_new_visitors_per_day": pa.AUTO_PER_DAY_MAX,
                   "max_expiry_days": pa.EXPIRY_MAX_DAYS,
                   "max_agent_messages_per_hour": pa.AGENT_PER_HOUR_MAX},
    }


async def _voice_view(db, owner: str) -> dict:
    """``ready``: a Soniox key the owner's visitors may use; ``own_key_needed``:
    the deck has one, but a creator's visitors need the creator's own."""
    from captain_claw.flight_deck import public_voice, soniox_routes

    ready = bool(await public_voice.page_key(db, owner))
    has_some = bool((await soniox_routes.resolve_key(owner))[0])
    return {"ready": ready, "own_key_needed": has_some and not ready, **public_voice.options()}


async def _visitor_pot_view(db, owner: str) -> dict:
    """The owner's visitor pot as their panel shows it: used / limit (0 =
    unlimited) for messages and tokens, ``exempt`` (an admin: no pot) or
    ``byok`` (their own keys: it doesn't bind), and ``busy`` when the deck
    breaker stops their pages for today. Never the deck's numbers."""
    pot = await usage_quota.visitor_pot(db, owner)
    busy = False
    if not (pot["exempt"] or pot["byok"]):
        busy = (await usage_quota.breaker(db))["tripped"]
    return {"messages": pot["messages"], "tokens": pot["tokens"], "blocked": pot["blocked"],
            "exempt": pot["exempt"], "byok": pot["byok"], "busy": busy, "resets_at": pot["resets_at"]}


async def _agent_line(db, ref: str, owner: str) -> dict:
    """The line as the owner's page sees it: the deck's numbers, this agent's
    replies now, and ``owner``'s across all their agents with their number
    (``plan``: it comes from their plan, else from the deck's ``per_owner``)."""
    line = public_line.LINE
    await line.load(db)
    now = line.snapshot()
    return {"max_running": line.settings["max_running"], "per_agent": line.settings["per_agent"],
            "max_limit": public_line.AGENT_LIMIT_MAX,
            **now["agents"].get(ref, {"running": 0, "waiting": 0}),
            "owner": {**line.owner_now(owner), "plan": line.owner_caps.get(owner) is not None}}


async def _sync_line(db, rec: sharing.AgentRecord) -> None:
    """The line follows the agent's row: a limit just set, or none on a row
    made anew (the agent changed hands), and whose agent it is, with that
    owner's number of replies at once."""
    line = public_line.LINE
    await line.load(db)
    row = await db.get_public_agent(rec.ref) or {}
    limit = int(row.get("line_limit") or 0)
    if line.agent_limits.get(rec.ref, 0) != limit:
        line.set_agent_limit(rec.ref, limit)
        log.info("Public agent's visitor limit changed", agent=rec.slug, limit=limit)
    owner = str(row.get("owner_id") or "")
    if owner:
        line.set_owner(rec.ref, owner, creators.reply_cap(await db.get_user_by_id(owner)))


async def _owner_view(db, owners: dict[str, dict]) -> list[dict]:
    """The line's owners (public_line.Line.snapshot) for the admin, named:
    the busiest first."""
    out = []
    for oid, now in owners.items():
        user = await db.get_user_by_id(oid) or {}
        out.append({"owner": oid, "name": user.get("display_name") or user.get("email") or "",
                    "admin": creators.is_admin(user), **now})
    out.sort(key=lambda o: (-o["running"], -o["waiting"], o["name"]))
    return out


async def _line_view(db) -> dict:
    snap = public_line.LINE.snapshot()
    return {**snap, "owners": await _owner_view(db, snap["owners"])}


@owner_router.get("")
async def get_public_agent(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    _require_owner_side(user)
    rec = await _own_agent(user, ref)
    return await _owner_state(get_db(), user, rec)


class PublicAgentBody(BaseModel):
    ref: str
    on: bool | None = None
    slug: str | None = None
    settings: dict | None = None
    paused: bool | None = None
    daily_message_cap: Any = None
    daily_token_cap: Any = None
    # New visitors get a code of their own: {on, messages_per_day,
    # tokens_per_day, per_day, expires_days} (keys not sent are kept).
    auto_codes: Any = None
    # Other AI agents over MCP: {on, per_hour, messages_per_day,
    # tokens_per_day} (keys not sent are kept).
    agents: Any = None
    # Shown on the deck's sign-in page.
    listed: bool | None = None
    # The connected systems' tools visitors may use: {tools: {server: [tool, ...]}}
    # (the whole pick; plan §5.14).
    connections: Any = None
    # Its visitors' replies at once in the line; 0: the deck's limit for one agent.
    line_limit: Any = None
    # With on: stop sharing it with people on this deck first (one action).
    take_from_team: bool = False


async def _refresh_members(db, ref: str) -> None:
    try:
        from captain_claw.flight_deck import context_packs

        await context_packs.refresh_agent(db, ref)
    except Exception as exc:
        log.warning("Could not update a public agent's member list", error=type(exc).__name__)


async def _close_guests(ref: str, code: int, reason: str) -> None:
    speaker_grants.revoke(ref)
    sharing.invalidate_member_cache(ref)
    await sharing.close_member_sockets(ref, code=code, reason=reason)


async def _free_slug(db, wanted: str, ref: str) -> str:
    """``wanted``, or ``wanted-2``, ``-3``… when another agent has it."""
    base = wanted[:44].rstrip("-") or "agent"
    for n in range(1, 100):
        slug = base if n == 1 else f"{base}-{n}"
        row = await db.get_public_agent_by_slug(slug)
        if row is None or row["agent_ref"] == ref:
            return slug
    return f"{base}-{pa.new_session_token()[:6].lower()}"


@owner_router.put("")
async def set_public_agent(body: PublicAgentBody, user: dict = Depends(get_current_user)) -> dict:
    _require_owner_side(user)
    if body.on is not False:  # making it private is always the owner's to do
        await _require_creator(user)
    rec = await _own_agent(user, body.ref)
    db = get_db()
    uid = str(user["id"])
    try:
        settings = pa.clean_settings(body.settings) if body.settings is not None else None
        slug = pa.clean_slug(body.slug) if body.slug is not None else None
        msg_cap = (pa.clean_limit(body.daily_message_cap, 0)
                   if body.daily_message_cap is not None else None)
        tok_cap = (pa.clean_limit(body.daily_token_cap, 0)
                   if body.daily_token_cap is not None else None)
        if body.auto_codes is not None:
            pa.clean_auto(body.auto_codes)  # refused before anything changes
        if body.agents is not None:
            pa.clean_agents(body.agents)
        connections = (pa.clean_connections(body.connections)
                       if body.connections is not None else None)
        line_limit = (public_line.clean_agent_limit(body.line_limit)
                      if body.line_limit is not None else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if line_limit:
        # One agent can't run more of its visitors' replies than its creator's
        # plan runs across all their agents.
        own = creators.reply_cap(await db.get_user_by_id(uid) or user)
        if own and line_limit > own:
            raise HTTPException(400, REPLIES_PLAN_DETAIL.format(n=own))
    # A creator who isn't an admin can't take an address that passes for the deck.
    admin = creators.is_admin(user)
    cfg = await creators.deck_config(db) if not admin else {}
    if slug is not None and not admin and creators.refused_slug(slug, cfg):
        raise HTTPException(400, creators.RESERVED_DETAIL)
    if settings and settings.get("search") is True and not admin and not public_search.creators_may(cfg):
        raise HTTPException(403, public_search.SEARCH_DETAIL)
    _forget_listing()

    row = await db.get_public_agent(rec.ref)
    live = row is not None and row.get("enabled") and row.get("owner_id") == uid

    if body.on is False:
        if live:
            gone = await db.unpublish_agent(rec.ref, uid)
            await _close_guests(rec.ref, 4404, "This page isn't available")
            await _refresh_members(db, rec.ref)  # its visitors' note goes too
            await _telegram_follows(db, rec.ref)
            log.info("Agent made private", agent=rec.slug, guests=len(gone))
            await audit.record(db, user, "unpublish", ref=rec.ref, slug=row["slug"], owner_id=uid)
            _forget_listing()
        return await _owner_state(db, user, rec)

    if body.on is True and not live:
        if row is not None and row.get("owner_id") == uid and pa.taken_down(row):
            raise HTTPException(403, TAKEN_DOWN_DETAIL)
        try:
            await creators.check_cap(db, user, rec.ref)
        except ValueError as exc:
            raise HTTPException(403, str(exc)) from None
        # The deck's terms for creators, accepted in their current version (C7).
        version = await creator_terms.needed(db, await creators._fresh(db, user))
        if version:
            raise HTTPException(403, {"code": "terms", "message": creator_terms.TERMS_DETAIL,
                                      "version": version})
        if body.take_from_team:
            from captain_claw.flight_deck import share_routes

            taken = await share_routes.stop_sharing_agent(db, user, rec.ref, rec.name)
            if taken:
                log.info("Agent taken back from the team to go public", agent=rec.slug,
                         people=taken)
        kept = row["slug"] if row is not None and row.get("owner_id") == uid else ""
        if kept and not admin and creators.refused_slug(kept, cfg):
            kept = ""  # an address from before it was kept for the deck
        suggested = pa.suggest_slug(rec.name)
        if not admin:
            suggested = creators.creator_slug(suggested, cfg)
        wanted = slug or kept or await _free_slug(db, suggested, rec.ref)
        try:
            await db.publish_agent(rec.ref, uid, wanted)
        except AgentIsShared:
            raise HTTPException(409, SHARED_DETAIL) from None
        except ValueError:
            raise HTTPException(409, SLUG_TAKEN_DETAIL) from None
        log.info("Agent made public", agent=rec.slug)
        await audit.record(db, user, "publish", ref=rec.ref, slug=wanted, owner_id=uid,
                           changes=audit.diff({"slug": kept or None}, {"slug": wanted}))
        await creator_funnel.mark(db, uid, "published")  # C8: admins aren't counted
        await _telegram_follows(db, rec.ref)  # its own bot, kept from before
        live = True
        slug = None  # set just now
    elif not live:
        raise HTTPException(409, "This agent isn't public")

    current = await db.get_public_agent(rec.ref) or {}
    if connections is not None:
        await _check_connections(rec, connections, pa.load_connections(current.get("connections")))
    fields: dict[str, Any] = {}
    if settings is not None:
        fields["settings"] = pa.json_dumps(pa.clean_settings(settings, base=pa.load_settings(
            current.get("settings"))))
    if slug is not None:
        fields["slug"] = slug
    if body.paused is not None:
        fields["paused"] = int(bool(body.paused))
    if msg_cap is not None:
        fields["daily_message_cap"] = msg_cap
    if tok_cap is not None:
        fields["daily_token_cap"] = tok_cap
    if body.auto_codes is not None:
        fields["auto_codes"] = pa.json_dumps(pa.clean_auto(body.auto_codes,
                                                           base=pa.load_auto(current.get("auto_codes"))))
    if body.agents is not None:
        fields["agents"] = pa.json_dumps(pa.clean_agents(body.agents,
                                                         base=pa.load_agents(current.get("agents"))))
    if body.listed is not None:
        fields["listed"] = int(body.listed)
    if line_limit is not None:
        fields["line_limit"] = line_limit
    if connections is not None:
        fields["connections"] = pa.json_dumps({"tools": connections})
    if fields:
        try:
            await db.update_public_agent(rec.ref, uid, **fields)
        except ValueError:
            raise HTTPException(409, SLUG_TAKEN_DETAIL) from None
        await _audit_edit(db, user, rec.ref, current, await db.get_public_agent(rec.ref))
    await _sync_line(db, rec)
    if body.paused:
        await _close_guests(rec.ref, 4423, "This agent is taking a break. Try again later.")
    elif slug is not None and slug != current.get("slug"):
        # A new address: tokens and cookies name the old one.
        await _close_guests(rec.ref, 4001, "This page moved. Open the new link.")
    await _refresh_members(db, rec.ref)  # the owner's agent's note on its page
    _forget_listing()  # what search engines may find reads the saved page
    return await _owner_state(db, user, rec)


async def _audit_edit(db, actor: dict, ref: str, before: dict, after: dict | None) -> None:
    """The audit log's entries for one change of a page: paused or resumed,
    and what else changed on it."""
    if after is None:
        return
    owner, slug = str(after["owner_id"]), after["slug"]
    if bool(before.get("paused")) != bool(after.get("paused")):
        await audit.record(db, actor, "pause" if after.get("paused") else "resume",
                           ref=ref, slug=slug, owner_id=owner)
    changes = audit.page_changes(before, after)
    if changes:
        await audit.record(db, actor, "edit", ref=ref, slug=slug, owner_id=owner, changes=changes)


# ── Connected systems (plan §5.14) ────────────────────────────────────────

CONNECTIONS_PROCESS_ONLY = ("Only an agent that runs on this deck as a process can give its "
                            "visitors connected tools")
_LIST_TOOLS_TIMEOUT_S = 10.0
_TOOL_DESCRIPTION_MAX = 300


async def _server_tools(name: str) -> tuple[list[dict], str]:
    """``(tools, error)`` for one server, as the agent's proxy lists them."""
    from captain_claw.flight_deck.mcp_manager import get_manager

    try:
        tools = await asyncio.wait_for(get_manager().list_tools(name),
                                       timeout=_LIST_TOOLS_TIMEOUT_S)
    except TimeoutError:
        return [], "It didn't answer in time"
    except Exception as exc:  # noqa: BLE001 — the owner sees why, the page still loads
        log.info("Could not list a connected system's tools", server=name,
                 error=type(exc).__name__)
        return [], "Its tools couldn't be read right now"
    return [{"name": str(t.get("name") or ""),
             "description": " ".join(str(t.get("description") or "").split())[:_TOOL_DESCRIPTION_MAX]}
            for t in tools if isinstance(t, dict) and t.get("name")], ""


async def _check_connections(rec: sharing.AgentRecord, chosen: dict[str, list[str]],
                             current: dict[str, list[str]]) -> None:
    """Each picked server one this agent may use, and each newly picked tool
    one it has; HTTPException otherwise. A tool picked before is kept
    without asking its server (it may be down; the owner can still untick)."""
    from captain_claw.flight_deck import mcp_storage

    if chosen and rec.runtime != "process":
        raise HTTPException(409, CONNECTIONS_PROCESS_ONLY)
    for server, tools in chosen.items():
        record = mcp_storage.get_server(server)
        if (record is None or not record.get("enabled", True)
                or not mcp_storage.agent_may_use(record, rec.slug, rec.owner)):
            raise HTTPException(400, f"This agent can't use {server}")
        added = [t for t in tools if t not in current.get(server, [])]
        if not added:
            continue
        listed, error = await _server_tools(server)
        if error:
            raise HTTPException(502, f"{server}: {error}")
        names = {t["name"] for t in listed}
        missing = next((t for t in added if t not in names), None)
        if missing is not None:
            raise HTTPException(400, f"{server} has no tool named {missing}")


@owner_router.get("/connections")
async def get_connections(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """The MCP servers and HTTP APIs this agent can use, with their tools,
    and the tools its visitors may use (``chosen``)."""
    from captain_claw.flight_deck import mcp_storage

    _require_owner_side(user)
    rec = await _own_agent(user, ref)
    row = await get_db().get_public_agent(rec.ref)
    chosen = (pa.load_connections(row.get("connections"))
              if row is not None and row.get("owner_id") == str(user["id"]) else {})
    records = [r for r in mcp_storage.load_servers()
               if mcp_storage.agent_may_use(r, rec.slug, rec.owner)
               and mcp_storage.user_may_use(r, user)]
    listed = await asyncio.gather(*(
        _server_tools(r["name"]) if r.get("enabled", True) else asyncio.sleep(0, ([], "Turned off"))
        for r in records))
    db = get_db()
    # Whose account visitors use (plan §5.15): "" the owner's, else each
    # visitor's own key or sign-in, with how many connected (never who).
    counts = await asyncio.gather(*(va.connected_count(db, r) for r in records))
    servers = [{"name": r["name"], "kind": "api" if r.get("transport") == "api" else "mcp",
                "deck_wide": bool(r.get("deck_wide")), "enabled": bool(r.get("enabled", True)),
                "tools": tools, "error": error,
                "visitor": {"mode": va.mode(r), "title": va.title(r), "connected": n}}
               for r, (tools, error), n in zip(records, listed, counts, strict=True)]
    seen = {s["name"] for s in servers}
    # A pick whose server this agent can't use any more: shown, to untick.
    servers += [{"name": name, "kind": "", "deck_wide": False, "enabled": False,
                 "tools": [{"name": t, "description": ""} for t in tools],
                 "error": "This agent can't use it any more",
                 "visitor": {"mode": "", "title": name, "connected": 0}}
                for name, tools in chosen.items() if name not in seen]
    return {"process": rec.runtime == "process", "chosen": chosen, "servers": servers,
            "max_tools": pa.MAX_CONNECTED_TOOLS}


class NewCodesBody(BaseModel):
    ref: str
    count: Any = 1
    label: str = ""
    messages_per_day: Any = None
    tokens_per_day: Any = None
    expires_at: Any = None
    # More of the owner's public agents the codes open (a visitor picks).
    also: list[str] | None = None
    # "agent": codes for software; their limits default to the page's for agents.
    kind: str = "person"


async def _own_public_refs(db, user: dict, refs: list[str] | None) -> list[str]:
    """``refs``, each one of the admin's own agents that is public now;
    HTTPException otherwise."""
    out = []
    for ref in list(dict.fromkeys(refs or [])):
        if not isinstance(ref, str) or not ref:
            raise HTTPException(400, "Invalid agent reference")
        rec = await _own_agent(user, ref)
        row = await db.get_public_agent(rec.ref)
        if row is None or not row.get("enabled") or row.get("owner_id") != str(user["id"]):
            raise HTTPException(409, f"Make {rec.name} public first")
        out.append(rec.ref)
    return out


@owner_router.post("/codes")
async def create_codes(body: NewCodesBody, user: dict = Depends(get_current_user)) -> dict:
    await _require_creator(user)
    rec = await _own_agent(user, body.ref)
    db = get_db()
    uid = str(user["id"])
    row = await db.get_public_agent(rec.ref)
    if row is None or not row.get("enabled") or row.get("owner_id") != uid:
        raise HTTPException(409, "Make the agent public first")
    count = body.count
    if isinstance(count, bool) or not isinstance(count, int) or not (
            1 <= count <= pa.MAX_CODES_PER_REQUEST):
        raise HTTPException(400, f"Make 1 to {pa.MAX_CODES_PER_REQUEST} codes at a time")
    if body.kind not in pa.CODE_KINDS:
        raise HTTPException(400, "A code is for a person or an agent")
    agents = pa.load_agents(row.get("agents"))
    for_agent = body.kind == "agent"
    try:
        msgs = pa.clean_limit(body.messages_per_day, agents["messages_per_day"] if for_agent
                              else pa.DEFAULT_MESSAGES_PER_DAY)
        toks = pa.clean_limit(body.tokens_per_day, agents["tokens_per_day"] if for_agent
                              else pa.DEFAULT_TOKENS_PER_DAY)
        expires = pa.clean_expiry(body.expires_at)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    label = pa.one_line(body.label, pa.LABEL_MAX)
    also = [r for r in await _own_public_refs(db, user, body.also) if r != rec.ref]
    plain: dict[str, str] = {}
    items = []
    for i in range(count):
        code = pa.new_code()
        h = pa.code_hash(code)
        plain[h] = code
        items.append({"code_hash": h, "code_enc": pa.seal_code(code),
                      "label": (f"{label} {i + 1}" if label else "") if count > 1 else label,
                      "expires_at": expires, "messages_per_day": msgs, "tokens_per_day": toks,
                      "kind": body.kind})
    try:
        made = await db.create_public_codes(
            rec.ref, uid, items, password_hash=await asyncio.to_thread(pa.unusable_password_hash),
            max_codes=pa.MAX_CODES_PER_AGENT, also=also)
    except LookupError:
        raise HTTPException(409, "Make the agent public first") from None
    except OverflowError:
        raise HTTPException(400, f"An agent has at most {pa.MAX_CODES_PER_AGENT} codes") from None
    for ref in [rec.ref, *also]:
        await _refresh_members(db, ref)
    log.info("Public codes made", agent=rec.slug, count=len(made), agents=1 + len(also))
    out = []
    for item, m in zip(items, made, strict=True):
        code = plain[item["code_hash"]]
        out.append({"id": m["id"], "code": code, "link": f"/a/{row['slug']}#c={code}",
                    "label": m["label"], "status": "active", "expires_at": m["expires_at"],
                    "created_at": m["created_at"], "messages_per_day": msgs,
                    "tokens_per_day": toks, "agent_refs": m["agent_refs"], "kind": m["kind"]})
    return {"codes": out}


class CodePatch(BaseModel):
    label: Any = None
    messages_per_day: Any = None
    tokens_per_day: Any = None
    expires_at: Any = None
    active: bool | None = None
    # Every agent the code opens (at least one; the owner's public agents).
    agents: list[str] | None = None
    # Which agent's page the answer is for (its link); default the code's own.
    ref: str | None = None


async def _owned_code(db, user: dict, code_id: str) -> dict:
    code = await db.get_public_code(code_id)
    if code is None or code["owner_id"] != str(user["id"]):
        raise HTTPException(404, "Code not found")
    return code


@owner_router.patch("/codes/{code_id}")
async def update_code(code_id: str, body: CodePatch, user: dict = Depends(get_current_user)) -> dict:
    _require_owner_side(user)
    if body.active is not False or any(v is not None for k, v in body.model_dump().items()
                                       if k not in ("active", "ref")):
        await _require_creator(user)  # anything but turning a code off
    db = get_db()
    uid = str(user["id"])
    code = await _owned_code(db, user, code_id)
    if body.agents is not None:
        refs = await _own_public_refs(db, user, body.agents)
        if not refs:
            raise HTTPException(400, "A code opens at least one agent")
        try:
            changed = await db.set_public_code_agents(code_id, uid, refs)
        except LookupError:
            raise HTTPException(409, "Make the agent public first") from None
        if changed is None:
            raise HTTPException(404, "Code not found")
        for ref in changed["removed"]:
            await member_routes_revoke(ref, changed["user_id"], "This code no longer opens this agent")
        for ref in changed["added"]:
            sharing.invalidate_member_cache(ref, changed["user_id"])
            await _refresh_members(db, ref)
        code = await _owned_code(db, user, code_id)
    try:
        msgs = pa.clean_limit(body.messages_per_day, 0) if body.messages_per_day is not None else None
        toks = pa.clean_limit(body.tokens_per_day, 0) if body.tokens_per_day is not None else None
        expires = pa.clean_expiry(body.expires_at) if body.expires_at is not None else None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    label = pa.one_line(body.label, pa.LABEL_MAX) if body.label is not None else None
    await db.update_public_code(code_id, uid, label=label, expires_at=expires,
                                messages_per_day=msgs, tokens_per_day=toks)
    refs = pa.code_refs(code)
    if body.active is False:
        guest = await db.revoke_public_code(code_id, uid)
        if guest:
            for ref in refs:
                await member_routes_revoke(ref, guest, "This code no longer works")
            log.info("Public code revoked", code=code_id)
    elif body.active is True and code["status"] != "active":
        if not await db.restore_public_code(code_id, uid):
            raise HTTPException(409, "Make the agent public first")
        for ref in refs:
            sharing.invalidate_member_cache(ref, code["user_id"])
            await _refresh_members(db, ref)
    # The answer as the page it was asked from lists it: that agent's link.
    pages = await _owner_pages(db, uid)
    ref = body.ref if body.ref in refs else (code["agent_ref"] if code["agent_ref"] in refs else
                                             (refs[0] if refs else code["agent_ref"]))
    row = pages.get(ref)
    fresh = next((c for c in await db.list_public_codes(ref, uid, usage_quota.today())
                  if c["id"] == code_id), None)
    if fresh is None or row is None:
        raise HTTPException(404, "Code not found")
    return _code_view(fresh, row["slug"], pages)


async def member_routes_revoke(ref: str, guest_id: str, reason: str) -> None:
    """A guest lost access: caches, grants, sockets, the agent's member list
    (share_routes' revocation, as for a member)."""
    from captain_claw.flight_deck import share_routes

    await share_routes._revoke_agent_members(ref, [guest_id], reason)


@owner_router.delete("/codes/{code_id}")
async def delete_code(code_id: str, user: dict = Depends(get_current_user)) -> dict:
    _require_owner_side(user)
    db = get_db()
    code = await _owned_code(db, user, code_id)
    visitor = await db.get_user_by_id(str(code["user_id"])) or {}
    guest = await db.delete_public_code(code_id, str(user["id"]))
    if guest:
        refs = pa.code_refs(code)
        for ref in refs:
            await member_routes_revoke(ref, guest, "This code no longer works")
        # Their conversations, files and tables go with them (revoking keeps them).
        later = await pa.purge_guest(db, refs, guest, pa.guest_display_name(visitor))
        log.info("Public code deleted", code=code_id, agents_to_clear_later=len(later))
    return {"ok": bool(guest)}


@owner_router.get("/codes/export")
async def export_codes(request: Request, ref: str = Query(...),
                       user: dict = Depends(get_current_user)) -> Response:
    """The agent's active codes as CSV: label, code, link."""
    _require_owner_side(user)
    rec = await _own_agent(user, ref)
    db = get_db()
    row = await db.get_public_agent(rec.ref)
    if row is None or not row.get("enabled"):
        raise HTTPException(409, "This agent isn't public")
    base = str(request.base_url).rstrip("/")
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["label", "code", "link", "expires_at"])
    for c in await db.list_public_codes(rec.ref, str(user["id"]), usage_quota.today()):
        view = _code_view(c, row["slug"])
        if view["status"] != "active" or not view["code"]:
            continue
        writer.writerow([_csv_safe(view["label"]), view["code"], base + view["link"],
                         view["expires_at"]])
    return Response(out.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{row["slug"]}-codes.csv"',
        "Cache-Control": "no-store"})


# ── What visitors do (the owner's Public console) ─────────────────────────


async def _visitors_of(user: dict, ref: str) -> tuple[sharing.AgentRecord, dict[str, activity.Visitor]]:
    """The caller's public agent and the codes that open it, by guest id:
    the only visitors whose conversations its owner reads here."""
    _require_owner_side(user)
    rec = await _own_agent(user, ref)
    db = get_db()
    uid = str(user["id"])
    row = await db.get_public_agent(rec.ref)
    if row is None or row.get("owner_id") != uid:
        raise HTTPException(409, "This agent isn't public")
    codes = await db.list_public_codes(rec.ref, uid, usage_quota.today())
    return rec, activity.visitors_of(codes)


@owner_router.get("/activity")
async def get_activity(ref: str = Query(...), days: int = Query(activity.DEFAULT_WINDOW),
                       tz: str = Query("UTC", max_length=64),
                       user: dict = Depends(get_current_user)) -> dict:
    """What the agent's visitors did today or over the last 7, 30 or 90
    days: when, what they asked, which tools and files, who came most."""
    rec, visitors = await _visitors_of(user, ref)
    return await asyncio.to_thread(activity.overview, rec.slug, visitors,
                                   days=activity.window_days(days), tz=tz)


@owner_router.get("/conversations")
async def list_conversations(ref: str = Query(...), code: str = Query("", max_length=64),
                             q: str = Query("", max_length=200),
                             when: str = Query("", max_length=20),
                             who: str = Query("", max_length=20),
                             tz: str = Query("UTC", max_length=64),
                             user: dict = Depends(get_current_user)) -> dict:
    """The visitors' conversations, last active first (one visitor's with
    ``code``; with ``q``, those whose visitor's words hold it; with
    ``when``, those started today, active today or this week, in ``tz``;
    with ``who=agents``, those a visitor's AI agent wrote in)."""
    rec, visitors = await _visitors_of(user, ref)
    return await asyncio.to_thread(activity.conversations, rec.slug, visitors, code_id=code, query=q,
                                   when=when, who=who, tz=tz)


@owner_router.get("/conversations/{session_id}")
async def get_conversation(session_id: str, ref: str = Query(...),
                           user: dict = Depends(get_current_user)) -> dict:
    """One visitor's conversation as their page showed it."""
    rec, visitors = await _visitors_of(user, ref)
    out = await asyncio.to_thread(activity.transcript, rec.slug, visitors, session_id[:128])
    if out is None:
        raise HTTPException(404, "Conversation not found")
    return out


# ── Owner chat: asking the agent about its visitors, writing to one ───────


class AskBody(BaseModel):
    ref: str
    question: str = Field("", max_length=public_owner.ASK_QUESTION_MAX * 2)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=40)
    days: int = activity.DEFAULT_WINDOW
    tz: str = Field("UTC", max_length=64)


@owner_router.post("/ask")
async def ask_about_visitors(body: AskBody, user: dict = Depends(get_current_user)) -> dict:
    """The agent's answer to its owner's question about its visitors'
    conversations (today, or the last 7, 30 or 90 days)."""
    rec, visitors = await _visitors_of(user, body.ref)
    db = get_db()
    row = await db.get_public_agent(rec.ref) or {}
    title = pa.load_settings(row.get("settings")).get("title") or rec.name
    try:
        return await public_owner.ask(db, rec, str(user["id"]), visitors, question=body.question,
                                      history=body.history, days=activity.window_days(body.days),
                                      tz=body.tz, title=title)
    except public_owner.AskError as exc:
        raise HTTPException(exc.status, str(exc)) from None


def _visitor(visitors: dict[str, activity.Visitor], code_id: str) -> activity.Visitor:
    v = next((v for v in visitors.values() if v.code_id == code_id), None)
    if v is None:
        raise HTTPException(404, "Visitor not found")
    return v


@owner_router.get("/messages")
async def list_owner_threads(ref: str = Query(...), user: dict = Depends(get_current_user)) -> dict:
    """The visitors the owner wrote to on this agent: how many, and the last."""
    rec, _visitors = await _visitors_of(user, ref)
    return {"threads": await public_owner.threads(get_db(), rec)}


@owner_router.get("/messages/{code_id}")
async def get_owner_thread(code_id: str, ref: str = Query(...),
                           user: dict = Depends(get_current_user)) -> dict:
    """One visitor, for writing to them: what the owner wrote, what they
    asked lately, and the chat a new message goes into."""
    rec, visitors = await _visitors_of(user, ref)
    return await public_owner.thread(get_db(), rec, _visitor(visitors, code_id[:64]))


class OwnerMessageBody(BaseModel):
    ref: str
    text: str = Field(..., max_length=8000)


@owner_router.post("/messages/{code_id}")
async def send_owner_message(code_id: str, body: OwnerMessageBody,
                             user: dict = Depends(get_current_user)) -> dict:
    """Write to one visitor: their page shows it as the owner's, and the
    agent reads it with their next message."""
    rec, visitors = await _visitors_of(user, body.ref)
    try:
        return await public_owner.send(get_db(), rec, str(user["id"]), _visitor(visitors, code_id[:64]),
                                       body.text)
    except public_owner.AskError as exc:
        raise HTTPException(exc.status, str(exc)) from None


# ── Admin console ─────────────────────────────────────────────────────────


async def _console_rows(db, uid: str) -> list[dict]:
    day = usage_quota.today()
    owners: dict[str, dict] = {}
    line = public_line.LINE.snapshot()["agents"]
    out = []
    for row in await db.list_public_agents():
        if not row.get("enabled"):
            continue
        ref = row["agent_ref"]
        rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
        oid = str(row["owner_id"])
        if oid not in owners:
            owners[oid] = await db.get_user_by_id(oid) or {}
        owner = owners[oid]
        try:
            name = rec.name if rec is not None else sharing.parse_ref(ref)[1]
        except ValueError:
            name = ref
        settings = pa.load_settings(row.get("settings"))
        out.append({
            "ref": ref,
            "name": name,
            "runtime": rec.runtime if rec is not None else "",
            "title": settings.get("title") or name,
            "accent": settings.get("accent") or pa.DEFAULT_ACCENT,
            "slug": row["slug"],
            "path": f"/a/{row['slug']}",
            "status": pa.page_status(row, rec),
            "paused": bool(row.get("paused")),
            "held": str(row.get("held") or ""),
            # On its owner's own page (a creator's) or the sign-in page (an
            # admin's); featured: an admin put a creator's on the sign-in page.
            "listed": bool(row.get("listed")),
            "featured": bool(row.get("featured")),
            "owner": {"id": oid, "name": owner.get("display_name") or "",
                      "email": owner.get("email") or "",
                      "admin": creators.is_admin(owner), "trusted": creators.is_trusted(owner),
                      "suspended": _suspension_view(creators.suspension(owner))},
            "mine": oid == uid,
            "codes": await db.count_public_codes(ref),
            "today": await db.public_agent_usage(ref, day),
            "daily_message_cap": int(row.get("daily_message_cap") or 0),
            "daily_token_cap": int(row.get("daily_token_cap") or 0),
            "line_limit": int(row.get("line_limit") or 0),
            "created_at": row.get("created_at") or "",
            # Its visitors' replies running now, and how many wait in the line.
            "line": line.get(ref, {"running": 0, "waiting": 0}),
        })
    return out


def _suspension_view(s: dict | None) -> dict | None:
    return {"reason": s["reason"], "at": s["at"], "by": s["by"]} if s else None


async def _taken_down_rows(db, uid: str) -> list[dict]:
    """Pages an admin took down (C6), newest first: an admin may allow them again."""
    users: dict[str, dict] = {}

    async def person(user_id: str) -> dict:
        if user_id not in users:
            users[user_id] = await db.get_user_by_id(user_id) or {}
        return users[user_id]

    out = []
    for row in await db.list_public_agents():
        down = pa.taken_down(row)
        if down is None:
            continue
        ref, oid = row["agent_ref"], str(row["owner_id"])
        owner, admin = await person(oid), await person(down["by"]) if down["by"] else {}
        try:
            name = sharing.parse_ref(ref)[1]
        except ValueError:
            name = ref
        out.append({
            "ref": ref, "name": name, "title": _page_title(row), "slug": row["slug"],
            "owner": {"id": oid, "name": owner.get("display_name") or "",
                      "email": owner.get("email") or "", "admin": creators.is_admin(owner)},
            "mine": oid == uid,
            "taken_down": {**down, "by_name": admin.get("display_name") or admin.get("email") or ""},
        })
    out.sort(key=lambda r: r["taken_down"]["at"], reverse=True)
    return out


async def _console(db, uid: str) -> dict:
    await public_line.LINE.load(db)
    reports = await _open_reports(db)
    by_ref: dict[str, int] = {}
    for r in reports:
        by_ref[r["ref"]] = by_ref.get(r["ref"], 0) + 1
    agents = [{**a, "reports": by_ref.get(a["ref"], 0)} for a in await _console_rows(db, uid)]
    return {"agents": agents, "day": usage_quota.today(),
            "line": await _line_view(db), "taken_down": await _taken_down_rows(db, uid),
            # Visitors' open reports (C6), newest first, without their conversations.
            "reports": reports}


@owner_router.get("/all")
async def list_all_public_agents(user: dict = Depends(get_current_user)) -> dict:
    """Every public agent on this deck, whoever owns it (the admin console)."""
    _require_admin(user)
    return await _console(get_db(), str(user["id"]))


class AdminBody(BaseModel):
    ref: str
    paused: bool | None = None
    # Only False: make it private. Making an agent public is its owner's call.
    # Someone else's page is taken down: its owner can't make it public again
    # until an admin allows it (C6).
    on: bool | None = None
    # A take-down's reason, which its owner reads in their panel and on their Line.
    reason: str = Field("", max_length=creators.SUSPENSION_REASON_MAX * 2)
    # True: a taken-down page may be made public again, by its owner.
    allow: bool | None = None
    # A creator's page on the deck's sign-in page (C5): only an admin's call.
    featured: bool | None = None


FEATURE_ADMIN_DETAIL = "An admin's listed pages are on the sign-in page already."


def _page_title(row: dict) -> str:
    return pa.load_settings(row.get("settings")).get("title") or row["slug"]


async def _tell_owner_taken_down(owner: str, title: str, down: dict | None) -> None:
    """Put a take-down, or that it's allowed again, on the owner's Line.
    Never raises."""
    try:
        from captain_claw.flight_deck import line

        if down:
            reason = down.get("reason") or ""
            await line.post(
                owner, "deck", f"An admin took down your public page “{title}”",
                "It's private now and its codes stopped working."
                + (f" The reason they gave: “{reason}”" if reason else "")
                + " You can't make it public again until an admin allows it. You can still"
                " read its conversations. Ask an admin if you think it's a mistake.",
                bell_type="warning")
        else:
            await line.post(
                owner, "deck", f"You can make “{title}” public again",
                "An admin allowed the page they took down. It stays private until you make it "
                "public again; its old codes don't come back.",
                bell_type="info")
    except Exception as exc:  # noqa: BLE001 — the change stands without its notice
        log.debug("Take-down notice not put on the Line", error=type(exc).__name__)


async def _telegram_follows(db, ref: str) -> None:
    """The page's own Telegram bot (public_telegram) follows the page: off
    while it's private or taken down, on again when it's public."""
    from captain_claw.flight_deck import public_telegram

    try:
        await public_telegram.restart(db, ref)
    except Exception as exc:  # noqa: BLE001 — the page changed; the bot is extra
        log.warning("Public agent's Telegram bot not updated", ref=ref, error=type(exc).__name__)


@owner_router.put("/admin")
async def admin_public_agent(body: AdminBody, user: dict = Depends(get_current_user)) -> dict:
    """Pause, resume or make private any public agent (the admin console).
    Its owner gets a bell when it was someone else. Someone else's page made
    private is taken down, with a reason its owner reads, until an admin
    allows it again (``allow``; C6). ``featured`` puts a creator's page on the
    deck's sign-in page or takes it off (C5)."""
    from datetime import UTC, datetime

    _require_admin(user)
    db = get_db()
    uid = str(user["id"])
    row = await db.get_public_agent(body.ref)
    if body.allow:
        if row is None or pa.taken_down(row) is None:
            raise HTTPException(404, NOT_TAKEN_DOWN_DETAIL)
        await db.set_public_agent_taken_down(body.ref, "")
        owner = str(row["owner_id"])
        log.info("Taken-down public agent allowed again", ref=body.ref, admin=uid)
        await audit.record(db, user, "allow", ref=body.ref, slug=row["slug"], owner_id=owner)
        if owner != uid:
            await _tell_owner_taken_down(owner, _page_title(row), None)
        return await _console(db, uid)
    if row is None or not row.get("enabled"):
        raise HTTPException(404, "This agent isn't public")
    if body.on is True:
        raise HTTPException(400, "Only its owner can make an agent public")
    _forget_listing()
    owner = str(row["owner_id"])
    down: dict | None = None
    if body.on is False:
        if owner != uid:
            # Marked first, so the owner can't publish it again in between.
            down = {"reason": creators.clean_reason(body.reason),
                    "at": datetime.now(UTC).isoformat(timespec="seconds"), "by": uid}
            await db.set_public_agent_taken_down(body.ref, json.dumps(down))
        gone = await db.unpublish_agent(body.ref, owner)
        await _close_guests(body.ref, 4404, "This page isn't available")
        await _telegram_follows(db, body.ref)
        if gone:
            await _refresh_members(db, body.ref)
        what = "took down" if down else "made private"
        await audit.record(db, user, "take_down" if down else "unpublish", ref=body.ref,
                           slug=row["slug"], owner_id=owner, note=(down or {}).get("reason", ""))
    elif body.paused is not None:
        await db.update_public_agent(body.ref, owner, paused=int(body.paused))
        if body.paused:
            await _close_guests(body.ref, 4423, "This agent is taking a break. Try again later.")
        what = "paused" if body.paused else "resumed"
        if bool(row.get("paused")) != bool(body.paused):
            await audit.record(db, user, "pause" if body.paused else "resume", ref=body.ref,
                               slug=row["slug"], owner_id=owner)
    elif body.featured is not None:
        if await creators.owner_admin(db, owner):
            raise HTTPException(400, FEATURE_ADMIN_DETAIL)
        if bool(row.get("featured")) == body.featured:
            return await _console(db, uid)
        await db.set_public_agent_featured(body.ref, body.featured)
        what = "featured" if body.featured else "unfeatured"
        await audit.record(db, user, "feature" if body.featured else "unfeature", ref=body.ref,
                           slug=row["slug"], owner_id=owner)
    else:
        raise HTTPException(400, "Nothing to change")
    log.info("Public agent changed from the console", ref=body.ref, change=what)
    if down is not None:
        await _tell_owner_taken_down(owner, _page_title(row), down)
    elif owner != uid:
        from captain_claw.flight_deck import agent_share_all

        title = _page_title(row)
        who = agent_share_all.sharer_name(user)
        text = {"featured": f"{who} put your public page “{title}” on the deck’s sign-in page",
                "unfeatured": f"{who} took your public page “{title}” off the deck’s sign-in page",
                }.get(what, f"{who} {what} the public page “{title}”")
        await agent_share_all.notify(db, [owner], text, f"/a/{row['slug']}", body.ref)
    return await _console(db, uid)


class LineBody(BaseModel):
    """The visitor line's settings (public_line); a field left out keeps its value."""
    max_running: int | None = None
    per_agent: int | None = None
    per_owner: int | None = None
    max_waiting: int | None = None


@owner_router.get("/line")
async def get_line(user: dict = Depends(get_current_user)) -> dict:
    """The line for every public agent's visitors: its settings, and now."""
    _require_admin(user, LINE_ADMIN_DETAIL)
    db = get_db()
    await public_line.LINE.load(db)
    return await _line_view(db)


@owner_router.put("/line")
async def set_line(body: LineBody, user: dict = Depends(get_current_user)) -> dict:
    """Change how many visitors' replies run at once (all public agents
    together, per agent, and for each admin's agents) and how long the line
    may get. Out-of-range numbers are brought inside the limits; a wider line
    starts waiting visitors at once."""
    _require_admin(user, LINE_ADMIN_DETAIL)
    db = get_db()
    await public_line.LINE.load(db)
    was = dict(public_line.LINE.settings)
    settings = await public_line.LINE.save(db, body.model_dump())
    log.info("Visitor line changed", **settings)
    changes = audit.diff(was, dict(settings), tuple(public_line.DEFAULTS))
    if changes:
        await audit.record(db, user, "line_settings", changes=changes)
    return await _line_view(db)


def _csv_safe(text: str) -> str:
    """A cell a spreadsheet won't run as a formula."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


# ── Visitor ───────────────────────────────────────────────────────────────


def _bearer(request: Request) -> str:
    auth = request.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.query_params.get("token") or ""


async def _guest(request: Request, slug: str):
    """``(guest, public row, record, code)`` for the guest token on this request."""
    _require_on()
    claims = decode_public_token(_bearer(request))
    if claims is None:
        raise HTTPException(401, {"code": "signed_out", "message": "Enter your code again"})
    try:
        return await pa.check_guest(get_db(), claims, slug)
    except pa.GuestRefused as exc:
        raise _refusal(exc) from None


def _speaking(guest: dict) -> dict:
    """The guest as the agent sees them: the name they typed."""
    return {**guest, "display_name": pa.guest_display_name(guest)}


async def _me(db, guest: dict, rec: sharing.AgentRecord, code: dict, known: str = "") -> dict:
    # With the agent's own block on top (its caps, its owner's visitor pot, the
    # deck breaker), so the page says so before they type.
    st = await usage_quota.guest_status(db, guest, agent_owner=rec.owner, agent_ref=rec.ref)
    return {"name": str(guest.get("display_name") or ""), "quota": usage_quota.guest_view(st),
            # Their own code, for the page's menu: from its sealed copy, else the
            # one this request just saw (typed, or made at Start); "" when
            # neither (a deck without encryption, after a reload).
            "code": pa.open_code(code.get("code_enc") or "") or known,
            "agents": await pa.code_agents(db, code, rec.ref),
            # More of the owner's agents they can add themself (/join).
            "more": await pa.joinable_agents(db, code),
            # A Telegram account of theirs already speaks as them on this page's bot.
            "telegram": bool(await db.public_telegram_users_of_code(rec.ref, str(code["id"]))),
            # They let the agent write to them first (when the page does: page.checkins).
            "checkins": not await public_checkins.is_off(db, str(guest["id"]), rec.ref)}


async def _session_payload(db, guest: dict, row: dict, rec: sharing.AgentRecord,
                           code: dict, known: str = "") -> dict:
    token = create_public_token(str(guest["id"]), row["agent_ref"], code["id"], row["slug"])
    return {"token": token, "expires_in": 15 * 60, "me": await _me(db, guest, rec, code, known)}


def _set_cookie(response: Response, slug: str, value: str, *, remember: bool) -> None:
    """The page's refresh cookie: kept SESSION_TTL with "remember me", else
    until the browser closes (its DB session ends after SHORT_SESSION_TTL)."""
    from captain_claw.flight_deck.auth_routes import _cookie_secure

    response.set_cookie(key=COOKIE, value=value,
                        max_age=int(pa.SESSION_TTL.total_seconds()) if remember else None,
                        httponly=True, samesite="strict", path=f"/fd/public/a/{slug}",
                        secure=_cookie_secure())


def _clear_cookie(response: Response, slug: str) -> None:
    response.delete_cookie(key=COOKIE, path=f"/fd/public/a/{slug}")


# The page in a chat bubble on another website (embed.js): browsers keep a
# third party's cookies back, so the page asks for its session in the answer
# (EMBED_HEADER) and sends it back from its own storage — which the browser
# keeps apart per website — in SESSION_HEADER. A header no other site's page
# can send here (CORS and origin_guard), so it forges nothing a cookie
# wouldn't.
EMBED_HEADER = "X-FD-Embed"
SESSION_HEADER = "X-FD-Session"
_SESSION_RE = re.compile(r"[A-Za-z0-9_-]{32,64}")


def _embedded(request: Request) -> bool:
    return request.headers.get(EMBED_HEADER) == "1"


def _session_raw(request: Request) -> str:
    """This page's refresh session on *request*: its cookie, else (in a
    bubble) the session the page kept itself."""
    raw = request.cookies.get(COOKIE) or ""
    if raw:
        return raw
    kept = (request.headers.get(SESSION_HEADER) or "").strip()
    return kept if _SESSION_RE.fullmatch(kept) else ""


def _with_session(payload: dict, request: Request, token: str) -> dict:
    """*payload*, carrying the new session for a page in a bubble."""
    return {**payload, "session": token} if _embedded(request) else payload


async def _page_disclaimer(rec: sharing.AgentRecord) -> str:
    if rec.runtime != "process":
        return ""
    try:
        from captain_claw.flight_deck import server as srv
        from captain_claw.flight_deck.archetypes import disclaimer_text

        entry = srv._load_process_registry().get(rec.slug) or {}
        return disclaimer_text(str(entry.get("disclaimer") or ""))
    except Exception:
        return ""


async def _shown(db, slug: str) -> tuple[dict, sharing.AgentRecord | None]:
    """The public page *slug* as anyone may see it: open or paused (a paused
    page still shows who it is); else the refusal."""
    try:
        return await pa.resolve_public(db, slug)
    except pa.GuestRefused as exc:
        if exc.code != "paused":
            raise _refusal(exc) from None
        row = await db.get_public_agent_by_slug(slug)
        rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
        return row, rec


@visitor_router.get("/{slug}")
async def public_page(slug: str) -> dict:
    from captain_claw.flight_deck import public_telegram, public_voice

    _require_on()
    db = get_db()
    row, rec = await _shown(db, slug)
    made_by, trusted = await pa.provenance(db, row)
    return {**pa.page_view(row, rec, disclaimer=await _page_disclaimer(rec),
                           picture=await pa.agent_picture(db, row, rec),
                           made_by=made_by, trusted=trusted),
            # "Powered by Captain" under the chat, as on the deck's sign-in page.
            "powered_by": await pa.powered_by(db),
            # The page's own Telegram bot, when it answers: "Continue in Telegram".
            "telegram": public_telegram.bot_for_page(row),
            # Answers read aloud and voice messages (public_voice): its owner's switch and key.
            "voice": await public_voice.page_voice(db, row)}


@visitor_router.get("/{slug}/picture")
async def public_picture(slug: str, v: str = "") -> Response:
    """The picture the agent's owner uploaded for it in their deck: public,
    like its title, on its page and the sign-in page. 404 when it wears an
    emoji or its initials."""
    from captain_claw.flight_deck import agent_avatar_routes

    _require_on()
    db = get_db()
    row, rec = await _shown(db, slug)
    image = (await pa.owner_avatar(db, row, rec)).get("image") or ""
    found = await agent_avatar_routes.read_picture(db, row["owner_id"], image) if image else None
    if found is None:
        raise HTTPException(404, "No picture")
    mime, raw = found
    # Its address carries the picture's id: that one never changes.
    fixed = len(v) >= 8 and image.startswith(v)
    return Response(content=raw, media_type=mime, headers={
        "Cache-Control": "public, max-age=31536000, immutable" if fixed else "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
    })


async def _home_icon(db, row: dict, rec: sharing.AgentRecord | None) -> str:
    """The address of the agent's home-screen icon without its size
    (``…/icon-<size>.png?v=…``), or "" when there's none to draw (its
    initials, or an emoji the machine has no font for)."""
    from captain_claw.flight_deck import public_agent_icons as icons

    try:
        avatar = await pa.owner_avatar(db, row, rec)
        if not avatar or not icons.can_draw(avatar):
            return ""
        v = icons.version(avatar, pa.page_view(row, rec)["accent"])
        return f"/fd/public/a/{row['slug']}/icon-{{size}}.png?v={v}"
    except Exception:  # noqa: BLE001 — a page never fails on its icon
        return ""


@visitor_router.get("/{slug}/icon-{size}.png")
async def public_icon(slug: str, size: int, v: str = "") -> Response:
    """The agent's picture as a home-screen icon (public_agent_icons): what a
    phone saving the page shows, like the picture itself public while the
    page is."""
    from captain_claw.flight_deck import agent_avatar_routes
    from captain_claw.flight_deck import public_agent_icons as icons

    _require_on()
    if size not in icons.SIZES:
        raise HTTPException(404, "No such icon")
    db = get_db()
    row, rec = await _shown(db, slug)
    avatar = await pa.owner_avatar(db, row, rec)
    accent = pa.page_view(row, rec)["accent"]
    raw = None
    if avatar.get("image"):
        found = await agent_avatar_routes.read_picture(db, row["owner_id"], avatar["image"])
        raw = found[1] if found else None
    try:
        png = await asyncio.to_thread(icons.render, avatar, raw, accent, size)
    except Exception:  # noqa: BLE001 — no picture, no font, a picture it can't read
        raise HTTPException(404, "No icon") from None
    fixed = v == icons.version(avatar, accent)
    return Response(content=png, media_type="image/png", headers={
        "Cache-Control": "public, max-age=31536000, immutable" if fixed else "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
    })


@visitor_router.get("/{slug}/manifest.webmanifest")
async def page_manifest(slug: str) -> Response:
    """The page as an installable app (its own name, colour, start URL and
    icon: the agent's picture where it has one, else the deck's)."""
    from captain_claw.flight_deck.glasses_bridge import _PNG_ICONS

    view = await public_page(slug)
    db = get_db()
    row, rec = await _shown(db, slug)
    icon = await _home_icon(db, row, rec)
    body = {
        "name": view["title"],
        "short_name": view["title"][:24],
        "description": view["tagline"],
        "start_url": f"/a/{view['slug']}",
        "scope": f"/a/{view['slug']}",
        "display": "standalone",
        "background_color": "#0b0b0c" if view["theme"] == "dark" else "#fafaf9",
        "theme_color": view["accent"],
        "icons": [{"src": icon.format(size=n), "sizes": f"{n}x{n}", "type": "image/png",
                   "purpose": "any maskable"} for n in (192, 512)] if icon else _PNG_ICONS,
    }
    return Response(content=pa.json_dumps(body).encode("utf-8"),
                    media_type="application/manifest+json",
                    headers={"Cache-Control": "no-cache"})


class RedeemBody(BaseModel):
    code: Any = ""
    remember: bool = True


@visitor_router.post("/{slug}/redeem")
async def redeem(slug: str, body: RedeemBody, request: Request, response: Response) -> dict:
    _require_on()
    _rate_limit_redeem(request, slug)
    db = get_db()
    try:
        guest, row, rec, code = await pa.redeem(db, slug, body.code)
    except pa.GuestRefused as exc:
        raise _refusal(exc) from None
    # Always a session, so the 15-minute token can be renewed; "remember me"
    # keeps it on this device for SESSION_TTL, else until the browser closes.
    token = pa.new_session_token()
    await db.create_guest_session(code["id"], hash_token(token),
                                  pa.session_expiry(remember=body.remember),
                                  remember=body.remember)
    _set_cookie(response, row["slug"], token, remember=body.remember)
    await db.touch_public_code(code["id"])
    response.headers["Cache-Control"] = "no-store"
    return _with_session(await _session_payload(db, guest, row, rec, code, pa.normalize_code(body.code) or ""),
                         request, token)


class StartBody(BaseModel):
    remember: bool = True


@visitor_router.post("/{slug}/start")
async def start(slug: str, request: Request, response: Response,
                body: StartBody | None = Body(None)) -> dict:
    """A new visitor, no code: when the page's owner turned it on, the page
    makes them a code of their own — a guest as one the owner made, with the
    limits set for new visitors — and signs them in, as redeem does. The code
    comes back this once, so they can use it on another device."""
    _require_on()
    _rate_limit_start(request, slug)
    remember = body.remember if body is not None else True
    db = get_db()
    try:
        row, rec = await pa.resolve_public(db, slug)
    except pa.GuestRefused as exc:
        raise _refusal(exc) from None
    auto = pa.load_auto(row.get("auto_codes"))
    if not auto["on"]:
        raise HTTPException(403, {"code": "no_auto", "message": pa.NO_AUTO_REASON})
    code, made = await _new_auto_code(db, row, auto, kind="person",
                                      messages=auto["messages_per_day"], tokens=auto["tokens_per_day"])
    try:
        guest, row, rec, stored = await pa._check_code(db, await db.get_public_code(made["id"]),
                                                       row, rec)
    except pa.GuestRefused as exc:
        raise _refusal(exc) from None
    token = pa.new_session_token()
    await db.create_guest_session(stored["id"], hash_token(token),
                                  pa.session_expiry(remember=remember), remember=remember)
    _set_cookie(response, row["slug"], token, remember=remember)
    await db.touch_public_code(stored["id"])
    response.headers["Cache-Control"] = "no-store"
    log.info("A new visitor got a code", agent=rec.slug)
    return _with_session({**await _session_payload(db, guest, row, rec, stored, code), "code": code},
                         request, token)


async def _new_auto_code(db, row: dict, auto: dict, *, kind: str, messages: int,
                         tokens: int) -> tuple[str, dict]:
    """A code the page makes for a new visitor (``auto``: its settings for
    them), with these daily limits: ``(the code, its row)``; HTTPException
    when the page can't make one now."""
    code = pa.new_code()
    item = {"code_hash": pa.code_hash(code), "code_enc": pa.seal_code(code), "label": "",
            "expires_at": pa.auto_expiry(auto), "messages_per_day": messages,
            "tokens_per_day": tokens, "kind": kind}
    try:
        (made,) = await db.create_public_codes(
            row["agent_ref"], str(row["owner_id"]), [item],
            password_hash=await asyncio.to_thread(pa.unusable_password_hash),
            max_codes=pa.MAX_AUTO_CODES_PER_AGENT, origin="auto",
            day_cap=auto["per_day"], day_start=pa.day_start())
    except LookupError:
        raise HTTPException(404, {"code": "gone", "message": "This page isn't available"}) from None
    except PublicDoorFull:
        raise HTTPException(429, {"code": "full", "message": pa.DOOR_FULL_REASON}) from None
    except OverflowError:
        raise HTTPException(429, {"code": "full", "message": pa.DOOR_CLOSED_REASON}) from None
    return code, made


async def make_agent_code(db, slug: str) -> tuple[dict, dict, dict]:
    """A code the page makes for an AI agent at its MCP sign-in
    (``mcp_oauth_routes``), when it makes codes for new visitors and takes
    agents: as Start's, with the page's daily limits for agents' codes.
    ``(guest, public row, code row + "code": the code, shown once)``;
    HTTPException or GuestRefused otherwise."""
    row, rec = await pa.resolve_public(db, slug)
    auto = pa.load_auto(row.get("auto_codes"))
    if not auto["on"]:
        raise HTTPException(403, {"code": "no_auto", "message": pa.NO_AUTO_REASON})
    agents = pa.load_agents(row.get("agents"))
    if not agents["on"]:
        raise HTTPException(403, {"code": "agents_off",
                                  "message": "This page doesn't take AI agents."})
    code, made = await _new_auto_code(db, row, auto, kind="agent",
                                      messages=agents["messages_per_day"],
                                      tokens=agents["tokens_per_day"])
    guest, row, rec, stored = await pa._check_code(db, await db.get_public_code(made["id"]), row, rec)
    log.info("An AI agent got a code", agent=rec.slug)
    return guest, row, {**stored, "code": code}


@visitor_router.post("/{slug}/refresh")
async def refresh(slug: str, request: Request, response: Response) -> dict:
    _require_on()
    response.headers["Cache-Control"] = "no-store"
    raw = _session_raw(request)
    db = get_db()
    session = await db.get_guest_session(hash_token(raw)) if raw else None
    if session is None or pa.expired(session["expires_at"]):
        if session is not None:
            await db.delete_guest_session(hash_token(raw))
        _clear_cookie(response, slug)
        raise HTTPException(401, {"code": "signed_out", "message": "Enter your code"})
    code = await db.get_public_code(session["code_id"])
    try:
        row, rec = await pa.resolve_public(db, slug)
        guest, row, rec, code = await pa._check_code(db, code, row, rec)
    except pa.GuestRefused as exc:
        if exc.code in ("revoked", "expired", "signed_out"):
            await db.delete_guest_session(hash_token(raw))
            _clear_cookie(response, slug)
        raise _refusal(exc) from None
    if session.get("remember", 1):  # a browser-session cookie's session doesn't slide
        await db.extend_guest_session(session["id"], pa.session_expiry())
    await db.touch_public_code(code["id"])
    return await _session_payload(db, guest, row, rec, code)


@visitor_router.post("/{slug}/signout")
async def signout(slug: str, request: Request, response: Response) -> dict:
    raw = _session_raw(request)
    if raw:
        await get_db().delete_guest_session(hash_token(raw))
    _clear_cookie(response, slug)
    return {"ok": True}


@visitor_router.get("/{slug}/me")
async def get_me(slug: str, request: Request) -> dict:
    guest, _row, rec, code = await _guest(request, slug)
    return await _me(get_db(), guest, rec, code)


class NameBody(BaseModel):
    name: Any = ""


@visitor_router.put("/{slug}/me")
async def set_me(slug: str, request: Request, body: NameBody = Body(...)) -> dict:
    guest, _row, rec, code = await _guest(request, slug)
    try:
        name = pa.clean_name(body.name)
    except ValueError as exc:
        raise HTTPException(400, {"code": "invalid", "message": str(exc)}) from None
    db = get_db()
    await db.set_guest_name(str(guest["id"]), name)
    return await _me(db, {**guest, "display_name": name}, rec, code)


# Voice messages: per visitor, a minute and an hour (each costs the owner a transcription).
VOICE_LIMIT = (12, 60.0)
VOICE_HOURLY_LIMIT = (90, 3600.0)
VOICE_FAILED = "Couldn't turn that into text right now. Try again, or type it."
VOICE_NOTHING = "Couldn't hear anything in that. Try again a little closer to the mic."
_voice_minute = None
_voice_hourly = None


@visitor_router.post("/{slug}/voice")
async def voice_message(slug: str, request: Request) -> dict:
    """A visitor's voice message (the recording's bytes): its text, which
    their page then sends as their message (public_voice)."""
    from captain_claw import soniox_api
    from captain_claw.flight_deck import public_voice, soniox_routes

    global _voice_minute, _voice_hourly
    guest, row, rec, _code = await _guest(request, slug)
    db = get_db()
    voice = public_voice.load_voice(pa.load_settings(row.get("settings")))
    if not voice["on"] or not await public_voice.page_key(db, str(row["owner_id"])):
        raise HTTPException(403, {"code": "voice_off", "message": "Voice messages aren't on for this page."})
    mime, ext = public_voice.voice_mime(request.headers.get("content-type") or "")
    if not mime:
        raise HTTPException(415, {"code": "invalid", "message": "That recording's format isn't one this page takes."})
    size = request.headers.get("content-length") or ""
    if size.isdigit() and int(size) > public_voice.VOICE_MESSAGE_MAX_BYTES:
        raise HTTPException(413, {"code": "too_large", "message": "That recording is too long."})
    ar = _limiters()
    if _voice_minute is None:
        _voice_minute, _voice_hourly = ar._PairLimiter(), ar._PairLimiter()
    try:
        ar._rate_limit(_voice_minute, str(guest["id"]), VOICE_LIMIT)
        ar._rate_limit(_voice_hourly, str(guest["id"]), VOICE_HOURLY_LIMIT)
    except HTTPException:
        raise HTTPException(429, {"code": "rate_limited",
                                  "message": "That's a lot of voice messages. Wait a moment, or type."}) from None
    # Nothing left to send today: no transcription it couldn't go with.
    st = await usage_quota.guest_status(db, guest, agent_owner=rec.owner, agent_ref=rec.ref)
    if st.get("blocked"):
        raise HTTPException(429, {"code": "quota", "message": "You've used today's messages."})
    audio = bytearray()
    async for chunk in request.stream():
        audio.extend(chunk)
        if len(audio) > public_voice.VOICE_MESSAGE_MAX_BYTES:
            raise HTTPException(413, {"code": "too_large", "message": "That recording is too long."})
    if len(audio) < 200:
        raise HTTPException(422, {"code": "no_speech", "message": VOICE_NOTHING})
    try:
        text = await public_voice.transcribe(
            str(row["owner_id"]), bytes(audio), mime=mime, ext=ext, language=voice["language"],
            slug=str(row["slug"]))
    except (soniox_routes.SonioxNotConnected, soniox_api.SonioxError) as exc:
        log.info("A visitor's voice message wasn't transcribed", error=type(exc).__name__)
        raise HTTPException(502, {"code": "voice_failed", "message": VOICE_FAILED}) from None
    if not text:
        raise HTTPException(422, {"code": "no_speech", "message": VOICE_NOTHING})
    return {"text": text}


async def _own_code(request: Request, slug: str) -> tuple[dict, dict | None]:
    """``(code, page row)`` of the visitor on this request, from their guest
    token or this page's cookie, whatever the page or the code's state now
    (paused, revoked, expired): deleting their data is always theirs to do.
    HTTPException 401 when neither names a code of theirs here."""
    db = get_db()
    row = await db.get_public_agent_by_slug(slug) if isinstance(slug, str) else None
    claims = decode_public_token(_bearer(request))
    code = None
    if claims is not None and claims.get("slug") == slug:
        code = await db.get_public_code(str(claims.get("cid") or ""))
        if code is not None and (code.get("user_id") != claims.get("sub")
                                 or claims.get("ref") not in pa.code_refs(code)):
            code = None
    if code is None:
        raw = _session_raw(request)
        session = await db.get_guest_session(hash_token(raw)) if raw else None
        if session is not None and not pa.expired(session["expires_at"]):
            code = await db.get_public_code(session["code_id"])
            if code is not None and (row is None or row["agent_ref"] not in pa.code_refs(code)):
                code = None
    if code is None or (row is not None and code.get("owner_id") != row.get("owner_id")):
        raise HTTPException(401, {"code": "signed_out", "message": "Enter your code again"})
    return code, row


async def _tell_owner_data_deleted(db, owner_id: str, who: str, title: str, agents: int) -> None:
    """Tell the owner on their Line that a visitor deleted their data (named
    by the code's label, the owner's own words, never what they typed).
    Never raises."""
    try:
        from captain_claw.flight_deck import line

        where = f"“{title}”" + (f" and {agents - 1} more of your agents" if agents > 1 else "")
        await line.post(
            owner_id, "deck", f"A visitor deleted their data on “{title}”",
            f"{who} deleted their data: their conversations, files, tables, memory notes and "
            f"scheduled tasks on {where}, and their code with them. They can't be brought back.",
            bell_type="info")
    except Exception as exc:  # noqa: BLE001 — the data is gone; only the notice isn't
        log.debug("Visitor data notice not put on the Line", error=type(exc).__name__)


@visitor_router.delete("/{slug}/me")
async def delete_my_data(slug: str, request: Request, response: Response) -> dict:
    """The visitor deletes their data (plan §5.8): their conversations, files,
    tables, memory notes and scheduled tasks on every agent their code opens,
    and the code itself, as when the owner deletes it. Their reports keep only
    the reason. They're signed out; the owner is told."""
    response.headers["Cache-Control"] = "no-store"
    code, row = await _own_code(request, slug)
    _clear_cookie(response, slug)
    await forget_visitor(get_db(), code, row, slug)
    return {"ok": True}


async def forget_visitor(db, code: dict, row: dict | None, slug: str) -> None:
    """Everything of the visitor behind *code* gone (plan §5.8), from the
    page or another door (Telegram's /delete): their traces, the code, their
    sockets, what every agent the code opens keeps of them; the owner told.
    Nothing when the code was deleted already."""
    gid = str(code["user_id"])
    owner_id = str(code["owner_id"])
    refs = pa.code_refs(code)
    traces = await db.forget_guest_traces(gid)
    guest = await db.delete_public_code(str(code["id"]), owner_id)
    if not guest:  # deleted already, by them or the owner, since the check
        return
    for ref in refs:
        await member_routes_revoke(ref, guest, "You deleted your data")
    # No name: an agent that can't be asked now waits in a queue that keeps it.
    later = await pa.purge_guest(db, refs, guest, "")
    title = _page_title(row) if row is not None else slug
    label = pa.one_line(code.get("label") or "", 80)
    await _tell_owner_data_deleted(db, owner_id, f"A visitor ({label})" if label else "A visitor",
                                   title, len(refs))
    log.info("A visitor deleted their data", code=str(code["id"]), agents=len(refs),
             agents_to_clear_later=len(later), reports=traces.get("reports", 0))


class SwitchBody(BaseModel):
    to: Any = ""


@visitor_router.post("/{slug}/switch")
async def switch_agent(slug: str, request: Request, response: Response,
                       body: SwitchBody = Body(...)) -> dict:
    """Go to another agent the visitor's code opens: a session for that
    page, remembered as this page's is, its cookie set for that page's path.
    The visitor then opens ``/a/{to}`` and signs in from the cookie."""
    guest, _row, _rec, code = await _guest(request, slug)
    return await _go_to(request, response, get_db(), guest, code,
                        body.to if isinstance(body.to, str) else "")


async def _go_to(request: Request, response: Response, db, guest: dict, code: dict,
                 to: str) -> dict:
    try:
        row, rec = await pa.resolve_public(db, to)
        guest, row, rec, code = await pa._check_code(db, code, row, rec, str(guest["id"]))
    except pa.GuestRefused as exc:
        if exc.code == "signed_out":  # the code doesn't open that one
            raise HTTPException(404, {"code": "gone", "message": "This page isn't available"}) from None
        raise _refusal(exc) from None
    raw = _session_raw(request)
    here = await db.get_guest_session(hash_token(raw)) if raw else None
    remember = bool(here.get("remember", 1)) if here is not None and here["code_id"] == code["id"] else False
    token = pa.new_session_token()
    await db.create_guest_session(code["id"], hash_token(token), pa.session_expiry(remember=remember),
                                  remember=remember)
    _set_cookie(response, row["slug"], token, remember=remember)
    response.headers["Cache-Control"] = "no-store"
    return _with_session({"slug": row["slug"], "path": f"/a/{row['slug']}"}, request, token)


@visitor_router.post("/{slug}/join")
async def join_agent(slug: str, request: Request, response: Response,
                     body: SwitchBody = Body(...)) -> dict:
    """Add another of the owner's agents to the visitor's code — one the
    sign-in page lists and that lets anyone in — then go there as /switch
    does. They stay one visitor on both: their name, allowance and memory go
    with them. Counts as a new visitor at that agent's door."""
    guest, _row, _rec, code = await _guest(request, slug)
    db = get_db()
    to = body.to if isinstance(body.to, str) else ""
    gone = HTTPException(404, {"code": "gone", "message": "This page isn't available"})
    try:
        row, rec = await pa.resolve_public(db, to)
    except pa.GuestRefused as exc:
        raise _refusal(exc) from None
    ref, gid = row["agent_ref"], str(guest["id"])
    if ref not in pa.code_refs(code):
        auto = pa.load_auto(row.get("auto_codes"))
        if row["owner_id"] != code["owner_id"] or not row.get("listed") or not auto["on"]:
            raise gone
        try:
            await db.join_public_code_agent(code["id"], gid, code["owner_id"], ref,
                                            max_codes=pa.MAX_AUTO_CODES_PER_AGENT,
                                            day_cap=auto["per_day"], day_start=pa.day_start())
        except LookupError:
            raise gone from None
        except PublicDoorFull:
            raise HTTPException(429, {"code": "full", "message": pa.DOOR_FULL_REASON}) from None
        except OverflowError:
            raise HTTPException(429, {"code": "full", "message": pa.DOOR_CLOSED_REASON}) from None
        sharing.invalidate_member_cache(ref, gid)
        await _refresh_members(db, ref)
        log.info("A visitor added another agent", agent=rec.slug)
        code = await db.get_public_code(code["id"]) or code
    return await _go_to(request, response, db, guest, code, row["slug"])


# The visitor's memory (visitor_memory): their notes, on every agent their code opens.


class NoteBody(BaseModel):
    text: Any = ""


@visitor_router.get("/{slug}/memory")
async def memory_list(slug: str, request: Request) -> dict:
    guest, _row, _rec, _code = await _guest(request, slug)
    return await vm.visitor_list(get_db(), str(guest["id"]))


@visitor_router.post("/{slug}/memory")
async def memory_add(slug: str, request: Request, body: NoteBody = Body(...)) -> dict:
    guest, _row, _rec, _code = await _guest(request, slug)
    return await vm.visitor_add(get_db(), str(guest["id"]), body.text)


@visitor_router.put("/{slug}/memory/{note_id}")
async def memory_update(slug: str, note_id: str, request: Request, body: NoteBody = Body(...)) -> dict:
    guest, _row, _rec, _code = await _guest(request, slug)
    return await vm.visitor_update(get_db(), str(guest["id"]), note_id, body.text)


@visitor_router.delete("/{slug}/memory/{note_id}")
async def memory_delete(slug: str, note_id: str, request: Request) -> dict:
    guest, _row, _rec, _code = await _guest(request, slug)
    return await vm.visitor_delete(get_db(), str(guest["id"]), note_id)


@visitor_router.delete("/{slug}/memory")
async def memory_clear(slug: str, request: Request) -> dict:
    guest, _row, _rec, _code = await _guest(request, slug)
    return await vm.visitor_clear(get_db(), str(guest["id"]))


# A visitor's own accounts on the systems the agent uses (visitor_accounts,
# plan §5.15): a key typed here, or a sign-in in a popup. Never a key or token
# back out.

ACCOUNT_COOKIE_PATH = "/fd/public/accounts"
ACCOUNT_TICKET_COOKIE = "fd_visitor_account_ticket"
ACCOUNT_STATE_COOKIE = "fd_visitor_account"


class AccountKeyBody(BaseModel):
    key: Any = ""
    user: Any = ""


def _account_record(row: dict, rec: sharing.AgentRecord, server: str) -> dict:
    try:
        return va.page_record(row, rec, server)
    except LookupError:
        raise HTTPException(404, "This page has no account by that name") from None


@visitor_router.get("/{slug}/accounts")
async def accounts_list(slug: str, request: Request) -> dict:
    guest, row, rec, _code = await _guest(request, slug)
    return await va.page_view(get_db(), str(guest["id"]), row, rec)


@visitor_router.put("/{slug}/accounts/{server}")
async def accounts_key(slug: str, server: str, request: Request,
                       body: AccountKeyBody = Body(...)) -> dict:
    """The visitor's own key for one account (masked box on the page)."""
    from captain_claw.flight_deck.mcp_manager import get_manager

    guest, row, rec, _code = await _guest(request, slug)
    record = _account_record(row, rec, server)
    db, gid = get_db(), str(guest["id"])
    try:
        await va.save_key(db, gid, record, body.key, body.user)
    except va.VisitorAccountError as exc:
        raise HTTPException(400, str(exc)) from None
    await get_manager().forget_visitor(server, gid)
    return await va.page_view(db, gid, row, rec)


@visitor_router.delete("/{slug}/accounts/{server}")
async def accounts_disconnect(slug: str, server: str, request: Request) -> dict:
    guest, row, rec, _code = await _guest(request, slug)
    record = _account_record(row, rec, server)
    db, gid = get_db(), str(guest["id"])
    await va.disconnect(db, gid, record)
    return await va.page_view(db, gid, row, rec)


@visitor_router.post("/{slug}/accounts/{server}/connect")
async def accounts_connect(slug: str, server: str, request: Request) -> Response:
    """A one-use ticket (also an HttpOnly cookie) that lets this browser's
    popup start the visitor's sign-in to ``server``."""
    from fastapi.responses import JSONResponse

    from captain_claw.flight_deck import google_oauth_routes as g

    guest, row, rec, _code = await _guest(request, slug)
    record = _account_record(row, rec, server)
    if va.mode(record) != "oauth":
        raise HTTPException(400, "This account takes a key, not a sign-in")
    if not va.can_keep():
        raise HTTPException(400, va.NO_CRYPTO)
    ticket = va.new_ticket(str(guest["id"]), slug, server)
    resp = JSONResponse({"url": f"{ACCOUNT_COOKIE_PATH}/login?ticket={ticket}"},
                        headers={"Cache-Control": "no-store"})
    resp.set_cookie(key=ACCOUNT_TICKET_COOKIE, value=ticket, max_age=va.TICKET_TTL, httponly=True,
                    samesite="strict", path=ACCOUNT_COOKIE_PATH, secure=g._state_cookie_secure(request))
    return resp


def _account_page(*, ok: bool, title: str, detail: str = "", slug: str = "", status_code: int = 200):
    from captain_claw.flight_deck import google_oauth_routes as g

    return g._callback_html(ok=ok, title=title, detail=detail, status_code=status_code,
                            message_type=va.MESSAGE_TYPE,
                            back_to=f"/a/{slug}" if pa.SLUG_RE.fullmatch(slug or "") else "/")


async def _account_still_offered(db, slug: str, guest_id: str, server: str) -> dict | None:
    """The account's record when the page is open, still offers it to its
    visitors and the guest still exists; else None."""
    try:
        row, rec = await pa.resolve_public(db, slug)
        record = va.page_record(row, rec, server)
    except (pa.GuestRefused, LookupError):
        return None
    if va.mode(record) != "oauth" or await db.get_user_by_id(guest_id) is None:
        return None
    return record


@listing_router.get("/accounts/login")
async def accounts_login(request: Request) -> Response:
    """The popup: take the ticket from this browser only, then send it to
    the system's sign-in."""
    from fastapi.responses import RedirectResponse

    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import mcp_client_oauth

    _require_on()
    ticket = request.query_params.get("ticket", "")
    entry = va.take_ticket(ticket)
    if entry is None or not g._same_secret(ticket, request.cookies.get(ACCOUNT_TICKET_COOKIE, "")):
        return _account_page(ok=False, title="This link has expired",
                             detail="Go back to the page and click Connect again.", status_code=401)
    slug = str(entry["slug"])
    record = await _account_still_offered(get_db(), slug, str(entry["guest"]), str(entry["server"]))
    if record is None:
        return _account_page(ok=False, title="This account isn't offered here any more", slug=slug,
                             status_code=404)
    try:
        url, _state, browser = await va.begin_sign_in(record, va.callback_url(request), entry)
    except mcp_client_oauth.MCPOAuthError as exc:
        log.warning("A visitor's sign-in couldn't start", server=record["name"], error=str(exc))
        return _account_page(ok=False, title=f"Can't sign in to {va.title(record)} right now",
                             detail="Try again later, or tell the page's owner.", slug=slug)
    resp = RedirectResponse(url, status_code=302)
    secure = g._state_cookie_secure(request)
    resp.set_cookie(key=ACCOUNT_STATE_COOKIE, value=browser, max_age=va.PENDING_TTL, httponly=True,
                    samesite="lax", path=ACCOUNT_COOKIE_PATH, secure=secure)
    resp.delete_cookie(ACCOUNT_TICKET_COOKIE, path=ACCOUNT_COOKIE_PATH, secure=secure, httponly=True,
                       samesite="strict")
    return resp


@listing_router.get("/accounts/callback")
async def accounts_callback(request: Request) -> Response:
    """The system's redirect back: swap the code for the visitor's tokens."""
    from captain_claw.flight_deck import google_oauth_routes as g

    resp = await _complete_account_sign_in(request)
    resp.delete_cookie(ACCOUNT_STATE_COOKIE, path=ACCOUNT_COOKIE_PATH,
                       secure=g._state_cookie_secure(request), httponly=True, samesite="lax")
    return resp


async def _complete_account_sign_in(request: Request) -> Response:
    from captain_claw.flight_deck import google_oauth_routes as g
    from captain_claw.flight_deck import mcp_client_oauth

    _require_on()
    pending = va.take_pending(request.query_params.get("state", ""))
    slug = str((pending or {}).get("slug") or "")
    if request.query_params.get("error"):
        return _account_page(ok=False, title="The sign-in didn't finish", slug=slug,
                             detail="Nothing was saved. You can try again from the page.")
    code = request.query_params.get("code", "")
    if not code or pending is None:
        return _account_page(ok=False, title="This sign-in has expired",
                             detail="Nothing was saved. Go back to the page and click Connect again.")
    if not g._same_secret(str(pending.get("browser") or ""), request.cookies.get(ACCOUNT_STATE_COOKIE, "")):
        log.warning("A visitor's sign-in was refused: not started in this browser")
        return _account_page(ok=False, title="This sign-in wasn't started in this browser", slug=slug,
                             detail="Nothing was saved. Click Connect again on the page.", status_code=400)
    db = get_db()
    record = await _account_still_offered(db, slug, str(pending["guest"]), str(pending["server"]))
    if record is None or record.get("url") != pending.get("server_url"):
        return _account_page(ok=False, title="This account changed during the sign-in", slug=slug,
                             detail="Nothing was saved.")
    try:
        await va.complete_sign_in(db, record, pending, code, request.query_params.get("iss", ""))
    except (mcp_client_oauth.MCPOAuthError, va.VisitorAccountError) as exc:
        log.warning("A visitor's sign-in failed", server=record["name"], error=type(exc).__name__)
        return _account_page(ok=False, title="The sign-in didn't finish", slug=slug,
                             detail="Nothing was saved. You can try again from the page.")
    return _account_page(ok=True, title="Connected", slug=slug,
                         detail=f"Your {va.title(record)} account is connected. You can go back to the chat.")


# The visitor's scheduled tasks (public_schedules): set up by the agent on
# their turn; here they see, pause, resume, run and delete them.


async def _titles(db, jobs: list[dict]) -> dict[str, str]:
    """Each task's agent, by the title its page shows."""
    out: dict[str, str] = {}
    for job in jobs:
        ref = str(ps._delivery(job).get("ref") or "")
        if ref and ref not in out:
            row = await db.get_public_agent(ref)
            out[ref] = str(pa.load_settings((row or {}).get("settings")).get("title") or "") or "Agent"
    return out


async def _schedules_view(db, guest_id: str, row: dict) -> dict:
    jobs = ps.mine(guest_id)
    titles = await _titles(db, jobs)
    return {"tasks": [ps.view(j, titles) for j in jobs], "max": ps.MAX_PER_VISITOR,
            "allowed": ps.allowed(row)}


@visitor_router.get("/{slug}/schedules")
async def schedules_list(slug: str, request: Request) -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    return await _schedules_view(get_db(), str(guest["id"]), row)


@visitor_router.post("/{slug}/schedules/{job_id}/{action}")
async def schedules_act(slug: str, job_id: str, action: str, request: Request) -> dict:
    """``pause``, ``resume`` or ``run`` (now, in the background: its reply
    comes in the chat it was set up from) one of the visitor's tasks."""
    from captain_claw.flight_deck import fd_scheduler

    guest, row, _rec, _code = await _guest(request, slug)
    guest_id = str(guest["id"])
    try:
        job = ps.find(guest_id, job_id)
        if action in ("pause", "resume"):
            ps.set_enabled(guest_id, job["id"], action == "resume")
        elif action == "run":
            if job["id"] in fd_scheduler._IN_FLIGHT:
                raise HTTPException(409, "It's running now.")
            fd_scheduler._spawn(fd_scheduler.run_job(job, trigger="manual", force=True))
        else:
            raise HTTPException(404, "Not found")
    except ps.ScheduleRefused as exc:
        raise HTTPException(404, str(exc)) from None
    return await _schedules_view(get_db(), guest_id, row)


@visitor_router.delete("/{slug}/schedules/{job_id}")
async def schedules_delete(slug: str, job_id: str, request: Request) -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    try:
        ps.delete(str(guest["id"]), job_id)
    except ps.ScheduleRefused as exc:
        raise HTTPException(404, str(exc)) from None
    return await _schedules_view(get_db(), str(guest["id"]), row)


# Notifications on the visitor's devices (visitor_push), for this page's replies.


class PushKeys(BaseModel):
    p256dh: str = Field("", max_length=200)
    auth: str = Field("", max_length=100)


class PushSubscription(BaseModel):
    endpoint: str = Field("", max_length=2000)
    keys: PushKeys = Field(default_factory=PushKeys)


class PushOnBody(BaseModel):
    subscription: PushSubscription = Field(default_factory=PushSubscription)
    origin: str = Field("", max_length=200)


class PushOffBody(BaseModel):
    endpoint: str = Field("", max_length=2000)


@visitor_router.get("/{slug}/push")
async def push_key(slug: str, request: Request) -> dict:
    """The deck's public key, for the browser's subscription."""
    await _guest(request, slug)
    return {"key": await asyncio.to_thread(visitor_push.public_key)}


@visitor_router.post("/{slug}/push")
async def push_on(slug: str, request: Request, body: PushOnBody = Body(...)) -> dict:
    """This device gets a notification when a reply on this page comes in
    while no page of theirs shows it (again: kept once)."""
    guest, row, _rec, _code = await _guest(request, slug)
    try:
        await visitor_push.add(get_db(), str(guest["id"]), row["agent_ref"],
                               body.subscription.model_dump(), body.origin)
    except visitor_push.DeviceRefused as exc:
        raise HTTPException(422, str(exc)) from None
    return {"on": True}


@visitor_router.post("/{slug}/push/off")
async def push_off(slug: str, request: Request, body: PushOffBody = Body(...)) -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    await visitor_push.remove(get_db(), str(guest["id"]), row["agent_ref"], body.endpoint)
    return {"on": False}


class CheckinsBody(BaseModel):
    on: bool = True


@visitor_router.post("/{slug}/checkins")
async def checkins_on(slug: str, request: Request, body: CheckinsBody = Body(...)) -> dict:
    """The visitor lets (or stops) this agent writing to them first
    (public_checkins); kept with them, for this page."""
    guest, row, _rec, _code = await _guest(request, slug)
    await public_checkins.set_off(get_db(), str(guest["id"]), row["agent_ref"], not body.on)
    return {"on": body.on}


@visitor_router.post("/{slug}/telegram")
async def telegram_link(slug: str, request: Request) -> dict:
    """A one-time link to the page's bot that carries this visitor there: their
    Telegram account then speaks as them, in the same conversation."""
    from captain_claw.flight_deck import public_telegram

    _guest_row, row, _rec, code = await _guest(request, slug)
    username = public_telegram.bot_for_page(row)
    if not username:
        raise HTTPException(404, {"code": "no_telegram", "message": "This agent isn't on Telegram right now."})
    token = public_telegram.make_link(str(row["agent_ref"]), str(code["id"]))
    return {"link": f"https://t.me/{username}?start={token}", "expires_in": int(public_telegram.LINK_TTL)}


# Files: the member routes, for the guest, on this page's agent only.


@visitor_router.get("/{slug}/files")
async def guest_files(slug: str, request: Request) -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    return await swr.list_files(ref=row["agent_ref"], user=_speaking(guest))


@visitor_router.get("/{slug}/files/view")
async def guest_file_view(slug: str, request: Request, file_id: str = Query("", alias="id")):
    guest, row, _rec, _code = await _guest(request, slug)
    return await swr.view_file(ref=row["agent_ref"], file_id=file_id, user=_speaking(guest))


@visitor_router.get("/{slug}/files/download")
async def guest_file_download(slug: str, request: Request, file_id: str = Query("", alias="id")):
    guest, row, _rec, _code = await _guest(request, slug)
    return await swr.download_file(ref=row["agent_ref"], file_id=file_id, user=_speaking(guest))


@visitor_router.post("/{slug}/files/upload")
async def guest_file_upload(slug: str, request: Request, lane: str = "A") -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    return await swr.upload_file(request, ref=row["agent_ref"], lane=lane, user=_speaking(guest))


@visitor_router.post("/{slug}/files/delete")
async def guest_file_delete(slug: str, request: Request, body: swr.FileIdBody) -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    return await swr.delete_file(body=body, ref=row["agent_ref"], user=_speaking(guest))


# Tables: the visitor's OWN tables in the agent's datastore, read-only here
# (the agent creates and changes them in chat). Never the owner's tables —
# what a member may browse (an owner's reference data) can hold other people's
# details on a page anyone with a code opens — and never a name: each row says
# only whether the visitor added it.

_TABLE_FIELDS = ("name", "columns", "row_count", "created_at", "updated_at")
NO_TABLE_DETAIL = "No such table"


async def _own_tables(guest: dict, row: dict) -> list[dict]:
    tables = await swr.list_tables(ref=row["agent_ref"], user=_speaking(guest))
    return [{k: t.get(k) for k in _TABLE_FIELDS} for t in tables
            if isinstance(t, dict) and (t.get("created_by") or {}).get("kind") == "me"]


async def _require_own_table(guest: dict, row: dict, name: str) -> None:
    if not any(t["name"] == name for t in await _own_tables(guest, row)):
        raise HTTPException(404, NO_TABLE_DETAIL)


@visitor_router.get("/{slug}/datastore/tables")
async def guest_tables(slug: str, request: Request) -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    return {"tables": await _own_tables(guest, row)}


@visitor_router.get("/{slug}/datastore/tables/{name}/rows")
async def guest_table_rows(slug: str, name: str, request: Request, limit: int = 50, offset: int = 0,
                           order_by: str = "_id", order_dir: str = "asc") -> dict:
    guest, row, _rec, _code = await _guest(request, slug)
    await _require_own_table(guest, row, name)
    body = await swr.table_rows(name=name, ref=row["agent_ref"], limit=limit, offset=offset,
                                order_by=order_by, order_dir=order_dir, user=_speaking(guest))
    rows = []
    for r in body.get("rows") or []:
        creator = r.get("_creator") if isinstance(r.get("_creator"), dict) else {}
        rows.append({**{k: v for k, v in r.items() if k != "_creator"},
                     "_mine": creator.get("kind") == "me"})
    return {**body, "rows": rows}


@visitor_router.get("/{slug}/datastore/tables/{name}/export")
async def guest_table_export(slug: str, name: str, request: Request,
                             fmt: str = Query("csv", alias="format")) -> Response:
    guest, row, _rec, _code = await _guest(request, slug)
    await _require_own_table(guest, row, name)
    return await swr.table_export(name=name, ref=row["agent_ref"], fmt=fmt, user=_speaking(guest))



# Apps (agent_apps.py): the page's agent's apps for visitors. Records go to the
# app's table on the agent as the visitor (their own rows only).


async def _guest_app(request: Request, slug: str, app_id: str):
    guest, row, _rec, _code = await _guest(request, slug)
    from captain_claw.flight_deck import agent_apps

    app = await get_db().get_agent_app(app_id) if agent_apps.valid_id(app_id) else None
    if app is None or not agent_apps.open_for_visitors(app, row["agent_ref"]):
        raise HTTPException(404, "No such app")
    return _speaking(guest), app


@visitor_router.get("/{slug}/apps")
async def guest_apps(slug: str, request: Request) -> dict:
    from captain_claw.flight_deck import agent_apps

    _guest_user, row, _rec, _code = await _guest(request, slug)
    rows = await get_db().list_agent_apps(row["agent_ref"])
    return {"apps": [agent_apps.user_view(a) for a in rows
                     if agent_apps.open_for_visitors(a, row["agent_ref"])]}


@visitor_router.post("/{slug}/apps/{app_id}/open")
async def guest_app_open(slug: str, app_id: str, request: Request) -> dict:
    from captain_claw.flight_deck import agent_apps_routes

    _user, app = await _guest_app(request, slug, app_id)
    return agent_apps_routes.opened(app)


@visitor_router.get("/{slug}/apps/{app_id}/records")
async def guest_app_records(slug: str, app_id: str, request: Request, limit: int = 100,
                            offset: int = 0, order: str = "newest") -> dict:
    from captain_claw.flight_deck import agent_apps_routes

    user, app = await _guest_app(request, slug, app_id)
    return await agent_apps_routes.records_list(user, app, limit=limit, offset=offset, order=order)


@visitor_router.post("/{slug}/apps/{app_id}/records")
async def guest_app_add(slug: str, app_id: str, request: Request, body: dict = Body(...)) -> dict:
    from captain_claw.flight_deck import agent_apps_routes

    user, app = await _guest_app(request, slug, app_id)
    return await agent_apps_routes.records_add(user, app, body.get("rows"))


@visitor_router.post("/{slug}/apps/{app_id}/records/{record_id}")
async def guest_app_update(slug: str, app_id: str, record_id: int, request: Request,
                           body: dict = Body(...)) -> dict:
    from captain_claw.flight_deck import agent_apps_routes

    user, app = await _guest_app(request, slug, app_id)
    return await agent_apps_routes.record_update(user, app, record_id, body.get("values"))


@visitor_router.post("/{slug}/apps/{app_id}/records/{record_id}/delete")
async def guest_app_delete(slug: str, app_id: str, record_id: int, request: Request) -> dict:
    from captain_claw.flight_deck import agent_apps_routes

    user, app = await _guest_app(request, slug, app_id)
    return await agent_apps_routes.record_delete(user, app, record_id)


# The agent's questions and approval cards (ask_user, approvals.py): they open
# on the visitor's page, which long-polls them, and are answered there. Only
# this page's agent's, never another one the code opens.


class GuestAnswerBody(BaseModel):
    answers: dict[str, Any] | None = None
    declined: bool = False


def _asked_by(rec: sharing.AgentRecord):
    return lambda a: bool(a.asker) and a.asker == rec.slug


@visitor_router.get("/{slug}/asks")
async def guest_asks(slug: str, request: Request, wait: float = Query(0, ge=0, le=25),
                     known: str = Query("", max_length=2000)) -> dict:
    guest, _row, rec, _code = await _guest(request, slug)
    seen = {k for k in known.split(",") if k}
    return {"asks": await person_asks.wait_for_change(str(guest["id"]), seen, wait,
                                                       match=_asked_by(rec))}


@visitor_router.get("/{slug}/update")
async def guest_update_notice(slug: str, request: Request) -> dict:
    """The deck's update notice, as everyone signed in to the deck gets it
    (deck_update.notice: a level, a countdown, how the last one ended; no
    versions, no names): the visitor's page shows the countdown too."""
    from captain_claw.flight_deck import deck_update

    await _guest(request, slug)
    return deck_update.notice()


@visitor_router.post("/{slug}/asks/{ask_id}")
async def guest_answer(slug: str, ask_id: str, body: GuestAnswerBody, request: Request) -> dict:
    guest, _row, rec, _code = await _guest(request, slug)
    gone = "That question isn't open any more."
    if not any(a["id"] == ask_id for a in person_asks.open_for(str(guest["id"]), _asked_by(rec))):
        raise HTTPException(404, gone)
    try:
        person_asks.answer(ask_id, str(guest["id"]), answers=body.answers, declined=body.declined)
    except KeyError:
        raise HTTPException(404, gone) from None
    except person_asks.AskError as exc:
        raise HTTPException(422, str(exc)) from None
    return {"ok": True}


# The chat socket.


def guest_profile(name: str) -> tuple[str, str]:
    """``(full, compact)`` describing a visitor to the agent, in place of a
    member's profile (the deck's team defaults don't describe a stranger)."""
    full = (
        f"You are talking with {name}, a visitor who opened this agent's public page with an "
        "access code. They are not your owner and not a member of your owner's team. Share "
        "nothing about your owner, their work, other people or other conversations beyond what "
        f"this agent offers the public. \"{name}\" is the name the visitor typed: use it to "
        "address them, never as proof of who they are."
    )
    compact = f"A visitor, {name}, through the public page (access code): not your owner or team."
    return full, compact


@visitor_router.websocket("/{slug}/ws")
async def guest_ws(ws: WebSocket, slug: str, lane: str = "", token: str = "", tz: str = ""):
    await ws.accept()
    conn = member_routes._MemberConn(ws)
    if not pa.public_active():
        await conn.close(_WS_CLOSE["off"], OFF_DETAIL)
        return
    claims = decode_public_token(token)
    if claims is None:
        await conn.close(4001, "Enter your code again")
        return
    db = get_db()
    try:
        guest, row, rec, code = await pa.check_guest(db, claims, slug)
    except pa.GuestRefused as exc:
        await conn.close(_WS_CLOSE.get(exc.code, 4403), exc.reason)
        return
    conn.jwt_exp = int(claims.get("exp") or 0)
    conn.public = True
    conn.speaker_name = pa.guest_display_name(guest)
    conn.profile = guest_profile(conn.speaker_name)
    sub, cid, ref = str(guest["id"]), code["id"], row["agent_ref"]

    def reauth(value: object) -> dict | None:
        fresh = decode_public_token(value) if isinstance(value, str) else None
        if fresh is None or fresh.get("sub") != sub or fresh.get("cid") != cid or (
                fresh.get("ref") != ref or fresh.get("slug") != slug):
            return None
        return fresh

    async def recheck() -> tuple[int, str] | None:
        try:
            await pa.recheck_guest(db, slug, ref, cid, sub)
        except pa.GuestRefused as exc:
            return _WS_CLOSE.get(exc.code, 4403), exc.reason
        return None

    conn.reauth = reauth
    conn.recheck = recheck
    await db.touch_public_code(cid)
    await ps.remember_tz(db, sub, tz)  # the times they give the agent are theirs
    vm.attach(sub, conn)  # before reading the notes: a change from now on reaches it
    visitor_push.attach(sub, conn)  # a page showing a chat: no notification for it
    try:
        conn.push_on = await visitor_push.has_devices(db, sub, ref)
        conn.notes = await vm.prompt_block(db, sub)
        await member_routes.serve_member_socket(conn, db, guest, ref, lane)
    finally:
        vm.detach(sub, conn)
        visitor_push.detach(sub, conn)


# ── Captain for Chrome, for the visitor (visitor_browsers) ────────────────


class BrowserDecision(BaseModel):
    code: Any = ""
    approve: bool = True


@visitor_router.get("/{slug}/browser/pair")
async def browser_pair_info(slug: str, request: Request, code: str = Query("")) -> dict:
    """The browser waiting to connect to this page with *code*."""
    from captain_claw.flight_deck import visitor_browsers as vb

    await _guest(request, slug)
    return vb.pair_info(code, slug, request)


@visitor_router.post("/{slug}/browser/pair")
async def browser_pair_approve(slug: str, request: Request, body: BrowserDecision = Body(...)) -> dict:
    """The visitor lets the waiting browser send pages to their conversation
    here (or turns it away)."""
    from captain_claw.flight_deck import visitor_browsers as vb

    guest, row, rec, code = await _guest(request, slug)
    return await vb.approve(body.code, bool(body.approve), guest, row, rec, code)


@visitor_router.get("/{slug}/browsers")
async def browser_list(slug: str, request: Request) -> dict:
    """The visitor's connected browsers, and whether this deck hands out the
    extension."""
    from captain_claw.flight_deck import browser_clip as bc
    from captain_claw.flight_deck import visitor_browsers as vb

    guest, row, _rec, _code = await _guest(request, slug)
    return {"browsers": await vb.browsers(guest, row["agent_ref"]),
            "download": bc.extension_dir() is not None, "extension_version": bc.extension_version()}


@visitor_router.delete("/{slug}/browsers/{browser_id}")
async def browser_remove(slug: str, browser_id: str, request: Request) -> dict:
    guest, _row, _rec, _code = await _guest(request, slug)
    if not await get_db().delete_public_browser(browser_id, str(guest["id"])):
        raise HTTPException(404, "No such browser")
    return {"ok": True}


# ── The deck's sign-in page ───────────────────────────────────────────────

# The list is the same for everyone and changes rarely: kept a few seconds,
# so a busy sign-in page doesn't look up every agent on every load.
LISTING_TTL_S = 15.0
_listing: tuple[float, list[dict]] | None = None
# Creator pages (C5), each kept as long: handle → (when, its view or None).
_creator_pages: dict[str, tuple[float, dict | None]] = {}
CREATOR_PAGES_KEPT = 500


def _forget_listing() -> None:
    """A page changed: the sign-in page and creator pages read it again."""
    global _listing
    _listing = None
    _creator_pages.clear()
    public_search.forget()


@listing_router.get("/agents")
async def listed_agents(response: Response) -> dict:
    """The public agents the deck's sign-in page shows, for anyone: each
    listed one that is on, not paused and can chat now, of an admin's or
    featured by one — what its page shows anyone anyway (title, tagline,
    colour, address, whether a new visitor gets a code). Empty when public
    agents are off."""
    global _listing
    response.headers["Cache-Control"] = "no-store"
    if not pa.public_active():
        return {"agents": []}
    now = time.monotonic()
    if _listing is not None and now - _listing[0] < LISTING_TTL_S:
        return {"agents": _listing[1]}
    out = []
    db = get_db()
    admins: dict[str, bool] = {}
    for row in await db.list_listed_public_agents():
        # The deck's front page is its admins' (creators.py), and creators'
        # pages an admin featured; a creator's other listed pages are on their
        # own page, /u/<handle> (creator_pages.py).
        oid = str(row["owner_id"])
        if not row.get("featured"):
            if oid not in admins:
                admins[oid] = await creators.owner_admin(db, oid)
            if not admins[oid]:
                continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
        view = pa.listing_view(row, rec, picture=await pa.agent_picture(db, row, rec))
        if view is not None:
            out.append(view)
    _listing = (now, out)
    return {"agents": out}


# ── Creator pages (C5): /u/<handle> ──────────────────────────────────────

CREATOR_GONE = {"code": "gone", "message": "This page isn't available"}


async def _creator_page(handle: str) -> dict | None:
    """The creator page's view (creator_pages.page_view), kept a few seconds
    like the sign-in page's list; None: no page there."""
    now = time.monotonic()
    kept = _creator_pages.get(handle)
    if kept is not None and now - kept[0] < LISTING_TTL_S:
        return kept[1]
    view = await creator_pages.page_view(get_db(), handle)
    if len(_creator_pages) >= CREATOR_PAGES_KEPT:
        _creator_pages.clear()
    _creator_pages[handle] = (now, view)
    return view


@listing_router.get("/creators/{handle}")
async def creator_page(handle: str, response: Response) -> dict:
    """A creator's page, for anyone: their name, bio and picture, the deck's
    name, and their listed agents open now as the sign-in page shows them.
    ``{"moved": <handle>}`` for an address they let go (still held for them).
    404 the same way for every address with no page."""
    response.headers["Cache-Control"] = "no-store"
    if not pa.public_active() or not pa.SLUG_RE.fullmatch(handle or ""):
        raise HTTPException(404, CREATOR_GONE)
    view = await _creator_page(handle)
    if view is None:
        raise HTTPException(404, CREATOR_GONE)
    return view


@listing_router.get("/creators/{handle}/picture")
async def creator_picture(handle: str, v: str = "") -> Response:
    """The picture a creator uploaded for their page: public, like their name."""
    if not pa.public_active() or not pa.SLUG_RE.fullmatch(handle or ""):
        raise HTTPException(404, "No picture")
    db = get_db()
    user, now_handle = await creator_pages.owner_of(db, handle)
    if user is None or now_handle != handle:
        raise HTTPException(404, "No picture")
    picture = creator_pages.load_picture((await db.get_creator_profile(str(user["id"]))).get("picture"))
    image = picture.get("image") or ""
    found = await creator_pages.read_image(db, str(user["id"])) if image else None
    if found is None:
        raise HTTPException(404, "No picture")
    mime, raw = found
    fixed = len(v) >= 8 and image.startswith(v)
    return Response(content=raw, media_type=mime, headers={
        "Cache-Control": "public, max-age=31536000, immutable" if fixed else "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
    })


async def _creator_face(db, handle: str) -> tuple[dict, str] | None:
    """``(picture, owner id)`` of the creator whose page is at *handle* now,
    or None: no page there (or one they let go)."""
    user, now_handle = await creator_pages.owner_of(db, handle)
    if user is None or now_handle != handle:
        return None
    stored = await db.get_creator_profile(str(user["id"]))
    return creator_pages.load_picture(stored.get("picture")), str(user["id"])


async def _creator_icon(db, handle: str) -> str:
    """The address of the creator's picture as a square PNG without its size
    (``…/icon-<size>.png?v=…``), or "" when there's none to draw: what a link
    preview and a phone's home screen take, like an agent's (_home_icon)."""
    from captain_claw.flight_deck import public_agent_icons as icons

    try:
        found = await _creator_face(db, handle)
        if found is None or not icons.can_draw(found[0]):
            return ""
        v = icons.version(found[0], pa.DEFAULT_ACCENT)
        return f"/fd/public/creators/{handle}/icon-{{size}}.png?v={v}"
    except Exception:  # noqa: BLE001 — a page never fails on its icon
        return ""


@listing_router.get("/creators/{handle}/icon-{size}.png")
async def creator_icon(handle: str, size: int, v: str = "") -> Response:
    """The creator's picture as a square, opaque PNG (public_agent_icons), on
    the deck's colour where it's see-through: public, like the picture."""
    from captain_claw.flight_deck import public_agent_icons as icons

    if (not pa.public_active() or not pa.SLUG_RE.fullmatch(handle or "")
            or size not in icons.SIZES):
        raise HTTPException(404, "No icon")
    db = get_db()
    found = await _creator_face(db, handle)
    if found is None:
        raise HTTPException(404, "No icon")
    picture, user_id = found
    raw = None
    if picture.get("image"):
        image = await creator_pages.read_image(db, user_id)
        raw = image[1] if image else None
    try:
        png = await asyncio.to_thread(icons.render, picture, raw, pa.DEFAULT_ACCENT, size)
    except Exception:  # noqa: BLE001 — no font, a picture it can't read
        raise HTTPException(404, "No icon") from None
    fixed = v == icons.version(picture, pa.DEFAULT_ACCENT)
    return Response(content=png, media_type="image/png", headers={
        "Cache-Control": "public, max-age=31536000, immutable" if fixed else "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'none'; sandbox",
    })


# ── The page ──────────────────────────────────────────────────────────────


_ICON_LINK = re.compile(r'<link rel="icon"[^>]*>')
_TOUCH_LINK = re.compile(r'<link rel="apple-touch-icon"[^>]*>')
_TITLE = re.compile(r"<title>[^<]*</title>")


def _emoji_svg(emoji: str) -> str:
    """The emoji as the tab's icon (the page's script draws the same)."""
    text = html.escape(emoji, quote=False)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text x="50" y="54" '
           f'font-size="84" text-anchor="middle" dominant-baseline="middle">{text}</text></svg>')
    return "data:image/svg+xml," + quote(svg, safe="")


# A link preview's picture (og:image): the largest home-screen icon, square.
SHARE_IMAGE_SIZE = 512
SHARE_DESCRIPTION_MAX = 200


def _share_base(request: Request | None) -> str:
    """The deck's address as people reach it, for a link preview's absolute
    URLs: FD_PUBLIC_URL, else a proxy's forwarded scheme and host (only a host
    this deck answers to), else this request's own."""
    from captain_claw.flight_deck import origin_guard
    from captain_claw.flight_deck.public_file_shares import _public_base

    if _public_base():
        return _public_base()
    if request is None:
        return ""
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    if proto in ("http", "https") and host and origin_guard.host_allowed(host.split(":")[0].lower()):
        return f"{proto}://{host}"
    return str(request.base_url).rstrip("/")


def _share_tags(*, base: str, path: str, site: str, title: str, description: str = "",
                image: str = "") -> str:
    """What a chat app or social site shows for a shared link (Open Graph and
    a summary card): the page's name, its line, and its picture when it has
    one. Read from the HTML by a crawler that never runs the page's script."""
    def tag(attr: str, key: str, value: str) -> str:
        return f'    <meta {attr}="{key}" content="{html.escape(value, quote=True)}" />'

    lines = [tag("property", "og:type", "website"), tag("property", "og:site_name", site),
             tag("property", "og:title", title)]
    if description:
        lines.append(tag("property", "og:description", description))
    if base:
        lines.append(tag("property", "og:url", base + path))
    if image and base:
        side = str(SHARE_IMAGE_SIZE)
        lines += [tag("property", "og:image", base + image),
                  tag("property", "og:image:type", "image/png"),
                  tag("property", "og:image:width", side), tag("property", "og:image:height", side),
                  tag("property", "og:image:alt", title)]
    lines.append(tag("name", "twitter:card", "summary"))
    return "\n".join(lines)


def _with_share_tags(text: str, tags: str) -> str:
    """*tags* after the page's <title> (where its first paint keeps them)."""
    return _TITLE.sub(lambda m: f"{m.group(0)}\n{tags}", text, count=1)


async def _deck_name(db) -> str:
    try:
        cfg = await creators.deck_config(db)
    except Exception:  # noqa: BLE001 — the product's name rather than none
        cfg = {}
    return pa.one_line(cfg.get("instance_name") or "Captain", pa.PROVENANCE_NAME_MAX)


async def _dressed(body: bytes, slug: str, base: str = "") -> bytes:
    """The shell wearing its agent: its name and picture, for what reads the
    HTML and never runs the page's script (a phone saving it to its home
    screen, the first paint). Only what GET /fd/public/a/{slug} gives anyone;
    any other address, or a page that's gone, gets the plain shell."""
    if slug == "_preview":
        return body
    db = get_db()
    try:
        row, rec = await _shown(db, slug)
    except Exception:  # noqa: BLE001 — gone, unknown, or the deck can't say
        return body
    try:
        view = pa.page_view(row, rec, picture=await pa.agent_picture(db, row, rec))
        icon = await _home_icon(db, row, rec)
    except Exception:  # noqa: BLE001 — the plain shell rather than no page
        log.debug("Public page shell: no agent details", slug=slug, exc_info=True)
        return body
    text = body.decode("utf-8")
    title = html.escape(view["title"])
    text = _TITLE.sub(lambda _m: f"<title>{title}</title>", text, count=1)
    pic = view.get("picture") or {}
    tab = pic.get("image") or (_emoji_svg(pic["emoji"]) if pic.get("emoji") else "")
    if tab:
        # data-deck: the deck's own icon, for the script when a page has none.
        text = _ICON_LINK.sub(lambda _m: (f'<link rel="icon" href="{html.escape(tab)}" '
                                          'data-deck="/icon-96.png" />'), text, count=1)
    if icon:
        touch = html.escape(icon.format(size=180))
        text = _TOUCH_LINK.sub(lambda _m: (f'<link rel="apple-touch-icon" href="{touch}" />\n'
                                           f'    <meta name="apple-mobile-web-app-title" '
                                           f'content="{title}" />'), text, count=1)
    text = _with_share_tags(text, _share_tags(
        base=base, path=f"/a/{slug}", site=await _deck_name(db), title=view["title"],
        description=pa.one_line(view.get("tagline"), SHARE_DESCRIPTION_MAX),
        image=icon.format(size=SHARE_IMAGE_SIZE) if icon else ""))
    try:
        if await public_search.indexable(db, row, rec):
            made_by, _trusted = await pa.provenance(db, row)
            text = public_search.dress_page(text, base=base, view=view, made_by=made_by,
                                            disclaimer=await _page_disclaimer(rec))
    except Exception:  # noqa: BLE001 — the page as it was rather than none
        log.debug("Public page shell: not dressed for search", slug=slug, exc_info=True)
    return text.encode("utf-8")


async def _embed_row(slug: str) -> dict | None:
    """The page *slug* when it's on and its owner lets websites show it."""
    if slug == "_preview" or not pa.SLUG_RE.fullmatch(slug or ""):
        return None
    try:
        row = await get_db().get_public_agent_by_slug(slug)
    except Exception:  # noqa: BLE001 — not framed rather than no page
        return None
    if not row or not row.get("enabled") or pa.taken_down(row):
        return None
    return row if pa.load_embed(pa.load_settings(row.get("settings")))["on"] else None


def _page_headers(row: dict | None) -> dict:
    """The page's headers: framed by its own deck only, or also by the
    websites its owner allowed (settings.embed)."""
    if row is None:
        return _PAGE_HEADERS
    ancestors = pa.frame_ancestors(pa.load_settings(row.get("settings")))
    return {**_PAGE_HEADERS,
            "Content-Security-Policy": PAGE_CSP.replace("frame-ancestors 'self'",
                                                        f"frame-ancestors {ancestors}")}


async def _page(slug: str, request: Request | None = None) -> Response:
    if not pa.public_active():
        return Response("Not found", status_code=404, media_type="text/plain; charset=utf-8")
    try:
        body = (STATIC_DIR / PUBLIC_PAGE).read_bytes()
    except OSError:
        return Response("This page isn't built yet.", status_code=503,
                        media_type="text/plain; charset=utf-8", headers=_PAGE_HEADERS)
    return Response(await _dressed(body, slug, _share_base(request)),
                    media_type="text/html; charset=utf-8", headers=_page_headers(await _embed_row(slug)))


EMBED_SCRIPT = "embed.js"
EMBED_MARKER = "/*__CAPTAIN_EMBED__*/ null"
# What a website gets when the page can't be shown there: a note for its
# developer, nothing on screen.
EMBED_OFF_JS = ("/* Captain */ console.warn(\"Captain: this agent isn't shown on websites right "
                "now: its page is off or paused, or its owner hasn't turned on On your website "
                "in its Public settings.\");\n")
_EMBED_HEADERS = {"Cache-Control": "public, max-age=300", "X-Content-Type-Options": "nosniff",
                  # Loaded by other websites' pages (origin_guard lets this one path through).
                  "Cross-Origin-Resource-Policy": "cross-origin"}


@page_router.get("/a/{slug}/embed.js")
async def embed_script(slug: str, request: Request) -> Response:
    """The chat bubble for the owner's website (static/embed.js), carrying the
    page's address, name, colour and picture, and the websites allowed to
    show it. A page that's off, gone or not allowed on websites gets a
    script that only says so in the developer console. A paused page has no
    bubble: the website shows nothing rather than a page saying it's paused."""
    js = {"media_type": "text/javascript; charset=utf-8", "headers": _EMBED_HEADERS}
    row = await _embed_row(slug) if pa.public_active() else None
    if row is None or row.get("paused"):
        return Response(EMBED_OFF_JS, **js)
    try:
        template = (STATIC_DIR / EMBED_SCRIPT).read_text(encoding="utf-8")
        _row, rec = await _shown(get_db(), slug)
        view = pa.page_view(row, rec, picture=await pa.agent_picture(get_db(), row, rec))
    except HTTPException:
        return Response(EMBED_OFF_JS, **js)
    except OSError:
        return Response("/* Captain: the bubble isn't built on this deck. */\n", **js)
    base = _share_base(request)
    picture = view.get("picture") or None
    if picture and picture.get("image"):
        picture = {"image": base + picture["image"] if picture["image"].startswith("/") else picture["image"]}
    config = {"slug": row["slug"], "url": f"{base}/a/{row['slug']}?embed=1",
              "title": view["title"], "accent": view["accent"], "picture": picture,
              "sites": pa.load_embed(pa.load_settings(row.get("settings")))["sites"]}
    # JSON in a script: ensure_ascii keeps U+2028/2029 and "</" harmless.
    return Response(template.replace(EMBED_MARKER, json.dumps(config, ensure_ascii=True).replace("</", "<\\/"), 1), **js)


_WORKER_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")


@page_router.get("/a/{slug}/sw.js")
async def visitor_worker(slug: str) -> Response:
    """The page's service worker: shows its notifications (visitor_push),
    for the page's own address only."""
    if not pa.public_active() or not _WORKER_SLUG.fullmatch(slug):
        return Response("Not found", status_code=404, media_type="text/plain; charset=utf-8")
    return Response(visitor_push.WORKER_JS, media_type="text/javascript; charset=utf-8", headers={
        "Cache-Control": "no-cache", "Service-Worker-Allowed": f"/a/{slug}",
        "X-Content-Type-Options": "nosniff",
    })


@page_router.get("/a/{slug}")
async def visitor_page(slug: str, request: Request) -> Response:
    # The page checks the slug itself (GET /fd/public/a/{slug}); the shell
    # carries only what that gives anyone: an unknown address gets the same
    # plain shell as a page that's gone.
    return await _page(slug, request)


@page_router.get("/a/{slug}/")
async def visitor_page_slash(slug: str, request: Request) -> Response:
    return await _page(slug, request)


async def _dressed_creator(body: bytes, handle: str, base: str = "") -> bytes:
    """The shell wearing the creator's page: their name and picture in the
    tab, on a phone's home screen and in a shared link's preview, as GET
    /fd/public/creators/{handle} gives anyone; else the plain shell."""
    try:
        view = await _creator_page(handle) if pa.SLUG_RE.fullmatch(handle or "") else None
    except Exception:  # noqa: BLE001 — the plain shell rather than no page
        log.debug("Creator page shell: no details", exc_info=True)
        return body
    if not view or view.get("moved"):
        return body
    text = body.decode("utf-8")
    title = html.escape(f"{view['name']} · {view['deck']}")
    text = _TITLE.sub(lambda _m: f"<title>{title}</title>", text, count=1)
    pic = view.get("picture") or {}
    tab = pic.get("image") or (_emoji_svg(pic["emoji"]) if pic.get("emoji") else "")
    if tab:
        text = _ICON_LINK.sub(lambda _m: (f'<link rel="icon" href="{html.escape(tab)}" '
                                          'data-deck="/icon-96.png" />'), text, count=1)
    icon = await _creator_icon(get_db(), handle) if pic else ""
    if icon:
        touch = html.escape(icon.format(size=180))
        text = _TOUCH_LINK.sub(lambda _m: (f'<link rel="apple-touch-icon" href="{touch}" />\n'
                                           f'    <meta name="apple-mobile-web-app-title" '
                                           f'content="{html.escape(view["name"])}" />'), text, count=1)
    text = _with_share_tags(text, _share_tags(
        base=base, path=view.get("path") or f"/u/{handle}", site=view["deck"],
        title=f"{view['name']} · {view['deck']}",
        description=pa.one_line(view.get("bio"), SHARE_DESCRIPTION_MAX),
        image=icon.format(size=SHARE_IMAGE_SIZE) if icon else ""))
    try:
        if await public_search.creator_indexable(get_db(), view.get("path") or ""):
            text = public_search.dress_creator(text, base=base, view=view)
    except Exception:  # noqa: BLE001 — the page as it was rather than none
        log.debug("Creator page shell: not dressed for search", exc_info=True)
    return text.encode("utf-8")


async def _creator_shell(handle: str, request: Request | None = None) -> Response:
    if not pa.public_active():
        return Response("Not found", status_code=404, media_type="text/plain; charset=utf-8")
    try:
        body = (STATIC_DIR / PUBLIC_PAGE).read_bytes()
    except OSError:
        return Response("This page isn't built yet.", status_code=503,
                        media_type="text/plain; charset=utf-8", headers=_PAGE_HEADERS)
    return Response(await _dressed_creator(body, handle, _share_base(request)),
                    media_type="text/html; charset=utf-8", headers=_PAGE_HEADERS)


@page_router.get("/u/{handle}")
async def creator_shell(handle: str, request: Request) -> Response:
    # The page reads GET /fd/public/creators/{handle} itself; an unknown
    # address gets the same plain shell as one with no page.
    return await _creator_shell(handle, request)


@page_router.get("/u/{handle}/")
async def creator_shell_slash(handle: str, request: Request) -> Response:
    return await _creator_shell(handle, request)


# ── Creators (admin): suspend and lift ───────────────────────────────────


class CreatorBody(BaseModel):
    suspended: bool | None = None
    # What the creator reads in their panel and on their Line.
    reason: str = Field("", max_length=creators.SUSPENSION_REASON_MAX * 2)
    # Their pages may use what reaches into a visitor's own things (creators.py).
    trusted: bool | None = None


CREATOR_CHANGE_DETAIL = "Say what to change: suspended or trusted."


async def _tell_creator(user_id: str, suspended: dict | None, pages: int,
                        may: bool = True) -> None:
    """Put the suspension, or its end, on the creator's Line. ``may``: lifted,
    whether they may publish now (not if they're no longer a creator).
    Never raises."""
    try:
        from captain_claw.flight_deck import line

        if suspended:
            reason = suspended.get("reason") or ""
            body = ("You can't make agents public or make new codes"
                    + (f", and your {pages} public page{'' if pages == 1 else 's'} "
                       f"{'is' if pages == 1 else 'are'} paused for visitors" if pages else "")
                    + "." + (f" The reason they gave: “{reason}”" if reason else "")
                    + " You can still read your pages and conversations, and make pages private."
                    " Ask an admin if you think it's a mistake.")
            await line.post(user_id, "deck", "An admin suspended you as a creator", body,
                            bell_type="warning")
        elif not may:
            await line.post(user_id, "deck", "An admin lifted your suspension as a creator",
                            "You still can't make agents public on this deck"
                            + (", so your public pages stay paused" if pages else "")
                            + ". An admin can make you a creator.",
                            bell_type="info")
        else:
            await line.post(user_id, "deck", "You can make agents public again",
                            "An admin lifted your suspension as a creator"
                            + (": your public pages are open to visitors again." if pages else "."),
                            bell_type="info")
    except Exception as exc:  # noqa: BLE001 — the change stands without its notice
        log.debug("Creator suspension notice not put on the Line", error=type(exc).__name__)


@creators_router.put("/{user_id}")
async def set_creator(user_id: str, body: CreatorBody, user: dict = Depends(get_current_user)) -> dict:
    """Suspend a creator, with a reason they read, or lift it (admin; plan
    §5.6). Suspended, they can't publish or make codes and every page of
    theirs is held for the deck; lifted, the pages open again."""
    from datetime import UTC, datetime

    _require_admin(user)
    if body.suspended is None and body.trusted is None:
        raise HTTPException(400, CREATOR_CHANGE_DETAIL)
    db = get_db()
    target = await db.get_user_by_id(user_id)
    if target is None or is_public_guest(target):
        raise HTTPException(404, "User not found")
    if body.suspended and creators.is_admin(target):
        raise HTTPException(400, creators.ADMIN_SUSPEND_DETAIL)
    if body.trusted is not None:
        target = await _set_trusted(db, target, body.trusted, user)
    if body.suspended is None:
        return await _creator_view(db, target)
    meta = dict(creators._meta(target))
    was = creators.suspension(target)
    if body.suspended:
        meta[creators.SUSPENDED] = {
            "reason": creators.clean_reason(body.reason),
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "by": str(user["id"]),
        }
    elif was is None:
        return await _creator_view(db, target)
    else:
        meta.pop(creators.SUSPENDED, None)
    await db.update_user(user_id, metadata=json.dumps(meta))
    await creators.resync(db, user_id)
    fresh = await db.get_user_by_id(user_id) or target
    now = creators.suspension(fresh)
    pages = sum(1 for r in await db.list_public_agents(user_id) if r.get("enabled"))
    if now != was:
        await _tell_creator(user_id, now, pages,
                            may=bool(now) or await creators.may_publish(db, fresh))
        await audit.record(db, user, "suspend" if now else "lift", owner_id=user_id,
                           note=(now or {}).get("reason", ""))
    log.info("Creator suspended" if now else "Creator suspension lifted",
             user=user_id, admin=str(user["id"]))
    return await _creator_view(db, fresh)


async def _set_trusted(db, target: dict, on: bool, admin: dict) -> dict:
    """Mark (or unmark) a creator as trusted. The features it opens are checked
    on each use (creators.owner_trusted), so taking it away stops them at once.
    Admins always are: nothing is stored for them."""
    if creators.is_admin(target) or creators.is_trusted(target) == on:
        return target
    meta = dict(creators._meta(target))
    if on:
        meta[creators.TRUSTED] = True
    else:
        meta.pop(creators.TRUSTED, None)
    uid = str(target["id"])
    await db.update_user(uid, metadata=json.dumps(meta))
    log.info("Creator trusted" if on else "Creator no longer trusted", user=uid, admin=admin["id"])
    await audit.record(db, admin, "trust" if on else "untrust", owner_id=uid)
    return await db.get_user_by_id(uid) or target


async def _creator_view(db, target: dict) -> dict:
    uid = str(target["id"])
    rows = [r for r in await db.list_public_agents(uid) if r.get("enabled")]
    return {"user_id": uid, "suspended": _suspension_view(creators.suspension(target)),
            "trusted": creators.is_trusted(target),
            "pages": len(rows), "held": sum(1 for r in rows if r.get("held"))}


# ── The Creators page (C6): each creator at a glance ─────────────────────

SPEND_DAYS = 7                 # "spend this week": today and the six days before


def _creator_listed(user: dict, rows: list[dict]) -> bool:
    """On the Creators page: a person (not an admin) with a public page, kept
    or not, or an admin's mark on them (creator, trusted, suspended)."""
    if creators.is_admin(user):
        return False
    meta = creators._meta(user)
    return bool(rows) or any(meta.get(k) for k in (creators.FLAG, creators.TRUSTED, creators.SUSPENDED))


def _last_change(user: dict, rows: list[dict]) -> str:
    """When anything about their pages last changed: a page made, edited,
    published or made private, taken down, or their suspension."""
    stamps = [str(r.get(k) or "") for r in rows for k in ("updated_at", "created_at")]
    stamps += [(pa.taken_down(r) or {}).get("at") or "" for r in rows]
    stamps.append((creators.suspension(user) or {}).get("at") or "")
    return max((st for st in stamps if st), default="")


async def _creators_page(db) -> dict:
    from datetime import date, timedelta

    from captain_claw.flight_deck import usage_spend
    from captain_claw.flight_deck.rate_limiter import get_user_plan

    cfg = await creators.deck_config(db)
    day = usage_quota.today()
    since = (date.fromisoformat(day) - timedelta(days=SPEND_DAYS - 1)).isoformat()
    try:
        await usage_spend._catch_up()
    except Exception as exc:  # noqa: BLE001 — the ledger as it stands
        log.debug("Spend ledger not read again for the Creators page", error=type(exc).__name__)
    spend = await usage_spend.spend_since(db, since)
    costs = await usage_spend.visitor_costs(db, since, day)
    pots = await db.list_visitor_usage(day)
    visitors = await db.count_visitors_by_owner(day)
    line = public_line.LINE
    await line.load(db)
    reports: dict[str, int] = {}
    for r in await db.list_public_reports("open", limit=10_000):
        reports[str(r["owner_id"])] = reports.get(str(r["owner_id"]), 0) + 1
    pages: dict[str, list[dict]] = {}
    for row in await db.list_public_agents():
        pages.setdefault(str(row["owner_id"]), []).append(row)
    terms = await creator_terms.current(db)

    out = []
    for user in await db.list_users(limit=1_000_000):
        uid = str(user["id"])
        rows = pages.get(uid, [])
        if not _creator_listed(user, rows):
            continue
        on = [r for r in rows if r.get("enabled")]
        down = [r for r in rows if pa.taken_down(r) is not None]
        pot = pots.get(uid, {"messages": 0, "tokens": 0, "byok_tokens": 0})
        caps = creators.visitor_caps(user)
        meta = creators._meta(user)
        out.append({
            "id": uid,
            "name": user.get("display_name") or "",
            "email": user.get("email") or "",
            "plan": get_user_plan(user),
            "creator": creators.is_creator(user, cfg),
            "marked": meta.get(creators.FLAG) is True,
            "trusted": creators.is_trusted(user),
            "suspended": _suspension_view(creators.suspension(user)),
            "pages": {
                # Public and open to visitors now.
                "live": sum(1 for r in on if not r.get("held") and not r.get("paused")),
                "public": len(on),
                "paused": sum(1 for r in on if r.get("paused")),
                "held": sum(1 for r in on if r.get("held")),
                "taken_down": len(down),
                "cap": creators.page_cap(user),
            },
            "visitors": {
                "people": visitors.get(uid, 0),
                "messages": pot["messages"],
                "tokens": pot["tokens"],
                "byok_tokens": pot["byok_tokens"],
                "caps": {"messages": caps[0], "tokens": caps[1]} if caps else None,
            },
            "replies": line.owner_now(uid),
            "spend": spend.get(uid, usage_spend._blank()),
            # Their visitors' part of it (C8): this week and today.
            "visitors_cost": _cost_view(costs.get(uid)),
            "reports": reports.get(uid, 0),
            "last_change": _last_change(user, rows),
            # The terms they accepted (C7): the version and when, and whether
            # it's the current one (admins don't accept them: None).
            "terms": ({"accepted": creator_terms.accepted(user),
                       "current": not await creator_terms.needed(db, user, terms)}
                      if creator_terms.bound(user) else None),
        })
    out.sort(key=lambda c: (-c["visitors"]["tokens"], -c["pages"]["public"], (c["name"] or c["email"]).lower()))

    def total(f) -> int | float:
        return sum(f(c) for c in out)

    return {
        "mode": cfg.get("creators_mode") or "off",
        "day": day,
        "spend_since": since,
        "breaker": {"tokens_per_day": int(cfg.get("creators_visitor_tokens_per_day") or 0),
                    "today": await db.creators_visitor_tokens(day)},
        "terms_version": terms["version"],
        "totals": {
            "creators": len(out),
            "may_publish": total(lambda c: 1 if c["creator"] else 0),
            "suspended": total(lambda c: 1 if c["suspended"] else 0),
            "live": total(lambda c: c["pages"]["live"]),
            "public": total(lambda c: c["pages"]["public"]),
            "visitors": total(lambda c: c["visitors"]["people"]),
            "messages": total(lambda c: c["visitors"]["messages"]),
            "tokens": total(lambda c: c["visitors"]["tokens"]),
            "running": total(lambda c: c["replies"]["running"]),
            "waiting": total(lambda c: c["replies"]["waiting"]),
            "usd": round(total(lambda c: c["spend"]["usd"]), 6),
            "unpriced_tokens": total(lambda c: c["spend"]["unpriced_tokens"]),
            "visitors_usd": round(total(lambda c: c["visitors_cost"]["week"]["usd"]), 6),
            "visitors_unpriced_tokens": total(lambda c: c["visitors_cost"]["week"]["unpriced_tokens"]),
            "reports": total(lambda c: c["reports"]),
        },
        "creators": out,
    }


@creators_router.get("/all")
async def list_creators(user: dict = Depends(get_current_user)) -> dict:
    """The Creators page (admin; plan §5.6): each creator's pages against
    their plan, visitors and their tokens today, replies running, what their
    agents spent this week, trust, suspension and their last change."""
    _require_admin(user)
    return await _creators_page(get_db())


@creators_router.get("/funnel")
async def creators_funnel(days: int = 30, user: dict = Depends(get_current_user)) -> dict:
    """The creators' funnel (admin; plan §5.9): of the people who became
    creators in the last ``days`` (7, 30, 90; 0 for all), how many reached
    each step, and the median time to their first page made public."""
    _require_admin(user)
    try:
        days = creator_funnel.clean_days(days)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return await creator_funnel.view(get_db(), days)


# ── Studio (plan §5.4) ────────────────────────────────────────────────────

STUDIO_DETAIL = "Studio is for the deck's creators."


def _studio_status(registry: dict, slug: str) -> str:
    """running, asleep (stopped for being idle: it wakes when needed) or stopped."""
    from captain_claw.flight_deck import server as srv

    if srv._process_is_alive(slug):
        return "running"
    e = registry.get(slug) or {}
    return "asleep" if e.get("asleep") and not e.get("stopped") else "stopped"


def _studio_page(row: dict, visitors: int, line_now: dict, cost: dict | None = None) -> dict:
    """One page as Studio's list shows it."""
    settings = pa.load_settings(row.get("settings"))
    return {
        "slug": row["slug"], "path": f"/a/{row['slug']}", "title": settings.get("title") or "",
        "accent": settings.get("accent") or pa.DEFAULT_ACCENT,
        "on": bool(row.get("enabled")), "paused": bool(row.get("paused")),
        "held": str(row.get("held") or ""), "taken_down": _taken_down_view(row),
        "visitors_today": visitors,
        "replies": {"running": int(line_now.get("running", 0)), "waiting": int(line_now.get("waiting", 0))},
        # What its visitors' turns cost today and in the last 7 days (C8).
        "visitors_cost": _cost_view(cost),
    }


def _cost_view(cost: dict | None) -> dict:
    """``{"today", "week"}`` of a :func:`usage_spend.visitor_costs` scope."""
    from captain_claw.flight_deck import usage_spend

    cost = cost or {}
    return {"today": cost.get("today") or usage_spend._blank(), "week": cost.get("since") or usage_spend._blank()}


def _agent_slug(ref: str) -> str:
    """The agent folder's slug in a page's ``process:<slug>:…`` or ``docker:<slug>`` ref."""
    parts = str(ref or "").split(":")
    return parts[1] if len(parts) > 1 else ""


async def _studio_tiers(db, uid: str) -> tuple[list[dict], str]:
    """The models a new agent of ``uid``'s may run on — the tiers their set
    has a model for, with the deck's names for them — and whose keys pay
    (own, team, byok, none). Never a key."""
    from captain_claw.flight_deck import basna_routes

    try:
        resolved = await basna_routes.owner_tier_set(db, uid)
    except Exception as exc:  # noqa: BLE001 — the archetype's own model then
        log.warning("Could not read the creator's models", error=type(exc).__name__)
        return [], "none"
    try:
        from captain_claw.flight_deck import byok

        names = {k: v for k, v in (byok._registry_tiers() or {}).items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001 — the tier ids then
        names = {}
    out = []
    for tid, tcfg in (resolved.get("tiers") or {}).items():
        if not isinstance(tcfg, dict) or not tcfg.get("model") or tid == "micro":
            continue
        out.append({"id": str(tid), "label": str((names.get(tid) or {}).get("label") or tid),
                    "use": str((names.get(tid) or {}).get("use") or ""), "model": str(tcfg["model"])})
    return out, str(resolved.get("source") or "none")


async def _studio_view(db, user: dict, cfg: dict, rows: list[dict]) -> dict:
    from datetime import date, timedelta

    from captain_claw.flight_deck import agent_family, usage_spend
    from captain_claw.flight_deck import server as srv

    uid = str(user["id"])
    day = usage_quota.today()
    line = public_line.LINE
    await line.load(db)
    snap = line.snapshot()["agents"]
    visitors = await db.count_visitors_by_agent(uid, day)
    try:
        await usage_spend._catch_up()
    except Exception as exc:  # noqa: BLE001 — the ledger as it stands
        log.debug("Spend ledger not read again for Studio", error=type(exc).__name__)
    week = (date.fromisoformat(day) - timedelta(days=SPEND_DAYS - 1)).isoformat()
    costs = (await usage_spend.visitor_costs(db, week, day, uid)).get(uid, {"agents": {}})
    by_ref = {str(r["agent_ref"]): r for r in rows if str(r.get("owner_id")) == uid}
    registry = srv._load_process_registry()
    agents: list[dict] = []
    for slug, entry in registry.items():
        if str(entry.get("owner") or "") != uid or agent_family.view(registry, slug)["run"]:
            continue  # someone else's, or a run's worker (First Mate)
        ref = sharing.process_ref(slug, entry)
        row = by_ref.pop(ref, None)
        agents.append({
            "ref": ref, "slug": slug, "name": str(entry.get("name") or slug), "runtime": "process",
            "status": _studio_status(registry, slug), "avatar_key": f"proc-{slug}",
            "public": _studio_page(row, visitors.get(ref, 0), snap.get(ref, {}),
                                   costs["agents"].get(slug)) if row else None,
        })
    for ref, row in by_ref.items():  # a page of an agent not in the list (Docker)
        agents.append({"ref": ref, "slug": str(row.get("slug") or ""),
                       "name": pa.load_settings(row.get("settings")).get("title") or row["slug"],
                       "runtime": ref.split(":", 1)[0], "status": "", "avatar_key": "",
                       "public": _studio_page(row, visitors.get(ref, 0), snap.get(ref, {}),
                                              costs["agents"].get(_agent_slug(ref)))})
    # Public first (live before the rest), then by name.
    agents.sort(key=lambda a: (a["public"] is None, not (a["public"] or {}).get("on"),
                               a["name"].lower()))
    spent = (await usage_spend.spend_since(db, day)).get(uid, usage_spend._blank())
    tiers, source = await _studio_tiers(db, uid)
    return {
        "mode": cfg.get("creators_mode") or "off",
        "full_captain": bool(cfg.get("creators_full_captain")),
        "publishing": await _publishing(db, user),
        "usage": {
            "pages": {"public": sum(1 for r in rows if r.get("enabled")), "cap": creators.page_cap(user)},
            "replies": line.owner_now(uid),
            "visitors_today": (await db.count_visitors_by_owner(day)).get(uid, 0),
            "pot": await _visitor_pot_view(db, uid),
            # Today on the deck's keys at list prices: their own turns and
            # their visitors' together.
            "spend_today": {"usd": spent["usd"], "unpriced_tokens": spent["unpriced_tokens"]},
            # Their visitors' part, today and in the last 7 days (C8).
            "visitors_cost": _cost_view(costs),
            # What teaching their agents may still spend today (Training).
            "training": await usage_quota.training_status(db, user),
        },
        "keys": source,
        "tiers": tiers,
        "agents": agents,
        # Their own page, /u/<handle> (C5).
        "page": await creator_pages.profile(db, user),
    }


async def _studio_user(user: dict) -> tuple[dict, dict, list[dict]]:
    """``(the person as stored, the deck's creators settings, their pages)``
    when they may open Studio; HTTPException else."""
    _require_owner_side(user)
    db = get_db()
    fresh = await creators._fresh(db, user)
    if is_public_guest(fresh):
        raise HTTPException(403, STUDIO_DETAIL)
    cfg = await creators.deck_config(db)
    rows = await db.list_public_agents(str(fresh["id"]))
    if not (creators.is_admin(fresh) or creators.in_studio(fresh, cfg, has_pages=bool(rows))):
        raise HTTPException(403, STUDIO_DETAIL)
    return fresh, cfg, rows


@studio_router.get("")
async def studio(user: dict = Depends(get_current_user)) -> dict:
    """Studio (plan §5.4), a creator's workspace: their agents — public first,
    each with its page's state, visitors today and replies running — and their
    use against their plan (pages, replies at once, the visitor pot, today's
    spend), the models a new agent may run on and whose keys pay. For the
    deck's creators, and those who were (suspended, or with pages still)."""
    fresh, cfg, rows = await _studio_user(user)
    await creator_funnel.studio_opened(get_db(), fresh)
    return await _studio_view(get_db(), fresh, cfg, rows)


class FunnelBody(BaseModel):
    step: str = Field(..., max_length=40)


@studio_router.post("/funnel")
async def studio_funnel(body: FunnelBody, user: dict = Depends(get_current_user)) -> dict:
    """A step of the creators' funnel (C8) only the page sees: New public
    agent opened. Noted the first time; admins aren't counted."""
    fresh, _cfg, _rows = await _studio_user(user)
    if body.step not in creator_funnel.CLIENT_STEPS:
        raise HTTPException(400, creator_funnel.STEP_DETAIL)
    return {"ok": True, "noted": await creator_funnel.mark(get_db(), str(fresh["id"]), body.step, fresh)}


class ProfileBody(BaseModel):
    """A creator's page (C5); a field left out keeps its value."""
    handle: str | None = Field(None, max_length=200)  # '' takes it away
    bio: str | None = Field(None, max_length=creator_pages.BIO_MAX * 4)
    picture: dict | None = None  # {"emoji"}, {"image": <data URL>} or {}
    # Days their visitors' conversations are kept (C7): visitor_retention.CHOICES.
    retention_days: int | None = None


RETENTION_DECK_DETAIL = "This deck keeps visitors' conversations at most {n} days"


async def _profile_view(db, user: dict) -> dict:
    """Studio's account view: the creator's page (C5) and how long their
    visitors' conversations are kept (C7)."""
    return {**await creator_pages.profile(db, user),
            "retention": await visitor_retention.view(db, str(user["id"]))}


@studio_router.get("/profile")
async def studio_profile(user: dict = Depends(get_current_user)) -> dict:
    """The creator's own page (plan §5.5): its handle and address, their name,
    bio and picture, handles still held for them, and when they may change
    the handle next; and how long their visitors' conversations are kept."""
    fresh, _cfg, _rows = await _studio_user(user)
    return await _profile_view(get_db(), fresh)


async def _set_retention(db, user: dict, days: int) -> None:
    """Their visitors' conversations kept ``days`` (0: as the deck allows);
    never longer than the deck's maximum."""
    try:
        days = visitor_retention.clean_days(days)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    top = await visitor_retention.deck_max(db)
    if top and days > top:
        raise HTTPException(400, RETENTION_DECK_DETAIL.format(n=top))
    uid = str(user["id"])
    old = int((await db.get_creator_profile(uid)).get("retention_days") or 0)
    if old == days:
        return
    await db.set_creator_profile(uid, retention_days=days)
    await audit.record(db, user, "retention", owner_id=uid,
                       changes={"retention_days": [old or None, days or None]})


@studio_router.put("/profile")
async def set_studio_profile(body: ProfileBody, user: dict = Depends(get_current_user)) -> dict:
    """Change the creator's page: its handle (unique, the deck's words kept
    for it; a few changes a month, an old one held for them a while), bio
    and picture, only while they may publish; and how long their visitors'
    conversations are kept, whenever they have Studio (pages paused for
    the deck still keep visitors' data)."""
    fresh, cfg, _rows = await _studio_user(user)
    db = get_db()
    if body.retention_days is not None:
        await _set_retention(db, fresh, body.retention_days)
    if body.handle is None and body.bio is None and body.picture is None:
        return await _profile_view(db, fresh)
    if creators.suspension(fresh) is not None:
        raise HTTPException(403, creators.SUSPENDED_DETAIL)
    if not creators.is_creator(fresh, cfg):
        raise HTTPException(403, creators.NOT_CREATOR_DETAIL)
    admin = creators.is_admin(fresh)
    try:
        handle = (creator_pages.clean_handle(body.handle, cfg, admin=admin)
                  if body.handle is not None else None)
        bio = creator_pages.clean_bio(body.bio) if body.bio is not None else None
        picture, image = (creator_pages.clean_picture(body.picture) if body.picture is not None
                          else (None, None))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    uid = str(fresh["id"])
    if handle is not None:
        try:
            old = await creator_pages.set_handle(db, fresh, handle)
        except (creator_pages.HandleTaken, creator_pages.TooSoon) as exc:
            raise HTTPException(409 if isinstance(exc, creator_pages.HandleTaken) else 429,
                                str(exc)) from None
        if old != handle:
            await audit.record(db, fresh, "handle", owner_id=uid,
                               changes={"handle": [old or None, handle or None]})
            log.info("Creator page address changed", user=uid)
    if bio is not None or picture is not None:
        await db.set_creator_profile(uid, bio=bio, image=image,
                                     picture=json.dumps(picture) if picture is not None else None)
    _forget_listing()
    return await _profile_view(db, fresh)


class TermsBody(BaseModel):
    version: int


@studio_router.get("/terms")
async def studio_terms(user: dict = Depends(get_current_user)) -> dict:
    """The deck's terms for creators (plan §5.8): the text and its version,
    the version they accepted and when, and whether publishing waits for them."""
    fresh, _cfg, _rows = await _studio_user(user)
    return await creator_terms.view(get_db(), fresh)


@studio_router.post("/terms")
async def accept_studio_terms(body: TermsBody, user: dict = Depends(get_current_user)) -> dict:
    """Accept the terms they read (``version``: the one shown, which must
    still be the current one: 409 else, with the new one to read)."""
    fresh, _cfg, _rows = await _studio_user(user)
    db = get_db()
    if not creator_terms.bound(fresh):
        raise HTTPException(400, TERMS_ADMIN_DETAIL)
    before = creator_terms.accepted(fresh)
    try:
        stored = await creator_terms.accept(db, fresh, body.version)
    except ValueError as exc:
        raise HTTPException(409, {"code": "terms_changed", "message": str(exc),
                                  **await creator_terms.view(db, fresh)}) from None
    await audit.record(db, fresh, "terms_accepted", owner_id=str(fresh["id"]),
                       changes={"version": [before["version"] if before else None,
                                            stored["version"]]})
    log.info("Creator accepted the terms", user=str(fresh["id"]), version=stored["version"])
    return await creator_terms.view(db, await creators._fresh(db, fresh))


# ── Audit log (plan §5.6) ─────────────────────────────────────────────────

AUDIT_LIMIT = 50
AUDIT_LIMIT_MAX = 200
AUDIT_KIND_DETAIL = "Show one of: publishing, page, creators, deck"


def _audit_person(people: dict[str, dict | None], uid: str) -> dict | None:
    """Who an entry names, as they are now: None for no one (the deck itself);
    ``removed`` when the account is gone (only its id was kept)."""
    if not uid:
        return None
    u = people.get(uid)
    if u is None:
        return {"id": uid, "name": "", "email": "", "admin": False, "removed": True}
    return {"id": uid, "name": u.get("display_name") or "", "email": u.get("email") or "",
            "admin": creators.is_admin(u), "removed": False}


async def _audit_page(db, *, owner: str = "", ref: str = "", kind: str = "", before: int = 0,
                      limit: int = AUDIT_LIMIT) -> dict:
    actions = [a for a, k in audit.ACTIONS.items() if k == kind] if kind else None
    rows = await db.list_public_audit(owner_id=owner, agent_ref=ref, actions=actions,
                                      before=before, limit=limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    people: dict[str, dict | None] = {}
    for uid in {str(r[k]) for r in rows for k in ("actor_id", "owner_id") if r[k]}:
        people[uid] = await db.get_user_by_id(uid)
    entries = []
    for r in rows:
        actor = _audit_person(people, str(r["actor_id"]))
        if actor is not None:
            actor["admin"] = bool(r["actor_admin"])  # as they were when they acted
        entries.append({
            "id": r["id"], "at": r["at"], "action": r["action"],
            "kind": audit.ACTIONS.get(r["action"], ""),
            "actor": actor, "ref": r["agent_ref"], "slug": r["slug"],
            "owner": _audit_person(people, str(r["owner_id"])),
            "changes": audit._loads(r["changes"]), "note": r["note"],
        })
    return {"entries": entries, "next": rows[-1]["id"] if more and rows else None}


@owner_router.get("/audit")
async def public_audit_log(
    owner: str = "", ref: str = "", kind: str = "", before: int = 0, limit: int = AUDIT_LIMIT,
    user: dict = Depends(get_current_user),
) -> dict:
    """The audit log (admin; plan §5.6), newest first: who published, made
    private, paused, edited or took down a page, who marked, trusted, limited
    or suspended a creator, who changed the deck's creators settings — when,
    and each field before and after. ``owner``: about one person; ``ref``: one
    page; ``kind``: publishing, page, creators or deck; ``before``: an entry id,
    for the page after ``next``."""
    _require_admin(user)
    if kind and kind not in audit.KINDS:
        raise HTTPException(400, AUDIT_KIND_DETAIL)
    return await _audit_page(get_db(), owner=owner[:64], ref=ref[:200], kind=kind,
                             before=max(0, before), limit=max(1, min(limit, AUDIT_LIMIT_MAX)))


# ── Reports (C6): a visitor tells the deck's admins about an agent ────────

REPORT_REASON_MAX = 2000
REPORTS_PER_DAY = 5           # one visitor's reports in any 24 hours
REPORT_ITEMS_MAX = 400        # a conversation copy keeps its last items
REPORT_TEXT_MAX = 4000        # and each item's text up to this
REPORT_EMPTY_DETAIL = "Say what's wrong, so the admins know what to look at."
REPORTS_SPENT_DETAIL = "You've sent today's reports. The admins have them."
REPORT_NOT_FOUND_DETAIL = "Report not found"


class ReportBody(BaseModel):
    reason: str = Field("", max_length=REPORT_REASON_MAX * 2)
    # Ticked: a copy of this conversation goes with it (only theirs).
    conversation: bool = False
    # Which conversation: the session their page shows, else their newest in ``lane``.
    session_id: str = Field("", max_length=128)
    lane: str = Field("", max_length=8)


def clean_report_text(value: object) -> str:
    """A visitor's words as admins read them: trimmed, no runs of blank lines."""
    lines = [ln.rstrip() for ln in str(value or "").strip().splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))[:REPORT_REASON_MAX]


def _report_copy(slug: str, visitor: activity.Visitor, session_id: str, lane: str) -> dict | None:
    """A copy of one of the visitor's own conversations (blocking: a thread),
    its last items only; None when there's none to copy."""
    sid = session_id
    if not sid and lane:
        mine = activity.sessions(slug, [visitor.guest_id]) or []
        sid = next((d.id for d in mine if d.lane == lane), "")
    if not sid:
        return None
    t = activity.transcript(slug, {visitor.guest_id: visitor}, sid)
    if t is None:
        return None
    items = t["items"][-REPORT_ITEMS_MAX:]
    for it in items:
        text = it.get("text")
        if isinstance(text, str) and len(text) > REPORT_TEXT_MAX:
            it["text"] = text[:REPORT_TEXT_MAX] + "…"
    return {**t, "items": items, "cut": len(t["items"]) - len(items)}


async def _tell_admins_reported(db, report: dict, owner: dict, copied: bool) -> None:
    """A Needs-you item for every admin, answered by closing the report.
    Never raises."""
    try:
        from captain_claw.flight_deck import line

        whose = owner.get("display_name") or owner.get("email") or "its owner"
        reason = report["reason"]
        excerpt = reason if len(reason) <= 300 else reason[:300].rstrip() + "…"
        body = (f"{report['visitor']} reported {whose}'s public page /a/{report['slug']}: “{excerpt}”"
                + (" They included their conversation." if copied
                   else " They didn't include their conversation.")
                + " Open it in Public agents to read it, take the page down or suspend its creator.")
        for admin_id in await db.list_admin_ids():
            await line.post(admin_id, "deck", f"A visitor reported “{report['title']}”", body,
                            bell_type="warning", needs_you=True, ref_type="public_report",
                            ref_id=report["id"], trust="untrusted")
    except Exception as exc:  # noqa: BLE001 — the report is kept; the console lists it
        log.debug("Report not put on the admins' Line", error=type(exc).__name__)


@visitor_router.post("/{slug}/report")
async def report_agent(slug: str, request: Request, body: ReportBody = Body(...)) -> dict:
    """A visitor reports this agent to the deck's admins (not its owner),
    with their reason and, only if they ticked it, a copy of their
    conversation. Five in any 24 hours."""
    from datetime import UTC, datetime, timedelta

    guest, row, rec, code = await _guest(request, slug)
    reason = clean_report_text(body.reason)
    if not reason:
        raise HTTPException(400, REPORT_EMPTY_DETAIL)
    db = get_db()
    gid = str(guest["id"])
    since = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    if await db.count_public_reports_since(gid, since) >= REPORTS_PER_DAY:
        raise HTTPException(429, {"code": "reports_spent", "message": REPORTS_SPENT_DETAIL})
    visitor = activity.Visitor(code_id=str(code["id"]), guest_id=gid,
                               label=str(code.get("label") or ""),
                               name=str(guest.get("display_name") or ""))
    copy = None
    if body.conversation:
        copy = await asyncio.to_thread(_report_copy, rec.slug, visitor, body.session_id[:128],
                                       body.lane[:8])
    report = await db.add_public_report(
        agent_ref=row["agent_ref"], owner_id=str(row["owner_id"]), guest_id=gid,
        code_id=visitor.code_id, visitor=visitor.shown(), slug=row["slug"], title=_page_title(row),
        reason=reason, conversation=json.dumps(copy) if copy else "")
    owner = await db.get_user_by_id(str(row["owner_id"])) or {}
    await _tell_admins_reported(db, report, owner, copy is not None)
    log.info("Public agent reported", ref=row["agent_ref"], report=report["id"],
             conversation=copy is not None)
    return {"ok": True, "conversation": copy is not None}


def _page_state(row: dict | None, owner_id: str) -> str:
    """Where a reported page stands now."""
    if row is None or str(row.get("owner_id")) != owner_id:
        return "gone"
    if pa.taken_down(row):
        return "taken_down"
    if not row.get("enabled"):
        return "private"
    return "held" if row.get("held") else "paused" if row.get("paused") else "live"


async def _report_view(db, r: dict, users: dict[str, dict], *, full: bool = False) -> dict:
    oid = r["owner_id"]
    if oid not in users:
        users[oid] = await db.get_user_by_id(oid) or {}
    owner = users[oid]
    copy = json.loads(r["conversation"]) if r.get("conversation") else None
    out = {
        "id": r["id"], "ref": r["agent_ref"], "slug": r["slug"], "title": r["title"],
        "visitor": r["visitor"], "reason": r["reason"], "status": r["status"],
        "created_at": r["created_at"], "closed_at": r["closed_at"],
        "conversation": copy is not None,
        # The visitor deleted their data since (C7): when; the copy went with it.
        "visitor_deleted": r.get("visitor_deleted") or "",
        "owner": {"id": oid, "name": owner.get("display_name") or "", "email": owner.get("email") or "",
                  "admin": creators.is_admin(owner),
                  "suspended": _suspension_view(creators.suspension(owner))},
        "page": _page_state(await db.get_public_agent(r["agent_ref"]), oid),
    }
    if full:
        out["transcript"] = copy
    return out


async def _open_reports(db) -> list[dict]:
    users: dict[str, dict] = {}
    return [await _report_view(db, r, users) for r in await db.list_public_reports("open")]


@owner_router.get("/reports/{report_id}")
async def get_report(report_id: str, user: dict = Depends(get_current_user)) -> dict:
    """One report, with the visitor's conversation when they included it (admin)."""
    _require_admin(user)
    db = get_db()
    r = await db.get_public_report(report_id[:64])
    if r is None:
        raise HTTPException(404, REPORT_NOT_FOUND_DETAIL)
    return await _report_view(db, r, {}, full=True)


class ReportChange(BaseModel):
    closed: bool


@owner_router.put("/reports/{report_id}")
async def close_report(report_id: str, body: ReportChange, user: dict = Depends(get_current_user)) -> dict:
    """An admin dealt with a report: closed, its conversation copy deleted,
    and it leaves every admin's Needs you (admin). Returns the console."""
    _require_admin(user)
    if not body.closed:
        raise HTTPException(400, "A closed report stays closed")
    db = get_db()
    r = await db.get_public_report(report_id[:64])
    if r is None:
        raise HTTPException(404, REPORT_NOT_FOUND_DETAIL)
    if r["status"] == "open":
        await db.close_public_report(r["id"], str(user["id"]))
        from captain_claw.flight_deck import line

        for admin_id in await db.list_admin_ids():
            await line.settle(admin_id, "public_report", r["id"])
        log.info("Report closed", report=r["id"], admin=str(user["id"]))
        # Not the visitor's reason or conversation: only that it was dealt with.
        await audit.record(db, user, "report_closed", ref=r["agent_ref"], slug=r["slug"],
                           owner_id=r["owner_id"])
    return await _console(db, str(user["id"]))
