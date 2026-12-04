"""A serving deck's users, made by the external system through its agent link.

serving_deck.py has the shape. The system authenticates with the link's key
(``Authorization: Bearer cc_link_…``, as for /link/messages); the link names the
served agent and its manager (the link's owner). Each of the system's users
becomes a deck user of their own — no password, never signed in — with a home
and a process recorded with ``owner`` = that user:

  POST   /link/users            {"user": "<their id>", "name"?, "start"?}
                                → {"user", "created", "running"}  (made once; again is a no-op)
  GET    /link/users/<id>       → {"user", "created_at", "last_seen_at", "running", "template"}
  POST   /link/users/<id>/start → {"user", "running"}
  DELETE /link/users/<id>       → {"user", "deleted": true}: process, home and deck rows gone

Only on a serving deck (404 elsewhere). Messages to a user's process come on
the same link and name their user (agent_link.py: ``served_user`` finds them,
``start_process`` starts or wakes their process).
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import shutil
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel

from captain_claw.flight_deck import serving_deck

log = logging.getLogger(__name__)
router = APIRouter()

_locks: dict[str, asyncio.Lock] = {}


class UserBody(BaseModel):
    # As sent: pydantic would make true into 1 (serving_deck.clean_external_id checks).
    user: Any = ""
    name: str = ""
    start: bool = False


def _srv():
    from captain_claw.flight_deck import server

    return server


def _lock(key: str) -> asyncio.Lock:
    lock = _locks.get(key)
    if lock is None:
        lock = _locks[key] = asyncio.Lock()
    return lock


async def _serving_link(request: Request) -> tuple[dict, dict, str]:
    """(link, manager, agent) for the calling system, or the refusal."""
    if not serving_deck.active():
        raise HTTPException(404, serving_deck.NOT_SERVING)
    from captain_claw.flight_deck import agent_link_http

    link, manager = await agent_link_http._link_from(request)
    agent = str(link.get("agent_slug") or "")
    if not serving_deck.valid_agent(agent):
        raise HTTPException(409, "This link names no served agent")
    return link, manager, agent


def _external(value: Any) -> str:
    external = serving_deck.clean_external_id(value)
    if not external:
        raise HTTPException(400, "user: the system's user id, 1–200 characters")
    return external


async def _row(manager: dict, agent: str, external: str) -> dict:
    from captain_claw.flight_deck import auth as fd_auth

    row = await fd_auth.get_db().get_serving_user(str(manager["id"]), agent, external)
    if row is None:
        raise HTTPException(404, "No such user")
    return row


async def start_process(key: str) -> bool:
    """Start (or wake) a user's process; a no-op when it runs. Whether it is
    running. One start at a time per user, and never once they're deleted."""
    srv = _srv()
    slug = serving_deck.slug_for(key)
    async with _lock(key):
        if srv._process_is_alive(slug):
            return True
        if slug not in srv._load_process_registry():
            return False  # deleted meanwhile
        await srv._prime_deck_routes()  # for _withhold_deck_keys
        try:
            await asyncio.get_running_loop().run_in_executor(None, srv._do_start_process, slug)
        except HTTPException as exc:
            log.warning("A served user's process didn't start: %s", exc.detail)
            return False
        return srv._process_is_alive(slug)


async def ensure(manager_id: str, agent: str, external: str, name: str = "") -> tuple[str, bool]:
    """(their deck user id, whether they were made now) for the system's user
    *external* of *manager_id*'s *agent*: a deck user, a home and a stopped
    process, made once. HTTPException when the agent has no template here,
    or the setup failed (and was undone)."""
    from captain_claw.flight_deck import auth as fd_auth

    key = serving_deck.user_key(manager_id, agent, external)
    db = fd_auth.get_db()
    async with _lock(key):
        row = await db.get_serving_user(manager_id, agent, external)
        if row is not None:
            return str(row["user_id"]), False
        found = serving_deck.current_template(_srv().DATA_DIR, agent)
        if found is None:
            raise HTTPException(409, f'The agent "{agent}" has no template on this deck')
        version, _folder = found
        home = serving_deck.home_for(_srv().DATA_DIR, agent, key)
        user = await db.create_user(
            serving_deck.email_for(key),
            await fd_auth.hash_password_async(secrets.token_urlsafe(32)),  # never told to anyone
            display_name=serving_deck.clean_name(name),
            role="user",
            metadata=serving_deck.serving_metadata(agent, manager_id),
        )
        try:
            serving_deck.make_home(home)
            await db.add_serving_user(user["id"], manager_id, agent, external, str(home))
            await _srv().register_serving_process(
                key=key, agent=agent, version=version, user_id=user["id"],
                manager_id=manager_id, home=home)
        except Exception:
            log.exception("A served user couldn't be set up; undone")
            await asyncio.to_thread(_srv().remove_serving_process, serving_deck.slug_for(key))
            await db.delete_user(user["id"])
            shutil.rmtree(home, ignore_errors=True)
            raise HTTPException(500, "The user couldn't be set up") from None
        return str(user["id"]), True


async def served_user(link: dict, external: str, *, create: bool) -> tuple[dict, str] | None:
    """(the deck user, their key) a message on *link* names — the link's
    owner is the manager, its agent the served agent. Made on the spot when
    *create*; None when unknown (and not made), or not a serving deck."""
    from captain_claw.flight_deck import auth as fd_auth

    agent = str(link.get("agent_slug") or "")
    if not serving_deck.active() or not serving_deck.valid_agent(agent) or not external:
        return None
    manager_id = str(link["user_id"])
    db = fd_auth.get_db()
    row = await db.get_serving_user(manager_id, agent, external)
    if row is not None:
        user_id = str(row["user_id"])
    elif create:
        try:
            user_id, _made = await ensure(manager_id, agent, external)
        except HTTPException as exc:
            log.warning("A link's new user couldn't be made: %s", exc.detail)
            return None
    else:
        return None
    user = await db.get_user_by_id(user_id)
    if user is None or not serving_deck.is_serving_user(user):
        return None
    await db.touch_serving_user(user_id)
    return user, serving_deck.user_key(manager_id, agent, external)


@router.post("/link/users")
async def ensure_user(request: Request, body: UserBody = Body(default=UserBody())):
    _link, manager, agent = await _serving_link(request)
    external = _external(body.user)
    manager_id = str(manager["id"])
    key = serving_deck.user_key(manager_id, agent, external)
    from captain_claw.flight_deck import auth as fd_auth

    user_id, created = await ensure(manager_id, agent, external, body.name)
    await fd_auth.get_db().touch_serving_user(user_id)
    running = await start_process(key) if body.start else _srv()._process_is_alive(serving_deck.slug_for(key))
    return {"user": external, "created": created, "running": running}


@router.get("/link/users/{user}")
async def get_user(user: str, request: Request):
    _link, manager, agent = await _serving_link(request)
    external = _external(user)
    row = await _row(manager, agent, external)
    slug = serving_deck.slug_for(serving_deck.user_key(str(manager["id"]), agent, external))
    entry = _srv()._load_process_registry().get(slug) or {}
    return {"user": external, "created_at": row["created_at"], "last_seen_at": row["last_seen_at"],
            "running": _srv()._process_is_alive(slug), "template": entry.get("template", "")}


@router.post("/link/users/{user}/start")
async def start_user(user: str, request: Request):
    _link, manager, agent = await _serving_link(request)
    external = _external(user)
    row = await _row(manager, agent, external)
    from captain_claw.flight_deck import auth as fd_auth

    await fd_auth.get_db().touch_serving_user(str(row["user_id"]))
    key = serving_deck.user_key(str(manager["id"]), agent, external)
    return {"user": external, "running": await start_process(key)}


@router.delete("/link/users/{user}")
async def delete_user(user: str, request: Request):
    """The user's process, home and every deck row of theirs (their account
    tokens, settings, usage) — gone, not recoverable."""
    _link, manager, agent = await _serving_link(request)
    external = _external(user)
    row = await _row(manager, agent, external)
    key = serving_deck.user_key(str(manager["id"]), agent, external)
    from captain_claw.flight_deck import agent_link
    from captain_claw.flight_deck import auth as fd_auth

    async with _lock(key):
        await agent_link.forget_user(str(row["user_id"]))
        await asyncio.to_thread(_srv().remove_serving_process, serving_deck.slug_for(key))
        await asyncio.to_thread(serving_deck.remove_home, _srv().DATA_DIR, row["home"])
        await fd_auth.get_db().delete_user(str(row["user_id"]))
    return {"user": external, "deleted": True}
