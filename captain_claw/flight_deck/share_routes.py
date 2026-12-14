"""Cross-user resource sharing — grant/revoke access to your own resources.

Lets an owner give other Flight Deck users access to selected archetypes, Code
projects, Basnas, Councils and VFS folders. One generic table
(``resource_shares``) plus a per-type ownership check. Enforcement of *reading*
shared resources lives in each resource's own routes (they consult the share
table); this module manages the grants and the user roster for the picker.

``resource_type`` ∈ {archetype, code, basna, council, vfs} — plus ``agent``
(chat-only shared agents, see ``agent_sharing``) when ``FD_AGENT_SHARING`` is on.
``permission`` is 'view' (read-only) or 'edit' (collaborate); archetypes are
always use-only and agents always "can chat" ('view').
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from captain_claw.flight_deck import agent_share_all, agent_sharing, speaker_grants
from captain_claw.flight_deck.auth import get_current_user, get_db, is_public_guest
from captain_claw.flight_deck.db import AgentIsPublic
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/shares", tags=["shares"])

# ``kb``: a knowledge base (knowledge_bases) — view searches it and attaches it
# to one's own agents; edit adds documents to it too. ``kb_group``: a group of
# them (kb_groups), view only — attached to one's own agents, it passes on its
# owner's own bases in it, never one shared with them.
VALID_TYPES = {"archetype", "code", "basna", "council", "vfs", "external_tool", "kb", "kb_group"}
VALID_PERMS = {"view", "edit"}
# An agent is shared with deck users or public (public_agents), never both.
PUBLIC_AGENT_DETAIL = ("This agent is public. Turn its public page off before sharing it "
                       "with people on this deck.")
GUEST_DETAIL = "A public agent's codes are managed on its Public tab"


def _valid_types() -> set[str]:
    """The shareable types; ``agent`` only while agent sharing is active."""
    if agent_sharing.sharing_active():
        return VALID_TYPES | {agent_sharing.AGENT_RESOURCE}
    return VALID_TYPES


async def owns_resource(db, user_id: str, resource_type: str, resource_id: str) -> bool:
    """Does ``user_id`` own this resource? (per-type dispatch)."""
    if resource_type == agent_sharing.AGENT_RESOURCE:
        rec = await asyncio.to_thread(agent_sharing.resolve_agent_record, resource_id)
        return agent_sharing.check_shareable(rec, user_id) is None
    if resource_type == "archetype":
        return await db.get_user_archetype(user_id, resource_id) is not None
    if resource_type == "basna":
        return await db.get_basna_session(resource_id, user_id) is not None
    if resource_type == "council":
        return await db.get_council_session(resource_id, user_id) is not None
    if resource_type == "external_tool":
        # "<owner_id>/<slug>": a custom tool is its owner's when it's under their folder.
        from captain_claw.flight_deck import external_tools as xt

        owner, _, slug = str(resource_id or "").partition("/")
        try:
            return owner == user_id and xt.exists(owner, slug)
        except xt.ToolError:
            return False
    if resource_type == "kb":
        from captain_claw.flight_deck import agent_preset as ap
        from captain_claw.flight_deck import knowledge_bases as kbs

        row = await asyncio.to_thread(kbs.store().get, resource_id) if kbs._ID.fullmatch(str(resource_id or "")) else None
        return row is not None and bool(user_id) and row["owner"] == ap.owner_key(user_id)
    if resource_type == "kb_group":
        from captain_claw.flight_deck import agent_preset as ap
        from captain_claw.flight_deck import knowledge_bases as kbs

        row = await asyncio.to_thread(kbs.store().group, resource_id) if kbs._ID.fullmatch(str(resource_id or "")) else None
        return row is not None and bool(user_id) and row["owner"] == ap.owner_key(user_id)
    if resource_type in ("code", "vfs"):
        # A Code project and a VFS folder are the same on-disk resource.
        from captain_claw.flight_deck.vfs_routes import _user_root
        try:
            return (_user_root(user_id) / resource_id).is_dir()
        except Exception:
            return False
    return False


class ShareCreate(BaseModel):
    resource_type: str
    resource_id: str
    grantee_id: str
    permission: str = "view"


@router.get("/users")
async def list_share_users(user: dict = Depends(get_current_user)):
    """Roster of other FD users to share with (id, email, display_name)."""
    db = get_db()
    users = await db.list_users(limit=1000, offset=0)
    me = user["id"]
    return {"users": [
        {"id": u["id"], "email": u.get("email", ""), "display_name": u.get("display_name", "")}
        for u in users if u["id"] != me
    ]}


@router.get("")
async def list_resource_shares(
    resource_type: str = Query(...),
    resource_id: str = Query(...),
    user: dict = Depends(get_current_user),
):
    """Who a resource I own is currently shared with."""
    if resource_type not in _valid_types():
        raise HTTPException(400, "Invalid resource_type")
    db = get_db()
    if not await owns_resource(db, user["id"], resource_type, resource_id):
        raise HTTPException(404, "Resource not found")
    shares = await db.list_shares_for_resource(resource_type, resource_id, user["id"])
    is_agent = resource_type == agent_sharing.AGENT_RESOURCE
    # Who lets the agent use their Google during their chats: one read for
    # every member, not one per member.
    google = (await speaker_grants.google_optins(db, resource_id, user["id"])
              if is_agent else set())
    rows = []
    for s in shares:
        if is_agent and s.get("via_public"):
            continue  # a public agent's guests are its codes (public_agent_routes)
        row = {
            "grantee_id": s["grantee_id"],
            "grantee_email": s.get("grantee_email", ""),
            "grantee_name": s.get("grantee_name", ""),
            "permission": s["permission"],
        }
        if is_agent:
            row["google_enabled"] = s["grantee_id"] in google
            row["via_all"] = bool(s.get("via_all"))
        rows.append(row)
    if is_agent:
        return {"shares": rows,
                "everyone": await db.agent_shared_with_everyone(resource_id, user["id"])}
    return {"shares": rows}


@router.get("/mine")
async def list_shared_with_me(
    resource_type: str | None = Query(None),
    user: dict = Depends(get_current_user),
):
    """Resources shared TO me (all types, or one), with owner info + permission."""
    db = get_db()
    if resource_type is not None and resource_type not in _valid_types():
        raise HTTPException(400, "Invalid resource_type")
    shares = await db.list_shares_for_grantee(user["id"], resource_type)
    return {"shares": [
        {
            "resource_type": s["resource_type"],
            "resource_id": s["resource_id"],
            "owner_id": s["owner_id"],
            "owner_email": s.get("owner_email", ""),
            "owner_name": s.get("owner_name", ""),
            "permission": s["permission"],
        }
        for s in shares
    ]}


async def _own_shareable_agent(db, user_id: str, ref: str) -> agent_sharing.AgentRecord:
    """``user_id``'s agent ``ref``, if they can share it; else the HTTP refusal."""
    rec = await asyncio.to_thread(agent_sharing.resolve_agent_record, ref)
    if rec is not None and not rec.owner:
        raise HTTPException(400, "Unowned agents can't be shared")
    if rec is None or rec.owner != user_id:
        raise HTTPException(404, "Resource not found or not yours")
    reason = agent_sharing.check_shareable(rec, user_id)
    if reason:
        raise HTTPException(400, reason)
    if not await owns_resource(db, user_id, agent_sharing.AGENT_RESOURCE, ref):
        raise HTTPException(404, "Resource not found or not yours")
    if rec.runtime == "process":
        # Pin the effective instance id, so the ref survives a later token change.
        # On the event loop, not a thread: every other .processes.json writer
        # does its read-modify-write synchronously here, which is what keeps
        # them from losing each other's updates (a spawn's pid, a port announce).
        agent_sharing.ensure_process_instance_persisted(rec.slug)
    return rec


@router.post("")
async def create_resource_share(body: ShareCreate, user: dict = Depends(get_current_user)):
    """Grant (or update the permission of) access to a resource I own."""
    if body.resource_type not in _valid_types():
        raise HTTPException(400, "Invalid resource_type")
    is_agent = body.resource_type == agent_sharing.AGENT_RESOURCE
    perm = body.permission if body.permission in VALID_PERMS else "view"
    if body.resource_type in ("archetype", "external_tool", "kb_group") or is_agent:
        perm = "view"  # archetypes and custom tools are use-only; a shared agent is chat-only; a group view only
    if body.grantee_id == user["id"]:
        raise HTTPException(400, "Cannot share with yourself")
    db = get_db()
    grantee = await db.get_user_by_id(body.grantee_id)
    if not grantee or is_public_guest(grantee):
        raise HTTPException(404, "User not found")
    rec = None
    if is_agent:
        rec = await _own_shareable_agent(db, user["id"], body.resource_id)
    elif not await owns_resource(db, user["id"], body.resource_type, body.resource_id):
        raise HTTPException(404, "Resource not found or not yours")
    try:
        share = await db.create_share(
            body.resource_type, body.resource_id, user["id"], body.grantee_id, perm
        )
    except AgentIsPublic:
        raise HTTPException(409, PUBLIC_AGENT_DETAIL) from None
    if is_agent:
        # PR D: the agent's members file names its current members.
        try:
            from captain_claw.flight_deck import context_packs

            await context_packs.refresh_agent(db, body.resource_id)
        except Exception as exc:
            log.warning("Could not update a shared agent's member list",
                        error=type(exc).__name__)
    # Tell the grantee (persistent bell notification).
    try:
        sharer = user.get("display_name") or user.get("email") or "A teammate"
        if is_agent and rec is not None:
            title = f"{sharer} shared the agent “{rec.name}” with you"
            body_text = rec.name
        elif body.resource_type == "external_tool":
            slug = body.resource_id.partition("/")[2]
            title = f"{sharer} offered you their custom tool “{slug}”"
            body_text = "Add it under Custom tools → Shared with me to let your agents use it."
        elif body.resource_type == "kb":
            from captain_claw.flight_deck import knowledge_bases as kbs

            row = await asyncio.to_thread(kbs.store().get, body.resource_id)
            title = f"{sharer} shared the knowledge base “{row['name'] if row else 'a knowledge base'}” with you"
            body_text = ("Attach it to your agents from Library → Knowledge bases"
                         + (", and add documents to it." if perm == "edit" else "."))
        elif body.resource_type == "kb_group":
            from captain_claw.flight_deck import knowledge_bases as kbs

            row = await asyncio.to_thread(kbs.store().group, body.resource_id)
            title = (f"{sharer} shared the group of knowledge bases “{row['name'] if row else 'a group'}” "
                     "with you")
            body_text = ("Attach it to your agents from Library → Knowledge bases → Groups: they search "
                         f"{sharer}'s own knowledge bases in it, as the group is at the time.")
        else:
            title = f"{sharer} shared a {body.resource_type} with you"
            body_text = body.resource_id
        await db.add_notification(
            body.grantee_id, "share", title,
            body=body_text,
            ref_type=body.resource_type, ref_id=body.resource_id,
        )
    except Exception:
        pass
    return {"ok": True, "share": share}


async def _agent_name(ref: str) -> str:
    try:
        rec = await asyncio.to_thread(agent_sharing.resolve_agent_record, ref)
    except Exception:
        rec = None
    if rec is not None:
        return rec.name
    try:
        return agent_sharing.parse_ref(ref)[1]
    except ValueError:
        return "an agent"


async def _revoke_agent_member(ref: str, member_id: str, reason: str) -> None:
    await _revoke_agent_members(ref, [member_id], reason)


async def _revoke_agent_members(ref: str, member_ids: list[str], reason: str) -> None:
    """Members lost access: forget their cached memberships, close their open
    turn grants, drop their Google opt-ins for the agent (a re-share starts
    with them off) and close their live sockets now (the socket watchdog would
    only notice on its next tick). In that order: the generation bumps come
    first, so no membership check in flight can re-cache them. The agent's
    shared-context files are rewritten once, however many went."""
    if not member_ids:
        return
    for member_id in member_ids:
        agent_sharing.invalidate_member_cache(ref, member_id)
    for member_id in member_ids:
        try:
            speaker_grants.revoke(ref, member_id)
        except Exception as exc:
            log.warning("Could not close a member's shared-agent grants", error=type(exc).__name__)
        try:
            await speaker_grants.clear_google_optins(get_db(), ref, member_id)
        except Exception as exc:
            log.warning("Could not clear a member's shared-agent Google opt-in",
                        error=type(exc).__name__)
    # PR B: their context packs on the agent go too (a re-share starts with
    # none; their alias reservations stay), and the agent's shared-context
    # files are rewritten before this returns.
    try:
        from captain_claw.flight_deck import context_packs

        for member_id in member_ids:
            await get_db().delete_context_packs_for_member(ref, member_id)
        await context_packs.refresh_agent(get_db(), ref)
    except Exception as exc:
        log.warning("Could not drop a member's context packs", error=type(exc).__name__)
    for member_id in member_ids:
        try:
            await agent_sharing.close_member_sockets(ref, member_id, code=4403, reason=reason)
        except Exception as exc:
            log.warning("Could not close a member's shared-agent sockets", error=type(exc).__name__)


async def stop_sharing_agent(db, user: dict, ref: str, name: str) -> int:
    """Take one of ``user``'s agents back from everyone on this deck who has
    it: "share with everyone" off, then each person added by hand (never a
    public agent's guests). Each is told, as when they are removed one by
    one. Returns how many lost it."""
    owner = str(user["id"])
    removed = list(await db.stop_sharing_agent_with_everyone(ref, owner))
    for row in await db.list_agent_members(ref, owner):
        grantee = str(row.get("grantee_id") or "")
        if not grantee or row.get("via_public") or grantee in removed:
            continue
        if await db.delete_share(agent_sharing.AGENT_RESOURCE, ref, owner, grantee):
            removed.append(grantee)
    await _revoke_agent_members(ref, removed, "Access removed")
    await agent_share_all.notify(
        db, removed, f"{agent_share_all.sharer_name(user)} stopped sharing “{name}” with you",
        name, ref)
    return len(removed)


class EveryoneBody(BaseModel):
    resource_type: str
    resource_id: str
    on: bool


@router.put("/everyone")
async def share_with_everyone(body: EveryoneBody, user: dict = Depends(get_current_user)):
    """Turn "share with everyone on this deck" on or off for an agent I own.

    On: everyone on the deck can chat with it, and so does every account made
    later. Off: the people it added lose it; people added by hand keep it."""
    if body.resource_type != agent_sharing.AGENT_RESOURCE:
        raise HTTPException(400, "Only an agent can be shared with everyone")
    if body.resource_type not in _valid_types():
        raise HTTPException(400, "Invalid resource_type")
    db = get_db()
    ref = body.resource_id
    owner = user["id"]
    if not body.on:
        # Turning it off needs only ownership of the switch: an agent that can
        # no longer be shared (lost its token, say) can still be taken back.
        rec = await asyncio.to_thread(agent_sharing.resolve_agent_record, ref)
        if rec is None or rec.owner != owner:
            raise HTTPException(404, "Resource not found or not yours")
        removed = await db.stop_sharing_agent_with_everyone(ref, owner)
        await _revoke_agent_members(ref, removed, "Access removed")
        await agent_share_all.notify(
            db, removed, f"{agent_share_all.sharer_name(user)} stopped sharing “{rec.name}” with you",
            rec.name, ref)
        return {"ok": True, "everyone": False, "removed": len(removed)}
    rec = await _own_shareable_agent(db, owner, ref)
    try:
        added = await db.share_agent_with_everyone(ref, owner)
    except AgentIsPublic:
        raise HTTPException(409, PUBLIC_AGENT_DETAIL) from None
    # PR D: the agent's members file names its current members; once for all.
    await agent_share_all.refresh_members(db, ref)
    await agent_share_all.notify(
        db, added, f"{agent_share_all.sharer_name(user)} shared the agent “{rec.name}” with you",
        rec.name, ref)
    return {"ok": True, "everyone": True, "added": len(added)}


@router.delete("")
async def delete_resource_share(
    resource_type: str = Query(...),
    resource_id: str = Query(...),
    grantee_id: str = Query(...),
    user: dict = Depends(get_current_user),
):
    """Revoke a grant I made (owner side)."""
    db = get_db()
    if resource_type == agent_sharing.AGENT_RESOURCE and is_public_guest(
            await db.get_user_by_id(grantee_id)):
        raise HTTPException(400, GUEST_DETAIL)
    ok = await db.delete_share(resource_type, resource_id, user["id"], grantee_id)
    if ok and resource_type == "kb":
        await _kb_share_ended(resource_id, user["id"], grantee_id)
    if ok and resource_type == "kb_group":
        await _kb_group_share_ended(resource_id, user["id"], grantee_id)
    if ok and resource_type == agent_sharing.AGENT_RESOURCE:
        await _revoke_agent_member(resource_id, grantee_id, "Access removed")
        try:
            owner = user.get("display_name") or user.get("email") or "A teammate"
            name = await _agent_name(resource_id)
            await db.add_notification(
                grantee_id, "share",
                f"{owner} stopped sharing “{name}” with you",
                body=name, ref_type=agent_sharing.AGENT_RESOURCE, ref_id=resource_id,
            )
        except Exception:
            pass
    return {"ok": ok}


@router.delete("/leave")
async def leave_resource_share(
    resource_type: str = Query(...),
    resource_id: str = Query(...),
    owner_id: str = Query(...),
    user: dict = Depends(get_current_user),
):
    """Remove a resource that was shared with me from my view (grantee side)."""
    db = get_db()
    ok = await db.delete_share(resource_type, resource_id, owner_id, user["id"])
    if ok and resource_type == "kb":
        await _kb_share_ended(resource_id, owner_id, user["id"])
    if ok and resource_type == "kb_group":
        await _kb_group_share_ended(resource_id, owner_id, user["id"])
    if ok and resource_type == agent_sharing.AGENT_RESOURCE:
        await _revoke_agent_member(resource_id, user["id"], "You left this shared agent")
    return {"ok": ok}


async def _kb_share_ended(kb_id: str, owner_id: str, grantee_id: str) -> None:
    """A knowledge base's share ended: the grantee's agents stop searching it."""
    from captain_claw.flight_deck import knowledge_bases as kbs

    try:
        await kbs.unshare(kb_id, owner_id, grantee_id)
    except Exception:
        log.warning("Could not detach a knowledge base whose share ended", exc_info=True)


async def _kb_group_share_ended(grp: str, owner_id: str, grantee_id: str) -> None:
    """A group of knowledge bases' share ended: the grantee's agents lose the group."""
    from captain_claw.flight_deck import kb_groups

    try:
        await kb_groups.unshare(grp, owner_id, grantee_id)
    except Exception:
        log.warning("Could not detach a group of knowledge bases whose share ended", exc_info=True)
