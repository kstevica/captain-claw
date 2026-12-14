"""Groups of knowledge bases (docs/shared-knowledge-plan.md §11, P8).

A group is a person's named set of knowledge bases — "Legal" holding
Contracts, Policies and Case law: their own, and those shared with them. It is
a list, not a copy: no document moves and nothing is read again. Attached to
an agent, the agent searches every base in it as it is at the time
(knowledge_bases.attached_to), so a base added to the group reaches all its
agents at their next call, and one taken out leaves them all.

- Each base in a group is still reached only as its owner allows: one shared
  with the group's owner counts while the share holds; when it ends, the base
  leaves their groups (knowledge_bases.unshare).
- A data room's knowledge base is never put in a group: it is attached on its
  own, so an agent searches one room and a token means one party (P7).
- An agent searches at most ``MAX_AGENT_BASES`` bases, attached and through
  groups together (knowledge_bases.within_reach).

Shared with people (P9: ``resource_shares`` kind ``kb_group``, to view only):
they see it in their list and attach it to their own agents. **A group never
passes on someone else's base**: a colleague reaches the group owner's own
bases in it (knowledge_bases.grants, ``via_group``) while they stay in it and
the share holds; a base someone else owns only through their own share from
that owner — the group's page names the others "not shared with you", and
they aren't searched for them. Only its owner changes what is in it, renames
it, shares it or deletes it; a colleague can leave it, and when a share ends
their agents lose the group (share_routes). The limit on bases counts the
owner's own agents only: a colleague's agent past it searches the first
``MAX_AGENT_BASES`` and is told so (knowledge_bases.searched).

Routes (``/fd/kb-groups``, not under ``/fd/kb``, where ``/{kb_id}`` would take
the name): the person's groups and those shared with them, a new one, one,
rename, delete; adding a base and taking one out; attaching a group to their
agents and detaching it.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import kb_from_room as kbr
from captain_claw.flight_deck import knowledge_bases as kbs
from captain_claw.flight_deck.auth import get_managed_user
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/kb-groups", tags=["knowledge-bases"])


def _reached(rows: list[dict], me: str, held: dict[str, dict]) -> list[dict]:
    """A group's bases the person reaches: theirs, and those shared with them
    while they are — through a group shared with them too (*held*)."""
    return [r for r in rows if r["owner"] == me or kbs._granted(r, held.get(r["id"]))]


def group_view(g: dict, me: str, held: dict[str, dict], *, full: bool = False, grant: dict | None = None) -> dict:
    """A group for the person (*me*): its bases they reach (each as the list
    shows it) and how many agents search it — given *full*, which of theirs.
    Its owner's view marks the bases it doesn't pass on when shared
    (``passed_on``); shared with them (*grant*), the others are named "not
    shared with you" (``shared``: False) and its owner is named."""
    rows = kbs.store().group_bases(g["id"])
    reached = _reached(rows, me, held)
    bases = [kbs.listed(r, me, held) for r in reached]
    owner = g["owner"] == me
    agents = kbs.store().group_agents(g["id"])
    shown = [{k: b[k] for k in ("id", "name", "docs", "bytes", "access", "owner_name") if k in b}
             for b in bases]
    if owner:
        for b, r in zip(shown, reached):
            b["passed_on"] = r["owner"] == me
    else:
        got = {r["id"] for r in reached}
        shown += [{"id": r["id"], "name": r["name"], "shared": False} for r in rows if r["id"] not in got]
    out = {"id": g["id"], "name": g["name"], "created": g["created"], "updated": g["updated"],
           "bases": shown, "docs": sum(int(b["docs"]) for b in bases), "users": len({a["agent"] for a in agents}),
           "access": "owner" if owner else "view"}
    if not owner and grant is not None:
        out["owner_id"] = str(grant.get("owner_id") or "")
        out["owner_name"] = str(grant.get("owner_name") or grant.get("owner_email") or "")
    if full:
        names = kbs._agent_names()
        theirs = [a for a in agents if a["owner"] == me]
        out["agents"] = [{"slug": a["agent"], "name": names.get(a["agent"], a["agent"]),
                          "attached_at": a["attached_at"]} for a in theirs]
        out["others"] = len({a["agent"] for a in agents} - {a["agent"] for a in theirs})
    return out


async def group_access(grp: str, user: dict, need: str = "view") -> tuple[dict, str, dict | None]:
    """A group the caller reaches, how (``owner`` or ``view``) and, shared
    with them, the grant: 404 for one they don't, 403 when they reach it but
    *need* is ``owner``."""
    row = kbs.store().group(grp) if kbs._ID.fullmatch(str(grp or "")) else None
    if row is None:
        raise HTTPException(404, "That group isn't here.")
    me = ap._owner(user)
    if row["owner"] == ap.owner_key(me):
        return row, "owner", None
    grant = (await kbs.group_grants(me)).get(grp)
    if not kbs._granted(row, grant):
        raise HTTPException(404, "That group isn't here.")
    if need == "owner":
        whose = str(grant.get("owner_name") or grant.get("owner_email") or "its owner")
        raise HTTPException(403, f"{row['name']} is {whose}'s group, shared with you: only they change it.")
    return row, "view", grant


async def mine(grp: str, user: dict) -> dict:
    """The caller's group (404 for one they don't reach, 403 for one shared with them)."""
    row, _, _ = await group_access(grp, user, "owner")
    return row


def _named(user: dict, name: str, but: str = "") -> str:
    name = kbs.clean_name(name)
    if not name:
        raise HTTPException(400, "Give the group a name.")
    other = kbs.store().group_named(ap.owner_key(ap._owner(user)), name)
    if other is not None and other["id"] != but:
        raise HTTPException(409, f"You already have a group called {other['name']}.")
    return name


async def _page(g: dict, user: dict, grant: dict | None = None) -> dict:
    owner_id = ap._owner(user)
    return await asyncio.to_thread(group_view, g, ap.owner_key(owner_id), await kbs.grants(owner_id),
                                   full=True, grant=grant)


class NewGroup(BaseModel):
    name: str = Field(min_length=1, max_length=kbs._NAME_MAX * 2)
    bases: list[str] = Field(default_factory=list, max_length=kbs.MAX_AGENT_BASES * 4)


class BaseBody(BaseModel):
    kb: str = Field(min_length=1, max_length=40)


class AgentBody(BaseModel):
    agent: str = Field(min_length=1, max_length=120)


@router.get("")
async def list_groups(user: dict = Depends(get_managed_user)) -> dict:
    """The caller's groups, then those shared with them (marked whose)."""
    owner_id = ap._owner(user)
    me = ap.owner_key(owner_id)
    shared = await kbs.group_grants(owner_id)
    held = await kbs.grants(owner_id, shared)
    rows = [(g, None) for g in await asyncio.to_thread(kbs.store().groups, me)]
    for grp, grant in shared.items():
        g = await asyncio.to_thread(kbs.store().group, grp)
        if g is not None and g["owner"] != me and kbs._granted(g, grant):
            rows.append((g, grant))
    return {"groups": [await asyncio.to_thread(group_view, g, me, held, grant=grant) for g, grant in rows],
            "max_bases": kbs.MAX_AGENT_BASES}


@router.post("")
async def create(body: NewGroup, user: dict = Depends(get_managed_user)) -> dict:
    """A new group, with the bases given (each one the caller reaches)."""
    name = _named(user, body.name)
    picked = []
    for kb_id in dict.fromkeys(body.bases):
        row, _, grant = await kbs.access(kb_id, user)
        _groupable(row, grant)
        picked.append(row)
    g = await asyncio.to_thread(kbs.store().group_create, ap.owner_key(ap._owner(user)), name)
    for row in picked:
        await asyncio.to_thread(kbs.store().group_add, g["id"], row["id"], str(user.get("id") or ""))
    log.info("knowledge base group: created", group=g["id"], bases=len(picked))
    return await _page(g, user)


@router.get("/{grp}")
async def one(grp: str, user: dict = Depends(get_managed_user)) -> dict:
    g, _, grant = await group_access(grp, user)
    return await _page(g, user, grant)


@router.patch("/{grp}")
async def rename(grp: str, body: NewGroup, user: dict = Depends(get_managed_user)) -> dict:
    """A new name: its agents see it from their next turn."""
    g = await mine(grp, user)
    name = _named(user, body.name, but=grp)
    await asyncio.to_thread(kbs.store().group_rename, grp, name)
    return await _page({**g, "name": name}, user)


@router.delete("/{grp}")
async def delete(grp: str, user: dict = Depends(get_managed_user)) -> dict:
    """Delete a group: its agents stop searching through it — the people it
    is shared with lose it too. Its bases stay, and so does any agent's own
    attachment to one of them."""
    await mine(grp, user)
    await asyncio.to_thread(kbs.store().group_delete, grp)
    await _unshare_all(grp, ap._owner(user))
    log.info("knowledge base group: deleted", group=grp)
    return {"ok": True, "id": grp}


async def _unshare_all(grp: str, owner_id: str) -> None:
    if not ap._auth_enabled():
        return
    from captain_claw.flight_deck.auth import get_db

    try:
        await get_db().delete_shares_for_resource(kbs.KB_GROUP_RESOURCE, grp, owner_id)
    except Exception:  # noqa: BLE001 — the group is gone; a grant left matches nothing
        log.warning("knowledge base group: grants not removed", group=grp, exc_info=True)


async def unshare(grp: str, owner_id: str, grantee_id: str) -> int:
    """A share of *grp* with *grantee_id* ended (stopped or left): their
    agents stop searching it. How many were detached."""
    row = kbs.store().group(grp) if kbs._ID.fullmatch(str(grp or "")) else None
    if row is None or row["owner"] != ap.owner_key(owner_id) or not grantee_id:
        return 0
    gone = await asyncio.to_thread(kbs.store().group_detach_owner, grp, ap.owner_key(grantee_id))
    if gone:
        log.info("knowledge base group: share ended, agents detached", group=grp, detached=gone)
    return gone


def _groupable(row: dict, grant: dict | None = None) -> None:
    kbs.carried_refusal(row, grant, "put in a group of yours")
    if kbr.source_of(row) is not None:
        raise HTTPException(409, f"{row['name']} is a data room's anonymized copy: it isn't put in a group, but "
                                 "attached to an agent on its own, so each token in the agent's answers means one "
                                 "thing.")


@router.post("/{grp}/bases")
async def add_base(grp: str, body: BaseBody, user: dict = Depends(get_managed_user)) -> dict:
    """Put a knowledge base in the group — one of the caller's, or shared
    with them (to view is enough). Every agent the group is attached to
    searches it from its next call, unless that takes one past the limit."""
    g = await mine(grp, user)
    row, _, grant = await kbs.access(body.kb, user)
    _groupable(row, grant)
    owner_id = ap._owner(user)
    me = ap.owner_key(owner_id)
    names = kbs._agent_names()
    # Their own agents only: a colleague's agent the group is shared with
    # isn't named to them, nor holds their change back (it searches the first
    # MAX_AGENT_BASES, and is told so).
    for a in await asyncio.to_thread(kbs.store().group_agents, grp):
        if a["owner"] == me:
            await kbs.within_reach(a["agent"], owner_id, {row["id"]}, names.get(a["agent"], a["agent"]))
    added = await asyncio.to_thread(kbs.store().group_add, grp, row["id"], str(user.get("id") or ""))
    if added:
        log.info("knowledge base group: base added", group=grp, kb=row["id"])
    return {"ok": True, "added": added, "group": await _page(g, user)}


@router.delete("/{grp}/bases/{kb_id}")
async def remove_base(grp: str, kb_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Take a base out of the group: its agents stop searching it through the
    group (one attached to it as well still does)."""
    g = await mine(grp, user)
    gone = await asyncio.to_thread(kbs.store().group_remove, grp, kb_id)
    if gone:
        log.info("knowledge base group: base taken out", group=grp, kb=kb_id)
    return {"ok": True, "removed": gone, "group": await _page(g, user)}


@router.post("/{grp}/agents")
async def attach(grp: str, body: AgentBody, user: dict = Depends(get_managed_user)) -> dict:
    """Attach the group — theirs, or shared with them — to one of the
    caller's agents: from its next call it searches every base in it they
    reach. Says which of them have suggestions about how to work, offered
    together."""
    g, _, grant = await group_access(grp, user)
    owner_id = ap._owner(user)
    me = ap.owner_key(owner_id)
    entry = ap._own_process(body.agent, owner_id)          # theirs (404 for anyone else's, or a served user's)
    held = await kbs.grants(owner_id)
    bases = _reached(await asyncio.to_thread(kbs.store().group_bases, grp), me, held)
    await kbs.within_reach(body.agent, owner_id, {b["id"] for b in bases}, str(entry.get("name") or body.agent))
    new = await asyncio.to_thread(kbs.store().group_attach, body.agent, grp, me, str(user.get("id") or ""))
    if new:
        log.info("knowledge base group: attached", group=grp, agent=body.agent, bases=len(bases))
    offered = []
    for b in bases:
        held_s = kbs._held_suggestions(await asyncio.to_thread(kbs.read_record, kbs.folder_of(b["id"])))
        count = sum(len(v) for v in held_s.values())
        if count:
            offered.append({"id": b["id"], "name": b["name"], "count": count})
    return {"ok": True, "attached": new, "suggestions": offered if new else [],
            "group": await _page(g, user, grant)}


@router.delete("/{grp}/agents/{agent}")
async def detach(grp: str, agent: str, user: dict = Depends(get_managed_user)) -> dict:
    """Detach the group: from its next call the agent searches none of its
    bases through it. The caller's own agents only."""
    g, _, grant = await group_access(grp, user)
    gone = await asyncio.to_thread(kbs.store().group_detach, agent, grp, ap.owner_key(ap._owner(user)))
    if gone:
        log.info("knowledge base group: detached", group=grp, agent=agent)
    return {"ok": True, "detached": gone, "group": await _page(g, user, grant)}
