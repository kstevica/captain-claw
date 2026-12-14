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

Routes (``/fd/kb-groups``, not under ``/fd/kb``, where ``/{kb_id}`` would take
the name): the person's groups, a new one, one, rename, delete; adding a base
and taking one out; attaching a group to their agents and detaching it.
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
    """A group's bases its owner reaches: theirs, and those shared with them while they are."""
    return [r for r in rows if r["owner"] == me or kbs._granted(r, held.get(r["id"]))]


def group_view(g: dict, me: str, held: dict[str, dict], *, full: bool = False) -> dict:
    """A group for its owner: its bases (each as the list shows it) and how
    many agents search it — given *full*, which of their agents."""
    bases = [kbs.listed(r, me, held) for r in _reached(kbs.store().group_bases(g["id"]), me, held)]
    agents = kbs.store().group_agents(g["id"])
    out = {"id": g["id"], "name": g["name"], "created": g["created"], "updated": g["updated"],
           "bases": [{k: b[k] for k in ("id", "name", "docs", "bytes", "access", "owner_name") if k in b}
                     for b in bases],
           "docs": sum(int(b["docs"]) for b in bases), "users": len({a["agent"] for a in agents})}
    if full:
        names = kbs._agent_names()
        out["agents"] = [{"slug": a["agent"], "name": names.get(a["agent"], a["agent"]),
                          "attached_at": a["attached_at"]} for a in agents if a["owner"] == me]
    return out


def mine(grp: str, user: dict) -> dict:
    """The caller's group (404 for anyone else's, or none)."""
    row = kbs.store().group(grp) if kbs._ID.fullmatch(str(grp or "")) else None
    if row is None or row["owner"] != ap.owner_key(ap._owner(user)):
        raise HTTPException(404, "That group isn't here.")
    return row


def _named(user: dict, name: str, but: str = "") -> str:
    name = kbs.clean_name(name)
    if not name:
        raise HTTPException(400, "Give the group a name.")
    other = kbs.store().group_named(ap.owner_key(ap._owner(user)), name)
    if other is not None and other["id"] != but:
        raise HTTPException(409, f"You already have a group called {other['name']}.")
    return name


async def _page(g: dict, user: dict) -> dict:
    owner_id = ap._owner(user)
    return await asyncio.to_thread(group_view, g, ap.owner_key(owner_id), await kbs.grants(owner_id), full=True)


class NewGroup(BaseModel):
    name: str = Field(min_length=1, max_length=kbs._NAME_MAX * 2)
    bases: list[str] = Field(default_factory=list, max_length=kbs.MAX_AGENT_BASES * 4)


class BaseBody(BaseModel):
    kb: str = Field(min_length=1, max_length=40)


class AgentBody(BaseModel):
    agent: str = Field(min_length=1, max_length=120)


@router.get("")
async def list_groups(user: dict = Depends(get_managed_user)) -> dict:
    owner_id = ap._owner(user)
    me = ap.owner_key(owner_id)
    held = await kbs.grants(owner_id)
    rows = await asyncio.to_thread(kbs.store().groups, me)
    return {"groups": [await asyncio.to_thread(group_view, g, me, held) for g in rows],
            "max_bases": kbs.MAX_AGENT_BASES}


@router.post("")
async def create(body: NewGroup, user: dict = Depends(get_managed_user)) -> dict:
    """A new group, with the bases given (each one the caller reaches)."""
    name = _named(user, body.name)
    picked = []
    for kb_id in dict.fromkeys(body.bases):
        row, _, _ = await kbs.access(kb_id, user)
        _groupable(row)
        picked.append(row)
    g = await asyncio.to_thread(kbs.store().group_create, ap.owner_key(ap._owner(user)), name)
    for row in picked:
        await asyncio.to_thread(kbs.store().group_add, g["id"], row["id"], str(user.get("id") or ""))
    log.info("knowledge base group: created", group=g["id"], bases=len(picked))
    return await _page(g, user)


@router.get("/{grp}")
async def one(grp: str, user: dict = Depends(get_managed_user)) -> dict:
    return await _page(mine(grp, user), user)


@router.patch("/{grp}")
async def rename(grp: str, body: NewGroup, user: dict = Depends(get_managed_user)) -> dict:
    """A new name: its agents see it from their next turn."""
    g = mine(grp, user)
    name = _named(user, body.name, but=grp)
    await asyncio.to_thread(kbs.store().group_rename, grp, name)
    return await _page({**g, "name": name}, user)


@router.delete("/{grp}")
async def delete(grp: str, user: dict = Depends(get_managed_user)) -> dict:
    """Delete a group: its agents stop searching through it. Its bases stay,
    and so does any agent's own attachment to one of them."""
    mine(grp, user)
    await asyncio.to_thread(kbs.store().group_delete, grp)
    log.info("knowledge base group: deleted", group=grp)
    return {"ok": True, "id": grp}


def _groupable(row: dict) -> None:
    if kbr.source_of(row) is not None:
        raise HTTPException(409, f"{row['name']} is a data room's anonymized copy: it isn't put in a group, but "
                                 "attached to an agent on its own, so each token in the agent's answers means one "
                                 "thing.")


@router.post("/{grp}/bases")
async def add_base(grp: str, body: BaseBody, user: dict = Depends(get_managed_user)) -> dict:
    """Put a knowledge base in the group — one of the caller's, or shared
    with them (to view is enough). Every agent the group is attached to
    searches it from its next call, unless that takes one past the limit."""
    g = mine(grp, user)
    row, _, _ = await kbs.access(body.kb, user)
    _groupable(row)
    owner_id = ap._owner(user)
    names = kbs._agent_names()
    for a in await asyncio.to_thread(kbs.store().group_agents, grp):
        await kbs.within_reach(a["agent"], owner_id, {row["id"]}, names.get(a["agent"], a["agent"]))
    added = await asyncio.to_thread(kbs.store().group_add, grp, row["id"], str(user.get("id") or ""))
    if added:
        log.info("knowledge base group: base added", group=grp, kb=row["id"])
    return {"ok": True, "added": added, "group": await _page(g, user)}


@router.delete("/{grp}/bases/{kb_id}")
async def remove_base(grp: str, kb_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Take a base out of the group: its agents stop searching it through the
    group (one attached to it as well still does)."""
    g = mine(grp, user)
    gone = await asyncio.to_thread(kbs.store().group_remove, grp, kb_id)
    if gone:
        log.info("knowledge base group: base taken out", group=grp, kb=kb_id)
    return {"ok": True, "removed": gone, "group": await _page(g, user)}


@router.post("/{grp}/agents")
async def attach(grp: str, body: AgentBody, user: dict = Depends(get_managed_user)) -> dict:
    """Attach the group to one of the caller's agents: from its next call it
    searches every base in it. Says which of them have suggestions about
    how to work, offered together."""
    g = mine(grp, user)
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
    return {"ok": True, "attached": new, "suggestions": offered if new else [], "group": await _page(g, user)}


@router.delete("/{grp}/agents/{agent}")
async def detach(grp: str, agent: str, user: dict = Depends(get_managed_user)) -> dict:
    """Detach the group: from its next call the agent searches none of its
    bases through it."""
    g = mine(grp, user)
    gone = await asyncio.to_thread(kbs.store().group_detach, agent, grp, ap.owner_key(ap._owner(user)))
    if gone:
        log.info("knowledge base group: detached", group=grp, agent=agent)
    return {"ok": True, "detached": gone, "group": await _page(g, user)}
