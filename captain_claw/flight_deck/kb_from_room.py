"""A knowledge base from a data room (docs/shared-knowledge-plan.md, P7).

A data room (rooms_store) is a set of documents anonymized into one vault:
Claude reads them as tokens such as ⟦ORG_7⟧, and the real values stay on the
deck. A knowledge base made from one holds what Claude would read and nothing
else — each released file's anonymized text, named by its anonymized path,
with the room's one-line description, and a spreadsheet's anonymized copy for
its tables — so the agents it is attached to, on whatever model, see tokens
only. Their answers get the real names back on the deck, for the room's owner
(``reveal_vault``).

Every text, path, description and spreadsheet is checked against the room's
vault again before it goes in (the vault may have grown since the room ran):
one that still carries a real value is held back, and named to the owner by
its anonymized path.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import HTTPException

from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_preset_tables as ptables
from captain_claw.logging import get_logger

log = get_logger(__name__)

ACT_AS_DETAIL = "A data room is its owner's alone — admin act-as can't make or read a knowledge base from one."


def refuse_act_as(request: Any) -> None:
    from captain_claw.flight_deck.auth import ACT_AS_HEADER

    if request is not None and request.headers.get(ACT_AS_HEADER):
        raise HTTPException(403, ACT_AS_DETAIL)


def source_of(row: dict | None) -> dict | None:
    """The data room a knowledge base was made from (``room``, ``vault``,
    ``codename``, ``copied``, ``files``, ``held``), or None."""
    try:
        src = json.loads((row or {}).get("source") or "")
    except (TypeError, ValueError):
        return None
    return src if isinstance(src, dict) and src.get("room") else None


def source(room: dict, files: int = 0, held: list[str] | None = None, copied: float = 0.0) -> str:
    return json.dumps({"room": room["id"], "vault": room["vault_id"], "codename": room["codename"],
                       "copied": copied, "files": files, "held": held or []})


async def owned_room(owner_id: str, room_id: str) -> dict:
    """One of *owner_id*'s data rooms (404 for anyone else's, or none)."""
    from captain_claw.flight_deck import fd_crypto
    from captain_claw.flight_deck import rooms_store as rs

    try:
        room = await rs.store().get(owner_id, str(room_id or ""))
    except rs.RoomError:
        room = None
    except fd_crypto.CryptoUnavailable as exc:
        raise HTTPException(503, str(exc)) from None
    if room is None:
        raise HTTPException(404, "No such data room.")
    return room


async def released(room: dict) -> list[dict]:
    from captain_claw.flight_deck import rooms_store as rs

    return [f for f in await rs.store().files(room["id"], released_only=True) if f["state"] == "done"]


@dataclass
class Gathered:
    docs: list[dict] = field(default_factory=list)          # for ap.save_docs
    knowledge: list[dict] = field(default_factory=list)     # the read's knowledge entries
    held: list[str] = field(default_factory=list)           # anonymized paths held back
    warnings: list[str] = field(default_factory=list)


def _sheet_text(path: Path) -> str:
    """Every piece of text a spreadsheet carries — cells, sheet names,
    comments, properties — as the room checks a file it hands out."""
    blob = path.read_bytes()
    if path.suffix.lower() == ".xlsx":
        from captain_claw.anonymize import office

        return "\n".join(s.text for s in office.prepare(blob, "xlsx", scrub=False).segments)
    return blob.decode("utf-8", errors="replace")


async def gather(room: dict, most: int) -> Gathered:
    """What of *room* goes into a knowledge base: its released files as Claude
    reads them, each checked against its vault again; at most *most*."""
    from captain_claw.flight_deck import rooms_describe as rd
    from captain_claw.flight_deck import rooms_job as rj
    from captain_claw.flight_deck import rooms_mcp
    from captain_claw.flight_deck import rooms_store as rs

    row, needles, _tokens = await rooms_mcp._vault(room)
    if row is None:
        raise HTTPException(409, "The data room's vault is gone, so nothing in it can be checked. Run the room again.")
    files = await released(room)
    out = Gathered()
    if len(files) > most:
        out.warnings.append(f"A knowledge base keeps at most {most:,} documents: the first {most:,} of the room's "
                            f"{len(files):,} released files went in.")
        files = files[:most]
    for f in files:
        name = str(f["clean_path"])
        text = await asyncio.to_thread(rooms_mcp._text, room["id"], f)
        if not text.strip():
            continue
        about = (rd.public(f.get("about"), full=False) or {}).get("one") or ""
        if await asyncio.to_thread(rj.leaks, f"{name}\n{about}\n{text}", needles):
            out.held.append(name)
            continue
        doc: dict[str, Any] = {"name": name, "text": text, "chars": len(text), "read": False, "origin": "room"}
        suffix = PurePosixPath(name).suffix.lower()
        if suffix in ptables.TABLE_EXTS:
            sheet = rs.store().clean_file(room["id"], f["id"], suffix)
            try:
                clean = sheet.is_file() and not await asyncio.to_thread(
                    rj.leaks, await asyncio.to_thread(_sheet_text, sheet), needles)
            except Exception:  # noqa: BLE001 — a spreadsheet that can't be opened gives no tables
                log.warning("knowledge base from a room: spreadsheet unreadable", room=room["id"], exc_info=True)
                clean = False
            if clean:
                doc["source"] = str(sheet)
            else:
                out.warnings.append(f"{name}: its text went in, its tables didn't — the spreadsheet carries more "
                                    "than its text, and not all of it passed the check.")
        out.docs.append(doc)
        out.knowledge.append({"doc": name, "title": PurePosixPath(name).stem or name, "summary": about})
    if out.held:
        log.warning("knowledge base from a room: files held back", room=room["id"], held=len(out.held))
    return out


def stamped(room: dict, got: Gathered) -> str:
    return source(room, files=len(got.docs), held=got.held, copied=time.time())


# ── Only the room's tokens ────────────────────────────────────────────


ONLY_ROOM = ("{name} holds data room {codename}'s anonymized files and nothing else, so agents on any model see "
             "tokens only. Add files to the room, then copy it again.")


def only_its_own(base: dict, docs: list[dict], instructions: str = "") -> None:
    """A read into a room's knowledge base takes only its own documents —
    read again from it — and no instructions: anything else could carry real
    names to the agents searching it."""
    src = source_of(base)
    if src is None:
        return
    detail = ONLY_ROOM.format(name=base["name"], codename=src.get("codename") or "")
    if instructions.strip():
        raise HTTPException(400, detail + " Instructions aren't taken for it either.")
    target = f"kb:{base['id']}"
    if any(d.get("origin") != "knowledge" or d.get("agent") != target for d in docs):
        raise HTTPException(400, detail)


# ── The real names, on the deck ───────────────────────────────────────


async def reveal_vault(agent: str, user: dict, request: Any) -> str | None:
    """The vault to restore a reply of *agent* with: the data room behind
    the knowledge base it searches — for the room's owner only, never under
    act-as. None when it searches no room's base."""
    from captain_claw.flight_deck import anonymize_vault as av
    from captain_claw.flight_deck import knowledge_bases as kbs

    owner_id = str(user.get("id") or "")
    if not agent or not owner_id:
        return None
    try:
        ap._own_process(agent, owner_id)
    except HTTPException:
        return None                     # not theirs: no room of theirs behind it
    rooms = [(b, source_of(b)) for b in await kbs.attached_to(agent, owner_id)]
    rooms = [(b, s) for b, s in rooms if s]
    if not rooms:
        return None
    refuse_act_as(request)
    base, src = rooms[0]
    if base["owner"] != ap.owner_key(owner_id):
        raise HTTPException(403, f"{base['name']} is a data room's anonymized copy shared with you: only the room's "
                                 "owner sees its real names.")
    if await av.store().get(owner_id, str(src["vault"])) is None:
        raise HTTPException(404, f"The data room behind {base['name']} is gone, so its names can't be put back.")
    return str(src["vault"])
