"""Other people's agents someone's agents may call over A2A.

The owner adds one in Connections → A2A agents by its card's address (and
the key it wants, if any): Flight Deck fetches the card, shows what it says,
and keeps it with where to call. The ``a2a`` tool reaches only agents on
this list, and only those the owner left open to that agent (all of the
owner's agents unless they picked some).

Owner routes (``/fd/a2a-remotes``): list, preview a card, add, change (name,
key, which agents), fetch the card again, remove. The key is sealed at rest
and never shown again (its last 4 characters are).

Agent routes (``/fd/agent-a2a/*``, the calling agent's ``X-Agent-Auth``):
list, card, send (text and the agent's own files), get, cancel. What comes
back is the remote agent's own content: the tool hands it to the model as
data, never as instructions.
"""

from __future__ import annotations

import base64
import json
from pathlib import PurePosixPath
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from captain_claw.flight_deck import a2a_client as ac
from captain_claw.flight_deck import a2a_wire as w
from captain_claw.flight_deck.auth import get_current_user
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter()

MAX_REMOTES = 50
MAX_FILES = 10
FILE_MAX_BYTES = 10 * 1024 * 1024
FILES_MAX_BYTES = 25 * 1024 * 1024      # in all, both ways
WAIT_DEFAULT_S = 60
WAIT_MAX_S = 240
TEXT_MAX = 100_000
REPLY_MAX = 60_000


def _db():
    from captain_claw.flight_deck.auth import get_db

    return get_db()


def _hint(key: str) -> str:
    return key[-4:] if len(key) >= 8 else ""


def _key_of(row: dict) -> str:
    from captain_claw.flight_deck import fd_crypto

    if not row.get("key"):
        return ""
    try:
        return fd_crypto.open_text(row["key"]) or ""
    except fd_crypto.CryptoUnavailable:
        return ""


def _seal(key: str) -> str:
    from captain_claw.flight_deck import fd_crypto

    try:
        return fd_crypto.seal_text(key)
    except fd_crypto.CryptoUnavailable:
        raise HTTPException(503, "Flight Deck can't keep keys safely right now (its data key is missing)") from None


def _card_of(row: dict) -> dict:
    try:
        card = json.loads(row.get("card") or "{}")
    except ValueError:
        card = {}
    return card if isinstance(card, dict) else {}


def _slugs_of(row: dict) -> list[str]:
    try:
        slugs = json.loads(row.get("agent_slugs") or "[]")
    except ValueError:
        slugs = []
    return [str(s) for s in slugs if isinstance(s, str)] if isinstance(slugs, list) else []


def view(row: dict) -> dict:
    """A remote agent as its owner sees it (never the key)."""
    card = _card_of(row)
    return {"id": row["id"], "name": row["name"], "card_url": row["card_url"], "endpoint": row["endpoint_url"],
            "version": row["version"], "has_key": bool(row.get("key")), "key_hint": row.get("key_hint") or "",
            "key_header": row.get("key_header") or "", "agents": _slugs_of(row),
            "card": w.card_summary(card) if card else {}, "created_at": row["created_at"],
            "card_fetched_at": row.get("card_fetched_at"), "last_used_at": row.get("last_used_at")}


def _key_header_of(card: dict, asked: str | None) -> str:
    """Where the key goes: the header the owner named, else the API-key
    header the card asks for, else Authorization: Bearer ('')."""
    if asked is not None:
        header = asked.strip()
    else:
        header = w.api_key_header(card)
    if header and (len(header) > 64 or not all(c.isalnum() or c in "-_" for c in header)):
        raise HTTPException(400, "That isn't a header name")
    if header.lower() in ("host", "content-type", "content-length", "cookie"):
        raise HTTPException(400, f"The key can't go in {header}")
    return "" if header.lower() == "authorization" else header


async def _fetch(card_url: str, key: str, key_header: str | None) -> tuple[dict, str, w.Endpoint, str]:
    remote = {"key_header": key_header or ""}
    try:
        card, found_at, endpoint = await ac.fetch_card(card_url, ac.auth_headers(remote, key))
    except ac.A2AClientError as exc:
        raise HTTPException(400, str(exc)) from None
    return card, found_at, endpoint, _key_header_of(card, key_header)


# ── The owner's routes ───────────────────────────────────────────────────


class RemoteBody(BaseModel):
    card_url: str = ""
    name: str | None = None
    key: str | None = None             # "" clears it
    key_header: str | None = None      # "" → Authorization: Bearer
    agents: list[str] | None = None    # [] → all the owner's agents


def _name(value: str | None, card: dict) -> str:
    name = (value or "").strip() or str(card.get("name") or "").strip() or "Remote agent"
    return name[:80]


@router.get("/fd/a2a-remotes")
async def list_remotes(user: dict = Depends(get_current_user)):
    return {"remotes": [view(r) for r in await _db().list_a2a_remotes(user["id"])]}


@router.post("/fd/a2a-remotes/preview")
async def preview(body: RemoteBody = Body(default=RemoteBody()), user: dict = Depends(get_current_user)):
    """What the card at *card_url* says, without keeping it."""
    card, found_at, endpoint, header = await _fetch(body.card_url, (body.key or "").strip(), body.key_header)
    return {"card_url": found_at, "endpoint": endpoint.url, "version": endpoint.version,
            "key_header": header, "card": w.card_summary(card)}


@router.post("/fd/a2a-remotes")
async def add_remote(body: RemoteBody = Body(default=RemoteBody()), user: dict = Depends(get_current_user)):
    db = _db()
    if len(await db.list_a2a_remotes(user["id"])) >= MAX_REMOTES:
        raise HTTPException(400, f"At most {MAX_REMOTES} A2A agents; remove one first")
    key = (body.key or "").strip()
    card, found_at, endpoint, header = await _fetch(body.card_url, key, body.key_header)
    row = await db.create_a2a_remote(
        user["id"], name=_name(body.name, card), card_url=found_at, card=json.dumps(card)[:ac.CARD_MAX_BYTES],
        endpoint_url=endpoint.url, version=endpoint.version, key_header=header,
        key=_seal(key) if key else "", key_hint=_hint(key),
        agent_slugs=json.dumps(sorted({s.strip() for s in body.agents or [] if s.strip()})))
    log.info("A2A agent added", remote=row["id"], version=endpoint.version)
    return view(row)


async def _mine(remote_id: str, user: dict) -> dict:
    row = await _db().get_a2a_remote(remote_id)
    if row is None or row["user_id"] != user["id"]:
        raise HTTPException(404, "No such A2A agent")
    return row


@router.patch("/fd/a2a-remotes/{remote_id}")
async def change_remote(remote_id: str, body: RemoteBody = Body(default=RemoteBody()),
                        user: dict = Depends(get_current_user)):
    row = await _mine(remote_id, user)
    fields: dict[str, str] = {}
    if body.name is not None:
        fields["name"] = _name(body.name, _card_of(row))
    if body.key is not None:
        key = body.key.strip()
        fields["key"] = _seal(key) if key else ""
        fields["key_hint"] = _hint(key)
    if body.key_header is not None:
        fields["key_header"] = _key_header_of(_card_of(row), body.key_header)
    if body.agents is not None:
        fields["agent_slugs"] = json.dumps(sorted({s.strip() for s in body.agents if s.strip()}))
    if fields:
        await _db().update_a2a_remote(remote_id, user["id"], **fields)
    return view(await _mine(remote_id, user))


@router.post("/fd/a2a-remotes/{remote_id}/refresh")
async def refresh_remote(remote_id: str, user: dict = Depends(get_current_user)):
    """Fetch the card again (an agent's card changes as it does)."""
    from captain_claw.flight_deck.db import _utcnow

    row = await _mine(remote_id, user)
    card, found_at, endpoint, _ = await _fetch(row["card_url"], _key_of(row), row.get("key_header") or "")
    await _db().update_a2a_remote(remote_id, user["id"], card=json.dumps(card)[:ac.CARD_MAX_BYTES],
                                  card_url=found_at, endpoint_url=endpoint.url, version=endpoint.version,
                                  card_fetched_at=_utcnow())
    return view(await _mine(remote_id, user))


@router.delete("/fd/a2a-remotes/{remote_id}")
async def delete_remote(remote_id: str, user: dict = Depends(get_current_user)):
    await _mine(remote_id, user)
    await _db().delete_a2a_remote(remote_id, user["id"])
    return {"ok": True}


# ── The agent's routes (the a2a tool) ────────────────────────────────────


def _calling_agent(request: Request) -> tuple[str, str]:
    from captain_claw.flight_deck.agent_identity import require_agent_caller
    from captain_claw.flight_deck.auth import _fd_auth_enabled

    caller = require_agent_caller(request, what="A2A agents")
    owner = caller.owner or ("" if _fd_auth_enabled() else "local")
    if not owner:
        raise HTTPException(403, "This agent has no owner on record, so it has no A2A agents")
    return owner, caller.slug


def reachable(rows: list[dict], slug: str) -> list[dict]:
    """The remote agents agent *slug* may call."""
    return [r for r in rows if not _slugs_of(r) or slug in _slugs_of(r)]


async def _remote_for(request: Request, name: str) -> tuple[str, str, dict]:
    owner, slug = _calling_agent(request)
    rows = reachable(await _db().list_a2a_remotes(owner), slug)
    want = name.strip()
    row = (next((r for r in rows if r["id"] == want), None)
           or next((r for r in rows if r["name"].casefold() == want.casefold()), None))
    if row is None:
        names = ", ".join(f'"{r["name"]}"' for r in rows)
        raise HTTPException(404, f'No A2A agent "{want}" this agent may call.'
                                 + (f" It may call {names}." if names else
                                    " It may call none: the owner adds them in Connections → A2A agents."))
    return owner, slug, row


def _endpoint(row: dict) -> w.Endpoint:
    return w.Endpoint(row["endpoint_url"], row["version"] or w.V1)


def _wait(value: float | None) -> float:
    return float(max(0, min(WAIT_MAX_S, WAIT_DEFAULT_S if value is None else value)))


class AgentAsk(BaseModel):
    agent: str = ""
    text: str = ""
    files: list[str] = Field(default_factory=list)
    context_id: str = ""
    task_id: str = ""
    wait_seconds: float | None = None


@router.post("/fd/agent-a2a/list")
async def agent_list(request: Request):
    owner, slug = _calling_agent(request)
    rows = reachable(await _db().list_a2a_remotes(owner), slug)
    out = []
    for r in rows:
        card = _card_of(r)
        out.append({"id": r["id"], "name": r["name"], "description": str(card.get("description") or "")[:500],
                    "skills": [s.get("name") for s in w.card_summary(card).get("skills", [])][:12]})
    return {"agents": out}


@router.post("/fd/agent-a2a/card")
async def agent_card(request: Request, body: AgentAsk = Body(default=AgentAsk())):
    _, _, row = await _remote_for(request, body.agent)
    return {"name": row["name"], "card_url": row["card_url"], "version": row["version"],
            "card": w.card_summary(_card_of(row)), "fetched_at": row.get("card_fetched_at")}


async def _files_from_agent(owner: str, slug: str, paths: list[str]) -> list[tuple[str, bytes, str]]:
    import httpx

    from captain_claw.flight_deck import agent_link as al

    if len(paths) > MAX_FILES:
        raise HTTPException(400, f"At most {MAX_FILES} files in one message")
    if not paths:
        return []
    try:
        base, params = await al._agent_endpoint(owner, slug)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    out: list[tuple[str, bytes, str]] = []
    total = 0
    async with httpx.AsyncClient(timeout=60.0) as client:
        for path in paths:   # the agent hands out only saved/, output/ and registered files
            resp = await client.get(f"{base}/api/files/download", params={"path": path, **params})
            if resp.status_code != 200:
                raise HTTPException(400, f'"{path}" isn\'t a file this agent can send (it must be one of its '
                                         "files: saved/, output/ or its Files list)")
            if len(resp.content) > FILE_MAX_BYTES:
                raise HTTPException(400, f'"{PurePosixPath(path).name}" is over {FILE_MAX_BYTES // (1024 * 1024)} MB')
            total += len(resp.content)
            if total > FILES_MAX_BYTES:
                raise HTTPException(400, f"The files are over {FILES_MAX_BYTES // (1024 * 1024)} MB in all")
            name = PurePosixPath(path).name
            out.append((name, resp.content, w.media_type_of(name)))
    return out


def _for_the_agent(got: dict) -> dict:
    """What came back, trimmed for the tool: the reply's words (capped),
    inline files while they fit, links to the rest."""
    out = ac.outcome(got)
    if len(out["reply"]) > REPLY_MAX:
        out["reply"] = out["reply"][:REPLY_MAX] + "\n…(cut)"
    kept, total = [], 0
    for f in out["files"]:
        try:
            size = len(base64.b64decode(f["data_base64"], validate=False))
        except (ValueError, TypeError):
            continue
        total += size
        if size > FILE_MAX_BYTES or total > FILES_MAX_BYTES:
            out.setdefault("dropped", []).append(f["name"] or "a file")
            continue
        kept.append(f)
    out["files"] = kept
    return out


async def _calling(row: dict, fn, *args) -> Any:
    try:
        return await fn(*args)
    except ac.A2AClientError as exc:
        raise HTTPException(502, f'{row["name"]}: {exc}') from None


@router.post("/fd/agent-a2a/send")
async def agent_send(request: Request, body: AgentAsk = Body(default=AgentAsk())):
    owner, slug, row = await _remote_for(request, body.agent)
    text = body.text.strip()[:TEXT_MAX]
    paths = [p.strip() for p in body.files if p and p.strip()]
    if not (text or paths):
        raise HTTPException(400, "Give the message's text, its files, or both")
    files = await _files_from_agent(owner, slug, paths)
    message = ac.user_message(text, files, context_id=body.context_id.strip(), task_id=body.task_id.strip())
    headers = ac.auth_headers(row, _key_of(row))
    got = await _calling(row, ac.send, _endpoint(row), headers, message, _wait(body.wait_seconds))
    await _db().touch_a2a_remote(row["id"])
    out = _for_the_agent(got)
    log.info("Agent called an A2A agent", agent=slug, remote=row["id"], state=out["state"], files=len(files))
    return {"agent": row["name"], **out}


@router.post("/fd/agent-a2a/get")
async def agent_get(request: Request, body: AgentAsk = Body(default=AgentAsk())):
    _, _, row = await _remote_for(request, body.agent)
    if not body.task_id.strip():
        raise HTTPException(400, "Give the task's id (send's answer has it)")
    headers = ac.auth_headers(row, _key_of(row))
    got = await _calling(row, ac.get_task, _endpoint(row), headers, body.task_id.strip())
    got = await _calling(row, ac.follow, _endpoint(row), headers, got, _wait(body.wait_seconds or 0))
    return {"agent": row["name"], **_for_the_agent(got)}


@router.post("/fd/agent-a2a/cancel")
async def agent_cancel(request: Request, body: AgentAsk = Body(default=AgentAsk())):
    _, _, row = await _remote_for(request, body.agent)
    if not body.task_id.strip():
        raise HTTPException(400, "Give the task's id")
    headers = ac.auth_headers(row, _key_of(row))
    got = await _calling(row, ac.cancel_task, _endpoint(row), headers, body.task_id.strip())
    return {"agent": row["name"], **_for_the_agent(got)}
