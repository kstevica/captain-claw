"""An owner's own agents over A2A: every agent has an Agent Card, and the
owner's systems call it by the Agent2Agent protocol.

* ``GET /fd/a2a/agents``: the caller's agents, each with its card's address.
* ``GET /fd/a2a/agents/<slug>/.well-known/agent-card.json`` (also
  ``…/agent.json`` and ``…/agent-card.json``): the agent's card.
* ``POST /fd/a2a/agents/<slug>``: its A2A door (JSON-RPC, v1.0 and v0.3;
  see ``a2a_door``).
* ``GET /fd/a2a/agents/<slug>/files?path=saved/…``: a file a task made (the
  agent serves only saved/, output/ and the files it registered).

All of them want the owner: a personal access token (Flight Deck →
Connections → MCP agent access) or the deck's own sign-in, as the MCP fleet
server does (``auth.get_mcp_user``). A private agent's card is not public:
it names one of the owner's agents.

A message is a task for the agent, as the MCP fleet's ``send_task`` is (the
same runner, ``mcp_server_routes._run_agent_task``), on an automated turn of
kind ``a2a_task``: the owner's system speaks for the owner. Files come in as
raw parts (put on the agent as a chat's attachments) and go out as links to
the files route above, which take the same token. A task can be cancelled.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from captain_claw import __version__
from captain_claw.flight_deck import a2a_door as door
from captain_claw.flight_deck import a2a_wire as w
from captain_claw.flight_deck import mcp_server_routes as msr
from captain_claw.flight_deck.auth import get_mcp_user
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["agents-a2a"])

ROOT = "/fd/a2a/agents"
PATH = ROOT + "/{slug}"
CARD_PATHS = (PATH + w.CARD_PATH, PATH + w.LEGACY_CARD_PATH, PATH + "/agent-card.json")
KIND = "a2a_task"
PROVIDER = "Captain"
MAX_FILES = 10
FILE_MAX_BYTES = 10 * 1024 * 1024
LIVE_STATES = ("running", "created", "asleep")
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif", ".avif", ".tif", ".tiff"}


def door_path(slug: str) -> str:
    return PATH.format(slug=quote(slug, safe=""))


def card_path(slug: str) -> str:
    return CARD_PATHS[0].format(slug=quote(slug, safe=""))


def _base(request: Request) -> str:
    from captain_claw.flight_deck.mcp_oauth_routes import _public_base

    return _public_base(request)


def _agent(user: dict, slug: str) -> dict:
    """One of the caller's agents, by its exact slug; 404 otherwise."""
    for agent in msr._user_agents(str(user.get("id") or "")):
        if agent.get("slug") == slug:
            return agent
    raise HTTPException(404, "No agent of yours has that address")


# ── Cards ─────────────────────────────────────────────────────────────────


def build_card(base: str, agent: dict, shape: str = "both") -> dict:
    name = str(agent.get("name") or agent.get("slug") or "Agent")
    about = str(agent.get("description") or "").strip() or f"{name}, one of your Captain agents."
    slug = str(agent["slug"])
    skill = w.Skill(
        id="task", name=f"Give {name} a task",
        description=(f"{about}\n\nSend a task or a question; the agent works on it with its own tools, "
                     "memory and connections, and answers. Files go in as raw parts; files it makes come "
                     "back as links that take the same token. A follow-up goes as a new message in the "
                     "same contextId."),
        tags=["task", "assistant", "captain"])
    scheme = w.Scheme(name="token", kind="bearer", bearer_format="cc_pat",
                      description="A personal access token from Flight Deck → Connections → MCP agent access.")
    return w.card(name=name, description=about, url=f"{base}{door_path(slug)}", version=__version__,
                  skills=[skill], schemes=[scheme], provider={"organization": PROVIDER, "url": base},
                  input_modes=["text/plain", "application/json", "application/octet-stream"],
                  output_modes=["text/plain", "text/markdown"], shape=shape)


@router.get(ROOT)
async def list_agents(request: Request, user: dict = Depends(get_mcp_user)) -> dict:
    base = _base(request)
    return {"agents": [{"name": a.get("name"), "slug": a.get("slug"), "status": a.get("status"),
                        "card": f"{base}{card_path(str(a['slug']))}",
                        "endpoint": f"{base}{door_path(str(a['slug']))}"}
                       for a in msr._user_agents(str(user.get("id") or "")) if a.get("slug")]}


async def _card(slug: str, request: Request, user: dict = Depends(get_mcp_user)) -> Response:
    agent = _agent(user, slug)
    card = build_card(_base(request), agent, w.card_shape(request.headers, request.query_params))
    return door.card_response(card, request, private=True)


for _path in CARD_PATHS:
    router.add_api_route(_path, _card, methods=["GET"], include_in_schema=False)


# ── The door ──────────────────────────────────────────────────────────────


async def _put_files(host: str, port: int, auth: str, parts: list[w.InPart]) -> dict:
    """The message's files on the agent: the chat frame's ``image_paths`` /
    ``file_paths`` and a note each. Rejected when the agent refuses one."""
    import httpx

    from captain_claw.flight_deck.agent_link import human_size

    images: list[str] = []
    others: list[str] = []
    notes: list[str] = []
    params = {"extract": "0", **({"token": auth} if auth else {})}
    async with httpx.AsyncClient(timeout=120.0) as client:
        for i, part in enumerate(parts):
            name = w.extension_for(part, i)
            is_image = PurePosixPath(name).suffix.lower() in _IMAGE_EXTS
            endpoint = "/api/image/upload" if is_image else "/api/file/upload"
            try:
                resp = await client.post(f"http://{host}:{port}{endpoint}", params=params,
                                         files={"file": (name, part.raw, "application/octet-stream")})
                body = resp.json() if resp.status_code == 200 else {}
            except Exception as exc:  # noqa: BLE001
                raise door.Rejected(f"Couldn't pass {name} to the agent ({type(exc).__name__})") from None
            path = str((body or {}).get("path") or "")
            if not path:
                raise door.Rejected(f"The agent refused {name}")
            (images if is_image else others).append(path)
            notes.append(f'From an A2A caller: "{name}" ({human_size(len(part.raw))})')
    fields: dict[str, Any] = {"attachment_notes": notes}
    if images:
        fields["image_paths"] = images
    if others:
        fields["file_paths"] = others
    return fields


def _doing(t: msr._MCPTask) -> str:
    for ev in reversed(t.events[-20:]):
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        kind = ev.get("type")
        if kind == "status" and data.get("status"):
            text = str(data["status"])
            return {"sent": "Sent to the agent"}.get(text, text[:1].upper() + text[1:])
        if kind == "monitor" and data.get("tool_name"):
            return f"Using {data['tool_name']}"
        if kind == "thinking":
            return "Thinking"
    return "Sent to the agent"


def _made(t: msr._MCPTask) -> list[str]:
    """The saved/ files the task's tools made, in order."""
    from captain_claw.flight_deck import public_activity as activity

    out: list[str] = []
    for ev in t.events:
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        if ev.get("type") != "monitor":
            continue
        for path in activity.made_paths(str(data.get("tool_name") or ""), str(data.get("output") or "")):
            rel = activity.saved_rel(path)
            if rel and "saved/" + rel not in out:
                out.append("saved/" + rel)
    return out


class OwnerBackend(door.Backend):
    """Tasks for one of the owner's agents, on the MCP fleet's runner."""

    def __init__(self, user: dict, agent: dict, base: str):
        self.user, self.agent, self.base = user, agent, base
        self.key = f"user:{user.get('id') or ''}:{agent['slug']}"

    async def start(self, msg: w.InMessage, context: dict) -> Any:
        from captain_claw.flight_deck import agent_idle
        from captain_claw.flight_deck import server as S

        agent = self.agent
        text = w.text_of(msg.parts)
        raws = [p for p in msg.parts if p.kind == "raw"]
        if not text and not raws:
            raise w.A2AError("INVALID_PARAMS", "Write a message (or send files)")
        if len(raws) > MAX_FILES:
            raise w.A2AError("INVALID_PARAMS", f"At most {MAX_FILES} files in one message")
        if any(len(p.raw) > FILE_MAX_BYTES for p in raws):
            raise w.A2AError("INVALID_PARAMS", f"A file is at most {FILE_MAX_BYTES // (1024 * 1024)} MB")
        if not agent.get("port") or str(agent.get("status")) not in LIVE_STATES:
            raise door.Rejected(f"{agent.get('name')} isn't running (status: {agent.get('status')}).")
        host, port = str(agent.get("host") or "localhost"), int(agent["port"])
        auth = S._resolve_agent_auth(port)
        extra: dict = {}
        if raws:
            await agent_idle.wake_port(port, host)   # asleep for being idle: the files wake it
            extra = await _put_files(host, port, auth, raws)
        t = msr._MCPTask(id=uuid.uuid4().hex, user_id=str(self.user.get("id") or ""), port=port,
                         agent_name=str(agent.get("name") or ""), task=text or "See the attached files.")
        t.aio = asyncio.create_task(msr._run_agent_task(t, host, auth, msr._task_cap_seconds(),
                                                        kind=KIND, extra=extra))
        log.info("A2A task for an agent", agent=agent.get("slug"), files=len(raws))
        return t

    def snap(self, t: msr._MCPTask) -> door.Snap:
        try:
            changed = datetime.fromisoformat(t.updated_at).timestamp()
        except (TypeError, ValueError):
            changed = time.time()
        if t.status == "running":
            return door.Snap(w.WORKING, doing=_doing(t), changed=changed)
        files = [w.url_part(f"{self.base}{door_path(str(self.agent['slug']))}/files?path={quote(p, safe='')}",
                            PurePosixPath(p).name) for p in _made(t)]
        if t.status == "done":
            return door.Snap(w.COMPLETED, reply=t.result, files=files, changed=changed)
        if t.status == "cancelled":
            return door.Snap(w.CANCELED, changed=changed)
        return door.Snap(w.FAILED, error=t.error or "The task failed.", files=files, changed=changed)

    async def wait(self, t: msr._MCPTask, seconds: float) -> None:
        if t.aio is not None and not t.aio.done():
            await asyncio.wait({t.aio}, timeout=seconds)

    async def cancel(self, t: msr._MCPTask) -> bool:
        if t.aio is None or t.aio.done():
            return False
        t.aio.cancel()
        return True


@router.get(PATH, include_in_schema=False)
async def door_get(slug: str, request: Request) -> Response:
    return JSONResponse({"error": "use_post", "card": f"{_base(request)}{card_path(slug)}"},
                        status_code=405, headers={"Allow": "POST"})


@router.post(PATH)
async def endpoint(slug: str, request: Request, user: dict = Depends(get_mcp_user)) -> Response:
    agent = _agent(user, slug)
    body, bad = await door.read_body(request)
    if bad is not None:
        return bad
    return await door.handle(OwnerBackend(user, agent, _base(request)), body, request.headers)


@router.get(PATH + "/files")
async def file(slug: str, path: str, user: dict = Depends(get_mcp_user)) -> Response:
    """A file of the agent's (saved/, output/ or registered; the agent decides)."""
    import httpx

    from captain_claw.flight_deck import server as S
    from captain_claw.flight_deck.agent_link_http import mime_of

    agent = _agent(user, slug)
    if not agent.get("port"):
        raise HTTPException(404, "The agent isn't running")
    host, port = str(agent.get("host") or "localhost"), int(agent["port"])
    auth = S._resolve_agent_auth(port)
    params = {"path": path, **({"token": auth} if auth else {})}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.get(f"http://{host}:{port}/api/files/download", params=params)
    except httpx.HTTPError:
        raise HTTPException(502, "Couldn't reach the agent") from None
    if resp.status_code != 200:
        raise HTTPException(404, "No such file among the agent's files")
    name = PurePosixPath(path).name or "file"
    return Response(content=resp.content, media_type=mime_of(name),
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(name),
                             "Cache-Control": "no-store"})
