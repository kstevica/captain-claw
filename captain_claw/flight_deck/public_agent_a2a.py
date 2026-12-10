"""Public agents over A2A: other AI agents as visitors, by the Agent2Agent
protocol (the MCP door's twin, ``public_agent_mcp``).

* ``GET /a/<slug>/.well-known/agent-card.json`` (also ``…/agent.json`` and
  ``/a/<slug>/agent-card.json``): the page's Agent Card — its name, what it
  does, its starters as examples, how to sign in. Anyone may read it while
  the page is public and its owner has **AI agents can connect** on.
* ``POST /a/<slug>/a2a``: the A2A door (JSON-RPC, v1.0 and v0.3; see
  ``a2a_door``). Every call signs in as the MCP door's do — the page's access
  code as a bearer key, or an OAuth token for scope ``public:<slug>`` — and
  passes the same checks (``public_agent_mcp.caller_of``).

A message is one ask of the MCP door: the same visitor, the same one turn at
a time per code (an A2A turn and an MCP turn of one code wait for each
other), the same gap, hourly and daily limits, the same three chats. A
context is one of the chats: a new one continues chat A unless the message's
metadata says ``{"chat": "B"}`` (or C), and ``{"new": true}`` starts that chat
afresh. Files come in as raw parts (the page's file types, 5 at most) and go
out as links that work for 15 minutes. A turn can't be cancelled.
"""

from __future__ import annotations

import base64
import mimetypes
import time
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from captain_claw import __version__
from captain_claw.flight_deck import a2a_door as door
from captain_claw.flight_deck import a2a_wire as w
from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck import public_agent_mcp as pam
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import shared_workspace as sw
from captain_claw.flight_deck.auth import get_db
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["public-agents-a2a"])

PATH = "/a/{slug}/a2a"
CARD_PATHS = ("/a/{slug}" + w.CARD_PATH, "/a/{slug}" + w.LEGACY_CARD_PATH, "/a/{slug}/agent-card.json")
PROVIDER = "Captain"
AGENT_NAME = "AI agent (A2A)"   # what the owner's console calls a caller that gave no name
MAX_EXAMPLES = 5


def door_path(slug: str) -> str:
    return PATH.format(slug=slug)


def card_path(slug: str) -> str:
    return CARD_PATHS[0].format(slug=slug)


# ── The card ──────────────────────────────────────────────────────────────


def _input_modes(takes_files: bool) -> list[str]:
    modes = ["text/plain", "application/json"]
    if takes_files:
        for ext in sw.MEMBER_UPLOAD_EXTENSIONS:
            kind = mimetypes.guess_type("x" + ext)[0]
            if kind and kind not in modes:
                modes.append(kind)
    return modes


def build_card(base: str, row: dict, rec: sharing.AgentRecord, picture: dict | None,
               shape: str = "both") -> dict:
    """The page's Agent Card: what its visitors' page says, never its owner."""
    view = pa.page_view(row, rec, picture=picture)
    slug, title = view["slug"], view["title"]
    about = view["tagline"] or view["welcome"] or f"{title}, a public AI agent."
    takes_files = bool(view["files"])
    how = ("Sign in with this page's access code (a visitor's, or one made for an AI agent) as a bearer "
           "token, or by OAuth. One message at a time per code; each counts toward that code's daily "
           "allowance. A context is one of the visitor's three chats: message metadata "
           '{"chat": "B"} picks chat B (A is the default) and {"new": true} starts it afresh.'
           + (" Files go in as raw parts." if takes_files else ""))
    skill = w.Skill(id="chat", name=f"Chat with {title}", description=f"{about}\n\n{how}",
                    tags=["chat", "assistant", "public"],
                    examples=[str(s) for s in view["starters"][:MAX_EXAMPLES] if str(s).strip()])
    schemes = [
        w.Scheme(name="code", kind="bearer", bearer_format="access code",
                 description="This page's access code, sent as a bearer token."),
        # The address names this door as the sign-in's resource (RFC 8707):
        # a sign-in that names none is the owner's, never a page's.
        w.Scheme(name="oauth", kind="oauth2",
                 authorization_url=f"{base}/authorize?resource={quote(base + door_path(slug), safe='')}",
                 token_url=f"{base}/token", scopes={pam.scope_of(slug): f"Visit {title} as one of its visitors"},
                 metadata_url=f"{base}/.well-known/oauth-authorization-server",
                 description="Sign in with this page's access code through Captain's sign-in page."),
    ]
    image = (picture or {}).get("image")
    return w.card(
        name=title, description=about, url=f"{base}{door_path(slug)}", version=__version__,
        skills=[skill], schemes=schemes, provider={"organization": PROVIDER, "url": base},
        documentation_url=f"{base}/a/{slug}", icon_url=f"{base}{image}" if image else "",
        input_modes=_input_modes(takes_files), output_modes=["text/plain", "text/markdown"],
        shape=shape)


async def _card(slug: str, request: Request) -> Response:
    if not pa.public_active():
        return JSONResponse({"error": "off", "error_description": pam.OFF_MESSAGE}, status_code=404)
    db = get_db()
    try:
        row, rec = await pa.resolve_public(db, slug)
    except pa.GuestRefused as exc:
        return JSONResponse({"error": exc.code, "error_description": exc.reason}, status_code=exc.status,
                            headers={"Cache-Control": "no-store"})
    if not pa.load_agents(row.get("agents"))["on"]:
        return JSONResponse({"error": "agents_off", "error_description": pam.AGENTS_OFF_MESSAGE},
                            status_code=404, headers={"Cache-Control": "no-store"})
    picture = await pa.agent_picture(db, row, rec)
    card = build_card(pam._base(request), row, rec, picture, w.card_shape(request.headers, request.query_params))
    return door.card_response(card, request)


for _path in CARD_PATHS:
    router.add_api_route(_path, _card, methods=["GET"], include_in_schema=False)


# ── The door ──────────────────────────────────────────────────────────────


class PublicBackend(door.Backend):
    """A visitor's turns, on the MCP door's socket driver."""

    def __init__(self, caller: pam.Caller, base: str):
        self.caller = caller
        self.base = base
        self.key = f"code:{caller.code_id}:{caller.slug}"

    def new_context(self, msg: w.InMessage) -> dict:
        chat = str(msg.metadata.get("chat") or "A").strip().upper()
        if chat not in sharing.MEMBER_LANES:
            raise w.A2AError("INVALID_PARAMS", "metadata.chat is A, B or C")
        return {"chat": chat}

    async def start(self, msg: w.InMessage, context: dict) -> Any:
        caller = self.caller
        chat = context.get("chat") or "A"
        text = w.text_of(msg.parts)
        raws = [p for p in msg.parts if p.kind == "raw"]
        if not text and not raws:
            raise w.A2AError("INVALID_PARAMS", "Write a message (or send files)")
        if len(text) > pam.MESSAGE_MAX:
            raise w.A2AError("INVALID_PARAMS", f"A message is at most {pam.MESSAGE_MAX:,} characters")
        try:
            files = pam._files_in([{"name": w.extension_for(p, i), "content_base64": _b64(p.raw)}
                                   for i, p in enumerate(raws)]) if raws else []
        except pam.ToolError as exc:
            raise w.A2AError("CONTENT_TYPE_NOT_SUPPORTED", str(exc)) from None
        if files and caller.rec.runtime != "process":
            raise w.A2AError("CONTENT_TYPE_NOT_SUPPORTED", "This agent takes no files")
        try:
            pam._admit(caller)
        except pam.ToolError as exc:
            raise door.Rejected(str(exc)) from None
        cid = caller.code_id
        pam._STARTING.add(cid)
        try:
            try:
                attached = [(name, await pam._upload(caller, chat, name, blob)) for name, blob in files]
            except (HTTPException, pam.ToolError) as exc:
                pam._unadmit(cid)
                detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                if isinstance(detail, dict):
                    detail = detail.get("message") or ""
                raise door.Rejected(f"Couldn't send the files: {detail}") from None
            except BaseException:
                pam._unadmit(cid)
                raise
            lines = [text] if text else []
            if attached:
                lines += [""] + [f"[Attached file: {name} → saved/{fid}]" for name, fid in attached]
            new = msg.metadata.get("new") is True and not context.get("started")
            turn = pam._start(caller, chat, "\n".join(lines).strip(), new)
            context["started"] = True
        finally:
            pam._STARTING.discard(cid)
        log.info("A visitor's agent asked over A2A", agent=caller.rec.slug, files=len(attached))
        return turn

    def snap(self, turn: Any) -> door.Snap:
        now = time.time()
        if turn.status == "working":
            return door.Snap(w.WORKING, doing=turn.doing, changed=now)
        changed = now - max(0.0, time.monotonic() - turn.ended)   # the turn's clock is monotonic
        files = [w.url_part(link["download"], link["name"])
                 for link in pam._links(self.caller, self.base, list(turn.files))]
        if turn.status == "done":
            return door.Snap(w.COMPLETED, reply=turn.reply, files=files, changed=changed)
        return door.Snap(w.FAILED, reply=turn.reply, files=files, error=turn.error or "The turn failed.",
                         changed=changed)

    async def wait(self, turn: Any, seconds: float) -> None:
        await pam._wait(turn, seconds)


def _b64(blob: bytes) -> str:
    return base64.b64encode(blob).decode()


def _refused(request: Request, slug: str, r: pam.Refused) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if r.status == 401:
        meta = f"{pam._base(request)}/.well-known/oauth-protected-resource{door_path(slug)}"
        headers["WWW-Authenticate"] = f'Bearer resource_metadata="{meta}"'
    return JSONResponse({"error": r.code, "error_description": r.message}, status_code=r.status,
                        headers=headers)


@router.get(PATH, include_in_schema=False)
async def door_get(slug: str, request: Request) -> Response:
    """A browser or a client that GETs the door: where the card is."""
    return JSONResponse({"error": "use_post", "card": f"{pam._base(request)}{card_path(slug)}"},
                        status_code=405, headers={"Allow": "POST"})


@router.post(PATH)
async def endpoint(slug: str, request: Request) -> Response:
    try:
        caller = await pam.caller_of(request, slug)
    except pam.Refused as r:
        return _refused(request, slug, r)
    body, bad = await door.read_body(request)
    if bad is not None:
        return bad
    caller.client = caller.oauth_client or AGENT_NAME
    try:
        await get_db().touch_public_code(caller.code_id)
    except Exception:  # noqa: BLE001
        pass
    return await door.handle(PublicBackend(caller, pam._base(request)), body, request.headers)
