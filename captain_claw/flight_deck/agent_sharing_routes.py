"""Member-facing routes for chat-only shared agents (A1) — see ``agent_sharing``.

* ``GET /fd/shared-agents`` — the agents shared with me that still exist and
  are still their sharer's, with what a member gets on each (A2: process
  agents act with the member's own Google — after their opt-in —, deep memory
  and files during their turns; docker agents stay chat-only). Never an
  agent's token, port, host, pid or container id.
* ``PUT /fd/shared-agents/google`` — a member turns "Let this agent use my
  Google during my chats" on or off for one shared process agent.
* ``/fd/shared-agents/files*`` and ``/fd/shared-agents/datastore*`` (PR C,
  served by ``shared_workspace_routes``) — a member's view of a shared process
  agent's ``saved/`` commons and datastore: browse, view and download
  everything, upload into their own folder, delete their own files.
* ``WS /fd/agent-ws-shared?ref=&lane=&fd_token=`` — a member's chat socket.
  The browser names the agent by ref only; FD resolves it from its own records,
  connects to ``ws://localhost:{recorded port}/ws`` with the recorded token and a
  signed ``X-FD-Speaker`` assertion, waits for the agent to acknowledge the
  assertion (an agent too old to understand it would treat the member as its
  owner), then relays only the allowlisted member frames (``chat``, ``btw`` and
  the session settings size-capped, ``btw`` at most one a second). Membership,
  the sharer and the member's session are re-checked while the socket is open.
  Each member chat turn on a process agent carries a per-turn grant
  (``speaker_grants``) the agent uses to act as the member; it closes with the
  turn, on revocation, and shortly after the socket that sent the message.

Every rejection happens after ``accept()`` and is preceded by an ``fd_close``
frame, so the browser always sees why (a close before accept surfaces as 1006).
Never logs the agent's token, the assertion or the member's JWT.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import time
from collections.abc import Awaitable, Callable
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, WebSocket
from pydantic import BaseModel

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.flight_deck.archetypes import disclaimer_text
from captain_claw.flight_deck import (
    agent_apps,
    agent_idle,
    public_line,
    speaker_grants,
    tenant_profile,
    usage_quota,
    visitor_push,
)
from captain_claw.flight_deck.auth import (
    decode_access_token,
    get_current_user,
    get_db,
    is_public_guest,
)
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["agent-sharing"])

_NOT_ALLOWED = {"type": "error", "code": "not_allowed", "message": "Not available on a shared agent"}
_CHAT_OPTIONAL_TYPES = {"rewind_to": str, "no_next_steps": bool, "no_rephrase": bool}
_SPEAKER_NAME_MAX = 120  # = tenant_profile's name cap (the speaker block uses the same)
_SETTING_LABELS = {"session_name": "Session name", "session_description": "Session description",
                   "session_instructions": "Session instructions"}


def _email_local(email: str) -> str:
    return str(email or "").split("@")[0]


# ── Listing ───────────────────────────────────────────────────────────────


async def _google_connected(user_id: str) -> bool:
    """Has this user connected their own Google on this deck? (no network)"""
    try:
        from captain_claw.flight_deck import google_oauth_routes

        return bool(await google_oauth_routes.is_google_connected(user_id))
    except Exception:
        return False


async def _mine(db, uid: str) -> dict:
    """O1 — the caller's own shared agents: members and Google opt-ins per ref."""
    mine: dict[str, dict] = {}
    try:
        rows = await db.list_shares_for_owner(uid, sharing.AGENT_RESOURCE)
        everyone = await db.list_everyone_agent_refs(uid)
    except Exception as exc:
        log.warning("Could not list the caller's shared agents", error=type(exc).__name__)
        return mine
    google: dict[str, set[str]] = {}
    for row in rows:
        ref = str(row.get("resource_id") or "")
        grantee = str(row.get("grantee_id") or "")
        if not ref or not grantee:
            continue
        if row.get("via_public"):  # a public agent's code (public_agents)
            mine.setdefault(ref, {"members": 0, "google": 0})
            mine[ref]["guests"] = mine[ref].get("guests", 0) + 1
            continue
        if ref not in google:  # one read per agent, not one per member
            google[ref] = await speaker_grants.google_optins(db, ref, uid)
        entry = mine.setdefault(ref, {"members": 0, "google": 0})
        entry["members"] += 1
        if grantee in google[ref]:
            entry["google"] += 1
    # Shared with everyone on this deck, even before anyone else has an account.
    for ref in everyone:
        mine.setdefault(ref, {"members": 0, "google": 0})["everyone"] = True
    # Public (public_agents), even before its first code.
    try:
        from captain_claw.flight_deck import public_agents as pa

        for row in await db.list_public_agents(uid):
            if row.get("enabled"):
                entry = mine.setdefault(row["agent_ref"], {"members": 0, "google": 0})
                entry["public"] = {"slug": row["slug"], "paused": pa.closed(row)}
    except Exception as exc:
        log.warning("Could not list the caller's public agents", error=type(exc).__name__)
    return mine


@router.get("/fd/shared-agents")
async def list_shared_agents(user: dict = Depends(get_current_user)):
    """Agents other users shared with me, and what I get on each."""
    if not sharing.sharing_active():
        return {"enabled": False, "host_warning": "", "agents": []}
    db = get_db()
    uid = str(user["id"])
    rows = await db.list_shares_for_grantee(uid, sharing.AGENT_RESOURCE)
    google_connected = await _google_connected(uid)
    agents = []
    from captain_claw.flight_deck import server as _srv

    process_registry = _srv._load_process_registry() if rows else {}
    for row in rows:
        ref = str(row.get("resource_id") or "")
        owner_id = str(row.get("owner_id") or "")
        rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
        if rec is None or rec.owner != owner_id or sharing.check_shareable(rec, owner_id):
            continue
        email = str(row.get("owner_email") or "")
        process = rec.runtime == "process"
        agents.append({
            "agent_ref": ref,
            "runtime": rec.runtime,
            "slug": rec.slug,
            "name": rec.name,
            "description": rec.description,
            # What the deck shows under this agent's chat (legal and health archetypes).
            "disclaimer": disclaimer_text(str((process_registry.get(rec.slug) or {}).get("disclaimer") or ""))
            if process else "",
            "status": "running" if rec.running else "stopped",
            "owner_id": owner_id,
            "owner_name": str(row.get("owner_name") or "") or _email_local(email),
            "owner_email": email,
            "shared_at": str(row.get("created_at") or ""),
            "capabilities": {"google": process, "deep_memory": process, "files": process,
                             "datastore": process},
            "google_enabled": bool(process and await speaker_grants.google_opted_in(
                db, uid, ref, owner_id)),
            "google_connected": google_connected,
            # The owner's apps for the people it is shared with (agent_apps.py).
            "apps": await _member_apps(db, rec) if process else 0,
        })
    return {"enabled": True, "host_warning": sharing.HOST_TRUST_WARNING, "agents": agents,
            "mine": await _mine(db, uid),
            # The caller's own agents with switched-on apps (agent_ref → n), for
            # the owner's ⋯ → Apps: they use their apps like anyone else.
            "my_apps": await _my_apps(db, uid),
            # PR B: this deck serves /fd/context-packs* (absent = an older FD).
            "context_packs": True,
            # PR C: this deck serves /fd/shared-agents/files* and
            # /fd/shared-agents/datastore* (absent = an older FD: chat only).
            "member_workspace": True,
            # PR D: the owner's agent can look into members' use — the UI
            # shows the notice paragraphs (absent = an older FD).
            "shared_usage": True,
            # Public agents (FD_PUBLIC_AGENTS): the Share dialog's Public side
            # and the console page.
            "public_agents": _public_agents_on(),
            # Whether the caller may make agents public: admins, and the deck's
            # creators (creators.py); the Share dialog offers Public only then.
            "may_publish": await _may_publish(db, user)}


async def _may_publish(db, user: dict) -> bool:
    if not _public_agents_on():
        return False
    try:
        from captain_claw.flight_deck import creators

        return await creators.may_publish(db, user)
    except Exception as exc:
        log.warning("Could not tell whether the caller may publish", error=type(exc).__name__)
        return False


async def _my_apps(db, uid: str) -> dict[str, int]:
    try:
        return await db.count_live_agent_apps(uid)
    except Exception as exc:
        log.warning("Could not count the caller's apps", error=type(exc).__name__)
        return {}


async def _member_apps(db, rec) -> int:
    """How many of the agent's apps its members can open."""
    try:
        return sum(1 for a in await db.list_agent_apps(rec.ref) if agent_apps.open_for_members(a, rec.ref))
    except Exception as exc:
        log.warning("Could not count an agent's apps", error=type(exc).__name__)
        return 0


def _public_agents_on() -> bool:
    try:
        from captain_claw.flight_deck import public_agents

        return public_agents.public_active()
    except Exception:
        return False


class GoogleOptInBody(BaseModel):
    agent_ref: str
    enabled: bool


@router.put("/fd/shared-agents/google")
async def set_shared_agent_google(body: GoogleOptInBody,
                                  user: dict = Depends(get_current_user)) -> dict:
    """A member turns "Let this agent use my Google during my chats" on or off.
    Stored in the member's own settings with the agent's CURRENT owner, so the
    consent lapses if the agent changes hands. Turning it off needs no grant
    revocation: every grant-aware Google request re-reads it."""
    if not sharing.sharing_active():
        raise HTTPException(400, "Agent sharing is off on this Flight Deck")
    ref = body.agent_ref
    try:
        sharing.parse_ref(ref)
    except ValueError:
        raise HTTPException(400, "Invalid agent reference") from None
    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None or sharing.check_shareable(rec, rec.owner):
        raise HTTPException(404, "Agent not found")
    uid = str(user["id"])
    db = get_db()
    if uid == rec.owner or not await sharing.member_check(db, ref, rec.owner, uid, max_age=0):
        raise HTTPException(404, "This agent isn't shared with you")
    if rec.runtime != "process":
        raise HTTPException(400, "Google isn't available for this agent in shared chats")
    await speaker_grants.set_google_optin(db, uid, ref, rec.owner, body.enabled)
    # A revoke that landed between the check and the write cleared opt-ins
    # before this one was written: undo it so a later re-share starts off.
    if body.enabled and not await sharing.member_check(db, ref, rec.owner, uid, max_age=0):
        await speaker_grants.clear_google_optins(db, ref, uid)
        raise HTTPException(404, "This agent isn't shared with you")
    log.info("Shared-agent Google opt-in changed", agent=rec.slug, member=uid,
             enabled=bool(body.enabled))
    return {"agent_ref": ref, "google_enabled": body.enabled}


# ── Member socket ─────────────────────────────────────────────────────────


def _decode_jwt(token) -> dict | None:
    if not isinstance(token, str) or not token:
        return None
    try:
        payload = decode_access_token(token)
    except HTTPException:
        return None
    except Exception:
        return None
    return payload if str(payload.get("sub") or "") else None


def _jwt_exp(payload: dict) -> int:
    try:
        return int(payload.get("exp") or 0)
    except (TypeError, ValueError):
        return 0



CLOSE_REASON_MAX = 123  # bytes: a websocket close frame holds no more


def close_reason(text: str) -> str:
    """``text`` cut to fit a close frame (UTF-8, never mid-character); the
    ``fd_close`` frame before it carries all of it (an owner's pause message)."""
    raw = (text or "").encode()
    if len(raw) <= CLOSE_REASON_MAX:
        return text or ""
    return raw[: CLOSE_REASON_MAX - 3].decode(errors="ignore").rstrip() + "…"


class _MemberConn:
    """One member socket: the browser side, the upstream agent socket, and the
    single close path every rejection and revocation goes through."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.upstream = None
        self.closed = False
        self.done = asyncio.Event()
        # Set once the browser side is finished with: the close frame went out
        # (or the browser is gone). The handler doesn't return before it, so a
        # close started by another task (DELETE / leave / agent removal) can't
        # be cut short into an abrupt 1006 by the handler returning first.
        self.client_closed = asyncio.Event()
        # The code Flight Deck closed it with (None: the browser went away).
        self.close_code: int | None = None
        self._line_tail: asyncio.Task | None = None  # public_line.post's send chain
        self.jwt_exp = 0
        self.outstanding: set[str] = set()
        self.last_btw: float | None = None  # monotonic time the last `btw` went upstream
        # Set once the socket is registered (A2: the grant tuple of its turns).
        self.ref = self.sub = self.lane = self.conn_id = self.owner = self.runtime = self.slug = ""
        # A public agent's guest (public_agents): its own token type for
        # ``fd_auth``, what the agent calls them, the profile it gets, and the
        # extra re-check (code still active, agent still public, not paused).
        self.public = False
        self.reauth: Callable[[object], dict | None] = _decode_jwt
        self.speaker_name = ""
        self.profile: tuple[str, str] | None = None
        self.recheck: Callable[[], Awaitable[tuple[int, str] | None]] | None = None
        # The visitor's memory (visitor_memory): its prompt block, and whether
        # the agent takes changes to it while connected (``fd_speaker_notes``).
        self.notes = ""
        self.notes_live = False
        # The apps live for this person (agent_apps): whether the agent takes
        # them (``fd_speaker_apps``), for its chat's apps tool.
        self.apps_live = False
        # A visitor's notifications (visitor_push): whether this device list
        # has one for this page, whether the page is in front (its
        # ``fd_presence``), the turns that reached the agent, the reply of the
        # one under way, and the title a scheduled run gives it.
        self.push_on = False
        self.seen = True
        # A visitor's answers read aloud (public_voice.Reader): whether they ask
        # for it here, the reader while this page is the one reading, and the
        # answers it counted (a later reader on this socket counts on).
        self.wants_reading = False
        self.reader = None
        self.speech_answers = 0
        self.sent: set[str] = set()
        self.push_reply = ""
        self.push_title = ""
        # A visitor's AI agent driving this socket (public_agent_mcp: no browser
        # behind it): the name it gave, signed into the speaker assertion so
        # the agent records its messages as the agent's. "" for a person.
        self.via_agent = ""
        # A turn another of the visitor's agents asked for (visitor_agents):
        # its grants are marked so, and it gets no a2a tool — no asking on.
        self.via_peer = False
        # A visitor's check-in (public_checkins: Flight Deck asking, on the
        # agent's behalf, whether it has one short thing for them), signed into
        # the speaker assertion: the agent runs it apart from their chat. Its
        # one message is admitted against their limits but not counted.
        self.checkin = False

    async def send(self, frame: dict) -> None:
        await self.ws.send_text(json.dumps(frame))

    async def close(self, code: int, reason: str) -> None:
        """``fd_close`` then close, once; also drops the upstream socket."""
        if self.closed:
            return
        self.closed = True
        self.close_code = code
        self.stop_reading()
        try:
            try:
                await self.send({"type": "fd_close", "code": code, "reason": reason})
            except Exception:
                pass
            try:
                await self.ws.close(code=code, reason=close_reason(reason))
            except Exception:
                pass
        finally:
            self.client_closed.set()
            self.done.set()
        await self._close_upstream()

    async def wait_client_closed(self, timeout: float = 5.0) -> None:
        """Let a close another task started reach the browser first."""
        if not self.closed or self.client_closed.is_set():
            return
        try:
            await asyncio.wait_for(self.client_closed.wait(), timeout=timeout)
        except Exception:
            pass

    async def _close_upstream(self) -> None:
        up = self.upstream
        if up is not None:
            try:
                await up.close()
            except Exception:
                pass

    async def shutdown(self) -> None:
        """The browser went away: no frames to send, just drop the upstream."""
        self.browser_gone()
        await self._close_upstream()

    def stop_reading(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def browser_gone(self) -> None:
        """The browser went away: nothing more goes to it. The upstream stays
        for the socket's end (serve_member_socket), which keeps it to hear a
        visitor's reply end (visitor_push.may_watch)."""
        self.stop_reading()
        self.closed = True
        self.client_closed.set()
        self.done.set()


@router.websocket("/fd/agent-ws-shared")
async def agent_ws_shared(ws: WebSocket, ref: str = "", lane: str = "", fd_token: str = ""):
    """A member's chat socket to a shared agent. The browser never sends (or
    learns) the agent's token, host or port; any it sends are ignored."""
    await ws.accept()
    conn = _MemberConn(ws)

    if not sharing.sharing_active():
        await conn.close(4503, "Agent sharing is off on this Flight Deck")
        return
    payload = _decode_jwt(fd_token)
    if payload is None:
        await conn.close(4001, "Missing or invalid token")
        return
    sub = str(payload["sub"])
    db = get_db()
    try:
        user = await db.get_user_by_id(sub)
    except Exception:
        user = None
    if not user or is_public_guest(user):
        await conn.close(4001, "User not found")
        return
    conn.jwt_exp = _jwt_exp(payload)
    await serve_member_socket(conn, db, user, ref, lane)


async def serve_member_socket(conn: _MemberConn, db, user: dict, ref: str, lane: str) -> None:
    """A member socket whose caller is known (``user``, and ``conn.jwt_exp``
    from their token): the agent checks, registration and the relay, until
    it closes. The deck's members come through ``agent_ws_shared``; a public
    agent's guests through ``public_agent_routes`` with ``conn.public`` set."""
    sub = str(user["id"])
    try:
        sharing.parse_ref(ref)
    except ValueError:
        await conn.close(4400, "Invalid agent reference")
        return
    lane = (lane or "A").strip().upper()
    if lane not in sharing.MEMBER_LANES:
        await conn.close(4400, "Invalid lane")
        return

    rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
    if rec is None:
        await conn.close(4404, "Agent no longer exists")
        return
    reason = sharing.check_shareable(rec, rec.owner)
    if reason:
        await conn.close(4403, reason)
        return
    if sub == rec.owner:  # admins get no bypass either
        await conn.close(4400, "You own this agent — open it from your agents list")
        return
    if not await sharing.member_check(db, ref, rec.owner, sub):
        await conn.close(4403, "Access removed")
        return
    if not rec.running and rec.runtime == "process":
        # Asleep for being idle (agent_idle): a member opening it wakes it.
        if await agent_idle.wake(rec.slug):
            rec = await asyncio.to_thread(sharing.resolve_agent_record, ref) or rec
    if not rec.running or not rec.port:
        await conn.close(4409, "Agent is stopped")
        return
    # No await between the count and the registration: one event loop, so the
    # cap can't be raced.
    if sharing.live_conn_count(ref, sub) >= sharing.MAX_MEMBER_SOCKETS_PER_AGENT:
        await conn.close(4429, "Too many open connections to this agent")
        return
    conn_id = sharing.register_member_socket(ref, sub, lane, conn.close)
    conn.ref, conn.sub, conn.lane, conn.conn_id = ref, sub, lane, conn_id
    conn.owner, conn.runtime, conn.slug = rec.owner, rec.runtime, rec.slug
    if conn.public:
        await public_line.LINE.load(db)
    agent_apps.attach(conn)
    try:
        await _serve_member(conn, db, user, rec, ref, lane, conn_id)
    except Exception as exc:
        log.warning("Shared-agent socket failed", error=type(exc).__name__)
        await conn.close(4502, "Agent connection lost")
    finally:
        if conn.public:
            # A visitor whose browser went (or whose agent socket dropped) may
            # come back to their place; one Flight Deck closed on leaves it.
            public_line.LINE.conn_gone(conn, rejoin=conn.close_code in _LINE_REJOIN_CODES)
        sharing.unregister_member_socket(conn_id)
        agent_apps.detach(conn)
        # The grants of this socket's turns outlive it by ORPHAN_GRACE_S at most.
        speaker_grants.conn_dropped(conn_id)
        await conn.wait_client_closed()
        if visitor_push.may_watch(conn):
            _hear_reply_end(conn)  # takes the upstream; it ends with that reply
        await conn.shutdown()  # otherwise the upstream never outlives the member socket


async def _await_welcome(upstream) -> tuple[str, dict]:
    """The agent's first ``welcome`` (earlier frames are dropped, not relayed)."""
    while True:
        msg = await upstream.recv()
        text = msg if isinstance(msg, str) else bytes(msg).decode("utf-8", "replace")
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("type") == "welcome":
            return text, data


async def _owner_instructions(rec: sharing.AgentRecord) -> str:
    """The instructions the owner gave the agent here — its job, its rules and
    the lessons marked "always" — for a member's or visitor's turns. The agent
    otherwise has them only from a chat of the owner's since it last started,
    and idle sleep restarts it. '' when there are none or they can't be read."""
    from captain_claw.flight_deck import server as _srv

    try:
        key = rec.slug if rec.runtime == "process" else await asyncio.to_thread(sharing.deck_agent_id, rec)
        if not key:
            return ""
        kind = "process" if rec.runtime == "process" else "docker"
        text = (await _srv._owner_agent_instructions(rec.owner, kind)).get(key, "")
        return text if isinstance(text, str) else ""
    except Exception as exc:  # noqa: BLE001 — the conversation goes on without them
        log.info("Could not read the agent's instructions", agent=rec.slug, error=type(exc).__name__)
        return ""


async def _visitor_tools(db, rec: sharing.AgentRecord) -> list[str]:
    """The connected tools a public page's owner lets its visitors use, by
    the agent's names for them (plan §5.14); [] when none or unreadable.
    Flight Deck checks each call against the page as it is then anyway."""
    from captain_claw.flight_deck import public_agents as pa

    try:
        row = await db.get_public_agent(rec.ref)
    except Exception as exc:  # noqa: BLE001 — the conversation goes on without them
        log.info("Could not read the page's connected tools", agent=rec.slug,
                 error=type(exc).__name__)
        return []
    if row is None or row.get("owner_id") != rec.owner:
        return []
    return pa.connected_tool_names(row.get("connections"))


async def _powered_by(db) -> bool:
    """Whether the deck's visitor pages say "Powered by Captain" (Branding)."""
    from captain_claw.flight_deck import public_agents as pa

    return await pa.powered_by(db)


async def _serve_member(conn: _MemberConn, db, user: dict, rec: sharing.AgentRecord,
                        ref: str, lane: str, conn_id: str) -> None:
    import websockets
    from websockets.exceptions import ConnectionClosed

    from captain_claw.flight_deck import visitor_agents

    sub = str(user["id"])
    display = (conn.speaker_name or str(user.get("display_name") or "").strip()
               or _email_local(user.get("email", "")))
    # One line, bounded: display names have no length limit, and an oversized
    # name would push the X-FD-Speaker header past the agent's header limit.
    display = " ".join(display.split())[:_SPEAKER_NAME_MAX]
    owner_name = await tenant_profile.owner_name(db, rec.owner)
    # The visitor's other agents this one may ask (visitor_agents): a process
    # agent's (the ask needs the turn's grant), never on a turn one of them
    # asked for, nor a check-in.
    peers = (await visitor_agents.peers_of_guest(db, user, ref)
             if conn.public and not conn.via_peer and not conn.checkin and rec.runtime == "process"
             else [])
    header = sharing.sign_speaker_assertion(rec.web_auth, sharing.speaker_payload(
        speaker_id=sub, name=display, owner=rec.owner, owner_name=owner_name,
        ref=ref, lane=lane, conn=conn_id,
        kind=sharing.SPEAKER_KIND_PUBLIC if conn.public else "",
        via=sharing.SPEAKER_VIA_AGENT if (conn.public and conn.via_agent) else "",
        via_name=conn.via_agent if conn.public else "",
        tools=await _visitor_tools(db, rec) if conn.public else None,
        captain=conn.public and await _powered_by(db),
        checkin=conn.public and conn.checkin,
        peers=bool(peers)))
    expected_ack = sharing.speaker_ack_for(header)
    url = f"ws://localhost:{int(rec.port)}/ws?token={quote(rec.web_auth, safe='')}"

    if conn.closed:
        return
    try:
        upstream = await websockets.connect(
            url,
            additional_headers={sharing.SPEAKER_HEADER: header},
            max_size=4 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=10,
            open_timeout=10,
            proxy=None,  # always the local agent, never through an env proxy
        )
    except Exception as exc:
        log.info("Shared agent unreachable", agent=rec.slug, error=type(exc).__name__)
        await conn.close(4502, "Agent unreachable")
        return
    conn.upstream = upstream
    if conn.closed:  # revoked while connecting
        await conn._close_upstream()
        return

    # Ack gate: proof the agent understood X-FD-Speaker (an older one ignores it).
    try:
        welcome_text, welcome = await asyncio.wait_for(
            _await_welcome(upstream), timeout=sharing.ACK_TIMEOUT_S)
    except TimeoutError:
        await conn.close(4426, "This agent needs a restart before it can be shared")
        return
    except ConnectionClosed as exc:
        code = exc.rcvd.code if exc.rcvd is not None else None
        if code == 4429:
            await conn.close(4429, "This agent is at member capacity")
        else:
            await conn.close(4502, "The agent refused the connection")
        return
    ack = welcome.get("speaker_ack")
    if not isinstance(ack, str) or not hmac.compare_digest(
            ack.encode("utf-8"), expected_ack.encode("ascii")):
        await conn.close(4426, "This agent needs a restart before it can be shared")
        return
    if conn.closed:
        return

    await conn.ws.send_text(welcome_text)
    if conn.profile is not None:
        full, compact = conn.profile
    else:
        try:
            full, compact = await tenant_profile.compose_for_speaker(db, sub, rec.owner)
        except Exception as exc:
            log.warning("Could not compose the member profile", error=type(exc).__name__)
            full, compact = "", ""
    instructions = await _owner_instructions(rec)
    # A visitor's memory goes with its own frame, so it can change while they
    # chat; an agent from before that gets it once, inside the profile.
    conn.notes_live = welcome.get("speaker_notes") is True
    if conn.notes and not conn.notes_live:
        full = f"{full}\n\n{conn.notes}" if full else conn.notes
    if peers:
        block = visitor_agents.peers_block(peers)
        full = f"{full}\n\n{block}" if full else block
    try:
        await upstream.send(json.dumps(
            {"type": "fd_speaker_context", "profile_full": full, "profile_compact": compact,
             "instructions": instructions}))
        if conn.notes_live and conn.notes:
            await upstream.send(json.dumps({"type": "fd_speaker_notes", "text": conn.notes}))
    except ConnectionClosed:
        await conn.close(4502, "Agent connection lost")
        return
    # The apps live for this person, for the chat's apps tool (agent_apps).
    conn.apps_live = welcome.get("speaker_apps") is True
    await agent_apps.send_live(db, conn)
    if conn.public:
        # A visitor back on this lane takes back their place in the line (and
        # a message started from it now goes on this socket, after the context).
        conn.outstanding.update(public_line.LINE.conn_back(conn, busy=welcome.get("busy") is True))
        # Their place reaches the page before the agent's replay does: a replay
        # that ends with no place in sight hands the message back.
        tail = getattr(conn, "_line_tail", None)
        if tail is not None:
            await tail  # never raises (public_line.post)

    tasks = [
        asyncio.create_task(_client_to_agent(conn, db, rec, ref, sub)),
        asyncio.create_task(_agent_to_client(conn)),
        asyncio.create_task(_watchdog(conn, db, rec, ref, sub)),
    ]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for t in done:
        exc = None if t.cancelled() else t.exception()
        if exc is not None and not conn.closed:  # once closed, a failed send is expected
            log.warning("Shared-agent relay failed", error=type(exc).__name__)
            await conn.close(4502, "Agent connection lost")


async def _client_to_agent(conn: _MemberConn, db, rec: sharing.AgentRecord,
                           ref: str, sub: str) -> None:
    from websockets.exceptions import ConnectionClosed

    while not conn.closed:
        message = await conn.ws.receive()
        if message.get("type") == "websocket.disconnect":
            if visitor_push.may_watch(conn):
                conn.browser_gone()  # the socket's end keeps the upstream for the reply
            else:
                await conn.shutdown()
            return
        raw = message.get("text")
        if raw is None:
            raw = (message.get("bytes") or b"").decode("utf-8", "replace")
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            await conn.send({"type": "error", "code": "invalid", "message": "Malformed message"})
            continue
        ftype = data.get("type")
        if ftype == "fd_ping":  # the chat checking its socket; answered here, keeps nothing awake
            await conn.send({"type": "fd_pong"})
            continue
        if ftype == "fd_presence":  # the page in front or not (visitor_push); never forwarded
            visitor_push.set_seen(conn, data.get("seen"))
            continue
        if ftype == "fd_voice":  # a visitor's answers read aloud (public_voice); never forwarded
            if conn.public:
                from captain_claw.flight_deck import public_voice

                await public_voice.set_reading(conn, db, data)
            continue
        agent_idle.touch(rec.slug)  # a member at work keeps it up

        if ftype == "fd_auth":  # a rotated FD token; consumed here, never forwarded
            fresh = conn.reauth(data.get("fd_token"))
            if fresh is not None and str(fresh.get("sub")) == sub:
                conn.jwt_exp = _jwt_exp(fresh)
                await conn.send({"type": "fd_auth_ok", "exp": conn.jwt_exp})
            else:
                await conn.send({"type": "error", "code": "invalid",
                                 "message": "Token refused"})
            continue

        keys = sharing.MEMBER_FRAME_ALLOWLIST.get(ftype) if isinstance(ftype, str) else None
        if keys is None:
            await conn.send(dict(_NOT_ALLOWED))
            continue
        if not await sharing.member_check(db, ref, rec.owner, sub):
            sharing.invalidate_member_cache(ref, sub)
            speaker_grants.revoke(ref, sub)
            await conn.close(4403, "Access removed")
            return
        frame = {k: data[k] for k in keys if k in data}
        token = ""
        counted_on = ""  # the day a chat was counted on, given back if it can't go

        # The agent keeps every `btw` until its next turn ends and persists the
        # session settings into every prompt: both are bounded here, not forwarded
        # when over (no turn_end — neither starts a turn).
        refusal = (_btw_refusal(conn, frame) if ftype == "btw"
                   else _session_settings_refusal(frame) if ftype == "session_settings"
                   else None)
        if refusal is not None:
            await conn.send(refusal)
            continue
        if ftype == "cancel" and conn.public:
            # Stop leaves the line too (a running reply hears the cancel itself).
            public_line.LINE.leave(conn)

        if ftype == "chat":
            content = frame.get("content")
            if not isinstance(content, str) or len(content) > sharing.MAX_CHAT_CONTENT:
                await conn.send({"type": "error", "code": "invalid",
                                 "message": "Message must be text of at most "
                                            f"{sharing.MAX_CHAT_CONTENT:,} characters"})
                await conn.send({"type": "status", "status": "ready",
                                 "turn_end": secrets.token_hex(8)})
                continue
            if len(conn.outstanding) >= sharing.MAX_OUTSTANDING_TURNS_PER_CONN:
                await conn.send({"type": "error", "code": "busy",
                                 "message": "Wait for the current reply"})
                await conn.send({"type": "status", "status": "ready",
                                 "turn_end": secrets.token_hex(8)})
                continue
            # A public agent's visitor waits for a place among every public
            # agent's visitors (public_line), or among this agent's when only
            # it has a limit. A full line refuses before the message is counted.
            # Not a turn another of the visitor's agents asked for
            # (visitor_agents): it is part of that agent's reply, which holds
            # the visitor's place and waits idle for it, so in the line it
            # would wait for itself. One ask per code at a time, one hop.
            in_line = (conn.public and not conn.via_peer and public_line.LINE.on_for(ref)
                       and public_line.needs_place(content))
            if in_line and public_line.LINE.full():
                await conn.send({"type": "error", "code": public_line.FULL_CODE,
                                 "message": public_line.FULL_MESSAGE})
                await conn.send({"type": "status", "status": "ready",
                                 "turn_end": secrets.token_hex(8)})
                continue
            # The member's own plan allowance for today, not the owner's —
            # unless the agent runs on the owner's own API keys (they pay). A
            # visitor's check-in is held to the same limits but counts no
            # message: one is counted only when a check-in goes out to them.
            if conn.public and conn.checkin:
                allowed, quota = await usage_quota.admit_checkin(sub, agent_owner=rec.owner,
                                                                 agent_ref=rec.ref)
            else:
                allowed, quota = await usage_quota.admit_message(sub, content, agent_owner=rec.owner,
                                                                 agent_ref=rec.ref)
            if not allowed:
                # The refusal's wording comes from the full status (a guest's
                # says "for this code"); a visitor then sees only their allowances.
                refusal = usage_quota.refusal_frame(quota)
                if conn.public:
                    refusal["quota"] = usage_quota.guest_view(quota)
                await conn.send(refusal)
                await conn.send({"type": "status", "status": "ready",
                                 "turn_end": secrets.token_hex(8)})
                continue
            checkin = conn.public and conn.checkin
            # The day it was counted on (a check-in counted nothing to give back).
            counted_on = "" if checkin else str((quota or {}).get("day") or "")
            if conn.public:  # a visitor sees their allowances, nothing of the owner's
                quota = usage_quota.guest_view(quota)
            if quota is not None:
                await conn.send({"type": "fd_quota", "quota": quota})
            # The optional chat keys keep only the types the wire contract gives them.
            for key, kind in _CHAT_OPTIONAL_TYPES.items():
                if key in frame and not isinstance(frame[key], kind):
                    frame.pop(key)
            tid = secrets.token_hex(8)
            frame["_fd_turn"] = tid
            conn.outstanding.add(tid)
            if in_line:
                entry = public_line.LINE.enter(conn, ref=ref, sub=sub, lane=conn.lane,
                                               tid=tid, text=content)
                if entry.state != "running" and checkin:
                    # A check-in never waits ahead of anyone: another time.
                    public_line.LINE.finished(tid)
                    conn.outstanding.discard(tid)
                    await conn.send({"type": "error", "code": public_line.FULL_CODE,
                                     "message": public_line.FULL_MESSAGE})
                    await conn.send({"type": "status", "status": "ready", "turn_end": tid})
                    continue
                if entry.state != "running":  # it waits: sent when its place comes
                    _send_when_placed(entry, frame, rec, ref, sub, counted_on)
                    continue
            token = _mint_grant(conn, frame, rec, ref, sub, content)

        try:
            await conn.upstream.send(json.dumps(frame))
            if "_fd_turn" in frame:
                conn.sent.add(frame["_fd_turn"])
        except ConnectionClosed:
            if token:
                speaker_grants.end_turn(ref, sub, conn.lane, frame["_fd_turn"])
            if "_fd_turn" in frame:  # its place in the line goes to the next visitor
                public_line.LINE.finished(frame["_fd_turn"])
                conn.outstanding.discard(frame["_fd_turn"])
            if counted_on:  # it never reached the agent: the page sends it again
                await usage_quota.give_back_message(sub, counted_on)
            return  # the agent→client side reports the lost connection
        except Exception:
            if token:
                speaker_grants.end_turn(ref, sub, conn.lane, frame["_fd_turn"])
            if "_fd_turn" in frame:
                public_line.LINE.finished(frame["_fd_turn"])
            raise


def _mint_grant(conn: _MemberConn, frame: dict, rec: sharing.AgentRecord,
                ref: str, sub: str, content: str) -> str:
    """A2: a member turn on a process agent may act as the member (their
    Google after opt-in, deep memory, files) through this per-turn grant, put
    on ``frame``. Not for slash commands, empty messages or docker agents.
    A revocation landing during member_check either closed the conn or bumped
    the membership generation, so a grant minted anyway is refused (and
    revoked) on its first use. Returns the grant, or ""."""
    stripped = content.strip()
    if rec.runtime != "process" or not stripped or stripped.startswith("/") or conn.closed:
        return ""
    token = speaker_grants.mint(agent_ref=ref, owner=rec.owner, speaker=sub,
                                lane=conn.lane, turn=frame["_fd_turn"], conn_id=conn.conn_id,
                                public=conn.public, peer=conn.via_peer)
    if token:
        frame[speaker_grants.CHAT_GRANT_FIELD] = token
    return token or ""


# Close codes a visitor may come back from to their place in the line: their
# browser went (None) or the agent's socket dropped (4502). Any other close is
# Flight Deck ending the visit (revoked, paused, expired, the agent gone).
_LINE_REJOIN_CODES = frozenset({None, 4502})
# The waits in the line (public_line), kept until they end.
_PLACED: set[asyncio.Task] = set()


def _send_when_placed(entry: public_line.Entry, frame: dict, rec: sharing.AgentRecord,
                      ref: str, sub: str, counted_on: str) -> None:
    """A visitor's message waits in the line: it goes to the agent when its
    place comes, on whichever socket the visitor has open on that lane then
    (it may have dropped and come back). One that never goes gives the
    message back to the visitor's allowance for the day."""
    task = asyncio.create_task(_wait_and_send(entry, frame, rec, ref, sub, counted_on))
    _PLACED.add(task)
    task.add_done_callback(_PLACED.discard)


async def _wait_and_send(entry: public_line.Entry, frame: dict, rec: sharing.AgentRecord,
                         ref: str, sub: str, counted_on: str) -> None:
    tid = frame["_fd_turn"]
    outcome = await entry.outcome
    conn = entry.conn
    if outcome == "started":
        if conn is not None and not conn.closed and conn.upstream is not None:
            token = _mint_grant(conn, frame, rec, ref, sub, str(frame.get("content") or ""))
            try:
                await conn.upstream.send(json.dumps(frame))
                conn.sent.add(tid)
                return
            except Exception:  # the relay reports the lost connection itself
                if token:
                    speaker_grants.end_turn(ref, sub, conn.lane, tid)
        public_line.LINE.finished(tid)  # its socket went before it could go
    elif conn is not None and not conn.closed:
        # Left the line (Stop): the visitor's chat ends its turn as for any other.
        conn.outstanding.discard(tid)
        public_line.post(conn, {"type": public_line.FRAME, "state": "left", "reason": outcome})
        public_line.post(conn, {"type": "status", "status": "ready", "turn_end": tid})
    if conn is not None:
        conn.outstanding.discard(tid)
    await usage_quota.give_back_message(sub, counted_on)


def _btw_refusal(conn: _MemberConn, frame: dict) -> dict | None:
    """Why this ``btw`` isn't forwarded (an error frame), else None. A forwarded
    one starts this socket's one-second window."""
    content = frame.get("content")
    if not isinstance(content, str) or len(content) > sharing.MAX_CHAT_CONTENT:
        return {"type": "error", "code": "invalid",
                "message": f"A note must be text of at most {sharing.MAX_CHAT_CONTENT:,} characters"}
    now = time.monotonic()
    if conn.last_btw is not None and now - conn.last_btw < sharing.BTW_MIN_INTERVAL_S:
        return {"type": "error", "code": "busy", "message": "One note a second — try again"}
    conn.last_btw = now
    return None


def _session_settings_refusal(frame: dict) -> dict | None:
    """Why these session settings aren't forwarded (an error frame), else None.
    A non-string field is dropped (the agent ignores those anyway)."""
    for key, cap in sharing.SESSION_SETTING_MAX.items():
        if key not in frame:
            continue
        if not isinstance(frame[key], str):
            frame.pop(key)
        elif len(frame[key]) > cap:
            return {"type": "error", "code": "invalid",
                    "message": f"{_SETTING_LABELS[key]} must be at most {cap:,} characters"}
    return None


async def _agent_to_client(conn: _MemberConn) -> None:
    from websockets.exceptions import ConnectionClosed

    from captain_claw.flight_deck import anonymize_chat

    # The member's privacy gate, whole chat: real values from THEIR vault.
    restorer = anonymize_chat.ChatRestorer(conn.sub, agent=conn.slug)
    try:
        async for msg in conn.upstream:
            agent_idle.touch(conn.slug)
            text = msg if isinstance(msg, str) else bytes(msg).decode("utf-8", "replace")
            text = await restorer.frame(text)
            visitor_push.note(conn, text)  # before the turn's end is forgotten below
            if conn.reader is not None:
                conn.reader.frame(text)  # read aloud as it streams (public_voice)
            if '"turn_end"' in text:
                try:
                    data = json.loads(text)
                except ValueError:
                    data = None
                tid = data.get("turn_end") if isinstance(data, dict) else None
                if isinstance(tid, str):
                    conn.outstanding.discard(tid)
                    speaker_grants.end_turn(conn.ref, conn.sub, conn.lane, tid)
                    if conn.public:  # a visitor's reply is over: the next in line starts
                        public_line.LINE.finished(tid)
            try:
                await conn.ws.send_text(text)
            except Exception:  # the browser is gone
                if visitor_push.may_watch(conn):
                    conn.browser_gone()  # the socket's end keeps the upstream for the reply
                else:
                    await conn.shutdown()
                return
    except ConnectionClosed:
        pass
    await conn.close(4502, "Agent connection lost")


# Agent sockets kept after a visitor's page went, until their reply ends.
_HEARING: set[asyncio.Task] = set()


def _hear_reply_end(conn: _MemberConn) -> None:
    """A visitor's page went while the agent was answering them
    (visitor_push.may_watch): its agent socket stays, sending nothing, until
    that reply ends — so a notification can say it's in — or WATCH_MAX_S.
    The visit's other ends (grants, the line, the registration) went as for
    any socket."""
    upstream, conn.upstream = conn.upstream, None
    task = asyncio.create_task(_listen_out(conn, upstream))
    _HEARING.add(task)
    task.add_done_callback(_HEARING.discard)


async def _listen_out(conn: _MemberConn, upstream) -> None:
    from captain_claw.flight_deck import anonymize_chat

    restorer = anonymize_chat.ChatRestorer(conn.sub, agent=conn.slug)

    async def listen() -> None:
        async for msg in upstream:
            agent_idle.touch(conn.slug)  # the agent at work on the visitor's reply
            text = msg if isinstance(msg, str) else bytes(msg).decode("utf-8", "replace")
            if '"chat_message"' not in text and '"turn_end"' not in text:
                continue
            text = await restorer.frame(text)
            visitor_push.note(conn, text)
            tid = visitor_push.turn_end_of(text)
            if tid:
                conn.outstanding.discard(tid)
            if not conn.sent & conn.outstanding:
                return

    with visitor_push.watching(conn.sub):
        try:
            await asyncio.wait_for(listen(), timeout=visitor_push.WATCH_MAX_S)
        except Exception:  # noqa: BLE001 — timed out, or the agent's socket went
            pass
        finally:
            try:
                await upstream.close()
            except Exception:  # noqa: BLE001
                pass


async def _watchdog(conn: _MemberConn, db, rec: sharing.AgentRecord, ref: str, sub: str) -> None:
    """Re-check the member's session, the agent and the membership every
    ``RECHECK_INTERVAL_S`` (revocations that didn't go through the share
    routes: a deleted user, an owner change, a direct DB edit, JWT expiry)."""
    while not conn.closed:
        try:
            await asyncio.wait_for(conn.done.wait(), timeout=sharing.RECHECK_INTERVAL_S)
            return
        except TimeoutError:
            pass
        if time.time() > conn.jwt_exp + sharing.JWT_GRACE_S:
            await conn.close(4001, "Session expired")
            return
        try:
            current = await asyncio.to_thread(sharing.resolve_agent_record, ref, strict=True)
        except sharing.RecordUnavailable:
            continue  # a failed read isn't a removed agent: check again next tick
        if current is None:
            await _forget_agent_grants(db, ref)
            await conn.close(4404, "Agent no longer exists")
            return
        if current.owner != rec.owner or sharing.check_shareable(current, rec.owner):
            sharing.invalidate_member_cache(ref)
            if current.owner != rec.owner:  # the members consented for the old owner
                await _forget_agent_grants(db, ref)
            else:
                speaker_grants.revoke(ref)
            await conn.close(4403, "Access removed")
            return
        if not await sharing.member_check(db, ref, rec.owner, sub, max_age=0):
            sharing.invalidate_member_cache(ref, sub)
            speaker_grants.revoke(ref, sub)
            await conn.close(4403, "Access removed")
            return
        if conn.recheck is not None:
            try:
                closing = await conn.recheck()
            except Exception as exc:
                log.warning("Public guest re-check failed", error=type(exc).__name__)
                continue  # can't tell right now: check again next tick
            if closing is not None:
                speaker_grants.revoke(ref, sub)
                await conn.close(*closing)
                return


async def _forget_agent_grants(db, ref: str) -> None:
    """The agent is gone or changed hands: close every member's grants on it,
    drop their Google opt-ins (given for the old owner) and every context pack
    on it (published for the old owner's agent; alias reservations too), then
    rewrite its shared-context files. Never raises."""
    speaker_grants.revoke(ref)
    try:
        await speaker_grants.clear_google_optins(db, ref)
    except Exception as exc:
        log.warning("Could not clear a shared agent's Google opt-ins", error=type(exc).__name__)
    try:
        from captain_claw.flight_deck import context_packs

        await db.delete_context_packs_for_agent(ref)
        await context_packs.refresh_agent(db, ref)
    except Exception as exc:
        log.warning("Could not drop a shared agent's context packs", error=type(exc).__name__)
