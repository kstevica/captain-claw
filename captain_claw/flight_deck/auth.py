"""JWT authentication for Flight Deck."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, WebSocket, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from captain_claw.flight_deck import serving_deck

if TYPE_CHECKING:
    from captain_claw.flight_deck.db import FlightDeckDB

# ── Configuration ────────────────────────────────────────────────────

ACCESS_TOKEN_TTL = timedelta(minutes=15)
REFRESH_TOKEN_TTL = timedelta(days=7)
ALGORITHM = "HS256"
REFRESH_COOKIE = "fd_refresh"

# OAuth 2.1 for the inbound MCP server (claude.ai custom connectors).
MCP_ACCESS_TTL = timedelta(hours=1)      # mcp-purpose access token
OAUTH_REQUEST_TTL = timedelta(minutes=10)  # signed authorize-request blob
OAUTH_CODE_TTL = timedelta(seconds=60)   # single-use authorization code

_jwt_secret: str = ""


def get_jwt_secret() -> str:
    global _jwt_secret
    if not _jwt_secret:
        _jwt_secret = os.environ.get("FD_JWT_SECRET", "")
        if not _jwt_secret:
            _jwt_secret = secrets.token_hex(32)
    return _jwt_secret


# ── Password hashing ────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


# bcrypt is slow on purpose (about 0.25 s a hash). Async callers use these, so
# the hashing runs in a worker thread and every other request on the deck
# keeps moving while someone signs up or signs in.

async def hash_password_async(password: str) -> str:
    return await asyncio.to_thread(hash_password, password)


async def verify_password_async(password: str, hashed: str) -> bool:
    return await asyncio.to_thread(verify_password, password, hashed)


# ── Token helpers ────────────────────────────────────────────────────

def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_access_token(user_id: str, role: str = "user") -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "role": role,
        "iat": now,
        "exp": now + ACCESS_TOKEN_TTL,
        "type": "access",
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=ALGORITHM)


def create_refresh_token() -> str:
    return secrets.token_urlsafe(48)


def decode_access_token(token: str) -> dict:
    """Decode and validate an access token. Raises on failure."""
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    if payload.get("type") != "access":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type")
    return payload


# ── Public-agent guest tokens (public_agents.py) ─────────────────────
# A visitor holding a public agent's code gets a token of its own type: every
# route that takes a deck session (decode_access_token: type "access") refuses
# it, and the public routes take nothing else. It names the guest, the agent,
# the code and the page, so a token for one public agent opens no other.

PUBLIC_TOKEN_TTL = timedelta(minutes=15)


def create_public_token(guest_id: str, agent_ref: str, code_id: str, slug: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {"sub": guest_id, "type": "public", "ref": agent_ref, "cid": code_id,
               "slug": slug, "iat": now, "exp": now + PUBLIC_TOKEN_TTL}
    return jwt.encode(payload, get_jwt_secret(), algorithm=ALGORITHM)


def decode_public_token(token: str) -> dict | None:
    """A guest token's claims, or None (invalid, expired or another type)."""
    if not isinstance(token, str) or not token:
        return None
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[ALGORITHM])
    except jwt.InvalidTokenError:
        return None
    if payload.get("type") != "public":
        return None
    if not all(isinstance(payload.get(k), str) and payload.get(k)
               for k in ("sub", "ref", "cid", "slug")):
        return None
    return payload


# ── OAuth 2.1 / MCP tokens ───────────────────────────────────────────
# Same HS256 secret as the session JWT, but a distinct ``type`` so an
# mcp-purpose token can never be replayed as a dashboard session (and vice
# versa) — decode_access_token above rejects anything whose type != "access".

def new_oauth_client_id() -> str:
    return "cc_oc_" + secrets.token_hex(16)


def new_oauth_code() -> str:
    return "cc_ac_" + secrets.token_urlsafe(24)


def new_oauth_refresh() -> str:
    return "cc_rt_" + secrets.token_urlsafe(24)


def create_mcp_access_token(user_id: str, client_id: str, scope: str = "mcp") -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id, "type": "mcp", "client_id": client_id, "scope": scope,
        "iat": now, "exp": now + MCP_ACCESS_TTL,
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=ALGORITHM)


def decode_mcp_access_token(token: str) -> dict | None:
    """Decode an mcp-purpose access token, or None if invalid/wrong type."""
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[ALGORITHM])
    except jwt.InvalidTokenError:
        return None
    return payload if payload.get("type") == "mcp" else None


def make_oauth_request(params: dict) -> str:
    """Sign the validated /authorize params into a short-lived blob carried
    through the consent page (so POST /authorize can trust them)."""
    now = datetime.now(timezone.utc)
    payload = {**params, "type": "oauth_request", "iat": now, "exp": now + OAUTH_REQUEST_TTL}
    return jwt.encode(payload, get_jwt_secret(), algorithm=ALGORITHM)


def decode_oauth_request(blob: str) -> dict | None:
    try:
        payload = jwt.decode(blob, get_jwt_secret(), algorithms=[ALGORITHM])
    except jwt.InvalidTokenError:
        return None
    return payload if payload.get("type") == "oauth_request" else None


# ── FastAPI dependencies ─────────────────────────────────────────────

_bearer_scheme = HTTPBearer(auto_error=False)

# Global reference to DB — set by server.py on startup
_db: FlightDeckDB | None = None


def set_auth_db(db: FlightDeckDB) -> None:
    global _db
    _db = db


def get_db() -> FlightDeckDB:
    assert _db is not None, "Flight Deck DB not initialized"
    return _db


def is_public_guest(user: dict | None) -> bool:
    """A public agent's guest (public_agents.py): the users row behind one
    code. Never a person on the deck: no deck session, key or act-as names it."""
    if not user:
        return False
    meta = user.get("metadata")
    if isinstance(meta, str):
        try:
            import json

            meta = json.loads(meta or "{}")
        except ValueError:
            return False
    return isinstance(meta, dict) and isinstance(meta.get("public"), dict)


def _person(user: dict | None) -> dict | None:
    """*user*, or None for a served agent's user (serving_deck.py) or a public
    agent's guest: they never sign in, so no token, key or session names them."""
    if serving_deck.is_serving_user(user) or is_public_guest(user):
        return None
    return user


def _fd_auth_enabled() -> bool:
    """Whether Flight Deck JWT auth is enforced (mirrors server.AUTH_ENABLED)."""
    return os.environ.get("FD_AUTH_ENABLED", "true").lower() in ("true", "1", "yes")


_LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


def _fd_desktop_deck() -> bool:
    """The desktop app's own deck: sign-in off, started by the Electron shell
    (``FD_DESKTOP=1``) and listening on loopback only (``FD_BIND_HOST``, which
    server.main records) — one person on one machine. Google and Microsoft run
    there for the local user; every other sign-in-off deck still refuses them,
    since it can't tell its users apart."""
    return (
        not _fd_auth_enabled()
        and os.environ.get("FD_DESKTOP", "").lower() in ("1", "true", "yes")
        and os.environ.get("FD_BIND_HOST", "").strip().lower() in _LOOPBACK_HOSTS
    )


# Synthetic user returned when auth is disabled (standalone desktop / local).
_LOCAL_USER: dict = {
    "id": "local",
    "email": "local",
    "display_name": "Local",
    "role": "admin",
}


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict:
    """FastAPI dependency — extracts and validates JWT, returns user dict.
    Falls back to ?fd_token= query param for direct-URL access (file downloads).
    """
    # When auth is disabled (e.g. the standalone desktop app, FD_AUTH_ENABLED=
    # false) the frontend never logs in, so there is no token. Routers that
    # depend on get_current_user directly (connector config: Google / Codex /
    # MCP) would 401. Return a synthetic local admin so they work — consistent
    # with the server's _no_user bypass for endpoints using _required_user_dep.
    if not _fd_auth_enabled():
        request.state.user_id = _LOCAL_USER["id"]
        request.state.user_role = _LOCAL_USER["role"]
        return dict(_LOCAL_USER)
    token_str: str | None = None
    if credentials is not None:
        token_str = credentials.credentials
    else:
        # Fallback: check for fd_token query parameter (used by file download/view URLs)
        token_str = request.query_params.get("fd_token")
    if not token_str:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    payload = decode_access_token(token_str)
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    db = get_db()
    user = _person(await db.get_user_by_id(user_id))
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    request.state.user_id = user_id
    request.state.user_role = user.get("role", "user")
    return user


# An admin managing ANOTHER user's agents names that user here.
ACT_AS_HEADER = "X-FD-Act-As"


async def act_as_target(request: Request, user: dict | None) -> dict | None:
    """The user an agent-management request acts FOR.

    Normally the caller. An admin may name another user in ``X-FD-Act-As``: the
    request then runs exactly as if that user had made it — their agents, their
    owner on a new agent, their agent-count limit, their Library — because every
    ownership check reads ``request.state.user_id``, which becomes the target.

    Deliberately narrow: only the routes that take `get_managed_user` honour
    the header (agent list / create / start / stop / config / remove). It is
    not a login-as — the target's settings page, connections, files and chats
    are not opened by it. It does reach what those agent routes reach: an agent
    created here runs on the target's tier keys, and reading an agent's config
    returns its ``.env``. A non-admin naming someone else is refused, not ignored.

    ``request.state.acting_admin`` / ``acting_admin_id`` name who really made
    the request (rate limits, the usage log); every change is also recorded in
    the admin's own usage log.
    """
    target = (request.headers.get(ACT_AS_HEADER) or "").strip()
    if not target or not user or target == str(user.get("id") or ""):
        return user
    if not _fd_auth_enabled():
        return user  # one tenant: nobody else to act for
    import logging

    audit = logging.getLogger("flight_deck.auth")
    if user.get("role") != "admin":
        audit.warning("act-as refused: %s is not an admin (%s %s)",
                      user.get("id"), request.method, request.url.path)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required to manage another user's agents",
        )
    db = get_db()
    target_user = await db.get_user_by_id(target)
    if not target_user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    if serving_deck.is_serving_user(target_user) or is_public_guest(target_user):
        # A served agent's user (serving_deck.py) is a stranger's account: an
        # admin manages their process through the serving API, never as them.
        # A public agent's guest (public_agents.py) is nobody to act for either.
        audit.warning("act-as refused: %s is a served agent's user (%s %s)",
                      target_user["id"], request.method, request.url.path)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="A served agent's user is never acted for",
        )
    request.state.acting_admin = user
    request.state.acting_admin_id = str(user.get("id") or "")
    request.state.user_id = str(target_user["id"])
    request.state.user_role = target_user.get("role", "user")
    if request.method in ("GET", "HEAD"):  # the dialog's list polling
        audit.debug("admin %s reading for user %s: %s", user.get("id"), target_user["id"], request.url.path)
    else:
        audit.info("admin %s acting for user %s: %s %s",
                   user.get("id"), target_user["id"], request.method, request.url.path)
        try:
            import json

            await db.log_usage(str(user.get("id") or ""), "admin_act_as", json.dumps({
                "target_user": str(target_user["id"]),
                "method": request.method, "path": request.url.path}))
        except Exception:  # never fail the request over its own audit row
            audit.warning("could not record act-as usage for admin %s", user.get("id"))
    return target_user


async def get_managed_user(request: Request, user: dict = Depends(get_current_user)) -> dict:
    """`get_current_user`, honouring an admin's ``X-FD-Act-As`` (see `act_as_target`)."""
    return await act_as_target(request, user)


async def get_optional_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict | None:
    """Like get_current_user but returns None instead of 401 when no token is provided.
    Used for endpoints that should work both authenticated and from internal agent calls."""
    token_str: str | None = None
    if credentials is not None:
        token_str = credentials.credentials
    else:
        token_str = request.query_params.get("fd_token")
    if not token_str:
        return None
    try:
        payload = decode_access_token(token_str)
        user_id = payload.get("sub")
        if not user_id:
            return None
        db = get_db()
        user = _person(await db.get_user_by_id(user_id))
        if not user:
            return None
        request.state.user_id = user_id
        request.state.user_role = user.get("role", "user")
        return user
    except HTTPException:
        return None


async def get_optional_managed_user(
    request: Request, user: dict | None = Depends(get_optional_user),
) -> dict | None:
    """`get_optional_user`, honouring an admin's ``X-FD-Act-As``. A caller with
    no verified session (an agent) has nobody to act for: the header is ignored."""
    return await act_as_target(request, user)


# Personal access tokens for headless clients (MCP). A raw token looks like
# ``cc_pat_<43 url-safe chars>``; only its sha256 hash is stored.
PAT_PREFIX = "cc_pat_"


def new_pat() -> str:
    """Mint a new raw personal access token (shown to the user once)."""
    return PAT_PREFIX + secrets.token_urlsafe(32)


async def get_mcp_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict:
    """Authenticate an inbound MCP/API caller.

    Accepts, in order: a long-lived Personal Access Token (``cc_pat_…``, for the
    Claude Code CLI), an OAuth ``mcp``-purpose access token (claude.ai custom
    connectors), or a normal access JWT (browser). A 401 carries the RFC 9728
    ``WWW-Authenticate`` pointer so a connector can discover the OAuth server.
    """
    if not _fd_auth_enabled():
        request.state.user_id = _LOCAL_USER["id"]
        request.state.user_role = _LOCAL_USER["role"]
        return dict(_LOCAL_USER)

    def _unauth(detail: str) -> HTTPException:
        base = str(request.base_url).rstrip("/")
        prm = f"{base}/.well-known/oauth-protected-resource"
        return HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=detail,
            headers={"WWW-Authenticate": f'Bearer resource_metadata="{prm}"'},
        )

    token_str = credentials.credentials if credentials else (
        request.query_params.get("fd_token") or request.query_params.get("token") or ""
    )
    if not token_str:
        raise _unauth("Not authenticated")
    db = get_db()

    # (1) Personal access token (CLI).
    if token_str.startswith(PAT_PREFIX):
        row = await db.get_pat_by_hash(hash_token(token_str))
        if not row:
            raise _unauth("Invalid access token")
        user = _person(await db.get_user_by_id(row["user_id"]))
        if not user:
            raise _unauth("User not found")
        try:
            await db.touch_pat(row["id"])
        except Exception:
            pass
        request.state.user_id = user["id"]
        request.state.user_role = user.get("role", "user")
        return user

    # (2) OAuth mcp-purpose access token (claude.ai custom connector).
    mcp_payload = decode_mcp_access_token(token_str)
    if mcp_payload is not None:
        if mcp_payload.get("scope") == "rooms":
            # A data-room connector token reads chosen rooms only (rooms_mcp.py) —
            # never the fleet, its agents or anything else this dependency guards.
            raise _unauth("This token is for the data-room connector only")
        if str(mcp_payload.get("scope") or "").startswith("public:"):
            # A visitor's token for one public agent's door (public_agent_mcp.py).
            raise _unauth("This token is for a public agent's page only")
        user_id = mcp_payload.get("sub")
        user = _person(await db.get_user_by_id(user_id)) if user_id else None
        if not user:
            raise _unauth("User not found")
        request.state.user_id = user["id"]
        request.state.user_role = user.get("role", "user")
        return user

    # (3) Fallback: a normal access JWT (browser).
    try:
        payload = decode_access_token(token_str)
    except HTTPException:
        raise _unauth("Invalid token")
    user_id = payload.get("sub")
    if not user_id:
        raise _unauth("Invalid token")
    user = _person(await db.get_user_by_id(user_id))
    if not user:
        raise _unauth("User not found")
    request.state.user_id = user_id
    request.state.user_role = user.get("role", "user")
    return user


async def get_ws_user(websocket: WebSocket) -> dict:
    """Validate JWT from WebSocket query param."""
    token = websocket.query_params.get("token", "")
    if not token:
        await websocket.close(code=4001, reason="Missing token")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
    payload = decode_access_token(token)
    user_id = payload.get("sub")
    if not user_id:
        await websocket.close(code=4001, reason="Invalid token")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
    db = get_db()
    user = _person(await db.get_user_by_id(user_id))
    if not user:
        await websocket.close(code=4001, reason="User not found")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
    return user
