"""Google OAuth endpoints hosted by the Flight Deck backend.

Flight Deck is the single source of truth for Google OAuth credentials and
tokens. It performs the authorization flow, stores the deployment's
``client_id`` / ``client_secret`` in its SQLite ``system_settings`` and each
user's refresh token in that user's ``user_settings``, and exposes
``GET /fd/google/access_token`` so the captain-claw agents THIS deck spawned
(potentially on different ports or hosts) can pull a fresh access token for
their OWNER's account without duplicating the OAuth dance.

Only one OAuth callback URL needs to be registered with Google — this
one — regardless of how many agents consume the tokens.

Only on an auth-enabled deck or the desktop app's own deck (sign-in off, one
local user on loopback — ``auth._fd_desktop_deck``). Any other deck with
``FD_AUTH_ENABLED=false`` answers "not available" (``_require_auth_deck``).

On the desktop deck the sign-in runs in the system browser (Google refuses
embedded windows): the app hands ``/login?ticket=…`` to that browser and
Google redirects back to this deck's loopback ``/callback`` — the native-app
loopback flow, which needs a "Desktop app" OAuth client (any loopback port).
"""

from __future__ import annotations

import html
import json
import os
import re
import secrets
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from captain_claw import mail_signature
from captain_claw.flight_deck import fd_crypto, serving_deck, speaker_grants
from captain_claw.flight_deck.auth import (
    _LOCAL_USER,
    _fd_auth_enabled,
    _fd_desktop_deck,
    get_current_user,
    get_db,
)
from captain_claw.flight_deck.admin_routes import require_admin
from captain_claw.flight_deck.db import FlightDeckDB
from captain_claw.google_oauth import (
    DEFAULT_SCOPES,
    SCOPE_CATALOG,
    GoogleOAuthTokens,
    build_authorization_url,
    exchange_code_for_tokens,
    fetch_user_info,
    generate_pkce_pair,
    refresh_access_token,
    revoke_token,
    sanitize_scopes,
)
from captain_claw.logging import get_logger

log = get_logger(__name__)


_AUTH_OFF_DETAIL = (
    "Google via Flight Deck isn't available on this deck: Flight Deck auth is "
    "disabled (FD_AUTH_ENABLED=false). Enable auth to connect Google."
)
# Machine-readable twin of _AUTH_OFF_DETAIL: an agent that sees it knows it is
# on a single-tenant deck (auth off), not refused as someone else's agent. Its
# one consumer was the retired gws tool, which kept its own Google credentials
# there; the google_* tools fail closed on every refusal, this one included.
AUTH_OFF_HEADER = "X-FD-Google-Unavailable"
AUTH_OFF_VALUE = "auth-disabled"

# Agent-facing routes under /fd/google (this router's and gmail_send_routes').
_AGENT_ROUTE_SUFFIXES = ("/access_token", "/agent_status", "/credentials", "/gmail/send")


def _connections_available() -> bool:
    """Whether this deck may hold Google / Microsoft connections: it signs its
    users in, or it is the desktop app's single-user loopback deck."""
    return _fd_auth_enabled() or _fd_desktop_deck()


def _require_auth_deck(request: Request) -> None:
    """Router-wide gate: Google via Flight Deck needs an auth-enabled deck, or
    the desktop app's own deck (``_connections_available``).

    Any other auth-disabled deck can't tell its users apart, so every route
    says so instead of handing one person's Google to whoever asks. The agent
    endpoints answer 403, which the agent's Google tools surface verbatim
    (google_oauth_manager); the UI and popup routes 503. On the desktop deck
    origin_guard still keeps web pages off the API, and agents still need the
    X-Agent-Auth this deck minted (``_agent_owner``).
    """
    if _connections_available():
        return
    agent_route = request.url.path.rstrip("/").endswith(_AGENT_ROUTE_SUFFIXES)
    raise HTTPException(
        status_code=403 if agent_route else 503,
        detail=_AUTH_OFF_DETAIL,
        headers={AUTH_OFF_HEADER: AUTH_OFF_VALUE},
    )


router = APIRouter(
    prefix="/fd/google",
    tags=["google-oauth"],
    dependencies=[Depends(_require_auth_deck)],
)


# ── OAuth client: user-supplied only ────────────────────────────────
#
# Captain Claw no longer ships with baked-in Google OAuth credentials.
# Every deployment MUST configure its own ``client_id`` /
# ``client_secret`` in Flight Deck's Connections page (or via the
# ``/fd/google/config`` endpoint). This avoids bundling secrets in the
# source tree / distribution and lets each user own their own Google
# Cloud project, consent screen, and scope verification posture.
#
# Default scopes (granted during the OAuth flow when present on the
# consent screen) are defined in ``captain_claw.google_oauth.DEFAULT_SCOPES``
# and include ``cloud-platform`` so Vertex AI / Gemini is available
# whenever the user also supplies a ``project_id``.


# ── system_settings keys ────────────────────────────────────────────

_K_CLIENT_ID = "google_oauth:client_id"
_K_CLIENT_SECRET = "google_oauth:client_secret"
_K_PROJECT_ID = "google_oauth:project_id"
_K_LOCATION = "google_oauth:location"
_K_SCOPES = "google_oauth:scopes"
# A browser API key for the Google Picker ("Pick files from Google Drive"):
# under the per-file Drive scope the agent opens only files the app created or
# the person picked there. Not a secret (it lives in the page), but admin-set.
_K_PICKER_KEY = "google_oauth:picker_api_key"
_K_TOKENS = "google_oauth:tokens"
_K_USER = "google_oauth:user"
# Legacy / reserved — kept for backwards compatibility when reading
# older databases. Only "custom" is supported going forward.
_K_TOKEN_MODE = "google_oauth:token_mode"


_GMAIL_SCOPE_LABELS = {s["scope"]: s["label"] for s in SCOPE_CATALOG}
# Google reports the email and profile scopes it granted by their long names.
_SCOPE_ALIASES = {
    "https://www.googleapis.com/auth/userinfo.email": "email",
    "https://www.googleapis.com/auth/userinfo.profile": "profile",
}


def _label_scopes(granted: list[str]) -> list[dict[str, str]]:
    return [{"scope": s, "label": _GMAIL_SCOPE_LABELS.get(_SCOPE_ALIASES.get(s, s), s)} for s in granted]


# ── in-memory PKCE state ────────────────────────────────────────────
#
# PKCE verifiers are short-lived (≤ 10 min) and only needed between the
# login-redirect and the callback on the same Flight Deck process, so a
# plain dict is fine. No need to persist them.
#
# Each pending flow is also bound to the browser that started it: /login sets
# a short-lived HttpOnly cookie carrying a nonce stored in the entry, and
# /callback refuses a state whose cookie doesn't match. Without it the state is
# a bearer ticket — user B could start /login, forward the Google URL to user A,
# and A's consent would land A's Google account in B's FD account (login-CSRF;
# PKCE doesn't help, the verifier stays server-side).
#
# /login itself is bound the same way. WHO is connecting comes from a connect
# ticket, not from a JWT in the URL: the SPA mints one with an authenticated
# POST /connect-ticket, which also sets it as an HttpOnly SameSite=Strict
# cookie, and /login takes it only from the browser holding that cookie. A
# forwarded /login link (B's ticket, or formerly B's ?fd_token=) therefore
# can't start a flow in A's browser that binds A's consent to B's account.

_pending_oauth: dict[str, dict[str, Any]] = {}

_PENDING_TTL = 600  # seconds — also the state cookie's max-age
_STATE_COOKIE = "fd_google_oauth"
_STATE_COOKIE_PATH = "/fd/google"  # both cookies: /connect-ticket, /login, /callback

_connect_tickets: dict[str, dict[str, Any]] = {}  # ticket → {owner, ts}
_TICKET_TTL = 120  # seconds — also the ticket cookie's max-age
_TICKET_COOKIE = "fd_google_ticket"


def _purge_stale_pending() -> None:
    cutoff = time.time() - _PENDING_TTL
    stale = [k for k, v in _pending_oauth.items() if v.get("ts", 0) < cutoff]
    for k in stale:
        _pending_oauth.pop(k, None)


def _purge_stale_tickets() -> None:
    cutoff = time.time() - _TICKET_TTL
    for k in [k for k, v in _connect_tickets.items() if v.get("ts", 0) < cutoff]:
        _connect_tickets.pop(k, None)


def _same_secret(expected: str, got: str) -> bool:
    """Constant-time equality of two non-empty strings (any characters — a
    cookie or query value is caller-chosen)."""
    return bool(expected and got) and secrets.compare_digest(
        expected.encode("utf-8"), got.encode("utf-8")
    )


# ── storage helpers ─────────────────────────────────────────────────


async def _load_user_config(db: FlightDeckDB) -> dict[str, Any]:
    """Return the user-supplied (custom) OAuth config from system_settings."""
    raw_scopes = (await db.get_system_setting(_K_SCOPES)) or ""
    scopes: list[str]
    if raw_scopes:
        try:
            loaded = json.loads(raw_scopes)
            if isinstance(loaded, list):
                scopes = sanitize_scopes([str(s) for s in loaded])
            else:
                scopes = list(DEFAULT_SCOPES)
        except Exception:
            scopes = list(DEFAULT_SCOPES)
    else:
        scopes = list(DEFAULT_SCOPES)
    return {
        "client_id": (await db.get_system_setting(_K_CLIENT_ID)) or "",
        "client_secret": (await db.get_system_setting(_K_CLIENT_SECRET)) or "",
        "project_id": (await db.get_system_setting(_K_PROJECT_ID)) or "",
        "location": (await db.get_system_setting(_K_LOCATION)) or "us-central1",
        "scopes": scopes,
    }


async def _effective_oauth(db: FlightDeckDB) -> dict[str, Any] | None:
    """Resolve the *active* OAuth client + scopes.

    Returns ``None`` when the user hasn't saved a ``client_id`` /
    ``client_secret`` pair yet — there is no bundled fallback. Callers
    must surface a "not configured" error to the user when this
    happens.
    """
    user = await _load_user_config(db)
    if not (user["client_id"] and user["client_secret"]):
        return None
    scopes = sanitize_scopes(user.get("scopes"))
    has_cloud = "https://www.googleapis.com/auth/cloud-platform" in scopes
    return {
        "mode": "custom",
        "client_id": user["client_id"],
        "client_secret": user["client_secret"],
        "project_id": user["project_id"],
        "location": user["location"],
        "scopes": scopes,
        "supports_vertex": bool(user["project_id"]) and has_cloud,
    }


# ── per-user identity ───────────────────────────────────────────────
#
# The OAuth *client* (client_id/secret/project/scopes) is one per deployment
# and stays in system_settings. The *tokens* — who is actually signed in — are
# per Flight Deck user, in user_settings. A single Google account shared across
# every FD user was the multi-tenant hole this closes.

_primary_owner_cache: dict[str, Any] = {"id": None, "at": 0.0}
_PRIMARY_OWNER_TTL = 60.0  # seconds — an admin can be demoted/deleted


async def _primary_owner(db: FlightDeckDB) -> str:
    """The deployment's primary owner (single user, or oldest admin).

    Only the account that transparently inherits any legacy global tokens —
    NEVER a fallback identity for a caller that can't be pinned to a user (that
    handed the admin's Google to whoever asked). With auth disabled the deck has
    one tenant, the local user, so that is the owner. Cached briefly.
    """
    if not _fd_auth_enabled():
        return _LOCAL_USER["id"]
    now = time.time()
    if (_primary_owner_cache["id"] is None
            or now - float(_primary_owner_cache.get("at") or 0.0) > _PRIMARY_OWNER_TTL):
        try:
            from captain_claw.flight_deck.server import _resolve_primary_owner

            owner = (await _resolve_primary_owner(db)) or _LOCAL_USER["id"]
        except Exception:
            owner = _LOCAL_USER["id"]
        _primary_owner_cache.update(id=owner, at=now)
    return _primary_owner_cache["id"]


def _effective_owner(user: dict | None) -> str:
    """Owner for a dashboard call: the logged-in user, else the local user
    (auth-disabled deployments have no login)."""
    return str((user or {}).get("id") or _LOCAL_USER["id"])


def _tenant(user_id: str) -> str:
    """The Google owner for *user_id*. With auth disabled the deck has exactly
    one tenant, the local user (the desktop deck — any other refuses Google,
    ``_require_auth_deck``)."""
    return user_id if _fd_auth_enabled() else _LOCAL_USER["id"]


async def _load_tokens(db: FlightDeckDB, user_id: str) -> GoogleOAuthTokens | None:
    """This user's stored tokens.

    Falls back to the legacy deployment-wide key for the primary owner only, so
    a deployment that connected Google before per-user storage keeps working
    with no migration step — the fallback is retired the moment that user
    reconnects or a refresh rewrites the tokens per-user.
    """
    raw = await db.get_setting(user_id, _K_TOKENS)
    if not raw and user_id == await _primary_owner(db):
        raw = await db.get_system_setting(_K_TOKENS)
    if not raw:
        return None
    try:
        raw = fd_crypto.open_text(raw)
        if not raw:
            log.warning("Google OAuth tokens sealed with another data key: the user must connect again")
            return None
        return GoogleOAuthTokens.from_dict(json.loads(raw))
    except Exception as exc:
        log.warning("Failed to deserialize Google OAuth tokens: %s", exc)
        return None


async def get_valid_google_access_token(user_id: str) -> str | None:
    """FD-side: a currently-valid Google access token for *user_id* (refreshed if
    needed), or None when that user hasn't connected Google. Used by the
    event-spine pollers (#2) and Drive export to call Google directly from Flight
    Deck. *user_id* is required and there is deliberately no default owner: an
    unattributed call gets nothing rather than the primary owner's account."""
    if not user_id or not _connections_available():  # see _require_auth_deck
        return None
    try:
        db = get_db()
        client = await _token_client(db)
        if not client:
            return None
        uid = _tenant(user_id)
        tokens = await _load_tokens(db, uid)
        if not tokens or not tokens.refresh_token:
            return None
        tokens = await _refresh_if_needed(db, uid, client, tokens)
        return tokens.access_token if tokens else None
    except Exception:
        return None


async def is_google_connected(user_id: str) -> bool:
    """FD-side, no network: has *user_id* connected their own Google account on
    this deck? Gates per-user pollers that need Google."""
    if not user_id or not _connections_available():  # see _require_auth_deck
        return False
    try:
        db = get_db()
        if not await _token_client(db):
            return False
        tokens = await _load_tokens(db, _tenant(user_id))
        return bool(tokens and tokens.refresh_token)
    except Exception:
        return False


async def _store_tokens(db: FlightDeckDB, user_id: str, tokens: GoogleOAuthTokens) -> None:
    # Per user — the desktop deck's local user too: it has a users row
    # (db.ensure_local_user), so a deck that later turns sign-in on doesn't hand
    # its connection to the primary owner through the deployment-wide keys.
    # Sealed with the deck's data key (fd_crypto), never stored as plain text.
    blob = json.dumps(tokens.to_dict(), ensure_ascii=True)
    await db.set_settings(user_id, {_K_TOKENS: fd_crypto.seal_text(blob)})


async def seal_plain_tokens(db: FlightDeckDB) -> int:
    """Seal every Google token row written before tokens were sealed (each
    user's, and the deployment-wide legacy one). How many it sealed; run at
    startup, and a no-op once they all are."""
    sealed = 0
    for user_id, raw in await db.settings_with_key(_K_TOKENS):
        if raw and not fd_crypto.is_sealed(raw):
            await db.set_settings(user_id, {_K_TOKENS: fd_crypto.seal_text(raw)})
            sealed += 1
    legacy = await db.get_system_setting(_K_TOKENS)
    if legacy and not fd_crypto.is_sealed(legacy):
        await db.set_system_setting(_K_TOKENS, fd_crypto.seal_text(legacy))
        sealed += 1
    return sealed


async def _load_user(db: FlightDeckDB, user_id: str) -> dict[str, Any] | None:
    raw = await db.get_setting(user_id, _K_USER)
    if not raw and user_id == await _primary_owner(db):
        raw = await db.get_system_setting(_K_USER)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


async def _store_user(db: FlightDeckDB, user_id: str, user: dict[str, Any]) -> None:
    blob = json.dumps(user, ensure_ascii=True)
    await db.set_settings(user_id, {_K_USER: blob})  # see _store_tokens


def _same_google_account(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """Whether two stored userinfo blobs are the same Google account — by the
    stable ``sub`` only, which both must have. /callback always stores Google's
    userinfo (which carries ``sub``); an email is just a label, so matching on
    it would let a blob without ``sub`` claim someone else's account."""
    sub_a = str((a or {}).get("sub") or "")
    sub_b = str((b or {}).get("sub") or "")
    return bool(sub_a and sub_b) and sub_a == sub_b


async def _account_held_by_another_user(db: FlightDeckDB, user_id: str) -> bool:
    """Does another user on this deck still hold tokens for the same Google
    account as *user_id*? Unknown identity (no ``sub``) → False (revoke as
    before)."""
    mine = await _load_user(db, user_id)
    if not mine or not mine.get("sub"):
        return False
    try:
        users = await db.list_users(limit=10000)
    except Exception:
        users = []
    for u in users:
        other = str(u.get("id") or "")
        if not other or other == user_id:
            continue
        tokens = await _load_tokens(db, other)
        if tokens and tokens.refresh_token and _same_google_account(
            mine, await _load_user(db, other)
        ):
            return True
    return False


async def _token_client(db: FlightDeckDB) -> dict[str, Any] | None:
    """Resolve the OAuth client that minted the currently-stored tokens.

    Refreshing a token requires the same client_id/secret pair that
    issued it. With bundled credentials gone, the only valid source is
    the user-supplied config.
    """
    user_cfg = await _load_user_config(db)
    if not user_cfg["client_id"] or not user_cfg["client_secret"]:
        return None
    scopes = sanitize_scopes(user_cfg.get("scopes"))
    has_cloud = "https://www.googleapis.com/auth/cloud-platform" in scopes
    return {
        "mode": "custom",
        "client_id": user_cfg["client_id"],
        "client_secret": user_cfg["client_secret"],
        "project_id": user_cfg["project_id"],
        "location": user_cfg["location"] or "us-central1",
        "scopes": scopes,
        "supports_vertex": bool(user_cfg["project_id"]) and has_cloud,
    }


async def _clear_oauth_state(db: FlightDeckDB, user_id: str) -> None:
    """Disconnect this user. Clears their per-user tokens, and — when they are
    the primary owner — the legacy global keys too, so the fallback can't
    silently re-connect them after a logout."""
    await db.delete_setting(user_id, _K_TOKENS)
    await db.delete_setting(user_id, _K_USER)
    if user_id == await _primary_owner(db):
        await db.set_system_setting(_K_TOKENS, "")
        await db.set_system_setting(_K_USER, "")
        await db.set_system_setting(_K_TOKEN_MODE, "")
    # Topic auto-replies stop with the connection they were bound to (lazy:
    # the engine imports this module). Never fails the disconnect.
    try:
        from captain_claw.flight_deck import gmail_autoreply
        await gmail_autoreply.on_google_disconnect(db, user_id)
    except Exception as exc:
        log.warning("Gmail auto-reply disconnect hook failed: %s", type(exc).__name__)


async def _clear_all_oauth_state(db: FlightDeckDB) -> None:
    """Disconnect EVERY user. Rotating the deployment's OAuth client or changing
    its scopes invalidates all tokens — a refresh token is bound to the client
    that minted it, and a scope change needs fresh consent — so this can't be
    per-user."""
    try:
        users = await db.list_users(limit=10000)
    except Exception:
        users = []
    for u in users:
        uid = str(u.get("id", ""))
        if uid:
            await db.delete_setting(uid, _K_TOKENS)
            await db.delete_setting(uid, _K_USER)
            try:  # as in _clear_oauth_state: auto-replies stop with the connection
                from captain_claw.flight_deck import gmail_autoreply
                await gmail_autoreply.on_google_disconnect(db, uid)
            except Exception as exc:
                log.warning("Gmail auto-reply disconnect hook failed: %s", type(exc).__name__)
    await db.set_system_setting(_K_TOKENS, "")
    await db.set_system_setting(_K_USER, "")
    await db.set_system_setting(_K_TOKEN_MODE, "")


# ── redirect URI ────────────────────────────────────────────────────


def _desktop_origin() -> str:
    """Where the desktop deck's sign-ins run: ``http://localhost:<port>``.

    The loopback name a Microsoft app registration can list without editing its
    manifest (and matches on any port), and one Google's "Desktop app" clients
    take on any port too — so neither registration depends on the port the app
    picked this launch. /login moves there first (``_off_desktop_origin``), so
    the state cookie it sets and the provider's callback share a host."""
    return f"http://localhost:{os.environ.get('FD_PORT', '25080')}"


def _off_desktop_origin(request: Request) -> RedirectResponse | None:
    """On the desktop deck, a /login reached under another loopback name (the
    app itself runs on 127.0.0.1): the same request at ``_desktop_origin``,
    its ticket still unspent. None anywhere else."""
    if not _fd_desktop_deck():
        return None
    here = f"{_browser_scheme(request)}://{request.headers.get('host') or request.url.netloc}"
    if here.lower() == _desktop_origin():
        return None
    query = f"?{request.url.query}" if request.url.query else ""
    return RedirectResponse(f"{_desktop_origin()}{request.url.path}{query}", status_code=302)


def _redirect_uri(request: Request) -> str:
    """Build the redirect URI that Google will bounce the user back to.

    Uses the request's own host so it works for dev (localhost:25080) or
    behind a reverse proxy; the desktop deck always uses ``_desktop_origin``.
    This must match the URI registered in Google Cloud Console — exactly for a
    "Web application" client, up to the port for a "Desktop app" one.
    """
    if _fd_desktop_deck():
        return f"{_desktop_origin()}/fd/google/callback"
    scheme = request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    # If FD_PUBLIC_URL is set, prefer it (handles proxied deployments).
    public = _public_url()
    if public:
        return f"{public}/fd/google/callback"
    return f"{scheme}://{host}/fd/google/callback"


def _public_url() -> str:
    return os.environ.get("FD_PUBLIC_URL", "").strip().rstrip("/")


def _browser_scheme(request: Request) -> str:
    """The scheme the browser used for THIS request (a TLS proxy's
    X-Forwarded-Proto, else the request's own)."""
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto or str(request.url.scheme).lower()


def _state_cookie_secure(request: Request) -> bool:
    """Secure exactly when the browser reached this request over https (the
    state cookie and the connect-ticket cookie alike).

    Decided by the scheme the browser actually used — never FD_PUBLIC_URL's or
    the deck's cookie policy — because a Secure cookie set over plain http is
    dropped and the callback could then never match it. Set over https without
    a proxy's X-Forwarded-Proto it goes out non-Secure, which still works
    (Secure is hardening only; both cookies are HttpOnly, path-scoped and live
    minutes).
    """
    return _browser_scheme(request) == "https"


# ── models ──────────────────────────────────────────────────────────


class GoogleConfigUpdate(BaseModel):
    # Set ``clear=True`` to wipe all stored credentials + tokens. Other
    # fields: any field that is ``None`` is left unchanged; any non-empty
    # string overwrites the existing value. ``mode`` is accepted for
    # backwards compatibility but ignored.
    mode: str | None = None
    clear: bool | None = None
    client_id: str | None = None
    client_secret: str | None = None
    project_id: str | None = None
    location: str | None = None
    # ``scopes`` is the *full* desired list — pass the current list with
    # items added/removed. Unknown or duplicate entries are silently
    # dropped server-side. ``None`` leaves the stored list unchanged.
    scopes: list[str] | None = None
    # The Google Picker's browser API key; "" removes it, None leaves it.
    picker_api_key: str | None = None


# ── status / config endpoints ───────────────────────────────────────


@router.get("/status")
async def google_status(
    request: Request,
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return Google OAuth connection status for the UI (this user)."""
    db = get_db()
    uid = _effective_owner(_user)
    eff = await _effective_oauth(db)

    tokens = await _load_tokens(db, uid)
    connected = bool(eff and tokens and tokens.refresh_token)
    user = await _load_user(db, uid) if connected else None
    scopes = tokens.scope.split() if tokens and tokens.scope else []

    return {
        "configured": eff is not None,
        "mode": "custom",
        "supports_vertex": bool(eff and eff["supports_vertex"]),
        "connected": connected,
        "user": user,
        "granted_scopes": _label_scopes(scopes),
        "redirect_uri": _redirect_uri(request),
    }


@router.get("/probe")
async def google_probe(
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:  # noqa: C901
    """Live read-only health probe of the Google connection.

    Unlike ``/status`` (which only checks that a refresh token is stored),
    this refreshes the access token if needed and makes a real read-only
    Google API call (userinfo). Drives the Connections traffic light:

    - ``configured`` false / no tokens  → not connected (red)
    - tokens present but the call fails  → connected-but-failing (yellow)
    - userinfo succeeds                  → healthy (green)
    """
    db = get_db()
    uid = _effective_owner(_user)
    client = await _token_client(db)
    if not client:
        return {"configured": False, "connected": False, "ok": False,
                "error": "Google OAuth not configured"}
    tokens = await _load_tokens(db, uid)
    if not tokens or not tokens.refresh_token:
        return {"configured": True, "connected": False, "ok": False,
                "error": "Not connected — no stored tokens"}
    try:
        tokens = await _refresh_if_needed(db, uid, client, tokens)
    except Exception as exc:  # defensive — _refresh_if_needed swallows most
        return {"configured": True, "connected": True, "ok": False,
                "error": f"Token refresh failed: {exc}"}
    if not tokens:
        return {"configured": True, "connected": True, "ok": False,
                "error": "Could not refresh access token"}
    try:
        info = await fetch_user_info(tokens.access_token)
    except Exception as exc:
        return {"configured": True, "connected": True, "ok": False,
                "error": f"Read-only API call failed: {exc}"}
    return {
        "configured": True,
        "connected": True,
        "ok": True,
        "email": info.get("email", ""),
    }


@router.get("/config")
async def google_config_get(
    request: Request,
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the stored Google OAuth configuration (never returns the secret)."""
    db = get_db()
    user = await _load_user_config(db)
    return {
        "mode": "custom",
        "client_id": user["client_id"],
        "client_id_set": bool(user["client_id"]),
        "client_secret_set": bool(user["client_secret"]),
        "project_id": user["project_id"],
        "location": user["location"] or "us-central1",
        "scopes": user["scopes"],
        "default_scopes": list(DEFAULT_SCOPES),
        "scope_catalog": SCOPE_CATALOG,
        "redirect_uri": _redirect_uri(request),
        "picker_api_key_set": bool((await db.get_system_setting(_K_PICKER_KEY)) or ""),
    }


@router.get("/scope_catalog")
async def google_scope_catalog(
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the catalogue of selectable OAuth scopes for the UI."""
    return {"scope_catalog": SCOPE_CATALOG, "default_scopes": list(DEFAULT_SCOPES)}


@router.post("/config")
async def google_config_post(
    body: GoogleConfigUpdate,
    _admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    """Save Google OAuth credentials (admin only).

    This writes the deployment-wide OAuth *client* registration and, with
    ``clear=True``, wipes every user's stored Google tokens — so it is gated to
    admins. Previously any authenticated user could rotate the client or wipe
    all connections.

    - ``clear=True``: wipe saved credentials AND any stored tokens. The
      Google connection becomes "not configured" until the user enters
      a new ``client_id`` / ``client_secret``.
    - Otherwise: any field that is ``None`` is left unchanged. Any field
      that is a non-empty string overwrites the existing value. If the
      ``client_id`` changes, stored tokens are invalidated (the refresh
      token is bound to the OAuth client that minted it).
    """
    db = get_db()

    if body.clear:
        await db.set_system_setting(_K_CLIENT_ID, "")
        await db.set_system_setting(_K_CLIENT_SECRET, "")
        await db.set_system_setting(_K_PROJECT_ID, "")
        await db.set_system_setting(_K_SCOPES, "")
        await db.set_system_setting(_K_PICKER_KEY, "")
        await _clear_all_oauth_state(db)
        return {"ok": True, "cleared": True}

    def _clean(v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        return s if s else None

    client_id = _clean(body.client_id)
    client_secret = _clean(body.client_secret)
    project_id = _clean(body.project_id)
    location = _clean(body.location)

    # If the client_id rotates, wipe stored tokens — the refresh token
    # was minted by the previous OAuth client and will no longer work.
    eff_before = await _effective_oauth(db)
    prev_client_id = eff_before["client_id"] if eff_before else ""
    will_change_client = client_id is not None and client_id != prev_client_id

    if client_id is not None:
        await db.set_system_setting(_K_CLIENT_ID, client_id)
    if client_secret is not None:
        await db.set_system_setting(_K_CLIENT_SECRET, client_secret)
    if project_id is not None:
        await db.set_system_setting(_K_PROJECT_ID, project_id)
    if location is not None:
        await db.set_system_setting(_K_LOCATION, location)
    if body.picker_api_key is not None:
        # Changes no one's connection: the picker only adds files to what the
        # per-file scope already reaches.
        await db.set_system_setting(_K_PICKER_KEY, body.picker_api_key.strip())

    scopes_changed = False
    if body.scopes is not None:
        new_scopes = sanitize_scopes(body.scopes)
        prev_scopes = eff_before["scopes"] if eff_before else list(DEFAULT_SCOPES)
        if set(new_scopes) != set(prev_scopes):
            scopes_changed = True
        await db.set_system_setting(_K_SCOPES, json.dumps(new_scopes))

    # Both rotating the client and changing the scope set invalidate
    # the stored tokens — the refresh token is bound to the client that
    # minted it, and scope changes require a fresh consent. A serving deck's
    # users were each asked for their template's scopes, within this set:
    # a scope change disconnects only those holding one it no longer has.
    if will_change_client:
        await _clear_all_oauth_state(db)
    elif scopes_changed and serving_deck.active():
        await _clear_grants_beyond(db, sanitize_scopes(body.scopes))
    elif scopes_changed:
        await _clear_all_oauth_state(db)

    return {"ok": True, "mode": "custom", "scopes_changed": scopes_changed}


async def _clear_grants_beyond(db: FlightDeckDB, allowed: list[str]) -> int:
    """Disconnect each user whose grant holds a scope outside *allowed* (a
    serving deck's narrowed set). How many."""
    keep = set(allowed) | {"openid", "email", "profile"}
    cut = 0
    for user_id, _raw in await db.settings_with_key(_K_TOKENS):
        tokens = await _load_tokens(db, user_id)
        granted = {_SCOPE_ALIASES.get(s, s) for s in str(getattr(tokens, "scope", "") or "").split()}
        if tokens is None or granted - keep:
            await _clear_oauth_state(db, user_id)
            cut += 1
    return cut


_PROJECT_NUMBER_RE = re.compile(r"^(\d{6,})-")
_DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
_DRIVE_ALL_SCOPES = frozenset({"https://www.googleapis.com/auth/drive",
                               "https://www.googleapis.com/auth/drive.readonly"})


@router.get("/picker")
async def google_picker_config(
    _user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """What the page needs to show the Google Picker ("Pick files from Google
    Drive"), for this user. With the per-file Drive scope an agent opens only
    files the app made or the person picked; a pasted link to their own
    Sheet otherwise 404s. No token comes from here: the page asks Google for
    a file-only one itself (Google Identity Services, same OAuth client), so
    the stored token — which may also reach Gmail and Calendar — never goes
    to the browser.

    ``ready`` false comes with ``reason``: ``not_configured``, ``not_connected``,
    ``no_drive_scope``, ``full_drive`` (the agent opens any file already),
    ``no_api_key`` (an admin adds the Picker's browser key), ``no_app_id``.
    """
    db = get_db()
    uid = _effective_owner(_user)
    eff = await _effective_oauth(db)

    def out(reason: str = "", **extra: Any) -> dict[str, Any]:
        return {"ready": not reason, "reason": reason, **extra}

    if not eff:
        return out("not_configured")
    tokens = await _load_tokens(db, uid)
    if not (tokens and tokens.refresh_token):
        return out("not_connected")
    granted = set(tokens.scope.split()) if tokens.scope else set()
    if granted & _DRIVE_ALL_SCOPES:
        return out("full_drive")
    if _DRIVE_FILE_SCOPE not in granted:
        return out("no_drive_scope")
    api_key = ((await db.get_system_setting(_K_PICKER_KEY)) or "").strip()
    if not api_key:
        return out("no_api_key")
    client_id = str(eff.get("client_id") or "")
    m = _PROJECT_NUMBER_RE.match(client_id)
    if not m:
        return out("no_app_id")
    user = await _load_user(db, uid) or {}
    return out(
        client_id=client_id,
        app_id=m.group(1),          # the Cloud project number: the client id's prefix
        api_key=api_key,
        scope=_DRIVE_FILE_SCOPE,
        login_hint=str(user.get("email") or ""),
    )


# ── login / callback / logout ───────────────────────────────────────


@router.post("/connect-ticket")
async def google_connect_ticket(
    request: Request,
    _user: dict = Depends(get_current_user),
) -> JSONResponse:
    """Mint a single-use ticket that lets THIS browser start /login for the
    calling user (see ``_pending_oauth``).

    The SPA calls this with its session, then points the popup at
    ``/login?ticket=<ticket>``. The ticket is also set as an HttpOnly,
    SameSite=Strict cookie, and /login wants both — so a /login link forwarded
    to someone else carries a ticket their browser doesn't hold. It lives
    ``_TICKET_TTL`` seconds, and a newer ticket replaces the user's older ones
    (the cookie only ever holds the newest anyway).
    """
    owner = str(_user.get("id") or "")
    if not owner:
        raise HTTPException(status_code=401, detail="Not authenticated")
    _purge_stale_tickets()
    for k in [k for k, v in _connect_tickets.items() if v.get("owner") == owner]:
        _connect_tickets.pop(k, None)
    ticket = secrets.token_urlsafe(32)
    _connect_tickets[ticket] = {"owner": owner, "ts": time.time()}
    resp = JSONResponse({"ticket": ticket}, headers={"Cache-Control": "no-store"})
    resp.set_cookie(
        key=_TICKET_COOKIE,
        value=ticket,
        max_age=_TICKET_TTL,
        httponly=True,
        samesite="strict",  # the popup's /login is navigated by FD's own tab
        path=_STATE_COOKIE_PATH,
        secure=_state_cookie_secure(request),
    )
    return resp


def _ticket_held_here(request: Request, ticket: str, cookie: str) -> bool:
    """Whether this browser may spend *ticket*: it holds the *cookie*
    /connect-ticket set alongside it.

    Not asked on the desktop deck: the app hands /login to the system browser,
    which never saw that cookie (Google refuses sign-in inside the app's own
    window). The cookie stops a /login link forwarded to someone else's browser;
    a loopback deck with one local user has nobody to forward it to, and the
    ticket stays single-use, short-lived and unguessable. The state cookie
    /login sets still binds the callback to the browser that started it."""
    if _fd_desktop_deck():
        return True
    return _same_secret(ticket, request.cookies.get(cookie, ""))


def _take_connect_ticket(request: Request) -> str:
    """Consume ``?ticket=`` and return its user id — or "" when it is unknown,
    expired, already used, or not the ticket this browser's cookie holds. Any
    ticket presented is spent, match or not."""
    ticket = request.query_params.get("ticket", "")
    entry = _connect_tickets.pop(ticket, None) if ticket else None
    if not entry or time.time() - float(entry.get("ts") or 0) > _TICKET_TTL:
        return ""
    if not _ticket_held_here(request, ticket, _TICKET_COOKIE):
        log.warning("Google connect refused: ticket not held by this browser")
        return ""
    return str(entry.get("owner") or "")


@router.get("/login")
async def google_login(request: Request) -> Response:
    """Start the OAuth flow by redirecting to Google's consent screen.

    Opened as a popup from the Flight Deck UI, at ``?ticket=<ticket>`` from
    ``POST /connect-ticket``. A popup can't carry an ``Authorization`` header;
    the ticket says *which* user is connecting, and only in the browser the
    ticket was issued to (its cookie). That user id is stashed in the PKCE
    state so ``/callback`` stores the tokens against the right account — the
    crux of per-user connections. A JWT in the URL is no longer accepted.

    A missing / expired / used / foreign ticket is refused (401) — never bound
    to the primary owner. No origin pre-check: the state cookie lands on the
    host the BROWSER is on (whatever Host a proxy forwards), and a flow started
    off FD_PUBLIC_URL's origin simply can't complete — /callback's "not
    started in this browser" page names the address to use. (The desktop deck
    moves the request to its sign-in origin first: ``_off_desktop_origin``.)
    """
    moved = _off_desktop_origin(request)
    if moved:
        return moved
    db = get_db()
    eff = await _effective_oauth(db)
    if not eff:
        return HTMLResponse(
            "<h3>Google OAuth not configured</h3>"
            "<p>Enter your Client ID and Client Secret on the Connections "
            "page first, then click Connect Google again.</p>",
            status_code=400,
        )

    owner = _take_connect_ticket(request)
    fd_user = await db.get_user_by_id(owner) if owner else None
    if not fd_user:
        return _callback_html(
            ok=False,
            title="Google sign-in link expired",
            detail=(
                "This link is expired, already used, or was opened outside the "
                "Flight Deck tab that created it. Reload Flight Deck and click "
                "Connect again."
            ),
            status_code=401,
        )

    resp = begin_login(
        request, owner=owner, client_id=eff["client_id"], scopes=eff["scopes"],
        # Named on the callback page, so a mis-bind is visible.
        label=str(fd_user.get("email") or fd_user.get("display_name") or owner),
    )
    resp.delete_cookie(  # spent
        _TICKET_COOKIE, path=_STATE_COOKIE_PATH, secure=_state_cookie_secure(request),
        httponly=True, samesite="strict",
    )
    return resp


def begin_login(
    request: Request, *, owner: str, client_id: str, scopes: list[str], label: str,
) -> RedirectResponse:
    """The redirect to Google's consent screen for *owner*, asking *scopes*:
    a PKCE state bound to this browser (the state cookie), which /callback
    spends. The caller has already settled who *owner* is — a connect ticket
    (/login) or a serving deck's connect link (serving_connect.py)."""
    _purge_stale_pending()
    state = secrets.token_urlsafe(32)
    browser = secrets.token_urlsafe(32)
    verifier, challenge = generate_pkce_pair()
    _pending_oauth[state] = {
        "verifier": verifier,
        "ts": time.time(),
        "owner": owner,
        "fd_user": label,
        "browser": browser,
    }
    auth_url = build_authorization_url(
        client_id=client_id,
        redirect_uri=_redirect_uri(request),
        scopes=scopes,
        state=state,
        code_challenge=challenge,
    )
    resp = RedirectResponse(auth_url, status_code=302)
    secure = _state_cookie_secure(request)
    resp.set_cookie(
        key=_STATE_COOKIE,
        value=browser,
        max_age=_PENDING_TTL,
        httponly=True,
        samesite="lax",  # sent on Google's top-level redirect back to /callback
        path=_STATE_COOKIE_PATH,
        secure=secure,
    )
    return resp


def _started_in_this_browser(request: Request, pending: dict[str, Any]) -> bool:
    return _same_secret(str(pending.get("browser") or ""), request.cookies.get(_STATE_COOKIE, ""))


@router.get("/callback")
async def google_callback(request: Request) -> HTMLResponse:
    """Handle Google's redirect, exchange the code, store tokens.

    The state is single-use, expires with the cookie, and must come back in the
    browser that started it (the cookie /login set) — see ``_pending_oauth``.
    """
    resp = await _complete_callback(request)
    resp.delete_cookie(
        _STATE_COOKIE,
        path=_STATE_COOKIE_PATH,
        secure=_state_cookie_secure(request),
        httponly=True,
        samesite="lax",
    )
    return resp


async def _complete_callback(request: Request) -> HTMLResponse:
    state = request.query_params.get("state", "")
    pending = _pending_oauth.pop(state, None) if state else None
    if pending and time.time() - float(pending.get("ts") or 0) > _PENDING_TTL:
        pending = None

    error = request.query_params.get("error")
    if error:
        desc = request.query_params.get("error_description", error)
        return _callback_html(ok=False, title="OAuth error", detail=desc)

    code = request.query_params.get("code", "")
    if not code or not state:
        return _callback_html(ok=False, title="Missing code or state")

    if not pending:
        return _callback_html(ok=False, title="Invalid or expired state, please try again.")

    if not _started_in_this_browser(request, pending):
        log.warning("Google OAuth callback refused: state not started in this browser")
        return _callback_html(
            ok=False,
            title="Sign-in not started in this browser",
            detail=(
                "This Google sign-in was started from a different browser (or "
                "its sign-in cookie was blocked), so nothing was saved. Open "
                f"Flight Deck at {_redirect_uri(request).rsplit('/fd/', 1)[0]} "
                "in this browser and click Connect Google again."
            ),
            status_code=400,
        )

    owner = str(pending.get("owner") or "")
    if not owner:  # /login always records one; never guess an owner here
        return _callback_html(ok=False, title="Invalid or expired state, please try again.")

    db = get_db()
    user_cfg = await _load_user_config(db)
    if not user_cfg["client_id"] or not user_cfg["client_secret"]:
        return _callback_html(
            ok=False,
            title="Google OAuth credentials were removed mid-flow.",
        )
    client_id = user_cfg["client_id"]
    client_secret = user_cfg["client_secret"]

    try:
        tokens = await exchange_code_for_tokens(
            code=code,
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=_redirect_uri(request),
            code_verifier=pending["verifier"],
        )
    except Exception as exc:
        log.error("Google OAuth token exchange failed: %s", exc)
        return _callback_html(ok=False, title="Token exchange failed", detail=str(exc))

    try:
        user = await fetch_user_info(tokens.access_token)
    except Exception as exc:
        log.warning("Failed to fetch Google user info: %s", exc)
        user = {}

    await _store_tokens(db, owner, tokens)
    await db.set_system_setting(_K_TOKEN_MODE, "custom")
    if user:
        await _store_user(db, owner, user)

    if serving_deck.active():
        from captain_claw.flight_deck import serving_connect

        if await serving_connect.account_changed(owner, "google", connected=True):
            return _callback_html(
                ok=True, title="Connected",
                detail=f"Your assistant can now use {user.get('email') or 'your Google account'}.",
            )
    return _callback_html(
        ok=True,
        title="Connected",
        detail=(
            f"Linked {user.get('email') or 'your Google account'} to Flight Deck "
            f"user {pending.get('fd_user') or owner}"
        ),
        email=user.get("email", ""),
    )


@router.post("/logout")
async def google_logout(_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    """Revoke this user's tokens and clear their stored Google OAuth state.

    Google revokes a whole (account, client) grant, so when another user on
    this deck connected the SAME Google account under the shared client, the
    Google-side revoke is skipped — it would kill their connection too. This
    user's local state is cleared either way.
    """
    db = get_db()
    uid = _effective_owner(_user)
    tokens = await _load_tokens(db, uid)
    if tokens and not await _account_held_by_another_user(db, uid):
        if tokens.refresh_token:
            await revoke_token(tokens.refresh_token)
        elif tokens.access_token:
            await revoke_token(tokens.access_token)
    await _clear_oauth_state(db, uid)
    return {"disconnected": True}


# ── agent-facing endpoint ───────────────────────────────────────────


def _authorize_agent_call(request: Request) -> None:
    """Gate /access_token and /credentials for captain-claw agents.

    The same transport rule as the agent-route guard in ``server``
    (``_agent_caller_ok``): this deck's own agent secret in ``X-Agent-Secret``
    (``FD_AGENT_SHARED_SECRET`` or the per-deck ``agent_secret`` file), or a
    loopback caller — except under ``FD_LOCKDOWN``, where the secret is
    mandatory even from loopback (a same-host TLS proxy would otherwise launder
    remote callers into "loopback").

    Loopback stays trusted otherwise: FD-spawned agents send the secret only
    when ``FD_AGENT_SHARED_SECRET`` is set in their (inherited) env. This only
    proves the caller is *an* agent — never *which* one; that's
    :func:`_agent_owner`, which fails closed.
    """
    from captain_claw.flight_deck.server import _agent_caller_ok

    if not _agent_caller_ok(request):
        raise HTTPException(
            status_code=401,
            detail=(
                "Unauthorized agent call — this Flight Deck requires its agent "
                "secret (X-Agent-Secret) from this caller"
            ),
        )


def _is_browser_request(request: Request) -> bool:
    """Browsers stamp every fetch with ``Origin`` (cross-origin) and/or the
    ``Sec-Fetch-*`` metadata headers; captain-claw agents (httpx) send none."""
    names = {str(k).lower() for k in request.headers.keys()}
    return "origin" in names or any(n.startswith("sec-fetch-") for n in names)


async def _sole_user(db: FlightDeckDB) -> str:
    """The deck's only user when exactly one exists, else ""."""
    try:
        if await db.count_users() != 1:
            return ""
        users = await db.list_users(limit=1)
    except Exception:
        return ""
    return str(users[0].get("id") or "") if users else ""


async def _agent_owner(request: Request, *, service: str = "Google") -> str:
    """Which user's Google connection an agent call should use, or 403.

    *service* only names the connection in the refusal text (the Microsoft
    routes reuse this resolver).

    Resolved ONLY from this deck's own records, never from the agent's word:

    * Auth disabled → 403, except on the desktop deck (``_require_auth_deck``
      refuses first; this keeps a direct call from ever handing out the tokens
      of a sign-in-off deck that isn't one). There every agent this deck
      spawned belongs to the local user.
    * A browser request (``Origin`` / ``Sec-Fetch-*``) is refused outright — a
      web page must never read a token, refresh token or client secret.
    * ``X-Agent-Auth`` — the per-agent ``web_auth`` token FD minted at spawn —
      must be one THIS deck issued (its process registry, or a container with
      its deck label; see ``server._resolve_agent_identity_by_auth``). Missing
      or unknown → 403: loopback and the shared secret prove *an* agent, not
      whose, and another deck's agent on this host presents a token this deck
      never issued. (No source-port rung: the request's client port is the
      caller's ephemeral outbound port.)
    * A recorded owner must still be a user of this deck. A token this deck
      issued with NO recorded owner (or the auth-off deck's synthetic ``local``
      one; pre-owner records) maps to the only user of a single-user deck, else
      a distinct 403 telling the user to respawn — never the primary owner.
    """
    if not _connections_available():
        raise HTTPException(status_code=403, detail=_AUTH_OFF_DETAIL)
    if _is_browser_request(request):
        raise HTTPException(
            status_code=403,
            detail="This endpoint is for Flight Deck agents, not browsers",
        )
    token = request.headers.get("X-Agent-Auth", "")
    if not token:
        raise HTTPException(
            status_code=403,
            detail=(
                "Flight Deck can't identify this agent (no X-Agent-Auth) — only "
                f"agents spawned by this Flight Deck can use its {service} "
                "connections; respawn it from Flight Deck"
            ),
        )
    try:
        from captain_claw.flight_deck.server import _resolve_agent_identity_by_auth

        matched, owner = _resolve_agent_identity_by_auth(token)
    except Exception as exc:  # fail closed; never log the token
        log.warning("Agent identity lookup failed: %s", type(exc).__name__)
        matched, owner = False, ""
    if not matched:
        raise HTTPException(
            status_code=403,
            detail="Unknown agent — it was not spawned by this Flight Deck",
        )

    db = get_db()
    owner = str(owner or "")
    if owner and await db.get_user_by_id(owner):
        return owner
    # "local" is the synthetic tenant an auth-disabled deck records — no owner
    # as far as this (now auth-enabled) deck's users go.
    if owner and owner != _LOCAL_USER["id"]:
        raise HTTPException(
            status_code=403,
            detail="This agent's owner is no longer a user of this Flight Deck",
        )
    sole = await _sole_user(db)
    if sole:
        return sole
    raise HTTPException(
        status_code=403,
        detail=(
            "Flight Deck can't attribute this agent to a user — respawn it "
            "from Flight Deck"
        ),
    )


# Surfaced verbatim by the agent's Google tools (google_oauth_manager), so it
# says what the user can do about it.
_REFRESH_FAILED = (
    "Could not refresh the Google access token — if this persists, reconnect "
    "Google in Flight Deck → Connections → Google"
)


# A refresh token Google refused for good (invalid_grant: revoked, expired, the
# password changed): keyed by user, with a fingerprint of that token. Every
# caller (agent mail, auto-reply, the passive inbox, event sources) used to try
# it again on every pass — one deck refreshed a token dead for a month every
# minute. Reconnecting stores a new refresh token, which is tried again.
_DEAD_REFRESH: dict[str, str] = {}
# Any other refresh failure (Google down, a network blip): not again for a while.
_REFRESH_RETRY_S = 300.0
_REFRESH_PAUSED: dict[str, float] = {}
RECONNECT_REF = "google_reconnect"


def _token_mark(refresh_token: str) -> str:
    import hashlib

    return hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()[:12]


def _refresh_error(exc: Exception) -> tuple[int, str]:
    """(HTTP status, Google's error code) of a failed refresh; (0, "") when
    there was no answer."""
    resp = getattr(exc, "response", None)
    status = int(getattr(resp, "status_code", 0) or 0)
    code = ""
    try:
        body = resp.json() if resp is not None else {}
        code = str(body.get("error") or "") if isinstance(body, dict) else ""
    except Exception:  # noqa: BLE001 — not JSON
        code = ""
    return status, code


async def _tell_reconnect(user_id: str, mark: str) -> None:
    """One Line item: Google needs reconnecting (once per dead token)."""
    try:
        from captain_claw.flight_deck import line

        await line.post_once(
            user_id, "deck", "Reconnect Google",
            "Google stopped accepting this deck's access to your account (the sign-in was "
            "revoked or has expired). Mail, Drive and Calendar for your agents are paused "
            "until you reconnect it in Connections → Google.",
            bell_type="info", needs_you=True, source="Flight Deck", trust="deck",
            ref_type=RECONNECT_REF, ref_id=mark,
        )
    except Exception as exc:  # noqa: BLE001 — a notice, never a failed call
        log.debug("Google reconnect notice not posted", error=str(exc))


def google_needs_reconnect(user_id: str) -> bool:
    """Whether *user_id*'s stored Google sign-in was refused for good."""
    return _tenant(user_id) in _DEAD_REFRESH if user_id else False


async def _refresh_if_needed(
    db: FlightDeckDB,
    user_id: str,
    client: dict[str, Any],
    tokens: GoogleOAuthTokens,
) -> GoogleOAuthTokens | None:
    """Refresh *tokens* when near expiry; persist the new pair for *user_id*.

    *client* must be the OAuth client that originally minted the
    refresh token (use :func:`_token_client`). A refresh token Google refused
    for good isn't tried again (the user is told once); any other failure
    waits ``_REFRESH_RETRY_S`` before the next try.
    """
    if not tokens.is_expired():
        return tokens
    if not tokens.refresh_token:
        return None
    mark = _token_mark(tokens.refresh_token)
    if _DEAD_REFRESH.get(user_id) == mark:
        return None
    _DEAD_REFRESH.pop(user_id, None)   # a new refresh token: reconnected
    if time.time() < _REFRESH_PAUSED.get(user_id, 0.0):
        return None
    try:
        fresh = await refresh_access_token(
            refresh_token=tokens.refresh_token,
            client_id=client["client_id"],
            client_secret=client["client_secret"],
        )
    except Exception as exc:
        status, code = _refresh_error(exc)
        if status == 400 and code == "invalid_grant":
            _DEAD_REFRESH[user_id] = mark
            log.warning("Google sign-in refused for good; not refreshing until reconnected",
                        owner=user_id, error=code)
            await _tell_reconnect(user_id, mark)
        else:
            _REFRESH_PAUSED[user_id] = time.time() + _REFRESH_RETRY_S
            log.warning("Google token refresh failed", owner=user_id, status=status,
                        error=code or type(exc).__name__, retry_in_s=int(_REFRESH_RETRY_S))
        return None
    _REFRESH_PAUSED.pop(user_id, None)
    await _store_tokens(db, user_id, fresh)
    return fresh


async def granted_google_scopes(user_id: str) -> set[str]:
    """FD-side, no network: the scopes *user_id*'s stored Google sign-in
    granted (empty when not connected)."""
    if not user_id or not _connections_available():
        return set()
    try:
        tokens = await _load_tokens(get_db(), _tenant(user_id))
    except Exception:  # noqa: BLE001
        return set()
    return set(str(getattr(tokens, "scope", "") or "").split()) if tokens else set()


@router.get("/access_token")
async def google_access_token(request: Request) -> dict[str, Any]:
    """Return a currently-valid access token for the calling agent's owner —
    or, during a shared-agent member's turn (``X-FD-Speaker-Grant``), for that
    MEMBER, if they turned Google on for this agent (never the owner then)."""
    _authorize_agent_call(request)
    acting = await speaker_grants.acting_member(request, google=True)
    db = get_db()
    owner = acting.user_id if acting else await _agent_owner(request)
    if acting is not None:
        log.info("Google token issued for a shared-agent member's turn",
                 agent=acting.slug, owner=acting.owner, member=acting.user_id)
    client = await _token_client(db)
    if not client:
        raise HTTPException(status_code=404, detail="Google OAuth not configured")
    tokens = await _load_tokens(db, owner)
    if not tokens:
        raise HTTPException(status_code=404, detail="No stored Google OAuth tokens")
    tokens = await _refresh_if_needed(db, owner, client, tokens)
    if not tokens:
        raise HTTPException(status_code=401, detail=_REFRESH_FAILED)
    return {
        "access_token": tokens.access_token,
        "token_type": tokens.token_type,
        "expires_at": tokens.expires_at,
        "scope": tokens.scope,
    }


@router.get("/agent_status")
async def google_agent_status(request: Request) -> dict[str, Any]:
    """Can the calling agent use Google right now — ``{"connected", "enabled"}``.

    No network, no tokens, no scopes. On a shared-agent member's turn it answers
    for the MEMBER: ``enabled`` is their opt-in for this agent, ``connected``
    whether they connected their own Google (only looked at when enabled).
    Otherwise for the agent's owner, always enabled. ``gmail_send_attachments``
    says this deck's /gmail/send takes files — an agent checks it first, since
    an older deck would send the email without them. ``mail_signature`` — only
    when one is set — is the user's agentic signature (the member's on their
    turn), which google_mail adds to the end of every draft.
    """
    _authorize_agent_call(request)
    acting = await speaker_grants.acting_member(request, google=False)
    db = get_db()
    if acting is not None:
        enabled = await speaker_grants.google_opted_in(
            db, acting.user_id, acting.agent_ref, acting.owner)
        connected = enabled and await is_google_connected(acting.user_id)
        out = {"connected": bool(connected), "enabled": bool(enabled),
               "gmail_send_attachments": True}
        user_id = acting.user_id
    else:
        user_id = await _agent_owner(request)
        out = {"connected": bool(await is_google_connected(user_id)), "enabled": True,
               "gmail_send_attachments": True}
    signature = await mail_signature.load(db, user_id, mail_signature.GOOGLE_KEY)
    if signature:
        out["mail_signature"] = signature
    return out


@router.get("/credentials")
async def google_credentials(request: Request) -> dict[str, Any]:
    """Return full ``authorized_user`` credentials for LiteLLM / Vertex.

    Intended for captain-claw agents wiring up the Gemini provider via
    LiteLLM's Vertex AI path. Requires that the user has supplied a
    ``project_id`` alongside their ``client_id`` / ``client_secret``.

    Not on a serving deck: its users' model calls run on the deck's own
    keys, and the deck's Google app secret never reaches a user's process.
    """
    from captain_claw.flight_deck import serving_deck

    if serving_deck.active():
        raise HTTPException(status_code=404, detail=serving_deck.REFUSED)
    _authorize_agent_call(request)
    db = get_db()
    owner = await _agent_owner(request)
    client = await _token_client(db)
    if not client:
        raise HTTPException(status_code=404, detail="Google OAuth not configured")
    if not client["supports_vertex"]:
        raise HTTPException(
            status_code=409,
            detail=(
                "Vertex AI requires a Google Cloud project_id. Add one to "
                "your Google OAuth credentials on the Connections page."
            ),
        )
    tokens = await _load_tokens(db, owner)
    if not tokens:
        raise HTTPException(status_code=404, detail="No stored Google OAuth tokens")
    tokens = await _refresh_if_needed(db, owner, client, tokens)
    if not tokens:
        raise HTTPException(status_code=401, detail=_REFRESH_FAILED)
    return {
        "credentials": tokens.to_vertex_credentials_json(
            client_id=client["client_id"],
            client_secret=client["client_secret"],
        ),
        "project_id": client["project_id"],
        "location": client["location"],
    }


# ── callback HTML ───────────────────────────────────────────────────


def _callback_html(
    *,
    ok: bool,
    title: str,
    detail: str = "",
    email: str = "",
    status_code: int = 200,
    message_type: str = "captain-claw-google-oauth",
    back_to: str = "/",
) -> HTMLResponse:
    """Render a popup-aware confirmation page.

    *message_type* is the ``type`` the opener's listener filters on (the
    Microsoft routes post ``captain-claw-microsoft-oauth``).

    Tries to ``postMessage`` the result to a same-origin ``window.opener`` (the
    Flight Deck tab) and close itself. Falls back to a redirect to ``/`` for
    the full-tab flow — except on the desktop deck, whose sign-in runs in the
    system browser: there the page stays and sends the user back to the app
    (which watches the connection), rather than open the deck in the browser.

    *detail* can be attacker-chosen (``/callback?error_description=…`` is
    unauthenticated), so everything is HTML-escaped for the markup and
    JSON-encoded for the script with ``<``, ``>`` and ``&`` as ``\\u`` escapes —
    no value can close the ``<script>`` or open a comment. A nonce CSP blocks
    any script that isn't ours, and the result is only posted to this page's
    own origin, never ``'*'``.
    """
    status_word = "success" if ok else "error"
    payload = json.dumps(
        {
            "type": message_type,
            "status": status_word,
            "title": title,
            "detail": detail,
            "email": email,
        },
        ensure_ascii=True,
    )
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    h_title = html.escape(title)
    h_detail = html.escape(detail)
    nonce = secrets.token_urlsafe(16)
    # The desktop deck's browser tab, and a serving deck's (its people never
    # use the deck itself), stay put; the full-tab flow lands back on the deck.
    stays = _fd_desktop_deck() or serving_deck.active()
    h_close = "Close this tab and go back to the app." if stays else "You can close this window."
    # *back_to* (a path of ours: a public page's address) is where the
    # full-tab flow lands; encoded like the payload.
    plain = back_to.startswith("/") and not back_to.startswith("//") and all(
        c.isascii() and (c.isalnum() or c in "/-_.") for c in back_to)
    back = json.dumps(back_to if plain else "/")
    back = back.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    fallback = "" if stays else f"setTimeout(function(){{ window.location.href = {back}; }}, 1500);"

    page = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{h_title}</title>
<style>
body{{background:#0d1117;color:#e6edf3;font-family:-apple-system,system-ui,sans-serif;
display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;}}
.box{{text-align:center;padding:2rem;}}
.box h2{{margin:0 0 0.5rem;font-weight:600;}}
.box p{{color:#8b949e;margin:0;}}
.ok{{color:#3fb950;}}
.err{{color:#f85149;}}
</style>
</head>
<body>
<div class="box">
<h2 class="{'ok' if ok else 'err'}">{h_title}</h2>
<p>{h_detail}</p>
<p style="margin-top:1rem;font-size:0.8rem;">{h_close}</p>
</div>
<script nonce="{nonce}">
(function() {{
  var payload = {payload};
  var origin = window.location.origin;
  var opener = window.opener;
  if (opener && !opener.closed) {{
    try {{
      // Throws for a cross-origin opener: then leave this page up.
      if (opener.location.origin === origin) {{
        opener.postMessage(payload, origin);
        setTimeout(function(){{ window.close(); }}, 400);
      }}
    }} catch (e) {{}}
    return;
  }}
  {fallback}
}})();
</script>
</body>
</html>"""
    return HTMLResponse(
        content=page,
        status_code=status_code,
        headers={
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; "
                f"script-src 'nonce-{nonce}'; base-uri 'none'; "
                "form-action 'none'; frame-ancestors 'none'"
            ),
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
        },
    )
