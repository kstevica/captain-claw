"""Studio on the server (creators.py §Studio): a creator who works only in
Studio reaches only the routes Studio uses.

Who: someone :func:`creators.studio_state` puts in Studio (creators mode on, not
an admin, a creator — or suspended, or with pages of their own) while the
deck's ``creators_full_captain`` is off. The frontend shows them nothing else;
this guard makes the deck's own routes agree, so a token from their session
opens nothing Studio doesn't. With "Open full Captain" allowed it's off: they
may use the whole Captain as anyone on the deck.

What they keep (:data:`ROUTE_GROUPS`): signing in and their own account; the
deck's look, their usage meter, their Line and bell; Studio itself, their
public pages and what those pages hold (visitors, codes, apps, entries, shared
files); making an agent from the deck's templates and teaching it (setup,
knowledge, exams, practice, lessons); chatting with their own agents, the
files those chats make and their pictures and names; and an agent's start,
stop and removal. Everything else of the deck — the console, other people's
things, connections, Crew, Course, the Library, the deck's settings and keys,
reading or changing an agent's configuration — answers 403 (a WebSocket closes
with 4403 before it opens).

How: one pure-ASGI middleware in front of every route (server.py), like the
member and serving guards. A request on an allowed route passes untouched;
another one that carries a deck session (Authorization: Bearer, ``fd_token``
or ``token``: an access token, an MCP connector's token or a personal access
token) has its user looked up — cached for a few seconds — and is refused
when they work only in Studio. A request without a session is left to the
route's own checks. Agents' own calls to the deck (X-Agent-Auth, the agent
secret) carry no person's session and aren't touched.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from typing import Any
from urllib.parse import parse_qs

from captain_claw.logging import get_logger

log = get_logger(__name__)

REFUSED = "Studio doesn't open this. Ask an admin if you need the full Captain."
WS_REFUSED_CODE = 4403
CACHE_TTL_S = 10.0
CACHE_MAX = 20_000


# ── What Studio uses ─────────────────────────────────────────────────────
# Route groups a Studio-only creator may call, by what they're for (from what
# the Studio layout and the app shell around it call). Each entry is a path
# pattern: "{}" stands for one segment, and the pattern also covers what's
# under it ("/fd/quota" matches "/fd/quota/reset", not "/fd/quotas"). "=" in
# front: that path only, nothing under it. "GET " in front: reads only (GET,
# HEAD). Ownership is each route's own check; this only says which routes.

ROUTE_GROUPS: dict[str, tuple[str, ...]] = {
    # Signing in and out, their own account, the deck's look and settings sync.
    "session": (
        "/fd/auth", "GET /fd/branding", "/fd/settings", "=/fd/system/update/notice",
        "/fd/public-shares",
    ),
    # Usage meter, own keys, the bell and the Line, lessons waiting for them.
    "usage_and_inbox": (
        "/fd/quota", "/fd/byok", "/fd/notifications", "/fd/line", "/fd/lesson-proposals",
        "/fd/autonomy/actions",
    ),
    # Studio itself: their agents, pages, profile as a creator, terms.
    "studio": (
        "/fd/studio", "GET /fd/archetypes", "=/fd/spawn-process",
    ),
    # Their public pages and what those hold; the visitors' own surface.
    "public_pages": (
        "/fd/public-agents", "/fd/public", "/fd/agent-apps", "/fd/app-frames",
        "GET /fd/shared-agents", "/fd/shares",
        # A page's own Telegram bot (its Settings, TelegramCard).
        "/fd/public-telegram",
    ),
    # Their agents: the list, start/stop/restart/remove, name, picture, model
    # and how it works (its raw configuration only read).
    "agents": (
        "=/fd/processes", "=/fd/processes/{}", "/fd/processes/{}/start", "/fd/processes/{}/stop",
        "/fd/processes/{}/restart", "/fd/processes/{}/identity",
        "/fd/agent-avatars", "/fd/agent-model", "/fd/agent-instructions", "GET /fd/agent-config",
        "/fd/agent-mode", "/fd/agent-drive", "/fd/agent-task-rephrase", "/fd/agent-course-check",
        "/fd/agent-model-switch", "/fd/agent-team-up", "/fd/agent-eco-mode",
        "/fd/agent-tool-search", "/fd/agent-reasoning", "/fd/colleagues", "/fd/agent-insights",
        "/fd/agent-skills",
    ),
    # Chatting with their own agents, and what the chat shows or makes.
    "chat": (
        "/fd/agent-ws", "/fd/chat/sessions", "GET /fd/council/stuck-markers",
        "/fd/agent-files", "/fd/agent-file-upload", "/fd/agent-file-view",
        "/fd/agent-file-download", "/fd/agent-file-save", "/fd/agent-datastore",
        "/fd/queue/plan", "/fd/queue/continue", "/fd/queue/expand", "/fd/agent-lessons",
        "=/fd/anonymize/reveal", "/fd/bat/runs", "=/fd/bat/start", "/fd/payments",
        # Their agents' questions for them (ask_user, request_secret): the
        # dialog every signed-in tab shows (PersonAsks, outside Studio).
        "/fd/asks",
    ),
    # Teaching an agent: setup, documents, knowledge, exams (and loops of
    # them, held to STUDIO_ROUNDS × STUDIO_COUNT), practice, packages.
    "training": (
        "/fd/agent-preset", "/fd/agent-knowledge", "/fd/agent-exam", "/fd/agent-exam-loop", "/fd/agent-practice",
        "/fd/agent-package", "GET /fd/file-library/files",
    ),
    # The account menu: their profile and their own connections.
    "profile_and_connections": (
        "/fd/profile", "/fd/context-packs", "/fd/web-search/chrome", "/fd/web-fetch/chrome",
        "/fd/google", "/fd/microsoft", "/fd/imap", "/fd/telegram-shared", "/fd/telegram-inbox",
        "/fd/whatsapp-web", "/fd/mcp/servers", "=/fd/mcp/probe", "/fd/mcp/oauth",
        "=/fd/mcp/api/openapi", "/fd/mcp-tokens", "/fd/oauth-grants", "/fd/links", "/fd/a2a-remotes",
        "GET /fd/fleet", "/fd/jev", "/fd/soniox", "/fd/external-memory",
        "/fd/autonomy/notify", "/fd/autonomy/whatsapp", "/fd/browsers", "/fd/browser-recordings", "/fd/mac-hands",
        "GET /fd/clip/extension.zip", "GET /fd/clip/mac-app.zip", "GET /fd/clip/win-app.zip",
        "GET /fd/vfs/projects", "GET /fd/vfs/list",
    ),
}

_READS = frozenset({"GET", "HEAD"})


class _Pattern:
    __slots__ = ("reads_only", "parts", "exact")

    def __init__(self, entry: str) -> None:
        self.reads_only = entry.startswith("GET ")
        if self.reads_only:
            entry = entry[4:]
        self.exact = entry.startswith("=")
        if self.exact:
            entry = entry[1:]
        self.parts = tuple(_norm(entry).strip("/").split("/"))

    def matches(self, method: str, parts: tuple[str, ...]) -> bool:
        if self.reads_only and method not in _READS:
            return False
        if len(parts) < len(self.parts) or (self.exact and len(parts) != len(self.parts)):
            return False
        return all(p == "{}" or p == q for p, q in zip(self.parts, parts, strict=False))


def _norm(path: str) -> str:
    return path.rstrip("/") or "/"


def _compile(groups: dict[str, tuple[str, ...]]) -> dict[str, list[_Pattern]]:
    """The patterns by the segment after /fd/ (a request is matched only
    against those under its own)."""
    out: dict[str, list[_Pattern]] = {}
    for entries in groups.values():
        for entry in entries:
            pattern = _Pattern(entry)
            out.setdefault(pattern.parts[1] if len(pattern.parts) > 1 else "", []).append(pattern)
    return out


_BY_FEATURE = _compile(ROUTE_GROUPS)


def set_groups(groups: dict[str, tuple[str, ...]]) -> None:
    """Replace the allowed groups (tests)."""
    global _BY_FEATURE
    ROUTE_GROUPS.clear()
    ROUTE_GROUPS.update(groups)
    _BY_FEATURE = _compile(ROUTE_GROUPS)


def path_allowed(path: str, method: str = "GET") -> bool:
    """Whether a Studio-only creator may call ``method path``. Anything
    outside ``/fd/`` (the app's pages and assets, a public page) is always
    allowed: those hold nothing of the deck's behind a session."""
    path = _norm(path)
    if not path.startswith("/fd/"):
        return path != "/fd"
    parts = tuple(path.strip("/").split("/"))
    method = (method or "GET").upper()
    return any(p.matches(method, parts) for p in _BY_FEATURE.get(parts[1], ()))


def refused_paths(calls: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Those of ``(method, path)`` a Studio-only creator may not call."""
    return [(m, p) for m, p in calls if not path_allowed(p, m)]


# ── Who works only in Studio ─────────────────────────────────────────────

_cache: dict[str, tuple[bool, float]] = {}


def forget(user_id: str | None = None) -> None:
    """Drop what's cached about ``user_id`` (everyone's when None): their
    role, creator mark or the deck's creators settings changed."""
    if user_id is None:
        _cache.clear()
    else:
        _cache.pop(str(user_id), None)


async def studio_only(db, user_id: str) -> bool:
    """Whether ``user_id`` works only in Studio now (cached CACHE_TTL_S)."""
    uid = str(user_id or "")
    if not uid:
        return False
    now = time.monotonic()
    hit = _cache.get(uid)
    if hit is not None and hit[1] > now:
        return hit[0]
    from captain_claw.flight_deck import creators, public_agents

    only = False
    if public_agents.public_active():
        user = await db.get_user_by_id(uid)
        if user and not creators.is_admin(user):
            cfg = await creators.deck_config(db)
            if cfg.get("creators_mode") in ("all", "selected") and not cfg.get("creators_full_captain"):
                pages = bool(await db.list_public_agents(uid))
                only = creators.in_studio(user, cfg, has_pages=pages)
    if len(_cache) >= CACHE_MAX:
        _cache.clear()
    _cache[uid] = (only, now + CACHE_TTL_S)
    return only


# ── Whose session a request carries ──────────────────────────────────────


def _header(scope: dict, name: bytes) -> str:
    for item in scope.get("headers") or ():
        try:
            key, value = item[0], item[1]
        except Exception:  # noqa: BLE001
            continue
        if bytes(key).lower() == name:
            try:
                return bytes(value).decode("latin-1")
            except Exception:  # noqa: BLE001
                return ""
    return ""


def _token(scope: dict) -> str:
    auth = _header(scope, b"authorization")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    raw = scope.get("query_string") or b""
    try:
        query = parse_qs(raw.decode("latin-1") if isinstance(raw, bytes | bytearray) else str(raw))
    except Exception:  # noqa: BLE001
        return ""
    for key in ("fd_token", "token"):
        if query.get(key):
            return str(query[key][0])
    return ""


async def session_user_id(db, token: str) -> str:
    """The person a deck session names: an access token, an MCP connector's
    token or a personal access token. "" for anything else (a visitor's
    token, a served agent's, garbage)."""
    if not token:
        return ""
    from fastapi import HTTPException

    from captain_claw.flight_deck import auth

    if token.startswith(auth.PAT_PREFIX):
        try:
            row = await db.get_pat_by_hash(auth.hash_token(token))
        except Exception:  # noqa: BLE001
            return ""
        return str((row or {}).get("user_id") or "")
    mcp = auth.decode_mcp_access_token(token)
    if mcp is not None:
        return str(mcp.get("sub") or "")
    try:
        return str(auth.decode_access_token(token).get("sub") or "")
    except HTTPException:
        return ""


# ── The guard ────────────────────────────────────────────────────────────


def _scope_path(scope: dict) -> str:
    path = str(scope.get("path") or "")
    root = str(scope.get("root_path") or "")
    if root and path.startswith(root):
        path = path[len(root):]
    return path


async def refused(scope: dict) -> bool:
    """Whether this request is a Studio-only creator's, off Studio's routes."""
    method = "GET" if scope.get("type") == "websocket" else str(scope.get("method") or "GET")
    if path_allowed(_scope_path(scope), method):
        return False
    token = _token(scope)
    if not token:
        return False
    from captain_claw.flight_deck.auth import _fd_auth_enabled, get_db

    if not _fd_auth_enabled():
        return False
    try:
        db = get_db()
        uid = await session_user_id(db, token)
        return bool(uid) and await studio_only(db, uid)
    except Exception as exc:  # noqa: BLE001 — the route's own checks still run
        log.warning("Studio guard could not check a request", error=type(exc).__name__)
        return False


class StudioGuardMiddleware:
    """Refuse a Studio-only creator off Studio's routes (HTTP 403, WebSocket
    close 4403 before accept). Pure ASGI; never reads a body."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        kind = scope.get("type")
        if kind not in ("http", "websocket") or not await refused(scope):
            await self.app(scope, receive, send)
            return
        path = _scope_path(scope)
        log.info("Studio-only creator refused off Studio's routes",
                 method=str(scope.get("method") or "WS"), path=path)
        if kind == "websocket":
            await send({"type": "websocket.close", "code": WS_REFUSED_CODE})
            return
        body = json.dumps({"detail": REFUSED}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})
