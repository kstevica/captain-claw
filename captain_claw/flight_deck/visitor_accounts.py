"""A public agent's visitors on their own accounts (public agents plan §5.15).

With §5.14 a visitor's call goes out on the owner's connection. A server
whose record carries ``visitor_auth`` instead takes each visitor's own
credential for their calls, so the other system knows who it's talking to:

- ``mode: "key"``: the visitor gives their own key (``kind`` bearer, header,
  query (APIs only) or basic) in a masked box on the page.
- ``mode: "oauth"``: the visitor signs in. An MCP server's sign-in is found
  as the owner's is (``mcp_client_oauth``: discovery, client registration,
  PKCE); an API names its endpoints and the client the owner registered.

What Flight Deck keeps (``public_visitor_accounts``, one row per guest and
server) is sealed with the deck's data key (``fd_crypto``) and remembers the
address and kind it was made for. It never reaches the agent, the chat, the
console or a log; the owner sees only how many visitors connected.

For a visitor's call the credential replaces the owner's sign-in (the
record's fixed headers still go). Without one the call doesn't go out: the
agent gets a tool error saying how the visitor connects, and their open page
a "Connect" card.
"""

from __future__ import annotations

import asyncio
import base64
import re
import secrets
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from captain_claw.flight_deck import fd_crypto, mcp_client_oauth, mcp_storage
from captain_claw.flight_deck.mcp_transport import MCPTransportError
from captain_claw.logging import get_logger

log = get_logger(__name__)

MODES = ("", "key", "oauth")
KEY_KINDS: dict[str, tuple[str, ...]] = {
    "http": ("bearer", "header", "basic"),
    "api": ("bearer", "header", "query", "basic"),
}
MAX_TITLE = 80
MAX_LABEL = 120
MAX_HELP = 300
MAX_KEY = 4096
MAX_USER = 256
MAX_CLIENT_ID = 300
MAX_SCOPE = 500
CALLBACK_PATH = "/fd/public/accounts/callback"
MESSAGE_TYPE = "captain-claw-visitor-account"
FRAME = "fd_account_needed"

# A header or query parameter name (an HTTP token); not one HTTP itself owns.
_NAME_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,100}$")
_RESERVED_HEADERS = frozenset({
    "host", "content-length", "content-type", "transfer-encoding", "connection",
    "mcp-session-id", "accept",
})
_MASK = "•" * 8

NOT_CONNECTED = (
    "{title}: the visitor hasn't connected their own account, so nothing was sent. "
    "Tell them they can connect it from the page's menu (Connected accounts). "
    "Never ask for their key or password in the chat."
)
SIGN_IN_AGAIN = (
    "{title}: the visitor's sign-in has ended, so nothing was sent. Tell them they can "
    "connect their account again from the page's menu (Connected accounts)."
)
NO_CRYPTO = "This deck can't keep visitors' accounts safely (encryption isn't available here)."


class VisitorAccountError(ValueError):
    """What a visitor did can't be done; the message is for them."""


class NeedsSignIn(MCPTransportError):
    """The visitor's sign-in is gone (refused refresh, or disconnected)."""


# ── The owner's setting on a server ───────────────────────────────────────


def _line(value: Any, limit: int) -> str:
    """One line of plain text, cut at ``limit``."""
    return " ".join(str(value or "").split())[:limit]


def _endpoint(value: Any, what: str) -> str:
    """An https address (http only for a local test host), no user info."""
    url = str(value or "").strip()
    if not url:
        raise ValueError(f"Fill in the {what}")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    local = host in ("localhost", "127.0.0.1", "::1") or host.endswith((".localhost", ".test"))
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ValueError(f"The {what} must start with https://")
    if not host or parts.username or parts.password or parts.fragment:
        raise ValueError(f"The {what} isn't a plain address")
    return url


def clean_config(raw: Any, transport: str, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """The owner's ``visitor_auth`` for a server, validated. ValueError (a
    message for the owner) otherwise. A masked or empty client secret keeps
    ``existing``'s."""
    if not isinstance(raw, dict) or not str(raw.get("mode") or ""):
        return {"mode": ""}
    mode = str(raw.get("mode") or "")
    if mode not in MODES:
        raise ValueError("Visitors sign in with their own key or their own sign-in")
    if transport not in KEY_KINDS:
        raise ValueError("Only an HTTP MCP server or an API can take visitors' own accounts")
    title = _line(raw.get("title"), MAX_TITLE)
    if mode == "key":
        kind = str(raw.get("kind") or "bearer")
        if kind not in KEY_KINDS[transport]:
            raise ValueError("A visitor's key goes as a bearer token, in a header"
                             + (", in the query" if transport == "api" else "")
                             + ", or as a user name and password")
        name = ""
        if kind in ("header", "query"):
            name = str(raw.get("name") or "").strip()
            if not _NAME_RE.match(name):
                raise ValueError(f"Name the {kind} that carries the visitor's key")
            if kind == "header" and name.lower() in _RESERVED_HEADERS | {"authorization"}:
                raise ValueError(f"The visitor's key can't go in the {name} header")
        default = "Your user name and password" if kind == "basic" else "Your key"
        return {"mode": "key", "title": title, "kind": kind, "name": name,
                "label": _line(raw.get("label"), MAX_LABEL) or default,
                "help": _line(raw.get("help"), MAX_HELP)}
    secret = str(raw.get("client_secret") or "")
    if not secret or set(secret) <= {"•", "*"}:
        old = existing if isinstance(existing, dict) and existing.get("mode") == "oauth" else {}
        secret = str(old.get("client_secret") or "")
    out = {"mode": "oauth", "title": title, "authorize_url": "", "token_url": "",
           "client_id": _line(raw.get("client_id"), MAX_CLIENT_ID), "client_secret": secret,
           "scope": _line(raw.get("scope"), MAX_SCOPE)}
    if transport == "api":
        out["authorize_url"] = _endpoint(raw.get("authorize_url"), "authorization address")
        out["token_url"] = _endpoint(raw.get("token_url"), "token address")
        if not out["client_id"]:
            raise ValueError("Fill in the client ID you registered with the API")
    if not out["client_id"]:
        out["client_secret"] = ""
    return out


def coerce_config(raw: Any, transport: str) -> dict[str, Any]:
    """A stored ``visitor_auth`` as far as it's valid (never raises)."""
    try:
        return clean_config(raw, transport, raw if isinstance(raw, dict) else None)
    except ValueError:
        return {"mode": ""}


def config(record: dict[str, Any] | None) -> dict[str, Any]:
    cfg = (record or {}).get("visitor_auth")
    return cfg if isinstance(cfg, dict) else {"mode": ""}


def mode(record: dict[str, Any] | None) -> str:
    return str(config(record).get("mode") or "")


def title(record: dict[str, Any]) -> str:
    return str(config(record).get("title") or "") or str(record.get("name") or "")


def masked_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """``visitor_auth`` for the owner's form: the client secret masked."""
    out = dict(cfg)
    if "client_secret" in out:
        out["client_secret_set"] = bool(out["client_secret"])
        out["client_secret"] = _MASK if out["client_secret"] else ""
    return out


def changed(old: dict[str, Any] | None, new: dict[str, Any]) -> bool:
    """Would ``new`` leave visitors' stored accounts unusable (another
    address, mode, or where a key goes)? Then they're dropped."""
    if not old:
        return False
    a, b = config(old), config(new)
    keep = ("mode", "kind", "name", "authorize_url", "token_url", "client_id")
    return (old.get("url") != new.get("url") or old.get("transport") != new.get("transport")
            or any(a.get(k, "") != b.get(k, "") for k in keep))


# ── Sealed storage ─────────────────────────────────────────────────────────


def _seal(value: dict[str, Any]) -> str:
    try:
        return fd_crypto.seal(value)
    except fd_crypto.CryptoUnavailable as exc:
        raise VisitorAccountError(NO_CRYPTO) from exc


def can_keep() -> bool:
    return fd_crypto.available()


async def credential(db: Any, guest_id: str, record: dict[str, Any]) -> dict[str, Any] | None:
    """The guest's account on ``record``'s server as it is now:
    ``{"data", "sealed", "connected_at"}``, or None. One made for another
    address or kind, or that no longer opens, is dropped."""
    name = str(record["name"])
    row = await db.get_visitor_account(guest_id, name)
    if not row:
        return None
    data: Any = None
    if row["kind"] == mode(record) and row["server_url"] == str(record.get("url") or ""):
        try:
            data = fd_crypto.unseal(row["sealed"])
        except Exception:  # noqa: BLE001 — a lost or changed data key
            data = None
    if not isinstance(data, dict):
        await db.delete_visitor_account(guest_id, name)
        return None
    return {"data": data, "sealed": row["sealed"], "connected_at": row["created_at"]}


def _secret_text(value: Any, what: str, limit: int) -> str:
    text = str(value or "").strip()
    if not text:
        raise VisitorAccountError(f"Enter your {what}")
    if len(text) > limit:
        raise VisitorAccountError(f"That {what} is too long")
    if any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise VisitorAccountError(f"Your {what} can't have line breaks or tabs")
    return text


async def save_key(db: Any, guest_id: str, record: dict[str, Any], key: Any, user: Any = "") -> None:
    """Keep the visitor's own key (and user name, for basic) for ``record``."""
    cfg = config(record)
    if cfg.get("mode") != "key":
        raise VisitorAccountError("This account doesn't take a key")
    secret = _secret_text(key, "password" if cfg.get("kind") == "basic" else "key", MAX_KEY)
    name = ""
    if cfg.get("kind") == "basic":
        name = _secret_text(user, "user name", MAX_USER)
        if ":" in name:
            raise VisitorAccountError("Your user name can't have a colon")
    await db.put_visitor_account(guest_id, str(record["name"]), kind="key",
                                 server_url=str(record.get("url") or ""),
                                 sealed=_seal({"key": secret, "user": name}))
    log.info("A visitor connected their own key", server=record["name"])


async def save_tokens(db: Any, guest_id: str, record: dict[str, Any], tokens: dict[str, Any],
                      pending: dict[str, Any]) -> None:
    discovered = pending.get("discovered") or {}
    data = {
        "access_token": tokens["access_token"],
        "refresh_token": tokens.get("refresh_token", ""),
        "token_type": tokens.get("token_type", "Bearer"),
        "expires_at": float(tokens.get("expires_at") or 0.0),
        "scope": tokens.get("scope") or pending.get("scope", ""),
        "token_endpoint": discovered.get("token_endpoint", ""),
        "revocation_endpoint": discovered.get("revocation_endpoint", ""),
        "resource": discovered.get("resource", ""),
        "issuer": discovered.get("issuer", ""),
        "client": pending.get("client") or {},
    }
    await db.put_visitor_account(guest_id, str(record["name"]), kind="oauth",
                                 server_url=str(record.get("url") or ""), sealed=_seal(data))
    log.info("A visitor signed in with their own account", server=record["name"])


async def disconnect(db: Any, guest_id: str, record: dict[str, Any]) -> bool:
    """Forget the visitor's account on ``record`` (revoking a sign-in where
    the server offers it, best-effort)."""
    from captain_claw.flight_deck.mcp_manager import get_manager

    name = str(record["name"])
    cred = await credential(db, guest_id, record)
    gone = await db.delete_visitor_account(guest_id, name)
    await get_manager().forget_visitor(name, guest_id)
    if cred is not None and mode(record) == "oauth":
        await mcp_client_oauth.revoke(cred["data"])
    return gone


def registration_key(name: str) -> str:
    """Where a server's client registration for visitors' sign-ins is kept
    (beside the owner's, in mcp_client_oauth's grants file)."""
    return f"visitors:{name}"


async def forget_server(db: Any, name: str) -> None:
    """The server was removed or re-pointed: drop every visitor's account on it."""
    from captain_claw.flight_deck.mcp_manager import get_manager

    n = await db.delete_visitor_accounts_of_server(name)
    await mcp_client_oauth._update(registration_key(name), lambda _g: None)
    await get_manager().forget_server(name)
    if n:
        log.info("Dropped visitors' accounts on a changed server", server=name, accounts=n)


async def connected_count(db: Any, record: dict[str, Any]) -> int:
    m = mode(record)
    if not m:
        return 0
    return await db.count_visitor_accounts(str(record["name"]), kind=m,
                                           server_url=str(record.get("url") or ""))


# ── A visitor's call ───────────────────────────────────────────────────────

_OWNER_SIGN_IN = ("auth", "scope", "client_id", "client_secret", "token_endpoint")
_locks: dict[tuple[str, str], asyncio.Lock] = {}


def visitor_record(record: dict[str, Any], cred: dict[str, Any] | None) -> dict[str, Any]:
    """``record`` as a visitor's call uses it: the owner's sign-in taken out,
    the visitor's key put in (a sign-in's token comes from :func:`token_source`).
    The fixed headers stay."""
    out = {k: v for k, v in record.items() if k != "visitor_auth"}
    for key in _OWNER_SIGN_IN:
        out[key] = ""
    headers = dict(record.get("headers") or {})
    api = record.get("transport") == "api"
    if api:
        out["api_auth"] = out["api_key_name"] = ""
    cfg = config(record)
    if cfg.get("mode") == "key" and cred is not None:
        key = str(cred["data"].get("key") or "")
        user = str(cred["data"].get("user") or "")
        kind, name = str(cfg.get("kind") or ""), str(cfg.get("name") or "")
        if api:
            out["api_auth"], out["client_secret"] = kind, key
            if kind == "basic":
                out["client_id"] = user
            else:
                out["api_key_name"] = name
        elif kind == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        elif kind == "header":
            headers[name] = key
        elif kind == "basic":
            headers["Authorization"] = "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()
    out["headers"] = headers
    return out


def token_source(db: Any, guest_id: str, record: dict[str, Any]) -> Callable[[bool, str], Any]:
    """The visitor's access token for their sign-in on ``record``, refreshed
    ahead of expiry (once per visitor and server at a time: refresh tokens
    commonly rotate). A dead sign-in is forgotten (:class:`NeedsSignIn`)."""
    name = str(record["name"])
    why = SIGN_IN_AGAIN.format(title=title(record))

    async def source(force_refresh: bool, stale: str) -> str:
        cred = await credential(db, guest_id, record)
        if cred is None:
            raise NeedsSignIn(why)
        data = cred["data"]
        if not force_refresh and not mcp_client_oauth._expiring(data):
            return str(data["access_token"])
        async with _locks.setdefault((guest_id, name), asyncio.Lock()):
            cred = await credential(db, guest_id, record)
            if cred is None:
                raise NeedsSignIn(why)
            data = cred["data"]
            if force_refresh and stale and data["access_token"] != stale:
                return str(data["access_token"])  # another call refreshed it meanwhile
            if not force_refresh and not mcp_client_oauth._expiring(data):
                return str(data["access_token"])
            if not data.get("refresh_token") or not data.get("token_endpoint"):
                expires = float(data.get("expires_at") or 0.0)
                if force_refresh or (expires and time.time() > expires):
                    await db.delete_visitor_account(guest_id, name)
                    raise NeedsSignIn(why)
                return str(data["access_token"])
            try:
                tokens = await mcp_client_oauth.refresh_tokens(data)
            except mcp_client_oauth.MCPOAuthRequired:
                await db.delete_visitor_account(guest_id, name)
                raise NeedsSignIn(why) from None
            except mcp_client_oauth.MCPOAuthError:
                raise MCPTransportError(f"{title(record)}: the visitor's sign-in couldn't be "
                                        "refreshed just now") from None
            fresh = {**data, "access_token": tokens["access_token"],
                     "expires_at": tokens["expires_at"], "token_type": tokens["token_type"],
                     "refresh_token": tokens["refresh_token"] or data.get("refresh_token", ""),
                     "scope": tokens["scope"] or data.get("scope", "")}
            await db.update_visitor_account_sealed(guest_id, name, _seal(fresh), was=cred["sealed"])
            return str(fresh["access_token"])

    return source


def _tool_error(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


async def ask_to_connect(member: Any, record: dict[str, Any]) -> None:
    """The visitor's open page of this agent shows a "Connect" card."""
    from captain_claw.flight_deck import visitor_memory

    frame = {"type": FRAME, "server": str(record["name"]), "title": title(record),
             "mode": mode(record)}
    for conn in list(visitor_memory._OPEN.get(member.user_id, ())):
        if getattr(conn, "closed", False) or getattr(conn, "ref", "") != member.agent_ref:
            continue
        try:
            await conn.send(frame)
        except Exception:  # noqa: BLE001 — a page going away
            pass


async def call_for(db: Any, member: Any, record: dict[str, Any]) -> Callable[..., Any]:
    """The call (``mcp_calls.start``'s ``call``) for a visitor on a server
    that takes their own account: on their credential, or, without one, a
    tool error saying how they connect (nothing goes out)."""
    from captain_claw.flight_deck.mcp_manager import MCPServerError, get_manager

    guest = member.user_id
    not_connected = _tool_error(NOT_CONNECTED.format(title=title(record)))
    cred = await credential(db, guest, record)
    if cred is None:
        await ask_to_connect(member, record)

        async def refused(server, tool, arguments, *, on_progress=None, asker=None):  # noqa: ARG001
            return not_connected

        return refused
    derived = visitor_record(record, cred)
    source = token_source(db, guest, record) if mode(record) == "oauth" else None
    manager = get_manager()

    async def call(server, tool, arguments, *, on_progress=None, asker=None):  # noqa: ARG001
        try:
            return await manager.call_tool_as_visitor(derived, guest, tool, arguments,
                                                      token_source=source, on_progress=on_progress)
        except MCPServerError as exc:
            if isinstance(exc.__cause__, NeedsSignIn):
                await ask_to_connect(member, record)
                return _tool_error(str(exc.__cause__))
            raise

    return call


# ── The visitor's page ─────────────────────────────────────────────────────


def page_records(row: dict[str, Any], rec: Any) -> list[dict[str, Any]]:
    """The servers among the page's ticked tools that take visitors' own
    accounts and its agent may use now."""
    from captain_claw.flight_deck import public_agents as pa

    out = []
    for server in sorted(pa.load_connections(row.get("connections"))):
        record = mcp_storage.get_server(server)
        if (record is None or not record.get("enabled", True) or not mode(record)
                or not mcp_storage.agent_may_use(record, rec.slug, rec.owner)):
            continue
        out.append(record)
    return out


def page_record(row: dict[str, Any], rec: Any, server: str) -> dict[str, Any]:
    for record in page_records(row, rec):
        if record["name"] == server:
            return record
    raise LookupError(server)


async def page_view(db: Any, guest_id: str, row: dict[str, Any], rec: Any) -> dict[str, Any]:
    """What Menu → Connected accounts shows: never a key or token."""
    accounts = []
    for record in page_records(row, rec):
        cfg = config(record)
        cred = await credential(db, guest_id, record)
        accounts.append({
            "server": record["name"], "title": title(record), "mode": cfg["mode"],
            "kind": cfg.get("kind", ""), "label": cfg.get("label", ""), "help": cfg.get("help", ""),
            "connected": cred is not None, "connected_at": cred["connected_at"] if cred else "",
        })
    return {"accounts": accounts, "available": can_keep()}


# ── A visitor's sign-in (the popup's browser leg, public_agent_routes) ─────


def callback_url(request: Any) -> str:
    """The redirect address of visitors' sign-ins (what an owner registers
    with an API's OAuth client): FD_PUBLIC_URL's, else this request's host."""
    from captain_claw.flight_deck import google_oauth_routes as g

    public = g._public_url()
    if public:
        return public + CALLBACK_PATH
    host = request.headers.get("host") or request.url.netloc
    return f"{g._browser_scheme(request)}://{host}{CALLBACK_PATH}"


TICKET_TTL = 120
PENDING_TTL = 600
_tickets: dict[str, dict[str, Any]] = {}
_pending: dict[str, dict[str, Any]] = {}


def _purge() -> None:
    now = time.time()
    for store, ttl in ((_tickets, TICKET_TTL), (_pending, PENDING_TTL)):
        for k in [k for k, v in store.items() if v.get("ts", 0) < now - ttl]:
            store.pop(k, None)


def new_ticket(guest_id: str, slug: str, server: str) -> str:
    _purge()
    ticket = secrets.token_urlsafe(32)
    _tickets[ticket] = {"guest": guest_id, "slug": slug, "server": server, "ts": time.time()}
    return ticket


def take_ticket(ticket: str) -> dict[str, Any] | None:
    entry = _tickets.pop(ticket, None) if ticket else None
    if entry and time.time() - float(entry.get("ts") or 0) <= TICKET_TTL:
        return entry
    return None


async def begin_sign_in(record: dict[str, Any], redirect_uri: str, entry: dict[str, Any]) -> tuple[str, str, str]:
    """``(authorization url, state, browser secret)`` for one visitor's sign-in."""
    cfg = config(record)
    client = (mcp_client_oauth.hand_client(cfg["client_id"], str(cfg.get("client_secret") or ""))
              if cfg.get("client_id") else None)
    state = secrets.token_urlsafe(32)
    if record.get("transport") == "api":
        discovered = {"issuer": "", "authorization_endpoint": cfg["authorize_url"],
                      "token_endpoint": cfg["token_url"], "resource": "", "revocation_endpoint": ""}
        url, pending = await mcp_client_oauth.begin_sign_in(
            record, redirect_uri, state, client=client, discovered=discovered, scope=cfg.get("scope", ""))
    else:
        url, pending = await mcp_client_oauth.begin_sign_in(
            record, redirect_uri, state, registration_key=registration_key(str(record["name"])),
            client=client, scope=cfg.get("scope") or None)
    browser = secrets.token_urlsafe(32)
    _purge()
    _pending[state] = {**pending, "guest": entry["guest"], "slug": entry["slug"],
                       "browser": browser, "ts": time.time()}
    return url, state, browser


def take_pending(state: str) -> dict[str, Any] | None:
    pending = _pending.pop(state, None) if state else None
    if pending and time.time() - float(pending.get("ts") or 0) <= PENDING_TTL:
        return pending
    return None


async def complete_sign_in(db: Any, record: dict[str, Any], pending: dict[str, Any], code: str,
                           issuer: str = "") -> None:
    from captain_claw.flight_deck.mcp_manager import get_manager

    tokens = await mcp_client_oauth.exchange_code(pending, code, issuer=issuer)
    await save_tokens(db, str(pending["guest"]), record, tokens, pending)
    await get_manager().forget_visitor(str(record["name"]), str(pending["guest"]))
