"""Who may use the web server when no ``web.auth_token`` is set.

Whoever reaches this server can have the agent run tools, so "no token" only
ever means "the person at this machine":

* **Reachable from other machines** (``web.host`` isn't loopback — the Docker
  image's case): :func:`ensure_token` gives the server a token of its own, kept
  in ``web_token`` beside the sessions database, and the start-up output prints the link that
  signs a browser in. ``web.allow_no_token: true`` turns that off, for a server
  behind a proxy that asks who you are.
* **On loopback**: no token, but a page the person visits runs on loopback too.
  :func:`create_open_access_middleware` answers only to this server's own names
  and refuses what a browser sends from another site (Flight Deck's
  ``origin_guard`` explains both tricks).
* **The routes that run a tool directly** (``/api/tool`` and the custom-tool
  ones) are Flight Deck's: :func:`owner_refused` lets them through with the
  token, or without one only from this machine.
"""

from __future__ import annotations

import ipaddress
import os
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import web

from captain_claw.logging import get_logger

if TYPE_CHECKING:
    from captain_claw.config import Config, WebConfig

log = get_logger(__name__)

TOKEN_FILE = "web_token"
_MIN_TOKEN_CHARS = 16

# Set on a request the token check (auth.py) let through. The handlers read it
# rather than the config, which a settings save reloads without a token this
# module issued.
AUTHENTICATED = "claw_authenticated"

# What a reverse proxy adds: its own address is then not the caller's.
_FORWARDED_HEADERS = ("X-Forwarded-For", "X-Real-IP", "Forwarded")


def _is_loopback(host: str) -> bool:
    name = str(host or "").strip().lower().strip("[]")
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(name.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return (mapped or address).is_loopback


def _token_path(config: Config) -> Path:
    """Beside the sessions database: ``~/.captain-claw`` by default, and in
    Docker the volume that outlives the container (its home folder doesn't)."""
    return Path(config.session.path).expanduser().parent / TOKEN_FILE


def _stored_token(path: Path) -> str:
    """The token kept in *path*, made on the first start. A folder that can't
    be written still gets one, for this run only."""
    try:
        token = path.read_text(encoding="utf-8").strip()
        if len(token) >= _MIN_TOKEN_CHARS:
            return token
    except (OSError, UnicodeDecodeError):
        pass
    token = secrets.token_urlsafe(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token + "\n")
        os.replace(tmp, path)
    except OSError as exc:
        log.warning("The web access token couldn't be saved: the next start makes a new one",
                    path=str(path), error=str(exc))
    return token


def ensure_token(config: Config) -> bool:
    """Give a server other machines can reach a token when it has none (before
    ``create_app``). True when *config* now carries one made here."""
    cfg = config.web
    if cfg.auth_token or cfg.public_run or _is_loopback(cfg.host):
        return False
    if cfg.allow_no_token:
        log.warning("web.allow_no_token: anyone who can reach this server can use the agent",
                    host=cfg.host, port=cfg.port)
        return False
    if os.environ.get("FD_AGENT_SLUG", "").strip():
        # Flight Deck started it and calls it with the token it knows: one it
        # doesn't know would cut the deck off from an agent made before every
        # agent got a token.
        log.warning("This agent has no web token: make it again in Flight Deck to give it one",
                    host=cfg.host, port=cfg.port)
        return False
    cfg.auth_token = _stored_token(_token_path(config))
    return True


def is_local_request(request: web.Request) -> bool:
    """Sent from this machine, and not passed on by a proxy for someone else."""
    if any(name in request.headers for name in _FORWARDED_HEADERS):
        return False
    return _is_loopback(request.remote or "")


def owner_refused(request: web.Request, config: WebConfig) -> bool:
    """Must a call to a route that runs a tool directly be refused?"""
    if request.get(AUTHENTICATED):
        return False
    if config.auth_token:
        from captain_claw.web.public_auth import _is_admin

        return not _is_admin(request, config)
    return not is_local_request(request)


def _origin_refused(request: web.Request, own_host: str) -> bool:
    from captain_claw.flight_deck import origin_guard

    origin = request.headers.get("Origin")
    if origin is None:
        return origin_guard.browser_refusal(request.method, request.headers) is not None
    parsed = origin_guard._parse_origin(origin)
    # Any port of this server's own name: Flight Deck's pages sign agents in to
    # Google from theirs (google_oauth.py).
    return parsed is None or not (parsed.host == own_host or _is_loopback(parsed.host))


def create_open_access_middleware(config: WebConfig) -> Callable:
    """The checks a server without a token makes on every request, WebSockets
    included: a ``Host`` that is one of its names, and no other website behind
    the browser that sent it."""
    from captain_claw.flight_deck import origin_guard

    extra = [str(h).strip().lower() for h in config.allowed_hosts if str(h).strip()]

    def host_allowed(host: str) -> bool:
        # A name without a dot (a Docker service, a machine on the LAN) isn't
        # one a website can own.
        return ("*" in extra or "." not in host or origin_guard.host_allowed(host)
                or any(origin_guard._host_matches(host, pattern) for pattern in extra))

    @web.middleware
    async def middleware(request: web.Request, handler: Callable) -> web.StreamResponse:
        value = request.headers.get("Host", "")
        parsed = origin_guard.split_host_header(value)
        host = parsed[0] if parsed else ""
        if value and not (host and host_allowed(host)):
            log.warning("Refused a request for a name this server doesn't have",
                        host=value[:120], path=request.path)
            return web.json_response({
                "error": "forbidden",
                "message": "This server has no access token and doesn't answer to that name. Set web.auth_token, "
                           "or add the name to web.allowed_hosts.",
            }, status=403)
        if _origin_refused(request, host):
            log.warning("Refused a request another website sent", path=request.path,
                        origin=str(request.headers.get("Origin", ""))[:120])
            return web.json_response(
                {"error": "forbidden", "message": "Requests from other websites are refused."}, status=403)
        return await handler(request)

    return middleware
