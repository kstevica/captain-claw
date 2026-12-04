"""Serving decks: one closed agent per end user (the deck side).

docs/serving-closed-agents-plan.md. The agent side is captain_claw/serving.py:
a served process reads its agent from a read-only template folder
(``CLAW_TEMPLATE_DIR``) and keeps everything of its user's in a private home
(``HOME``). This module is what the deck adds around it:

* ``FD_SERVING=1`` makes a deck a serving deck. It runs only these processes,
  needs sign-in, and refuses the routes and features a normal deck has
  (:func:`route_refused`).
* Templates live at ``<FD_DATA_DIR>/templates/<agent>/<version>/``, read-only;
  ``templates/<agent>/current`` names the version processes start from. An
  admin installs them from signed releases and points ``current`` at one
  (P7, serving_releases.py); a process moves to it when it next starts
  (:func:`release_target`).
  Beside the versions, ``templates/<agent>/lessons/lessons.json`` holds the
  lessons the agent's manager approved from users' chats (P6,
  serving_lessons.py): every user's process reads it, and it outlives a release.
* Each end user is a deck user of their own: no password, never signed in,
  made by the external system through its agent link (serving_routes.py).
  Their home is ``<FD_DATA_DIR>/homes/<agent>/<hash>/``.
* Their process is a process-registry entry with ``owner`` = that user — so
  every credential route (``_find_agent_by_auth``) answers for the user, never
  for the agent's manager — and ``manager`` / ``template`` beside it.
* It runs in the OS sandbox (P4, :func:`sandbox_command`): it reads its
  template and Captain's code, writes only its home, and reaches the deck and
  the web on a short list of ports. Its environment is an allowlist
  (:func:`process_env`): none of the deck's own secrets.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SERVING_ENV = "FD_SERVING"

# A served agent's name: a template folder (the deck's agent slugs).
_AGENT_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
EXTERNAL_ID_MAX = 200
NAME_MAX = 80
EMAIL_DOMAIN = "serving.invalid"   # .invalid never resolves: no mail reaches it
SLUG_PREFIX = "srv-"

NOT_SERVING = "Not a serving deck."
REFUSED = "Not available on a serving deck."


def active() -> bool:
    return (os.environ.get(SERVING_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


# ── Logs ─────────────────────────────────────────────────────────────


def redact_event(_logger: Any, _method: str, event: dict[str, Any]) -> dict[str, Any]:
    """structlog processor: on a serving deck a line keeps what happened and
    to which thing, never what a user wrote or read (captain_claw/log_redact.py)."""
    if not active():
        return event
    from captain_claw import log_redact

    return log_redact.redact(event)


def harden_logs() -> None:
    """A serving deck's logs, which its admins read, carry no user's words:
    structlog lines through :func:`redact_event`, at INFO, with tracebacks
    as plain text (no local variables), no call's positional arguments; the
    stdlib's lines (uvicorn's access lines too) masked and cut; httpx's
    request lines, which carry each URL, off. A no-op elsewhere."""
    if not active():
        return
    import logging

    import structlog

    from captain_claw import log_redact

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=False),
            structlog.processors.format_exc_info,
            redact_event,
            structlog.dev.ConsoleRenderer(colors=False, exception_formatter=structlog.dev.plain_traceback),
        ],
        wrapper_class=log_redact.without_positional(structlog.make_filtering_bound_logger(logging.INFO)),
    )
    root = logging.getLogger()
    handlers = list(root.handlers)
    for name in logging.root.manager.loggerDict:
        lg = logging.getLogger(name)
        handlers.extend(h for h in lg.handlers if h not in handlers)
    for handler in handlers:
        if not any(isinstance(f, log_redact.MaskFilter) for f in handler.filters):
            handler.addFilter(log_redact.MaskFilter())
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


# ── What a serving deck runs ─────────────────────────────────────────

# The deck's own background work, off on a serving deck through the switches
# it already has (read when each loop would start). Loops with no switch are
# skipped in the lifespan (server.py, ``serving_deck.active()``).
_FORCED_ENV = {
    "FD_SCHEDULER_DISABLED": "true",
    "FD_CONSCIOUSNESS_DISABLED": "true",
    "FD_EVENTS_DISABLED": "true",
    "FD_BEINGS_DISABLED": "true",
    "FD_BAT_DISABLED": "true",
    "FD_CAPTAIN_SWARM_DISABLED": "true",
    "FD_FIRST_MATE_DISABLED": "true",
    "FD_GMAIL_AUTOREPLY": "off",
    "FD_PAYMENTS": "off",
    "FD_CREW": "off",
    "FD_PUBLIC_FILE_LINKS": "off",
    "FD_LEGACY_MANIFEST_APPS": "",
}


def apply_env() -> None:
    """On a serving deck, pin the deck's own feature switches off — over
    whatever its environment said. Runs when this module is first imported
    (server.py imports it before its routers)."""
    if not active():
        return
    for key, value in _FORCED_ENV.items():
        os.environ[key] = value


apply_env()


# Routes a serving deck answers; everything else is refused (404).
# * people: sign-in, the admin console, and the links a manager makes;
# * the external system: its agent link (serving_routes adds /link/users);
# * served processes: the deck routes their tools call (serving.TOOLS_MAX's
#   accounts, memory and quota) and their port announcement.
_ALLOWED_PREFIXES = (
    "/link/",
    "/fd/auth/", "/fd/admin/", "/fd/links", "/fd/serving/",
    "/fd/google/", "/fd/microsoft/", "/fd/imap/",
    "/fd/deep-memory/", "/fd/external-memory/", "/fd/quota/", "/fd/soniox/agent",
)
# The admin lists the dev decks whose signed releases this deck takes (P7).
_ALLOWED_EXACT = frozenset({"/fd/health", "/fd/auth/status", "/fd/agent-bundle/signing"})
_PROCESS_ANNOUNCE = re.compile(r"^/fd/processes/[a-z0-9-]+/announce-port$")
# The sign-in page and the admin console: the deck's page and its files.
_PAGE_PREFIXES = ("/assets/", "/console", "/login", "/admin")
_PAGE_FILE = re.compile(r"^/[A-Za-z0-9_.-]+\.(html|js|css|png|svg|ico|webmanifest|json|txt|woff2?)$")
WS_ALLOWED = frozenset({"/link/ws"})


def route_refused(method: str, path: str) -> bool:
    """Whether a serving deck refuses ``method path`` (HTTP)."""
    path = path.rstrip("/") or "/"
    if path in _ALLOWED_EXACT or _PROCESS_ANNOUNCE.match(path):
        return False
    for prefix in _ALLOWED_PREFIXES:
        base = prefix.rstrip("/")
        if path == base or path.startswith(base + "/"):
            return False
    if method.upper() in ("GET", "HEAD") and (
            path == "/" or path.startswith(_PAGE_PREFIXES) or _PAGE_FILE.match(path)):
        return False
    return True


class ServingGuardMiddleware:
    """A serving deck's wall: only the routes :func:`route_refused` lets
    through (HTTP 404), and only the agent link's socket (close 4404 before
    accept). Pure ASGI; never reads a body."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        root = str(scope.get("root_path") or "")
        if root and path.startswith(root):
            path = path[len(root):]
        if kind == "websocket":
            if (path.rstrip("/") or "/") in WS_ALLOWED:
                await self.app(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 4404})
            return
        if not route_refused(str(scope.get("method") or "GET"), path):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"detail": REFUSED}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 404,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


# ── Folders ──────────────────────────────────────────────────────────


def templates_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "templates"


def homes_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "homes"


def valid_agent(agent: str) -> bool:
    return bool(_AGENT_RE.match(str(agent or "")))


def current_template(data_dir: Path, agent: str) -> tuple[str, Path] | None:
    """(version, folder) new processes of *agent* start from: the version
    ``templates/<agent>/current`` names, when that folder holds a config.
    None when the agent has no usable template."""
    if not valid_agent(agent):
        return None
    root = templates_dir(data_dir) / agent
    try:
        version = (root / "current").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not _VERSION_RE.match(version):
        return None
    folder = (root / version).resolve()
    if folder.parent != root.resolve():
        return None
    if not ((folder / "config.yaml").is_file() or (folder / ".captain-claw" / "config.yaml").is_file()):
        return None
    return version, folder


def template_folder(data_dir: Path, template: str) -> Path | None:
    """The folder of a ``<agent>@<version>`` a process was recorded with."""
    agent, _, version = str(template or "").partition("@")
    if not valid_agent(agent) or not _VERSION_RE.match(version):
        return None
    folder = (templates_dir(data_dir) / agent / version).resolve()
    return folder if folder.parent == (templates_dir(data_dir) / agent).resolve() else None


def template_serving(folder: Path | None) -> dict[str, Any]:
    """The ``serving`` section of a template's config ({} when it has none,
    or the config can't be read)."""
    if folder is None:
        return {}
    import yaml

    for path in (Path(folder) / "config.yaml", Path(folder) / ".captain-claw" / "config.yaml"):
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                return {}
            section = data.get("serving") if isinstance(data, dict) else None
            return section if isinstance(section, dict) else {}
    return {}


# ── Releases (P7, serving_releases.py) ───────────────────────────────

RELEASES_FILE = "releases.json"   # templates/<agent>/releases.json: each version's record, the pointer's history


def valid_version(version: str) -> bool:
    return bool(_VERSION_RE.match(str(version or "")))


def releases_file(data_dir: Path, agent: str) -> Path:
    """What each installed version of *agent* is, and who pointed it where
    when — beside the versions, never in one (a user's process reads only
    its version and the lessons folder)."""
    return templates_dir(data_dir) / agent / RELEASES_FILE


def versions(data_dir: Path, agent: str) -> list[str]:
    """*agent*'s versions on this deck: the folders beside ``current`` that
    hold a config, by name."""
    root = templates_dir(data_dir) / agent
    if not valid_agent(agent) or not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and not p.is_symlink() and valid_version(p.name)
                  and ((p / "config.yaml").is_file() or (p / ".captain-claw" / "config.yaml").is_file()))


def write_current(data_dir: Path, agent: str, version: str) -> None:
    """Point *agent* at *version* (``templates/<agent>/current``), in one step."""
    if not valid_agent(agent) or not valid_version(version):
        raise ValueError("not an agent and version")
    root = templates_dir(data_dir) / agent
    tmp = root / f".current.{os.getpid()}.tmp"
    tmp.write_text(version + "\n", encoding="utf-8")
    os.replace(tmp, root / "current")


def release_target(data_dir: Path, entry: Mapping[str, Any] | None) -> str:
    """The ``<agent>@<version>`` a served user's process starts on: its
    agent's current version — a release promoted, or one rolled back to —
    else the one it was recorded with. "" for anything but a served entry."""
    if not is_serving_entry(entry):
        return ""
    recorded = str(entry.get("template") or "")
    agent = recorded.partition("@")[0]
    found = current_template(data_dir, agent)
    return f"{agent}@{found[0]}" if found is not None else recorded


def lessons_dir(data_dir: Path, agent: str) -> Path:
    """Where the lessons the manager approved for *agent* live (P6): beside
    its template's versions, so they carry across releases. Users' processes
    read the folder (their sandbox grants it); only the deck writes it."""
    from captain_claw import serving as agent_serving

    return templates_dir(data_dir) / agent / agent_serving.LESSONS_DIR


def lessons_file(data_dir: Path, agent: str) -> Path:
    from captain_claw import serving as agent_serving

    return lessons_dir(data_dir, agent) / agent_serving.LESSONS_FILE


def lesson_proposals_on(serving: Mapping[str, Any]) -> bool:
    """Whether a template's users' chats may propose lessons to its manager:
    only when it says so (``serving.lesson_proposals: true``)."""
    return serving.get("lesson_proposals") is True


def user_tag(user_id: str) -> str:
    """A served user as their manager's review queue names them: a short
    hash of their deck id — tells two proposals' users apart, never who
    they are."""
    return hashlib.sha256(f"serving-lessons\0{user_id}".encode()).hexdigest()[:10]


def template_tools(serving: Mapping[str, Any]) -> frozenset[str]:
    """The tools a template's users get: its ``serving.tools`` (else the
    default set), within the most a served agent can have — what the agent
    side decides too (captain_claw/serving.py, ``allowed_tools``)."""
    from captain_claw import serving as agent_serving

    named = serving.get("tools") if isinstance(serving.get("tools"), list) else []
    chosen = frozenset(str(t).strip() for t in named if str(t).strip())
    return (chosen or agent_serving.DEFAULT_TOOLS) & agent_serving.TOOLS_MAX


# ── Accounts a user connects (P5) ────────────────────────────────────

# What a connect link connects, and the tools that need each account.
ACCOUNTS = ("google", "microsoft", "imap")
ACCOUNT_LABELS = {"google": "Google", "microsoft": "Microsoft", "imap": "email (IMAP)"}
ACCOUNT_TOOLS = {
    "google": frozenset({"google_mail", "google_calendar", "google_drive"}),
    "microsoft": frozenset({"microsoft_mail", "microsoft_calendar", "microsoft_onedrive"}),
    "imap": frozenset({"imap_mail"}),
}

_G = "https://www.googleapis.com/auth/"
# The least each tool works with. Gmail: read and draft (Google lets a
# compose grant send too; whether the agent may send is the deck's own
# setting). Organizing the mailbox (gmail.modify) or a narrower grant is the
# template's choice: ``serving.google_scopes``. Drive: only the files the app
# made or the person picked.
GOOGLE_TOOL_SCOPES = {
    "google_mail": (_G + "gmail.readonly", _G + "gmail.compose"),
    "google_calendar": (_G + "calendar",),
    "google_drive": (_G + "drive.file",),
}
MICROSOFT_TOOL_SCOPES = {
    "microsoft_mail": ("Mail.ReadWrite",),
    "microsoft_calendar": ("Calendars.ReadWrite",),
    "microsoft_onedrive": ("Files.ReadWrite",),
}
# Who the account is, asked with any grant (none is sensitive).
GOOGLE_IDENTITY = ("openid", "email", "profile")
# Never asked for a served user: Vertex AI runs on the deck's own keys.
GOOGLE_NEVER = frozenset({_G + "cloud-platform"})


def account_tools(account: str, tools: Iterable[str]) -> frozenset[str]:
    """The template's tools that need *account*."""
    return ACCOUNT_TOOLS.get(account, frozenset()) & frozenset(tools)


def _google_scope(name: str) -> str:
    s = str(name or "").strip()
    return s if s in GOOGLE_IDENTITY or s.startswith("https://") else _G + s


def google_scopes(serving: Mapping[str, Any]) -> list[str]:
    """The Google scopes a template's users are asked for: its
    ``serving.google_scopes`` when it names them (full or short names, as
    ``gmail.send``), else what its Google tools need — [] when it has none.
    Only scopes Captain knows, never cloud-platform; who the account is
    always comes with them."""
    from captain_claw.google_oauth import SCOPE_CATALOG

    known = {s["scope"] for s in SCOPE_CATALOG} - GOOGLE_NEVER
    tools = account_tools("google", template_tools(serving))
    named = serving.get("google_scopes") if isinstance(serving.get("google_scopes"), list) else []
    if not tools:
        return []
    wanted = ([_google_scope(s) for s in named] if named
              else [s for t in sorted(tools) for s in GOOGLE_TOOL_SCOPES[t]])
    out = list(GOOGLE_IDENTITY)
    for s in wanted:
        if s in known and s not in out:
            out.append(s)
    return out


def microsoft_scopes(serving: Mapping[str, Any]) -> list[str]:
    """The Microsoft scopes a template's users are asked for: its
    ``serving.microsoft_scopes``, else what its Microsoft tools need ([]
    when it has none), with the scopes every grant needs."""
    from captain_claw.microsoft_oauth import REQUIRED_SCOPES, sanitize_scopes

    tools = account_tools("microsoft", template_tools(serving))
    named = serving.get("microsoft_scopes") if isinstance(serving.get("microsoft_scopes"), list) else []
    if not tools:
        return []
    wanted = ([str(s) for s in named] if named
              else [s for t in sorted(tools) for s in MICROSOFT_TOOL_SCOPES[t]])
    return sanitize_scopes([*REQUIRED_SCOPES, *wanted])


def scopes_beyond(asked: Iterable[str], allowed: Iterable[str], identity: Iterable[str]) -> list[str]:
    """The scopes in *asked* the deck's app doesn't allow (*allowed*, what an
    admin set in Connections), leaving out who-the-account-is scopes."""
    allowed_set = set(allowed) | set(identity)
    return [s for s in asked if s not in allowed_set]


# ── Users ────────────────────────────────────────────────────────────


def clean_external_id(value: Any) -> str:
    """The external system's user id as kept, or "" when it isn't usable:
    a string of 1–200 characters with no control characters."""
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        return ""
    text = str(value).strip()
    if not text or len(text) > EXTERNAL_ID_MAX or any(ord(c) < 32 or ord(c) == 127 for c in text):
        return ""
    return text


def clean_name(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return "".join(c for c in text if ord(c) >= 32)[:NAME_MAX]


def user_key(manager_id: str, agent: str, external_id: str) -> str:
    """One end user of one agent of one manager, as a hash: their home's
    folder name, deck email and process slug come from it."""
    raw = "\0".join((str(manager_id), str(agent), str(external_id)))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def home_for(data_dir: Path, agent: str, key: str) -> Path:
    return homes_dir(data_dir) / agent / key


def email_for(key: str) -> str:
    return f"srv-{key[:24]}@{EMAIL_DOMAIN}"


def slug_for(key: str) -> str:
    return SLUG_PREFIX + key[:16]


def serving_metadata(agent: str, manager_id: str) -> dict:
    return {"serving": {"agent": agent, "manager": manager_id}}


def is_serving_user(user: dict | None) -> bool:
    """A deck user made for a served agent: never signed in, never acted for."""
    if not user:
        return False
    meta = user.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta or "{}")
        except ValueError:
            return False
    return isinstance(meta, dict) and isinstance(meta.get("serving"), dict)


def make_home(home: Path) -> None:
    """A home laid out as an agent's HOME: ``.captain-claw/`` and ``workspace/``."""
    (home / ".captain-claw").mkdir(parents=True, exist_ok=True)
    (home / "workspace").mkdir(parents=True, exist_ok=True)


def remove_home(data_dir: Path, home: str | Path) -> bool:
    """Delete a served user's home — only ever a folder inside the deck's
    homes. Whether one was deleted."""
    from captain_claw.vfs import path_within

    if not str(home or "").strip():
        return False
    homes = homes_dir(data_dir).resolve()
    target = Path(str(home)).resolve()
    if target == homes or not path_within(target, homes) or not target.is_dir():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return True


# ── The process ──────────────────────────────────────────────────────


def registry_entry(*, slug: str, agent: str, version: str, user_id: str, manager_id: str,
                   home: Path, web_port: int, web_auth: str) -> dict:
    """A served user's process-registry entry. ``owner`` is the user: the
    deck's credential routes answer for them. ``manager`` is who runs the
    agent (lessons, its settings); ``template`` is what it runs."""
    return {
        "slug": slug,
        "name": agent,
        "description": "Serving",
        "web_port": int(web_port),
        "web_auth": web_auth,
        "pid": None,
        "owner": user_id,
        "manager": manager_id,
        "template": f"{agent}@{version}",
        "serving": {"agent": agent, "home": str(home)},
        "stopped": True,   # until something starts it (serving_routes / links)
    }


def is_serving_entry(entry: dict | None) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("serving"), dict) and bool(entry.get("template"))


def manager_of(entry: dict | None) -> str:
    """Who manages the agent behind a registry entry: ``manager`` for a served
    user's process, else its owner (a normal agent's owner manages it)."""
    if not isinstance(entry, dict):
        return ""
    if is_serving_entry(entry):
        return str(entry.get("manager") or "")
    return str(entry.get("owner") or "")


# ── The sandbox (P4, plan §6.9) ──────────────────────────────────────

SANDBOX_ENV = "FD_SERVING_SANDBOX"          # "off": users' processes run without it (a dev deck)
SANDBOX_PORTS_ENV = "FD_SERVING_SANDBOX_PORTS"  # more ports users' processes may reach
PASS_ENV = "FD_SERVING_ENV"                 # more of the deck's variables they inherit
LAUNCHER = Path(__file__).with_name("xtool_launch.py")
TMP_DIR = ".tmp"                            # a user's TMPDIR, in their home

# Read and run: the system's own folders, and a few of /proc and /sys that
# say what the machine is. /proc/self is the process's own; other processes'
# /proc (the deck's environment) stays out of reach.
_SYSTEM_RO = ("/usr", "/lib", "/lib32", "/lib64", "/bin", "/sbin", "/etc")
_HOST_RO = ("/proc/self", "/proc/cpuinfo", "/proc/meminfo", "/proc/stat", "/sys/devices/system/cpu")
# Files in /etc that are links out of it on some hosts (Ubuntu's resolver):
# Landlock rules the file a link reaches, so its target is granted too.
_FOLLOWED = ("/etc/resolv.conf", "/etc/localtime")
# The web (HTTP, HTTPS) and DNS over TCP.
WEB_PORTS = (80, 443, 53)
# Captain's own packages: read where they're installed, never the folder
# around them. An editable install's checkout holds .env and often fd-data.
CODE_PACKAGES = ("captain_claw", "botport")


def sandbox_wanted() -> bool:
    """Whether users' processes must run in the sandbox: always, unless the
    deck says ``FD_SERVING_SANDBOX=off`` (a deck on a Mac, for development)."""
    return (os.environ.get(SANDBOX_ENV) or "").strip().lower() not in ("off", "0", "false", "no")


def sandbox_ready(info: Mapping[str, Any]) -> bool:
    """Whether this host can hold a user's process (the launcher's probe):
    Landlock with files and ports, and the UNIX-socket filter."""
    return bool(info.get("files") and info.get("network") and info.get("unix_filter"))


def code_dirs() -> list[str]:
    """Where Captain's packages are read from, found without importing them."""
    out: list[str] = []
    for name in CODE_PACKAGES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        for location in (spec.submodule_search_locations or []) if spec else []:
            out.append(str(Path(location).resolve()))
    return out


def python_dirs() -> list[str]:
    """The Python the process runs on: the venv, the install under it, and
    the folder of the interpreter itself."""
    exe = Path(sys.executable).resolve()
    return [sys.prefix, sys.base_prefix, str(exe.parent)]


def _ancestor_or_same(path: Path, other: Path) -> bool:
    return path == other or path in other.parents


def _ports(values: Iterable[Any]) -> list[int]:
    out: list[int] = []
    for value in values:
        try:
            port = int(str(value).strip())
        except ValueError:
            continue
        if 0 < port < 65536 and port not in out:
            out.append(port)
    return out


def endpoint_ports(urls: Iterable[str]) -> list[int]:
    """The TCP ports the given base URLs reach (443 or 80 when they name none)."""
    out: list[int] = []
    for url in urls:
        url = str(url or "").strip()
        if not url:
            continue
        try:
            parts = urlsplit(url if "://" in url else f"http://{url}")
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError:
            continue
        if port not in out:
            out.append(port)
    return out


def extra_ports(env: Mapping[str, str] | None = None) -> list[int]:
    """``FD_SERVING_SANDBOX_PORTS``: ports the deck's operator adds (a search
    service, a local model server), comma- or space-separated."""
    raw = (env if env is not None else os.environ).get(SANDBOX_PORTS_ENV) or ""
    return _ports(re.split(r"[,\s]+", raw))


def sandbox_command(program: list[str], *, home: Path, template: Path, web_port: int,
                    connect: Iterable[int], protected: Iterable[Path],
                    read_only: Iterable[str] | None = None, lessons: Path | None = None) -> list[str]:
    """*program* run through the launcher in a served user's sandbox.

    * read and run: the system's folders, the Python it runs on, Captain's
      packages and the template; read: the agent's approved *lessons* folder
      (a folder, so the deck's atomic rewrites of its file stay readable);
    * read and write: the home, nothing else;
    * TCP: connect only to the *connect* ports, bind only its own web port;
    * no UNIX sockets, and ``--strict``: if any of it can't be set up, the
      process doesn't start.

    A read-only path that holds one of the *protected* paths (the deck's data
    folder, its keys) is left out, whatever put it there."""
    flags = sandbox_flags(program_binary(program[0]), home=home, template=template, web_port=web_port,
                          connect=connect, protected=protected, read_only=read_only, lessons=lessons)
    return launcher_command(program, flags)


def program_binary(name: str) -> str:
    """*name* as the launcher runs it: a full path (it does no PATH search)."""
    return name if os.path.isabs(name) else (shutil.which(name) or name)


def launcher_command(program: list[str], flags: list[str]) -> list[str]:
    """*program* run through the launcher with *flags* (:func:`sandbox_flags`)."""
    return [sys.executable, "-E", "-s", str(LAUNCHER), *flags, "--", program_binary(program[0]), *program[1:]]


def sandbox_flags(binary: str, *, home: Path, template: Path, web_port: int, connect: Iterable[int],
                  protected: Iterable[Path], read_only: Iterable[str] | None = None,
                  lessons: Path | None = None) -> list[str]:
    """The launcher's flags for a served user's sandbox (:func:`sandbox_command`),
    *binary* the program it runs. A process forked on the deck
    (``serving_fork.py``) applies the same flags to itself."""
    guarded = [Path(p).resolve() for p in protected]
    followed = [os.path.realpath(f) for f in _FOLLOWED if os.path.lexists(f)]
    wanted = [*(read_only if read_only is not None else [*_SYSTEM_RO, *python_dirs(), *code_dirs()]),
              *_HOST_RO, *followed, str(template), *([str(lessons)] if lessons is not None else [])]
    if os.path.isabs(binary):
        wanted.append(os.path.dirname(os.path.realpath(binary)))
    ro: list[str] = []
    for path in wanted:
        resolved = Path(path).resolve() if path else None
        if resolved is None or resolved == Path("/") or str(resolved) in ro:
            continue
        if any(_ancestor_or_same(resolved, g) for g in guarded):
            continue
        ro.append(str(resolved) if not path.startswith("/proc/self") else path)
    flags = ["--strict", "--no-unix"]
    for path in ro:
        flags += ["--ro", path]
    flags += ["--rw", str(home)]
    for port in _ports(connect):
        flags += ["--connect", str(port)]
    flags += ["--bind", str(int(web_port))]
    return flags


# ── A user's process environment (P4) ────────────────────────────────

# What a process needs to run at all, and to find the network the host's way.
_ENV_KEPT = frozenset({
    "PATH", "LANG", "LANGUAGE", "TZ", "TERM", "NO_COLOR", "PYTHONUTF8", "PYTHONIOENCODING",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
})
_ENV_KEPT_PREFIXES = ("LC_",)
# Web search's keys: the deck pays for search, as it does for the model.
SEARCH_KEYS = ("BRAVE_API_KEY", "TAVILY_API_KEY", "YDC_API_KEY", "KEENABLE_API_KEY")


def passed_names(env: Mapping[str, str]) -> set[str]:
    """``FD_SERVING_ENV``: more of the deck's variables its operator hands to
    users' processes (an image model's key, say). Never a ``CLAW_`` setting:
    the template is the agent."""
    raw = env.get(PASS_ENV) or ""
    return {n for n in re.split(r"[,\s]+", raw) if n and not n.upper().startswith("CLAW_")}


def basic_env(base: Mapping[str, str]) -> dict[str, str]:
    """The basics of the deck's environment a process needs to run at all,
    and nothing else: no key of any kind. The forking parent's (P9)."""
    return {k: v for k, v in base.items() if k in _ENV_KEPT or k.startswith(_ENV_KEPT_PREFIXES)}


def process_env(base: Mapping[str, str], keep: Iterable[str] = ()) -> dict[str, str]:
    """What a served user's process inherits of the deck's environment: an
    allowlist, never the deck's whole environment. The basics a process needs,
    web search's keys, the model keys *keep* names (its template's model) and
    ``FD_SERVING_ENV``. The deck's own secrets (its Google app, mail, bots,
    sign-in) aren't on it, so a process that went wrong has none of them."""
    names = {*keep, *SEARCH_KEYS, *passed_names(base)}
    return {k: v for k, v in base.items()
            if k in _ENV_KEPT or k.startswith(_ENV_KEPT_PREFIXES) or k in names}
