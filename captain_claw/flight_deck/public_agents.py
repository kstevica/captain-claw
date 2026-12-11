"""Public agents: an owner's agent opened to anyone holding one of its codes.

docs/public-agents-plan.md. A public agent is a shared agent (agent_sharing)
with a different front door:

* **Team XOR public.** An agent is shared with deck users or public, never
  both: ``FlightDeckDB.publish_agent`` refuses an agent with members, and
  ``create_share`` / ``share_agent_with_everyone`` refuse a public one, each
  in one transaction.
* **Guests are users.** Each code is a ``users`` row (``metadata.public``),
  a member of the agent through a ``resource_shares`` row marked
  ``via_public``. Everything a member has (their own conversations, files,
  tables and quota) is the guest's, unchanged. A guest is never a person on
  the deck: ``auth._person`` and the sign-in routes refuse them, and
  ``list_users`` / ``count_users`` / "everyone" leave them out.
* **Their own door.** A visitor redeems a code for a guest token
  (``auth.create_public_token``, type ``public``: no deck route accepts it)
  and a refresh cookie scoped to the agent's page. The chat socket is the
  member socket (``agent_sharing_routes.serve_member_socket``).
* **Who pays.** Each guest turn passes the code's own daily limits, the
  agent's caps for all its guests together, and the owner's own allowance;
  its tokens count for the guest and for the owner (``usage_quota``).
* **What a guest can't reach.** Nothing personal: a guest has no Google,
  deep memory, folders or custom tools, so the grant-aware routes refuse
  them (``speaker_grants.GUEST_GRANT_PATHS``).
* **The owner's agent knows.** ``public_visitors.md`` (:func:`compose_visitors_file`,
  written with the shared context) tells the owner's own turns about the
  page and its codes — never a visitor's turns.
* **New visitors without a code.** With ``auto_codes`` on (the owner's
  choice, per agent), a visitor presses Start and Flight Deck makes them a
  code of their own (``origin = 'auto'``) with the limits the owner set for
  new visitors: no one has to make or hand out codes. Rate-limited per
  network, capped per day per agent (:data:`AUTO_DEFAULTS`).
* **The sign-in page.** A public agent that is ``listed`` (the default), on
  and not paused is shown on the deck's sign-in page (:func:`listing_view`)
  when its owner is an admin or an admin featured it; a creator's listed
  agents are on their own page, ``/u/<handle>`` (creator_pages.py).
* **A deleted code takes its visitor's data.** :func:`purge_guest` asks each
  agent the code opened to remove the visitor's conversations, files and
  tables (``POST /api/speaker/purge``); an agent that's stopped or too old
  is asked again from the reconcile loop (:func:`retry_purges`). Revoking a
  code keeps the data for the owner.

Only admins may make their agents public (owner's decision, 2026-12-05). Off
unless ``FD_PUBLIC_AGENTS`` is set, agent sharing is active and the deck has
accounts (:func:`public_active`). Codes are never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
from datetime import UTC, datetime, timedelta

from captain_claw.flight_deck import agent_sharing as sharing
from captain_claw.logging import get_logger

log = get_logger(__name__)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


PUBLIC_ENABLED: bool = _env_flag("FD_PUBLIC_AGENTS")


def public_active() -> bool:
    """Public agents are on: the flag, and agent sharing active (which needs
    the deck's accounts)."""
    return PUBLIC_ENABLED and sharing.sharing_active()


# ── Codes ─────────────────────────────────────────────────────────────────

# Crockford base32: no I, L, O or U. 12 characters = 60 bits.
CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CODE_GROUPS = 3
CODE_GROUP_LEN = 4
CODE_LEN = CODE_GROUPS * CODE_GROUP_LEN
_CODE_HASH_INFO = "captain-claw/public-code/v1|"
# What a visitor may type for a letter that isn't in the alphabet.
_CODE_LOOKALIKES = str.maketrans({"I": "1", "L": "1", "O": "0", "U": "V"})
_CODE_STRIP_RE = re.compile(r"[\s\-_.]+")


def new_code() -> str:
    """A fresh code, ``XXXX-XXXX-XXXX``."""
    raw = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))
    return format_code(raw)


def format_code(raw: str) -> str:
    return "-".join(raw[i:i + CODE_GROUP_LEN] for i in range(0, CODE_LEN, CODE_GROUP_LEN))


def normalize_code(value: object) -> str | None:
    """The canonical code a visitor meant (case, spaces, dashes and look-alike
    letters forgiven), or None when it can't be a code."""
    if not isinstance(value, str) or len(value) > 64:
        return None
    raw = _CODE_STRIP_RE.sub("", value).upper().translate(_CODE_LOOKALIKES)
    if len(raw) != CODE_LEN or any(ch not in CODE_ALPHABET for ch in raw):
        return None
    return format_code(raw)


def code_hash(code: str) -> str:
    """What is stored and looked up for a canonical code."""
    return hashlib.sha256((_CODE_HASH_INFO + code).encode("ascii")).hexdigest()


def seal_code(code: str) -> str:
    """The code, encrypted at rest so the owner can copy it again; "" when
    encryption isn't available on this deck (the code is then shown once)."""
    try:
        from captain_claw.flight_deck import fd_crypto

        if not fd_crypto.available():
            return ""
        return fd_crypto.seal_text(code)
    except Exception as exc:
        log.warning("Could not seal a public code", error=type(exc).__name__)
        return ""


def open_code(stored: str) -> str:
    if not stored:
        return ""
    try:
        from captain_claw.flight_deck import fd_crypto

        if not fd_crypto.is_sealed(stored):
            return ""  # seal_code writes nothing else
        return fd_crypto.open_text(stored) or ""
    except Exception:
        return ""


_UNUSABLE_HASH = ""


def unusable_password_hash() -> str:
    """A real bcrypt hash of a secret nobody keeps: the guests' password
    column. Made once per process (bcrypt is slow), shared by every guest."""
    global _UNUSABLE_HASH
    if not _UNUSABLE_HASH:
        from captain_claw.flight_deck.auth import hash_password

        _UNUSABLE_HASH = hash_password(secrets.token_urlsafe(32))
    return _UNUSABLE_HASH


# ── Limits ────────────────────────────────────────────────────────────────

MAX_CODES_PER_AGENT = 2000
MAX_AUTO_CODES_PER_AGENT = 10_000  # codes new visitors got (owner-made ones count apart)
MAX_CODES_PER_REQUEST = 500
DEFAULT_MESSAGES_PER_DAY = 50
DEFAULT_TOKENS_PER_DAY = 500_000
MAX_LIMIT = 1_000_000_000
LABEL_MAX = 80
NAME_MAX = 60
SESSION_TTL = timedelta(days=30)
SHORT_SESSION_TTL = timedelta(hours=12)  # without "remember me": this browser session
EXPIRY_MAX_DAYS = 366


def clean_limit(value: object, default: int) -> int:
    """A daily limit: a whole number from 0 (unlimited) to MAX_LIMIT."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("A daily limit must be a whole number")
    if value < 0 or value > MAX_LIMIT:
        raise ValueError("A daily limit must be between 0 and 1,000,000,000")
    return int(value)


def one_line(value: object, cap: int) -> str:
    """One line of text, whitespace collapsed, at most ``cap`` characters."""
    text = " ".join(str(value or "").split())
    return text[:cap]


def clean_name(value: object) -> str:
    """A visitor's name: one line, 1–NAME_MAX characters, no control or
    format characters. ValueError otherwise."""
    if not isinstance(value, str):
        raise ValueError("Type your name")
    text = "".join(ch if ch.isprintable() else " " for ch in value)
    text = " ".join(text.split())
    if not text:
        raise ValueError("Type your name")
    if len(text) > NAME_MAX:
        raise ValueError(f"A name has at most {NAME_MAX} characters")
    return text


def clean_expiry(value: object) -> str:
    """An ISO expiry in the future (at most EXPIRY_MAX_DAYS ahead), or "" for none."""
    if value in (None, ""):
        return ""
    if not isinstance(value, str):
        raise ValueError("Invalid expiry")
    try:
        when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("Invalid expiry") from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    now = datetime.now(UTC)
    if when <= now:
        raise ValueError("The expiry must be in the future")
    if when > now + timedelta(days=EXPIRY_MAX_DAYS):
        raise ValueError(f"A code expires at most {EXPIRY_MAX_DAYS} days ahead")
    return when.astimezone(UTC).isoformat()


def expired(expires_at: str, now: datetime | None = None) -> bool:
    if not expires_at:
        return False
    try:
        when = datetime.fromisoformat(expires_at)
    except ValueError:
        return True  # unreadable: fail closed
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return (now or datetime.now(UTC)) >= when


# New visitors' own codes (``public_agents.auto_codes``): off until the owner
# turns it on. ``per_day``: new visitors a day on this page (0: no cap);
# ``expires_days``: each such code stops working that many days after it was
# made (0: never). Lower daily limits than an owner's codes: these are
# strangers.
AUTO_DEFAULTS: dict = {"on": False, "messages_per_day": 20, "tokens_per_day": 200_000,
                       "per_day": 100, "expires_days": 0}
AUTO_PER_DAY_MAX = 100_000


def load_auto(raw: object) -> dict:
    """An agent's new-visitor settings, with the defaults filled in."""
    try:
        data = json.loads(raw or "{}") if isinstance(raw, str) else (raw or {})
    except ValueError:
        data = {}
    out = dict(AUTO_DEFAULTS)
    if isinstance(data, dict):
        out["on"] = bool(data.get("on", False))
        for key in ("messages_per_day", "tokens_per_day", "per_day", "expires_days"):
            value = data.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                out[key] = value
    return out


def clean_auto(value: object, *, base: dict | None = None) -> dict:
    """New-visitor settings from the owner, validated; keys not sent keep
    ``base``'s. ValueError otherwise."""
    out = load_auto(base or {})
    if not isinstance(value, dict):
        raise ValueError("Invalid settings for new visitors")
    if "on" in value:
        if not isinstance(value["on"], bool):
            raise ValueError("Invalid settings for new visitors")
        out["on"] = value["on"]
    for key in ("messages_per_day", "tokens_per_day"):
        if key in value:
            out[key] = clean_limit(value[key], out[key])
    if "per_day" in value:
        per_day = value["per_day"]
        if isinstance(per_day, bool) or not isinstance(per_day, int) or not (
                0 <= per_day <= AUTO_PER_DAY_MAX):
            raise ValueError(f"New visitors a day: 0 (no limit) to {AUTO_PER_DAY_MAX:,}")
        out["per_day"] = per_day
    if "expires_days" in value:
        days = value["expires_days"]
        if isinstance(days, bool) or not isinstance(days, int) or not 0 <= days <= EXPIRY_MAX_DAYS:
            raise ValueError(f"A new visitor's code lasts 0 (for good) to {EXPIRY_MAX_DAYS} days")
        out["expires_days"] = days
    return out


# Other AI agents over MCP (public_agent_mcp, plan §5.13): whether they may
# connect at all (``on``, off until the owner turns it on), how many messages
# one code's agents may send an hour (``per_hour``, 0: no limit), and the
# daily limits of codes made for agents — by the owner, or at an agent's
# sign-in when the page makes codes for new visitors. ``peers``: this agent
# and the owner's other agents a visitor's code opens ask each other for that
# visitor (visitor_agents) — on until the owner turns it off.
AGENT_DEFAULTS: dict = {"on": False, "per_hour": 30, "messages_per_day": 20,
                        "tokens_per_day": 200_000, "peers": True}
AGENT_PER_HOUR_MAX = 1000
CODE_KINDS = ("person", "agent")


def load_agents(raw: object) -> dict:
    """An agent's settings for other AI agents, with the defaults filled in."""
    try:
        data = json.loads(raw or "{}") if isinstance(raw, str) else (raw or {})
    except ValueError:
        data = {}
    out = dict(AGENT_DEFAULTS)
    if isinstance(data, dict):
        out["on"] = bool(data.get("on", False))
        out["peers"] = data.get("peers", True) is not False
        for key in ("per_hour", "messages_per_day", "tokens_per_day"):
            value = data.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                out[key] = value
    return out


def clean_agents(value: object, *, base: dict | None = None) -> dict:
    """Settings for other AI agents from the owner, validated; keys not sent
    keep ``base``'s. ValueError otherwise."""
    out = load_agents(base or {})
    if not isinstance(value, dict):
        raise ValueError("Invalid settings for AI agents")
    for key in ("on", "peers"):
        if key in value:
            if not isinstance(value[key], bool):
                raise ValueError("Invalid settings for AI agents")
            out[key] = value[key]
    if "per_hour" in value:
        per_hour = value["per_hour"]
        if isinstance(per_hour, bool) or not isinstance(per_hour, int) or not (
                0 <= per_hour <= AGENT_PER_HOUR_MAX):
            raise ValueError(f"Agent messages an hour: 0 (no limit) to {AGENT_PER_HOUR_MAX:,}")
        out["per_hour"] = per_hour
    for key in ("messages_per_day", "tokens_per_day"):
        if key in value:
            out[key] = clean_limit(value[key], out[key])
    return out


# Connected systems (plan §5.14): the tools of the agent's MCP servers and
# HTTP APIs its visitors may use, on the owner's connection. None until the
# owner ticks some. Each goes into the visitor's speaker assertion by the
# agent's name for it (mcp_names.proxy_tool_name), so the names are bounded
# to keep that header small.
MAX_CONNECTED_TOOLS = 32
CONNECTED_NAMES_MAX_CHARS = 2400
_PROXY_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_CONN_SERVER_MAX = 200
_CONN_TOOL_MAX = 256


def _connections_of(data: object) -> dict[str, list[str]]:
    tools = data.get("tools") if isinstance(data, dict) else None
    out: dict[str, list[str]] = {}
    if not isinstance(tools, dict):
        return out
    count = 0
    for server, names in tools.items():
        if not isinstance(server, str) or not server or len(server) > _CONN_SERVER_MAX:
            continue
        if not isinstance(names, list):
            continue
        kept = [n for n in dict.fromkeys(names)
                if isinstance(n, str) and n and len(n) <= _CONN_TOOL_MAX]
        kept = kept[:max(0, MAX_CONNECTED_TOOLS - count)]
        if kept:
            out[server] = kept
            count += len(kept)
    return out


def load_connections(raw: object) -> dict[str, list[str]]:
    """The page's connected tools: ``{server: [tool, ...]}`` ({} for none)."""
    try:
        data = json.loads(raw or "{}") if isinstance(raw, str) else (raw or {})
    except ValueError:
        data = {}
    return _connections_of(data)


def clean_connections(value: object) -> dict[str, list[str]]:
    """The owner's pick, ``{"tools": {server: [tool, ...]}}``, validated for
    shape and size (whether the agent may use each server is the route's
    check). ValueError otherwise."""
    from captain_claw.mcp_names import proxy_tool_name

    if not isinstance(value, dict) or not isinstance(value.get("tools", {}), dict):
        raise ValueError("Invalid connected tools")
    tools = value.get("tools", {})
    count = 0
    for server, names in tools.items():
        if not isinstance(server, str) or not server or len(server) > _CONN_SERVER_MAX:
            raise ValueError("Invalid connected tools")
        if not isinstance(names, list) or not all(
                isinstance(n, str) and n and len(n) <= _CONN_TOOL_MAX for n in names):
            raise ValueError("Invalid connected tools")
        count += len(set(names))
    if count > MAX_CONNECTED_TOOLS:
        raise ValueError(f"Visitors may use at most {MAX_CONNECTED_TOOLS} connected tools")
    out = _connections_of(value)
    names = [proxy_tool_name(s, t) for s, ts in out.items() for t in ts]
    bad = next((n for n in names if not _PROXY_NAME_RE.fullmatch(n)), None)
    if bad is not None:
        raise ValueError(f"{bad} can't be offered to visitors: its name is too long or "
                         "has characters a model's tool name can't")
    if sum(len(n) for n in names) > CONNECTED_NAMES_MAX_CHARS:
        raise ValueError("Those tools' names are too long together: pick fewer")
    return out


def connected_tool_names(raw: object) -> list[str]:
    """The agent's names for the page's connected tools (``mcp_<server>_<tool>``)."""
    from captain_claw.mcp_names import proxy_tool_name

    return [proxy_tool_name(s, t) for s, ts in load_connections(raw).items() for t in ts]


def auto_expiry(auto: dict, now: datetime | None = None) -> str:
    """When a code made for a new visitor now stops working ("" never)."""
    days = int(auto.get("expires_days") or 0)
    if days <= 0:
        return ""
    return ((now or datetime.now(UTC)) + timedelta(days=days)).isoformat()


def day_start(now: datetime | None = None) -> str:
    """The current UTC day's midnight, as stored timestamps compare."""
    now = now or datetime.now(UTC)
    return datetime(now.year, now.month, now.day, tzinfo=UTC).isoformat()


def guest_limits(row: dict) -> dict[str, int]:
    """A code row's guest limits, from its guest's metadata."""
    try:
        meta = json.loads(row.get("guest_metadata") or "{}")
    except (TypeError, ValueError):
        meta = {}
    out = {}
    for key in ("messages_per_day", "tokens_per_day"):
        try:
            out[key] = max(0, int(meta.get(key) or 0))
        except (TypeError, ValueError):
            out[key] = 0
    return out


def code_refs(code: dict) -> list[str]:
    """The agents a code row opens (``agent_refs``, oldest first)."""
    raw = code.get("agent_refs")
    try:
        refs = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        refs = None
    if isinstance(refs, list):
        return [str(r) for r in refs if r]
    return [str(code["agent_ref"])] if code.get("agent_ref") else []


def guest_info(user: dict | None) -> dict:
    """``metadata.public`` of a guest (``ref``, ``owner``, ``code``), else {}."""
    if not user:
        return {}
    meta = user.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta or "{}")
        except ValueError:
            return {}
    info = meta.get("public") if isinstance(meta, dict) else None
    return info if isinstance(info, dict) else {}


# ── Page: slug and settings ───────────────────────────────────────────────

SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,46}[a-z0-9])?$")
RESERVED_SLUGS = frozenset({"api", "fd", "ws", "assets", "admin", "console", "static", "new"})

SETTINGS_LIMITS = {"title": 80, "tagline": 160, "welcome": 2000, "starter": 160, "paused_message": 300}
MAX_STARTERS = 4
THEMES = ("auto", "light", "dark")
_ACCENT_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
DEFAULT_ACCENT = "#7c5cff"


def clean_slug(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid address")
    slug = value.strip().lower()
    if not SLUG_RE.fullmatch(slug) or "--" in slug:
        raise ValueError("The address uses 1–48 lowercase letters, digits and single dashes")
    if slug in RESERVED_SLUGS:
        raise ValueError("That address is reserved")
    return slug


def suggest_slug(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:40].strip("-")
    return base or "agent"


def clean_settings(value: object, *, base: dict | None = None) -> dict:
    """The page's look, validated: ``title``, ``tagline``, ``welcome``,
    ``starters`` (up to 4), ``accent`` (#rrggbb) and ``theme``; and
    ``schedules`` (visitors may schedule tasks), ``checkins`` (the agent may
    write to visitors first), ``search`` (search engines may find the page,
    public_search), ``share`` (the page's Share button, on unless turned
    off), ``paused_message`` (what visitors are told while its owner pauses
    it; "" for the standard words), ``voice`` (answers read aloud and voice
    messages, public_voice). Keys not sent keep ``base``'s values."""
    out = dict(base or {})
    if value is None:
        return out
    if not isinstance(value, dict):
        raise ValueError("Invalid page settings")
    for key in ("title", "tagline"):
        if key in value:
            out[key] = one_line(value[key], SETTINGS_LIMITS[key])
    if "welcome" in value:
        text = str(value["welcome"] or "").strip()
        if len(text) > SETTINGS_LIMITS["welcome"]:
            raise ValueError(f"The welcome text has at most {SETTINGS_LIMITS['welcome']} characters")
        out["welcome"] = text
    if "starters" in value:
        starters = value["starters"]
        if not isinstance(starters, list) or len(starters) > MAX_STARTERS:
            raise ValueError(f"Up to {MAX_STARTERS} starter prompts")
        out["starters"] = [s for s in (one_line(x, SETTINGS_LIMITS["starter"]) for x in starters) if s]
    if "accent" in value:
        accent = str(value["accent"] or "")
        if accent and not _ACCENT_RE.fullmatch(accent):
            raise ValueError("The accent colour is #rrggbb")
        out["accent"] = accent.lower()
    if "theme" in value:
        if value["theme"] not in THEMES:
            raise ValueError("The theme is auto, light or dark")
        out["theme"] = value["theme"]
    if "schedules" in value:  # visitors may have the agent schedule tasks (public_schedules)
        out["schedules"] = bool(value["schedules"])
    if "checkins" in value:  # the agent may write to visitors first (public_checkins)
        out["checkins"] = clean_checkins(value["checkins"])
    if "embed" in value:  # a chat bubble on the owner's own website (public_embed)
        out["embed"] = clean_embed(value["embed"])
    if "search" in value:  # search engines may find the page (public_search)
        out["search"] = value["search"] is True
    if "share" in value:  # visitors may share the page's link from it
        out["share"] = value["share"] is not False
    if "paused_message" in value:  # what visitors are told while it's paused
        text = "\n".join(ln.rstrip() for ln in str(value["paused_message"] or "").strip().splitlines())
        if len(text) > SETTINGS_LIMITS["paused_message"]:
            raise ValueError(f"The message while paused has at most {SETTINGS_LIMITS['paused_message']} characters")
        out["paused_message"] = text
    if "voice" in value:  # answers read aloud, voice messages (public_voice)
        from captain_claw.flight_deck import public_voice

        out["voice"] = public_voice.clean_voice(value["voice"])
    return out


# Check-ins (public_checkins): now and then the agent writes to a visitor first
# — a short question or something it checked — when there is something worth
# saying. Off until its owner turns them on; at most one per visitor every
# ``every_hours`` (never more often than CHECKINS_MIN_HOURS).
CHECKINS_DEFAULT_HOURS = 24
CHECKINS_MIN_HOURS = 12
CHECKINS_MAX_HOURS = 30 * 24


def clean_checkins(value: object) -> dict:
    """``{on, every_hours}``, validated: ValueError when it isn't that shape
    or the gap is out of range."""
    if not isinstance(value, dict):
        raise ValueError("Invalid check-in settings")
    hours = value.get("every_hours", CHECKINS_DEFAULT_HOURS)
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        raise ValueError("How often is a number of hours")
    hours = int(hours)
    if not CHECKINS_MIN_HOURS <= hours <= CHECKINS_MAX_HOURS:
        raise ValueError(f"A check-in goes at most once every {CHECKINS_MIN_HOURS} hours, "
                         f"and at least once every {CHECKINS_MAX_HOURS // 24} days")
    return {"on": value.get("on") is True, "every_hours": hours}


def load_checkins(settings: dict) -> dict:
    """The page's check-ins as stored, read leniently: off, and the default
    gap, unless its owner set them (an out-of-range gap reads as the floor or
    the ceiling, never more often)."""
    raw = settings.get("checkins") if isinstance(settings, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    try:
        hours = int(raw.get("every_hours", CHECKINS_DEFAULT_HOURS))
    except (TypeError, ValueError):
        hours = CHECKINS_DEFAULT_HOURS
    return {"on": raw.get("on") is True,
            "every_hours": max(CHECKINS_MIN_HOURS, min(CHECKINS_MAX_HOURS, hours))}


# The page in a chat bubble on other websites (embed.js): off until its owner
# turns it on; no sites listed = any site may show it.
EMBED_MAX_SITES = 20
_EMBED_SITE_RE = re.compile(
    r"^https://(\*\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+(?::\d{1,5})?$"
    r"|^http://(localhost|127\.0\.0\.1)(?::\d{1,5})?$")


def clean_embed_site(value: object) -> str:
    """A website allowed to show the page, as its origin: ``https://example.com``,
    ``https://*.example.com`` or a local ``http://localhost:4321``. A pasted
    address with a path keeps only its origin. ValueError otherwise."""
    text = str(value or "").strip().lower().rstrip("/")
    if not text:
        raise ValueError("Empty website")
    if "://" not in text:
        text = "https://" + text
    scheme, _, rest = text.partition("://")
    host = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    site = f"{scheme}://{host}"
    if not _EMBED_SITE_RE.fullmatch(site):
        raise ValueError(f"“{one_line(value, 80)}” isn't a website address like https://example.com")
    return site


def clean_embed(value: object) -> dict:
    """``{on, sites}``: whether other websites may show the page in a frame,
    and which (none listed: any)."""
    if not isinstance(value, dict):
        raise ValueError("Invalid website setting")
    sites_in = value.get("sites") or []
    if not isinstance(sites_in, list):
        raise ValueError("Invalid website list")
    sites: list[str] = []
    for item in sites_in:
        if not str(item or "").strip():
            continue
        site = clean_embed_site(item)
        if site not in sites:
            sites.append(site)
    if len(sites) > EMBED_MAX_SITES:
        raise ValueError(f"Up to {EMBED_MAX_SITES} websites")
    on = value.get("on", False)
    if not isinstance(on, bool):
        raise ValueError("Invalid website setting")
    return {"on": on, "sites": sites}


def load_embed(settings: dict) -> dict:
    """The page's website setting from its settings, off when absent or bad."""
    raw = settings.get("embed") if isinstance(settings, dict) else None
    try:
        return clean_embed(raw) if isinstance(raw, dict) else {"on": False, "sites": []}
    except ValueError:
        return {"on": False, "sites": []}


def frame_ancestors(settings: dict) -> str:
    """The page's CSP ``frame-ancestors``: its own deck only, unless its owner
    lets websites show it (``*`` when they named none)."""
    embed = load_embed(settings)
    if not embed["on"]:
        return "'self'"
    return "'self' " + (" ".join(embed["sites"]) if embed["sites"] else "*")


def load_settings(raw: object) -> dict:
    try:
        data = json.loads(raw or "{}") if isinstance(raw, str) else (raw or {})
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


async def follow_rename(db, ref: str, old: str, new: str) -> bool:
    """A renamed agent's page takes its new name when it still shows the old
    one (the wizard publishes it under the agent's name); a name the owner
    gave the page itself stays. True when the page changed. (Both names as the
    registry keeps them: runs of spaces made one.)"""
    if not new or old == new:
        return False
    row = await db.get_public_agent(ref)
    if row is None:
        return False
    settings = load_settings(row.get("settings"))
    if " ".join(str(settings.get("title") or "").split()) != old:
        return False  # its own name, or none (it shows the agent's anyway)
    settings["title"] = new[:SETTINGS_LIMITS["title"]]
    await db.update_public_agent(ref, str(row["owner_id"]), settings=json_dumps(settings))
    return True


# ── The agent's picture ───────────────────────────────────────────────────

# The owner's own setting (stores/agentAvatarStore.ts): their agent's id → an
# emoji, or the id of a picture they uploaded (agent_avatar_routes).
AVATARS_SETTING = "fd:agent-avatars"
_IMAGE_ID = re.compile(r"[0-9a-f]{32}")
PICTURE_PATH = "/fd/public/a/{slug}/picture"


def avatar_key(rec: sharing.AgentRecord) -> str:
    """The agent's id in its owner's deck, as their pictures are kept by it:
    ``proc-<slug>`` for a process agent, the container's short id for a
    Docker one ('' when it can't be read)."""
    if rec.runtime == "process":
        return f"proc-{rec.slug}"
    return sharing.deck_agent_id(rec)


async def avatar_key_of(rec: sharing.AgentRecord) -> str:
    """``avatar_key``, off the event loop when it asks Docker."""
    import asyncio

    return avatar_key(rec) if rec.runtime == "process" else await asyncio.to_thread(avatar_key, rec)


async def owner_avatar(db, row: dict, rec: sharing.AgentRecord | None) -> dict:
    """The picture the agent's owner gave it in their deck: ``{"emoji"}``,
    ``{"image": <id>}``, or ``{}`` (its initials)."""
    if rec is None:
        return {}
    try:
        avatars = json.loads(await db.get_setting(row["owner_id"], AVATARS_SETTING) or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(avatars, dict) or not avatars:
        return {}
    key = await avatar_key_of(rec)
    entry = avatars.get(key) if key else None
    if not isinstance(entry, dict):
        return {}
    emoji, image = entry.get("emoji"), entry.get("image")
    if isinstance(emoji, str) and emoji.strip() and len(emoji) <= 16:
        return {"emoji": emoji.strip()}
    if isinstance(image, str) and _IMAGE_ID.fullmatch(image):
        return {"image": image}
    return {}


def picture_view(slug: str, avatar: dict) -> dict | None:
    """The picture as visitors get it: the emoji, or the image's address on
    the public page (``?v=`` changes with the picture); None: its initials."""
    if avatar.get("emoji"):
        return {"emoji": avatar["emoji"]}
    if avatar.get("image"):
        return {"image": PICTURE_PATH.format(slug=slug) + "?v=" + avatar["image"][:12]}
    return None


async def agent_picture(db, row: dict, rec: sharing.AgentRecord | None) -> dict | None:
    try:
        return picture_view(row["slug"], await owner_avatar(db, row, rec))
    except Exception:  # noqa: BLE001 — a page never fails on its picture
        return None


def page_view(row: dict, rec: sharing.AgentRecord | None, *, disclaimer: str = "",
              picture: dict | None = None, made_by: dict | None = None,
              trusted: bool = True) -> dict:
    """What the visitor's page shows before and after the code: never the
    owner's account, the agent's ref, host, port or token. ``picture``: what
    its owner gave it (:func:`agent_picture`), or None for its initials.
    ``made_by``: a creator's page names its maker and the deck, which the page
    can't hide, and leads to the maker's own page (:func:`provenance`; None
    for an admin's). ``trusted``: its
    apps and HTML files may open windows outside their sandbox (creators.py)."""
    settings = load_settings(row.get("settings"))
    name = rec.name if rec is not None else ""
    return {
        "slug": row["slug"],
        "title": settings.get("title") or name or "Agent",
        "tagline": settings.get("tagline") or "",
        "welcome": settings.get("welcome") or "",
        "starters": list(settings.get("starters") or []),
        "accent": settings.get("accent") or DEFAULT_ACCENT,
        "picture": picture,
        "theme": settings.get("theme") or "auto",
        "schedules": settings.get("schedules", True) is not False,
        # The agent may write to them first (public_checkins): the menu's switch.
        "checkins": load_checkins(settings)["on"],
        # A Share button sends the page's own link (never a code); on unless its owner turned it off.
        "share": settings.get("share", True) is not False,
        # Its owner's own words while they pause it ("" for the standard ones).
        "paused_message": paused_message(row),
        "disclaimer": disclaimer,
        "status": page_status(row, rec),
        "files": bool(rec is not None and rec.runtime == "process"),
        # A visitor without a code can press Start and get one.
        "auto": bool(load_auto(row.get("auto_codes"))["on"]),
        # Other AI agents may connect at this address (public_agent_mcp).
        "mcp": f"/a/{row['slug']}/mcp" if load_agents(row.get("agents"))["on"] else "",
        "made_by": made_by,
        "trusted": trusted,
    }


PROVENANCE_NAME_MAX = 60


def shows_powered_by(cfg: dict) -> bool:
    """The deck's visitor pages say "Powered by Captain", as its sign-in page
    does, unless an admin turned that off (Admin → Settings → Branding)."""
    return cfg.get("show_powered_by") is not False


async def powered_by(db) -> bool:
    from captain_claw.flight_deck import creators

    try:
        return shows_powered_by(await creators.deck_config(db))
    except Exception:  # noqa: BLE001 — the default, as the sign-in page's
        return True


async def provenance(db, row: dict) -> tuple[dict | None, bool]:
    """``(made_by, trusted)`` for :func:`page_view`: an admin's page shows no
    maker; a creator's names them (their display name, never their email) and
    the deck. Trusted: an admin, or a creator an admin trusts."""
    from captain_claw.flight_deck import creators

    try:
        owner = await db.get_user_by_id(str(row.get("owner_id") or ""))
    except Exception:  # noqa: BLE001 — fail closed: shown as a creator's, untrusted
        owner = None
    if creators.is_admin(owner):
        return None, True
    from captain_claw.flight_deck import creator_pages

    cfg = await creators.deck_config(db)
    name = one_line((owner or {}).get("display_name") or "", PROVENANCE_NAME_MAX) or "a creator"
    deck = one_line(cfg.get("instance_name") or "Captain", PROVENANCE_NAME_MAX)
    # Their page of their own (C5), when it can be opened now: the name leads there.
    handle = await creator_pages.handle_of(db, str((owner or {}).get("id") or "")) if owner else ""
    return ({"name": name, "deck": deck, "path": creator_pages.PATH.format(handle=handle) if handle else ""},
            creators.is_trusted(owner))


def listing_view(row: dict, rec: sharing.AgentRecord | None, *,
                 picture: dict | None = None) -> dict | None:
    """A public agent as the deck's sign-in page lists it, or None when it
    isn't open to visitors now (paused, gone, or a stopped Docker agent).
    Only what its page shows anyone anyway."""
    status = page_status(row, rec)
    if status not in ("open", "asleep"):
        return None
    view = page_view(row, rec, picture=picture)
    return {"slug": view["slug"], "path": f"/a/{view['slug']}", "title": view["title"],
            "tagline": view["tagline"], "accent": view["accent"], "picture": view["picture"],
            "status": status,
            "auto": view["auto"], "greeting": greeting_of(view["welcome"]),
            "starters": view["starters"][:LISTED_STARTERS]}


LISTED_STARTERS = 3
GREETING_MAX = 200
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_MARKS = re.compile(r"(\*\*|__|[*_`~]|^#+\s*|^>\s*)", re.M)


def greeting_of(welcome: str) -> str:
    """The page's welcome as one short plain line, for the sign-in page's
    card: its first paragraph without markdown, cut at a word."""
    paras = [p for p in re.split(r"\n\s*\n", (welcome or "").strip()) if p.strip()]
    # A heading on its own is a title, not what the agent says.
    said = [p for p in paras if not all(ln.lstrip().startswith("#") for ln in p.splitlines() if ln.strip())]
    first = (said or paras or [""])[0]
    lines = [ln for ln in first.splitlines() if not ln.lstrip().startswith("#")] or first.splitlines()
    text = _MD_MARKS.sub("", _MD_LINK.sub(r"\1", "\n".join(lines)))
    text = " ".join(text.split())
    if len(text) <= GREETING_MAX:
        return text
    cut = text[: GREETING_MAX - 1].rsplit(" ", 1)[0].rstrip(",;:—- ")
    return f"{cut}…"


def closed(row: dict) -> bool:
    """Paused: by its owner, or held by the deck (creators.py)."""
    return bool(row.get("paused")) or bool(row.get("held"))


PAUSED_REASON = "This agent is taking a break. Try again later."


def paused_message(row: dict) -> str:
    """What its owner tells visitors while they pause the page, "" when they
    wrote nothing or it isn't paused by them (the deck's hold has its own
    words: the owner's "back on Monday" might not be true then)."""
    if not row.get("paused") or row.get("held"):
        return ""
    return str(load_settings(row.get("settings")).get("paused_message") or "").strip()[
        :SETTINGS_LIMITS["paused_message"]]


def paused_reason(row: dict) -> str:
    """Why a paused page refuses: its owner's words, else the standard ones.
    The page, Telegram and other agents (MCP, A2A) all say this."""
    return paused_message(row) or PAUSED_REASON


def taken_down(row: dict | None) -> dict | None:
    """An admin took this page down (C6): ``{reason, at, by}``, else None.
    Its owner can't make it public again until an admin allows it."""
    try:
        value = json.loads((row or {}).get("taken_down") or "null")
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    return {"reason": str(value.get("reason") or ""), "at": str(value.get("at") or ""),
            "by": str(value.get("by") or "")}


def page_status(row: dict | None, rec: sharing.AgentRecord | None) -> str:
    """``open`` | ``asleep`` (wakes on chat) | ``stopped`` | ``paused`` | ``gone``."""
    if row is None or not row.get("enabled") or rec is None or rec.owner != row.get("owner_id"):
        return "gone"
    if sharing.check_shareable(rec, rec.owner) is not None:
        return "gone"
    if closed(row):
        return "paused"
    if rec.running:
        return "open"
    return "asleep" if rec.runtime == "process" else "stopped"


# ── What the owner's agent is told (public_visitors.md) ──────────────────

VISITORS_FILE_MAX = 1_500
VISITORS_HEADING = "## Your public page"
VISITORS_TEXT = (
    "Your owner has made a public page for you, “{title}”, at /a/{slug}. Visitors open it with "
    "an access code and chat with you there ({codes}). Each visitor has their own private "
    "conversations, files and tables, which your owner can read in Flight Deck, where the "
    "page's limits and today's numbers are too. Never pass one visitor's conversation on to "
    "another, and never put who a visitor is or anything you learn from them into insights, "
    "playbooks, topics or files.")
VISITORS_AUTO = "anyone can come in: a new visitor gets a code of their own automatically"
VISITORS_PAUSED = " The page is paused right now: visitors can't chat until your owner turns it back on."


def codes_phrase(counts: dict) -> str:
    """"3 active access codes, 2 of them used so far"; stable through the day
    (no daily numbers: the block sits in the cached part of the prompt)."""
    active, used = int(counts.get("active") or 0), int(counts.get("used") or 0)
    if not active:
        return "no access codes are active yet"
    noun = "access code" if active == 1 else "access codes"
    if not used:
        return f"{active} active {noun}, not used yet"
    if active == 1:
        return "1 active access code, already used"
    return f"{active} active {noun}, {used} of them used so far"


async def compose_visitors_file(db, rec: sharing.AgentRecord) -> str:
    """``public_visitors.md`` for agent ``rec``: "" unless it's public (the
    file is then removed). Only the owner's instances read it."""
    row = await db.get_public_agent(rec.ref)
    if row is None or not row.get("enabled") or row.get("owner_id") != rec.owner:
        return ""
    title = one_line(load_settings(row.get("settings")).get("title") or rec.name or "Agent", 80)
    # With new visitors' own codes on, the count changes with every visitor:
    # say what the door is instead, so the note (cached prompt) stays put.
    codes = (VISITORS_AUTO if load_auto(row.get("auto_codes"))["on"]
             else codes_phrase(await db.count_public_codes(rec.ref)))
    text = VISITORS_HEADING + "\n" + VISITORS_TEXT.format(title=title, slug=row["slug"], codes=codes)
    if closed(row):
        text += VISITORS_PAUSED
    return text[:VISITORS_FILE_MAX]


# ── The guest a request is for ────────────────────────────────────────────


class GuestRefused(Exception):  # noqa: N818 — reads as the condition
    """Why a visitor can't go on (``code``, ``status`` HTTP, ``reason`` shown)."""

    def __init__(self, code: str, status: int, reason: str):
        super().__init__(reason)
        self.code, self.status, self.reason = code, status, reason


async def resolve_public(db, slug: str) -> tuple[dict, sharing.AgentRecord]:
    """The public agent at ``slug`` and its record, open to visitors now;
    GuestRefused otherwise (the same answer for "no such page" and "not
    public anymore", so slugs can't be probed for past agents)."""
    import asyncio

    row = await db.get_public_agent_by_slug(slug) if isinstance(slug, str) else None
    if row is None or not row.get("enabled"):
        raise GuestRefused("gone", 404, "This page isn't available")
    rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
    status = page_status(row, rec)
    if status == "gone" or rec is None:
        raise GuestRefused("gone", 404, "This page isn't available")
    if status == "paused":
        raise GuestRefused("paused", 503, paused_reason(row))
    return row, rec


async def check_guest(db, claims: dict, slug: str) -> tuple[dict, dict, sharing.AgentRecord, dict]:
    """``(guest user, public agent row, agent record, code row)`` for a guest
    token's claims on ``slug``'s page, every one still valid; else GuestRefused."""
    row, rec = await resolve_public(db, slug)
    if claims.get("slug") != slug or claims.get("ref") != row["agent_ref"]:
        raise GuestRefused("signed_out", 401, "Enter your code again")
    code = await db.get_public_code(str(claims.get("cid") or ""))
    return await _check_code(db, code, row, rec, str(claims.get("sub") or ""))


async def _check_code(db, code: dict | None, row: dict, rec: sharing.AgentRecord,
                      guest_id: str = "") -> tuple[dict, dict, sharing.AgentRecord, dict]:
    if code is None or row["agent_ref"] not in code_refs(code) or code["owner_id"] != row["owner_id"]:
        raise GuestRefused("signed_out", 401, "Enter your code again")
    if guest_id and code["user_id"] != guest_id:
        raise GuestRefused("signed_out", 401, "Enter your code again")
    if code["status"] != "active":
        raise GuestRefused("revoked", 403, "This code no longer works")
    if expired(code.get("expires_at") or ""):
        raise GuestRefused("expired", 403, "This code has expired")
    guest = await db.get_user_by_id(code["user_id"])
    if guest is None or guest_info(guest).get("code") != code["id"]:
        raise GuestRefused("revoked", 403, "This code no longer works")
    return guest, row, rec, code


# Why a new visitor gets no code of their own (GuestRefused reasons).
NO_AUTO_REASON = "This page needs an access code."
DOOR_FULL_REASON = "This page has taken all the new visitors it can today. Try again tomorrow."
DOOR_CLOSED_REASON = "This page can't take new visitors right now. Enter a code if you have one."


async def redeem(db, slug: str, raw_code: object) -> tuple[dict, dict, sharing.AgentRecord, dict]:
    """The guest behind a typed code on ``slug``'s page; GuestRefused with the
    same answer for a malformed, unknown or other agent's code."""
    row, rec = await resolve_public(db, slug)
    code = normalize_code(raw_code)
    stored = await db.get_public_code_by_hash(code_hash(code)) if code else None
    if stored is None or row["agent_ref"] not in code_refs(stored):
        raise GuestRefused("bad_code", 401, "That code doesn't work here. Check it and try again.")
    return await _check_code(db, stored, row, rec)


def guest_display_name(guest: dict) -> str:
    """What the agent calls the visitor: the name they typed, else "Visitor"."""
    return one_line(guest.get("display_name") or "", NAME_MAX) or "Visitor"


def session_expiry(*, remember: bool = True) -> str:
    return (datetime.now(UTC) + (SESSION_TTL if remember else SHORT_SESSION_TTL)).isoformat()


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


async def recheck_guest(db, slug: str, ref: str, code_id: str, guest_id: str) -> None:
    """An open guest socket's re-check, from the DB only (the agent's record
    is the member watchdog's own check): the page at ``slug`` still public,
    not paused and still ``ref``'s; the code still this guest's, active and
    unexpired. GuestRefused otherwise."""
    row = await db.get_public_agent_by_slug(slug)
    if row is None or not row.get("enabled") or row["agent_ref"] != ref:
        raise GuestRefused("gone", 404, "This page isn't available")
    if closed(row):
        raise GuestRefused("paused", 503, paused_reason(row))
    code = await db.get_public_code(code_id)
    if code is None or code["user_id"] != guest_id or ref not in code_refs(code):
        raise GuestRefused("signed_out", 401, "Enter your code again")
    if code["status"] != "active":
        raise GuestRefused("revoked", 403, "This code no longer works")
    if expired(code.get("expires_at") or ""):
        raise GuestRefused("expired", 403, "This code has expired")


async def code_agents(db, code: dict, current_ref: str) -> list[dict]:
    """The agents a visitor's code opens that they can go to now, as the
    page shows them (title, tagline, accent, status; ``current``: this
    page's). An agent no longer public, or its owner's no more, is left out."""
    import asyncio

    out = []
    for ref in code_refs(code):
        row = await db.get_public_agent(ref)
        if row is None or not row.get("enabled") or row.get("owner_id") != code["owner_id"]:
            continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, ref)
        view = page_view(row, rec)
        if view["status"] == "gone":
            continue
        out.append({"slug": view["slug"], "title": view["title"], "tagline": view["tagline"],
                    "accent": view["accent"], "picture": await agent_picture(db, row, rec),
                    "status": view["status"], "current": ref == current_ref})
    return out


MAX_JOINABLE = 12


async def joinable_agents(db, code: dict) -> list[dict]:
    """More of the code's owner's agents the visitor can add to their code
    themself (``/join``): each one the sign-in page lists and that lets anyone
    in (Start gives a new visitor a code), open now — only what the sign-in
    page shows anyone anyway. Not those the code opens already."""
    import asyncio

    have = set(code_refs(code))
    out: list[dict] = []
    for row in await db.list_public_agents(code["owner_id"]):
        if (row["agent_ref"] in have or not row.get("enabled") or closed(row)
                or not row.get("listed") or not load_auto(row.get("auto_codes"))["on"]):
            continue
        rec = await asyncio.to_thread(sharing.resolve_agent_record, row["agent_ref"])
        view = listing_view(row, rec)
        if view is None:
            continue
        out.append({"slug": view["slug"], "title": view["title"], "tagline": view["tagline"],
                    "accent": view["accent"], "picture": await agent_picture(db, row, rec),
                    "status": view["status"]})
        if len(out) >= MAX_JOINABLE:
            break
    return out


# ── Purging a deleted code's visitor ─────────────────────────────────────

PURGE_PATH = "/api/speaker/purge"
PURGE_PENDING_KEY = "fd:public-purge-pending"
PURGE_KEEP_DAYS = 30
PURGE_PENDING_MAX = 500
PURGE_TIMEOUT_S = 15.0
_PURGE_LOCK = asyncio.Lock()


def _purge_user(guest_id: str, name: str) -> dict:
    """The guest as call_agent signs for them (their users row is gone)."""
    return {"id": guest_id, "display_name": name or "Visitor", "metadata": {"public": {}}}


async def _purge_on(db, ref: str, guest_id: str, name: str) -> str:
    """Ask one agent to remove one visitor: ``"done"``, ``"retry"`` (stopped,
    unreachable, too old for the route) or ``"drop"`` (it refused for good)."""
    from fastapi import HTTPException

    from captain_claw.flight_deck import shared_workspace as sw

    try:
        rec = await asyncio.to_thread(sharing.resolve_agent_record, ref, strict=True)
    except sharing.RecordUnavailable:
        return "retry"
    if rec is None:
        return "done"  # the agent itself is gone, and its data with it
    if not rec.running:
        return "retry"
    try:
        resp = await sw.call_agent(db, _purge_user(guest_id, name), rec, "POST", PURGE_PATH,
                                   timeout=PURGE_TIMEOUT_S)
    except HTTPException as exc:
        if exc.status_code in (426, 502, 503, 504):
            return "retry"
        log.warning("An agent refused to remove a deleted code's visitor", agent=rec.slug,
                    status=exc.status_code)
        return "drop"
    try:
        counts = resp.json()
    except ValueError:
        counts = None
    counts = counts if isinstance(counts, dict) else {}
    log.info("Removed a deleted code's visitor from an agent", agent=rec.slug,
             **{k: counts.get(k) for k in ("sessions", "files", "tables")})
    return "done"


def _pending_list(raw: str | None) -> list[dict]:
    try:
        items = json.loads(raw or "[]")
    except ValueError:
        return []
    return [i for i in items if isinstance(i, dict) and isinstance(i.get("ref"), str)
            and isinstance(i.get("guest"), str)] if isinstance(items, list) else []


async def _change_pending(db, *, add: list[dict] = (), done: set = frozenset()) -> None:
    async with _PURGE_LOCK:
        items = _pending_list(await db.get_system_setting(PURGE_PENDING_KEY))
        cutoff = (datetime.now(UTC) - timedelta(days=PURGE_KEEP_DAYS)).isoformat()
        keep = [i for i in items if (i["ref"], i["guest"]) not in done
                and str(i.get("at") or "") >= cutoff]
        have = {(i["ref"], i["guest"]) for i in keep}
        keep += [i for i in add if (i["ref"], i["guest"]) not in have]
        if keep != items:
            await db.set_system_setting(PURGE_PENDING_KEY, json.dumps(keep[-PURGE_PENDING_MAX:]))


async def purge_guest(db, refs, guest_id: str, name: str = "") -> list[str]:
    """Remove a deleted code's visitor from every agent in ``refs`` now, and
    queue the agents that can't be asked right now. Returns those refs."""
    from captain_claw.flight_deck import public_schedules

    try:  # their scheduled tasks go with them
        public_schedules.delete_all(guest_id)
    except Exception as exc:  # noqa: BLE001 — a task left behind stops on its own
        log.warning("Couldn't remove a visitor's scheduled tasks", error=type(exc).__name__)
    later: list[str] = []
    for ref in dict.fromkeys(refs):
        try:
            outcome = await _purge_on(db, ref, guest_id, name)
        except Exception as exc:  # noqa: BLE001 — never fail the delete over it
            log.warning("Couldn't ask an agent to remove a visitor", error=type(exc).__name__)
            outcome = "retry"
        if outcome == "retry":
            later.append(ref)
    if later:
        now = datetime.now(UTC).isoformat()
        await _change_pending(db, add=[{"ref": r, "guest": guest_id, "name": name, "at": now}
                                       for r in later])
    return later


async def retry_purges(db) -> int:
    """Ask again for the visitors still queued (each reconcile round).
    Returns how many are still waiting."""
    items = _pending_list(await db.get_system_setting(PURGE_PENDING_KEY))
    if not items:
        return 0
    done: set = set()
    for item in items:
        try:
            outcome = await _purge_on(db, item["ref"], item["guest"], str(item.get("name") or ""))
        except Exception as exc:  # noqa: BLE001
            log.warning("Couldn't ask an agent to remove a visitor", error=type(exc).__name__)
            continue
        if outcome != "retry":
            done.add((item["ref"], item["guest"]))
    await _change_pending(db, done=done)
    return len(_pending_list(await db.get_system_setting(PURGE_PENDING_KEY)))


def json_dumps(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
