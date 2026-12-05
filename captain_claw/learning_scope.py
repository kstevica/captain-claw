"""Whose learning is it — the agent's owner's, or one shared-agent member's.

What the agent learns from a member's chats (insights, playbooks, topics) is
that member's: it reaches only their own turns, and the owner (labelled as a
member's). What it learns from the owner's own use (owner chats, cron,
channels) every member reads — and never changes. Each learning carries a
CREATOR stamp:

* :data:`OWNER` (``""``) — the owner's own;
* a member's ``speaker_id`` — that member's;
* :data:`UNATTRIBUTED` (``"?"``) — a legacy item that can't be tied to the
  owner or to exactly one member (``NULL`` = not yet looked at): hidden from
  members, the owner still sees it.

A read names a SCOPE (who is reading):

* ``None`` (:data:`ALL`) — everything (the owner's panels, the owner asking
  for members' items too);
* :data:`OWNER` — the owner's automatic view: everything except members' items;
* :data:`OWNER_ONLY` — only the owner's own (what an unverified member sees);
* a member's ``speaker_id`` — the owner's items and their own.

Another member's items read as absent, never as "not yours".
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from captain_claw.logging import get_logger

log = get_logger(__name__)

OWNER = ""
UNATTRIBUTED = "?"
ALL = None
# A scope only: the owner's own items, nothing else (no legacy, no member's).
OWNER_ONLY = "\x00owner-only"

# The column name every store uses for the stamp.
COLUMN = "creator"

# Legacy imports carry a source session like "imported:<label>:<session>".
_IMPORTED_PREFIX = "imported:"


# ── Who is acting / reading ─────────────────────────────────────────


def _session_member(session: Any) -> str | None:
    """The member id a session is tagged with, else None."""
    meta = getattr(session, "metadata", None)
    if isinstance(meta, dict):
        sid = meta.get("speaker_id")
        if isinstance(sid, str) and sid.strip():
            return sid
    return None


def is_member_creator(creator: Any) -> bool:
    """A stamp naming a member (not the owner, not unattributed or unknown)."""
    return isinstance(creator, str) and creator not in (OWNER, UNATTRIBUTED) and not creator.startswith("\x00")


def creator_for(agent: Any = None) -> str | None:
    """Who a learning made now belongs to: :data:`OWNER`, a member's id, or
    None when that can't be told (an unverified member, a lost speaker
    context) — the learning is then not stored."""
    from captain_claw import speaker

    session = getattr(agent, "session", None) if agent is not None else None
    member = _session_member(session)
    p = speaker.principal_for(agent)
    if p is not None:
        sid = str(p.speaker_id or "")
        if not sid or sid == UNATTRIBUTED or sid.startswith("\x00"):
            return None
        if member is not None and member != sid:
            return None                    # a member's instance on someone else's session
        return sid
    if member is not None:
        return member
    if speaker.is_speaker_agent(agent) or speaker.identity_lost():
        return None                        # a member's instance that lost its principal
    return OWNER


def scope_for(agent: Any = None) -> str:
    """Who is reading now: :data:`OWNER` for the owner, a member's id, or
    :data:`OWNER_ONLY` for a member who can't be told apart (fail closed)."""
    from captain_claw import speaker

    session = getattr(agent, "session", None) if agent is not None else None
    member = _session_member(session)
    p = speaker.principal_for(agent)
    if p is not None:
        sid = str(p.speaker_id or "")
        if not sid or sid == UNATTRIBUTED or sid.startswith("\x00"):
            return OWNER_ONLY
        if member is not None and member != sid:
            return OWNER_ONLY
        return sid
    if member is not None:
        return member
    if speaker.is_speaker_agent(agent) or speaker.identity_lost():
        return OWNER_ONLY
    return OWNER


def is_member_scope(scope: Any) -> bool:
    """A scope that reads as a member (their id or :data:`OWNER_ONLY`)."""
    return scope is not None and scope != OWNER


def visible(creator: Any, scope: Any) -> bool:
    """Whether an item stamped *creator* is shown to *scope*."""
    if scope is None:
        return True
    if scope == OWNER:
        return not is_member_creator(creator)
    if creator == OWNER:
        return True
    return scope != OWNER_ONLY and creator == scope and is_member_creator(creator)


def sql(scope: Any, col: str = COLUMN) -> tuple[str, list[Any]]:
    """A WHERE condition (no leading AND) and its params for *scope*;
    ``("", [])`` for everything."""
    if scope is None:
        return "", []
    if scope == OWNER:
        return f"({col} IS NULL OR {col} IN ('', '?'))", []
    if scope == OWNER_ONLY:
        return f"{col} = ''", []
    return f"{col} IN ('', ?)", [str(scope)]


def own_sql(creator: str, col: str = COLUMN) -> tuple[str, list[Any]]:
    """The items *creator* may replace or merge into (dedup/supersede): the
    owner's (with legacy ones) for the owner, a member's own for a member."""
    if creator == OWNER:
        return f"({col} IS NULL OR {col} IN ('', '?'))", []
    return f"{col} = ?", [str(creator)]


def truthy(value: Any) -> bool:
    """A tool flag as a model sends it (true, "true", 1, "yes")."""
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


# ── Member sessions (for legacy items and the owner's indexes) ──────


def _speaker_from_meta(raw: Any) -> str:
    try:
        data = json.loads(raw or "{}") if not isinstance(raw, dict) else raw
    except (TypeError, ValueError):
        return ""
    sid = data.get("speaker_id") if isinstance(data, dict) else None
    return sid if isinstance(sid, str) and sid.strip() else ""


def _state_sessions(rows: list[tuple[Any, Any]]) -> dict[str, str]:
    """session id -> member id from the web server's per-member app_state
    keys (``speaker_sessions:<id>`` = JSON list of their sessions,
    ``speaker_session:<id>|<lane>`` = their current one) — kept after a
    session is deleted."""
    out: dict[str, str] = {}
    for key, value in rows:
        key = str(key or "")
        if key.startswith("speaker_sessions:"):
            uid = key[len("speaker_sessions:"):]
            try:
                ids = json.loads(value or "[]")
            except (TypeError, ValueError):
                ids = []
            for sid in ids if isinstance(ids, list) else []:
                if isinstance(sid, str) and sid and uid:
                    out.setdefault(sid, uid)
        elif key.startswith("speaker_session:"):
            uid = key[len("speaker_session:"):].split("|", 1)[0]
            if uid and isinstance(value, str) and value:
                out.setdefault(value, uid)
    return out


def _slug(session_id: str) -> str:
    from captain_claw.tools.write import WriteTool

    return WriteTool._normalize_session_id(session_id)


def _attribution_slugs(session_db_path: Any = None) -> dict[str, str]:
    """saved/ attribution's member sessions: slug -> member id. Its DB lives
    next to the session DB: for a session DB elsewhere there is none."""
    try:
        from captain_claw import saved_attribution

        if session_db_path is not None and (
                saved_attribution.db_path().parent.resolve()
                != Path(str(session_db_path)).expanduser().parent.resolve()):
            return {}
        return saved_attribution.member_session_slugs()
    except Exception:
        return {}


def member_session_map(session_db_path: Any) -> tuple[dict[str, str], dict[str, str], bool]:
    """``(by id, by slug, had_members)`` read synchronously from the session
    DB at *session_db_path* and saved/ attribution: every session known to be
    a member's (tagged sessions, the members' session lists — deleted
    sessions included — and attribution's slugs), and whether the agent ever
    had a member."""
    by_id: dict[str, str] = {}
    had = False
    path = Path(str(session_db_path)).expanduser()
    if path.is_file():
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                for sid, meta in conn.execute(
                        "SELECT id, metadata FROM sessions WHERE metadata LIKE '%speaker_id%'"):
                    spk = _speaker_from_meta(meta)
                    if spk:
                        by_id[str(sid)] = spk
                try:
                    rows = conn.execute(
                        "SELECT key, value FROM app_state WHERE key LIKE 'speaker_session%'").fetchall()
                except sqlite3.Error:
                    rows = []
                had = bool(rows)
                for sid, spk in _state_sessions(rows).items():
                    by_id.setdefault(sid, spk)
            finally:
                conn.close()
        except sqlite3.Error as exc:
            log.debug("Member sessions unreadable", error=str(exc))
    by_slug = _attribution_slugs(path)
    return by_id, by_slug, bool(had or by_id or by_slug)


_MAP_CACHE: dict[str, tuple[float, tuple[dict[str, str], dict[str, str], bool]]] = {}
_MAP_LOCK = threading.Lock()
_MAP_TTL_S = 30.0


def cached_member_session_map(session_db_path: Any) -> tuple[dict[str, str], dict[str, str], bool]:
    """:func:`member_session_map`, cached for a few seconds per DB."""
    key = str(session_db_path)
    now = time.monotonic()
    with _MAP_LOCK:
        hit = _MAP_CACHE.get(key)
        if hit is not None and now - hit[0] < _MAP_TTL_S:
            return hit[1]
    value = member_session_map(session_db_path)
    with _MAP_LOCK:
        _MAP_CACHE[key] = (now, value)
    return value


def clear_cache() -> None:
    with _MAP_LOCK:
        _MAP_CACHE.clear()


def session_db_path() -> Path | None:
    """The agent's session DB path (None when it can't be told)."""
    try:
        from captain_claw.session import get_session_manager

        return Path(get_session_manager().db_path)
    except Exception:
        return None


async def had_members() -> bool:
    """Whether this agent ever had a shared-agent member (fails closed:
    True when it can't be told)."""
    path = session_db_path()
    if path is None:
        return True
    try:
        return bool(cached_member_session_map(path)[2])
    except Exception:
        return True


def session_creator(session_id: Any, maps: tuple[dict[str, str], dict[str, str], bool]) -> str:
    """The member a session belongs to, else :data:`OWNER` (sync, for the
    owner's indexes: only KNOWN members' sessions are kept out)."""
    sid = str(session_id or "").strip()
    if not sid:
        return OWNER
    by_id, by_slug, _had = maps
    return by_id.get(sid) or by_slug.get(_slug(sid)) or OWNER


async def attribute_sessions(session_ids: Any, *, db: Any = None,
                             session_db_path: Any = None) -> dict[str, str]:
    """Creator stamps for legacy items by the session they came from
    (source session id -> :data:`OWNER` / member id / :data:`UNATTRIBUTED`).

    A session a member is known to have had (tagged, in their session list —
    deleted ones too — or in saved/ attribution) is that member's; one that
    still exists untagged is the owner's; anything else is unattributed —
    except that an agent that never had a member has only the owner's.
    Empty ids are the owner's (every member write records its session);
    imported ones are unattributed. *db*: an open aiosqlite connection to
    the session DB (default: the session manager's), at *session_db_path*."""
    ids = sorted({str(s) for s in (session_ids or []) if s is not None})
    if db is None:
        from captain_claw.session import get_session_manager

        sm = get_session_manager()
        await sm._ensure_db()
        db = sm._db
        session_db_path = sm.db_path
    members: dict[str, str] = {}
    existing: set[str] = set()
    async with db.execute(
            "SELECT id, metadata FROM sessions WHERE metadata LIKE '%speaker_id%'") as cur:
        for sid, meta in await cur.fetchall():
            spk = _speaker_from_meta(meta)
            if spk:
                members[str(sid)] = spk
    try:
        async with db.execute(
                "SELECT key, value FROM app_state WHERE key LIKE 'speaker_session%'") as cur:
            state_rows = list(await cur.fetchall())
    except Exception:
        state_rows = []
    for sid, spk in _state_sessions(state_rows).items():
        members.setdefault(sid, spk)
    by_slug = _attribution_slugs(session_db_path)
    had_members = bool(members or by_slug or state_rows)
    plain = [s for s in ids if s and not s.startswith(_IMPORTED_PREFIX)]
    for start in range(0, len(plain), 500):
        chunk = plain[start:start + 500]
        async with db.execute(
                f"SELECT id FROM sessions WHERE id IN ({','.join('?' * len(chunk))})", chunk) as cur:
            existing.update(str(r[0]) for r in await cur.fetchall())
    out: dict[str, str] = {}
    for sid in ids:
        if not sid:
            out[sid] = OWNER
        elif sid.startswith(_IMPORTED_PREFIX):
            out[sid] = UNATTRIBUTED
        elif sid in members:
            out[sid] = members[sid]
        elif by_slug.get(_slug(sid)):
            out[sid] = by_slug[_slug(sid)]
        elif sid in existing or not had_members:
            out[sid] = OWNER
        else:
            out[sid] = UNATTRIBUTED
    return out


# ── Labels ───────────────────────────────────────────────────────────


def member_names(ids: Any) -> dict[str, str]:
    """member id -> display name (from saved/ attribution's member sessions)."""
    try:
        from captain_claw import saved_attribution

        return saved_attribution.member_names(ids)
    except Exception:
        return {}


def label(creator: Any, names: dict[str, str] | None = None) -> str:
    """" [member: Ana]" / " [unattributed]" for the owner's listings; "" for
    the owner's own."""
    if is_member_creator(creator):
        name = (names or {}).get(str(creator)) or "a member"
        return f" [member: {name}]"
    if creator == UNATTRIBUTED or creator is None:
        return " [unattributed]"
    return ""
