"""Knowledge bases: documents read once, kept in one place, searched by many
agents.

A knowledge base holds what is true: its documents (whole, in parts, with
section maps — the layout ``agent_preset.write_knowledge`` gives an agent's
knowledge), the facts and terms a read found in them, and its spreadsheets as
tables. How to work stays with each agent: the rules, when-to-ask, templates
and skills a read finds in a knowledge base's documents are kept as
suggestions, for whoever attaches it to an agent to take or leave.

On disk, under ``<deck data>/knowledge-bases/``:

- ``kb.db``: ``knowledge_bases`` (owner, name, version, size: one row each)
  and ``kb_attachments`` (which agents use which);
- ``<id>/knowledge/``: the documents, ``INDEX.md``, ``glossary.md`` and
  ``facts.md``;
- ``<id>/tables.db``: the spreadsheets' tables, in the datastore's format;
- ``<id>/index/``: its search index — one, however many agents search it;
- ``<id>/kb.json``: what it holds — documents with how much of each was
  read, facts, glossary, suggestions, tables — and its version.

Reading into one is the agent setup's read (``POST /fd/agent-preset/prepare``
with ``kb``), reviewed in the same dialog, and written here by ``apply``
(``seed``). The deck searches it (``_Indexes``): at most ``_OPEN`` indexes
loaded at once, each let go after ``_IDLE_S`` unused.

Routes (``/fd/kb``), the owner's alone (or an admin's acting for them): the
list, a new one, one, rename, delete; ``stage`` (read more of documents it
keeps), ``apply`` (write a reviewed read into it) and ``search``; attaching
it to their agents and detaching it (``…/agents``), and an agent's own
(``/for/{agent}``).

And for the agents themselves (``/fd/kb/agent/…``, by the agent's identity):
the knowledge bases attached to it, a search across them, and a list,
outline or section — what their knowledge tool shows next to their own.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_preset_docs as pdocs
from captain_claw.flight_deck import agent_preset_select as psel
from captain_claw.flight_deck import agent_preset_tables as ptables
from captain_claw.flight_deck import kb_from_room as kbr
from captain_claw.flight_deck import kb_tables as kbt
from captain_claw.flight_deck.auth import get_managed_user
from captain_claw.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/fd/kb", tags=["knowledge-bases"])

MAX_DOCS = 5000                      # documents one knowledge base keeps
STUDIO_MAX_DOCS = 500                # … a creator's, in Studio
_NAME_MAX = 120
_OPEN = 12                           # search indexes loaded at once: as many as one agent searches
_IDLE_S = 1800.0                     # an index unused this long is let go
# What loaded indexes may hold together: this share of the machine's memory
# (its container's, when it has a limit). An index holds its vector matrix —
# a base of 400 documents (~49k passages) about 55 MB — so a 2 GB deck keeps
# about five such loaded and a 16 GB one twelve; small bases fit by the dozen.
_RAM_SHARE = 0.15
_RAM_FLOOR = 200_000_000
_KNOWLEDGE_FILES = 1_000_000         # the index takes every file (a long document is many parts)
_ROW_BATCH = 2000
_RECORD = "kb.json"
FACTS_FILE = "facts.md"
SUGGESTED = ("rules", "escalation", "templates", "intents")   # how to work: offered to agents, never forced
_ID = re.compile(r"[0-9a-f]{24}")


class TooManyError(ValueError):
    """More documents than a knowledge base keeps."""


# ── Store ─────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, created REAL NOT NULL,
    updated REAL NOT NULL, version INTEGER NOT NULL DEFAULT 0, docs INTEGER NOT NULL DEFAULT 0,
    facts INTEGER NOT NULL DEFAULT 0, bytes INTEGER NOT NULL DEFAULT 0, source TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS kb_owner ON knowledge_bases (owner);
CREATE TABLE IF NOT EXISTS kb_attachments (
    agent TEXT NOT NULL, kb TEXT NOT NULL, owner TEXT NOT NULL, attached_by TEXT NOT NULL DEFAULT '',
    attached_at REAL NOT NULL, PRIMARY KEY (agent, kb));
CREATE INDEX IF NOT EXISTS kb_attached ON kb_attachments (kb);
CREATE TABLE IF NOT EXISTS kb_groups (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS kb_groups_owner ON kb_groups (owner);
CREATE TABLE IF NOT EXISTS kb_group_bases (
    grp TEXT NOT NULL, kb TEXT NOT NULL, added_by TEXT NOT NULL DEFAULT '', added_at REAL NOT NULL,
    PRIMARY KEY (grp, kb));
CREATE INDEX IF NOT EXISTS kb_group_bases_kb ON kb_group_bases (kb);
CREATE TABLE IF NOT EXISTS kb_group_attachments (
    agent TEXT NOT NULL, grp TEXT NOT NULL, owner TEXT NOT NULL, attached_by TEXT NOT NULL DEFAULT '',
    attached_at REAL NOT NULL, PRIMARY KEY (agent, grp));
CREATE INDEX IF NOT EXISTS kb_group_attached ON kb_group_attachments (grp);
"""
# ``source``: what it was made from, when not read into by hand — a data room's (kb_from_room).
_FIELDS = ("id", "owner", "name", "created", "updated", "version", "docs", "facts", "bytes", "source")


class Store:
    """``kb.db``: the knowledge bases, the agents they are attached to, and
    people's groups of them (kb_groups.py) with the agents those are attached to."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        held = {r[1] for r in self._conn.execute("PRAGMA table_info(knowledge_bases)")}
        if "source" not in held:                    # a kb.db from before data rooms
            self._conn.execute("ALTER TABLE knowledge_bases ADD COLUMN source TEXT NOT NULL DEFAULT ''")
        self._conn.commit()

    def get(self, kb_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
        return dict(row) if row else None

    def owned(self, owner: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM knowledge_bases WHERE owner = ? ORDER BY name COLLATE NOCASE",
                                      (owner,)).fetchall()
        return [dict(r) for r in rows]

    def named(self, owner: str, name: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM knowledge_bases WHERE owner = ? AND name = ? COLLATE NOCASE",
                                     (owner, name)).fetchone()
        return dict(row) if row else None

    def create(self, owner: str, name: str, source: str = "") -> dict:
        now = time.time()
        row = {"id": secrets.token_hex(12), "owner": owner, "name": name, "created": now, "updated": now,
               "version": 0, "docs": 0, "facts": 0, "bytes": 0, "source": source}
        with self._lock:
            self._conn.execute(f"INSERT INTO knowledge_bases ({', '.join(_FIELDS)}) VALUES "
                               f"({', '.join('?' for _ in _FIELDS)})", tuple(row[f] for f in _FIELDS))
            self._conn.commit()
        return row

    def update(self, kb_id: str, **fields: Any) -> None:
        fields = {k: v for k, v in fields.items() if k in _FIELDS and k not in ("id", "owner")}
        if not fields:
            return
        with self._lock:
            self._conn.execute(f"UPDATE knowledge_bases SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
                               (*fields.values(), kb_id))
            self._conn.commit()

    def delete(self, kb_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM kb_attachments WHERE kb = ?", (kb_id,))
            self._conn.execute("DELETE FROM kb_group_bases WHERE kb = ?", (kb_id,))
            self._conn.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))
            self._conn.commit()

    def users(self, kb_id: str) -> int:
        """How many agents search it: attached to it, or to a group holding it."""
        return len({r["agent"] for r in self.reach(kb_id)})

    def reach(self, kb_id: str) -> list[dict]:
        """Every agent that searches it (``agent``, ``owner``, ``at``): attached
        to it (``grp`` empty) or to a group holding it (``grp``, ``grp_name``)
        — its owner's agents, and, through a group shared with them, other
        people's when the group passes it on (it is the group owner's, P9) or
        it is theirs."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT agent, owner, attached_at AS at, '' AS grp, '' AS grp_name FROM kb_attachments WHERE kb = ? "
                "UNION ALL SELECT ga.agent, ga.owner, ga.attached_at, g.id, g.name FROM kb_group_bases gb "
                "JOIN kb_groups g ON g.id = gb.grp JOIN kb_group_attachments ga ON ga.grp = g.id "
                "JOIN knowledge_bases kb ON kb.id = gb.kb "
                "WHERE gb.kb = ? AND (ga.owner = g.owner OR kb.owner = g.owner OR kb.owner = ga.owner) ORDER BY at",
                (kb_id, kb_id)).fetchall()
        return [dict(r) for r in rows]

    # Attachments: an agent (by slug) searches a knowledge base. *owner* is the
    # owner key of the person who attached it — the agent's owner.

    def attach(self, agent: str, kb_id: str, owner: str, by: str = "") -> bool:
        """Attach; False when it already was."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO kb_attachments (agent, kb, owner, attached_by, attached_at) "
                "VALUES (?, ?, ?, ?, ?)", (agent, kb_id, owner, by, time.time()))
            self._conn.commit()
            return cur.rowcount > 0

    def detach(self, agent: str, kb_id: str, owner: str | None = None) -> bool:
        """Detach (given *owner*, only their attachment); False when it wasn't attached."""
        mine = " AND owner = ?" if owner is not None else ""
        with self._lock:
            cur = self._conn.execute(f"DELETE FROM kb_attachments WHERE agent = ? AND kb = ?{mine}",
                                     (agent, kb_id, *(() if owner is None else (owner,))))
            self._conn.commit()
            return cur.rowcount > 0

    def agents(self, kb_id: str) -> list[dict]:
        """The agents it is attached to, first attached first."""
        with self._lock:
            rows = self._conn.execute("SELECT agent, owner, attached_by, attached_at FROM kb_attachments "
                                      "WHERE kb = ? ORDER BY attached_at", (kb_id,)).fetchall()
        return [dict(r) for r in rows]

    def attached(self, agent: str, owner: str, shared: Any = ()) -> list[dict]:
        """The knowledge bases *agent* searches: attached by its owner, and
        theirs — or among *shared*, the ones shared with them (their ids)."""
        shared = sorted({str(i) for i in shared})
        held = f" OR kb.id IN ({', '.join('?' for _ in shared)})" if shared else ""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kb.*, a.attached_at FROM kb_attachments a JOIN knowledge_bases kb ON kb.id = a.kb "
                f"WHERE a.agent = ? AND a.owner = ? AND (kb.owner = ?{held}) ORDER BY a.attached_at",
                (agent, owner, owner, *shared)).fetchall()
        return [dict(r) for r in rows]

    def detach_owner(self, kb_id: str, owner: str) -> int:
        """Detach one person's agents (a share with them ended); how many."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM kb_attachments WHERE kb = ? AND owner = ?", (kb_id, owner))
            self._conn.commit()
            return cur.rowcount

    def forget_agent(self, agent: str) -> int:
        """An agent removed: its attachments go (to bases and groups), so a
        later agent with its slug starts without them."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM kb_attachments WHERE agent = ?", (agent,))
            more = self._conn.execute("DELETE FROM kb_group_attachments WHERE agent = ?", (agent,))
            self._conn.commit()
            return cur.rowcount + more.rowcount

    # Groups: a person's named sets of knowledge bases (kb_groups.py). An agent
    # a group is attached to searches every base in it, as it is at the time.

    def group(self, grp: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM kb_groups WHERE id = ?", (grp,)).fetchone()
        return dict(row) if row else None

    def groups(self, owner: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM kb_groups WHERE owner = ? ORDER BY name COLLATE NOCASE",
                                      (owner,)).fetchall()
        return [dict(r) for r in rows]

    def group_named(self, owner: str, name: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM kb_groups WHERE owner = ? AND name = ? COLLATE NOCASE",
                                     (owner, name)).fetchone()
        return dict(row) if row else None

    def group_create(self, owner: str, name: str) -> dict:
        now = time.time()
        row = {"id": secrets.token_hex(12), "owner": owner, "name": name, "created": now, "updated": now}
        with self._lock:
            self._conn.execute("INSERT INTO kb_groups (id, owner, name, created, updated) VALUES (?, ?, ?, ?, ?)",
                               tuple(row.values()))
            self._conn.commit()
        return row

    def group_rename(self, grp: str, name: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE kb_groups SET name = ?, updated = ? WHERE id = ?", (name, time.time(), grp))
            self._conn.commit()

    def group_delete(self, grp: str) -> None:
        """The group goes, with its agents' attachments to it; its bases stay."""
        with self._lock:
            self._conn.execute("DELETE FROM kb_group_attachments WHERE grp = ?", (grp,))
            self._conn.execute("DELETE FROM kb_group_bases WHERE grp = ?", (grp,))
            self._conn.execute("DELETE FROM kb_groups WHERE id = ?", (grp,))
            self._conn.commit()

    def group_bases(self, grp: str) -> list[dict]:
        """The knowledge bases in a group, by name."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kb.*, gb.added_at FROM kb_group_bases gb JOIN knowledge_bases kb ON kb.id = gb.kb "
                "WHERE gb.grp = ? ORDER BY kb.name COLLATE NOCASE", (grp,)).fetchall()
        return [dict(r) for r in rows]

    def group_add(self, grp: str, kb_id: str, by: str = "") -> bool:
        with self._lock:
            cur = self._conn.execute("INSERT OR IGNORE INTO kb_group_bases (grp, kb, added_by, added_at) "
                                     "VALUES (?, ?, ?, ?)", (grp, kb_id, by, time.time()))
            if cur.rowcount:
                self._conn.execute("UPDATE kb_groups SET updated = ? WHERE id = ?", (time.time(), grp))
            self._conn.commit()
            return cur.rowcount > 0

    def group_remove(self, grp: str, kb_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM kb_group_bases WHERE grp = ? AND kb = ?", (grp, kb_id))
            if cur.rowcount:
                self._conn.execute("UPDATE kb_groups SET updated = ? WHERE id = ?", (time.time(), grp))
            self._conn.commit()
            return cur.rowcount > 0

    def groups_with(self, kb_id: str, owner: str) -> list[dict]:
        """*owner*'s groups holding a knowledge base, by name."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT g.* FROM kb_group_bases gb JOIN kb_groups g ON g.id = gb.grp "
                "WHERE gb.kb = ? AND g.owner = ? ORDER BY g.name COLLATE NOCASE", (kb_id, owner)).fetchall()
        return [dict(r) for r in rows]

    def ungroup_owner(self, kb_id: str, owner: str) -> int:
        """Take a knowledge base out of *owner*'s groups (a share with them ended); how many."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM kb_group_bases WHERE kb = ? AND grp IN "
                                     "(SELECT id FROM kb_groups WHERE owner = ?)", (kb_id, owner))
            self._conn.commit()
            return cur.rowcount

    def group_attach(self, agent: str, grp: str, owner: str, by: str = "") -> bool:
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO kb_group_attachments (agent, grp, owner, attached_by, attached_at) "
                "VALUES (?, ?, ?, ?, ?)", (agent, grp, owner, by, time.time()))
            self._conn.commit()
            return cur.rowcount > 0

    def group_detach(self, agent: str, grp: str, owner: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM kb_group_attachments WHERE agent = ? AND grp = ? AND owner = ?",
                                     (agent, grp, owner))
            self._conn.commit()
            return cur.rowcount > 0

    def group_agents(self, grp: str) -> list[dict]:
        """The agents a group is attached to, first attached first."""
        with self._lock:
            rows = self._conn.execute("SELECT agent, owner, attached_by, attached_at FROM kb_group_attachments "
                                      "WHERE grp = ? ORDER BY attached_at", (grp,)).fetchall()
        return [dict(r) for r in rows]

    def groups_attached(self, agent: str, owner: str) -> list[dict]:
        """The groups *owner* attached to *agent* — theirs, and shared with
        them (P9) — first attached first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT g.*, ga.attached_at FROM kb_group_attachments ga JOIN kb_groups g ON g.id = ga.grp "
                "WHERE ga.agent = ? AND ga.owner = ? ORDER BY ga.attached_at", (agent, owner)).fetchall()
        return [dict(r) for r in rows]

    def through_groups(self, agent: str, owner: str) -> list[dict]:
        """The knowledge bases *agent* reaches through the groups *owner*
        attached to it: each base once per group (``grp``, ``grp_name``,
        ``grp_owner``). Who reaches which is attached_to's to say."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kb.*, ga.attached_at, g.id AS grp, g.name AS grp_name, g.owner AS grp_owner "
                "FROM kb_group_attachments ga JOIN kb_groups g ON g.id = ga.grp JOIN kb_group_bases gb ON gb.grp = g.id "
                "JOIN knowledge_bases kb ON kb.id = gb.kb WHERE ga.agent = ? AND ga.owner = ? "
                "ORDER BY ga.attached_at, kb.name COLLATE NOCASE", (agent, owner)).fetchall()
        return [dict(r) for r in rows]

    def carried(self, groups: Any) -> list[dict]:
        """The knowledge bases groups shared with someone pass on to them: in
        each of *groups* (ids), those its owner owns (``id``, ``grp``,
        ``grp_name``, ``grp_owner``) — never one shared with its owner."""
        ids = sorted({str(g) for g in groups})
        if not ids:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT kb.id, g.id AS grp, g.name AS grp_name, g.owner AS grp_owner FROM kb_groups g "
                "JOIN kb_group_bases gb ON gb.grp = g.id JOIN knowledge_bases kb ON kb.id = gb.kb "
                f"WHERE g.id IN ({', '.join('?' for _ in ids)}) AND kb.owner = g.owner "
                "ORDER BY g.name COLLATE NOCASE, g.id", ids).fetchall()
        return [dict(r) for r in rows]

    def group_detach_owner(self, grp: str, owner: str) -> int:
        """Detach one person's agents from a group (a share of it with them ended); how many."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM kb_group_attachments WHERE grp = ? AND owner = ?", (grp, owner))
            self._conn.commit()
            return cur.rowcount


_STORES: dict[str, Store] = {}
_STORES_LOCK = threading.Lock()


def root() -> Path:
    return ap._data_dir() / "knowledge-bases"


def store() -> Store:
    path = root() / "kb.db"
    with _STORES_LOCK:
        got = _STORES.get(str(path))
        if got is None:
            got = _STORES[str(path)] = Store(path)
        return got


def folder_of(kb_id: str) -> Path:
    return root() / kb_id


def read_record(kb_dir: Path) -> dict:
    """What a knowledge base holds (``kb.json``) — {} for an empty one."""
    try:
        got = json.loads((kb_dir / _RECORD).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_record(kb_dir: Path, record: dict) -> None:
    kb_dir.mkdir(parents=True, exist_ok=True)
    tmp = kb_dir / f".{_RECORD}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    tmp.replace(kb_dir / _RECORD)


def clean_name(name: str) -> str:
    return " ".join(str(name or "").split())[:_NAME_MAX]


def mine(kb_id: str, user: dict) -> dict:
    """The caller's knowledge base (404 for anyone else's, or none)."""
    row = store().get(kb_id) if _ID.fullmatch(str(kb_id or "")) else None
    if row is None or row["owner"] != ap.owner_key(ap._owner(user)):
        raise HTTPException(404, "That knowledge base isn't here.")
    return row


# ── Shared with other people ──────────────────────────────────────────
#
# A person shares a knowledge base of theirs (share_routes, ``resource_shares``
# kind ``kb``): to view — search it, browse it, attach it to their own agents —
# or to edit, which also adds documents to it. Only its owner renames,
# replaces, shares or deletes it. An attachment a grant allowed is served only
# while the grant holds; when it ends their agents are detached besides.

KB_RESOURCE = "kb"
# A group of them (kb_groups), shared to view (P9): the colleague attaches it to
# their own agents, and it passes on its owner's own bases in it — never one
# shared with its owner — while they stay in it and the share holds.
KB_GROUP_RESOURCE = "kb_group"
ACCESS = ("view", "edit", "owner")


async def _shares(user_id: str, kind: str) -> list[dict]:
    """The grants of *kind* made to *user_id* — none on a deck without sign-in."""
    if not user_id or not ap._auth_enabled():
        return []
    from captain_claw.flight_deck.auth import get_db

    try:
        return list(await get_db().list_shares_for_grantee(user_id, kind))
    except Exception:  # noqa: BLE001 — no deck database: nothing is shared
        log.warning("knowledge base: grants unreadable", kind=kind, exc_info=True)
        return []


async def group_grants(user_id: str) -> dict[str, dict]:
    """The groups of knowledge bases shared with *user_id*: id → the grant."""
    return {str(r["resource_id"]): r for r in await _shares(user_id, KB_GROUP_RESOURCE)}


async def grants(user_id: str, groups: dict[str, dict] | None = None) -> dict[str, dict]:
    """The knowledge bases shared with *user_id*: id → the grant (``permission``,
    ``owner_id``, ``owner_name``). Their own shares, then those a group shared
    with them passes on (to view; ``via_group``, ``via_group_name``) — one
    shared with them on its own keeps that grant. *groups*: their group
    grants, if read."""
    held = {str(r["resource_id"]): r for r in await _shares(user_id, KB_RESOURCE)}
    groups = await group_grants(user_id) if groups is None else groups
    if groups:
        for r in await asyncio.to_thread(store().carried, list(groups)):
            g = groups[r["grp"]]
            if r["id"] in held or ap.owner_key(str(g.get("owner_id") or "")) != r["grp_owner"]:
                continue
            held[r["id"]] = {**g, "resource_type": KB_RESOURCE, "resource_id": r["id"], "permission": "view",
                             "via_group": r["grp"], "via_group_name": r["grp_name"]}
    return held


def _granted(row: dict, grant: dict | None) -> bool:
    """A grant on *row* made by its owner (never one left from someone else)."""
    return grant is not None and ap.owner_key(str(grant.get("owner_id") or "")) == row["owner"]


def carried_refusal(row: dict, grant: dict | None, what: str) -> None:
    """409 for a base that reaches the caller only through a group shared with
    them: it goes with the group (*what*: what they tried, "attached to an agent")."""
    if grant is not None and grant.get("via_group"):
        raise HTTPException(409, f"{row['name']} reaches you through the group “{grant.get('via_group_name') or ''}”, "
                                 f"shared with you: it isn't {what} on its own. Attach the group instead — or ask "
                                 f"{grant.get('owner_name') or grant.get('owner_email') or 'its owner'} to share it "
                                 "with you.")


async def shared_ids(user_id: str) -> set[str]:
    return set(await grants(user_id))


async def attached_to(agent: str, owner_id: str, held: dict[str, dict] | None = None) -> list[dict]:
    """The knowledge bases *agent* (of *owner_id*) searches: attached to it,
    and in the groups attached to it (its owner's, and shared with them) —
    each once, ``direct`` when attached itself, with the ``groups`` (names)
    it came through. Its owner's, and those shared with them while they are
    (*held*: their grants, if read — a shared group's own bases among them).
    Attached first, then by when their group was: at most ``MAX_AGENT_BASES``
    of them are searched (``searched``)."""
    held = await grants(owner_id) if held is None else held
    me = ap.owner_key(owner_id)
    direct = await asyncio.to_thread(store().attached, agent, me, set(held))
    grouped = await asyncio.to_thread(store().through_groups, agent, me)
    out: dict[str, dict] = {}
    for r in direct:
        out[r["id"]] = {**r, "direct": True, "groups": []}
    for r in grouped:
        base = out.setdefault(r["id"], {**{k: v for k, v in r.items() if k not in ("grp", "grp_name", "grp_owner")},
                                        "direct": False, "groups": []})
        if r["grp_name"] not in base["groups"]:
            base["groups"].append(r["grp_name"])
    return [r for r in out.values() if r["owner"] == me or _granted(r, held.get(r["id"]))]


MAX_AGENT_BASES = 12     # knowledge bases one agent searches, attached and through groups together


def searched(bases: list[dict]) -> tuple[list[dict], list[dict]]:
    """The knowledge bases an agent searches of *bases* (attached_to's order),
    and those left out past ``MAX_AGENT_BASES`` — a group shared with its
    owner grew while they weren't asked (their own changes are refused
    past it, within_reach)."""
    return bases[:MAX_AGENT_BASES], bases[MAX_AGENT_BASES:]


async def within_reach(agent: str, owner_id: str, adding: set[str], name: str) -> None:
    """409 when *agent* would search more than ``MAX_AGENT_BASES`` with
    *adding*: each search goes through every one of them."""
    have = {b["id"] for b in await attached_to(agent, owner_id)}
    total = len(have | adding)
    if total > MAX_AGENT_BASES and not adding <= have:
        raise HTTPException(409, f"{name} would search {total} knowledge bases: an agent searches at most "
                                 f"{MAX_AGENT_BASES}, each search going through all of them. Detach some from it "
                                 "first, or keep the group smaller.")


def listed(row: dict, me: str, held: dict[str, dict], record: dict | None = None) -> dict:
    """*row* for the person whose owner key is *me*: theirs, or shared with them."""
    if row["owner"] == me:
        return view(row, record, me=me)
    grant = held.get(row["id"])
    perm = "edit" if grant and grant.get("permission") == "edit" else "view"
    return view(row, record, me=me, perm=perm, grant=grant)


async def page(row: dict, user: dict, perm: str = "owner", grant: dict | None = None,
               record: dict | None = None) -> dict:
    """A knowledge base's page for the caller: with its record (read unless given)."""
    if record is None:
        record = await asyncio.to_thread(read_record, folder_of(row["id"]))
    return view(row, record, me=ap.owner_key(ap._owner(user)), perm=perm, grant=grant)


async def access(kb_id: str, user: dict, need: str = "view") -> tuple[dict, str, dict | None]:
    """A knowledge base the caller reaches, how (``owner``, ``edit`` or
    ``view``) and, shared with them, the grant: 404 for one they don't, 403
    when they reach it but not for *need*."""
    row = store().get(kb_id) if _ID.fullmatch(str(kb_id or "")) else None
    if row is None:
        raise HTTPException(404, "That knowledge base isn't here.")
    me = ap._owner(user)
    if row["owner"] == ap.owner_key(me):
        return row, "owner", None
    grant = (await grants(me)).get(kb_id)
    if not _granted(row, grant):
        raise HTTPException(404, "That knowledge base isn't here.")
    perm = "edit" if grant["permission"] == "edit" else "view"
    whose = str(grant.get("owner_name") or grant.get("owner_email") or "its owner")
    if need == "owner":
        raise HTTPException(403, f"{row['name']} is {whose}'s, shared with you: only they can do that.")
    if need == "edit" and perm != "edit":
        raise HTTPException(403, f"{row['name']} is shared with you to view: you can search it and attach it "
                                 "to your agents, not add to it.")
    return row, perm, grant


async def unshare(kb_id: str, owner_id: str, grantee_id: str) -> int:
    """A share of *kb_id* with *grantee_id* ended (stopped or left): their
    agents stop searching it. How many were detached."""
    row = store().get(kb_id) if _ID.fullmatch(str(kb_id or "")) else None
    if row is None or row["owner"] != ap.owner_key(owner_id) or not grantee_id:
        return 0
    gone = await asyncio.to_thread(store().detach_owner, kb_id, ap.owner_key(grantee_id))
    out = await asyncio.to_thread(store().ungroup_owner, kb_id, ap.owner_key(grantee_id))
    if gone or out:
        log.info("knowledge base: share ended, agents detached", kb=kb_id, detached=gone, out_of_groups=out)
    return gone


async def unshare_all(kb_id: str, owner_id: str) -> None:
    """It was deleted: every grant on it goes too."""
    if not ap._auth_enabled():
        return
    from captain_claw.flight_deck.auth import get_db

    try:
        await get_db().delete_shares_for_resource(KB_RESOURCE, kb_id, owner_id)
    except Exception:  # noqa: BLE001 — the base is gone; a grant left matches nothing
        log.warning("knowledge base: grants not removed", kb=kb_id, exc_info=True)


async def max_docs(user: dict) -> int:
    """How many documents a knowledge base of *user*'s keeps: fewer in Studio."""
    from captain_claw.flight_deck import creators
    from captain_claw.flight_deck.auth import get_db

    try:
        studio = bool((await creators.studio_state(get_db(), user)).get("on"))
    except Exception:  # noqa: BLE001 — no deck database: no Studio either
        studio = False
    return STUDIO_MAX_DOCS if studio else MAX_DOCS


def forget_agent(slug: str) -> None:
    """An agent was removed (server._remove_process_agent): its attachments go. Never raises."""
    try:
        if store().forget_agent(slug):
            log.info("knowledge base: a removed agent's attachments went", agent=slug)
    except Exception:  # noqa: BLE001 — the agent is removed either way
        log.warning("knowledge base: a removed agent's attachments stayed", agent=slug, exc_info=True)


def _agent_names() -> dict[str, str]:
    from captain_claw.flight_deck import server as srv

    return {slug: str(e.get("name") or slug) for slug, e in srv._load_process_registry().items()}


def view(row: dict, record: dict | None = None, *, me: str | None = None, perm: str = "owner",
         grant: dict | None = None) -> dict:
    """A knowledge base for the person: what the list shows — and, given its
    *record*, its documents (with how much of each was read), facts, terms,
    suggestions, tables and the agents it is attached to. Given *me* (their
    owner key), only their own agents are named; the others are counted.
    Shared with them (*grant*): how (*perm*) and whose it is."""
    out = {k: row[k] for k in ("id", "name", "created", "updated", "version", "docs", "facts", "bytes")}
    out["users"] = store().users(row["id"])
    out["access"] = perm
    if grant is not None and grant.get("via_group"):          # reaches them through a group shared with them (P9)
        out["via_group"] = {"id": str(grant["via_group"]), "name": str(grant.get("via_group_name") or "")}
    src = kbr.source_of(row)
    if src is not None:
        out["room"] = {"codename": str(src.get("codename") or ""), "copied": float(src.get("copied") or 0),
                       "files": int(src.get("files") or 0), "held": [str(h) for h in src.get("held") or []][:50],
                       **({"id": src["room"]} if perm == "owner" else {})}
    if grant is not None:
        out["owner_id"] = str(grant.get("owner_id") or "")
        out["owner_name"] = str(grant.get("owner_name") or grant.get("owner_email") or "")
    if record is not None:
        names = _agent_names()
        reach = store().reach(row["id"])
        theirs = [a for a in reach if me is None or a["owner"] == me]
        out["others"] = len({a["agent"] for a in reach} - {a["agent"] for a in theirs})
        # Attached to it (detached here), then those that search it through a group (detached from the group).
        direct = {a["agent"] for a in theirs if not a["grp"]}
        out["agents"] = [{"slug": a["agent"], "name": names.get(a["agent"], a["agent"]),
                          "attached_at": a["at"]} for a in theirs if not a["grp"]]
        through: dict[str, dict] = {}
        for a in theirs:
            if a["grp"] and a["agent"] not in direct:
                got = through.setdefault(a["agent"], {"slug": a["agent"], "name": names.get(a["agent"], a["agent"]),
                                                      "groups": []})
                got["groups"].append({"id": a["grp"], "name": a["grp_name"]})
        out["through_groups"] = list(through.values())
        out["groups"] = [{"id": g["id"], "name": g["name"]}
                         for g in store().groups_with(row["id"], me if me is not None else row["owner"])]
        out["documents"] = [{"doc": e.get("doc"), "title": e.get("title"), "summary": e.get("summary") or "",
                             "use": e.get("use") or "", "parts": int(e.get("parts") or 1),
                             "sections": int(e.get("sections") or 0), "read": ap._read_state(e.get("read"))}
                            for e in record.get("knowledge") or [] if isinstance(e, dict)]
        out["glossary"] = len(record.get("glossary") or [])
        out["suggestions"] = {g: len((record.get("suggestions") or {}).get(g) or []) for g in SUGGESTED}
        out["tables"] = [t for t in record.get("tables") or [] if isinstance(t, dict)]
        out["model"] = str(record.get("model") or "")
    return out


# ── Writing a read into a knowledge base ──────────────────────────────


def _write_facts(folder: Path, facts: list[dict]) -> None:
    ap._write_or_drop(folder / FACTS_FILE, facts and "\n".join([
        "# Facts", "", "What the documents in this knowledge base state.", "",
        *[f"- {f['content']}{ap._from(f.get('source') or {})}" for f in facts], ""]))


def _retitle_index(folder: Path, name: str) -> None:
    """INDEX.md as this knowledge base's, not one agent's."""
    index = folder / "INDEX.md"
    if not index.is_file():
        return
    text = index.read_text(encoding="utf-8")
    text = text.replace("# Knowledge\n\nDocuments your owner gave you.",
                        f"# Knowledge base: {name}\n\nThe documents in this knowledge base.", 1)
    index.write_text(text, encoding="utf-8")


def _table_room() -> int:
    try:
        from captain_claw.config import get_config

        return int(get_config().datastore.max_tables)
    except Exception:
        return ptables.MAX_TABLES


def _new_tables(preset: dict, docs: list[dict], kept: list[dict]) -> tuple[list[dict], list[str]]:
    """The tables the kept spreadsheets give, one per sheet, each named so it
    takes no name a table that stays has — within the room ``tables.db``
    has; and what was left out, said for the person."""
    doc_of = {d["name"]: d for d in docs}
    sources = [(k["doc"], doc_of[k["doc"]]["source"]) for k in preset["knowledge"]
               if k["doc"] in doc_of and doc_of[k["doc"]].get("source")]
    taken = {t["name"] for t in kept}
    most = _table_room()
    room = most - len(kept)
    out: list[dict] = []
    warnings: list[str] = []
    for doc, source in sources:
        got, notes = ptables.read_tables(Path(source))
        warnings += [f"{doc}: {n}." for n in notes]
        left_out = 0
        for t in got:
            if room <= 0:
                left_out += 1
                continue
            room -= 1
            name = ptables.unique(ptables.table_name(doc, t["sheet"] if len(got) > 1 else None), taken)
            if t["cut"]:
                where = f", sheet “{t['sheet']}”" if t["sheet"] and len(got) > 1 else ""
                warnings.append(f"{doc}{where}: only its first {ptables.MAX_ROWS:,} rows are in the table.")
            out.append({**t, "name": name, "doc": doc})
        if left_out:
            warnings.append(f"{doc}: {left_out} sheet{'s' if left_out != 1 else ''} didn't become "
                            f"table{'s' if left_out != 1 else ''} — a knowledge base holds at most {most}.")
    return out, warnings


def added(group: str, held: list[dict], found: list[dict]) -> list[dict]:
    """*held* in its order, then each of *found* it doesn't hold yet; one it
    holds in other words (``agent_preset._Alike``: a fact or rule reworded,
    a term, template or skill by its name) is kept once, in the more
    specific wording."""
    key = ap._ITEM_KEY[group]
    alike = ap._Alike(group)
    out: list[dict] = []
    for item in [*held, *found]:
        text = str(item.get(key) or "")
        hit = alike.find(text)
        if hit is None:
            alike.add(text)
            out.append(item)
        else:
            out[hit] = ap._richer(group, out[hit], item)
    return out


def seed(kb_dir: Path, owner_id: str, body: Any, mode: str = "add", name: str = "",
         most: int = MAX_DOCS, version: int = 0, model: str = "") -> dict:
    """Write a reviewed read into a knowledge base — added to what it holds
    (after it; a document given again replaces its earlier copy and its
    tables; one read again from this knowledge base — staged by ``stage`` —
    keeps its files, and what is read of it grows), or in its place
    (``mode="replace"``).
    Facts and terms are kept whole, repeats as one (``added``); the
    rules, when-to-ask, templates and skills found are kept as suggestions.
    Returns what was written (``knowledge``, ``counts``), what it now holds
    (``totals``, ``record``), the ``tables`` to make and those to ``drop``
    first, and ``warnings``. The read's documents are dropped afterwards.
    *model*: who read them, kept with what it holds.
    Raises ``TooManyError`` — before writing anything — past *most*
    documents."""
    data = body if isinstance(body, dict) else {}
    preset = ap.normalise(data, ap.CEILINGS)
    preset_id = str(data.get("id") or "")
    docs = ap.load_docs(owner_id, preset_id) if preset_id else []
    if preset["knowledge"] and not docs and preset_id:
        log.warning("knowledge base: the read's documents are gone (expired?)", preset=preset_id)
    folder = kb_dir / "knowledge"
    earlier = read_record(kb_dir)
    before = [e for e in earlier.get("knowledge") or [] if isinstance(e, dict) and e.get("file")]
    earlier_tables = [t for t in earlier.get("tables") or [] if isinstance(t, dict) and isinstance(t.get("name"), str)]

    # Read again from this knowledge base (not from an agent's knowledge, or another's: those are new to it).
    prior = {e.get("doc"): e for e in before}
    again = {d["name"]: d for d in docs if d.get("origin") == "knowledge" and d.get("agent") == f"kb:{kb_dir.name}"
             and d["name"] in prior}
    for doc_name, d in again.items():
        d["coverage"] = ap._more_read(prior[doc_name].get("read"), d.get("coverage"))
    given_again = set(again) if mode != "replace" else set()
    names = {d["name"] for d in docs}
    new_docs = [k for k in preset["knowledge"] if k["doc"] in names and k["doc"] not in given_again]
    given = {k["doc"] for k in new_docs}
    staying = [] if mode == "replace" else [e for e in before if e.get("doc") not in given]
    if len(staying) + len(new_docs) > most:
        raise TooManyError(f"A knowledge base keeps at most {most:,} documents: it has {len(staying):,}, "
                           f"and this would add {len(new_docs):,}.")

    if mode == "replace":
        for e in before:
            ap._unlink(folder, e.get("files") or [])
        ap._unlink(folder, ["INDEX.md", "glossary.md", FACTS_FILE, "owner-rules.md"])
    kept: list[dict] = []
    for e in before if mode != "replace" else []:
        if e.get("doc") in given:
            ap._unlink(folder, e.get("files") or [])
        elif (folder / e["file"]).is_file():
            if e.get("doc") in given_again:
                summary = next((k["summary"] for k in preset["knowledge"] if k["doc"] == e["doc"]), "")
                e = {**e, "read": again[e["doc"]]["coverage"], "summary": e.get("summary") or summary}
            kept.append(e)

    # A document given again takes its tables with it; replacing drops them all — but not one read again.
    gone = [t for t in earlier_tables if (mode == "replace" or t.get("doc") in given) and t.get("doc") not in again]
    drop = list(dict.fromkeys(t["name"] for t in gone))
    kept_tables = [t for t in earlier_tables if t["name"] not in drop]
    tables, warnings = _new_tables(preset, docs, kept_tables)
    all_tables = kept_tables + [ap._table_summary(t) for t in tables]

    # What it held, then what this read found that it didn't: facts and terms, and the suggestions.
    old = {} if mode == "replace" else earlier
    held = ap.normalise({"facts": old.get("facts") or [], "glossary": old.get("glossary") or [],
                         **{g: (old.get("suggestions") or {}).get(g) or [] for g in SUGGESTED}}, ap.CEILINGS)
    merged = {g: added(g, held[g], preset[g]) for g in ("facts", "glossary", *SUGGESTED)}

    written = ap.write_knowledge(folder, {**ap.normalise({}), "knowledge": [k for k in preset["knowledge"]
                                                                          if k["doc"] not in given_again],
                                          "glossary": merged["glossary"]}, docs, kept, all_tables)
    _write_facts(folder, merged["facts"])
    _retitle_index(folder, name or "this knowledge base")
    knowledge = kept + written
    record = {"updated": time.time(), "version": version or int(earlier.get("version") or 0) + 1,
              "knowledge": knowledge,
              "facts": merged["facts"], "glossary": merged["glossary"],
              "suggestions": {g: merged[g] for g in SUGGESTED}, "tables": all_tables,
              "model": model or str(earlier.get("model") or "")}
    _write_record(kb_dir, record)
    if preset_id:
        ap.discard(owner_id, preset_id)
        ap._JOBS.pop(preset_id, None)
    return {
        "record": record,
        "knowledge": written,
        "tables": tables,
        "drop": drop,
        "warnings": warnings,
        "counts": {"knowledge": len(written), "facts": len(preset["facts"]), "glossary": len(preset["glossary"]),
                   **{g: len(preset[g]) for g in SUGGESTED}, "tables": len(tables), "read_again": len(given_again)},
        "totals": {"knowledge": len(knowledge), "facts": len(merged["facts"]), "glossary": len(merged["glossary"]),
                   **{g: len(merged[g]) for g in SUGGESTED}, "tables": len(all_tables)},
    }


async def write_tables(kb_dir: Path, drop: list[str], tables: list[dict]) -> tuple[int, list[str]]:
    """The spreadsheets' tables into ``tables.db`` (the datastore's format,
    so an agent can query them as its own): *drop* first, then each of
    *tables* afresh. How many were made, and what went wrong, for the person."""
    from captain_claw.datastore import DatastoreManager

    if not drop and not tables:
        return 0, []
    tables_db = DatastoreManager(kb_dir / "tables.db")
    made = 0
    warnings: list[str] = []
    try:
        existing = {t.name for t in await tables_db.list_tables()}
        for name in [*drop, *(t["name"] for t in tables)]:
            if name in existing:
                await tables_db.drop_table(name)
                existing.discard(name)
        for t in tables:
            try:
                await tables_db.create_table(t["name"], t["columns"])
                cols = [c["name"] for c in t["columns"]]
                for i in range(0, len(t["rows"]), _ROW_BATCH):
                    await tables_db.insert_rows(t["name"], [dict(zip(cols, row)) for row in t["rows"][i:i + _ROW_BATCH]])
                made += 1
            except Exception as exc:
                log.warning("knowledge base: a table wasn't made", table=t["name"], error=str(exc))
                warnings.append(f"{t['doc']}: its table {t['name']} couldn't be made ({exc}).")
    finally:
        await tables_db.close()
    return made, warnings


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.glob("*.md") if p.is_file()) if folder.is_dir() else 0


# ── Search: one index per knowledge base, held by the deck ────────────


def _embeddings() -> Any:
    """The deck's embedding models, as its agents' memory has them."""
    from captain_claw.config import get_config
    from captain_claw.semantic_memory import _build_embedding_chain

    return _build_embedding_chain(get_config().memory)


def _make_index(kb_dir: Path) -> Any:
    """A knowledge base's search index: its documents alone, kept in
    ``index/``, with the deck's embedding models; it syncs as it opens."""
    from captain_claw.config import get_config
    from captain_claw.semantic_memory import SemanticMemoryIndex

    cfg = get_config().memory
    search = getattr(cfg, "search", None)
    index_dir = kb_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "sessions.db").touch()
    return SemanticMemoryIndex(
        db_path=index_dir / "memory.db", session_db_path=index_dir / "sessions.db", workspace_path=kb_dir,
        index_workspace=True, index_sessions=False, auto_sync_on_search=False,
        max_workspace_files=1, max_knowledge_files=_KNOWLEDGE_FILES,
        max_file_bytes=int(getattr(cfg, "max_file_bytes", 262_144)),
        max_knowledge_file_bytes=int(getattr(cfg, "max_knowledge_file_bytes", 10_000_000)),
        include_extensions=[".md"], exclude_dirs=["index", ".git"],
        chunk_chars=int(getattr(cfg, "chunk_chars", 1_400)),
        chunk_overlap_chars=int(getattr(cfg, "chunk_overlap_chars", 200)),
        candidate_limit=int(getattr(search, "candidate_limit", 80)) if search else 80,
        min_score=float(getattr(search, "min_score", 0.1)) if search else 0.1,
        vector_weight=float(getattr(search, "vector_weight", 0.65)) if search else 0.65,
        text_weight=float(getattr(search, "text_weight", 0.35)) if search else 0.35,
        temporal_decay_enabled=False, embedding_chain=_embeddings(), layered_summaries=False)


def _machine_ram() -> int:
    """The memory this deck runs in: the machine's, or its container's limit when lower (0: unknown)."""
    total = 0
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        pass
    for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(limit).read_text().strip()
        except OSError:
            continue
        if raw.isdigit() and 0 < int(raw) < (total or int(raw) + 1):
            total = int(raw)
    return total


def _ram_budget() -> int:
    ram = _machine_ram()
    return max(_RAM_FLOOR, int(ram * _RAM_SHARE)) if ram else 1 << 62


def _held(index: Any) -> int:
    """About what an open index holds: its vector matrix, as saved next to it (0 before it has one)."""
    try:
        return Path(index._vectors_path).stat().st_size
    except (AttributeError, OSError, TypeError):
        return 0


class _Indexes:
    """The knowledge bases' search indexes the deck has open: at most
    ``_OPEN``, and together no more than ``_RAM_SHARE`` of the machine's
    memory — the least used let go first — and any unused for ``_IDLE_S``
    (one still syncing is kept). Each comes with a knowledge tool reading
    through it, as an agent's does. Let go, an index is opened again on its
    next search (its matrix read back, ~0.1 s for 400 documents)."""

    def __init__(self) -> None:
        self._open: OrderedDict[str, list] = OrderedDict()   # folder → [index, tool, last used, bytes held]
        self._lock = threading.Lock()
        self.budget = _ram_budget()

    def get(self, kb_dir: Path) -> tuple[Any, Any]:
        from captain_claw.tools.knowledge import KnowledgeTool

        key = str(kb_dir)
        now = time.monotonic()
        closing: list[Any] = []
        with self._lock:
            got = self._open.pop(key, None)
            if got is None:
                index = _make_index(kb_dir)
                tool = KnowledgeTool()
                tool._agent = types.SimpleNamespace(memory=types.SimpleNamespace(semantic=index),
                                                    workspace_base_path=kb_dir)
                got = [index, tool, now, 0]
            got[2] = now
            got[3] = _held(got[0])
            self._open[key] = got
            for other, (index, _tool, used, _bytes) in list(self._open.items()):
                over = len(self._open) > _OPEN or sum(g[3] for g in self._open.values()) > self.budget
                if other != key and (over or now - used > _IDLE_S) and not getattr(index, "_sync_running", False):
                    closing.append(self._open.pop(other)[0])
        for index in closing:
            index.close()
        return got[0], got[1]

    def changed(self, kb_dir: Path) -> None:
        """Its documents changed: read them into the index again (unchanged ones are skipped)."""
        index, _tool = self.get(kb_dir)
        index.schedule_sync("kb-changed")

    def drop(self, kb_dir: Path) -> None:
        with self._lock:
            got = self._open.pop(str(kb_dir), None)
        if got is not None:
            got[0].close()

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._open)


INDEXES = _Indexes()


async def search(kb_dir: Path, query: str, doc: str = "", limit: int = 5) -> list[dict] | None:
    """The best passages for *query* in a knowledge base (one document's,
    given *doc*): each with its document, section path (``where``), file
    and lines — as the agent's knowledge tool finds them. None when *doc*
    names no document of it."""
    index, tool = await asyncio.to_thread(INDEXES.get, kb_dir)
    folder = kb_dir / "knowledge"
    if not folder.is_dir():
        return []
    docs = await asyncio.to_thread(tool.documents, folder)
    only = tool._find_doc(docs, doc, folder) if doc else None
    if doc and only is None:
        return None
    passages = await tool.find(folder, docs, query, only, limit)
    return [{k: p.get(k) for k in ("doc", "where", "section", "ref", "file", "first", "last", "text", "score")}
            for p in passages]


# ── For agents: the knowledge bases attached to them ──────────────────
#
# An agent's knowledge tool asks the deck (tools/knowledge.py): every call is
# authorised from the agent's identity (agent_identity.require_agent_caller)
# to its owner, and from there to its attachments — a knowledge base not
# attached to the calling agent is never served, and detaching holds from
# the next call. What it gets is text: no file on the deck is named.

_TITLES: dict[str, tuple[int, list[str]]] = {}     # knowledge base → (its version, its documents' titles)
_TITLES_SHOWN = 12
_TABLES_SHOWN = 40     # the tables' names an agent is told each turn, at most (it lists them all with the datastore tool)


def _titles(row: dict) -> list[str]:
    got = _TITLES.get(row["id"])
    if got is None or got[0] != int(row["version"]):
        record = read_record(folder_of(row["id"]))
        got = _TITLES[row["id"]] = (int(row["version"]), [str(e.get("title") or e.get("doc") or "")
                                                          for e in record.get("knowledge") or [] if isinstance(e, dict)])
    return got[1]


async def caller_bases(request: Any) -> tuple[Any, list[dict]]:
    """The calling agent, and the knowledge bases it may search: its owner's
    attached to it, and those shared with them."""
    caller, bases, _ = await caller_reach(request)
    return caller, bases


async def caller_reach(request: Any) -> tuple[Any, list[dict], list[dict]]:
    """caller_bases, and the bases it reaches but doesn't search (past ``MAX_AGENT_BASES``)."""
    from captain_claw.flight_deck.agent_identity import require_agent_caller

    caller = require_agent_caller(request, what="knowledge bases")
    if not caller.slug:
        raise HTTPException(403, "Flight Deck can't tell which agent is calling.")
    kept, left = searched(await attached_to(caller.slug, caller.owner))
    return caller, kept, left


def narrowed(bases: list[dict], within: str) -> list[dict]:
    """The bases *within* names: one by its name, or every base of a group by
    the group's (404 naming what there is, when neither)."""
    want = " ".join(within.split()).casefold()
    picked = [b for b in bases if b["name"].casefold() == want
              or want in (g.casefold() for g in b.get("groups") or [])]
    if not picked:
        groups = sorted({g for b in bases for g in b.get("groups") or []}, key=str.casefold)
        raise HTTPException(404, f"No knowledge base or group of yours is called {within!r}. Knowledge bases: "
                                 + ", ".join(f"“{b['name']}”" for b in bases)
                                 + (". Groups: " + ", ".join(f"“{g}”" for g in groups) if groups else "") + ".")
    return picked


def _named_in(bases: list[dict], doc: str) -> tuple[list[dict], str]:
    """The knowledge bases a *doc* name points into, and the document's name
    there: "<knowledge base>/<document>" names one, a bare name any of them."""
    for b in sorted(bases, key=lambda b: -len(b["name"])):
        lead = f"{b['name']}/".casefold()
        if doc.casefold().startswith(lead):
            return [b], doc[len(lead):].strip()
    return bases, doc


async def search_attached(bases: list[dict], query: str, doc: str = "", limit: int = 5) -> list[dict] | None:
    """The best passages for *query* across *bases* (one document's, given
    *doc*), best first, each naming its knowledge base. None when *doc*
    names a document in none of them."""
    targets, name = _named_in(bases, doc) if doc else (bases, "")
    found: list[dict] = []
    named = False
    # One after another. Measured with 12 loaded bases: in turn ~5 ms each, all
    # at once 4x slower in all — every step of a search is Python work, and 12
    # threads at it only wait on each other (two at a time was slower too).
    for b in targets:
        got = await search(folder_of(b["id"]), query, name, limit)
        if got is None:
            continue
        named = True
        found += [{"kb": b["id"], "kb_name": b["name"], **{k: p.get(k) for k in
                   ("doc", "where", "section", "ref", "text", "score")}} for p in got]
    if doc and not named:
        return None
    found.sort(key=lambda p: -float(p.get("score") or 0))
    return found[:limit]


def _relabel(text: str, name: str) -> str:
    """A knowledge tool's text about a knowledge base's document: its place
    is the knowledge base, not the deck's folder."""
    return text.replace("knowledge/", f"{name}: ")


async def read_attached(bases: list[dict], action: str, doc: str = "", section: str = "", page: int = 1) -> str | None:
    """The documents (``list``), a document's sections (``outline``) or one
    section whole (``section``) — as the agent's knowledge tool gives its
    own. None when *doc* names a document in none of *bases*."""
    if action == "list":
        out: list[str] = []
        for b in bases:
            _index, tool = await asyncio.to_thread(INDEXES.get, folder_of(b["id"]))
            folder = folder_of(b["id"]) / "knowledge"
            docs = await asyncio.to_thread(tool.documents, folder) if folder.is_dir() else []
            out.append(f"Knowledge base “{b['name']}” — {len(docs)} document{'s' if len(docs) != 1 else ''}"
                       + (":" if docs else "."))
            out += [f"- {d.title}" + (f" ({len(d.files)} parts)" if len(d.files) > 1 else "")
                    + (f": {d.summary}" if d.summary else "") for d in docs]
        return "\n".join(out)
    targets, name = _named_in(bases, doc)
    for b in targets:
        _index, tool = await asyncio.to_thread(INDEXES.get, folder_of(b["id"]))
        folder = folder_of(b["id"]) / "knowledge"
        if not folder.is_dir():
            continue
        docs = await asyncio.to_thread(tool.documents, folder)
        target = tool._find_doc(docs, name, folder)
        if target is None:
            continue
        await asyncio.to_thread(tool.load, folder, target)
        if action == "outline":
            return f"[Knowledge base “{b['name']}”] " + _relabel(tool._outline(target, section), b["name"])
        head, _, body = tool._section(target, section, max(1, page)).partition("\n")
        return f"[Knowledge base “{b['name']}”] " + _relabel(head, b["name"]) + "\n" + body
    return None


class AgentSearch(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    doc: str = Field(default="", max_length=400)
    limit: int = Field(default=5, ge=1, le=30)
    # Only one knowledge base, or one group of them, by name.
    within: str = Field(default="", max_length=200)


class AgentRead(BaseModel):
    action: Literal["list", "outline", "section"]
    doc: str = Field(default="", max_length=400)
    section: str = Field(default="", max_length=400)
    page: int = Field(default=1, ge=1, le=10_000)


class AgentTables(BaseModel):
    """The datastore tool's read of a ``kb:`` table (flight_deck/kb_tables)."""
    action: Literal["list_tables", "describe", "query", "sql"]
    table: str = Field(default="", max_length=200)
    kb: str = Field(default="", max_length=200)
    columns: list[str] | None = Field(default=None, max_length=500)
    where: dict[str, Any] | None = None
    order_by: list[str] | None = Field(default=None, max_length=20)
    limit: int | None = Field(default=None, ge=1, le=1_000_000)
    offset: int = Field(default=0, ge=0)
    sql: str = Field(default="", max_length=20_000)


@router.get("/agent/attached")
async def agent_attached(request: Request) -> dict:
    """The calling agent's knowledge bases: name, version, how many
    documents and the first of their titles."""
    _caller, bases, left = await caller_reach(request)
    out = []
    for b in bases:
        titles = await asyncio.to_thread(_titles, b)
        tables = await asyncio.to_thread(kbt.names, folder_of(b["id"]))
        out.append({"id": b["id"], "name": b["name"], "version": int(b["version"]), "docs": len(titles),
                    "titles": titles[:_TITLES_SHOWN], "tables": tables[:_TABLES_SHOWN], "table_count": len(tables),
                    "direct": bool(b.get("direct", True)), "groups": list(b.get("groups") or []),
                    **({"tokens": True} if kbr.source_of(b) else {})})
    return {"bases": out, **({"left_out": [b["name"] for b in left], "max_bases": MAX_AGENT_BASES} if left else {})}


@router.post("/agent/search")
async def agent_search(body: AgentSearch, request: Request) -> dict:
    """Passages for the calling agent's query, from the knowledge bases attached to it."""
    _caller, bases = await caller_bases(request)
    if not bases:
        return {"passages": []}
    if body.within.strip():
        bases = narrowed(bases, body.within)
    passages = await search_attached(bases, body.query, body.doc, body.limit)
    if passages is None:
        raise HTTPException(404, f"No document in your knowledge bases matches {body.doc!r}.")
    return {"passages": passages}


@router.post("/agent/read")
async def agent_read(body: AgentRead, request: Request) -> dict:
    """A list, an outline or a section, from the calling agent's knowledge bases."""
    _caller, bases = await caller_bases(request)
    if not bases:
        raise HTTPException(404, "No knowledge base is attached to you.")
    if body.action != "list" and not body.doc.strip():
        raise HTTPException(400, "Name a document ('doc').")
    content = await read_attached(bases, body.action, body.doc.strip(), body.section.strip(), body.page)
    if content is None:
        raise HTTPException(404, f"No document in your knowledge bases matches {body.doc!r}.")
    return {"content": content}


@router.post("/agent/tables")
async def agent_tables(body: AgentTables, request: Request) -> dict:
    """The calling agent's knowledge bases' tables, read-only: listed,
    described, queried, or a SELECT over one base's tables."""
    _caller, bases = await caller_bases(request)
    if not bases:
        raise HTTPException(404, "No knowledge base is attached to you.")
    try:
        if body.action == "list_tables":
            return {"tables": await kbt.listing(bases, folder_of, read_record)}
        if body.action == "sql":
            base = await asyncio.to_thread(kbt.pick_base, bases, body.sql, body.kb, folder_of)
            return {"kb": base["name"], **await kbt.select(base, body.sql, folder_of)}
        base, name = await asyncio.to_thread(kbt.resolve, bases, body.table, body.kb, folder_of)
        if body.action == "describe":
            return {"table": await kbt.describe(base, name, folder_of, read_record)}
        got = await kbt.query(base, name, folder_of, columns=body.columns, where=body.where,
                              order_by=body.order_by, limit=body.limit, offset=body.offset)
        return {"kb": base["name"], "table": kbt.ref(name), **got}
    except kbt.TableError as exc:
        raise HTTPException(exc.status, exc.text) from exc


def fact_lessons(record: dict, name: str) -> list[dict]:
    """A knowledge base's facts as lessons (agent_lessons), each naming the base."""
    from captain_claw.flight_deck import agent_lessons

    return [{**x, "kb": name, "taught_by": "kb"} for x in agent_lessons.facts_as_lessons(record.get("facts") or [])]


@router.get("/agent/facts")
async def agent_facts(request: Request, kb: str = Query(..., max_length=40)) -> dict:
    """One of the calling agent's knowledge bases' facts, as lessons it ranks
    with its own (lessons.py): it keeps them until the version moves."""
    _caller, bases = await caller_bases(request)
    base = next((b for b in bases if b["id"] == kb), None)
    if base is None:
        raise HTTPException(404, "That knowledge base isn't attached to you.")
    record = await asyncio.to_thread(read_record, folder_of(kb))
    return {"id": kb, "name": base["name"], "version": int(base["version"]),
            "lessons": await asyncio.to_thread(fact_lessons, record, base["name"])}


# ── Routes ────────────────────────────────────────────────────────────

_LOCKS: dict[str, asyncio.Lock] = {}


def _lock(kb_id: str) -> asyncio.Lock:
    return _LOCKS.setdefault(kb_id, asyncio.Lock())


class NewBase(BaseModel):
    name: str = Field(min_length=1, max_length=_NAME_MAX * 2)


class StageBody(BaseModel):
    docs: list[str] = Field(default_factory=list, max_length=ap._MAX_FILES)


class ApplyBody(BaseModel):
    # The prepared read's id and the items the person kept, as they edited them.
    preset: dict
    # Added to what it holds, or in its place.
    mode: Literal["add", "replace"] = "add"


def _named(user: dict, name: str, but: str = "") -> str:
    name = clean_name(name)
    if not name:
        raise HTTPException(400, "Give the knowledge base a name.")
    other = store().named(ap.owner_key(ap._owner(user)), name)
    if other is not None and other["id"] != but:
        raise HTTPException(409, f"You already have a knowledge base called {other['name']}.")
    return name


@router.get("")
async def list_bases(user: dict = Depends(get_managed_user)) -> dict:
    """The caller's knowledge bases, then those shared with them (marked whose)."""
    owner_id = ap._owner(user)
    me = ap.owner_key(owner_id)
    rows = await asyncio.to_thread(store().owned, me)
    held = await grants(owner_id)
    for kb_id, grant in held.items():
        if grant.get("via_group"):          # shown in the group shared with them
            continue
        row = await asyncio.to_thread(store().get, kb_id)
        if row is not None and row["owner"] != me and _granted(row, grant):
            rows.append(row)
    return {"bases": [listed(r, me, held) for r in rows], "max_docs": await max_docs(user)}


@router.post("")
async def create(body: NewBase, user: dict = Depends(get_managed_user)) -> dict:
    """A new, empty knowledge base; documents are read into it with the setup's read."""
    name = _named(user, body.name)
    row = await asyncio.to_thread(store().create, ap.owner_key(ap._owner(user)), name)
    folder_of(row["id"]).mkdir(parents=True, exist_ok=True)
    log.info("knowledge base: created", kb=row["id"])
    return view(row, {})


# Before /{kb_id}/…: an agent may be called "search".
@router.get("/for/{agent}")
async def for_agent(agent: str, user: dict = Depends(get_managed_user)) -> dict:
    """The knowledge bases attached to one of the caller's agents, the groups
    of them attached to it, and how many it searches in all (of at most
    ``max_bases``)."""
    from captain_claw.flight_deck import kb_groups

    owner_id = ap._owner(user)
    ap._own_process(agent, owner_id)
    shared = await group_grants(owner_id)
    held = await grants(owner_id, shared)
    rows = await attached_to(agent, owner_id, held)
    me = ap.owner_key(owner_id)
    groups = [g for g in await asyncio.to_thread(store().groups_attached, agent, me)
              if g["owner"] == me or _granted(g, shared.get(g["id"]))]
    _, left = searched(rows)
    return {"bases": [listed(r, me, held) for r in rows if r["direct"]],
            "groups": [kb_groups.group_view(g, me, held, grant=shared.get(g["id"])) for g in groups],
            "searched": len(rows) - len(left), "max_bases": MAX_AGENT_BASES,
            **({"left_out": [r["name"] for r in left]} if left else {})}


@router.get("/{kb_id}")
async def one(kb_id: str, user: dict = Depends(get_managed_user)) -> dict:
    row, perm, grant = await access(kb_id, user)
    return await page(row, user, perm, grant)


@router.patch("/{kb_id}")
async def rename(kb_id: str, body: NewBase, user: dict = Depends(get_managed_user)) -> dict:
    await access(kb_id, user, "owner")
    name = _named(user, body.name, but=kb_id)
    async with _lock(kb_id):
        row = mine(kb_id, user)
        fields = {"name": name, "updated": time.time(), "version": int(row["version"]) + 1}
        await asyncio.to_thread(store().update, kb_id, **fields)
        await asyncio.to_thread(_retitle, folder_of(kb_id), row["name"], name, fields["version"])
    return view({**row, **fields}, me=ap.owner_key(ap._owner(user)))


def _retitle(kb_dir: Path, old: str, new: str, version: int) -> None:
    index = kb_dir / "knowledge" / "INDEX.md"
    if index.is_file():
        text = index.read_text(encoding="utf-8")
        index.write_text(text.replace(f"# Knowledge base: {old}\n", f"# Knowledge base: {new}\n", 1), encoding="utf-8")
    record = read_record(kb_dir)
    if record:
        _write_record(kb_dir, {**record, "version": version})


@router.delete("/{kb_id}")
async def delete(kb_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Delete a knowledge base: its documents, tables and index, and every
    agent's attachment to it, and every share of it. A read into it still
    running stops; one waiting for review goes (a read by someone it is
    shared with to edit finds it gone when they apply it)."""
    row, _, _ = await access(kb_id, user, "owner")
    owner_id = ap._owner(user)
    async with _lock(kb_id):
        for job in [j for j in ap._JOBS.values() if j.target == f"kb:{kb_id}"]:
            ap._stop(job)
        for preset_id in await asyncio.to_thread(ap._on_disk, ap.owner_key(owner_id), "", f"kb:{kb_id}"):
            ap._JOBS.pop(preset_id, None)
            await asyncio.to_thread(ap.discard, owner_id, preset_id)
        kb_dir = folder_of(kb_id)
        await asyncio.to_thread(INDEXES.drop, kb_dir)
        await asyncio.to_thread(store().delete, kb_id)
        await asyncio.to_thread(shutil.rmtree, kb_dir, True)
    _LOCKS.pop(kb_id, None)
    await unshare_all(kb_id, owner_id)
    log.info("knowledge base: deleted", kb=kb_id)
    return {"ok": True, "id": row["id"]}


@router.post("/{kb_id}/stage")
async def stage(kb_id: str, body: StageBody, user: dict = Depends(get_managed_user)) -> dict:
    """Take documents it keeps — not read, or only partly — to read them
    now: their text from its knowledge folder, with what of them was read
    before (only the rest is read), their summary and how they are used.
    Spends no tokens; Apply keeps their files and adds what the read finds.
    Its owner, or someone it is shared with to edit."""
    row, _, _ = await access(kb_id, user, "edit")
    owner_id = ap._owner(user)
    kb_dir = folder_of(kb_id)
    record = await asyncio.to_thread(read_record, kb_dir)
    known = {e.get("doc"): e for e in record.get("knowledge") or [] if isinstance(e, dict) and e.get("doc")}
    owner_root = ap.owner_root(owner_id)
    out: list[dict] = []
    warnings: list[str] = []
    for name in dict.fromkeys(body.docs):
        e = known.get(name)
        if e is None:
            warnings.append(f"{name}: {row['name']} doesn't keep it any more.")
            continue
        text = await asyncio.to_thread(ap.knowledge_text, kb_dir / "knowledge", e)
        if not text.strip():
            warnings.append(f"{e.get('title') or name}: its files are gone from the knowledge base.")
            continue
        state = e.get("read") if isinstance(e.get("read"), dict) else {}
        done = set(state.get("keys") or [])
        left, read, of = await asyncio.to_thread(psel.unread, text, done)
        if state.get("all") or (of and read >= of):
            warnings.append(f"{e.get('title') or name}: all of it is read already.")
            continue
        usage = ap._USAGE_OF_LABEL.get(str(e.get("use") or "").lower(), "auto")
        staged = await asyncio.to_thread(
            pdocs.stage, owner_root, name, text, "knowledge", f"kb:{kb_id}", None,
            {"tokens": pdocs.tokens_of(left, pdocs.chars_per_token(text)), "read_keys": sorted(done),
             "summary": str(e.get("summary") or "")})
        out.append({**staged, "title": str(e.get("title") or name), "usage": usage,
                    "read": {**ap._read_state(state or None), "sections": read, "of": of}})
    return {"docs": out, "warnings": warnings}


@router.post("/{kb_id}/apply")
async def apply(kb_id: str, body: ApplyBody, user: dict = Depends(get_managed_user)) -> dict:
    """Write a reviewed read into the knowledge base — added to what it
    holds, or in its place — then its tables, and its index read again.
    Every agent it is attached to sees the change at its next search.
    Someone it is shared with to edit adds to it; only its owner replaces."""
    row, perm, grant = await access(kb_id, user, "edit")
    if body.mode == "replace" and perm != "owner":
        raise HTTPException(403, f"{row['name']} is shared with you to add to: only its owner can replace what it "
                                 "holds. Add to it instead.")
    owner_id = ap._owner(user)
    kb_dir = folder_of(kb_id)
    most = await max_docs(user)
    preset_id = str(body.preset.get("id") or "")
    if kbr.source_of(row) is not None:
        kbr.only_its_own(row, await asyncio.to_thread(ap.load_docs, owner_id, preset_id) if preset_id else [])
    async with _lock(kb_id):
        row, perm, grant = await access(kb_id, user, "edit")   # as it is now: another apply may have just finished
        version = int(row["version"]) + 1
        job = await asyncio.to_thread(ap._find, ap.owner_key(owner_id), preset_id)
        try:
            done = await asyncio.to_thread(seed, kb_dir, owner_id, body.preset, body.mode, row["name"], most, version,
                                           job.model if job else "")
        except TooManyError as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            log.warning("knowledge base: could not write the read", kb=kb_id, exc_info=True)
            raise HTTPException(500, "The read couldn't be written into the knowledge base.") from None
        fields, made, table_warnings = await settle(kb_id, kb_dir, done, version)
        record = done["record"]
    log.info("knowledge base: applied", kb=kb_id, mode=body.mode, **done["counts"])
    return {
        "ok": True,
        "mode": body.mode,
        "counts": done["counts"],
        "totals": done["totals"],
        "knowledge": [k["title"] for k in done["knowledge"]],
        "tables": [t["name"] for t in done["tables"]],
        "tables_made": made,
        "warnings": done["warnings"] + table_warnings,
        "kb": await page({**row, **fields}, user, perm, grant, record),
    }


async def settle(kb_id: str, kb_dir: Path, done: dict, version: int, **extra: Any) -> tuple[dict, int, list[str]]:
    """After a seed: its tables made, its row brought up to date (with
    *extra*), its index read again. The row's new fields, how many tables were
    made, and what was said about them."""
    made, table_warnings = await write_tables(kb_dir, done["drop"], done["tables"])
    record = done["record"]
    fields = {"updated": record["updated"], "version": version,
              "docs": len(record["knowledge"]), "facts": len(record["facts"]),
              "bytes": await asyncio.to_thread(_size, kb_dir / "knowledge"), **extra}
    await asyncio.to_thread(store().update, kb_id, **fields)
    await asyncio.to_thread(INDEXES.changed, kb_dir)
    return fields, made, table_warnings


@router.get("/{kb_id}/search")
async def search_route(kb_id: str, q: str = Query(min_length=1, max_length=500), doc: str = "",
                       limit: int = Query(default=5, ge=1, le=20), user: dict = Depends(get_managed_user)) -> dict:
    """Try the knowledge base: the passages a search finds, as an agent's would."""
    await access(kb_id, user)
    passages = await search(folder_of(kb_id), q, doc, limit)
    if passages is None:
        raise HTTPException(404, f"No document in it matches {doc!r}.")
    return {"passages": passages}


# ── Attaching to agents ───────────────────────────────────────────────


class AttachBody(BaseModel):
    agent: str = Field(min_length=1, max_length=120)


@router.post("/{kb_id}/agents")
async def attach(kb_id: str, body: AttachBody, user: dict = Depends(get_managed_user)) -> dict:
    """Attach a knowledge base to one of the caller's agents: from its next
    search it looks there too. Theirs, or one shared with them (to view is
    enough) — and never to anyone else's agent."""
    row, perm, grant = await access(kb_id, user)
    carried_refusal(row, grant, "attached to an agent")
    owner_id = ap._owner(user)
    entry = ap._own_process(body.agent, owner_id)          # theirs (404 for anyone else's, or a served user's)
    if kbr.source_of(row) is not None:
        rooms = [b for b in await attached_to(body.agent, owner_id) if b["id"] != kb_id and kbr.source_of(b)]
        if rooms:
            raise HTTPException(409, f"{entry.get('name') or body.agent} already searches {rooms[0]['name']}, a data "
                                     "room's anonymized copy. An agent takes one data room, so each token in its "
                                     "answers means one thing: detach that one first.")
    await within_reach(body.agent, owner_id, {kb_id}, str(entry.get("name") or body.agent))
    new = await asyncio.to_thread(store().attach, body.agent, kb_id, ap.owner_key(owner_id),
                                  str(user.get("id") or ""))
    if new:
        log.info("knowledge base: attached", kb=kb_id, agent=body.agent, shared=perm != "owner")
    return {"ok": True, "attached": new, "kb": await page(row, user, perm, grant)}


@router.delete("/{kb_id}/agents/{agent}")
async def detach(kb_id: str, agent: str, user: dict = Depends(get_managed_user)) -> dict:
    """Detach: from its next call the agent doesn't search it. The caller's
    own agents only — its owner ends a share to detach someone else's."""
    row, perm, grant = await access(kb_id, user)
    me = ap.owner_key(ap._owner(user))
    on = [a for a in await asyncio.to_thread(store().agents, kb_id) if a["agent"] == agent]
    if on and all(a["owner"] != me for a in on):
        raise HTTPException(404, "That agent isn't one of yours.")
    gone = await asyncio.to_thread(store().detach, agent, kb_id, me)
    if gone:
        log.info("knowledge base: detached", kb=kb_id, agent=agent)
    return {"ok": True, "detached": gone, "kb": await page(row, user, perm, grant)}


# ── Made from a data room ─────────────────────────────────────────────
#
# A data room's released files as Claude reads them — tokens for every name —
# so agents on any model search them without the names (kb_from_room). The
# room's owner alone makes one, copies it again, and reads answers with the
# real names (anonymize_routes /reveal).


class FromRoomBody(BaseModel):
    room: str = Field(min_length=1, max_length=40)
    name: str = Field(default="", max_length=200)


@router.post("/from-room")
async def from_room(body: FromRoomBody, request: Request, user: dict = Depends(get_managed_user)) -> dict:
    """A new knowledge base holding one of the caller's data rooms as Claude
    reads it. Its name defaults to the room's codename: agents see it."""
    kbr.refuse_act_as(request)
    owner_id = ap._owner(user)
    room = await kbr.owned_room(owner_id, body.room)
    if not await kbr.released(room):
        raise HTTPException(400, f"Nothing in {room['codename']} is released yet: release its files first — only "
                                 "what Claude may read goes in.")
    name = _named(user, body.name.strip() or str(room["codename"]))
    row = await asyncio.to_thread(store().create, ap.owner_key(owner_id), name, kbr.source(room))
    folder_of(row["id"]).mkdir(parents=True, exist_ok=True)
    try:
        out = await _copy_room(row, room, user, "add")
    except HTTPException:
        await asyncio.to_thread(store().delete, row["id"])
        await asyncio.to_thread(shutil.rmtree, folder_of(row["id"]), True)
        raise
    log.info("knowledge base: made from a data room", kb=row["id"], room=room["id"], docs=out["copied"])
    return out


@router.post("/{kb_id}/room/copy")
async def copy_room(kb_id: str, request: Request, user: dict = Depends(get_managed_user)) -> dict:
    """Copy its data room again, as the room is now (after a run, or tokens
    joined as one party): what it holds is replaced; its attachments stay."""
    kbr.refuse_act_as(request)
    row, _, _ = await access(kb_id, user, "owner")
    src = kbr.source_of(row)
    if src is None:
        raise HTTPException(400, f"{row['name']} wasn't made from a data room.")
    try:
        room = await kbr.owned_room(ap._owner(user), src["room"])
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(404, f"The data room {src.get('codename') or ''} is gone: {row['name']} keeps what it "
                                     "was copied with.") from None
        raise
    return await _copy_room(row, room, user, "replace")


async def _copy_room(row: dict, room: dict, user: dict, mode: str) -> dict:
    kb_id = row["id"]
    kb_dir = folder_of(kb_id)
    owner_id = ap._owner(user)
    got = await kbr.gather(room, await max_docs(user))
    if not got.docs:
        held = f" {len(got.held)} still carry a real value and were held back." if got.held else ""
        raise HTTPException(409, f"None of {room['codename']}'s released files could go in.{held}")
    async with _lock(kb_id):
        now = store().get(kb_id)
        if now is None:
            raise HTTPException(404, "That knowledge base isn't here.")
        version = int(now["version"]) + 1
        preset_id = await asyncio.to_thread(ap.save_docs, owner_id, got.docs, "")
        try:
            done = await asyncio.to_thread(seed, kb_dir, owner_id, {**ap.normalise({}), "id": preset_id,
                                                                    "knowledge": got.knowledge},
                                           mode, now["name"], MAX_DOCS, version, "")
        except Exception:
            log.warning("knowledge base: could not copy a data room", kb=kb_id, exc_info=True)
            raise HTTPException(500, "The data room couldn't be copied into the knowledge base.") from None
        fields, made, table_warnings = await settle(kb_id, kb_dir, done, version, source=kbr.stamped(room, got))
    return {"ok": True, "copied": len(got.docs), "held": got.held, "tables_made": made,
            "warnings": got.warnings + done["warnings"] + table_warnings,
            "kb": await page({**now, **fields}, user, record=done["record"])}


# ── Made from an agent ────────────────────────────────────────────────
#
# "I onboarded one agent and now want specialists": its documents, facts,
# glossary and tables move into a new knowledge base (kb_from_agent) —
# nothing is read again — attached back to it, so it searches them as
# before, and other agents can be given them too.


class FromAgentBody(BaseModel):
    agent: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=_NAME_MAX * 2)


@router.post("/from-agent")
async def from_agent(body: FromAgentBody, request: Request, user: dict = Depends(get_managed_user)) -> dict:
    """Share an agent's knowledge as a knowledge base: its documents, the
    facts its setups found, its glossary and its tables move into a new one,
    attached back to it. It keeps its rules, skills and what exams taught it.
    Not for an agent with a public page (its visitors can't search one yet),
    nor while documents are being read into it."""
    from captain_claw.flight_deck import agent_lessons, agent_sharing
    from captain_claw.flight_deck import kb_from_agent as kfa
    from captain_claw.flight_deck import server as srv
    from captain_claw.flight_deck.auth import get_db

    owner_id = ap._owner(user)
    entry = ap._own_process(body.agent, owner_id)
    called = str(entry.get("name") or body.agent)
    name = _named(user, body.name)
    ref = agent_sharing.process_ref(body.agent, entry)
    if ref and await get_db().get_public_agent(ref):
        raise HTTPException(409, f"{called} has a public page, and its visitors can't search a knowledge base "
                                 "yet: its documents stay with it.")
    if any(j.agent == body.agent and not j.target and j.state == "running" for j in list(ap._JOBS.values())):
        raise HTTPException(409, f"Documents are being read into {called}. Share its knowledge once that's done.")
    agent_dir = srv.DATA_DIR / body.agent
    workspace = Path(entry["workspace"]) if entry.get("workspace") else agent_dir / "data" / "workspace"
    layer, keep_base = agent_lessons.teaching(request, user) if ap._auth_enabled() else ("", False)
    owner = ap.owner_key(owner_id)
    async with _lock(f"agent:{body.agent}"):
        record = await asyncio.to_thread(ap.earlier_setup, agent_dir, workspace)
        moved = kfa.moving(record, keep_base)
        if not moved["knowledge"] and not moved["facts"] and not moved["tables"]:
            raise HTTPException(400, f"{called} has no documents or facts of its own to share.")
        most = await max_docs(user)
        if len(moved["knowledge"]) > most:
            raise HTTPException(400, f"A knowledge base keeps at most {most:,} documents, and {called} has "
                                     f"{len(moved['knowledge']):,}.")
        tables, missed = await asyncio.to_thread(kfa.export_tables, agent_dir, moved["tables"])
        model = str((ap.agent_reader(body.agent, entry) or {}).get("model") or "")
        row = await asyncio.to_thread(store().create, owner, name)
        kb_id = row["id"]
        kb_dir = folder_of(kb_id)
        try:
            kb_dir.mkdir(parents=True, exist_ok=True)
            _, table_warnings = await write_tables(kb_dir, [], tables)
            made = await asyncio.to_thread(kfa.tables_in, kb_dir)
            record_kb, docs = await asyncio.to_thread(
                kfa.write_base, workspace, kb_dir, name, moved, [t for t in tables if t["name"] in made], model)
            fields = {"updated": record_kb["updated"], "version": 1, "docs": len(record_kb["knowledge"]),
                      "facts": len(record_kb["facts"]), "bytes": await asyncio.to_thread(_size, kb_dir / "knowledge")}
            await asyncio.to_thread(store().update, kb_id, **fields)
            await asyncio.to_thread(store().attach, body.agent, kb_id, owner, str(user.get("id") or ""))
        except Exception:
            log.warning("knowledge base: could not make one from an agent", agent=body.agent, exc_info=True)
            await asyncio.to_thread(store().delete, kb_id)
            await asyncio.to_thread(shutil.rmtree, kb_dir, True)
            raise HTTPException(500, f"{called}'s knowledge couldn't be put in a knowledge base; it still has it all.")
        await asyncio.to_thread(INDEXES.changed, kb_dir)
        try:
            done = await asyncio.to_thread(kfa.strip_agent, agent_dir, workspace, record,
                                           {**moved, "knowledge": docs}, made & {t["name"] for t in tables})
        except Exception:
            # The knowledge base has it all; the agent kept its copies too.
            log.warning("knowledge base: made, but the agent's copies weren't taken out", agent=body.agent,
                        kb=kb_id, exc_info=True)
            done = None
        stored, instructions, running = await ap.deliver(body.agent, entry, owner_id, agent_dir, done) if done \
            else (False, "", srv._process_is_alive(body.agent))
    warnings = [*table_warnings,
                *([f"Its table{'s' if len(missed) != 1 else ''} {', '.join(missed)} couldn't be read, so "
                   f"{'they stay' if len(missed) != 1 else 'it stays'} with {called}."] if missed else []),
                *([f"{called} still has its own copies too: they couldn't be taken out."] if done is None else [])]
    log.info("knowledge base: made from an agent", kb=kb_id, agent=body.agent, docs=len(docs),
             facts=len(record_kb["facts"]), tables=len(record_kb["tables"]))
    return {
        "ok": True,
        "kb": view({**row, **fields}, record_kb),
        "moved": {"knowledge": len(docs), "facts": len(record_kb["facts"]), "glossary": len(record_kb["glossary"]),
                  "tables": len(record_kb["tables"])},
        "warnings": warnings,
        "stored": stored, "instructions": instructions,
        "block": done["block"] and f"{ap._BLOCK_OPEN}\n{done['block']}\n{ap._BLOCK_CLOSE}" if done else "",
        "running": running,
    }


# ── Its suggestions, given to an agent it is attached to ──────────────
#
# How to work — rules, when-to-ask, templates and skills — found in its
# documents is kept with it as suggestions (seed), never given to an agent by
# itself: the person picks which go to an agent it is attached to, as that
# agent's setup gives them (agent_preset.seed, deliver).


class SuggestBody(BaseModel):
    pick: dict[str, list[int]] | None = None    # each group's picked items, by their place; None: all of them


def _held_suggestions(record: dict) -> dict[str, list[dict]]:
    held = record.get("suggestions") or {}
    return {g: [i for i in held.get(g) or [] if isinstance(i, dict)] for g in SUGGESTED}


@router.get("/{kb_id}/suggestions")
async def suggestions(kb_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """What its documents suggest about how to work: rules, when to ask
    first, templates and skills."""
    row, _, _ = await access(kb_id, user)
    record = await asyncio.to_thread(read_record, folder_of(kb_id))
    return {"id": kb_id, "name": row["name"], **_held_suggestions(record)}


def _setup_counts(record: dict) -> dict[str, int]:
    return {"rules": len(record.get("rules") or []), "escalation": len(record.get("escalation") or []),
            "templates": len(record.get("templates") or []), "intents": len(record.get("skills") or [])}


@router.post("/{kb_id}/agents/{agent}/suggestions")
async def give_suggestions(kb_id: str, agent: str, body: SuggestBody, request: Request,
                           user: dict = Depends(get_managed_user)) -> dict:
    """Give an agent it is attached to the suggestions picked: added to its
    way of working as its setup adds them — rules and when-to-ask as its
    lessons and in its instructions' block, templates, skills. Marked as a
    knowledge base's (``taught_by``), so a setup that replaces its own keeps
    them."""
    from captain_claw.flight_deck import agent_lessons
    from captain_claw.flight_deck import server as srv

    row, _, _ = await access(kb_id, user)
    owner_id = ap._owner(user)
    entry = ap._own_process(agent, owner_id)
    attached = await attached_to(agent, owner_id)
    if kb_id not in {b["id"] for b in attached}:
        raise HTTPException(409, f"Attach {row['name']} to it first.")
    held = _held_suggestions(await asyncio.to_thread(read_record, folder_of(kb_id)))
    chosen: dict[str, list[dict]] = {}
    for g in SUGGESTED:
        picked = None if body.pick is None else set(body.pick.get(g) or [])
        chosen[g] = [{**i, "taught_by": "kb"} if g != "intents" else i
                     for n, i in enumerate(held[g]) if picked is None or n in picked]
    if not any(chosen.values()):
        raise HTTPException(400, "Pick at least one suggestion.")
    agent_dir = srv.DATA_DIR / agent
    workspace = Path(entry["workspace"]) if entry.get("workspace") else agent_dir / "data" / "workspace"
    layer, keep_base = agent_lessons.teaching(request, user) if ap._auth_enabled() else ("", False)
    before = _setup_counts(await asyncio.to_thread(ap.earlier_setup, agent_dir, workspace))
    try:
        done = await asyncio.to_thread(ap.seed, agent_dir, workspace, owner_id, chosen, "add", layer, keep_base)
    except Exception:
        log.warning("knowledge base: could not give an agent its suggestions", kb=kb_id, agent=agent, exc_info=True)
        raise HTTPException(500, "The suggestions couldn't be written into the agent's folder.")
    stored, instructions, running = await ap.deliver(agent, entry, owner_id, agent_dir, done)
    added = {g: max(0, int(done["totals"].get(g) or 0) - before[g]) for g in SUGGESTED}
    log.info("knowledge base: suggestions given", kb=kb_id, agent=agent, **added)
    return {"ok": True, "added": added, "given": {g: len(chosen[g]) for g in SUGGESTED},
            "stored": stored, "instructions": instructions,
            "block": done["block"] and f"{ap._BLOCK_OPEN}\n{done['block']}\n{ap._BLOCK_CLOSE}",
            "running": running}


# ── Browsing one (the Library's knowledge base page) ──────────────────
#
# What the kiosk's knowledge browser shows of an agent's knowledge
# (agent_knowledge), of a knowledge base: its documents with how much of each
# was read, a document's sections, a section's text, its facts and glossary,
# and search — through its own index.

_PAGES = {"glossary.md": "Glossary", FACTS_FILE: "Facts"}


async def browse_place(kb_id: str, user: dict) -> Any:
    from captain_claw.flight_deck import agent_knowledge as ak

    row, _, _ = await access(kb_id, user)
    kb_dir = folder_of(kb_id)
    return ak.Place(name=str(row["name"]), workspace=kb_dir, record=lambda: read_record(kb_dir),
                    tool=lambda: INDEXES.get(kb_dir)[1], extras=_PAGES, where="the knowledge base")


@router.get("/{kb_id}/browse")
async def browse(kb_id: str, user: dict = Depends(get_managed_user)) -> dict:
    from captain_claw.flight_deck import agent_knowledge as ak

    return await ak.overview_of(await browse_place(kb_id, user))


@router.get("/{kb_id}/browse/doc")
async def browse_doc(kb_id: str, id: str = Query(..., max_length=200), user: dict = Depends(get_managed_user)) -> dict:
    from captain_claw.flight_deck import agent_knowledge as ak

    return await ak.document_of(await browse_place(kb_id, user), id)


@router.get("/{kb_id}/browse/section")
async def browse_section(kb_id: str, id: str = Query(..., max_length=200), i: int = Query(..., ge=0),
                         page: int = Query(1, ge=1), user: dict = Depends(get_managed_user)) -> dict:
    from captain_claw.flight_deck import agent_knowledge as ak

    return await ak.section_of(await browse_place(kb_id, user), id, i, page)


@router.get("/{kb_id}/browse/extra")
async def browse_extra(kb_id: str, id: str = Query(..., max_length=40), user: dict = Depends(get_managed_user)) -> dict:
    from captain_claw.flight_deck import agent_knowledge as ak

    return await ak.extra_of(await browse_place(kb_id, user), id)


@router.get("/{kb_id}/browse/search")
async def browse_search(kb_id: str, q: str = Query(..., max_length=300), id: str = Query("", max_length=200),
                        user: dict = Depends(get_managed_user)) -> dict:
    from captain_claw.flight_deck import agent_knowledge as ak

    return await ak.search_of(await browse_place(kb_id, user), q, id)
