"""Persistent insights memory — auto-extracted facts from conversations.

Stores distilled, structured insights (not raw content) in a dedicated
SQLite database.  Insights are extracted automatically via background LLM
calls and can be searched/managed via the ``insights`` tool.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiosqlite

from captain_claw.config import get_config
from captain_claw.logging import get_logger

if TYPE_CHECKING:
    from captain_claw.agent import Agent

log = get_logger(__name__)

# ── Constants ────────────────────────────────────────────────────────

VALID_CATEGORIES = frozenset({
    "contact", "decision", "preference", "fact",
    "deadline", "project", "workflow",
    # Typed-memory taxonomy additions (see insight_extraction_system_prompt.md):
    "feedback",   # how the user wants you to work — corrections AND confirmations
    "reference",  # pointers to where information lives in external systems
})

# Categories where a silent dedup on import would destroy important
# personality/decision information. When ``stage_conflicts=True`` these
# are routed through the pending-review queue instead.
CONFLICT_STAGED_CATEGORIES = frozenset({
    "decision", "preference", "workflow", "feedback",
})

# Valid polarity values for `feedback` insights — distinguishes confirmed-good
# approaches ("yes, keep doing that") from corrections ("stop doing that").
# Null for non-feedback categories.
VALID_POLARITIES = frozenset({"positive", "negative"})

# Extraction trigger defaults (overridden by config).
_DEFAULT_INTERVAL_MESSAGES = 20
_DEFAULT_COOLDOWN_SECONDS = 60


def _norm_content(v: Any) -> str | None:
    """Content as compared for an exact repeat: case-folded, whitespace collapsed."""
    return None if v is None else " ".join(str(v).split()).casefold()


def _source_text(value: Any, limit: int) -> str | None:
    """A source field as stored: one line, capped; None when empty."""
    text = " ".join(str(value or "").split())[:limit]
    return text or None


def seen_source(source: Any, *texts: str) -> str | None:
    """The file, path or URL an extracted insight names as its source — only
    one the conversation it was read from shows: a model mustn't invent
    where a fact came from."""
    text = _source_text(source, 500)
    if not text or text.lower() in ("null", "none", "n/a"):
        return None
    shown = "\n".join(t for t in texts if t).lower()
    return text if text.lower() in shown else None


def source_note(item: dict[str, Any]) -> str:
    """" (from price-list.pdf — page 4)" for an insight that knows where it
    came from, else ""."""
    file, section = item.get("source_file") or "", item.get("source_section") or ""
    if not file:
        return ""
    return f" (from {file} — {section})" if section else f" (from {file})"


# Reads and writes without an explicit scope/creator take them from the
# running context (learning_scope.scope_for / creator_for): a member's turn
# reads the owner's insights and their own, the owner's everything that isn't
# a member's.
_FROM_CONTEXT: Any = object()


def _resolve_scope(scope: Any) -> Any:
    from captain_claw import learning_scope

    return learning_scope.scope_for() if scope is _FROM_CONTEXT else scope


# ── InsightsManager ──────────────────────────────────────────────────

class InsightsManager:
    """Manages the persistent insights SQLite database."""

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            cfg = get_config()
            self.db_path = Path(cfg.insights.db_path).expanduser()
        else:
            self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db: aiosqlite.Connection | None = None
        # Whether the table carries the creator stamp (a serving template's
        # may not: then every row is its owner's).
        self._has_creator = True

    # ── lifecycle ────────────────────────────────────────────────────

    async def _ensure_db(self) -> None:
        if self._db is not None:
            return
        self._db = await aiosqlite.connect(str(self.db_path))
        await self._db.create_function("cc_norm", 1, _norm_content, deterministic=True)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.execute("PRAGMA temp_store=MEMORY")

        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS insights (
                id              TEXT PRIMARY KEY,
                content         TEXT NOT NULL,
                category        TEXT NOT NULL,
                entity_key      TEXT,
                importance      INTEGER NOT NULL DEFAULT 5,
                source_tool     TEXT,
                source_session  TEXT,
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL,
                expires_at      TEXT,
                tags            TEXT
            )
        """)
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_insights_category ON insights(category)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_insights_entity_key ON insights(entity_key)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_insights_importance ON insights(importance DESC)")
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_insights_created ON insights(created_at DESC)")

        # FTS5 for search + dedup.
        await self._db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS insights_fts USING fts5(
                content, category, tags,
                content=insights, content_rowid=rowid
            )
        """)

        # Sync triggers.
        await self._db.execute("""
            CREATE TRIGGER IF NOT EXISTS insights_ai AFTER INSERT ON insights BEGIN
                INSERT INTO insights_fts(rowid, content, category, tags)
                VALUES (new.rowid, new.content, new.category, new.tags);
            END
        """)
        await self._db.execute("""
            CREATE TRIGGER IF NOT EXISTS insights_ad AFTER DELETE ON insights BEGIN
                INSERT INTO insights_fts(insights_fts, rowid, content, category, tags)
                VALUES ('delete', old.rowid, old.content, old.category, old.tags);
            END
        """)
        await self._db.execute("""
            CREATE TRIGGER IF NOT EXISTS insights_au AFTER UPDATE ON insights BEGIN
                INSERT INTO insights_fts(insights_fts, rowid, content, category, tags)
                VALUES ('delete', old.rowid, old.content, old.category, old.tags);
                INSERT INTO insights_fts(rowid, content, category, tags)
                VALUES (new.rowid, new.content, new.category, new.tags);
            END
        """)
        # Migration: Process of Thoughts — add source_message_id and supersedes_id.
        for col in ("source_message_id", "supersedes_id"):
            try:
                await self._db.execute(f"ALTER TABLE insights ADD COLUMN {col} TEXT DEFAULT NULL")
            except Exception:
                pass  # column already exists

        # Migration: Projects — add project_id for project-scoped insights.
        try:
            await self._db.execute(
                "ALTER TABLE insights ADD COLUMN project_id TEXT DEFAULT ''"
            )
        except Exception:
            pass  # column already exists
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_insights_project ON insights(project_id)"
        )

        # Migration: Typed-memory taxonomy — add why/how_to_apply/polarity.
        # Populated for `feedback` and `project` categories; null elsewhere.
        # `why` = the motivation/reason the user gave so future-you can judge
        # edge cases; `how_to_apply` = when/where this guidance kicks in;
        # `polarity` = 'positive'|'negative' for feedback (correction vs confirmation).
        for col in ("why", "how_to_apply", "polarity"):
            try:
                await self._db.execute(
                    f"ALTER TABLE insights ADD COLUMN {col} TEXT DEFAULT NULL"
                )
            except Exception:
                pass  # column already exists

        # Migration: where an insight came from — the file (a document's
        # name, a path, a URL) and the section or page in it — so the agent
        # can cite it and go back to it when the details matter.
        for col in ("source_file", "source_section"):
            try:
                await self._db.execute(
                    f"ALTER TABLE insights ADD COLUMN {col} TEXT DEFAULT NULL"
                )
            except Exception:
                pass  # column already exists

        # Migration: index why / how_to_apply too — a rule's trigger ("when
        # processing the inbox…") lives there, not in its content.
        await self._index_rule_context()
        # Per-term row counts (how rare a matched word is).
        await self._db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS insights_fts_vocab USING fts5vocab(insights_fts, 'row')")

        # Pending-review queue for staged imports (see CONFLICT_STAGED_CATEGORIES).
        # Populated only by ``import_items(stage_conflicts=True)`` when an incoming
        # decision/preference/workflow insight would otherwise be silently deduped.
        # Rows wait here until a human calls approve_pending()/reject_pending().
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS insights_pending (
                id              TEXT PRIMARY KEY,
                content         TEXT NOT NULL,
                category        TEXT NOT NULL,
                entity_key      TEXT,
                importance      INTEGER NOT NULL DEFAULT 5,
                source_tool     TEXT,
                source_session  TEXT,
                created_at      TEXT NOT NULL,
                expires_at      TEXT,
                tags            TEXT,
                source_label    TEXT,
                conflict_reason TEXT,
                conflicts_with  TEXT,
                conflict_snapshot TEXT
            )
        """)
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_insights_pending_created ON insights_pending(created_at DESC)"
        )
        await self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_insights_pending_category ON insights_pending(category)"
        )

        # Migration: whose insight it is — "" the owner's, a shared-agent
        # member's speaker_id, "?" a legacy one that can't be tied to either
        # (learning_scope). NULL = not looked at yet.
        try:
            await self._db.execute("ALTER TABLE insights ADD COLUMN creator TEXT DEFAULT NULL")
        except Exception:
            pass  # column already exists
        await self._db.execute("CREATE INDEX IF NOT EXISTS idx_insights_creator ON insights(creator)")

        await self._db.commit()
        await self._attribute_legacy()

    async def _attribute_legacy(self) -> None:
        """Stamp insights from before the creator column by the session they
        came from (learning_scope.attribute_sessions). Never raises: rows it
        can't stamp stay NULL — hidden from members, tried again next start."""
        assert self._db is not None
        try:
            rows = await self._db.execute_fetchall(
                "SELECT id, source_session, source_tool FROM insights WHERE creator IS NULL")
            if not rows:
                return
            from captain_claw import learning_scope

            stamps = await learning_scope.attribute_sessions([r[1] or "" for r in rows])
            await self._db.executemany(
                "UPDATE insights SET creator = ? WHERE id = ? AND creator IS NULL",
                [(stamps.get(r[1] or "", learning_scope.UNATTRIBUTED), r[0]) for r in rows],
            )
            await self._db.commit()
            log.info("Insights attributed to their creators", count=len(rows))
        except Exception as exc:
            log.warning("Insight attribution skipped", error=str(exc))

    async def _index_rule_context(self) -> None:
        """Rebuild insights_fts with the why / how_to_apply columns (once)."""
        assert self._db is not None
        rows = await self._db.execute_fetchall(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'insights_fts'")
        if rows and "how_to_apply" in str(rows[0][0] or ""):
            return
        cols = "content, category, tags, why, how_to_apply"
        for trigger in ("insights_ai", "insights_ad", "insights_au"):
            await self._db.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        await self._db.execute("DROP TABLE IF EXISTS insights_fts")
        await self._db.execute(
            f"CREATE VIRTUAL TABLE insights_fts USING fts5({cols}, content=insights, content_rowid=rowid)")
        new = "new.content, new.category, new.tags, new.why, new.how_to_apply"
        old = "old.content, old.category, old.tags, old.why, old.how_to_apply"
        await self._db.execute(f"""
            CREATE TRIGGER insights_ai AFTER INSERT ON insights BEGIN
                INSERT INTO insights_fts(rowid, {cols}) VALUES (new.rowid, {new});
            END""")
        await self._db.execute(f"""
            CREATE TRIGGER insights_ad AFTER DELETE ON insights BEGIN
                INSERT INTO insights_fts(insights_fts, rowid, {cols}) VALUES ('delete', old.rowid, {old});
            END""")
        await self._db.execute(f"""
            CREATE TRIGGER insights_au AFTER UPDATE ON insights BEGIN
                INSERT INTO insights_fts(insights_fts, rowid, {cols}) VALUES ('delete', old.rowid, {old});
                INSERT INTO insights_fts(rowid, {cols}) VALUES (new.rowid, {new});
            END""")
        await self._db.execute("INSERT INTO insights_fts(insights_fts) VALUES ('rebuild')")

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    # ── CRUD ─────────────────────────────────────────────────────────

    async def add(
        self,
        content: str,
        category: str,
        *,
        entity_key: str | None = None,
        importance: int = 5,
        source_tool: str | None = None,
        source_session: str | None = None,
        tags: str | None = None,
        expires_at: str | None = None,
        source_message_id: str | None = None,
        supersedes_id: str | None = None,
        project_id: str = "",
        why: str | None = None,
        how_to_apply: str | None = None,
        polarity: str | None = None,
        source_file: str | None = None,
        source_section: str | None = None,
        creator: Any = _FROM_CONTEXT,
    ) -> str | None:
        """Insert a new insight.  Returns the insight ID, or None if deduped.
        ``source_file`` / ``source_section``: the file it came from (a
        document's name, a path, a URL) and where in it. ``creator``: whose
        it is (learning_scope; default: the running context's — None there
        means it can't be told, and nothing is stored). Dedup only looks at
        what the creator reads, and replaces only their own."""
        from captain_claw import learning_scope

        if creator is _FROM_CONTEXT:
            creator = learning_scope.creator_for()
        if creator is None:
            log.info("Insight not stored: whose it is can't be told")
            return None
        creator = str(creator)
        await self._ensure_db()
        assert self._db is not None
        read_scope = learning_scope.OWNER if creator == learning_scope.OWNER else creator

        category = category.lower().strip()
        if category not in VALID_CATEGORIES:
            category = "fact"

        # Normalize polarity — only meaningful for feedback insights.
        if polarity is not None:
            polarity = polarity.lower().strip() or None
            if polarity not in VALID_POLARITIES:
                polarity = None
        if category != "feedback":
            polarity = None

        # Dedup: entity_key exact match → supersede existing (preserves lineage).
        if entity_key:
            existing = await self._own_by_entity_key(entity_key, creator)
            if existing:
                supersedes_id = existing["id"]
                await self.delete(existing["id"])
                log.debug("Insight superseded via entity_key", entity_key=entity_key,
                          old_id=supersedes_id)

        # Dedup: exact repeat (case and whitespace aside) → keep the stored one.
        # Also covers content the FTS check has no search words for.
        if not supersedes_id:
            twin = await self.find_exact(content, scope=read_scope)
            if twin:
                if self._owns(twin, creator):
                    await self._fill_source(twin, source_file, source_section)
                log.debug("Insight deduped as exact repeat", id=twin["id"])
                return None

        # Dedup: FTS similarity check.
        if not supersedes_id:
            similar = await self.find_similar(content, limit=1, scope=read_scope)
            if similar:
                if self._owns(similar[0], creator):
                    await self._fill_source(similar[0], source_file, source_section)
                log.debug("Insight deduped via FTS similarity", score=similar[0].get("rank"))
                return None

        now = datetime.now(UTC).isoformat(timespec="seconds")
        insight_id = uuid.uuid4().hex[:12]

        await self._db.execute(
            """INSERT INTO insights
               (id, content, category, entity_key, importance, source_tool,
                source_session, created_at, updated_at, expires_at, tags,
                source_message_id, supersedes_id, project_id,
                why, how_to_apply, polarity, source_file, source_section, creator)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (insight_id, content, category, entity_key, importance,
             source_tool, source_session, now, now, expires_at, tags,
             source_message_id, supersedes_id, project_id or "",
             why, how_to_apply, polarity,
             _source_text(source_file, 500), _source_text(source_section, 200), creator),
        )
        await self._db.commit()
        log.debug("Insight stored", id=insight_id, category=category,
                  supersedes=supersedes_id, project_id=project_id)
        if creator != learning_scope.OWNER:
            return insight_id  # a member's (or unattributed): never the owner's external memory
        # Into the owner's external memory too, when one is connected in
        # Flight Deck (background; never fails the store).
        from captain_claw import external_memory_client

        external_memory_client.mirror(
            "insight", insight_id, content, tags=tags, created_at=now,
            meta={"category": category, "why": why, "how_to_apply": how_to_apply,
                  "source": _source_text(source_file, 500),
                  # What the fact is ABOUT: a provider that can replace a
                  # document (Hindsight) replaces the superseded one.
                  "entity_key": entity_key},
        )
        return insight_id

    async def search(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 10,
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """Search insights — tries FTS5 prefix match first, falls back to LIKE.
        *scope*: who reads (learning_scope; default from the context)."""
        await self._ensure_db()
        assert self._db is not None

        cat_filter = ""
        cat_params: list[Any] = []
        if category:
            cat_filter = "AND i.category = ?"
            cat_params = [category.lower().strip()]
        who, who_params = self._scope_sql(scope, "i.creator")
        if who:
            cat_filter = f"{cat_filter} AND {who}"
            cat_params = [*cat_params, *who_params]

        # Build FTS query: add * to each token for prefix matching.
        tokens = query.strip().split()
        fts_query = " ".join(f'"{t}"*' for t in tokens if t)

        if fts_query:
            sql = f"""
                SELECT i.*, rank
                FROM insights_fts fts
                JOIN insights i ON i.rowid = fts.rowid
                WHERE insights_fts MATCH ?
                {cat_filter}
                ORDER BY rank
                LIMIT ?
            """
            params: list[Any] = [fts_query, *cat_params, limit]
            try:
                rows = await self._db.execute_fetchall(sql, params)
                if rows:
                    return [self._row_to_dict(r) for r in rows]
            except Exception:
                pass  # fall through to LIKE

        # Fallback: LIKE substring search. Aliased like the FTS query: the
        # category filter is shared and names ``i.category`` (without the
        # alias every category search that FTS missed failed outright).
        like_pat = f"%{query.strip()}%"
        sql_like = f"""
            SELECT i.* FROM insights i
            WHERE (i.content LIKE ? OR i.tags LIKE ?)
            {cat_filter}
            ORDER BY i.created_at DESC
            LIMIT ?
        """
        params_like: list[Any] = [like_pat, like_pat, *cat_params, limit]
        rows = await self._db.execute_fetchall(sql_like, params_like)
        return [self._row_to_dict(r) for r in rows]

    async def list_recent(
        self,
        limit: int = 20,
        *,
        category: str | None = None,
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """List most recent insights (*scope*: who reads, default from the context)."""
        await self._ensure_db()
        assert self._db is not None

        conds: list[str] = []
        params: list[Any] = []
        if category:
            conds.append("category = ?")
            params.append(category.lower().strip())
        who, who_params = self._scope_sql(scope)
        if who:
            conds.append(who)
            params.extend(who_params)
        where = (" WHERE " + " AND ".join(conds)) if conds else ""
        rows = await self._db.execute_fetchall(
            f"SELECT * FROM insights{where} ORDER BY created_at DESC LIMIT ?",
            (*params, limit),
        )
        return [self._row_to_dict(r) for r in rows]

    async def list_tagged(self, tag: str, *, limit: int = 10, scope: Any = _FROM_CONTEXT) -> list[dict[str, Any]]:
        """The insights that carry *tag* among their tags, newest first (*scope*: who reads)."""
        tag = " ".join(str(tag or "").split())
        if not tag:
            return []
        await self._ensure_db()
        assert self._db is not None
        now = datetime.now(UTC).isoformat(timespec="seconds")
        conds = ["(',' || REPLACE(COALESCE(tags, ''), ' ', '') || ',') LIKE ? ESCAPE '\\'",
                 "(expires_at IS NULL OR expires_at = '' OR expires_at >= ?)"]
        like = tag.replace(" ", "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        params: list[Any] = [f"%,{like},%", now]
        who, who_params = self._scope_sql(scope)
        if who:
            conds.append(who)
            params.extend(who_params)
        rows = await self._db.execute_fetchall(
            f"SELECT * FROM insights WHERE {' AND '.join(conds)} ORDER BY created_at DESC LIMIT ?",
            (*params, max(1, int(limit))),
        )
        return [self._row_to_dict(r) for r in rows]

    async def get(self, insight_id: str, *, scope: Any = _FROM_CONTEXT) -> dict[str, Any] | None:
        """Get a single insight by ID (None when *scope* doesn't read it)."""
        await self._ensure_db()
        assert self._db is not None

        who, who_params = self._scope_sql(scope)
        row = await self._db.execute_fetchall(
            "SELECT * FROM insights WHERE id = ?" + (f" AND {who}" if who else ""),
            (insight_id, *who_params),
        )
        return self._row_to_dict(row[0]) if row else None

    async def update(self, insight_id: str, **fields: Any) -> bool:
        """Update an existing insight."""
        await self._ensure_db()
        assert self._db is not None

        allowed = {
            "content", "category", "importance", "tags", "entity_key", "expires_at",
            "why", "how_to_apply", "polarity", "source_file", "source_section",
        }
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return False

        updates["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [insight_id]

        cursor = await self._db.execute(
            f"UPDATE insights SET {set_clause} WHERE id = ?", values,
        )
        await self._db.commit()
        return (cursor.rowcount or 0) > 0

    async def delete(self, insight_id: str) -> bool:
        """Delete an insight by ID."""
        await self._ensure_db()
        assert self._db is not None

        cursor = await self._db.execute(
            "DELETE FROM insights WHERE id = ?", (insight_id,),
        )
        await self._db.commit()
        return (cursor.rowcount or 0) > 0

    async def delete_member(self, creator: str) -> int:
        """Delete every insight shared-agent member *creator* made (a public
        page's visitor who is gone); the owner's own and other members' stay.
        Returns how many went."""
        from captain_claw import learning_scope

        uid = str(creator or "")
        if not learning_scope.is_member_creator(uid):
            return 0  # never the owner's, nor the unattributed
        await self._ensure_db()
        assert self._db is not None
        cursor = await self._db.execute("DELETE FROM insights WHERE creator = ?", (uid,))
        await self._db.commit()
        return cursor.rowcount or 0

    async def clear_all(self) -> int:
        """Delete ALL insights.  Returns the number of rows removed."""
        await self._ensure_db()
        assert self._db is not None

        cursor = await self._db.execute("DELETE FROM insights")
        await self._db.commit()
        return cursor.rowcount or 0

    # ── dedup helpers ────────────────────────────────────────────────

    async def find_similar(
        self,
        text: str,
        *,
        limit: int = 1,
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """Insights that state the same fact as *text*, best match first:
        FTS finds candidates by *text*'s search words, ``retrieval.same_fact``
        decides ("within 14 days" and "within 30 days" stay two). Only among
        what *scope* reads."""
        from captain_claw import retrieval

        await self._ensure_db()
        assert self._db is not None

        terms = retrieval.query_terms(retrieval.uncontract(text), max_terms=32)
        if not terms:
            return []
        who, who_params = self._scope_sql(scope, "i.creator")
        who_and = f"AND {who}" if who else ""
        try:
            rows = await self._db.execute_fetchall(
                f"""SELECT i.*, bm25(insights_fts) AS rank
                   FROM insights_fts JOIN insights i ON i.rowid = insights_fts.rowid
                   WHERE insights_fts MATCH ? {who_and}
                   ORDER BY rank LIMIT 20""",
                ("{content} : (" + retrieval.fts_match(terms) + ")", *who_params),
            )
        except Exception as exc:
            log.debug("Insight similarity query failed", error=str(exc))
            return []

        found = [item for item in map(self._row_to_dict, rows)
                 if retrieval.same_fact(text, item.get("content") or "")]
        return found[:limit]

    async def find_exact(self, text: str, *, scope: Any = _FROM_CONTEXT) -> dict[str, Any] | None:
        """An insight with the same content, ignoring case and whitespace,
        among what *scope* reads."""
        await self._ensure_db()
        assert self._db is not None

        norm = _norm_content(text)
        if not norm:
            return None
        who, who_params = self._scope_sql(scope)
        rows = await self._db.execute_fetchall(
            "SELECT * FROM insights WHERE cc_norm(content) = ?" + (f" AND {who}" if who else "")
            + " LIMIT 1", (norm, *who_params),
        )
        return self._row_to_dict(rows[0]) if rows else None

    async def _fill_source(
        self, stored: dict[str, Any], source_file: str | None, source_section: str | None,
    ) -> None:
        """A deduped repeat that knows the file *stored* lacks gives it that
        file and section; a file the stored insight already has stays."""
        source_file = _source_text(source_file, 500)
        if source_file and not stored.get("source_file"):
            await self.update(stored["id"], source_file=source_file,
                              source_section=_source_text(source_section, 200))
            log.debug("Insight source filled from a repeat", id=stored["id"])

    async def find_by_entity_key(self, entity_key: str, *, scope: Any = _FROM_CONTEXT) -> dict[str, Any] | None:
        """Exact match on entity_key, among what *scope* reads."""
        await self._ensure_db()
        assert self._db is not None

        who, who_params = self._scope_sql(scope)
        rows = await self._db.execute_fetchall(
            "SELECT * FROM insights WHERE entity_key = ?" + (f" AND {who}" if who else "") + " LIMIT 1",
            (entity_key, *who_params),
        )
        return self._row_to_dict(rows[0]) if rows else None

    async def _own_by_entity_key(self, entity_key: str, creator: str) -> dict[str, Any] | None:
        """The insight with *entity_key* that *creator* may replace: the
        owner's (or a legacy one) for the owner, a member's own for a member."""
        from captain_claw import learning_scope

        assert self._db is not None
        own, own_params = learning_scope.own_sql(creator) if self._has_creator else ("", [])
        rows = await self._db.execute_fetchall(
            "SELECT * FROM insights WHERE entity_key = ?" + (f" AND {own}" if own else "") + " LIMIT 1",
            (entity_key, *own_params),
        )
        return self._row_to_dict(rows[0]) if rows else None

    def _owns(self, item: dict[str, Any], creator: str) -> bool:
        """Whether *creator* may change *item* (fill in its source)."""
        from captain_claw import learning_scope

        if not self._has_creator:
            return True
        stamp = item.get("creator")
        if creator == learning_scope.OWNER:
            return not learning_scope.is_member_creator(stamp)
        return stamp == creator

    def _scope_sql(self, scope: Any, col: str = "creator") -> tuple[str, list[Any]]:
        """The creator condition for *scope* (none on a table without stamps)."""
        from captain_claw import learning_scope

        if not self._has_creator:
            return "", []
        return learning_scope.sql(_resolve_scope(scope), col)

    # ── context / maintenance ────────────────────────────────────────

    async def get_for_context(
        self,
        query: str | None = None,
        *,
        limit: int = 8,
        project_id: str = "",
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """Retrieve insights for context injection.

        If *project_id* is given, returns project-scoped insights merged with
        global insights (project_id='').  If *query* is given, does FTS search;
        otherwise returns top by importance + recency. *scope*: who reads.
        """
        scope = _resolve_scope(scope)
        if query:
            results = await self.search(query, limit=limit, scope=scope)
            if project_id:
                # Filter to project + global insights.
                return [r for r in results if r.get("project_id", "") in ("", project_id)]
            return results

        await self._ensure_db()
        assert self._db is not None

        now = datetime.now(UTC).isoformat(timespec="seconds")
        live = "(expires_at IS NULL OR expires_at = '' OR expires_at >= ?)"
        who, who_params = self._scope_sql(scope)
        if who:
            live = f"{live} AND {who}"
        if project_id:
            rows = await self._db.execute_fetchall(
                f"""SELECT * FROM insights
                   WHERE project_id IN ('', ?) AND {live}
                   ORDER BY importance DESC, created_at DESC LIMIT ?""",
                (project_id, now, *who_params, limit),
            )
        else:
            rows = await self._db.execute_fetchall(
                f"SELECT * FROM insights WHERE {live} ORDER BY importance DESC, created_at DESC LIMIT ?",
                (now, *who_params, limit),
            )
        return [self._row_to_dict(r) for r in rows]

    async def relevant_for_context(
        self,
        query: str,
        *,
        limit: int = 8,
        core: int = 3,
        project_id: str = "",
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """Insights for one turn (among what *scope* reads). Always: the *core* most important ones and
        every behaviour rule (feedback, preference) of importance 8+ — rules
        apply whatever is asked. Then those the turn's words match (content,
        tags, and a rule's why / how-to-apply), ranked by bm25 weighted by
        importance: two matched words, the only word asked, or one rare word.
        Expired insights never show. Nothing else — the prompt carries what is
        relevant, not a fixed top list."""
        from captain_claw import retrieval

        await self._ensure_db()
        assert self._db is not None
        now = datetime.now(UTC).isoformat(timespec="seconds")
        where = ["(expires_at IS NULL OR expires_at = '' OR expires_at >= ?)"]
        params: list[Any] = [now]
        if project_id:
            where.append("project_id IN ('', ?)")
            params.append(project_id)
        who, who_params = self._scope_sql(scope)
        if who:
            where.append(who)
            params.extend(who_params)
        live = " AND ".join(where)
        top = await self._db.execute_fetchall(
            f"SELECT * FROM insights WHERE {live} ORDER BY importance DESC, created_at DESC LIMIT ?",
            (*params, max(0, min(core, limit))),
        )
        rules = await self._db.execute_fetchall(
            f"SELECT * FROM insights WHERE {live} AND importance >= 8"
            " AND category IN ('feedback', 'preference') ORDER BY importance DESC, created_at DESC LIMIT ?",
            (*params, limit),
        )
        picked: list[dict[str, Any]] = []
        for row in [*top, *rules]:
            item = self._row_to_dict(row)
            if item["id"] not in {p["id"] for p in picked} and len(picked) < limit:
                picked.append(item)
        terms = retrieval.query_terms(query, max_terms=12)
        if not terms or len(picked) >= limit:
            return picked
        have = {p["id"] for p in picked}
        match = "{content tags why how_to_apply} : (" + retrieval.fts_match(terms) + ")"
        live_i = (live.replace("expires_at", "i.expires_at").replace("project_id", "i.project_id")
                  .replace("creator", "i.creator"))
        try:
            rows = await self._db.execute_fetchall(
                f"""SELECT i.*, bm25(insights_fts) AS rank
                    FROM insights_fts JOIN insights i ON i.rowid = insights_fts.rowid
                    WHERE insights_fts MATCH ? AND {live_i}
                    ORDER BY rank LIMIT 40""",
                (match, *params),
            )
            total = (await self._db.execute_fetchall("SELECT COUNT(*) FROM insights"))[0][0]
        except Exception as exc:
            log.debug("Insight relevance query failed", error=str(exc))
            return picked
        rare_cap = max(1, int(total * 0.02))
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = self._row_to_dict(row)
            if item["id"] in have:
                continue
            hits = retrieval.matched_terms(
                terms, item.get("content", ""), item.get("tags", ""),
                item.get("why", ""), item.get("how_to_apply", ""),
            )
            if not (len(hits) >= 2 or (len(terms) == 1 and hits)
                    or (len(hits) == 1 and await self._term_rows(hits[0]) <= rare_cap)):
                continue
            importance = int(item.get("importance") or 5)
            relevance = retrieval.bm25_relevance(item.get("rank", 0.0))
            scored.append((relevance * (0.5 + importance / 20.0), item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        picked += [item for _score, item in scored[: max(0, limit - len(picked))]]
        return picked

    async def _term_rows(self, term: str) -> int:
        """How many insights hold *term* (by the same prefix FTS matches on)."""
        from captain_claw import retrieval

        assert self._db is not None
        word = retrieval.fold(term)
        try:
            if len(term) >= 4:
                prefix = retrieval.stem(word)
                rows = await self._db.execute_fetchall(
                    "SELECT COALESCE(SUM(doc), 0) FROM insights_fts_vocab WHERE term >= ? AND term < ?",
                    (prefix, prefix + "\uffff"),
                )
            else:
                rows = await self._db.execute_fetchall(
                    "SELECT COALESCE(SUM(doc), 0) FROM insights_fts_vocab WHERE term = ?", (word,))
            return int(rows[0][0] or 0)
        except Exception:
            return 1 << 30

    async def search_in_project(
        self,
        query: str,
        project_id: str,
        *,
        limit: int = 10,
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """Search insights scoped to a specific project + global."""
        results = await self.search(query, limit=limit * 2, scope=scope)
        filtered = [
            r for r in results
            if r.get("project_id", "") in ("", project_id)
        ]
        return filtered[:limit]

    async def list_project_insights(
        self,
        project_id: str,
        *,
        limit: int = 20,
        category: str | None = None,
        scope: Any = _FROM_CONTEXT,
    ) -> list[dict[str, Any]]:
        """List insights belonging to a specific project."""
        await self._ensure_db()
        assert self._db is not None

        conds, params = ["project_id = ?"], [project_id]
        if category:
            conds.append("category = ?")
            params.append(category.lower().strip())
        who, who_params = self._scope_sql(scope)
        if who:
            conds.append(who)
            params.extend(who_params)
        rows = await self._db.execute_fetchall(
            f"""SELECT * FROM insights
               WHERE {" AND ".join(conds)}
               ORDER BY importance DESC, created_at DESC LIMIT ?""",
            (*params, limit),
        )
        return [self._row_to_dict(r) for r in rows]

    async def prune_expired(self) -> int:
        """Delete insights whose expires_at is in the past."""
        await self._ensure_db()
        assert self._db is not None

        now = datetime.now(UTC).isoformat(timespec="seconds")
        cursor = await self._db.execute(
            "DELETE FROM insights WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now,),
        )
        await self._db.commit()
        deleted = cursor.rowcount or 0
        if deleted:
            log.info("Pruned expired insights", count=deleted)
        return deleted

    # ── export / import ──────────────────────────────────────────────

    async def export_all(
        self,
        *,
        min_importance: int = 0,
        include_expired: bool = False,
        scope: Any = None,
    ) -> list[dict[str, Any]]:
        """Dump all insights as plain dicts for cross-machine transfer.

        ``min_importance`` filters out low-value rows (use 7+ for dev→prod).
        ``include_expired`` keeps rows whose ``expires_at`` is in the past.
        Every row carries its ``creator``, so an import keeps members' apart.
        """
        await self._ensure_db()
        assert self._db is not None

        who, who_params = self._scope_sql(scope)
        rows = await self._db.execute_fetchall(
            "SELECT * FROM insights WHERE importance >= ?" + (f" AND {who}" if who else "")
            + " ORDER BY importance DESC, created_at DESC",
            (int(min_importance), *who_params),
        )
        items = [self._row_to_dict(r) for r in rows]
        if include_expired:
            return items
        now = datetime.now(UTC).isoformat(timespec="seconds")
        return [i for i in items if not i.get("expires_at") or i["expires_at"] > now]

    async def import_items(
        self,
        items: list[dict[str, Any]],
        *,
        min_importance: int = 0,
        source_label: str = "imported",
        stage_conflicts: bool = False,
    ) -> dict[str, int]:
        """Merge externally-supplied insights into this database.

        By default reuses ``add()`` so the entity_key + FTS dedup logic silently
        drops near-duplicates. When ``stage_conflicts=True``, incoming items in
        ``CONFLICT_STAGED_CATEGORIES`` (decision/preference/workflow) that would
        hit a dedup conflict are routed to the ``insights_pending`` queue
        instead of being dropped, so a human can review and approve/reject each.

        Adds an ``imported-from:<source_label>`` tag for traceability and rewrites
        ``source_session`` so origin can be queried later.

        Returns counters: stored, deduped, staged, skipped_low_importance,
        skipped_expired, skipped_invalid.
        """
        await self._ensure_db()
        assert self._db is not None

        stats = {
            "stored": 0,
            "deduped": 0,
            "staged": 0,
            "skipped_low_importance": 0,
            "skipped_expired": 0,
            "skipped_invalid": 0,
        }
        now_iso = datetime.now(UTC).isoformat(timespec="seconds")

        for item in items:
            if not isinstance(item, dict) or not item.get("content"):
                stats["skipped_invalid"] += 1
                continue
            importance = int(item.get("importance", 5))
            if importance < min_importance:
                stats["skipped_low_importance"] += 1
                continue
            expires_at = item.get("expires_at") or None
            if expires_at and expires_at <= now_iso:
                stats["skipped_expired"] += 1
                continue

            existing_tags = (item.get("tags") or "").strip()
            import_tag = f"imported-from:{source_label}"
            tags = f"{existing_tags},{import_tag}" if existing_tags else import_tag

            original_session = item.get("source_session") or ""
            new_session = (
                f"imported:{source_label}:{original_session}"
                if original_session
                else f"imported:{source_label}"
            )

            content = str(item["content"]).strip()
            category = str(item.get("category", "fact")).strip().lower()
            if category not in VALID_CATEGORIES:
                category = "fact"
            entity_key = item.get("entity_key") or None

            # Stage-conflicts path: for sensitive categories, detect a
            # conflict BEFORE calling add(), and route to the pending queue.
            if stage_conflicts and category in CONFLICT_STAGED_CATEGORIES:
                conflict: dict[str, Any] | None = None
                reason: str | None = None
                if entity_key:
                    existing = await self.find_by_entity_key(entity_key)
                    if existing and existing.get("content", "").strip() != content:
                        conflict = existing
                        reason = "entity_key collision"
                if conflict is None:
                    similar = await self.find_similar(content, limit=1)
                    if similar and similar[0].get("content", "").strip() != content:
                        conflict = similar[0]
                        reason = "fts similarity"

                if conflict is not None:
                    pending_id = await self._stage_pending(
                        content=content,
                        category=category,
                        entity_key=entity_key,
                        importance=importance,
                        source_tool=item.get("source_tool") or "memory_import",
                        source_session=new_session,
                        tags=tags,
                        expires_at=expires_at,
                        source_label=source_label,
                        conflict_reason=reason or "conflict",
                        conflicts_with=conflict.get("id"),
                        conflict_snapshot=conflict,
                    )
                    if pending_id:
                        stats["staged"] += 1
                        continue

            insight_id = await self.add(
                content=content,
                category=category,
                entity_key=entity_key,
                importance=importance,
                source_tool=item.get("source_tool") or "memory_import",
                source_session=new_session,
                tags=tags,
                expires_at=expires_at,
                source_file=item.get("source_file") or None,
                source_section=item.get("source_section") or None,
                creator=_imported_creator(item),
            )
            if insight_id:
                stats["stored"] += 1
            else:
                stats["deduped"] += 1

        return stats

    # ── pending-review queue (staged conflicts) ──────────────────────

    async def _stage_pending(
        self,
        *,
        content: str,
        category: str,
        entity_key: str | None,
        importance: int,
        source_tool: str | None,
        source_session: str | None,
        tags: str | None,
        expires_at: str | None,
        source_label: str,
        conflict_reason: str,
        conflicts_with: str | None,
        conflict_snapshot: dict[str, Any] | None,
    ) -> str:
        """Insert a row into ``insights_pending``. Internal — called by ``import_items``."""
        assert self._db is not None

        now = datetime.now(UTC).isoformat(timespec="seconds")
        pending_id = "pend_" + uuid.uuid4().hex[:10]
        snapshot_json = json.dumps(conflict_snapshot, default=str) if conflict_snapshot else None

        await self._db.execute(
            """INSERT INTO insights_pending
               (id, content, category, entity_key, importance, source_tool,
                source_session, created_at, expires_at, tags, source_label,
                conflict_reason, conflicts_with, conflict_snapshot)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pending_id, content, category, entity_key, importance,
                source_tool, source_session, now, expires_at, tags,
                source_label, conflict_reason, conflicts_with, snapshot_json,
            ),
        )
        await self._db.commit()
        log.info(
            "Insight staged for review",
            id=pending_id,
            category=category,
            source=source_label,
            reason=conflict_reason,
            conflicts_with=conflicts_with,
        )
        return pending_id

    async def list_pending(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List staged conflicts waiting for human review, newest-first."""
        await self._ensure_db()
        assert self._db is not None

        if category:
            rows = await self._db.execute_fetchall(
                "SELECT * FROM insights_pending WHERE category = ? ORDER BY created_at DESC LIMIT ?",
                (category.lower().strip(), limit),
            )
        else:
            rows = await self._db.execute_fetchall(
                "SELECT * FROM insights_pending ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
        return [self._pending_row_to_dict(r) for r in rows]

    async def count_pending(self) -> int:
        """Total pending-review count."""
        await self._ensure_db()
        assert self._db is not None

        rows = await self._db.execute_fetchall("SELECT COUNT(*) FROM insights_pending")
        return rows[0][0] if rows else 0

    async def get_pending(self, pending_id: str) -> dict[str, Any] | None:
        """Fetch a single pending insight by id."""
        await self._ensure_db()
        assert self._db is not None

        rows = await self._db.execute_fetchall(
            "SELECT * FROM insights_pending WHERE id = ?", (pending_id,),
        )
        return self._pending_row_to_dict(rows[0]) if rows else None

    async def approve_pending(
        self,
        pending_id: str,
        *,
        supersede: bool = True,
    ) -> dict[str, Any] | None:
        """Promote a pending insight into the live ``insights`` table.

        If ``supersede`` is True and the pending row was staged because of an
        entity_key or FTS conflict, the existing conflicting insight is deleted
        first so the approved value replaces it. Returns the new live insight
        dict, or None if the pending id wasn't found.
        """
        await self._ensure_db()
        assert self._db is not None

        pending = await self.get_pending(pending_id)
        if not pending:
            return None

        # Delete the conflict victim if asked.
        if supersede and pending.get("conflicts_with"):
            try:
                await self.delete(pending["conflicts_with"])
            except Exception as exc:
                log.warning("Failed to delete superseded insight", error=str(exc))

        # Insert into the live table — bypass add() dedup because we've
        # already made the human-reviewed decision.
        now = datetime.now(UTC).isoformat(timespec="seconds")
        insight_id = uuid.uuid4().hex[:12]
        await self._db.execute(
            """INSERT INTO insights
               (id, content, category, entity_key, importance, source_tool,
                source_session, created_at, updated_at, expires_at, tags,
                source_message_id, supersedes_id, creator)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                insight_id,
                pending["content"],
                pending["category"],
                pending.get("entity_key"),
                int(pending.get("importance", 5)),
                pending.get("source_tool"),
                pending.get("source_session"),
                now, now,
                pending.get("expires_at"),
                pending.get("tags"),
                None,
                pending.get("conflicts_with") if supersede else None,
                # An import's provenance is unknown: kept from members (learning_scope).
                "?",
            ),
        )
        await self._db.execute(
            "DELETE FROM insights_pending WHERE id = ?", (pending_id,),
        )
        await self._db.commit()
        log.info(
            "Pending insight approved",
            pending_id=pending_id,
            new_id=insight_id,
            superseded=pending.get("conflicts_with") if supersede else None,
        )
        return await self.get(insight_id, scope=None)

    async def reject_pending(self, pending_id: str) -> bool:
        """Drop a staged conflict without promoting it. Returns True if found."""
        await self._ensure_db()
        assert self._db is not None

        cursor = await self._db.execute(
            "DELETE FROM insights_pending WHERE id = ?", (pending_id,),
        )
        await self._db.commit()
        found = (cursor.rowcount or 0) > 0
        if found:
            log.info("Pending insight rejected", pending_id=pending_id)
        return found

    async def clear_pending(self) -> int:
        """Delete every staged conflict. Returns number deleted."""
        await self._ensure_db()
        assert self._db is not None

        cursor = await self._db.execute("DELETE FROM insights_pending")
        await self._db.commit()
        return cursor.rowcount or 0

    @staticmethod
    def _pending_row_to_dict(row: Any) -> dict[str, Any]:
        """Convert an insights_pending row to a plain dict."""
        cols = [
            "id", "content", "category", "entity_key", "importance",
            "source_tool", "source_session", "created_at", "expires_at",
            "tags", "source_label", "conflict_reason", "conflicts_with",
            "conflict_snapshot",
        ]
        d: dict[str, Any] = {}
        for i, col in enumerate(cols):
            if i < len(row):
                d[col] = row[i]
        # Parse the snapshot JSON back to a dict for convenient UI rendering.
        snap = d.get("conflict_snapshot")
        if isinstance(snap, str) and snap:
            try:
                d["conflict_snapshot"] = json.loads(snap)
            except Exception:
                d["conflict_snapshot"] = None
        return d

    async def count(self, *, scope: Any = _FROM_CONTEXT) -> int:
        """How many insights *scope* reads."""
        await self._ensure_db()
        assert self._db is not None

        who, who_params = self._scope_sql(scope)
        rows = await self._db.execute_fetchall(
            "SELECT COUNT(*) FROM insights" + (f" WHERE {who}" if who else ""), tuple(who_params))
        return rows[0][0] if rows else 0

    # ── internal ─────────────────────────────────────────────────────

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        """Convert an aiosqlite Row to a plain dict."""
        cols = [
            "id", "content", "category", "entity_key", "importance",
            "source_tool", "source_session", "created_at", "updated_at",
            "expires_at", "tags", "source_message_id", "supersedes_id",
            "project_id", "why", "how_to_apply", "polarity",
            "source_file", "source_section",
        ]
        if self._has_creator:
            cols.append("creator")
        d: dict[str, Any] = {}
        for i, col in enumerate(cols):
            if i < len(row):
                d[col] = row[i]
        # rank column may be appended by FTS joins.
        if len(row) > len(cols):
            d["rank"] = row[len(cols)]
        if not self._has_creator:
            d["creator"] = ""          # a serving template's: its owner's
        return d


def _imported_creator(item: dict[str, Any]) -> str:
    """Whose an imported insight is: the export's stamp when it has one (a
    member's stays theirs), else unattributed — kept from members."""
    stamp = item.get("creator")
    if isinstance(stamp, str) and stamp != "?":
        return stamp
    return "?"


class TemplateInsights(InsightsManager):
    """A serving template's insights (serving.py): read-only, never created,
    migrated or written — the user's own insights live in their home."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._db = None
        self._has_creator = False

    async def _ensure_db(self) -> None:
        if self._db is not None:
            return
        from captain_claw import serving

        self._db = await aiosqlite.connect(serving.read_only_uri(self.db_path), uri=True)
        await self._db.create_function("cc_norm", 1, _norm_content, deterministic=True)
        try:
            cols = await self._db.execute_fetchall("PRAGMA table_info(insights)")
            self._has_creator = any(str(c[1]) == "creator" for c in cols)
        except Exception:
            self._has_creator = False


# ── Singleton ────────────────────────────────────────────────────────

_manager: InsightsManager | None = None
_session_managers: dict[str, InsightsManager] = {}
_template_manager: TemplateInsights | None = None


def get_template_insights_manager() -> TemplateInsights | None:
    """The template's insights while serving, if it ships any; else None."""
    global _template_manager
    from captain_claw import serving

    if not serving.active():
        return None
    if _template_manager is None:
        path = serving.agent_file("insights.db")
        if not path.is_file():
            return None
        _template_manager = TemplateInsights(path)
    return _template_manager


def get_insights_manager() -> InsightsManager:
    """Return the global insights manager."""
    global _manager
    if _manager is None:
        _manager = InsightsManager()
    return _manager


async def import_pending(manager: InsightsManager | None = None, path: Path | None = None) -> int:
    """Add the facts Flight Deck left for this agent while it was off (an
    owner's setup, before setups gave facts as lessons — lessons.py),
    deduplicated as any other insight, and drop the file. How many were new."""
    path = path or Path("~/.captain-claw/pending-insights.json").expanduser()
    if not path.is_file():
        return 0
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("Pending insights unreadable, dropped", path=str(path))
        items = []
    mgr = manager or get_insights_manager()
    added = 0
    for item in items if isinstance(items, list) else []:
        content = str((item or {}).get("content") or "").strip() if isinstance(item, dict) else ""
        if not content:
            continue
        try:
            if await mgr.add(content=content, category=str(item.get("category") or "fact"),
                             importance=int(item.get("importance") or 5), source_tool="owner_setup",
                             tags=str(item.get("tags") or "") or None,
                             source_file=item.get("source_file") or None,
                             source_section=item.get("source_section") or None):
                added += 1
        except Exception as exc:
            log.warning("Pending insight not added", error=str(exc))
    path.unlink(missing_ok=True)
    log.info("Pending insights added", added=added, of=len(items) if isinstance(items, list) else 0)
    return added


def get_session_insights_manager(session_id: str) -> InsightsManager:
    """Return a per-session insights manager (for public computer mode)."""
    if session_id not in _session_managers:
        cfg = get_config()
        base = Path(cfg.insights.db_path).expanduser().parent
        session_db = base / "insights_sessions" / f"insights_{session_id}.db"
        _session_managers[session_id] = InsightsManager(db_path=session_db)
    return _session_managers[session_id]


# ── Extraction ───────────────────────────────────────────────────────

# Track extraction state per agent (set as attributes on the agent object).
_ATTR_LAST_MSG_IDX = "_insights_last_extraction_msg_idx"
_ATTR_LAST_TIME = "_insights_last_extraction_time"
_ATTR_RUNNING = "_insights_extraction_running"


def _known_insight_line(item: dict[str, Any]) -> str:
    """One "Known insights" line for the extractor. The entity_key is shown so
    the model can correct a known insight in place — the same key makes add()
    supersede the old row instead of storing a rival beside it."""
    key = item.get("entity_key")
    return f"- [{item.get('category')}]" + (f" [{key}]" if key else "") + f" {item.get('content')}"


async def extract_insights(
    agent: Agent,
    *,
    trigger: str = "periodic",
    tool_context: str | None = None,
) -> list[dict[str, Any]]:
    """Extract new insights from recent conversation context via LLM.

    What is learned belongs to whoever the conversation is: a shared-agent
    member's session makes that member's insights (only they and the owner
    see them), the owner's makes the owner's. The extractor is shown only
    the insights that person reads. A conversation whose person can't be
    told (an unverified member, a lost speaker context) teaches nothing."""
    from captain_claw import learning_scope
    from captain_claw.llm import LLMResponse, Message
    from captain_claw.session import get_session_manager

    cfg = get_config()
    creator = learning_scope.creator_for(agent)
    if creator is None:
        log.info("Insight extraction skipped: whose conversation it is can't be told")
        setattr(agent, _ATTR_LAST_TIME, time.time())
        setattr(agent, _ATTR_RUNNING, False)
        return []
    read_scope = learning_scope.OWNER if creator == learning_scope.OWNER else creator

    # Use session-specific manager in public mode.
    if cfg.web.public_run and agent.session:
        mgr = get_session_insights_manager(str(agent.session.id))
    else:
        mgr = get_insights_manager()

    # Emit to monitor/activity.
    _emit = getattr(agent, "_emit_thinking", None)
    trigger_label = trigger or "periodic"
    if callable(_emit):
        _emit(f"💡 Insight extraction started (trigger: {trigger_label})", tool="insights", phase="tool")
    log.info("Insight extraction started", trigger=trigger_label)

    # 1. Gather recent session messages.
    recent_text = ""
    if agent.session and agent.session.messages:
        # PR D: members' private data never feeds shared insights.
        from captain_claw import member_privacy
        msgs = member_privacy.learnable(agent.session.messages)[-15:]
        lines: list[str] = []
        for m in msgs:
            role = m.get("role", "unknown")
            content = str(m.get("content", ""))[:500]
            lines.append(f"[{role}] {content}")
        recent_text = "\n".join(lines)

    # 2. Tool context (e.g., email body).
    tool_section = ""
    if tool_context:
        tool_section = f"\nTool output to analyze:\n{tool_context[:3000]}\n"

    # 3. Load recent insights for dedup context — only those this person reads.
    existing = await mgr.list_recent(limit=20, scope=read_scope)
    existing_text = ""
    if existing:
        existing_text = "\n".join(_known_insight_line(i) for i in existing)

    # 4. Build LLM messages.
    system_prompt = agent.instructions.load("insight_extraction_system_prompt.md")
    user_prompt = agent.instructions.render(
        "insight_extraction_user_prompt.md",
        recent_messages=recent_text or "(No recent messages.)",
        tool_output_section=tool_section,
        existing_insights=existing_text or "(No existing insights.)",
    )

    messages = [
        Message(role="system", content=system_prompt),
        Message(role="user", content=user_prompt),
    ]

    # 5. Call LLM.
    max_tokens = min(1000, int(cfg.model.max_tokens))
    t0 = time.monotonic()

    response: LLMResponse = await agent._complete_with_guards(
        messages=messages,
        tools=None,
        interaction_label="insight_extraction",
        max_tokens=max_tokens,
    )

    latency_ms = int((time.monotonic() - t0) * 1000)
    raw = (response.content or "").strip()
    usage = response.usage or {}

    # 6. Parse JSON response.
    new_insights: list[dict[str, Any]] = []
    try:
        # Handle markdown code fences and trailing commentary.
        text = raw.strip()
        if text.startswith("```"):
            text = "\n".join(text.split("\n")[1:])
        # Find closing fence — anything after it is LLM commentary, not JSON.
        fence_idx = text.find("\n```")
        if fence_idx != -1:
            text = text[:fence_idx]
        parsed = json.loads(text.strip())
        if isinstance(parsed, list):
            new_insights = parsed
    except (json.JSONDecodeError, ValueError) as exc:
        log.warning("Failed to parse insight extraction response", error=str(exc), raw=raw[:200])

    # 7. Store each insight (dedup happens inside add()).
    stored: list[dict[str, Any]] = []
    session_id = agent.session.id if agent.session else None
    source = trigger if trigger != "periodic" else None

    # Process of Thoughts: find the most recent user message_id for provenance.
    source_message_id: str | None = None
    if agent.session and agent.session.messages:
        for m in reversed(agent.session.messages):
            if m.get("role") == "user" and m.get("message_id"):
                source_message_id = m["message_id"]
                break

    for item in new_insights[:5]:  # Cap at 5.
        if not isinstance(item, dict) or not item.get("content"):
            continue
        source_file = seen_source(item.get("source"), recent_text, tool_context or "")
        insight_id = await mgr.add(
            content=str(item["content"]).strip(),
            category=str(item.get("category", "fact")).strip(),
            entity_key=item.get("entity_key") or None,
            importance=int(item.get("importance", 5)),
            source_tool=source,
            source_session=session_id,
            tags=item.get("tags") or None,
            expires_at=item.get("expires_at") or None,
            source_message_id=source_message_id,
            why=(item.get("why") or None),
            how_to_apply=(item.get("how_to_apply") or None),
            polarity=(item.get("polarity") or None),
            source_file=source_file,
            source_section=_source_text(item.get("source_section"), 200) if source_file else None,
            creator=creator,
        )
        if insight_id:
            stored.append(item)

    # 8. Log usage.
    try:
        sm = get_session_manager()
        await sm.record_llm_usage(
            session_id=session_id,
            interaction="insight_extraction",
            provider=str(getattr(agent.provider, "provider", "") or getattr(agent.provider, "provider_name", "") or ""),
            model=str(getattr(agent.provider, "model", "") or ""),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
            cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
            max_tokens=max_tokens,
            latency_ms=latency_ms,
            task_name="insight_extraction",
            byok=bool(getattr(agent, "_byok_active", False)),
        )
    except Exception as exc:
        log.warning("Failed to record insight extraction LLM usage", error=str(exc))

    # 9. Prune expired insights opportunistically.
    try:
        await mgr.prune_expired()
    except Exception:
        pass

    log.info(
        "Insight extraction completed",
        trigger=trigger_label,
        extracted=len(new_insights),
        stored=len(stored),
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )

    # Emit completion to monitor/activity.
    if callable(_emit):
        if stored:
            previews = "; ".join(s.get("content", "")[:60] for s in stored[:3])
            _emit(f"💡 {len(stored)} insight(s) stored: {previews}", tool="insights", phase="tool")
        else:
            _emit("💡 Insight extraction done — nothing new to store", tool="insights", phase="tool")

    # Sister session hook — check if any insights involve approaching deadlines.
    # Never from a member's insights: a proactive task is the owner's work.
    if stored and creator == learning_scope.OWNER:
        try:
            from captain_claw.sister_session import on_insights_stored
            await on_insights_stored(agent, stored)
        except Exception as exc:
            log.debug("Sister session hook failed (non-fatal)", error=str(exc))

        # Brain Graph live update — broadcast new insight nodes.
        try:
            from captain_claw.web.rest_brain_graph import broadcast_graph_nodes
            broadcast_graph_nodes(agent, stored, node_type="insight")
        except Exception:
            pass  # non-fatal

    # Update tracking state.
    if agent.session:
        setattr(agent, _ATTR_LAST_MSG_IDX,
                sum(1 for m in agent.session.messages if m.get("role") == "user"))
    setattr(agent, _ATTR_LAST_TIME, time.time())
    setattr(agent, _ATTR_RUNNING, False)

    return stored


# ── Trigger ──────────────────────────────────────────────────────────

def _message_text(message: dict[str, Any]) -> str:
    """A chat message's words (plain text or content blocks)."""
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return str(content or "")


async def maybe_extract_insights(
    agent: Agent,
    *,
    trigger: str = "periodic",
    tool_context: str | None = None,
) -> list[dict[str, Any]] | None:
    """Conditionally trigger insight extraction.  Non-blocking-safe."""
    try:
        cfg = get_config()
        if not cfg.insights.enabled or not cfg.insights.auto_extract:
            return None

        # Guard: only one extraction at a time.
        if getattr(agent, _ATTR_RUNNING, False):
            return None
        setattr(agent, _ATTR_RUNNING, True)

        # Cooldown check.
        last_time = getattr(agent, _ATTR_LAST_TIME, 0.0)
        cooldown = cfg.insights.extraction_cooldown_seconds or _DEFAULT_COOLDOWN_SECONDS
        if time.time() - last_time < cooldown:
            setattr(agent, _ATTR_RUNNING, False)
            return None

        if trigger == "periodic":
            # Message count check.
            if not agent.session:
                setattr(agent, _ATTR_RUNNING, False)
                return None
            last_user_count = getattr(agent, _ATTR_LAST_MSG_IDX, 0)
            interval = cfg.insights.extraction_interval_messages or _DEFAULT_INTERVAL_MESSAGES
            user_count = sum(1 for m in agent.session.messages if m.get("role") == "user")
            # With an external memory connected, facts are picked out more
            # often — and right after a message that hands one over ("remember
            # that…", "my daughter…") — so it fills as the person talks.
            cue = False
            try:
                from captain_claw import external_memory_client

                every = external_memory_client.capture_every()
                if every:
                    interval = min(interval, every)
                    last_user = next((m for m in reversed(agent.session.messages) if m.get("role") == "user"), None)
                    cue = bool(last_user) and external_memory_client.remember_cue(_message_text(last_user))
            except Exception:
                pass
            new_messages = user_count - last_user_count
            if new_messages < interval and not (cue and new_messages > 0):
                setattr(agent, _ATTR_RUNNING, False)
                return None

        return await extract_insights(agent, trigger=trigger, tool_context=tool_context)

    except Exception as exc:
        log.warning("Insight extraction failed (non-fatal)", error=str(exc))
        setattr(agent, _ATTR_RUNNING, False)
        return None
