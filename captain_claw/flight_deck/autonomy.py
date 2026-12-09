"""Autonomous Work — the closed-loop substrate (see docs/autonomous-work-plan.md).

This module owns two things, both Flight-Deck-level and per-user:

  * ``AutonomyStore`` — a small SQLite store (sync sqlite3 + lock, mirroring
    ``ConsciousnessStore``) holding the **action ledger** (the goal backlog the
    Arbiter writes to and the page reads from) and the **reliability** table
    (how well each action *kind* has worked, learned over time).
  * ``resolve_config`` — the effective ``AutonomousWorkConfig`` for one user:
    global defaults overlaid with that user's overrides from ``user_settings``,
    with ``autonomy_level`` clamped to the shipped ``max_autonomy_level`` ceiling.

Phase 1 ships the store, the config resolution, and the API surface. Nothing
acts yet: the Arbiter (Topic 1), dispatch (Topic 2), learning (Topic 3) and the
reflection feed (Topic 4) land in later phases and write through here.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from captain_claw.config import get_config

# autonomy_level ladder, weakest → strongest. Used for clamping to the ceiling.
AUTONOMY_LEVELS = ("off", "propose", "act_low_risk", "act")

# Lifecycle of a ledger row.
ACTION_STATUSES = (
    "candidate", "queued", "awaiting_approval", "dispatched",
    "done", "rejected", "expired", "undone",
)

# The ``source`` of a Taskboard next step (taskboard_nextsteps). Not the
# arbiter's work: it never counts toward the arbiter's caps, isn't expired by
# its 48 h TTL (it waits for its task — :data:`TASKBOARD_TTL_DAYS` at most),
# and an Approve or Reject of one teaches Autonomous Work nothing.
TASKBOARD_SOURCE = "taskboard"
TASKBOARD_TTL_DAYS = 7


def _norm_user(user_id: str | None) -> str:
    """Empty (auth disabled / internal) → 'local', matching consciousness."""
    return (user_id or "").strip() or "local"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _status_changed(user_id: str) -> None:
    """One of this user's actions was added or changed status: their devices'
    count of proposals waiting may have moved (owner_notify)."""
    try:
        from captain_claw.flight_deck.owner_notify import waiting_may_have_changed
        waiting_may_have_changed(user_id)
    except Exception:  # noqa: BLE001 — a notification never breaks a write
        pass


def _action_done(row: dict[str, Any]) -> None:
    """An action ended: its outcome goes on its user's Line (line.py), and one
    that served a Course goal and didn't fail becomes evidence for it."""
    try:
        from captain_claw.flight_deck import line
        line.soon(line.action_done, dict(row))
    except Exception:  # noqa: BLE001 — the Line never breaks a write
        pass
    if row.get("goal_id") and str(row.get("outcome") or "") != "fail":
        from captain_claw.flight_deck import course

        course.link_quietly(str(row["goal_id"]), "autonomy_action", str(row.get("id") or ""),
                            note=str(row.get("title") or ""), actor="autonomy",
                            owner_id=str(row.get("user_id") or ""))


def _db_path() -> Path:
    base = os.environ.get("FD_DATA_DIR", "").strip()
    if base:
        return Path(base).expanduser().resolve() / "autonomy.db"
    cfg_path = (get_config().autonomous_work.db_path or "~/.captain-claw/autonomy.db")
    return Path(cfg_path).expanduser()


# ── Config resolution (global defaults + per-user overrides) ───────────

def _clamp_level(level: str, ceiling: str) -> str:
    """Clamp an autonomy level to the shipped ceiling (never exceed it)."""
    try:
        want = AUTONOMY_LEVELS.index(level)
    except ValueError:
        want = AUTONOMY_LEVELS.index("propose")
    try:
        cap = AUTONOMY_LEVELS.index(ceiling)
    except ValueError:
        cap = AUTONOMY_LEVELS.index("propose")
    return AUTONOMY_LEVELS[min(want, cap)]


def global_defaults() -> dict[str, Any]:
    """The global ``AutonomousWorkConfig`` as a plain dict."""
    return get_config().autonomous_work.model_dump()


def merge_config(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Overlay a per-user override dict on the global defaults and clamp level.

    Unknown keys in ``overrides`` are ignored so the stored blob can't inject
    junk; only keys present in the config model are honoured.
    """
    base = global_defaults()
    if overrides:
        for k, v in overrides.items():
            if k in base and k != "max_autonomy_level":
                base[k] = v
    base["autonomy_level"] = _clamp_level(
        str(base.get("autonomy_level") or "propose"),
        str(base.get("max_autonomy_level") or "propose"),
    )
    return base


def resolve_config(user_id: str) -> dict[str, Any]:
    """Effective config for ``user_id``: global defaults + their stored overrides.

    Per-user overrides live in the autonomy store's own ``autonomy_config`` table
    (keyed by the normalized user id, ``local`` in standalone). Self-contained —
    no FK to the users table — so it works identically in single-user and
    multi-tenant deployments.
    """
    overrides = get_store().get_overrides(user_id)
    cfg = merge_config(overrides)
    # A WhatsApp number is personal: with auth on only the user's own binding
    # counts — a deck-wide notify_waid would route everyone's nudges to one phone.
    from captain_claw.flight_deck.auth import _fd_auth_enabled
    if _fd_auth_enabled():
        cfg["notify_waid"] = str(overrides.get("notify_waid") or "")
    return cfg


def save_config(user_id: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """Persist a per-user override blob and return the new effective config."""
    # Keep only recognised, non-ceiling keys — the ceiling is server-owned.
    allowed = {k for k in global_defaults() if k != "max_autonomy_level"}
    clean = {k: v for k, v in (overrides or {}).items() if k in allowed}
    get_store().set_overrides(user_id, clean)
    return resolve_config(user_id)


def record_human_feedback(
    user_id: str, action: dict[str, Any], approved: bool,
) -> dict[str, Any] | None:
    """Turn an Approve/Reject into a reliability outcome (Topic 3, human side).

    In propose mode this is the live learning signal: reliability for an action
    ``(kind, domain)`` tracks whether proposals of that shape get *accepted*, so
    the Arbiter stops surfacing kinds the user keeps rejecting. Gated by
    ``learning_enabled`` and ``judge_mode`` (human|both). Best-effort: returns the
    updated reliability row, or None when learning is off for this user.
    """
    if str(action.get("source") or "") == TASKBOARD_SOURCE:
        # A next step the board proposed: the user deciding this task, not a
        # verdict on what the arbiter proposes (rejecting a board draft must
        # not suppress Autonomous Work's own mail.draft).
        return None
    cfg = resolve_config(user_id)
    if not cfg.get("learning_enabled"):
        return None
    if str(cfg.get("judge_mode") or "both") not in ("human", "both"):
        return None
    if str(action.get("kind") or "") == "tool_action":
        # Email (and any human-only) actions never EARN trust: an approval is the
        # user deciding this one time, not a signal to auto-fire the next one. A
        # rejection still counts — it can only lower the weight (suppression).
        from captain_claw.flight_deck import action_catalog
        aid = str((action.get("payload") or {}).get("action_id") or "")
        spec = action_catalog.get_action(aid, user_id)
        if spec and (spec.get("human_only") or action_catalog.is_mail_write(spec)) and approved:
            return None
    kind, domain = reliability_key(action)
    return get_store().record_outcome(
        user_id, kind, domain, bool(approved),
        seed=float(cfg.get("reliability_seed", 0.6)),
    )


def reliability_key(action: dict[str, Any]) -> tuple[str, str]:
    """The (kind, domain) a reliability outcome is recorded under. For tool_action
    we key by the catalog action_id so each concrete action earns trust on its own
    (calendar.hold independent of mail.draft); other kinds key by their domain."""
    kind = str(action.get("kind") or "nudge")
    if kind == "tool_action":
        aid = str((action.get("payload") or {}).get("action_id") or "").strip()
        if aid:
            return kind, aid
    return kind, str(action.get("domain") or "general")


# ── Store ──────────────────────────────────────────────────────────────

class AutonomyStore:
    """SQLite-backed action ledger + reliability. Sync sqlite3 + a lock,
    mirroring ConsciousnessStore."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or _db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._ensure_db()

    def _c(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conn = conn
        return self._conn

    def _ensure_db(self) -> None:
        with self._lock:
            self._c().executescript(
                """
                -- The goal backlog / ledger. One row per autonomous action the
                -- Arbiter considered or took, with full rationale for the audit
                -- trail surfaced on the Autonomous Work page.
                CREATE TABLE IF NOT EXISTS autonomous_actions (
                    id            TEXT PRIMARY KEY,
                    user_id       TEXT NOT NULL,
                    source        TEXT NOT NULL DEFAULT 'heartbeat',  -- reflection|intuition|intention|heartbeat|manual
                    kind          TEXT NOT NULL DEFAULT 'nudge',      -- nudge|run_prompt|basna|materialize_schedule
                    title         TEXT NOT NULL DEFAULT '',
                    rationale     TEXT NOT NULL DEFAULT '',
                    risk          TEXT NOT NULL DEFAULT 'normal',     -- low|normal|high
                    domain        TEXT NOT NULL DEFAULT 'general',
                    score         REAL NOT NULL DEFAULT 0.0,
                    status        TEXT NOT NULL DEFAULT 'candidate',
                    target        TEXT NOT NULL DEFAULT '',           -- agent slug / channel
                    ref_id        TEXT NOT NULL DEFAULT '',           -- linked intention/cron/basna id
                    payload       TEXT NOT NULL DEFAULT '{}',         -- json: kind-specific args
                    outcome       TEXT,                               -- success|fail|NULL
                    outcome_note  TEXT NOT NULL DEFAULT '',
                    created_at    TEXT NOT NULL,
                    dispatched_at TEXT,
                    completed_at  TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_actions_user
                    ON autonomous_actions(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_actions_status
                    ON autonomous_actions(user_id, status);

                -- Learned reliability per (user, action kind, domain). Mirrors
                -- archetype_reliability; weight is Bayesian-shrunk toward seed.
                CREATE TABLE IF NOT EXISTS autonomy_reliability (
                    user_id    TEXT NOT NULL,
                    kind       TEXT NOT NULL,
                    domain     TEXT NOT NULL DEFAULT 'general',
                    successes  INTEGER NOT NULL DEFAULT 0,
                    fails      INTEGER NOT NULL DEFAULT 0,
                    runs       INTEGER NOT NULL DEFAULT 0,
                    weight     REAL NOT NULL DEFAULT 0.6,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, kind, domain)
                );

                -- Per-user config override blob (JSON). Self-owned, no FK, so it
                -- works for the 'local' standalone bucket and real tenants alike.
                CREATE TABLE IF NOT EXISTS autonomy_config (
                    user_id    TEXT PRIMARY KEY,
                    overrides  TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );

                -- Append-only trace of what the loop did: every arbiter pass,
                -- skip reason, dispatch, judge verdict, and error. The page's
                -- live log reads this so nothing is swallowed silently.
                CREATE TABLE IF NOT EXISTS autonomy_log (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id    TEXT NOT NULL,
                    ts         TEXT NOT NULL,
                    level      TEXT NOT NULL DEFAULT 'info',  -- info|warn|error
                    event      TEXT NOT NULL,
                    detail     TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_log_user
                    ON autonomy_log(user_id, id DESC);
                """
            )
            self._c().commit()
            self._migrate()
            self._sweep_mail_trust()

    def _migrate(self) -> None:
        """Columns added after a deck's ledger was created."""
        with self._lock:
            conn = self._c()
            have = {r["name"] for r in conn.execute("PRAGMA table_info(autonomous_actions)")}
            if "goal_id" not in have:
                # Course (docs/course-plan.md): the goal an action serves. It never
                # changes risk, approval, auto-dispatch or caps.
                conn.execute("ALTER TABLE autonomous_actions"
                             " ADD COLUMN goal_id TEXT NOT NULL DEFAULT ''")
                conn.commit()

    def _sweep_mail_trust(self) -> None:
        """Clear any learned trust for built-in email actions (``mail.*``).

        Email actions are always human-approved now, so their trust is never
        learned again; this removes what an older build learned. It runs on EVERY
        start (not once-only): two decks can share this file, and an old-code deck
        may re-learn in the meantime. Idempotent — with nothing to clear it deletes
        and logs nothing. One log row per affected user, all in one transaction.
        Custom email actions aren't swept (resolving them here would recurse into
        ``get_store()``); their rows are inert since a mail-write never auto-fires.
        """
        with self._lock:
            conn = self._c()
            try:
                users = [r["user_id"] for r in conn.execute(
                    "SELECT DISTINCT user_id FROM autonomy_reliability"
                    " WHERE kind = 'tool_action' AND domain LIKE 'mail.%'"
                ).fetchall()]
                if not users:
                    return
                now = _utcnow_iso()
                conn.execute(
                    "DELETE FROM autonomy_reliability"
                    " WHERE kind = 'tool_action' AND domain LIKE 'mail.%'"
                )
                for uid in users:
                    conn.execute(
                        "INSERT INTO autonomy_log (user_id, ts, level, event, detail)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (uid, now, "info", "mail trust reset",
                         "Email actions now always wait for your approval; "
                         "their learned trust was cleared."),
                    )
                conn.commit()
            except Exception:
                conn.rollback()

    # ── live log ───────────────────────────────────────────────────────

    def log(self, user_id: str, event: str, detail: str = "", level: str = "info") -> None:
        """Append one trace line. Best-effort: never raises into the caller."""
        uid = _norm_user(user_id)
        try:
            with self._lock:
                conn = self._c()
                conn.execute(
                    "INSERT INTO autonomy_log (user_id, ts, level, event, detail)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (uid, _utcnow_iso(), level, str(event)[:200], str(detail)[:1000]),
                )
                # Trim to the most recent 500 per user so it can't grow forever.
                conn.execute(
                    "DELETE FROM autonomy_log WHERE user_id = ? AND id NOT IN ("
                    " SELECT id FROM autonomy_log WHERE user_id = ? ORDER BY id DESC LIMIT 500)",
                    (uid, uid),
                )
                conn.commit()
        except Exception:
            pass

    def list_log(self, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        uid = _norm_user(user_id)
        limit = max(1, min(500, limit))
        with self._lock:
            rows = self._c().execute(
                "SELECT id, ts, level, event, detail FROM autonomy_log"
                " WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (uid, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── per-user config overrides ─────────────────────────────────────

    def get_overrides(self, user_id: str) -> dict[str, Any]:
        uid = _norm_user(user_id)
        with self._lock:
            r = self._c().execute(
                "SELECT overrides FROM autonomy_config WHERE user_id = ?", (uid,)
            ).fetchone()
        if not r:
            return {}
        try:
            parsed = json.loads(r["overrides"] or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}

    def all_overrides(self) -> dict[str, dict[str, Any]]:
        """Every user's stored override blob, keyed by normalized user id."""
        with self._lock:
            rows = self._c().execute("SELECT user_id, overrides FROM autonomy_config").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            try:
                parsed = json.loads(r["overrides"] or "{}")
            except (ValueError, TypeError):
                continue
            if isinstance(parsed, dict):
                out[r["user_id"]] = parsed
        return out

    def set_overrides(self, user_id: str, overrides: dict[str, Any]) -> None:
        uid = _norm_user(user_id)
        now = _utcnow_iso()
        with self._lock:
            conn = self._c()
            conn.execute(
                "INSERT INTO autonomy_config (user_id, overrides, updated_at)"
                " VALUES (?, ?, ?)"
                " ON CONFLICT(user_id) DO UPDATE SET"
                " overrides = excluded.overrides, updated_at = excluded.updated_at",
                (uid, json.dumps(overrides or {}), now),
            )
            conn.commit()

    # ── action ledger ─────────────────────────────────────────────────

    def add_action(
        self,
        user_id: str,
        *,
        kind: str,
        title: str,
        rationale: str = "",
        source: str = "heartbeat",
        risk: str = "normal",
        domain: str = "general",
        score: float = 0.0,
        status: str = "candidate",
        target: str = "",
        ref_id: str = "",
        payload: dict[str, Any] | None = None,
        goal_id: str = "",
    ) -> dict[str, Any]:
        uid = _norm_user(user_id)
        aid = "act_" + secrets.token_hex(8)
        now = _utcnow_iso()
        with self._lock:
            conn = self._c()
            conn.execute(
                """
                INSERT INTO autonomous_actions
                    (id, user_id, source, kind, title, rationale, risk, domain,
                     score, status, target, ref_id, payload, created_at, goal_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, uid, source, kind, title, rationale, risk, domain,
                 float(score), status, target, ref_id,
                 json.dumps(payload or {}), now, str(goal_id or "")[:40]),
            )
            conn.commit()
        _status_changed(uid)
        return self.get_action(aid) or {}

    def get_action(self, action_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._c().execute(
                "SELECT * FROM autonomous_actions WHERE id = ?", (action_id,)
            ).fetchone()
        return self._row_to_action(r) if r else None

    def list_actions(
        self, user_id: str, *, status: str | None = None, limit: int = 100,
    ) -> list[dict[str, Any]]:
        uid = _norm_user(user_id)
        limit = max(1, min(500, limit))
        with self._lock:
            if status:
                rows = self._c().execute(
                    "SELECT * FROM autonomous_actions WHERE user_id = ? AND status = ?"
                    " ORDER BY created_at DESC LIMIT ?",
                    (uid, status, limit),
                ).fetchall()
            else:
                rows = self._c().execute(
                    "SELECT * FROM autonomous_actions WHERE user_id = ?"
                    " ORDER BY created_at DESC LIMIT ?",
                    (uid, limit),
                ).fetchall()
        return [self._row_to_action(r) for r in rows]

    def update_status(
        self,
        action_id: str,
        status: str,
        *,
        ref_id: str | None = None,
        outcome: str | None = None,
        outcome_note: str | None = None,
    ) -> dict[str, Any] | None:
        now = _utcnow_iso()
        sets = ["status = ?"]
        vals: list[Any] = [status]
        if ref_id is not None:
            sets.append("ref_id = ?")
            vals.append(ref_id)
        if outcome is not None:
            sets.append("outcome = ?")
            vals.append(outcome)
        if outcome_note is not None:
            sets.append("outcome_note = ?")
            vals.append(outcome_note)
        if status == "dispatched":
            sets.append("dispatched_at = ?")
            vals.append(now)
        if status in ("done", "rejected", "expired"):
            sets.append("completed_at = ?")
            vals.append(now)
        vals.append(action_id)
        with self._lock:
            conn = self._c()
            conn.execute(
                f"UPDATE autonomous_actions SET {', '.join(sets)} WHERE id = ?", vals
            )
            conn.commit()
        row = self.get_action(action_id)
        if row:
            _status_changed(str(row.get("user_id") or ""))
            if status == "done":
                _action_done(row)
        return row

    def count_since(self, user_id: str, iso_cutoff: str, *, exclude_source: str = "") -> int:
        """How many actions this user created at/after ``iso_cutoff`` — the
        daily-cap counter (leaving out those of ``exclude_source``). ISO-8601
        strings sort lexicographically, so a string comparison is a correct
        time comparison here."""
        uid = _norm_user(user_id)
        with self._lock:
            r = self._c().execute(
                "SELECT COUNT(*) AS n FROM autonomous_actions"
                " WHERE user_id = ? AND created_at >= ? AND source != ?",
                (uid, iso_cutoff, exclude_source),
            ).fetchone()
        return int(r["n"] if r else 0)

    def count_status(self, user_id: str, status: str) -> int:
        """How many of this user's actions are in ``status`` now."""
        uid = _norm_user(user_id)
        with self._lock:
            r = self._c().execute(
                "SELECT COUNT(*) AS n FROM autonomous_actions WHERE user_id = ? AND status = ?",
                (uid, status),
            ).fetchone()
        return int(r["n"] if r else 0)

    def last_dispatched_at(self, user_id: str, kind: str, *, exclude_source: str = "") -> str:
        """When this user's newest action of ``kind`` went out (ISO dispatch
        time), leaving out those of ``exclude_source``; "" when none has. A
        proposal still waiting for approval hasn't gone out."""
        uid = _norm_user(user_id)
        with self._lock:
            r = self._c().execute(
                "SELECT MAX(dispatched_at) AS t FROM autonomous_actions"
                " WHERE user_id = ? AND kind = ? AND source != ?",
                (uid, kind, exclude_source),
            ).fetchone()
        return str(r["t"] or "") if r else ""

    def recent_titles(self, user_id: str, iso_cutoff: str) -> set[str]:
        """Lowercased titles of any action created since ``iso_cutoff`` — used to
        stop the Arbiter re-proposing something just rejected (or recently done).
        A proposal that EXPIRED since the cutoff counts too, however old it is, so
        an ignored proposal isn't re-proposed the moment it expires."""
        uid = _norm_user(user_id)
        with self._lock:
            rows = self._c().execute(
                "SELECT title FROM autonomous_actions"
                " WHERE user_id = ? AND (created_at >= ?"
                " OR (status = 'expired' AND completed_at >= ?))",
                (uid, iso_cutoff, iso_cutoff),
            ).fetchall()
        return {str(r["title"]).strip().lower() for r in rows if r["title"]}

    def expire_stale_proposals(self, user_id: str, iso_cutoff: str) -> int:
        """Move this user's proposals still ``awaiting_approval`` and created
        before ``iso_cutoff`` to ``expired``. Returns how many expired. A
        Taskboard next step isn't one of them: it waits for its task
        (:meth:`expire_taskboard_proposals`)."""
        uid = _norm_user(user_id)
        with self._lock:
            conn = self._c()
            cur = conn.execute(
                "UPDATE autonomous_actions SET status = 'expired', completed_at = ?,"
                " outcome_note = 'expired: no approval in time'"
                " WHERE user_id = ? AND status = 'awaiting_approval' AND created_at < ?"
                " AND source != ?",
                (_utcnow_iso(), uid, iso_cutoff, TASKBOARD_SOURCE),
            )
            conn.commit()
        if cur.rowcount:
            _status_changed(uid)
        return int(cur.rowcount or 0)

    def expire_taskboard_proposals(self, user_id: str, iso_cutoff: str | None = None) -> int:
        """This user's Taskboard next steps still waiting that were made
        before ``iso_cutoff`` (by default a week ago) → ``expired``. How many."""
        uid = _norm_user(user_id)
        if iso_cutoff is None:
            iso_cutoff = (datetime.now(UTC) - timedelta(days=TASKBOARD_TTL_DAYS)).isoformat()
        with self._lock:
            conn = self._c()
            cur = conn.execute(
                "UPDATE autonomous_actions SET status = 'expired', completed_at = ?,"
                f" outcome_note = 'expired: no approval in {TASKBOARD_TTL_DAYS} days'"
                " WHERE user_id = ? AND status = 'awaiting_approval' AND created_at < ?"
                " AND source = ?",
                (_utcnow_iso(), uid, iso_cutoff, TASKBOARD_SOURCE),
            )
            conn.commit()
        if cur.rowcount:
            _status_changed(uid)
        return int(cur.rowcount or 0)

    def expire_actions(self, action_ids: list[str], note: str) -> int:
        """These actions → ``expired`` with ``note``, each only while it
        still waits for approval (compare-and-set: one approved meanwhile
        stays approved). How many expired."""
        ids = [str(a) for a in action_ids if a]
        if not ids:
            return 0
        marks = ",".join("?" for _ in ids)
        with self._lock:
            conn = self._c()
            users = [r["user_id"] for r in conn.execute(
                f"SELECT DISTINCT user_id FROM autonomous_actions WHERE id IN ({marks})"
                " AND status = 'awaiting_approval'", ids).fetchall()]
            cur = conn.execute(
                "UPDATE autonomous_actions SET status = 'expired', completed_at = ?, outcome_note = ?"
                f" WHERE id IN ({marks}) AND status = 'awaiting_approval'",
                (_utcnow_iso(), str(note)[:500], *ids),
            )
            conn.commit()
        if cur.rowcount:
            for uid in users:
                _status_changed(uid)
        return int(cur.rowcount or 0)

    def edit_proposal(self, action_id: str, *, title: str, payload: dict[str, Any]) -> bool:
        """Replace a proposal's title and payload — only while it still
        waits for approval (compare-and-set against an Approve or Reject in
        between). True when this call wrote it."""
        with self._lock:
            conn = self._c()
            cur = conn.execute(
                "UPDATE autonomous_actions SET title = ?, payload = ?"
                " WHERE id = ? AND status = 'awaiting_approval'",
                (str(title)[:200], json.dumps(payload or {}), action_id),
            )
            conn.commit()
        return int(cur.rowcount or 0) == 1

    def waiting_actions(self, user_id: str) -> list[dict[str, Any]]:
        """Every action of this user's waiting for approval, newest first —
        all of them: what the Taskboard reads for its lanes and expiry, where
        one past a page would drop out of Needs me and never expire with its
        task."""
        uid = _norm_user(user_id)
        with self._lock:
            rows = self._c().execute(
                "SELECT * FROM autonomous_actions WHERE user_id = ? AND status = 'awaiting_approval'"
                " ORDER BY created_at DESC",
                (uid,),
            ).fetchall()
        return [self._row_to_action(r) for r in rows]

    def open_actions(self, user_id: str) -> list[dict[str, Any]]:
        """Unresolved actions — candidate/awaiting/queued/dispatched — used for
        the in-flight and pending-approval caps and for dedup against what's
        already proposed."""
        uid = _norm_user(user_id)
        with self._lock:
            rows = self._c().execute(
                "SELECT * FROM autonomous_actions WHERE user_id = ?"
                " AND status IN ('candidate','awaiting_approval','queued','dispatched')"
                " ORDER BY created_at DESC",
                (uid,),
            ).fetchall()
        return [self._row_to_action(r) for r in rows]

    def claim_action(
        self, action_id: str, from_statuses: tuple[str, ...], to_status: str,
    ) -> bool:
        """Compare-and-set: move the action to ``to_status`` only if it is still in
        one of ``from_statuses``. True when this call made the move — so a double
        click (or approving a done/rejected/expired row) can't act twice."""
        froms = tuple(str(s) for s in (from_statuses or ()))
        if not froms:
            return False
        now = _utcnow_iso()
        sets = ["status = ?"]
        vals: list[Any] = [to_status]
        if to_status == "dispatched":
            sets.append("dispatched_at = ?")
            vals.append(now)
        if to_status in ("done", "rejected", "expired"):
            sets.append("completed_at = ?")
            vals.append(now)
        marks = ",".join("?" for _ in froms)
        with self._lock:
            conn = self._c()
            cur = conn.execute(
                f"UPDATE autonomous_actions SET {', '.join(sets)}"
                f" WHERE id = ? AND status IN ({marks})",
                (*vals, action_id, *froms),
            )
            conn.commit()
        moved = int(cur.rowcount or 0) == 1
        if moved:
            row = self.get_action(action_id)
            if row:
                _status_changed(str(row.get("user_id") or ""))
        return moved

    def latest_thread_action(
        self, user_id: str, thread_key: str, since_iso: str,
    ) -> dict[str, Any] | None:
        """The newest action (any status) on an email thread created at/after
        ``since_iso`` — per-thread dedup (J4). ``thread_key`` is stamped into the
        payload as ``"gmail:<thread_id>"``."""
        if not thread_key:
            return None
        uid = _norm_user(user_id)
        with self._lock:
            r = self._c().execute(
                "SELECT * FROM autonomous_actions WHERE user_id = ? AND created_at >= ?"
                " AND json_extract(payload, '$.thread_key') = ?"
                " ORDER BY created_at DESC LIMIT 1",
                (uid, since_iso, thread_key),
            ).fetchone()
        return self._row_to_action(r) if r else None

    def open_thread_action(
        self, user_id: str, thread_key: str, since_iso: str | None = None,
    ) -> dict[str, Any] | None:
        """The newest unresolved action (candidate/awaiting/queued/dispatched) on
        an email thread, or None. With ``since_iso``, only one created at/after it
        counts — a row parked as 'queued' (approve with no reachable agent) or left
        'dispatched' by a restart is never reconciled, and must not hide the
        thread forever."""
        if not thread_key:
            return None
        uid = _norm_user(user_id)
        sql = ("SELECT * FROM autonomous_actions WHERE user_id = ?"
               " AND json_extract(payload, '$.thread_key') = ?"
               " AND status IN ('candidate','awaiting_approval','queued','dispatched')")
        params: list[Any] = [uid, thread_key]
        if since_iso:
            sql += " AND created_at >= ?"
            params.append(since_iso)
        with self._lock:
            r = self._c().execute(sql + " ORDER BY created_at DESC LIMIT 1", params).fetchone()
        return self._row_to_action(r) if r else None

    def has_open_thread_action(
        self, user_id: str, thread_key: str, since_iso: str | None = None,
    ) -> bool:
        """Whether an unresolved action (candidate/awaiting/queued/dispatched)
        already covers this email thread (see ``open_thread_action``)."""
        return self.open_thread_action(user_id, thread_key, since_iso) is not None

    def unsent_taskboard_steps(self, user_id: str) -> list[dict[str, Any]]:
        """This user's Taskboard next steps that never went out: waiting, rejected or expired."""
        with self._lock:
            rows = self._c().execute(
                "SELECT * FROM autonomous_actions WHERE user_id = ? AND source = ?"
                " AND status IN ('awaiting_approval', 'rejected', 'expired')",
                (_norm_user(user_id), TASKBOARD_SOURCE),
            ).fetchall()
        return [self._row_to_action(r) for r in rows]

    def blank_action(self, action_id: str, title: str, patch: dict[str, Any]) -> bool:
        """An action that stopped waiting told without what it said: its ``title``
        and these payload fields replaced (an opt-in inbox's text it was written
        from has gone). One approved meanwhile stays as it is: False."""
        with self._lock:
            conn = self._c()
            r = conn.execute(
                "SELECT payload FROM autonomous_actions WHERE id = ? AND status IN ('rejected', 'expired')",
                (action_id,),
            ).fetchone()
            if not r:
                return False
            try:
                payload = json.loads(r["payload"] or "{}")
            except (ValueError, TypeError):
                payload = {}
            payload = {**(payload if isinstance(payload, dict) else {}), **patch}
            conn.execute(
                "UPDATE autonomous_actions SET title = ?, payload = ? WHERE id = ? AND status IN ('rejected', 'expired')",
                (str(title), json.dumps(payload), action_id),
            )
            conn.commit()
        return True

    def update_payload(self, action_id: str, patch: dict[str, Any]) -> None:
        """Merge ``patch`` into an action's payload JSON (e.g. attach the reverse
        call after dispatch)."""
        with self._lock:
            conn = self._c()
            r = conn.execute(
                "SELECT payload FROM autonomous_actions WHERE id = ?", (action_id,)
            ).fetchone()
            if not r:
                return
            try:
                payload = json.loads(r["payload"] or "{}")
            except (ValueError, TypeError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            payload.update(patch or {})
            conn.execute(
                "UPDATE autonomous_actions SET payload = ? WHERE id = ?",
                (json.dumps(payload), action_id),
            )
            conn.commit()

    @staticmethod
    def _row_to_action(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        try:
            d["payload"] = json.loads(d.get("payload") or "{}")
        except (ValueError, TypeError):
            d["payload"] = {}
        return d

    # ── reliability (learning) ─────────────────────────────────────────

    @staticmethod
    def _reliability_weight(
        successes: int, fails: int, seed: float = 0.6, alpha: float = 4.0,
    ) -> float:
        """Bayesian-shrunk success rate toward ``seed``, penalising fails 2×.

        Identical shape to the Basna archetype-reliability weight so the two
        learning loops behave the same.
        """
        numerator = successes + alpha * seed
        denominator = successes + 2.0 * fails + alpha
        w = numerator / denominator if denominator > 0 else seed
        return max(0.05, min(0.99, w))

    def record_outcome(
        self, user_id: str, kind: str, domain: str, success: bool, *, seed: float = 0.6,
    ) -> dict[str, Any]:
        uid = _norm_user(user_id)
        dom = (domain or "general").strip() or "general"
        now = _utcnow_iso()
        with self._lock:
            conn = self._c()
            row = conn.execute(
                "SELECT successes, fails FROM autonomy_reliability"
                " WHERE user_id = ? AND kind = ? AND domain = ?",
                (uid, kind, dom),
            ).fetchone()
            successes = (row["successes"] if row else 0) + (1 if success else 0)
            fails = (row["fails"] if row else 0) + (0 if success else 1)
            weight = self._reliability_weight(successes, fails, seed=seed)
            conn.execute(
                """
                INSERT INTO autonomy_reliability
                    (user_id, kind, domain, successes, fails, runs, weight, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, kind, domain) DO UPDATE SET
                    successes = excluded.successes,
                    fails = excluded.fails,
                    runs = excluded.runs,
                    weight = excluded.weight,
                    updated_at = excluded.updated_at
                """,
                (uid, kind, dom, successes, fails, successes + fails, weight, now),
            )
            conn.commit()
        return {
            "user_id": uid, "kind": kind, "domain": dom,
            "successes": successes, "fails": fails, "runs": successes + fails,
            "weight": weight, "updated_at": now,
        }

    def reliability_for(self, user_id: str, kind: str, domain: str) -> dict[str, Any] | None:
        """The learned reliability row for one (kind, domain), or None — the trust
        gate reads this to decide whether an action has earned auto-fire."""
        uid = _norm_user(user_id)
        with self._lock:
            r = self._c().execute(
                "SELECT * FROM autonomy_reliability WHERE user_id = ? AND kind = ? AND domain = ?",
                (uid, kind, (domain or "general").strip() or "general"),
            ).fetchone()
        return dict(r) if r else None

    def list_reliability(self, user_id: str) -> list[dict[str, Any]]:
        uid = _norm_user(user_id)
        with self._lock:
            rows = self._c().execute(
                "SELECT * FROM autonomy_reliability WHERE user_id = ?"
                " ORDER BY weight DESC",
                (uid,),
            ).fetchall()
        return [dict(r) for r in rows]


_STORE: AutonomyStore | None = None
_STORE_LOCK = threading.Lock()


def get_store() -> AutonomyStore:
    global _STORE
    if _STORE is not None:
        return _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = AutonomyStore()
        return _STORE
