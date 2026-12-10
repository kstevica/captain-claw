"""What a public agent's visitors do, for its owner: the Public console's
overview, its list of visitors' conversations and one conversation read
whole.

The agent keeps each visitor's conversations in its own ``sessions.db`` (a
session per lane, ``metadata.speaker_id`` = the guest's user id) and its
topics in ``conversation_topics.db`` (``topic_messages.speaker``). Flight Deck
reads both read-only, as it reads the agent's cron (``agent_cron_routes``):
nothing is asked of the agent, so an agent asleep (idle sleep) or stopped
still shows its visitors' history, and no model is called.

Only the sessions of the guests the caller passes (the codes that open the
agent, ``db.list_public_codes``) are read; the routes pass the owner's own.
Visitors are told on the page that the agent's owner can see their
conversations.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from captain_claw import msg_origin
from captain_claw.logging import get_logger

log = get_logger(__name__)

WINDOWS = (1, 7, 30, 90)     # the overview's spans, in days (1: today)
DEFAULT_WINDOW = 30
MAX_SESSIONS = 3000          # visitors' sessions read, newest first
RECENT_QUESTIONS = 25
TOP_TOPICS = 12
TOP_TERMS = 24
TOP_VISITORS = 10
TOP_TOOLS = 12
RECENT_FILES = 12
LIST_LIMIT = 200             # conversations listed at once
# The conversation list's filters, in the owner's time zone: started today,
# active today, active this week (since Monday).
WHEN = ("started_today", "active_today", "active_week")
TEXT_CAP = 600               # a question in the overview
TITLE_CAP = 140              # a conversation's title (its first question)
TOOL_SUMMARY_CAP = 220
SCHEDULED_PREFIX = "⏰ Scheduled task:"
AGENT_NAME = "AI agent"      # a visitor's agent that gave no name

# What a visitor's message carries besides their words (the page's lines).
_ATTACHED = re.compile(r"^\[Attached (?:file|image):\s*(?:(.+?) → )?(.+?)\s*\]$")
_PAGE_HINT = re.compile(r"^(?:\((?:To view/understand the image|The image\(s\) above are attached|"
                        r"An automatic visual description|The attached video).*\)|The page is (?:attached as "
                        r"page\.md — read it first\.|web content: .*))$")
# A file a tool says it made (turn_deliverables._MADE_LINE_RES).
_MADE = (
    re.compile(r"^Created (.+?) \(\d[\d,]* bytes"),
    re.compile(r"^Saved(?: in place)?: (.+?)(?: \(the original .* is unchanged\))?$"),
    re.compile(r"^Written \d+ chars \(\d+ lines?\) to (.+?)(?: \(requested: .*\))?$"),
)
_DOCUMENT_TOOLS = frozenset({"docx", "xlsx", "pptx"})
_WRITTEN_DOCS = frozenset({".md", ".markdown", ".txt", ".csv", ".tsv", ".html", ".htm"})
# A path on the agent's host down to its saved/ folder: shown from saved/ on.
_HOST_SAVED = re.compile(r"(?:file://)?(?:/|~|[A-Za-z]:\\)[^\s`'\"()<>]*?[/\\]workspace[/\\]saved[/\\]")
# An upload's stamp ("<name>-20261028-215500-a1b2c3.ext").
_UPLOAD_STAMP = re.compile(r"-\d{8}-\d{6}-[0-9a-f]{6}(?=\.[A-Za-z0-9]+$)")
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
# Words that say nothing of what a visitor asks about (English, Croatian).
_STOP = frozenset("""
about above after again also although always another anything around asked because been before
being below between both could does doing done down during each even every from further have
having here hello hers herself himself into itself just know like make many more most much must
myself need only other ours ourselves over please same should some such than thank thanks that
their theirs them themselves then there these they this those through under until very want what
when where which while will with would your yours yourself yourselves tell show give help using
answer question something someone really maybe still well good great okay
ali bilo biti bila bile bili bude budu čak dakle danas evo gdje hoće hoćeš imam imaš ima imati
jedan jedna jedno jesam jesi jest jesu kada kako kakav kakva kakvo koja koje koji kojeg kojem
koju kroz mene meni mogu možeš može možete nakon nama naša naše naši nego neka neki nešto nije
nisam ništa njega njemu njih njima ovaj ovdje ovim ovog ovoga ovom ovu pitanje prema pred puno
reci samo sada sebe sebi sve svi svih svoj svoja svoje šta što tako takav tamo tebe tebi toga
tome treba trebam tvoj tvoja tvoje vrlo zašto zato želim hvala molim napravi daj
""".split())


# ── Where the agent keeps them ────────────────────────────────────────────


def _topics_db(slug: str) -> Path:
    """The agent's topics store as the agent finds it: its config's
    ``conversation_topics.db_path`` (the home one wins), else the default
    under its HOME."""
    from captain_claw.flight_deck import server as srv

    agent_dir = srv.DATA_DIR / slug
    home = agent_dir / "data" / "home-config-parent"
    raw = ""
    for cfg in (home / ".captain-claw" / "config.yaml", agent_dir / "config.yaml"):
        raw = _config_value(cfg, "conversation_topics", "db_path")
        if raw:
            break
    raw = raw or "~/.captain-claw/conversation_topics.db"
    if raw.startswith("~"):
        return home / raw[1:].lstrip("/\\")
    path = Path(raw)
    return path if path.is_absolute() else agent_dir / path


def _config_value(cfg: Path, section: str, key: str) -> str:
    if not cfg.is_file():
        return ""
    try:
        import yaml

        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    except Exception:
        return ""
    part = data.get(section) if isinstance(data, dict) else None
    value = part.get(key) if isinstance(part, dict) else None
    return value.strip() if isinstance(value, str) else ""


def _sessions_conn(slug: str) -> sqlite3.Connection | None:
    from captain_claw.flight_deck import agent_cron_routes

    return agent_cron_routes._connect(slug)


def _open_ro(path: Path) -> sqlite3.Connection | None:
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return None
    conn.row_factory = sqlite3.Row
    return conn


# ── One session, read once ────────────────────────────────────────────────


@dataclass
class Digest:
    """What a visitor did in one session (its events carry UTC times)."""

    id: str
    guest_id: str
    lane: str
    typed_name: str
    created_at: str
    updated_at: str
    asks: list[tuple[datetime, str, bool]] = field(default_factory=list)  # (ts, text, scheduled)
    replies: list[datetime] = field(default_factory=list)
    tools: list[tuple[datetime, str]] = field(default_factory=list)
    files: list[tuple[datetime, str]] = field(default_factory=list)
    uploads: list[tuple[datetime, str]] = field(default_factory=list)
    agent_asks: int = 0      # of the asks, those the visitor's AI agent sent (public_agent_mcp)

    @property
    def last(self) -> datetime | None:
        times = [a[0] for a in self.asks] + self.replies
        return max(times) if times else _when(self.updated_at)

    @property
    def first(self) -> datetime | None:
        times = [a[0] for a in self.asks] + self.replies
        return min(times) if times else _when(self.created_at)

    def title(self) -> str:
        for _ts, text, scheduled in self.asks:
            if not scheduled and text:
                return _cap(text, TITLE_CAP)
        for _ts, text, _s in self.asks:
            if text:
                return _cap(text, TITLE_CAP)
        return ""


_CACHE: dict[tuple[str, str], tuple[str, Digest]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 5000


def _when(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _cap(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def file_name(path: str) -> str:
    """A path's file name, without an upload's stamp."""
    name = re.split(r"[\\/]", str(path or "").strip())[-1]
    return _UPLOAD_STAMP.sub("", name)


def shown_path(text: str) -> str:
    """Host paths down to the agent's saved/ folder written from saved/ on."""
    return _HOST_SAVED.sub("saved/", str(text or ""))


def visitor_words(msg: dict) -> tuple[str, list[str]]:
    """What a visitor typed in *msg*, and the files they sent with it."""
    words = msg.get("words")
    text = words if isinstance(words, str) else msg_origin.model_view_text(msg)
    files: list[str] = []
    kept: list[str] = []
    for line in str(text or "").splitlines():
        t = line.strip()
        m = _ATTACHED.match(t)
        if m:
            files.append(file_name(m.group(1) or m.group(2)))
            continue
        if _PAGE_HINT.match(t):
            continue
        kept.append(line)
    return "\n".join(kept).strip(), files


def tool_names(msg: dict) -> list[str]:
    out = []
    for call in msg.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(fn.get("name") or "").strip()
        if name:
            out.append(name)
    return out


def made_paths(tool: str, content: str) -> list[str]:
    """The paths a tool's result says it made, as it wrote them (none for an error)."""
    tool = str(tool or "").strip().lower()
    if (tool not in _DOCUMENT_TOOLS and tool != "write") or str(content).lstrip().lower().startswith("error"):
        return []
    out: list[str] = []
    for line in str(content or "").splitlines()[:3]:
        raw = next((m.group(1).strip() for rx in _MADE if (m := rx.match(line.strip()))), "")
        if not raw or (tool == "write" and Path(raw).suffix.lower() not in _WRITTEN_DOCS):
            continue
        if raw not in out:
            out.append(raw)
    return out


def made_files(tool: str, content: str) -> list[str]:
    """The files a tool's result says it made (none for an error)."""
    out: list[str] = []
    for raw in made_paths(tool, content):
        name = file_name(raw)
        if name and name not in out:
            out.append(name)
    return out


def saved_rel(path: str) -> str:
    """*path* below the agent's saved/ folder, as its file routes take it
    ("" when it isn't in there). The visitor's page reads paths the same way."""
    p = str(path or "").strip().replace("\\", "/")
    if p.lower().startswith("file://"):
        p = p[len("file://"):]
    at = p.find("/workspace/saved/")
    if at >= 0:
        return p[at + len("/workspace/saved/"):]
    rel = p[2:] if p.startswith("./") else p
    if rel.startswith("saved/"):
        return rel[len("saved/"):]
    at = p.find("/saved/")
    return p[at + len("/saved/"):] if at >= 0 else ""


def _visible(msg: dict) -> bool:
    """A message the visitor's page shows (not a monitor-only tool result,
    a system note or a mid-turn correction)."""
    if not isinstance(msg, dict):
        return False
    role = str(msg.get("role") or "")
    if role == "user":
        return msg_origin.is_human_input(msg)
    if role == "assistant":
        return msg_origin.origin_of(msg) in ("model", "command")
    if role == "tool":
        return not msg_origin.is_monitor_only(msg)
    return False


def digest(row: sqlite3.Row | dict) -> Digest:
    meta = _loads(row["metadata"], {})
    d = Digest(id=str(row["id"]), guest_id=str(meta.get("speaker_id") or ""),
               lane=str(meta.get("speaker_lane") or ""), typed_name=str(meta.get("speaker_name") or ""),
               created_at=str(row["created_at"] or ""), updated_at=str(row["updated_at"] or ""))
    last = _when(d.created_at) or datetime.now(UTC)
    for msg in _loads(row["messages"], []):
        if not _visible(msg):
            continue
        ts = _when(msg.get("timestamp")) or last
        last = ts
        role = msg.get("role")
        if role == "user":
            text, files = visitor_words(msg)
            d.uploads += [(ts, f) for f in files]
            scheduled = text.startswith(SCHEDULED_PREFIX)
            if text or files:
                d.asks.append((ts, text, scheduled))
                d.agent_asks += msg_origin.is_agent_sent(msg)
        elif role == "assistant":
            names = tool_names(msg)
            if names:
                d.tools += [(ts, n) for n in names]
            elif str(msg.get("content") or "").strip():
                d.replies.append(ts)
        elif role == "tool":
            d.files += [(ts, f) for f in made_files(str(msg.get("tool_name") or ""), str(msg.get("content") or ""))]
    return d


def _loads(text: Any, default: Any) -> Any:
    if not isinstance(text, str) or not text:
        return default
    try:
        value = json.loads(text)
    except ValueError:
        return default
    return value if isinstance(value, type(default)) else default


def _guest_rows(conn: sqlite3.Connection, guest_ids: list[str], *, columns: str,
                session_id: str = "") -> list[sqlite3.Row]:
    # A check-in's scratch session (checkin_turn) is never one of their conversations.
    where = ("json_extract(metadata, '$.speaker_id') IN (SELECT value FROM json_each(?))"
             " AND json_extract(metadata, '$.checkin_scratch') IS NULL")
    args: list[Any] = [json.dumps(guest_ids)]
    if session_id:
        where += " AND id = ?"
        args.append(session_id)
    return conn.execute(
        f"SELECT {columns} FROM sessions WHERE {where} ORDER BY updated_at DESC LIMIT ?",
        (*args, MAX_SESSIONS)).fetchall()


def sessions(slug: str, guest_ids: list[str]) -> list[Digest] | None:
    """The guests' sessions on agent *slug*, newest first; None when the
    agent's sessions can't be read (no store found)."""
    ids = sorted({g for g in guest_ids if g})
    conn = _sessions_conn(slug)
    if conn is None:
        return None
    if not ids:
        conn.close()
        return []
    out: list[Digest] = []
    try:
        heads = _guest_rows(conn, ids, columns="id, updated_at")
        for head in heads:
            key = (slug, str(head["id"]))
            with _CACHE_LOCK:
                hit = _CACHE.get(key)
            if hit is not None and hit[0] == str(head["updated_at"] or ""):
                out.append(hit[1])
                continue
            rows = _guest_rows(conn, ids, columns="id, messages, created_at, updated_at, metadata",
                               session_id=str(head["id"]))
            if not rows:
                continue
            d = digest(rows[0])
            with _CACHE_LOCK:
                if len(_CACHE) >= _CACHE_MAX:
                    _CACHE.clear()
                _CACHE[key] = (d.updated_at, d)
            out.append(d)
    except sqlite3.Error as exc:
        log.warning("Couldn't read a public agent's visitor sessions", agent=slug, error=str(exc))
        return None
    finally:
        conn.close()
    return out


# ── The overview ──────────────────────────────────────────────────────────


def zone(name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(str(name or "UTC"))
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def window_days(value: Any) -> int:
    try:
        days = int(value)
    except (TypeError, ValueError):
        return DEFAULT_WINDOW
    return days if days in WINDOWS else DEFAULT_WINDOW


def _terms(texts: list[str]) -> list[dict]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update({w for w in (m.group(0).lower() for m in _WORD.finditer(text)) if w not in _STOP})
    return [{"term": t, "count": n} for t, n in counts.most_common(TOP_TERMS) if n >= 2]


def _topics(slug: str, guest_ids: list[str], since: datetime) -> list[dict]:
    conn = _open_ro(_topics_db(slug))
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT t.id, t.label, t.summary,"
            " SUM(tm.role = 'user') AS asked, COUNT(DISTINCT tm.speaker) AS visitors, MAX(tm.ts) AS last"
            " FROM topic_messages tm JOIN topics t ON t.id = tm.topic_id"
            " WHERE tm.speaker IN (SELECT value FROM json_each(?)) AND tm.ts >= ? AND t.hidden = 0"
            " GROUP BY t.id ORDER BY visitors DESC, asked DESC, last DESC LIMIT ?",
            (json.dumps(guest_ids), since.isoformat(), TOP_TOPICS)).fetchall()
    except sqlite3.Error:
        return []   # an older store, or none of these columns yet
    finally:
        conn.close()
    return [{"label": r["label"], "summary": _cap(r["summary"] or "", 280), "asked": int(r["asked"] or 0),
             "visitors": int(r["visitors"] or 0), "last": r["last"] or ""} for r in rows if r["label"]]


@dataclass
class Visitor:
    """A code that opens the agent, as its owner knows it."""

    code_id: str
    guest_id: str
    label: str = ""
    name: str = ""          # the name the visitor gave
    status: str = "active"
    origin: str = "owner"
    created_at: str = ""
    last_seen_at: str = ""
    expires_at: str = ""

    def shown(self, typed: str = "") -> str:
        return self.label or self.name or typed or f"Visitor {self.code_id[:6]}"

    def ref(self, typed: str = "") -> dict:
        return {"code_id": self.code_id, "name": self.shown(typed)}


def visitors_of(code_rows: list[dict]) -> dict[str, Visitor]:
    """The codes (``db.list_public_codes`` rows), by guest id."""
    out: dict[str, Visitor] = {}
    for r in code_rows:
        gid = str(r.get("user_id") or "")
        if gid:
            out[gid] = Visitor(code_id=str(r["id"]), guest_id=gid, label=str(r.get("label") or ""),
                               name=str(r.get("guest_name") or ""), status=str(r.get("status") or ""),
                               origin=str(r.get("origin") or "owner"), created_at=str(r.get("created_at") or ""),
                               last_seen_at=str(r.get("last_seen_at") or ""),
                               expires_at=str(r.get("expires_at") or ""))
    return out


def overview(slug: str, visitors: dict[str, Visitor], *, days: int = DEFAULT_WINDOW, tz: str = "UTC",
             now: datetime | None = None) -> dict:
    """What the agent's visitors did over the last *days* days (in *tz*)."""
    tzinfo = zone(tz)
    now = now or datetime.now(UTC)
    local_today = now.astimezone(tzinfo).date()
    first_day = local_today - timedelta(days=days - 1)
    since = datetime.combine(first_day, datetime.min.time(), tzinfo).astimezone(UTC)
    ids = list(visitors)
    digests = sessions(slug, ids)
    out: dict[str, Any] = {"days": days, "tz": str(tzinfo.key), "since": since.isoformat(),
                           "available": digests is not None}
    digests = digests or []

    day_keys = [(first_day + timedelta(days=i)).isoformat() for i in range(days)]
    per_day = {k: {"day": k, "questions": 0, "visitors": set()} for k in day_keys}
    hours = [0] * 24
    weekdays = [0] * 7
    questions: list[tuple[datetime, str, Digest]] = []
    scheduled = replies = uploads = 0
    tool_use: dict[str, dict] = {}
    files: list[tuple[datetime, str, Digest]] = []
    per_visitor: dict[str, dict] = {}
    active_days: dict[str, set[str]] = {}
    asked_before: set[str] = set()      # visitors who asked before the window
    conversations = 0
    for d in digests:
        v = visitors.get(d.guest_id)
        if v is None:
            continue
        pv = per_visitor.setdefault(d.guest_id, {"questions": 0, "conversations": 0, "files": 0,
                                                 "last": None, "tools": Counter(), "typed": d.typed_name})
        touched = False
        for ts, text, is_scheduled in d.asks:
            if ts < since:
                if not is_scheduled:
                    asked_before.add(d.guest_id)
                continue
            touched = True
            local = ts.astimezone(tzinfo)
            if is_scheduled:
                scheduled += 1
                continue
            key = local.date().isoformat()
            if key in per_day:
                per_day[key]["questions"] += 1
                per_day[key]["visitors"].add(d.guest_id)
            hours[local.hour] += 1
            weekdays[local.weekday()] += 1
            questions.append((ts, text, d))
            pv["questions"] += 1
            active_days.setdefault(d.guest_id, set()).add(key)
            pv["last"] = max(pv["last"] or ts, ts)
        replies += sum(1 for ts in d.replies if ts >= since)
        uploads += sum(1 for ts, _f in d.uploads if ts >= since)
        for ts, name in d.tools:
            if ts < since:
                continue
            entry = tool_use.setdefault(name, {"name": name, "count": 0, "visitors": set()})
            entry["count"] += 1
            entry["visitors"].add(d.guest_id)
            pv["tools"][name] += 1
        for ts, name in d.files:
            if ts >= since:
                files.append((ts, name, d))
                pv["files"] += 1
        if touched:
            conversations += 1
            pv["conversations"] += 1

    questions.sort(key=lambda q: q[0], reverse=True)
    files.sort(key=lambda f: f[0], reverse=True)
    active = {g for g, pv in per_visitor.items() if pv["questions"]}
    new = sum(1 for v in visitors.values() if (_when(v.created_at) or since) >= since)
    out["totals"] = {
        "visitors": len(visitors),
        "active": len(active),
        "new": new,
        # Came back: asked on two days of the window, or asked before it too.
        "returning": sum(1 for g in active if len(active_days.get(g, ())) >= 2 or g in asked_before),
        "conversations": conversations,
        "questions": len(questions),
        "replies": replies,
        "scheduled_runs": scheduled,
        "files": len(files),
        "uploads": uploads,
        "signed_in": sum(1 for v in visitors.values() if v.last_seen_at),
    }
    out["per_day"] = [{"day": p["day"], "questions": p["questions"], "visitors": len(p["visitors"])}
                      for p in per_day.values()]
    out["hours"] = hours
    out["weekdays"] = weekdays
    out["tools"] = sorted(({"name": t["name"], "count": t["count"], "visitors": len(t["visitors"])}
                           for t in tool_use.values()), key=lambda t: (-t["count"], t["name"]))[:TOP_TOOLS]
    out["topics"] = _topics(slug, ids, since) if ids else []
    out["terms"] = _terms([q[1] for q in questions])
    out["recent"] = [{"text": _cap(text, TEXT_CAP), "ts": ts.isoformat(), "session_id": d.id,
                      "visitor": visitors[d.guest_id].ref(d.typed_name)}
                     for ts, text, d in questions[:RECENT_QUESTIONS]]
    out["files"] = [{"name": name, "ts": ts.isoformat(), "session_id": d.id,
                     "visitor": visitors[d.guest_id].ref(d.typed_name)} for ts, name, d in files[:RECENT_FILES]]
    top = sorted(active, key=lambda g: (-per_visitor[g]["questions"], g))[:TOP_VISITORS]
    out["visitors"] = [{**visitors[g].ref(per_visitor[g]["typed"]), "questions": per_visitor[g]["questions"],
                        "conversations": per_visitor[g]["conversations"], "files": per_visitor[g]["files"],
                        "days": len(active_days.get(g, ())),
                        "last": per_visitor[g]["last"].isoformat() if per_visitor[g]["last"] else "",
                        "tools": [n for n, _c in per_visitor[g]["tools"].most_common(3)]} for g in top]
    return out


# ── Conversations ─────────────────────────────────────────────────────────


def when_of(value: Any) -> str:
    value = str(value or "")
    return value if value in WHEN else ""


def _when_since(tz: str, now: datetime | None) -> dict[str, datetime]:
    """Where each of the list's filters starts, in UTC: today's midnight and
    this week's Monday, in the owner's zone."""
    tzinfo = zone(tz)
    today = (now or datetime.now(UTC)).astimezone(tzinfo).date()
    midnight = datetime.combine(today, datetime.min.time(), tzinfo).astimezone(UTC)
    monday = datetime.combine(today - timedelta(days=today.weekday()), datetime.min.time(),
                              tzinfo).astimezone(UTC)
    return {"started_today": midnight, "active_today": midnight, "active_week": monday}


def _in(when: str, since: dict[str, datetime], first: datetime | None, last: datetime | None) -> bool:
    if not when:
        return True
    at = first if when == "started_today" else last
    return at is not None and at >= since[when]


def conversations(slug: str, visitors: dict[str, Visitor], *, code_id: str = "", query: str = "",
                  when: str = "", who: str = "", tz: str = "UTC", now: datetime | None = None) -> dict:
    """The visitors' conversations, last active first: one visitor's when
    *code_id* is given; those whose visitor's words hold *query*; with
    *when*, those started today, active today or active this week (in *tz*);
    with *who* ``agents``, those a visitor's AI agent wrote in.
    ``counts`` says how many each filter would show."""
    digests = sessions(slug, list(visitors))
    if digests is None:
        return {"available": False, "conversations": [], "more": 0, "counts": {}}
    when = when_of(when)
    since = _when_since(tz, now)
    needle = " ".join(str(query or "").lower().split())
    counts = {"all": 0, **{w: 0 for w in WHEN}, "agents": 0}
    rows = []
    for d in digests:
        v = visitors.get(d.guest_id)
        if v is None or (code_id and v.code_id != code_id) or not (d.asks or d.replies):
            continue
        if needle and not any(needle in " ".join(t.lower().split()) for _ts, t, _s in d.asks):
            continue
        last, first = d.last, d.first
        counts["all"] += 1
        for w in WHEN:
            counts[w] += _in(w, since, first, last)
        counts["agents"] += d.agent_asks > 0
        if not _in(when, since, first, last) or (who == "agents" and not d.agent_asks):
            continue
        rows.append({
            "id": d.id, "visitor": v.ref(d.typed_name), "lane": d.lane, "title": d.title(),
            "questions": sum(1 for a in d.asks if not a[2]), "scheduled": sum(1 for a in d.asks if a[2]),
            "replies": len(d.replies), "files": len(d.files), "agents": d.agent_asks,
            "started": first.isoformat() if first else d.created_at,
            "last": last.isoformat() if last else d.updated_at,
        })
    rows.sort(key=lambda r: r["last"], reverse=True)
    return {"available": True, "conversations": rows[:LIST_LIMIT], "more": max(0, len(rows) - LIST_LIMIT),
            "counts": counts}


# ── What the agent reads when its owner asks about the visitors ────────────

ASK_CHARS = 60_000           # the visitors' conversations, at most, in one ask
ASK_QUESTION_CAP = 700
ASK_REPLY_CAP = 500


def ask_context(slug: str, visitors: dict[str, Visitor], *, days: int = DEFAULT_WINDOW, tz: str = "UTC",
                now: datetime | None = None, chars: int = ASK_CHARS) -> dict:
    """The visitors' conversations of the last *days* days as plain text, for
    the agent's model to answer its owner's questions about them: newest
    first, each turn as the visitor's words and the start of the agent's
    reply (with the files it made), until *chars*. ``text`` is that block;
    the counts say what is in it and what was left out."""
    tzinfo = zone(tz)
    now = now or datetime.now(UTC)
    first_day = now.astimezone(tzinfo).date() - timedelta(days=days - 1)
    since = datetime.combine(first_day, datetime.min.time(), tzinfo).astimezone(UTC)
    out = {"days": days, "tz": str(tzinfo.key), "available": False, "text": "", "conversations": 0,
           "questions": 0, "visitors": 0, "left_out": 0}
    conn = _sessions_conn(slug) if visitors else None
    if conn is None:
        return out
    try:
        rows = _guest_rows(conn, list(visitors), columns="id, messages, created_at, updated_at, metadata")
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()
    out["available"] = True
    blocks: list[str] = []
    used = 0
    who: set[str] = set()
    for row in rows:
        meta = _loads(row["metadata"], {})
        v = visitors.get(str(meta.get("speaker_id") or ""))
        if v is None:
            continue
        lines: list[str] = []
        questions = 0
        made: list[str] = []
        for msg in _loads(row["messages"], []):
            ts = _when(msg.get("timestamp")) if isinstance(msg, dict) else None
            if ts is None or ts < since:
                continue
            if msg_origin.is_owner_note(msg):
                text = _cap(msg_origin.owner_note_text(msg), ASK_QUESTION_CAP)
                lines.append(f"[{_stamp(ts, tzinfo)}] Owner (you) wrote to them: {text}")
                continue
            if not _visible(msg):
                continue
            role = msg.get("role")
            if role == "user":
                text, files = visitor_words(msg)
                if not (text or files):
                    continue
                if not text.startswith(SCHEDULED_PREFIX):
                    questions += 1
                sent = f" (sent {', '.join(files)})" if files else ""
                lines.append(f"[{_stamp(ts, tzinfo)}] Visitor: {_cap(text, ASK_QUESTION_CAP)}{sent}")
            elif role == "tool":
                made += made_files(str(msg.get("tool_name") or ""), str(msg.get("content") or ""))
            elif role == "assistant" and not tool_names(msg) and str(msg.get("content") or "").strip():
                files = f" (made {', '.join(dict.fromkeys(made))})" if made else ""
                made = []
                lines.append(f"[{_stamp(ts, tzinfo)}] Agent: {_cap(shown_path(str(msg['content'])), ASK_REPLY_CAP)}{files}")
        if not lines:
            continue
        head = f"### {v.shown(str(meta.get('speaker_name') or ''))} — conversation {str(row['id'])[:8]}"
        block = "\n".join([head, *lines])
        if used + len(block) > chars:
            out["left_out"] += 1
            continue
        blocks.append(block)
        used += len(block) + 2
        out["conversations"] += 1
        out["questions"] += questions
        who.add(v.code_id)
    out["visitors"] = len(who)
    out["text"] = "\n\n".join(blocks)
    return out


def _stamp(ts: datetime, tzinfo: ZoneInfo) -> str:
    return ts.astimezone(tzinfo).strftime("%Y-%m-%d %H:%M")


def transcript(slug: str, visitors: dict[str, Visitor], session_id: str) -> dict | None:
    """One of the visitors' conversations, as their page showed it: their
    messages, the agent's steps with the tools each used, and its replies
    with the files it made. None when *session_id* isn't one of theirs."""
    session_id = str(session_id or "")
    if not session_id or not visitors:
        return None
    conn = _sessions_conn(slug)
    if conn is None:
        return None
    try:
        rows = _guest_rows(conn, list(visitors), columns="id, messages, created_at, updated_at, metadata",
                           session_id=session_id)
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()
    if not rows:
        return None
    row = rows[0]
    meta = _loads(row["metadata"], {})
    v = visitors.get(str(meta.get("speaker_id") or ""))
    if v is None:
        return None
    items: list[dict] = []
    step: dict | None = None
    calls: dict[str, dict] = {}
    made: list[str] = []
    for msg in _loads(row["messages"], []):
        if msg_origin.is_owner_note(msg):
            # The owner wrote to them (Owner chat): shown on their page as such.
            items.append({"kind": "owner", "ts": str(msg.get("timestamp") or ""),
                          "text": msg_origin.owner_note_text(msg), "name": msg_origin.owner_note_name(msg)})
            step = None
            continue
        if not _visible(msg):
            continue
        ts = str(msg.get("timestamp") or "")
        role = msg.get("role")
        if role == "user":
            text, files = visitor_words(msg)
            if not (text or files):
                continue
            step, made = None, []
            item = {"kind": "user", "ts": ts, "text": text, "files": files,
                    "scheduled": text.startswith(SCHEDULED_PREFIX)}
            if msg_origin.is_agent_sent(msg):  # their AI agent sent it (public_agent_mcp)
                item["agent"] = msg_origin.agent_sent_name(msg) or AGENT_NAME
            items.append(item)
        elif role == "assistant":
            names = tool_names(msg)
            text = str(msg.get("content") or "").strip()
            if names:
                tools = []
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else call
                    if not isinstance(fn, dict) or not fn.get("name"):
                        continue
                    entry = {"name": str(fn["name"]), "summary": "", "ok": True, "files": []}
                    tools.append(entry)
                    if isinstance(call, dict) and call.get("id"):
                        calls[str(call["id"])] = entry
                if step is not None and not text:   # more of the same step
                    step["tools"] += tools
                else:
                    step = {"kind": "step", "ts": ts, "text": shown_path(text), "tools": tools}
                    items.append(step)
            elif text:
                item = {"kind": "reply", "ts": ts, "text": shown_path(text), "files": made}
                mark = msg.get("checkin")
                if isinstance(mark, dict):  # the agent wrote first (public_checkins)
                    item["checkin"] = "finding" if mark.get("kind") == "finding" else "question"
                items.append(item)
                step, made = None, []
        elif role == "tool":
            name = str(msg.get("tool_name") or "")
            content = str(msg.get("content") or "")
            entry = calls.get(str(msg.get("tool_call_id") or ""))
            if entry is None and step is not None:
                entry = next((t for t in step["tools"] if t["name"] == name and not t["summary"]), None)
            files = made_files(name, content)
            made += [f for f in files if f not in made]
            if entry is not None:
                first = next((ln for ln in content.splitlines() if ln.strip()), "")
                entry["summary"] = _cap(shown_path(first), TOOL_SUMMARY_CAP)
                entry["ok"] = not content.lstrip().lower().startswith("error")
                entry["files"] = files
    if made:   # a turn that ended without a reply
        items.append({"kind": "reply", "ts": "", "text": "", "files": made})
    d = digest(row)
    first, last = d.first, d.last
    return {"id": str(row["id"]), "visitor": v.ref(d.typed_name), "lane": d.lane, "title": d.title(),
            "started": first.isoformat() if first else d.created_at,
            "last": last.isoformat() if last else d.updated_at, "items": items}
