"""What the agent's owner taught it — its lessons — brought in with the
messages they bear on.

Flight Deck writes them (flight_deck/agent_lessons.py) to
``~/.captain-claw/lessons.json``: rules, things to ask the owner first, and
facts, each with where it came from. Only those marked ``always`` are in
the agent's instructions; the rest would be lost in a long list, so each
turn gets the few its message is about (:meth:`LessonBook.relevant`): by its
words (FTS, as insights are matched) and by meaning (the agent's local
embedding model, when it has one), fused by rank. A lesson already in the
instructions is never repeated — an agent set up before lessons keeps its
rules there, and gains the ones its instructions had no room for.

A lesson taught as the answer to a question (an exam's "Teach it this")
keeps the question (``asked``) and is matched by it too: among a setup's
thousands of facts, an answer alone often shares too few words with the
question to make a turn's few — asked the same thing again, the agent
wouldn't get what it was taught.

The file is read again when it changes; the agent never writes it. While
serving, a second file joins it: the lessons the agent's manager approved
from users' chats (``serving.approved_lessons_file``), kept beside the
template's versions. A lesson in both counts once.

The knowledge bases attached to the agent bring their facts too: each a
file the knowledge tool keeps under ``kb-facts/`` (fetched from Flight Deck
when the base changes), read after the agent's own (:meth:`LessonBook.set_bases`)
and ranked with them. Each names its base (``kb``). A turn that may not read
knowledge bases — a public page's visitor's — gets none of them.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from captain_claw import retrieval
from captain_claw.logging import get_logger

log = get_logger(__name__)

CAPABILITY = "owner_lessons"      # /api/version: Flight Deck writes this agent's rules as lessons
from captain_claw import serving as _serving

PATH = _serving.agent_path("lessons.json")  # the template's lessons while serving
MAX_ITEMS = 6                     # lessons a turn gets, at most
MAX_CHARS = 1800                  # … and their characters
_CANDIDATES = 30                  # per ranking leg, before fusion
_COSINE_FLOOR = 0.35              # a meaning match counts only above this cosine …
_COSINE_REACH = 0.8               # … and within this share of the best one
_EMBED_BATCH = 256                # lessons embedded in one call, the first time they are needed
_LABELS = {"rule": "rule", "ask_first": "ask your owner first", "fact": "fact"}
BASES_FOLDER = "kb-facts"         # beside lessons.json: the attached knowledge bases' facts, a file each

Embed = Callable[[list[str]], Sequence[Sequence[float]]]


def _flat(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def _default_paths() -> list[Path]:
    """The agent's lessons file, and while serving the approved layer after it."""
    paths = [PATH]
    approved = _serving.approved_lessons_file()
    if approved is not None:
        paths.append(approved)
    return paths


def bases_folder() -> Path:
    """Where the attached knowledge bases' facts are kept, a file each."""
    return Path(PATH).expanduser().parent / BASES_FOLDER


def _asked(x: dict[str, Any]) -> str:
    return str(x.get("asked") or "").strip()


def _vector_key(x: dict[str, Any]) -> str:
    """What a lesson's vector is kept under: its id, and its question when it has one (the vector is of both)."""
    return f"{x['id']}?{_asked(x)}" if _asked(x) else str(x["id"])


def _read(path: Path) -> list[dict[str, Any]] | None:
    """A lessons file's items; None when it can't be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("Lessons unreadable", path=str(path))
        return None
    items = data.get("lessons") if isinstance(data, dict) else None
    return [x for x in items or [] if isinstance(x, dict) and str(x.get("text") or "").strip() and x.get("id")]


class LessonBook:
    """The lessons files, read when one changes, with a word index and the
    lessons' vectors (made on first need, kept by lesson) — scored together,
    as one matrix, since a setup keeps every fact it found (tens of
    thousands, scored with every message)."""

    def __init__(self, path: Path | None = None, *, paths: Sequence[Path] | None = None) -> None:
        chosen = list(paths) if paths is not None else ([path] if path is not None else _default_paths())
        self.paths = [Path(p).expanduser() for p in chosen]
        self.path = self.paths[0] if self.paths else (PATH).expanduser()
        self._own_paths = len(self.paths)                # the agent's own files; the knowledge bases' come after
        self._own = 0                                    # how many lessons are its own: the first ones
        self.lessons: list[dict[str, Any]] = []
        self._sig: tuple[tuple[int, int] | None, ...] | None = None
        self._db: sqlite3.Connection | None = None
        self._vectors: dict[str, Sequence[float]] = {}
        self._matrix: Any = None                         # the lessons' vectors, unit length, in their order
        self._folded: list[str] = []                     # each lesson's text, folded (retrieval.fold)
        self._word_rows: dict[str, int] = {}             # how many lessons hold a word
        self._lock = threading.Lock()

    def set_bases(self, paths: Sequence[Path]) -> None:
        """Read the attached knowledge bases' facts, one file each, after the
        agent's own lessons (read again when the list or a file changes)."""
        with self._lock:
            chosen = self.paths[:self._own_paths] + [Path(p) for p in paths]
            if chosen != self.paths:
                self.paths, self._sig = chosen, None

    def _load(self) -> None:
        stamps: list[tuple[int, int] | None] = []
        for p in self.paths:
            try:
                st = p.stat()
                stamps.append((st.st_mtime_ns, st.st_size))
            except OSError:
                stamps.append(None)
        if all(s is None for s in stamps):
            self.lessons, self._sig, self._db, self._own = [], None, None, 0
            return
        sig = tuple(stamps)
        if sig == self._sig:
            return
        lessons: list[dict[str, Any]] = []
        seen: set[str] = set()
        own = 0
        for n, (p, stamp) in enumerate(zip(self.paths, stamps, strict=True)):
            for x in (_read(p) or []) if stamp is not None else []:
                if str(x["id"]) not in seen:   # the first file's wins: the template's own, the agent's own
                    seen.add(str(x["id"]))
                    lessons.append(x)
            if n == self._own_paths - 1:
                own = len(lessons)
        self.lessons, self._own = lessons, own if self._own_paths else 0
        db = sqlite3.connect(":memory:", check_same_thread=False)
        db.execute("CREATE VIRTUAL TABLE lx USING fts5(text, section, doc, asked)")
        db.executemany("INSERT INTO lx(rowid, text, section, doc, asked) VALUES (?, ?, ?, ?, ?)",
                       [(n, x["text"], str((x.get("source") or {}).get("section") or ""),
                         str((x.get("source") or {}).get("doc") or ""), _asked(x))
                        for n, x in enumerate(self.lessons)])
        self._db = db
        self._vectors = {k: v for k, v in self._vectors.items() if k in {_vector_key(x) for x in self.lessons}}
        self._matrix = None
        self._folded = [retrieval.fold(f"{x['text']} {_asked(x)}") for x in self.lessons]
        self._word_rows = {}
        self._sig = sig
        log.info("Lessons loaded", lessons=len(self.lessons), from_bases=len(self.lessons) - self._own)

    def _by_words(self, query: str, upto: int) -> list[int]:
        terms = retrieval.query_terms(query, max_terms=12)
        if not terms or self._db is None or not upto:
            return []
        try:
            rows = self._db.execute(
                "SELECT rowid, text, section, asked FROM lx WHERE lx MATCH ? AND rowid < ? ORDER BY bm25(lx) LIMIT ?",
                ("{text section asked} : (" + retrieval.fts_match(terms) + ")", upto, _CANDIDATES)).fetchall()
        except sqlite3.Error as exc:
            log.debug("Lessons word search failed", error=str(exc))
            return []
        rare = max(1, int(len(self.lessons) * 0.02))
        out: list[int] = []
        for rowid, text, section, asked in rows:
            hits = retrieval.matched_terms(terms, text, section, asked)
            # Two words of the message, its only word, or one word few lessons have.
            if len(hits) >= 2 or (len(terms) == 1 and hits) or (len(hits) == 1 and self._rows_with(hits[0]) <= rare):
                out.append(int(rowid))
        return out

    def _rows_with(self, term: str) -> int:
        word = retrieval.fold(term)
        if word not in self._word_rows:
            self._word_rows[word] = sum(1 for text in self._folded if word in text)
        return self._word_rows[word]

    def _lesson_matrix(self, embed: Embed, dims: int) -> Any:
        """The lessons' vectors as rows of unit length (a zero vector stays
        zero), embedding those without one first, a batch at a time. Vectors
        of another size than the query's — the embedding model changed — are
        made again."""
        import numpy as np

        if any(len(v) != dims for v in self._vectors.values()):
            self._vectors, self._matrix = {}, None
        todo = [x for x in self.lessons if _vector_key(x) not in self._vectors]
        for at in range(0, len(todo), _EMBED_BATCH):
            batch = todo[at:at + _EMBED_BATCH]
            # A lesson taught as an answer: its question with it, so the same thing asked again is close.
            texts = [f"{_asked(x)}\n{x['text']}" if _asked(x) else x["text"] for x in batch]
            for x, vec in zip(batch, embed(texts), strict=True):
                self._vectors[_vector_key(x)] = vec
        if self._matrix is None or todo:
            rows = np.asarray([self._vectors[_vector_key(x)] for x in self.lessons], dtype=np.float32)
            norms = np.linalg.norm(rows, axis=1, keepdims=True)
            self._matrix = rows / np.where(norms == 0, 1.0, norms)
        return self._matrix

    def _by_meaning(self, query: str, embed: Embed | None, upto: int) -> list[int]:
        if embed is None or not self.lessons or not upto:
            return []
        try:
            import numpy as np

            (qv,) = embed([query])
            q = np.asarray(qv, dtype=np.float32)
            matrix = self._lesson_matrix(embed, len(q))
        except Exception as exc:
            log.debug("Lessons meaning search unavailable", error=str(exc))
            return []
        norm = float(np.linalg.norm(q))
        if not norm:
            return []
        scores = matrix[:upto] @ (q / norm)
        top = np.argsort(-scores, kind="stable")[:_CANDIDATES]
        best = float(scores[top[0]]) if len(top) else 0.0
        return [int(n) for n in top if scores[n] >= _COSINE_FLOOR and scores[n] >= best * _COSINE_REACH]

    def relevant(self, query: str, *, instructions: str = "", embed: Embed | None = None,
                 limit: int = MAX_ITEMS, budget: int = MAX_CHARS, bases: bool = True) -> list[dict[str, Any]]:
        """The lessons *query* bears on, best first — none already in
        *instructions* — within *limit* items and *budget* characters; the
        agent's own only, without *bases* (its knowledge bases' facts left out)."""
        with self._lock:
            self._load()
            if not self.lessons or not query.strip():
                return []
            upto = len(self.lessons) if bases else self._own
            ranks = retrieval.rrf([[str(n) for n in self._by_words(query, upto)],
                                   [str(n) for n in self._by_meaning(query, embed, upto)]])
            given = _flat(instructions)
            out: list[dict[str, Any]] = []
            used = 0
            for key, _score in sorted(ranks.items(), key=lambda kv: -kv[1]):
                x = self.lessons[int(key)]
                if given and _flat(x["text"]) in given:
                    continue
                if used + len(x["text"]) > budget and out:
                    break
                out.append(x)
                used += len(x["text"])
                if len(out) >= limit:
                    break
            return out


def note(lessons: list[dict[str, Any]]) -> str:
    """The lessons as a turn's context note."""
    if not lessons:
        return ""
    lines = ["Your owner's lessons that bear on this message — rules they set and facts they taught you. "
             "Follow them as you follow your instructions; where one names its document and section, read that "
             "section (knowledge tool) when the details matter:"]
    if any(x.get("kb") for x in lessons):
        lines[0] = lines[0].replace("facts they taught you.", "facts they taught you, and facts from your knowledge "
                                    "bases (named with each; read one as doc=\"<knowledge base>/<document>\").")
    for x in lessons:
        src = x.get("source") or {}
        kb = str(x.get("kb") or "")
        doc = f"{kb}/{src['doc']}" if kb and src.get("doc") else src.get("doc") or ""
        where = (f" (from {doc}{' — ' + src['section'] if src.get('section') else ''})" if doc
                 else f" (from the knowledge base {kb})" if kb else "")
        lines.append(f"- [{_LABELS.get(str(x.get('kind')), 'rule')}] {x['text']}{where}")
    return "\n".join(lines)


_BOOK: LessonBook | None = None
_BOOK_LOCK = threading.Lock()


def get_book() -> LessonBook:
    global _BOOK
    with _BOOK_LOCK:
        if _BOOK is None:
            _BOOK = LessonBook()
        return _BOOK

