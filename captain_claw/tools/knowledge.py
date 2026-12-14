"""Knowledge tool — find things in the documents the agent's owner gave it.

Flight Deck's setup (flight_deck/agent_preset) puts each document whole in
the workspace's knowledge/ folder: one file, or an overview and its parts
(``<name>-part-NN.md``), with a section map (``<name>.map.md``), all listed
in INDEX.md. Semantic memory indexes them, but only its passive note
reached that index: three short snippets a turn, searched with the user's
words, among past conversations. This tool searches the knowledge alone,
with the agent's own words — keywords and meaning together, the exact code,
amount or phrase first — and gives each hit as a whole passage with its
document, section and lines; it reads a whole section by its title, and a
document's outline. No model is called. Without the index (semantic memory
off, or not caught up yet) it reads the files itself.

It also takes new documents in (``add``): a file the user hands the agent in
a chat — PDF, Word, Excel, PowerPoint, CSV, Markdown, text, HTML — goes into
its knowledge as a setup would put it there (Flight Deck writes it: parts, a
section map, a spreadsheet's tables, the index), not read for rules; a
picture or a scan the agent reads first and adds as text.

A book made from a PDF is read by the subsections its outline finds
(agent_preset_outline), a title its chapters share by its path, without the
PDF's page heads; a hit in the owner's rules or the glossary is the items
that match, not the list around them. Before a turn the agent is shown the
sections its message bears on (``pointers``): a model left to itself
answers what it thinks it knows, without looking.

The owner's documents are the owner's to change: a shared agent's member or
a public page's visitor (a process agent's, ``speaker.allowed_tools``) reads
them — search, section, outline, list — and never adds to them; any other
speaker's turn is refused.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from captain_claw import retrieval
from captain_claw.logging import get_logger
from captain_claw.tools.registry import Tool, ToolResult

log = get_logger(__name__)

FOLDER = "knowledge"
PASSAGE_CHARS = 1800     # one search hit, as a passage
SECTION_CHARS = 12_000   # one page of a section
OUTLINE_ENTRIES = 400
OUTLINE_SHOWN = 150      # a whole outline: the levels of its tree that fit this many, the rest counted
MAX_RESULTS = 10
LIST_ITEMS = 4           # of the owner's rules or the glossary, the items one hit gives
LIST_HITS = 4            # of either list, the hits looked at for its one passage
# A message's note names up to POINTERS sections, each scoring POINTER_MIN at least (the search's
# score, words and meaning weighed as below). Measured over exam questions on a large set of
# documents: a small model given a pointer nearly always looked, and without one answered from what
# it knew about a third of the time — so the floor decides who looks — and it mostly opened a
# section the note named, the right one or not, so the names decide where. Five at 0.66 name the
# right section for about seven in ten of them, and pass over chat that isn't about the documents
# as often as a lower floor did under the index's own weights. The floor goes with SEARCH_WORDS and
# SEARCH_MEANING: change those and it has to be measured again.
POINTERS = 5
POINTER_MIN = 0.66
_POINTER_MIN_CHARS = 12  # a message shorter than this ("thanks", "ok") gets none
_BASES_TTL = 30.0        # the knowledge bases attached to the agent: asked again after this (and every turn)
_BASES_NOTE_CHARS = 900  # the turn's line naming them, at most
_BASES_NOTE_TABLES = 6   # a base's tables named in it, at most (list_tables gives them all)
_DECK_TIMEOUT = 20.0     # a call to Flight Deck for a knowledge base
_TURN_TIMEOUT = 3.0      # … before a turn (which knowledge bases, the pointers): the turn doesn't wait long
_TURN_REUSE = 5.0        # the knowledge bases asked this long ago are this turn's still (the lessons asked first)
_FACTS_TIMEOUT = 10.0    # a knowledge base's facts, fetched when it changed (once, then kept)
_KB_ID = re.compile(r"[0-9a-f]{24}")
_GROW_LINES = 12         # a paragraph, at most this many lines each way of a line
_WEAKEST = 0.5           # a hit under this share of the best one's score is left out
# A search of the documents scores a passage by its words (bm25) and by its meaning (the embedding
# model's vectors). SEARCH_WORDS and SEARCH_MEANING weigh the two, and SEARCH_POOL is how many of each
# signal's best are scored. Words weigh more: the model that runs in-process is small, and over a few
# hundred questions on a large set of documents its vectors alone ranked the right document first for
# 56%, the words alone for 82% — and for 73% against 39% of the ones put as a situation, in other
# words than the document's. The index's own weights (memory.search) stay what conversations are
# recalled by. A pool of 80 left out passages that scored well on one signal only.
SEARCH_WORDS = 0.65
SEARCH_MEANING = 0.35
SEARCH_POOL = 400
# INDEX.md's lines (agent_preset.write_knowledge): "- [Title](file.md)", then " — summary", " (how it is
# used)", " — N parts", " — section map: name.map.md", each when it has one.
_INDEX_LINE = re.compile(r"^- \[(?P<title>.+?)\]\((?P<file>[^)\s]+\.md)\)(?P<rest>.*)$")
_NOT_DOCS = {"INDEX.md", "glossary.md", "owner-rules.md", "facts.md"}
# Searched too, though not documents (facts.md: a knowledge base's facts — flight_deck/knowledge_bases).
_EXTRAS = ("glossary.md", "owner-rules.md", "facts.md")
_TEXT_EXTS = {".md", ".txt"}
# A phrase in quotes is required word for word. An apostrophe is no quote: a single quote opens a
# phrase only where no word runs into it and closes one only where none runs on ("we've found it,
# and she's sure" quotes nothing — read as one, it asked every passage for those forty characters).
_QUOTED = re.compile(r"[\"“”]([^\"“”]{3,})[\"“”]|(?<!\w)['‘]((?:[^'‘’\n]|['’](?=\w)){3,}?)['’](?!\w)")


def _quoted(query: str) -> list[str]:
    """The phrases *query* puts in quotes."""
    return [a or b for a, b in _QUOTED.findall(query)]


def _unquoted(query: str, keep: bool = False) -> str:
    """*query* without its quoted phrases — with *keep*, without their quote marks only."""
    return _QUOTED.sub(lambda m: f" {m[1] or m[2]} " if keep else " ", query)
_ADDABLE = (".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv", ".html", ".htm")
_PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic")
_SCAN_PAGES = 12          # a scanned PDF's pages turned into pictures for the agent to read, at most
_USES = ("auto", "reference", "rules", "procedures", "templates")
# What a chat upload's saved name adds to the user's (web/rest_file_upload): "-20261028-215500-a1b2c3".
_UPLOAD_STAMP = re.compile(r"-\d{8}-\d{6}-[0-9a-f]{6}(?=\.[A-Za-z0-9]+$)")


@dataclass
class _Doc:
    """A document in knowledge/: its title and the files its text is in,
    in order (one, or its parts); its text and sections once read."""
    title: str
    file: str
    summary: str = ""
    files: list[str] = field(default_factory=list)
    text: str = ""
    starts: dict[str, tuple[int, int]] = field(default_factory=dict)  # file → (offset in text, file line of its body)
    sections: list[dict] = field(default_factory=list)
    loaded: bool = False


def _body_start(raw: str) -> int:
    """Where a setup file's text begins: after the head it was given
    (``# Title`` … ``---``); a file of one's own is all text."""
    if raw.startswith("# "):
        sep = raw.find("\n---\n", 0, 4000)
        if sep >= 0:
            at = sep + len("\n---\n")
            while raw.startswith("\n", at):
                at += 1
            return at
    return 0


def _norm(s: str) -> str:
    return " ".join(str(s or "").casefold().split())


def _name(s: str) -> str:
    """A document's or section's name to compare: its words alone."""
    return " ".join(re.sub(r"[\W_]+", " ", str(s or "").casefold()).split())


def _shown(text: str) -> str:
    """*text* without a PDF's running page heads and numbers, or the
    pictures a page kept inside it as data."""
    from captain_claw.flight_deck.agent_preset_outline import page_furniture, without_embedded

    return "\n".join(x for x in without_embedded(text).split("\n") if not page_furniture(x))


def pointer_note(pointers: list[dict]) -> str:
    """The turn's note naming the sections its message bears on (``KnowledgeTool.pointers``)."""
    if not pointers:
        return ""
    lines = ["Your owner's documents look like they cover this message. Look it up before you answer from what you "
             "know — knowledge, action=section (or search):"]
    for p in pointers:
        inside = p["where"].removeprefix(f"{p['doc']} › ")
        place = f" — in the knowledge base “{p['kb_name']}”" if p.get("kb_name") else ""
        lines.append(f"- {inside}{place} (doc={p.get('doc_ref') or p['doc']!r}, "
                     f"section={p.get('ref') or p['section'] or inside!r})")
    return "\n".join(lines)


def bases_note(bases: list[dict], left_out: list[str] | tuple = ()) -> str:
    """The turn's line naming the knowledge bases attached to the agent
    (flight_deck/knowledge_bases): shared documents it searches with its own
    — and, *left_out*, those it reaches but doesn't search, past the most an
    agent searches (a group shared with its owner grew)."""
    if not bases:
        return ""
    named, any_tables = [], False
    rooms = [str(b["name"]) for b in bases if b.get("tokens")]

    def one(b: dict, titled: bool) -> str:
        nonlocal any_tables
        n = int(b.get("docs") or 0)
        titles = [str(t) for t in b.get("titles") or [] if t][:6] if titled else []
        more = ", …" if n > len(titles) else ""
        tables = [str(t) for t in b.get("tables") or [] if t][:_BASES_NOTE_TABLES]
        held = max(int(b.get("table_count") or 0), len(tables))
        any_tables = any_tables or bool(tables)
        return (f"“{b['name']}” ({n} document{'s' if n != 1 else ''}"
                + (f": {', '.join(titles)}{more}" if titles else "")
                + (f"; tables {', '.join('kb:' + t for t in tables)}{', …' if held > len(tables) else ''}"
                   if tables else "") + ")")

    # Attached itself: with its first titles. Reached through a group only:
    # named under the group, without titles (a group may hold a dozen).
    groups: dict[str, list[dict]] = {}
    for b in bases:
        if b.get("direct", True) or not b.get("groups"):
            named.append(one(b, True))
        for g in b.get("groups") or []:
            groups.setdefault(str(g), []).append(b)
    for g, held_in in groups.items():
        named.append(f"the group “{g}”: " + ", ".join(one(b, False) for b in held_in))
    lead = "Knowledge bases attached to you — shared documents, kept for you and other agents: "
    listing = "; ".join(named)
    how = (". The knowledge tool searches them together with your own documents (each passage says where it is "
           "from); name a document in one as doc='<knowledge base>/<document>'"
           + (", and search only one knowledge base or group with within='<its name>'." if groups or len(bases) > 2
              else "."))
    tables = (" Their spreadsheets' tables are read with the datastore tool as table='kb:<table>' "
              "(read-only) — for exact values, query them." if any_tables else "")
    left = [str(n) for n in left_out if n]
    if left:
        tables += (f" Not searched: {_names(left[:6])}{' and more' if len(left) > 6 else ''} — you reach "
                   f"{len(bases) + len(left)} knowledge bases and search at most {len(bases)}; if one of those is "
                   "needed, tell the user to detach some from you.")
    tokens = (f" {_names(rooms)} {'is a data room' if len(rooms) == 1 else 'are data rooms'} anonymized: every name, "
              "company, address and number in it is a token such as ⟦ORG_7⟧ (⟦ORG_7:2⟧ is another spelling of the "
              "same one). Keep tokens exactly as written in your answers and files, match parties by the number, "
              "and never guess who a token is — the person reads your answer with the real names."
              if rooms else "")
    # How to search them, how to query the tables and what the tokens are
    # are kept whole (the token rule on top of the note's size): the list of
    # bases is cut first.
    room = _BASES_NOTE_CHARS - len(lead) - len(how) - len(tables)
    if len(listing) > room:
        listing = listing[:max(0, room - 1)].rstrip(" ;,(") + "…"
    return lead + listing + how + tables + tokens


def _named_base(bases: list[dict], within: str) -> bool:
    """Whether *within* names an attached knowledge base or a group of them."""
    want = " ".join(within.split()).casefold()
    return any(str(b.get("name") or "").casefold() == want
               or want in (str(g).casefold() for g in b.get("groups") or []) for b in bases)


def _names(names: list[str]) -> str:
    quoted = [f"“{n}”" for n in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def knowledge_note(pointers: list[dict], bases: list[dict], left_out: list[str] | tuple = ()) -> str:
    """The turn's knowledge note: the attached knowledge bases, then the sections the message bears on."""
    return "\n\n".join(x for x in (bases_note(bases, left_out), pointer_note(pointers)) if x)


def _marks(query: str) -> list[str]:
    """The query's exact things — a code, an amount, a name in capitals
    (``LITELLM_PROXY_URL``, ``14``, ``RMA``) — that a passage holding them
    should rank for, above passages that only share its words."""
    return [t for t in re.findall(r"[\w./-]+", query)
            if re.search(r"\d|_", t) or re.fullmatch(r"[A-Z]{2,}[\w-]*", t)]



def _keep_facts(folder: Path, kb_id: str, path: Path, body: dict) -> None:
    """A knowledge base's facts as a lessons file, in place of its earlier version's."""
    import json

    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps({"version": 1, "kb": kb_id, "kb_version": int(body.get("version") or 0),
                               "name": str(body.get("name") or ""), "lessons": body["lessons"]},
                              ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    for old in folder.glob(f"{kb_id}-v*.json"):
        if old != path:
            old.unlink(missing_ok=True)

class KnowledgeTool(Tool):
    """Search and read the documents in the workspace's knowledge/ folder."""

    name = "knowledge"
    timeout_seconds = 300.0  # adding a long PDF; a long document's first read
    description = (
        "Search and read the documents your owner gave you — your knowledge/ folder (the setup's documents, "
        "however long), and any knowledge base attached to you (shared documents) — and keep new ones in your "
        "folder. Use it before you answer from memory, and when you need the "
        "exact wording, number or steps. The rules, skills, facts and terms your owner's setup gave you are a "
        "short version that names the document and section each came from: read that section here to check "
        "one or get its details. "
        "Actions: 'search' (query, optionally one doc: the best passages, each with its document, "
        "section and lines; put an exact phrase or code in quotes to require it), 'section' (doc + section "
        "title: that section's whole text), 'outline' (doc: its sections; with section, just that part), "
        "'list' (the documents), 'add' (when the user gives you a file and asks you to keep it, learn it or "
        "put it in your knowledge: path — PDF, Word, Excel, PowerPoint, CSV, Markdown, text or HTML; for a "
        "picture, screenshot or scan read its text first and pass it as text with a name; optional title and "
        "note on what it is. It is searchable at once; it isn't read for rules or skills — your owner can do "
        "that in Way of working)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["search", "section", "outline", "list", "add"],
                       "description": "search = find passages; section = read one section whole; "
                                      "outline = a document's sections; list = the documents; "
                                      "add = keep a file (or a picture's text) in your knowledge."},
            "query": {"type": "string", "description": "What to find, in your own words (search)."},
            "doc": {"type": "string",
                    "description": "A document's title or file name: search only it, or read its section/outline. "
                                   "In a knowledge base: '<knowledge base>/<document>'."},
            "within": {"type": "string",
                       "description": "search: only one knowledge base attached to you, or one group of them, by "
                                      "its name (your own documents are left out)."},
            "section": {"type": "string", "description": "A section's title, as the outline or a search hit gives it "
                                                         "(with its parents, 'Chapter › Summary', when titles repeat)."},
            "page": {"type": "integer", "description": "A long section's page (section; default 1)."},
            "limit": {"type": "integer", "description": f"Passages for search (default 5, at most {MAX_RESULTS})."},
            "path": {"type": "string", "description": "add: the file to keep (one the user gave you)."},
            "text": {"type": "string", "description": "add: the text to keep instead of a file — what a picture "
                                                      "or scan says, as you read it (Markdown)."},
            "name": {"type": "string", "description": "add: its file name (with text: required, e.g. receipt.md; "
                                                      "with a path: to keep it under another name)."},
            "title": {"type": "string", "description": "add: its title (default: from its name)."},
            "note": {"type": "string", "description": "add: what it is, in a sentence, as the user put it."},
            "use": {"type": "string", "enum": list(_USES),
                    "description": "add: how to use it — reference (look things up), rules, procedures, "
                                   "templates, or auto."},
        },
        "required": ["action"],
    }

    def __init__(self) -> None:
        super().__init__()
        self._docs: dict[str, tuple[tuple, _Doc]] = {}   # file → (its files' signature, the document)
        self._loading = threading.Lock()                 # one document's text read at a time (``_load``)
        self._bases: tuple[float, list[dict]] = (0.0, [])  # (when asked, the knowledge bases attached)
        self.left_out: list[str] = []                    # … and those it reaches but doesn't search (their names)

    # ── Where the knowledge is ────────────────────────────────────────

    def _folder(self) -> Path | None:
        from captain_claw import serving

        if serving.active():  # the template's documents, read-only
            base = serving.template_workspace()
            return base / FOLDER if base and (base / FOLDER).is_dir() else None
        agent = getattr(self, "_agent", None)
        semantic = getattr(getattr(agent, "memory", None), "semantic", None)
        for base in (getattr(semantic, "workspace_path", None), getattr(agent, "workspace_base_path", None)):
            if base and (Path(base) / FOLDER).is_dir():
                return Path(base) / FOLDER
        return None

    def has_knowledge(self) -> bool:
        """Whether the tool is any use (the registry shows it only then):
        under Flight Deck always — it takes documents in — else when there is
        something to search."""
        from captain_claw import fd_client, serving

        if fd_client.is_under_flight_deck() and not serving.active():
            return True
        folder = self._folder()
        try:
            return folder is not None and any(p.suffix in _TEXT_EXTS for p in folder.iterdir())
        except OSError:
            return False

    # ── Knowledge bases attached to the agent (served by Flight Deck) ──

    @staticmethod
    def _bases_allowed() -> bool:
        """Whether this turn reads knowledge bases: under Flight Deck, not a
        served user's process, and not a public page's visitor (none are
        attached to public agents yet)."""
        from captain_claw import fd_client, serving, speaker

        if not fd_client.is_under_flight_deck() or serving.active():
            return False
        return not speaker.is_public_principal(speaker.current())

    async def bases(self, fresh: bool = False, within: float = 0.0) -> list[dict]:
        """The knowledge bases attached to this agent (id, name, version,
        docs, titles) — asked again after ``_BASES_TTL``, or now (*fresh*,
        once a turn: unless asked less than *within* seconds ago); none when
        Flight Deck can't be asked. Flight Deck checks the attachment on
        every call besides."""
        if not self._bases_allowed():
            return []
        at, got = self._bases
        age = time.monotonic() - at if at else _BASES_TTL
        if (fresh and age >= within) or age >= _BASES_TTL:
            status, body = await self._deck("GET", "/fd/kb/agent/attached", timeout=_TURN_TIMEOUT)
            got = [b for b in body.get("bases") or [] if isinstance(b, dict) and b.get("name")] if status == 200 else []
            self._bases = (time.monotonic(), got)
            self.left_out = [str(n) for n in body.get("left_out") or [] if n][:50] if status == 200 else []
        return got

    async def base_facts(self) -> list[Path] | None:
        """The attached knowledge bases' facts, a lessons file each for the
        lesson book to read beside the agent's own (lessons.py) — fetched
        from Flight Deck when a base's version moved, else the file kept
        (the last one it had, when Flight Deck can't give the new one).
        None when this turn reads no knowledge bases."""
        if not self._bases_allowed():
            return None
        from captain_claw import lessons

        folder = lessons.bases_folder()
        out: list[Path] = []
        for b in await self.bases(fresh=True):
            kb_id, version = str(b.get("id") or ""), int(b.get("version") or 0)
            if not _KB_ID.fullmatch(kb_id):
                continue
            path = folder / f"{kb_id}-v{version}.json"
            if not path.is_file():
                status, body = await self._deck("GET", f"/fd/kb/agent/facts?kb={kb_id}", timeout=_FACTS_TIMEOUT)
                if status == 200 and isinstance(body.get("lessons"), list):
                    await asyncio.to_thread(_keep_facts, folder, kb_id, path, body)
                else:
                    kept = sorted(folder.glob(f"{kb_id}-v*.json"), key=lambda p: p.stat().st_mtime) if folder.is_dir() else []
                    path = kept[-1] if kept else None
            if path is not None:
                out.append(path)
        return out

    def bases_seen(self) -> list[dict]:
        """The knowledge bases this turn found attached (``bases``), when it may read them."""
        return self._bases[1] if self._bases_allowed() else []

    async def _deck(self, method: str, route: str, payload: dict | None = None,
                    timeout: float = _DECK_TIMEOUT) -> tuple[int, dict]:
        """Ask Flight Deck, as this agent: (status, body) — (0, {}) when it can't be reached."""
        import httpx

        from captain_claw import fd_client

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
                                         trust_env=False) as client:
                resp = await client.request(method, f"{fd_client.flight_deck_base()}{route}", json=payload,
                                            headers=fd_client.flight_deck_headers())
            try:
                body = resp.json()
            except ValueError:
                body = {}
            return resp.status_code, body if isinstance(body, dict) else {}
        except Exception as exc:  # noqa: BLE001 — a knowledge base out of reach is a search without it
            log.debug("knowledge base call failed", route=route, error=str(exc))
            return 0, {}

    @staticmethod
    def _in_base(bases: list[dict], doc: str) -> bool:
        """Whether *doc* names a knowledge base's document: "<knowledge base>/<document>"."""
        return any(doc.casefold().startswith(f"{b['name']}/".casefold()) for b in bases)

    async def _base_passages(self, query: str, doc: str, limit: int,
                             timeout: float = _DECK_TIMEOUT, within: str = "") -> list[dict] | None:
        """Passages from the attached knowledge bases (only *within*'s, given
        a base's or a group's name), each naming its own (``kb_name``, and
        ``doc_ref`` to read it by); None when *doc* names none of their documents."""
        ask = {"query": query, "doc": doc, "limit": limit, **({"within": within} if within else {})}
        status, body = await self._deck("POST", "/fd/kb/agent/search", ask, timeout=timeout)
        if status == 404:
            return None
        return [{**p, "doc_ref": f"{p['kb_name']}/{p['doc']}" if p.get("doc") else ""}
                for p in body.get("passages") or [] if isinstance(p, dict) and p.get("text")] if status == 200 else []

    async def _base_read(self, action: str, doc: str = "", section: str = "", page: int = 1) -> str | None:
        """A list, outline or section from the attached knowledge bases; None when *doc* names none."""
        status, body = await self._deck("POST", "/fd/kb/agent/read",
                                        {"action": action, "doc": doc, "section": section, "page": page})
        if status == 200:
            return str(body.get("content") or "")
        if status == 404:
            return None
        detail = body.get("detail") if isinstance(body.get("detail"), str) else ""
        return f"(The knowledge bases couldn't be read just now{': ' + detail if detail else ''}.)"

    def documents(self, folder: Path) -> list[_Doc]:
        """The documents in *folder* (``_documents``), for the knowledge browser."""
        return self._documents(folder)

    def load(self, folder: Path, doc: _Doc) -> _Doc:
        """A document's text and sections (``_load``), for the knowledge browser."""
        return self._load(folder, doc)

    def where(self, doc: _Doc, offset: int) -> tuple[str, int]:
        """The file and line of *offset* in *doc*'s text."""
        return self._where(doc, offset)

    def _documents(self, folder: Path) -> list[_Doc]:
        """The documents: INDEX.md's, in its order, then any other file put there."""
        listed: list[_Doc] = []
        try:
            index = (folder / "INDEX.md").read_text(encoding="utf-8")
        except OSError:
            index = ""
        try:
            files = sorted(e.name for e in os.scandir(folder) if e.is_file())
        except OSError:
            files = []
        # The folder is listed once (a knowledge base holds thousands of files):
        # each document's parts by its stem — what ``<stem>-part-*.md`` matches.
        parts_of: dict[str, list[str]] = {}
        for name in files:
            if name.endswith(".md"):
                for at in (m.start() for m in re.finditer("-part-", name)):
                    parts_of.setdefault(name[:at], []).append(name)
        present = set(files)
        for line in index.splitlines():
            m = _INDEX_LINE.match(line.strip())
            if not m or m["file"] not in present:
                continue
            parts = parts_of.get(Path(m["file"]).stem) or []
            rest = re.sub(r" — section map: \S+$", "", m["rest"].rstrip())
            rest = re.sub(r" \([^()]*\)$", "", re.sub(r" — \d+ parts$", "", rest))
            listed.append(_Doc(title=m["title"], file=m["file"], summary=rest[3:] if rest.startswith(" — ") else "",
                               files=parts or [m["file"]]))
        owned = {f for d in listed for f in (d.file, *d.files)}
        for name in files:
            if (Path(name).suffix in _TEXT_EXTS and name not in owned and name not in _NOT_DOCS
                    and not name.endswith(".map.md") and not re.search(r"-part-\d+\.md$", name)):
                listed.append(_Doc(title=Path(name).stem, file=name, files=[name]))
        return [self._cached(folder, d) for d in listed]

    def _cached(self, folder: Path, doc: _Doc) -> _Doc:
        sig = (doc.title, doc.summary,
               *((f, (folder / f).stat().st_mtime_ns) for f in doc.files if (folder / f).is_file()))
        hit = self._docs.get(doc.file)
        if hit and hit[0] == sig:
            return hit[1]
        self._docs[doc.file] = (sig, doc)
        return doc

    def _load(self, folder: Path, doc: _Doc) -> _Doc:
        """The document's text, from its files, and its sections — once,
        however many searches ask at the same time (the deck's tool for a
        knowledge base serves many agents)."""
        if doc.loaded:
            return doc
        with self._loading:
            if doc.loaded:
                return doc
            from captain_claw.flight_deck.agent_preset_outline import outline, without_embedded

            pieces: list[str] = []
            starts: dict[str, tuple[int, int]] = {}
            at = 0
            for name in doc.files:
                try:
                    raw = (folder / name).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                start = _body_start(raw)
                # A document kept before setups left embedded pictures out: read without them
                # (its lines stay its lines, so a search hit's line still finds its place).
                body = without_embedded(raw[start:]).rstrip()
                starts[name] = (at, raw.count("\n", 0, start) + 1)
                pieces.append(body)
                at += len(body) + 2
            text = "\n\n".join(pieces)
            sections: list[dict] = []
            parents: list[dict] = []
            for s in outline(text):
                while parents and parents[-1]["level"] >= s["level"]:
                    parents.pop()
                sections.append({**s, "path": [p["title"] for p in parents]})
                parents.append(s)
            doc.text, doc.starts, doc.sections = text, starts, sections
            doc.loaded = True
        return doc

    def _find_doc(self, docs: list[_Doc], name: str, folder: Path | None = None) -> _Doc | None:
        """The document *name* means: by title or file, however it is
        written ("Valuation 5ed McKinsey.md" is valuation-5ed-mckinsey.md —
        how the owner's rules cite one), else glossary.md or owner-rules.md
        (in *folder*) as one of their own."""
        want = _name(Path(name).stem if name.lower().endswith(".md") else name)
        if not want:
            return None
        # A part's own file (a search hit names "knowledge/<doc>-part-3.md") is its document too.
        for test in (lambda d: _name(d.title) == want or _name(Path(d.file).stem) == want
                     or any(_name(Path(f).stem) == want for f in d.files),
                     lambda d: _name(d.title).startswith(want) or _name(d.file).startswith(want),
                     lambda d: want in _name(d.title) or want in _name(d.file)):
            found = [d for d in docs if test(d)]
            if found:
                return found[0]
        extra = next((f for f in _EXTRAS if _name(Path(f).stem) == want), None)
        if folder is not None and extra and (folder / extra).is_file():
            return self._cached(folder, _Doc(title=Path(extra).stem, file=extra, files=[extra]))
        return None

    # ── Positions ─────────────────────────────────────────────────────

    def _offset(self, doc: _Doc, file: str, line: int) -> int | None:
        """Where *line* (1-based) of *file* is in the document's text."""
        if file not in doc.starts:
            return None
        at, first = doc.starts[file]
        rel = max(0, line - first)
        pos, n = at, 0
        while n < rel:
            nxt = doc.text.find("\n", pos)
            if nxt < 0:
                break
            pos, n = nxt + 1, n + 1
        return pos

    def _where(self, doc: _Doc, offset: int) -> tuple[str, int]:
        """The file and line (1-based) of *offset* in the document."""
        file = next((f for f, (at, _) in sorted(doc.starts.items(), key=lambda kv: -kv[1][0]) if at <= offset),
                    doc.files[0])
        at, first = doc.starts.get(file, (0, 1))
        return file, first + doc.text.count("\n", at, offset)

    @staticmethod
    def _section_at(doc: _Doc, offset: int) -> dict | None:
        """The deepest section *offset* is in."""
        best = None
        for s in doc.sections:
            if s["start"] <= offset < s["end"] and (best is None or s["level"] >= best["level"]):
                best = s
        return best

    # ── Actions ───────────────────────────────────────────────────────

    async def execute(self, action: str, query: str | None = None, doc: str | None = None,
                      section: str | None = None, page: int | None = None, limit: int | None = None,
                      path: str | None = None, text: str | None = None, name: str | None = None,
                      title: str | None = None, note: str | None = None, use: str | None = None,
                      within: str | None = None, **kwargs: Any) -> ToolResult:
        from captain_claw import speaker

        p = speaker.current()
        if p is not None:
            if "knowledge" not in speaker.allowed_tools(p):
                return ToolResult(success=False, error="The owner's documents aren't available in this conversation.")
            if str(action or "").strip().lower() not in speaker.KNOWLEDGE_READ_ACTIONS:
                return ToolResult(success=False, error=speaker.KNOWLEDGE_READ_ONLY_MESSAGE)
        if action == "add":
            from captain_claw import serving

            if serving.active():
                return ToolResult(success=False, error=serving.READ_ONLY_REFUSED)
            try:
                return await self._add(path or "", text or "", name or "", title or "", note or "",
                                       use or "auto", kwargs.get("_runtime_base_path"))
            except Exception as exc:
                log.warning("knowledge add failed", exc_info=True)
                return ToolResult(success=False, error=f"Couldn't add it to your knowledge: {exc}")
        folder = self._folder()
        bases = await self.bases() if action in ("list", "search", "section", "outline") else []
        if folder is None and not bases:
            return ToolResult(success=False, error="You have no knowledge/ folder: your owner hasn't given you documents.")
        docs = await asyncio.to_thread(self._documents, folder) if folder is not None else []
        try:
            if action == "list":
                listed = [self._list(docs)] if folder is not None else []
                if bases:
                    listed.append(await self._base_read("list") or "")
                return ToolResult(success=True, content="\n\n".join(x for x in listed if x))
            if action == "search":
                if not (query or "").strip():
                    return ToolResult(success=False, error="'query' is required for search.")
                if (within or "").strip() and not bases:
                    return ToolResult(success=False, error="No knowledge base is attached to you: 'within' names one.")
                return ToolResult(success=True, content=await self._search(
                    folder, docs, query.strip(), doc or "", max(1, min(MAX_RESULTS, int(limit or 5))), bases,
                    within=(within or "").strip()))
            if action in ("section", "outline"):
                in_base = bool(bases) and self._in_base(bases, doc or "")
                target = None if in_base or folder is None else self._find_doc(docs, doc or "", folder)
                if target is None and bases and (doc or "").strip():
                    got = await self._base_read(action, doc.strip(), (section or "").strip(), int(page or 1))
                    if got is not None:
                        if action == "section" and not (section or "").strip():
                            return ToolResult(success=False, error="'section' is required — a title from the outline.")
                        return ToolResult(success=True, content=got)
                if target is None:
                    known = self._list(docs) if folder is not None else ""
                    if bases:
                        known += (" Knowledge bases attached to you: "
                                  + ", ".join(f"“{b['name']}”" for b in bases) + " (action=list shows their documents).")
                    return ToolResult(success=False, error=(f"No document matches {doc!r}. " if doc else
                                                            "Name a document ('doc'). ") + known.strip())
                await asyncio.to_thread(self._load, folder, target)
                if action == "outline":
                    return ToolResult(success=True, content=self._outline(target, section or ""))
                if not (section or "").strip():
                    return ToolResult(success=False, error="'section' is required — a title from the outline.")
                return ToolResult(success=True, content=self._section(target, section.strip(), int(page or 1)))
            return ToolResult(success=False, error=f"Unknown action {action!r}: search, section, outline, list or add.")
        except Exception as exc:
            log.warning("knowledge tool failed", action=action, error=str(exc), exc_info=True)
            return ToolResult(success=False, error=f"Knowledge {action} failed: {exc}")

    # ── Taking a document in ──────────────────────────────────────────

    async def _add(self, path: str, text: str, name: str, title: str, note: str, use: str,
                   runtime_base: Any) -> ToolResult:
        """Keep a file the user gave (or the text of a picture the agent
        read) in the agent's knowledge: Flight Deck writes it, as a setup
        would, not read for rules."""
        from captain_claw import fd_client

        if not fd_client.is_under_flight_deck():
            return ToolResult(success=False, error="Adding to your knowledge works when Flight Deck runs you.")
        use = use if use in _USES else "auto"
        raw = b""
        sent_as = ""
        if text.strip():
            if not name.strip():
                return ToolResult(success=False, error="Give it a name (e.g. receipt.md) to keep the text under.")
            label = name
        elif path.strip():
            from captain_claw.tools.document_extract import _resolve_readable_file

            file_path, error = await _resolve_readable_file(path, runtime_base_path=runtime_base)
            if error or file_path is None:
                return ToolResult(success=False, error=error or f"Can't read {path}.")
            ext = file_path.suffix.lower()
            if ext in _PICTURES:
                return ToolResult(success=False, error=(
                    f"{file_path.name} is a picture: knowledge keeps text. Read its text first (look at it — "
                    f"image_ocr shows it to you), then call knowledge with action=add, text=<all of its text, as "
                    f"Markdown>, name=\"{file_path.stem}.md\"" + (f", title=\"{title}\"" if title else "") + "."))
            if ext not in _ADDABLE:
                return ToolResult(success=False, error=(
                    f"{file_path.name}: knowledge takes {', '.join(_ADDABLE)} — or the text of a picture or scan."))
            raw = await asyncio.to_thread(file_path.read_bytes)
            label = name.strip() or _UPLOAD_STAMP.sub("", file_path.name)
            if not Path(label).suffix:
                label += ext
            sent_as = _UPLOAD_STAMP.sub("", file_path.name)   # what it is: Flight Deck reads it by its own kind
        else:
            return ToolResult(success=False, error="Say which file to keep (path) — or the text, with a name.")

        import httpx

        data = {"name": label, "title": title, "note": note, "use": use, **({} if raw else {"text": text})}
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_seconds - 10, connect=10.0),
                                     trust_env=False) as client:
            resp = await client.post(f"{fd_client.flight_deck_base()}/fd/agent-knowledge/agent/add",
                                     data=data, files={"file": (sent_as, raw, "application/octet-stream")} if raw else None,
                                     headers=fd_client.flight_deck_headers())
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if resp.status_code == 422 and isinstance(body.get("detail"), dict) and body["detail"].get("reason") == "scan":
            return await self._scan_pages(path, label, title, runtime_base)
        if resp.status_code != 200 or not isinstance(body, dict) or "doc" not in body:
            detail = body.get("detail") if isinstance(body, dict) else ""
            detail = detail.get("detail") if isinstance(detail, dict) else detail
            return ToolResult(success=False, error=f"Flight Deck didn't keep it: {detail or resp.status_code}")
        return ToolResult(success=True, content=self._added(body))

    @staticmethod
    def _added(b: dict) -> str:
        bits = [f"{int(b.get('chars') or 0):,} characters"]
        if int(b.get("parts") or 1) > 1:
            bits.append(f"in {b['parts']} parts" + (f" with a map of its {b['sections']} sections" if b.get("sections") else ""))
        out = (f"Kept “{b.get('title')}” ({b.get('doc')}) in your knowledge"
               + (" in place of its earlier copy" if b.get("replaced") else "") + f": {', '.join(bits)}.")
        if b.get("truncated"):
            out += " It was very long, so only its start is kept."
        if b.get("tables"):
            out += f" Its sheets are also tables you can query (datastore): {', '.join(b['tables'])}."
        out += (" It's searchable now — knowledge search finds it. It isn't read for rules or skills; your owner "
                "can do that in Way of working.")
        for w in b.get("warnings") or []:
            out += f" ({w})"
        return out

    async def _scan_pages(self, path: str, label: str, title: str, runtime_base: Any) -> ToolResult:
        """A PDF with no text — a scan: its first pages as pictures in the
        workspace, for the agent to read and add as text."""
        from captain_claw.tools.document_extract import _resolve_readable_file

        file_path, _ = await _resolve_readable_file(path, runtime_base_path=runtime_base)
        agent = getattr(self, "_agent", None)
        base = Path(runtime_base or getattr(agent, "workspace_base_path", "") or ".")
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(label).stem).strip("-.")[:60] or "scan"
        folder = base / "scans" / stem

        def render() -> tuple[list[Path], int]:
            import pypdfium2 as pdfium

            from captain_claw.pdfium_lock import PDFIUM_LOCK

            folder.mkdir(parents=True, exist_ok=True)
            out: list[Path] = []
            with PDFIUM_LOCK:
                doc = pdfium.PdfDocument(str(file_path))
                try:
                    total = len(doc)
                    for n in range(min(total, _SCAN_PAGES)):
                        target = folder / f"page-{n + 1:02d}.png"
                        doc[n].render(scale=2.0).to_pil().save(target)
                        out.append(target)
                finally:
                    doc.close()
            return out, total

        then = (f"Read each page (image_ocr shows it to you), then keep what they say: knowledge with action=add, "
                f"text=<all of it, as Markdown, page by page>, name=\"{stem}.md\""
                + (f", title=\"{title}\"" if title else "") + ".")
        if file_path is None:
            return ToolResult(success=False, error=f"{label} is a scan — there's no text in it to keep.")
        try:
            pages, total = await asyncio.to_thread(render)
        except ImportError:
            return ToolResult(success=False, error=(
                f"{label} is a scan — it has no text, and this Flight Deck can't turn its pages into pictures. "
                "Ask the user for its pages as pictures, or its text."))
        except Exception as exc:
            return ToolResult(success=False, error=f"{label} is a scan, and its pages couldn't be read: {exc}")
        shown = "\n".join(f"- {p.relative_to(base) if p.is_relative_to(base) else p}" for p in pages)
        more = f" (its first {len(pages)} of {total})" if total > len(pages) else ""
        return ToolResult(success=False, error=(
            f"{label} is a scan — there's no text in it to keep. Its pages{more} are pictures now:\n{shown}\n{then}"))

    def _list(self, docs: list[_Doc]) -> str:
        if not docs:
            return "Your knowledge/ folder has no documents."
        lines = [f"Your knowledge — {len(docs)} document{'s' if len(docs) != 1 else ''}:"]
        for d in docs:
            parts = f" ({len(d.files)} parts)" if len(d.files) > 1 else ""
            lines.append(f"- {d.title} — knowledge/{d.file}{parts}" + (f": {d.summary}" if d.summary else ""))
        return "\n".join(lines)

    def _outline(self, doc: _Doc, under: str) -> str:
        sections = doc.sections
        if under:
            top = self._pick_section(doc, under)
            if top is None:
                return f"No section of {doc.title} matches {under!r}."
            sections = [s for s in doc.sections if top["start"] <= s["start"] < top["end"]]
        if not sections:
            return f"{doc.title} has no headings to outline; search it, or read knowledge/{doc.file}."
        base = min(s["level"] for s in sections)
        # A book's subsections are many: as deep into its tree as OUTLINE_SHOWN entries go, the rest counted.
        top = min(len(s["path"]) for s in sections)
        depth = 0
        while sum(1 for s in sections if len(s["path"]) - top <= depth + 1) <= OUTLINE_SHOWN and any(
                len(s["path"]) - top > depth for s in sections):
            depth += 1
        shown = [s for s in sections if len(s["path"]) - top <= depth]
        lines = [f"{doc.title} — {len(sections)} section{'s' if len(sections) != 1 else ''}"
                 + (" (read one with action=section):" if sections else ":")]
        for s in shown[:OUTLINE_ENTRIES]:
            file, line = self._where(doc, s["start"])
            inner = sum(1 for x in sections if s["start"] < x["start"] < s["end"] and len(x["path"]) - top > depth)
            lines.append("  " * (s["level"] - base) + f"- {s['title']} ({file}, line {line})"
                         + (f" — {inner} part{'s' if inner != 1 else ''} inside" if inner else ""))
        if len(shown) > OUTLINE_ENTRIES:
            lines.append(f"… and {len(shown) - OUTLINE_ENTRIES} more: outline one part (section=…).")
        if len(shown) < len(sections):
            lines.append("Outline one of them (section=its title) to see the parts inside.")
        return "\n".join(lines)

    def _pick_section(self, doc: _Doc, title: str) -> dict | None:
        """The section *title* names: "Parent › Title" for one whose title
        others share (each chapter's "Summary"), else the first with it; a
        part of a title, or most of its words, when none has it whole."""
        from captain_claw.flight_deck.agent_preset_outline import clean_title

        parts = [p for p in (_name(clean_title(x)) for x in title.split("›")) if p]
        if not parts:
            return None
        want, above = parts[-1], [p for p in parts[:-1] if p != _name(doc.title)]

        def under(s: dict) -> bool:
            parents = iter(_name(p) for p in s["path"])
            return all(any(a == p or a in p for p in parents) for a in above)

        for test in (lambda s: _name(s["title"]) == want,
                     lambda s: want in _name(s["title"]),
                     lambda s: _name(s["title"]) in want):
            found = [s for s in doc.sections if test(s)]
            if found:
                return next((s for s in found if under(s)), found[0]) if above else found[0]
        terms = retrieval.query_terms(title, max_terms=12)
        if not terms:
            return None
        scored = [(len(retrieval.matched_terms(terms, s["title"])), s) for s in doc.sections]
        best = max(scored, key=lambda x: x[0], default=(0, None))
        return best[1] if best[0] >= max(1, (len(terms) + 1) // 2) else None

    @staticmethod
    def _ref(doc: _Doc, s: dict) -> str:
        """How to name *s* to read it: its title, or with its parents when
        another section has that title too."""
        alike = [x for x in doc.sections if _name(x["title"]) == _name(s["title"])]
        if len(alike) < 2:
            return s["title"]
        for n in range(1, len(s["path"]) + 1):
            ref = " › ".join([*s["path"][-n:], s["title"]])
            if sum(1 for x in alike if x["path"][-n:] == s["path"][-n:]) == 1:
                return ref
        return " › ".join([*s["path"], s["title"]])

    def _section(self, doc: _Doc, title: str, page: int) -> str:
        s = self._pick_section(doc, title)
        if s is None:
            return f"No section of {doc.title} matches {title!r}. Its outline:\n" + self._outline(doc, "")
        text = doc.text[s["start"]:s["end"]].strip()
        pages = max(1, -(-len(text) // SECTION_CHARS))
        page = max(1, min(page, pages))
        chunk = _shown(text[(page - 1) * SECTION_CHARS:page * SECTION_CHARS])
        file, line = self._where(doc, s["start"])
        head = (f"{doc.title} › {' › '.join([*s['path'], s['title']])} — knowledge/{file}, from line {line}"
                + (f" — page {page} of {pages}" if pages > 1 else ""))
        more = f"\n\n(Continues: page={page + 1}.)" if page < pages else ""
        others = [x for x in doc.sections if x is not s and _name(x["title"]) == _name(s["title"])]
        if others and "›" not in title:
            shown = "; ".join(self._ref(doc, x) for x in others[:5]) + ("; …" if len(others) > 5 else "")
            more += (f"\n\n({len(others)} other section{'s are' if len(others) > 1 else ' is'} titled "
                     f"{s['title']!r} too: {shown}. Name one with its path: section={self._ref(doc, others[0])!r}.)")
        return f"{head}\n\n{chunk}{more}"

    # ── Before a turn ─────────────────────────────────────────────────

    async def pointers(self, message: str, limit: int = POINTERS, bases: bool = True) -> list[dict]:
        """The sections of the owner's documents *message* bears on most, for
        a note before the agent answers (``pointer_note``) — a model left to
        itself answers what it thinks it knows without looking. Searched as
        ``find`` does, no model called, in its own documents and the
        knowledge bases attached to it (asked afresh: this runs once a turn;
        not with *bases* False — a public page's visitor's turn);
        documents only (the rules and facts reach it as lessons), each
        section once, none when the best match is weak (under POINTER_MIN)
        or there is no index to score it."""
        attached = await self.bases(fresh=True, within=_TURN_REUSE) if bases else []   # once a turn: attached now
        if len(" ".join(message.split())) < _POINTER_MIN_CHARS:
            return []
        folder = self._folder()
        semantic = getattr(getattr(getattr(self, "_agent", None), "memory", None), "semantic", None)
        found: list[dict] = []
        if folder is not None and semantic is not None:
            docs = await asyncio.to_thread(self._documents, folder)
            if docs:
                # Its quotes are what someone said, not words to find exactly: a search's quoted phrase
                # is required of every passage, and a message that quotes a colleague would find nothing.
                found += await self.find(folder, docs, message, None, limit * 3, exact=False)
        if attached:
            found += await self._base_passages(_unquoted(message, keep=True), "", limit * 3,
                                               timeout=_TURN_TIMEOUT) or []
        out: list[dict] = []
        for p in sorted(found, key=lambda p: -float(p.get("score") or 0)):
            if p["doc"] and p["score"] >= POINTER_MIN and all(p["where"] != q["where"] for q in out):
                out.append(p)
            if len(out) >= limit:
                break
        return out

    # ── Search ────────────────────────────────────────────────────────

    async def find(self, folder: Path, docs: list[_Doc], query: str, only: _Doc | None = None,
                   limit: int = 5, *, exact: bool = True) -> list[dict]:
        """The best passages for *query* in the knowledge (or one document):
        by the index when the agent has one, else by reading the files —
        each ``doc``, ``file``, ``first``/``last`` lines, ``text``, ``where``
        (document › section path), ``section`` and ``offset`` (in its
        document's text, None outside one). Flight Deck's knowledge browser
        finds with it too. A phrase *query* puts in quotes is required of
        every passage, unless *exact* is off.

        The documents fill *limit*; the owner's rules-and-facts file and the
        glossary (``_EXTRAS``) add one passage each at most, when theirs is
        about as good as the documents' (``_WEAKEST``). They are searched
        apart: a setup that kept every fact it read writes a list far longer
        than any document, and searched together its lines took the
        documents' places."""
        scope = only.files if only else None
        extras = [] if scope else [f for f in _EXTRAS if (folder / f).is_file()]
        semantic = getattr(getattr(getattr(self, "_agent", None), "memory", None), "semantic", None)
        hits: list[tuple[str, int, int, float]] = []   # (file, first line, last line, score)
        listed: list[tuple[str, int, int, float]] = []   # … in the rules and the glossary
        if semantic is not None and hasattr(semantic, "search_files"):
            def as_hits(found: list) -> list[tuple[str, int, int, float]]:
                return [(Path(r.path).name, r.start_line, r.end_line, r.score) for r in found
                        if Path(r.path).name != "INDEX.md"]
            weighed = {"vector_weight": SEARCH_MEANING, "text_weight": SEARCH_WORDS, "candidates": SEARCH_POOL}
            try:
                hits = as_hits(await asyncio.to_thread(
                    semantic.search_files, query, prefix=f"{FOLDER}/",
                    paths=[f"{FOLDER}/{f}" for f in scope] if scope else None,
                    exclude_suffix=".map.md", exclude_paths=[f"{FOLDER}/{f}" for f in extras] or None,
                    max_results=limit * 4, **weighed))
                for f in extras:
                    listed += as_hits(await asyncio.to_thread(
                        semantic.search_files, query, prefix=f"{FOLDER}/", paths=[f"{FOLDER}/{f}"],
                        max_results=LIST_HITS, **weighed))
            except Exception:
                log.warning("knowledge search: the index failed, reading the files instead", exc_info=True)
                hits, listed = [], []
        if not hits and not listed:
            files = scope or [f for d in docs for f in d.files]
            hits = await asyncio.to_thread(self._scan, folder, files, query, limit * 4)
            for f in extras:
                listed += await asyncio.to_thread(self._scan, folder, [f], query, LIST_HITS)
        passages = (await asyncio.to_thread(self._passages, folder, docs, hits, query, exact))[:limit]
        floor = passages[0]["score"] * _WEAKEST if passages else 0.0
        for f in extras:
            own = await asyncio.to_thread(self._passages, folder, docs, [h for h in listed if h[0] == f], query, exact)
            passages += [p for p in own[:1] if p["score"] >= floor]
        passages.sort(key=lambda p: -p["score"])
        return passages

    async def _search(self, folder: Path | None, docs: list[_Doc], query: str, doc_name: str, limit: int,
                      bases: list[dict] | None = None, within: str = "") -> str:
        """Search the agent's own documents and the knowledge bases attached
        to it (*bases*) at once: the best passages of both, by score, each
        saying where it is from. *doc_name* narrows it to one document —
        the agent's own, or a knowledge base's ("<knowledge base>/<document>");
        *within* to one knowledge base or one group of them (by name)."""
        bases = bases or []
        only: _Doc | None = None
        own_too, bases_too, base_doc = folder is not None, bool(bases), ""
        if within:
            if not _named_base(bases, within):
                groups = sorted({g for b in bases for g in b.get("groups") or []}, key=str.casefold)
                return (f"No knowledge base or group of yours is called {within!r}. Knowledge bases: "
                        + ", ".join(f"“{b['name']}”" for b in bases)
                        + (". Groups: " + ", ".join(f"“{g}”" for g in groups) if groups else "") + ".")
            own_too = False
        if doc_name:
            if bases and self._in_base(bases, doc_name):
                own_too, base_doc = False, doc_name
            elif within:
                base_doc = doc_name
            else:
                only = self._find_doc(docs, doc_name, folder) if folder is not None else None
                if only is None and not bases:
                    return f"No document matches {doc_name!r}. " + self._list(docs)
                own_too, bases_too, base_doc = only is not None, only is None, doc_name

        async def found(q: str) -> list[dict] | None:
            own = await self.find(folder, docs, q, only, limit) if own_too and folder is not None else []
            if not bases_too:
                return own
            theirs = await self._base_passages(q, base_doc, limit, within=within)
            if theirs is None and not own:
                return None
            return sorted(own + (theirs or []), key=lambda p: -float(p.get("score") or 0))[:limit]

        passages = await found(query)
        if passages is None:
            return (f"No document matches {doc_name!r}. " + (self._list(docs) if folder is not None else "")
                    + " Knowledge bases attached to you: " + ", ".join(f"“{b['name']}”" for b in bases)
                    + " (action=list shows their documents).").strip()
        lead = ""
        quoted = _quoted(query)
        if not passages and quoted:
            # A phrase in quotes the documents never use: what is closest, said so.
            passages = await found(_unquoted(query, keep=True)) or []
            words = ", ".join(f"“{q}”" for q in quoted)
            lead = f"No passage has the exact words {words}; the closest are below. "
        mine = f"“{within}”" if within else "your knowledge" + (" and knowledge bases" if bases_too else "")
        if not passages:
            where = f" in {only.title}" if only else (f" in {doc_name}" if doc_name else "")
            return (f"Nothing in {mine}{where} matches {query!r}. Try other words, or look at a "
                    "document's outline (action=outline).")
        lines = [lead + f"{len(passages)} passage{'s' if len(passages) != 1 else ''} for {query!r} in {mine}"
                 + (f" ({only.title})" if only else "") + ":"]
        for n, p in enumerate(passages, 1):
            place = (f"    knowledge base “{p['kb_name']}”" if p.get("kb_name") else
                     f"    knowledge/{p['file']}, lines {p['first']}–{p['last']}")
            lines += ["", f"[{n}] {p['where']}", place, p["text"]]
        named = next((p for p in passages if p.get("section")), None)
        if named:
            lines += ["", f"Read a whole section: action=section, doc={named.get('doc_ref') or named['doc']!r}, "
                          f"section={named.get('ref') or named['section']!r}."]
        return "\n".join(lines)

    @staticmethod
    def _scan(folder: Path, files: list[str], query: str, limit: int) -> list[tuple[str, int, int, float]]:
        """Without the index: each paragraph of *files* scored by how many of
        the query's words it holds."""
        terms = retrieval.query_terms(query, max_terms=16)
        phrase = _norm(query)
        marks = [m.casefold() for m in _marks(query)]
        found: list[tuple[str, int, int, float]] = []
        for name in files:
            try:
                lines = (folder / name).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            start = 0
            for i in range(len(lines) + 1):
                if i < len(lines) and lines[i].strip():
                    continue
                if i > start:
                    para = "\n".join(lines[start:i])
                    folded = _norm(para)
                    got = len(retrieval.matched_terms(terms, para)) / len(terms) if terms else 0.0
                    score = (got + (0.5 if phrase and phrase in folded else 0.0)
                             + (sum(1 for m in marks if m in folded) / len(marks) if marks else 0.0))
                    if score >= 0.5:
                        found.append((name, start + 1, i, score))
                start = i + 1
        found.sort(key=lambda h: -h[3])
        return found[:limit]

    def _passages(self, folder: Path, docs: list[_Doc], hits: list[tuple[str, int, int, float]],
                  query: str, exact: bool = True) -> list[dict]:
        """The hits as passages: each around its line that best matches the
        query, grown by whole paragraphs within the hit, with the section
        that line is in; a hit far weaker than the best, or overlapping a
        better one, left out. The exact phrase, code or amount asked for
        ranks first, and a quoted phrase is required (not with *exact* off:
        its words then count like the others)."""
        if not hits:
            return []
        doc_of = {f: d for d in docs for f in (d.file, *d.files)}
        required = [_norm(q) for q in _quoted(query)] if exact else []
        phrase = _norm(_unquoted(query, keep=not exact)) if not required else ""
        marks = [m.casefold() for m in _marks(query)]
        terms = retrieval.query_terms(query, max_terms=16)
        top = max(h[3] for h in hits)
        file_lines: dict[str, list[str]] = {}
        taken: dict[str, list[tuple[int, int]]] = {}
        out: list[dict] = []
        for file, first, last, score in sorted(hits, key=lambda h: -h[3]):
            if score < top * _WEAKEST:
                break
            if file not in file_lines:
                try:
                    file_lines[file] = (folder / file).read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
            lines = file_lines[file]
            first, last = max(1, first), min(len(lines), max(first, last))
            if first > last:
                continue
            focus = _focus(lines, first, last, terms, marks, phrase)
            if file in _EXTRAS:
                # The owner's rules and the glossary are lists: the items that match, not their neighbours.
                picked = _list_items(lines, first, last, terms, marks, phrase) or [focus]
                a, b = picked[0], picked[-1]
                text = "\n".join(lines[i - 1] for i in picked).strip()
            else:
                a, b = _around(lines, focus, first, last)
                text = _shown("\n".join(lines[a - 1:b])).strip()
            if any(a <= y and b >= x for x, y in taken.get(file, [])):
                continue
            folded = _norm(text)
            if any(q not in folded for q in required):
                continue
            if phrase and len(phrase) > 3 and phrase in folded:
                score += 0.3
            if marks:
                score += 0.2 * sum(1 for m in marks if m in folded) / len(marks)
            taken.setdefault(file, []).append((a, b))
            doc = doc_of.get(file)
            where, section, ref, at = (doc.title if doc else Path(file).stem), "", "", None
            if doc is not None:
                self._load(folder, doc)
                at = self._offset(doc, file, focus)
                s = self._section_at(doc, at) if at is not None else None
                if s:
                    section, ref = s["title"], self._ref(doc, s)
                    where = " › ".join([doc.title, *s["path"], s["title"]])
            else:
                head = next((lines[i - 1].lstrip("# ").strip() for i in range(a, 0, -1)
                             if lines[i - 1].startswith("## ")), "")
                where += f" › {head}" if head else ""
            out.append({"file": file, "first": a, "last": b, "score": score, "text": text, "where": where,
                        "doc": doc.title if doc else "", "doc_file": doc.file if doc else "",
                        "section": section, "ref": ref, "offset": at, "focus": focus})
        out.sort(key=lambda p: -p["score"])
        return out


def _line_score(line: str, terms: list[str], marks: list[str], phrase: str) -> float:
    """How well one line matches the query: its words, a code or amount it
    names, the whole phrase."""
    folded = _norm(line)
    return (len(retrieval.matched_terms(terms, line)) + 2.0 * sum(1 for m in marks if m in folded)
            + (2.0 if phrase and len(phrase) > 3 and phrase in folded else 0.0))


def _focus(lines: list[str], first: int, last: int, terms: list[str], marks: list[str], phrase: str) -> int:
    """The line of ``first..last`` (1-based) that best matches the query;
    the middle when none does."""
    best, best_score = (first + last) // 2, 0.0
    for i in range(first, last + 1):
        if not lines[i - 1].strip():
            continue
        score = _line_score(lines[i - 1], terms, marks, phrase)
        if score > best_score:
            best, best_score = i, score
    return best


def _list_items(lines: list[str], first: int, last: int, terms: list[str], marks: list[str],
                phrase: str) -> list[int]:
    """The lines of ``first..last`` (1-based) — a list's items — that match
    the query best: at most LIST_ITEMS of them, within PASSAGE_CHARS, each
    at least half as good as the best one, in order."""
    scored = [(_line_score(lines[i - 1], terms, marks, phrase), i) for i in range(first, last + 1)
              if lines[i - 1].strip() and not lines[i - 1].startswith("#")]
    best = max((x for x, _ in scored), default=0.0)
    keep: list[int] = []
    size = 0
    for score, i in sorted(scored, key=lambda x: (-x[0], x[1])):
        if score <= 0 or score < best * _WEAKEST or len(keep) >= LIST_ITEMS:
            break
        if keep and size + len(lines[i - 1]) > PASSAGE_CHARS:
            continue
        keep.append(i)
        size += len(lines[i - 1]) + 1
    return sorted(keep)


def _paragraph(lines: list[str], i: int) -> tuple[int, int]:
    """The paragraph line *i* (1-based) is in, at most _GROW_LINES each way."""
    a = b = i
    for _ in range(_GROW_LINES):
        if a <= 1 or not lines[a - 2].strip():
            break
        a -= 1
    for _ in range(_GROW_LINES):
        if b >= len(lines) or not lines[b].strip():
            break
        b += 1
    return a, b


def _around(lines: list[str], focus: int, first: int, last: int) -> tuple[int, int]:
    """The passage around *focus*: its paragraph, then the paragraphs on
    either side while they are within ``first..last`` and it stays under
    PASSAGE_CHARS — never above the heading of the section *focus* is in
    (the end of the one before is another subject)."""
    first = next((i for i in range(focus, first - 1, -1) if lines[i - 1].startswith("#")), first)
    a, b = _paragraph(lines, focus)
    a = max(a, first)
    size = sum(len(x) + 1 for x in lines[a - 1:b])
    while True:
        grew = False
        above = a - 1 if a - 1 >= 1 and lines[a - 2].strip() else a - 2   # the line above, past a blank one
        if above >= first:
            pa = max(first, _paragraph(lines, above)[0])
            more = sum(len(x) + 1 for x in lines[pa - 1:a - 1])
            if size + more <= PASSAGE_CHARS:
                a, size, grew = pa, size + more, True
        below = b + 1 if b < len(lines) and lines[b].strip() else b + 2
        if below <= last:
            pb = min(last, _paragraph(lines, below)[1])
            more = sum(len(x) + 1 for x in lines[b:pb])
            if size + more <= PASSAGE_CHARS:
                b, size, grew = pb, size + more, True
        if not grew:
            break
    return a, b
