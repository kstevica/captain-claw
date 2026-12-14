"""Make a knowledge base from an agent (shared-knowledge plan §2.5, §6).

An agent onboarded with a data room's documents, and specialists wanted next:
its documents, the facts its setups found, its glossary and its spreadsheets'
tables move — nothing is read again — into a new knowledge base, attached back
to it. It keeps how it works: its rules, when-to-ask, templates, skills, the
lessons its exams taught it, and anything else in its knowledge folder. What
its admin gave it as its base stays with it when its own user moves the rest.

``moving`` says what of its setup record moves; ``export_tables`` takes its
tables' rows (read-only: it may be running); ``write_base`` writes the
knowledge base's folder; ``strip_agent`` takes what moved out of the agent.
The route is ``knowledge_bases.from_agent``.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import time
import urllib.parse
from contextlib import closing
from pathlib import Path
from typing import Any

from captain_claw.flight_deck import agent_lessons
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_preset_tables as ptables
from captain_claw.flight_deck import knowledge_bases as kbs

_FILE = re.compile(r"[a-z0-9._-]+\.md")


def moving(record: dict, keep_base: bool) -> dict[str, list[dict]]:
    """What of an agent's setup *record* moves into a knowledge base: its
    documents, the facts its setups found (not those an exam taught), its
    glossary and its tables — the record's own items, so what is left of it
    is told apart by identity. With *keep_base*, its admin's base stays."""
    def ours(items: Any) -> list[dict]:
        return [i for i in items or [] if isinstance(i, dict) and not (keep_base and i.get("layer") == "base")]

    return {
        "knowledge": [e for e in ours(record.get("knowledge")) if isinstance(e.get("file"), str)],
        "facts": [x for x in ours(record.get("lessons"))
                  if x.get("kind") == "fact" and x.get("taught_by") in (None, "", "setup")],
        "glossary": ours(record.get("glossary")),
        "tables": [t for t in ours(record.get("tables")) if isinstance(t.get("name"), str)],
    }


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _read_table(path: Path, name: str) -> dict | None:
    """One table of a datastore file — its columns and every row — read
    without opening it for writing; None when it has no such table."""
    from captain_claw.datastore import DatastoreManager

    with closing(sqlite3.connect(f"file:{urllib.parse.quote(str(path))}?mode=ro", uri=True, timeout=5)) as c:
        cols = c.execute("SELECT col_name, col_type FROM _ds_columns WHERE table_name = ? ORDER BY position",
                         (name,)).fetchall()
        if not cols:
            return None
        internal = DatastoreManager._internal_name(name)
        rows = c.execute(f"SELECT {', '.join(_quoted(str(n)) for n, _ in cols)} FROM {_quoted(internal)} "
                         f"ORDER BY _id").fetchall()
    return {"columns": [{"name": str(n), "type": str(t)} for n, t in cols], "rows": [list(r) for r in rows]}


def export_tables(agent_dir: Path, tables: list[dict]) -> tuple[list[dict], list[str]]:
    """The agent's setup *tables*, rows and all, to make in the knowledge
    base: from what waits for its next start (newer), else from its
    datastore. And the names of those that couldn't be read — they stay."""
    from captain_claw.flight_deck.data_library import datastore_file

    waiting = {t["name"]: t for t in ptables._read_pending(ptables.pending_path(agent_dir))["tables"]}
    path = datastore_file(agent_dir)
    out: list[dict] = []
    missed: list[str] = []
    for t in tables:
        name = t["name"]
        got = waiting.get(name)
        if got is None and path.is_file():
            try:
                got = _read_table(path, name)
            except sqlite3.Error:
                got = None
        if got is None:
            missed.append(name)
            continue
        out.append({"name": name, "doc": str(t.get("doc") or ""), "sheet": t.get("sheet"),
                    "columns": got["columns"], "rows": got["rows"], "cut": bool(t.get("cut"))})
    return out, missed


def tables_in(kb_dir: Path) -> set[str]:
    """The tables a knowledge base's ``tables.db`` has."""
    path = kb_dir / "tables.db"
    if not path.is_file():
        return set()
    try:
        with closing(sqlite3.connect(f"file:{urllib.parse.quote(str(path))}?mode=ro", uri=True, timeout=5)) as c:
            return {str(r[0]) for r in c.execute("SELECT name FROM _ds_tables")}
    except sqlite3.Error:
        return set()


def write_base(workspace: Path, kb_dir: Path, name: str, moved: dict[str, list[dict]], tables: list[dict],
               model: str = "") -> tuple[dict, list[dict]]:
    """The knowledge base's folder from what moves: the documents' files
    copied as they are (a document whose file is gone from the agent's
    folder is left out), its INDEX, glossary and facts, and its record
    (``kb.json``) — with *tables*, those made in its ``tables.db``.
    Returns the record and the documents that moved."""
    src = workspace / "knowledge"
    dst = kb_dir / "knowledge"
    dst.mkdir(parents=True, exist_ok=True)
    knowledge: list[dict] = []
    for e in moved["knowledge"]:
        if not (src / e["file"]).is_file():
            continue
        for f in dict.fromkeys([e["file"], *(e.get("files") or [])]):
            if isinstance(f, str) and _FILE.fullmatch(f) and (src / f).is_file():
                shutil.copy2(src / f, dst / f)
        knowledge.append(e)
    held = ap.normalise({
        "facts": [{"content": x.get("text") or "", "source": x.get("source") or {}} for x in moved["facts"]],
        "glossary": [{k: v for k, v in g.items() if k != "layer"} for g in moved["glossary"]],
    }, ap.CEILINGS)
    facts = kbs.added("facts", [], held["facts"])
    glossary = kbs.added("glossary", [], held["glossary"])
    summaries = [ap._table_summary(t) for t in tables]
    entries = [{k: v for k, v in e.items() if k != "layer"} for e in knowledge]
    ap.write_knowledge(dst, {**ap.normalise({}), "glossary": glossary}, [], entries, summaries)
    kbs._write_facts(dst, facts)
    kbs._retitle_index(dst, name)
    record = {"updated": time.time(), "version": 1, "knowledge": entries, "facts": facts, "glossary": glossary,
              "suggestions": {g: [] for g in kbs.SUGGESTED}, "tables": summaries, "model": model}
    kbs._write_record(kb_dir, record)
    return record, knowledge


def strip_agent(agent_dir: Path, workspace: Path, record: dict, moved: dict[str, list[dict]],
                tables: set[str]) -> dict:
    """Take out of the agent what moved — documents (and their files),
    setup facts, glossary, and the *tables* now in the knowledge base —
    leaving its rules, skills, exams' lessons and anything else its
    knowledge folder has. Its INDEX, glossary and owner-rules are written
    again, its record and lessons too. Returns what ``agent_preset.deliver``
    needs: the blocks its instructions end with, the tables to ``drop``."""
    gone = {id(i) for group in ("knowledge", "facts", "glossary") for i in moved[group]}

    def left(group: str) -> list:
        return [i for i in record.get(group) or [] if id(i) not in gone]

    folder = workspace / "knowledge"
    ap._unlink(folder, [f for e in moved["knowledge"] for f in dict.fromkeys([e["file"], *(e.get("files") or [])])])
    rest = {**record, "knowledge": left("knowledge"), "glossary": left("glossary"), "lessons": left("lessons"),
            "tables": [t for t in record.get("tables") or [] if not (isinstance(t, dict) and t.get("name") in tables)],
            "facts": max(0, int(record.get("facts") or 0) - len(moved["facts"]))}
    preset = ap.normalise({g: rest.get(g) or [] for g in ap._KEPT_GROUPS}, ap.TOTALS)
    facts = [{"content": x["text"], "source": x.get("source") or {}} for x in agent_lessons.from_record(rest)
             if x["kind"] == "fact"]
    keeps = [e for e in rest["knowledge"] if isinstance(e, dict) and e.get("file")]
    ap.write_knowledge(folder, {**preset, "facts": facts, "knowledge": []}, [], keeps,
                       [t for t in rest["tables"] if isinstance(t, dict) and t.get("name")])
    blocks = ap.rewrite_lessons(agent_dir, workspace, rest)
    return {**blocks, "tables": [], "drop": sorted(tables), "knowledge": moved["knowledge"]}
