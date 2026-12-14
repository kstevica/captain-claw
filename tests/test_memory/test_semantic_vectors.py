"""Semantic memory's vectors as one matrix (semantic_vectors): the same
answers as scoring each stored vector, kept current through every kind of
write, copied to disk for the next start — and a sync that lets searches
through between documents."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from captain_claw import semantic_vectors
from captain_claw.semantic_memory import SemanticMemoryIndex, _EmbeddingProviderChain

DIMS = 32


class _Words:
    """Each word hashed to one of DIMS axes, normalised: texts sharing words
    point the same way. ``hold``: texts containing it wait for ``gate``."""

    provider_id = "words"
    model = "test"

    def __init__(self, hold: str = "", gate: threading.Event | None = None):
        self.hold = hold
        self.gate = gate
        self.held = threading.Event()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self.hold and any(self.hold in t for t in texts):
            self.held.set()
            assert self.gate is not None and self.gate.wait(10)
        return [self.vector(t) for t in texts]

    @staticmethod
    def vector(text: str) -> list[float]:
        v = [0.0] * DIMS
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.sha1(w.encode()).hexdigest(), 16) % DIMS] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


def _started(index: SemanticMemoryIndex) -> SemanticMemoryIndex:
    deadline = time.time() + 10
    while index._sync_running and time.time() < deadline:
        time.sleep(0.01)
    return index


def _index(tmp_path: Path, provider: _Words | None = None, wait: bool = True, **kwargs) -> SemanticMemoryIndex:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    session_db = tmp_path / "sessions.db"
    session_db.touch()
    defaults = dict(
        db_path=tmp_path / "memory.db", session_db_path=session_db, workspace_path=workspace,
        index_workspace=False, index_sessions=False, auto_sync_on_search=False, layered_summaries=False,
        min_score=0.0, temporal_decay_enabled=False,
        embedding_chain=_EmbeddingProviderChain([provider or _Words()]),
    )
    defaults.update(kwargs)
    index = SemanticMemoryIndex(**defaults)
    return _started(index) if wait else index


_TOPICS = ["invoice payment terms net thirty days", "refund policy for damaged goods",
           "shipping to islands takes longer", "warranty covers two years of parts",
           "discount codes expire at month end", "support hours are nine to five"]


def _fill(index: SemanticMemoryIndex, n: int = 40, source: str = "workspace") -> None:
    """*n* short documents. ``source="manual"`` for those that must outlive a
    restart: a startup sync drops "workspace" ones with no file behind them."""
    for i in range(n):
        index.upsert_text(source=source, reference=f"doc-{i}.md", path=f"knowledge/doc-{i}.md",
                          text=f"{_TOPICS[i % len(_TOPICS)]} note {i}")


def _vector_hits(index: SemanticMemoryIndex, query: str, limit: int = 10) -> list[dict]:
    with index._db_lock:
        return index._vector_search(query, limit, active_session_reference=None, include_all_sessions=True)


def _scored_one_by_one(index: SemanticMemoryIndex, query: str, limit: int = 10) -> list[tuple[str, float]]:
    """What the scalar search returned: every stored vector, dot query, clipped, best first."""
    q = _Words.vector(query)
    rows = index._conn_or_raise().execute("SELECT chunk_id, embedding FROM memory_embeddings").fetchall()
    scored = [(cid, max(0.0, max(-1.0, min(1.0, sum(a * b for a, b in zip(q, json.loads(e), strict=True))))))
              for cid, e in rows]
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored[:limit]


def test_matrix_scores_match_scoring_each_vector(tmp_path):
    index = _index(tmp_path)
    try:
        _fill(index)
        for query in ("refund for damaged goods", "when do discount codes expire", "zebra"):
            hits = _vector_hits(index, query)
            expected = _scored_one_by_one(index, query)
            assert [round(h["vector_score"], 5) for h in hits] == [round(s, 5) for _, s in expected]
            best = {cid for cid, s in expected if s == expected[0][1]}
            assert hits[0]["chunk_id"] in best
            assert hits[0]["snippet"] and hits[0]["path"].startswith("knowledge/")
    finally:
        index.close()


def test_matrix_follows_writes_deletes_and_rewrites(tmp_path):
    index = _index(tmp_path)
    try:
        _fill(index, 12)
        assert _vector_hits(index, "warranty parts")[0]["path"] in {f"knowledge/doc-{i}.md" for i in (3, 9)}
        built = index._vectors
        assert built is not None and built.size == 12

        # Nothing written: the same matrix, not checked again.
        _vector_hits(index, "shipping islands")
        assert index._vectors is built

        # A new document is found; a rewritten one is scored by its new text.
        index.upsert_text(source="workspace", reference="new.md", path="knowledge/new.md",
                          text="penguins migrate across antarctic ice")
        assert _vector_hits(index, "penguins antarctic")[0]["path"] == "knowledge/new.md"
        index.upsert_text(source="workspace", reference="new.md", path="knowledge/new.md",
                          text="volcano eruption lava flows")
        assert _vector_hits(index, "volcano lava")[0]["path"] == "knowledge/new.md"
        assert all(h["path"] != "knowledge/new.md" or h["vector_score"] < 0.5
                   for h in _vector_hits(index, "penguins antarctic"))

        # Removed rows leave the matrix.
        with index._db_lock:
            conn = index._conn_or_raise()
            doc_id = conn.execute("SELECT doc_id FROM memory_documents WHERE reference = 'new.md'").fetchone()[0]
            index._delete_document(doc_id)
            conn.commit()
        assert all(h["path"] != "knowledge/new.md" for h in _vector_hits(index, "volcano lava"))
        assert index._vectors.size == 12

        index.clear_all()
        assert _vector_hits(index, "warranty parts") == []
    finally:
        index.close()


def test_a_write_from_another_connection_is_noticed(tmp_path):
    index = _index(tmp_path)
    try:
        _fill(index, 6)
        target = _vector_hits(index, "support hours nine five")[0]["chunk_id"]
        other = sqlite3.connect(str(tmp_path / "memory.db"))
        other.execute("UPDATE memory_embeddings SET embedding = ?, updated_at = ? WHERE chunk_id = ?",
                      (json.dumps(_Words.vector("zebra crossing")), "2099-01-01T00:00:00+00:00", target))
        other.commit()
        other.close()
        assert _vector_hits(index, "zebra crossing")[0]["chunk_id"] == target
    finally:
        index.close()


class _Twin(_Words):
    """As _Words, but a text that says "twin" means what the question means, whatever its words."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.vector("refund damaged goods" if "twin" in t or t == "refund damaged goods" else t)
                for t in texts]


def test_a_file_search_weighs_and_pools_as_it_is_asked(tmp_path):
    """The knowledge tool searches documents by its own weights and pool; the index keeps its own."""
    index = _index(tmp_path, _Twin(), max_results=1, candidate_limit=1)
    try:
        for i in range(6):
            index.upsert_text(source="workspace", reference=f"knowledge/said-{i}.md", path=f"knowledge/said-{i}.md",
                              text=f"refund policy for damaged goods, case {i}: " + "packing tape and pallets " * i)
        index.upsert_text(source="workspace", reference="knowledge/meant.md", path="knowledge/meant.md",
                          text="twin: zebra crossing lights")
        ask = dict(prefix="knowledge/", max_results=5)
        first = lambda **kw: index.search_files("refund damaged goods", **ask, **kw)[0].path
        assert first(candidates=50) == "knowledge/meant.md"                       # the index's own: meaning first
        assert first(vector_weight=1.0, text_weight=0.0, candidates=50) == "knowledge/meant.md"
        assert first(vector_weight=0.0, text_weight=1.0, candidates=50).startswith("knowledge/said-")
        # The pool: one of each signal's best as the index was made, as many as asked for otherwise.
        assert len(index.search_files("refund damaged goods", **ask)) <= 2
        assert len(index.search_files("refund damaged goods", **ask, candidates=50)) == 5
        assert (index.vector_weight, index.text_weight, index.candidate_limit) == (0.65, 0.35, 1)
    finally:
        index.close()


def test_filters_still_pick_the_chunks(tmp_path):
    index = _index(tmp_path)
    try:
        _fill(index, 12)
        index.upsert_text(source="workspace", reference="notes.md", path="notes.md",
                          text="refund policy for damaged goods written in my notes")
        index.upsert_text(source="session", reference="s-1", path="session:s-1",
                          text="refund policy for damaged goods said in a chat")
        found = index.search_files("refund damaged goods", prefix="knowledge/", max_results=20)
        assert found and all(r.path.startswith("knowledge/") for r in found)
        only = index.search_files("refund damaged goods", prefix="knowledge/", paths=["knowledge/doc-1.md"])
        assert {r.path for r in only} == {"knowledge/doc-1.md"}
        with index._db_lock:
            unscoped = index._vector_search("refund damaged goods", 50, active_session_reference=None,
                                            include_all_sessions=False)
        assert {h["source"] for h in unscoped} == {"workspace"}
    finally:
        index.close()


def test_the_copy_on_disk_spares_the_next_start_the_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic_vectors, "SAVE_MIN_ROWS", 10)
    index = _index(tmp_path)
    try:
        _fill(index, 30, source="manual")
        index._warm_vectors()
        before = _vector_hits(index, "discount codes month end")
    finally:
        index.close()
    copy = semantic_vectors.copy_path(tmp_path / "memory.db")
    assert copy.is_file()

    parsed: list[int] = []
    real = semantic_vectors._parse
    monkeypatch.setattr(semantic_vectors, "_parse", lambda raw, dims: parsed.append(1) or real(raw, dims))
    again = _index(tmp_path)
    try:
        assert _vector_hits(again, "discount codes month end") == before
        assert parsed == []
        # One new row: only that one is parsed.
        again.upsert_text(source="manual", reference="late.md", path="knowledge/late.md", text="late arrival")
        _vector_hits(again, "late arrival")
        assert len(parsed) == 1
    finally:
        again.close()


@pytest.mark.parametrize("damage", ["garbage", "other-provider"])
def test_a_bad_or_foreign_copy_is_ignored(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(semantic_vectors, "SAVE_MIN_ROWS", 10)
    index = _index(tmp_path)
    try:
        _fill(index, 20, source="manual")
        index._warm_vectors()
        before = _vector_hits(index, "invoice payment terms")
    finally:
        index.close()
    copy = semantic_vectors.copy_path(tmp_path / "memory.db")
    if damage == "garbage":
        copy.write_bytes(b"not a numpy file")
    else:
        v = semantic_vectors.load(copy, ("words:test", DIMS))
        assert v is not None
        v.key = ("other:model", DIMS)
        semantic_vectors.save(copy, v)
    again = _index(tmp_path)
    try:
        assert _vector_hits(again, "invoice payment terms") == before
    finally:
        again.close()


def test_a_search_goes_on_while_a_long_sync_indexes(tmp_path):
    """The sync commits document by document, holding the lock for one at a
    time: a search isn't kept waiting until the whole knowledge is in."""
    knowledge = tmp_path / "workspace" / "knowledge"
    knowledge.mkdir(parents=True)
    for i in range(6):
        body = "HOLD here" if i == 4 else _TOPICS[i]
        (knowledge / f"doc-{i}.md").write_text(f"# Doc {i}\n\n{body} {i}\n", encoding="utf-8")
    gate = threading.Event()
    provider = _Words(hold="HOLD", gate=gate)
    index = _index(tmp_path, provider, wait=False, index_workspace=True)
    try:
        assert provider.held.wait(10), "the sync never reached the held document"
        done: list = []
        searcher = threading.Thread(target=lambda: done.append(
            index.search_files("refund damaged goods", prefix="knowledge/")), daemon=True)
        searcher.start()
        searcher.join(5)
        assert done, "the search waited for the whole sync"
        assert any(r.path == "knowledge/doc-1.md" for r in done[0])
        # What was indexed before the held document is committed already.
        other = sqlite3.connect(str(tmp_path / "memory.db"))
        indexed = other.execute("SELECT COUNT(*) FROM memory_documents WHERE source = 'workspace'").fetchone()[0]
        other.close()
        assert indexed >= 4
    finally:
        gate.set()
        _started(index)
        index.close()
