"""Keyword search ranks its matches in FTS first (semantic_memory._fts_rows):
the same chunks, in the same order, as joining every match before the sort
— also when the filter drops most of the best matches, when there are few
matches, and when there are none."""

from __future__ import annotations

import sqlite3

import pytest

from captain_claw import semantic_memory as sm

OLD = f"""SELECT {sm._FTS_COLUMNS.format(rank='bm25(memory_chunks_fts)')} FROM memory_chunks_fts
          JOIN memory_chunks c ON c.chunk_id = memory_chunks_fts.chunk_id
          WHERE memory_chunks_fts MATCH ? {{where}} ORDER BY rank ASC, c.chunk_id LIMIT ?"""
WORDS = ["lease", "deposit", "boiler", "invoice", "tenant", "roof", "parking", "audit"]


@pytest.fixture()
def conn():
    db = sqlite3.connect(":memory:")
    db.execute("""CREATE TABLE memory_chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT, source TEXT, reference TEXT,
                  path TEXT, chunk_index INTEGER, start_line INTEGER, end_line INTEGER, text TEXT,
                  text_l1 TEXT DEFAULT '', text_l2 TEXT DEFAULT '', updated_at TEXT)""")
    db.execute("CREATE VIRTUAL TABLE memory_chunks_fts USING fts5(chunk_id, text, text_l1, text_l2, path, source, reference)")
    rows = []
    for i in range(3000):
        # Sessions hold the best matches for "deposit" (the word said many times), the workspace the rest.
        session = i % 10 != 0
        text = " ".join([WORDS[i % 8], WORDS[(i * 3) % 8]] + (["deposit"] * 6 if session else ["deposit"]) +
                        [f"unit{i}"])
        rows.append((f"c{i:05}", f"d{i // 20}", "session" if session else "workspace", f"s{i % 4}" if session else "",
                     f"knowledge/doc{i // 20}.md", i, 1, 2, text, "", "", "2026-12-14"))
    db.executemany("INSERT INTO memory_chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.executemany("INSERT INTO memory_chunks_fts VALUES (?,?,?,?,?,?,?)",
                   [(r[0], r[8], "", "", r[4], r[2], r[3]) for r in rows])
    yield db
    db.close()


def _same(conn, query: str, where: str, params: tuple, limit: int) -> list[tuple]:
    fts = sm._build_fts_query(query)
    old = conn.execute(OLD.format(where=where), (fts, *params, limit)).fetchall()
    new = sm._fts_rows(conn, fts, where, params, limit)
    # Equal ranks may come in either order: compare the ranks in order, and the chunks with their ranks.
    assert [round(r[8], 9) for r in new] == [round(r[8], 9) for r in old]
    assert sorted((r[0], round(r[8], 9)) for r in new) == sorted((r[0], round(r[8], 9)) for r in old)
    assert all(a == b for a, b in zip(sorted(new), sorted(old)))
    return new


class _Spy:
    """The connection, counting the statements run."""

    def __init__(self, conn):
        self.conn = conn
        self.sql: list[str] = []

    def execute(self, sql, params=()):
        self.sql.append(sql)
        return self.conn.execute(sql, params)


def test_a_common_word_ranks_in_fts_first(conn):
    spy = _Spy(conn)
    rows = sm._fts_rows(spy, sm._build_fts_query("lease boiler"), "", (), 40)
    assert len(rows) == 40 and len(spy.sql) == 2 and "json_each" in spy.sql[1]      # no whole join
    _same(conn, "lease boiler", "", (), 40)


def test_the_filter_drops_most_of_the_best_and_the_whole_query_answers(conn):
    # The best "deposit" matches are sessions; the workspace's are far down: fewer than the limit pass among the best.
    spy = _Spy(conn)
    sm._fts_rows(spy, sm._build_fts_query("deposit"), "AND c.source = 'workspace'", (), 120)
    assert len(spy.sql) == 3 and "JOIN memory_chunks c" in spy.sql[2]
    got = _same(conn, "deposit", "AND c.source = 'workspace'", (), 120)
    assert len(got) == 120 and {r[1] for r in got} == {"workspace"}
    _same(conn, "deposit", "AND (c.source != 'session' OR c.reference = ?)", ("s1",), 80)
    _same(conn, "deposit roof", "AND c.source = 'workspace' AND c.path LIKE ? ESCAPE '\\'", ("knowledge/%",), 80)


def test_few_matches_and_none(conn):
    assert len(_same(conn, "unit17", "", (), 80)) == 1
    assert len(_same(conn, "unit17 unit18 unit2999", "AND c.source = 'workspace'", (), 80)) == 0
    assert _same(conn, "nothing here", "", (), 80) == []
    assert len(_same(conn, "parking", "", (), 5000)) == 750          # past the matches: all of them
