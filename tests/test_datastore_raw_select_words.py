"""A raw SELECT is judged on the statement's own words.

A parcel register's query used replace() to tidy tracking links and was
refused as "Mutation keyword 'replace'". The keyword check now skips strings,
quoted names and comments, and lets the replace() function through; REPLACE
INTO and the other statements stay refused."""

from __future__ import annotations

import pytest

from captain_claw import datastore as ds
from captain_claw.datastore import DatastoreManager

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def dm(tmp_path, monkeypatch):
    mgr = DatastoreManager(db_path=tmp_path / "store" / "datastore.db")
    monkeypatch.setattr(ds, "_manager", mgr)
    await mgr.create_table("parcels", [{"name": "code", "type": "text"}, {"name": "link", "type": "text"},
                                       {"name": "note", "type": "text"}])
    await mgr.insert_rows("parcels", [{"code": "A1", "link": "http://track.example/A1",
                                       "note": "update pending"}])
    yield mgr
    await mgr.close()


@pytest.mark.parametrize("sql,expect", [
    ("SELECT replace(link, 'http:', 'https:') AS link FROM parcels", [["https://track.example/A1"]]),
    ("SELECT REPLACE (link, 'http:', 'https:') FROM parcels", [["https://track.example/A1"]]),
    ("SELECT code FROM parcels WHERE note = 'update pending'", [["A1"]]),
    ("SELECT code FROM parcels WHERE note LIKE '%delete%' OR note LIKE 'insert%'", []),
    ("SELECT code AS \"create\" FROM parcels -- drop nothing\n", [["A1"]]),
    ("SELECT code FROM parcels /* update later */", [["A1"]]),
])
async def test_selects_that_only_mention_the_words_run(dm, sql, expect):
    assert (await dm.raw_select(sql))["rows"] == expect


@pytest.mark.parametrize("sql", [
    "SELECT 1; REPLACE INTO parcels (code) VALUES ('x')",
    "SELECT 1; DELETE FROM parcels",
    "SELECT 'a'; DROP TABLE parcels",
    "SELECT '''; DELETE FROM parcels",   # the quote ends before the statement
    "SELECT 1 WHERE 'unterminated DELETE",
    "SELECT 1; ATTACH DATABASE 'x.db' AS x",
])
async def test_statements_stay_refused(dm, sql):
    with pytest.raises(ValueError, match="Mutation keyword"):
        await dm.raw_select(sql)


async def test_outside_quotes_keeps_length():
    sql = "SELECT 'it''s update' , \"delete\" -- x\nFROM t"
    out = ds._sql_outside_quotes(sql)
    assert len(out) == len(sql) and "update" not in out and "delete" not in out and "FROM t" in out
