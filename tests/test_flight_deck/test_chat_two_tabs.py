"""The same chat open in two places saves each live row once.

A team deck (2026-12): every open chat saves the live rows it shows, so a
chat open on a laptop and a phone wrote each row twice (about a quarter of
one chat's rows). Each page now says which tab it is; a row another tab wrote
moments ago comes back as that row's id, and the chat keeps showing it."""

from __future__ import annotations

import json

import pytest

from captain_claw.flight_deck.db import FlightDeckDB


@pytest.fixture
async def chat(tmp_path):
    db = FlightDeckDB(tmp_path / "fd.db")
    await db.init()
    user = await db.create_user("a@example.com", "x")
    await db.upsert_chat_session("proc-ana", user["id"], agent_id="ana")
    try:
        yield db, user["id"]
    finally:
        await db.close()


async def _rows(db, uid):
    return [(m["role"], m["content"]) for m in await db.get_chat_messages("proc-ana", uid, limit=100)]


TURN = [
    {"role": "user", "content": "how much did I spend on food?"},
    {"role": "tool", "content": "", "metadata": json.dumps({"tool_name": "datastore"})},
    {"role": "assistant", "content": "€640 this month.", "metadata": json.dumps({"model": "a"})},
]


async def test_the_second_tab_gets_the_first_tabs_rows(chat):
    db, uid = chat
    first = await db.add_chat_messages("proc-ana", uid, TURN, tab="laptop")
    # the phone labels the echo of the typed line differently: still the same row
    phone = [dict(TURN[0], metadata=json.dumps({"via": "web", "source_label": "Mac"})),
             TURN[1], dict(TURN[2], metadata=json.dumps({"model": "b"}))]
    known: list[int] = []
    second = await db.add_chat_messages("proc-ana", uid, phone, known=known, tab="phone")
    assert second == first and known == []   # the chat keeps them, with the same ids
    assert await _rows(db, uid) == [(m["role"], m["content"]) for m in TURN]


async def test_a_line_said_twice_is_two_rows_in_both_tabs(chat):
    db, uid = chat
    a1 = await db.add_chat_messages("proc-ana", uid, [{"role": "user", "content": "da"}], tab="laptop")
    a2 = await db.add_chat_messages("proc-ana", uid, [{"role": "user", "content": "da"}], tab="laptop")
    assert a1 != a2
    b = await db.add_chat_messages("proc-ana", uid, [{"role": "user", "content": "da"}] * 2, tab="phone")
    assert b == a1 + a2
    # a third "da" from the phone is new
    c = await db.add_chat_messages("proc-ana", uid, [{"role": "user", "content": "da"}], tab="phone")
    assert c[0] not in a1 + a2
    assert len(await _rows(db, uid)) == 3


async def test_other_rows_and_older_pages_are_written(chat):
    db, uid = chat
    await db.add_chat_messages("proc-ana", uid, TURN, tab="laptop")
    # a different tool row is a different row
    other = {"role": "tool", "content": "", "metadata": json.dumps({"tool_name": "web_fetch"})}
    await db.add_chat_messages("proc-ana", uid, [other], tab="phone")
    # a page that doesn't say which tab it is: as before
    await db.add_chat_messages("proc-ana", uid, TURN[:1])
    assert len(await _rows(db, uid)) == 5


async def test_rows_from_long_ago_are_not_matched(chat, monkeypatch):
    db, uid = chat
    first = await db.add_chat_messages("proc-ana", uid, TURN[:1], tab="laptop")
    monkeypatch.setattr(FlightDeckDB, "_TAB_ROWS_S", -1.0)
    again = await db.add_chat_messages("proc-ana", uid, TURN[:1], tab="phone")
    assert again != first and len(await _rows(db, uid)) == 2
