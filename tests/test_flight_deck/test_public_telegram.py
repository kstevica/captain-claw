"""A public agent's own Telegram bot (public_telegram.py, public_telegram_routes.py).

Pinned here:

* storage: the token sealed in the page's row, opened only by this deck,
  never in a view, a log entry or the audit log;
* the owner's routes: GET / PUT / DELETE and their shape; only the page's
  owner; a bad token, the deck's shared bot and another page's bot refused;
  the poller started and stopped; who talked to the bot kept on disconnect;
* one message: a new Telegram account on a page that makes codes gets one
  (named from Telegram) and the turn runs as that visitor; on a page without
  that it's asked for a code, which it then redeems; a paused page refuses;
  /start, /code, /help, /delete, /delete_now; files in (to the agent) and out
  (as documents); other media; groups ignored; one turn at a time;
* a visitor's scheduled task: its reply sent to their Telegram too;
* one visitor, every door: the page names its bot only while it answers;
  "Continue in Telegram" gives a one-time link (never the code) that puts
  the Telegram account on the visitor's own code, so the bot's turns are the
  page's visitor's, in the same conversation; a link is used once, for its own
  page, for a while; a revoked code isn't joined; an earlier Telegram code of
  theirs is told, not lost.

Telegram is never reached: ``telegram_shared.call`` is stubbed for the
routes, the poll loop is swapped for an idle one, and messages go straight
to ``handle_message`` with a fake sender; the agent's turn is a fake too
(visitor_turn has its own path through the member relay, as the MCP door's).
"""

from __future__ import annotations

import asyncio
import functools
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from captain_claw.flight_deck import fd_crypto, public_audit, public_schedules
from captain_claw.flight_deck import public_agents as pa
from captain_claw.flight_deck import public_telegram as pt
from captain_claw.flight_deck import telegram_shared as ts
from captain_claw.flight_deck.visitor_turn import TurnResult, run_visitor_turn
from test_flight_deck.test_agent_sharing import ADMIN, OWNER, REF, _client, _hdr
from test_flight_deck.test_public_agent_mcp import _chats
from test_flight_deck.test_public_agents import (  # noqa: F401 — fixtures
    SLUG,
    _bearer,
    _codes,
    _door,
    _guest_id,
    _guest_token,
    _publish,
    _set,
    pdeck,
    pws,
)

TOKEN = "555000:AAFakeTokenForTestsOnly_xyz"
OTHER_TOKEN = "556000:AAAnotherFakeToken_abc"
BOT = {"id": 555000, "is_bot": True, "username": "page_test_bot", "first_name": "Page bot"}
OTHER_BOT = {"id": 556000, "is_bot": True, "username": "other_test_bot", "first_name": "Other"}
TG_USER = 7001
CHAT = 7001


class FakeOut:
    """What the bot would send, kept."""

    def __init__(self) -> None:
        self.texts: list[tuple[str, str, list | None]] = []
        self.docs: list[tuple[str, str, bytes]] = []
        self.typing_count = 0
        self.blobs: dict[str, bytes] = {}

    async def text(self, chat_id, text, *, starters=None) -> None:
        self.texts.append((str(chat_id), text, starters))

    async def typing(self, chat_id) -> None:
        self.typing_count += 1

    async def document(self, chat_id, name, blob) -> None:
        self.docs.append((str(chat_id), name, blob))

    async def fetch(self, file_id) -> bytes:
        return self.blobs[file_id]

    async def close(self) -> None:
        pass

    @property
    def last(self) -> str:
        return self.texts[-1][1] if self.texts else ""


class FakeTurns:
    """The agent's side of a turn: what it was sent, as whom."""

    def __init__(self, reply: str = "Hello from the agent", files: list[str] | None = None,
                 error: str = "") -> None:
        self.calls: list[dict] = []
        self.reply, self.files, self.error = reply, files or [], error
        self.gate: asyncio.Event | None = None

    async def __call__(self, db, guest, row, rec, code, content, *, new=False):
        self.calls.append({"guest": guest, "code": code, "content": content, "new": new,
                           "ref": row["agent_ref"]})
        if self.gate is not None:
            await self.gate.wait()
        return TurnResult(reply=self.reply, files=list(self.files), error=self.error)


def _fake_call(calls: list):
    async def call(token, method, payload=None):
        calls.append((method, payload))
        if method == "getMe":
            if token == TOKEN:
                return {"ok": True, "result": dict(BOT)}
            if token == OTHER_TOKEN:
                return {"ok": True, "result": dict(OTHER_BOT)}
            return {"ok": False, "description": "Unauthorized"}
        return {"ok": True, "result": True}
    return call


@pytest.fixture
async def tg(pdeck, monkeypatch):  # noqa: F811
    calls: list = []
    monkeypatch.setattr(ts, "call", _fake_call(calls))
    monkeypatch.setattr(ts, "bot_id", lambda: "")

    async def idle(db, p):
        p.running = True
        await asyncio.Event().wait()

    monkeypatch.setattr(pt, "_poll_loop", idle)
    out = FakeOut()
    monkeypatch.setattr(pt, "_make_out", lambda token: out)
    turns = FakeTurns()
    monkeypatch.setattr(pt, "_run_turn", turns)
    for name in ("_PEOPLE", "_NOTICES", "_TRIES", "_LINKS"):
        getattr(pt, name).clear()
    pdeck.calls, pdeck.out, pdeck.turns = calls, out, turns
    try:
        yield pdeck
    finally:
        await pt.stop_all()
        for name in ("_PEOPLE", "_NOTICES", "_TRIES", "_LINKS"):
            getattr(pt, name).clear()


async def _connect_direct(db, token: str = TOKEN, me: dict = BOT) -> None:
    await db.set_public_agent_telegram(REF, pt.sealed_setting(token, me, base="http://fd.test", by=ADMIN))


def _msg(text: str = "", *, user: int = TG_USER, first: str = "Robin", chat_type: str = "private",
         **extra) -> dict:
    msg = {"message_id": 10, "chat": {"id": user, "type": chat_type},
           "from": {"id": user, "is_bot": False, "first_name": first}, **extra}
    if text:
        msg["text"] = text
    return msg


async def _say(env, text: str = "", **kw) -> None:
    await pt.handle_message(env.db, REF, env.out, _msg(text, **kw))


# ── Storage ──────────────────────────────────────────────────────────────


class TestStorage:
    async def test_the_token_is_sealed(self, tg):
        async with _client() as c:
            await _publish(c)
        await _connect_direct(tg.db)
        row = await tg.db.get_public_agent(REF)
        assert TOKEN not in row["telegram"]
        stored = json.loads(row["telegram"])
        assert fd_crypto.is_sealed(stored["token"])
        cfg = pt.load(row["telegram"])
        assert pt.token_of(cfg) == TOKEN
        assert cfg["bot_username"] == "page_test_bot" and cfg["bot_id"] == "555000"
        view = await pt.view(tg.db, row)
        assert TOKEN not in json.dumps(view)
        assert view["token_hint"] == ts.token_hint(TOKEN)

    def test_a_token_in_clear_is_never_used(self):
        raw = json.dumps({"token": TOKEN, "bot_id": "1", "bot_username": "x"})
        assert pt.token_of(pt.load(raw)) == ""
        assert pt.load("{}") == {} and pt.load("not json") == {} and pt.load(None) == {}


# ── The owner's routes ───────────────────────────────────────────────────


class TestRoutes:
    async def test_no_page_no_bot(self, tg):
        async with _client() as c:
            r = await c.get("/fd/public-telegram", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 404

    async def test_connect_view_disconnect(self, tg):
        async with _client() as c:
            await _publish(c)
            r = await c.get("/fd/public-telegram", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json() == {"connected": False, "bot_username": "", "bot_name": "", "token_hint": "",
                                "link": "", "status": "stopped", "error": "", "visitors": 0}

            r = await c.put("/fd/public-telegram", json={"ref": REF, "token": f"  {TOKEN} "},
                            headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            body = r.json()
            assert body == {"connected": True, "bot_username": "page_test_bot", "bot_name": "Page bot",
                            "token_hint": ts.token_hint(TOKEN), "link": "https://t.me/page_test_bot",
                            "status": "running", "error": "", "visitors": 0}
            assert TOKEN not in r.text
            methods = [m for m, _ in tg.calls]
            assert methods[:3] == ["getMe", "deleteWebhook", "setMyCommands"]
            assert pt.status(REF) == ("running", "")

            # Who talked to it stays when it's disconnected.
            code = (await _codes(c))[0]
            await tg.db.add_public_telegram_user(REF, "9", "9", code["id"])
            r = await c.delete("/fd/public-telegram", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert r.json()["connected"] is False and r.json()["status"] == "stopped"
            assert r.json()["visitors"] == 1
            assert pt.status(REF) == ("stopped", "")
            assert (await tg.db.get_public_agent(REF))["telegram"] == "{}"

        entries = await tg.db.list_public_audit(agent_ref=REF, actions=["telegram_on", "telegram_off"])
        assert {e["action"] for e in entries} == {"telegram_on", "telegram_off"}
        assert all(TOKEN not in json.dumps(e) for e in entries)
        on = next(e for e in entries if e["action"] == "telegram_on")
        assert json.loads(on["changes"]) == {"telegram": ["", "@page_test_bot"]}

    async def test_bad_tokens(self, tg):
        async with _client() as c:
            await _publish(c)
            for bad in ("", "no colon", "has space:x y", "9" * 300 + ":x", "bad:token", 42):
                r = await c.put("/fd/public-telegram", json={"ref": REF, "token": bad}, headers=_hdr(ADMIN))
                assert r.status_code == 400, bad
                assert r.json()["detail"]["code"] == "bad_token", bad
            r = await c.put("/fd/public-telegram", content=b"{not json", headers=_hdr(ADMIN))
            assert r.status_code == 400
            assert (await tg.db.get_public_agent(REF))["telegram"] == "{}"

    async def test_the_decks_shared_bot_is_refused(self, tg, monkeypatch):
        monkeypatch.setattr(ts, "bot_id", lambda: str(BOT["id"]))
        async with _client() as c:
            await _publish(c)
            r = await c.put("/fd/public-telegram", json={"ref": REF, "token": TOKEN}, headers=_hdr(ADMIN))
            assert r.status_code == 400
            assert r.json()["detail"]["code"] == "shared_bot"

    async def test_another_pages_bot_is_refused(self, tg):
        async with _client() as c:
            await _publish(c)
        now = "2026-01-01T00:00:00+00:00"
        await tg.db._db.execute(
            "INSERT INTO public_agents (agent_ref, owner_id, slug, enabled, paused, settings, created_at,"
            " updated_at, telegram) VALUES (?, ?, ?, 1, 0, '{}', ?, ?, ?)",
            ("process:other:1111111111111111", ADMIN, "other-page", now, now,
             pt.sealed_setting(TOKEN, BOT, base="", by=ADMIN)))
        await tg.db._db.commit()
        async with _client() as c:
            r = await c.put("/fd/public-telegram", json={"ref": REF, "token": TOKEN}, headers=_hdr(ADMIN))
            assert r.status_code == 400
            assert r.json()["detail"]["code"] == "bot_taken"
            # Another bot is fine, and the same page may connect its own bot again.
            r = await c.put("/fd/public-telegram", json={"ref": REF, "token": OTHER_TOKEN}, headers=_hdr(ADMIN))
            assert r.status_code == 200 and r.json()["bot_username"] == "other_test_bot"
            r = await c.put("/fd/public-telegram", json={"ref": REF, "token": OTHER_TOKEN}, headers=_hdr(ADMIN))
            assert r.status_code == 200

    async def test_only_the_pages_owner(self, tg):
        async with _client() as c:
            await _publish(c)
            r = await c.get("/fd/public-telegram", params={"ref": REF}, headers=_hdr(OWNER))
            assert r.status_code == 404
            r = await c.put("/fd/public-telegram", json={"ref": REF, "token": TOKEN}, headers=_hdr(OWNER))
            assert r.status_code in (403, 404)
            r = await c.delete("/fd/public-telegram", params={"ref": REF}, headers=_hdr(OWNER))
            assert r.status_code == 404
            r = await c.get("/fd/public-telegram", params={"ref": REF})
            assert r.status_code == 401

    async def test_start_all_and_stop_all(self, tg):
        async with _client() as c:
            await _publish(c)
        await _connect_direct(tg.db)
        await pt.start_all(tg.db)
        assert pt.status(REF) == ("running", "")
        pt._POLLERS[REF].error = "Another program is reading this bot's messages"
        assert pt.status(REF)[0] == "error"
        view = await pt.view(tg.db, await tg.db.get_public_agent(REF))
        assert view["status"] == "error" and "Another program" in view["error"]
        await pt.stop_all()
        assert pt.status(REF) == ("stopped", "")

    async def test_the_bot_follows_the_page(self, tg):
        """Off while the page is private or taken down; on again once public.
        A paused page's bot runs (it answers that the page is paused)."""
        async with _client() as c:
            await _publish(c)
            await _connect_direct(tg.db)
            await pt.restart(tg.db, REF)
            assert pt.status(REF)[0] == "running"
            await _set(c, paused=True)
            assert pt.status(REF)[0] == "running"
            await _set(c, paused=False)
            assert (await _set(c, on=False)).status_code == 200
            assert pt.status(REF)[0] == "stopped"
            await pt.start_all(tg.db)           # a restart of the deck keeps it off
            assert pt.status(REF)[0] == "stopped"
            await _publish(c)
            assert pt.status(REF)[0] == "running"
            # The token is kept while it's private: the same bot comes back.
            assert pt.load((await tg.db.get_public_agent(REF)).get("telegram")).get("bot_username")
        # Taken down by an admin: no bot, whatever restarts it.
        await tg.db.set_public_agent_taken_down(REF, '{"reason": "x", "at": "2026-01-01T00:00:00+00:00", "by": "a"}')
        await pt.restart(tg.db, REF)
        assert pt.status(REF)[0] == "stopped"


# ── One message ──────────────────────────────────────────────────────────


class TestMessages:
    async def test_a_new_person_gets_a_code_of_their_own(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        await _say(tg, "What can you do?")
        assert len(tg.turns.calls) == 1
        call = tg.turns.calls[0]
        assert call["content"] == "What can you do?" and call["new"] is False
        assert pa.guest_display_name(call["guest"]) == "Robin"
        link = await tg.db.get_public_telegram_user(REF, str(TG_USER))
        assert link is not None and link["code_id"] == call["code"]["id"]
        assert link["chat_id"] == str(CHAT)
        stored = await tg.db.get_public_code(call["code"]["id"])
        assert stored["origin"] == "auto" and stored["label"] == "Telegram · Robin"
        assert tg.out.last == "Hello from the agent"
        assert tg.out.typing_count >= 1

        await _say(tg, "And then?")
        assert tg.turns.calls[1]["code"]["id"] == call["code"]["id"]
        assert await tg.db.count_public_telegram_users(REF) == 1

    async def test_without_codes_for_new_visitors_asks_for_one(self, tg):
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
        await _connect_direct(tg.db)
        await _say(tg, "hello")
        assert tg.out.last == pt.TEXT_NEEDS_CODE and not tg.turns.calls
        await _say(tg, "AAAA-BBBB-CCCC")
        assert tg.out.last == pt.TEXT_BAD_CODE
        await _say(tg, code["code"].lower())
        assert tg.out.last == pt.TEXT_SIGNED_IN
        await _say(tg, "Now a question")
        assert tg.turns.calls[0]["code"]["id"] == code["id"]
        assert tg.turns.calls[0]["content"] == "Now a question"

    async def test_start_with_a_code(self, tg):
        async with _client() as c:
            await _publish(c)
            await _set(c, settings={"welcome": "Hi, I help with recipes.",
                                    "starters": ["Dinner ideas", "Use up rice"]})
            code = (await _codes(c))[0]
        await _connect_direct(tg.db)
        await _say(tg, "/start")
        text, starters = tg.out.texts[-1][1], tg.out.texts[-1][2]
        assert text.startswith("Hi, I help with recipes.") and pt.TEXT_NEEDS_CODE in text
        assert not starters
        await _say(tg, f"/start {code['code']}")
        assert tg.out.texts[-1][1] == "Hi, I help with recipes."
        assert tg.out.texts[-1][2] == ["Dinner ideas", "Use up rice"]
        assert (await tg.db.get_public_telegram_user(REF, str(TG_USER)))["code_id"] == code["id"]

    async def test_code_tries_are_limited(self, tg):
        async with _client() as c:
            await _publish(c)
        await _connect_direct(tg.db)
        for _ in range(pt.CODE_TRIES[0][0]):
            await _say(tg, "AAAA-BBBB-CCCC")
            assert tg.out.last == pt.TEXT_BAD_CODE
        await _say(tg, "AAAA-BBBB-CCCC")
        assert tg.out.last == pt.TEXT_TOO_MANY

    async def test_a_paused_page_refuses(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
            await _set(c, paused=True)
        await _connect_direct(tg.db)
        await _say(tg, "hello")
        assert "taking a break" in tg.out.last and not tg.turns.calls
        await _say(tg, "hello again")
        assert len(tg.out.texts) == 1   # told once, not every message

    async def test_a_revoked_code_lets_go(self, tg):
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            await _connect_direct(tg.db)
            await _say(tg, code["code"])
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
        await _say(tg, "still there?")
        assert not tg.turns.calls
        assert "no longer works" in tg.out.texts[-2][1]
        assert tg.out.last == pt.TEXT_NEEDS_CODE
        assert await tg.db.get_public_telegram_user(REF, str(TG_USER)) is None

    async def test_commands(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        await _say(tg, "/help")
        assert "/delete" in tg.out.last and not tg.turns.calls
        await _say(tg, "/code")       # nothing yet: no code made just to show it
        assert tg.out.last == pt.TEXT_NO_CODE
        await _say(tg, "/delete_now")
        assert tg.out.last == pt.TEXT_NOTHING_TO_DELETE
        assert await tg.db.get_public_telegram_user(REF, str(TG_USER)) is None
        await _say(tg, "hello")
        await _say(tg, "/code")
        link = await tg.db.get_public_telegram_user(REF, str(TG_USER))
        raw = pa.open_code((await tg.db.get_public_code(link["code_id"]))["code_enc"])
        assert raw in tg.out.last and f"http://fd.test/a/{SLUG}#c={raw}" in tg.out.last
        await _say(tg, "/new")
        assert tg.turns.calls[-1]["new"] is True and tg.turns.calls[-1]["content"] == ""
        assert tg.out.last == pt.TEXT_NEW
        await _say(tg, "/new Plan a trip")
        assert tg.turns.calls[-1]["new"] is True and tg.turns.calls[-1]["content"] == "Plan a trip"
        assert tg.out.last == "Hello from the agent"
        await _say(tg, "/delete")
        assert tg.out.last == pt.TEXT_DELETE_ASK
        assert await tg.db.get_public_code(link["code_id"]) is not None

    async def test_delete_now_forgets_them(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        await _say(tg, "hello")
        code_id = tg.turns.calls[0]["code"]["id"]
        await _say(tg, "/delete_now")
        assert tg.out.last == pt.TEXT_DELETED
        assert await tg.db.get_public_code(code_id) is None
        assert await tg.db.get_public_telegram_user(REF, str(TG_USER)) is None
        # Writing again starts over with a new code.
        await _say(tg, "hello again")
        assert tg.turns.calls[-1]["code"]["id"] != code_id

    async def test_files_the_turn_made_go_as_documents(self, tg, monkeypatch):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        tg.turns.files = ["reports/summary.pdf", "chart.png"]
        got: list[str] = []

        async def download(db, guest, rec, fid):
            got.append(fid)
            return b"bytes of " + fid.encode()

        monkeypatch.setattr(pt, "_download", download)
        await _say(tg, "Make me a report")
        assert got == ["reports/summary.pdf", "chart.png"]
        assert tg.out.docs == [(str(CHAT), "summary.pdf", b"bytes of reports/summary.pdf"),
                               (str(CHAT), "chart.png", b"bytes of chart.png")]

    async def test_a_document_goes_to_the_agent(self, tg, monkeypatch):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        sent: list[tuple[str, bytes]] = []

        async def upload(db, guest, rec, name, blob):
            sent.append((name, blob))
            return "uploads/notes.pdf"

        async def awake(rec):
            return rec

        monkeypatch.setattr(pt, "_upload", upload)
        monkeypatch.setattr(pt, "_awake_record", awake)
        tg.out.blobs["F1"] = b"%PDF-1.4"
        await _say(tg, caption="Summarize this",
                   document={"file_id": "F1", "file_name": "notes.pdf", "file_size": 8})
        assert sent == [("notes.pdf", b"%PDF-1.4")]
        assert tg.turns.calls[0]["content"] == "Summarize this\n\n[Attached file: notes.pdf → saved/uploads/notes.pdf]"
        # A kind the agent doesn't take, and one over Telegram's limit.
        await _say(tg, document={"file_id": "F2", "file_name": "tool.exe", "file_size": 8})
        assert tg.out.last == pt.TEXT_FILE_KIND
        await _say(tg, document={"file_id": "F3", "file_name": "big.pdf", "file_size": pt.FILE_IN_MAX + 1})
        assert tg.out.last == pt.TEXT_FILE_BIG
        assert len(tg.turns.calls) == 1

    async def test_voice_and_other_media(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        await _say(tg, voice={"file_id": "V1", "duration": 3})
        assert tg.out.last == pt.TEXT_MEDIA and not tg.turns.calls

    async def test_an_error_is_told(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        tg.turns.reply, tg.turns.error = "", "You've used today's messages."
        await _say(tg, "hello")
        assert tg.out.last == "You've used today's messages."

    async def test_groups_and_bots_are_ignored(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        p = pt._Poller(ref=REF, token=TOKEN, out=tg.out)
        pt._dispatch(tg.db, p, {"update_id": 1, "message": _msg("hi", chat_type="group")})
        bot = _msg("hi")
        bot["from"]["is_bot"] = True
        pt._dispatch(tg.db, p, {"update_id": 2, "message": bot})
        await asyncio.sleep(0.05)
        assert not tg.turns.calls and not tg.out.texts and not pt._TASKS

    async def test_one_turn_at_a_time(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        tg.turns.gate = asyncio.Event()
        p = pt._Poller(ref=REF, token=TOKEN, out=tg.out)
        pt._dispatch(tg.db, p, {"update_id": 1, "message": _msg("first")})
        for _ in range(100):
            if tg.turns.calls:
                break
            await asyncio.sleep(0.01)
        pt._dispatch(tg.db, p, {"update_id": 2, "message": _msg("second")})
        await asyncio.sleep(0.05)
        assert [x["content"] for x in tg.turns.calls] == ["first"]
        assert pt.TEXT_QUEUED in [t for _, t, _ in tg.out.texts]
        tg.turns.gate.set()
        for _ in range(200):
            if len(tg.turns.calls) == 2 and not pt._TASKS:
                break
            await asyncio.sleep(0.01)
        assert [x["content"] for x in tg.turns.calls] == ["first", "second"]


# ── A visitor's scheduled task ───────────────────────────────────────────


async def _connect(c) -> None:
    """The bot connected through the owner's route: stored and answering."""
    r = await c.put("/fd/public-telegram", json={"ref": REF, "token": TOKEN}, headers=_hdr(ADMIN))
    assert r.status_code == 200, r.text


async def _web_link(c, token: str) -> str:
    """"Continue in Telegram": the ``/start`` argument of the visitor's link."""
    r = await c.post(f"/fd/public/a/{SLUG}/telegram", headers=_bearer(token))
    assert r.status_code == 200, r.text
    link = r.json()["link"]
    assert link.startswith("https://t.me/page_test_bot?start=")
    return link.split("start=", 1)[1]


class TestOneVisitorEveryDoor:
    async def test_the_page_names_its_bot_only_while_it_answers(self, tg):
        async with _client() as c:
            await _publish(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["telegram"] == ""
            await _connect_direct(tg.db)          # kept, but nobody reads it
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["telegram"] == ""
            await _connect(c)
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["telegram"] == "page_test_bot"
            r = await c.delete("/fd/public-telegram", params={"ref": REF}, headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
            assert (await c.get(f"/fd/public/a/{SLUG}")).json()["telegram"] == ""

    async def test_continue_in_telegram_is_the_same_visitor(self, tg):
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            r = await c.post(f"/fd/public/a/{SLUG}/telegram", headers=_bearer(token))
            assert r.status_code == 404 and r.json()["detail"]["code"] == "no_telegram"
            await _connect(c)
            assert (await c.post(f"/fd/public/a/{SLUG}/telegram")).status_code == 401
            start = await _web_link(c, token)
            assert start.startswith(pt.LINK_PREFIX) and len(start) <= 64
            assert re.fullmatch(r"[A-Za-z0-9_-]+", start)      # what Telegram's start takes
            assert pa.normalize_code(start) is None
            assert code["code"] not in start
            me = (await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).json()
            assert me["telegram"] is False

        await _say(tg, f"/start {start}")
        assert tg.out.last == pt.TEXT_LINKED and not tg.turns.calls
        assert (await tg.db.get_public_telegram_user(REF, str(TG_USER)))["code_id"] == code["id"]
        await _say(tg, "What did I ask you on the page?")
        call = tg.turns.calls[-1]
        assert call["code"]["id"] == code["id"]
        assert str(call["guest"]["id"]) == await _guest_id(tg.db, code["id"])

        async with _client() as c:
            me = (await c.get(f"/fd/public/a/{SLUG}/me", headers=_bearer(token))).json()
            assert me["telegram"] is True

        # Used once: the same link brings nobody else in.
        await _say(tg, f"/start {start}", user=TG_USER + 1)
        assert tg.out.last == pt.TEXT_LINK_STALE
        assert await tg.db.get_public_telegram_user(REF, str(TG_USER + 1)) is None

    async def test_a_link_is_for_its_page_and_a_while(self, tg):
        token = pt.make_link("another-page", "code-1")
        assert pt.take_link(REF, token) == ""
        assert pt.take_link("another-page", token) == "code-1"     # the wrong page left it alone
        assert pt.take_link("another-page", token) == ""           # used
        token = pt.make_link(REF, "code-2")
        pt._LINKS[token] = (REF, "code-2", time.monotonic() - 1)
        assert pt.take_link(REF, token) == ""
        assert pt.take_link(REF, "web_never-made") == ""

    async def test_a_revoked_code_is_not_joined(self, tg):
        async with _client() as c:
            await _publish(c)
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            await _connect(c)
            start = await _web_link(c, token)
            r = await c.patch(f"/fd/public-agents/codes/{code['id']}", json={"active": False},
                              headers=_hdr(ADMIN))
            assert r.status_code == 200, r.text
        await _say(tg, f"/start {start}")
        assert "no longer works" in tg.out.last
        assert await tg.db.get_public_telegram_user(REF, str(TG_USER)) is None

    async def test_their_earlier_telegram_code_is_told(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
            await _connect(c)
            code = (await _codes(c))[0]
            token = await _guest_token(c, code["code"])
            start = await _web_link(c, token)
        await _say(tg, "hello")                    # Telegram first: a code of its own
        own = tg.turns.calls[0]["code"]
        assert own["id"] != code["id"]
        await _say(tg, f"/start {start}")
        assert tg.out.last.startswith(pt.TEXT_LINKED)
        assert pa.open_code(own["code_enc"]) in tg.out.last
        await _say(tg, "Now from the web visitor")
        assert tg.turns.calls[-1]["code"]["id"] == code["id"]

        # Joining the code it already speaks as says nothing about an old one.
        async with _client() as c:
            start = await _web_link(c, token)
        await _say(tg, f"/start {start}")
        assert tg.out.last == pt.TEXT_LINKED


class TestScheduledDelivery:
    async def test_the_reply_reaches_their_telegram(self, tg):
        async with _client() as c:
            await _publish(c)
            await _door(c)
        await _connect_direct(tg.db)
        await _say(tg, "hello")
        code_id = tg.turns.calls[0]["code"]["id"]
        before = len(tg.out.texts)
        await public_schedules._to_telegram(tg.db, REF, code_id, "Morning news", "Three things today.")
        assert tg.out.texts[before:] == [(str(CHAT), "⏰ Morning news\n\nThree things today.", None)]
        # Nobody on Telegram for another code; a paused page sends nothing.
        assert await pt.deliver(tg.db, REF, "no-such-code", "x") == 0
        async with _client() as c:
            await _set(c, paused=True)
        assert await pt.deliver(tg.db, REF, code_id, "x") == 0

    async def test_never_raises(self, tg, monkeypatch):
        async def boom(*a, **kw):
            raise RuntimeError("down")

        monkeypatch.setattr(pt, "deliver", boom)
        await public_schedules._to_telegram(tg.db, REF, "c", "t", "r")   # no raise

    def test_actions_are_known(self):
        assert public_audit.ACTIONS["telegram_on"] == "page"
        assert public_audit.ACTIONS["telegram_off"] == "page"


# ── The turn itself, through the member relay (visitor_turn) ─────────────


async def _turn_args(db, code_id: str):
    row, rec = await pa.resolve_public(db, SLUG)
    guest, row, rec, code = await pa._check_code(db, await db.get_public_code(code_id), row, rec)
    return guest, row, rec, code


class TestVisitorTurn:
    def test_a_persons_turn(self, pws, monkeypatch):  # noqa: F811
        from captain_claw.flight_deck import visitor_push

        monkeypatch.setattr(visitor_push, "_spawn", lambda coro: coro.close())
        guest, row, rec, code = pws.portal.call(_turn_args, pws.db, pws.code["id"])
        gid = pws.portal.call(_guest_id, pws.db, pws.code["id"])
        run = functools.partial(run_visitor_turn, pws.db, guest, row, rec, code, "A", "What's on tonight?")
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(pws.portal.call, run)
            chat = _chats(pws, 1)[0]
            assert chat["content"] == "What's on tonight?"
            p = pws.agent.wait_requests(1)[0]["payload"]
            assert p["sub"] == gid and p["lane"] == "A" and p["kind"] == "public"
            assert not p.get("via") and not p.get("via_name")   # the visitor's own message
            # A reply before its message reached the agent is another one's.
            pws.agent.push(0, {"type": "chat_message", "role": "assistant", "content": "Not this one."})
            pws.agent.push(0, {"type": "chat_message", "role": "user", "content": chat["content"]})
            pws.agent.push(0, {"type": "chat_message", "role": "assistant", "content": "A concert at eight."})
            pws.agent.push(0, {"type": "chat_message", "role": "file",
                               "content": "/workspace/saved/visit/plan.md"})
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
            result = fut.result(10)
        assert result.error == "" and result.reply == "A concert at eight."
        assert result.files == ["visit/plan.md"]

    def test_a_new_conversation(self, pws, monkeypatch):  # noqa: F811
        from captain_claw.flight_deck import visitor_push

        monkeypatch.setattr(visitor_push, "_spawn", lambda coro: coro.close())
        guest, row, rec, code = pws.portal.call(_turn_args, pws.db, pws.code["id"])
        run = functools.partial(run_visitor_turn, pws.db, guest, row, rec, code, "A", "", new=True)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(pws.portal.call, run)
            chat = _chats(pws, 1)[0]
            assert chat["content"] == "/new"
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
            result = fut.result(10)
        assert result.error == "" and result.reply == ""
        assert len(_chats(pws, 1)) == 1      # nothing sent after /new

    def test_a_refusal_comes_back(self, pws, monkeypatch):  # noqa: F811
        from captain_claw.flight_deck import visitor_push

        monkeypatch.setattr(visitor_push, "_spawn", lambda coro: coro.close())
        guest, row, rec, code = pws.portal.call(_turn_args, pws.db, pws.code["id"])
        run = functools.partial(run_visitor_turn, pws.db, guest, row, rec, code, "A", "Hello?")
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(pws.portal.call, run)
            chat = _chats(pws, 1)[0]
            pws.agent.push(0, {"type": "error", "code": "not_allowed", "message": "Not on this page"})
            pws.agent.push(0, {"type": "status", "status": "ready", "turn_end": chat["_fd_turn"]})
            result = fut.result(10)
        assert result.error == "Not on this page" and result.error_code == "not_allowed"
        assert result.reply == ""
