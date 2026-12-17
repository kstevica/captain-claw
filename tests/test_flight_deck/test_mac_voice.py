"""Captain for Mac's voice — a short line, spoken (mac_voice.py).

Pinned here:

* only a Mac's own token ("Desktop · …", still unrevoked) is answered — not a
  browser's token, not a person's sign-in, not nothing;
* the line is spoken with the key of the Mac's OWNER (theirs, else the
  team's), never somebody else's, and the key never comes back;
* with no key the Mac is told so (it then speaks with its own voice), and
  nothing is counted or sent;
* a line is short and one line of text; an odd language or voice name is
  dropped, not passed on;
* the streamed line is the same line under the same rules: its sound comes
  piece by piece as it is made, a refusal before the first piece is an
  ordinary error, and a Mac that hangs up ends the making of it;
* a Mac may ask only so often in a minute, each Mac counted on its own;
* a refused key or a failing service is a plain answer, never a 401 (the app
  reads 401 as "not connected to Flight Deck").
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from captain_claw import soniox_api
from captain_claw.flight_deck import auth
from captain_claw.flight_deck import glasses_bridge as gb
from captain_claw.flight_deck import mac_voice as mv
from captain_claw.flight_deck import soniox_routes as sr
from captain_claw.flight_deck.auth import create_access_token, hash_token, new_pat
from captain_claw.flight_deck.db import FlightDeckDB
from captain_claw.soniox_api import SonioxError

ALICE, BOB = "alice", "bob"
KEY_ALICE, KEY_BOB, KEY_TEAM = "sk-alice-000000000000", "sk-bob-0000000000000000", "sk-team-00000000000000"


@pytest.fixture()
async def db(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("FD_AUTH_ENABLED", "true")
    for var in ("FD_LOCKDOWN", "SONIOX_API_KEY", "SONIOX_API_BASE", "SONIOX_TTS_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    sr._ENV_META.clear()
    monkeypatch.setattr(mv, "_ASKED", {})
    d = FlightDeckDB(str(tmp_path / "fd.db"))
    await d.init()
    prev = auth._db
    auth.set_auth_db(d)
    now = "2026-01-01T00:00:00Z"
    for uid in (ALICE, BOB):
        await d._db.execute(
            "INSERT INTO users (id, email, password_hash, display_name, role, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)", (uid, f"{uid}@x.co", "h", uid.title(), "user", now, now))
    await d._db.commit()
    try:
        yield d
    finally:
        auth.set_auth_db(prev)
        await d.close()


@pytest.fixture()
def said(monkeypatch):
    """What reached the speech service: ``(key, text, voice, language, format)``."""
    calls: list[tuple] = []
    state = {"fail": None}

    async def synthesize(api_key, text, *, voice="", language="", audio_format="mp3", timeout=90.0):
        calls.append((api_key, text, voice, language, audio_format))
        if state["fail"] is not None:
            raise state["fail"]
        return b"ID3-speech:" + text.encode()[:40]

    monkeypatch.setattr(soniox_api, "synthesize", synthesize)
    calls_and_state = type("Said", (), {"calls": calls, "state": state})
    return calls_and_state


@pytest.fixture()
def streamed(monkeypatch):
    """The realtime voice, standing in: what it was asked, and what it does."""
    class Voice:
        calls: list[tuple] = []
        pieces: list = [b"\x01\x00" * 40, b"\x02\x00" * 40, b"\x03\x00" * 40]
        closed = 0
        gate: asyncio.Event | None = None

    voice = Voice()
    voice.calls = []

    async def pcm(text, *, language="", voice="", api_key=""):
        v = state
        v.calls.append((api_key, text, voice, language))
        try:
            for i, piece in enumerate(v.pieces):
                if isinstance(piece, Exception):
                    raise piece
                if i and v.gate is not None:
                    await v.gate.wait()
                yield piece
        finally:
            await asyncio.sleep(0)      # letting go of the service takes a moment
            v.closed += 1

    state = voice
    monkeypatch.setattr(gb, "soniox_tts_pcm", pcm)
    return voice


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(mv.router)
    return TestClient(app, client=("127.0.0.1", 50123))


async def _pat(db, uid=ALICE, name="Desktop · Studio Mac") -> dict:
    raw = new_pat()
    await db.create_pat(uid, hash_token(raw), name)
    return {"Authorization": f"Bearer {raw}"}


async def _save(owner, key):
    await sr._write(owner, {sr._K_KEY: key, sr._K_META: json.dumps({"verified": True})})


async def test_a_mac_hears_its_line_made_with_its_owners_key(db, said):
    await _save(ALICE, KEY_ALICE)
    await _save(BOB, KEY_BOB)
    mac = await _pat(db, BOB)
    r = _client().post("/fd/clip/speak", headers=mac, json={"text": "Gotovo je.", "language": "hr", "voice": "emma"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/mpeg" and r.content.startswith(b"ID3-speech:")
    assert said.calls == [(KEY_BOB, "Gotovo je.", "Emma", "hr", "mp3")]
    assert KEY_BOB.encode() not in r.content and KEY_BOB not in str(r.headers)


async def test_the_teams_key_speaks_for_a_person_with_none(db, said):
    await auth.get_db().set_system_setting(sr._K_SHARED_KEY, KEY_TEAM)
    r = _client().post("/fd/clip/speak", headers=await _pat(db), json={"text": "Done."})
    assert r.status_code == 200, r.text
    assert said.calls[0][0] == KEY_TEAM


async def test_only_a_macs_own_token_is_answered(db, said):
    await _save(ALICE, KEY_ALICE)
    c = _client()
    browser = await _pat(db, name="Browser · Chrome on macOS")
    person = {"Authorization": f"Bearer {create_access_token(ALICE)}"}
    for headers in (browser, person, {}, {"Authorization": "Bearer ccpat_made_up"}):
        for call in (lambda h: c.post("/fd/clip/speak", headers=h, json={"text": "Done."}),
                     lambda h: c.get("/fd/clip/voice", headers=h)):
            r = call(headers)
            assert r.status_code == 401 and r.json()["detail"] == mv.NOT_A_MAC, (headers, r.text)
    assert said.calls == []
    # … and not once the person disconnected that Mac.
    mac = await _pat(db)
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "Done."}).status_code == 200
    rows = await db.list_pats(ALICE)
    for row in rows:
        await db.revoke_pat(row["id"], ALICE)
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "Done."}).status_code == 401
    assert len(said.calls) == 1


async def test_no_key_says_so_and_nothing_is_sent_or_counted(db, said):
    c = _client()
    mac = await _pat(db)
    for _ in range(mv.PER_MINUTE + 5):
        r = c.post("/fd/clip/speak", headers=mac, json={"text": "Done."})
        assert r.status_code == 404 and r.json()["detail"] == sr.NOT_CONNECTED
    assert said.calls == []
    voice = c.get("/fd/clip/voice", headers=mac).json()
    assert voice["connected"] is False and "Emma" in voice["voices"] and voice["voice"] == soniox_api.DEFAULT_VOICE
    await _save(ALICE, KEY_ALICE)
    assert c.get("/fd/clip/voice", headers=mac).json()["connected"] is True
    assert KEY_ALICE not in c.get("/fd/clip/voice", headers=mac).text
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "Done."}).status_code == 200


async def test_the_line_is_short_one_line_and_plainly_named(db, said):
    await _save(ALICE, KEY_ALICE)
    c = _client()
    mac = await _pat(db)
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "  \n\t "}).status_code == 422
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "x" * (mv.MAX_CHARS + 1)}).status_code == 422
    assert said.calls == []
    r = c.post("/fd/clip/speak", headers=mac,
               json={"text": "Done.\n\nTwo  files\x00 saved.\x1b[0m", "language": "en-US; DROP", "voice": "Nobody"})
    assert r.status_code == 200, r.text
    key, text, voice, language, fmt = said.calls[0]
    assert text == "Done. Two files saved. [0m" and voice == "" and language == "" and fmt == "mp3"
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "x" * mv.MAX_CHARS}).status_code == 200


async def test_a_mac_asks_only_so_often_and_each_mac_on_its_own(db, said):
    await _save(ALICE, KEY_ALICE)
    await _save(BOB, KEY_BOB)
    c = _client()
    mac, other = await _pat(db), await _pat(db, BOB)
    for _ in range(mv.PER_MINUTE):
        assert c.post("/fd/clip/speak", headers=mac, json={"text": "Done."}).status_code == 200
    r = c.post("/fd/clip/speak", headers=mac, json={"text": "Done."})
    assert r.status_code == 429 and r.json()["detail"] == mv.TOO_OFTEN
    assert len(said.calls) == mv.PER_MINUTE
    assert c.post("/fd/clip/speak", headers=other, json={"text": "Done."}).status_code == 200


def test_the_minute_passes():
    mv._ASKED.clear()
    for i in range(mv.PER_MINUTE):
        assert mv._may_ask("t", now=100.0 + i)
    assert not mv._may_ask("t", now=130.0)
    assert mv._may_ask("t", now=161.0)       # the first one is over a minute old
    mv._ASKED.clear()


async def test_a_refused_key_or_a_failing_service_is_a_plain_answer(db, said):
    await _save(ALICE, KEY_ALICE)
    c = _client()
    mac = await _pat(db)
    said.state["fail"] = SonioxError(401, "Soniox refused the key")
    r = c.post("/fd/clip/speak", headers=mac, json={"text": "Done."})
    assert r.status_code == 400 and "refused" in r.json()["detail"]
    said.state["fail"] = SonioxError(0, "Soniox couldn't be reached (ConnectError)")
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "Done."}).status_code == 502
    said.state["fail"] = SonioxError(400, "language not supported")
    assert c.post("/fd/clip/speak", headers=mac, json={"text": "Done."}).status_code == 422


# ── the line, streamed ──────────────────────────────────────────────


async def _uses(db) -> list[dict]:
    async with db._db.execute("SELECT detail FROM usage_logs WHERE event_type = 'soniox_call'") as cur:
        return [json.loads(row[0]) for row in await cur.fetchall()]


async def test_the_streamed_line_is_the_owners_and_comes_as_raw_sound(db, said, streamed):
    await _save(ALICE, KEY_ALICE)
    await _save(BOB, KEY_BOB)
    r = _client().post("/fd/clip/speak/stream", headers=await _pat(db, BOB),
                       json={"text": "Otvaram\n Numbers.", "language": "hr", "voice": "emma"})
    assert r.status_code == 200, r.text
    assert r.content == b"".join(streamed.pieces)
    assert r.headers["content-type"] == "audio/pcm"
    assert int(r.headers["x-audio-rate"]) == sr.STREAM_RATE == gb._STREAM_SAMPLE_RATE
    # Nothing between the deck and the Mac may collect it first.
    assert r.headers["x-accel-buffering"] == "no" and "no-transform" in r.headers["cache-control"]
    assert streamed.calls == [(KEY_BOB, "Otvaram Numbers.", "Emma", "hr")] and said.calls == []
    assert KEY_BOB not in str(r.headers)
    use = (await _uses(db))[-1]
    assert use["kind"] == "tts" and use["source"] == "mac" and use["streamed"] and use["ok"] and use["chars"] == 16


async def test_the_first_piece_is_sent_before_the_rest_is_made(db, streamed):
    """Asked as the server asks: the beginning is out while the rest isn't made yet,
    and a Mac that hangs up there ends the making — let go of, and noted."""
    await _save(ALICE, KEY_ALICE)
    streamed.gate = asyncio.Event()
    app = FastAPI()
    app.include_router(mv.router)
    body, sent, heard, gone = json.dumps({"text": "Opening Numbers."}).encode(), [], asyncio.Event(), asyncio.Event()
    asked = False

    async def receive():
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message.get("body"):
            heard.set()

    headers = [(k.lower().encode(), v.encode()) for k, v in {
        **(await _pat(db)), "content-type": "application/json", "content-length": str(len(body))}.items()]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/fd/clip/speak/stream", "raw_path": b"/fd/clip/speak/stream", "query_string": b"",
             "root_path": "", "headers": headers, "client": ("127.0.0.1", 50123), "server": ("127.0.0.1", 80)}
    answer = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(heard.wait(), 5)
    assert [m["body"] for m in sent if m.get("body")] == [streamed.pieces[0]] and streamed.closed == 0
    gone.set()
    await asyncio.wait_for(answer, 5)
    for _ in range(100):
        if not mv._MAKING and streamed.closed:
            break
        await asyncio.sleep(0.01)
    assert streamed.closed == 1 and not mv._MAKING
    assert [m["body"] for m in sent if m.get("body")] == [streamed.pieces[0]]
    assert (await _uses(db))[-1]["streamed"] is True


async def test_a_refusal_before_any_sound_is_a_plain_answer(db, streamed):
    c = _client()
    mac = await _pat(db)
    r = c.post("/fd/clip/speak/stream", headers=mac, json={"text": "Done."})
    assert r.status_code == 404 and r.json()["detail"] == sr.NOT_CONNECTED and streamed.calls == []
    await _save(ALICE, KEY_ALICE)
    for failure, status in ((gb.SonioxTTSError("bad key", 401), 400), (gb.SonioxTTSError("quota", 429), 429),
                            (gb.SonioxTTSError("broken"), 502), (ConnectionRefusedError("no route"), 502),
                            (ValueError("odd"), 502)):
        streamed.pieces = [failure]
        r = c.post("/fd/clip/speak/stream", headers=mac, json={"text": "Done."})
        assert r.status_code == status, (failure, r.text)
        assert KEY_ALICE not in r.text
    streamed.pieces = []
    assert c.post("/fd/clip/speak/stream", headers=mac, json={"text": "Done."}).status_code == 502


async def test_a_line_that_breaks_off_keeps_what_was_sent(db, streamed):
    await _save(ALICE, KEY_ALICE)
    streamed.pieces = [b"\x01\x00" * 40, gb.SonioxTTSError("gone", 500), b"\x02\x00" * 40]
    r = _client().post("/fd/clip/speak/stream", headers=await _pat(db), json={"text": "Done."})
    assert r.status_code == 200 and r.content == b"\x01\x00" * 40
    assert (await _uses(db))[-1]["ok"] is False


async def test_the_streamed_line_has_the_same_rules(db, said, streamed):
    await _save(ALICE, KEY_ALICE)
    c = _client()
    browser = await _pat(db, name="Browser · Chrome on macOS")
    for headers in (browser, {"Authorization": f"Bearer {create_access_token(ALICE)}"}, {}):
        assert c.post("/fd/clip/speak/stream", headers=headers, json={"text": "Done."}).status_code == 401
    mac = await _pat(db)
    assert c.post("/fd/clip/speak/stream", headers=mac, json={"text": " \n"}).status_code == 422
    assert c.post("/fd/clip/speak/stream", headers=mac, json={"text": "x" * (mv.MAX_CHARS + 1)}).status_code == 422
    assert streamed.calls == []
    # One count for both ways of asking.
    for i in range(mv.PER_MINUTE):
        path = "/fd/clip/speak/stream" if i % 2 else "/fd/clip/speak"
        assert c.post(path, headers=mac, json={"text": "Done."}).status_code == 200
    assert c.post("/fd/clip/speak/stream", headers=mac, json={"text": "Done."}).status_code == 429
