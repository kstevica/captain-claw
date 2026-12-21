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
* what the person says is heard with that same key, live: the words so far as
  they change, then the final ones; only a Mac's token, languages Soniox knows,
  no key or a failing service said plainly (the Mac then listens itself), a Mac
  that hangs up ends it, and none of the words are written to the usage log;
* a refused key or a failing service is a plain answer, never a 401 (the app
  reads 401 as "not connected to Flight Deck").
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import websockets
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
    for var in ("FD_LOCKDOWN", "SONIOX_API_KEY", "SONIOX_API_BASE", "SONIOX_TTS_URL",
                "SONIOX_STT_WS_URL", "SONIOX_STT_RT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CAPTAIN_CLAW_FD_HOME", str(tmp_path / "fd-home"))
    sr._ENV_META.clear()
    monkeypatch.setattr(mv, "_ASKED", {})
    monkeypatch.setattr(mv, "_LISTENING", {})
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


# ── The person's words ────────────────────────────────────────────────


class Ear:
    """Soniox's live transcription, standing in on a socket of its own: hears
    a word per piece of sound, and settles them when the sound ends."""

    def __init__(self):
        self.opened: list[dict] = []
        self.error: dict | None = None      # said after the first piece
        self.mute = False                   # never finishes

    async def __call__(self, ws):
        row = {"auth": ws.request.headers.get("authorization", ""), "pieces": 0, "bytes": 0, "ended": False, "gone": False}
        self.opened.append(row)
        row["config"] = json.loads(await ws.recv())
        words: list[str] = []
        try:
            async for raw in ws:
                if raw == "":
                    row["ended"] = True
                    if self.mute:
                        continue
                    last = " ".join(words).capitalize() + "."
                    await ws.send(json.dumps({"tokens": [{"text": last, "is_final": True}]}))
                    await ws.send(json.dumps({"tokens": [], "finished": True}))
                    return
                row["pieces"] += 1
                row["bytes"] += len(raw)
                if self.error:
                    await ws.send(json.dumps({"tokens": [], **self.error}))
                    return
                words.append(f"word{row['pieces']}")
                await ws.send(json.dumps({"tokens": [{"text": " ".join(words), "is_final": False}, {"text": "<end>", "is_final": True}]}))
        except websockets.ConnectionClosed:
            pass        # a deck that lets go when cancelled may close with 1011: gone all the same
        row["gone"] = True


@pytest.fixture()
async def ear(monkeypatch):
    from websockets.asyncio.server import serve

    state = Ear()
    async with serve(state, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("SONIOX_STT_WS_URL", f"ws://127.0.0.1:{port}")
        yield state


@pytest.fixture()
async def deck(db):
    """The routes on a real server: ``await deck(headers, hello)`` → a Mac's socket."""
    import uvicorn
    from websockets.asyncio.client import connect

    app = FastAPI()
    app.include_router(mv.router)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    opened = []

    async def open_(mac: dict, **hello):
        ws = await connect(f"ws://127.0.0.1:{port}/fd/clip/listen/ws")
        opened.append(ws)
        await ws.send(json.dumps({"type": "hello", "token": mac.get("Authorization", "")[7:], "rate": 16000,
                                  "languages": ["en"], **hello}))
        return ws

    yield open_
    for ws in opened:
        await ws.close()
    server.should_exit = True
    await task


async def _all(ws) -> list[dict]:
    from websockets.exceptions import ConnectionClosed

    out: list[dict] = []
    try:
        while True:
            out.append(json.loads(await ws.recv()))
    except ConnectionClosed:
        return out


async def _used(db) -> list[dict]:
    rows = await db._db.execute_fetchall("SELECT detail FROM usage_logs WHERE event_type = 'soniox_call' ORDER BY rowid")
    return [json.loads(r[0]) for r in rows]


async def _let_go() -> bool:
    """The deck counts no Mac as being listened to (a moment after its socket closed)."""
    for _ in range(200):
        if not mv._LISTENING:
            return True
        await asyncio.sleep(0.01)
    return False


PIECE = b"\x00\x01" * 1600


async def test_the_persons_words_come_as_they_speak_then_the_final_ones(db, ear, deck):
    await _save(ALICE, KEY_ALICE)
    await _save(BOB, KEY_BOB)
    ws = await deck(await _pat(db), languages=["hr-HR", "en", "xx", "nb", "en"])
    assert json.loads(await ws.recv()) == {"type": "ready"}
    await ws.send(PIECE)
    assert json.loads(await ws.recv()) == {"type": "text", "text": "word1"}      # before the sound has ended
    await ws.send(PIECE)
    assert json.loads(await ws.recv()) == {"type": "text", "text": "word1 word2"}
    await ws.send(json.dumps({"type": "stop"}))
    assert await _all(ws) == [{"type": "text", "text": "Word1 word2."}, {"type": "done", "text": "Word1 word2."}]

    (up,) = ear.opened
    assert up["auth"] == f"Bearer {KEY_ALICE}" and "api_key" not in up["config"]
    assert up["config"] == {"model": sr.LISTEN_MODEL, "audio_format": "pcm_s16le", "sample_rate": 16000,
                            "num_channels": 1, "language_hints": ["hr", "en", "no"]}
    assert up["bytes"] == 2 * len(PIECE) and up["ended"]
    (use,) = await _used(db)
    assert use["kind"] == "stt" and use["source"] == "mac" and use["ok"] and use["audio_ms"] == 200
    assert "word" not in json.dumps(use).lower() and await _let_go()


async def test_only_a_macs_own_token_is_listened_to(db, ear, deck):
    await _save(ALICE, KEY_ALICE)
    for who in (await _pat(db, name="Browser · Chrome"), {}, {"Authorization": f"Bearer {create_access_token(ALICE, 'user')}"}):
        ws = await deck(who)
        assert [m["type"] for m in await _all(ws)] == ["denied"]
    assert ear.opened == []


async def test_no_key_an_odd_rate_or_too_many_at_once_is_said_plainly(db, ear, deck, monkeypatch):
    mac = await _pat(db)
    (no_key,) = await _all(await deck(mac))
    assert (no_key["type"], no_key["code"]) == ("error", "not_connected")
    await _save(ALICE, KEY_ALICE)
    (odd,) = await _all(await deck(mac, rate="16000"))
    assert odd["code"] == "bad_rate"
    monkeypatch.setattr(mv, "LISTEN_AT_ONCE", 1)
    held = await deck(mac)
    assert json.loads(await held.recv()) == {"type": "ready"}
    (many,) = await _all(await deck(mac))
    assert many["code"] == "too_many" and len(ear.opened) == 1


async def test_a_failing_service_is_told_and_a_refused_key_is_noted(db, ear, deck):
    await _save(ALICE, KEY_ALICE)
    ear.error = {"error_code": 401, "error_type": "unauthenticated", "error_message": "Incorrect API key"}
    ws = await deck(await _pat(db))
    await ws.recv()
    await ws.send(PIECE)
    (bad,) = await _all(ws)
    assert (bad["type"], bad["code"]) == ("error", "soniox") and KEY_ALICE not in bad["error"]
    assert (await sr.status_for_owner(ALICE))["verify_error"] == "refused"
    (use,) = await _used(db)
    assert use["ok"] is False and use["status"] == 401


async def test_a_service_that_cannot_be_reached_is_an_error_too(db, deck, monkeypatch):
    await _save(ALICE, KEY_ALICE)
    monkeypatch.setenv("SONIOX_STT_WS_URL", "ws://127.0.0.1:9")
    (bad,) = await _all(await deck(await _pat(db)))
    assert bad["code"] == "soniox"


async def test_last_words_that_never_come_end_in_an_error(db, ear, deck, monkeypatch):
    await _save(ALICE, KEY_ALICE)
    monkeypatch.setattr(sr, "LISTEN_TAIL_S", 0.1)
    ear.mute = True
    ws = await deck(await _pat(db))
    await ws.recv()
    await ws.send(json.dumps({"type": "stop"}))
    (bad,) = await _all(ws)
    assert bad["code"] == "soniox"


async def test_a_mac_that_hangs_up_is_not_listened_to_any_longer(db, ear, deck):
    await _save(ALICE, KEY_ALICE)
    ws = await deck(await _pat(db))
    await ws.recv()
    await ws.send(PIECE)
    await ws.recv()
    await ws.close()
    for _ in range(200):
        if ear.opened[0]["gone"] and await _used(db):
            break
        await asyncio.sleep(0.01)
    assert ear.opened[0]["gone"] and not ear.opened[0]["ended"]
    assert (await _used(db))[0]["ok"] and await _let_go()


async def test_a_mac_that_goes_silent_or_never_stops_is_ended(db, ear, deck, monkeypatch):
    await _save(ALICE, KEY_ALICE)
    mac = await _pat(db)
    monkeypatch.setattr(mv, "LISTEN_MAX_S", 0.15)
    ws = await deck(mac)
    await ws.recv()
    for _ in range(3):
        await ws.send(PIECE)
    said = await _all(ws)
    assert said[-1] == {"type": "done", "text": "Word1."} and ear.opened[0]["pieces"] == 1
    monkeypatch.setattr(mv, "LISTEN_IDLE_S", 0.1)
    quiet = await deck(mac)
    assert await _all(quiet) == [{"type": "ready"}]
